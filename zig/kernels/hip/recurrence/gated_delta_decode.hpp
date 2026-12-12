#pragma once

// Fused single-token (rows == 1/slot, DK == DV == 128, conv == 4, vh == 2*kh or 3*kh) GDN decode kernels.
// Replaces tf_conv_split + tf_gdn_plan1_128[_f16] + tf_gnorm_out with 1 launch (0-ULP bit-identical).

namespace {

__device__ __forceinline__ float gdn_dec_load_kind(const void* p, int kind, long long i) {
    return kind == 1 ? __half2float(static_cast<const __half*>(p)[i])
                     : __uint_as_float(static_cast<uint32_t>(static_cast<const uint16_t*>(p)[i]) << 16);
}

__device__ __forceinline__ float gdn_dec_round_kind(float v, int kind) {
    if (kind == 1) return __half2float(__float2half_rn(v));
    if (v != v) return v;
    const uint32_t u = __float_as_uint(v);
    return __uint_as_float(((u + (((u >> 16) & 1u) + 0x7fffu)) >> 16) << 16);
}

__device__ __forceinline__ void gdn_dec_store_kind(void* p, int kind, long long i, float v) {
    if (kind == 1) {
        static_cast<__half*>(p)[i] = __float2half_rn(v);
    } else {
        const uint32_t u = __float_as_uint(v);
        static_cast<uint16_t*>(p)[i] =
            v != v ? 0x7fc0 : static_cast<uint16_t>((u + (((u >> 16) & 1u) + 0x7fffu)) >> 16);
    }
}

__device__ __forceinline__ void gdn_f16_unpack8(tf::rocm::gdn_u32x4 raw, float (&s)[8]) {
    const uint32_t words[4] = {raw[0], raw[1], raw[2], raw[3]};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const __half2 h2 = __builtin_bit_cast(__half2, words[i]);
        s[2 * i] = __half2float(__low2half(h2));
        s[2 * i + 1] = __half2float(__high2half(h2));
    }
}

__device__ __forceinline__ void gdn_f16_recur_rows_pre(uint16_t* __restrict__ hst, tf::rocm::gdn_u32x4 raw_cur,
                                                       const float* __restrict__ sk, const float* __restrict__ sq,
                                                       const float* __restrict__ sv_sub, float* __restrict__ sy_sub,
                                                       float decay, float step_beta, int lane, int local) {
    // 16-lane half-waves (2 rows/wave -> 16 half-waves/vhead -> 8 rows/half-wave), 128-bit NT I/O.
    const int hlane = lane & 15;
    const int hlocal = local * 2 + (lane >> 4);
    const float4 k0 = *reinterpret_cast<const float4*>(&sk[8 * hlane]);
    const float4 k1 = *reinterpret_cast<const float4*>(&sk[8 * hlane + 4]);
    const float4 q0 = *reinterpret_cast<const float4*>(&sq[8 * hlane]);
    const float4 q1 = *reinterpret_cast<const float4*>(&sq[8 * hlane + 4]);
    for (int iter = 0; iter < 8; ++iter) {
        const int row = iter * 16 + hlocal;
        tf::rocm::gdn_u32x4 raw_nxt;
        if (iter + 1 < 8) {
            const auto* gp = (__attribute__((address_space(1))) const tf::rocm::gdn_u32x4*)(
                hst + static_cast<size_t>(row + 16) * 128 + static_cast<size_t>(hlane) * 8);
            raw_nxt = __builtin_nontemporal_load(gp);
        }
        float s_cur[8];
        gdn_f16_unpack8(raw_cur, s_cur);
        tf::rocm::gdn_f16_step8(s_cur, k0, k1, decay, step_beta, sv_sub[row]);
        const float readout = tf::rocm::gdn_f16_readout8(s_cur, q0, q1);
        if (hlane == 0) sy_sub[row] = readout;
        tf::rocm::gdn_f16_store8_nt(hst + static_cast<size_t>(row) * 128, hlane, s_cur);
        if (iter + 1 < 8) raw_cur = raw_nxt;
    }
}

template <bool kF16State, int kRatio>
__device__ void gdn_decode_step_128_impl(const void* __restrict__ qkv, const float* __restrict__ cweight,
                                         const float* __restrict__ qw, const float* __restrict__ kw_w, float qk_eps,
                                         const void* __restrict__ ga, const void* __restrict__ gb,
                                         const float* __restrict__ a_log, const float* __restrict__ dt_bias,
                                         const float* __restrict__ norm_w, const void* __restrict__ z,
                                         void* __restrict__ out, int kind, float norm_eps, int sigmoid_gate,
                                         int key_heads, PlanArgs plan, int layer) {
    __shared__ __attribute__((aligned(16))) float sq[128];
    __shared__ __attribute__((aligned(16))) float sk[128];
    __shared__ float sv[kRatio][128];
    __shared__ float sy[kRatio][128];
    const int kh = blockIdx.x;
    const int slot = blockIdx.y;
    if (plan.count[slot] == 0) return;
    const long long row0 = plan.first[slot];
    const unsigned long long* desc = plan_desc(plan, slot);
    float* __restrict__ cstate = reinterpret_cast<float*>(desc[plan_first(layer)]);
    const int lane = threadIdx.x;
    const int wave = threadIdx.y;  // 0..(kRatio*8 - 1): kRatio value heads x 8 waves each
    const int kw = key_heads * 128;
    const int vh_total = key_heads * kRatio;
    const int ch_total = 2 * kw + vh_total * 128;
    const long long qkv_row = row0 * ch_total;

    const int sub = wave >> 3;   // 0..(kRatio - 1)
    const int local = wave & 7;  // 0..7 (16 rows per wave)
    const int vh = kh * kRatio + sub;

    // Pre-issue first NT fp16 state row before conv so HBM latency overlaps depthwise conv + RMS norm.
    tf::rocm::gdn_u32x4 raw_cur = {};
    if constexpr (kF16State) {
        const int hlane = lane & 15;
        const int hlocal = local * 2 + (lane >> 4);
        const uint16_t* __restrict__ hst0 =
            reinterpret_cast<const uint16_t*>(desc[plan_second(layer)]) + static_cast<size_t>(vh) * 128 * 128;
        const auto* gp0 = (__attribute__((address_space(1))) const tf::rocm::gdn_u32x4*)(
            hst0 + static_cast<size_t>(hlocal) * 128 + static_cast<size_t>(hlane) * 8);
        raw_cur = __builtin_nontemporal_load(gp0);
    }

    // Waves 0..1: q and k conv + RMS norm with 4x MLP loads; Waves 2..(2+4*kRatio-1): v conv at 1 ch/thread.
    if (wave < 2) {
        const int base_ch = (wave == 0 ? 0 : kw) + kh * 128;
        float4 wv[4];
        float h0[4], h1[4], h2[4], xv[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int c = base_ch + lane + 32 * j;
            wv[j] = *reinterpret_cast<const float4*>(cweight + static_cast<long long>(c) * 4);
            h0[j] = cstate[0LL * ch_total + c];
            h1[j] = cstate[1LL * ch_total + c];
            h2[j] = cstate[2LL * ch_total + c];
            xv[j] = gdn_dec_load_kind(qkv, kind, qkv_row + c);
        }
        float y[4];
        float sum = 0.f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int c = base_ch + lane + 32 * j;
            cstate[0LL * ch_total + c] = h1[j];
            cstate[1LL * ch_total + c] = h2[j];
            cstate[2LL * ch_total + c] = xv[j];
            float acc = 0.f;
            acc += h0[j] * wv[j].x;
            acc += h1[j] * wv[j].y;
            acc += h2[j] * wv[j].z;
            acc += xv[j] * wv[j].w;
            y[j] = acc / (1.f + expf(-acc));
            sum += y[j] * y[j];
        }
        const float inv = rsqrtf(tf::rocm::lane0_sum(sum) / 128.f + qk_eps);
        const float* nw = wave == 0 ? qw : kw_w;
        float* dst = wave == 0 ? sq : sk;
#pragma unroll
        for (int j = 0; j < 4; ++j) dst[lane + 32 * j] = y[j] * inv * nw[lane + 32 * j];
    } else if (wave < 2 + 4 * kRatio) {
        const int vsub = (wave - 2) >> 2;
        const int vd = ((wave - 2) & 3) * 32 + lane;
        const int vvh = kh * kRatio + vsub;
        const int c = 2 * kw + vvh * 128 + vd;
        const float4 w = *reinterpret_cast<const float4*>(cweight + static_cast<long long>(c) * 4);
        const float h0 = cstate[0LL * ch_total + c];
        const float h1 = cstate[1LL * ch_total + c];
        const float h2 = cstate[2LL * ch_total + c];
        const float x = gdn_dec_load_kind(qkv, kind, qkv_row + c);
        cstate[0LL * ch_total + c] = h1;
        cstate[1LL * ch_total + c] = h2;
        cstate[2LL * ch_total + c] = x;
        float acc = 0.f;
        acc += h0 * w.x;
        acc += h1 * w.y;
        acc += h2 * w.z;
        acc += x * w.w;
        sv[vsub][vd] = acc / (1.f + expf(-acc));
    }
    __syncthreads();

    const size_t step = static_cast<size_t>(row0) * vh_total + vh;
    const float step_beta = 1.f / (1.f + expf(-gdn_dec_load_kind(gb, kind, static_cast<long long>(step))));
    const float xg = gdn_dec_load_kind(ga, kind, static_cast<long long>(step)) + dt_bias[vh];
    const float soft = xg > 20.f ? xg : log1pf(expf(xg));
    const float decay = expf(-expf(a_log[vh]) * soft);

    if constexpr (kF16State) {
        uint16_t* __restrict__ hst =
            reinterpret_cast<uint16_t*>(desc[plan_second(layer)]) + static_cast<size_t>(vh) * 128 * 128;
        gdn_f16_recur_rows_pre(hst, raw_cur, sk, sq, sv[sub], sy[sub], decay, step_beta, lane, local);
    } else {
        __attribute__((address_space(1))) float* __restrict__ hst =
            reinterpret_cast<__attribute__((address_space(1))) float*>(desc[plan_second(layer)]) +
            static_cast<size_t>(vh) * 128 * 128;
        float kv[4], qv[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            kv[i] = sk[lane + i * 32];
            qv[i] = sq[lane + i * 32];
        }
        float s_cur[4];
#pragma unroll
        for (int i = 0; i < 4; ++i)
            s_cur[i] = __builtin_nontemporal_load(hst + static_cast<size_t>(local) * 128 + lane + i * 32);
        for (int iter = 0; iter < 16; ++iter) {
            const int row = iter * 8 + local;
            float s_nxt[4];
            if (iter + 1 < 16) {
#pragma unroll
                for (int i = 0; i < 4; ++i)
                    s_nxt[i] = __builtin_nontemporal_load(hst + static_cast<size_t>(row + 8) * 128 + lane + i * 32);
            }
            float remembered = 0.f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                s_cur[i] = s_cur[i] * decay;
                remembered = remembered + s_cur[i] * kv[i];
            }
            const float delta = (sv[sub][row] - tf::rocm::lane0_sum(remembered)) * step_beta;
            float readout = 0.f;
            __attribute__((address_space(1))) float* gsc = hst + static_cast<size_t>(row) * 128;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                s_cur[i] = s_cur[i] + kv[i] * delta;
                __builtin_nontemporal_store(s_cur[i], gsc + lane + i * 32);
                readout = readout + s_cur[i] * qv[i];
            }
            readout = tf::rocm::lane0_sum(readout);
            if (lane == 0) sy[sub][row] = readout;
            if (iter + 1 < 16) {
#pragma unroll
                for (int i = 0; i < 4; ++i) s_cur[i] = s_nxt[i];
            }
        }
    }

    // 1-wave direct gnorm + gated output epilogue (no 3rd barrier, 0-ULP identical to tf_gnorm_out).
    __syncthreads();
    if (local == 0) {
        float yv[4];
        float sum = 0.f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            yv[j] = sy[sub][lane + 32 * j];
            sum += yv[j] * yv[j];
        }
        const float inv = rsqrtf(tf::rocm::lane0_sum(sum) / 128.f + norm_eps);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int d = lane + 32 * j;
            float val = yv[j] * inv;
            if (norm_w != nullptr) val *= norm_w[d];
            const float zv = gdn_dec_load_kind(z, kind, static_cast<long long>(step) * 128 + d);
            const float gv = sigmoid_gate ? 1.f / (1.f + expf(-zv)) : zv / (1.f + expf(-zv));
            gdn_dec_store_kind(out, kind, static_cast<long long>(step) * 128 + d, val * gdn_dec_round_kind(gv, kind));
        }
    }
}

}  // namespace

extern "C" __global__ void __launch_bounds__(768)
tf_gdn_decode_step_128(const void* __restrict__ qkv, const float* __restrict__ cweight,
                       const float* __restrict__ qw, const float* __restrict__ kw_w, float qk_eps,
                       const void* __restrict__ ga, const void* __restrict__ gb, const float* __restrict__ a_log,
                       const float* __restrict__ dt_bias, const float* __restrict__ norm_w,
                       const void* __restrict__ z, void* __restrict__ out, int kind, float norm_eps,
                       int sigmoid_gate, int key_heads, PlanArgs plan, int layer) {
    gdn_decode_step_128_impl<false, 3>(qkv, cweight, qw, kw_w, qk_eps, ga, gb, a_log, dt_bias, norm_w, z, out, kind,
                                       norm_eps, sigmoid_gate, key_heads, plan, layer);
}

extern "C" __global__ void __launch_bounds__(768)
tf_gdn_decode_step_128_f16(const void* __restrict__ qkv, const float* __restrict__ cweight,
                           const float* __restrict__ qw, const float* __restrict__ kw_w, float qk_eps,
                           const void* __restrict__ ga, const void* __restrict__ gb, const float* __restrict__ a_log,
                           const float* __restrict__ dt_bias, const float* __restrict__ norm_w,
                           const void* __restrict__ z, void* __restrict__ out, int kind, float norm_eps,
                           int sigmoid_gate, int key_heads, PlanArgs plan, int layer) {
    gdn_decode_step_128_impl<true, 3>(qkv, cweight, qw, kw_w, qk_eps, ga, gb, a_log, dt_bias, norm_w, z, out, kind,
                                      norm_eps, sigmoid_gate, key_heads, plan, layer);
}

extern "C" __global__ void __launch_bounds__(512)
tf_gdn_decode_step_128_vh2(const void* __restrict__ qkv, const float* __restrict__ cweight,
                           const float* __restrict__ qw, const float* __restrict__ kw_w, float qk_eps,
                           const void* __restrict__ ga, const void* __restrict__ gb, const float* __restrict__ a_log,
                           const float* __restrict__ dt_bias, const float* __restrict__ norm_w,
                           const void* __restrict__ z, void* __restrict__ out, int kind, float norm_eps,
                           int sigmoid_gate, int key_heads, PlanArgs plan, int layer) {
    gdn_decode_step_128_impl<false, 2>(qkv, cweight, qw, kw_w, qk_eps, ga, gb, a_log, dt_bias, norm_w, z, out, kind,
                                       norm_eps, sigmoid_gate, key_heads, plan, layer);
}

extern "C" __global__ void __launch_bounds__(512)
tf_gdn_decode_step_128_vh2_f16(const void* __restrict__ qkv, const float* __restrict__ cweight,
                               const float* __restrict__ qw, const float* __restrict__ kw_w, float qk_eps,
                               const void* __restrict__ ga, const void* __restrict__ gb, const float* __restrict__ a_log,
                               const float* __restrict__ dt_bias, const float* __restrict__ norm_w,
                               const void* __restrict__ z, void* __restrict__ out, int kind, float norm_eps,
                               int sigmoid_gate, int key_heads, PlanArgs plan, int layer) {
    gdn_decode_step_128_impl<true, 2>(qkv, cweight, qw, kw_w, qk_eps, ga, gb, a_log, dt_bias, norm_w, z, out, kind,
                                      norm_eps, sigmoid_gate, key_heads, plan, layer);
}
