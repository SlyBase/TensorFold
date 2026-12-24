#pragma once

// Zero-spin-wait one-launch M=1 fused hc_norm_gates_i8 + hc_mix_i8 (dims=2048, streams=4, low=256):
//   - Grid (16, 2, 1) x 1024T (32 WGs): p = blockIdx.x in 0..15 owns 16 act cols [16p..16p+15]
//     and 16 cols of W_up; q = blockIdx.y in 0..1 owns 1024 dims [1024q..1024q+1023].
//   - Phase 1: all 1024T norm all 4 streams in parallel (256T/stream, exact tf_fn_hc_norm order).
//   - Phase 2: 8 teams of 128T x 2 cols/team compute W_down with dot_i8x8 streaming (exact M=1/M=16 order).
//   - Phase 3: W_up stride-256B burst stores fp32 partials into work+128; non-blocking ACQ_REL atomicAdd
//     on flags[q] (work+0) selects the 16th (last-arriving) WG per half q — early 15 WGs exit immediately.
//   - Phase 4: last arriver clears flags[q]=0 and runs single-round-trip float4 16-way butterfly reduction
//     (exact off=8,4,2,1 hc_mix_i8 order) + sigmoid mix into mixed[1024q..1024q+1023].
//   - Zero spin-wait, zero scratch spills, 0-ULP bit-exact M=1 == 2-launch M=1 == M=16, replay-safe.

namespace tf_exl3 {

#ifndef TF_EXL3_ROUND_K_DEFINED
#define TF_EXL3_ROUND_K_DEFINED
template <int Kind>
__device__ __forceinline__ float round_k(float v) {
    if constexpr (Kind == 2) return bf16_to_float(float_to_bf16(v));
    return __half2float(__float2half_rn(v));
}
#endif

struct HcNormGatesMixArgs {
    const void* h_in;
    const void* branch;
    const void* inj_in;
    void* h_out;
    void* x_out;
    const float* scale;
    const int8_t* dn_q;
    const float* dn_sc;
    const int8_t* up_q;
    const float* up_sc;
    void* act;
    void* inj_out;
    void* mixed;
    void* work;      // [0..127]: zeroed u32 flags[2] (self-cleared); [128..]: fp32 up_part[2][16][4128]
    float eps;
    int n_down;      // 256 or 260
};

template <int Kind>
__device__ __forceinline__ void hc_fuse_unpack8(u32x4 v, float (&out)[8]) {
    if constexpr (Kind == 2) {
        unpack_bf16x8(v, out);
    } else {
        unpack_f16x8(v, out);
    }
}

template <int Kind>
__device__ __forceinline__ u32x4 hc_fuse_pack8(const float (&v)[8]) {
    u32x4 po;
    if constexpr (Kind == 2) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            po[j] = static_cast<uint32_t>(float_to_bf16(v[2 * j])) |
                    (static_cast<uint32_t>(float_to_bf16(v[2 * j + 1])) << 16);
        }
    } else {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            po[j] = __builtin_bit_cast(uint32_t, __float22half2_rn(make_float2(v[2 * j], v[2 * j + 1])));
        }
    }
    return po;
}

template <int Kind>
__device__ __forceinline__ float hc_fuse_from_u16(uint16_t b) {
    if constexpr (Kind == 2) return bf16_to_float(b);
    return __half2float(__builtin_bit_cast(__half, b));
}

template <int Kind>
__device__ __forceinline__ uint16_t hc_fuse_to_u16(float v) {
    if constexpr (Kind == 2) return float_to_bf16(v);
    return __builtin_bit_cast(uint16_t, __float2half_rn(v));
}

__device__ __forceinline__ float4 hc_fuse_add4(float4 a, float4 b) {
    return make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
}

template <int Kind>
__device__ __forceinline__ uint16_t hc_fuse_mix_one(float g0, float g1, float g2, float g3,
                                                    uint16_t x0, uint16_t x1, uint16_t x2, uint16_t x3) {
    auto term = [](float gv, uint16_t xb) -> float {
        const float g_r = round_k<Kind>(gv);
        const float gate = round_k<Kind>(sigmoid(g_r));
        return round_k<Kind>(gate * hc_fuse_from_u16<Kind>(xb));
    };
    float total = 0.f;
    total += term(g0, x0);
    total += term(g1, x1);
    total += term(g2, x2);
    total += term(g3, x3);
    return hc_fuse_to_u16<Kind>(total * 0.25f);
}

template <int Kind>
__device__ __forceinline__ void hc_norm_gates_mix_i8_impl(const HcNormGatesMixArgs& a) {
    constexpr int DIMS = 2048;
    constexpr int STREAMS = 4;
    constexpr int K = DIMS * STREAMS;
    constexpr int N_KB = K >> 7;
    constexpr int DIMS_PER_Q = 1024;
    constexpr int ROWS_PER_Q = DIMS_PER_Q * STREAMS;
    constexpr int STRIDE_P = ROWS_PER_Q + 32;  // 16B-aligned non-power-of-2 stride
    constexpr int STRIDE_P4 = STRIDE_P / 4;

    const int tid = threadIdx.x;
    const int p = blockIdx.x;
    const int q = blockIdx.y;
    const int d_base = q * DIMS_PER_Q;
    const bool write_hx = (p == 0 && q == 0);

    unsigned int* flags = static_cast<unsigned int*>(a.work);
    float* up_part = reinterpret_cast<float*>(static_cast<uint8_t*>(a.work) + 512);

    __shared__ __attribute__((aligned(16))) uint16_t sm_x[STREAMS][DIMS];
    __shared__ union {
        float sq[STREAMS][8];
        float acc[8][4][3];
        float g[STREAMS][DIMS_PER_Q];
    } sm_u;
    __shared__ float sm_act[16];
    __shared__ int sm_last;

    // 1) All 1024T norm all 4 streams in parallel (256T/stream = 8 elems/thread, exact tf_fn_hc_norm order).
    {
        const int s = tid >> 8;
        const int nt = tid & 255;
        const int nw = nt >> 5;
        const int nlane = nt & 31;
        const int dn = nt * 8;
        const long long base = (long long)s * DIMS + dn;
        const u32x4 h_v = *gl(reinterpret_cast<const u32x4*>(static_cast<const uint16_t*>(a.h_in) + base));
        float v[8];
        hc_fuse_unpack8<Kind>(h_v, v);
        if (a.branch != nullptr) {
            const u32x4 b_v = *gl(reinterpret_cast<const u32x4*>(static_cast<const uint16_t*>(a.branch) + dn));
            const float inj = load(a.inj_in, Kind, s);
            float bv[8];
            hc_fuse_unpack8<Kind>(b_v, bv);
#pragma unroll
            for (int j = 0; j < 8; ++j) v[j] = round_k<Kind>(v[j] + round_k<Kind>(bv[j] * inj));
            if (write_hx && a.h_out != nullptr) {
                *reinterpret_cast<u32x4*>(static_cast<uint16_t*>(a.h_out) + base) = hc_fuse_pack8<Kind>(v);
            }
        }
        float sq = 0.f;
#pragma unroll
        for (int k = 0; k < 4; ++k) sq += v[2 * k] * v[2 * k] + v[2 * k + 1] * v[2 * k + 1];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor(sq, off, 32);
        if (nlane == 0) sm_u.sq[s][nw] = sq;
        const float4 sc0 = *gl(reinterpret_cast<const float4*>(a.scale + base));
        const float4 sc1 = *gl(reinterpret_cast<const float4*>(a.scale + base + 4));
        __syncthreads();
        float total_sq = 0.f;
#pragma unroll
        for (int w = 0; w < 8; ++w) total_sq += sm_u.sq[s][w];
        const float rinv = rsqrtf(total_sq / static_cast<float>(DIMS) + a.eps);
        const float sc[8] = {sc0.x, sc0.y, sc0.z, sc0.w, sc1.x, sc1.y, sc1.z, sc1.w};
        float xf[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) xf[j] = round_k<Kind>((v[j] * rinv) * sc[j]);
        const u32x4 po = hc_fuse_pack8<Kind>(xf);
        *reinterpret_cast<u32x4*>(&sm_x[s][dn]) = po;
        if (write_hx) *reinterpret_cast<u32x4*>(static_cast<uint16_t*>(a.x_out) + base) = po;
    }

    // 2) W_down: 8 teams of 128T x 2 cols/team, stream-0 prefetch before sm_x barrier, dot_i8x8 streaming.
    const int team = tid >> 7;
    const int ltid = tid & 127;
    const int lwave = ltid >> 5;
    const int lane = ltid & 31;
    const int d0 = ltid * 16;
    const int cbase = p * 16 + team * 2;
    const int8_t* w0 = a.dn_q + (long long)(cbase + 0) * K;
    const int8_t* w1 = a.dn_q + (long long)(cbase + 1) * K;
    const float* s0 = a.dn_sc + (long long)(cbase + 0) * N_KB;
    const float* s1 = a.dn_sc + (long long)(cbase + 1) * N_KB;
    u32x4 pf0 = *gl(reinterpret_cast<const u32x4*>(w0 + d0));
    float sp0 = s0[d0 >> 7];
    u32x4 pf1 = *gl(reinterpret_cast<const u32x4*>(w1 + d0));
    float sp1 = s1[d0 >> 7];
    __syncthreads();

    {
        float a0 = 0.f, a1 = 0.f;
#pragma unroll 1
        for (int s = 0; s < STREAMS; ++s) {
            const u32x4 v0 = pf0, v1 = pf1;
            const float sc0 = sp0, sc1 = sp1;
            if (s + 1 < STREAMS) {
                const int noff = (s + 1) * DIMS + d0;
                const int nkb = noff >> 7;
                pf0 = *gl(reinterpret_cast<const u32x4*>(w0 + noff));
                sp0 = s0[nkb];
                pf1 = *gl(reinterpret_cast<const u32x4*>(w1 + noff));
                sp1 = s1[nkb];
            }
            float x8[8];
            hc_fuse_unpack8<Kind>(*reinterpret_cast<const u32x4*>(&sm_x[s][d0]), x8);
            const float d0p = dot_i8x8(v0[0], v0[1], x8, 0.f);
            const float d1p = dot_i8x8(v1[0], v1[1], x8, 0.f);
            hc_fuse_unpack8<Kind>(*reinterpret_cast<const u32x4*>(&sm_x[s][d0 + 8]), x8);
            a0 = fmaf(dot_i8x8(v0[2], v0[3], x8, d0p), sc0, a0);
            a1 = fmaf(dot_i8x8(v1[2], v1[3], x8, d1p), sc1, a1);
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            a0 += __shfl_xor(a0, off, 32);
            a1 += __shfl_xor(a1, off, 32);
        }
        if (lane == 0) {
            sm_u.acc[team][lwave][0] = a0;
            sm_u.acc[team][lwave][1] = a1;
        }
        if (q == 0 && p < 4 && team == 0 && a.n_down == 260 && a.inj_out != nullptr) {
            const int8_t* wi = a.dn_q + (long long)(256 + p) * K;
            const float* si = a.dn_sc + (long long)(256 + p) * N_KB;
            float ai = 0.f;
#pragma unroll 1
            for (int s = 0; s < STREAMS; ++s) {
                const int off = s * DIMS + d0;
                const u32x4 vi = *gl(reinterpret_cast<const u32x4*>(wi + off));
                const float sci = si[off >> 7];
                float x8[8];
                hc_fuse_unpack8<Kind>(*reinterpret_cast<const u32x4*>(&sm_x[s][d0]), x8);
                const float dp = dot_i8x8(vi[0], vi[1], x8, 0.f);
                hc_fuse_unpack8<Kind>(*reinterpret_cast<const u32x4*>(&sm_x[s][d0 + 8]), x8);
                ai = fmaf(dot_i8x8(vi[2], vi[3], x8, dp), sci, ai);
            }
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) ai += __shfl_xor(ai, off, 32);
            if (lane == 0) sm_u.acc[0][lwave][2] = ai;
        }
        __syncthreads();
        if (tid < 16) {
            const int tm = tid >> 1, c = tid & 1;
            const float sum = (sm_u.acc[tm][0][c] + sm_u.acc[tm][1][c]) + (sm_u.acc[tm][2][c] + sm_u.acc[tm][3][c]);
            const float v = round_k<Kind>(round_k<Kind>(sum) * 0.25f);
            const uint16_t b = hc_fuse_to_u16<Kind>(silu(v));
            sm_act[tid] = hc_fuse_from_u16<Kind>(b);
            if (q == 0 && a.act != nullptr) static_cast<uint16_t*>(a.act)[p * 16 + tid] = b;
        } else if (tid == 16 && q == 0 && p < 4 && a.n_down == 260 && a.inj_out != nullptr) {
            const float sum = (sm_u.acc[0][0][2] + sm_u.acc[0][1][2]) + (sm_u.acc[0][2][2] + sm_u.acc[0][3][2]);
            const float v = round_k<Kind>(round_k<Kind>(sum) * 0.25f);
            store(a.inj_out, Kind, p, 2.f * round_k<Kind>(sigmoid(v)));
        }
    }
    __syncthreads();

    // 3) W_up stride-256B burst into up_part[q][p][s * 1024 + tid], then non-blocking last-arriver atomic.
    float act16[16];
#pragma unroll
    for (int j = 0; j < 16; ++j) act16[j] = sm_act[j];
    const int kb_up = p >> 3;
    float* dst_p = up_part + ((long long)q * 16 + p) * STRIDE_P;

    const long long r0 = (long long)0 * DIMS + d_base + tid;
    const long long r1 = (long long)1 * DIMS + d_base + tid;
    const long long r2 = (long long)2 * DIMS + d_base + tid;
    const long long r3 = (long long)3 * DIMS + d_base + tid;
    const u32x4 u0 = *gl(reinterpret_cast<const u32x4*>(a.up_q + r0 * 256 + p * 16));
    const float us0 = a.up_sc[r0 * 2 + kb_up];
    const u32x4 u1 = *gl(reinterpret_cast<const u32x4*>(a.up_q + r1 * 256 + p * 16));
    const float us1 = a.up_sc[r1 * 2 + kb_up];
    const u32x4 u2 = *gl(reinterpret_cast<const u32x4*>(a.up_q + r2 * 256 + p * 16));
    const float us2 = a.up_sc[r2 * 2 + kb_up];
    const u32x4 u3 = *gl(reinterpret_cast<const u32x4*>(a.up_q + r3 * 256 + p * 16));
    const float us3 = a.up_sc[r3 * 2 + kb_up];

    dst_p[0 * DIMS_PER_Q + tid] = fmaf(dot_i8x16(u0, act16), us0, 0.f);
    dst_p[1 * DIMS_PER_Q + tid] = fmaf(dot_i8x16(u1, act16), us1, 0.f);
    dst_p[2 * DIMS_PER_Q + tid] = fmaf(dot_i8x16(u2, act16), us2, 0.f);
    dst_p[3 * DIMS_PER_Q + tid] = fmaf(dot_i8x16(u3, act16), us3, 0.f);

    __syncthreads();
    if (tid == 0) {
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
        const unsigned int prev = __scoped_atomic_fetch_add(flags + q, 1u, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_DEVICE);
        sm_last = (prev == 15u) ? 1 : 0;
        if (sm_last) __scoped_atomic_store_n(flags + q, 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
    }
    __syncthreads();
    if (!sm_last) return;

    // 4) Last arriver for half q: single-round-trip float4 16-way butterfly reduction + sigmoid mix.
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
    const float4* base_q4 = reinterpret_cast<const float4*>(up_part + (long long)q * 16 * STRIDE_P);
    float4 vals[16];
#pragma unroll
    for (int pp = 0; pp < 16; ++pp) vals[pp] = *gl(base_q4 + (long long)pp * STRIDE_P4 + tid);
    float4 a8[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) a8[i] = hc_fuse_add4(vals[i], vals[i + 8]);
    float4 b4[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) b4[i] = hc_fuse_add4(a8[i], a8[i + 4]);
    const float4 g4 = hc_fuse_add4(hc_fuse_add4(b4[0], b4[2]), hc_fuse_add4(b4[1], b4[3]));

    const int s_out = tid >> 8;
    const int dl4 = tid & 255;
    *reinterpret_cast<float4*>(&sm_u.g[s_out][dl4 * 4]) = g4;
    __syncthreads();

    static_cast<uint16_t*>(a.mixed)[d_base + tid] = hc_fuse_mix_one<Kind>(
        sm_u.g[0][tid], sm_u.g[1][tid], sm_u.g[2][tid], sm_u.g[3][tid], sm_x[0][d_base + tid], sm_x[1][d_base + tid],
        sm_x[2][d_base + tid], sm_x[3][d_base + tid]);
}

}  // namespace tf_exl3

extern "C" __global__ void __launch_bounds__(1024)
tf_exl3_hc_norm_gates_mix_i8_m1_h(const tf_exl3::HcNormGatesMixArgs a) {
    tf_exl3::hc_norm_gates_mix_i8_impl<1>(a);
}

extern "C" __global__ void __launch_bounds__(1024)
tf_exl3_hc_norm_gates_mix_i8_m1_b(const tf_exl3::HcNormGatesMixArgs a) {
    tf_exl3::hc_norm_gates_mix_i8_impl<2>(a);
}
