// Wave32 row-wise QK-norm + RoPE + KV write kernels for Muse Glimmer prefill on gfx12 (muse_glimmer/text.hip).
#pragma once

#if TF_DEVICE_WMMA_GFX12
namespace {

// In-wave32 orthonormal 128-point Sylvester WHT (4 dims per lane: lane, +32, +64, +96); bit-exact with fwht128.
__device__ __forceinline__ void fwht128_w32(float& x0, float& x1, float& x2, float& x3, int lane) {
#pragma unroll
    for (int step = 1; step < 32; step <<= 1) {
        const float y0 = __shfl_xor(x0, step, 32);
        const float y1 = __shfl_xor(x1, step, 32);
        const float y2 = __shfl_xor(x2, step, 32);
        const float y3 = __shfl_xor(x3, step, 32);
        const bool hi = (lane & step) != 0;
        x0 = hi ? (y0 - x0) : (x0 + y0);
        x1 = hi ? (y1 - x1) : (x1 + y1);
        x2 = hi ? (y2 - x2) : (x2 + y2);
        x3 = hi ? (y3 - x3) : (x3 + y3);
    }
    const float a0 = x0 + x1, b0 = x0 - x1;
    const float a1 = x2 + x3, b1 = x2 - x3;
    x0 = (a0 + a1) * 0.08838834764831844f;
    x1 = (b0 + b1) * 0.08838834764831844f;
    x2 = (a0 - a1) * 0.08838834764831844f;
    x3 = (b0 - b1) * 0.08838834764831844f;
}

__device__ __forceinline__ float amax_w32(float x0, float x1, float x2, float x3) {
    float m0 = fabsf(x0), m1 = fabsf(x1), m2 = fabsf(x2), m3 = fabsf(x3);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        m0 = fmaxf(m0, __shfl_xor(m0, o, 32));
        m1 = fmaxf(m1, __shfl_xor(m1, o, 32));
        m2 = fmaxf(m2, __shfl_xor(m2, o, 32));
        m3 = fmaxf(m3, __shfl_xor(m3, o, 32));
    }
    return fmaxf(fmaxf(m0, m1), fmaxf(m2, m3));
}

}  // namespace
#endif

// Row-wise wave32 tf_mg_qk_kv for prefill (grid=(rows), 256 threads): cos/sin once a row, bit-exact with tf_mg_qk_kv.
extern "C" __global__ void __launch_bounds__(kThreads) tf_mg_qk_kv_row(QkKvArgs a) {
#if TF_DEVICE_WMMA_GFX12
    __shared__ float rc[64], rs[64];
    const int row = blockIdx.x, tid = threadIdx.x;
    const int wave = tid >> 5, lane = tid & 31;
    const int2 mt = a.meta[row];
    if (a.inv) {
        if (tid < 64) {
            const float f = static_cast<float>(mt.x) * a.inv[tid];
            rc[tid] = cosf(f);
            rs[tid] = sinf(f);
        }
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
        __builtin_amdgcn_s_barrier();
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
    }
    const float c0 = a.inv ? rc[lane] : 1.f, s0 = a.inv ? rs[lane] : 0.f;
    const float c1 = a.inv ? rc[lane + 32] : 1.f, s1 = a.inv ? rs[lane + 32] : 0.f;
    const long long qbase = static_cast<long long>(row) * 32 * kHeadDim;
#pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int h = wave + it * 8;
        const long long at = qbase + h * kHeadDim + lane;
        const float x0 = float(a.q[at]), x1 = float(a.q[at + 32]);
        const float x2 = float(a.q[at + 64]), x3 = float(a.q[at + 96]);
        float r0 = x0 * x0, r1 = x1 * x1, r2 = x2 * x2, r3 = x3 * x3;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            r0 += __shfl_xor(r0, o, 32);
            r1 += __shfl_xor(r1, o, 32);
            r2 += __shfl_xor(r2, o, 32);
            r3 += __shfl_xor(r3, o, 32);
        }
        const float total = ((r0 + r1) + r2) + r3;
        const float inv_rms = rsqrtf(total / kHeadDim + a.eps);
        const float sc0 = (x0 * inv_rms) * a.qk_scale, sc1 = (x1 * inv_rms) * a.qk_scale;
        const float sc2 = (x2 * inv_rms) * a.qk_scale, sc3 = (x3 * inv_rms) * a.qk_scale;
        a.q_out[at] = B(a.inv ? (sc0 * c0 - sc2 * s0) : sc0);
        a.q_out[at + 32] = B(a.inv ? (sc1 * c1 - sc3 * s1) : sc1);
        a.q_out[at + 64] = B(a.inv ? (sc2 * c0 + sc0 * s0) : sc2);
        a.q_out[at + 96] = B(a.inv ? (sc3 * c1 + sc1 * s1) : sc3);
    }
    if (wave < 2) {
        const int kvh = wave;
        const long long at = static_cast<long long>(row) * kKvHeads * kHeadDim + kvh * kHeadDim + lane;
        const float x0 = float(a.k[at]), x1 = float(a.k[at + 32]);
        const float x2 = float(a.k[at + 64]), x3 = float(a.k[at + 96]);
        float r0 = x0 * x0, r1 = x1 * x1, r2 = x2 * x2, r3 = x3 * x3;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            r0 += __shfl_xor(r0, o, 32);
            r1 += __shfl_xor(r1, o, 32);
            r2 += __shfl_xor(r2, o, 32);
            r3 += __shfl_xor(r3, o, 32);
        }
        const float total = ((r0 + r1) + r2) + r3;
        const float fac = rsqrtf(total / kHeadDim + a.eps);
        const float sc0 = x0 * fac, sc1 = x1 * fac, sc2 = x2 * fac, sc3 = x3 * fac;
        int page = mt.x >> 6;
        if (a.wrap > 0) page %= a.wrap;
        const unsigned pg = a.tables[static_cast<long long>(mt.y) * a.table_ld + page];
        const long long base = (static_cast<long long>(kvh) * a.count + pg) * (64 * kHeadDim);
        const int slot = mt.x & 63;
        a.kpool[base + kv_k_at(slot, lane)] = B(a.inv ? (sc0 * c0 - sc2 * s0) : sc0);
        a.kpool[base + kv_k_at(slot, lane + 32)] = B(a.inv ? (sc1 * c1 - sc3 * s1) : sc1);
        a.kpool[base + kv_k_at(slot, lane + 64)] = B(a.inv ? (sc2 * c0 + sc0 * s0) : sc2);
        a.kpool[base + kv_k_at(slot, lane + 96)] = B(a.inv ? (sc3 * c1 + sc1 * s1) : sc3);
        a.vpool[base + kv_v_at(slot, lane)] = a.v[at];
        a.vpool[base + kv_v_at(slot, lane + 32)] = a.v[at + 32];
        a.vpool[base + kv_v_at(slot, lane + 64)] = a.v[at + 64];
        a.vpool[base + kv_v_at(slot, lane + 96)] = a.v[at + 96];
    }
#else
    (void)a;
    __builtin_trap();
#endif
}

// Row-wise wave32 tf_mg_qk_kv_i8_wht for prefill (grid=(rows), 256 threads): in-wave WHT, bit-exact.
extern "C" __global__ void __launch_bounds__(kThreads) tf_mg_qk_kv_i8_wht_row(QkKvI8Args a) {
#if TF_DEVICE_WMMA_GFX12
    __shared__ float rc[64], rs[64];
    const int row = blockIdx.x, tid = threadIdx.x;
    const int wave = tid >> 5, lane = tid & 31;
    const int2 mt = a.meta[row];
    if (a.inv) {
        if (tid < 64) {
            const float f = static_cast<float>(mt.x) * a.inv[tid];
            rc[tid] = cosf(f);
            rs[tid] = sinf(f);
        }
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
        __builtin_amdgcn_s_barrier();
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
    }
    const float c0 = a.inv ? rc[lane] : 1.f, s0 = a.inv ? rs[lane] : 0.f;
    const float c1 = a.inv ? rc[lane + 32] : 1.f, s1 = a.inv ? rs[lane + 32] : 0.f;
    const long long qbase = static_cast<long long>(row) * 32 * kHeadDim;
#pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int h = wave + it * 8;
        const long long at = qbase + h * kHeadDim + lane;
        const float x0 = float(a.q[at]), x1 = float(a.q[at + 32]);
        const float x2 = float(a.q[at + 64]), x3 = float(a.q[at + 96]);
        float r0 = x0 * x0, r1 = x1 * x1, r2 = x2 * x2, r3 = x3 * x3;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            r0 += __shfl_xor(r0, o, 32);
            r1 += __shfl_xor(r1, o, 32);
            r2 += __shfl_xor(r2, o, 32);
            r3 += __shfl_xor(r3, o, 32);
        }
        const float total = ((r0 + r1) + r2) + r3;
        const float inv_rms = rsqrtf(total / kHeadDim + a.eps);
        float o0 = (x0 * inv_rms) * a.qk_scale, o1 = (x1 * inv_rms) * a.qk_scale;
        float o2 = (x2 * inv_rms) * a.qk_scale, o3 = (x3 * inv_rms) * a.qk_scale;
        if (a.inv) {
            const float t0 = o0 * c0 - o2 * s0, t2 = o2 * c0 + o0 * s0;
            const float t1 = o1 * c1 - o3 * s1, t3 = o3 * c1 + o1 * s1;
            o0 = t0;
            o1 = t1;
            o2 = t2;
            o3 = t3;
        }
        fwht128_w32(o0, o1, o2, o3, lane);
        a.q_out[at] = B(o0);
        a.q_out[at + 32] = B(o1);
        a.q_out[at + 64] = B(o2);
        a.q_out[at + 96] = B(o3);
    }
    if (wave < 2) {
        const int kvh = wave;
        const long long at = static_cast<long long>(row) * kKvHeads * kHeadDim + kvh * kHeadDim + lane;
        const float x0 = float(a.k[at]), x1 = float(a.k[at + 32]);
        const float x2 = float(a.k[at + 64]), x3 = float(a.k[at + 96]);
        float r0 = x0 * x0, r1 = x1 * x1, r2 = x2 * x2, r3 = x3 * x3;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            r0 += __shfl_xor(r0, o, 32);
            r1 += __shfl_xor(r1, o, 32);
            r2 += __shfl_xor(r2, o, 32);
            r3 += __shfl_xor(r3, o, 32);
        }
        const float total = ((r0 + r1) + r2) + r3;
        const float fac = rsqrtf(total / kHeadDim + a.eps);
        float o0 = x0 * fac, o1 = x1 * fac, o2 = x2 * fac, o3 = x3 * fac;
        if (a.inv) {
            const float t0 = o0 * c0 - o2 * s0, t2 = o2 * c0 + o0 * s0;
            const float t1 = o1 * c1 - o3 * s1, t3 = o3 * c1 + o1 * s1;
            o0 = t0;
            o1 = t1;
            o2 = t2;
            o3 = t3;
        }
        fwht128_w32(o0, o1, o2, o3, lane);
        int page = mt.x >> 6;
        if (a.wrap > 0) page %= a.wrap;
        const unsigned pg = a.tables[static_cast<long long>(mt.y) * a.table_ld + page];
        const long long base = (static_cast<long long>(kvh) * a.count + pg) * (64 * kHeadDim);
        const int slot = mt.x & 63;
        const float kamax = amax_w32(o0, o1, o2, o3);
        const float kinv = kamax > 0.f ? 127.f / kamax : 0.f;
        const auto q8 = [](float v) { return static_cast<int8_t>(static_cast<int>(rintf(fminf(fmaxf(v, -127.f), 127.f)))); };
        a.kpool[base + kv_k_at(slot, lane)] = q8(o0 * kinv);
        a.kpool[base + kv_k_at(slot, lane + 32)] = q8(o1 * kinv);
        a.kpool[base + kv_k_at(slot, lane + 64)] = q8(o2 * kinv);
        a.kpool[base + kv_k_at(slot, lane + 96)] = q8(o3 * kinv);
        if (lane == 0) a.kscale[base / kHeadDim + slot] = kamax / 127.f;

        float v0 = float(a.v[at]), v1 = float(a.v[at + 32]);
        float v2 = float(a.v[at + 64]), v3 = float(a.v[at + 96]);
        fwht128_w32(v0, v1, v2, v3, lane);
        const float vamax = amax_w32(v0, v1, v2, v3);
        const float vinv = vamax > 0.f ? 127.f / vamax : 0.f;
        a.vpool[base + kv_v_at(slot, lane)] = q8(v0 * vinv);
        a.vpool[base + kv_v_at(slot, lane + 32)] = q8(v1 * vinv);
        a.vpool[base + kv_v_at(slot, lane + 64)] = q8(v2 * vinv);
        a.vpool[base + kv_v_at(slot, lane + 96)] = q8(v3 * vinv);
        if (lane == 0) a.vscale[base / kHeadDim + slot] = vamax / 127.f;
    }
#else
    (void)a;
    __builtin_trap();
#endif
}
