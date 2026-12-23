// Opt-in lossy prefill over the FP8 cache with FP8 products: S^T = K Q^T and O^T = V^T P^T on v_wmma_f32_16x16x16_fp8_fp8.
// Q is e4m3 at 448 / absmax a row and head, its scale folded into the softmax scale; K and V are the cache's bytes with
// their per-key scales (K's on the scores, V's on P). P times V's scale goes to e4m3 lifted by a power of two 2^c with
// c chosen a tile so the tile's largest V scale times 2^c is at most 448; o and l carry 2^c, the softmax stays fp32.
#pragma once

#include "muse_glimmer/attention.hpp"

namespace mg_attn {

// The served f8mm arithmetic; the drop_p_scale control feeds P to e4m3 without the power-of-two lift.
struct ExactF8 : Exact {
    static constexpr bool drop_p_scale = false;
};

#if TF_DEVICE_WMMA_GFX12

typedef int i32x2 __attribute__((ext_vector_type(2)));

__device__ __forceinline__ f32x8 mma8(uint2 a, uint2 b, f32x8 c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(__builtin_bit_cast(i32x2, a), __builtin_bit_cast(i32x2, b), c);
}

// Eight floats within +-448 as e4m3 bytes (element i at byte i), to nearest even.
__device__ __forceinline__ uint2 to_fp8(const f32x8& y) {
    int lo = __builtin_amdgcn_cvt_pk_fp8_f32(y[0], y[1], 0, false);
    lo = __builtin_amdgcn_cvt_pk_fp8_f32(y[2], y[3], lo, true);
    int hi = __builtin_amdgcn_cvt_pk_fp8_f32(y[4], y[5], 0, false);
    hi = __builtin_amdgcn_cvt_pk_fp8_f32(y[6], y[7], hi, true);
    return uint2{static_cast<unsigned>(lo), static_cast<unsigned>(hi)};
}

// log2 of the largest power of two c with vmax * c <= 448, within +-64; 0 for a zero, NaN or infinite vmax.
__device__ __forceinline__ float p_log2(float vmax) {
    if (!(vmax > 0.f && vmax < INFINITY)) return 0.f;
    const unsigned u = __float_as_uint(vmax);
    const int c = 8 - (static_cast<int>(u >> 23) - 127) - ((u & 0x7fffffu) > 0x600000u ? 1 : 0);
    return static_cast<float>(c < -64 ? -64 : c > 64 ? 64 : c);
}

// The row's 16 heads of KV head kvh as e4m3 at 448 / absmax a head, kv_write_fp8's steps; returns the lane's head's
// absmax / 448, or 1 for a zero head.
__device__ __forceinline__ float load_q8(const __bf16* q, int q_ld, int row, int kvh, uint2 (&qf)[8]) {
    bf16x8 x[8];
    load_q(q, q_ld, row, kvh, x);
    float amax = 0.f;
#pragma unroll
    for (int s = 0; s < 8; ++s)
#pragma unroll
        for (int i = 0; i < 8; ++i) amax = fmaxf(amax, fabsf(static_cast<float>(x[s][i])));
    amax = fmaxf(amax, swap16(amax));
    const float inv = amax > 0.f ? 448.f / amax : 0.f;
#pragma unroll
    for (int s = 0; s < 8; ++s) {
        f32x8 y;
#pragma unroll
        for (int i = 0; i < 8; ++i) y[i] = fminf(fmaxf(static_cast<float>(x[s][i]) * inv, -448.f), 448.f);
        qf[s] = to_fp8(y);
    }
    return amax > 0.f ? amax / 448.f : 1.f;
}

// An FP8 K page's bytes into LDS as stored (512 16-byte pieces), its key scales as sS[k 64 | v 64] and p_log2 of the
// page's largest V scale at sS[128].
template <int T>
struct StageF8 {
    static_assert(512 % T == 0);
    static constexpr int KC = 512 / T;
    u32x4 rk[KC], rs;
    __device__ __forceinline__ void fetch(const __bf16* kpool, const float* ks, const float* vs, long long base) {
        const u32x4* kp = reinterpret_cast<const u32x4*>(reinterpret_cast<const uint8_t*>(kpool) + base);
#pragma unroll
        for (int i = 0; i < KC; ++i) rk[i] = kp[threadIdx.x + i * T];
        const int e = threadIdx.x & 31;
        if (threadIdx.x < 32) rs = reinterpret_cast<const u32x4*>((e < 16 ? ks : vs) + base / kD)[e & 15];
    }
    __device__ __forceinline__ void stash(u32x4* sK, float* sS) const {
#pragma unroll
        for (int i = 0; i < KC; ++i) sK[threadIdx.x + i * T] = rk[i];
        if (threadIdx.x < 32) {
            reinterpret_cast<u32x4*>(sS)[threadIdx.x] = rs;
            float vm = fmaxf(fmaxf(__uint_as_float(rs.x), __uint_as_float(rs.y)), fmaxf(__uint_as_float(rs.z), __uint_as_float(rs.w)));
#pragma unroll
            for (int msk = 1; msk < 16; msk <<= 1) vm = fmaxf(vm, __shfl_xor(vm, msk, 16));
            if (threadIdx.x == 16) sS[128] = p_log2(vm);
        }
    }
};

// One 64-key tile at k0 for a row at P seeing [lo, P]; m in raw score units, o and l at 2^lc. A full tile takes the
// page's staged lift, a partial one the lift of its visible keys alone, so a row's bits never depend on its block.
template <bool PART, class F, class KF, class VF>
__device__ __forceinline__ void tile8_step(const uint2 (&qf)[8], f32x8 (&o)[8], float& m, float& l, float& lc, int k0, int lo,
                                           int P, float sl, const float* ss, KF kf, VF vf) {
    const int hi = (threadIdx.x & 31) >> 4;
    const auto vsc = [&](int b) { return *reinterpret_cast<const f32x8*>(ss + 64 + 16 * b + 8 * hi); };
    uint2 vc[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) vc[j] = vf(0, j);
    __builtin_amdgcn_sched_barrier(0);
    f32x8 s[4];
#pragma unroll
    for (int b = 0; b < 4; ++b) s[b] = f32x8{};
#pragma unroll
    for (int st = 0; st < 8; ++st)
#pragma unroll
        for (int b = 0; b < 4; ++b) s[b] = mma8(kf(b, st), qf[st], s[b]);
#pragma unroll
    for (int st = 0; st < 8; ++st) {
        __builtin_amdgcn_sched_group_barrier(kDs, 4, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
    }
#pragma unroll
    for (int b = 0; b < 4; ++b) s[b] *= *reinterpret_cast<const f32x8*>(ss + 16 * b + 8 * hi);
    float lct = F::drop_p_scale ? 0.f : ss[128];
    if constexpr (PART) {
        float vmax = 0.f;
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            const f32x8 vs = vsc(b);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int key = k0 + 16 * b + 8 * hi + i;
                if (key < lo || key > P) s[b][i] = -INFINITY;
                else vmax = fmaxf(vmax, vs[i]);
            }
        }
        if constexpr (!F::drop_p_scale) lct = p_log2(fmaxf(vmax, swap16(vmax)));
    }
    float tm = -INFINITY;
#pragma unroll
    for (int b = 0; b < 4; ++b)
#pragma unroll
        for (int i = 0; i < 8; ++i) tm = fmaxf(tm, s[b][i]);
    tm = fmaxf(tm, swap16(tm));
    const float mn = fmaxf(m, tm);
    const float msub = mn == -INFINITY ? 0.f : mn * sl;
    const float alpha = __builtin_amdgcn_exp2f(m * sl - msub + (lct - lc));
    const float psub = msub - lct;
    float ls = 0.f;
#pragma unroll
    for (int b = 0; b < 4; ++b)
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            s[b][i] = __builtin_amdgcn_exp2f(fmaf(s[b][i], sl, -psub));
            ls += s[b][i];
        }
    l = fmaf(l, alpha, ls);
    m = mn;
    lc = lct;
    if (__builtin_amdgcn_ballot_w32(alpha != 1.f)) {
#pragma unroll
        for (int j = 0; j < 8; ++j) o[j] *= alpha;
    }
#pragma unroll
    for (int b = 0; b < 4; ++b) {
        f32x8 pv = s[b] * vsc(b);
        unsigned mlo = ~0u, mhi = ~0u;
        if constexpr (PART) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int key = k0 + 16 * b + 8 * hi + i;
                if (key < lo || key > P) {
                    pv[i] = 0.f;  // an unwritten key's scale may be NaN
                    if constexpr (!F::keep_masked_v) (i < 4 ? mlo : mhi) &= ~(0xffu << (8 * (i & 3)));
                }
            }
        }
        const uint2 pf = to_fp8(pv);
        uint2 vn[8];
        if (b < 3) {
#pragma unroll
            for (int j = 0; j < 8; ++j) vn[j] = vf(b + 1, j);
        }
        __builtin_amdgcn_sched_barrier(0);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            uint2 v = vc[j];
            if constexpr (PART) v = uint2{v.x & mlo, v.y & mhi};
            o[j] = mma8(v, pf, o[j]);
        }
        if (b < 3) {
#pragma unroll
            for (int j = 0; j < 8; ++j) vc[j] = vn[j];
        }
    }
}

// grid (ceil(rows / 8), 2), 256 threads over an FP8 cache: prefill's block shape, K bytes staged once for 8 rows.
template <class F>
__device__ __forceinline__ void prefill_f8mm(const PrefillArgs& a) {
    __shared__ u32x4 sK[2][512];
    __shared__ __attribute__((aligned(32))) float sS[2][132];
    constexpr int W = kPrefillWaves;
    const int kvh = blockIdx.y;
    const int r0 = (gridDim.x - 1 - blockIdx.x) * W;
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = r0 + wave;
    const bool live = row < a.rows;
    const int rr = live ? row : a.rows - 1;
    const int p0 = a.p0_dev ? *a.p0_dev : a.p0;
    const int P = p0 + rr, lo = row_lo(P, a.window), tl = last_tile<F>(P);
    const int last = min(r0 + W, a.rows) - 1;
    const int t0 = row_lo(p0 + r0, a.window) >> 6, t1 = (p0 + last) >> 6;
    uint2 qf[8];
    const float sl = a.scale_log2 * load_q8(a.q, a.q_ld, rr, kvh, qf);
    f32x8 o[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) o[j] = f32x8{};
    float m = -INFINITY, l = 0.f, lc = 0.f;
    StageF8<W * 32> st;
    long long base = page_base(page_of(a.table, a.wrap, t0 * 64), a.count, kvh);
    st.fetch(a.kpool, a.kscale, a.vscale, base);
    st.stash(sK[0], sS[0]);
    __syncthreads();
    int buf = 0;
    for (int t = t0; t <= t1; ++t) {
        const long long vbase = base;
        const bool has_next = t < t1;
        if (has_next) {
            base = page_base(page_of(a.table, a.wrap, (t + 1) * 64), a.count, kvh);
            st.fetch(a.kpool, a.kscale, a.vscale, base);
        }
        const int k0 = t * 64;
        if (live && k0 + 63 >= lo && t <= tl) {
            const uint2* k2 = reinterpret_cast<const uint2*>(sK[buf]);
            const auto kf = [&](int b, int s) { return k2[(8 * b + s) * 32 + lane]; };
            const auto vf = [&](int b, int j) { return page_frag<CacheFmt::Fp8>(a.vpool, vbase, 4 * j + b); };
            if (k0 >= lo && k0 + 63 <= P) tile8_step<false, F>(qf, o, m, l, lc, k0, lo, P, sl, sS[buf], kf, vf);
            else tile8_step<true, F>(qf, o, m, l, lc, k0, lo, P, sl, sS[buf], kf, vf);
        }
        if (has_next) {
            st.stash(sK[buf ^ 1], sS[buf ^ 1]);
            __syncthreads();
        }
        buf ^= 1;
    }
    if (live) store_row(a.out, a.o_ld, a.gate, a.g_ld, row, kvh, o, l);
}

#endif  // TF_DEVICE_WMMA_GFX12

}  // namespace mg_attn
