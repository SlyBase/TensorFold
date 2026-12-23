// Prefill over the WHT-128 INT8 cache with INT8 products: S^T = K Q^T and O^T = V^T P^T on v_wmma_i32_16x16x16_iu8.
// Q is int16 at 127 * 256 / absmax a row and head, q = 256 * hi + lo in signed bytes. The high bytes score every tile;
// a tile whose weights then hold a sixteenth of any of the row's 16 heads' sums so far is scored again with both, in
// one int32 sum. That rests on the row's own keys alone, so a row's bits never depend on its block or its chunk.
// K and V are the cache's codes with their per-key scales (K's on the scores, V's on P). P times V's scale goes to
// uint8 at 255 / its largest value among the row's visible keys of the tile; a tile's products sum exactly, then add
// to o in fp32.
// The weights are exp2 of the scores as they are, no running max: QK norm holds |score| near 63 bits, far inside fp32.
#pragma once

#include "muse_glimmer/attention.hpp"

namespace mg_attn {

// The served i8mm arithmetic; the contract's controls each break one piece.
struct ExactI8 : Exact {
    static constexpr bool signed_p = false;       // P's codes read as int8, so weights past 127 turn negative
    static constexpr bool drop_q_low = false;     // Q's low bytes left out, an int8 Q
    static constexpr bool high_unscaled = false;  // a tile scored on Q's high bytes alone reads them as low ones
    static constexpr bool count_twice = false;    // a tile scored again keeps its first weights in the row's sum
    static constexpr bool keep_masked_p = false;  // a masked key's scale reaches P's range (0 x NaN leaks)
};

#if TF_DEVICE_WMMA_GFX12

typedef int i32x2v __attribute__((ext_vector_type(2)));
typedef int i32x8 __attribute__((ext_vector_type(8)));
typedef float f32x2 __attribute__((ext_vector_type(2)));

template <bool SB>
__device__ __forceinline__ i32x8 mmai(uint2 a, uint2 b, i32x8 c) {
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, __builtin_bit_cast(i32x2v, a), SB,
                                                            __builtin_bit_cast(i32x2v, b), c, false);
}

// Low bytes of eight words as eight bytes, element i at byte i.
__device__ __forceinline__ uint2 low_bytes(const unsigned (&w)[8]) {
    const unsigned a = __builtin_amdgcn_perm(w[1], w[0], 0x0c0c0400u) | __builtin_amdgcn_perm(w[3], w[2], 0x04000c0cu);
    const unsigned b = __builtin_amdgcn_perm(w[5], w[4], 0x0c0c0400u) | __builtin_amdgcn_perm(w[7], w[6], 0x04000c0cu);
    return uint2{a, b};
}

// round-to-nearest-even of a float within +-2^22, in the low bits of x + 1.5 * 2^23
constexpr float kRound = 12582912.f;
constexpr int kRoundBits = 0x4B400000;
constexpr float kLowFrom = 16.f;  // a tile under 1 / kLowFrom of every head's sum so far keeps its int8 Q scores

// x in two consecutive VGPRs the compiler keeps apart: elements i and i + 1 of a vector op can then issue together.
__device__ __forceinline__ f32x2 pair_of(float x) {
    f32x2 r{x, x};
    asm("" : "+v"(r));
    return r;
}

// The row's 16 heads of KV head kvh as int16 at 127 * 256 / absmax a head, in signed bytes q = 256 * hi + lo; returns
// the lane's head's absmax / (127 * 256).
__device__ __forceinline__ float load_q16(const __bf16* q, int q_ld, int row, int kvh, uint2 (&qf)[8], uint2 (&ql)[8]) {
    bf16x8 x[8];
    load_q(q, q_ld, row, kvh, x);
    float amax = 0.f;
#pragma unroll
    for (int s = 0; s < 8; ++s)
#pragma unroll
        for (int i = 0; i < 8; ++i) amax = __builtin_elementwise_maximum(amax, fabsf(static_cast<float>(x[s][i])));
    amax = __builtin_elementwise_maximum(amax, swap16(amax));
    const float inv = amax > 0.f ? 32512.f / amax : 0.f;
#pragma unroll
    for (int s = 0; s < 8; ++s) {
        unsigned y[8], z[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            z[i] = __float_as_uint(fmaf(static_cast<float>(x[s][i]), inv, kRound));
            y[i] = (z[i] + 128u) >> 8;
        }
        qf[s] = low_bytes(y);
        ql[s] = low_bytes(z);
    }
    return amax / 32512.f;
}

// An INT8 page's K and V bytes into LDS as stored, and its key scales as sS[k 64 | v 64].
template <int T>
struct StageI8 {
    static_assert(512 % T == 0);
    static constexpr int KC = 512 / T;
    u32x4 rk[KC], rv[KC], rs;
    __device__ __forceinline__ void fetch(const PrefillArgs& a, long long base) {
        const u32x4* kp = reinterpret_cast<const u32x4*>(reinterpret_cast<const uint8_t*>(a.kpool) + base);
#pragma unroll
        for (int i = 0; i < KC; ++i) rk[i] = kp[threadIdx.x + i * T];
        const u32x4* vp = reinterpret_cast<const u32x4*>(reinterpret_cast<const uint8_t*>(a.vpool) + base);
#pragma unroll
        for (int i = 0; i < KC; ++i) rv[i] = vp[threadIdx.x + i * T];
        const int e = threadIdx.x & 31;
        if (threadIdx.x < 32) rs = reinterpret_cast<const u32x4*>((e < 16 ? a.kscale : a.vscale) + base / kD)[e & 15];
    }
    __device__ __forceinline__ void stash(u32x4* sK, u32x4* sV, u32x4* sS) const {
#pragma unroll
        for (int i = 0; i < KC; ++i) sK[threadIdx.x + i * T] = rk[i];
#pragma unroll
        for (int i = 0; i < KC; ++i) sV[threadIdx.x + i * T] = rv[i];
        if (threadIdx.x < 32) sS[threadIdx.x] = rs;
    }
};

// Local-memory workgroup barrier for LDS page staging (avoids the global_inv of __syncthreads).
__device__ __forceinline__ void lds_sync() {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}

// One 64-key tile at k0 for a row at P seeing [lo, P]; P's scale comes from the row's visible keys alone, so a row's
// bits never depend on its block.
template <bool PART, class F>
__device__ __forceinline__ void tile_i8_step(const uint2 (&qf)[8], const uint2 (&ql)[8], f32x8 (&o)[8], float& l,
                                             int k0, int lo, int P, float sl_hi, LdsScale sf, const uint2* k2,
                                             const uint2* v2) {
    const int lane = threadIdx.x & 31, hi = lane >> 4;
    const auto kf = [&](int b, int st) { return k2[(8 * b + st) * 32 + lane]; };
    const auto seen = [&](int b, int i) {
        const int key = k0 + 16 * b + 8 * hi + i;
        return key >= lo && key <= P;
    };
    f32x8 s[4];  // P times V's scale
    float ls, pm;
    const auto weigh = [&](bool low) __attribute__((always_inline)) {
        i32x8 si[4];
#pragma unroll
        for (int b = 0; b < 4; ++b) si[b] = (!low) ? i32x8(kRoundBits) : i32x8{};
#pragma unroll
        for (int st = 0; st < 8; ++st)
#pragma unroll
            for (int b = 0; b < 4; ++b) si[b] = mmai<true>(kf(b, st), qf[st], si[b]);
        if (low) {
#pragma unroll
            for (int b = 0; b < 4; ++b) si[b] <<= 8;
#pragma unroll
            for (int st = 0; st < 8; ++st)
#pragma unroll
                for (int b = 0; b < 4; ++b)
                    si[b] = mmai<true>(kf(b, st), F::drop_q_low ? uint2{0u, 0u} : ql[st], si[b]);
        }
#pragma unroll
        for (int st = 0; st < (low ? 16 : 8); ++st) {
            __builtin_amdgcn_sched_group_barrier(kDs, 4, 0);
            __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        }
        __builtin_amdgcn_sched_barrier(0);
        const float sl_lo = F::high_unscaled ? sl_hi : sl_hi * (1.f / 256.f);
        const f32x2 sl2 = pair_of((!low) ? sl_hi : sl_lo);
        pm = 0.f;
        if (!low) {
#pragma unroll
            for (int b = 0; b < 4; ++b) s[b] = (__builtin_bit_cast(f32x8, si[b]) - kRound) * sf.k(b);
        } else {
#pragma unroll
            for (int b = 0; b < 4; ++b) s[b] = __builtin_convertvector(si[b], f32x8) * sf.k(b);
        }
#pragma unroll
        for (int b = 0; b < 4; ++b) {
#pragma unroll
            for (int i = 0; i < 8; ++i) s[b][i] = s[b][i] * sl2[i & 1];
#pragma unroll
            for (int i = 0; i < 8; ++i) s[b][i] = !PART || seen(b, i) ? __builtin_amdgcn_exp2f(s[b][i]) : 0.f;
        }
        float ls0 = 0.f, ls1 = 0.f;
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            const f32x8 vs = sf.v(b);
#pragma unroll
            for (int i = 0; i < 8; i += 2) {
                ls0 += s[b][i];
                ls1 += s[b][i + 1];
            }
#pragma unroll  // an unwritten key's scale may be NaN
            for (int i = 0; i < 8; ++i) s[b][i] = !PART || seen(b, i) || F::keep_masked_p ? s[b][i] * vs[i] : 0.f;
#pragma unroll
            for (int i = 0; i < 8; ++i) pm = __builtin_elementwise_maximum(pm, s[b][i]);
        }
        ls = ls0 + ls1;
    };
    weigh(false);
    const float now = ls + swap16(ls), before = l + swap16(l);
    if (__builtin_amdgcn_ballot_w32(now * kLowFrom >= before)) {
        if (F::count_twice) l += ls;
        weigh(true);
    }
    pm = __builtin_elementwise_maximum(pm, swap16(pm));
    l += ls;
    const float pinv = pm > 0.f ? 255.f * __builtin_amdgcn_rcpf(pm) : 0.f, ps = pm * (1.f / 255.f);
    const f32x2 pinv2 = pair_of(pinv), ps2 = pair_of(ps);
    uint2 pf[4];
#pragma unroll
    for (int b = 0; b < 4; ++b) {
        unsigned y[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) y[i] = __float_as_uint(fmaf(s[b][i], pinv2[i & 1], kRound));
        pf[b] = low_bytes(y);
    }
    i32x8 oi[8];  // |sum| < 2^22, so from kRound's bits it reads as the float kRound + sum
#pragma unroll
    for (int j = 0; j < 8; ++j) oi[j] = i32x8(kRoundBits);
    __builtin_amdgcn_sched_barrier(0);
    // Split base pointer keeps all 16 ds_load_2addr_b64 offsets in immediate range (j=4..7 don't split into two loads).
    const uint2* v2_lo = v2 + lane;
    const uint2* v2_hi = v2 + 16 * 32 + lane;
    const auto vf = [&](int b, int j) {
        return (j < 4) ? v2_lo[(4 * j + b) * 32] : v2_hi[(4 * (j - 4) + b) * 32];
    };
#pragma unroll
    for (int b = 0; b < 4; ++b)
#pragma unroll
        for (int j = 0; j < 8; ++j) oi[j] = mmai<F::signed_p>(vf(b, j), pf[b], oi[j]);
    // 8 ds_load_2addr (b=0,1), 8 wmma (b=0), interleave 8 ds_load_2addr (b=2,3) with 8 wmma (b=1), then 16 wmma (b=2,3).
    __builtin_amdgcn_sched_group_barrier(kDs, 8, 0);
    __builtin_amdgcn_sched_group_barrier(0x008, 8, 0);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        __builtin_amdgcn_sched_group_barrier(kDs, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 1, 0);
    }
    __builtin_amdgcn_sched_group_barrier(0x008, 16, 0);
    f32x8 xf[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) xf[j] = __builtin_bit_cast(f32x8, oi[j]) - kRound;
#pragma unroll
    for (int j = 0; j < 8; ++j)
#pragma unroll
        for (int i = 0; i < 8; ++i) o[j][i] = fmaf(xf[j][i], ps2[i & 1], o[j][i]);
}

// grid (ceil(rows / 8), 2), 256 threads over an INT8 cache: a wave a row, each page staged once for the block's 8 rows.
template <class F>
__device__ __forceinline__ void prefill_i8mm(const PrefillArgs& a) {
    __shared__ u32x4 sK[2][512];
    __shared__ u32x4 sV[2][512];
    __shared__ u32x4 sS[2][32];
    constexpr int W = kPrefillWaves;
    const int kvh = blockIdx.y;
    const int r0 = (gridDim.x - 1 - blockIdx.x) * W;  // longest rows first
    const int wave = threadIdx.x >> 5;
    const int row = r0 + wave;
    const bool live = row < a.rows;
    const int rr = live ? row : a.rows - 1;
    const int p0 = a.p0_dev ? *a.p0_dev : a.p0;
    const int P = p0 + rr, lo = row_lo(P, a.window), tl = last_tile<F>(P);
    const int last = min(r0 + W, a.rows) - 1;
    const int t0 = row_lo(p0 + r0, a.window) >> 6, t1 = (p0 + last) >> 6;
    uint2 qf[8], ql[8];
    const float sl = a.scale_log2 * load_q16(a.q, a.q_ld, rr, kvh, qf, ql);
    const float sl_hi = F::high_unscaled ? sl : sl * 256.f;
    f32x8 o[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) o[j] = f32x8{};
    float l = 0.f;
    StageI8<W * 32> st;
    long long base = page_base(page_of(a.table, a.wrap, t0 * 64), a.count, kvh);
    st.fetch(a, base);
    st.stash(sK[0], sV[0], sS[0]);
    lds_sync();
    int buf = 0;
    for (int t = t0; t <= t1; ++t) {
        const bool has_next = t < t1;
        if (has_next) {
            base = page_base(page_of(a.table, a.wrap, (t + 1) * 64), a.count, kvh);
            st.fetch(a, base);
        }
        const int k0 = t * 64;
        if (live && k0 + 63 >= lo && t <= tl) {
            const uint2* k2 = reinterpret_cast<const uint2*>(sK[buf]);
            const uint2* v2 = reinterpret_cast<const uint2*>(sV[buf]);
            const LdsScale sf{reinterpret_cast<const float*>(sS[buf])};
            if (k0 >= lo && k0 + 63 <= P) tile_i8_step<false, F>(qf, ql, o, l, k0, lo, P, sl_hi, sf, k2, v2);
            else tile_i8_step<true, F>(qf, ql, o, l, k0, lo, P, sl_hi, sf, k2, v2);
        }
        if (has_next) {
            st.stash(sK[buf ^ 1], sV[buf ^ 1], sS[buf ^ 1]);
            lds_sync();
        }
        buf ^= 1;
    }
    if (live) store_row<true>(a.out, a.o_ld, a.gate, a.g_ld, row, kvh, o, l);
}

#endif  // TF_DEVICE_WMMA_GFX12

}  // namespace mg_attn
