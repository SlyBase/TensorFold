#pragma once

// Copy-free, branch-free EXL3 dot2 tile runners over LDS activations for multi-row MoE verify (M = 2..16).

#include "decode.hpp"

namespace tf_exl3 {

// Dot2 accumulation of 1 decoded EXL3 tile (p[0..3]) across RM members held in xlo/xhi registers.
template <int RM>
__device__ __forceinline__ void acc_tile_rm(const uint32_t (&p)[4], const uint32_t (&xlo)[RM],
                                            const uint32_t (&xhi)[RM], float (&a0)[RM], float (&a1)[RM]) {
#pragma unroll
    for (int m = 0; m < RM; ++m) {
        a0[m] = dot2(p[0], xlo[m], a0[m]);
        a0[m] = dot2(p[1], xhi[m], a0[m]);
        a1[m] = dot2(p[2], xlo[m], a1[m]);
        a1[m] = dot2(p[3], xhi[m], a1[m]);
    }
}

// Load RM fp16 activation pairs (lo, hi) from LDS sh_x32 at k-step xoff using 1 ds_load_2addr_b32 per member.
template <int RM>
__device__ __forceinline__ void load_x_lds(const uint32_t* sh_x32, const int (&roff)[RM], int xoff,
                                           uint32_t (&xlo)[RM], uint32_t (&xhi)[RM]) {
#pragma unroll
    for (int m = 0; m < RM; ++m) {
        const int at = roff[m] + xoff;
        xlo[m] = sh_x32[at];
        xhi[m] = sh_x32[at + 4];
    }
}

// Compute strip base and K-step stride for one wave column group t0.
template <int K2>
__device__ __forceinline__ const uint32_t* tile_strip_base(const uint32_t* T, int K, int N, int strips, int nb, int t0,
                                                           int kt0, long long& stride_k) {
    constexpr int TW = 4 * K2;
    stride_k = strips ? (8LL * TW) : ((long long)(N >> 4) * TW);
    const long long stride_nb = strips ? ((long long)(K >> 4) * 8LL * TW) : (8LL * TW);
    return T + (long long)nb * stride_nb + (long long)kt0 * stride_k + (long long)t0 * TW;
}

// Depth-2 branch-free RawTile ring for K2 in {8, 10, 16}: refills a step ahead of each step it sums.
template <int K2, int NT>
struct VerifyRingN {
    RawTile<K2> r[2][NT];
    const uint32_t* strip;
    long long stride_k;

    __device__ __forceinline__ void start(const uint32_t* T, int K, int N, int strips, int nb, int t0, int kt0,
                                          int per_wave, int lane) {
        strip = tile_strip_base<K2>(T, K, N, strips, nb, t0, kt0, stride_k);
        if (per_wave <= 0) return;
        const uint32_t* s1 = (per_wave > 1) ? (strip + stride_k) : strip;
#pragma unroll
        for (int t = 0; t < NT; ++t) r[0][t].fetch(strip + t * 4 * K2, lane);
#pragma unroll
        for (int t = 0; t < NT; ++t) r[1][t].fetch(s1 + t * 4 * K2, lane);
    }

    template <int RM>
    __device__ __forceinline__ void finish(int kt0, int kt_lds_start, int per_wave, const uint32_t* sh_x32,
                                           int stride_u32, int nmem, int lane, float (&acc0)[NT][RM],
                                           float (&acc1)[NT][RM]) {
#pragma unroll
        for (int t = 0; t < NT; ++t)
#pragma unroll
            for (int m = 0; m < RM; ++m) {
                acc0[t][m] = 0.f;
                acc1[t][m] = 0.f;
            }
        if (per_wave <= 0) return;
        int roff[RM];
#pragma unroll
        for (int m = 0; m < RM; ++m) roff[m] = __builtin_amdgcn_readfirstlane(((m < nmem) ? m : 0) * stride_u32);
        const int xbase = (kt0 - kt_lds_start) * 8 + (lane & 3);
        const int last = per_wave - 1;

        auto step_refill = [&](int slot, int j, int next_j) {
            const uint32_t* np = strip + (long long)next_j * stride_k;
            if constexpr (NT == 2 && RM > 8) {
                uint32_t p0[4], p1[4];
                r[slot][0].decode(lane, p0);
                r[slot][0].fetch(np, lane);
                r[slot][1].decode(lane, p1);
                r[slot][1].fetch(np + 4 * K2, lane);
                const int xoff = xbase + j * 8;
#pragma unroll
                for (int m = 0; m < RM; ++m) {
                    const int at = roff[m] + xoff;
                    const uint32_t xl = sh_x32[at], xh = sh_x32[at + 4];
                    acc0[0][m] = dot2(p0[0], xl, acc0[0][m]);
                    acc0[0][m] = dot2(p0[1], xh, acc0[0][m]);
                    acc1[0][m] = dot2(p0[2], xl, acc1[0][m]);
                    acc1[0][m] = dot2(p0[3], xh, acc1[0][m]);
                    acc0[1][m] = dot2(p1[0], xl, acc0[1][m]);
                    acc0[1][m] = dot2(p1[1], xh, acc0[1][m]);
                    acc1[1][m] = dot2(p1[2], xl, acc1[1][m]);
                    acc1[1][m] = dot2(p1[3], xh, acc1[1][m]);
                }
            } else {
                uint32_t xlo[RM], xhi[RM];
                load_x_lds<RM>(sh_x32, roff, xbase + j * 8, xlo, xhi);
#pragma unroll
                for (int t = 0; t < NT; ++t) {
                    uint32_t p[4];
                    r[slot][t].decode(lane, p);
                    r[slot][t].fetch(np + t * 4 * K2, lane);
                    acc_tile_rm<RM>(p, xlo, xhi, acc0[t], acc1[t]);
                }
            }
        };

        int j0 = 0;
        for (; j0 + 1 < per_wave; j0 += 2) {
            __builtin_amdgcn_wave_barrier();
            step_refill(0, j0, (j0 + 2 < per_wave) ? (j0 + 2) : last);
            __builtin_amdgcn_wave_barrier();
            step_refill(1, j0 + 1, (j0 + 3 < per_wave) ? (j0 + 3) : last);
        }
        if (j0 < per_wave) {
            uint32_t xlo[RM], xhi[RM];
            if constexpr (NT == 2 && RM > 8) {
                uint32_t p0[4], p1[4];
                r[0][0].decode(lane, p0);
                r[0][1].decode(lane, p1);
                const int xoff = xbase + j0 * 8;
#pragma unroll
                for (int m = 0; m < RM; ++m) {
                    const int at = roff[m] + xoff;
                    const uint32_t xl = sh_x32[at], xh = sh_x32[at + 4];
                    acc0[0][m] = dot2(p0[0], xl, acc0[0][m]);
                    acc0[0][m] = dot2(p0[1], xh, acc0[0][m]);
                    acc1[0][m] = dot2(p0[2], xl, acc1[0][m]);
                    acc1[0][m] = dot2(p0[3], xh, acc1[0][m]);
                    acc0[1][m] = dot2(p1[0], xl, acc0[1][m]);
                    acc0[1][m] = dot2(p1[1], xh, acc0[1][m]);
                    acc1[1][m] = dot2(p1[2], xl, acc1[1][m]);
                    acc1[1][m] = dot2(p1[3], xh, acc1[1][m]);
                }
            } else {
                load_x_lds<RM>(sh_x32, roff, xbase + j0 * 8, xlo, xhi);
#pragma unroll
                for (int t = 0; t < NT; ++t) {
                    uint32_t p[4];
                    r[0][t].decode(lane, p);
                    acc_tile_rm<RM>(p, xlo, xhi, acc0[t], acc1[t]);
                }
            }
        }
#pragma unroll
        for (int t = 0; t < NT; ++t)
#pragma unroll
            for (int m = 0; m < RM; ++m) k_reduce4(acc0[t][m], acc1[t][m]);
    }
};

// Depth-2 branch-free Pair12Map ring for K2 = 12 (6 bpw shared expert): 128-bit coalesced loads, 0 copies.
template <int NT>
struct VerifyRing12 {
    static constexpr int NP = NT / 2;
    u32x4 r[2][NP];
    const uint32_t* strip;
    long long stride_k;
    Pair12Map pm;

    __device__ __forceinline__ explicit VerifyRing12(int lane) : pm(lane) {}

    __device__ __forceinline__ void start(const uint32_t* T, int K, int N, int strips, int nb, int t0, int kt0,
                                          int per_wave) {
        strip = tile_strip_base<12>(T, K, N, strips, nb, t0, kt0, stride_k);
        if (per_wave <= 0) return;
        const uint32_t* s1 = (per_wave > 1) ? (strip + stride_k) : strip;
#pragma unroll
        for (int pr = 0; pr < NP; ++pr) r[0][pr] = pm.fetch(strip + pr * 96);
#pragma unroll
        for (int pr = 0; pr < NP; ++pr) r[1][pr] = pm.fetch(s1 + pr * 96);
    }

    template <int RM>
    __device__ __forceinline__ void finish(int kt0, int kt_lds_start, int per_wave, const uint32_t* sh_x32,
                                           int stride_u32, int nmem, int lane, float (&acc0)[NT][RM],
                                           float (&acc1)[NT][RM]) {
#pragma unroll
        for (int t = 0; t < NT; ++t)
#pragma unroll
            for (int m = 0; m < RM; ++m) {
                acc0[t][m] = 0.f;
                acc1[t][m] = 0.f;
            }
        if (per_wave <= 0) return;
        int roff[RM];
#pragma unroll
        for (int m = 0; m < RM; ++m) roff[m] = __builtin_amdgcn_readfirstlane(((m < nmem) ? m : 0) * stride_u32);
        const int xbase = (kt0 - kt_lds_start) * 8 + (lane & 3);
        const int last = per_wave - 1;

        auto step_refill = [&](int slot, int j, int next_j) {
            const uint32_t* np = strip + (long long)next_j * stride_k;
            if constexpr (NP == 1 && RM > 8) {
                const u32x4 q = r[slot][0];
                uint32_t p0[4], p1[4];
                pm.decode<0>(q, p0);
                pm.decode<1>(q, p1);
                r[slot][0] = pm.fetch(np);
                const int xoff = xbase + j * 8;
#pragma unroll
                for (int m = 0; m < RM; ++m) {
                    const int at = roff[m] + xoff;
                    const uint32_t xl = sh_x32[at], xh = sh_x32[at + 4];
                    acc0[0][m] = dot2(p0[0], xl, acc0[0][m]);
                    acc0[0][m] = dot2(p0[1], xh, acc0[0][m]);
                    acc1[0][m] = dot2(p0[2], xl, acc1[0][m]);
                    acc1[0][m] = dot2(p0[3], xh, acc1[0][m]);
                    acc0[1][m] = dot2(p1[0], xl, acc0[1][m]);
                    acc0[1][m] = dot2(p1[1], xh, acc0[1][m]);
                    acc1[1][m] = dot2(p1[2], xl, acc1[1][m]);
                    acc1[1][m] = dot2(p1[3], xh, acc1[1][m]);
                }
            } else {
                uint32_t xlo[RM], xhi[RM];
                load_x_lds<RM>(sh_x32, roff, xbase + j * 8, xlo, xhi);
#pragma unroll
                for (int pr = 0; pr < NP; ++pr) {
                    const u32x4 q = r[slot][pr];
                    r[slot][pr] = pm.fetch(np + pr * 96);
                    uint32_t p[4];
                    pm.decode<0>(q, p);
                    acc_tile_rm<RM>(p, xlo, xhi, acc0[2 * pr], acc1[2 * pr]);
                    pm.decode<1>(q, p);
                    acc_tile_rm<RM>(p, xlo, xhi, acc0[2 * pr + 1], acc1[2 * pr + 1]);
                }
            }
        };

        int j0 = 0;
        for (; j0 + 1 < per_wave; j0 += 2) {
            __builtin_amdgcn_wave_barrier();
            step_refill(0, j0, (j0 + 2 < per_wave) ? (j0 + 2) : last);
            __builtin_amdgcn_wave_barrier();
            step_refill(1, j0 + 1, (j0 + 3 < per_wave) ? (j0 + 3) : last);
        }
        if (j0 < per_wave) {
            if constexpr (NP == 1 && RM > 8) {
                const u32x4 q = r[0][0];
                uint32_t p0[4], p1[4];
                pm.decode<0>(q, p0);
                pm.decode<1>(q, p1);
                const int xoff = xbase + j0 * 8;
#pragma unroll
                for (int m = 0; m < RM; ++m) {
                    const int at = roff[m] + xoff;
                    const uint32_t xl = sh_x32[at], xh = sh_x32[at + 4];
                    acc0[0][m] = dot2(p0[0], xl, acc0[0][m]);
                    acc0[0][m] = dot2(p0[1], xh, acc0[0][m]);
                    acc1[0][m] = dot2(p0[2], xl, acc1[0][m]);
                    acc1[0][m] = dot2(p0[3], xh, acc1[0][m]);
                    acc0[1][m] = dot2(p1[0], xl, acc0[1][m]);
                    acc0[1][m] = dot2(p1[1], xh, acc0[1][m]);
                    acc1[1][m] = dot2(p1[2], xl, acc1[1][m]);
                    acc1[1][m] = dot2(p1[3], xh, acc1[1][m]);
                }
            } else {
                uint32_t xlo[RM], xhi[RM];
                load_x_lds<RM>(sh_x32, roff, xbase + j0 * 8, xlo, xhi);
#pragma unroll
                for (int pr = 0; pr < NP; ++pr) {
                    const u32x4 q = r[0][pr];
                    uint32_t p[4];
                    pm.decode<0>(q, p);
                    acc_tile_rm<RM>(p, xlo, xhi, acc0[2 * pr], acc1[2 * pr]);
                    pm.decode<1>(q, p);
                    acc_tile_rm<RM>(p, xlo, xhi, acc0[2 * pr + 1], acc1[2 * pr + 1]);
                }
            }
        }
#pragma unroll
        for (int t = 0; t < NT; ++t)
#pragma unroll
            for (int m = 0; m < RM; ++m) k_reduce4(acc0[t][m], acc1[t][m]);
    }
};

// Rolling-refill branch-free pass for rare widths (K2 in {4, 6, 10, 16}): 1x tile VGPRs, 0 copies, 1x stream.
template <int K2, int NT, int RM>
__device__ __forceinline__ void verify_roll_tiles(const uint32_t* T, int K, int N, int strips, int nb, int t0, int kt0,
                                                  int kt_lds_start, int per_wave, const uint32_t* sh_x32,
                                                  int stride_u32, int nmem, int lane, float (&acc0)[NT][RM],
                                                  float (&acc1)[NT][RM]) {
    constexpr int TW = 4 * K2;
    long long stride_k;
    const uint32_t* strip = tile_strip_base<K2>(T, K, N, strips, nb, t0, kt0, stride_k);
#pragma unroll
    for (int t = 0; t < NT; ++t)
#pragma unroll
        for (int m = 0; m < RM; ++m) {
            acc0[t][m] = 0.f;
            acc1[t][m] = 0.f;
        }
    if (per_wave <= 0) return;

    RawTile<K2> pf[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) pf[t].fetch(strip + t * TW, lane);

    int roff[RM];
#pragma unroll
    for (int m = 0; m < RM; ++m) roff[m] = __builtin_amdgcn_readfirstlane(((m < nmem) ? m : 0) * stride_u32);
    const int xbase = (kt0 - kt_lds_start) * 8 + (lane & 3);
    const int last = per_wave - 1;

    for (int j = 0; j < per_wave; ++j) {
        const uint32_t* np = strip + (long long)((j + 1 < per_wave) ? (j + 1) : last) * stride_k;
        if constexpr (NT == 2 && RM > 8) {
            uint32_t p0[4], p1[4];
            pf[0].decode(lane, p0);
            pf[0].fetch(np, lane);
            pf[1].decode(lane, p1);
            pf[1].fetch(np + TW, lane);
            const int xoff = xbase + j * 8;
#pragma unroll
            for (int m = 0; m < RM; ++m) {
                const int at = roff[m] + xoff;
                const uint32_t xl = sh_x32[at], xh = sh_x32[at + 4];
                acc0[0][m] = dot2(p0[0], xl, acc0[0][m]);
                acc0[0][m] = dot2(p0[1], xh, acc0[0][m]);
                acc1[0][m] = dot2(p0[2], xl, acc1[0][m]);
                acc1[0][m] = dot2(p0[3], xh, acc1[0][m]);
                acc0[1][m] = dot2(p1[0], xl, acc0[1][m]);
                acc0[1][m] = dot2(p1[1], xh, acc0[1][m]);
                acc1[1][m] = dot2(p1[2], xl, acc1[1][m]);
                acc1[1][m] = dot2(p1[3], xh, acc1[1][m]);
            }
        } else {
            uint32_t xlo[RM], xhi[RM];
            load_x_lds<RM>(sh_x32, roff, xbase + j * 8, xlo, xhi);
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                uint32_t p[4];
                pf[t].decode(lane, p);
                pf[t].fetch(np + t * TW, lane);
                acc_tile_rm<RM>(p, xlo, xhi, acc0[t], acc1[t]);
            }
        }
    }
#pragma unroll
    for (int t = 0; t < NT; ++t)
#pragma unroll
        for (int m = 0; m < RM; ++m) k_reduce4(acc0[t][m], acc1[t][m]);
}

template <int NT, int RM>
__device__ __forceinline__ bool verify_roll_dispatch(int k2, const uint32_t* T, int K, int N, int strips, int nb,
                                                     int t0, int kt0, int kt_lds_start, int per_wave,
                                                     const uint32_t* sh_x32, int stride_u32, int nmem, int lane,
                                                     float (&acc0)[NT][RM], float (&acc1)[NT][RM]) {
    switch (k2) {
        case 4:
            verify_roll_tiles<4, NT, RM>(T, K, N, strips, nb, t0, kt0, kt_lds_start, per_wave, sh_x32, stride_u32, nmem,
                                         lane, acc0, acc1);
            return true;
        case 6:
            verify_roll_tiles<6, NT, RM>(T, K, N, strips, nb, t0, kt0, kt_lds_start, per_wave, sh_x32, stride_u32, nmem,
                                         lane, acc0, acc1);
            return true;
        case 10:
            verify_roll_tiles<10, NT, RM>(T, K, N, strips, nb, t0, kt0, kt_lds_start, per_wave, sh_x32, stride_u32,
                                          nmem, lane, acc0, acc1);
            return true;
        case 16:
            verify_roll_tiles<16, NT, RM>(T, K, N, strips, nb, t0, kt0, kt_lds_start, per_wave, sh_x32, stride_u32,
                                          nmem, lane, acc0, acc1);
            return true;
        default:
            return false;
    }
}

}  // namespace tf_exl3
