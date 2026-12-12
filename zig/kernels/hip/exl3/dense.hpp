#pragma once

// Dense and grouped low-M (M = 1..16+) EXL3 projections: zero-LDS WK-split (8-tile MLP + 8x xh reuse) and gfx12 WMMA.

#include "decode.hpp"

namespace tf_exl3 {

// Up to 4 projections sharing input x: their suh scales and rotated fp16 outputs (1 launch for a projection group).
struct Exl3RotGroupArgs {
    const void* x;
    const __half* suh[4];
    __half* xh[4];
    int x_kind;
    int K;
};

// Up to 4 projections of the same width K2 and K in one launch (e.g. GDN qkv+z, QSA q+k+v+idx, or Split-K out_proj).
struct Exl3GroupArgs {
    const __half* xh[4];
    const uint32_t* T[4];
    long long stride_k[4];
    long long stride_nb[4];
    const __half* svh[4];
    void* y[4];
    float* z[4];
    int N[4];
    int nb_prefix[5];
    int y_kind;
    int M;
    int K;
    int SK;
    int count;
};

__device__ __forceinline__ void rot_in_body(const void* x, int x_kind, const __half* suh, __half* xh, int K) {
    const int blk = blockIdx.x * 4 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (blk * 128 >= K) return;
    const long long k = blk * 128 + 4 * lane, at = (long long)blockIdx.y * K + k;
    float v[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] = load(x, x_kind, at + j) * __half2float(suh[k + j]);
    fwht128(v, lane);
#pragma unroll
    for (int j = 0; j < 4; ++j) xh[at + j] = __float2half_rn(opaque(v[j] * kHadScale));
}

// Compute contiguous wave K-tile range [kt0, kt0 + per_wave) inside a Split-K slice, handling kt_split % WK != 0.
__device__ __forceinline__ void split_wave_k(int kt_total, int SK, int split, int WK, int wave, int& kt0,
                                             int& per_wave) {
    const int kt_split = kt_total / SK;
    const int base = kt_split / WK;
    const int rem = kt_split % WK;
    per_wave = base + (wave < rem ? 1 : 0);
    kt0 = split * kt_split + wave * base + min(wave, rem);
}

// Zero-LDS WK-split pass over RM rows [m0, m0 + R): each wave walks all 8 tiles (128 cols) for 8-tile MLP and 8x xh reuse.
template <int K2, int WK, int RM, bool SPLIT_K>
__device__ __forceinline__ void wk_pass(const __half* xh_, const uint32_t* T, long long stride_k, long long stride_nb,
                                        const __half* svh, void* y, float* z, int y_kind, int m0, int R, int M, int K,
                                        int N, int nb, int split, int SK, float* red, int red_rows) {
    constexpr int TW = 4 * K2;
    const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5), lane = threadIdx.x & 31;
    const int t4 = lane & 3;
    int kt0, per_wave;
    split_wave_k(K >> 4, SPLIT_K ? SK : 1, SPLIT_K ? split : 0, WK, wave, kt0, per_wave);
    const uint32_t* strip = T + (long long)nb * stride_nb + (long long)kt0 * stride_k;
    const uint32_t* xh32 = reinterpret_cast<const uint32_t*>(xh_);
    const int k_u32 = K >> 1;

    float acc0[8][RM], acc1[8][RM];
#pragma unroll
    for (int t = 0; t < 8; ++t)
#pragma unroll
        for (int r = 0; r < RM; ++r) {
            acc0[t][r] = 0.f;
            acc1[t][r] = 0.f;
        }

    RawTile<K2> pf[8];
    if (per_wave > 0) {
#pragma unroll
        for (int t = 0; t < 8; ++t) pf[t].fetch(strip + t * TW, lane);
    }
    for (int j = 0; j < per_wave; ++j) {
        uint32_t xlo[RM], xhi[RM];
        if constexpr (RM == 1) {
            const long long xoff = (long long)m0 * k_u32 + (kt0 + j) * 8 + t4;
            xlo[0] = gl(xh32)[xoff];
            xhi[0] = gl(xh32)[xoff + 4];
        } else {
            const int lr = lane >> 3;
            const uint32_t xv = (lr < R) ? gl(xh32)[(long long)(m0 + lr) * k_u32 + (kt0 + j) * 8 + (lane & 7)] : 0u;
#pragma unroll
            for (int r = 0; r < RM; ++r) {
                xlo[r] = __shfl(xv, r * 8 + t4, 32);
                xhi[r] = __shfl(xv, r * 8 + t4 + 4, 32);
            }
        }
        RawTile<K2> cur[8];
#pragma unroll
        for (int t = 0; t < 8; ++t) cur[t] = pf[t];
        if (j + 1 < per_wave) {
            const uint32_t* np = strip + (long long)(j + 1) * stride_k;
#pragma unroll
            for (int t = 0; t < 8; ++t) pf[t].fetch(np + t * TW, lane);
        }
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            uint32_t p[4];
            cur[t].decode(lane, p);
#pragma unroll
            for (int r = 0; r < RM; ++r) {
                acc0[t][r] = dot2(p[0], xlo[r], acc0[t][r]);
                acc0[t][r] = dot2(p[1], xhi[r], acc0[t][r]);
                acc1[t][r] = dot2(p[2], xlo[r], acc1[t][r]);
                acc1[t][r] = dot2(p[3], xhi[r], acc1[t][r]);
            }
        }
    }

#pragma unroll
    for (int t = 0; t < 8; ++t)
#pragma unroll
        for (int r = 0; r < RM; ++r) k_reduce4(acc0[t][r], acc1[t][r]);

    if ((lane & 3) == 0) {
        const int c0 = lane >> 2;
#pragma unroll
        for (int t = 0; t < 8; ++t)
#pragma unroll
            for (int r = 0; r < RM; ++r) {
                if (r < R) {
                    const int base = (wave * red_rows + r) * 128 + t * 16 + c0;
                    red[base] = acc0[t][r];
                    red[base + 8] = acc1[t][r];
                }
            }
    }
    __syncthreads();

    const int col = nb * 128 + 4 * lane;
    for (int r = wave; r < R; r += WK) {
        const float4 u0 = *reinterpret_cast<const float4*>(red + r * 128 + 4 * lane);
        float v[4] = {u0.x, u0.y, u0.z, u0.w};
#pragma unroll
        for (int w = 1; w < WK; ++w) {
            const float4 q = *reinterpret_cast<const float4*>(red + (w * red_rows + r) * 128 + 4 * lane);
            v[0] += q.x;
            v[1] += q.y;
            v[2] += q.z;
            v[3] += q.w;
        }
        if constexpr (SPLIT_K) {
            const long long dst = ((long long)split * M + m0 + r) * N + col;
            *reinterpret_cast<float4*>(z + dst) = make_float4(v[0], v[1], v[2], v[3]);
        } else {
            fwht128(v, lane);
            const long long row = (long long)(m0 + r) * N + col;
#pragma unroll
            for (int j = 0; j < 4; ++j) store(y, y_kind, row + j, v[j] * kHadScale * __half2float(svh[col + j]));
        }
    }
}

// Zero-LDS WK-split general linear (w4: 128T, w8: 256T) in 4-row passes: bit-exact across M and row windows, 0 spills.
template <int K2, int WK>
__device__ __forceinline__ void linear_wk_body(const __half* xh_, const uint32_t* T, long long stride_k,
                                               long long stride_nb, const __half* svh, void* y, int y_kind, int M,
                                               int K, int N) {
    extern __shared__ __attribute__((aligned(16))) float red[];
    const int nb = blockIdx.x;
    const int red_rows = min(4, M);
    for (int m0 = 0; m0 < M; m0 += 4) {
        const int R = min(4, M - m0);
        wk_pass<K2, WK, 4, false>(xh_, T, stride_k, stride_nb, svh, y, nullptr, y_kind, m0, R, M, K, N, nb, 0, 1, red,
                                  red_rows);
        __syncthreads();
    }
}

// 512T (WN x WK = 16 waves) single-pass dot2 body for M = 1..16 (bit-exact K-reduction order matching RM=1/4).
// - WN=4, WK=4 (NT=2): dense_sk / dense_rot_sk (K/SK <= 1024 when FUSE_ROT); 64 acc VGPRs, 32 KiB unioned LDS.
// - WN=2, WK=8 (NT=4): dense_wide and grouped projections (SK >= 1); 128 acc VGPRs, 32 KiB LDS (two 8-row halves).
#include "dense_m16.hpp"

// Low-M grouped multi-matrix EXL3 GEMV (RM in {1, 4, 16}, SK >= 1): WK=8 dot2 (256T for M<=4, 512T 2x8 for M<=16).
template <int K2, int RM, bool SPLIT_K>
__device__ __forceinline__ void group_body(const Exl3GroupArgs a) {
    const int gnb = blockIdx.x;
    const int split = SPLIT_K ? blockIdx.y : 0;
    int mat = 0;
#pragma unroll
    for (int i = 1; i < 4; ++i) {
        if (i < a.count && gnb >= a.nb_prefix[i]) mat = i;
    }
    const int nb = gnb - a.nb_prefix[mat];
    const int N = a.N[mat];
    if (nb * 128 >= N) return;

    if constexpr (RM == 16) {
        dense_512_m16_body<K2, 2, 8, false, SPLIT_K, SPLIT_K>(a.xh[mat], 1, nullptr, a.T[mat], a.stride_k[mat],
                                                              a.stride_nb[mat], a.svh[mat], a.y[mat], a.z[mat], nullptr,
                                                              a.y_kind, a.M, a.K, N, nb, split, a.SK);
    } else {
        __shared__ __attribute__((aligned(16))) float red[8 * RM * 128];
        wk_pass<K2, 8, RM, SPLIT_K>(a.xh[mat], a.T[mat], a.stride_k[mat], a.stride_nb[mat], a.svh[mat], a.y[mat],
                                    a.z[mat], a.y_kind, 0, a.M, a.M, a.K, N, nb, split, a.SK, red, RM);
    }
}

// High-occupancy 512T (WN x WK = 16 waves) flat-arg dense EXL3 GEMV with optional fused rot_in and single-launch
// deterministic Last-Split Finish (HIP-graph safe self-resetting flags[nb], bit-exact s=0..SK-1 reduction order).
// - WN=4, WK=4 (2 tiles/wave): optimal for narrow Split-K shapes like out_proj (K=4096, N=2048, SK=4).
// - WN=2, WK=8 (4 tiles/wave): optimal for wide SK=1 shapes like gdn_qkv (2048x8192) and gdn_qkvz (2048x12288).
template <int K2, int WN, int WK, int RM, bool FUSE_ROT, bool ALLOW_SK>
__device__ __forceinline__ void dense_512_body(const void* x_or_xh, int x_kind, const __half* suh, const uint32_t* T,
                                               long long stride_k, long long stride_nb, const __half* svh, void* y,
                                               float* z, unsigned int* flags, int y_kind, int M, int K, int N, int SK) {
    constexpr int NT = 8 / WN;
    constexpr int TW = 4 * K2;
    constexpr int NW = WN * WK;
    const int nb = blockIdx.x;
    const int split = ALLOW_SK ? static_cast<int>(blockIdx.y) : 0;
    const int eff_sk = ALLOW_SK ? SK : 1;
    const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5), lane = threadIdx.x & 31;
    const int wn = wave / WK, wk = wave % WK;
    const int t0 = wn * NT;
    const int t4 = lane & 3;
    const int kt_total = K >> 4;
    const int kt_split = kt_total / eff_sk;
    int kt0, per_wave;
    split_wave_k(kt_total, eff_sk, split, WK, wk, kt0, per_wave);

    // Union sh_xh (used during K-loop when FUSE_ROT) with red (used after K-loop): zero extra LDS.
    __shared__ union {
        __attribute__((aligned(16))) __half sh_xh[FUSE_ROT ? (RM * 2048) : 4];
        __attribute__((aligned(16))) float red[WK][RM][128];
    } sm;

    const int k_slice = kt_split << 4;
    const int k_start = split * k_slice;
    const uint32_t* strip = T + (long long)nb * stride_nb + (long long)kt0 * stride_k + (long long)t0 * TW;
    const uint32_t* xh32 = reinterpret_cast<const uint32_t*>(FUSE_ROT ? static_cast<const void*>(sm.sh_xh) : x_or_xh);
    const int k_u32 = (FUSE_ROT ? k_slice : K) >> 1;
    const int kt_base = FUSE_ROT ? (kt0 - (k_start >> 4)) : kt0;

    float acc0[NT][RM], acc1[NT][RM];
#pragma unroll
    for (int t = 0; t < NT; ++t)
#pragma unroll
        for (int r = 0; r < RM; ++r) {
            acc0[t][r] = 0.f;
            acc1[t][r] = 0.f;
        }

    if constexpr (RM == 1 && K2 == 12 && NT == 2) {
        constexpr int D = 4;
        const Pair12Map pmap(lane);
        u32x4 pf[D];
        if constexpr (FUSE_ROT) {
            const int n_blks = k_slice >> 7;
            float vx[4], vs[4];
            const bool active = (wave < n_blks);
            const int off = wave * 128 + 4 * lane;
            if (active) {
                const int k = k_start + off;
                load4_x(x_or_xh, x_kind, k, vx);
                load4_h(suh, k, vs);
            }
#pragma unroll
            for (int p = 0; p < D; ++p) {
                if (p < per_wave) pf[p] = pmap.fetch(strip + (long long)p * stride_k);
            }
            if (active) {
                float v[4], out[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) v[j] = vx[j] * vs[j];
                fwht128(v, lane);
#pragma unroll
                for (int j = 0; j < 4; ++j) out[j] = v[j] * kHadScale;
                store4_h(sm.sh_xh, off, out);
            }
            for (int blk = wave + NW; blk < n_blks; blk += NW) {
                const int boff = blk * 128 + 4 * lane;
                float bx[4], bs[4], bv[4], bo[4];
                load4_x(x_or_xh, x_kind, k_start + boff, bx);
                load4_h(suh, k_start + boff, bs);
#pragma unroll
                for (int j = 0; j < 4; ++j) bv[j] = bx[j] * bs[j];
                fwht128(bv, lane);
#pragma unroll
                for (int j = 0; j < 4; ++j) bo[j] = bv[j] * kHadScale;
                store4_h(sm.sh_xh, boff, bo);
            }
            lds_barrier();
        } else {
#pragma unroll
            for (int p = 0; p < D; ++p) {
                if (p < per_wave) pf[p] = pmap.fetch(strip + (long long)p * stride_k);
            }
        }
        auto dot_p12 = [&](const uint32_t (&p0)[4], const uint32_t (&p1)[4], int jj) {
            const int xoff = (kt_base + jj) * 8 + t4;
            const uint32_t xlo = FUSE_ROT ? xh32[xoff] : gl(xh32)[xoff];
            const uint32_t xhi = FUSE_ROT ? xh32[xoff + 4] : gl(xh32)[xoff + 4];
            acc0[0][0] = dot2(p0[1], xhi, dot2(p0[0], xlo, acc0[0][0]));
            acc1[0][0] = dot2(p0[3], xhi, dot2(p0[2], xlo, acc1[0][0]));
            acc0[1][0] = dot2(p1[1], xhi, dot2(p1[0], xlo, acc0[1][0]));
            acc1[1][0] = dot2(p1[3], xhi, dot2(p1[2], xlo, acc1[1][0]));
        };
        int j0 = 0;
        for (; j0 + D <= per_wave - D; j0 += D) {
#pragma unroll
            for (int p = 0; p < D; ++p) {
                uint32_t p0[4], p1[4];
                pmap.decode<0>(pf[p], p0);
                pmap.decode<1>(pf[p], p1);
                pf[p] = pmap.fetch(strip + (long long)(j0 + p + D) * stride_k);
                dot_p12(p0, p1, j0 + p);
                __builtin_amdgcn_sched_barrier(0);
            }
        }
        for (int jj = j0; jj < per_wave; ++jj) {
            const int p = jj & (D - 1);
            uint32_t p0[4], p1[4];
            pmap.decode<0>(pf[p], p0);
            pmap.decode<1>(pf[p], p1);
            if (jj + D < per_wave) pf[p] = pmap.fetch(strip + (long long)(jj + D) * stride_k);
            dot_p12(p0, p1, jj);
        }
    } else {
        if constexpr (FUSE_ROT) {
            const int n_blks = k_slice >> 7;
            for (int idx = wave; idx < M * n_blks; idx += NW) {
                const int r = idx / n_blks;
                const int blk = idx % n_blks;
                const int off = blk * 128 + 4 * lane;
                const int k = k_start + off;
                const long long at = (long long)r * K + k;
                float vx[4], vs[4], v[4], out[4];
                load4_x(x_or_xh, x_kind, at, vx);
                load4_h(suh, k, vs);
#pragma unroll
                for (int j = 0; j < 4; ++j) v[j] = vx[j] * vs[j];
                fwht128(v, lane);
#pragma unroll
                for (int j = 0; j < 4; ++j) out[j] = v[j] * kHadScale;
                store4_h(sm.sh_xh, (long long)r * k_slice + off, out);
            }
            lds_barrier();
        }
        RawTile<K2> pf[NT];
        if (per_wave > 0) {
#pragma unroll
            for (int t = 0; t < NT; ++t) pf[t].fetch(strip + t * TW, lane);
        }
        for (int j = 0; j < per_wave; ++j) {
            uint32_t xlo[RM], xhi[RM];
            if constexpr (RM == 1) {
                const int xoff = (kt_base + j) * 8 + t4;
                if constexpr (FUSE_ROT) {
                    xlo[0] = xh32[xoff];
                    xhi[0] = xh32[xoff + 4];
                } else {
                    xlo[0] = gl(xh32)[xoff];
                    xhi[0] = gl(xh32)[xoff + 4];
                }
            } else {
                const int lr = lane >> 3;
                uint32_t xv = 0u;
                if (lr < M) {
                    const long long xoff = (long long)lr * k_u32 + (kt_base + j) * 8 + (lane & 7);
                    xv = FUSE_ROT ? xh32[xoff] : gl(xh32)[xoff];
                }
#pragma unroll
                for (int r = 0; r < RM; ++r) {
                    xlo[r] = __shfl(xv, r * 8 + t4, 32);
                    xhi[r] = __shfl(xv, r * 8 + t4 + 4, 32);
                }
            }
            RawTile<K2> cur[NT];
#pragma unroll
            for (int t = 0; t < NT; ++t) cur[t] = pf[t];
            if (j + 1 < per_wave) {
                const uint32_t* np = strip + (long long)(j + 1) * stride_k;
#pragma unroll
                for (int t = 0; t < NT; ++t) pf[t].fetch(np + t * TW, lane);
            }
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                uint32_t p[4];
                cur[t].decode(lane, p);
#pragma unroll
                for (int r = 0; r < RM; ++r) {
                    acc0[t][r] = dot2(p[0], xlo[r], acc0[t][r]);
                    acc0[t][r] = dot2(p[1], xhi[r], acc0[t][r]);
                    acc1[t][r] = dot2(p[2], xlo[r], acc1[t][r]);
                    acc1[t][r] = dot2(p[3], xhi[r], acc1[t][r]);
                }
            }
        }
    }

#pragma unroll
    for (int t = 0; t < NT; ++t)
#pragma unroll
        for (int r = 0; r < RM; ++r) k_reduce4(acc0[t][r], acc1[t][r]);

    if constexpr (FUSE_ROT) lds_barrier();  // Finish all reads of sm.sh_xh before writing sm.red.
    if ((lane & 3) == 0) {
        const int c0 = lane >> 2;
#pragma unroll
        for (int t = 0; t < NT; ++t)
#pragma unroll
            for (int r = 0; r < RM; ++r) {
                if (r < M) {
                    const int col_in = (t0 + t) * 16 + c0;
                    sm.red[wk][r][col_in] = acc0[t][r];
                    sm.red[wk][r][col_in + 8] = acc1[t][r];
                }
            }
    }
    lds_barrier();

    const int col = nb * 128 + 4 * lane;
    if (!ALLOW_SK || eff_sk == 1) {
        for (int r = wave; r < M; r += NW) {
            const float4 u0 = *reinterpret_cast<const float4*>(&sm.red[0][r][4 * lane]);
            float v[4] = {u0.x, u0.y, u0.z, u0.w};
#pragma unroll
            for (int w = 1; w < WK; ++w) {
                const float4 q = *reinterpret_cast<const float4*>(&sm.red[w][r][4 * lane]);
                v[0] += q.x;
                v[1] += q.y;
                v[2] += q.z;
                v[3] += q.w;
            }
            float sv[4], o[4];
            load4_h(svh, col, sv);
            fwht128(v, lane);
#pragma unroll
            for (int j = 0; j < 4; ++j) o[j] = v[j] * kHadScale * sv[j];
            store4_y(y, y_kind, (long long)r * N + col, o);
        }
        return;
    }

    for (int r = wave; r < M; r += NW) {
        const float4 u0 = *reinterpret_cast<const float4*>(&sm.red[0][r][4 * lane]);
        float v[4] = {u0.x, u0.y, u0.z, u0.w};
#pragma unroll
        for (int w = 1; w < WK; ++w) {
            const float4 q = *reinterpret_cast<const float4*>(&sm.red[w][r][4 * lane]);
            v[0] += q.x;
            v[1] += q.y;
            v[2] += q.z;
            v[3] += q.w;
        }
        const long long dst = ((long long)split * M + r) * N + col;
        *reinterpret_cast<float4*>(z + dst) = make_float4(v[0], v[1], v[2], v[3]);
    }
    __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
    __syncthreads();
    __shared__ int is_last;
    if (threadIdx.x == 0) {
        const unsigned int prev = __scoped_atomic_fetch_add(&flags[nb], 1u, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_DEVICE);
        is_last = (static_cast<int>(prev) == eff_sk - 1) ? 1 : 0;
        if (is_last) __scoped_atomic_store_n(&flags[nb], 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
    }
    __syncthreads();
    if (!is_last) return;
    __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE);

    for (int r = wave; r < M; r += NW) {
        float v[4] = {0.f, 0.f, 0.f, 0.f};
        for (int s = 0; s < eff_sk; ++s) {
            const float4 q = *reinterpret_cast<const float4*>(z + ((long long)s * M + r) * N + col);
            v[0] += q.x;
            v[1] += q.y;
            v[2] += q.z;
            v[3] += q.w;
        }
        float sv[4], o[4];
        load4_h(svh, col, sv);
        fwht128(v, lane);
#pragma unroll
        for (int j = 0; j < 4; ++j) o[j] = v[j] * kHadScale * sv[j];
        store4_y(y, y_kind, (long long)r * N + col, o);
    }
}

}  // namespace tf_exl3
