#pragma once

// Multi-row gfx12 WMMA EXL3 projections (17..128 rows in one pass): each weight tile is fetched and decoded once
// for MT 16-row tiles. Every row's sums run mm16_body's chains (same waves, K steps, wave and split order), so a
// row's bits do not depend on how many rows share the launch. x is fp16 xh, already rotated per member.

#include "exl3/mm16.hpp"

namespace tf_exl3 {

#if TF_DEVICE_WMMA_GFX12
// Columns of xh a chunk stages: MT 16-row tiles x (KC + 8) halves stay near 34 KiB of LDS.
template <int MT>
__device__ __forceinline__ constexpr int mm_rows_kc() {
    return MT <= 1 ? 1024 : (MT <= 2 ? 512 : (MT <= 4 ? 256 : 128));
}

// The 16-byte pieces of rows [0, M) x columns [k, k + kc) of xh one thread carries: 8 a thread at every MT.
constexpr int kMmRowsPieces = 8;

// Eight named pieces, not an array, so they stay in registers across the multiply; loads are branch-free (rows
// past M read row 0) and stores skip those rows.
struct MmRowsPieces {
    uint4 p0, p1, p2, p3, p4, p5, p6, p7;
};

__device__ __forceinline__ uint4 mm_rows_piece(const __half* xh, int M, int K, int k, int per_row, int i) {
    const int idx = threadIdx.x + i * 256;
    const int r = idx / per_row, c8 = idx % per_row;
    return *gl(reinterpret_cast<const uint4*>(xh + (long long)(r < M ? r : 0) * K + k + 8 * c8));
}

__device__ __forceinline__ void mm_rows_load(MmRowsPieces& v, const __half* xh, int M, int K, int k, int kc) {
    const int pr = kc >> 3;
    v.p0 = mm_rows_piece(xh, M, K, k, pr, 0);
    v.p1 = mm_rows_piece(xh, M, K, k, pr, 1);
    v.p2 = mm_rows_piece(xh, M, K, k, pr, 2);
    v.p3 = mm_rows_piece(xh, M, K, k, pr, 3);
    v.p4 = mm_rows_piece(xh, M, K, k, pr, 4);
    v.p5 = mm_rows_piece(xh, M, K, k, pr, 5);
    v.p6 = mm_rows_piece(xh, M, K, k, pr, 6);
    v.p7 = mm_rows_piece(xh, M, K, k, pr, 7);
}

template <int MT>
__device__ __forceinline__ void mm_rows_put(uint4 u, _Float16* xs, int M, int per_row, int ldx, int i) {
    const int idx = threadIdx.x + i * 256;
    const int r = idx / per_row, c8 = idx % per_row;
    if (r < M && r < MT * 16) *reinterpret_cast<uint4*>(xs + r * ldx + 8 * c8) = u;
}

template <int MT>
__device__ __forceinline__ void mm_rows_store(const MmRowsPieces& v, _Float16* xs, int M, int kc, int ldx) {
    const int pr = kc >> 3;
    mm_rows_put<MT>(v.p0, xs, M, pr, ldx, 0);
    mm_rows_put<MT>(v.p1, xs, M, pr, ldx, 1);
    mm_rows_put<MT>(v.p2, xs, M, pr, ldx, 2);
    mm_rows_put<MT>(v.p3, xs, M, pr, ldx, 3);
    mm_rows_put<MT>(v.p4, xs, M, pr, ldx, 4);
    mm_rows_put<MT>(v.p5, xs, M, pr, ldx, 5);
    mm_rows_put<MT>(v.p6, xs, M, pr, ldx, 6);
    mm_rows_put<MT>(v.p7, xs, M, pr, ldx, 7);
}
#endif

// A workgroup a (block gnb, K slice), as mm16_body: WN column groups x 2 waves interleaved over K, kMmDepth weight
// loads in flight. The next chunk's xh is loaded into registers while the current one is multiplied.
template <int K2, int WN, int MT>
__device__ __forceinline__ void mm_rows_body(const Exl3MmArgs& a, int gnb) {
#if TF_DEVICE_WMMA_GFX12
    constexpr int TW = 4 * K2, WK = kMmWaves / WN, NT = 8 / WN, W = NT * TW, D = kMmDepth;
    constexpr int KC = mm_rows_kc<MT>(), LDX = KC + 8;
    static_assert(WK == 2 && W <= 128 && W % 4 == 0, "mm_rows tiles a wave");
    static_assert(MT * 16 * KC / 8 == kMmRowsPieces * 256, "mm_rows stage pieces");
    const int split = blockIdx.y;
    int mat = 0;
#pragma unroll
    for (int i = 1; i < 4; ++i) {
        if (i < a.count && gnb >= a.nb_prefix[i]) mat = i;
    }
    const int nb = gnb - a.nb_prefix[mat], N = a.N[mat];
    const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5);
    const int lane = threadIdx.x & 31, wn = wave / WK, wk = wave % WK;
    const int M = a.M, K = a.K;
    const int kslice = K / a.SK, k0 = split * kslice;
    int kc = kslice < KC ? kslice : KC;
    while (kslice % kc != 0) kc >>= 1;
    const int mine = (kslice >> 4) / WK, chunk_mine = (kc >> 4) / WK;
    const __half* xh = static_cast<const __half*>(a.x[mat]);

    __shared__ union {
        __attribute__((aligned(16))) _Float16 xs[MT * 16 * LDX];
        __attribute__((aligned(16))) float red[WK][16][128];
    } sm;
    __shared__ __attribute__((aligned(16))) uint32_t ws[kMmWaves][128];

    const tf::exl3::CompactWin<K2> win(lane);
    const long long sk_ = a.stride_k[mat];
    const uint32_t* strip = a.T[mat] + (long long)nb * a.stride_nb[mat] + (long long)((k0 >> 4) + wk) * sk_ +
                            (long long)wn * W;
    const int m = lane & 15, h = lane >> 4;
    int xrow[MT];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) xrow[mt] = (mt * 16 + m < M) ? (mt * 16 + m) * LDX : 0;
    const int fetch_off = (4 * lane < W) ? (4 * lane) : 0;
    tf::exl3::f32x8 acc[MT][NT];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int t = 0; t < NT; ++t) acc[mt][t] = tf::exl3::f32x8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    auto fetch = [&](int jj) -> u32x4 {
        const uint32_t* at = strip + (long long)(jj < mine ? jj : mine - 1) * WK * sk_ + fetch_off;
        return __builtin_nontemporal_load(gl(reinterpret_cast<const u32x4*>(at)));
    };
    u32x4 pf[D];
#pragma unroll
    for (int p = 0; p < D; ++p) pf[p] = fetch(p);
    MmRowsPieces stage;
    mm_rows_load(stage, xh, M, K, k0, kc);
    mm_rows_store<MT>(stage, sm.xs, M, kc, LDX);
    if (chunk_mine < mine) mm_rows_load(stage, xh, M, K, k0 + kc, kc);
    lds_barrier();
    for (int c0 = 0; c0 < mine; c0 += chunk_mine) {
        if (c0 > 0) {
            lds_barrier();
            mm_rows_store<MT>(stage, sm.xs, M, kc, LDX);
            if (c0 + chunk_mine < mine) mm_rows_load(stage, xh, M, K, k0 + ((c0 + chunk_mine) * WK << 4), kc);
            lds_barrier();
        }
        for (int j0 = c0; j0 < c0 + chunk_mine; j0 += D) {
#pragma unroll
            for (int p = 0; p < D; ++p) {
                const int jj = j0 + p;
                __builtin_amdgcn_wave_barrier();
                *reinterpret_cast<u32x4*>(&ws[wave][4 * lane]) = pf[p];
                pf[p] = fetch(jj + D);
                __builtin_amdgcn_wave_barrier();
                const int kx = (((jj - c0) * WK + wk) << 4) + 8 * h;
                tf::exl3::f16x8 b[NT];
#pragma unroll
                for (int t = 0; t < NT; ++t) b[t] = tf::exl3::decode_tile_b<K2>(&ws[wave][t * TW], win);
#pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    const tf::exl3::f16x8 xa = *reinterpret_cast<const tf::exl3::f16x8*>(&sm.xs[xrow[mt] + kx]);
#pragma unroll
                    for (int t = 0; t < NT; ++t) acc[mt][t] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(xa, b[t], acc[mt][t]);
                }
            }
        }
    }

    const int col = nb * 128 + 4 * lane;
    const long long zs = (long long)a.nb_prefix[a.count] * 128;
    const int zc = gnb * 128 + 4 * lane;
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        const int r0 = mt * 16;
        if (r0 >= M) break;
        lds_barrier();
#pragma unroll
        for (int t = 0; t < NT; ++t)
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                if (r0 + 8 * h + i < M) sm.red[wk][8 * h + i][(wn * NT + t) * 16 + m] = acc[mt][t][i];
            }
        lds_barrier();
        for (int r = wave; r < 16 && r0 + r < M; r += kMmWaves) {
            const float4 u0 = *reinterpret_cast<const float4*>(&sm.red[0][r][4 * lane]);
            const float4 u1 = *reinterpret_cast<const float4*>(&sm.red[1][r][4 * lane]);
            float v[4] = {u0.x + u1.x, u0.y + u1.y, u0.z + u1.z, u0.w + u1.w};
            if (a.SK == 1) {
                mm_store(v, a.svh[mat], a.y[mat], a.y_kind, (long long)(r0 + r) * N, col, lane);
            } else {
                float* dst = a.z + ((long long)split * M + r0 + r) * zs + zc;
                *reinterpret_cast<float4*>(dst) = make_float4(v[0], v[1], v[2], v[3]);
            }
        }
    }
    if (a.SK == 1) return;
    __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
    __syncthreads();
    __shared__ int is_last;
    if (threadIdx.x == 0) {
        const unsigned int prev = __scoped_atomic_fetch_add(&a.flags[gnb], 1u, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_DEVICE);
        is_last = (static_cast<int>(prev) == a.SK - 1) ? 1 : 0;
        if (is_last) __scoped_atomic_store_n(&a.flags[gnb], 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
    }
    __syncthreads();
    if (!is_last) return;
    __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE);
    for (int r = wave; r < M; r += kMmWaves) {
        float v[4] = {0.f, 0.f, 0.f, 0.f};
        for (int s = 0; s < a.SK; ++s) {
            const float4 q = *reinterpret_cast<const float4*>(a.z + ((long long)s * M + r) * zs + zc);
            v[0] += q.x;
            v[1] += q.y;
            v[2] += q.z;
            v[3] += q.w;
        }
        mm_store(v, a.svh[mat], a.y[mat], a.y_kind, (long long)r * N, col, lane);
    }
#else
    (void)a;
    (void)gnb;
    __builtin_trap();
#endif
}

}  // namespace tf_exl3
