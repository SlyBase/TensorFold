#pragma once

// Small-M (1..32 rows) gfx12 WMMA EXL3 projections: each tile decoded once for every row, fused rot_in, Split-K.

#include "decode.hpp"
#include "exl3/exl3_common.hpp"

namespace tf_exl3 {

// Up to 4 projections of one width sharing K (and, with rot_in, one input x): a 128-column block a workgroup column.
struct Exl3MmArgs {
    const void* x[4];
    const __half* suh[4];
    const uint32_t* T[4];
    long long stride_k[4];
    long long stride_nb[4];
    const __half* svh[4];
    void* y[4];
    float* z;
    unsigned int* flags;
    int N[4];
    int nb_prefix[5];
    int x_kind;
    int y_kind;
    int M;
    int K;
    int SK;
    int count;
};

constexpr int kMmWaves = 8;
constexpr int kMmChunk = 512;
constexpr int kMmLdx = kMmChunk + 8;
// The x chunk of a 17..32-row launch: 32 rows of it fit the LDS 16 rows of kMmChunk take.
constexpr int kMmChunk2 = 256;
// Weight steps a wave keeps in flight; every K slice and chunk holds a multiple of 4 (128-column blocks / 32).
constexpr int kMmDepth = 4;

#if TF_DEVICE_WMMA_GFX12
// Rows [0, M) of x's k-chunk [k, k + kc) into xs as fp16: rot_in's exact bits (x * suh, fwht128, / sqrt(128)) or a copy.
template <bool ROT>
__device__ __forceinline__ void mm_stage_x(const void* x, int x_kind, const __half* suh, _Float16* xs, int M, int K,
                                           int k, int kc, int ldx, int wave, int lane) {
    const int blks = kc >> 7;
    for (int idx = wave; idx < M * blks; idx += kMmWaves) {
        const int r = idx / blks, off = (idx % blks) * 128 + 4 * lane;
        const long long at = (long long)r * K + k + off;
        if constexpr (ROT) {
            float vx[4], vs[4], v[4];
            load4_x(x, x_kind, at, vx);
            load4_h(suh, k + off, vs);
#pragma unroll
            for (int j = 0; j < 4; ++j) v[j] = vx[j] * vs[j];
            fwht128(v, lane);
            float out[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) out[j] = v[j] * kHadScale;
            store4_h(reinterpret_cast<__half*>(xs), (long long)r * ldx + off, out);
        } else {
            const uint2 u = *gl(reinterpret_cast<const uint2*>(static_cast<const __half*>(x) + at));
            *reinterpret_cast<uint2*>(xs + r * ldx + off) = u;
        }
    }
}

// v (4 columns 4 lane + j of one row) H / sqrt(128) * svh to y's row `row`, column block `col`.
__device__ __forceinline__ void mm_store(float (&v)[4], const __half* svh, void* y, int y_kind, long long row, int col,
                                         int lane) {
    float s[4];
    load4_h(svh, col, s);
    fwht128(v, lane);
    float o[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) o[j] = v[j] * kHadScale * s[j];
    store4_y(y, y_kind, row + col, o);
}
#endif

// A workgroup a (block gnb, K slice): WN column groups x 2 waves interleaved over K, every tile of the group a step.
// Each wave keeps D weight loads in flight through a branch-free ring; the sum order is fixed for every M.
// RT 16-row tiles of x take each decoded weight tile, so M <= 16 RT reads and decodes the weights once.
template <int RT, int MR>
struct MmSm {
    static constexpr int XS = RT == 1 ? MR * kMmLdx : 16 * RT * (kMmChunk2 + 8);
    union {
        __attribute__((aligned(16))) _Float16 xs[XS];
        __attribute__((aligned(16))) float red[2][MR][128];
    } sm;
    __attribute__((aligned(16))) uint32_t ws[kMmWaves][128];
    int is_last;
};

template <int K2, bool ROT, int WN, int RT = 1, int MR = 16>
__device__ __forceinline__ bool mm16_core(const Exl3MmArgs& a, int gnb, int split, MmSm<RT, MR>& st) {
#if TF_DEVICE_WMMA_GFX12
    constexpr int TW = 4 * K2, WK = kMmWaves / WN, NT = 8 / WN, W = NT * TW;
    constexpr int D = (RT == 1) ? kMmDepth : 2;
    static_assert(WK == 2 && W <= 128 && W % 4 == 0 && (RT == 1 || RT == 2) && (MR == 8 || MR == 16), "mm16 tiles a wave");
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
    const int kc = RT > 1 ? (kslice % kMmChunk2 == 0 ? kMmChunk2 : 128)
                          : (((MR == 16 && M <= 8) || (MR == 8 && M <= 4)) && kslice <= 1024 ? kslice : (kslice < kMmChunk ? kslice : kMmChunk));
    const int ldx = kc + 8;
    const int mine = (kslice >> 4) / WK, chunk_mine = (kc >> 4) / WK;

    auto& sm = st.sm;
    auto& ws = st.ws;

    const tf::exl3::CompactWin<K2> win(lane);
    const long long sk_ = a.stride_k[mat];
    const uint32_t* strip = a.T[mat] + (long long)nb * a.stride_nb[mat] + (long long)((k0 >> 4) + wk) * sk_ +
                            (long long)wn * W;
    const int m = lane & 15, h = lane >> 4;
    const int fetch_off = (4 * lane < W) ? (4 * lane) : 0;
    int mr[RT];
    tf::exl3::f32x8 acc[RT][NT];
#pragma unroll
    for (int rt = 0; rt < RT; ++rt) {
        mr[rt] = (16 * rt + m < M) ? (16 * rt + m) * ldx : 0;
#pragma unroll
        for (int t = 0; t < NT; ++t) acc[rt][t] = tf::exl3::f32x8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    }

    auto fetch = [&](int jj) -> u32x4 {
        const uint32_t* at = strip + (long long)(jj < mine ? jj : mine - 1) * WK * sk_ + fetch_off;
        return __builtin_nontemporal_load(gl(reinterpret_cast<const u32x4*>(at)));
    };
    u32x4 pf[D];
#pragma unroll
    for (int p = 0; p < D; ++p) pf[p] = fetch(p);
    mm_stage_x<ROT>(a.x[mat], a.x_kind, a.suh[mat], sm.xs, M, K, k0, kc, ldx, wave, lane);
    lds_barrier();
    for (int c0 = 0; c0 < mine; c0 += chunk_mine) {
        if (c0 > 0) {
            lds_barrier();
            mm_stage_x<ROT>(a.x[mat], a.x_kind, a.suh[mat], sm.xs, M, K, k0 + ((c0 * WK) << 4), kc, ldx, wave, lane);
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
                tf::exl3::f16x8 xa[RT];
#pragma unroll
                for (int rt = 0; rt < RT; ++rt) xa[rt] = *reinterpret_cast<const tf::exl3::f16x8*>(&sm.xs[mr[rt] + kx]);
#pragma unroll
                for (int t = 0; t < NT; ++t) {
                    const tf::exl3::f16x8 b = tf::exl3::decode_tile_b<K2>(&ws[wave][t * TW], win);
#pragma unroll
                    for (int rt = 0; rt < RT; ++rt)
                        acc[rt][t] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(xa[rt], b, acc[rt][t]);
                }
                __builtin_amdgcn_sched_barrier(0);
            }
        }
    }

    const int col = nb * 128 + 4 * lane;
    const long long s_stride = (long long)M * 128;
    float* z_blk = a.z + (long long)gnb * a.SK * s_stride;
    auto load_row = [&](int r, float (&v)[4]) {
        const float4 u0 = *reinterpret_cast<const float4*>(&sm.red[0][r][4 * lane]);
        const float4 u1 = *reinterpret_cast<const float4*>(&sm.red[1][r][4 * lane]);
        v[0] = u0.x + u1.x;
        v[1] = u0.y + u1.y;
        v[2] = u0.z + u1.z;
        v[3] = u0.w + u1.w;
    };
#pragma unroll
    for (int rt = 0; rt < RT; ++rt) {
        const int r0 = 16 * rt, rn = (M - r0 < 16) ? (M - r0) : 16;
        if (rt > 0 && rn <= 0) break;
        lds_barrier();
#pragma unroll
        for (int t = 0; t < NT; ++t)
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                if (8 * h + i < rn) sm.red[wk][8 * h + i][(wn * NT + t) * 16 + m] = acc[rt][t][i];
            }
        lds_barrier();
        for (int r = wave; r < rn; r += kMmWaves) {
            float v[4];
            load_row(r, v);
            if (a.SK == 1) {
                mm_store(v, a.svh[mat], a.y[mat], a.y_kind, (long long)(r0 + r) * N, col, lane);
            } else {
                float* dst = z_blk + (long long)split * s_stride + (long long)(r0 + r) * 128 + 4 * lane;
                *reinterpret_cast<float4*>(dst) = make_float4(v[0], v[1], v[2], v[3]);
            }
        }
    }
    if (a.SK == 1) return true;
    __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
    lds_barrier();
    if (threadIdx.x == 0) {
        const unsigned int prev = __scoped_atomic_fetch_add(&a.flags[gnb], 1u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
        st.is_last = (static_cast<int>(prev) == a.SK - 1) ? 1 : 0;
        if (st.is_last) __scoped_atomic_store_n(&a.flags[gnb], 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
    }
    lds_barrier();
    if (!st.is_last) return false;
    __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE);
    for (int r = wave; r < M; r += kMmWaves) {
        float v[4] = {0.f, 0.f, 0.f, 0.f};
        for (int s = 0; s < a.SK; ++s) {
            const float4 q = *reinterpret_cast<const float4*>(z_blk + (long long)s * s_stride + (long long)r * 128 + 4 * lane);
            v[0] += q.x;
            v[1] += q.y;
            v[2] += q.z;
            v[3] += q.w;
        }
        mm_store(v, a.svh[mat], a.y[mat], a.y_kind, (long long)r * N, col, lane);
    }
    return true;
#else
    (void)a; (void)gnb; (void)split; (void)st;
    __builtin_trap();
    return false;
#endif
}

template <int K2, bool ROT, int WN, int RT = 1, int MR = 16>
__device__ __forceinline__ void mm16_body(const Exl3MmArgs& a, int gnb) {
    __shared__ MmSm<RT, MR> st;
    (void)mm16_core<K2, ROT, WN, RT, MR>(a, gnb, blockIdx.y, st);
}

}  // namespace tf_exl3

// Low-LDS (12.4 KiB, 5 WGs/CU) M = 1..8 gfx12 WMMA projections: bit-exact to mm16.
#define TF_EXL3_MM8(K2_, WN_)                                                                                          \
    extern "C" __global__ void __launch_bounds__(256, 4) tf_exl3_mm8_k##K2_##_w##WN_(const tf_exl3::Exl3MmArgs a) {    \
        tf_exl3::mm16_body<K2_, false, WN_, 1, 8>(a, blockIdx.x);                                                      \
    }                                                                                                                  \
    extern "C" __global__ void __launch_bounds__(256, 4) tf_exl3_mm8_rot_k##K2_##_w##WN_(const tf_exl3::Exl3MmArgs a) {\
        tf_exl3::mm16_body<K2_, true, WN_, 1, 8>(a, blockIdx.x);                                                       \
    }                                                                                                                  \
    extern "C" __global__ void __launch_bounds__(256, 4)                                                               \
        tf_exl3_mm8_list_k##K2_##_w##WN_(const tf_exl3::Exl3MmArgs a, const int* __restrict__ list) {                  \
        if (const int blk = list[blockIdx.x]; blk >= 0) tf_exl3::mm16_body<K2_, false, WN_, 1, 8>(a, blk);             \
    }
TF_EXL3_MM8(10, 4)
TF_EXL3_MM8(12, 4)
TF_EXL3_MM8(16, 4)
#undef TF_EXL3_MM8

// The same projections at M = 17..32: two 16-row tiles of x take each decoded tile, a row's sums the M <= 16 kernel's.
#define TF_EXL3_MM32(K2_)                                                                                              \
    extern "C" __global__ void __launch_bounds__(256) tf_exl3_mm32_k##K2_##_w4(const tf_exl3::Exl3MmArgs a) {          \
        tf_exl3::mm16_body<K2_, false, 4, 2>(a, blockIdx.x);                                                           \
    }                                                                                                                  \
    extern "C" __global__ void __launch_bounds__(256) tf_exl3_mm32_rot_k##K2_##_w4(const tf_exl3::Exl3MmArgs a) {      \
        tf_exl3::mm16_body<K2_, true, 4, 2>(a, blockIdx.x);                                                            \
    }
TF_EXL3_MM32(10)
TF_EXL3_MM32(12)
TF_EXL3_MM32(16)
#undef TF_EXL3_MM32
