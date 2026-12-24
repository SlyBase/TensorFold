#pragma once

// Grouped-by-expert EXL3 MoE kernels for low-M decode (M = 1..16): fused router+group, WK=8 dot2, and gfx12 WMMA.

#include "decode.hpp"
#include "dense.hpp"

namespace tf_exl3 {

struct Exl3ExpertsArgs {
    const __half* x0;
    const __half* x1;
    const uint64_t* tp0;
    const uint64_t* tp1;
    const int* k2_0;
    const int* k2_1;
    const __half* svh0;
    const int* uids;
    const int* ucount;
    const int* members;
    float* z;
    int K;
    int N;
    int P;
    int SK;
    int maxm;
    int strips;
};

__device__ __forceinline__ float round_bf16(float v) {
    if (v != v) return __uint_as_float(0x7fc00000u);
    const uint32_t u = __float_as_uint(v);
    return __uint_as_float(((u + (((u >> 16) & 1u) + 0x7fffu)) >> 16) << 16);
}

// Chunks of an expert's n members past its first `chunk`, appended to xitems as place | chunk << 16 (count at
// xitems[0] once the block finishes): the verify kernels' extra work items.
__device__ __forceinline__ void append_chunks(int* xitems, int* sh_count, int chunk, int place, int n) {
    if (xitems == nullptr || chunk <= 0 || n <= chunk) return;
    const int extra = (n - 1) / chunk;
    const int at = atomicAdd(sh_count, extra);
    for (int c = 1; c <= extra; ++c) xitems[at + c] = place | (c << 16);
}

// Single-block 512T (16-wave) register-top-k router + bf16 softmax + shared gate + ascending grouping (M<=MAXR,
// E<=256); a wave takes rows wave, wave + 16, .. with the same per-row steps at any M.
template <int MAXR = 16>
__device__ __forceinline__ void select_group_body(const float* logits, int* pick, float* wts, int* uids, int* ucount,
                                                  int* members, int M, int E, int top_k, int include_shared,
                                                  int maxm, int* xitems = nullptr, int chunk = 0) {
    constexpr int kMaxE = 257;
    constexpr int kWords = (MAXR * 9 + 31) / 32;
    __shared__ uint32_t mask[kMaxE][kWords];
    __shared__ int sh_pick[MAXR * 9];
    __shared__ int cnt[kMaxE];
    __shared__ int scan[kMaxE];
    __shared__ int wave_tot[9];
    __shared__ int xcnt;

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int slots = top_k + include_shared;
    const int P = M * slots;
    const int E_tot = E + include_shared;

    if (tid == 0) xcnt = 0;
    if (tid < E_tot) {
        cnt[tid] = 0;
#pragma unroll
        for (int w = 0; w < kWords; ++w) mask[tid][w] = 0u;
    }

    // One wave per row (16 rows in parallel), all <=256 logits held in registers lv[8] (zero row_v LDS).
    for (int row = wave; row < M; row += 16) {
        const float* row_l = logits + (long long)row * (E + 1);
        float lv[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int id = lane + j * 32;
            lv[j] = (id < E) ? row_l[id] : -INFINITY;
        }
        float top = 0.f, total = 0.f;
        float ex[8];
        for (int k = 0; k < top_k; ++k) {
            float best = -INFINITY;
            int idx = 0x7fffffff;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int id = lane + j * 32;
                const float v = lv[j];
                if (v > best || (v == best && id < idx)) {
                    best = v;
                    idx = id;
                }
            }
#pragma unroll
            for (int m = 16; m > 0; m >>= 1) {
                const float o = __shfl_xor(best, m, 32);
                const int at = __shfl_xor(idx, m, 32);
                if (o > best || (o == best && at < idx)) {
                    best = o;
                    idx = at;
                }
            }
            if (k == 0) top = best;
            const float ev = expf(best - top);
            total += ev;
            ex[k] = ev;
            if (lane == 0) {
                sh_pick[row * slots + k] = idx;
                pick[row * slots + k] = idx;
            }
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                if (lane + j * 32 == idx) lv[j] = -INFINITY;
            }
        }
        if (lane == 0) {
            for (int k = 0; k < top_k; ++k) wts[row * slots + k] = round_bf16(ex[k] / total);
            if (include_shared) {
                const float gate = round_bf16(row_l[E]);
                sh_pick[row * slots + top_k] = E;
                pick[row * slots + top_k] = E;
                wts[row * slots + top_k] = round_bf16(1.f / (1.f + expf(-gate)));
            }
        }
    }
    __syncthreads();

    for (int q = tid; q < P; q += 512) {
        const int e = sh_pick[q];
        atomicAdd(&cnt[e], 1);
        atomicOr(&mask[e][q >> 5], 1u << (q & 31));
    }
    __syncthreads();

    // Parallel exclusive scan of active experts (0..255 in waves 0..7 + optional expert 256).
    if (tid < 256) {
        const int act = (tid < E_tot && cnt[tid] > 0) ? 1 : 0;
        int inc = act;
#pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
            const int prev = __shfl_up(inc, d, 32);
            if (lane >= d) inc += prev;
        }
        if (lane == 31) wave_tot[wave] = inc;
        __syncthreads();
        if (tid == 0) {
            int acc = 0;
            for (int w = 0; w < 8; ++w) {
                const int t = wave_tot[w];
                wave_tot[w] = acc;
                acc += t;
            }
            if (E_tot > 256) {
                scan[256] = acc;
                acc += (cnt[256] > 0) ? 1 : 0;
            }
            ucount[0] = acc;
        }
        __syncthreads();
        if (tid < E_tot) scan[tid] = wave_tot[wave] + inc - act;
    } else {
        __syncthreads();
        __syncthreads();
    }
    __syncthreads();

    if (tid < E_tot && cnt[tid] > 0) {
        const int place = scan[tid];
        uids[place] = tid;
        int j = 0;
        for (int w = 0; w < kWords; ++w) {
            uint32_t m = mask[tid][w];
            while (m && j < maxm) {
                const int b = __ffs(m) - 1;
                members[place * maxm + j++] = (w << 5) + b;
                m &= m - 1u;
            }
        }
        for (; j < maxm; ++j) members[place * maxm + j] = -1;
        append_chunks(xitems, &xcnt, chunk, place, cnt[tid]);
    }
    if (xitems != nullptr) {
        __syncthreads();
        if (tid == 0) xitems[0] = xcnt;
    }
}

// One wave's WK=8 8-tile pass for up to RM active members of expert e (8-tile MLP + 8x xh reuse).
template <int K2, int RM>
__device__ __forceinline__ void expert_wk_tiles(const uint32_t* T, int K, int N, int strips, int nb, int kt0,
                                                int per_wave, const uint32_t* xh32, const int (&p_idx)[RM], int nmem,
                                                int lane, float (&acc0)[8][RM], float (&acc1)[8][RM]) {
    constexpr int TW = 4 * K2;
    const long long stride_k = strips ? (8LL * TW) : ((long long)(N >> 4) * TW);
    const long long stride_nb = strips ? ((long long)(K >> 4) * 8LL * TW) : (8LL * TW);
    const uint32_t* strip = T + (long long)nb * stride_nb + (long long)kt0 * stride_k;
    const int k_u32 = K >> 1;
    const int t4 = lane & 3;

#pragma unroll
    for (int t = 0; t < 8; ++t)
#pragma unroll
        for (int m = 0; m < RM; ++m) {
            acc0[t][m] = 0.f;
            acc1[t][m] = 0.f;
        }
    if (per_wave <= 0) return;

    RawTile<K2> pf[8];
#pragma unroll
    for (int t = 0; t < 8; ++t) pf[t].fetch(strip + t * TW, lane);

    for (int j = 0; j < per_wave; ++j) {
        uint32_t xlo[RM], xhi[RM];
        if constexpr (RM == 1) {
            const long long xoff = (long long)p_idx[0] * k_u32 + (kt0 + j) * 8 + t4;
            xlo[0] = gl(xh32)[xoff];
            xhi[0] = gl(xh32)[xoff + 4];
        } else {
            const int lr = lane >> 3;
            const uint32_t xv = (lr < nmem) ? gl(xh32)[(long long)p_idx[lr] * k_u32 + (kt0 + j) * 8 + (lane & 7)] : 0u;
#pragma unroll
            for (int m = 0; m < RM; ++m) {
                xlo[m] = __shfl(xv, m * 8 + t4, 32);
                xhi[m] = __shfl(xv, m * 8 + t4 + 4, 32);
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
            for (int m = 0; m < RM; ++m) {
                acc0[t][m] = dot2(p[0], xlo[m], acc0[t][m]);
                acc0[t][m] = dot2(p[1], xhi[m], acc0[t][m]);
                acc1[t][m] = dot2(p[2], xlo[m], acc1[t][m]);
                acc1[t][m] = dot2(p[3], xhi[m], acc1[t][m]);
            }
        }
    }
#pragma unroll
    for (int t = 0; t < 8; ++t)
#pragma unroll
        for (int m = 0; m < RM; ++m) k_reduce4(acc0[t][m], acc1[t][m]);
}

template <int K2, int RM, bool FINISH>
__device__ __forceinline__ void expert_wk_one(const Exl3ExpertsArgs& a, const uint32_t* T, const uint32_t* xh32, int e,
                                              int nb, int mat, int split, int kt0, int per_wave, const int (&p_idx)[RM],
                                              int nmem, float* red) {
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    float acc0[8][RM], acc1[8][RM];
    expert_wk_tiles<K2, RM>(T, a.K, a.N, a.strips, nb, kt0, per_wave, xh32, p_idx, nmem, lane, acc0, acc1);

    if ((lane & 3) == 0) {
        const int c0 = lane >> 2;
#pragma unroll
        for (int t = 0; t < 8; ++t)
#pragma unroll
            for (int m = 0; m < RM; ++m) {
                if (m < nmem) {
                    const int base = (wave * RM + m) * 128 + t * 16 + c0;
                    red[base] = acc0[t][m];
                    red[base + 8] = acc1[t][m];
                }
            }
    }
    __syncthreads();

    const int col = nb * 128 + 4 * lane;
    for (int m = wave; m < nmem; m += 4) {
        const float4 u0 = *reinterpret_cast<const float4*>(red + m * 128 + 4 * lane);
        const float4 u1 = *reinterpret_cast<const float4*>(red + (RM + m) * 128 + 4 * lane);
        const float4 u2 = *reinterpret_cast<const float4*>(red + (2 * RM + m) * 128 + 4 * lane);
        const float4 u3 = *reinterpret_cast<const float4*>(red + (3 * RM + m) * 128 + 4 * lane);
        float v[4] = {(u0.x + u1.x) + (u2.x + u3.x), (u0.y + u1.y) + (u2.y + u3.y),
                      (u0.z + u1.z) + (u2.z + u3.z), (u0.w + u1.w) + (u2.w + u3.w)};
        if constexpr (!FINISH) {
            const long long dst = ((long long)(mat * a.SK + split) * a.P + p_idx[m]) * a.N + col;
            *reinterpret_cast<float4*>(a.z + dst) = make_float4(v[0], v[1], v[2], v[3]);
        } else {
            fwht128(v, lane);
            const __half* svh = a.svh0 + (long long)e * a.N + col;
            const long long out_off = (long long)p_idx[m] * a.N + col;
#pragma unroll
            for (int j = 0; j < 4; ++j) a.z[out_off + j] = v[j] * kHadScale * __half2float(svh[j]);
        }
    }
}

template <int K2, bool FINISH>
__device__ __forceinline__ void expert_wk_m16_fallback(const Exl3ExpertsArgs& a, const uint32_t* T,
                                                       const uint32_t* xh32, int u, int e, int nb, int mat, int split,
                                                       int kt0, int per_wave, float* red) {
#pragma unroll 1
    for (int m0 = 0; m0 < a.maxm; m0 += 4) {
        int p_sub[4];
        int sub = 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int idx = m0 + i;
            const int v = (idx < a.maxm) ? a.members[u * a.maxm + idx] : -1;
            p_sub[i] = v;
            if (v >= 0) sub = i + 1;
        }
        if (sub == 0) break;
        expert_wk_one<K2, 4, FINISH>(a, T, xh32, e, nb, mat, split, kt0, per_wave, p_sub, sub, red);
        __syncthreads();
    }
}

template <int RM, bool FINISH>
__device__ __forceinline__ void expert_wk_pass(const Exl3ExpertsArgs& a, const uint32_t* T, int k2, const uint32_t* xh32,
                                               int e, int nb, int mat, int split, int kt0, int per_wave,
                                               const int (&p_idx)[RM], int nmem, float* red) {
    switch (k2) {
        case 4:
            expert_wk_one<4, RM, FINISH>(a, T, xh32, e, nb, mat, split, kt0, per_wave, p_idx, nmem, red);
            break;
        case 6:
            expert_wk_one<6, RM, FINISH>(a, T, xh32, e, nb, mat, split, kt0, per_wave, p_idx, nmem, red);
            break;
        case 8:
            expert_wk_one<8, RM, FINISH>(a, T, xh32, e, nb, mat, split, kt0, per_wave, p_idx, nmem, red);
            break;
        case 10:
            expert_wk_one<10, RM, FINISH>(a, T, xh32, e, nb, mat, split, kt0, per_wave, p_idx, nmem, red);
            break;
        case 12:
            expert_wk_one<12, RM, FINISH>(a, T, xh32, e, nb, mat, split, kt0, per_wave, p_idx, nmem, red);
            break;
        case 16:
            expert_wk_one<16, RM, FINISH>(a, T, xh32, e, nb, mat, split, kt0, per_wave, p_idx, nmem, red);
            break;
        default:
            return;
    }
}

// Grouped-by-expert EXL3 projection (WK=4, 128T, shared-first, mixed widths): exact WK=4 dot2 across all M = 1..16.
template <int RM, bool FINISH>
__device__ __forceinline__ void experts_body(const Exl3ExpertsArgs a) {
    const int uc = a.ucount[0];
    if (static_cast<int>(blockIdx.y) >= uc) return;
    const int nb = blockIdx.x;
    const int u = (uc - 1) - static_cast<int>(blockIdx.y);

    const int zz = FINISH ? 0 : static_cast<int>(blockIdx.z);
    const int split = FINISH ? 0 : (zz % a.SK);
    const int mat = FINISH ? 0 : (zz / a.SK);
    const int e = a.uids[u];
    const uint32_t* T = reinterpret_cast<const uint32_t*>(mat ? a.tp1[e] : a.tp0[e]);
    const int k2 = mat ? a.k2_1[e] : a.k2_0[e];
    const __half* xh_h = mat ? a.x1 : a.x0;
    const uint32_t* xh32 = reinterpret_cast<const uint32_t*>(xh_h);
    const int wave = threadIdx.x >> 5;
    int kt0, per_wave;
    split_wave_k(a.K >> 4, FINISH ? 1 : a.SK, split, 4, wave, kt0, per_wave);

    if constexpr (RM == 16) {
        __shared__ __attribute__((aligned(16))) float red[4 * 4 * 128];
        switch (k2) {
            case 4:
                expert_wk_m16_fallback<4, FINISH>(a, T, xh32, u, e, nb, mat, split, kt0, per_wave, red);
                break;
            case 6:
                expert_wk_m16_fallback<6, FINISH>(a, T, xh32, u, e, nb, mat, split, kt0, per_wave, red);
                break;
            case 8:
                expert_wk_m16_fallback<8, FINISH>(a, T, xh32, u, e, nb, mat, split, kt0, per_wave, red);
                break;
            case 10:
                expert_wk_m16_fallback<10, FINISH>(a, T, xh32, u, e, nb, mat, split, kt0, per_wave, red);
                break;
            case 12:
                expert_wk_m16_fallback<12, FINISH>(a, T, xh32, u, e, nb, mat, split, kt0, per_wave, red);
                break;
            case 16:
                expert_wk_m16_fallback<16, FINISH>(a, T, xh32, u, e, nb, mat, split, kt0, per_wave, red);
                break;
            default:
                return;
        }
    } else {
        int p_idx[RM];
        int nmem = 0;
#pragma unroll
        for (int m = 0; m < RM; ++m) {
            const int v = (m < a.maxm) ? a.members[u * a.maxm + m] : -1;
            p_idx[m] = v;
            if (v >= 0) nmem = m + 1;
        }
        if (nmem == 0) return;
        __shared__ __attribute__((aligned(16))) float red[4 * RM * 128];
        expert_wk_pass<RM, FINISH>(a, T, k2, xh32, e, nb, mat, split, kt0, per_wave, p_idx, nmem, red);
    }
}

}  // namespace tf_exl3
