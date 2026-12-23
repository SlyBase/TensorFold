// Muse Glimmer 1.5's DFlash-2 drafter: tf_rcd_attn_part's partials from bf16 mma, tf_fn_df2_topk16_part's by a bound.
#pragma once

#include <cuda_bf16.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>

#include "common/qmm_frag.cuh"
#include "common/vec.cuh"

namespace tf_mg_draft {

using bf16 = __nv_bfloat16;

// A stream: its layer ring (K, then V a ring further), its block's first position, its lowest visible one, its window.
struct Segment {
    unsigned long long ring;
    int anchor, from, span, rows;
};

// The planted controls' faults: the window a key low, the block's own rows hidden, ties to the higher id.
enum Fault { NONE, FLOOR, NO_BLOCK, TIES };

// 16 block rows of 4 query heads on one 128-key chunk; K, then V in its place; Q, then the weights in its place.
constexpr int D = 128, BLOCK = 16, CHUNK = 128, GROUP = 4, THREADS = 256;
constexpr int KV_BYTES = CHUNK * D * 2, Q_BYTES = GROUP * BLOCK * D * 2, TOP_BYTES = GROUP * BLOCK * 2 * 4;
constexpr int SMEM = KV_BYTES + Q_BYTES + TOP_BYTES;

__device__ __forceinline__ int swz(int row, int chunk) { return chunk ^ (row & 15); }

__device__ __forceinline__ void mma(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void ldmatrix2_trans(uint32_t& b0, uint32_t& b1, uint32_t p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(p));
}
__device__ __forceinline__ uint32_t smem_of(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }

// Grid (kv_heads, streams, cap): PM a chunk's max score, PL its weights' sum, PO their fp32 value sums.
template <int FAULT = NONE>
__device__ __forceinline__ void attn_part(const bf16* __restrict__ Q, const Segment* __restrict__ segs,
                                          float* __restrict__ PM, float* __restrict__ PL, float* __restrict__ PO,
                                          int kv_heads, int cap, float scale) {
    extern __shared__ __align__(16) unsigned char smem[];
    unsigned char* kv = smem;
    unsigned char* qp = smem + KV_BYTES;
    float* tops = reinterpret_cast<float*>(qp + Q_BYTES);
    const int hk = blockIdx.x, s = blockIdx.y, z = blockIdx.z, tid = threadIdx.x;
    const int lane = tid & 31, warp = tid >> 5, h = warp >> 1, half = warp & 1, g = lane >> 2, t = lane & 3;
    const int heads = kv_heads * GROUP;
    const Segment sg = segs[s];
    const int end = sg.anchor + (FAULT == NO_BLOCK ? 0 : BLOCK);
    auto low = [&](int r) { return max(max(sg.anchor + r + (FAULT == FLOOR ? 0 : 1) - sg.span, sg.from), 0); };
    auto slot = [&](int head, int r) { return (((size_t)s * heads + hk * GROUP + head) * BLOCK + r) * cap + z; };
    const int base = (low(0) / CHUNK + z) * CHUNK, k0 = max(low(0), base), k1 = min(end, base + CHUNK);
    if (k0 >= k1) {
        if (tid < GROUP * BLOCK) {
            PM[slot(tid / BLOCK, tid % BLOCK)] = -INFINITY;
            PL[slot(tid / BLOCK, tid % BLOCK)] = 0.0f;
        }
        return;
    }
    const uint4* ring = reinterpret_cast<const uint4*>(sg.ring);
    auto load = [&](size_t plane) {
        for (int i = tid; i < CHUNK * 16; i += THREADS) {
            const int key = base + i / 16, c = i % 16;
            const bool live = key >= k0 && key < k1;
            const size_t at = plane + ((size_t)(live ? key % sg.rows : 0) * kv_heads + hk) * 16 + c;
            reinterpret_cast<uint4*>(kv)[(key - base) * 16 + swz(key - base, c)] = live ? ring[at] : make_uint4(0, 0, 0, 0);
        }
    };
    load(0);
    for (int i = tid; i < GROUP * BLOCK * 16; i += THREADS) {
        const int row = i / 16, c = i % 16;
        reinterpret_cast<uint4*>(qp)[row * 16 + swz(row, c)] =
            reinterpret_cast<const uint4*>(Q)[(((size_t)s * BLOCK + row % BLOCK) * heads + hk * GROUP + row / BLOCK) * 16 + c];
    }
    __syncthreads();
    // scores: a warp takes one head's 16 rows on 64 of the keys
    float acc[8][4];
#pragma unroll
    for (int j = 0; j < 8; ++j)
#pragma unroll
        for (int e = 0; e < 4; ++e) acc[j][e] = 0.0f;
    const int arow = h * BLOCK + (lane & 15);
#pragma unroll
    for (int k = 0; k < D / 16; ++k) {
        uint32_t a[4];
        qmm_frag::ldmatrix4(a, smem_of(qp + (arow * 16 + swz(arow, k * 2 + (lane >> 4))) * 16));
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int key = half * 64 + j * 8 + (lane & 7);
            uint32_t b[2];
            qmm_frag::ldmatrix2(b, smem_of(kv + (key * 16 + swz(key, k * 2 + ((lane >> 3) & 1))) * 16));
            mma(acc[j], a, b[0], b[1]);
        }
    }
    float top[2];
#pragma unroll
    for (int u = 0; u < 2; ++u) {
        const int lo = low(g + u * 8);
        float m = -INFINITY;
#pragma unroll
        for (int j = 0; j < 8; ++j)
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                const int key = base + half * 64 + j * 8 + t * 2 + e;
                float& v = acc[j][2 * u + e];
                v = key >= lo && key < end ? v * scale : -INFINITY;
                m = fmaxf(m, v);
            }
        m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
        m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
        top[u] = m;
        if (t == 0) tops[((h * BLOCK + g + u * 8) * 2) + half] = m;
    }
    __syncthreads();
    // weights over the keys in Q's place, V in K's
    float mass[2];
#pragma unroll
    for (int u = 0; u < 2; ++u) {
        const int row = h * BLOCK + g + u * 8;
        const float m = fmaxf(top[u], tops[row * 2 + (half ^ 1)]);
        top[u] = m;
        mass[u] = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const bf16 w0 = __float2bfloat16_rn(m > -INFINITY ? expf(acc[j][2 * u] - m) : 0.0f);
            const bf16 w1 = __float2bfloat16_rn(m > -INFINITY ? expf(acc[j][2 * u + 1] - m) : 0.0f);
            mass[u] += __bfloat162float(w0) + __bfloat162float(w1);
            bf16* p = reinterpret_cast<bf16*>(qp + (row * 16 + swz(row, half * 8 + j)) * 16) + t * 2;
            p[0] = w0;
            p[1] = w1;
        }
        mass[u] += __shfl_xor_sync(0xffffffffu, mass[u], 1);
        mass[u] += __shfl_xor_sync(0xffffffffu, mass[u], 2);
    }
    load((size_t)sg.rows * kv_heads * 16);
    __syncthreads();
#pragma unroll
    for (int u = 0; u < 2; ++u)
        if (t == 0) tops[(h * BLOCK + g + u * 8) * 2 + half] = mass[u];
#pragma unroll
    for (int j = 0; j < 8; ++j)
#pragma unroll
        for (int e = 0; e < 4; ++e) acc[j][e] = 0.0f;
    // values: a warp takes one head's 16 rows on 64 of the dims
#pragma unroll
    for (int k = 0; k < CHUNK / 16; ++k) {
        uint32_t a[4];
        qmm_frag::ldmatrix4(a, smem_of(qp + (arow * 16 + swz(arow, k * 2 + (lane >> 4))) * 16));
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int key = k * 16 + (lane & 15);
            uint32_t b0, b1;
            ldmatrix2_trans(b0, b1, smem_of(kv + (key * 16 + swz(key, half * 8 + j)) * 16));
            mma(acc[j], a, b0, b1);
        }
    }
    __syncthreads();
#pragma unroll
    for (int u = 0; u < 2; ++u) {
        const int r = g + u * 8;
        const size_t at = slot(h, r);
        if (half == 0 && t == 0) {
            PM[at] = top[u];
            PL[at] = tops[(h * BLOCK + r) * 2] + tops[(h * BLOCK + r) * 2 + 1];
        }
#pragma unroll
        for (int j = 0; j < 8; ++j)
            *reinterpret_cast<float2*>(PO + at * D + half * 64 + j * 8 + t * 2) = make_float2(acc[j][2 * u], acc[j][2 * u + 1]);
    }
}

constexpr int TOPK = 16, TOPK_CHUNKS = 16, TOPK_LOADS = 8;

struct TopkArgs {
    uint32_t rows, vocab, k, stride;
};

template <int FAULT = NONE>
__device__ __forceinline__ bool beats(float a, int i, float b, int j) {
    return a > b || (a == b && (FAULT == TIES ? i > j : i < j));
}

// tf_fn_df2_topk16_part's winners: 16 thread groups' maxima bound the 16th best; only tokens at the bound are ranked.
template <int FAULT = NONE>
__device__ __forceinline__ void topk_part(const uint16_t* __restrict__ logits, TopkArgs a, float* __restrict__ pv,
                                          int* __restrict__ pi, int* __restrict__ pbad) {
    __shared__ float hv[THREADS], gm[TOPK];
    __shared__ int hi[THREADS], count, bad;
    const int row = blockIdx.x, chunk = blockIdx.y, t = threadIdx.x;
    const int span = (a.vocab + TOPK_CHUNKS - 1) / TOPK_CHUNKS, lo = chunk * span, end = min((int)a.vocab, lo + span);
    const size_t at = ((size_t)row * TOPK_CHUNKS + chunk) * TOPK;
    const uint16_t* x = logits + (size_t)row * a.stride;
    const int first = lo & ~7;
    uint4 held[TOPK_LOADS];
    float best = -INFINITY;
    int nonfinite = 0;
    if (t == 0) count = bad = 0;
    auto value = [&](int j, int e) {
        const uint32_t w = (&held[j].x)[e >> 1];
        return (e & 1) ? w & 0xffff0000u : w << 16;
    };
#pragma unroll
    for (int j = 0; j < TOPK_LOADS; ++j) {
        const int tok = first + (j * THREADS + t) * 8;
        if (tok >= end) continue;
        held[j] = *reinterpret_cast<const uint4*>(x + tok);
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            if (tok + e < lo || tok + e >= end) continue;
            const uint32_t v = value(j, e);
            nonfinite |= (v & 0x7f800000u) == 0x7f800000u;
            best = fmaxf(best, __uint_as_float(v));
        }
    }
#pragma unroll
    for (int d = 1; d < 16; d <<= 1) best = fmaxf(best, __shfl_xor_sync(0xffffffffu, best, d));
    if ((t & 15) == 0) gm[t >> 4] = best;
    __syncthreads();
    if (nonfinite) bad = 1;
    float bound = gm[t & 15];
#pragma unroll
    for (int d = 1; d < 16; d <<= 1) bound = fminf(bound, __shfl_xor_sync(0xffffffffu, bound, d));
#pragma unroll
    for (int j = 0; j < TOPK_LOADS; ++j) {
        const int tok = first + (j * THREADS + t) * 8;
        if (tok >= end) continue;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const float v = __uint_as_float(value(j, e));
            if (tok + e < lo || tok + e >= end || !(v >= bound)) continue;
            const int n = atomicAdd(&count, 1);
            if (n < THREADS) {
                hv[n] = v;
                hi[n] = tok + e;
            }
        }
    }
    __syncthreads();
    const int n = count;
    if (t == 0) pbad[row * TOPK_CHUNKS + chunk] = bad;
    if (bad) return;
    if (n <= THREADS) {
        if (t >= n) {
            if (t < TOPK) {
                pv[at + t] = -INFINITY;
                pi[at + t] = 0x7fffffff;
            }
            return;
        }
        int rank = 0;
        for (int i = 0; i < n; ++i) rank += beats<FAULT>(hv[i], hi[i], hv[t], hi[t]);
        if (rank < TOPK) {
            pv[at + rank] = hv[t];
            pi[at + rank] = hi[t];
        }
        return;
    }
    // ties past the list: the block takes its winners one at a time
    float last = INFINITY;
    int last_i = -1;
    for (int k = 0; k < TOPK; ++k) {
        float v = -INFINITY;
        int id = 0x7fffffff;
        for (int j = 0; j < TOPK_LOADS; ++j) {
            const int tok = first + (j * THREADS + t) * 8;
            for (int e = 0; e < 8 && tok < end; ++e) {
                if (tok + e < lo || tok + e >= end) continue;
                const float w = __uint_as_float(value(j, e));
                if (beats(last, last_i, w, tok + e) && beats(w, tok + e, v, id)) {
                    v = w;
                    id = tok + e;
                }
            }
        }
        hv[t] = v;
        hi[t] = id;
        __syncthreads();
        for (int d = THREADS / 2; d > 0; d >>= 1) {
            if (t < d && beats(hv[t + d], hi[t + d], hv[t], hi[t])) {
                hv[t] = hv[t + d];
                hi[t] = hi[t + d];
            }
            __syncthreads();
        }
        last = hv[0];
        last_i = hi[0];
        if (t == 0) {
            pv[at + k] = last;
            pi[at + k] = last_i;
        }
        __syncthreads();
    }
}

}  // namespace tf_mg_draft
