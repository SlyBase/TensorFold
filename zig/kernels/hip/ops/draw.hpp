#pragma once

#include "common/arch.hpp"
#include "common.hpp"

// Argmax and top-k of logits rows.

namespace {

constexpr int kThreads = 1024;
constexpr int kWaves = kThreads / 32;

__device__ __forceinline__ float widen(uint16_t bits, int kind) {
    if (kind == 1) return __half2float(__ushort_as_half(bits));
    return __uint_as_float(static_cast<uint32_t>(bits) << 16);
}

// torch's argmax order: a NaN beats every value, then the larger value, then the lower index.
__device__ __forceinline__ bool better(float a, int ia, float b, int ib) { return argmaxBetter(a, ia, b, ib); }

extern "C" __global__ void tf_argmax(const uint16_t* logits, int kind, int n, int* out) {
    const uint16_t* row = logits + static_cast<long long>(blockIdx.x) * n;
    float top = 0.0f;
    int at = -1;
    for (int i = threadIdx.x; i < n; i += kThreads) {
        float v = widen(row[i], kind);
        if (at < 0 || better(v, i, top, at)) {
            top = v;
            at = i;
        }
    }
    __shared__ float sv[kThreads];
    __shared__ int si[kThreads];
    sv[threadIdx.x] = top;
    si[threadIdx.x] = at;
    __syncthreads();
    for (int stride = kThreads / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            int j = threadIdx.x + stride;
            if (si[j] >= 0 && (si[threadIdx.x] < 0 || better(sv[j], si[j], sv[threadIdx.x], si[threadIdx.x]))) {
                sv[threadIdx.x] = sv[j];
                si[threadIdx.x] = si[j];
            }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) out[blockIdx.x] = si[0];
}

constexpr int kPartThreads = 256;

// tf_argmax over part p of each row (`per` values): its best value and index; `better` is a total order.
extern "C" __global__ void __launch_bounds__(kPartThreads)
    tf_argmax_part(const uint16_t* logits, int kind, int n, int per, float* part_v, int* part_i) {
    const uint16_t* row = logits + static_cast<long long>(blockIdx.y) * n;
    const int from = blockIdx.x * per, to = from + per < n ? from + per : n;
    float top = 0.0f;
    int at = -1;
    for (int i = from + threadIdx.x; i < to; i += kPartThreads) {
        float v = widen(row[i], kind);
        if (at < 0 || better(v, i, top, at)) {
            top = v;
            at = i;
        }
    }
    __shared__ float sv[kPartThreads];
    __shared__ int si[kPartThreads];
    sv[threadIdx.x] = top;
    si[threadIdx.x] = at;
    __syncthreads();
    for (int stride = kPartThreads / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            int j = threadIdx.x + stride;
            if (si[j] >= 0 && (si[threadIdx.x] < 0 || better(sv[j], si[j], sv[threadIdx.x], si[threadIdx.x]))) {
                sv[threadIdx.x] = sv[j];
                si[threadIdx.x] = si[j];
            }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        part_v[blockIdx.y * gridDim.x + blockIdx.x] = sv[0];
        part_i[blockIdx.y * gridDim.x + blockIdx.x] = si[0];
    }
}

// tf_argmax_part with structured output's bits: a token whose bit is clear (row r's `words` words at bits + r * words)
// counts as -inf, as the host's mask writes it before its argmax.
extern "C" __global__ void __launch_bounds__(kPartThreads)
    tf_argmax_part_masked(const uint16_t* logits, int kind, int n, int per, const uint32_t* bits, int words, float* part_v,
                          int* part_i) {
    const uint16_t* row = logits + static_cast<long long>(blockIdx.y) * n;
    const uint32_t* allow = bits + static_cast<long long>(blockIdx.y) * words;
    const int from = blockIdx.x * per, to = from + per < n ? from + per : n;
    float top = 0.0f;
    int at = -1;
    for (int i = from + threadIdx.x; i < to; i += kPartThreads) {
        const int w = i >> 5;
        const bool ok = w < words && ((allow[w] >> (i & 31)) & 1u) != 0;
        float v = ok ? widen(row[i], kind) : -__builtin_inff();
        if (at < 0 || better(v, i, top, at)) {
            top = v;
            at = i;
        }
    }
    __shared__ float sv[kPartThreads];
    __shared__ int si[kPartThreads];
    sv[threadIdx.x] = top;
    si[threadIdx.x] = at;
    __syncthreads();
    for (int stride = kPartThreads / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            int j = threadIdx.x + stride;
            if (si[j] >= 0 && (si[threadIdx.x] < 0 || better(sv[j], si[j], sv[threadIdx.x], si[threadIdx.x]))) {
                sv[threadIdx.x] = sv[j];
                si[threadIdx.x] = si[j];
            }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        part_v[blockIdx.y * gridDim.x + blockIdx.x] = sv[0];
        part_i[blockIdx.y * gridDim.x + blockIdx.x] = si[0];
    }
}

// The best of a row's `parts` candidates (tf_argmax_part's): the row's tf_argmax.
extern "C" __global__ void __launch_bounds__(kPartThreads)
    tf_argmax_join(const float* part_v, const int* part_i, int parts, int* out) {
    float top = 0.0f;
    int at = -1;
    for (int p = threadIdx.x; p < parts; p += kPartThreads) {
        const float v = part_v[blockIdx.x * parts + p];
        const int i = part_i[blockIdx.x * parts + p];
        if (i >= 0 && (at < 0 || better(v, i, top, at))) {
            top = v;
            at = i;
        }
    }
    __shared__ float sv[kPartThreads];
    __shared__ int si[kPartThreads];
    sv[threadIdx.x] = top;
    si[threadIdx.x] = at;
    __syncthreads();
    for (int stride = kPartThreads / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            int j = threadIdx.x + stride;
            if (si[j] >= 0 && (si[threadIdx.x] < 0 || better(sv[j], si[j], sv[threadIdx.x], si[threadIdx.x]))) {
                sv[threadIdx.x] = sv[j];
                si[threadIdx.x] = si[j];
            }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) out[blockIdx.x] = si[0];
}

// A monotone 16-bit key of a value's bits (-0 and +0 share one), so equal keys are equal values.
__device__ __forceinline__ uint32_t order_key(uint16_t bits) {
    if (bits == 0x8000) bits = 0;
    return (bits & 0x8000) ? (~bits & 0xffffu) : (bits | 0x8000u);
}

// Row r's ks[r] largest by (value desc, id asc): two histograms of the k-th key, then one ordered compaction.
// Each thread takes V consecutive ids (V = 8: one 16-byte load), a wave adds equal keys to the histogram as one atomic,
// and the compaction skips any stretch of ids with no pick after a single block vote.

// One wave's buckets b (where `valid`) into hist, one LDS atomic for each distinct bucket.
__device__ __forceinline__ void topk_hist_add(int* hist, uint32_t b, bool valid, int lane) {
    unsigned long long act = __ballot(valid);
    while (act) {
        const int leader = __ffsll(act) - 1;
        const uint32_t lb = __shfl(b, leader, 32);
        const unsigned long long same = __ballot(valid && b == lb) & act;
        if (lane == leader) atomicAdd(&hist[lb], __popcll(same));
        act &= ~same;
    }
}

template <int V>
__device__ __forceinline__ void topk_load(const uint16_t* row, long long i0, int n, uint16_t (&bits)[V],
                                          bool (&ok)[V]) {
    if constexpr (V == 8) {
        const bool in = i0 < n;
        uint4 w = make_uint4(0, 0, 0, 0);
        if (in) w = *reinterpret_cast<const uint4*>(row + i0);
        const uint32_t u[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            bits[j] = static_cast<uint16_t>((u[j >> 1] >> (16 * (j & 1))) & 0xffffu);
            ok[j] = in;
        }
    } else {
#pragma unroll
        for (int j = 0; j < V; ++j) {
            ok[j] = i0 + j < n;
            bits[j] = ok[j] ? row[i0 + j] : 0;
        }
    }
}

// Inclusive scan of x over the wave's lanes.
__device__ __forceinline__ int topk_wave_scan(int x, int lane) {
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        const int y = __shfl_up(x, d, 32);
        if (lane >= d) x += y;
    }
    return x;
}

template <int V>
__device__ __forceinline__ void topk_row(const uint16_t* row, int n, int k, int* ids, uint16_t* values) {
    __shared__ int hist[256];
    __shared__ int pick[4];  // high byte, low byte, count above, count of the k-th key to take
    __shared__ int wave_gt[kWaves], wave_eq[kWaves];
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    const int span = kThreads * V;
    for (int i = threadIdx.x; i < 256; i += kThreads) hist[i] = 0;
    __syncthreads();
    for (int base = 0; base < n; base += span) {
        uint16_t bits[V];
        bool ok[V];
        topk_load<V>(row, base + static_cast<long long>(threadIdx.x) * V, n, bits, ok);
#pragma unroll
        for (int j = 0; j < V; ++j) topk_hist_add(hist, order_key(bits[j]) >> 8, ok[j], lane);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        int above = 0, b = 255;
        for (; b > 0 && above + hist[b] < k; --b) above += hist[b];
        pick[0] = b;
        pick[2] = above;
    }
    __syncthreads();
    for (int i = threadIdx.x; i < 256; i += kThreads) hist[i] = 0;
    __syncthreads();
    const uint32_t high = pick[0];
    for (int base = 0; base < n; base += span) {
        uint16_t bits[V];
        bool ok[V];
        topk_load<V>(row, base + static_cast<long long>(threadIdx.x) * V, n, bits, ok);
#pragma unroll
        for (int j = 0; j < V; ++j) {
            const uint32_t key = order_key(bits[j]);
            topk_hist_add(hist, key & 255u, ok[j] && (key >> 8) == high, lane);
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        int above = pick[2], b = 255;
        for (; b > 0 && above + hist[b] < k; --b) above += hist[b];
        pick[1] = b;
        pick[2] = above;      // the keys above the k-th
        pick[3] = k - above;  // how many of the k-th's to take, lowest ids first
    }
    __syncthreads();
    const uint32_t kth = (high << 8) | static_cast<uint32_t>(pick[1]);
    const int above = pick[2], take = pick[3];
    int seen_gt = 0, seen_eq = 0;
    for (int base = 0; base < n; base += span) {
        const long long i0 = base + static_cast<long long>(threadIdx.x) * V;
        uint16_t bits[V];
        bool ok[V];
        topk_load<V>(row, i0, n, bits, ok);
        int n_gt = 0, n_eq = 0;
#pragma unroll
        for (int j = 0; j < V; ++j) {
            const uint32_t key = order_key(bits[j]);
            n_gt += ok[j] && key > kth;
            n_eq += ok[j] && key == kth;
        }
        if (!__syncthreads_or(n_gt | n_eq)) continue;  // no pick in these ids: nothing to place
        const int s_gt = topk_wave_scan(n_gt, lane), s_eq = topk_wave_scan(n_eq, lane);
        if (lane == 31) {
            wave_gt[wave] = s_gt;
            wave_eq[wave] = s_eq;
        }
        __syncthreads();
        int gt_at = seen_gt + s_gt - n_gt, eq_at = seen_eq + s_eq - n_eq;
        for (int w = 0; w < wave; ++w) {
            gt_at += wave_gt[w];
            eq_at += wave_eq[w];
        }
#pragma unroll
        for (int j = 0; j < V; ++j) {
            const uint32_t key = order_key(bits[j]);
            if (ok[j] && key > kth) {
                ids[gt_at] = static_cast<int>(i0 + j);
                values[gt_at] = bits[j];
                ++gt_at;
            } else if (ok[j] && key == kth) {
                if (eq_at < take) {
                    ids[above + eq_at] = static_cast<int>(i0 + j);
                    values[above + eq_at] = bits[j];
                }
                ++eq_at;
            }
        }
        for (int w = 0; w < kWaves; ++w) {
            seen_gt += wave_gt[w];
            seen_eq += wave_eq[w];
        }
        __syncthreads();
        if (seen_eq >= take && seen_gt >= above) break;
    }
}

// Total order matching tf_topk: larger order_key wins; equal order_key picks lower token id.
__device__ __forceinline__ bool topk_better(uint32_t ka, int ia, uint32_t kb, int ib) {
    return ka > kb || (ka == kb && ia < ib);
}

constexpr int kMergeMaxK = 64;

// Merges tail_n logits at global ids [tail_offset, tail_offset + tail_n) into each row's ks[r] winners.
extern "C" __global__ void __launch_bounds__(32)
tf_topk_merge_tail(const uint16_t* tail_logits, int tail_n, int tail_offset, const int* ks, int stride, int* ids,
                   uint16_t* values) {
    const int r = blockIdx.x, lane = threadIdx.x, k = ks[r];
    if (k <= 0 || k > kMergeMaxK || k > stride || tail_n <= 0) return;
    __shared__ uint32_t sk[kMergeMaxK];
    __shared__ int si[kMergeMaxK];
    __shared__ uint16_t sb[kMergeMaxK];
    __shared__ uint32_t ck[32];
    __shared__ int ci[32];
    __shared__ uint16_t cb[32];

    const long long out_base = static_cast<long long>(r) * stride;
    for (int i = lane; i < k; i += 32) {
        const uint16_t bits = values[out_base + i];
        si[i] = ids[out_base + i];
        sb[i] = bits;
        sk[i] = order_key(bits);
    }
    __syncthreads();

    int w_pos = 0;
    uint32_t w_key = 0;
    int w_id = 0;
    if (lane == 0) {
        w_key = sk[0];
        w_id = si[0];
        for (int i = 1; i < k; ++i) {
            if (topk_better(w_key, w_id, sk[i], si[i])) {
                w_pos = i;
                w_key = sk[i];
                w_id = si[i];
            }
        }
    }
    w_key = __shfl(w_key, 0, 32);
    w_id = __shfl(w_id, 0, 32);

    const uint16_t* row = tail_logits + static_cast<long long>(r) * tail_n;
    for (int base = 0; base < tail_n; base += 32) {
        const int j = base + lane;
        const bool active = j < tail_n;
        const uint16_t bits = active ? row[j] : 0;
        const uint32_t key = order_key(bits);
        const int id = active ? (tail_offset + j) : 0;
        const bool beats = active && topk_better(key, id, w_key, w_id);
        unsigned long long mask = __ballot(beats);
        if (mask == 0ull) continue;
        if (beats) {
            ck[lane] = key;
            ci[lane] = id;
            cb[lane] = bits;
        }
        __syncthreads();
        if (lane == 0) {
            while (mask != 0ull) {
                const int l = __ffsll(mask) - 1;
                mask &= mask - 1ull;
                if (topk_better(ck[l], ci[l], w_key, w_id)) {
                    sk[w_pos] = ck[l];
                    si[w_pos] = ci[l];
                    sb[w_pos] = cb[l];
                    w_pos = 0;
                    w_key = sk[0];
                    w_id = si[0];
                    for (int i = 1; i < k; ++i) {
                        if (topk_better(w_key, w_id, sk[i], si[i])) {
                            w_pos = i;
                            w_key = sk[i];
                            w_id = si[i];
                        }
                    }
                }
            }
        }
        __syncthreads();
        w_key = __shfl(w_key, 0, 32);
        w_id = __shfl(w_id, 0, 32);
    }

    // Sort k winners by (order_key desc, id asc) so equal logits keep lowest token id first.
    if (lane == 0) {
        for (int i = 1; i < k; ++i) {
            const uint32_t key = sk[i];
            const int id = si[i];
            const uint16_t bits = sb[i];
            int j = i - 1;
            while (j >= 0 && topk_better(key, id, sk[j], si[j])) {
                sk[j + 1] = sk[j];
                si[j + 1] = si[j];
                sb[j + 1] = sb[j];
                --j;
            }
            sk[j + 1] = key;
            si[j + 1] = id;
            sb[j + 1] = bits;
        }
    }
    __syncthreads();
    for (int i = lane; i < k; i += 32) {
        ids[out_base + i] = si[i];
        values[out_base + i] = sb[i];
    }
}

extern "C" __global__ void __launch_bounds__(kThreads)
    tf_topk(const uint16_t* logits, int n, int row_stride, const int* ks, int stride, int* ids, uint16_t* values) {
    const int r = blockIdx.x, k = ks[r];
    if (k <= 0) return;
    const uint16_t* row = logits + static_cast<long long>(r) * row_stride;
    int* out_ids = ids + static_cast<long long>(r) * stride;
    uint16_t* out_vals = values + static_cast<long long>(r) * stride;
    if (n % 8 == 0 && row_stride % 8 == 0 && (reinterpret_cast<uintptr_t>(logits) & 15u) == 0) topk_row<8>(row, n, k, out_ids, out_vals);
    else topk_row<1>(row, n, k, out_ids, out_vals);
}

// tf_topk over a wide row in three launches. A candidate packs order_key above ~id (larger is better, 0 is none);
// the k-th best of the parts' bests bounds the row's k-th from below, so every pick is at or above it.
constexpr int kTopPartThreads = 256, kTopPer = 8 * kTopPartThreads, kTopCap = 2048;

__device__ __forceinline__ unsigned long long topk_pack(uint16_t bits, int id) {
    return (static_cast<unsigned long long>(order_key(bits)) << 32) | static_cast<uint32_t>(~id);
}

__device__ __forceinline__ unsigned long long topk_umax(unsigned long long a, unsigned long long b) {
    return a > b ? a : b;
}

__device__ __forceinline__ void topk_part_load(const uint16_t* logits, const uint16_t* row, int n, int row_stride, long long i0,
                                               uint16_t (&bits)[8], bool (&ok)[8]) {
    if (n % 8 == 0 && row_stride % 8 == 0 && (reinterpret_cast<uintptr_t>(logits) & 15u) == 0) {
        topk_load<8>(row, i0, n, bits, ok);
        return;
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        ok[j] = i0 + j < n;
        bits[j] = ok[j] ? row[i0 + j] : 0;
    }
}

// Each part's best candidate into part_best[r * parts + p]; part 0 zeroes the row's candidate count.
extern "C" __global__ void __launch_bounds__(kTopPartThreads)
    tf_topk_part(const uint16_t* logits, int n, int row_stride, const int* ks, unsigned long long* part_best, int* counts) {
    const int r = blockIdx.y;
    if (ks[r] <= 0) return;
    if (blockIdx.x == 0 && threadIdx.x == 0) counts[r] = 0;
    const long long i0 = static_cast<long long>(blockIdx.x) * kTopPer + 8 * threadIdx.x;
    uint16_t bits[8];
    bool ok[8];
    topk_part_load(logits, logits + static_cast<long long>(r) * row_stride, n, row_stride, i0, bits, ok);
    unsigned long long b = 0ull;
#pragma unroll
    for (int j = 0; j < 8; ++j)
        if (ok[j]) b = topk_umax(b, topk_pack(bits[j], static_cast<int>(i0 + j)));
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) b = topk_umax(b, __shfl_xor(b, d, 32));
    __shared__ unsigned long long wave_best[kTopPartThreads / 32];
    if ((threadIdx.x & 31) == 0) wave_best[threadIdx.x >> 5] = b;
    __syncthreads();
    if (threadIdx.x == 0) {
#pragma unroll
        for (int w = 1; w < kTopPartThreads / 32; ++w) b = topk_umax(b, wave_best[w]);
        part_best[static_cast<long long>(r) * gridDim.x + blockIdx.x] = b;
    }
}

// The k-th best of the row's part bests (wave 0), then every candidate at or above it appended to the row's list.
extern "C" __global__ void __launch_bounds__(kTopPartThreads)
    tf_topk_filter(const uint16_t* logits, int n, int row_stride, const int* ks, const unsigned long long* part_best, int* counts,
                   unsigned long long* cand_u, uint16_t* cand_b) {
    const int r = blockIdx.y, k = ks[r], parts = gridDim.x;
    if (k <= 0) return;
    __shared__ unsigned long long floor_u;
    if (threadIdx.x < 32) {
        const int lane = threadIdx.x;
        unsigned long long mine[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int p = lane + 32 * j;
            mine[j] = p < parts ? part_best[static_cast<long long>(r) * parts + p] : 0ull;
        }
        unsigned long long cut = 0ull;
        for (int s = 0; s < k; ++s) {
            unsigned long long b = 0ull;
#pragma unroll
            for (int j = 0; j < 4; ++j) b = topk_umax(b, mine[j]);
#pragma unroll
            for (int d = 16; d > 0; d >>= 1) b = topk_umax(b, __shfl_xor(b, d, 32));
            cut = b;
#pragma unroll
            for (int j = 0; j < 4; ++j)
                if (mine[j] == b) mine[j] = 0ull;
        }
        if (lane == 0) floor_u = cut;
    }
    __syncthreads();
    const unsigned long long cut = floor_u;
    const long long i0 = static_cast<long long>(blockIdx.x) * kTopPer + 8 * threadIdx.x;
    uint16_t bits[8];
    bool ok[8];
    topk_part_load(logits, logits + static_cast<long long>(r) * row_stride, n, row_stride, i0, bits, ok);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        if (!ok[j]) continue;
        const unsigned long long u = topk_pack(bits[j], static_cast<int>(i0 + j));
        if (u < cut) continue;
        const int at = atomicAdd(&counts[r], 1);
        if (at < kTopCap) {
            cand_u[static_cast<long long>(r) * kTopCap + at] = u;
            cand_b[static_cast<long long>(r) * kTopCap + at] = bits[j];
        }
    }
}

// Row r's ks[r] best of its candidates by rank, laid out as tf_topk lays them: the keys above the k-th by id, then the
// k-th key's lowest ids. Past kTopCap candidates (a row of ties) the row takes tf_topk's own pass instead.
extern "C" __global__ void __launch_bounds__(kThreads)
    tf_topk_join(const uint16_t* logits, int n, int row_stride, const int* ks, const int* counts, const unsigned long long* cand_u,
                 const uint16_t* cand_b, int stride, int* ids, uint16_t* values) {
    const int r = blockIdx.x, k = ks[r];
    if (k <= 0) return;
    int* oi = ids + static_cast<long long>(r) * stride;
    uint16_t* ov = values + static_cast<long long>(r) * stride;
    const int m = counts[r];
    if (m > kTopCap || m < k) {
        const uint16_t* row = logits + static_cast<long long>(r) * row_stride;
        if (n % 8 == 0 && row_stride % 8 == 0 && (reinterpret_cast<uintptr_t>(logits) & 15u) == 0) topk_row<8>(row, n, k, oi, ov);
        else topk_row<1>(row, n, k, oi, ov);
        return;
    }
    __shared__ unsigned long long cu[kTopCap];
    for (int i = threadIdx.x; i < m; i += kThreads) cu[i] = cand_u[static_cast<long long>(r) * kTopCap + i];
    __syncthreads();
    __shared__ int pick[kThreads / 32];
    for (int i = threadIdx.x; i < m; i += kThreads) {
        const unsigned long long u = cu[i];
        int rank = 0;
        for (int j = 0; j < m; ++j) rank += cu[j] > u;
        if (rank < k) pick[rank] = i;
    }
    __syncthreads();
    if (threadIdx.x != 0) return;
    const uint32_t kth = static_cast<uint32_t>(cu[pick[k - 1]] >> 32);
    int above = 0;
    while (above < k && static_cast<uint32_t>(cu[pick[above]] >> 32) > kth) ++above;
    for (int s = 0; s < above; ++s) {
        const int c = pick[s], id = static_cast<int>(~static_cast<uint32_t>(cu[c]));
        int at = s;
        while (at > 0 && oi[at - 1] > id) {
            oi[at] = oi[at - 1];
            ov[at] = ov[at - 1];
            --at;
        }
        oi[at] = id;
        ov[at] = cand_b[static_cast<long long>(r) * kTopCap + c];
    }
    for (int s = above; s < k; ++s) {
        const int c = pick[s];
        oi[s] = static_cast<int>(~static_cast<uint32_t>(cu[c]));
        ov[s] = cand_b[static_cast<long long>(r) * kTopCap + c];
    }
}

}  // namespace
