#pragma once

#include "../common/vec.hpp"
#include "common.hpp"

// Embedding rows, casts, sums, column copies and the draft projection.

namespace {

// An MLX code at index i of a packed row, including one that crosses two words (qwen_math._codes).
__device__ __forceinline__ uint32_t code_at(const uint32_t* row, int words, int bits, long long i) {
    long long bit = i * bits;
    int word = static_cast<int>(bit / 32), shift = static_cast<int>(bit % 32);
    uint64_t low = row[word];
    uint64_t high = (shift + bits > 32 && word + 1 < words) ? row[word + 1] : 0;
    uint64_t value = (low >> shift) | (high << ((32 - shift) & 31));
    return static_cast<uint32_t>(value & ((1u << bits) - 1u));
}

extern "C" __global__ void tf_embed_rows(const uint32_t* words, const void* scale, const void* bias, int scale_kind,
                                  const int* ids, int n, int bits, int group, int k, void* out, int out_kind) {
    long long i = gid();
    if (i >= static_cast<long long>(n) * k) return;
    int r = static_cast<int>(i / k), c = static_cast<int>(i % k);
    long long id = ids[r];
    int words_row = k * bits / 32, groups = k / group;
    float code = static_cast<float>(code_at(words + id * words_row, words_row, bits, c));
    float s = load(scale, scale_kind, id * groups + c / group);
    float b = load(bias, scale_kind, id * groups + c / group);
    float y = code * s;
    y = y + b;
    store(out, out_kind, i, y);
}

// Wave-per-32-cols BF16 affine embed (k % 32 == 0, group in {32, 64, 128}, 4-bit or 8-bit): 8 waves/block, 0 div/mod.
extern "C" __global__ void __launch_bounds__(256)
tf_embed_rows_wave32(const uint32_t* words, const uint16_t* scale, const uint16_t* bias, const int* ids,
                     int n, int bits, int group_shift, int k, uint16_t* out) {
    const int lane = threadIdx.x & 31;
    const int r = (blockIdx.x << 3) + (threadIdx.x >> 5);
    if (r >= n) return;
    const int c32 = blockIdx.y;
    const long long id = ids[r];
    const int groups = k >> group_shift;
    const int g = (c32 << 5) >> group_shift;
    const float s = bf16_to_float(scale[id * groups + g]);
    const float b = bf16_to_float(bias[id * groups + g]);
    const int words_row = (k >> 5) * bits;
    const uint32_t* row = words + id * words_row + c32 * bits;
    uint32_t c;
    if (bits == 4) {
        c = (row[lane >> 3] >> ((lane & 7) << 2)) & 0xfu;
    } else {
        c = (row[lane >> 2] >> ((lane & 3) << 3)) & 0xffu;
    }
    const float y = static_cast<float>(c) * s + b;
    out[static_cast<long long>(r) * k + (c32 << 5) + lane] = float_to_bf16(y);
}

// Wave-per-32-cols symmetric int8 Q8_0 gather (k % 32 == 0, group in {32, 64, 128}, fp16 scale): bit-exact dequant.
extern "C" __global__ void __launch_bounds__(256)
tf_embed_rows_q8_wave32(const int8_t* words, const __half* scale, const int* ids, int n, int group_shift, int k,
                        void* out, int out_kind) {
    const int lane = threadIdx.x & 31;
    const int r = (blockIdx.x << 3) + (threadIdx.x >> 5);
    if (r >= n) return;
    const int c32 = blockIdx.y;
    const long long id = ids[r];
    const int groups = k >> group_shift;
    const int g = (c32 << 5) >> group_shift;
    const float s = __half2float(scale[id * groups + g]);
    const int col = (c32 << 5) + lane;
    const float y = static_cast<float>(words[id * k + col]) * s;
    store(out, out_kind, static_cast<long long>(r) * k + col, y);
}

// Wave-per-row zero-copy sharded symmetric int8 Q8_0 gather (k % 32 == 0, group in {32, 64, 128}, fp16 scale).
// Reads int8 rows and fp16 scales directly from device-mapped host shards over PCIe; bit-exact to q8_wave32.
extern "C" __global__ void __launch_bounds__(256)
tf_embed_rows_q8_sharded(const int8_t* const* shard_words, const __half* const* shard_scales,
                         const uint32_t* starts, uint32_t num_shards, uint32_t wide, uint32_t narrow, uint32_t extra,
                         const uint32_t* ids, int n, int group_shift, int k, void* out, int out_kind) {
    const int lane = threadIdx.x & 31;
    const int r = (blockIdx.x << 3) + (threadIdx.x >> 5);
    if (r >= n) return;
    const uint32_t id = ids[r];
    if (id >= starts[num_shards]) return;
    uint32_t s, row;
    if (wide != 0) {
        const uint32_t first = wide * extra;
        if (id < first) {
            s = id / wide;
            row = id % wide;
        } else {
            const uint32_t rem = id - first;
            s = extra + rem / narrow;
            row = rem % narrow;
        }
    } else {
        uint32_t lo = 0, hi = num_shards;
        while (lo + 1 < hi) {
            const uint32_t mid = (lo + hi) >> 1;
            if (starts[mid] <= id) lo = mid;
            else hi = mid;
        }
        s = lo;
        row = id - starts[lo];
    }
    if (s >= num_shards) return;
    const int8_t* w_row = shard_words[s] + static_cast<size_t>(row) * k;
    const int groups = k >> group_shift;
    const __half* s_row = shard_scales[s] + static_cast<size_t>(row) * groups;
    const size_t out_row = static_cast<size_t>(r) * k;
    for (int base = 0; base < k; base += 128) {
        const int col = base + (lane << 2);
        if (col < k) {
            const uint32_t packed = *reinterpret_cast<const uint32_t*>(w_row + col);
            const float sc = __half2float(s_row[col >> group_shift]);
            const float y0 = static_cast<float>(static_cast<int8_t>(packed & 0xffu)) * sc;
            const float y1 = static_cast<float>(static_cast<int8_t>((packed >> 8) & 0xffu)) * sc;
            const float y2 = static_cast<float>(static_cast<int8_t>((packed >> 16) & 0xffu)) * sc;
            const float y3 = static_cast<float>(static_cast<int8_t>((packed >> 24) & 0xffu)) * sc;
            if (out_kind == 2) {
                const uint32_t lo = static_cast<uint32_t>(float_to_bf16(y0)) |
                                    (static_cast<uint32_t>(float_to_bf16(y1)) << 16);
                const uint32_t hi = static_cast<uint32_t>(float_to_bf16(y2)) |
                                    (static_cast<uint32_t>(float_to_bf16(y3)) << 16);
                *reinterpret_cast<uint2*>(static_cast<uint16_t*>(out) + out_row + col) = make_uint2(lo, hi);
            } else {
                store(out, out_kind, static_cast<long long>(out_row + col + 0), y0);
                store(out, out_kind, static_cast<long long>(out_row + col + 1), y1);
                store(out, out_kind, static_cast<long long>(out_row + col + 2), y2);
                store(out, out_kind, static_cast<long long>(out_row + col + 3), y3);
            }
        }
    }
}

// The float gather: rows of an fp32 table (an embedding kept unquantized), written in the activation type.
// Rows `ids` of a float table stored as `table_kind` (fp32, or BF16 / FP16 as a checkpoint stores them).
extern "C" __global__ void tf_embed_dense(const void* table, int table_kind, const int* ids, int n, int k, void* out,
                                          int out_kind) {
    long long i = gid();
    if (i >= static_cast<long long>(n) * k) return;
    int r = static_cast<int>(i / k), c = static_cast<int>(i % k);
    store(out, out_kind, i, load(table, table_kind, static_cast<long long>(ids[r]) * k + c));
}

// Vectorized 128-bit BF16-to-BF16 gather with optional stream broadcast (`copies` identical rows from one table read).
extern "C" __global__ void __launch_bounds__(256)
tf_embed_dense_bf16(const uint16_t* table, const int* ids, int rows, int id_stride, int copies, int k, uint16_t* out,
                    int out_row_stride, int out_stream_stride) {
    const int r = blockIdx.x;
    const int c8 = blockIdx.y * 256 + threadIdx.x;
    const int k8 = k >> 3;
    if (r >= rows || c8 >= k8) return;
    const long long id = ids[static_cast<long long>(r) * id_stride];
    const tf::rocm::u32x4 v = reinterpret_cast<const tf::rocm::u32x4*>(table + id * k)[c8];
    const long long rs = (out_row_stride > 0) ? static_cast<long long>(out_row_stride) : static_cast<long long>(copies) * k;
    const long long ss = (out_stream_stride > 0) ? static_cast<long long>(out_stream_stride) : static_cast<long long>(k);
    for (int s = 0; s < copies; ++s) {
        reinterpret_cast<tf::rocm::u32x4*>(out + static_cast<long long>(s) * ss + static_cast<long long>(r) * rs)[c8] = v;
    }
}

extern "C" __global__ void tf_cast(const void* src, int skind, void* dst, int dkind, long long n) {
    long long i = gid();
    if (i < n) store(dst, dkind, i, load(src, skind, i));
}

extern "C" __global__ void tf_silu_mul(const void* gate, const void* up, void* out, int kind, long long n) {
    long long i = gid();
    if (i >= n) return;
    float s = rounded(silu(load(gate, kind, i)), kind);
    store(out, kind, i, s * load(up, kind, i));
}

extern "C" __global__ void tf_add(const void* x, const void* y, void* out, int kind, long long n) {
    long long i = gid();
    if (i < n) store(out, kind, i, load(x, kind, i) + load(y, kind, i));
}

// rows of `cols` values from a source with row stride `stride` at column `offset`, kept in kind.
extern "C" __global__ void tf_copy_cols(const void* src, long long stride, int offset, void* dst, int kind, int rows,
                                 int cols) {
    long long i = gid();
    if (i >= static_cast<long long>(rows) * cols) return;
    long long r = i / cols;
    int c = static_cast<int>(i % cols);
    long long from = r * stride + offset + c;
    if (kind == 0) static_cast<float*>(dst)[i] = static_cast<const float*>(src)[from];
    else static_cast<uint16_t*>(dst)[i] = static_cast<const uint16_t*>(src)[from];
}

// y[r, n] = x[r, :] . w[n, :] over fp32 weights (MTP fc), a wave a value; drafts only, so the sum order is free.
extern "C" __global__ void tf_dense_rows(const void* x, int kind, const float* w, void* out, int rows, int n, int k) {
    int col = blockIdx.x, r = blockIdx.y;
    if (col >= n || r >= rows) return;
    float acc = 0.0f;
    for (int i = threadIdx.x; i < k; i += 32) acc += load(x, kind, static_cast<long long>(r) * k + i) * w[static_cast<long long>(col) * k + i];
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor(acc, off, 32);
    if (threadIdx.x == 0) store(out, kind, static_cast<long long>(r) * n + col, acc);
}

}  // namespace
