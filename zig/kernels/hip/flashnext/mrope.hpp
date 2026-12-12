#pragma once

#include "streams.hpp"

// Interleaved M-RoPE [11, 11, 10] variants of QK norm+rope and indexer key pooling for multimodal prompts.

namespace {

__device__ __forceinline__ int fn_mrope_coord(int logical, int pair, const int* rope_pos, int rope_n, int rope_delta) {
    if (logical >= rope_n) return logical + rope_delta;
    const int ax = (pair % 3 == 1 && pair < 33) ? 1 : ((pair % 3 == 2 && pair < 30) ? 2 : 0);
    return rope_pos[static_cast<long long>(logical) * 3 + ax];
}

// Identical to tf_qk_rope, except rotary angle uses 3D M-RoPE positions for logical < rope_n, else logical + delta.
extern "C" __global__ void __launch_bounds__(256)
tf_fn_qk_mrope(const void* src, int kind, long long s_row, int s_head, const float* weight, float eps, int rows,
               int heads, int width, int rotary, float theta, const int* pos, const int* rope_pos, int rope_n,
               int rope_delta, float* wide, void* cache, int total) {
    constexpr int kMost = 512 / 32;
    __shared__ float row_v[8][512];
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    const int g = blockIdx.x * 8 + wave;
    const bool live = g < rows * heads;
    const int r = live ? g / heads : 0, h = live ? g % heads : 0;
    const long long at = r * s_row + static_cast<long long>(h) * s_head;
    float v[kMost];
    float sum = 0.f;
#pragma unroll
    for (int j = 0; j < kMost; ++j) {
        const int i = lane + 32 * j;
        v[j] = live && i < width ? load(src, kind, at + i) : 0.f;
        if (i < width) sum += v[j] * v[j];
    }
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) sum += __shfl_xor(sum, mask, 32);
    const float inv = rsqrtf(__shfl(sum, 0, 32) / static_cast<float>(width) + eps);
#pragma unroll
    for (int j = 0; j < kMost; ++j) {
        const int i = lane + 32 * j;
        if (i < width) row_v[wave][i] = rounded(v[j] * inv * weight[i], kind);
    }
    __syncthreads();
    if (!live) return;
    const int p = pos[r];
    const int half = rotary >> 1;
    float* out = wide ? wide + static_cast<long long>(g) * width : nullptr;
    const long long slot = (static_cast<long long>(h) * total + p) * width;
    auto put = [&](int i, float value) {
        value = rounded(value, kind);
        if (out) out[i] = value;
        if (cache) store(cache, kind, slot + i, value);
    };
    for (int i = lane; i < half; i += 32) {
        const float freq = 1.f / powf(theta, static_cast<float>(i) / static_cast<float>(half));
        const int coord = fn_mrope_coord(p, i, rope_pos, rope_n, rope_delta);
        const float ang = static_cast<float>(coord) * freq;
        const float c = cosf(ang), sn = sinf(ang);
        const float x1 = row_v[wave][i], x2 = row_v[wave][half + i];
        put(i, x1 * c - x2 * sn);
        put(half + i, x1 * sn + x2 * c);
    }
    for (int i = rotary + lane; i < width; i += 32) put(i, row_v[wave][i]);
}

// Identical to tf_fn_idx_pool, except block b's first token (b * ratio) uses 3D M-RoPE coordinates.
extern "C" __global__ void __launch_bounds__(kFnThreads)
tf_fn_idx_pool_mrope(const void* raw, void* pooled, const float* scale, int kind, int first, const int* pos,
                     const int* rope_pos, int rope_n, int rope_delta, int dims, int ratio, int rotary, float theta,
                     float eps) {
    __shared__ float scratch[kFnWaves];
    __shared__ float normed[kFnThreads];
    const int end = pos ? pos[blockIdx.x] + 1 : 0;
    if (pos && end % ratio != 0) return;
    const int b = pos ? end / ratio - 1 : first + blockIdx.x, d = threadIdx.x;
    const long long slot = pos ? b : blockIdx.x;
    float x = 0.f;
    if (d < dims) {
        float m = 0.f;
        for (int k = 0; k < ratio; ++k) m += load(raw, kind, (static_cast<long long>(b) * ratio + k) * dims + d);
        x = rounded(m / static_cast<float>(ratio), kind);
    }
    const float rinv = rsqrtf(fn_block_sum(x * x, scratch) / static_cast<float>(dims) + eps);
    if (d < dims) normed[d] = rounded(x * rinv * scale[d], kind);
    __syncthreads();
    if (d >= dims) return;
    const int half = rotary >> 1;
    float y = normed[d];
    if (d < rotary) {
        const int f = d < half ? d : d - half;
        const float freq = 1.f / powf(theta, static_cast<float>(f) / static_cast<float>(half));
        const int coord = fn_mrope_coord(b * ratio, f, rope_pos, rope_n, rope_delta);
        const float ang = static_cast<float>(coord) * freq;
        const float c = cosf(ang), s = sinf(ang);
        y = d < half ? normed[f] * c - normed[f + half] * s : normed[f] * s + normed[f + half] * c;
    }
    store(pooled, kind, slot * dims + d, rounded(y, kind));
}

// tf_fn_idx_pool_strided with each block rotated at its M-RoPE coordinates (an image's rows, then row + delta).
extern "C" __global__ void __launch_bounds__(kFnThreads)
tf_fn_idx_pool_strided_mrope(const void* src, int row_stride, int col_off, int src_row0, void* pooled,
                             const float* scale, int kind, int first, int dims, int ratio, int rotary, float theta,
                             float eps, const int* rope_pos, int rope_n, int rope_delta) {
    __shared__ float scratch[kFnWaves];
    __shared__ float normed[kFnThreads];
    const int x = blockIdx.x;
    const int b = first + x;
    const long long row0 = static_cast<long long>(src_row0) + static_cast<long long>(x) * ratio;
    fn_idx_pool_block(src, row0, row_stride, col_off, pooled, x, scale, kind, b, dims, ratio, rotary, theta, eps,
                      scratch, normed, rope_pos, rope_n, rope_delta);
}

// tf_fn_idx_update_at with each completed block rotated at its M-RoPE coordinates.
extern "C" __global__ void __launch_bounds__(kFnThreads)
tf_fn_idx_update_at_mrope(const void* idx, int row_stride, int col_off, void* raw, int raw_cap, void* pooled,
                          const float* scale, int kind, const int* pos, int rows, int dims, int ratio, int rotary,
                          float theta, float eps, const int* rope_pos, int rope_n, int rope_delta) {
    __shared__ float scratch[kFnWaves];
    __shared__ float normed[kFnThreads];
    const int total = rows * dims;
    for (int i = threadIdx.x; i < total; i += kFnThreads) {
        const int r = i / dims, d = i % dims;
        const long long from = static_cast<long long>(r) * row_stride + col_off + d;
        const long long dst = static_cast<long long>(pos[r] % raw_cap) * dims + d;
        if (kind == 0) static_cast<float*>(raw)[dst] = static_cast<const float*>(idx)[from];
        else static_cast<uint16_t*>(raw)[dst] = static_cast<const uint16_t*>(idx)[from];
    }
    __syncthreads();
    for (int r = 0; r < rows; ++r) {
        const int end = pos[r] + 1;
        if (end % ratio != 0) continue;
        const int b = end / ratio - 1;
        const long long ring0 = static_cast<long long>((b * ratio) % raw_cap);
        fn_idx_pool_block(raw, ring0, dims, 0, pooled, b, scale, kind, b, dims, ratio, rotary, theta, eps, scratch,
                          normed, rope_pos, rope_n, rope_delta);
        __syncthreads();
    }
}

}  // namespace
