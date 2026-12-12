#pragma once

#include "../common/vec.hpp"
#include "../ops/common.hpp"

// Flash Next's residual streams: the hyper-connection norm, gates and mix, and the n-gram (PLE) gate and conv.

namespace {

constexpr int kFnThreads = 256;
constexpr int kFnWaves = kFnThreads / 32;
// The widest stream a thread walks in registers: dims / kFnThreads values each.
constexpr int kFnPer = 16;
// The hyper-connection norm's block: a stream's dims over 1024 threads, four values each at most.
constexpr int kNormThreads = 1024;
constexpr int kNormPer = 4;

// A block's sum of a value a thread (`scratch`: a value a wave): each wave by a fixed xor tree, then waves in order.
__device__ float fn_block_sum(float v, float* scratch) {
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) v += __shfl_xor(v, mask, 32);
    const int wave = threadIdx.x >> 5, waves = (blockDim.x + 31) >> 5;
    __syncthreads();
    if ((threadIdx.x & 31) == 0) scratch[wave] = v;
    __syncthreads();
    float total = 0.f;
    for (int w = 0; w < waves; ++w) total += scratch[w];
    return total;
}

// Two block sums in one barrier pair (saves a __syncthreads pair for sk and sq in PLE gate).
__device__ void fn_block_sum2(float& a, float& b, float* s0, float* s1) {
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        a += __shfl_xor(a, mask, 32);
        b += __shfl_xor(b, mask, 32);
    }
    const int wave = threadIdx.x >> 5, waves = (blockDim.x + 31) >> 5;
    __syncthreads();
    if ((threadIdx.x & 31) == 0) {
        s0[wave] = a;
        s1[wave] = b;
    }
    __syncthreads();
    float ta = 0.f, tb = 0.f;
    for (int w = 0; w < waves; ++w) {
        ta += s0[w];
        tb += s1[w];
    }
    a = ta;
    b = tb;
}

// Block (s, r): h_s += round(branch * inject[s]) (tp: `world` fp32 shares, summed in order), then x = h rinv scale.
extern "C" __global__ void __launch_bounds__(kNormThreads)
tf_fn_hc_norm(const void* h, const void* branch, const void* inject, void* h_out, void* x_out, const float* scale,
              int kind, int streams, int dims, float eps, int world, long long stride, int h_row_stride,
              int h_stream_stride) {
    __shared__ float scratch[kNormThreads / 32];
    const int s = blockIdx.x, r = blockIdx.y;
    const long long base = (static_cast<long long>(r) * streams + s) * dims;
    const long long hbase = (h_row_stride > 0)
                                ? (static_cast<long long>(s) * h_stream_stride + static_cast<long long>(r) * h_row_stride)
                                : base;
    float v[kNormPer];
    float sum = 0.f;
#pragma unroll
    for (int j = 0; j < kNormPer; ++j) {
        const int d = threadIdx.x + j * kNormThreads;
        v[j] = 0.f;
        if (d >= dims) continue;
        float x = load(h, kind, hbase + d);
        if (branch != nullptr) {
            const long long at = static_cast<long long>(r) * dims + d;
            float b;
            if (world > 0) {
                b = 0.f;
                for (int w = 0; w < world; ++w) b += static_cast<const float*>(branch)[w * stride + at];
                b = rounded(b, kind);
            } else {
                b = load(branch, kind, at);
            }
            const float add = rounded(b * load(inject, kind, static_cast<long long>(r) * streams + s), kind);
            x = rounded(x + add, kind);
        }
        v[j] = x;
        sum += x * x;
    }
    sum = fn_block_sum(sum, scratch);
    const float rinv = rsqrtf(sum / static_cast<float>(dims) + eps);
#pragma unroll
    for (int j = 0; j < kNormPer; ++j) {
        const int d = threadIdx.x + j * kNormThreads;
        if (d >= dims) continue;
        if (h_out != nullptr) store(h_out, kind, hbase + d, v[j]);
        store(x_out, kind, base + d, (v[j] * rinv) * scale[s * dims + d]);
    }
}

// Fast bf16 hyper-connection norm for single-GPU (world==0), dims % 8 == 0, dims <= 2048:
// 256 threads (8 waves instead of 32), coalesced 16-byte uint4/float4 loads & stores, 0 spills.
extern "C" __global__ void __launch_bounds__(kFnThreads)
tf_fn_hc_norm_bf16(const void* h, const void* __restrict__ branch, const void* __restrict__ inject,
                   void* h_out, void* __restrict__ x_out, const float* __restrict__ scale, int streams,
                   int dims, float eps, int h_row_stride, int h_stream_stride) {
    __shared__ float scratch[kFnWaves];
    const int s = blockIdx.x, r = blockIdx.y;
    const int d0 = threadIdx.x * 8;
    const long long base = (static_cast<long long>(r) * streams + s) * dims;
    const long long hbase = (h_row_stride > 0)
                                ? (static_cast<long long>(s) * h_stream_stride + static_cast<long long>(r) * h_row_stride)
                                : base;
    float v[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    uint32_t hw[4] = {0u, 0u, 0u, 0u};
    float sum = 0.f;
    if (d0 < dims) {
        const uint4 hu = *reinterpret_cast<const uint4*>(static_cast<const uint16_t*>(h) + hbase + d0);
        const uint32_t hwords[4] = {hu.x, hu.y, hu.z, hu.w};
        if (branch != nullptr) {
            const uint4 bu =
                *reinterpret_cast<const uint4*>(static_cast<const uint16_t*>(branch) + static_cast<long long>(r) * dims + d0);
            const uint32_t bwords[4] = {bu.x, bu.y, bu.z, bu.w};
            const float inj = bf16_to_float(static_cast<const uint16_t*>(inject)[static_cast<long long>(r) * streams + s]);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float hx0 = bf16_to_float(static_cast<uint16_t>(hwords[k] & 0xffffu));
                const float hx1 = bf16_to_float(static_cast<uint16_t>(hwords[k] >> 16));
                const float bx0 = bf16_to_float(static_cast<uint16_t>(bwords[k] & 0xffffu));
                const float bx1 = bf16_to_float(static_cast<uint16_t>(bwords[k] >> 16));
                const uint16_t y0 = float_to_bf16(hx0 + bf16_to_float(float_to_bf16(bx0 * inj)));
                const uint16_t y1 = float_to_bf16(hx1 + bf16_to_float(float_to_bf16(bx1 * inj)));
                hw[k] = static_cast<uint32_t>(y0) | (static_cast<uint32_t>(y1) << 16);
                const float f0 = bf16_to_float(y0);
                const float f1 = bf16_to_float(y1);
                v[2 * k] = f0;
                v[2 * k + 1] = f1;
                sum += f0 * f0 + f1 * f1;
            }
        } else {
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                hw[k] = hwords[k];
                const float f0 = bf16_to_float(static_cast<uint16_t>(hwords[k] & 0xffffu));
                const float f1 = bf16_to_float(static_cast<uint16_t>(hwords[k] >> 16));
                v[2 * k] = f0;
                v[2 * k + 1] = f1;
                sum += f0 * f0 + f1 * f1;
            }
        }
    }
    sum = fn_block_sum(sum, scratch);
    const float rinv = rsqrtf(sum / static_cast<float>(dims) + eps);
    if (d0 < dims) {
        if (h_out != nullptr) {
            *reinterpret_cast<uint4*>(static_cast<uint16_t*>(h_out) + hbase + d0) =
                make_uint4(hw[0], hw[1], hw[2], hw[3]);
        }
        const float* sp = scale + static_cast<long long>(s) * dims + d0;
        const float4 sc0 = *reinterpret_cast<const float4*>(sp);
        const float4 sc1 = *reinterpret_cast<const float4*>(sp + 4);
        const float sc[8] = {sc0.x, sc0.y, sc0.z, sc0.w, sc1.x, sc1.y, sc1.z, sc1.w};
        uint32_t xw[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint16_t x0 = float_to_bf16((v[2 * k] * rinv) * sc[2 * k]);
            const uint16_t x1 = float_to_bf16((v[2 * k + 1] * rinv) * sc[2 * k + 1]);
            xw[k] = static_cast<uint32_t>(x0) | (static_cast<uint32_t>(x1) << 16);
        }
        *reinterpret_cast<uint4*>(static_cast<uint16_t*>(x_out) + base + d0) =
            make_uint4(xw[0], xw[1], xw[2], xw[3]);
    }
}

// From z [rows, low (+ streams with inject)] / streams: silu for the up projection, 2 sigmoid for the inject gates.
extern "C" __global__ void tf_fn_hc_gates(const float* z, void* act, void* inject, int kind, int rows, int low,
                                          int streams) {
    const long long i = gid();
    const int width = low + (inject != nullptr ? streams : 0);
    if (i >= static_cast<long long>(rows) * width) return;
    const int r = static_cast<int>(i / width), c = static_cast<int>(i % width);
    const float v = rounded(rounded(z[i], kind) / static_cast<float>(streams), kind);
    if (c < low) store(act, kind, static_cast<long long>(r) * low + c, silu(v));
    else store(inject, kind, static_cast<long long>(r) * streams + c - low, 2.f * rounded(sigmoid(v), kind));
}

template <bool Planar>
__device__ __forceinline__ void rms_wide(const void* x, const float* scale, void* y, int kind, int width, float eps,
                                         float* scratch, int hidden = 0, int row_stride = 0, int stream_stride = 0) {
    const long long base = static_cast<long long>(blockIdx.x) * width;
    if (kind == 2 && width <= 10240) {
        // Cache packed BF16 pairs in registers (<= 20 VGPRs) so x is read once from HBM with identical sum order.
        const uint16_t* xp = static_cast<const uint16_t*>(x) +
            (Planar ? static_cast<long long>(blockIdx.x) * row_stride : base);
        const auto read = [&](int col) {
            if constexpr (Planar) return xp[static_cast<long long>(col / hidden) * stream_stride + col % hidden];
            else return xp[col];
        };
        uint16_t* yp = static_cast<uint16_t*>(y) + base;
        uint32_t raw[20];
        float sum = 0.f;
        int pairs = 0;
        for (int i = threadIdx.x; i < width; i += 2 * kFnThreads, ++pairs) {
            const uint16_t h0 = read(i);
            const float v0 = bf16_to_float(h0);
            sum += v0 * v0;
            uint16_t h1 = 0;
            if (i + kFnThreads < width) {
                h1 = read(i + kFnThreads);
                const float v1 = bf16_to_float(h1);
                sum += v1 * v1;
            }
            raw[pairs] = static_cast<uint32_t>(h0) | (static_cast<uint32_t>(h1) << 16);
        }
        const float rinv = rsqrtf(fn_block_sum(sum, scratch) / static_cast<float>(width) + eps);
        pairs = 0;
        for (int i = threadIdx.x; i < width; i += 2 * kFnThreads, ++pairs) {
            const uint32_t p = raw[pairs];
            yp[i] = float_to_bf16((bf16_to_float(static_cast<uint16_t>(p & 0xffffu)) * rinv) * scale[i]);
            if (i + kFnThreads < width) {
                yp[i + kFnThreads] =
                    float_to_bf16((bf16_to_float(static_cast<uint16_t>(p >> 16)) * rinv) * scale[i + kFnThreads]);
            }
        }
        return;
    }
    const auto at = [&](int col) {
        if constexpr (Planar) {
            return static_cast<long long>(blockIdx.x) * row_stride +
                static_cast<long long>(col / hidden) * stream_stride + col % hidden;
        } else return base + col;
    };
    float sum = 0.f;
    for (int i = threadIdx.x; i < width; i += kFnThreads) {
        const float v = load(x, kind, at(i));
        sum += v * v;
    }
    const float rinv = rsqrtf(fn_block_sum(sum, scratch) / static_cast<float>(width) + eps);
    for (int i = threadIdx.x; i < width; i += kFnThreads) {
        store(y, kind, base + i, (load(x, kind, at(i)) * rinv) * scale[i]);
    }
}

extern "C" __global__ void __launch_bounds__(kFnThreads)
tf_fn_rms_wide(const void* x, const float* scale, void* y, int kind, int width, float eps) {
    __shared__ float scratch[kFnWaves];
    rms_wide<false>(x, scale, y, kind, width, eps, scratch);
}

extern "C" __global__ void __launch_bounds__(kFnThreads)
tf_fn_rms_wide_planar(const void* x, const float* scale, void* y, int width, float eps, int hidden,
                      int row_stride, int stream_stride) {
    __shared__ float scratch[kFnWaves];
    rms_wide<true>(x, scale, y, 2, width, eps, scratch, hidden, row_stride, stream_stride);
}

// tf_fn_rms_wide at Flash Next's bf16 MTP width in two launches with its bits: each wave's sum, then y over groups.
constexpr int kWideWidth = 10240;
constexpr int kWidePer = kWideWidth / kFnThreads;
constexpr int kWideApply = 64;

// Group (w, r): wave w of tf_fn_rms_wide's block on row r, its threads' strided squares and xor tree as it forms them.
extern "C" __global__ void __launch_bounds__(32) tf_fn_rms_wide_waves(const uint16_t* x, float* waves) {
    const long long base = static_cast<long long>(blockIdx.y) * kWideWidth + blockIdx.x * 32 + threadIdx.x;
    float v[kWidePer];
#pragma unroll
    for (int j = 0; j < kWidePer; ++j) v[j] = bf16_to_float(x[base + j * kFnThreads]);
    float sum = 0.f;
#pragma unroll
    for (int j = 0; j < kWidePer; ++j) sum += v[j] * v[j];
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) sum += __shfl_xor(sum, mask, 32);
    if (threadIdx.x == 0) waves[blockIdx.y * kFnWaves + blockIdx.x] = sum;
}

// y = (x rinv) scale as tf_fn_rms_wide stores it (rinv from the row's waves in order, `width` is kWideWidth), a value a
// thread over rows * kWideWidth / kWideApply groups.
extern "C" __global__ void __launch_bounds__(kWideApply)
tf_fn_rms_wide_apply(const uint16_t* x, const float* waves, const float* scale, uint16_t* y, int width, float eps) {
    const long long i = static_cast<long long>(blockIdx.x) * kWideApply + threadIdx.x;
    const long long r = i / kWideWidth;
    float total = 0.f;
    for (int w = 0; w < kFnWaves; ++w) total += waves[r * kFnWaves + w];
    const float rinv = rsqrtf(total / static_cast<float>(width) + eps);
    y[i] = float_to_bf16((bf16_to_float(x[i]) * rinv) * scale[i % kWideWidth]);
}

// mixed[r, d] = mean over the streams (in order) of round(sigmoid(round(g)) * x): g the up projection's fp32 sums.
extern "C" __global__ void tf_fn_hc_mix(const float* g, const void* x, void* mixed, int kind, int rows, int streams,
                                        int dims) {
    const long long i = gid();
    if (i >= static_cast<long long>(rows) * dims) return;
    const long long r = i / dims;
    const int d = static_cast<int>(i % dims);
    float total = 0.f;
    for (int s = 0; s < streams; ++s) {
        const long long at = (r * streams + s) * dims + d;
        const float gate = rounded(sigmoid(rounded(g[at], kind)), kind);
        total += rounded(gate * load(x, kind, at), kind);
    }
    store(mixed, kind, i, total / static_cast<float>(streams));
}

// Block (s, r): gated = sigmoid(signed sqrt(k . q / sqrt(dims))) v, k and q normed; normed is the conv input.
extern "C" __global__ void __launch_bounds__(kFnThreads)
tf_fn_ple_gate(const void* kv, const void* h, const float* key_scale, const float* query_scale, const float* conv_scale,
               void* gated, void* normed, int kind, int streams, int dims, float eps, int h_row_stride,
               int h_stream_stride) {
    __shared__ float scratch[kFnWaves];
    __shared__ float scratch2[kFnWaves];
    const int s = blockIdx.x, r = blockIdx.y;
    const long long wide = static_cast<long long>(streams) * dims;
    const long long krow = r * (wide + dims), hrow = r * wide;
    const long long hbase = (h_row_stride > 0)
                                ? (static_cast<long long>(s) * h_stream_stride + static_cast<long long>(r) * h_row_stride)
                                : (hrow + static_cast<long long>(s) * dims);
    const bool vec_bf16 = (kind == 2) && ((dims & 7) == 0) && ((h_row_stride & 7) == 0) && ((h_stream_stride & 7) == 0) &&
                          (((reinterpret_cast<uintptr_t>(kv) | reinterpret_cast<uintptr_t>(h) |
                             reinterpret_cast<uintptr_t>(gated) | reinterpret_cast<uintptr_t>(normed)) & 15u) == 0);
    if (vec_bf16) {
        // 128-bit BF16 loads/stores (8 elements/chunk; <= 2 chunks/thread for dims <= 4096) + fused sk/sq barrier.
        const uint16_t* kvp = static_cast<const uint16_t*>(kv);
        const uint16_t* hp = static_cast<const uint16_t*>(h);
        uint16_t* gp = static_cast<uint16_t*>(gated);
        uint16_t* np = static_cast<uint16_t*>(normed);
        const int chunks = dims >> 3;
        float k[kFnPer], q[kFnPer], v[kFnPer];
        float sk = 0.f, sq = 0.f;
#pragma unroll
        for (int c = 0; c < 2; ++c) {
            const int ci = threadIdx.x + c * kFnThreads;
            if (ci >= chunks) continue;
            const tf::rocm::u32x4 kb = reinterpret_cast<const tf::rocm::u32x4*>(kvp + krow + static_cast<long long>(s) * dims)[ci];
            const tf::rocm::u32x4 qb = reinterpret_cast<const tf::rocm::u32x4*>(hp + hbase)[ci];
            const tf::rocm::u32x4 vb = reinterpret_cast<const tf::rocm::u32x4*>(kvp + krow + wide)[ci];
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const float k0 = bf16_to_float(static_cast<uint16_t>(kb[e] & 0xffffu));
                const float k1 = bf16_to_float(static_cast<uint16_t>(kb[e] >> 16));
                const float q0 = bf16_to_float(static_cast<uint16_t>(qb[e] & 0xffffu));
                const float q1 = bf16_to_float(static_cast<uint16_t>(qb[e] >> 16));
                const float v0 = bf16_to_float(static_cast<uint16_t>(vb[e] & 0xffffu));
                const float v1 = bf16_to_float(static_cast<uint16_t>(vb[e] >> 16));
                k[c * 8 + 2 * e] = k0;
                k[c * 8 + 2 * e + 1] = k1;
                q[c * 8 + 2 * e] = q0;
                q[c * 8 + 2 * e + 1] = q1;
                v[c * 8 + 2 * e] = v0;
                v[c * 8 + 2 * e + 1] = v1;
                sk += k0 * k0 + k1 * k1;
                sq += q0 * q0 + q1 * q1;
            }
        }
        fn_block_sum2(sk, sq, scratch, scratch2);
        const float rk = rsqrtf(sk / static_cast<float>(dims) + eps);
        const float rq = rsqrtf(sq / static_cast<float>(dims) + eps);
        float dot = 0.f;
#pragma unroll
        for (int c = 0; c < 2; ++c) {
            const int ci = threadIdx.x + c * kFnThreads;
            if (ci >= chunks) continue;
            const int d0 = ci << 3;
            const float* ks = key_scale + s * dims + d0;
            const float* qs = query_scale + s * dims + d0;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const float kn = rounded((k[c * 8 + e] * rk) * ks[e], 2);
                const float qn = rounded((q[c * 8 + e] * rq) * qs[e], 2);
                dot += rounded(kn * qn, 2);
            }
        }
        dot = fn_block_sum(dot, scratch);
        const float g1 = rounded(rounded(dot, 2) / rounded(sqrtf(static_cast<float>(dims)), 2), 2);
        const float root = rounded(sqrtf(fmaxf(fabsf(g1), 1e-6f)), 2);
        const float g2 = rounded(g1 < 0.f ? -root : (g1 > 0.f ? root : 0.f), 2);
        const float gate = rounded(sigmoid(g2), 2);
        float sc = 0.f;
#pragma unroll
        for (int c = 0; c < 2; ++c) {
            const int ci = threadIdx.x + c * kFnThreads;
            if (ci >= chunks) continue;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const float gv = rounded(gate * v[c * 8 + e], 2);
                v[c * 8 + e] = gv;
                sc += gv * gv;
            }
        }
        const float rc = rsqrtf(fn_block_sum(sc, scratch) / static_cast<float>(dims) + eps);
#pragma unroll
        for (int c = 0; c < 2; ++c) {
            const int ci = threadIdx.x + c * kFnThreads;
            if (ci >= chunks) continue;
            const int d0 = ci << 3;
            const float* cs = conv_scale + s * dims + d0;
            tf::rocm::u32x4 go, no;
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const float g0 = v[c * 8 + 2 * e], g1v = v[c * 8 + 2 * e + 1];
                go[e] = static_cast<unsigned>(float_to_bf16(g0)) | (static_cast<unsigned>(float_to_bf16(g1v)) << 16);
                const uint16_t n0 = float_to_bf16((g0 * rc) * cs[2 * e]);
                const uint16_t n1 = float_to_bf16((g1v * rc) * cs[2 * e + 1]);
                no[e] = static_cast<unsigned>(n0) | (static_cast<unsigned>(n1) << 16);
            }
            reinterpret_cast<tf::rocm::u32x4*>(gp + hrow + static_cast<long long>(s) * dims)[ci] = go;
            reinterpret_cast<tf::rocm::u32x4*>(np + hrow + static_cast<long long>(s) * dims)[ci] = no;
        }
        return;
    }
    float k[kFnPer], q[kFnPer], v[kFnPer];
    float sk = 0.f, sq = 0.f;
#pragma unroll
    for (int j = 0; j < kFnPer; ++j) {
        const int d = threadIdx.x + j * kFnThreads;
        k[j] = q[j] = v[j] = 0.f;
        if (d >= dims) continue;
        k[j] = load(kv, kind, krow + static_cast<long long>(s) * dims + d);
        q[j] = load(h, kind, hbase + d);
        v[j] = load(kv, kind, krow + wide + d);
        sk += k[j] * k[j];
        sq += q[j] * q[j];
    }
    fn_block_sum2(sk, sq, scratch, scratch2);
    const float rk = rsqrtf(sk / static_cast<float>(dims) + eps);
    const float rq = rsqrtf(sq / static_cast<float>(dims) + eps);
    float dot = 0.f;
#pragma unroll
    for (int j = 0; j < kFnPer; ++j) {
        const int d = threadIdx.x + j * kFnThreads;
        if (d >= dims) continue;
        const float kn = rounded((k[j] * rk) * key_scale[s * dims + d], kind);
        const float qn = rounded((q[j] * rq) * query_scale[s * dims + d], kind);
        dot += rounded(kn * qn, kind);
    }
    dot = fn_block_sum(dot, scratch);
    const float g1 = rounded(rounded(dot, kind) / rounded(sqrtf(static_cast<float>(dims)), kind), kind);
    const float root = rounded(sqrtf(fmaxf(fabsf(g1), 1e-6f)), kind);
    const float g2 = rounded(g1 < 0.f ? -root : (g1 > 0.f ? root : 0.f), kind);
    const float gate = rounded(sigmoid(g2), kind);
    float sc = 0.f;
#pragma unroll
    for (int j = 0; j < kFnPer; ++j) {
        v[j] = rounded(gate * v[j], kind);
        sc += v[j] * v[j];
    }
    const float rc = rsqrtf(fn_block_sum(sc, scratch) / static_cast<float>(dims) + eps);
#pragma unroll
    for (int j = 0; j < kFnPer; ++j) {
        const int d = threadIdx.x + j * kFnThreads;
        if (d >= dims) continue;
        const long long at = hrow + static_cast<long long>(s) * dims + d;
        store(gated, kind, at, v[j]);
        store(normed, kind, at, (v[j] * rc) * conv_scale[s * dims + d]);
    }
}

// Channel c of row r: out = h + (gated + silu(conv)), the dilated causal conv over cin, which holds the tail first.
extern "C" __global__ void tf_fn_ple_conv(const void* cin, const float* weight, const void* gated, const void* h,
                                          void* out, int kind, int rows, int width, int taps, int dilation, int dims,
                                          int h_row_stride, int h_stream_stride) {
    const long long i = gid();
    if (i >= static_cast<long long>(rows) * width) return;
    const long long r = i / width;
    const int c = static_cast<int>(i % width);
    float y = 0.f;
    for (int j = 0; j < taps; ++j) y = fmaf(weight[c * taps + j], load(cin, kind, (r + dilation * j) * width + c), y);
    const float yb = rounded(y, kind);
    const float act = rounded(yb * rounded(sigmoid(yb), kind), kind);
    const long long hi = (h_row_stride > 0)
                             ? (static_cast<long long>(c / dims) * h_stream_stride + r * h_row_stride + (c % dims))
                             : i;
    store(out, kind, hi, load(h, kind, hi) + rounded(load(gated, kind, i) + act, kind));
}

// Vectorized 128-bit BF16 PLE conv (8 contiguous channels/thread, 2D grid, 0 div/mod, bit-for-bit identical).
extern "C" __global__ void __launch_bounds__(256)
tf_fn_ple_conv_bf16(const uint16_t* cin, const float* weight, const uint16_t* gated, const uint16_t* h,
                    uint16_t* out, int rows, int width, int taps, int dilation, int dims, int h_row_stride,
                    int h_stream_stride) {
    const int r = blockIdx.y;
    const int c8 = blockIdx.x * 256 + threadIdx.x;
    const int w8 = width >> 3;
    if (r >= rows || c8 >= w8) return;
    const int c0 = c8 << 3;
    float y[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (int j = 0; j < taps; ++j) {
        const tf::rocm::u32x4 cv = reinterpret_cast<const tf::rocm::u32x4*>(
            cin + static_cast<long long>(r + dilation * j) * width)[c8];
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            y[2 * e] = fmaf(weight[(c0 + 2 * e) * taps + j], bf16_to_float(static_cast<uint16_t>(cv[e] & 0xffffu)), y[2 * e]);
            y[2 * e + 1] = fmaf(weight[(c0 + 2 * e + 1) * taps + j], bf16_to_float(static_cast<uint16_t>(cv[e] >> 16)), y[2 * e + 1]);
        }
    }
    const long long row_off = static_cast<long long>(r) * width;
    const long long h_off = (h_row_stride > 0)
                                ? (static_cast<long long>(c0 / dims) * h_stream_stride +
                                   static_cast<long long>(r) * h_row_stride + (c0 % dims))
                                : (row_off + c0);
    const tf::rocm::u32x4 gv = reinterpret_cast<const tf::rocm::u32x4*>(gated + row_off)[c8];
    const tf::rocm::u32x4 hv = *reinterpret_cast<const tf::rocm::u32x4*>(h + h_off);
    tf::rocm::u32x4 ov;
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        const float yb0 = rounded(y[2 * e], 2);
        const float a0 = rounded(yb0 * rounded(sigmoid(yb0), 2), 2);
        const float o0 = bf16_to_float(static_cast<uint16_t>(hv[e] & 0xffffu)) +
                         rounded(bf16_to_float(static_cast<uint16_t>(gv[e] & 0xffffu)) + a0, 2);
        const float yb1 = rounded(y[2 * e + 1], 2);
        const float a1 = rounded(yb1 * rounded(sigmoid(yb1), 2), 2);
        const float o1 = bf16_to_float(static_cast<uint16_t>(hv[e] >> 16)) +
                         rounded(bf16_to_float(static_cast<uint16_t>(gv[e] >> 16)) + a1, 2);
        ov[e] = static_cast<unsigned>(float_to_bf16(o0)) | (static_cast<unsigned>(float_to_bf16(o1)) << 16);
    }
    *reinterpret_cast<tf::rocm::u32x4*>(out + h_off) = ov;
}

// Batched single-token multi-stream BF16 PLE conv + in-place 1-row tail shift (bit-exact to copy + tf_fn_ple_conv_bf16).
extern "C" __global__ void __launch_bounds__(256)
tf_fn_ple_conv_batch_bf16(uint16_t* const* __restrict__ tails, const uint16_t* __restrict__ cur,
                          const float* __restrict__ weight, const uint16_t* __restrict__ gated,
                          const uint16_t* __restrict__ h, uint16_t* __restrict__ out, int rows, int width, int taps,
                          int dilation) {
    const int r = blockIdx.y;
    const int c8 = blockIdx.x * 256 + threadIdx.x;
    const int w8 = width >> 3;
    if (r >= rows || c8 >= w8) return;
    const int c0 = c8 << 3;
    uint16_t* const tail = tails[r];
    const long long row_off = static_cast<long long>(r) * width;
    const tf::rocm::u32x4 cur_v = reinterpret_cast<const tf::rocm::u32x4*>(cur + row_off)[c8];
    float y[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (int j = 0; j < taps; ++j) {
        const tf::rocm::u32x4 cv =
            (j + 1 < taps) ? reinterpret_cast<const tf::rocm::u32x4*>(tail + static_cast<long long>(dilation * j) * width)[c8]
                           : cur_v;
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            y[2 * e] = fmaf(weight[(c0 + 2 * e) * taps + j], bf16_to_float(static_cast<uint16_t>(cv[e] & 0xffffu)), y[2 * e]);
            y[2 * e + 1] =
                fmaf(weight[(c0 + 2 * e + 1) * taps + j], bf16_to_float(static_cast<uint16_t>(cv[e] >> 16)), y[2 * e + 1]);
        }
    }
    const tf::rocm::u32x4 gv = reinterpret_cast<const tf::rocm::u32x4*>(gated + row_off)[c8];
    const tf::rocm::u32x4 hv = reinterpret_cast<const tf::rocm::u32x4*>(h + row_off)[c8];
    tf::rocm::u32x4 ov;
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        const float yb0 = rounded(y[2 * e], 2);
        const float a0 = rounded(yb0 * rounded(sigmoid(yb0), 2), 2);
        const float o0 = bf16_to_float(static_cast<uint16_t>(hv[e] & 0xffffu)) +
                         rounded(bf16_to_float(static_cast<uint16_t>(gv[e] & 0xffffu)) + a0, 2);
        const float yb1 = rounded(y[2 * e + 1], 2);
        const float a1 = rounded(yb1 * rounded(sigmoid(yb1), 2), 2);
        const float o1 = bf16_to_float(static_cast<uint16_t>(hv[e] >> 16)) +
                         rounded(bf16_to_float(static_cast<uint16_t>(gv[e] >> 16)) + a1, 2);
        ov[e] = static_cast<unsigned>(float_to_bf16(o0)) | (static_cast<unsigned>(float_to_bf16(o1)) << 16);
    }
    reinterpret_cast<tf::rocm::u32x4*>(out + row_off)[c8] = ov;
    const int tail_rows = dilation * (taps - 1);
    if (tail_rows > 0) {
        for (int t = 0; t < tail_rows - 1; ++t) {
            reinterpret_cast<tf::rocm::u32x4*>(tail + static_cast<long long>(t) * width)[c8] =
                reinterpret_cast<const tf::rocm::u32x4*>(tail + static_cast<long long>(t + 1) * width)[c8];
        }
        reinterpret_cast<tf::rocm::u32x4*>(tail + static_cast<long long>(tail_rows - 1) * width)[c8] = cur_v;
    }
}

}  // namespace
