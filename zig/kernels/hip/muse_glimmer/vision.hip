// Muse Glimmer 1.5's image tower steps beside rocBLAS: position taps, 2-D rotary, fp32 residual, merge, decoders, attention.
#include <hip/hip_runtime.h>
#include <math.h>
#include <stdint.h>

#include "common/arch.hpp"
#include "ops/common.hpp"

namespace {

constexpr int NT = 256;
constexpr int kNormE = 8;   // LayerNorm rows up to NT * kNormE = 2048 wide
constexpr int kDim = 96;    // the tower's head width
constexpr int kRows = 128;  // query rows an attention block: eight waves of 16
constexpr int kKeys = 64;   // keys a staged tile

__device__ __forceinline__ float rbf(float x) { return bf16_to_float(float_to_bf16(x)); }

__device__ __forceinline__ float warp_sum(float v) {
    for (int m = 16; m; m >>= 1) v += __shfl_xor(v, m, 32);
    return v;
}

// A block's values summed: wave butterflies, then the waves in order; every thread gets the sum.
__device__ __forceinline__ float block_sum(float v, float* red) {
    v = warp_sum(v);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
    __syncthreads();
    float s = red[0];
    for (int w = 1; w < NT / 32; ++w) s += red[w];
    __syncthreads();
    return s;
}

__device__ __forceinline__ float load_f(const uint16_t v) { return bf16_to_float(v); }
__device__ __forceinline__ float load_f(const float v) { return v; }
__device__ __forceinline__ void store_f(uint16_t* y, float v) { *y = float_to_bf16(v); }
__device__ __forceinline__ void store_f(float* y, float v) { *y = v; }

// bf16((x - mean) rstd w + b), two fixed-order passes, one rounding after the bias; an fp32 Y has none.
template <typename TX, typename TY>
__device__ __forceinline__ void layer_norm(const TX* __restrict__ X, const uint16_t* __restrict__ W,
                                           const uint16_t* __restrict__ B, TY* __restrict__ Y, int D, float eps) {
    __shared__ float red[NT / 32];
    const long long at = static_cast<long long>(blockIdx.x) * D;
    float x[kNormE];
    float acc = 0.0f;
#pragma unroll
    for (int k = 0; k < kNormE; ++k) {
        const int i = threadIdx.x + k * NT;
        x[k] = 0.0f;
        if (i >= D) continue;
        x[k] = load_f(X[at + i]);
        acc += x[k];
    }
    const float mean = block_sum(acc, red) / static_cast<float>(D);
    acc = 0.0f;
#pragma unroll
    for (int k = 0; k < kNormE; ++k) {
        if (threadIdx.x + k * NT >= D) continue;
        x[k] = x[k] - mean;
        acc += x[k] * x[k];
    }
    const float var = block_sum(acc, red) / static_cast<float>(D);
    const float rstd = 1.0f / sqrtf(var + eps);
#pragma unroll
    for (int k = 0; k < kNormE; ++k) {
        const int i = threadIdx.x + k * NT;
        if (i >= D) continue;
        store_f(Y + at + i, x[k] * rstd * bf16_to_float(W[i]) + bf16_to_float(B[i]));
    }
}

__device__ __forceinline__ float gelu_erf(float x) { return x * 0.5f * (1.0f + erff(x * 0.70710678118654752f)); }

// OCP e4m3fn: no infinities, S.1111.111 NaN.
__device__ __forceinline__ float e4m3(unsigned b) {
    const unsigned e = (b >> 3) & 0xf, m = b & 7;
    float mag;
    if (e == 0xf && m == 7) mag = __builtin_nanf("");
    else if (e == 0) mag = static_cast<float>(m) * 0x1p-9f;
    else mag = ldexpf(1.0f + static_cast<float>(m) / 8.0f, static_cast<int>(e) - 7);
    return (b & 0x80) ? -mag : mag;
}

__device__ __forceinline__ float e8m0(unsigned s) {
    return s == 0xff ? __builtin_nanf("") : ldexpf(1.0f, static_cast<int>(s) - 127);
}

__device__ __forceinline__ float e2m1(unsigned n) {
    constexpr float lut[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    const float v = lut[n & 7];
    return (n & 8) ? -v : v;
}

}  // namespace

// Grid-stride: y = bf16(x), the patch rows into the patch embedding.
extern "C" __global__ void __launch_bounds__(NT) tf_mgv_cast(const float* __restrict__ x, uint16_t* __restrict__ y,
                                                             long long n) {
    for (long long i = static_cast<long long>(blockIdx.x) * NT + threadIdx.x; i < n; i += static_cast<long long>(gridDim.x) * NT)
        y[i] = float_to_bf16(x[i]);
}

// Block (row r, column block): o = bf16(x + bf16(sum of the four grid_sample taps in fp32, tap order)); x may be o.
extern "C" __global__ void __launch_bounds__(NT) tf_mgv_pos_add(const uint16_t* x, const uint16_t* __restrict__ table,
                                                                const int* __restrict__ idx, const float* __restrict__ w,
                                                                uint16_t* o, int d) {
    const long long r = blockIdx.x;
    const int c = blockIdx.y * NT + threadIdx.x;
    if (c >= d) return;
    float p = 0.0f;
#pragma unroll
    for (int t = 0; t < 4; ++t) p += bf16_to_float(table[static_cast<long long>(idx[r * 4 + t]) * d + c]) * w[r * 4 + t];
    o[r * d + c] = float_to_bf16(bf16_to_float(x[r * d + c]) + rbf(p));
}

// Block a row: LayerNorm of fp32 rows X into bf16 Y (the projections' input), D <= 2048.
extern "C" __global__ void __launch_bounds__(NT) tf_mgv_layer_norm_f32(const float* __restrict__ X, const uint16_t* __restrict__ W,
                                                                       const uint16_t* __restrict__ B, uint16_t* __restrict__ Y,
                                                                       int D, float eps) {
    layer_norm(X, W, B, Y, D, eps);
}

// Block a row: the same LayerNorm of bf16 rows X into fp32 rows Y (ln_pre into the residual), D <= 2048.
extern "C" __global__ void __launch_bounds__(NT) tf_mgv_layer_norm_to_f32(const uint16_t* __restrict__ X,
                                                                          const uint16_t* __restrict__ W,
                                                                          const uint16_t* __restrict__ B, float* __restrict__ Y,
                                                                          int D, float eps) {
    layer_norm(X, W, B, Y, D, eps);
}

// Block a row: qkv [rows, 3 heads dim] = bf16(acc + b), then q and k heads rotated (rotate_half, fp32, bf16 operands).
extern "C" __global__ void __launch_bounds__(NT) tf_mgv_qkv_rope(const float* __restrict__ acc, const uint16_t* __restrict__ b,
                                                                 const uint16_t* __restrict__ cs, const uint16_t* __restrict__ sn,
                                                                 uint16_t* __restrict__ qkv, int heads, int dim) {
    const long long r = blockIdx.x;
    const int half = dim / 2, width = 3 * heads * dim;
    const float* a = acc + r * width;
    uint16_t* row = qkv + r * width;
    for (int e = threadIdx.x; e < 2 * heads * half; e += NT) {
        const int h = e / half, i = e % half, lo = h * dim + i, hi = lo + half;
        const float c = bf16_to_float(cs[r * half + i]), s = bf16_to_float(sn[r * half + i]);
        const float x = rbf(a[lo] + bf16_to_float(b[lo])), y = rbf(a[hi] + bf16_to_float(b[hi]));
        row[lo] = float_to_bf16(x * c - y * s);
        row[hi] = float_to_bf16(y * c + x * s);
    }
    for (int e = 2 * heads * dim + threadIdx.x; e < width; e += NT) row[e] = float_to_bf16(a[e] + bf16_to_float(b[e]));
}

// Block (row r, column block): h[r, c] = h[r, c] + (acc[r, c] + b[c]), all fp32.
extern "C" __global__ void __launch_bounds__(NT) tf_mgv_residual(float* __restrict__ h, const float* __restrict__ acc,
                                                                 const uint16_t* __restrict__ b, int n) {
    const long long r = blockIdx.x;
    const int c = blockIdx.y * NT + threadIdx.x;
    if (c >= n) return;
    h[r * n + c] = h[r * n + c] + (acc[r * n + c] + bf16_to_float(b[c]));
}

// Block (row r, column block): y = bf16(gelu_erf(bf16(acc + b))), fc1's epilogue.
extern "C" __global__ void __launch_bounds__(NT) tf_mgv_bias_gelu(const float* __restrict__ acc, const uint16_t* __restrict__ b,
                                                                  uint16_t* __restrict__ y, int n) {
    const long long r = blockIdx.x;
    const int c = blockIdx.y * NT + threadIdx.x;
    if (c >= n) return;
    y[r * n + c] = float_to_bf16(gelu_erf(rbf(acc[r * n + c] + bf16_to_float(b[c]))));
}

// Grid-stride, in place: y = bf16(gelu_erf(y)), the adapter's activations.
extern "C" __global__ void __launch_bounds__(NT) tf_mgv_gelu(uint16_t* __restrict__ y, long long n) {
    for (long long i = static_cast<long long>(blockIdx.x) * NT + threadIdx.x; i < n; i += static_cast<long long>(gridDim.x) * NT)
        y[i] = float_to_bf16(gelu_erf(bf16_to_float(y[i])));
}

// Block (merged row o): y[o, c 4 + q] = x[src[4 o + q], c], the 2 x 2 merge's channel-major gather.
extern "C" __global__ void __launch_bounds__(NT) tf_mgv_merge(const uint16_t* __restrict__ x, const uint32_t* __restrict__ src,
                                                              uint16_t* __restrict__ y, int c) {
    const long long o = blockIdx.x;
    for (int e = threadIdx.x; e < 4 * c; e += NT) {
        const int ch = e / 4, q = e % 4;
        y[o * 4 * c + e] = x[static_cast<long long>(src[o * 4 + q]) * c + ch];
    }
}

// Block a row: the perception norm, weightless RMSNorm: y = bf16(x rsqrt(mean(x^2) + eps)), D any width.
extern "C" __global__ void __launch_bounds__(NT) tf_mgv_rms(const uint16_t* __restrict__ x, uint16_t* __restrict__ y, int D,
                                                            float eps) {
    __shared__ float red[NT / 32];
    const long long at = static_cast<long long>(blockIdx.x) * D;
    float acc = 0.0f;
    for (int i = threadIdx.x; i < D; i += NT) {
        const float v = bf16_to_float(x[at + i]);
        acc += v * v;
    }
    const float rstd = 1.0f / sqrtf(block_sum(acc, red) / static_cast<float>(D) + eps);
    for (int i = threadIdx.x; i < D; i += NT) y[at + i] = float_to_bf16(bf16_to_float(x[at + i]) * rstd);
}

// Grid-stride over [rows, cols]: MXFP8 e4m3 codes times one e8m0 scale per 32 inputs, to bf16 (exact).
extern "C" __global__ void __launch_bounds__(NT) tf_mgv_mxfp8(const uint8_t* __restrict__ codes, const uint8_t* __restrict__ scales,
                                                              uint16_t* __restrict__ out, long long rows, int cols) {
    const long long n = rows * cols;
    for (long long i = static_cast<long long>(blockIdx.x) * NT + threadIdx.x; i < n; i += static_cast<long long>(gridDim.x) * NT) {
        const long long r = i / cols;
        const int c = static_cast<int>(i % cols);
        out[i] = float_to_bf16(e4m3(codes[i]) * e8m0(scales[r * (cols / 32) + c / 32]));
    }
}

// Grid-stride over packed bytes: W4A16 NVFP4 e2m1 pairs (low nibble first) times e4m3 scale per 16 inputs times scale_2.
extern "C" __global__ void __launch_bounds__(NT) tf_mgv_nvfp4(const uint8_t* __restrict__ packed, const uint8_t* __restrict__ scales,
                                                              float scale2, uint16_t* __restrict__ out, long long rows, int cols) {
    const long long n = rows * cols / 2;
    for (long long i = static_cast<long long>(blockIdx.x) * NT + threadIdx.x; i < n; i += static_cast<long long>(gridDim.x) * NT) {
        const long long e = 2 * i;
        const long long r = e / cols;
        const int c = static_cast<int>(e % cols);
        const float sc = e4m3(scales[r * (cols / 16) + c / 16]) * scale2;
        const unsigned b = packed[i];
        out[e] = float_to_bf16(e2m1(b & 0xf) * sc);
        out[e + 1] = float_to_bf16(e2m1(b >> 4) * sc);
    }
}

#if TF_DEVICE_WMMA_GFX12
namespace {
typedef __bf16 frag8 __attribute__((ext_vector_type(8)));
typedef float f32x8 __attribute__((ext_vector_type(8)));
constexpr int kKs = kDim + 8;    // staged key row: 96 + 8 bf16 pad
constexpr int kVs = kKeys + 8;   // staged value column (dimension-major): 64 + 8 bf16 pad
constexpr int kPs = kKeys + 8;   // a wave's probability row

__device__ __forceinline__ frag8 frag_at(const uint16_t* p) { return __builtin_bit_cast(frag8, *reinterpret_cast<const uint4*>(p)); }
__device__ __forceinline__ f32x8 mma(frag8 a, frag8 b, f32x8 c) { return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, c); }
}  // namespace
#endif

// Block (query tile, head, span): non-causal softmax(q k^T scale) v over span z's rows of qkv [rows, 3 heads 96];
// spans [z] = (start, len). fp32 scores and running softmax, bf16 probabilities into the value product; out [rows, heads 96].
extern "C" __global__ void __launch_bounds__(NT) tf_mgv_attention96(const uint16_t* __restrict__ qkv, const uint32_t* __restrict__ spans,
                                                                    uint16_t* __restrict__ out, int heads, float scale) {
    const int start = static_cast<int>(spans[2 * blockIdx.z]), len = static_cast<int>(spans[2 * blockIdx.z + 1]);
    const int tile0 = blockIdx.x * kRows;
    if (tile0 >= len) return;
    const int h = blockIdx.y;
    const long long stride = 3LL * heads * kDim;
    const uint16_t* base = qkv + static_cast<long long>(start) * stride;
    const int qo = h * kDim, ko = (heads + h) * kDim, vo = (2 * heads + h) * kDim;
    const float c = scale * 1.4426950408889634f;
#if TF_DEVICE_WMMA_GFX12
    __shared__ __attribute__((aligned(16))) uint16_t ks[kKeys * kKs];
    __shared__ __attribute__((aligned(16))) uint16_t vs[kDim * kVs];
    __shared__ __attribute__((aligned(16))) uint16_t ps[(NT / 32) * 16 * kPs];
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5, rl = lane & 15, rh = lane >> 4;
    const int qrow = tile0 + wave * 16 + rl;
    frag8 qf[kDim / 16];
#pragma unroll
    for (int k = 0; k < kDim / 16; ++k) {
        uint4 v = make_uint4(0, 0, 0, 0);
        if (qrow < len) v = *reinterpret_cast<const uint4*>(base + qrow * stride + qo + k * 16 + 8 * rh);
        qf[k] = __builtin_bit_cast(frag8, v);
    }
    const f32x8 zero = {0, 0, 0, 0, 0, 0, 0, 0};
    f32x8 o[kDim / 16];
#pragma unroll
    for (int d = 0; d < kDim / 16; ++d) o[d] = zero;
    float m[8], l[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        m[i] = -INFINITY;
        l[i] = 0.0f;
    }
    uint16_t* pw = ps + wave * 16 * kPs;
    for (int k0 = 0; k0 < len; k0 += kKeys) {
        for (int e = threadIdx.x; e < kKeys * (kDim / 8); e += NT) {
            const int key = e / (kDim / 8), d8 = (e % (kDim / 8)) * 8;
            uint4 kv = make_uint4(0, 0, 0, 0), vv = make_uint4(0, 0, 0, 0);
            if (k0 + key < len) {
                const uint16_t* row = base + static_cast<long long>(k0 + key) * stride;
                kv = *reinterpret_cast<const uint4*>(row + ko + d8);
                vv = *reinterpret_cast<const uint4*>(row + vo + d8);
            }
            *reinterpret_cast<uint4*>(ks + key * kKs + d8) = kv;
            const uint16_t* vh = reinterpret_cast<const uint16_t*>(&vv);
#pragma unroll
            for (int j = 0; j < 8; ++j) vs[(d8 + j) * kVs + key] = vh[j];
        }
        __syncthreads();
        f32x8 s[kKeys / 16];
#pragma unroll
        for (int j = 0; j < kKeys / 16; ++j) {
            f32x8 acc = zero;
#pragma unroll
            for (int k = 0; k < kDim / 16; ++k) acc = mma(qf[k], frag_at(ks + (j * 16 + rl) * kKs + k * 16 + 8 * rh), acc);
            const bool valid = k0 + j * 16 + rl < len;
#pragma unroll
            for (int i = 0; i < 8; ++i) s[j][i] = valid ? acc[i] * c : -INFINITY;
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            float mx = s[0][i];
#pragma unroll
            for (int j = 1; j < kKeys / 16; ++j) mx = fmaxf(mx, s[j][i]);
            for (int msk = 8; msk; msk >>= 1) mx = fmaxf(mx, __shfl_xor(mx, msk, 32));
            const float mn = fmaxf(m[i], mx);
            const float alpha = exp2f(m[i] - mn);
            m[i] = mn;
            float sum = 0.0f;
#pragma unroll
            for (int j = 0; j < kKeys / 16; ++j) {
                const float p = exp2f(s[j][i] - mn);
                sum += p;
                pw[(8 * rh + i) * kPs + j * 16 + rl] = float_to_bf16(p);
            }
            l[i] = l[i] * alpha + sum;
#pragma unroll
            for (int d = 0; d < kDim / 16; ++d) o[d][i] *= alpha;
        }
        __syncthreads();
#pragma unroll
        for (int j = 0; j < kKeys / 16; ++j) {
            const frag8 pf = frag_at(pw + rl * kPs + j * 16 + 8 * rh);
#pragma unroll
            for (int d = 0; d < kDim / 16; ++d) o[d] = mma(pf, frag_at(vs + (d * 16 + rl) * kVs + j * 16 + 8 * rh), o[d]);
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        float t = l[i];
        for (int msk = 8; msk; msk >>= 1) t += __shfl_xor(t, msk, 32);
        const int row = tile0 + wave * 16 + 8 * rh + i;
        if (row >= len) continue;
        uint16_t* dst = out + static_cast<long long>(start + row) * heads * kDim + h * kDim;
#pragma unroll
        for (int d = 0; d < kDim / 16; ++d) dst[d * 16 + rl] = float_to_bf16(o[d][i] / t);
    }
#else
    // Without gfx12 matrix cores: a thread a query row, the same fp32 running softmax and bf16 probabilities.
    const int row = tile0 + static_cast<int>(threadIdx.x);
    if (threadIdx.x >= kRows || row >= len) return;
    const uint16_t* q = base + row * stride + qo;
    float acc[kDim];
    for (int d = 0; d < kDim; ++d) acc[d] = 0.0f;
    float mx = -INFINITY, sum = 0.0f;
    for (int key = 0; key < len; ++key) {
        const uint16_t* kr = base + static_cast<long long>(key) * stride;
        float dot = 0.0f;
        for (int d = 0; d < kDim; ++d) dot += bf16_to_float(q[d]) * bf16_to_float(kr[ko + d]);
        const float sc = dot * c;
        const float mn = fmaxf(mx, sc);
        const float alpha = exp2f(mx - mn), p = exp2f(sc - mn);
        mx = mn;
        sum = sum * alpha + p;
        const float pb = rbf(p);
        for (int d = 0; d < kDim; ++d) acc[d] = acc[d] * alpha + pb * bf16_to_float(kr[vo + d]);
    }
    uint16_t* dst = out + static_cast<long long>(start + row) * heads * kDim + h * kDim;
    for (int d = 0; d < kDim; ++d) dst[d] = float_to_bf16(acc[d] / sum);
#endif
}
