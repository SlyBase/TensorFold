// Muse Glimmer 1.5's image tower steps around cuBLASLt (cuda/vit.zig): position taps, 2-D rotary, merge gather,
// and its fp32 residual (LayerNorm from and into fp32 rows, the projections' fp32 sums added with their bias).

#include <cuda_bf16.h>
#include <stdint.h>

#include "common/glue_math.cuh"
#include "vit_norm.cuh"

using namespace tf_glue;

namespace {

constexpr int NT = 256;

}  // namespace

// Block (row r, column block): o[r, d] = bf16(x[r, d] + bf16(sum_t w[r, t] table[idx[r, t], d])), the four
// grid_sample taps summed in fp32 in tap order (h0 w0, h0 w1, h1 w0, h1 w1); x may be o.
extern "C" __global__ void __launch_bounds__(NT) tf_mgv_pos_add(const __nv_bfloat16* __restrict__ x,
                                                                const __nv_bfloat16* __restrict__ table,
                                                                const int* __restrict__ idx, const float* __restrict__ w,
                                                                __nv_bfloat16* __restrict__ o, int d) {
    const int64_t r = blockIdx.x;
    const int c = blockIdx.y * NT + threadIdx.x;
    if (c >= d) return;
    float p = 0.0f;
#pragma unroll
    for (int t = 0; t < 4; ++t) p = __fadd_rn(p, __fmul_rn(bf(table[(int64_t)idx[r * 4 + t] * d + c]), w[r * 4 + t]));
    o[r * d + c] = __float2bfloat16_rn(__fadd_rn(bf(x[r * d + c]), rbf(p)));
}

// Block (row r): q and k heads of qkv [rows, 3 heads dim] rotated in place, torch's rotate_half in fp32:
// v[i] cos[i] - v[i + half] sin[i] and v[i + half] cos[i] + v[i] sin[i], cs and sn bf16 [rows, half].
extern "C" __global__ void __launch_bounds__(NT) tf_mgv_rope(__nv_bfloat16* __restrict__ qkv,
                                                             const __nv_bfloat16* __restrict__ cs,
                                                             const __nv_bfloat16* __restrict__ sn, int heads, int dim) {
    const int64_t r = blockIdx.x;
    const int half = dim / 2;
    __nv_bfloat16* row = qkv + r * 3 * heads * dim;
    for (int e = threadIdx.x; e < 2 * heads * half; e += NT) {
        const int h = e / half, i = e % half;
        __nv_bfloat16* v = row + h * dim;
        const float c = bf(cs[r * half + i]), s = bf(sn[r * half + i]);
        const float a = bf(v[i]), b = bf(v[i + half]);
        v[i] = __float2bfloat16_rn(__fsub_rn(__fmul_rn(a, c), __fmul_rn(b, s)));
        v[i + half] = __float2bfloat16_rn(__fadd_rn(__fmul_rn(b, c), __fmul_rn(a, s)));
    }
}

// Block (merged row o): y[o, c 4 + q] = x[src[4 o + q], c], the 2 x 2 merge's channel-major fold of rows
// gathered back from window order.
extern "C" __global__ void __launch_bounds__(NT) tf_mgv_merge(const __nv_bfloat16* __restrict__ x,
                                                              const uint32_t* __restrict__ src,
                                                              __nv_bfloat16* __restrict__ y, int c) {
    const int64_t o = blockIdx.x;
    for (int e = threadIdx.x; e < 4 * c; e += NT) {
        const int ch = e / 4, q = e % 4;
        y[o * 4 * c + e] = x[(int64_t)src[o * 4 + q] * c + ch];
    }
}

// Block a row: vit_norm.cuh's LayerNorm of fp32 rows X into bf16 Y (the projections' input), D <= 2048.
extern "C" __global__ void __launch_bounds__(NT) tf_mgv_layer_norm_f32(const float* __restrict__ X, const __nv_bfloat16* __restrict__ W,
                                                                       const __nv_bfloat16* __restrict__ B, __nv_bfloat16* __restrict__ Y, int D,
                                                                       float eps) {
    tf_vit_norm::layer_norm<8>(X, W, B, Y, D, eps, tf_vit_norm::ALL);
}

// Block a row: the same LayerNorm of bf16 rows X into fp32 rows Y (ln_pre into the residual), D <= 2048.
extern "C" __global__ void __launch_bounds__(NT) tf_mgv_layer_norm_to_f32(const __nv_bfloat16* __restrict__ X,
                                                                          const __nv_bfloat16* __restrict__ W,
                                                                          const __nv_bfloat16* __restrict__ B, float* __restrict__ Y, int D,
                                                                          float eps) {
    tf_vit_norm::layer_norm<8>(X, W, B, Y, D, eps, tf_vit_norm::ALL);
}

// Block (row r, column block): h[r, c] = h[r, c] + (acc[r, c] + b[c]), all fp32.
extern "C" __global__ void __launch_bounds__(NT) tf_mgv_residual(float* __restrict__ h, const float* __restrict__ acc,
                                                                 const __nv_bfloat16* __restrict__ b, int n) {
    const int64_t r = blockIdx.x;
    const int c = blockIdx.y * NT + threadIdx.x;
    if (c >= n) return;
    h[r * n + c] = __fadd_rn(h[r * n + c], __fadd_rn(acc[r * n + c], bf(b[c])));
}
