// EXL3 projections for low-M decode (M = 1..16+): rotations, zero-LDS linear/group, Split-K, routed, and MoE.

#include "exl3/exl3_plain_w12.hpp"
#include "ops/common.hpp"
#include "dense.hpp"
#include "dense_fused.hpp"
#include "experts.hpp"
#include "experts_m1.hpp"
#include "experts_fused_m5.hpp"
#include "experts_verify.hpp"
#include "mm16.hpp"
#include "mm16_gnorm.hpp"
#include "mm16_gdn.hpp"
#include "head_screen.hpp"
#include "router16.hpp"
#include "plain.hpp"
#include "plain_hc_i8.hpp"
#include "plain_hc_norm_i8.hpp"
#include "plain_col_wmma_i8.hpp"
#include "plain_hc_q6.hpp"
#include "experts_wmma.hpp"
#include "experts_wmma_gudn.hpp"
#include "plain_hc_router_i8.hpp"
#include "mm8_gdn_anchor.hpp"
namespace tf_exl3 {

// A lane's 4 values of one 128-wide block: x at `from` times suh at `k`, rotated, to xh at `to` as fp16 once.
__device__ __forceinline__ void rot_block(const void* x, int x_kind, long long from, const __half* suh, long long k,
                                          __half* xh, long long to, int lane) {
    float v[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] = load(x, x_kind, from + j) * __half2float(suh[k + j]);
    fwht128(v, lane);
#pragma unroll
    for (int j = 0; j < 4; ++j) xh[to + j] = __float2half_rn(opaque(v[j] * kHadScale));
}
// Pair p's expert: ids[p], or expert 0 without ids; -1 for an id past the stack (another rank's, the shared slot).
__device__ __forceinline__ int pair_expert(const int* ids, int experts, int p) {
    const int e = ids ? ids[p] : 0;
    return (e < 0 || e >= experts) ? -1 : e;
}
// Routed linear for a pair a grid row, one row each: expert e's tiles, svh row and the pair's xh row; past it zeros.
template <int K2>
__device__ __forceinline__ void linear_routed_body(const __half* xh, const uint32_t* T, long long expert_words,
                                                   long long stride_k, long long stride_nb, const __half* svh,
                                                   const int* ids, int experts, void* y, int y_kind,
                                                   long long y_stride, int K, int N) {
    const int p = blockIdx.y, e = pair_expert(ids, experts, p);
    char* row = static_cast<char*>(y) + p * y_stride * (y_kind == 0 ? 4 : 2);
    if (e < 0) {
        for (int c = threadIdx.x; c < 128; c += blockDim.x) store(row, y_kind, blockIdx.x * 128 + c, 0.f);
        return;
    }
    linear_wk_body<K2, 4>(xh + (long long)p * K, T + e * expert_words, stride_k, stride_nb, svh + (long long)e * N,
                          row, y_kind, 1, K, N);
}
}  // namespace tf_exl3
// xh = fp16((x * suh) H / sqrt(128)) a 128-wide block a wave, four a workgroup, a row a grid row.
extern "C" __global__ void __launch_bounds__(128)
tf_exl3_rot_in(const void* x, int x_kind, const __half* suh, __half* xh, int K) {
    tf_exl3::rot_in_body(x, x_kind, suh, xh, K);
}
// rot_in for a pair a grid row: input row p / x_div, its expert's suh (row e of [experts, K]); no expert: zeros.
extern "C" __global__ void __launch_bounds__(128)
tf_exl3_rot_in_routed(const void* x, int x_kind, int x_div, const __half* suh, const int* ids, int experts,
                      __half* xh, int K) {
    const int blk = blockIdx.x * 4 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (blk * 128 >= K) return;
    const int p = blockIdx.y, e = tf_exl3::pair_expert(ids, experts, p);
    const long long k = blk * 128 + 4 * lane, to = (long long)p * K + k;
    if (e < 0) {
#pragma unroll
        for (int j = 0; j < 4; ++j) xh[to + j] = __float2half_rn(0.f);
        return;
    }
    tf_exl3::rot_block(x, x_kind, (long long)(p / x_div) * K + k, suh + (long long)e * K, k, xh, to, lane);
}

// Grouped input rotation for up to 4 projections sharing x: blockIdx.z selects projection member.
extern "C" __global__ void __launch_bounds__(128)
tf_exl3_rot_group(tf_exl3::Exl3RotGroupArgs a) {
    const int m = blockIdx.z;
    tf_exl3::rot_in_body(a.x, a.x_kind, a.suh[m], a.xh[m], a.K);
}

// Split-K finish: sums SK partials in order, runs fwht128, scales by svh, stores fp32/bf16 (128T).
extern "C" __global__ void __launch_bounds__(128)
tf_exl3_finish_sk(const float* __restrict__ z, const __half* __restrict__ svh, void* __restrict__ y, int y_kind,
                  int M, int N, int SK) {
    const int nb = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int r = blockIdx.y;
    const int lane = threadIdx.x & 31;
    if (nb * 128 >= N || r >= M) return;
    const int col = nb * 128 + 4 * lane;
    float v[4] = {0.f, 0.f, 0.f, 0.f};
    for (int s = 0; s < SK; ++s) {
        const float4 q = *reinterpret_cast<const float4*>(z + ((long long)s * M + r) * N + col);
        v[0] += q.x;
        v[1] += q.y;
        v[2] += q.z;
        v[3] += q.w;
    }
    tf_exl3::fwht128(v, lane);
    const long long row = (long long)r * N + col;
#pragma unroll
    for (int j = 0; j < 4; ++j) store(y, y_kind, row + j, v[j] * tf_exl3::kHadScale * __half2float(svh[col + j]));
}

// y [rows, n] = x [rows, k] . w [n, k] on unquantized fp16 linears: scalar fallback + vectorized fast paths.
extern "C" __global__ void __launch_bounds__(256)
tf_exl3_plain(const void* x, int x_kind, const __half* w, void* y, int y_kind, int rows, int n, int k) {
    const int col = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31, r = blockIdx.y;
    if (col >= n || r >= rows) return;
    const long long xr = (long long)r * k;
    const __half* wr = w + (long long)col * k;
    float acc = 0.f;
    for (int i = lane; i < k; i += 32) acc = fmaf(load(x, x_kind, xr + i), __half2float(wr[i]), acc);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor(acc, off, 32);
    if (lane == 0) store(y, y_kind, (long long)r * n + col, acc);
}

// gfx12 128x128x64 FP16 WMMA GEMM for large unquantized fp16 EXL3 linears (e.g. PLE kv at prefill); traps off gfx12.
extern "C" __global__ void __launch_bounds__(256)
tf_exl3_plain_w12(const void* x, int x_kind, const __half* w, void* y, int y_kind, int rows, int n, int k) {
    tf::exl3_plain::plain_w12_body(x, x_kind, w, y, y_kind, rows, n, k);
}

extern "C" __global__ void __launch_bounds__(128)
tf_exl3_plain_col_m1(const void* x, int x_kind, const __half* w, void* y, int y_kind, int rows, int n, int k) {
    tf_exl3::plain_col_body<1, 1>(x, x_kind, w, y, y_kind, rows, n, k);
}

extern "C" __global__ void __launch_bounds__(128)
tf_exl3_plain_col_m16(const void* x, int x_kind, const __half* w, void* y, int y_kind, int rows, int n, int k) {
    tf_exl3::plain_col_body<16, 1>(x, x_kind, w, y, y_kind, rows, n, k);
}

extern "C" __global__ void __launch_bounds__(128) tf_exl3_plain_col4_m16(const void* x, int x_kind, const __half* w, void* y, int y_kind, int rows, int n, int k) { tf_exl3::plain_col_body<16, 2>(x, x_kind, w, y, y_kind, rows, n, k); }
extern "C" __global__ void __launch_bounds__(128) tf_exl3_plain_col4_m8(const void* x, int x_kind, const __half* w, void* y, int y_kind, int rows, int n, int k) { tf_exl3::plain_col_body<8, 2>(x, x_kind, w, y, y_kind, rows, n, k); }

extern "C" __global__ void __launch_bounds__(256)
tf_exl3_plain_row_m1(const void* x, int x_kind, const __half* w, void* y, int y_kind, int rows, int n, int k) {
    tf_exl3::plain_row_body<1>(x, x_kind, w, y, y_kind, rows, n, k);
}

extern "C" __global__ void __launch_bounds__(256)
tf_exl3_plain_row_m16(const void* x, int x_kind, const __half* w, void* y, int y_kind, int rows, int n, int k) {
    tf_exl3::plain_row_body<16>(x, x_kind, w, y, y_kind, rows, n, k);
}

extern "C" __global__ void __launch_bounds__(128)
tf_exl3_plain_col_hc_gates_m1(const void* x, int x_kind, const __half* w, void* act, void* inject, int y_kind, int rows,
                              int n, int k, int low, int streams) {
    tf_exl3::plain_col_hc_gates_body<1, 1>(x, x_kind, w, act, inject, y_kind, rows, n, k, low, streams);
}

extern "C" __global__ void __launch_bounds__(128)
tf_exl3_plain_col_hc_gates_m16(const void* x, int x_kind, const __half* w, void* act, void* inject, int y_kind,
                               int rows, int n, int k, int low, int streams) {
    tf_exl3::plain_col_hc_gates_body<16, 4>(x, x_kind, w, act, inject, y_kind, rows, n, k, low, streams);
}

extern "C" __global__ void __launch_bounds__(256)
tf_exl3_plain_row_hc_mix_m1(const void* act, int x_kind, const __half* w, const void* x_streams, void* mixed,
                            int y_kind, int rows, int streams, int dims, int k) {
    tf_exl3::plain_row_hc_mix_body<1>(act, x_kind, w, x_streams, mixed, y_kind, rows, streams, dims, k);
}

extern "C" __global__ void __launch_bounds__(256)
tf_exl3_plain_row_hc_mix_m16(const void* act, int x_kind, const __half* w, const void* x_streams, void* mixed,
                             int y_kind, int rows, int streams, int dims, int k) {
    tf_exl3::plain_row_hc_mix_body<16>(act, x_kind, w, x_streams, mixed, y_kind, rows, streams, dims, k);
}

extern "C" __global__ void __launch_bounds__(128)
tf_exl3_hc_gates_i8_m1(const void* x, int x_kind, const int8_t* w_q, const float* w_sc, void* act, void* inject,
                       int y_kind, int rows, int n, int k, int low, int streams) {
    tf_exl3::hc_gates_i8_body<1, 1>(x, x_kind, w_q, w_sc, act, inject, y_kind, rows, n, k, low, streams);
}

extern "C" __global__ void __launch_bounds__(128)
tf_exl3_hc_gates_i8_m16(const void* x, int x_kind, const int8_t* w_q, const float* w_sc, void* act, void* inject,
                        int y_kind, int rows, int n, int k, int low, int streams) {
    tf_exl3::hc_gates_i8_body<16, 1>(x, x_kind, w_q, w_sc, act, inject, y_kind, rows, n, k, low, streams);
}

extern "C" __global__ void __launch_bounds__(128)
tf_exl3_hc_norm_gates_i8_m1(const void* h_in, const void* branch, const void* inj_in, void* h_out, void* x_out,
                            const float* scale, float eps, const int8_t* w_q, const float* w_sc, void* act,
                            void* inj_out, int kind, int rows, int n, int low) {
    tf_exl3::hc_norm_gates_i8_body<1, 2>(h_in, branch, inj_in, h_out, x_out, scale, eps, w_q, w_sc, act, inj_out, kind,
                                         rows, n, low);
}

extern "C" __global__ void __launch_bounds__(128)
tf_exl3_hc_norm_gates_i8_m16(const void* h_in, const void* branch, const void* inj_in, void* h_out, void* x_out,
                             const float* scale, float eps, const int8_t* w_q, const float* w_sc, void* act,
                             void* inj_out, int kind, int rows, int n, int low) {
    tf_exl3::hc_norm_gates_i8_body<16, 4>(h_in, branch, inj_in, h_out, x_out, scale, eps, w_q, w_sc, act, inj_out, kind,
                                          rows, n, low);
}

extern "C" __global__ void __launch_bounds__(256)
tf_exl3_hc_mix_i8_m1(const void* act, int x_kind, const int8_t* w_q, const float* w_sc, const void* x_streams,
                     void* mixed, int y_kind, int rows, int streams, int dims, int k) {
    tf_exl3::hc_mix_i8_body<1>(act, x_kind, w_q, w_sc, x_streams, mixed, y_kind, rows, streams, dims, k);
}

extern "C" __global__ void __launch_bounds__(256)
tf_exl3_hc_mix_i8_m16(const void* act, int x_kind, const int8_t* w_q, const float* w_sc, const void* x_streams,
                      void* mixed, int y_kind, int rows, int streams, int dims, int k) {
    tf_exl3::hc_mix_i8_body<16>(act, x_kind, w_q, w_sc, x_streams, mixed, y_kind, rows, streams, dims, k);
}

extern "C" __global__ void __launch_bounds__(128)
tf_exl3_plain_col_i8_m1(const void* x, int x_kind, const int8_t* w_q, const float* w_sc, void* y, int y_kind, int rows,
                        int n, int k) {
    tf_exl3::plain_col_i8_body<1, 1>(x, x_kind, w_q, w_sc, y, y_kind, rows, n, k);
}

extern "C" __global__ void __launch_bounds__(128)
tf_exl3_plain_col_i8_m16(const void* x, int x_kind, const int8_t* w_q, const float* w_sc, void* y, int y_kind, int rows,
                         int n, int k) {
    tf_exl3::plain_col_i8_body<16, 4>(x, x_kind, w_q, w_sc, y, y_kind, rows, n, k);
}

extern "C" __global__ void __launch_bounds__(128)
tf_exl3_hc_gates_q6_m1(const void* x, int x_kind, const uint8_t* w_lo, const uint8_t* w_hi, const __half2* w_sc,
                       void* act, void* inject, int y_kind, int rows, int n, int k, int low, int streams) {
    tf_exl3::hc_gates_q6_body<1, 2>(x, x_kind, w_lo, w_hi, w_sc, act, inject, y_kind, rows, n, k, low, streams);
}

extern "C" __global__ void __launch_bounds__(128)
tf_exl3_hc_gates_q6_m16(const void* x, int x_kind, const uint8_t* w_lo, const uint8_t* w_hi, const __half2* w_sc,
                        void* act, void* inject, int y_kind, int rows, int n, int k, int low, int streams) {
    tf_exl3::hc_gates_q6_body<16, 4>(x, x_kind, w_lo, w_hi, w_sc, act, inject, y_kind, rows, n, k, low, streams);
}

extern "C" __global__ void __launch_bounds__(128)
tf_exl3_hc_norm_gates_q6_m1(const void* h_in, const void* branch, const void* inj_in, void* h_out, void* x_out,
                            const float* scale, float eps, const uint8_t* w_lo, const uint8_t* w_hi,
                            const __half2* w_sc, void* act, void* inj_out, int kind, int rows, int n, int low) {
    tf_exl3::hc_norm_gates_q6_body<1, 2>(h_in, branch, inj_in, h_out, x_out, scale, eps, w_lo, w_hi, w_sc, act, inj_out,
                                         kind, rows, n, low);
}

extern "C" __global__ void __launch_bounds__(128)
tf_exl3_hc_norm_gates_q6_m16(const void* h_in, const void* branch, const void* inj_in, void* h_out, void* x_out,
                             const float* scale, float eps, const uint8_t* w_lo, const uint8_t* w_hi,
                             const __half2* w_sc, void* act, void* inj_out, int kind, int rows, int n, int low) {
    tf_exl3::hc_norm_gates_q6_body<16, 4>(h_in, branch, inj_in, h_out, x_out, scale, eps, w_lo, w_hi, w_sc, act,
                                          inj_out, kind, rows, n, low);
}

extern "C" __global__ void __launch_bounds__(256)
tf_exl3_hc_mix_q6_m1(const void* act, int x_kind, const uint8_t* w_lo, const uint8_t* w_hi, const __half2* w_sc,
                     const void* x_streams, void* mixed, int y_kind, int rows, int streams, int dims, int k) {
    tf_exl3::hc_mix_q6_body<1>(act, x_kind, w_lo, w_hi, w_sc, x_streams, mixed, y_kind, rows, streams, dims, k);
}

extern "C" __global__ void __launch_bounds__(256)
tf_exl3_hc_mix_q6_m16(const void* act, int x_kind, const uint8_t* w_lo, const uint8_t* w_hi, const __half2* w_sc,
                      const void* x_streams, void* mixed, int y_kind, int rows, int streams, int dims, int k) {
    tf_exl3::hc_mix_q6_body<16>(act, x_kind, w_lo, w_hi, w_sc, x_streams, mixed, y_kind, rows, streams, dims, k);
}

extern "C" __global__ void __launch_bounds__(128)
tf_exl3_plain_col_pair_m1(const void* x, int x_kind, const __half* w0, void* y0, int n0, const __half* w1, void* y1,
                          int n1, int y_kind, int rows, int k) {
    tf_exl3::plain_col_pair_body<1>(x, x_kind, w0, y0, n0, w1, y1, n1, y_kind, rows, k);
}

extern "C" __global__ void __launch_bounds__(128)
tf_exl3_plain_col_pair_m16(const void* x, int x_kind, const __half* w0, void* y0, int n0, const __half* w1, void* y1,
                           int n1, int y_kind, int rows, int k) {
    tf_exl3::plain_col_pair_body<16>(x, x_kind, w0, y0, n0, w1, y1, n1, y_kind, rows, k);
}

// Single-matrix linear (w4: 128T, w8: 256T) and routed linear (128T) using zero-LDS WK-split.
#define TF_EXL3_LINEAR(K2_)                                                                                            \
    extern "C" __global__ void __launch_bounds__(128)                                                                  \
    tf_exl3_linear_k##K2_##_w4(const __half* xh, const uint32_t* T, long long stride_k, long long stride_nb,           \
                               const __half* svh, void* y, int y_kind, int M, int K, int N) {                          \
        tf_exl3::linear_wk_body<K2_, 4>(xh, T, stride_k, stride_nb, svh, y, y_kind, M, K, N);                          \
    }                                                                                                                  \
    extern "C" __global__ void __launch_bounds__(256)                                                                  \
    tf_exl3_linear_k##K2_##_w8(const __half* xh, const uint32_t* T, long long stride_k, long long stride_nb,           \
                               const __half* svh, void* y, int y_kind, int M, int K, int N) {                          \
        tf_exl3::linear_wk_body<K2_, 8>(xh, T, stride_k, stride_nb, svh, y, y_kind, M, K, N);                          \
    }                                                                                                                  \
    extern "C" __global__ void __launch_bounds__(128)                                                                  \
    tf_exl3_linear_routed_k##K2_(const __half* xh, const uint32_t* T, long long expert_words, long long stride_k,      \
                                 long long stride_nb, const __half* svh, const int* ids, int experts, void* y,         \
                                 int y_kind, long long y_stride, int K, int N) {                                       \
        tf_exl3::linear_routed_body<K2_>(xh, T, expert_words, stride_k, stride_nb, svh, ids, experts, y, y_kind,       \
                                         y_stride, K, N);                                                              \
    }
TF_EXL3_LINEAR(4)
TF_EXL3_LINEAR(6)
TF_EXL3_LINEAR(8)
TF_EXL3_LINEAR(10)
TF_EXL3_LINEAR(12)
TF_EXL3_LINEAR(16)
#undef TF_EXL3_LINEAR

// Low-M grouped multi-matrix dense EXL3 GEMV (RM in {1, 4} 256T and RM=16 512T 2x8, exact WK=8 dot2 across all M).
#define TF_EXL3_GROUP(K2_, RM_, TH_)                                                                                   \
    extern "C" __global__ void __launch_bounds__(TH_)                                                                  \
    tf_exl3_group_k##K2_##_m##RM_(tf_exl3::Exl3GroupArgs a) {                                                          \
        tf_exl3::group_body<K2_, RM_, false>(a);                                                                       \
    }                                                                                                                  \
    extern "C" __global__ void __launch_bounds__(TH_)                                                                  \
    tf_exl3_group_sk_k##K2_##_m##RM_(tf_exl3::Exl3GroupArgs a) {                                                       \
        tf_exl3::group_body<K2_, RM_, true>(a);                                                                        \
    }
TF_EXL3_GROUP(8, 1, 256)
TF_EXL3_GROUP(8, 4, 256)
TF_EXL3_GROUP(8, 16, 512)
TF_EXL3_GROUP(10, 1, 256)
TF_EXL3_GROUP(10, 4, 256)
TF_EXL3_GROUP(10, 16, 512)
TF_EXL3_GROUP(12, 1, 256)
TF_EXL3_GROUP(12, 4, 256)
TF_EXL3_GROUP(12, 16, 512)
TF_EXL3_GROUP(16, 1, 256)
TF_EXL3_GROUP(16, 4, 256)
TF_EXL3_GROUP(16, 16, 512)
#undef TF_EXL3_GROUP

// Low-M dense EXL3 GEMV: 256T 4x2 Split-K (matching dense_rot_sk_gnorm_m1 K order), 512T 2x8 dense_wide.
#define TF_EXL3_DENSE_512(K2_, RM_, WN_SK_, WK_SK_, TH_SK_)                                                            \
    extern "C" __global__ void __launch_bounds__(TH_SK_)                                                               \
    tf_exl3_dense_sk_k##K2_##_m##RM_(const __half* xh, const uint32_t* T, long long stride_k, long long stride_nb,     \
                                     const __half* svh, void* y, float* z, unsigned int* flags, int y_kind, int M,     \
                                     int K, int N, int SK) {                                                           \
        tf_exl3::dense_512_body<K2_, WN_SK_, WK_SK_, RM_, false, true>(xh, 1, nullptr, T, stride_k, stride_nb, svh, y, \
                                                                       z, flags, y_kind, M, K, N, SK);                 \
    }                                                                                                                  \
    extern "C" __global__ void __launch_bounds__(TH_SK_)                                                               \
    tf_exl3_dense_rot_sk_k##K2_##_m##RM_(const void* x, int x_kind, const __half* suh, const uint32_t* T,              \
                                         long long stride_k, long long stride_nb, const __half* svh, void* y,          \
                                         float* z, unsigned int* flags, int y_kind, int M, int K, int N, int SK) {     \
        tf_exl3::dense_512_body<K2_, WN_SK_, WK_SK_, RM_, true, true>(x, x_kind, suh, T, stride_k, stride_nb, svh, y,  \
                                                                      z, flags, y_kind, M, K, N, SK);                  \
    }                                                                                                                  \
    extern "C" __global__ void __launch_bounds__(512)                                                                  \
    tf_exl3_dense_wide_k##K2_##_m##RM_(const __half* xh, const uint32_t* T, long long stride_k, long long stride_nb,   \
                                       const __half* svh, void* y, int y_kind, int M, int K, int N) {                  \
        tf_exl3::dense_512_body<K2_, 2, 8, RM_, false, false>(xh, 1, nullptr, T, stride_k, stride_nb, svh, y, nullptr, \
                                                              nullptr, y_kind, M, K, N, 1);                            \
    }
#define TF_EXL3_DENSE_512_M16(K2_)                                                                                     \
    extern "C" __global__ void __launch_bounds__(256)                                                                  \
    tf_exl3_dense_sk_k##K2_##_m16(const __half* xh, const uint32_t* T, long long stride_k, long long stride_nb,        \
                                  const __half* svh, void* y, float* z, unsigned int* flags, int y_kind, int M, int K, \
                                  int N, int SK) {                                                                     \
        tf_exl3::dense_512_m16_body<K2_, 4, 2, false, true, false>(xh, 1, nullptr, T, stride_k, stride_nb, svh, y, z,  \
                                                                   flags, y_kind, M, K, N, blockIdx.x, blockIdx.y,     \
                                                                   SK);                                                \
    }                                                                                                                  \
    extern "C" __global__ void __launch_bounds__(256)                                                                  \
    tf_exl3_dense_rot_sk_k##K2_##_m16(const void* x, int x_kind, const __half* suh, const uint32_t* T,                 \
                                      long long stride_k, long long stride_nb, const __half* svh, void* y, float* z,   \
                                      unsigned int* flags, int y_kind, int M, int K, int N, int SK) {                  \
        tf_exl3::dense_512_m16_body<K2_, 4, 2, true, true, false>(x, x_kind, suh, T, stride_k, stride_nb, svh, y, z,   \
                                                                  flags, y_kind, M, K, N, blockIdx.x, blockIdx.y, SK); \
    }                                                                                                                  \
    extern "C" __global__ void __launch_bounds__(512)                                                                  \
    tf_exl3_dense_wide_k##K2_##_m16(const __half* xh, const uint32_t* T, long long stride_k, long long stride_nb,      \
                                    const __half* svh, void* y, int y_kind, int M, int K, int N) {                     \
        tf_exl3::dense_512_m16_body<K2_, 2, 8, false, false, false>(xh, 1, nullptr, T, stride_k, stride_nb, svh, y,    \
                                                                    nullptr, nullptr, y_kind, M, K, N, blockIdx.x, 0,  \
                                                                    1);                                                \
    }
TF_EXL3_DENSE_512(8, 1, 4, 2, 256)
TF_EXL3_DENSE_512(8, 4, 4, 2, 256)
TF_EXL3_DENSE_512_M16(8)
TF_EXL3_DENSE_512(10, 1, 4, 2, 256)
TF_EXL3_DENSE_512(10, 4, 4, 2, 256)
TF_EXL3_DENSE_512_M16(10)
TF_EXL3_DENSE_512(12, 1, 4, 2, 256)
TF_EXL3_DENSE_512(12, 4, 4, 2, 256)
TF_EXL3_DENSE_512_M16(12)
TF_EXL3_DENSE_512(16, 1, 4, 2, 256)
TF_EXL3_DENSE_512(16, 4, 4, 2, 256)
TF_EXL3_DENSE_512_M16(16)
#undef TF_EXL3_DENSE_512
#undef TF_EXL3_DENSE_512_M16

// Small-M gfx12 WMMA projections (M = 1..16, one decode a tile for all rows): rot_in fused or from xh, Split-K.
#define TF_EXL3_MM16(K2_, WN_)                                                                                         \
    extern "C" __global__ void __launch_bounds__(256, 3) tf_exl3_mm16_k##K2_##_w##WN_(const tf_exl3::Exl3MmArgs a) {      \
        tf_exl3::mm16_body<K2_, false, WN_>(a, blockIdx.x);                                                            \
    }                                                                                                                  \
    extern "C" __global__ void __launch_bounds__(256, 3) tf_exl3_mm16_rot_k##K2_##_w##WN_(const tf_exl3::Exl3MmArgs a) {  \
        tf_exl3::mm16_body<K2_, true, WN_>(a, blockIdx.x);                                                             \
    }                                                                                                                  \
    extern "C" __global__ void __launch_bounds__(256)                                                                  \
        tf_exl3_mm16_list_k##K2_##_w##WN_(const tf_exl3::Exl3MmArgs a, const int* __restrict__ list) {                 \
        if (const int blk = list[blockIdx.x]; blk >= 0) tf_exl3::mm16_body<K2_, false, WN_>(a, blk);                   \
    }
TF_EXL3_MM16(10, 4)
TF_EXL3_MM16(12, 4)
TF_EXL3_MM16(16, 4)
#undef TF_EXL3_MM16
// Head screen kernels live in head_screen.hpp.

// Decode router at 1..16 rows (fp32, fp16, or bf16 rows; fp16 or bf16 x), the last block running the pick when asked.
#define TF_EXL3_ROUTER16(NAME_, RKIND_, KIND_)                                                                         \
    extern "C" __global__ void __launch_bounds__(512) NAME_(const tf_exl3::Exl3RouterArgs a) {                         \
        tf_exl3::router16_body<RKIND_, KIND_>(a);                                                                      \
    }
TF_EXL3_ROUTER16(tf_exl3_router16_f32_h, 0, 1)
TF_EXL3_ROUTER16(tf_exl3_router16_f32_b, 0, 2)
TF_EXL3_ROUTER16(tf_exl3_router16_f16_h, 1, 1)
TF_EXL3_ROUTER16(tf_exl3_router16_f16_b, 1, 2)
TF_EXL3_ROUTER16(tf_exl3_router16_b16_h, 2, 1)
TF_EXL3_ROUTER16(tf_exl3_router16_b16_b, 2, 2)
#undef TF_EXL3_ROUTER16

// Zero-LDS 64T M=1 decode router (2 experts/WG), fp32/fp16/bf16 rows bit-exact to router16.
extern "C" __global__ void __launch_bounds__(64)
tf_exl3_router1_h(const void* x, const void* rows, float* logits, int d, int e, int row_kind) {
    tf_exl3::router1_rows<1>(x, rows, logits, d, e, row_kind);
}
extern "C" __global__ void __launch_bounds__(64)
tf_exl3_router1_b(const void* x, const void* rows, float* logits, int d, int e, int row_kind) {
    tf_exl3::router1_rows<2>(x, rows, logits, d, e, row_kind);
}

// Fused 512T top-k selection + bf16 softmax + shared expert gate + expert grouping for M <= 16, E <= 256, top_k <= 8.
extern "C" __global__ void __launch_bounds__(512)
tf_exl3_moe_select_group(const float* __restrict__ logits, int* __restrict__ pick, float* __restrict__ wts,
                         int* __restrict__ uids, int* __restrict__ ucount, int* __restrict__ members, int M, int E,
                         int top_k, int include_shared, int maxm, int* __restrict__ xi, int ck) {
    tf_exl3::select_group_body(logits, pick, wts, uids, ucount, members, M, E, top_k, include_shared, maxm, xi, ck);
}

// The same selection for 17..128 rows (verify windows of 16 streams x drafts), one order with the M <= 16 kernel.
extern "C" __global__ void __launch_bounds__(512)
tf_exl3_moe_select_group_m128(const float* __restrict__ logits, int* __restrict__ pick, float* __restrict__ wts,
                              int* __restrict__ uids, int* __restrict__ ucount, int* __restrict__ members, int M,
                              int E, int top_k, int include_shared, int maxm, int* __restrict__ xi, int ck) {
    tf_exl3::select_group_body<128>(logits, pick, wts, uids, ucount, members, M, E, top_k, include_shared, maxm, xi, ck);
}

// Per-expert input rotation for routed + shared pairs: grid = (cdiv(K/128, 4), P, mats), 128T.
extern "C" __global__ void __launch_bounds__(128)
tf_exl3_experts_rot_in(const void* __restrict__ x, int x_kind, const int* __restrict__ pick,
                       const __half* __restrict__ suh0, const __half* __restrict__ suh1, __half* __restrict__ out0,
                       __half* __restrict__ out1, int K, int slots, int E_tot) {
    const int blk = blockIdx.x * 4 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    const int p = blockIdx.y, mat = blockIdx.z;
    if (blk * 128 >= K) return;
    const int e = pick[p];
    if (e < 0 || e >= E_tot) return;
    const int row = p / slots;
    const int k = blk * 128 + 4 * lane;
    const __half* suh = (mat ? suh1 : suh0) + (long long)e * K + k;
    const long long x_at = (long long)row * K + k;
    float v[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] = load(x, x_kind, x_at + j) * __half2float(suh[j]);
    tf_exl3::fwht128(v, lane);
    __half* dst = (mat ? out1 : out0) + (long long)p * K + k;
#pragma unroll
    for (int j = 0; j < 4; ++j) dst[j] = __float2half_rn(tf_exl3::opaque(v[j] * tf_exl3::kHadScale));
}

// Grouped-by-expert EXL3 gate+up (partials -> epilogue) and down (fused fwht128 + svh -> Y[P, D]); 128T WK=4.
#define TF_EXL3_EXPERTS(RM_)                                                                                           \
    extern "C" __global__ void __launch_bounds__(128)                                                                  \
    tf_exl3_experts_gateup_m##RM_(tf_exl3::Exl3ExpertsArgs a) {                                                        \
        tf_exl3::experts_body<RM_, false>(a);                                                                          \
    }                                                                                                                  \
    extern "C" __global__ void __launch_bounds__(128)                                                                  \
    tf_exl3_experts_down_m##RM_(tf_exl3::Exl3ExpertsArgs a) {                                                          \
        tf_exl3::experts_body<RM_, true>(a);                                                                           \
    }
TF_EXL3_EXPERTS(1)
TF_EXL3_EXPERTS(4)
TF_EXL3_EXPERTS(16)
#undef TF_EXL3_EXPERTS

// Fused gate/up epilogue: SK-sum + fwht128 + svh + SwiGLU(fp16 rounded) + suh_d + fwht128 -> fp16 xd[P, N]; 128T.
extern "C" __global__ void __launch_bounds__(128)
tf_exl3_experts_gateup_epilogue(const float* __restrict__ Z, const int* __restrict__ pick,
                                const __half* __restrict__ svh_g, const __half* __restrict__ svh_u,
                                const __half* __restrict__ suh_d, __half* __restrict__ xd, int P, int N, int SK,
                                int E_tot, float limit) {
    const int blk = blockIdx.x * 4 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    const int p = blockIdx.y;
    if (blk * 128 >= N || p >= P) return;
    const int e = pick[p];
    if (e < 0 || e >= E_tot) return;
    const int n = blk * 128 + 4 * lane;
    float gv[4] = {0.f, 0.f, 0.f, 0.f};
    float uv[4] = {0.f, 0.f, 0.f, 0.f};
    for (int s = 0; s < SK; ++s) {
        const float4 g4 = *reinterpret_cast<const float4*>(Z + ((long long)s * P + p) * N + n);
        const float4 u4 = *reinterpret_cast<const float4*>(Z + ((long long)(SK + s) * P + p) * N + n);
        gv[0] += g4.x; gv[1] += g4.y; gv[2] += g4.z; gv[3] += g4.w;
        uv[0] += u4.x; uv[1] += u4.y; uv[2] += u4.z; uv[3] += u4.w;
    }
    tf_exl3::fwht128(gv, lane);
    tf_exl3::fwht128(uv, lane);
    const long long eo = (long long)e * N + n;
    float v[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float g = gv[j] * tf_exl3::kHadScale * __half2float(svh_g[eo + j]);
        float u = uv[j] * tf_exl3::kHadScale * __half2float(svh_u[eo + j]);
        if (limit > 0.f) {
            g = (g < limit || g != g) ? g : limit;
            if (u == u) u = fminf(fmaxf(u, -limit), limit);
        }
        const float act = __half2float(__float2half_rn((g / (1.f + expf(-g))) * u));
        v[j] = act * __half2float(suh_d[eo + j]);
    }
    tf_exl3::fwht128(v, lane);
    __half* dst = xd + (long long)p * N + n;
#pragma unroll
    for (int j = 0; j < 4; ++j) dst[j] = __float2half_rn(tf_exl3::opaque(v[j] * tf_exl3::kHadScale));
}

// Fused M=1 MoE Launch 1: 256T WN=2 WK=4 NT=4 shared-first rot_in(LDS) + mixed-width gate/up EXL3 (optional top-k).
extern "C" __global__ void __launch_bounds__(256)
tf_exl3_moe_gateup_fused_m1(tf_exl3::Exl3FusedGateUpM1Args a) {
    tf_exl3::moe_gateup_fused_m1_body(a);
}

// Legacy fused M=1 MoE down (128T, SK=1): shared-first SwiGLU + rot_d(LDS) + down EXL3 + fwht128 + svh_d * wts.
extern "C" __global__ void __launch_bounds__(128)
tf_exl3_moe_down_fused_m1(tf_exl3::Exl3FusedDownM1Args a) {
    tf_exl3::moe_down_fused_m1_body(a);
}

// Fast M=1 SK=2 down EXL3 (128T, WN=2 WK=2 NT=4, 1 KiB LDS, shared-first): reads L2-hot xd, zero epilogue/fence.
extern "C" __global__ void __launch_bounds__(128)
tf_exl3_moe_down_sk2_m1(tf_exl3::Exl3DownSk2M1Args a) {
    tf_exl3::moe_down_sk2_m1_body(a);
}

// Parallel-slot M=1 down finish + ascending slot combine (512T, 16 WGs, bit-exact to M=16 expertsDown + moeCombine).
extern "C" __global__ void __launch_bounds__(512)
tf_exl3_moe_finish_combine_m1(const float* __restrict__ z_down, const __half* __restrict__ svh_d,
                              const int* __restrict__ pick, const float* __restrict__ wts, void* __restrict__ out,
                              int y_kind, int D, int slots, int sk_down) {
    tf_exl3::moe_finish_combine_m1_body(z_down, svh_d, pick, wts, out, y_kind, D, slots, sk_down);
}

// Deterministic slot-ordered M=1 combine of weighted down outputs Y[slots, D] -> out[D] (fp32 or bf16, 128T).
extern "C" __global__ void __launch_bounds__(128)
tf_exl3_moe_combine_m1(const float* __restrict__ y_in, void* __restrict__ out, int y_kind, int D, int slots) {
    const int col = (blockIdx.x * 128 + threadIdx.x) * 4;
    if (col >= D) return;
    float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
    for (int s = 0; s < slots; ++s) {
        const float4 q = *reinterpret_cast<const float4*>(y_in + (long long)s * D + col);
        s0 += q.x;
        s1 += q.y;
        s2 += q.z;
        s3 += q.w;
    }
    store(out, y_kind, col + 0, s0);
    store(out, y_kind, col + 1, s1);
    store(out, y_kind, col + 2, s2);
    store(out, y_kind, col + 3, s3);
}

// Single-stream M=2..8 MoE verify (256T WN=2 WK=4) and M=9..16 (512T WN=4 WK=4), 0-ULP to M=1.
#if defined(__GFX11__) || defined(__GFX12__)
#define TF_MOE_V_LB(T_) __launch_bounds__(T_) __attribute__((amdgpu_waves_per_eu(8)))
#else
#define TF_MOE_V_LB(T_) __launch_bounds__(T_)
#endif
extern "C" __global__ void TF_MOE_V_LB(256) tf_exl3_moe_gateup_fused_m4(tf_exl3::Exl3FusedGateUpVerifyArgs a) { tf_exl3::moe_gateup_fused_m4_body(a); }
extern "C" __global__ void TF_MOE_V_LB(256) tf_exl3_moe_down_fused_m4(tf_exl3::Exl3FusedDownVerifyArgs a) { tf_exl3::moe_down_fused_m4_body(a); }
extern "C" __global__ void TF_MOE_V_LB(512) tf_exl3_moe_gateup_fused_m16(tf_exl3::Exl3FusedGateUpVerifyArgs a) { tf_exl3::moe_gateup_fused_m16_body(a); }
extern "C" __global__ void TF_MOE_V_LB(512) tf_exl3_moe_down_fused_m16(tf_exl3::Exl3FusedDownVerifyArgs a) { tf_exl3::moe_down_fused_m16_body(a); }
#undef TF_MOE_V_LB

// Fused M=1 SK=2 MoE down + Last-Split finish_combine (128T, 0 sh_xd copy, bit-exact to moe_down_sk2 + finish_combine).
extern "C" __global__ void __launch_bounds__(128)
tf_exl3_moe_down_sk2_combine_m1(tf_exl3::Exl3DownSk2CombineM1Args a) {
    tf_exl3::moe_down_sk2_combine_m1_body(a);
}

// Fused M=1 GDN gnorm_out + rot_in + Split-K dense out_proj (256T 4x2, Pair12Map D=4 prefetch).
#define TF_EXL3_DENSE_GNORM_M1(K2_)                                                                                    \
    extern "C" __global__ void __launch_bounds__(256)                                                                  \
    tf_exl3_dense_rot_sk_gnorm_k##K2_##_m1(const tf_exl3::Exl3DenseGnormM1Args a) {                                    \
        tf_exl3::dense_rot_sk_gnorm_m1_body<K2_>(a);                                                                   \
    }
TF_EXL3_DENSE_GNORM_M1(8)
TF_EXL3_DENSE_GNORM_M1(10)
TF_EXL3_DENSE_GNORM_M1(12)
TF_EXL3_DENSE_GNORM_M1(16)
#undef TF_EXL3_DENSE_GNORM_M1

#define TF_EXL3_DENSE_GNORM_M16(K2_, W_, LB_) \
    extern "C" __global__ void __launch_bounds__(LB_) tf_exl3_dense_rot_sk_gnorm_k##K2_##_m16##W_(const tf_exl3::Exl3DenseGnormM16Args a) { tf_exl3::dense_rot_sk_gnorm_m16_body<K2_, LB_ / 256>(a); }
TF_EXL3_DENSE_GNORM_M16(12, , 256) TF_EXL3_DENSE_GNORM_M16(16, , 256)
TF_EXL3_DENSE_GNORM_M16(12, w, 1024) TF_EXL3_DENSE_GNORM_M16(16, w, 1024)
#undef TF_EXL3_DENSE_GNORM_M16
