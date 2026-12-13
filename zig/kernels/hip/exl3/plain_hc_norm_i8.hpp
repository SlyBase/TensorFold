#pragma once

// Fused hc_norm + INT8 hc_gates_i8 decode kernels (128T, dims = 2048, streams = 4, K = 8192):
//   - Eliminates standalone tf_fn_hc_norm (81 launches/step) by hiding branch residual add + RMSNorm inside
//     NT weight-load latency of hc.down. Only blockIdx.x == 0 writes h_out (when branch != nullptr) and
//     x_out so h_in -> h_out ping-pong is race-free.
//   - M = 1 uses NC = 2 (128 WGs = 2 WGs/CU on gfx1201, hiding all 4 norm barriers, zero 5th-wave tail;
//     blockIdx.x = 1..4 also compute the 4 inject columns 256..259 reusing xf[16]), hoists branch loads
//     outside the stream loop, and overlaps scale loads across __syncthreads().
//   - M = 1 and M = 2..16 execute identical per-row 256T-order sq reduction, rinv, and FMA order so
//     x1 == x16 == standalone tf_fn_hc_norm_bf16 + hc_gates_i8 (M > 16) is bit-exact with 0 scratch.

#include "exl3/plain_hc_i8.hpp"

namespace tf_exl3 {

#ifndef TF_EXL3_ROUND_K_DEFINED
#define TF_EXL3_ROUND_K_DEFINED
template <int Kind>
__device__ __forceinline__ float round_k(float v) {
    if constexpr (Kind == 2) return bf16_to_float(float_to_bf16(v));
    return __half2float(__float2half_rn(v));
}
#endif

template <int Kind>
__device__ __forceinline__ void store16_k(void* dst, long long off, const float (&v)[16]) {
    u32x4 p0, p1;
    if constexpr (Kind == 2) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            p0[j] = static_cast<uint32_t>(float_to_bf16(v[2 * j])) |
                    (static_cast<uint32_t>(float_to_bf16(v[2 * j + 1])) << 16);
            p1[j] = static_cast<uint32_t>(float_to_bf16(v[8 + 2 * j])) |
                    (static_cast<uint32_t>(float_to_bf16(v[8 + 2 * j + 1])) << 16);
        }
        uint16_t* p = static_cast<uint16_t*>(dst) + off;
        *reinterpret_cast<u32x4*>(p) = p0;
        *reinterpret_cast<u32x4*>(p + 8) = p1;
    } else {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            p0[j] = __builtin_bit_cast(uint32_t, __float22half2_rn(make_float2(v[2 * j], v[2 * j + 1])));
            p1[j] = __builtin_bit_cast(uint32_t, __float22half2_rn(make_float2(v[8 + 2 * j], v[8 + 2 * j + 1])));
        }
        __half* p = static_cast<__half*>(dst) + off;
        *reinterpret_cast<u32x4*>(p) = p0;
        *reinterpret_cast<u32x4*>(p + 8) = p1;
    }
}

template <int Kind>
__device__ __forceinline__ void unpack16_k(u32x4 lo, u32x4 hi, float (&v)[16]) {
    float a[8], b[8];
    if constexpr (Kind == 2) {
        unpack_bf16x8(lo, a);
        unpack_bf16x8(hi, b);
    } else {
        unpack_f16x8(lo, a);
        unpack_f16x8(hi, b);
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        v[j] = a[j];
        v[8 + j] = b[j];
    }
}

template <int Kind>
__device__ __forceinline__ void load16_k(const void* src, long long off, float (&v)[16]) {
    const uint16_t* p = static_cast<const uint16_t*>(src) + off;
    const u32x4 lo = *gl(reinterpret_cast<const u32x4*>(p));
    const u32x4 hi = *gl(reinterpret_cast<const u32x4*>(p + 8));
    unpack16_k<Kind>(lo, hi, v);
}

__device__ __forceinline__ void load16_f32(const float* src, long long off, float (&v)[16]) {
    const float4 a = *gl(reinterpret_cast<const float4*>(src + off));
    const float4 b = *gl(reinterpret_cast<const float4*>(src + off + 4));
    const float4 c = *gl(reinterpret_cast<const float4*>(src + off + 8));
    const float4 d = *gl(reinterpret_cast<const float4*>(src + off + 12));
    v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w;
    v[4] = b.x; v[5] = b.y; v[6] = b.z; v[7] = b.w;
    v[8] = c.x; v[9] = c.y; v[10] = c.z; v[11] = c.w;
    v[12] = d.x; v[13] = d.y; v[14] = d.z; v[15] = d.w;
}

template <int Kind>
__device__ __forceinline__ void norm_stream16_finish(u32x4 h_lo, u32x4 h_hi, bool has_b, u32x4 b_lo, u32x4 b_hi,
                                                     float inj, void* h_out, void* x_out, const float (&sc)[16],
                                                     float eps, long long base, int wave, int lane, bool write_hx,
                                                     float (&sh_sq)[8], float (&xf)[16]) {
    constexpr int DIMS = 2048;
    float v[16];
    unpack16_k<Kind>(h_lo, h_hi, v);
    if (has_b) {
        float bv[16];
        unpack16_k<Kind>(b_lo, b_hi, bv);
#pragma unroll
        for (int j = 0; j < 16; ++j) v[j] = round_k<Kind>(v[j] + round_k<Kind>(bv[j] * inj));
        if (write_hx && h_out != nullptr) store16_k<Kind>(h_out, base, v);
    }
    // Match tf_fn_hc_norm_bf16 (256T = 8 waves x 8 elems/thread) sum_sq reduction order bit-for-bit:
    // each 128T thread holds two consecutive 256T threads (v[0..7] -> sq_lo, v[8..15] -> sq_hi).
    float sq_lo = 0.f, sq_hi = 0.f;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        sq_lo += v[2 * k] * v[2 * k] + v[2 * k + 1] * v[2 * k + 1];
        sq_hi += v[8 + 2 * k] * v[8 + 2 * k] + v[8 + 2 * k + 1] * v[8 + 2 * k + 1];
    }
#pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        sq_lo += __shfl_xor(sq_lo, off, 32);
        sq_hi += __shfl_xor(sq_hi, off, 32);
    }
    const float sq = sq_lo + sq_hi;
    if (lane == 0) sh_sq[2 * wave] = sq;
    if (lane == 16) sh_sq[2 * wave + 1] = sq;
    __syncthreads();
    float total_sq = 0.f;
#pragma unroll
    for (int w = 0; w < 8; ++w) total_sq += sh_sq[w];
    const float rinv = rsqrtf(total_sq / static_cast<float>(DIMS) + eps);
#pragma unroll
    for (int j = 0; j < 16; ++j) xf[j] = round_k<Kind>((v[j] * rinv) * sc[j]);
    if (write_hx) store16_k<Kind>(x_out, base, xf);
}

template <int Kind>
__device__ __forceinline__ void norm_stream16_b(const void* h_in, bool has_b, u32x4 b_lo, u32x4 b_hi, float inj,
                                                void* h_out, void* x_out, const float* scale, float eps, int row_idx,
                                                int s, int d0, int wave, int lane, bool write_hx, float (&sh_sq)[8],
                                                float (&xf)[16]) {
    constexpr int DIMS = 2048;
    constexpr int STREAMS = 4;
    const long long base = ((long long)row_idx * STREAMS + s) * DIMS + d0;
    const uint16_t* hp = static_cast<const uint16_t*>(h_in) + base;
    const u32x4 h_lo = *gl(reinterpret_cast<const u32x4*>(hp));
    const u32x4 h_hi = *gl(reinterpret_cast<const u32x4*>(hp + 8));
    float sc[16];
    load16_f32(scale, (long long)s * DIMS + d0, sc);
    norm_stream16_finish<Kind>(h_lo, h_hi, has_b, b_lo, b_hi, inj, h_out, x_out, sc, eps, base, wave, lane, write_hx,
                               sh_sq, xf);
}

template <int RM, int NC, int Kind>
__device__ __forceinline__ void hc_norm_gates_i8_impl(const void* h_in, const void* branch, const void* inj_in,
                                                      void* h_out, void* x_out, const float* scale, float eps,
                                                      const int8_t* w_q, const float* w_sc, void* act, void* inj_out,
                                                      int rows, int n, int low) {
    constexpr int DIMS = 2048;
    constexpr int STREAMS = 4;
    constexpr int K = DIMS * STREAMS;
    constexpr int N_KB = K >> 7;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int d0 = tid * 16;
    const bool write_hx = (blockIdx.x == 0);

    __shared__ float sh_sq[2][8];

    if constexpr (RM == 1 && NC == 2) {
        const int col0 = blockIdx.x * 2;
        const int m0 = blockIdx.y;
        if (col0 >= n || m0 >= rows) return;
        const int col1 = (col0 + 1 < n) ? (col0 + 1) : -1;
        const int col2 = (low == 256 && n == 260 && blockIdx.x >= 1 && blockIdx.x <= 4) ? (256 + blockIdx.x - 1) : -1;
        const bool has_b = (branch != nullptr);
        u32x4 b_lo = {0u, 0u, 0u, 0u}, b_hi = {0u, 0u, 0u, 0u};
        float inj_s[4] = {0.f, 0.f, 0.f, 0.f};
        if (has_b) {
            const uint16_t* bp = static_cast<const uint16_t*>(branch) + (long long)m0 * DIMS + d0;
            b_lo = *gl(reinterpret_cast<const u32x4*>(bp));
            b_hi = *gl(reinterpret_cast<const u32x4*>(bp + 8));
#pragma unroll
            for (int s = 0; s < 4; ++s) inj_s[s] = load(inj_in, Kind, (long long)m0 * 4 + s);
        }

        const int8_t* w0 = w_q + (long long)col0 * K;
        const float* s0 = w_sc + (long long)col0 * N_KB;
        const int8_t* w1 = (col1 >= 0) ? (w_q + (long long)col1 * K) : nullptr;
        const float* s1 = (col1 >= 0) ? (w_sc + (long long)col1 * N_KB) : nullptr;
        const int8_t* w2 = (col2 >= 0) ? (w_q + (long long)col2 * K) : nullptr;
        const float* s2 = (col2 >= 0) ? (w_sc + (long long)col2 * N_KB) : nullptr;

        // Issue stream 0 L2-hot h_in/scale first, then HBM NT w_q; inside the loop, prefetch stream s+1
        // in-place as stream s operands become dead (0 extra VGPRs, L2 loads ahead in AMD VMEM FIFO).
        long long base = (long long)m0 * STREAMS * DIMS + d0;
        const uint16_t* hp0 = static_cast<const uint16_t*>(h_in) + base;
        u32x4 h_lo = *gl(reinterpret_cast<const u32x4*>(hp0));
        u32x4 h_hi = *gl(reinterpret_cast<const u32x4*>(hp0 + 8));
        float sc[16];
        load16_f32(scale, d0, sc);
        const int kb0 = d0 >> 7;
        u32x4 c0 = __builtin_nontemporal_load(gl(reinterpret_cast<const u32x4*>(w0 + d0)));
        float sc0 = s0[kb0];
        u32x4 c1 = (w1 != nullptr) ? __builtin_nontemporal_load(gl(reinterpret_cast<const u32x4*>(w1 + d0)))
                                   : u32x4{0u, 0u, 0u, 0u};
        float sc1 = (s1 != nullptr) ? s1[kb0] : 0.f;
        u32x4 c2 = (w2 != nullptr) ? __builtin_nontemporal_load(gl(reinterpret_cast<const u32x4*>(w2 + d0)))
                                   : u32x4{0u, 0u, 0u, 0u};
        float sc2 = (s2 != nullptr) ? s2[kb0] : 0.f;

        float a0 = 0.f, a1 = 0.f, a2 = 0.f;
#pragma unroll 1
        for (int s = 0; s < STREAMS; ++s) {
            float xf[16];
            norm_stream16_finish<Kind>(h_lo, h_hi, has_b, b_lo, b_hi, inj_s[s], h_out, x_out, sc, eps, base, wave, lane,
                                       write_hx, sh_sq[s & 1], xf);
            const int sn = s + 1;
            const int noff = sn * DIMS + d0;
            const int nkb = noff >> 7;
            if (sn < STREAMS) {
                base = ((long long)m0 * STREAMS + sn) * DIMS + d0;
                const uint16_t* hpn = static_cast<const uint16_t*>(h_in) + base;
                h_lo = *gl(reinterpret_cast<const u32x4*>(hpn));
                h_hi = *gl(reinterpret_cast<const u32x4*>(hpn + 8));
                load16_f32(scale, (long long)sn * DIMS + d0, sc);
            }
            a0 = fmaf(dot_i8x16(c0, xf), sc0, a0);
            if (sn < STREAMS) {
                c0 = __builtin_nontemporal_load(gl(reinterpret_cast<const u32x4*>(w0 + noff)));
                sc0 = s0[nkb];
            }
            if (w1 != nullptr) {
                a1 = fmaf(dot_i8x16(c1, xf), sc1, a1);
                if (sn < STREAMS) {
                    c1 = __builtin_nontemporal_load(gl(reinterpret_cast<const u32x4*>(w1 + noff)));
                    sc1 = s1[nkb];
                }
            }
            if (w2 != nullptr) {
                a2 = fmaf(dot_i8x16(c2, xf), sc2, a2);
                if (sn < STREAMS) {
                    c2 = __builtin_nontemporal_load(gl(reinterpret_cast<const u32x4*>(w2 + noff)));
                    sc2 = s2[nkb];
                }
            }
        }

        __shared__ float sh_acc[4][3];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            a0 += __shfl_xor(a0, off, 32);
            a1 += __shfl_xor(a1, off, 32);
            a2 += __shfl_xor(a2, off, 32);
        }
        if (lane == 0) {
            sh_acc[wave][0] = a0;
            sh_acc[wave][1] = a1;
            sh_acc[wave][2] = a2;
        }
        __syncthreads();
        if (tid < 3) {
            const int col = (tid == 0) ? col0 : ((tid == 1) ? col1 : col2);
            if (col >= 0) {
                const float sum = (sh_acc[0][tid] + sh_acc[1][tid]) + (sh_acc[2][tid] + sh_acc[3][tid]);
                const float v = round_k<Kind>(round_k<Kind>(sum) * 0.25f);
                if (col < low) {
                    store(act, Kind, (long long)m0 * low + col, silu(v));
                } else if (inj_out != nullptr) {
                    store(inj_out, Kind, (long long)m0 * STREAMS + col - low, 2.f * round_k<Kind>(sigmoid(v)));
                }
            }
        }
        return;
    }

    const int col0 = blockIdx.x * NC;
    const int m0 = blockIdx.y * RM;
    if (col0 >= n || m0 >= rows) return;
    const int R = min(RM, rows - m0);
    const int C = min(NC, n - col0);
    __shared__ float sh_acc[4][NC];

#pragma unroll 1
    for (int r = 0; r < R; ++r) {
        const bool has_b = (branch != nullptr);
        u32x4 b_lo = {0u, 0u, 0u, 0u}, b_hi = {0u, 0u, 0u, 0u};
        float inj_s[4] = {0.f, 0.f, 0.f, 0.f};
        if (has_b) {
            const uint16_t* bp = static_cast<const uint16_t*>(branch) + (long long)(m0 + r) * DIMS + d0;
            b_lo = *gl(reinterpret_cast<const u32x4*>(bp));
            b_hi = *gl(reinterpret_cast<const u32x4*>(bp + 8));
#pragma unroll
            for (int s = 0; s < 4; ++s) inj_s[s] = load(inj_in, Kind, (long long)(m0 + r) * 4 + s);
        }
        float acc[NC];
#pragma unroll
        for (int c = 0; c < NC; ++c) acc[c] = 0.f;
#pragma unroll 1
        for (int s = 0; s < STREAMS; ++s) {
            u32x4 wv[NC];
            float sv[NC];
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                if (c < C) {
                    const long long wr_off = (long long)(col0 + c) * K + s * DIMS + d0;
                    wv[c] = *gl(reinterpret_cast<const u32x4*>(w_q + wr_off));
                    sv[c] = w_sc[(long long)(col0 + c) * N_KB + ((s * DIMS + d0) >> 7)];
                }
            }
            float xf[16];
            norm_stream16_b<Kind>(h_in, has_b, b_lo, b_hi, inj_s[s], h_out, x_out, scale, eps, m0 + r, s, d0, wave,
                                  lane, write_hx, sh_sq[s & 1], xf);
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                if (c < C) acc[c] = fmaf(dot_i8x16(wv[c], xf), sv[c], acc[c]);
            }
        }
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            if (c < C) {
                float a = acc[c];
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) a += __shfl_xor(a, off, 32);
                if (lane == 0) sh_acc[wave][c] = a;
            }
        }
        __syncthreads();
        if (tid < C) {
            const int col = col0 + tid;
            const float sum = (sh_acc[0][tid] + sh_acc[1][tid]) + (sh_acc[2][tid] + sh_acc[3][tid]);
            const float v = round_k<Kind>(round_k<Kind>(sum) * 0.25f);
            if (col < low) {
                store(act, Kind, (long long)(m0 + r) * low + col, silu(v));
            } else if (inj_out != nullptr) {
                store(inj_out, Kind, (long long)(m0 + r) * STREAMS + col - low, 2.f * round_k<Kind>(sigmoid(v)));
            }
        }
        if (r + 1 < R) __syncthreads();
    }
}

template <int RM, int NC>
__device__ __forceinline__ void hc_norm_gates_i8_body(const void* h_in, const void* branch, const void* inj_in,
                                                      void* h_out, void* x_out, const float* scale, float eps,
                                                      const int8_t* w_q, const float* w_sc, void* act, void* inj_out,
                                                      int kind, int rows, int n, int low) {
    if (kind == 2) {
        hc_norm_gates_i8_impl<RM, NC, 2>(h_in, branch, inj_in, h_out, x_out, scale, eps, w_q, w_sc, act, inj_out, rows,
                                         n, low);
    } else {
        hc_norm_gates_i8_impl<RM, NC, 1>(h_in, branch, inj_in, h_out, x_out, scale, eps, w_q, w_sc, act, inj_out, rows,
                                         n, low);
    }
}

}  // namespace tf_exl3

#include "exl3/plain_hc_fuse_i8.hpp"
#include "exl3/plain_hc_wmma_i8.hpp"
#include "exl3/plain_hc_wmma_m1_i8.hpp"
