#pragma once

// 6-bit affine per-32 HC decode kernels (0.875 B/w = 299.6 MB across 81 layers -> 475.6 us floor on gfx1201):
//   - Layout per row of width K (K % 128 == 0):
//       w_lo [N, K/2] bytes: low 4 bits of q in 0..63 (u32x2 = 8 B per 16 weights)
//       w_hi [N, K/4] bytes: high 2 bits of q in 0..63 (uint32_t = 4 B per 16 weights)
//       w_sc [N, K/32] __half2: (.x = scale, .y = min) per 32-element group
//   - Reuses sum16(xf) once per stream/tile across all columns/streams; bit-exact M = 1 == M = 16.

#include "exl3/plain_hc_norm_i8.hpp"

namespace tf_exl3 {

typedef uint32_t u32x2 __attribute__((ext_vector_type(2)));

__device__ __forceinline__ float sum16(const float (&xf)[16]) {
    const float a = ((xf[0] + xf[1]) + (xf[2] + xf[3])) + ((xf[4] + xf[5]) + (xf[6] + xf[7]));
    const float b = ((xf[8] + xf[9]) + (xf[10] + xf[11])) + ((xf[12] + xf[13]) + (xf[14] + xf[15]));
    return a + b;
}

__device__ __forceinline__ float dot_u6x16(u32x2 lo, uint32_t hi, const float (&xf)[16]) {
    float d = 0.f;
    uint32_t w0 = lo[0];
    uint32_t w1 = lo[1];
    uint32_t h = hi;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const uint32_t q = (w0 & 0xfu) | ((h & 0x3u) << 4);
        d = fmaf(xf[j], static_cast<float>(q), d);
        w0 >>= 4;
        h >>= 2;
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const uint32_t q = (w1 & 0xfu) | ((h & 0x3u) << 4);
        d = fmaf(xf[8 + j], static_cast<float>(q), d);
        w1 >>= 4;
        h >>= 2;
    }
    return d;
}

__device__ __forceinline__ float fma_q6x16(u32x2 lo, uint32_t hi, __half2 sm_h, const float (&xf)[16], float sx,
                                           float acc) {
    const float2 sm = __half22float2(sm_h);
    return fmaf(dot_u6x16(lo, hi, xf), sm.x, fmaf(sx, sm.y, acc));
}

template <int RM, int NC, int Kind>
__device__ __forceinline__ void hc_norm_gates_q6_impl(const void* h_in, const void* branch, const void* inj_in,
                                                      void* h_out, void* x_out, const float* scale, float eps,
                                                      const uint8_t* w_lo, const uint8_t* w_hi, const __half2* w_sc,
                                                      void* act, void* inj_out, int rows, int n, int low) {
    constexpr int DIMS = 2048;
    constexpr int STREAMS = 4;
    constexpr int K = DIMS * STREAMS;
    constexpr int N_G = K >> 5;
    constexpr int LO_STRIDE = K >> 1;
    constexpr int HI_STRIDE = K >> 2;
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

        const uint8_t* l0 = w_lo + (long long)col0 * LO_STRIDE;
        const uint8_t* h0 = w_hi + (long long)col0 * HI_STRIDE;
        const __half2* s0 = w_sc + (long long)col0 * N_G;
        const uint8_t* l1 = (col1 >= 0) ? (w_lo + (long long)col1 * LO_STRIDE) : nullptr;
        const uint8_t* h1 = (col1 >= 0) ? (w_hi + (long long)col1 * HI_STRIDE) : nullptr;
        const __half2* s1 = (col1 >= 0) ? (w_sc + (long long)col1 * N_G) : nullptr;
        const uint8_t* l2 = (col2 >= 0) ? (w_lo + (long long)col2 * LO_STRIDE) : nullptr;
        const uint8_t* h2 = (col2 >= 0) ? (w_hi + (long long)col2 * HI_STRIDE) : nullptr;
        const __half2* s2 = (col2 >= 0) ? (w_sc + (long long)col2 * N_G) : nullptr;

        float a0 = 0.f, a1 = 0.f, a2 = 0.f;
#pragma unroll 1
        for (int s = 0; s < STREAMS; ++s) {
            // Issue L2-hot h_in and scale FIRST so VMEM FIFO overlaps norm_stream16 with HBM w_lo/w_hi loads.
            const long long base = ((long long)m0 * STREAMS + s) * DIMS + d0;
            const uint16_t* hp = static_cast<const uint16_t*>(h_in) + base;
            const u32x4 h_lo = *gl(reinterpret_cast<const u32x4*>(hp));
            const u32x4 h_hi = *gl(reinterpret_cast<const u32x4*>(hp + 8));
            float sc[16];
            load16_f32(scale, (long long)s * DIMS + d0, sc);

            const int off = s * DIMS + d0;
            const int nlo = off >> 1, nhi = off >> 2, ng = off >> 5;
            const u32x2 cl0 = __builtin_nontemporal_load(gl(reinterpret_cast<const u32x2*>(l0 + nlo)));
            const uint32_t ch0 = __builtin_nontemporal_load(gl(reinterpret_cast<const uint32_t*>(h0 + nhi)));
            const __half2 cs0 = s0[ng];
            const u32x2 cl1 = (l1 != nullptr) ? __builtin_nontemporal_load(gl(reinterpret_cast<const u32x2*>(l1 + nlo)))
                                              : u32x2{0u, 0u};
            const uint32_t ch1 = (h1 != nullptr) ? __builtin_nontemporal_load(gl(reinterpret_cast<const uint32_t*>(h1 + nhi))) : 0u;
            const __half2 cs1 = (s1 != nullptr) ? s1[ng] : __half2{};
            const u32x2 cl2 = (l2 != nullptr) ? __builtin_nontemporal_load(gl(reinterpret_cast<const u32x2*>(l2 + nlo)))
                                              : u32x2{0u, 0u};
            const uint32_t ch2 = (h2 != nullptr) ? __builtin_nontemporal_load(gl(reinterpret_cast<const uint32_t*>(h2 + nhi))) : 0u;
            const __half2 cs2 = (s2 != nullptr) ? s2[ng] : __half2{};

            float xf[16];
            norm_stream16_finish<Kind>(h_lo, h_hi, has_b, b_lo, b_hi, inj_s[s], h_out, x_out, sc, eps, base, wave, lane,
                                       write_hx, sh_sq[s & 1], xf);
            const float sx = sum16(xf);
            a0 = fma_q6x16(cl0, ch0, cs0, xf, sx, a0);
            if (l1 != nullptr) a1 = fma_q6x16(cl1, ch1, cs1, xf, sx, a1);
            if (l2 != nullptr) a2 = fma_q6x16(cl2, ch2, cs2, xf, sx, a2);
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
            u32x2 wlo[NC];
            uint32_t whi[NC];
            __half2 wsm[NC];
            const int off = s * DIMS + d0;
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                if (c < C) {
                    wlo[c] = *gl(reinterpret_cast<const u32x2*>(w_lo + (long long)(col0 + c) * LO_STRIDE + (off >> 1)));
                    whi[c] = *gl(reinterpret_cast<const uint32_t*>(w_hi + (long long)(col0 + c) * HI_STRIDE + (off >> 2)));
                    wsm[c] = w_sc[(long long)(col0 + c) * N_G + (off >> 5)];
                }
            }
            float xf[16];
            norm_stream16_b<Kind>(h_in, has_b, b_lo, b_hi, inj_s[s], h_out, x_out, scale, eps, m0 + r, s, d0, wave,
                                  lane, write_hx, sh_sq[s & 1], xf);
            const float sx = sum16(xf);
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                if (c < C) acc[c] = fma_q6x16(wlo[c], whi[c], wsm[c], xf, sx, acc[c]);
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
__device__ __forceinline__ void hc_norm_gates_q6_body(const void* h_in, const void* branch, const void* inj_in,
                                                      void* h_out, void* x_out, const float* scale, float eps,
                                                      const uint8_t* w_lo, const uint8_t* w_hi, const __half2* w_sc,
                                                      void* act, void* inj_out, int kind, int rows, int n, int low) {
    if (kind == 2) {
        hc_norm_gates_q6_impl<RM, NC, 2>(h_in, branch, inj_in, h_out, x_out, scale, eps, w_lo, w_hi, w_sc, act, inj_out,
                                         rows, n, low);
    } else {
        hc_norm_gates_q6_impl<RM, NC, 1>(h_in, branch, inj_in, h_out, x_out, scale, eps, w_lo, w_hi, w_sc, act, inj_out,
                                         rows, n, low);
    }
}

// Standalone 6-bit hc.down + silu/2*sigmoid (128T): used by last_row / tap capture, bit-exact M=1 vs M=16.
template <int RM, int NC>
__device__ __forceinline__ void hc_gates_q6_body(const void* x, int x_kind, const uint8_t* w_lo, const uint8_t* w_hi,
                                                 const __half2* w_sc, void* act, void* inject, int y_kind, int rows,
                                                 int n, int k, int low, int streams) {
    constexpr int kStep = 128 * 16;
    const int col0 = blockIdx.x * NC;
    const int m0 = blockIdx.y * RM;
    if (col0 >= n || m0 >= rows) return;
    const int R = min(RM, rows - m0);
    const int C = min(NC, n - col0);
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int i0 = tid * 16;
    const int n_g = k >> 5;
    const long long lo_s = k >> 1;
    const long long hi_s = k >> 2;
    __shared__ float sh_acc[4][NC];

#pragma unroll 1
    for (int r = 0; r < R; ++r) {
        float acc[NC];
#pragma unroll
        for (int c = 0; c < NC; ++c) acc[c] = 0.f;
        for (int i = i0; i < k; i += kStep) {
            float xf[16];
            load_x16(x, x_kind, (long long)(m0 + r) * k + i, xf);
            const float sx = sum16(xf);
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                if (c < C) {
                    const u32x2 lo = __builtin_nontemporal_load(
                        gl(reinterpret_cast<const u32x2*>(w_lo + (long long)(col0 + c) * lo_s + (i >> 1))));
                    const uint32_t hi = __builtin_nontemporal_load(
                        gl(reinterpret_cast<const uint32_t*>(w_hi + (long long)(col0 + c) * hi_s + (i >> 2))));
                    const __half2 sm = w_sc[(long long)(col0 + c) * n_g + (i >> 5)];
                    acc[c] = fma_q6x16(lo, hi, sm, xf, sx, acc[c]);
                }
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
            const float v = rounded(rounded(sum, y_kind) / static_cast<float>(streams), y_kind);
            if (col < low) {
                store(act, y_kind, (long long)(m0 + r) * low + col, silu(v));
            } else if (inject != nullptr) {
                store(inject, y_kind, (long long)(m0 + r) * streams + col - low, 2.f * rounded(sigmoid(v), y_kind));
            }
        }
        if (r + 1 < R) __syncthreads();
    }
}

// Fused 6-bit hc.up + tf_fn_hc_mix (256T, 16 dims/WG, 16 lanes/dim, streams <= 4): bit-exact M=1 vs M=16.
template <int RM>
__device__ __forceinline__ void hc_mix_q6_body(const void* act, int x_kind, const uint8_t* w_lo, const uint8_t* w_hi,
                                               const __half2* w_sc, const void* x_streams, void* mixed, int y_kind,
                                               int rows, int streams, int dims, int k) {
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int hlane = tid & 15;
    const int m0 = blockIdx.y * RM;
    const int d = blockIdx.x * 16 + (tid >> 4);
    if (m0 >= rows) return;
    const int R = min(RM, rows - m0);
    const int n_g = k >> 5;
    const long long lo_s = k >> 1;
    const long long hi_s = k >> 2;

    if constexpr (RM == 16) {
        __shared__ __attribute__((aligned(16))) uint32_t sh_x[16][128];
        const bool use_lds = (k <= 256 && x_kind != 0);
        if (use_lds) {
            const int n_vec = k >> 3;
            const int total_v = R * n_vec;
            for (int idx = tid; idx < total_v; idx += 256) {
                const int r = idx / n_vec;
                const int v = idx % n_vec;
                const long long off = (long long)(m0 + r) * k + v * 8;
                const u32x4 xv = *gl(reinterpret_cast<const u32x4*>(static_cast<const uint16_t*>(act) + off));
                *reinterpret_cast<u32x4*>(&sh_x[r][v * 4]) = xv;
            }
            __syncthreads();
        }
        if (d >= dims) return;
        float my_g[4] = {0.f, 0.f, 0.f, 0.f};
        if (use_lds) {
            const int i = hlane * 16;
            const int g = i >> 5;
            const int i_u32 = hlane * 8;
            for (int ss = 0; ss < streams; ++ss) {
                const int s = (streams == 4) ? ((ss + wave) & 3) : ss;
                const long long row = (long long)(s * dims + d);
                const u32x2 lo = (i < k) ? __builtin_nontemporal_load(gl(reinterpret_cast<const u32x2*>(w_lo + row * lo_s + (i >> 1))))
                                         : u32x2{0u, 0u};
                const uint32_t hi = (i < k) ? __builtin_nontemporal_load(gl(reinterpret_cast<const uint32_t*>(w_hi + row * hi_s + (i >> 2)))) : 0u;
                const __half2 sm = (i < k) ? w_sc[row * n_g + g] : __half2{};
#pragma unroll 1
                for (int r = 0; r < R; ++r) {
                    float a = 0.f;
                    if (i < k) {
                        const u32x4 v0 = *reinterpret_cast<const u32x4*>(&sh_x[r][i_u32]);
                        const u32x4 v1 = *reinterpret_cast<const u32x4*>(&sh_x[r][i_u32 + 4]);
                        float xf[16];
                        if (x_kind == 2) unpack16_k<2>(v0, v1, xf);
                        else unpack16_k<1>(v0, v1, xf);
                        a = fma_q6x16(lo, hi, sm, xf, sum16(xf), 0.f);
                    }
#pragma unroll
                    for (int off = 8; off > 0; off >>= 1) a += __shfl_xor(a, off, 32);
                    if (hlane == r) set4(my_g, s, a);
                }
            }
        } else {
            for (int ss = 0; ss < streams; ++ss) {
                const int s = (streams == 4) ? ((ss + wave) & 3) : ss;
                const long long row = (long long)(s * dims + d);
#pragma unroll 1
                for (int r = 0; r < R; ++r) {
                    float a = 0.f;
                    for (int i = hlane * 16; i < k; i += 256) {
                        const u32x2 lo = __builtin_nontemporal_load(gl(reinterpret_cast<const u32x2*>(w_lo + row * lo_s + (i >> 1))));
                        const uint32_t hi = __builtin_nontemporal_load(gl(reinterpret_cast<const uint32_t*>(w_hi + row * hi_s + (i >> 2))));
                        const __half2 sm = w_sc[row * n_g + (i >> 5)];
                        float xf[16];
                        load_x16(act, x_kind, (long long)(m0 + r) * k + i, xf);
                        a = fma_q6x16(lo, hi, sm, xf, sum16(xf), a);
                    }
#pragma unroll
                    for (int off = 8; off > 0; off >>= 1) a += __shfl_xor(a, off, 32);
                    if (hlane == r) set4(my_g, s, a);
                }
            }
        }
        if (hlane < R) {
            float total = 0.f;
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                if (s < streams) {
                    const long long at = ((long long)(m0 + hlane) * streams + s) * dims + d;
                    const float gate = rounded(sigmoid(rounded(my_g[s], y_kind)), y_kind);
                    total += rounded(gate * load(x_streams, y_kind, at), y_kind);
                }
            }
            store(mixed, y_kind, (long long)(m0 + hlane) * dims + d, total / static_cast<float>(streams));
        }
        return;
    }

    if (d >= dims) return;
    // Branch-free BF16 4x-MLP fast path for M=1, K=256, streams=4: 48 B NT burst (25% less than int8).
    if (x_kind == 2 && y_kind == 2 && k == 256 && streams == 4) {
        const int i = hlane * 16;
        const int g = i >> 5;
        const int s0 = wave & 3, s1 = (wave + 1) & 3, s2 = (wave + 2) & 3, s3 = (wave + 3) & 3;
        const long long r0 = (long long)(s0 * dims + d), r1 = (long long)(s1 * dims + d);
        const long long r2 = (long long)(s2 * dims + d), r3 = (long long)(s3 * dims + d);
        const u32x2 lo0 = __builtin_nontemporal_load(gl(reinterpret_cast<const u32x2*>(w_lo + r0 * 128 + (i >> 1))));
        const u32x2 lo1 = __builtin_nontemporal_load(gl(reinterpret_cast<const u32x2*>(w_lo + r1 * 128 + (i >> 1))));
        const u32x2 lo2 = __builtin_nontemporal_load(gl(reinterpret_cast<const u32x2*>(w_lo + r2 * 128 + (i >> 1))));
        const u32x2 lo3 = __builtin_nontemporal_load(gl(reinterpret_cast<const u32x2*>(w_lo + r3 * 128 + (i >> 1))));
        const uint32_t hi0 = __builtin_nontemporal_load(gl(reinterpret_cast<const uint32_t*>(w_hi + r0 * 64 + (i >> 2))));
        const uint32_t hi1 = __builtin_nontemporal_load(gl(reinterpret_cast<const uint32_t*>(w_hi + r1 * 64 + (i >> 2))));
        const uint32_t hi2 = __builtin_nontemporal_load(gl(reinterpret_cast<const uint32_t*>(w_hi + r2 * 64 + (i >> 2))));
        const uint32_t hi3 = __builtin_nontemporal_load(gl(reinterpret_cast<const uint32_t*>(w_hi + r3 * 64 + (i >> 2))));
        const __half2 sm0 = w_sc[r0 * 8 + g], sm1 = w_sc[r1 * 8 + g];
        const __half2 sm2 = w_sc[r2 * 8 + g], sm3 = w_sc[r3 * 8 + g];
        const uint16_t* act16 = static_cast<const uint16_t*>(act) + (long long)m0 * 256 + i;
        const u32x4 xv0 = *gl(reinterpret_cast<const u32x4*>(act16));
        const u32x4 xv1 = *gl(reinterpret_cast<const u32x4*>(act16 + 8));
        uint16_t xb0 = 0, xb1 = 0, xb2 = 0, xb3 = 0;
        if (hlane == 0) {
            const uint16_t* xs = static_cast<const uint16_t*>(x_streams) + (long long)m0 * 4 * dims + d;
            xb0 = xs[0 * dims]; xb1 = xs[1 * dims]; xb2 = xs[2 * dims]; xb3 = xs[3 * dims];
        }
        float xf[16];
        unpack16_k<2>(xv0, xv1, xf);
        const float sx = sum16(xf);
        float gv[4] = {0.f, 0.f, 0.f, 0.f};
        auto red = [&](u32x2 lo, uint32_t hi, __half2 sm, int s) {
            float a = fma_q6x16(lo, hi, sm, xf, sx, 0.f);
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) a += __shfl_xor(a, off, 32);
            if (hlane == 0) set4(gv, s, a);
        };
        red(lo0, hi0, sm0, s0);
        red(lo1, hi1, sm1, s1);
        red(lo2, hi2, sm2, s2);
        red(lo3, hi3, sm3, s3);
        if (hlane == 0) {
            auto term = [](float v, uint16_t xb) -> float {
                const float g_r = bf16_to_float(float_to_bf16(v));
                const float gate = bf16_to_float(float_to_bf16(sigmoid(g_r)));
                return bf16_to_float(float_to_bf16(gate * bf16_to_float(xb)));
            };
            float total = term(gv[0], xb0) + term(gv[1], xb1);
            total += term(gv[2], xb2);
            total += term(gv[3], xb3);
            static_cast<uint16_t*>(mixed)[(long long)m0 * dims + d] = float_to_bf16(total * 0.25f);
        }
        return;
    }

    float gv[4] = {0.f, 0.f, 0.f, 0.f};
    for (int ss = 0; ss < streams; ++ss) {
        const int s = (streams == 4) ? ((ss + wave) & 3) : ss;
        const long long row = (long long)(s * dims + d);
        float a = 0.f;
        for (int i = hlane * 16; i < k; i += 256) {
            const u32x2 lo = __builtin_nontemporal_load(gl(reinterpret_cast<const u32x2*>(w_lo + row * lo_s + (i >> 1))));
            const uint32_t hi = __builtin_nontemporal_load(gl(reinterpret_cast<const uint32_t*>(w_hi + row * hi_s + (i >> 2))));
            const __half2 sm = w_sc[row * n_g + (i >> 5)];
            float xf[16];
            load_x16(act, x_kind, (long long)m0 * k + i, xf);
            a = fma_q6x16(lo, hi, sm, xf, sum16(xf), a);
        }
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) a += __shfl_xor(a, off, 32);
        if (hlane == 0) set4(gv, s, a);
    }
    if (hlane == 0) {
        float total = 0.f;
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            if (s < streams) {
                const long long at = ((long long)m0 * streams + s) * dims + d;
                const float gate = rounded(sigmoid(rounded(gv[s], y_kind)), y_kind);
                total += rounded(gate * load(x_streams, y_kind, at), y_kind);
            }
        }
        store(mixed, y_kind, (long long)m0 * dims + d, total / static_cast<float>(streams));
    }
}

}  // namespace tf_exl3
