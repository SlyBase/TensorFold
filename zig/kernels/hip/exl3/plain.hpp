#pragma once

// Vectorized 128-bit FP16 plain linear kernels (y[M, N] = x[M, K] . w[N, K]^T) for unquantized EXL3 checkpoint weights:
//   - plain_col_m1 / plain_col_m16 (NC=1, 128T): K >= 1024, K % 8 == 0; 2x prefetched non-temporal w (hc.down, ple.kv).
//   - plain_col4_m16 (NC=2, 128T): K >= 1024, K % 8 == 0, N >= 64, M > 1; 2 cols/WG, 2x L2 X reuse, high occupancy.
//   - plain_row_m1 / plain_row_m16 (256T): K < 1024, K % 8 == 0; 2 cols/wave (16 cols/WG), LDS X at M > 1 (hc.up).
// All variants execute identical per-element FP32 FMA and wave/block reduction order so M = 1 and M > 1 are bit-exact.

#include "decode.hpp"

namespace tf_exl3 {

__device__ __forceinline__ void unpack_f16x8(u32x4 v, float (&out)[8]) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint32_t u = v[j];
        const __half2 h = __builtin_bit_cast(__half2, u);
        const float2 f = __half22float2(h);
        out[2 * j] = f.x;
        out[2 * j + 1] = f.y;
    }
}

__device__ __forceinline__ void unpack_bf16x8(u32x4 v, float (&out)[8]) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        out[2 * j] = __uint_as_float((v[j] & 0xffffu) << 16);
        out[2 * j + 1] = __uint_as_float(v[j] & 0xffff0000u);
    }
}

template <int XK>
__device__ __forceinline__ void load_x8_k(const void* x, long long off, float (&out)[8]) {
    if constexpr (XK == 2) {
        const u32x4 v = *gl(reinterpret_cast<const u32x4*>(static_cast<const uint16_t*>(x) + off));
        unpack_bf16x8(v, out);
    } else if constexpr (XK == 1) {
        const u32x4 v = *gl(reinterpret_cast<const u32x4*>(static_cast<const __half*>(x) + off));
        unpack_f16x8(v, out);
    } else {
        const float4 a = *gl(reinterpret_cast<const float4*>(static_cast<const float*>(x) + off));
        const float4 b = *gl(reinterpret_cast<const float4*>(static_cast<const float*>(x) + off + 4));
        out[0] = a.x;
        out[1] = a.y;
        out[2] = a.z;
        out[3] = a.w;
        out[4] = b.x;
        out[5] = b.y;
        out[6] = b.z;
        out[7] = b.w;
    }
}

__device__ __forceinline__ void load_x8(const void* x, int x_kind, long long off, float (&out)[8]) {
    if (x_kind == 2) {
        load_x8_k<2>(x, off, out);
    } else if (x_kind == 1) {
        load_x8_k<1>(x, off, out);
    } else {
        load_x8_k<0>(x, off, out);
    }
}

template <int RM, int NC, int XK>
__device__ __forceinline__ void plain_col_loop(const void* x, const __half* w, int col0, int C, int m0, int R, int k,
                                               int tid, float (&acc)[NC][RM]) {
    constexpr int kStep = 128 * 8;
    const int i0 = tid * 8;
    if (i0 >= k) return;
    if constexpr (RM == 1 && NC == 1) {
        const __half* wr = w + (long long)col0 * k;
        u32x4 pf0 = __builtin_nontemporal_load(gl(reinterpret_cast<const u32x4*>(wr + i0)));
        u32x4 pf1 = (i0 + kStep < k) ? __builtin_nontemporal_load(gl(reinterpret_cast<const u32x4*>(wr + i0 + kStep)))
                                     : u32x4{0u, 0u, 0u, 0u};
        float a = acc[0][0];
        for (int i = i0; i < k; i += kStep) {
            const u32x4 cur = pf0;
            pf0 = pf1;
            const int nxt2 = i + 2 * kStep;
            if (nxt2 < k) pf1 = __builtin_nontemporal_load(gl(reinterpret_cast<const u32x4*>(wr + nxt2)));
            float wf[8], xf[8];
            unpack_f16x8(cur, wf);
            load_x8_k<XK>(x, (long long)m0 * k + i, xf);
#pragma unroll
            for (int j = 0; j < 8; ++j) a = fmaf(xf[j], wf[j], a);
        }
        acc[0][0] = a;
        return;
    }
    u32x4 pf[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        if (c < C) {
            pf[c] = __builtin_nontemporal_load(gl(reinterpret_cast<const u32x4*>(w + (long long)(col0 + c) * k + i0)));
        }
    }
    for (int i = i0; i < k; i += kStep) {
        u32x4 cur[NC];
#pragma unroll
        for (int c = 0; c < NC; ++c) cur[c] = pf[c];
        const int nxt = i + kStep;
        if (nxt < k) {
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                if (c < C) {
                    pf[c] = __builtin_nontemporal_load(
                        gl(reinterpret_cast<const u32x4*>(w + (long long)(col0 + c) * k + nxt)));
                }
            }
        }
        float wf[NC][8];
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            if (c < C) unpack_f16x8(cur[c], wf[c]);
        }
#pragma unroll
        for (int r = 0; r < RM; ++r) {
            if (r < R) {
                float xf[8];
                load_x8_k<XK>(x, (long long)(m0 + r) * k + i, xf);
#pragma unroll
                for (int c = 0; c < NC; ++c) {
                    if (c < C) {
                        float a = acc[c][r];
#pragma unroll
                        for (int j = 0; j < 8; ++j) a = fmaf(xf[j], wf[c][j], a);
                        acc[c][r] = a;
                    }
                }
            }
        }
    }
}

template <int RM, int NC>
__device__ __forceinline__ void plain_col_body(const void* x, int x_kind, const __half* w, void* y, int y_kind,
                                               int rows, int n, int k) {
    const int col0 = blockIdx.x * NC;
    const int m0 = blockIdx.y * RM;
    if (col0 >= n || m0 >= rows) return;
    const int R = min(RM, rows - m0);
    const int C = min(NC, n - col0);
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;

    float acc[NC][RM];
#pragma unroll
    for (int c = 0; c < NC; ++c)
#pragma unroll
        for (int r = 0; r < RM; ++r) acc[c][r] = 0.f;

    if (x_kind == 2) {
        plain_col_loop<RM, NC, 2>(x, w, col0, C, m0, R, k, tid, acc);
    } else if (x_kind == 1) {
        plain_col_loop<RM, NC, 1>(x, w, col0, C, m0, R, k, tid, acc);
    } else {
        plain_col_loop<RM, NC, 0>(x, w, col0, C, m0, R, k, tid, acc);
    }

    __shared__ float sh[4][NC][RM];
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        if (c < C) {
#pragma unroll
            for (int r = 0; r < RM; ++r) {
                float a = acc[c][r];
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) a += __shfl_xor(a, off, 32);
                if (lane == 0 && r < R) sh[wave][c][r] = a;
            }
        }
    }
    __syncthreads();

    if (tid < C * R) {
        const int c = tid / R;
        const int r = tid % R;
        const float sum = (sh[0][c][r] + sh[1][c][r]) + (sh[2][c][r] + sh[3][c][r]);
        store(y, y_kind, (long long)(m0 + r) * n + col0 + c, sum);
    }
}

// Fused hc.down + tf_fn_hc_gates (128T): exact plain_col_loop + silu(z/streams) to act, 2*sigmoid(z/streams) to inject.
template <int RM, int NC>
__device__ __forceinline__ void plain_col_hc_gates_body(const void* x, int x_kind, const __half* w, void* act,
                                                        void* inject, int y_kind, int rows, int n, int k, int low,
                                                        int streams) {
    const int col0 = blockIdx.x * NC;
    const int m0 = blockIdx.y * RM;
    if (col0 >= n || m0 >= rows) return;
    const int R = min(RM, rows - m0);
    const int C = min(NC, n - col0);
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;

    float acc[NC][RM];
#pragma unroll
    for (int c = 0; c < NC; ++c)
#pragma unroll
        for (int r = 0; r < RM; ++r) acc[c][r] = 0.f;

    if (x_kind == 2) {
        plain_col_loop<RM, NC, 2>(x, w, col0, C, m0, R, k, tid, acc);
    } else if (x_kind == 1) {
        plain_col_loop<RM, NC, 1>(x, w, col0, C, m0, R, k, tid, acc);
    } else {
        plain_col_loop<RM, NC, 0>(x, w, col0, C, m0, R, k, tid, acc);
    }

    __shared__ float sh[4][NC][RM];
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        if (c < C) {
#pragma unroll
            for (int r = 0; r < RM; ++r) {
                float a = acc[c][r];
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) a += __shfl_xor(a, off, 32);
                if (lane == 0 && r < R) sh[wave][c][r] = a;
            }
        }
    }
    __syncthreads();

    if (tid < C * R) {
        const int c = tid / R;
        const int r = tid % R;
        const int col = col0 + c;
        const float sum = (sh[0][c][r] + sh[1][c][r]) + (sh[2][c][r] + sh[3][c][r]);
        const float v = rounded(rounded(sum, y_kind) / static_cast<float>(streams), y_kind);
        if (col < low) {
            store(act, y_kind, (long long)(m0 + r) * low + col, silu(v));
        } else if (inject != nullptr) {
            store(inject, y_kind, (long long)(m0 + r) * streams + col - low, 2.f * rounded(sigmoid(v), y_kind));
        }
    }
}

// Paired 128T plain_col for two small projections sharing x (e.g. gdn.a + gdn.b): bit-exact to separate plain_col calls.
template <int RM>
__device__ __forceinline__ void plain_col_pair_body(const void* x, int x_kind, const __half* w0, void* y0, int n0,
                                                    const __half* w1, void* y1, int n1, int y_kind, int rows, int k) {
    const int gcol = blockIdx.x;
    const int m0 = blockIdx.y * RM;
    if (gcol >= n0 + n1 || m0 >= rows) return;
    const bool second = gcol >= n0;
    const int col = second ? (gcol - n0) : gcol;
    const __half* w = second ? w1 : w0;
    void* y = second ? y1 : y0;
    const int n = second ? n1 : n0;
    const int R = min(RM, rows - m0);
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;

    float acc[1][RM];
#pragma unroll
    for (int r = 0; r < RM; ++r) acc[0][r] = 0.f;

    if (x_kind == 2) {
        plain_col_loop<RM, 1, 2>(x, w, col, 1, m0, R, k, tid, acc);
    } else if (x_kind == 1) {
        plain_col_loop<RM, 1, 1>(x, w, col, 1, m0, R, k, tid, acc);
    } else {
        plain_col_loop<RM, 1, 0>(x, w, col, 1, m0, R, k, tid, acc);
    }

    __shared__ float sh[4][RM];
#pragma unroll
    for (int r = 0; r < RM; ++r) {
        float a = acc[0][r];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) a += __shfl_xor(a, off, 32);
        if (lane == 0 && r < R) sh[wave][r] = a;
    }
    __syncthreads();

    if (tid < R) {
        const float sum = (sh[0][tid] + sh[1][tid]) + (sh[2][tid] + sh[3][tid]);
        store(y, y_kind, (long long)(m0 + tid) * n + col, sum);
    }
}

template <int XK>
__device__ __forceinline__ void plain_row_m1_loop(const void* x, const __half* w, int col0, int C, int m0, int k,
                                                  int lane, float (&acc)[2]) {
    for (int i = lane * 8; i < k; i += 32 * 8) {
        u32x4 wv0 = __builtin_nontemporal_load(gl(reinterpret_cast<const u32x4*>(w + (long long)col0 * k + i)));
        u32x4 wv1 =
            (C > 1) ? __builtin_nontemporal_load(gl(reinterpret_cast<const u32x4*>(w + (long long)(col0 + 1) * k + i)))
                    : u32x4{0u, 0u, 0u, 0u};
        float xf[8], wf0[8];
        load_x8_k<XK>(x, (long long)m0 * k + i, xf);
        unpack_f16x8(wv0, wf0);
        float a0 = acc[0];
#pragma unroll
        for (int j = 0; j < 8; ++j) a0 = fmaf(xf[j], wf0[j], a0);
        acc[0] = a0;
        if (C > 1) {
            float wf1[8];
            unpack_f16x8(wv1, wf1);
            float a1 = acc[1];
#pragma unroll
            for (int j = 0; j < 8; ++j) a1 = fmaf(xf[j], wf1[j], a1);
            acc[1] = a1;
        }
    }
}

template <int RM>
__device__ __forceinline__ void plain_row_body(const void* x, int x_kind, const __half* w, void* y, int y_kind,
                                               int rows, int n, int k) {
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int m0 = blockIdx.y * RM;
    if (m0 >= rows) return;
    const int R = min(RM, rows - m0);

    if constexpr (RM == 16) {
        // 16 output columns/WG (2 cols/wave) + cooperative LDS X for K <= 512 (16x less L2 X traffic on hc.up).
        __shared__ __attribute__((aligned(16))) uint32_t sh_x[16][256];
        const bool use_lds = (k <= 512 && x_kind != 0);
        if (use_lds) {
            const int n_vec = k >> 3;
            const int total_v = R * n_vec;
            for (int idx = tid; idx < total_v; idx += 256) {
                const int r = idx / n_vec;
                const int v = idx % n_vec;
                const long long off = (long long)(m0 + r) * k + v * 8;
                const u32x4 xv = *gl(reinterpret_cast<const u32x4*>(static_cast<const uint16_t*>(x) + off));
                *reinterpret_cast<u32x4*>(&sh_x[r][v * 4]) = xv;
            }
            __syncthreads();
        }
        const int col0 = blockIdx.x * 16 + wave * 2;
        const int C = min(2, max(0, n - col0));
        if (C <= 0) return;

        float acc[2][16];
#pragma unroll
        for (int c = 0; c < 2; ++c)
#pragma unroll
            for (int r = 0; r < 16; ++r) acc[c][r] = 0.f;

        for (int i = lane * 8; i < k; i += 32 * 8) {
            float wf[2][8];
#pragma unroll
            for (int c = 0; c < 2; ++c) {
                if (c < C) {
                    const u32x4 wv = __builtin_nontemporal_load(
                        gl(reinterpret_cast<const u32x4*>(w + (long long)(col0 + c) * k + i)));
                    unpack_f16x8(wv, wf[c]);
                }
            }
            const int i_u32 = i >> 1;
#pragma unroll
            for (int r = 0; r < 16; ++r) {
                if (r < R) {
                    float xf[8];
                    if (use_lds) {
                        const u32x4 xv = *reinterpret_cast<const u32x4*>(&sh_x[r][i_u32]);
                        if (x_kind == 2) {
                            unpack_bf16x8(xv, xf);
                        } else {
                            unpack_f16x8(xv, xf);
                        }
                    } else {
                        load_x8(x, x_kind, (long long)(m0 + r) * k + i, xf);
                    }
#pragma unroll
                    for (int c = 0; c < 2; ++c) {
                        if (c < C) {
                            float a = acc[c][r];
#pragma unroll
                            for (int j = 0; j < 8; ++j) a = fmaf(xf[j], wf[c][j], a);
                            acc[c][r] = a;
                        }
                    }
                }
            }
        }
#pragma unroll
        for (int c = 0; c < 2; ++c) {
            if (c < C) {
#pragma unroll
                for (int r = 0; r < 16; ++r) {
                    if (r < R) {
                        float a = acc[c][r];
#pragma unroll
                        for (int off = 16; off > 0; off >>= 1) a += __shfl_xor(a, off, 32);
                        if (lane == 0) store(y, y_kind, (long long)(m0 + r) * n + col0 + c, a);
                    }
                }
            }
        }
        return;
    }

    const int col0 = blockIdx.x * 16 + wave * 2;
    const int C = min(2, max(0, n - col0));
    if (C <= 0) return;
    float acc[2] = {0.f, 0.f};
    if (x_kind == 2) {
        plain_row_m1_loop<2>(x, w, col0, C, m0, k, lane, acc);
    } else if (x_kind == 1) {
        plain_row_m1_loop<1>(x, w, col0, C, m0, k, lane, acc);
    } else {
        plain_row_m1_loop<0>(x, w, col0, C, m0, k, lane, acc);
    }
#pragma unroll
    for (int c = 0; c < 2; ++c) {
        if (c < C) {
            float a = acc[c];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) a += __shfl_xor(a, off, 32);
            if (lane == 0) store(y, y_kind, (long long)m0 * n + col0 + c, a);
        }
    }
}

// Fused hc.up + tf_fn_hc_mix (256T, 8 dims/WG, 1 dim/wave across <=4 streams): bit-exact to plain_row + tf_fn_hc_mix.
template <int RM>
__device__ __forceinline__ void plain_row_hc_mix_body(const void* act, int x_kind, const __half* w,
                                                      const void* x_streams, void* mixed, int y_kind, int rows,
                                                      int streams, int dims, int k) {
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int m0 = blockIdx.y * RM;
    const int d = blockIdx.x * 8 + wave;
    if (m0 >= rows) return;
    const int R = min(RM, rows - m0);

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
            const int i = lane * 8;
            const int i_u32 = lane * 4;
            u32x4 pf_wv = {0u, 0u, 0u, 0u};
            if (i < k && streams > 0) {
                const int s0 = (streams == 4) ? (wave & 3) : 0;
                pf_wv = __builtin_nontemporal_load(
                    gl(reinterpret_cast<const u32x4*>(w + (long long)(s0 * dims + d) * k + i)));
            }
            for (int ss = 0; ss < streams; ++ss) {
                const int s = (streams == 4) ? ((ss + wave) & 3) : ss;
                const u32x4 cur_wv = pf_wv;
                if (i < k && ss + 1 < streams) {
                    const int sn = (streams == 4) ? ((ss + 1 + wave) & 3) : (ss + 1);
                    pf_wv = __builtin_nontemporal_load(
                        gl(reinterpret_cast<const u32x4*>(w + (long long)(sn * dims + d) * k + i)));
                }
                float wf[8];
                if (i < k) unpack_f16x8(cur_wv, wf);
#pragma unroll 1
                for (int r = 0; r < R; ++r) {
                    float a = 0.f;
                    if (i < k) {
                        const u32x4 xv = *reinterpret_cast<const u32x4*>(&sh_x[r][i_u32]);
                        float xf[8];
                        if (x_kind == 2) unpack_bf16x8(xv, xf);
                        else unpack_f16x8(xv, xf);
#pragma unroll
                        for (int j = 0; j < 8; ++j) a = fmaf(xf[j], wf[j], a);
                    }
#pragma unroll
                    for (int off = 16; off > 0; off >>= 1) a += __shfl_xor(a, off, 32);
                    if (lane == r) my_g[s] = a;
                }
            }
        } else {
            for (int ss = 0; ss < streams; ++ss) {
                const int s = (streams == 4) ? ((ss + wave) & 3) : ss;
#pragma unroll 1
                for (int r = 0; r < R; ++r) {
                    float a = 0.f;
                    for (int i = lane * 8; i < k; i += 32 * 8) {
                        const u32x4 wv = __builtin_nontemporal_load(
                            gl(reinterpret_cast<const u32x4*>(w + (long long)(s * dims + d) * k + i)));
                        float wf[8], xf[8];
                        unpack_f16x8(wv, wf);
                        load_x8(act, x_kind, (long long)(m0 + r) * k + i, xf);
#pragma unroll
                        for (int j = 0; j < 8; ++j) a = fmaf(xf[j], wf[j], a);
                    }
#pragma unroll
                    for (int off = 16; off > 0; off >>= 1) a += __shfl_xor(a, off, 32);
                    if (lane == r) my_g[s] = a;
                }
            }
        }
        if (lane < R) {
            float total = 0.f;
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                if (s < streams) {
                    const long long at = ((long long)(m0 + lane) * streams + s) * dims + d;
                    const float gate = rounded(sigmoid(rounded(my_g[s], y_kind)), y_kind);
                    total += rounded(gate * load(x_streams, y_kind, at), y_kind);
                }
            }
            store(mixed, y_kind, (long long)(m0 + lane) * dims + d, total / static_cast<float>(streams));
        }
        return;
    }

    if (d >= dims) return;
    float g[4] = {0.f, 0.f, 0.f, 0.f};
    if (k <= 256) {
        const int i = lane * 8;
        u32x4 wv[4];
        if (i < k) {
#pragma unroll
            for (int ss = 0; ss < 4; ++ss) {
                if (ss < streams) {
                    const int s = (streams == 4) ? ((ss + wave) & 3) : ss;
                    wv[ss] = __builtin_nontemporal_load(
                        gl(reinterpret_cast<const u32x4*>(w + (long long)(s * dims + d) * k + i)));
                }
            }
        }
        float xf[8];
        if (i < k) load_x8(act, x_kind, (long long)m0 * k + i, xf);
#pragma unroll
        for (int ss = 0; ss < 4; ++ss) {
            if (ss < streams) {
                const int s = (streams == 4) ? ((ss + wave) & 3) : ss;
                float a = 0.f;
                if (i < k) {
                    float wf[8];
                    unpack_f16x8(wv[ss], wf);
#pragma unroll
                    for (int j = 0; j < 8; ++j) a = fmaf(xf[j], wf[j], a);
                }
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) a += __shfl_xor(a, off, 32);
                if (lane == 0) g[s] = a;
            }
        }
    } else {
        for (int ss = 0; ss < streams; ++ss) {
            const int s = (streams == 4) ? ((ss + wave) & 3) : ss;
            float a = 0.f;
            for (int i = lane * 8; i < k; i += 32 * 8) {
                const u32x4 wv = __builtin_nontemporal_load(
                    gl(reinterpret_cast<const u32x4*>(w + (long long)(s * dims + d) * k + i)));
                float xf[8], wf[8];
                load_x8(act, x_kind, (long long)m0 * k + i, xf);
                unpack_f16x8(wv, wf);
#pragma unroll
                for (int j = 0; j < 8; ++j) a = fmaf(xf[j], wf[j], a);
            }
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) a += __shfl_xor(a, off, 32);
            if (lane == 0) g[s] = a;
        }
    }
    if (lane == 0) {
        float total = 0.f;
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            if (s < streams) {
                const long long at = ((long long)m0 * streams + s) * dims + d;
                const float gate = rounded(sigmoid(rounded(g[s], y_kind)), y_kind);
                total += rounded(gate * load(x_streams, y_kind, at), y_kind);
            }
        }
        store(mixed, y_kind, (long long)m0 * dims + d, total / static_cast<float>(streams));
    }
}

}  // namespace tf_exl3
