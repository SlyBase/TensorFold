#pragma once

// Vectorized 128-bit INT8 HC decode kernels (per-128-block symmetric int8 weights + fp32 scales):
//   - hc_gates_i8_m1 / hc_gates_i8_m16 (128T): K >= 1024, K % 128 == 0; fused hc.down + silu/2*sigmoid.
//   - hc_mix_i8_m1 / hc_mix_i8_m16 (256T): K % 128 == 0; 16 dims/WG (16 lanes/dim), fused hc.up + mix.
// M = 1 and M = 2..16 execute identical per-element FP32 FMA and reduction order so x1 == x16 is bit-exact.

#include "plain.hpp"

namespace tf_exl3 {

__device__ __forceinline__ float dot_i8x8(uint32_t w0, uint32_t w1, const float (&x8)[8], float d) {
    d = fmaf(x8[0], static_cast<float>(static_cast<int8_t>(w0 & 0xffu)), d);
    d = fmaf(x8[1], static_cast<float>(static_cast<int8_t>((w0 >> 8) & 0xffu)), d);
    d = fmaf(x8[2], static_cast<float>(static_cast<int8_t>((w0 >> 16) & 0xffu)), d);
    d = fmaf(x8[3], static_cast<float>(static_cast<int8_t>(w0 >> 24)), d);
    d = fmaf(x8[4], static_cast<float>(static_cast<int8_t>(w1 & 0xffu)), d);
    d = fmaf(x8[5], static_cast<float>(static_cast<int8_t>((w1 >> 8) & 0xffu)), d);
    d = fmaf(x8[6], static_cast<float>(static_cast<int8_t>((w1 >> 16) & 0xffu)), d);
    d = fmaf(x8[7], static_cast<float>(static_cast<int8_t>(w1 >> 24)), d);
    return d;
}

__device__ __forceinline__ float dot_i8x16(u32x4 wv, const float (&xf)[16]) {
    float d = 0.f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint32_t u = wv[j];
        d = fmaf(xf[4 * j + 0], static_cast<float>(static_cast<int8_t>(u & 0xffu)), d);
        d = fmaf(xf[4 * j + 1], static_cast<float>(static_cast<int8_t>((u >> 8) & 0xffu)), d);
        d = fmaf(xf[4 * j + 2], static_cast<float>(static_cast<int8_t>((u >> 16) & 0xffu)), d);
        d = fmaf(xf[4 * j + 3], static_cast<float>(static_cast<int8_t>(u >> 24)), d);
    }
    return d;
}

__device__ __forceinline__ void set4(float (&g)[4], int s, float v) {
    if (s == 0) {
        g[0] = v;
    } else if (s == 1) {
        g[1] = v;
    } else if (s == 2) {
        g[2] = v;
    } else {
        g[3] = v;
    }
}

template <int XK>
__device__ __forceinline__ float dot_i8x16_x(u32x4 wv, const void* x, long long off) {
    float x8[8];
    load_x8_k<XK>(x, off, x8);
    float d = dot_i8x8(wv[0], wv[1], x8, 0.f);
    load_x8_k<XK>(x, off + 8, x8);
    return dot_i8x8(wv[2], wv[3], x8, d);
}

__device__ __forceinline__ float dot_i8x16_lds(u32x4 wv, const uint32_t* p, int x_kind) {
    const u32x4 v0 = *reinterpret_cast<const u32x4*>(p);
    const u32x4 v1 = *reinterpret_cast<const u32x4*>(p + 4);
    float x8[8];
    if (x_kind == 2) {
        unpack_bf16x8(v0, x8);
    } else {
        unpack_f16x8(v0, x8);
    }
    float d = dot_i8x8(wv[0], wv[1], x8, 0.f);
    if (x_kind == 2) {
        unpack_bf16x8(v1, x8);
    } else {
        unpack_f16x8(v1, x8);
    }
    return dot_i8x8(wv[2], wv[3], x8, d);
}

__device__ __forceinline__ void load_x16(const void* x, int x_kind, long long off, float (&out)[16]) {
    float lo[8], hi[8];
    if (x_kind == 2) {
        load_x8_k<2>(x, off, lo);
        load_x8_k<2>(x, off + 8, hi);
    } else if (x_kind == 1) {
        load_x8_k<1>(x, off, lo);
        load_x8_k<1>(x, off + 8, hi);
    } else {
        load_x8_k<0>(x, off, lo);
        load_x8_k<0>(x, off + 8, hi);
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        out[j] = lo[j];
        out[8 + j] = hi[j];
    }
}

template <int RM, int NC, int XK>
__device__ __forceinline__ void hc_gates_i8_loop(const void* x, const int8_t* w_q, const float* w_sc, int col0, int C,
                                                 int m0, int R, int k, int tid, float (&acc)[NC][RM]) {
    constexpr int kStep = 128 * 16;
    const int n_kb = k >> 7;
    const int i0 = tid * 16;
    if (i0 >= k) return;
    if constexpr (RM == 1 && NC == 1) {
        const int8_t* wr = w_q + (long long)col0 * k;
        const float* sr = w_sc + (long long)col0 * n_kb;
        u32x4 pf0 = __builtin_nontemporal_load(gl(reinterpret_cast<const u32x4*>(wr + i0)));
        float spf0 = sr[i0 >> 7];
        u32x4 pf1 = (i0 + kStep < k) ? __builtin_nontemporal_load(gl(reinterpret_cast<const u32x4*>(wr + i0 + kStep)))
                                     : u32x4{0u, 0u, 0u, 0u};
        float spf1 = (i0 + kStep < k) ? sr[(i0 + kStep) >> 7] : 0.f;
        float a = acc[0][0];
        for (int i = i0; i < k; i += kStep) {
            const u32x4 cur = pf0;
            const float sc = spf0;
            pf0 = pf1;
            spf0 = spf1;
            const int nxt2 = i + 2 * kStep;
            if (nxt2 < k) {
                pf1 = __builtin_nontemporal_load(gl(reinterpret_cast<const u32x4*>(wr + nxt2)));
                spf1 = sr[nxt2 >> 7];
            }
            const float d = dot_i8x16_x<XK>(cur, x, (long long)m0 * k + i);
            a = fmaf(d, sc, a);
        }
        acc[0][0] = a;
        return;
    }
    if constexpr (NC == 1) {
        const int8_t* wr = w_q + (long long)col0 * k;
        const float* sr = w_sc + (long long)col0 * n_kb;
        u32x4 pf0 = __builtin_nontemporal_load(gl(reinterpret_cast<const u32x4*>(wr + i0)));
        float spf0 = sr[i0 >> 7];
        u32x4 pf1 = (i0 + kStep < k) ? __builtin_nontemporal_load(gl(reinterpret_cast<const u32x4*>(wr + i0 + kStep)))
                                     : u32x4{0u, 0u, 0u, 0u};
        float spf1 = (i0 + kStep < k) ? sr[(i0 + kStep) >> 7] : 0.f;
        for (int i = i0; i < k; i += kStep) {
            const u32x4 cur = pf0;
            const float s = spf0;
            pf0 = pf1;
            spf0 = spf1;
            const int nxt2 = i + 2 * kStep;
            if (nxt2 < k) {
                pf1 = __builtin_nontemporal_load(gl(reinterpret_cast<const u32x4*>(wr + nxt2)));
                spf1 = sr[nxt2 >> 7];
            }
            float wf[16];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t u = cur[j];
                wf[4 * j + 0] = static_cast<float>(static_cast<int8_t>(u & 0xffu));
                wf[4 * j + 1] = static_cast<float>(static_cast<int8_t>((u >> 8) & 0xffu));
                wf[4 * j + 2] = static_cast<float>(static_cast<int8_t>((u >> 16) & 0xffu));
                wf[4 * j + 3] = static_cast<float>(static_cast<int8_t>(u >> 24));
            }
#pragma unroll
            for (int r = 0; r < RM; ++r) {
                if (r < R) {
                    const long long off = (long long)(m0 + r) * k + i;
                    float dp = 0.f;
                    if constexpr (XK == 2 || XK == 1) {
                        const uint16_t* px = static_cast<const uint16_t*>(x) + off;
                        const u32x4 v0 = *gl(reinterpret_cast<const u32x4*>(px));
                        const u32x4 v1 = *gl(reinterpret_cast<const u32x4*>(px + 8));
                        float x8[8];
                        if constexpr (XK == 2) unpack_bf16x8(v0, x8);
                        else unpack_f16x8(v0, x8);
#pragma unroll
                        for (int j = 0; j < 8; ++j) dp = fmaf(x8[j], wf[j], dp);
                        if constexpr (XK == 2) unpack_bf16x8(v1, x8);
                        else unpack_f16x8(v1, x8);
#pragma unroll
                        for (int j = 0; j < 8; ++j) dp = fmaf(x8[j], wf[8 + j], dp);
                    } else {
                        float x8[8];
                        load_x8_k<0>(x, off, x8);
#pragma unroll
                        for (int j = 0; j < 8; ++j) dp = fmaf(x8[j], wf[j], dp);
                        load_x8_k<0>(x, off + 8, x8);
#pragma unroll
                        for (int j = 0; j < 8; ++j) dp = fmaf(x8[j], wf[8 + j], dp);
                    }
                    acc[0][r] = fmaf(dp, s, acc[0][r]);
                }
            }
        }
        return;
    }
    u32x4 pf[NC];
    float spf[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        if (c < C) {
            pf[c] = __builtin_nontemporal_load(gl(reinterpret_cast<const u32x4*>(w_q + (long long)(col0 + c) * k + i0)));
            spf[c] = w_sc[(long long)(col0 + c) * n_kb + (i0 >> 7)];
        }
    }
    for (int i = i0; i < k; i += kStep) {
        const int nxt = i + kStep;
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            if (c < C) {
                const u32x4 cur = pf[c];
                const float s = spf[c];
                if (nxt < k) {
                    pf[c] = __builtin_nontemporal_load(
                        gl(reinterpret_cast<const u32x4*>(w_q + (long long)(col0 + c) * k + nxt)));
                    spf[c] = w_sc[(long long)(col0 + c) * n_kb + (nxt >> 7)];
                }
#pragma unroll
                for (int r = 0; r < RM; ++r) {
                    if (r < R) {
                        const float d = dot_i8x16_x<XK>(cur, x, (long long)(m0 + r) * k + i);
                        acc[c][r] = fmaf(d, s, acc[c][r]);
                    }
                }
            }
        }
    }
}

template <int RM, int NC>
__device__ __forceinline__ void hc_gates_i8_body(const void* x, int x_kind, const int8_t* w_q, const float* w_sc,
                                                 void* act, void* inject, int y_kind, int rows, int n, int k, int low,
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
        hc_gates_i8_loop<RM, NC, 2>(x, w_q, w_sc, col0, C, m0, R, k, tid, acc);
    } else if (x_kind == 1) {
        hc_gates_i8_loop<RM, NC, 1>(x, w_q, w_sc, col0, C, m0, R, k, tid, acc);
    } else {
        hc_gates_i8_loop<RM, NC, 0>(x, w_q, w_sc, col0, C, m0, R, k, tid, acc);
    }

    __shared__ float sh[4][NC][RM];
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        if (c < C) {
#pragma unroll
            for (int r = 0; r < RM; ++r) {
                if (r < R) {
                    float a = acc[c][r];
#pragma unroll
                    for (int off = 16; off > 0; off >>= 1) a += __shfl_xor(a, off, 32);
                    if (lane == 0) sh[wave][c][r] = a;
                }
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

// Per-128 sym INT8 plain linear (128T, K >= 1024, K % 128 == 0): bit-exact across M=1 and M>1 (e.g. ple.kv).
template <int RM, int NC>
__device__ __forceinline__ void plain_col_i8_body(const void* x, int x_kind, const int8_t* w_q, const float* w_sc,
                                                  void* y, int y_kind, int rows, int n, int k) {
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
        hc_gates_i8_loop<RM, NC, 2>(x, w_q, w_sc, col0, C, m0, R, k, tid, acc);
    } else if (x_kind == 1) {
        hc_gates_i8_loop<RM, NC, 1>(x, w_q, w_sc, col0, C, m0, R, k, tid, acc);
    } else {
        hc_gates_i8_loop<RM, NC, 0>(x, w_q, w_sc, col0, C, m0, R, k, tid, acc);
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

// Fused INT8 hc.up + tf_fn_hc_mix (256T, 16 dims/WG, 16 lanes/dim across <=4 streams): bit-exact between M=1 and M=16.
template <int RM>
__device__ __forceinline__ void hc_mix_i8_body(const void* act, int x_kind, const int8_t* w_q, const float* w_sc,
                                               const void* x_streams, void* mixed, int y_kind, int rows, int streams,
                                               int dims, int k) {
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int hlane = tid & 15;
    const int m0 = blockIdx.y * RM;
    const int d = blockIdx.x * 16 + (tid >> 4);
    if (m0 >= rows) return;
    const int R = min(RM, rows - m0);
    const int n_kb = k >> 7;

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
            const int kb = i >> 7;
            const int i_u32 = hlane * 8;
            u32x4 pf_wv = {0u, 0u, 0u, 0u};
            float pf_sc = 0.f;
            if (i < k && streams > 0) {
                const int s0 = (streams == 4) ? (wave & 3) : 0;
                const long long row = (long long)(s0 * dims + d);
                pf_wv = __builtin_nontemporal_load(gl(reinterpret_cast<const u32x4*>(w_q + row * k + i)));
                pf_sc = w_sc[row * n_kb + kb];
            }
            for (int ss = 0; ss < streams; ++ss) {
                const int s = (streams == 4) ? ((ss + wave) & 3) : ss;
                const u32x4 cur_wv = pf_wv;
                const float cur_sc = pf_sc;
                if (i < k && ss + 1 < streams) {
                    const int sn = (streams == 4) ? ((ss + 1 + wave) & 3) : (ss + 1);
                    const long long nrow = (long long)(sn * dims + d);
                    pf_wv = __builtin_nontemporal_load(gl(reinterpret_cast<const u32x4*>(w_q + nrow * k + i)));
                    pf_sc = w_sc[nrow * n_kb + kb];
                }
                float wf[16];
                if (i < k) {
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const uint32_t u = cur_wv[j];
                        wf[4 * j + 0] = static_cast<float>(static_cast<int8_t>(u & 0xffu));
                        wf[4 * j + 1] = static_cast<float>(static_cast<int8_t>((u >> 8) & 0xffu));
                        wf[4 * j + 2] = static_cast<float>(static_cast<int8_t>((u >> 16) & 0xffu));
                        wf[4 * j + 3] = static_cast<float>(static_cast<int8_t>(u >> 24));
                    }
                }
#pragma unroll 1
                for (int r = 0; r < R; ++r) {
                    float a = 0.f;
                    if (i < k) {
                        const u32x4 xv0 = *reinterpret_cast<const u32x4*>(&sh_x[r][i_u32]);
                        const u32x4 xv1 = *reinterpret_cast<const u32x4*>(&sh_x[r][i_u32 + 4]);
                        float x8[8];
                        if (x_kind == 2) unpack_bf16x8(xv0, x8);
                        else unpack_f16x8(xv0, x8);
                        float dp = 0.f;
#pragma unroll
                        for (int j = 0; j < 8; ++j) dp = fmaf(x8[j], wf[j], dp);
                        if (x_kind == 2) unpack_bf16x8(xv1, x8);
                        else unpack_f16x8(xv1, x8);
#pragma unroll
                        for (int j = 0; j < 8; ++j) dp = fmaf(x8[j], wf[8 + j], dp);
                        a = fmaf(dp, cur_sc, a);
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
                    for (int i = hlane * 16; i < k; i += 16 * 16) {
                        const u32x4 wv = __builtin_nontemporal_load(gl(reinterpret_cast<const u32x4*>(w_q + row * k + i)));
                        const float sc = w_sc[row * n_kb + (i >> 7)];
                        float xf[16];
                        load_x16(act, x_kind, (long long)(m0 + r) * k + i, xf);
                        a = fmaf(dot_i8x16(wv, xf), sc, a);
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
    // Branch-free BF16 fast path for M=1, K=256, streams=4: single 4x NT burst + minimal instruction count.
    if (x_kind == 2 && y_kind == 2 && k == 256 && streams == 4) {
        const int i = hlane * 16;
        const int kb = i >> 7;
        const int s0 = wave & 3;
        const int s1 = (wave + 1) & 3;
        const int s2 = (wave + 2) & 3;
        const int s3 = (wave + 3) & 3;
        const long long r0 = (long long)(s0 * dims + d);
        const long long r1 = (long long)(s1 * dims + d);
        const long long r2 = (long long)(s2 * dims + d);
        const long long r3 = (long long)(s3 * dims + d);
        // Issue L2-hot act FIRST so unpack_bf16x8 runs without stalling behind HBM NT w_q loads in AMD VMEM FIFO.
        const uint16_t* act16 = static_cast<const uint16_t*>(act) + (long long)m0 * 256 + i;
        const u32x4 xv0 = *gl(reinterpret_cast<const u32x4*>(act16));
        const u32x4 xv1 = *gl(reinterpret_cast<const u32x4*>(act16 + 8));
        const u32x4 wv0 = __builtin_nontemporal_load(gl(reinterpret_cast<const u32x4*>(w_q + r0 * 256 + i)));
        const u32x4 wv1 = __builtin_nontemporal_load(gl(reinterpret_cast<const u32x4*>(w_q + r1 * 256 + i)));
        const u32x4 wv2 = __builtin_nontemporal_load(gl(reinterpret_cast<const u32x4*>(w_q + r2 * 256 + i)));
        const u32x4 wv3 = __builtin_nontemporal_load(gl(reinterpret_cast<const u32x4*>(w_q + r3 * 256 + i)));
        const float sc0 = w_sc[r0 * 2 + kb];
        const float sc1 = w_sc[r1 * 2 + kb];
        const float sc2 = w_sc[r2 * 2 + kb];
        const float sc3 = w_sc[r3 * 2 + kb];
        uint16_t xb0 = 0, xb1 = 0, xb2 = 0, xb3 = 0;
        if (hlane == 0) {
            const uint16_t* xs = static_cast<const uint16_t*>(x_streams) + (long long)m0 * 4 * dims + d;
            xb0 = xs[0 * dims];
            xb1 = xs[1 * dims];
            xb2 = xs[2 * dims];
            xb3 = xs[3 * dims];
        }
        float xf[16];
        float lo[8], hi[8];
        unpack_bf16x8(xv0, lo);
        unpack_bf16x8(xv1, hi);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            xf[j] = lo[j];
            xf[8 + j] = hi[j];
        }
        float g[4] = {0.f, 0.f, 0.f, 0.f};
        auto red = [&](u32x4 wv, float sc, int s) {
            float a = fmaf(dot_i8x16(wv, xf), sc, 0.f);
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) a += __shfl_xor(a, off, 32);
            if (hlane == 0) set4(g, s, a);
        };
        red(wv0, sc0, s0);
        red(wv1, sc1, s1);
        red(wv2, sc2, s2);
        red(wv3, sc3, s3);
        if (hlane == 0) {
            auto term = [](float gv, uint16_t xb) -> float {
                const float g_r = bf16_to_float(float_to_bf16(gv));
                const float gate = bf16_to_float(float_to_bf16(sigmoid(g_r)));
                return bf16_to_float(float_to_bf16(gate * bf16_to_float(xb)));
            };
            float total = 0.f;
            total += term(g[0], xb0);
            total += term(g[1], xb1);
            total += term(g[2], xb2);
            total += term(g[3], xb3);
            static_cast<uint16_t*>(mixed)[(long long)m0 * dims + d] = float_to_bf16(total * 0.25f);
        }
        return;
    }
    float g[4] = {0.f, 0.f, 0.f, 0.f};
    if (k <= 256) {
        const int i = hlane * 16;
        const int kb = i >> 7;
        u32x4 pf_wv = {0u, 0u, 0u, 0u};
        float pf_sc = 0.f;
        if (i < k && streams > 0) {
            const int s0 = (streams == 4) ? (wave & 3) : 0;
            const long long row = (long long)(s0 * dims + d);
            pf_wv = __builtin_nontemporal_load(gl(reinterpret_cast<const u32x4*>(w_q + row * k + i)));
            pf_sc = w_sc[row * n_kb + kb];
        }
        float xf[16];
        if (i < k) load_x16(act, x_kind, (long long)m0 * k + i, xf);
#pragma unroll 1
        for (int ss = 0; ss < streams; ++ss) {
            const int s = (streams == 4) ? ((ss + wave) & 3) : ss;
            const u32x4 cur_wv = pf_wv;
            const float cur_sc = pf_sc;
            if (i < k && ss + 1 < streams) {
                const int sn = (streams == 4) ? ((ss + 1 + wave) & 3) : (ss + 1);
                const long long nrow = (long long)(sn * dims + d);
                pf_wv = __builtin_nontemporal_load(gl(reinterpret_cast<const u32x4*>(w_q + nrow * k + i)));
                pf_sc = w_sc[nrow * n_kb + kb];
            }
            float a = (i < k) ? fmaf(dot_i8x16(cur_wv, xf), cur_sc, 0.f) : 0.f;
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) a += __shfl_xor(a, off, 32);
            if (hlane == 0) set4(g, s, a);
        }
    } else {
        for (int ss = 0; ss < streams; ++ss) {
            const int s = (streams == 4) ? ((ss + wave) & 3) : ss;
            const long long row = (long long)(s * dims + d);
            float a = 0.f;
            for (int i = hlane * 16; i < k; i += 16 * 16) {
                const u32x4 wv = __builtin_nontemporal_load(gl(reinterpret_cast<const u32x4*>(w_q + row * k + i)));
                const float sc = w_sc[row * n_kb + (i >> 7)];
                float xf[16];
                load_x16(act, x_kind, (long long)m0 * k + i, xf);
                a = fmaf(dot_i8x16(wv, xf), sc, a);
            }
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) a += __shfl_xor(a, off, 32);
            if (hlane == 0) set4(g, s, a);
        }
    }
    if (hlane == 0) {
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

extern "C" __global__ void __launch_bounds__(128)
tf_exl3_plain_col_i8_m8(const void* __restrict__ x, int x_kind, const int8_t* __restrict__ w_q,
                        const float* __restrict__ w_sc, void* __restrict__ y, int y_kind, int rows, int n, int k) {
    tf_exl3::plain_col_i8_body<8, 2>(x, x_kind, w_q, w_sc, y, y_kind, rows, n, k);
}
