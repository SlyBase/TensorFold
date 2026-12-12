// Copyright (c) 2026 TensorFold
// GFX12 BF16 WMMA decode/verify HC glue kernels (dims=2048, streams=4, low=256, n_down=256|260):
//   - tf_exl3_hc_gates_i8_wmma_b: packed W_down + gates for M=1..112 (tiled by 16 rows in blockIdx.z)
//   - tf_exl3_hc_norm_gates_i8_wmma_b: the same with tf_fn_hc_norm_bf16 fused in front for M=1..4
//   - tf_exl3_hc_mix_i8_wmma_b: packed W_up + sigmoid mix for any M (Grid (64, cdiv(rows,16), 1), 32 dims/WG)
//   - tf_exl3_hc_gates_mix_i8_wmma_b / tf_exl3_hc_norm_gates_mix_i8_wmma_b: gates (with or without the norm) then
//     mix in one launch for M=1..16 (Grid (4*cdiv(n_down,16) + 64, 1, 1)): the same bodies, so the same bytes.
// Packed layouts (0 extra VRAM, 100% 512B coalesced wave bursts, zero LDS weight staging):
//   - W_down rows 0..255: [p=0..15][k32=0..255][lane=0..31] x 16B (v[0..1]=k0..15, v[2..3]=k16..31);
//     rows 256..259 (if n_down==260): contiguous row-major tail at offset 256*8192.
//   - W_up: [q=0..1][p=0..15][s=0..3][d_pair=0..31][lane=0..31] x 16B (v[0..1]=dims 0..15, v[2..3]=dims 16..31).
// Zero spin-waits: cross-WG stream reductions use non-blocking self-clearing atomic counters. The one exception is
// the gates+mix launch: its mix WGs (the highest block indices) wait for the gates WGs' act, and blocks dispatch in
// index order, so every WG a mix WG waits on is already resident.

#pragma once

#include <cstdint>

namespace tf_exl3 {

struct HcGatesWmmaArgs {
    const void* x;
    const int8_t* dn_q;
    const float* dn_sc;
    void* act;
    void* inj_out;
    void* work;
    int rows;
    int n_down;
};

// HcGatesWmmaArgs whose x is normed in the kernel from the streams h_in (+ branch * inj_in), as tf_fn_hc_norm_bf16.
struct HcNormGatesWmmaArgs {
    const void* x;  // unused: x is the norm of h_in
    const int8_t* dn_q;
    const float* dn_sc;
    void* act;
    void* inj_out;
    void* work;
    int rows;
    int n_down;
    const void* h_in;
    const void* branch;  // null: no branch
    const void* inj_in;
    void* h_out;  // written (when branch is set) by the nt == 0 WGs
    void* x_out;  // written by the nt == 0 WGs
    const float* scale;
    float eps;
};

// Gates (`G`: HcGatesWmmaArgs or HcNormGatesWmmaArgs) then mix of their act with packed W_up, in one launch.
template <typename G>
struct HcGatesMixWmmaArgs {
    G gates;
    const int8_t* up_q;
    const float* up_sc;
    void* mixed;
};

// Work words past the gates' slot flags (7 row tiles x 17 slots): the act tiles done, and the mix WGs past their wait.
constexpr int HC_GM_DONE = 120;
constexpr int HC_GM_PAST = 121;

#if TF_DEVICE_WMMA_GFX12

union HcGatesWmmaSm {
    struct {
        __attribute__((aligned(16))) uint16_t xs[8][16 * 64];
        __attribute__((aligned(16))) int8_t inj[8][256];
    } t;
    __attribute__((aligned(16))) float red[8][16][16];
};

template <int STREAMS, int LOW>
union HcMixWmmaSm {
    __attribute__((aligned(16))) uint16_t act_s[16][LOW];
    __attribute__((aligned(16))) float g[STREAMS][2][16][32];
};

using hc_bf16x8 = __bf16 __attribute__((ext_vector_type(8)));
using hc_f32x8 = float __attribute__((ext_vector_type(8)));

__device__ __forceinline__ hc_bf16x8 hc_i8x8_to_bf16x8(uint2 w) {
    uint32_t out[4];
    const uint32_t words[2] = {w.x ^ 0x80808080u, w.y ^ 0x80808080u};
    constexpr uint32_t BIAS_HI = 0x00004b00u;
    constexpr float SUB = -8388736.0f;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const uint32_t u = words[j];
        const float f0 = __uint_as_float(__builtin_amdgcn_perm(BIAS_HI, u, 0x05040600u)) + SUB;
        const float f1 = __uint_as_float(__builtin_amdgcn_perm(BIAS_HI, u, 0x05040601u)) + SUB;
        const float f2 = __uint_as_float(__builtin_amdgcn_perm(BIAS_HI, u, 0x05040602u)) + SUB;
        const float f3 = __uint_as_float(__builtin_amdgcn_perm(BIAS_HI, u, 0x05040603u)) + SUB;
        out[2 * j + 0] = __builtin_amdgcn_perm(__float_as_uint(f1), __float_as_uint(f0), 0x07060302u);
        out[2 * j + 1] = __builtin_amdgcn_perm(__float_as_uint(f3), __float_as_uint(f2), 0x07060302u);
    }
    return *reinterpret_cast<const hc_bf16x8*>(out);
}

__device__ __forceinline__ int hc_swiz64(int r, int u8) { return r * 64 + ((u8 ^ (r & 7)) << 3); }

// Packed W_down + gates WMMA tiled by 16 rows in blockIdx.z (Grid (cdiv(n_down,16), 4, cdiv(rows,16)) x 256T).
// NORM (rows <= HC_NORM_ROWS): thread t of stream s's WG holds elements 8t..8t+7 of each row exactly as
// tf_fn_hc_norm_bf16's thread t does,
// so wave w holds its own K slice [256w, 256w + 256) and stages chunk c64 from lanes 8c64..8c64+7: bit-equal to
// tf_fn_hc_norm_bf16 followed by the un-normed kernel.
constexpr int HC_NORM_ROWS = 4;

// `done` (when set) counts the act tiles written, for the mix WGs of the same launch.
template <int DIMS, int STREAMS, int LOW, bool NORM = false, typename Args = HcGatesWmmaArgs>
__device__ __forceinline__ void hc_gates_i8_wmma_body(const Args& a, HcGatesWmmaSm& sm, int nt, int s, int m_tile,
                                                      unsigned int* done = nullptr) {
    constexpr int K = DIMS * STREAMS;
    constexpr int N_KB = K >> 7;
    const int tid = threadIdx.x;
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int lane = tid & 31;
    const int m0 = m_tile * 16;
    const int col0 = nt * 16;
    const int C = min(16, a.n_down - col0);
    const int R = min(16, a.rows - m0);
    if (C <= 0 || R <= 0) return;
    const int k_wave = s * DIMS + wave * 256;
    const int kb_global0 = k_wave >> 7;

    uint32_t xw[HC_NORM_ROWS][4];
    if constexpr (NORM) {
        __shared__ float sq_sh[HC_NORM_ROWS][8];
        __shared__ float rinv_sh[HC_NORM_ROWS];
        const int d0 = tid * 8;
#pragma unroll
        for (int r = 0; r < HC_NORM_ROWS; ++r) {
            if (r >= R) continue;
            const long long row = m0 + r;
            const u32x4 hu =
                *gl(reinterpret_cast<const u32x4*>(static_cast<const uint16_t*>(a.h_in) + row * K + s * DIMS + d0));
            float sum = 0.f;
            if (a.branch != nullptr) {
                const u32x4 bu =
                    *gl(reinterpret_cast<const u32x4*>(static_cast<const uint16_t*>(a.branch) + row * DIMS + d0));
                const float inj = bf16_to_float(static_cast<const uint16_t*>(a.inj_in)[row * STREAMS + s]);
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const float hx0 = bf16_to_float(static_cast<uint16_t>(hu[k] & 0xffffu));
                    const float hx1 = bf16_to_float(static_cast<uint16_t>(hu[k] >> 16));
                    const float bx0 = bf16_to_float(static_cast<uint16_t>(bu[k] & 0xffffu));
                    const float bx1 = bf16_to_float(static_cast<uint16_t>(bu[k] >> 16));
                    const uint16_t y0 = float_to_bf16(hx0 + bf16_to_float(float_to_bf16(bx0 * inj)));
                    const uint16_t y1 = float_to_bf16(hx1 + bf16_to_float(float_to_bf16(bx1 * inj)));
                    xw[r][k] = static_cast<uint32_t>(y0) | (static_cast<uint32_t>(y1) << 16);
                    const float f0 = bf16_to_float(y0);
                    const float f1 = bf16_to_float(y1);
                    sum += f0 * f0 + f1 * f1;
                }
            } else {
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    xw[r][k] = hu[k];
                    const float f0 = bf16_to_float(static_cast<uint16_t>(hu[k] & 0xffffu));
                    const float f1 = bf16_to_float(static_cast<uint16_t>(hu[k] >> 16));
                    sum += f0 * f0 + f1 * f1;
                }
            }
#pragma unroll
            for (int mask = 16; mask > 0; mask >>= 1) sum += __shfl_xor(sum, mask, 32);
            if (lane == 0) sq_sh[r][wave] = sum;
        }
        __syncthreads();
        if (tid < R) {
            float total = 0.f;
            for (int w = 0; w < 8; ++w) total += sq_sh[tid][w];
            rinv_sh[tid] = rsqrtf(total / static_cast<float>(DIMS) + a.eps);
        }
        __syncthreads();
        const float4 sc0 = *gl(reinterpret_cast<const float4*>(a.scale + s * DIMS + d0));
        const float4 sc1 = *gl(reinterpret_cast<const float4*>(a.scale + s * DIMS + d0 + 4));
        const float sc[8] = {sc0.x, sc0.y, sc0.z, sc0.w, sc1.x, sc1.y, sc1.z, sc1.w};
#pragma unroll
        for (int r = 0; r < HC_NORM_ROWS; ++r) {
            if (r >= R) continue;
            const long long at = (m0 + r) * K + s * DIMS + d0;
            if (nt == 0 && a.branch != nullptr && a.h_out != nullptr) {
                *reinterpret_cast<u32x4*>(static_cast<uint16_t*>(a.h_out) + at) =
                    u32x4{xw[r][0], xw[r][1], xw[r][2], xw[r][3]};
            }
            const float rinv = rinv_sh[r];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float v0 = bf16_to_float(static_cast<uint16_t>(xw[r][k] & 0xffffu));
                const float v1 = bf16_to_float(static_cast<uint16_t>(xw[r][k] >> 16));
                const uint16_t x0 = float_to_bf16((v0 * rinv) * sc[2 * k]);
                const uint16_t x1 = float_to_bf16((v1 * rinv) * sc[2 * k + 1]);
                xw[r][k] = static_cast<uint32_t>(x0) | (static_cast<uint32_t>(x1) << 16);
            }
            if (nt == 0) {
                *reinterpret_cast<u32x4*>(static_cast<uint16_t*>(a.x_out) + at) =
                    u32x4{xw[r][0], xw[r][1], xw[r][2], xw[r][3]};
            }
        }
    }

    __shared__ int sh_last;

    const int x_r0 = lane >> 3;
    const int x_u = lane & 7;
    const int wm_m = lane & 15;
    const int wm_mr = (wm_m < R) ? wm_m : 0;
    const int wm_c = lane & 15;
    const int wm_h = lane >> 4;
    const bool is_inj_tile = (nt >= 16);

    const float wsc0 = (wm_c < C) ? a.dn_sc[(long long)(col0 + wm_c) * N_KB + kb_global0] : 0.f;
    const float wsc1 = (wm_c < C) ? a.dn_sc[(long long)(col0 + wm_c) * N_KB + kb_global0 + 1] : 0.f;
    const u32x4* dn_wave = reinterpret_cast<const u32x4*>(
        a.dn_q + ((long long)nt * K * 16) + (long long)(s * 8 + wave) * 4096);

    u32x4 pw0 = is_inj_tile ? u32x4{0u, 0u, 0u, 0u} : __builtin_nontemporal_load(gl(dn_wave + 0 * 32 + lane));
    u32x4 pw1 = is_inj_tile ? u32x4{0u, 0u, 0u, 0u} : __builtin_nontemporal_load(gl(dn_wave + 1 * 32 + lane));

    hc_f32x8 acc = hc_f32x8{};
#pragma clang loop unroll(disable)
    for (int kb = 0; kb < 2; ++kb) {
        hc_f32x8 d_blk = hc_f32x8{};
#pragma clang loop unroll(disable)
        for (int hh = 0; hh < 2; ++hh) {
            const int c64 = kb * 2 + hh;
            const int koff = k_wave + c64 * 64;
            if constexpr (NORM) {
                if ((lane >> 3) == c64) {
#pragma unroll
                    for (int r = 0; r < HC_NORM_ROWS; ++r) {
                        if (r >= R) continue;
                        *reinterpret_cast<u32x4*>(&sm.t.xs[wave][hc_swiz64(r, x_u)]) =
                            u32x4{xw[r][0], xw[r][1], xw[r][2], xw[r][3]};
                    }
                }
            } else {
                for (int r = x_r0; r < R; r += 4) {
                    const u32x4 xv = *gl(reinterpret_cast<const u32x4*>(
                        static_cast<const uint16_t*>(a.x) + (long long)(m0 + r) * K + koff + x_u * 8));
                    *reinterpret_cast<u32x4*>(&sm.t.xs[wave][hc_swiz64(r, x_u)]) = xv;
                }
            }
            if (!is_inj_tile) {
                const u32x4 cur0 = pw0, cur1 = pw1;
                if (c64 + 1 < 4) {
                    pw0 = __builtin_nontemporal_load(gl(dn_wave + ((c64 + 1) * 2 + 0) * 32 + lane));
                    pw1 = __builtin_nontemporal_load(gl(dn_wave + ((c64 + 1) * 2 + 1) * 32 + lane));
                }
                __builtin_amdgcn_wave_barrier();
                const uint2 wb[4] = {
                    make_uint2(cur0[0], cur0[1]), make_uint2(cur0[2], cur0[3]),
                    make_uint2(cur1[0], cur1[1]), make_uint2(cur1[2], cur1[3]),
                };
#pragma unroll
                for (int kk = 0; kk < 4; ++kk) {
                    const int u = 2 * kk + wm_h;
                    const hc_bf16x8 xa = *reinterpret_cast<const hc_bf16x8*>(&sm.t.xs[wave][hc_swiz64(wm_mr, u)]);
                    d_blk = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(xa, hc_i8x8_to_bf16x8(wb[kk]), d_blk);
                }
            } else {
                if (lane < 16) {
                    const int ir = lane >> 2;
                    const int ik = (lane & 3) * 16;
                    const u32x4 iv =
                        (ir < C)
                            ? __builtin_nontemporal_load(
                                  gl(reinterpret_cast<const u32x4*>(a.dn_q + (long long)(col0 + ir) * K + koff + ik)))
                            : u32x4{0u, 0u, 0u, 0u};
                    *reinterpret_cast<u32x4*>(&sm.t.inj[wave][ir * 64 + ik]) = iv;
                }
                __builtin_amdgcn_wave_barrier();
#pragma unroll
                for (int kk = 0; kk < 4; ++kk) {
                    const int u = 2 * kk + wm_h;
                    const hc_bf16x8 xa = *reinterpret_cast<const hc_bf16x8*>(&sm.t.xs[wave][hc_swiz64(wm_mr, u)]);
                    const uint2 wb = (wm_c < C)
                                         ? *reinterpret_cast<const uint2*>(&sm.t.inj[wave][wm_c * 64 + kk * 16 + 8 * wm_h])
                                         : make_uint2(0u, 0u);
                    d_blk = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(xa, hc_i8x8_to_bf16x8(wb), d_blk);
                }
            }
            __builtin_amdgcn_wave_barrier();
        }
        const float wsc = (kb == 0) ? wsc0 : wsc1;
#pragma unroll
        for (int e = 0; e < 8; ++e) acc[e] = fmaf(d_blk[e], wsc, acc[e]);
    }

    __syncthreads();
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        const int r = 8 * wm_h + e;
        if (r < R && wm_c < C) sm.red[wave][r][wm_c] = acc[e];
    }
    __syncthreads();

    const int slot = m_tile * 17 + nt;
    unsigned int* flags = static_cast<unsigned int*>(a.work);
    float* part = reinterpret_cast<float*>(static_cast<uint8_t*>(a.work) + 512);
    float* dst_p = part + ((long long)slot * 4 + s) * 256;
    const int rr = tid >> 4;
    const int cc = tid & 15;
    if (rr < R && cc < C) {
        const float w01 = sm.red[0][rr][cc] + sm.red[1][rr][cc];
        const float w23 = sm.red[2][rr][cc] + sm.red[3][rr][cc];
        const float w45 = sm.red[4][rr][cc] + sm.red[5][rr][cc];
        const float w67 = sm.red[6][rr][cc] + sm.red[7][rr][cc];
        dst_p[rr * 16 + cc] = (w01 + w23) + (w45 + w67);
    }
    __syncthreads();
    if (tid == 0) {
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
        const unsigned int prev = __scoped_atomic_fetch_add(flags + slot, 1u, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_DEVICE);
        sh_last = (prev == 3u) ? 1 : 0;
        if (sh_last) __scoped_atomic_store_n(flags + slot, 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
    }
    __syncthreads();
    if (!sh_last) return;
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
    if (rr < R && cc < C) {
        const float* base_p = part + (long long)slot * 4 * 256;
        const int idx = rr * 16 + cc;
        const float sum =
            (base_p[0 * 256 + idx] + base_p[1 * 256 + idx]) + (base_p[2 * 256 + idx] + base_p[3 * 256 + idx]);
        const float v_out = round_k<2>(round_k<2>(sum) * 0.25f);
        const int col = col0 + cc;
        if (col < LOW) {
            static_cast<uint16_t*>(a.act)[(long long)(m0 + rr) * LOW + col] = float_to_bf16(silu(v_out));
        } else if (a.inj_out != nullptr) {
            static_cast<uint16_t*>(a.inj_out)[(long long)(m0 + rr) * STREAMS + (col - LOW)] =
                float_to_bf16(2.f * round_k<2>(sigmoid(v_out)));
        }
    }
    if (done != nullptr && !is_inj_tile) {
        __syncthreads();
        if (tid == 0) {
            __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
            __scoped_atomic_fetch_add(done, 1u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
        }
    }
}

// Packed W_up + sigmoid mix WMMA tiled by 16 rows in blockIdx.y (Grid (64, cdiv(rows,16), 1) x 256T, 32 dims/WG).
// WAIT: load this WG's W_up and scales, then wait for the act tiles (LOW / 16) of the same launch's gates;
// the last of the 64 mix WGs past the wait clears `done` and `past` for the next launch.
template <int DIMS, int STREAMS, int LOW, bool WAIT = false>
__device__ __forceinline__ void hc_mix_i8_wmma_body(const void* act, const int8_t* up_q, const float* up_sc,
                                                    const void* x_streams, void* mixed, int rows,
                                                    HcMixWmmaSm<STREAMS, LOW>& sm, int bx, int m_tile,
                                                    unsigned int* done = nullptr, unsigned int* past = nullptr) {
    constexpr int K = DIMS * STREAMS;
    constexpr int N_KB = LOW >> 7;
    const int tid = threadIdx.x;
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int lane = tid & 31;
    const int q = bx >> 5;
    const int d_pair = bx & 31;
    const int d0 = bx * 32;
    const int m0 = m_tile * 16;
    const int R = min(16, rows - m0);
    if (R <= 0) return;

    const int s = wave >> 1;
    const int kb = wave & 1;
    const int wm_c = lane & 15;
    const int p0 = kb * 8;
    u32x4 up_w[8];
    float sc_a = 0.f, sc_b = 0.f;
    if constexpr (WAIT) {
#pragma unroll
        for (int pp = 0; pp < 8; ++pp) {
            const long long off = (((long long)q * 16 + p0 + pp) * 65536) + ((long long)s * 32 + d_pair) * 512;
            up_w[pp] = __builtin_nontemporal_load(gl(reinterpret_cast<const u32x4*>(up_q + off) + lane));
        }
        sc_a = up_sc[((long long)s * DIMS + d0 + wm_c) * N_KB + kb];
        sc_b = up_sc[((long long)s * DIMS + d0 + 16 + wm_c) * N_KB + kb];
        if (tid == 0) {
            while (__scoped_atomic_load_n(done, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE) < static_cast<unsigned>(LOW / 16))
                __builtin_amdgcn_s_sleep(1);
            if (__scoped_atomic_fetch_add(past, 1u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE) == 63u) {
                __scoped_atomic_store_n(done, 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
                __scoped_atomic_store_n(past, 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
            }
        }
        __syncthreads();
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
    }

    const int a_r0 = tid >> 5;
    const int a_u = tid & 31;
    for (int r = a_r0; r < R; r += 8) {
        const u32x4 v = *gl(reinterpret_cast<const u32x4*>(
            static_cast<const uint16_t*>(act) + (long long)(m0 + r) * LOW + a_u * 8));
        *reinterpret_cast<u32x4*>(&sm.act_s[r][a_u * 8]) = v;
    }
    __syncthreads();

    const int wm_m = lane & 15;
    const int wm_mr = (wm_m < R) ? wm_m : 0;
    const int wm_h = lane >> 4;

    hc_f32x8 da = hc_f32x8{};
    hc_f32x8 db = hc_f32x8{};
#pragma unroll 2
    for (int pp = 0; pp < 8; ++pp) {
        const int p = p0 + pp;
        const long long off = (((long long)q * 16 + p) * 65536) + ((long long)s * 32 + d_pair) * 512;
        const u32x4 u =
            WAIT ? up_w[pp] : __builtin_nontemporal_load(gl(reinterpret_cast<const u32x4*>(up_q + off) + lane));
        const hc_bf16x8 xa = *reinterpret_cast<const hc_bf16x8*>(&sm.act_s[wm_mr][p * 16 + 8 * wm_h]);
        const hc_f32x8 d0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(
            xa, hc_i8x8_to_bf16x8(make_uint2(u[0], u[1])), hc_f32x8{});
        const hc_f32x8 d1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(
            xa, hc_i8x8_to_bf16x8(make_uint2(u[2], u[3])), hc_f32x8{});
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            da[e] += d0[e];
            db[e] += d1[e];
        }
    }

    if constexpr (!WAIT) {
        sc_a = up_sc[((long long)s * DIMS + d0 + wm_c) * N_KB + kb];
        sc_b = up_sc[((long long)s * DIMS + d0 + 16 + wm_c) * N_KB + kb];
    }
    __syncthreads();
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        const int r = 8 * wm_h + e;
        if (r < R) {
            sm.g[s][kb][r][wm_c] = da[e] * sc_a;
            sm.g[s][kb][r][16 + wm_c] = db[e] * sc_b;
        }
    }
    __syncthreads();

    const int d = tid & 31;
#pragma unroll
    for (int rr = 0; rr < 2; ++rr) {
        const int r = rr * 8 + (tid >> 5);
        if (r < R) {
            const uint16_t* xr = static_cast<const uint16_t*>(x_streams) + (long long)(m0 + r) * K + d0 + d;
            const float g0 = sm.g[0][0][r][d] + sm.g[0][1][r][d];
            const float g1 = sm.g[1][0][r][d] + sm.g[1][1][r][d];
            const float g2 = sm.g[2][0][r][d] + sm.g[2][1][r][d];
            const float g3 = sm.g[3][0][r][d] + sm.g[3][1][r][d];
            static_cast<uint16_t*>(mixed)[(long long)(m0 + r) * DIMS + d0 + d] =
                hc_fuse_mix_one<2>(g0, g1, g2, g3, xr[0 * DIMS], xr[1 * DIMS], xr[2 * DIMS], xr[3 * DIMS]);
        }
    }
}

// Grid (4 * cdiv(n_down, 16) + 64, 1, 1) x 256T for M=1..16: the gates WGs first, then the 64 mix WGs.
template <int DIMS, int STREAMS, int LOW, bool NORM, typename G>
__device__ __forceinline__ void hc_gates_mix_i8_wmma_body(const HcGatesMixWmmaArgs<G>& a) {
    __shared__ union {
        HcGatesWmmaSm g;
        HcMixWmmaSm<STREAMS, LOW> m;
    } sm;
    const int tiles = (a.gates.n_down + 15) >> 4;
    const int b = blockIdx.x;
    unsigned int* flags = static_cast<unsigned int*>(a.gates.work);
    if (b < tiles * STREAMS) {
        hc_gates_i8_wmma_body<DIMS, STREAMS, LOW, NORM, G>(a.gates, sm.g, b % tiles, b / tiles, 0, flags + HC_GM_DONE);
        return;
    }
    const void* x_streams;
    if constexpr (NORM) {
        x_streams = a.gates.x_out;
    } else {
        x_streams = a.gates.x;
    }
    hc_mix_i8_wmma_body<DIMS, STREAMS, LOW, true>(a.gates.act, a.up_q, a.up_sc, x_streams, a.mixed, a.gates.rows, sm.m,
                                                  b - tiles * STREAMS, 0, flags + HC_GM_DONE, flags + HC_GM_PAST);
}

#endif  // TF_DEVICE_WMMA_GFX12

}  // namespace tf_exl3

extern "C" __global__ void __launch_bounds__(256)
tf_exl3_hc_gates_i8_wmma_b(const tf_exl3::HcGatesWmmaArgs a) {
#if TF_DEVICE_WMMA_GFX12
    __shared__ tf_exl3::HcGatesWmmaSm sm;
    tf_exl3::hc_gates_i8_wmma_body<2048, 4, 256>(a, sm, blockIdx.x, blockIdx.y, blockIdx.z);
#else
    (void)a;
    __builtin_trap();
#endif
}

extern "C" __global__ void __launch_bounds__(256)
tf_exl3_hc_norm_gates_i8_wmma_b(const tf_exl3::HcNormGatesWmmaArgs a) {
#if TF_DEVICE_WMMA_GFX12
    __shared__ tf_exl3::HcGatesWmmaSm sm;
    tf_exl3::hc_gates_i8_wmma_body<2048, 4, 256, true, tf_exl3::HcNormGatesWmmaArgs>(a, sm, blockIdx.x, blockIdx.y,
                                                                                        blockIdx.z);
#else
    (void)a;
    __builtin_trap();
#endif
}

extern "C" __global__ void __launch_bounds__(256)
tf_exl3_hc_mix_i8_wmma_b(const void* __restrict__ act, const int8_t* __restrict__ up_q,
                         const float* __restrict__ up_sc, const void* __restrict__ x_streams,
                         void* __restrict__ mixed, int rows) {
#if TF_DEVICE_WMMA_GFX12
    __shared__ tf_exl3::HcMixWmmaSm<4, 256> sm;
    tf_exl3::hc_mix_i8_wmma_body<2048, 4, 256>(act, up_q, up_sc, x_streams, mixed, rows, sm, blockIdx.x, blockIdx.y);
#else
    (void)act;
    (void)up_q;
    (void)up_sc;
    (void)x_streams;
    (void)mixed;
    (void)rows;
    __builtin_trap();
#endif
}

extern "C" __global__ void __launch_bounds__(256)
tf_exl3_hc_gates_mix_i8_wmma_b(const tf_exl3::HcGatesMixWmmaArgs<tf_exl3::HcGatesWmmaArgs> a) {
#if TF_DEVICE_WMMA_GFX12
    tf_exl3::hc_gates_mix_i8_wmma_body<2048, 4, 256, false>(a);
#else
    (void)a;
    __builtin_trap();
#endif
}

extern "C" __global__ void __launch_bounds__(256)
tf_exl3_hc_norm_gates_mix_i8_wmma_b(const tf_exl3::HcGatesMixWmmaArgs<tf_exl3::HcNormGatesWmmaArgs> a) {
#if TF_DEVICE_WMMA_GFX12
    tf_exl3::hc_gates_mix_i8_wmma_body<2048, 4, 256, true>(a);
#else
    (void)a;
    __builtin_trap();
#endif
}
