// Shared WHT-128, INT8 quantization, and prefill GQA body for muse_glimmer_kv8.cu.
#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <type_traits>

#include "common/act.cuh"
#include "common/glue_math.cuh"
#include "common/reduce.cuh"
#include "prefill_attention_gqa.cuh"
#include "qk_rows.cuh"

namespace tf_mg_kv8 {

using tf_glue::bf;
using tf_glue::tf_exp;

constexpr int D = 128;
constexpr int PAGE = 512;
constexpr int TILE = 64;
constexpr int GMAX = 16;
constexpr int MAXSEG = 8;
constexpr float WHT_SCALE = 0.08838834764831844f;

struct AttnSegsI8 {
    int8_t* KC[MAXSEG];
    int8_t* VC[MAXSEG];
    float* KS[MAXSEG];
    float* VS[MAXSEG];
    const int* META[MAXSEG];
    const int* PT[MAXSEG];
    long long PS;
    int ROW0[MAXSEG];
    int N;
};

__device__ __forceinline__ int seg_of(const AttnSegsI8& sg, int rq) {
    int k = 0;
    while (k + 1 < sg.N && sg.ROW0[k + 1] <= rq) ++k;
    return k;
}

__device__ __forceinline__ float fmax_nan(float a, float b) {
    return (isnan(a) || isnan(b)) ? (a + b) : fmaxf(a, b);
}

__device__ __forceinline__ float half_max_nan(float v) {
#pragma unroll
    for (int off = 8; off > 0; off >>= 1) v = fmax_nan(v, __shfl_xor_sync(0xffffffffu, v, off));
    return v;
}

__device__ __forceinline__ float half_sum(float v) {
#pragma unroll
    for (int off = 8; off > 0; off >>= 1) v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, off));
    return v;
}

__device__ __forceinline__ uint32_t i8x2_to_bf16x2(int a, int b) {
    const uint32_t fa = __float_as_uint(static_cast<float>(a));
    const uint32_t fb = __float_as_uint(static_cast<float>(b));
    return (fa >> 16) | (fb & 0xFFFF0000u);
}

__device__ __forceinline__ uint4 widen8_i8(uint2 v) {
    const int a0 = static_cast<int8_t>(v.x & 0xffu);
    const int a1 = static_cast<int8_t>((v.x >> 8) & 0xffu);
    const int a2 = static_cast<int8_t>((v.x >> 16) & 0xffu);
    const int a3 = static_cast<int8_t>(v.x >> 24);
    const int a4 = static_cast<int8_t>(v.y & 0xffu);
    const int a5 = static_cast<int8_t>((v.y >> 8) & 0xffu);
    const int a6 = static_cast<int8_t>((v.y >> 16) & 0xffu);
    const int a7 = static_cast<int8_t>(v.y >> 24);
    return make_uint4(i8x2_to_bf16x2(a0, a1), i8x2_to_bf16x2(a2, a3), i8x2_to_bf16x2(a4, a5), i8x2_to_bf16x2(a6, a7));
}

// Orthonormal 128-point Sylvester WHT across 1 warp (lane holds 4 contiguous dims 4*lane + 0..3).
__device__ __forceinline__ void wht128_warp4(float (&v)[4], int lane) {
    const float a0 = __fadd_rn(v[0], v[1]), a1 = __fsub_rn(v[0], v[1]);
    const float a2 = __fadd_rn(v[2], v[3]), a3 = __fsub_rn(v[2], v[3]);
    v[0] = __fadd_rn(a0, a2);
    v[1] = __fadd_rn(a1, a3);
    v[2] = __fsub_rn(a0, a2);
    v[3] = __fsub_rn(a1, a3);
#pragma unroll
    for (int m = 1; m <= 16; m <<= 1) {
        const bool hi = (lane & m) != 0;
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const float peer = __shfl_xor_sync(0xffffffffu, v[e], m);
            v[e] = hi ? __fsub_rn(peer, v[e]) : __fadd_rn(v[e], peer);
        }
    }
#pragma unroll
    for (int e = 0; e < 4; ++e) v[e] = __fmul_rn(v[e], WHT_SCALE);
}

// Orthonormal 128-point Sylvester WHT across a 16-lane half-warp (jj holds 8 contiguous dims 8*jj + 0..7).
__device__ __forceinline__ void wht128_half8(float (&v)[8], int jj) {
#pragma unroll
    for (int i = 0; i < 8; i += 2) {
        const float a = v[i], b = v[i + 1];
        v[i] = __fadd_rn(a, b);
        v[i + 1] = __fsub_rn(a, b);
    }
#pragma unroll
    for (int i = 0; i < 8; i += 4) {
        const float a0 = v[i], a1 = v[i + 1], b0 = v[i + 2], b1 = v[i + 3];
        v[i] = __fadd_rn(a0, b0);
        v[i + 1] = __fadd_rn(a1, b1);
        v[i + 2] = __fsub_rn(a0, b0);
        v[i + 3] = __fsub_rn(a1, b1);
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float a = v[i], b = v[i + 4];
        v[i] = __fadd_rn(a, b);
        v[i + 4] = __fsub_rn(a, b);
    }
#pragma unroll
    for (int m = 1; m <= 8; m <<= 1) {
        const bool hi = (jj & m) != 0;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const float peer = __shfl_xor_sync(0xffffffffu, v[e], m);
            v[e] = hi ? __fsub_rn(peer, v[e]) : __fadd_rn(v[e], peer);
        }
    }
#pragma unroll
    for (int e = 0; e < 8; ++e) v[e] = __fmul_rn(v[e], WHT_SCALE);
}

// In-place WHT-128 on one MMA output row stored in o[0..15][off..off+1] across 4 lanes qd = lane & 3.
template <int OFF>
__device__ __forceinline__ void wht128_mma_row(float (&o)[16][4], int qd) {
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        const float a = o[i][OFF], b = o[i][OFF + 1];
        o[i][OFF] = __fadd_rn(a, b);
        o[i][OFF + 1] = __fsub_rn(a, b);
    }
#pragma unroll
    for (int m = 1; m <= 2; m <<= 1) {
        const bool hi = (qd & m) != 0;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const float p0 = __shfl_xor_sync(0xffffffffu, o[i][OFF], m);
            const float p1 = __shfl_xor_sync(0xffffffffu, o[i][OFF + 1], m);
            o[i][OFF] = hi ? __fsub_rn(p0, o[i][OFF]) : __fadd_rn(o[i][OFF], p0);
            o[i][OFF + 1] = hi ? __fsub_rn(p1, o[i][OFF + 1]) : __fadd_rn(o[i][OFF + 1], p1);
        }
    }
#pragma unroll
    for (int st = 1; st <= 8; st <<= 1) {
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            if ((i & st) == 0) {
                const int j = i | st;
                const float a0 = o[i][OFF], b0 = o[j][OFF];
                const float a1 = o[i][OFF + 1], b1 = o[j][OFF + 1];
                o[i][OFF] = __fadd_rn(a0, b0);
                o[j][OFF] = __fsub_rn(a0, b0);
                o[i][OFF + 1] = __fadd_rn(a1, b1);
                o[j][OFF + 1] = __fsub_rn(a1, b1);
            }
        }
    }
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        o[i][OFF] = __fmul_rn(o[i][OFF], WHT_SCALE);
        o[i][OFF + 1] = __fmul_rn(o[i][OFF + 1], WHT_SCALE);
    }
}

__device__ __forceinline__ uint32_t quant4_i8(const float (&v)[4], float& out_scale) {
    float amax = fmax_nan(fmax_nan(fabsf(v[0]), fabsf(v[1])), fmax_nan(fabsf(v[2]), fabsf(v[3])));
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) amax = fmax_nan(amax, __shfl_xor_sync(0xffffffffu, amax, m));
    if (!isfinite(amax)) {
        out_scale = amax;
        return 0x01010101u;
    }
    const float sc = __fdiv_rn(amax, 127.0f);
    out_scale = sc;
    if (sc == 0.0f) return 0u;
    const float inv = __fdiv_rn(127.0f, amax);
    const bool use_inv = isfinite(inv);
    uint32_t packed = 0u;
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        const float scaled = use_inv ? __fmul_rn(v[e], inv) : __fdiv_rn(v[e], sc);
        const int qi = __float2int_rn(fminf(fmaxf(scaled, -127.0f), 127.0f));
        packed |= static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(qi))) << (8 * e);
    }
    return packed;
}

__device__ __forceinline__ void tile_mask_i8(float (&sc)[8][4], const float* ks_s, int t_kb, int qd, int pos0,
                                             int pos1, float scale, float& tm0, float& tm1, bool masked) {
    tm0 = -INFINITY;
    tm1 = -INFINITY;
#pragma unroll
    for (int n = 0; n < 8; ++n) {
        const int col = 8 * n + 2 * qd;
        const int gk = t_kb + col;
        const float s0 = __fmul_rn(ks_s[col], scale);
        const float s1 = __fmul_rn(ks_s[col + 1], scale);
        sc[n][0] = (!masked || gk <= pos0) ? __fmul_rn(sc[n][0], s0) : -INFINITY;
        sc[n][1] = (!masked || gk + 1 <= pos0) ? __fmul_rn(sc[n][1], s1) : -INFINITY;
        sc[n][2] = (!masked || gk <= pos1) ? __fmul_rn(sc[n][2], s0) : -INFINITY;
        sc[n][3] = (!masked || gk + 1 <= pos1) ? __fmul_rn(sc[n][3], s1) : -INFINITY;
        tm0 = fmax_nan(tm0, fmax_nan(sc[n][0], sc[n][1]));
        tm1 = fmax_nan(tm1, fmax_nan(sc[n][2], sc[n][3]));
    }
    for (int x = 1; x <= 2; x <<= 1) {
        tm0 = fmax_nan(tm0, __shfl_xor_sync(0xffffffffu, tm0, x));
        tm1 = fmax_nan(tm1, __shfl_xor_sync(0xffffffffu, tm1, x));
    }
}

template <bool GATE>
__device__ __forceinline__ void
gqa_rows_i8_wht(const __nv_bfloat16* __restrict__ q, const int8_t* __restrict__ kc, const int8_t* __restrict__ vc,
                const float* __restrict__ ks_ptr, const float* __restrict__ vs_ptr, __nv_bfloat16* __restrict__ out,
                int p0, int W, int H, int HK, int G, float scale, const int* __restrict__ PT, long long PS,
                const __nv_bfloat16* __restrict__ gate = nullptr, int gate_ld = 0) {
    using namespace tf_prefill_attention;
    constexpr int C = 16, K16 = 8, WARPS = 4, THREADS = 32 * WARPS, BF_U4 = BN * C, I8_U4 = BN * 8;
    extern __shared__ uint4 smem[];
    uint4* bf_buf = smem;
    uint4* i8_buf = smem + BF_U4;
    float* ks_s = reinterpret_cast<float*>(i8_buf + I8_U4);
    float* vs_s = ks_s + BN;

    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, g = lane / 4, qd = lane % 4, mt = lane / 8;
    const int groups = G / WARPS, bid = blockIdx.x + gridDim.x * blockIdx.y;
    const int hy = bid % gridDim.y, rt = bid / gridDim.y;
    const int hk = hy / groups, head = hk * G + (hy % groups) * WARPS + warp;
    const int row0 = (gridDim.x - 1 - rt) * 16, last = min(row0 + 16, W) - 1;
    const int tiles = (p0 + last) / BN + 1, limit = p0 + W;

    auto stage_i8 = [&](int item) {
        const int key0 = (item / 2) * BN;
        const int64_t pg = PT ? static_cast<int64_t>(PT[key0 / PAGE]) : static_cast<int64_t>(key0 / PAGE);
        const int8_t* raw = (item & 1) ? vc : kc;
        const int8_t* base = reinterpret_cast<const int8_t*>(reinterpret_cast<const char*>(raw) + pg * PS) +
                             static_cast<int64_t>(key0 % PAGE) * HK * D + hk * D;
#pragma unroll
        for (int j = 0; j < I8_U4 / THREADS; ++j) {
            const int i = threadIdx.x + j * THREADS, r = i / 8, u = i % 8;
            cp16z(i8_buf + i, base + static_cast<int64_t>(r) * HK * D + u * 16, key0 + r < limit);
        }
    };
    auto widen_tile = [&]() {
#pragma unroll
        for (int j = 0; j < I8_U4 / THREADS; ++j) {
            const int i = threadIdx.x + j * THREADS, r = i / 8, u = i % 8;
            const uint4 raw = i8_buf[i];
            bf_buf[sw<D>(r, 2 * u)] = widen8_i8(make_uint2(raw.x, raw.y));
            bf_buf[sw<D>(r, 2 * u + 1)] = widen8_i8(make_uint2(raw.z, raw.w));
        }
    };

    uint32_t qa[K16][4];
    const int r0 = row0 + g, r1 = r0 + 8;
    {
        const uint32_t* q0 = reinterpret_cast<const uint32_t*>(q + ((int64_t)min(r0, W - 1) * H + head) * D);
        const uint32_t* q1 = reinterpret_cast<const uint32_t*>(q + ((int64_t)min(r1, W - 1) * H + head) * D);
#pragma unroll
        for (int k = 0; k < K16; ++k) {
            qa[k][0] = r0 < W ? q0[8 * k + qd] : 0u;
            qa[k][1] = r1 < W ? q1[8 * k + qd] : 0u;
            qa[k][2] = r0 < W ? q0[8 * k + qd + 4] : 0u;
            qa[k][3] = r1 < W ? q1[8 * k + qd + 4] : 0u;
        }
    }
    stage_i8(0);
    commit();
    float o[C][4];
#pragma unroll
    for (int i = 0; i < C; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.0f;
    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.0f, l1 = 0.0f;
    const int pos0 = p0 + r0, pos1 = pos0 + 8;

    auto step = [&](int t, auto masked_tag) {
        constexpr bool MASK = decltype(masked_tag)::value;
        const int key0 = t * BN;
        const int64_t pg = PT ? static_cast<int64_t>(PT[key0 / PAGE]) : static_cast<int64_t>(key0 / PAGE);
        const int into = key0 % PAGE;
        const float* ks_base = reinterpret_cast<const float*>(reinterpret_cast<const char*>(ks_ptr) + pg * PS) +
                               static_cast<int64_t>(into) * HK + hk;
        const float* vs_base = reinterpret_cast<const float*>(reinterpret_cast<const char*>(vs_ptr) + pg * PS) +
                               static_cast<int64_t>(into) * HK + hk;
        cp_wait<0>();
        __syncthreads();
        widen_tile();
        if (threadIdx.x < BN) {
            ks_s[threadIdx.x] = key0 + static_cast<int>(threadIdx.x) < limit ? ks_base[threadIdx.x * HK] : 0.0f;
        } else {
            const int r = static_cast<int>(threadIdx.x) - BN;
            vs_s[r] = key0 + r < limit ? vs_base[r * HK] : 0.0f;
        }
        __syncthreads();
        stage_i8(2 * t + 1);
        commit();

        float sc[8][4];
#pragma unroll
        for (int k = 0; k < K16; ++k) {
#pragma unroll
            for (int n = 0; n < 8; n += 2) {
                uint32_t b[4];
                ldmatrix4(b, bf_buf + sw<D>(8 * (n + mt / 2) + lane % 8, 2 * k + mt % 2));
                if (k == 0) {
                    mma0(sc[n], qa[k], b[0], b[1]);
                    mma0(sc[n + 1], qa[k], b[2], b[3]);
                } else {
                    mma(sc[n], qa[k], b[0], b[1]);
                    mma(sc[n + 1], qa[k], b[2], b[3]);
                }
            }
        }
        uint32_t pa[4][4];
        {
            const int kb = key0 + 2 * qd;
            float tm0, tm1;
            tile_mask_i8(sc, ks_s, key0, qd, pos0, pos1, scale, tm0, tm1, MASK);
            const bool act0 = tm0 != -INFINITY, act1 = tm1 != -INFINITY;
            const float n0 = act0 ? fmax_nan(m0, tm0) : m0;
            const float n1 = act1 ? fmax_nan(m1, tm1) : m1;
            const float a0 = run_factor(m0, n0, act0), a1 = run_factor(m1, n1, act1);
            float c0[8], c1[8];
            if constexpr (MASK)
                tile_weights(sc, kb, pos0, pos1, act0, act1, n0, n1, c0, c1);
            else
                tile_weights_whole(sc, act0, act1, n0, n1, c0, c1);
            l0 = __fmaf_rn(l0, a0, rowsum(c0));
            l1 = __fmaf_rn(l1, a1, rowsum(c1));
            m0 = n0;
            m1 = n1;
#pragma unroll
            for (int i = 0; i < C; ++i) {
                o[i][0] = __fmul_rn(o[i][0], a0);
                o[i][1] = __fmul_rn(o[i][1], a0);
                o[i][2] = __fmul_rn(o[i][2], a1);
                o[i][3] = __fmul_rn(o[i][3], a1);
            }
#pragma unroll
            for (int n = 0; n < 8; ++n) {
                const int col = 8 * n + 2 * qd;
                const int gk = key0 + col;
                const float v0 = vs_s[col], v1 = vs_s[col + 1];
                if constexpr (MASK) {
                    sc[n][0] = (act0 && gk <= pos0) ? __fmul_rn(sc[n][0], v0) : 0.0f;
                    sc[n][1] = (act0 && gk + 1 <= pos0) ? __fmul_rn(sc[n][1], v1) : 0.0f;
                    sc[n][2] = (act1 && gk <= pos1) ? __fmul_rn(sc[n][2], v0) : 0.0f;
                    sc[n][3] = (act1 && gk + 1 <= pos1) ? __fmul_rn(sc[n][3], v1) : 0.0f;
                } else {
                    sc[n][0] = act0 ? __fmul_rn(sc[n][0], v0) : 0.0f;
                    sc[n][1] = act0 ? __fmul_rn(sc[n][1], v1) : 0.0f;
                    sc[n][2] = act1 ? __fmul_rn(sc[n][2], v0) : 0.0f;
                    sc[n][3] = act1 ? __fmul_rn(sc[n][3], v1) : 0.0f;
                }
            }
            tile_pack(pa, sc);
        }
        cp_wait<0>();
        __syncthreads();
        widen_tile();
        __syncthreads();
        if (t + 1 < tiles) {
            stage_i8(2 * t + 2);
            commit();
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
#pragma unroll
            for (int i = 0; i < C; i += 2) {
                uint32_t b[4];
                ldmatrix4t(b, bf_buf + sw<D>(16 * j + 8 * (mt % 2) + lane % 8, i + mt / 2));
                mma(o[i], pa[j], b[0], b[1]);
                mma(o[i + 1], pa[j], b[2], b[3]);
            }
        }
    };

    const int whole = min(tiles, (p0 + row0) / BN);
    int t = 0;
    for (; t < whole; ++t) step(t, std::false_type{});
    for (; t < tiles; ++t) step(t, std::true_type{});

#pragma unroll
    for (int i = 0; i < C; ++i) {
        o[i][0] = tdiv(o[i][0], l0);
        o[i][1] = tdiv(o[i][1], l0);
        o[i][2] = tdiv(o[i][2], l1);
        o[i][3] = tdiv(o[i][3], l1);
    }
    wht128_mma_row<0>(o, qd);
    wht128_mma_row<2>(o, qd);

#pragma unroll
    for (int i = 0; i < C; ++i) {
        const int d = 8 * i + 2 * qd;
        if (r0 < W) {
            *reinterpret_cast<uint32_t*>(out + ((int64_t)r0 * H + head) * D + d) =
                GATE ? gqa_gate_pack(o[i][0], o[i][1], gate + (int64_t)r0 * gate_ld + head * D + d)
                     : pack(o[i][0], o[i][1]);
        }
        if (r1 < W) {
            *reinterpret_cast<uint32_t*>(out + ((int64_t)r1 * H + head) * D + d) =
                GATE ? gqa_gate_pack(o[i][2], o[i][3], gate + (int64_t)r1 * gate_ld + head * D + d)
                     : pack(o[i][2], o[i][3]);
        }
    }
}

}  // namespace tf_mg_kv8
