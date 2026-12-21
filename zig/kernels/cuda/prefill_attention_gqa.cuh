// pattn_kernel<128, 8, 8, 8>'s bits at two 128-thread blocks an SM, a query head a warp, whole 64-key tiles.
#pragma once

#include <type_traits>

#include "prefill_attention.cuh"
#include "common/act.cuh"

namespace tf_prefill_attention {

// tile_weights for a tile every row sees whole: the same bits, without the subnormal range steps in the common case.
__device__ __forceinline__ void tile_weights_whole(float (&sc)[8][4], bool act0, bool act1, float n0, float n1,
                                                   float (&c0)[8], float (&c1)[8]) {
    float lo = INFINITY;
#pragma unroll
    for (int n = 0; n < 8; ++n) {
        sc[n][0] = __fmul_rn(__fsub_rn(sc[n][0], n0), LOG2E);
        sc[n][1] = __fmul_rn(__fsub_rn(sc[n][1], n0), LOG2E);
        sc[n][2] = __fmul_rn(__fsub_rn(sc[n][2], n1), LOG2E);
        sc[n][3] = __fmul_rn(__fsub_rn(sc[n][3], n1), LOG2E);
        lo = fminf(lo, fminf(fminf(sc[n][0], sc[n][1]), fminf(sc[n][2], sc[n][3])));
    }
    if (__all_sync(0xffffffffu, act0 && act1 && lo >= -126.0f)) {
#pragma unroll
        for (int n = 0; n < 8; ++n)
#pragma unroll
            for (int e = 0; e < 4; ++e) asm("ex2.approx.ftz.f32 %0, %0;\n" : "+f"(sc[n][e]));
    } else {
#pragma unroll
        for (int n = 0; n < 8; ++n)
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                float y;
                asm("ex2.approx.f32 %0, %1;\n" : "=f"(y) : "f"(sc[n][e]));
                sc[n][e] = (e < 2 ? act0 : act1) ? y : 0.0f;
            }
    }
#pragma unroll
    for (int n = 0; n < 8; ++n) {
        c0[n] = __fadd_rn(sc[n][0], sc[n][1]);
        c1[n] = __fadd_rn(sc[n][2], sc[n][3]);
    }
}

constexpr int GQA_THREADS = 128, GQA_HEADS = 4, GQA_ROWS = 16, GQA_SMEM = 2 * BN * 128 * 2;

__device__ __forceinline__ uint32_t gqa_gate_pack(float y0, float y1, const __nv_bfloat16* gptr) {
    const float2 of = __bfloat1622float2(__floats2bfloat162_rn(y0, y1));
    const float2 gf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(gptr));
    return pack(__fmul_rn(of.x, tf_common::sigmoid_rn(gf.x)), __fmul_rn(of.y, tf_common::sigmoid_rn(gf.y)));
}

template <bool GATE = false>
__device__ __forceinline__ void
gqa_rows(const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ kc,
         const __nv_bfloat16* __restrict__ vc, __nv_bfloat16* __restrict__ out, int p0, int W, int H, int HK, int G,
         float scale, const int* __restrict__ PT, long long PS, const __nv_bfloat16* __restrict__ gate = nullptr,
         int gate_ld = 0) {
    constexpr int D = 128, C = 16, K16 = 8, WARPS = 4, THREADS = 32 * WARPS, NSL = 2, ITEM = BN * C;
    extern __shared__ uint4 smem[];
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, g = lane / 4, qd = lane % 4, mt = lane / 8;
    const int groups = G / WARPS, bid = blockIdx.x + gridDim.x * blockIdx.y;
    const int hy = bid % gridDim.y, rt = bid / gridDim.y;
    const int hk = hy / groups, head = hk * G + (hy % groups) * WARPS + warp;
    const int row0 = (gridDim.x - 1 - rt) * 16, last = min(row0 + 16, W) - 1;  // the longest rows first
    const int tiles = (p0 + last) / BN + 1, items = 2 * tiles, limit = p0 + W;
    auto stage = [&](int item) {                         // item 2t: tile t's 64 keys, 2t + 1: its 64 values
        const int key0 = (item / 2) * BN;                // a tile sits in one 512-row page
        const __nv_bfloat16* base = ((item & 1) ? vc : kc) + (int64_t)PT[key0 / 512] * PS +
                                    (int64_t)(key0 % 512) * HK * D + hk * D;
        uint4* dst = smem + (item % NSL) * ITEM;
#pragma unroll
        for (int j = 0; j < ITEM / THREADS; ++j) {
            const int i = threadIdx.x + j * THREADS, r = i / C, c = i % C;
            cp16z(dst + sw<D>(r, c), base + (int64_t)r * HK * D + c * 8, key0 + r < limit);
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
    stage(0);
    commit();
    float o[C][4];
#pragma unroll
    for (int i = 0; i < C; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.0f;
    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.0f, l1 = 0.0f;
    const int pos0 = p0 + r0, pos1 = pos0 + 8;
    auto take = [&](int it) -> const uint4* {            // item it landed, and every warp is done with the other slot
        cp_wait<0>();
        __syncthreads();
        if (it + 1 < items) stage(it + 1);
        commit();
        return smem + (it % NSL) * ITEM;
    };
    auto step = [&](int t, auto masked) {
        constexpr bool MASK = decltype(masked)::value;
        float sc[8][4];
        const uint4* ks = take(2 * t);
#pragma unroll
        for (int k = 0; k < K16; ++k) {
#pragma unroll
            for (int n = 0; n < 8; n += 2) {
                uint32_t b[4];
                ldmatrix4(b, ks + sw<D>(8 * (n + mt / 2) + lane % 8, 2 * k + mt % 2));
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
        {                                                // pattn_kernel's fold of the tile's 64 scores
            const int kb = t * BN + 2 * qd;
            float tm0, tm1;
            if constexpr (MASK)
                tile_mask(sc, kb, pos0, pos1, scale, tm0, tm1);
            else
                tile_mask(sc, 0, BN, BN, scale, tm0, tm1);  // every compare holds
            const bool act0 = tm0 != -INFINITY, act1 = tm1 != -INFINITY;
            const float n0 = run_max(m0, tm0, act0), n1 = run_max(m1, tm1, act1);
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
            tile_pack(pa, sc);
        }
        const uint4* vs = take(2 * t + 1);
#pragma unroll
        for (int j = 0; j < 4; ++j) {                    // 16-key chunks in key order, as pattn_kernel's values
#pragma unroll
            for (int i = 0; i < C; i += 2) {
                uint32_t b[4];
                ldmatrix4t(b, vs + sw<D>(16 * j + 8 * (mt % 2) + lane % 8, (i + mt / 2) ^ PATTN_VLANE));
                mma(o[i], pa[j], b[0], b[1]);
                mma(o[i + 1], pa[j], b[2], b[3]);
            }
        }
    };
    const int whole = min(tiles, (p0 + row0) / BN);  // tiles every row of the block sees whole
    int t = 0;
    for (; t < whole; ++t) step(t, std::false_type{});
    for (; t < tiles; ++t) step(t, std::true_type{});
#pragma unroll
    for (int i = 0; i < C; ++i) {
        const int d = 8 * i + 2 * qd;
        if (r0 < W) {
            const float y0 = tdiv(o[i][0], l0), y1 = tdiv(o[i][1], l0);
            *reinterpret_cast<uint32_t*>(out + ((int64_t)r0 * H + head) * D + d) =
                GATE ? gqa_gate_pack(y0, y1, gate + (int64_t)r0 * gate_ld + head * D + d) : pack(y0, y1);
        }
        if (r1 < W) {
            const float y0 = tdiv(o[i][2], l1), y1 = tdiv(o[i][3], l1);
            *reinterpret_cast<uint32_t*>(out + ((int64_t)r1 * H + head) * D + d) =
                GATE ? gqa_gate_pack(y0, y1, gate + (int64_t)r1 * gate_ld + head * D + d) : pack(y0, y1);
        }
    }
}

}  // namespace tf_prefill_attention
