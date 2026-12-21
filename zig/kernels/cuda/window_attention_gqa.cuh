// wattn_kernel<128, 8, 8, 8>'s bits as tf_pattn_gqa_128 was rebuilt: 4 warps a block, 2 blocks an SM, 64-key tiles.
#pragma once

#ifndef WGQA_VLANE
#define WGQA_VLANE 0
#endif

constexpr int WGQA_THREADS = 128, WGQA_HEADS = 4, WGQA_ROWS = 16, WGQA_SMEM = 2 * BN * 128 * 2;

// wattn_rows' fold of a tile's 64 scores: rows pos0, pos1 see keys [lo, pos]; MASK false: every key of the tile.
template <bool MASK>
__device__ __forceinline__ void wgqa_fold(float (&sc)[8][4], int kb, int lo0, int lo1, int pos0, int pos1, float scale,
                                          float& m0, float& m1, float& l0, float& l1, float& a0, float& a1) {
    float tm0 = -INFINITY, tm1 = -INFINITY;
#pragma unroll
    for (int n = 0; n < 8; ++n) {
        const int c = kb + 8 * n;
        if constexpr (MASK) {
            sc[n][0] = c >= lo0 && c <= pos0 ? __fmul_rn(sc[n][0], scale) : -INFINITY;
            sc[n][1] = c + 1 >= lo0 && c + 1 <= pos0 ? __fmul_rn(sc[n][1], scale) : -INFINITY;
            sc[n][2] = c >= lo1 && c <= pos1 ? __fmul_rn(sc[n][2], scale) : -INFINITY;
            sc[n][3] = c + 1 >= lo1 && c + 1 <= pos1 ? __fmul_rn(sc[n][3], scale) : -INFINITY;
        } else {
#pragma unroll
            for (int e = 0; e < 4; ++e) sc[n][e] = __fmul_rn(sc[n][e], scale);
        }
        tm0 = fmaxf(tm0, fmaxf(sc[n][0], sc[n][1]));
        tm1 = fmaxf(tm1, fmaxf(sc[n][2], sc[n][3]));
    }
    for (int x = 1; x <= 2; x *= 2) {
        tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffffu, tm0, x));
        tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffffu, tm1, x));
    }
    const bool act0 = tm0 != -INFINITY, act1 = tm1 != -INFINITY;
    const float n0 = act0 ? fmaxf(m0, tm0) : m0, n1 = act1 ? fmaxf(m1, tm1) : m1;
    a0 = act0 ? (m0 == -INFINITY ? 0.0f : texp(__fsub_rn(m0, n0))) : 1.0f;
    a1 = act1 ? (m1 == -INFINITY ? 0.0f : texp(__fsub_rn(m1, n1))) : 1.0f;
    float c0[8], c1[8];
    if constexpr (MASK) {
#pragma unroll
        for (int n = 0; n < 8; ++n) {
            const int c = kb + 8 * n;
            sc[n][0] = act0 && c >= lo0 && c <= pos0 ? texp(__fsub_rn(sc[n][0], n0)) : 0.0f;
            sc[n][1] = act0 && c + 1 >= lo0 && c + 1 <= pos0 ? texp(__fsub_rn(sc[n][1], n0)) : 0.0f;
            sc[n][2] = act1 && c >= lo1 && c <= pos1 ? texp(__fsub_rn(sc[n][2], n1)) : 0.0f;
            sc[n][3] = act1 && c + 1 >= lo1 && c + 1 <= pos1 ? texp(__fsub_rn(sc[n][3], n1)) : 0.0f;
            c0[n] = __fadd_rn(sc[n][0], sc[n][1]);
            c1[n] = __fadd_rn(sc[n][2], sc[n][3]);
        }
    } else {
        // texp(s - n) is ex2.approx(fmul_rn(fsub_rn(s, n), LOG2E)); .ftz returns the same value for exponents >= -126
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
    l0 = __fmaf_rn(l0, a0, rowsum(c0));
    l1 = __fmaf_rn(l1, a1, rowsum(c1));
    m0 = n0;
    m1 = n1;
}

#ifndef WGQA_NO_ODD
// wattn_rows' ODD path for one block of tf_wattn_gqa_128: four warps, a head each, 16 rows (row tile bx, group by).
__device__ __noinline__ void wgqa_odd(const __nv_bfloat16* q, const __nv_bfloat16* kc, const __nv_bfloat16* vc,
                                      __nv_bfloat16* out, int p0, int W, int H, int HK, int G, float scale, int win,
                                      int ring, int bx, int by) {
    wattn_rows<128, WGQA_HEADS, WGQA_HEADS, 4, true, true>(q, kc, vc, out, p0, W, H, HK, G, scale, win, ring, bx, by);
}
#endif

__device__ __forceinline__ uint32_t wgqa_gate_pack(float y0, float y1, const __nv_bfloat16* gptr) {
    const float2 of = __bfloat1622float2(__floats2bfloat162_rn(y0, y1));
    const float2 gf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(gptr));
    return pack(__fmul_rn(of.x, tf_common::sigmoid_rn(gf.x)), __fmul_rn(of.y, tf_common::sigmoid_rn(gf.y)));
}

template <bool GATE = false>
__device__ __forceinline__ void wgqa_rows(const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ kc,
                                          const __nv_bfloat16* __restrict__ vc, __nv_bfloat16* __restrict__ out, int p0,
                                          int W, int H, int HK, int G, float scale, int win, int ring,
                                          const __nv_bfloat16* __restrict__ gate = nullptr, int gate_ld = 0) {
    constexpr int D = 128, C = 16, K16 = 8, WARPS = WGQA_HEADS, THREADS = 32 * WARPS, NSL = 2, ITEM = BN * C;
    extern __shared__ uint4 wsmem[];
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, g = lane / 4, qd = lane % 4, mt = lane / 8;
    const int groups = G / WARPS, bid = blockIdx.x + gridDim.x * blockIdx.y;
    const int hy = bid % gridDim.y, rt = bid / gridDim.y;
    const int hk = hy / groups, head = hk * G + (hy % groups) * WARPS + warp;
    const int bx = gridDim.x - 1 - rt, row0 = bx * 16, last = min(row0 + 16, W) - 1;  // the longest rows first
    const int t0 = win > 0 ? max(p0 + row0 - win + 1, 0) / BN : 0;  // the first tile any row of the block sees
    const int tend = (p0 + last) / BN + 1, items = 2 * (tend - t0), limit = p0 + W;
    auto stage = [&](int item) {  // item 2i: tile t0 + i's 64 keys, 2i + 1: its 64 values
        const int key0 = (t0 + item / 2) * BN;
        const int base = ring > 0 ? key0 % ring : key0;  // a ring keeps key p at row p % ring
        const __nv_bfloat16* src = (item & 1) ? vc : kc;
#pragma unroll
        for (int j = 0; j < ITEM / THREADS; ++j) {
            const int i = threadIdx.x + j * THREADS, r = i / C, c = i % C;
            int row = base + r;
            if (ring > 0 && row >= ring) row -= ring;
            const bool in = key0 + r < limit;  // past the cache's filled keys: zeros, never read
            cp16z(wsmem + (item % NSL) * ITEM + sw<D>(r, c), src + ((int64_t)(in ? row : 0) * HK + hk) * D + c * 8, in);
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
    if (items > 0) stage(0);
    commit();
    float o[C][4];
#pragma unroll
    for (int i = 0; i < C; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.0f;
    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.0f, l1 = 0.0f;
    const int pos0 = p0 + r0, pos1 = pos0 + 8;
    const int lo0 = win > 0 ? pos0 - win + 1 : 0, lo1 = win > 0 ? pos1 - win + 1 : 0;
    auto take = [&](int it) -> const uint4* {  // item it landed, and every warp is done with the other slot
        cp_wait<0>();
        __syncthreads();
        if (it + 1 < items) stage(it + 1);
        commit();
        return wsmem + (it % NSL) * ITEM;
    };
    auto step = [&](int t, auto masked) {
        constexpr bool MASK = decltype(masked)::value;
        const int i2 = 2 * (t - t0);
        float sc[8][4];
        const uint4* ks = take(i2);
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
        float a0, a1;
        wgqa_fold<MASK>(sc, t * BN + 2 * qd, lo0, lo1, pos0, pos1, scale, m0, m1, l0, l1, a0, a1);
#pragma unroll
        for (int i = 0; i < C; ++i) {
            o[i][0] = __fmul_rn(o[i][0], a0);
            o[i][1] = __fmul_rn(o[i][1], a0);
            o[i][2] = __fmul_rn(o[i][2], a1);
            o[i][3] = __fmul_rn(o[i][3], a1);
        }
        uint32_t pa[4][4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            pa[j][0] = pack(sc[2 * j][0], sc[2 * j][1]);
            pa[j][1] = pack(sc[2 * j][2], sc[2 * j][3]);
            pa[j][2] = pack(sc[2 * j + 1][0], sc[2 * j + 1][1]);
            pa[j][3] = pack(sc[2 * j + 1][2], sc[2 * j + 1][3]);
        }
        const uint4* vs = take(i2 + 1);
#pragma unroll
        for (int j = 0; j < 4; ++j) {  // 16-key chunks in key order, as wattn_rows' values
#pragma unroll
            for (int i = 0; i < C; i += 2) {
                uint32_t b[4];
                ldmatrix4t(b, vs + sw<D>(16 * j + 8 * (mt % 2) + lane % 8, (i + mt / 2) ^ WGQA_VLANE));
                mma(o[i], pa[j], b[0], b[1]);
                mma(o[i + 1], pa[j], b[2], b[3]);
            }
        }
    };
    // tiles every row of the block sees whole: past the last row's window start, before the first row's position
    const int hi_lo = win > 0 ? p0 + row0 + 15 - win + 1 : 0;
    const int wlo = min(tend, max(t0, hi_lo > 0 ? (hi_lo + BN - 1) / BN : 0));
    const int whi = max(wlo, min(tend, (p0 + row0 + 1) / BN));
    int t = t0;
    for (; t < wlo; ++t) step(t, std::true_type{});
    for (; t < whi; ++t) step(t, std::false_type{});
    for (; t < tend; ++t) step(t, std::true_type{});
    cp_wait<0>();
#ifndef WGQA_NO_ODD
    if (__syncthreads_or(attn_odd::nonfinite_out<C>(o, r0 < W, r1 < W))) {
        __syncthreads();
        wgqa_odd(q, kc, vc, out, p0, W, H, HK, G, scale, win, ring, bx, hy);
        if constexpr (GATE) {
            __syncthreads();
#pragma unroll
            for (int i = 0; i < C; ++i) {
                const int d = 8 * i + 2 * qd;
                if (r0 < W) {
                    __nv_bfloat162* dst = reinterpret_cast<__nv_bfloat162*>(out + ((int64_t)r0 * H + head) * D + d);
                    const float2 of = __bfloat1622float2(*dst);
                    const float2 gf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(gate + (int64_t)r0 * gate_ld + head * D + d));
                    *reinterpret_cast<uint32_t*>(dst) = pack(__fmul_rn(of.x, tf_common::sigmoid_rn(gf.x)), __fmul_rn(of.y, tf_common::sigmoid_rn(gf.y)));
                }
                if (r1 < W) {
                    __nv_bfloat162* dst = reinterpret_cast<__nv_bfloat162*>(out + ((int64_t)r1 * H + head) * D + d);
                    const float2 of = __bfloat1622float2(*dst);
                    const float2 gf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(gate + (int64_t)r1 * gate_ld + head * D + d));
                    *reinterpret_cast<uint32_t*>(dst) = pack(__fmul_rn(of.x, tf_common::sigmoid_rn(gf.x)), __fmul_rn(of.y, tf_common::sigmoid_rn(gf.y)));
                }
            }
        }
        return;
    }
#endif
#pragma unroll
    for (int i = 0; i < C; ++i) {
        const int d = 8 * i + 2 * qd;
        if (r0 < W) {
            const float y0 = tdiv(o[i][0], l0), y1 = tdiv(o[i][1], l0);
            *reinterpret_cast<uint32_t*>(out + ((int64_t)r0 * H + head) * D + d) =
                GATE ? wgqa_gate_pack(y0, y1, gate + (int64_t)r0 * gate_ld + head * D + d) : pack(y0, y1);
        }
        if (r1 < W) {
            const float y0 = tdiv(o[i][2], l1), y1 = tdiv(o[i][3], l1);
            *reinterpret_cast<uint32_t*>(out + ((int64_t)r1 * H + head) * D + d) =
                GATE ? wgqa_gate_pack(y0, y1, gate + (int64_t)r1 * gate_ld + head * D + d) : pack(y0, y1);
        }
    }
}

#if !WGQA_VLANE
// Head dim 128, G a multiple of 4: wattn_kernel<128, 8, 8, 8>'s bits at two blocks an SM.
extern "C" __global__ void __launch_bounds__(WGQA_THREADS, 2)
    tf_wattn_gqa_128(const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ kc,
                     const __nv_bfloat16* __restrict__ vc, __nv_bfloat16* __restrict__ out, int p0, int W, int H, int HK,
                     int G, float scale, int win, int ring) {
    wgqa_rows<false>(q, kc, vc, out, p0, W, H, HK, G, scale, win, ring);
}

extern "C" __global__ void __launch_bounds__(WGQA_THREADS, 2)
    tf_wattn_gqa_128_gate(const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ kc,
                          const __nv_bfloat16* __restrict__ vc, const __nv_bfloat16* __restrict__ gate, int gate_ld,
                          __nv_bfloat16* __restrict__ out, int p0, int W, int H, int HK, int G, float scale, int win,
                          int ring) {
    wgqa_rows<true>(q, kc, vc, out, p0, W, H, HK, G, scale, win, ring, gate, gate_ld);
}
#endif
