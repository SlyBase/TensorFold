#pragma once

// prefill (M > 16) router split into two kernels, bit-exact with tf_exl3_router_select_bf16.
//   tf_exl3_router_logits_bf16:        logits[M, experts+1] = x[M,K] (bf16) x rows32[experts+1,K]^T (fp32 rows, exact bf16),
//                                      one wave32 per (32 rows x 16 cols) tile, grid (cdiv(experts+1,16), cdiv(M,32)).
//                                      Operands are read straight into WMMA fragments from global (no LDS); per output
//                                      element the WMMA chain runs over K in the same order (ks=0 then ks=1 per 32-step)
//                                      with the same bf16 operands as the 1-term bf16 kernel -> bit-identical logits.
//   tf_exl3_router_select_from_logits: one wave per row, unchanged top-k / softmax / shared sigmoid epilogue
//                                      (copied from router_select_epilogue::select_16), reading logits from global.

#include "exl3/exl3_moe_router.hpp"

namespace {

struct Exl3RouterLogitsArgs {
    const void* x;          // [M, K] bf16 (kind=2)
    const float* rows32;    // [experts + 1, K] fp32 (exact bf16 values); last row is the shared gate
    float* logits;          // [M, lstride] fp32, absolute row index
    int M;
    int K;                  // multiple of 128
    int experts;            // routed experts (1..256)
    int m0;
    int m_count;
    int lstride;            // >= experts + 1
};

struct Exl3RouterSelectLogitsArgs {
    const float* logits;    // [M, lstride] fp32 (absolute row index)
    int* pick;              // [M, pick_stride]
    float* wts;             // [M, wts_stride]
    float* shared_wt;       // [M] or nullptr
    int experts;
    int top_k;
    int pick_stride;
    int wts_stride;
    int m0;
    int m_count;
    int lstride;
};

struct RtSplitFrag {
    bf16x8 x0a, x0b, x1a, x1b;  // rows 0..15 / 16..31 of the wave tile, ks=0 / ks=1
    bf16x8 wa, wb;              // expert column (c), ks=0 / ks=1
};

__device__ __forceinline__ bf16x8 rt_split_pack8(const float* p) {
    const u32x2 l0 = pack4_bf16_exact(*gl(reinterpret_cast<const f32x4*>(p)));
    const u32x2 h0 = pack4_bf16_exact(*gl(reinterpret_cast<const f32x4*>(p + 4)));
    return __builtin_bit_cast(bf16x8, u32x4{l0[0], l0[1], h0[0], h0[1]});
}

}  // namespace

extern "C" __global__ void __launch_bounds__(32)
tf_exl3_router_logits_bf16(const Exl3RouterLogitsArgs a) {
#if TF_DEVICE_WMMA_GFX12
    const int lane = static_cast<int>(threadIdx.x);
    const int c = lane & 15, h = lane >> 4;
    const int ncols = a.experts + 1;
    const int n0 = static_cast<int>(blockIdx.x) * 16;
    const int r0 = a.m0 + static_cast<int>(blockIdx.y) * 32;
    const int rows_end = min(a.M, a.m0 + a.m_count);
    const int cnt = min(32, rows_end - r0);
    if (cnt <= 0 || n0 >= ncols) return;

    const int wcol = min(n0 + c, ncols - 1);
    const uint16_t* x_base = static_cast<const uint16_t*>(a.x);
    const uint16_t* xp0 = x_base + static_cast<long long>(r0 + min(c, cnt - 1)) * a.K + h * 8;
    const uint16_t* xp1 = x_base + static_cast<long long>(r0 + min(16 + c, cnt - 1)) * a.K + h * 8;
    const float* wp = a.rows32 + static_cast<long long>(wcol) * a.K + h * 8;

    f32x8 acc0{}, acc1{};
    const int steps = a.K / 32;
    // Loads of 4 steps are issued before the WMMA chain of those 4 steps (latency hiding; no change of the K order).
    for (int s = 0; s < steps; s += 4) {
        RtSplitFrag f[4];
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int k = (s + u) * 32;
            f[u].x0a = __builtin_bit_cast(bf16x8, *gl(reinterpret_cast<const u32x4*>(xp0 + k)));
            f[u].x0b = __builtin_bit_cast(bf16x8, *gl(reinterpret_cast<const u32x4*>(xp0 + k + 16)));
            f[u].x1a = __builtin_bit_cast(bf16x8, *gl(reinterpret_cast<const u32x4*>(xp1 + k)));
            f[u].x1b = __builtin_bit_cast(bf16x8, *gl(reinterpret_cast<const u32x4*>(xp1 + k + 16)));
            f[u].wa = rt_split_pack8(wp + k);
            f[u].wb = rt_split_pack8(wp + k + 16);
        }
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            acc0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(f[u].x0a, f[u].wa, acc0);
            acc1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(f[u].x1a, f[u].wa, acc1);
            acc0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(f[u].x0b, f[u].wb, acc0);
            acc1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(f[u].x1b, f[u].wb, acc1);
        }
    }

    const int col = n0 + c;
    if (col < ncols) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int rl0 = 8 * h + e, rl1 = 16 + 8 * h + e;
            if (rl0 < cnt) a.logits[static_cast<long long>(r0 + rl0) * a.lstride + col] = acc0[e];
            if (rl1 < cnt) a.logits[static_cast<long long>(r0 + rl1) * a.lstride + col] = acc1[e];
        }
    }
#else
    (void)a;
    __builtin_trap();
#endif
}

extern "C" __global__ void __launch_bounds__(256)
tf_exl3_router_select_from_logits(const Exl3RouterSelectLogitsArgs a) {
    const int wave = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int rl = static_cast<int>(blockIdx.x) * 8 + wave;
    if (rl >= a.m_count) return;
    const long long grow = a.m0 + rl;
    const float* lr = a.logits + grow * a.lstride;

    float v0 = (lane < a.experts) ? lr[lane] : -__builtin_inff();
    float v1 = (lane + 32 < a.experts) ? lr[lane + 32] : -__builtin_inff();
    float v2 = (lane + 64 < a.experts) ? lr[lane + 64] : -__builtin_inff();
    float v3 = (lane + 96 < a.experts) ? lr[lane + 96] : -__builtin_inff();
    float v4 = (lane + 128 < a.experts) ? lr[lane + 128] : -__builtin_inff();
    float v5 = (lane + 160 < a.experts) ? lr[lane + 160] : -__builtin_inff();
    float v6 = (lane + 192 < a.experts) ? lr[lane + 192] : -__builtin_inff();
    float v7 = (lane + 224 < a.experts) ? lr[lane + 224] : -__builtin_inff();
    const float sh_raw = lr[a.experts];

    float my_v = -__builtin_inff();
    int my_i = 0;
    for (int k = 0; k < a.top_k; ++k) {
        float bv = v0;
        int bi = lane;
        auto upd = [&](float val, int idx) {
            if (val > bv || (val == bv && idx < bi)) { bv = val; bi = idx; }
        };
        upd(v1, lane + 32); upd(v2, lane + 64); upd(v3, lane + 96);
        upd(v4, lane + 128); upd(v5, lane + 160); upd(v6, lane + 192); upd(v7, lane + 224);
        wave_argmax_f32(bv, bi);
        if (lane == k) { my_v = bv; my_i = bi; }
        if (lane == bi) v0 = -__builtin_inff(); if (lane + 32 == bi) v1 = -__builtin_inff();
        if (lane + 64 == bi) v2 = -__builtin_inff(); if (lane + 96 == bi) v3 = -__builtin_inff();
        if (lane + 128 == bi) v4 = -__builtin_inff(); if (lane + 160 == bi) v5 = -__builtin_inff();
        if (lane + 192 == bi) v6 = -__builtin_inff(); if (lane + 224 == bi) v7 = -__builtin_inff();
    }
    const float top0 = __uint_as_float(static_cast<uint32_t>(__builtin_amdgcn_readlane(static_cast<int>(__float_as_uint(my_v)), 0)));
    const float my_ex = (lane < a.top_k) ? expf(my_v - top0) : 0.f;
    const float total = wave_sum_f32(my_ex);
    if (lane < a.top_k) {
        a.pick[grow * a.pick_stride + lane] = my_i;
        a.wts[grow * a.wts_stride + lane] = bf16_round_fast(my_ex / total);
    }
    if (lane == 0) {
        const float g = bf16_round_fast(sh_raw);
        const float sw = bf16_round_fast(1.f / (1.f + expf(-g)));
        if (a.pick_stride > a.top_k) a.pick[grow * a.pick_stride + a.top_k] = a.experts;
        if (a.wts_stride > a.top_k) a.wts[grow * a.wts_stride + a.top_k] = sw;
        if (a.shared_wt != nullptr) a.shared_wt[grow] = sw;
    }
}
