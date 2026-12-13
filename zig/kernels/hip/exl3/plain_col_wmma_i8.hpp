#pragma once

// GFX12 BF16 WMMA per-128 sym INT8 plain linear (e.g. ple.kv): packed [N/16][K/32][lane] x 16B (512B coalesced bursts).
// 256T (8 waves), grid (N/16, 1, 1): 81 VGPRs, 16 waves/SIMD, 0 spills, 100% bit-exact across M = 1..16.

namespace tf_exl3 {

#if TF_DEVICE_WMMA_GFX12
__device__ __forceinline__ void plain_col_wmma_i8_body(const uint16_t* __restrict__ x, const int8_t* __restrict__ w_q,
                                                       const float* __restrict__ w_sc, uint16_t* __restrict__ y,
                                                       int rows, int n, int k) {
    const int nt = static_cast<int>(blockIdx.x);
    const int col0 = nt * 16;
    if (col0 >= n) return;
    const int tid = threadIdx.x;
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int lane = tid & 31;
    const int wm_m = lane & 15, wm_c = lane & 15, wm_h = lane >> 4;
    const int m0 = static_cast<int>(blockIdx.y) * 16;
    const int R = min(16, rows - m0);
    if (R <= 0) return;
    const int wm_mr = m0 + ((wm_m < R) ? wm_m : 0);
    const int n_kb = k >> 7;
    const uint16_t* xr = x + static_cast<long long>(wm_mr) * k + 8 * wm_h;
    const u32x4* w_tile = reinterpret_cast<const u32x4*>(w_q + static_cast<long long>(nt) * k * 16);

    hc_f32x8 acc = hc_f32x8{};
    for (int kbase = wave * 256; kbase < k; kbase += 2048) {
        const int kb0 = kbase >> 7;
        const float wsc0 = w_sc[static_cast<long long>(col0 + wm_c) * n_kb + kb0];
        const float wsc1 = w_sc[static_cast<long long>(col0 + wm_c) * n_kb + kb0 + 1];
        const int k32_0 = kbase >> 5;
        u32x4 pw0 = __builtin_nontemporal_load(gl(w_tile + (k32_0 + 0) * 32 + lane));
        u32x4 pw1 = __builtin_nontemporal_load(gl(w_tile + (k32_0 + 1) * 32 + lane));
#pragma clang loop unroll(disable)
        for (int kb = 0; kb < 2; ++kb) {
            hc_f32x8 d_blk = hc_f32x8{};
#pragma clang loop unroll(disable)
            for (int kk = 0; kk < 4; ++kk) {
                const int step = kb * 4 + kk;
                const u32x4 cur = (kk & 1) ? pw1 : pw0;
                if (step + 2 < 8) {
                    const u32x4 nxt = __builtin_nontemporal_load(gl(w_tile + (k32_0 + step + 2) * 32 + lane));
                    if (kk & 1) pw1 = nxt; else pw0 = nxt;
                }
                const int koff = kbase + step * 32;
                const hc_bf16x8 xa0 = *gl(reinterpret_cast<const hc_bf16x8*>(xr + koff));
                const hc_bf16x8 xa1 = *gl(reinterpret_cast<const hc_bf16x8*>(xr + koff + 16));
                d_blk = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(xa0, hc_i8x8_to_bf16x8(make_uint2(cur[0], cur[1])), d_blk);
                d_blk = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(xa1, hc_i8x8_to_bf16x8(make_uint2(cur[2], cur[3])), d_blk);
            }
            const float wsc = (kb == 0) ? wsc0 : wsc1;
#pragma unroll
            for (int e = 0; e < 8; ++e) acc[e] = fmaf(d_blk[e], wsc, acc[e]);
        }
    }
    __shared__ float red[8][16][16];
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        const int r = 8 * wm_h + e;
        if (r < R) red[wave][r][wm_c] = acc[e];
    }
    lds_barrier();
    const int rr = tid >> 4, cc = tid & 15;
    if (rr < R) {
        const float sum = ((red[0][rr][cc] + red[1][rr][cc]) + (red[2][rr][cc] + red[3][rr][cc])) +
                          ((red[4][rr][cc] + red[5][rr][cc]) + (red[6][rr][cc] + red[7][rr][cc]));
        y[static_cast<long long>(m0 + rr) * n + col0 + cc] = float_to_bf16(sum);
    }
}
#endif

}  // namespace tf_exl3

extern "C" __global__ void __launch_bounds__(256)
tf_exl3_plain_wmma_i8_b(const uint16_t* __restrict__ x, const int8_t* __restrict__ w_q,
                        const float* __restrict__ w_sc, uint16_t* __restrict__ y, int rows, int n, int k) {
#if TF_DEVICE_WMMA_GFX12
    tf_exl3::plain_col_wmma_i8_body(x, w_q, w_sc, y, rows, n, k);
#else
    (void)x; (void)w_q; (void)w_sc; (void)y; (void)rows; (void)n; (void)k; __builtin_trap();
#endif
}
