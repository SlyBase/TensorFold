// tf_wattn_gqa_128 (window_attention_gqa.cuh, same helpers by name) reading its values from the neighbouring 8 dims.
#pragma once
#define WGQA_VLANE 1
#define WGQA_NO_ODD 1
#include "window_attention_gqa.cuh"
extern "C" __global__ void __launch_bounds__(WGQA_THREADS, 2) tf_ctl_wattn_gqa_128(const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ kc, const __nv_bfloat16* __restrict__ vc, __nv_bfloat16* __restrict__ out, int p0,
    int W, int H, int HK, int G, float scale, int win, int ring) {
    wgqa_rows(q, kc, vc, out, p0, W, H, HK, G, scale, win, ring);
}
