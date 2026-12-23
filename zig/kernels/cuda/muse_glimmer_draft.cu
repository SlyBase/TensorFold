// Muse Glimmer 1.5's DFlash-2 drafter: its block attention and top-16 partials (muse_glimmer_draft.cuh).
#include "muse_glimmer_draft.cuh"

extern "C" __global__ void __launch_bounds__(tf_mg_draft::THREADS)
    tf_mg_draft_attn_part(const __nv_bfloat16* __restrict__ Q, const tf_mg_draft::Segment* __restrict__ segs,
                          float* __restrict__ PM, float* __restrict__ PL, float* __restrict__ PO, int kv_heads, int cap,
                          float scale) {
    tf_mg_draft::attn_part(Q, segs, PM, PL, PO, kv_heads, cap, scale);
}

extern "C" __global__ void __launch_bounds__(tf_mg_draft::THREADS)
    tf_mg_draft_topk_part(const uint16_t* __restrict__ logits, tf_mg_draft::TopkArgs a, float* __restrict__ pv,
                          int* __restrict__ pi, int* __restrict__ pbad) {
    tf_mg_draft::topk_part(logits, a, pv, pi, pbad);
}
