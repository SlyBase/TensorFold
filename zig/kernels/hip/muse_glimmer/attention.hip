// Muse Glimmer GQA-16 attention entry points (muse_glimmer/attention.hpp); gfx12 only, other chips get empty bodies.

#include "muse_glimmer/attention.hpp"
#include "muse_glimmer/attention_f8mm.hpp"

using namespace mg_attn;

extern "C" __global__ __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(6, 6))) void tf_mg_attn_prefill_bf16(PrefillArgs a) {
#if TF_DEVICE_WMMA_GFX12
    prefill<Exact, false>(a);
#endif
}

extern "C" __global__ __launch_bounds__(128) void tf_mg_attn_decode_bf16(DecodeArgs a) {
#if TF_DEVICE_WMMA_GFX12
    decode<Exact, false>(a);
#endif
}

extern "C" __global__ __launch_bounds__(512) void tf_mg_attn_verify_bf16(DecodeArgs a) {
#if TF_DEVICE_WMMA_GFX12
    verify<Exact, false>(a);
#endif
}

extern "C" __global__ __launch_bounds__(512) void tf_mg_attn_merge(MergeArgs a) { merge<Exact>(a); }

extern "C" __global__ __launch_bounds__(256) void tf_mg_kv_write_bf16(KvWriteArgs a) { kv_write<Exact>(a); }

// FP8 (e4m3) KV with per-key scales: opt-in for long contexts.
extern "C" __global__ __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(6, 6))) void tf_mg_attn_prefill_fp8(PrefillArgs a) {
#if TF_DEVICE_WMMA_GFX12
    prefill<Exact, true>(a);
#endif
}

extern "C" __global__ __launch_bounds__(128) void tf_mg_attn_decode_fp8(DecodeArgs a) {
#if TF_DEVICE_WMMA_GFX12
    decode<Exact, true>(a);
#endif
}

extern "C" __global__ __launch_bounds__(512) void tf_mg_attn_verify_fp8(DecodeArgs a) {
#if TF_DEVICE_WMMA_GFX12
    verify<Exact, true>(a);
#endif
}

extern "C" __global__ __launch_bounds__(256) void tf_mg_kv_write_fp8(KvWriteArgs a) {
#if TF_DEVICE_WMMA_GFX12
    kv_write_fp8<Exact>(a);
#endif
}

// FP8 products over the FP8 cache (muse_glimmer/attention_f8mm.hpp): opt-in, lossy, needs the KL gate.
extern "C" __global__ __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(6, 6))) void tf_mg_attn_prefill_f8mm(PrefillArgs a) {
#if TF_DEVICE_WMMA_GFX12
    prefill_f8mm<ExactF8>(a);
#endif
}
