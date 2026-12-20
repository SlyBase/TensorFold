// Muse Glimmer GQA-16 attention entry points (muse_glimmer/attention.hpp); gfx12 only, other chips get empty bodies.

#include "muse_glimmer/attention.hpp"

using namespace mg_attn;

extern "C" __global__ __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(6, 6))) void tf_mg_attn_prefill_bf16(PrefillArgs a) {
#if TF_DEVICE_WMMA_GFX12
    prefill<Exact>(a);
#endif
}

extern "C" __global__ __launch_bounds__(128) void tf_mg_attn_decode_bf16(DecodeArgs a) {
#if TF_DEVICE_WMMA_GFX12
    decode<Exact>(a);
#endif
}

extern "C" __global__ __launch_bounds__(512) void tf_mg_attn_verify_bf16(DecodeArgs a) {
#if TF_DEVICE_WMMA_GFX12
    verify<Exact>(a);
#endif
}

extern "C" __global__ __launch_bounds__(512) void tf_mg_attn_merge(MergeArgs a) { merge<Exact>(a); }

extern "C" __global__ __launch_bounds__(256) void tf_mg_kv_write_bf16(KvWriteArgs a) { kv_write<Exact>(a); }
