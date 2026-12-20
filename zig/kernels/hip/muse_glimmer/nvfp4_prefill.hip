// Muse Glimmer NVFP4 prompt products (muse_glimmer/nvfp4_prefill.hpp); gfx12 only, other chips get empty bodies.

#include "muse_glimmer/nvfp4_prefill.hpp"

using namespace mg_pre;

extern "C" __global__ __launch_bounds__(THREADS) void tf_mg_pre_gemm_bf16(Args a) {
#if TF_DEVICE_WMMA_GFX12
    gemm<false, false>(a);
#endif
}

extern "C" __global__ __launch_bounds__(THREADS) void tf_mg_pre_swiglu_bf16(Args a) {
#if TF_DEVICE_WMMA_GFX12
    gemm<true, false>(a);
#endif
}

extern "C" __global__ __launch_bounds__(THREADS) void tf_mg_pre_gemm_fp8(Args a) {
#if TF_DEVICE_WMMA_GFX12
    gemm<false, true>(a);
#endif
}

extern "C" __global__ __launch_bounds__(THREADS) void tf_mg_pre_swiglu_fp8(Args a) {
#if TF_DEVICE_WMMA_GFX12
    gemm<true, true>(a);
#endif
}

extern "C" __global__ __launch_bounds__(256) void tf_mg_pre_quant_rows(const uint16_t* x, int ldx, int k, uint8_t* q, float* sc) {
#if TF_DEVICE_WMMA_GFX12
    quant_rows(x, ldx, k, q, sc);
#endif
}
