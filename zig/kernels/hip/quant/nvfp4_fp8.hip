// ModelOpt NVFP4 W4A8 FP8 WMMA kernels on gfx12 (quant/nvfp4_fp8.hpp); other chips get empty bodies.

#include "quant/nvfp4_fp8.hpp"

extern "C" __global__ __launch_bounds__(256) void tf_nv4_col_fold(const uint8_t* pack, int n, int k, float* c_out) {
#if TF_DEVICE_WMMA_GFX12
    tf::rocm::nv4_col_fold(pack, n, k, c_out);
#endif
}

extern "C" __global__ __launch_bounds__(256) void tf_nv4_quant_x(const uint16_t* x, int ldx, int k, uint8_t* q, float* sc) {
#if TF_DEVICE_WMMA_GFX12
    tf::rocm::nv4_quant_x(x, ldx, k, q, sc);
#endif
}

extern "C" __global__ __launch_bounds__(256, 2) void tf_nv4_f16(tf::rocm::Nv4Fp8Args a) {
#if TF_DEVICE_WMMA_GFX12
    tf::rocm::nv4_fp8_lds128<1, false, 8>(a);
#endif
}

extern "C" __global__ __launch_bounds__(256, 2) void tf_nv4_f16_pair(tf::rocm::Nv4Fp8Args a) {
#if TF_DEVICE_WMMA_GFX12
    tf::rocm::nv4_fp8_lds128<1, true, 8>(a);
#endif
}

extern "C" __global__ __launch_bounds__(256, 2) void tf_nv4_f32(tf::rocm::Nv4Fp8Args a) {
#if TF_DEVICE_WMMA_GFX12
    tf::rocm::nv4_fp8_lds128<2, false, 8>(a);
#endif
}

extern "C" __global__ __launch_bounds__(256, 2) void tf_nv4_f32_pair(tf::rocm::Nv4Fp8Args a) {
#if TF_DEVICE_WMMA_GFX12
    tf::rocm::nv4_fp8_lds128<2, true, 8>(a);
#endif
}

extern "C" __global__ __launch_bounds__(256, 2) void tf_nv4_f64(tf::rocm::Nv4Fp8Args a) {
#if TF_DEVICE_WMMA_GFX12
    tf::rocm::nv4_fp8_dtvb<4, 4, 2, 1, 2, false>(a);
#endif
}

extern "C" __global__ __launch_bounds__(256, 2) void tf_nv4_f64_pair(tf::rocm::Nv4Fp8Args a) {
#if TF_DEVICE_WMMA_GFX12
    tf::rocm::nv4_fp8_dtvb<4, 4, 2, 1, 2, true>(a);
#endif
}

extern "C" __global__ __launch_bounds__(256, 2) void tf_nv4_f96(tf::rocm::Nv4Fp8Args a) {
#if TF_DEVICE_WMMA_GFX12
    tf::rocm::nv4_fp8_lds128<6, false, 8>(a);
#endif
}

extern "C" __global__ __launch_bounds__(256, 2) void tf_nv4_f96_pair(tf::rocm::Nv4Fp8Args a) {
#if TF_DEVICE_WMMA_GFX12
    tf::rocm::nv4_fp8_lds128<6, true, 8>(a);
#endif
}

extern "C" __global__ __launch_bounds__(256, 2) void tf_nv4_f128(tf::rocm::Nv4Fp8Args a) {
#if TF_DEVICE_WMMA_GFX12
    tf::rocm::nv4_fp8_dtvb<4, 8, 1, 1, 4, false>(a);
#endif
}

extern "C" __global__ __launch_bounds__(256, 2) void tf_nv4_f128_pair(tf::rocm::Nv4Fp8Args a) {
#if TF_DEVICE_WMMA_GFX12
    tf::rocm::nv4_fp8_dtvb<4, 8, 1, 1, 4, true>(a);
#endif
}

extern "C" __global__ __launch_bounds__(256) void tf_nv4_f256(tf::rocm::Nv4Fp8Args a) {
#if TF_DEVICE_WMMA_GFX12
    tf::rocm::nv4_fp8_dtvb<4, 8, 1, 2, 4, false>(a);
#endif
}

extern "C" __global__ __launch_bounds__(256) void tf_nv4_f256_pair(tf::rocm::Nv4Fp8Args a) {
#if TF_DEVICE_WMMA_GFX12
    tf::rocm::nv4_fp8_dtvb<4, 8, 1, 2, 4, true>(a);
#endif
}
