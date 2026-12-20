// Included by norms.cu where VEC_MOST, VNT and its row helpers are in scope.
#pragma once

// tf_rms_rows_bf16 (o, wb, eps_b) then tf_add_rms_rows_bf16h_f32w in one pass, the branch in registers, the same bits.
extern "C" __global__ void __launch_bounds__(VNT) tf_rms_add_rms_rows_bf16h_f32w(
    const __nv_bfloat16* __restrict__ o, const float* __restrict__ wb, float eps_b, __nv_bfloat16* __restrict__ h,
    const float* __restrict__ w, __nv_bfloat16* __restrict__ y, float* __restrict__ xs, int width, float eps) {
#if __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;\n" ::: "memory");  // a dependent launch: the previous kernel's rows first
    asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
#endif
    const int64_t at = static_cast<int64_t>(blockIdx.x) * width;
    const int chunks = width / 8;
    float v[VEC_MOST][8], bv[VEC_MOST][8], wv[VEC_MOST][8];
    uint4 hp[VEC_MOST];
#pragma unroll
    for (int j = 0; j < VEC_MOST; ++j) { // every load issued before any is used
        const int c = threadIdx.x + j * VNT;
        if (c < chunks) {
            unpack8(reinterpret_cast<const uint4*>(o + at)[c], v[j]);
            load8f(wb + 8 * c, bv[j]);
            hp[j] = reinterpret_cast<const uint4*>(h + at)[c];
            load8f(w + 8 * c, wv[j]);
        }
    }
    float part = 0.f;
#pragma unroll
    for (int j = 0; j < VEC_MOST; ++j)
        if (threadIdx.x + j * VNT < chunks)
#pragma unroll
            for (int i = 0; i < 8; ++i) part = __fmaf_rn(v[j][i], v[j][i], part);
    const float inv_b = inv_rms_v(part, width, eps_b);
#pragma unroll
    for (int j = 0; j < VEC_MOST; ++j) {
        const int c = threadIdx.x + j * VNT;
        if (c < chunks) {
            float b[8], hv[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) b[i] = __fmul_rn(__fmul_rn(v[j][i], inv_b), bv[j][i]);
            unpack8(pack8(b), v[j]); // the branch as tf_rms_rows_bf16 stores it
            unpack8(hp[j], hv);
#pragma unroll
            for (int i = 0; i < 8; ++i) v[j][i] = __fadd_rn(v[j][i], hv[i]);
            hp[j] = pack8(v[j]);
            reinterpret_cast<uint4*>(h + at)[c] = hp[j];
            unpack8(hp[j], v[j]); // the norm reads h as stored
        }
    }
    part = 0.f;
#pragma unroll
    for (int j = 0; j < VEC_MOST; ++j)
        if (threadIdx.x + j * VNT < chunks)
#pragma unroll
            for (int i = 0; i < 8; ++i) part = __fmaf_rn(v[j][i], v[j][i], part);
    const float inv = inv_rms_v<true>(part, width, eps);
#pragma unroll
    for (int j = 0; j < VEC_MOST; ++j) {
        const int c = threadIdx.x + j * VNT;
        const bool live = c < chunks;
        float r[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) r[i] = __fmul_rn(__fmul_rn(v[j][i], inv), wv[j][i]);
        const uint4 yp = pack8(r);
        if (live) reinterpret_cast<uint4*>(y + at)[c] = yp;
        if (xs != nullptr && j * VNT < chunks) { // whole warps of whole groups: width % 64 == 0
            const float s = group_sum8(yp, live);
            if (live && (c & 7) == 0) xs[static_cast<int64_t>(blockIdx.x) * (width / 64) + c / 8] = s;
        }
    }
}
