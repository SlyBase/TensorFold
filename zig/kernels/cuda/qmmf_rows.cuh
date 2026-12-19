// End of qmmf.cu: the fitted row tiles qmmf_rows.zig loads (65 to 128 decode rows); same body, weights read once.
namespace tf_qmmf {
#define TF_QMMF_MANY_ROWS(NAME, BM, CLUSTER) \
extern "C" __global__ void __launch_bounds__(128) NAME( \
        const __nv_bfloat16* x, ManyParts parts, int M, int K, int SK, int ldx, int group) { \
    qmm_frag::grid_launch(); \
    qmmf_many_body<BM, CLUSTER, 2>(x, parts, M, K, SK, ldx, group); \
}
TF_QMMF_MANY_ROWS(tf_qmmf_many80, 80, false)
TF_QMMF_MANY_ROWS(tf_qmmf_many80c, 80, true)
TF_QMMF_MANY_ROWS(tf_qmmf_many96, 96, false)
TF_QMMF_MANY_ROWS(tf_qmmf_many96c, 96, true)
TF_QMMF_MANY_ROWS(tf_qmmf_many128, 128, false)
TF_QMMF_MANY_ROWS(tf_qmmf_many128c, 128, true)
#undef TF_QMMF_MANY_ROWS
template __global__ void qmmf_kernel<FP4, 80, 64, 1, 4, 2, false, false, false>(
    const __nv_bfloat16* __restrict__, const unsigned char* __restrict__, const uint8_t* __restrict__, float,
    void* __restrict__, float* __restrict__, int, int, int, int, int, int, int);
template __global__ void qmmf_kernel<FP4, 80, 64, 1, 4, 2, false, true, false>(
    const __nv_bfloat16* __restrict__, const unsigned char* __restrict__, const uint8_t* __restrict__, float,
    void* __restrict__, float* __restrict__, int, int, int, int, int, int, int);
template __global__ void qmmf_kernel<FP4, 96, 64, 1, 4, 2, false, false, false>(
    const __nv_bfloat16* __restrict__, const unsigned char* __restrict__, const uint8_t* __restrict__, float,
    void* __restrict__, float* __restrict__, int, int, int, int, int, int, int);
template __global__ void qmmf_kernel<FP4, 96, 64, 1, 4, 2, false, true, false>(
    const __nv_bfloat16* __restrict__, const unsigned char* __restrict__, const uint8_t* __restrict__, float,
    void* __restrict__, float* __restrict__, int, int, int, int, int, int, int);
template __global__ void qmmf_kernel<FP4, 128, 64, 1, 4, 2, false, false, false>(
    const __nv_bfloat16* __restrict__, const unsigned char* __restrict__, const uint8_t* __restrict__, float,
    void* __restrict__, float* __restrict__, int, int, int, int, int, int, int);
template __global__ void qmmf_kernel<FP4, 128, 64, 1, 4, 2, false, true, false>(
    const __nv_bfloat16* __restrict__, const unsigned char* __restrict__, const uint8_t* __restrict__, float,
    void* __restrict__, float* __restrict__, int, int, int, int, int, int, int);
}  // namespace tf_qmmf
