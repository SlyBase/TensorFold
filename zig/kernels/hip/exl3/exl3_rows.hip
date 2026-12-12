// EXL3 multi-row decode projections: each weight tile decoded once a launch, every row summed as it is alone.

#include "exl3/dense.hpp"
#include "exl3/mm_rows.hpp"

#define TF_EXL3_MM_ROWS(K2_, MT_)                                                                                      \
    extern "C" __global__ void __launch_bounds__(256)                                                                  \
        tf_exl3_mm_rows_k##K2_##_w4_t##MT_(const tf_exl3::Exl3MmArgs a) {                                              \
        tf_exl3::mm_rows_body<K2_, 4, MT_>(a, blockIdx.x);                                                             \
    }
TF_EXL3_MM_ROWS(10, 1)
TF_EXL3_MM_ROWS(10, 2)
TF_EXL3_MM_ROWS(10, 4)
TF_EXL3_MM_ROWS(10, 8)
TF_EXL3_MM_ROWS(12, 1)
TF_EXL3_MM_ROWS(12, 2)
TF_EXL3_MM_ROWS(12, 4)
TF_EXL3_MM_ROWS(12, 8)
TF_EXL3_MM_ROWS(16, 1)
TF_EXL3_MM_ROWS(16, 2)
TF_EXL3_MM_ROWS(16, 4)
TF_EXL3_MM_ROWS(16, 8)
#undef TF_EXL3_MM_ROWS

// dense_rot_sk_m16's 4x2 waves and per-row dot2 chains on a 32-row tile: rows x K slice must fit its 16 x 1024 LDS.
extern "C" __global__ void __launch_bounds__(256)
tf_exl3_dense_rot_sk_k16_m32(const void* x, int x_kind, const __half* suh, const uint32_t* T, long long stride_k,
                             long long stride_nb, const __half* svh, void* y, float* z, unsigned int* flags, int y_kind,
                             int M, int K, int N, int SK) {
    __shared__ tf_exl3::M16Smem<true, 8, 2> sm;
    __shared__ int is_last;
    tf_exl3::dense_512_m16_tile<16, 4, 2, true, true, false, 32>(sm, is_last, x, x_kind, suh, T, stride_k, stride_nb, svh, y,
                                                                 z, flags, y_kind, M, K, N, blockIdx.x, blockIdx.y, SK);
}
