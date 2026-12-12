// EXL3-INT8 (mul24 0x00DCD12D, RDNA4 WMMA) gfx1201 kernels; credit kusuriya-labs & powderluv/plasm.

#include "exl3/exl3_w4a8_common.hpp"
#include "exl3/exl3_dense_body.hpp"
#include "exl3/mm16_gdn_helpers.hpp"

namespace {

using namespace tf::exl3;

constexpr uint32_t kMul24Const = 0x00DCD12Du;

// Signed int8 byte from 16-bit trellis state s: (bytesum(s * 0x00DCD12D) + 515) >> 2 == (int8)((bytesum - 509) >> 2).
__device__ __forceinline__ uint32_t mul24_i8_byte(uint32_t s) {
    const uint32_t p = __umul24(s, kMul24Const);
    return __builtin_amdgcn_sad_u8(p, 0u, 515u) >> 2;
}

__device__ __forceinline__ uint32_t pack4_mul24_i8(uint32_t s0, uint32_t s1, uint32_t s2, uint32_t s3) {
    const uint32_t q0 = mul24_i8_byte(s0);
    const uint32_t q1 = mul24_i8_byte(s1);
    const uint32_t q2 = mul24_i8_byte(s2);
    const uint32_t q3 = mul24_i8_byte(s3);
    const uint32_t p01 = __builtin_amdgcn_perm(q1, q0, 0x00000400u);
    const uint32_t p23 = __builtin_amdgcn_perm(q3, q2, 0x00000400u);
    return __builtin_amdgcn_perm(p23, p01, 0x05040100u);
}

// Direct K=4 (K2=8) decode from lane's 2 words (w0 = tw[(lane-1)&31], w1 = tw[lane]) into signed i8 WMMA B-frag.
__device__ __forceinline__ i32x2 decode_mul24_i8_k8_words(uint32_t w0, uint32_t w1) {
    const uint32_t a0 = __builtin_amdgcn_alignbit(w0, w1, 12);
    const uint32_t a1 = __builtin_amdgcn_alignbit(w0, w1, 4);
    const int q0 = static_cast<int>(pack4_mul24_i8(
        a0 >> 16,
        __builtin_amdgcn_ubfe(a0, 12, 16),
        a1 >> 16,
        w1 >> 16));
    const int q1 = static_cast<int>(pack4_mul24_i8(
        __builtin_amdgcn_ubfe(w1, 12, 16),
        __builtin_amdgcn_ubfe(w1, 8, 16),
        __builtin_amdgcn_ubfe(w1, 4, 16),
        w1 & 0xFFFFu));
    return i32x2{q0, q1};
}

// Register-only K=6 (K2=12) decode from lo=tw[lane], hi=tw[32+(lane&15)] via unconditional shfl (0 LDS, 0 barrier).
__device__ __forceinline__ i32x2 decode_mul24_i8_k12_words(uint32_t lo, uint32_t hi, int lane) {
    const int m = lane >> 1;
    const int odd = lane & 1;
    const int i0 = odd ? (3 * m + 1) : (lane == 0 ? 47 : (3 * m - 1));
    const int i1 = (i0 == 47) ? 0 : (i0 + 1);
    const int i2 = (i1 == 47) ? 0 : (i1 + 1);
    const uint32_t a0 = __shfl(lo, i0 & 31, 32), b0 = __shfl(hi, i0 & 15, 32);
    const uint32_t a1 = __shfl(lo, i1 & 31, 32), b1 = __shfl(hi, i1 & 15, 32);
    const uint32_t a2 = __shfl(lo, i2 & 31, 32), b2 = __shfl(hi, i2 & 15, 32);
    const uint32_t u0 = (i0 < 32) ? a0 : b0;
    const uint32_t u1 = (i1 < 32) ? a1 : b1;
    const uint32_t u2 = (i2 < 32) ? a2 : b2;
    const uint32_t sh = odd ? 26u : 10u;
    const uint32_t v34 = __builtin_amdgcn_alignbit(u0, u1, sh);
    const uint32_t v35 = __builtin_amdgcn_alignbit(u1, u2, sh);
    const uint32_t v36 = __builtin_amdgcn_alignbit(v34, v35, 14u);
    const int q0 = static_cast<int>(pack4_mul24_i8(
        v34 >> 16,
        __builtin_amdgcn_ubfe(v34, 10, 16),
        __builtin_amdgcn_ubfe(v34, 4, 16),
        v36 >> 16));
    const int q1 = static_cast<int>(pack4_mul24_i8(
        __builtin_amdgcn_ubfe(v36, 10, 16),
        __builtin_amdgcn_ubfe(v36, 4, 16),
        __builtin_amdgcn_ubfe(v35, 12, 16),
        __builtin_amdgcn_ubfe(v35, 6, 16)));
    return i32x2{q0, q1};
}

// Decode a 16x16 EXL3-INT8 tile at `tw` (K2 in {8, 12}) directly into lane's signed i8 WMMA B-frag.
template <int K2>
__device__ __forceinline__ i32x2 decode_mul24_i8(const uint32_t* tw, int lane) {
    if constexpr (K2 == 8) {
        return decode_mul24_i8_k8_words(tw[(lane - 1) & 31], tw[lane]);
    } else {
        static_assert(K2 == 12, "EXL3-INT8 supports K2=8 (4bpw) and K2=12 (6bpw)");
        const int m = lane >> 1;
        const int odd = lane & 1;
        const int i0 = odd ? (3 * m + 1) : (lane == 0 ? 47 : (3 * m - 1));
        const int i1 = (i0 == 47) ? 0 : (i0 + 1);
        const int i2 = (i1 == 47) ? 0 : (i1 + 1);
        const uint32_t sh = odd ? 26u : 10u;
        const uint32_t u0 = tw[i0];
        const uint32_t u1 = tw[i1];
        const uint32_t u2 = tw[i2];
        const uint32_t v34 = __builtin_amdgcn_alignbit(u0, u1, sh);
        const uint32_t v35 = __builtin_amdgcn_alignbit(u1, u2, sh);
        const uint32_t v36 = __builtin_amdgcn_alignbit(v34, v35, 14u);
        const int q0 = static_cast<int>(pack4_mul24_i8(
            v34 >> 16,
            __builtin_amdgcn_ubfe(v34, 10, 16),
            __builtin_amdgcn_ubfe(v34, 4, 16),
            v36 >> 16));
        const int q1 = static_cast<int>(pack4_mul24_i8(
            __builtin_amdgcn_ubfe(v36, 10, 16),
            __builtin_amdgcn_ubfe(v36, 4, 16),
            __builtin_amdgcn_ubfe(v35, 12, 16),
            __builtin_amdgcn_ubfe(v35, 6, 16)));
        return i32x2{q0, q1};
    }
}

__device__ __forceinline__ f16x8 i8_frag_to_f16(i32x2 q) {
    f16x8 out;
    const uint32_t u0 = static_cast<uint32_t>(q[0]);
    const uint32_t u1 = static_cast<uint32_t>(q[1]);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int8_t b0 = static_cast<int8_t>((u0 >> (8 * j)) & 0xFFu);
        const int8_t b1 = static_cast<int8_t>((u1 >> (8 * j)) & 0xFFu);
        out[j] = static_cast<_Float16>(static_cast<float>(b0) * kW8Scale);
        out[j + 4] = static_cast<_Float16>(static_cast<float>(b1) * kW8Scale);
    }
    return out;
}

// Exact FP16 B-frag from EXL3-INT8 tile: q * kW8Scale (exact grid step 4 * 887 / 131072).
template <int K2>
__device__ __forceinline__ f16x8 decode_mul24_f16(const uint32_t* tw, int lane) {
    return i8_frag_to_f16(decode_mul24_i8<K2>(tw, lane));
}

__device__ __forceinline__ float silu_f32(float g, float u, float limit) {
    if (limit > 0.f) {
        g = fminf(g, limit);
        u = fminf(fmaxf(u, -limit), limit);
    }
    return (g / (1.f + expf(-g))) * u;
}

template <int I, int N, typename Fn>
__device__ __forceinline__ void static_for(Fn&& fn) {
    if constexpr (I < N) {
        fn.template operator()<I>();
        static_for<I + 1, N>(fn);
    }
}

__device__ __forceinline__ float swiglu_act(float g, float u, float limit, int act_mode) {
    if (act_mode == 0) {
        g = bf16r(g);
        u = bf16r(u);
        return silu_f32(g, u, limit);
    }
    const float v = silu_f32(g, u, limit);
    return (act_mode == 2) ? bf16r(v) : v;
}

#include "exl3/exl3_mul24_f16.hpp"
#include "exl3/exl3_mul24_i8.hpp"
#include "exl3/exl3_mul24_mm16.hpp"
#include "exl3/exl3_mul24_dec.hpp"
#include "exl3/exl3_mul24_group.hpp"
#include "exl3/exl3_mul24_gdn.hpp"

}  // namespace

// Extern C kernel entry points (25 gfx1201 kernels, 0 spills, 0 scratch).
extern "C" __global__ void __launch_bounds__(256) tf_exl3_m24_dense_f16_k8(const Exl3M24DenseF16Args a) {
    m24_dense_f16_body<8>(a);
}
extern "C" __global__ void __launch_bounds__(256) tf_exl3_m24_dense_f16_k12(const Exl3M24DenseF16Args a) {
    m24_dense_f16_body<12>(a);
}
extern "C" __global__ void __launch_bounds__(256) tf_exl3_m24_moe_gu_f16_k8(const Exl3M24MoeGuF16Args a) {
    m24_moe_gu_f16_body<8>(a);
}
extern "C" __global__ void __launch_bounds__(256) tf_exl3_m24_moe_gu_f16_k12(const Exl3M24MoeGuF16Args a) {
    m24_moe_gu_f16_body<12>(a);
}
extern "C" __global__ void __launch_bounds__(256) tf_exl3_m24_moe_dn_f16_k8(const Exl3M24MoeDnF16Args a) {
    m24_moe_dn_f16_body<8>(a);
}
extern "C" __global__ void __launch_bounds__(256) tf_exl3_m24_moe_dn_f16_k12(const Exl3M24MoeDnF16Args a) {
    m24_moe_dn_f16_body<12>(a);
}
extern "C" __global__ void __launch_bounds__(256) tf_exl3_m24_dense_i8_k8(const Exl3W4A8DenseArgs a) {
    m24_dense_i8_body<8>(a);
}
extern "C" __global__ void __launch_bounds__(256) tf_exl3_m24_dense_i8_k12(const Exl3W4A8DenseArgs a) {
    m24_dense_i8_body<12>(a);
}
extern "C" __global__ void __launch_bounds__(512) tf_exl3_m24_moe_gu_i8_k8(const Exl3W4A8MoeGateUpArgs a) {
    m24_moe_gu_i8_body<8>(a);
}
extern "C" __global__ void __launch_bounds__(512) tf_exl3_m24_moe_gu_i8_k12(const Exl3W4A8MoeGateUpArgs a) {
    m24_moe_gu_i8_body<12>(a);
}
extern "C" __global__ void __launch_bounds__(256) tf_exl3_m24_moe_dn_i8_k8(const Exl3W4A8MoeDownArgs a) {
    m24_moe_dn_i8_body<8>(a);
}
extern "C" __global__ void __launch_bounds__(256) tf_exl3_m24_moe_dn_i8_k12(const Exl3W4A8MoeDownArgs a) {
    m24_moe_dn_i8_body<12>(a);
}
extern "C" __global__ void __launch_bounds__(256) tf_exl3_m24_mm16_f16_k8(const Exl3M24MmArgs a) {
    m24_mm16_f16_body<8>(a, blockIdx.x);
}
extern "C" __global__ void __launch_bounds__(256) tf_exl3_m24_mm16_f16_k12(const Exl3M24MmArgs a) {
    m24_mm16_f16_body<12>(a, blockIdx.x);
}
extern "C" __global__ void __launch_bounds__(256) tf_exl3_m24_mm16_f16_group(const Exl3M24GroupArgs a) {
    m24_mm16_f16_group_body(a);
}
extern "C" __global__ void __launch_bounds__(256) tf_exl3_m24_mm16_list_k8(const Exl3M24MmArgs a, const int* list) {
    const int nb = list[blockIdx.x];
    if (nb >= 0) m24_mm16_f16_body<8>(a, nb);
}
extern "C" __global__ void __launch_bounds__(256) tf_exl3_m24_mm16_list_k12(const Exl3M24MmArgs a, const int* list) {
    const int nb = list[blockIdx.x];
    if (nb >= 0) m24_mm16_f16_body<12>(a, nb);
}
extern "C" __global__ void __launch_bounds__(256) tf_exl3_m24_dec_i8_k8(const Exl3M24MmArgs a) {
    m24_dec_i8_body<8>(a, blockIdx.x);
}
extern "C" __global__ void __launch_bounds__(256) tf_exl3_m24_dec_i8_k12(const Exl3M24MmArgs a) {
    m24_dec_i8_body<12>(a, blockIdx.x);
}
extern "C" __global__ void __launch_bounds__(256) tf_exl3_m24_dec_i8_group_k8(const Exl3M24GroupArgs a) {
    m24_dec_i8_group_body<8>(a);
}
extern "C" __global__ void __launch_bounds__(256) tf_exl3_m24_dec_i8_group_k12(const Exl3M24GroupArgs a) {
    m24_dec_i8_group_body<12>(a);
}
extern "C" __global__ void __launch_bounds__(256) tf_exl3_m24_dec_i8_gnorm_k8(const Exl3M24GnormArgs a) {
    m24_dec_i8_gnorm_body<8>(a);
}
extern "C" __global__ void __launch_bounds__(256) tf_exl3_m24_dec_i8_gnorm_k12(const Exl3M24GnormArgs a) {
    m24_dec_i8_gnorm_body<12>(a);
}
extern "C" __global__ void __launch_bounds__(256) tf_exl3_m24_moe_dec_gu_i8_k8(const Exl3M24MoeDecGuArgs a) {
    m24_moe_dec_gu_i8_body<8>(a);
}
extern "C" __global__ void __launch_bounds__(256) tf_exl3_m24_moe_dec_gu_i8_k12(const Exl3M24MoeDecGuArgs a) {
    m24_moe_dec_gu_i8_body<12>(a);
}
extern "C" __global__ void __launch_bounds__(256) tf_exl3_m24_moe_dec_gu_i8_mix(const Exl3M24MoeDecGuArgs a) {
    m24_moe_dec_gu_i8_body<0>(a);
}
extern "C" __global__ void __launch_bounds__(256) tf_exl3_m24_moe_dec_dn_i8_k8(const Exl3M24MoeDecDnArgs a) {
    m24_moe_dec_dn_i8_body<8>(a);
}
extern "C" __global__ void __launch_bounds__(256) tf_exl3_m24_moe_dec_dn_i8_k12(const Exl3M24MoeDecDnArgs a) {
    m24_moe_dec_dn_i8_body<12>(a);
}
extern "C" __global__ void __launch_bounds__(256) tf_exl3_m24_moe_dec_dn_i8_mix(const Exl3M24MoeDecDnArgs a) {
    m24_moe_dec_dn_i8_body<0>(a);
}
extern "C" __global__ void __launch_bounds__(256) tf_exl3_m24_dec_i8_gdn_k8(const tf_exl3::Exl3MmGdnArgs a) {
    m24_dec_i8_gdn_body<8, false>(a, blockIdx.x, blockIdx.y);
}
extern "C" __global__ void __launch_bounds__(256) tf_exl3_m24_dec_i8_gdn_k8_f16(const tf_exl3::Exl3MmGdnArgs a) {
    m24_dec_i8_gdn_body<8, true>(a, blockIdx.x, blockIdx.y);
}
extern "C" __global__ void __launch_bounds__(256) tf_exl3_m24_dec_i8_gdn_k12(const tf_exl3::Exl3MmGdnArgs a) {
    m24_dec_i8_gdn_body<12, false>(a, blockIdx.x, blockIdx.y);
}
extern "C" __global__ void __launch_bounds__(256) tf_exl3_m24_dec_i8_gdn_k12_f16(const tf_exl3::Exl3MmGdnArgs a) {
    m24_dec_i8_gdn_body<12, true>(a, blockIdx.x, blockIdx.y);
}
