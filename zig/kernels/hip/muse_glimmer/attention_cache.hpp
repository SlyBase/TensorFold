// Muse Glimmer attention's cache formats: BF16, FP8 e4m3 or WHT-128 INT8 pages, their exact BF16 unpacking and the
// K page staging (with 8-bit per-key scales) the prefill and decode tiles read.
#pragma once

#include "muse_glimmer/attention_abi.hpp"

namespace mg_attn {

#if TF_DEVICE_WMMA_GFX12

// Per-key scales of an FP8 tile (k: scores, v: probabilities) for the lane's keys 16 b + 8 hi .. + 7; BF16 has none.
struct NoScale {
    static constexpr bool on = false;
};

// Cache element format: BF16, FP8 e4m3 (per-key f32 scale), or symmetric INT8 (per-key f32 scale).
enum class CacheFmt { Bf16, Fp8, I8 };

// Eight e4m3 bytes as bf16, exactly (3 mantissa bits fit in 7).
template <bool HI>
__device__ __forceinline__ unsigned fp8_pair(unsigned x) {
    const auto f = __builtin_amdgcn_cvt_pk_f32_fp8(static_cast<int>(x), HI);
    return __builtin_amdgcn_perm(__float_as_uint(f[1]), __float_as_uint(f[0]), 0x07060302u);
}
__device__ __forceinline__ u32x4 fp8x8(unsigned x, unsigned y) {
    return u32x4{fp8_pair<false>(x), fp8_pair<true>(x), fp8_pair<false>(y), fp8_pair<true>(y)};
}

// Eight signed int8 bytes as bf16, exactly (every integer in [-128, 127] is exact in bf16).
template <int S0, int S1>
__device__ __forceinline__ unsigned i8_pair(unsigned x) {
    const float a = static_cast<float>(static_cast<int8_t>(x >> S0));
    const float b = static_cast<float>(static_cast<int8_t>(x >> S1));
    return __builtin_amdgcn_perm(__float_as_uint(b), __float_as_uint(a), 0x07060302u);
}
__device__ __forceinline__ u32x4 i8x8(unsigned x, unsigned y) {
    return u32x4{i8_pair<0, 8>(x), i8_pair<16, 24>(x), i8_pair<0, 8>(y), i8_pair<16, 24>(y)};
}
template <CacheFmt C>
__device__ __forceinline__ u32x4 q8x8(unsigned x, unsigned y) {
    if constexpr (C == CacheFmt::I8) return i8x8(x, y);
    else return fp8x8(x, y);
}
// A fragment as read from a page: BF16 as is, 8-bit as its 8 bytes.
template <CacheFmt C>
__device__ __forceinline__ bf16x8 as_bf16(bf16x8 f) { return f; }
template <CacheFmt C>
__device__ __forceinline__ bf16x8 as_bf16(uint2 w) { return __builtin_bit_cast(bf16x8, q8x8<C>(w.x, w.y)); }

// A K page's 1024 16-byte pieces staged by T threads into LDS, in fragment order.
template <int T>
struct Stage {
    static constexpr int KC = 1024 / T;
    u32x4 rk[KC];
    __device__ __forceinline__ void fetch(const __bf16* kpool, long long base) {
        const u32x4* kp = reinterpret_cast<const u32x4*>(kpool + base);
#pragma unroll
        for (int i = 0; i < KC; ++i) rk[i] = kp[threadIdx.x + i * T];
    }
    __device__ __forceinline__ void stash(u32x4* sK) const {
#pragma unroll
        for (int i = 0; i < KC; ++i) sK[threadIdx.x + i * T] = rk[i];
    }
};

// An 8-bit K page (512 16-byte pieces, two lanes each) staged as the BF16 tile, and the page's 128 key scales as sS[k 64 | v 64].
template <int T, CacheFmt C>
struct Stage8 {
    static constexpr int KC = (512 + T - 1) / T;
    u32x4 rk[KC], rs;
    __device__ __forceinline__ void fetch(const __bf16* kpool, const float* ks, const float* vs, long long base) {
        const u32x4* kp = reinterpret_cast<const u32x4*>(reinterpret_cast<const uint8_t*>(kpool) + base);
#pragma unroll
        for (int i = 0; i < KC; ++i)
            if (KC * T == 512 || threadIdx.x + i * T < 512) rk[i] = kp[threadIdx.x + i * T];
        const int e = threadIdx.x & 31;
        if (threadIdx.x < 32) rs = reinterpret_cast<const u32x4*>((e < 16 ? ks : vs) + base / kD)[e & 15];
    }
    __device__ __forceinline__ void stash(u32x4* sK, u32x4* sS) const {
#pragma unroll
        for (int i = 0; i < KC; ++i) {
            const int e = threadIdx.x + i * T;
            if (KC * T != 512 && e >= 512) continue;
            sK[2 * e] = q8x8<C>(rk[i].x, rk[i].y);
            sK[2 * e + 1] = q8x8<C>(rk[i].z, rk[i].w);
        }
        if (threadIdx.x < 32) sS[threadIdx.x] = rs;
    }
};

// Scales of the lane's keys from a staged sS, or straight from the pool's scale arrays.
struct LdsScale {
    static constexpr bool on = true;
    const float* s;
    __device__ __forceinline__ f32x8 k(int b) const { return *reinterpret_cast<const f32x8*>(s + 16 * b + 8 * ((threadIdx.x & 31) >> 4)); }
    __device__ __forceinline__ f32x8 v(int b) const { return *reinterpret_cast<const f32x8*>(s + 64 + 16 * b + 8 * ((threadIdx.x & 31) >> 4)); }
};
struct PoolScale {
    static constexpr bool on = true;
    const float* ks;
    const float* vs;
    __device__ __forceinline__ f32x8 k(int b) const { return *reinterpret_cast<const f32x8*>(ks + 16 * b + 8 * ((threadIdx.x & 31) >> 4)); }
    __device__ __forceinline__ f32x8 v(int b) const { return *reinterpret_cast<const f32x8*>(vs + 16 * b + 8 * ((threadIdx.x & 31) >> 4)); }
};

template <CacheFmt C, int T>
struct StageOf {
    using type = Stage8<T, C>;
};
template <int T>
struct StageOf<CacheFmt::Bf16, T> {
    using type = Stage<T>;
};

// Fetch / stash the K page at base for either cache; 8-bit also stages the scales.
template <CacheFmt C, class St, class A>
__device__ __forceinline__ void fetch_tile(St& st, const A& a, long long base) {
    if constexpr (C != CacheFmt::Bf16) st.fetch(a.kpool, a.kscale, a.vscale, base);
    else st.fetch(a.kpool, base);
}
template <CacheFmt C, class St>
__device__ __forceinline__ void stash_tile(const St& st, u32x4* sK, u32x4* sS) {
    if constexpr (C != CacheFmt::Bf16) st.stash(sK, sS);
    else st.stash(sK);
}

// Fragment f of the page at base, straight from the pool, as read (see as_bf16).
template <CacheFmt C>
__device__ __forceinline__ auto page_frag(const __bf16* pool, long long base, int f) {
    const int lane = threadIdx.x & 31;
    if constexpr (C != CacheFmt::Bf16) return *reinterpret_cast<const uint2*>(reinterpret_cast<const uint8_t*>(pool) + base + (f * 32 + lane) * 8);
    else return *reinterpret_cast<const bf16x8*>(pool + base + (f * 32 + lane) * 8);
}

#endif

}  // namespace mg_attn
