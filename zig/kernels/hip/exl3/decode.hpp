#pragma once

// Zero-LDS native-order EXL3 tile decoding (mul1 codebook, 2 to 8 bpw) and 128-point FWHT for HIP wave32.

#include "common/arch.hpp"
#include "ops/common.hpp"

namespace tf_exl3 {

typedef _Float16 h2 __attribute__((ext_vector_type(2)));
typedef _Float16 f16x8 __attribute__((ext_vector_type(8)));
typedef uint32_t u32x2 __attribute__((ext_vector_type(2)));
typedef uint32_t u32x4 __attribute__((ext_vector_type(4)));
typedef float f32x8 __attribute__((__vector_size__(8 * sizeof(float))));

constexpr float kHadScale = 0.08838834764831845f;  // 1 / sqrt(128), CUDA's HAD_SCALE

// An fp32 value the compiler cannot fold into the next conversion (fp16(a * b) would otherwise round once, not twice).
__device__ __forceinline__ float opaque(float x) {
    asm volatile("" : "+v"(x));
    return x;
}

// A pointer in the global address space, so its loads are not flat loads that an LDS wait would also wait for.
template <typename T>
__device__ __forceinline__ const __attribute__((address_space(1))) T* gl(const T* p) {
    return (const __attribute__((address_space(1))) T*)p;
}

// Local-only workgroup barrier: orders LDS while keeping VMEM loads in flight and L0 intact.
__device__ __forceinline__ void lds_barrier() {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}

// Vectorized 4-element load from fp32 (0), fp16 (1), or bf16 (2), bit-identical to 4x scalar load().
__device__ __forceinline__ void load4_x(const void* p, int kind, long long i, float (&v)[4]) {
    if (kind == 2) {
        const u32x2 u = *gl(reinterpret_cast<const u32x2*>(static_cast<const uint16_t*>(p) + i));
        const uint32_t u0 = u.x, u1 = u.y;
        v[0] = __uint_as_float((u0 & 0xffffu) << 16);
        v[1] = __uint_as_float(u0 & 0xffff0000u);
        v[2] = __uint_as_float((u1 & 0xffffu) << 16);
        v[3] = __uint_as_float(u1 & 0xffff0000u);
    } else if (kind == 1) {
        const u32x2 u = *gl(reinterpret_cast<const u32x2*>(static_cast<const __half*>(p) + i));
        const uint32_t u0 = u.x, u1 = u.y;
        const float2 f0 = __half22float2(__builtin_bit_cast(__half2, u0));
        const float2 f1 = __half22float2(__builtin_bit_cast(__half2, u1));
        v[0] = f0.x;
        v[1] = f0.y;
        v[2] = f1.x;
        v[3] = f1.y;
    } else {
        const float4 u = *gl(reinterpret_cast<const float4*>(static_cast<const float*>(p) + i));
        v[0] = u.x;
        v[1] = u.y;
        v[2] = u.z;
        v[3] = u.w;
    }
}

// Vectorized 4-element fp16 load (for suh / svh scale vectors).
__device__ __forceinline__ void load4_h(const __half* p, long long i, float (&v)[4]) {
    const u32x2 u = *gl(reinterpret_cast<const u32x2*>(p + i));
    const uint32_t u0 = u.x, u1 = u.y;
    const float2 f0 = __half22float2(__builtin_bit_cast(__half2, u0));
    const float2 f1 = __half22float2(__builtin_bit_cast(__half2, u1));
    v[0] = f0.x;
    v[1] = f0.y;
    v[2] = f1.x;
    v[3] = f1.y;
}

// Vectorized 4-element fp16 store after opaque double-rounding (matches rot_in's exact bits).
__device__ __forceinline__ void store4_h(__half* p, long long i, const float (&v)[4]) {
    const __half2 h0 = __halves2half2(__float2half_rn(opaque(v[0])), __float2half_rn(opaque(v[1])));
    const __half2 h1 = __halves2half2(__float2half_rn(opaque(v[2])), __float2half_rn(opaque(v[3])));
    const u32x2 out = {__builtin_bit_cast(uint32_t, h0), __builtin_bit_cast(uint32_t, h1)};
    *reinterpret_cast<u32x2*>(p + i) = out;
}

// Vectorized 4-element output store in fp32 (0), fp16 (1), or bf16 (2), bit-identical to 4x scalar store().
__device__ __forceinline__ void store4_y(void* p, int kind, long long i, const float (&v)[4]) {
    if (kind == 2) {
        const uint32_t lo = static_cast<uint32_t>(float_to_bf16(v[0])) |
                            (static_cast<uint32_t>(float_to_bf16(v[1])) << 16);
        const uint32_t hi = static_cast<uint32_t>(float_to_bf16(v[2])) |
                            (static_cast<uint32_t>(float_to_bf16(v[3])) << 16);
        *reinterpret_cast<u32x2*>(static_cast<uint16_t*>(p) + i) = u32x2{lo, hi};
    } else if (kind == 0) {
        *reinterpret_cast<float4*>(static_cast<float*>(p) + i) = make_float4(v[0], v[1], v[2], v[3]);
    } else {
        const __half2 h0 = __halves2half2(__float2half_rn(v[0]), __float2half_rn(v[1]));
        const __half2 h1 = __halves2half2(__float2half_rn(v[2]), __float2half_rn(v[3]));
        *reinterpret_cast<u32x2*>(static_cast<__half*>(p) + i) =
            u32x2{__builtin_bit_cast(uint32_t, h0), __builtin_bit_cast(uint32_t, h1)};
    }
}

// The unscaled 128-point Walsh-Hadamard transform, 4 values a lane (4 lane + j), in CUDA's fwht128 butterfly order.
// On gfx11/gfx12 uses 1-cycle VALU DPP/permlane instructions (0 ds_bpermute / 0 s_wait_dscnt, bit-exact).
__device__ __forceinline__ void fwht128(float (&v)[4], int lane) {
    const float a = v[0] + v[1], b = v[0] - v[1], c = v[2] + v[3], d = v[2] - v[3];
    v[0] = a + c;
    v[1] = b + d;
    v[2] = a - c;
    v[3] = b - d;
#if defined(__GFX11__) || defined(__GFX12__)
    auto bfly = [&](int mask, auto xchg) {
        const bool neg = (lane & mask) != 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float o = __uint_as_float(xchg(__float_as_uint(v[j])));
            v[j] = neg ? (o - v[j]) : (v[j] + o);
        }
    };
    bfly(1, [](uint32_t u) { return static_cast<uint32_t>(__builtin_amdgcn_mov_dpp(u, 0xb1, 0xf, 0xf, true)); });
    bfly(2, [](uint32_t u) { return static_cast<uint32_t>(__builtin_amdgcn_mov_dpp(u, 0x4e, 0xf, 0xf, true)); });
    bfly(4, [](uint32_t u) {
        return static_cast<uint32_t>(__builtin_amdgcn_permlane16(u, u, 0x32107654u, 0xba98fedcu, false, false));
    });
    bfly(8, [](uint32_t u) {
        return static_cast<uint32_t>(__builtin_amdgcn_permlane16(u, u, 0xfedcba98u, 0x76543210u, false, false));
    });
    bfly(16, [](uint32_t u) {
        return static_cast<uint32_t>(__builtin_amdgcn_permlanex16(u, u, 0x76543210u, 0xfedcba98u, false, false));
    });
#else
#pragma unroll
    for (int m = 1; m < 32; m <<= 1) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float o = __shfl_xor(v[j], m, 32);
            v[j] = (lane & m) ? o - v[j] : v[j] + o;
        }
    }
#endif
}

// Two consecutive mul1 codebook values from the 32 stream bits at the first window: fp16(0x6400 + bytesum(s * MUL1)).
template <int D>
__device__ __forceinline__ uint32_t decode_pair(uint32_t u) {
    const uint32_t w0 = u >> 16;
    const uint32_t w1 = __builtin_amdgcn_ubfe(u, 16 - D, 16);
    const uint32_t s0 = __builtin_amdgcn_sad_u8(w0 * 0x83DCD12Du, 0u, 0x64006400u);
    const uint32_t s = __builtin_amdgcn_sad_hi_u8(w1 * 0x83DCD12Du, 0u, s0);
    h2 hv = __builtin_bit_cast(h2, s);
    hv = __builtin_elementwise_fma(hv, __builtin_bit_cast(h2, 0x1eee1eeeu), __builtin_bit_cast(h2, 0xc931c931u));
    return __builtin_bit_cast(uint32_t, hv);
}

__device__ __forceinline__ float dot2(uint32_t a, uint32_t b, float c) {
    return __builtin_amdgcn_fdot2(__builtin_bit_cast(h2, a), __builtin_bit_cast(h2, b), c, false);
}

// Reduce two column accumulators across the 4 lanes that share a column (lane & 3 == 0..3).
__device__ __forceinline__ void k_reduce4(float& a0, float& a1) {
#if defined(__GFX11__) || defined(__GFX12__)
    a0 += __uint_as_float(static_cast<uint32_t>(__builtin_amdgcn_mov_dpp(__float_as_uint(a0), 0xb1, 0xf, 0xf, true)));
    a0 += __uint_as_float(static_cast<uint32_t>(__builtin_amdgcn_mov_dpp(__float_as_uint(a0), 0x4e, 0xf, 0xf, true)));
    a1 += __uint_as_float(static_cast<uint32_t>(__builtin_amdgcn_mov_dpp(__float_as_uint(a1), 0xb1, 0xf, 0xf, true)));
    a1 += __uint_as_float(static_cast<uint32_t>(__builtin_amdgcn_mov_dpp(__float_as_uint(a1), 0x4e, 0xf, 0xf, true)));
#else
    a0 += __shfl_xor(a0, 1, 32);
    a0 += __shfl_xor(a0, 2, 32);
    a1 += __shfl_xor(a1, 1, 32);
    a1 += __shfl_xor(a1, 2, 32);
#endif
}

// Coalesced, zero-LDS raw 16x16 EXL3 tile words held in registers for double-buffered streaming.
// In EXL3's bitstream order, lane l (0..31) decodes 8 values into 4 fp16 pairs:
//   p[0]: rows 2*(l&3),   +1 at col (l>>2)
//   p[1]: rows 2*(l&3)+8, +9 at col (l>>2)
//   p[2]: rows 2*(l&3),   +1 at col (l>>2)+8
//   p[3]: rows 2*(l&3)+8, +9 at col (l>>2)+8
template <int K2>
struct RawTile;

// K2 = 4 (2 bpw): TW = 16 u32 words = 64 bytes.
template <>
struct RawTile<4> {
    uint32_t a;
    __device__ __forceinline__ void fetch(const uint32_t* tile, int lane) {
        a = lane < 16 ? __builtin_nontemporal_load(gl(tile) + lane) : 0u;
    }
    __device__ __forceinline__ void decode(int lane, uint32_t (&p)[4]) const {
        const int first = (16 * lane + 498) & 511;
        const int i0 = first >> 5;
        const int i1 = (i0 + 1) & 15;
        const int sh = 32 - (first & 31);  // 14 or 30 (never 0 or 32)
        const uint32_t w0 = __shfl(a, i0, 32);
        const uint32_t w1 = __shfl(a, i1, 32);
        const uint32_t hi = __builtin_amdgcn_alignbit(w0, w1, sh);
        p[0] = decode_pair<2>(hi);
        p[1] = decode_pair<2>(hi << 4);
        p[2] = decode_pair<2>(hi << 8);
        p[3] = decode_pair<2>(hi << 12);
    }
};

// K2 = 6 (3 bpw): TW = 24 u32 words = 96 bytes.
template <>
struct RawTile<6> {
    uint32_t a;
    __device__ __forceinline__ void fetch(const uint32_t* tile, int lane) {
        a = lane < 24 ? __builtin_nontemporal_load(gl(tile) + lane) : 0u;
    }
    __device__ __forceinline__ void decode(int lane, uint32_t (&p)[4]) const {
        const int first = (24 * lane + 755) % 768;
        const int i0 = first >> 5;
        const int i1 = i0 == 23 ? 0 : i0 + 1;
        const int off = first & 31;  // 3, 11, 19, or 27
        const uint32_t w0 = __shfl(a, i0, 32);
        const uint32_t w1 = __shfl(a, i1, 32);
        const uint32_t hi = __builtin_amdgcn_alignbit(w0, w1, 32 - off);
        const uint32_t mid = w1 << off;
        p[0] = decode_pair<3>(hi);
        p[1] = decode_pair<3>(hi << 6);
        p[2] = decode_pair<3>(hi << 12);
        p[3] = decode_pair<3>(__builtin_amdgcn_alignbit(hi, mid, 14));
    }
};

// K2 = 8 (4 bpw): TW = 32 u32 words = 128 bytes (1 u32/lane + 1 shfl, constant shift).
template <>
struct RawTile<8> {
    uint32_t w1;
    __device__ __forceinline__ void fetch(const uint32_t* tile, int lane) {
        w1 = __builtin_nontemporal_load(gl(tile) + lane);
    }
    __device__ __forceinline__ void decode(int lane, uint32_t (&p)[4]) const {
        const uint32_t w0 = __shfl(w1, (lane + 31) & 31, 32);
        p[0] = decode_pair<4>(__builtin_amdgcn_alignbit(w0, w1, 12));
        p[1] = decode_pair<4>(__builtin_amdgcn_alignbit(w0, w1, 4));
        p[2] = decode_pair<4>(w1 << 4);
        p[3] = decode_pair<4>(w1 << 12);
    }
};

// K2 = 10 (5 bpw): TW = 40 u32 words = 160 bytes (direct L1-cached per-lane 3 words, zero ds_bpermute).
template <>
struct RawTile<10> {
    uint32_t w0, w1, w2;
    __device__ __forceinline__ void fetch(const uint32_t* tile, int lane) {
        const int first = (40 * lane + 1269) % 1280;
        const int i0 = first >> 5;
        const int i1 = i0 == 39 ? 0 : i0 + 1;
        const int i2 = i1 == 39 ? 0 : i1 + 1;
        w0 = gl(tile)[i0];
        w1 = gl(tile)[i1];
        w2 = gl(tile)[i2];
    }
    __device__ __forceinline__ void decode(int lane, uint32_t (&p)[4]) const {
        const int first = (40 * lane + 1269) % 1280;
        const int sh = 32 - (first & 31);
        const uint32_t hi = __builtin_amdgcn_alignbit(w0, w1, sh);
        const uint32_t mid = __builtin_amdgcn_alignbit(w1, w2, sh);
        p[0] = decode_pair<5>(hi);
        p[1] = decode_pair<5>(hi << 10);
        p[2] = decode_pair<5>(__builtin_amdgcn_alignbit(hi, mid, 12));
        p[3] = decode_pair<5>(__builtin_amdgcn_alignbit(hi, mid, 2));
    }
};

// K2 = 12 (6 bpw): TW = 48 u32 words = 192 bytes (1 coalesced nontemporal u32x2/lane for lanes 0..23, 0 overfetch).
template <>
struct RawTile<12> {
    u32x2 pr;
    __device__ __forceinline__ void fetch(const uint32_t* tile, int lane) {
        if (lane < 24) {
            pr = __builtin_nontemporal_load(gl(reinterpret_cast<const u32x2*>(tile)) + lane);
        } else {
            pr = {0u, 0u};
        }
    }
    __device__ __forceinline__ void decode(int lane, uint32_t (&p)[4]) const {
        const int k = lane >> 1;
        const int odd = lane & 1;
        const int i0 = odd ? (3 * k + 1) : (k == 0 ? 47 : 3 * k - 1);
        const int i1 = i0 == 47 ? 0 : i0 + 1;
        const int i2 = i1 == 47 ? 0 : i1 + 1;
        const int l0 = i0 >> 1;
        const int lhi = (i0 & 1) ? (i1 >> 1) : (i2 >> 1);
        const uint32_t ax = __shfl(pr.x, l0, 32);
        const uint32_t ay = __shfl(pr.y, l0, 32);
        const uint32_t bx = __shfl(pr.x, lhi, 32);
        const uint32_t by = __shfl(pr.y, lhi, 32);
        const uint32_t w0 = (i0 & 1) ? ay : ax;
        const uint32_t w1 = (i0 & 1) ? bx : ay;
        const uint32_t w2 = (i0 & 1) ? by : bx;
        const int sh = odd ? 26 : 10;
        const uint32_t hi = __builtin_amdgcn_alignbit(w0, w1, sh);
        const uint32_t mid = __builtin_amdgcn_alignbit(w1, w2, sh);
        const uint32_t lo = w2 << (32 - sh);
        p[0] = decode_pair<6>(hi);
        p[1] = decode_pair<6>(__builtin_amdgcn_alignbit(hi, mid, 20));
        p[2] = decode_pair<6>(__builtin_amdgcn_alignbit(hi, mid, 8));
        p[3] = decode_pair<6>(__builtin_amdgcn_alignbit(mid, lo, 28));
    }
};

// Branchless 1-cycle bitwise select (v_bfi_b32 on RDNA): returns (mask ? b : a) for mask in {0, ~0u}.
__device__ __forceinline__ uint32_t sel_b32(uint32_t a, uint32_t b, uint32_t mask) {
    return (a & ~mask) | (b & mask);
}

// Branchless 128-bit load + zero-LDS decode for 2 adjacent K2=12 tiles (96 u32s = 24 lanes x u32x4).
struct Pair12Map {
    int lx, ly, lz, lw;
    uint32_t m0, m1;
    int sh, fetch_off;
    __device__ __forceinline__ explicit Pair12Map(int lane) {
        const int k = lane >> 1;
        const int odd = lane & 1;
        const int i0 = odd ? (3 * k + 1) : (k == 0 ? 47 : 3 * k - 1);
        const int i1 = (i0 == 47) ? 0 : i0 + 1;
        const int i2 = (i1 == 47) ? 0 : i1 + 1;
        const int rem = i0 & 3;
        m0 = (rem & 1) ? 0xffffffffu : 0u;
        m1 = (rem & 2) ? 0xffffffffu : 0u;
        sh = odd ? 26 : 10;
        const int l0 = i0 >> 2, l1 = i1 >> 2, l2 = i2 >> 2;
        lx = (rem == 0) ? l0 : ((rem == 3) ? l1 : l2);
        ly = (rem == 1) ? l0 : ((rem == 0) ? l1 : l2);
        lz = (rem == 2) ? l0 : ((rem == 1) ? l1 : l2);
        lw = (rem == 3) ? l0 : ((rem == 2) ? l1 : l2);
        fetch_off = (lane < 24) ? (4 * lane) : 0;
    }

    __device__ __forceinline__ u32x4 fetch(const uint32_t* pair_base) const {
        return __builtin_nontemporal_load(gl(reinterpret_cast<const u32x4*>(pair_base + fetch_off)));
    }

    template <int T_IDX>
    __device__ __forceinline__ void decode(u32x4 q, uint32_t (&p)[4]) const {
        constexpr int off = T_IDX * 12;
        const uint32_t qx = q.x, qy = q.y, qz = q.z, qw = q.w;
        const uint32_t sx = __shfl(qx, lx + off, 32);
        const uint32_t sy = __shfl(qy, ly + off, 32);
        const uint32_t sz = __shfl(qz, lz + off, 32);
        const uint32_t sw = __shfl(qw, lw + off, 32);
        const uint32_t w0 = sel_b32(sel_b32(sx, sy, m0), sel_b32(sz, sw, m0), m1);
        const uint32_t w1 = sel_b32(sel_b32(sy, sz, m0), sel_b32(sw, sx, m0), m1);
        const uint32_t w2 = sel_b32(sel_b32(sz, sw, m0), sel_b32(sx, sy, m0), m1);
        const uint32_t hi = __builtin_amdgcn_alignbit(w0, w1, sh);
        const uint32_t mid = __builtin_amdgcn_alignbit(w1, w2, sh);
        const uint32_t lo = w2 << (32 - sh);
        p[0] = decode_pair<6>(hi);
        p[1] = decode_pair<6>(__builtin_amdgcn_alignbit(hi, mid, 20));
        p[2] = decode_pair<6>(__builtin_amdgcn_alignbit(hi, mid, 8));
        p[3] = decode_pair<6>(__builtin_amdgcn_alignbit(mid, lo, 28));
    }
};

// K2 = 16 (8 bpw): TW = 64 u32 words = 256 bytes (1 u32x2/lane + 1 shfl, constant shift).
template <>
struct RawTile<16> {
    u32x2 pr;
    __device__ __forceinline__ void fetch(const uint32_t* tile, int lane) {
        pr = __builtin_nontemporal_load(gl(reinterpret_cast<const u32x2*>(tile)) + lane);
    }
    __device__ __forceinline__ void decode(int lane, uint32_t (&p)[4]) const {
        const uint32_t w0 = __shfl(pr.y, (lane + 31) & 31, 32);
        const uint32_t w1 = pr.x, w2 = pr.y;
        p[0] = decode_pair<8>(__builtin_amdgcn_alignbit(w0, w1, 8));
        p[1] = decode_pair<8>(w1 << 8);
        p[2] = decode_pair<8>(__builtin_amdgcn_alignbit(w1, w2, 8));
        p[3] = decode_pair<8>(w2 << 8);
    }
};

}  // namespace tf_exl3
