#pragma once

// gfx12 FP16 WMMA GEMM tile for unquantized FP16 EXL3 linears (e.g. Flash Next PLE kv [10240, 2048]).
// Computes y [rows, n] = x [rows, k] . w [n, k]^T with 128x128x64 double-buffered swizzled LDS and 8 waves.

#include "common/arch.hpp"
#include "ops/common.hpp"
#include <cstdint>

namespace tf {
namespace exl3_plain {

typedef _Float16 h2 __attribute__((ext_vector_type(2)));
typedef _Float16 f16x8 __attribute__((ext_vector_type(8)));
typedef float f32x4 __attribute__((ext_vector_type(4)));
typedef float f32x8 __attribute__((ext_vector_type(8)));
typedef uint32_t u32x4 __attribute__((ext_vector_type(4)));

constexpr int kBM = 128;
constexpr int kBN = 128;
constexpr int kBK = 64;
constexpr int kWM = 2;
constexpr int kWN = 4;
constexpr int kThreads = 32 * kWM * kWN;
constexpr int kTM = kBM / kWM / 16;
constexpr int kTN = kBN / kWN / 16;
constexpr int kPR = kBK / 8;
constexpr int kPT = (kBM * kBK / 8) / kThreads;
constexpr int kBand = 4;

static_assert(kBM == kBN && (kBM * kBK / 8) % kThreads == 0, "exact 4 chunks per thread");
static_assert(2 * (kBM + kBN) * kBK * 2 <= 64 * 1024, "double-buffered LDS must fit 64 KiB");

template <typename T>
__device__ __forceinline__ const __attribute__((address_space(1))) T* gl(const T* p) {
    return (const __attribute__((address_space(1))) T*)p;
}

__device__ __forceinline__ void lds_sync() {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}

__device__ __forceinline__ void band_tile(int& bx, int& by) {
    const int cols = gridDim.x, rblks = gridDim.y;
    const int b = blockIdx.y * cols + blockIdx.x;
    const int first = (b / (kBand * cols)) * kBand;
    const int in_band = b - first * cols;
    const int height = min(kBand, rblks - first);
    by = first + (in_band % height);
    bx = in_band / height;
}

__device__ __forceinline__ int swizzle_at(int r, int c) { return r * kBK + 8 * (c ^ (r & 7)); }

__device__ __forceinline__ uint32_t bf16x2_to_f16x2(uint32_t u) {
    const _Float16 h0 = static_cast<_Float16>(__float2half_rn(__uint_as_float((u & 0xffffu) << 16)));
    const _Float16 h1 = static_cast<_Float16>(__float2half_rn(__uint_as_float(u & 0xffff0000u)));
    return __builtin_bit_cast(uint32_t, h2{h0, h1});
}

__device__ __forceinline__ u32x4 bf16x8_to_f16x8(u32x4 v) {
    return u32x4{bf16x2_to_f16x2(v[0]), bf16x2_to_f16x2(v[1]), bf16x2_to_f16x2(v[2]), bf16x2_to_f16x2(v[3])};
}

__device__ __forceinline__ u32x4 f32x8_to_f16x8(f32x4 lo, f32x4 hi) {
    const uint32_t w0 = __builtin_bit_cast(
        uint32_t, h2{static_cast<_Float16>(__float2half_rn(lo[0])), static_cast<_Float16>(__float2half_rn(lo[1]))});
    const uint32_t w1 = __builtin_bit_cast(
        uint32_t, h2{static_cast<_Float16>(__float2half_rn(lo[2])), static_cast<_Float16>(__float2half_rn(lo[3]))});
    const uint32_t w2 = __builtin_bit_cast(
        uint32_t, h2{static_cast<_Float16>(__float2half_rn(hi[0])), static_cast<_Float16>(__float2half_rn(hi[1]))});
    const uint32_t w3 = __builtin_bit_cast(
        uint32_t, h2{static_cast<_Float16>(__float2half_rn(hi[2])), static_cast<_Float16>(__float2half_rn(hi[3]))});
    return u32x4{w0, w1, w2, w3};
}

__device__ __forceinline__ void plain_w12_body(
    const void* x, int x_kind, const __half* w, void* y, int y_kind, int rows, int n, int k) {
#if TF_DEVICE_WMMA_GFX12
    __shared__ __attribute__((aligned(16))) _Float16 xs[2][kBM * kBK];
    __shared__ __attribute__((aligned(16))) _Float16 ws[2][kBN * kBK];

    int bx, by;
    band_tile(bx, by);
    const int m0 = by * kBM, n0 = bx * kBN;
    if (m0 >= rows || n0 >= n) return;

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int wr = wave / kWN, wc = wave % kWN;
    const int arow = wr * (kBM / kWM) + (lane & 15);
    const int bcol = wc * (kBN / kWN) + (lane & 15);
    const int koff = 8 * (lane >> 4);
    const int xk = __builtin_amdgcn_readfirstlane(x_kind);
    const int yk = __builtin_amdgcn_readfirstlane(y_kind);
    const int r_in = tid >> 3;
    const int c_in = tid & 7;

    const uint8_t* xsrc[kPT];
    const u32x4* wsrc[kPT];
    const size_t x_elem = (xk == 0) ? 4u : 2u;
    const uint8_t* xb = static_cast<const uint8_t*>(x);
#pragma unroll
    for (int q = 0; q < kPT; ++q) {
        const int r = m0 + r_in + q * 32;
        const int c = n0 + r_in + q * 32;
        const int rc = r < rows ? r : rows - 1;
        const int cc = c < n ? c : n - 1;
        xsrc[q] = xb + (static_cast<long long>(rc) * k + c_in * 8) * static_cast<long long>(x_elem);
        wsrc[q] = reinterpret_cast<const u32x4*>(w + static_cast<long long>(cc) * k) + c_in;
    }

    f32x8 acc[kTM][kTN];
#pragma unroll
    for (int i = 0; i < kTM; ++i)
#pragma unroll
        for (int j = 0; j < kTN; ++j) acc[i][j] = f32x8{};

    u32x4 rx[kPT], rw[kPT];
    auto fetch = [&](int s) {
        if (xk == 0) {
#pragma unroll
            for (int q = 0; q < kPT; ++q) {
                const f32x4* p = reinterpret_cast<const f32x4*>(xsrc[q] + static_cast<long long>(s) * (kBK * 4));
                rx[q] = f32x8_to_f16x8(*gl(p), *gl(p + 1));
            }
        } else {
#pragma unroll
            for (int q = 0; q < kPT; ++q) {
                const u32x4* p = reinterpret_cast<const u32x4*>(xsrc[q] + static_cast<long long>(s) * (kBK * 2));
                rx[q] = *gl(p);
            }
        }
#pragma unroll
        for (int q = 0; q < kPT; ++q) rw[q] = *gl(wsrc[q] + s * kPR);
    };

    auto stash = [&](int buf) {
#pragma unroll
        for (int q = 0; q < kPT; ++q) {
            const u32x4 xv = (xk == 2) ? bf16x8_to_f16x8(rx[q]) : rx[q];
            *reinterpret_cast<u32x4*>(&xs[buf][swizzle_at(r_in + q * 32, c_in)]) = xv;
            *reinterpret_cast<u32x4*>(&ws[buf][swizzle_at(r_in + q * 32, c_in)]) = rw[q];
        }
    };

    auto mma_stage = [&](int buf) {
#pragma unroll
        for (int kk = 0; kk < kBK; kk += 16) {
            const int ck = (kk + koff) >> 3;
            f16x8 av[kTM], bv[kTN];
#pragma unroll
            for (int i = 0; i < kTM; ++i)
                av[i] = *reinterpret_cast<const f16x8*>(&xs[buf][swizzle_at(arow + 16 * i, ck)]);
#pragma unroll
            for (int j = 0; j < kTN; ++j)
                bv[j] = *reinterpret_cast<const f16x8*>(&ws[buf][swizzle_at(bcol + 16 * j, ck)]);
#pragma unroll
            for (int i = 0; i < kTM; ++i)
#pragma unroll
                for (int j = 0; j < kTN; ++j)
                    acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(av[i], bv[j], acc[i][j]);
        }
    };

    const int steps = k / kBK;
    fetch(0);
    stash(0);
    lds_sync();
    for (int s = 0; s < steps; ++s) {
        const int buf = s & 1;
        if (s + 1 < steps) fetch(s + 1);
        mma_stage(buf);
        if (s + 1 < steps) stash(buf ^ 1);
        lds_sync();
    }

#pragma unroll
    for (int i = 0; i < kTM; ++i) {
#pragma unroll
        for (int j = 0; j < kTN; ++j) {
            const int col = n0 + wc * (kBN / kWN) + 16 * j + (lane & 15);
            if (col >= n) continue;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int row = m0 + wr * (kBM / kWM) + 16 * i + koff + e;
                if (row < rows) store(y, yk, static_cast<long long>(row) * n + col, acc[i][j][e]);
            }
        }
    }
#else
    (void)x;
    (void)x_kind;
    (void)w;
    (void)y;
    (void)y_kind;
    (void)rows;
    (void)n;
    (void)k;
    __builtin_trap();
#endif
}

}  // namespace exl3_plain
}  // namespace tf
