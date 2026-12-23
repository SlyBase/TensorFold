// Warp-specialized FP8 E4M3 prefill GQA body (K3_MAX=1 + M_OVL=2 + RG_PIPE + EK1) for muse_glimmer_kv8.cu (sm_89+).
#pragma once

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <stdint.h>

#include "muse_glimmer_kv8_gqa.cuh"

namespace tf_mg_kv8 {

constexpr int FP8_BK = 128;
constexpr int FP8_ROWS = 32;
constexpr int FP8_HEADS = 4;
constexpr int FP8_THREADS = 256;
constexpr int FP8_CODES = 1024;  // 128 keys * 128 bytes / 16 B = 1024 uint4
constexpr int FP8_V0 = 2 * FP8_CODES;
constexpr int FP8_T0 = 3 * FP8_CODES;
constexpr int FP8_W0 = 4 * FP8_CODES;
constexpr int FP8_WSLOT = 1024;
constexpr int FP8_F0 = FP8_W0 + 2 * FP8_WSLOT;
constexpr int FP8_FSLOT = 32;
constexpr int FP8_SMEM = (FP8_F0 + 2 * FP8_FSLOT + 1) * 16;  // 99,344 bytes (fits 99 KiB opt-in on sm_89/120/121)

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890

__device__ __forceinline__ uint32_t fp8_smem_u32(const void* p) {
    uint32_t a;
    asm("{ .reg .u64 u; cvta.to.shared.u64 u, %1; cvt.u32.u64 %0, u; }\n" : "=r"(a) : "l"(p));
    return a;
}

__device__ __forceinline__ void fp8_cp16_u32(uint32_t dst_s, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(dst_s), "l"(src));
}

__device__ __forceinline__ void fp8_ldmatrix4_u32(uint32_t (&d)[4], uint32_t saddr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
                 : "r"(saddr));
}

__device__ __forceinline__ void fp8_ldmatrix4t_u32(uint32_t (&d)[4], uint32_t saddr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
                 : "r"(saddr));
}

__device__ __forceinline__ void mma_e4m3(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mma_e4m3_0(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{0f00000000,0f00000000,0f00000000,0f00000000};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t pack_e4m3_4(float a, float b, float c, float d) {
    uint16_t lo, hi;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(lo) : "f"(a), "f"(b));
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(hi) : "f"(c), "f"(d));
    return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
}

// Convert 4 floats to packed E4M3, mapping +/-Inf and NaN to E4M3 NaN (0x7f) for Gate-4 nonfinite propagation.
__device__ __forceinline__ uint32_t pack_e4m3_4_nan_safe(float a, float b, float c, float d) {
    const float qnan = __int_as_float(0x7fc00000);
    return pack_e4m3_4(isfinite(a) ? a : qnan, isfinite(b) ? b : qnan, isfinite(c) ? c : qnan, isfinite(d) ? d : qnan);
}

// Unpack 4 E4M3 bytes in a uint32_t to 4 floats via hardware cvt.rn.f16x2.e4m3x2.
__device__ __forceinline__ void unpack_e4m3_4(uint32_t pk, float& f0, float& f1, float& f2, float& f3) {
    uint32_t h0, h1;
    const uint16_t lo = static_cast<uint16_t>(pk & 0xffffu);
    const uint16_t hi = static_cast<uint16_t>(pk >> 16);
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h0) : "h"(lo));
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h1) : "h"(hi));
    const float2 p0 = __half22float2(*reinterpret_cast<const __half2*>(&h0));
    const float2 p1 = __half22float2(*reinterpret_cast<const __half2*>(&h1));
    f0 = p0.x;
    f1 = p0.y;
    f2 = p1.x;
    f3 = p1.y;
}

__device__ __forceinline__ bool has_e4m3_nan(uint32_t w) {
    const uint32_t x = (w & 0x7f7f7f7fu) ^ 0x7f7f7f7fu;
    return ((x - 0x01010101u) & ~x & 0x80808080u) != 0u;
}

__device__ __forceinline__ uint32_t sanitize_e4m3_nan(uint32_t x) {
    const uint32_t lo7 = x & 0x7f7f7f7fu;
    const uint32_t nan_bit = (lo7 + 0x01010101u) & 0x80808080u;
    return x & ~((nan_bit >> 7) * 0xffu);
}

__device__ __forceinline__ int fp8_sw64(int r, int c) { return r * 8 + (c ^ (r & 7)); }
__device__ __forceinline__ void bar_arr_256(int id) { asm volatile("bar.arrive %0, 256;\n" ::"r"(id) : "memory"); }
__device__ __forceinline__ void bar_syn_256(int id) { asm volatile("bar.sync %0, 256;\n" ::"r"(id) : "memory"); }
__device__ __forceinline__ void vland_128() { asm volatile("bar.sync 7, 128;\n" ::: "memory"); }

template <bool GATE>
__device__ __forceinline__ void
gqa_rows_fp8_wht(const __nv_bfloat16* __restrict__ q, const uint8_t* __restrict__ kc, const uint8_t* __restrict__ vc,
                 __nv_bfloat16* __restrict__ out, int p0, int W_, int H_, int HK_, int G_, float scale,
                 const int* __restrict__ PT, long long PS, const __nv_bfloat16* __restrict__ gate = nullptr,
                 int gate_ld = 0) {
    using namespace tf_prefill_attention;
    constexpr int BK = FP8_BK, ROLE = 128;
    const int row_b = HK_ * D;
    const int tile_b = BK * row_b;
    extern __shared__ uint4 smem[];
    const uint32_t sbase = fp8_smem_u32(smem);
    const int tid = threadIdx.x & 127, hw = tid >> 5, lane = tid & 31, g = lane >> 2, qd = lane & 3, mt = lane >> 3;
    const int groups = G_ / FP8_HEADS, bid = blockIdx.x + gridDim.x * blockIdx.y;
    const int hy = bid % gridDim.y, rt = bid / gridDim.y;
    const int hk = hy / groups, head = hk * G_ + (hy % groups) * FP8_HEADS + hw;
    const int row0 = (gridDim.x - 1 - rt) * FP8_ROWS, last = min(row0 + FP8_ROWS, W_) - 1;
    const int tiles = (p0 + last) / BK + 1, whole = min(tiles, (p0 + row0) / BK);
    const int rA0 = row0 + g, rA1 = rA0 + 8, rB0 = row0 + 16 + g, rB1 = rB0 + 8;
    const int posA0 = p0 + rA0, posA1 = p0 + rA1, posB0 = p0 + rB0, posB1 = p0 + rB1;
    auto page_of = [&](int t) {
        const int pg = min(t, tiles - 1) >> 2;
        return (PT ? static_cast<int64_t>(PT[pg]) : static_cast<int64_t>(pg)) * PS;
    };

    if (threadIdx.x < ROLE) {
        uint32_t qa[2][4][4];
        {
            const char* qb = reinterpret_cast<const char*>(q + static_cast<int64_t>(head) * D + 4 * qd);
            const int64_t ld = static_cast<int64_t>(H_) * D * 2;
            const int rows4[4] = {min(rA0, W_ - 1), min(rA1, W_ - 1), min(rB0, W_ - 1), min(rB1, W_ - 1)};
#pragma unroll
            for (int m = 0; m < 2; ++m)
#pragma unroll
                for (int i = 0; i < 16; ++i) {
                    const uint2 w = *reinterpret_cast<const uint2*>(qb + rows4[2 * m + (i >> 3)] * ld + 32 * (i & 7));
                    qa[m][(i & 7) >> 1][2 * (i & 1) + (i >> 3)] =
                        pack_e4m3_4_nan_safe(lo16(w.x), hi16(w.x), lo16(w.y), hi16(w.y));
                }
        }
        const float sq = __fmul_rn(scale, LOG2E);
        constexpr float LOG2_PS = 8.0f;  // exact 2^8 shift keeps P in [0, 256] <= 448; cancels in O / L
        float mm[4] = {-1e30f, -1e30f, -1e30f, -1e30f}, ll[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        const uint32_t k_off_base = static_cast<uint32_t>(8 * (mt >> 1) + (lane & 7)) * 128u;
        const uint32_t k_row_sw = static_cast<uint32_t>((8 * (mt >> 1) + (lane & 7)) & 7);

        auto step = [&](int t, auto masked) {
            constexpr bool MASK = decltype(masked)::value;
            const int slot = t & 1;
            bar_syn_256(1 + slot);
            const int kb = t * BK + 2 * qd;
            const uint32_t ks_u32 = sbase + static_cast<uint32_t>(slot * FP8_CODES * 16);
            float sf[2][16][4];
            float tm0 = -INFINITY, tm1 = -INFINITY, tm0b = -INFINITY, tm1b = -INFINITY;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const uint32_t col_off = static_cast<uint32_t>((2 * k + (mt & 1)) ^ k_row_sw) * 16u;
                uint32_t b_cur[4];
                fp8_ldmatrix4_u32(b_cur, ks_u32 + k_off_base + col_off);
#pragma unroll
                for (int n = 0; n < 16; n += 2) {
                    uint32_t b_nxt[4];
                    if (n + 2 < 16)
                        fp8_ldmatrix4_u32(b_nxt, ks_u32 + k_off_base + static_cast<uint32_t>((n + 2) * 1024) + col_off);
                    if (k == 0) {
                        mma_e4m3_0(sf[0][n], qa[0][0], b_cur[0], b_cur[1]);
                        mma_e4m3_0(sf[0][n + 1], qa[0][0], b_cur[2], b_cur[3]);
                        mma_e4m3_0(sf[1][n], qa[1][0], b_cur[0], b_cur[1]);
                        mma_e4m3_0(sf[1][n + 1], qa[1][0], b_cur[2], b_cur[3]);
                    } else {
                        mma_e4m3(sf[0][n], qa[0][k], b_cur[0], b_cur[1]);
                        if (k == 3 && n >= 2) {
                            const int pn = n - 2;
                            if constexpr (MASK) {
                                const int c0 = kb + 8 * pn, c1 = c0 + 8;
                                if (c0 > posA0) sf[0][pn][0] = -INFINITY;
                                if (c0 + 1 > posA0) sf[0][pn][1] = -INFINITY;
                                if (c0 > posA1) sf[0][pn][2] = -INFINITY;
                                if (c0 + 1 > posA1) sf[0][pn][3] = -INFINITY;
                                if (c1 > posA0) sf[0][pn + 1][0] = -INFINITY;
                                if (c1 + 1 > posA0) sf[0][pn + 1][1] = -INFINITY;
                                if (c1 > posA1) sf[0][pn + 1][2] = -INFINITY;
                                if (c1 + 1 > posA1) sf[0][pn + 1][3] = -INFINITY;
                            }
                            tm0 = fmaxf(tm0, fmaxf(sf[0][pn][0], sf[0][pn][1]));
                            tm0b = fmaxf(tm0b, fmaxf(sf[0][pn + 1][0], sf[0][pn + 1][1]));
                            tm1 = fmaxf(tm1, fmaxf(sf[0][pn][2], sf[0][pn][3]));
                            tm1b = fmaxf(tm1b, fmaxf(sf[0][pn + 1][2], sf[0][pn + 1][3]));
                        }
                        mma_e4m3(sf[0][n + 1], qa[0][k], b_cur[2], b_cur[3]);
                        mma_e4m3(sf[1][n], qa[1][k], b_cur[0], b_cur[1]);
                        mma_e4m3(sf[1][n + 1], qa[1][k], b_cur[2], b_cur[3]);
                    }
                    if (n + 2 < 16) {
                        b_cur[0] = b_nxt[0];
                        b_cur[1] = b_nxt[1];
                        b_cur[2] = b_nxt[2];
                        b_cur[3] = b_nxt[3];
                    }
                }
            }
            if constexpr (MASK) {
                const int c0 = kb + 8 * 14, c1 = c0 + 8;
                if (c0 > posA0) sf[0][14][0] = -INFINITY;
                if (c0 + 1 > posA0) sf[0][14][1] = -INFINITY;
                if (c0 > posA1) sf[0][14][2] = -INFINITY;
                if (c0 + 1 > posA1) sf[0][14][3] = -INFINITY;
                if (c1 > posA0) sf[0][15][0] = -INFINITY;
                if (c1 + 1 > posA0) sf[0][15][1] = -INFINITY;
                if (c1 > posA1) sf[0][15][2] = -INFINITY;
                if (c1 + 1 > posA1) sf[0][15][3] = -INFINITY;
            }
            tm0 = fmaxf(tm0, fmaxf(sf[0][14][0], sf[0][14][1]));
            tm0b = fmaxf(tm0b, fmaxf(sf[0][15][0], sf[0][15][1]));
            tm1 = fmaxf(tm1, fmaxf(sf[0][14][2], sf[0][14][3]));
            tm1b = fmaxf(tm1b, fmaxf(sf[0][15][2], sf[0][15][3]));
            const float x0 = fmaxf(__fmul_rn(quad_fmax(fmaxf(tm0, tm0b)), sq), -1e30f);
            const float x1 = fmaxf(__fmul_rn(quad_fmax(fmaxf(tm1, tm1b)), sq), -1e30f);
            const float n0 = fmaxf(mm[0], x0), n1 = fmaxf(mm[1], x1);
            const float a0 = ex2(__fsub_rn(mm[0], n0)), a1 = ex2(__fsub_rn(mm[1], n1));
            const float c0 = __fsub_rn(LOG2_PS, n0), c1 = __fsub_rn(LOG2_PS, n1);
            mm[0] = n0;
            mm[1] = n1;
            if (t >= 2) bar_syn_256(5 + slot);
            float* fs = reinterpret_cast<float*>(smem + FP8_F0 + slot * FP8_FSLOT) + hw * 32 + g;
            if (qd == 0) {
                fs[0] = a0;
                fs[8] = a1;
            }
            float m1_0 = -INFINITY, m1_1 = -INFINITY, m1_0b = -INFINITY, m1_1b = -INFINITY;
            float p0s = 0.0f, p1s = 0.0f, p0b = 0.0f, p1b = 0.0f;
            uint4* ws0 = smem + FP8_W0 + slot * FP8_WSLOT + (hw * 2) * 128 + lane;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                uint32_t pa[4];
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int nA = 4 * j + 2 * h, nB = nA + 1;
                    if constexpr (MASK) {
                        const int cc0 = kb + 8 * nA, cc1 = cc0 + 8;
                        if (cc0 > posB0) sf[1][nA][0] = -INFINITY;
                        if (cc0 + 1 > posB0) sf[1][nA][1] = -INFINITY;
                        if (cc0 > posB1) sf[1][nA][2] = -INFINITY;
                        if (cc0 + 1 > posB1) sf[1][nA][3] = -INFINITY;
                        if (cc1 > posB0) sf[1][nB][0] = -INFINITY;
                        if (cc1 + 1 > posB0) sf[1][nB][1] = -INFINITY;
                        if (cc1 > posB1) sf[1][nB][2] = -INFINITY;
                        if (cc1 + 1 > posB1) sf[1][nB][3] = -INFINITY;
                    }
                    m1_0 = fmaxf(m1_0, fmaxf(sf[1][nA][0], sf[1][nA][1]));
                    m1_0b = fmaxf(m1_0b, fmaxf(sf[1][nB][0], sf[1][nB][1]));
                    m1_1 = fmaxf(m1_1, fmaxf(sf[1][nA][2], sf[1][nA][3]));
                    m1_1b = fmaxf(m1_1b, fmaxf(sf[1][nB][2], sf[1][nB][3]));
                    const float a00 = ex2(__fmaf_rn(sf[0][nA][0], sq, c0));
                    const float a01 = ex2(__fmaf_rn(sf[0][nA][1], sq, c0));
                    const float a10 = ex2(__fmaf_rn(sf[0][nA][2], sq, c1));
                    const float a11 = ex2(__fmaf_rn(sf[0][nA][3], sq, c1));
                    const float b00 = ex2(__fmaf_rn(sf[0][nB][0], sq, c0));
                    const float b01 = ex2(__fmaf_rn(sf[0][nB][1], sq, c0));
                    const float b10 = ex2(__fmaf_rn(sf[0][nB][2], sq, c1));
                    const float b11 = ex2(__fmaf_rn(sf[0][nB][3], sq, c1));
                    p0s = __fadd_rn(p0s, __fadd_rn(a00, a01));
                    p0b = __fadd_rn(p0b, __fadd_rn(b00, b01));
                    p1s = __fadd_rn(p1s, __fadd_rn(a10, a11));
                    p1b = __fadd_rn(p1b, __fadd_rn(b10, b11));
                    pa[2 * h] = pack_e4m3_4(a00, a01, b00, b01);
                    pa[2 * h + 1] = pack_e4m3_4(a10, a11, b10, b11);
                }
                ws0[32 * j] = make_uint4(pa[0], pa[1], pa[2], pa[3]);
            }
            ll[0] = __fmaf_rn(ll[0], a0, quad_sum(__fadd_rn(p0s, p0b)));
            ll[1] = __fmaf_rn(ll[1], a1, quad_sum(__fadd_rn(p1s, p1b)));
            const float x2 = fmaxf(__fmul_rn(quad_fmax(fmaxf(m1_0, m1_0b)), sq), -1e30f);
            const float x3 = fmaxf(__fmul_rn(quad_fmax(fmaxf(m1_1, m1_1b)), sq), -1e30f);
            const float n2 = fmaxf(mm[2], x2), n3 = fmaxf(mm[3], x3);
            const float a2 = ex2(__fsub_rn(mm[2], n2)), a3 = ex2(__fsub_rn(mm[3], n3));
            const float c2 = __fsub_rn(LOG2_PS, n2), c3 = __fsub_rn(LOG2_PS, n3);
            mm[2] = n2;
            mm[3] = n3;
            if (qd == 0) {
                fs[16] = a2;
                fs[24] = a3;
            }
            float q0s = 0.0f, q1s = 0.0f, q0b = 0.0f, q1b = 0.0f;
            uint4* ws1 = smem + FP8_W0 + slot * FP8_WSLOT + (hw * 2 + 1) * 128 + lane;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                uint32_t pa[4];
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int nA = 4 * j + 2 * h, nB = nA + 1;
                    const float a00 = ex2(__fmaf_rn(sf[1][nA][0], sq, c2));
                    const float a01 = ex2(__fmaf_rn(sf[1][nA][1], sq, c2));
                    const float a10 = ex2(__fmaf_rn(sf[1][nA][2], sq, c3));
                    const float a11 = ex2(__fmaf_rn(sf[1][nA][3], sq, c3));
                    const float b00 = ex2(__fmaf_rn(sf[1][nB][0], sq, c2));
                    const float b01 = ex2(__fmaf_rn(sf[1][nB][1], sq, c2));
                    const float b10 = ex2(__fmaf_rn(sf[1][nB][2], sq, c3));
                    const float b11 = ex2(__fmaf_rn(sf[1][nB][3], sq, c3));
                    q0s = __fadd_rn(q0s, __fadd_rn(a00, a01));
                    q0b = __fadd_rn(q0b, __fadd_rn(b00, b01));
                    q1s = __fadd_rn(q1s, __fadd_rn(a10, a11));
                    q1b = __fadd_rn(q1b, __fadd_rn(b10, b11));
                    pa[2 * h] = pack_e4m3_4(a00, a01, b00, b01);
                    pa[2 * h + 1] = pack_e4m3_4(a10, a11, b10, b11);
                }
                ws1[32 * j] = make_uint4(pa[0], pa[1], pa[2], pa[3]);
            }
            ll[2] = __fmaf_rn(ll[2], a2, quad_sum(__fadd_rn(q0s, q0b)));
            ll[3] = __fmaf_rn(ll[3], a3, quad_sum(__fadd_rn(q1s, q1b)));
            bar_arr_256(3 + slot);
        };
        int t = 0;
        for (; t < whole; ++t) step(t, std::false_type{});
        for (; t < tiles; ++t) step(t, std::true_type{});
        __syncthreads();
        float* fs0 = reinterpret_cast<float*>(smem + FP8_F0) + hw * 32 + g;
        if (qd == 0) {
            fs0[0] = ll[0];
            fs0[8] = ll[1];
            fs0[16] = ll[2];
            fs0[24] = ll[3];
        }
        __syncthreads();
        return;
    }

    const int cr = tid >> 3, at = fp8_sw64(cr, tid & 7);
    const uint32_t at_bytes = static_cast<uint32_t>(at) * 16u;
    const int64_t code = static_cast<int64_t>(cr) * row_b + hk * D + (tid & 7) * 16;
    const char* kc_base = reinterpret_cast<const char*>(kc) + code;
    const char* vc_base = reinterpret_cast<const char*>(vc) + code;
    auto copy_codes = [&](const char* base, int slot, int t, int64_t page) {
        const char* src = base + page + static_cast<int64_t>(t & 3) * tile_b;
        const uint32_t dst = sbase + static_cast<uint32_t>(slot * FP8_CODES * 16) + at_bytes;
#pragma unroll
        for (int j = 0; j < 8; ++j)
            fp8_cp16_u32(dst + static_cast<uint32_t>(j * ROLE * 16), src + j * 16 * row_b);
    };
    const uint32_t v_base = sbase + static_cast<uint32_t>(FP8_V0 * 16);
    uint32_t* vnan_flag = reinterpret_cast<uint32_t*>(smem + FP8_F0 + 2 * FP8_FSLOT);
    auto regroup = [&](bool check_nan) -> int {
        vland_128();
        uint32_t b0[4][4], b1[4][4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int f = (hw * 2) * 4 + i, c = f >> 2, j = f & 3;
            fp8_ldmatrix4t_u32(b0[i], v_base + static_cast<uint32_t>(fp8_sw64(8 * (4 * j + mt) + (lane & 7), c)) * 16u);
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int f = (hw * 2 + 1) * 4 + i, c = f >> 2, j = f & 3;
            fp8_ldmatrix4t_u32(b1[i], v_base + static_cast<uint32_t>(fp8_sw64(8 * (4 * j + mt) + (lane & 7), c)) * 16u);
        }
        bool any_nan = false;
        if (check_nan) {
            if (tid == 0) *vnan_flag = 0u;
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int e = 0; e < 4; ++e) any_nan |= has_e4m3_nan(b0[i][e]) | has_e4m3_nan(b1[i][e]);
            if (any_nan) {
#pragma unroll
                for (int i = 0; i < 4; ++i)
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        b0[i][e] = sanitize_e4m3_nan(b0[i][e]);
                        b1[i][e] = sanitize_e4m3_nan(b1[i][e]);
                    }
            }
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int f = (hw * 2) * 4 + i;
            smem[FP8_T0 + f * 32 + lane] = make_uint4(prmt(b0[i][0], b0[i][1], 0x6420u), prmt(b0[i][2], b0[i][3], 0x6420u),
                                                      prmt(b0[i][0], b0[i][1], 0x7531u), prmt(b0[i][2], b0[i][3], 0x7531u));
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int f = (hw * 2 + 1) * 4 + i;
            smem[FP8_T0 + f * 32 + lane] = make_uint4(prmt(b1[i][0], b1[i][1], 0x6420u), prmt(b1[i][2], b1[i][3], 0x6420u),
                                                      prmt(b1[i][0], b1[i][1], 0x7531u), prmt(b1[i][2], b1[i][3], 0x7531u));
        }
        if (check_nan) {
            vland_128();
            if (__any_sync(0xffffffffu, any_nan) && lane == 0) *vnan_flag = 1u;
            vland_128();
            if (*vnan_flag != 0u) {
                int my_min = BK;
                const int r = tid >> 3, c = tid & 7, sw = fp8_sw64(r, c);
                for (int j = 0; j < 8; ++j) {
                    const uint4 v4 = smem[FP8_V0 + j * 128 + sw];
                    if (has_e4m3_nan(v4.x) | has_e4m3_nan(v4.y) | has_e4m3_nan(v4.z) | has_e4m3_nan(v4.w))
                        my_min = min(my_min, j * 16 + r);
                }
                vland_128();
                if (tid == 0) *vnan_flag = static_cast<uint32_t>(BK);
                vland_128();
                if (my_min < BK) atomicMin(vnan_flag, static_cast<uint32_t>(my_min));
                vland_128();
                return static_cast<int>(*vnan_flag);
            }
            return BK;
        }
        vland_128();
        return BK;
    };

    int64_t cur_pg = page_of(0), nxt_pg = page_of(4);
    copy_codes(kc_base, 0, 0, cur_pg);
    copy_codes(vc_base, 2, 0, cur_pg);
    commit();
    cp_wait<0>();
    bar_arr_256(1);
    if (tiles > 1) {
        copy_codes(kc_base, 1, 1, cur_pg);
        commit();
        cp_wait<0>();
        bar_arr_256(2);
    }
    float o[2][8][2][4];
#pragma unroll
    for (int m = 0; m < 2; ++m)
#pragma unroll
        for (int i = 0; i < 64; ++i) o[m][i / 8][(i / 4) % 2][i % 4] = 0.0f;

    for (int t = 0; t < tiles; ++t) {
        const int slot = t & 1;
        const int64_t pv = (((t + 1) & 3) < (t & 3)) ? nxt_pg : cur_pg;
        const int64_t pk = (((t + 2) & 3) < (t & 3)) ? nxt_pg : cur_pg;
        const int min_nan_k = regroup(t >= whole);
        bar_syn_256(3 + slot);
        const float* fs = reinterpret_cast<const float*>(smem + FP8_F0 + slot * FP8_FSLOT) + hw * 32 + g;
        const float fa[4] = {fs[0], fs[8], fs[16], fs[24]};
        uint32_t pa[2][4][4];
#pragma unroll
        for (int m = 0; m < 2; ++m) {
            const uint4* ws = smem + FP8_W0 + slot * FP8_WSLOT + (hw * 2 + m) * 128 + lane;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint4 w = ws[32 * j];
                pa[m][j][0] = w.x;
                pa[m][j][1] = w.y;
                pa[m][j][2] = w.z;
                pa[m][j][3] = w.w;
            }
        }
        if (t + 2 < tiles) bar_arr_256(5 + slot);
        if (__any_sync(0xffffffffu, fa[0] != 1.0f || fa[1] != 1.0f)) {
#pragma unroll
            for (int i = 0; i < 64; ++i)
                o[0][i / 8][(i / 4) % 2][i % 4] = __fmul_rn(o[0][i / 8][(i / 4) % 2][i % 4], (i & 3) < 2 ? fa[0] : fa[1]);
        }
        if (__any_sync(0xffffffffu, fa[2] != 1.0f || fa[3] != 1.0f)) {
#pragma unroll
            for (int i = 0; i < 64; ++i)
                o[1][i / 8][(i / 4) % 2][i % 4] = __fmul_rn(o[1][i / 8][(i / 4) % 2][i % 4], (i & 3) < 2 ? fa[2] : fa[3]);
        }
        if (t + 2 < tiles) {
            copy_codes(kc_base, slot, t + 2, pk);
            commit();
        }
        if (t + 1 < tiles) {
            copy_codes(vc_base, 2, t + 1, pv);
            commit();
        }
        const uint4* vt = smem + FP8_T0 + lane;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint4 b_cur = vt[j * 32];
#pragma unroll
            for (int c = 0; c < 8; ++c) {
                uint4 b_nxt;
                if (c + 1 < 8) b_nxt = vt[(4 * (c + 1) + j) * 32];
                mma_e4m3(o[0][c][0], pa[0][j], b_cur.x, b_cur.y);
                mma_e4m3(o[0][c][1], pa[0][j], b_cur.z, b_cur.w);
                mma_e4m3(o[1][c][0], pa[1][j], b_cur.x, b_cur.y);
                mma_e4m3(o[1][c][1], pa[1][j], b_cur.z, b_cur.w);
                if (c + 1 < 8) b_cur = b_nxt;
            }
            if (j == 1 && t + 2 < tiles) {
                cp_wait<1>();
                bar_arr_256(1 + slot);
            }
        }
        if (min_nan_k < BK) {
            const int nk = t * BK + min_nan_k;
            const float qnan = __int_as_float(0x7fc00000);
            if (nk <= posA0) o[0][0][0][0] = qnan;
            if (nk <= posA1) o[0][0][0][2] = qnan;
            if (nk <= posB0) o[1][0][0][0] = qnan;
            if (nk <= posB1) o[1][0][0][2] = qnan;
        }
        if (t + 1 < tiles) cp_wait<0>();
        if ((t & 3) == 3) {
            cur_pg = nxt_pg;
            nxt_pg = page_of(t + 5);
        }
    }
    __syncthreads();
    __syncthreads();
    const float* fs0 = reinterpret_cast<const float*>(smem + FP8_F0) + hw * 32 + g;
    const float ls[4] = {fs0[0], fs0[8], fs0[16], fs0[24]};
    const int rows4[4] = {rA0, rA1, rB0, rB1};
#pragma unroll
    for (int m = 0; m < 2; ++m) {
        wht128_out(o[m], qd);
        const float d0 = __fmul_rn(tdiv(1.0f, ls[2 * m]), WHT_SCALE);
        const float d1 = __fmul_rn(tdiv(1.0f, ls[2 * m + 1]), WHT_SCALE);
#pragma unroll
        for (int c = 0; c < 8; ++c)
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                const int row_o = rows4[2 * m + r], d = head * D + 16 * c + 4 * qd;
                const float f = r ? d1 : d0;
                if (row_o >= W_) continue;
                const float y0 = __fmul_rn(o[m][c][0][2 * r], f), y1 = __fmul_rn(o[m][c][1][2 * r], f);
                const float y2 = __fmul_rn(o[m][c][0][2 * r + 1], f), y3 = __fmul_rn(o[m][c][1][2 * r + 1], f);
                uint2 v;
                if constexpr (GATE) {
                    const __nv_bfloat16* gp = gate + static_cast<int64_t>(row_o) * gate_ld + d;
                    v = make_uint2(gqa_gate_pack(y0, y1, gp), gqa_gate_pack(y2, y3, gp + 2));
                } else {
                    v = make_uint2(pack(y0, y1), pack(y2, y3));
                }
                *reinterpret_cast<uint2*>(out + static_cast<int64_t>(row_o) * H_ * D + d) = v;
            }
    }
}

#endif  // __CUDA_ARCH__ >= 890

}  // namespace tf_mg_kv8
