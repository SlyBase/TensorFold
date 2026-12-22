// Shared WHT-128, INT8 quantization, and prefill GQA body for muse_glimmer_kv8.cu.
#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <type_traits>

#include "common/act.cuh"
#include "common/glue_math.cuh"
#include "common/reduce.cuh"
#include "prefill_attention_gqa.cuh"
#include "qk_rows.cuh"

namespace tf_mg_kv8 {

using tf_glue::bf;
using tf_glue::tf_exp;

constexpr int D = 128;
constexpr int PAGE = 512;
constexpr int TILE = 64;
constexpr int GMAX = 16;
constexpr int MAXSEG = 8;
constexpr float WHT_SCALE = 0.08838834764831844f;

struct AttnSegsI8 {
    int8_t* KC[MAXSEG];
    int8_t* VC[MAXSEG];
    float* KS[MAXSEG];
    float* VS[MAXSEG];
    const int* META[MAXSEG];
    const int* PT[MAXSEG];
    long long PS;
    int ROW0[MAXSEG];
    int N;
};

__device__ __forceinline__ int seg_of(const AttnSegsI8& sg, int rq) {
    int k = 0;
    while (k + 1 < sg.N && sg.ROW0[k + 1] <= rq) ++k;
    return k;
}

__device__ __forceinline__ float fmax_nan(float a, float b) {
    return (isnan(a) || isnan(b)) ? (a + b) : fmaxf(a, b);
}

__device__ __forceinline__ float half_max_nan(float v) {
#pragma unroll
    for (int off = 8; off > 0; off >>= 1) v = fmax_nan(v, __shfl_xor_sync(0xffffffffu, v, off));
    return v;
}

__device__ __forceinline__ float half_sum(float v) {
#pragma unroll
    for (int off = 8; off > 0; off >>= 1) v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, off));
    return v;
}

// Orthonormal 128-point Sylvester WHT across 1 warp (lane holds 4 contiguous dims 4*lane + 0..3).
__device__ __forceinline__ void wht128_warp4(float (&v)[4], int lane) {
    const float a0 = __fadd_rn(v[0], v[1]), a1 = __fsub_rn(v[0], v[1]);
    const float a2 = __fadd_rn(v[2], v[3]), a3 = __fsub_rn(v[2], v[3]);
    v[0] = __fadd_rn(a0, a2);
    v[1] = __fadd_rn(a1, a3);
    v[2] = __fsub_rn(a0, a2);
    v[3] = __fsub_rn(a1, a3);
#pragma unroll
    for (int m = 1; m <= 16; m <<= 1) {
        const bool hi = (lane & m) != 0;
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const float peer = __shfl_xor_sync(0xffffffffu, v[e], m);
            v[e] = hi ? __fsub_rn(peer, v[e]) : __fadd_rn(v[e], peer);
        }
    }
#pragma unroll
    for (int e = 0; e < 4; ++e) v[e] = __fmul_rn(v[e], WHT_SCALE);
}

// Orthonormal 128-point Sylvester WHT across a 16-lane half-warp (jj holds 8 contiguous dims 8*jj + 0..7).
__device__ __forceinline__ void wht128_half8(float (&v)[8], int jj) {
#pragma unroll
    for (int i = 0; i < 8; i += 2) {
        const float a = v[i], b = v[i + 1];
        v[i] = __fadd_rn(a, b);
        v[i + 1] = __fsub_rn(a, b);
    }
#pragma unroll
    for (int i = 0; i < 8; i += 4) {
        const float a0 = v[i], a1 = v[i + 1], b0 = v[i + 2], b1 = v[i + 3];
        v[i] = __fadd_rn(a0, b0);
        v[i + 1] = __fadd_rn(a1, b1);
        v[i + 2] = __fsub_rn(a0, b0);
        v[i + 3] = __fsub_rn(a1, b1);
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float a = v[i], b = v[i + 4];
        v[i] = __fadd_rn(a, b);
        v[i + 4] = __fsub_rn(a, b);
    }
#pragma unroll
    for (int m = 1; m <= 8; m <<= 1) {
        const bool hi = (jj & m) != 0;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const float peer = __shfl_xor_sync(0xffffffffu, v[e], m);
            v[e] = hi ? __fsub_rn(peer, v[e]) : __fadd_rn(v[e], peer);
        }
    }
#pragma unroll
    for (int e = 0; e < 8; ++e) v[e] = __fmul_rn(v[e], WHT_SCALE);
}

__device__ __forceinline__ uint32_t quant4_i8(const float (&v)[4], float& out_scale) {
    float amax = fmax_nan(fmax_nan(fabsf(v[0]), fabsf(v[1])), fmax_nan(fabsf(v[2]), fabsf(v[3])));
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) amax = fmax_nan(amax, __shfl_xor_sync(0xffffffffu, amax, m));
    if (!isfinite(amax)) {
        out_scale = amax;
        return 0x01010101u;
    }
    const float sc = __fdiv_rn(amax, 127.0f);
    out_scale = sc;
    if (sc == 0.0f) return 0u;
    const float inv = __fdiv_rn(127.0f, amax);
    const bool use_inv = isfinite(inv);
    uint32_t packed = 0u;
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        const float scaled = use_inv ? __fmul_rn(v[e], inv) : __fdiv_rn(v[e], sc);
        const int qi = __float2int_rn(fminf(fmaxf(scaled, -127.0f), 127.0f));
        packed |= static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(qi))) << (8 * e);
    }
    return packed;
}

__device__ __forceinline__ void mma_s8s8(int (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
        "{%0, %1, %2, %3};\n"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mma_u8s8(int (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
        "{%0, %1, %2, %3};\n"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) { return __byte_perm(a, b, sel); }

__device__ __forceinline__ void cp4z(void* dst, const void* src, bool read) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" ::"r"(tf_common::smem(dst)), "l"(src),
                 "r"(read ? 4 : 0));
}

__device__ __forceinline__ float lo16(uint32_t w) { return __uint_as_float(w << 16); }
__device__ __forceinline__ float hi16(uint32_t w) { return __uint_as_float(w & 0xffff0000u); }

// The low bytes of four floats rounded to integers in [-127, 255].
__device__ __forceinline__ uint32_t round4(float a, float b, float c, float d, float inv) {
    constexpr float MAGIC = 12582912.0f;
    const uint32_t x = __float_as_uint(__fmaf_rn(a, inv, MAGIC)), y = __float_as_uint(__fmaf_rn(b, inv, MAGIC));
    const uint32_t z = __float_as_uint(__fmaf_rn(c, inv, MAGIC)), w = __float_as_uint(__fmaf_rn(d, inv, MAGIC));
    return prmt(prmt(x, y, 0x0040u), prmt(z, w, 0x0040u), 0x5410u);
}

__device__ __forceinline__ float quad_max(float v) {
    v = fmax_nan(v, __shfl_xor_sync(0xffffffffu, v, 1));
    return fmax_nan(v, __shfl_xor_sync(0xffffffffu, v, 2));
}

__device__ __forceinline__ float quad_fmax(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    return fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
}

__device__ __forceinline__ float quad_umax(uint32_t v) {
    v = max(v, __shfl_xor_sync(0xffffffffu, v, 1));
    return __uint_as_float(max(v, __shfl_xor_sync(0xffffffffu, v, 2)));
}

__device__ __forceinline__ float quad_sum(float v) {
    v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 1));
    return __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 2));
}

__device__ __forceinline__ float ex2(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ float inv255(float x) {
    float y;
    asm("rcp.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
    return x > 1e-30f ? __fmul_rn(y, 255.0f) : 0.0f;
}

// Inverse WHT-128 of the output rows: lane qd holds dims 16 c + 4 qd + 2 e + s in o[c][s][2 row + e].
__device__ __forceinline__ void wht128_out(float (&o)[8][2][4], int qd) {
#pragma unroll
    for (int c = 0; c < 8; ++c)
#pragma unroll
        for (int r = 0; r < 4; r += 2) {
            const float a0 = __fadd_rn(o[c][0][r], o[c][1][r]), a1 = __fsub_rn(o[c][0][r], o[c][1][r]);
            const float b0 = __fadd_rn(o[c][0][r + 1], o[c][1][r + 1]), b1 = __fsub_rn(o[c][0][r + 1], o[c][1][r + 1]);
            o[c][0][r] = __fadd_rn(a0, b0);
            o[c][1][r] = __fadd_rn(a1, b1);
            o[c][0][r + 1] = __fsub_rn(a0, b0);
            o[c][1][r + 1] = __fsub_rn(a1, b1);
        }
#pragma unroll
    for (int m = 1; m <= 2; m <<= 1) {
        const bool hi = (qd & m) != 0;
#pragma unroll
        for (int i = 0; i < 64; ++i) {
            float& v = o[i / 8][(i / 4) % 2][i % 4];
            const float p = __shfl_xor_sync(0xffffffffu, v, m);
            v = hi ? __fsub_rn(p, v) : __fadd_rn(v, p);
        }
    }
#pragma unroll
    for (int st = 1; st <= 4; st <<= 1)
#pragma unroll
        for (int c = 0; c < 8; ++c)
            if ((c & st) == 0)
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    float &x = o[c][i / 4][i % 4], &y = o[c | st][i / 4][i % 4];
                    const float a = x, b = y;
                    x = __fadd_rn(a, b);
                    y = __fsub_rn(a, b);
                }
}

constexpr int I8_CODES = tf_prefill_attention::BN * 8, I8_SLOT = I8_CODES + tf_prefill_attention::BN / 4;
constexpr int I8_SMEM = 2 * I8_SLOT * 16;

// Prompt GQA on INT8 MMA: queries take s8 codes a row, weights times value scales u8 codes a row and tile.
template <bool GATE>
__device__ __forceinline__ void
gqa_rows_i8_wht(const __nv_bfloat16* __restrict__ q, const int8_t* __restrict__ kc, const int8_t* __restrict__ vc,
                const float* __restrict__ ks_ptr, const float* __restrict__ vs_ptr, __nv_bfloat16* __restrict__ out,
                int p0, int W, int H, int HK, int G, float scale, const int* __restrict__ PT, long long PS,
                const __nv_bfloat16* __restrict__ gate = nullptr, int gate_ld = 0) {
    using namespace tf_prefill_attention;
    constexpr int WARPS = 4, THREADS = 32 * WARPS;
    extern __shared__ uint4 smem[];
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, g = lane / 4, qd = lane % 4, mt = lane / 8;
    const int groups = G / WARPS, bid = blockIdx.x + gridDim.x * blockIdx.y;
    const int hy = bid % gridDim.y, rt = bid / gridDim.y;
    const int hk = hy / groups, head = hk * G + (hy % groups) * WARPS + warp;
    const int row0 = (gridDim.x - 1 - rt) * 16, last = min(row0 + 16, W) - 1;
    const int tiles = (p0 + last) / BN + 1, items = 2 * tiles, limit = p0 + W;

    auto stage = [&](int item) {
        const int key0 = (item / 2) * BN, into = key0 % PAGE;
        const int64_t page = (PT ? static_cast<int64_t>(PT[key0 / PAGE]) : static_cast<int64_t>(key0 / PAGE)) * PS;
        const char* codes = reinterpret_cast<const char*>((item & 1) ? vc : kc) + page;
        const char* scales = reinterpret_cast<const char*>((item & 1) ? vs_ptr : ks_ptr) + page;
        uint4* dst = smem + (item & 1) * I8_SLOT;
#pragma unroll
        for (int j = 0; j < I8_CODES / THREADS; ++j) {
            const int i = threadIdx.x + j * THREADS, r = i / 8, u = i % 8;
            cp16z(dst + sw<64>(r, u), codes + (static_cast<int64_t>(into + r) * HK + hk) * D + u * 16, key0 + r < limit);
        }
        if (threadIdx.x < BN)
            cp4z(reinterpret_cast<float*>(dst + I8_CODES) + threadIdx.x,
                 scales + (static_cast<int64_t>(into + threadIdx.x) * HK + hk) * 4, key0 + (int)threadIdx.x < limit);
    };

    const int r0 = row0 + g, r1 = r0 + 8, pos0 = p0 + r0, pos1 = pos0 + 8;
    uint32_t qa[4][4];
    float sq0, sq1;  // scores = int product * key scale * row scale
    {
        const char* qb = reinterpret_cast<const char*>(q + static_cast<int64_t>(head) * D + 4 * qd);
        const int64_t ld = static_cast<int64_t>(H) * D * 2;
        float mx[2] = {0.0f, 0.0f}, inv[2];
        auto load = [&](int s, int k) {
            return *reinterpret_cast<const uint2*>(qb + min(s ? r1 : r0, W - 1) * ld + 32 * k);
        };
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const uint2 w = load(i / 8, i % 8);
            const float lo = fmax_nan(fabsf(lo16(w.x)), fabsf(hi16(w.x))), hi = fmax_nan(fabsf(lo16(w.y)), fabsf(hi16(w.y)));
            mx[i / 8] = fmax_nan(mx[i / 8], fmax_nan(lo, hi));
        }
        const float m0 = quad_max(mx[0]), m1 = quad_max(mx[1]);
        inv[0] = m0 > 0.0f ? __fdiv_rn(127.0f, m0) : 0.0f;
        inv[1] = m1 > 0.0f ? __fdiv_rn(127.0f, m1) : 0.0f;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const uint2 w = load(i / 8, i % 8);
            qa[(i % 8) / 2][2 * (i % 2) + i / 8] = round4(lo16(w.x), hi16(w.x), lo16(w.y), hi16(w.y), inv[i / 8]);
        }
        sq0 = __fmul_rn(__fmul_rn(m0, LOG2E / 127.0f), scale);
        sq1 = __fmul_rn(__fmul_rn(m1, LOG2E / 127.0f), scale);
    }

    float o[8][2][4];
#pragma unroll
    for (int i = 0; i < 64; ++i) o[i / 8][(i / 4) % 2][i % 4] = 0.0f;
    float m0 = -1e30f, m1 = -1e30f, l0 = 0.0f, l1 = 0.0f;
    stage(0);
    commit();
    auto take = [&](int it) -> const uint4* {
        cp_wait<0>();
        __syncthreads();
        if (it + 1 < items) stage(it + 1);
        commit();
        return smem + (it & 1) * I8_SLOT;
    };

    auto step = [&](int t, auto masked) {
        constexpr bool MASK = decltype(masked)::value;
        const int kb = t * BN + 2 * qd;
        const uint4* ks = take(2 * t);
        const float* kf = reinterpret_cast<const float*>(ks + I8_CODES);
        float sc[8][4], tm0 = -INFINITY, tm1 = -INFINITY;
#pragma unroll
        for (int n = 0; n < 8; n += 2) {
            int si[2][4] = {};
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                uint32_t b[4];
                ldmatrix4(b, ks + sw<64>(8 * (n + mt / 2) + lane % 8, 2 * k + mt % 2));
                mma_s8s8(si[0], qa[k], b[0], b[1]);
                mma_s8s8(si[1], qa[k], b[2], b[3]);
            }
#pragma unroll
            for (int u = 0; u < 2; ++u) {
                const int c = 8 * (n + u);
                const float s0 = kf[c + 2 * qd], s1 = kf[c + 2 * qd + 1];
                float(&x)[4] = sc[n + u];
                x[0] = !MASK || kb + c <= pos0 ? __fmul_rn(__fmul_rn((float)si[u][0], s0), sq0) : -INFINITY;
                x[1] = !MASK || kb + c + 1 <= pos0 ? __fmul_rn(__fmul_rn((float)si[u][1], s1), sq0) : -INFINITY;
                x[2] = !MASK || kb + c <= pos1 ? __fmul_rn(__fmul_rn((float)si[u][2], s0), sq1) : -INFINITY;
                x[3] = !MASK || kb + c + 1 <= pos1 ? __fmul_rn(__fmul_rn((float)si[u][3], s1), sq1) : -INFINITY;
                tm0 = fmaxf(tm0, fmaxf(x[0], x[1]));
                tm1 = fmaxf(tm1, fmaxf(x[2], x[3]));
            }
        }
        const float n0 = fmaxf(m0, quad_fmax(tm0)), n1 = fmaxf(m1, quad_fmax(tm1));
        const float a0 = ex2(__fsub_rn(m0, n0)), a1 = ex2(__fsub_rn(m1, n1));
        m0 = n0;
        m1 = n1;

        const uint4* vs = take(2 * t + 1);
        const float* vf = reinterpret_cast<const float*>(vs + I8_CODES);
        float p0s = 0.0f, p1s = 0.0f;
        uint32_t b0 = 0u, b1 = 0u;  // largest weight * value scale, as bits: weights are >= 0 and a NaN orders last
#pragma unroll
        for (int n = 0; n < 8; ++n) {
            const float s0 = vf[8 * n + 2 * qd], s1 = vf[8 * n + 2 * qd + 1];
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const float p = ex2(__fsub_rn(sc[n][e], e < 2 ? n0 : n1));
                (e < 2 ? p0s : p1s) = __fadd_rn(e < 2 ? p0s : p1s, p);
                float w = __fmul_rn(p, e % 2 ? s1 : s0);
                if (MASK && kb + 8 * n + e % 2 > (e < 2 ? pos0 : pos1)) w = 0.0f;
                sc[n][e] = w;
                uint32_t& b = e < 2 ? b0 : b1;
                b = max(b, __float_as_uint(w));
            }
        }
        l0 = __fmaf_rn(l0, a0, quad_sum(p0s));
        l1 = __fmaf_rn(l1, a1, quad_sum(p1s));
        const float w0 = quad_umax(b0), w1 = quad_umax(b1);
        const float i0 = inv255(w0), i1 = inv255(w1);
        const float u0 = __fmul_rn(w0, 1.0f / 255.0f), u1 = __fmul_rn(w1, 1.0f / 255.0f);
        uint32_t pa[2][4];
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const float(&a)[4] = sc[4 * j + 2 * h];
                const float(&b)[4] = sc[4 * j + 2 * h + 1];
                pa[j][2 * h] = round4(a[0], a[1], b[0], b[1], i0);
                pa[j][2 * h + 1] = round4(a[2], a[3], b[2], b[3], i1);
            }
        if (__any_sync(0xffffffffu, a0 != 1.0f || a1 != 1.0f)) {  // times 1 keeps the bits: a row never sees its block
#pragma unroll
            for (int i = 0; i < 64; ++i) {
                float& v = o[i / 8][(i / 4) % 2][i % 4];
                v = __fmul_rn(v, i % 4 < 2 ? a0 : a1);
            }
        }
#pragma unroll
        for (int c = 0; c < 8; ++c) {
            int pv[2][4] = {};
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                uint32_t b[4];
                ldmatrix4t(b, vs + sw<64>(8 * (4 * j + mt) + lane % 8, c));
                mma_u8s8(pv[0], pa[j], prmt(b[0], b[1], 0x6420u), prmt(b[2], b[3], 0x6420u));
                mma_u8s8(pv[1], pa[j], prmt(b[0], b[1], 0x7531u), prmt(b[2], b[3], 0x7531u));
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) o[c][i / 4][i % 4] = __fmaf_rn((float)pv[i / 4][i % 4], i % 4 < 2 ? u0 : u1, o[c][i / 4][i % 4]);
        }
    };

    const int whole = min(tiles, (p0 + row0) / BN);
    int t = 0;
    for (; t < whole; ++t) step(t, std::false_type{});
    for (; t < tiles; ++t) step(t, std::true_type{});

    wht128_out(o, qd);
    const float d0 = __fmul_rn(tdiv(1.0f, l0), WHT_SCALE), d1 = __fmul_rn(tdiv(1.0f, l1), WHT_SCALE);
#pragma unroll
    for (int c = 0; c < 8; ++c)
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int row = r ? r1 : r0, d = head * D + 16 * c + 4 * qd;
            const float f = r ? d1 : d0;
            if (row >= W) continue;
            const float y0 = __fmul_rn(o[c][0][2 * r], f), y1 = __fmul_rn(o[c][1][2 * r], f);
            const float y2 = __fmul_rn(o[c][0][2 * r + 1], f), y3 = __fmul_rn(o[c][1][2 * r + 1], f);
            uint2 v;
            if constexpr (GATE) {
                const __nv_bfloat16* gp = gate + static_cast<int64_t>(row) * gate_ld + d;
                v = make_uint2(gqa_gate_pack(y0, y1, gp), gqa_gate_pack(y2, y3, gp + 2));
            } else {
                v = make_uint2(pack(y0, y1), pack(y2, y3));
            }
            *reinterpret_cast<uint2*>(out + static_cast<int64_t>(row) * H * D + d) = v;
        }
}

}  // namespace tf_mg_kv8
