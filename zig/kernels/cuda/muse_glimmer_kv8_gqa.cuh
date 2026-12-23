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

constexpr int I8_HEADS = 4, I8_CODES = tf_prefill_attention::BN * 8;  // uint4 units
constexpr int I8_VSLOT = I8_CODES + tf_prefill_attention::BN / 2, I8_V0 = 2 * I8_CODES;
constexpr int I8_SMEM = (I8_V0 + 2 * I8_VSLOT) * 16;

// Prompt GQA on INT8 MMA, u8 weights a row and tile: tile t + 1's key products run between tile t's softmax math.
template <bool GATE>
__device__ __forceinline__ void
gqa_rows_i8_wht(const __nv_bfloat16* __restrict__ q, const int8_t* __restrict__ kc, const int8_t* __restrict__ vc,
                const float* __restrict__ ks_ptr, const float* __restrict__ vs_ptr, __nv_bfloat16* __restrict__ out,
                int p0, int W, int H, int HK, int G, float scale, const int* __restrict__ PT, long long PS,
                const __nv_bfloat16* __restrict__ gate = nullptr, int gate_ld = 0) {
    using namespace tf_prefill_attention;
    constexpr int THREADS = 32 * I8_HEADS;
    extern __shared__ uint4 smem[];
    const int tid = threadIdx.x, hw = tid / 32, lane = tid % 32, g = lane / 4, qd = lane % 4, mt = lane / 8;
    const int groups = G / I8_HEADS, bid = blockIdx.x + gridDim.x * blockIdx.y;
    const int hy = bid % gridDim.y, rt = bid / gridDim.y;
    const int hk = hy / groups, head = hk * G + (hy % groups) * I8_HEADS + hw;
    const int row0 = (gridDim.x - 1 - rt) * 16, last = min(row0 + 16, W) - 1;
    const int tiles = (p0 + last) / BN + 1, whole = min(tiles, (p0 + row0) / BN);
    const int r0 = row0 + g, r1 = r0 + 8, pos0 = p0 + r0, pos1 = pos0 + 8;

    // A tile sits in one page, whose rows past the prompt are masked: every copy reads the page whole.
    const int cr = tid / 8, at = sw<64>(cr, tid % 8), sk = tid % BN;
    const int64_t row = static_cast<int64_t>(HK) * D, code = cr * row + hk * D + (tid % 8) * 16;
    const char* const kp = reinterpret_cast<const char*>(kc) + code;
    const char* const vp = reinterpret_cast<const char*>(vc) + code;
    const char* const sp =
        reinterpret_cast<const char*>(tid < BN ? ks_ptr : vs_ptr) + (static_cast<int64_t>(sk) * HK + hk) * 4;
    auto page_of = [&](int t) {
        const int pg = min(t, tiles - 1) / (PAGE / BN);
        return (PT ? static_cast<int64_t>(PT[pg]) : static_cast<int64_t>(pg)) * PS;
    };
    auto stage = [&](const char* src, uint4* dst, int t) {
        src += (t % (PAGE / BN)) * (BN * row);
#pragma unroll
        for (int j = 0; j < I8_CODES / THREADS; ++j)
            tf_common::cp16(dst + at + j * THREADS, src + j * (THREADS / 8) * row);
    };
    auto stage_keys = [&](int t, int64_t page) { stage(kp + page, smem + (t & 1) * I8_CODES, t); };
    auto stage_values = [&](int t, int64_t page) {
        uint4* dst = smem + I8_V0 + (t & 1) * I8_VSLOT;
        stage(vp + page, dst, t);
        if (tid < 2 * BN)
            tf_common::cp4(reinterpret_cast<float*>(dst + I8_CODES) + tid,
                           sp + page + (t % (PAGE / BN)) * (BN * HK * 4));
    };
    int64_t page1 = page_of(1), page2 = page_of(2);  // of tiles t + 1 and t + 2
    stage_keys(0, page_of(0));
    commit();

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
    int si[8][4];

    // Products i = 0 .. 15 of a tile's keys: inputs 32 (i / 4) .. + 31 of keys 16 (i % 4) .. + 15.
    auto keys = [&](const uint4* ks, int (&d)[8][4], int i) {
        const int k = i / 4, n = 2 * (i % 4);
        if (k == 0) {
#pragma unroll
            for (int e = 0; e < 8; ++e) d[n + e / 4][e % 4] = 0;
        }
        uint32_t b[4];
        ldmatrix4(b, ks + sw<64>(8 * (n + mt / 2) + lane % 8, 2 * k + mt % 2));
        mma_s8s8(d[n], qa[k], b[0], b[1]);
        mma_s8s8(d[n + 1], qa[k], b[2], b[3]);
    };

    cp_wait<0>();
    __syncthreads();
    stage_values(0, page_of(0));
    if (1 < tiles) stage_keys(1, page1);
    commit();
#pragma unroll
    for (int i = 0; i < 16; ++i) keys(smem, si, i);

    auto step = [&](int t, auto masked) {
        constexpr bool MASK = decltype(masked)::value;
        cp_wait<0>();
        __syncthreads();
        if (t + 1 < tiles) stage_values(t + 1, page1);
        if (t + 2 < tiles) stage_keys(t + 2, page2);
        commit();
        page1 = page2;
        page2 = page_of(t + 3);

        const int kb = t * BN + 2 * qd;
        const uint4 *ks = smem + ((t + 1) & 1) * I8_CODES, *vs = smem + I8_V0 + (t & 1) * I8_VSLOT;
        const float *kf = reinterpret_cast<const float*>(vs + I8_CODES), *vf = kf + BN;
        int sn[8][4];
        float sc[8][4], tm0 = -INFINITY, tm1 = -INFINITY;
#pragma unroll
        for (int n = 0; n < 8; ++n) {
            if (n % 2 == 0 || n > 5) keys(ks, sn, n < 6 ? n / 2 : n - 3);
            const int c = 8 * n;
            const float s0 = kf[c + 2 * qd], s1 = kf[c + 2 * qd + 1];
            float(&x)[4] = sc[n];
            x[0] = !MASK || kb + c <= pos0 ? __fmul_rn(__fmul_rn((float)si[n][0], s0), sq0) : -INFINITY;
            x[1] = !MASK || kb + c + 1 <= pos0 ? __fmul_rn(__fmul_rn((float)si[n][1], s1), sq0) : -INFINITY;
            x[2] = !MASK || kb + c <= pos1 ? __fmul_rn(__fmul_rn((float)si[n][2], s0), sq1) : -INFINITY;
            x[3] = !MASK || kb + c + 1 <= pos1 ? __fmul_rn(__fmul_rn((float)si[n][3], s1), sq1) : -INFINITY;
            tm0 = fmaxf(tm0, fmaxf(x[0], x[1]));
            tm1 = fmaxf(tm1, fmaxf(x[2], x[3]));
        }
        keys(ks, sn, 5);
        const float n0 = fmaxf(m0, quad_fmax(tm0)), n1 = fmaxf(m1, quad_fmax(tm1));
        const float a0 = ex2(__fsub_rn(m0, n0)), a1 = ex2(__fsub_rn(m1, n1));
        m0 = n0;
        m1 = n1;
        keys(ks, sn, 6);
        float p0s = 0.0f, p1s = 0.0f;
        uint32_t b0 = 0u, b1 = 0u;  // largest weight * value scale, as bits: weights are >= 0 and a NaN orders last
#pragma unroll
        for (int n = 0; n < 8; ++n) {
            if (n < 6) keys(ks, sn, 7 + n);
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
        keys(ks, sn, 13);
        l0 = __fmaf_rn(l0, a0, quad_sum(p0s));
        l1 = __fmaf_rn(l1, a1, quad_sum(p1s));
        const float w0 = quad_umax(b0), w1 = quad_umax(b1);
        const float i0 = inv255(w0), i1 = inv255(w1);
        const float u0 = __fmul_rn(w0, 1.0f / 255.0f), u1 = __fmul_rn(w1, 1.0f / 255.0f);
        uint32_t pa[2][4];
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            keys(ks, sn, 14 + j);
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const float(&a)[4] = sc[4 * j + 2 * h];
                const float(&b)[4] = sc[4 * j + 2 * h + 1];
                pa[j][2 * h] = round4(a[0], a[1], b[0], b[1], i0);
                pa[j][2 * h + 1] = round4(a[2], a[3], b[2], b[3], i1);
            }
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
            for (int i = 0; i < 8; ++i)
                o[c][i / 4][i % 4] = __fmaf_rn((float)pv[i / 4][i % 4], i % 4 < 2 ? u0 : u1, o[c][i / 4][i % 4]);
        }
#pragma unroll
        for (int i = 0; i < 32; ++i) si[i / 4][i % 4] = sn[i / 4][i % 4];
    };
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
