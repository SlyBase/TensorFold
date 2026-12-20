#pragma once

// Muse Glimmer prompt products on ModelOpt NVFP4 weights, gfx12 WMMA: y = x . W^T * weight_scale_2 for 512-8192 rows.
// Exact arm: each code becomes the exact BF16 of e2m1 * e4m3 (at most 6 significant bits) once a block, in LDS; BF16
// activations; v_wmma_f32_16x16x16_bf16 sums every output's K in order into one fp32 accumulator; the global scale last.
// FP8 arm (opt-in, lossy, needs the KL gate): e2m1 * e4m3 / c rounded to e4m3 with c a column's power of two, per-row
// e4m3 activations, v_wmma_f32_16x16x16_fp8_fp8; the row and column scales last.
// Weights are read in place, in the checkpoint's layout or in the decode lane's 2304-byte records (Args::rec).

#include <hip/hip_runtime.h>

#include <cstdint>

#include "common/arch.hpp"

namespace mg_pre {

typedef __bf16 bf16x8 __attribute__((ext_vector_type(8)));
typedef float f32x8 __attribute__((ext_vector_type(8)));
typedef float f32x2 __attribute__((ext_vector_type(2)));
typedef unsigned u32x4 __attribute__((ext_vector_type(4)));
typedef unsigned u32x2 __attribute__((ext_vector_type(2)));
typedef int i32x2 __attribute__((ext_vector_type(2)));

// One projection of a launch: its columns are [n0, n0 + n) of the launch's.
struct Seg {
    const uint8_t* w;  // checkpoint: (n, k/2) e2m1 codes, low nibble the even k; records: the decode lane's records
    const uint8_t* s;  // checkpoint: (n, k/16) e4m3 group scales; records: unused (the records hold them)
    const float* c;    // FP8 arm: (n) the column's power-of-two fold; exact arm: unused
    void* y;           // (m, ldy) bf16, or fp32 when Args::y_f32
    float s2;          // weight_scale_2
    int ldy, n0, n;
};

// Up to 4 projections over the same rows (q|k|v|gate), or gate and up (the SwiGLU launch, out into seg[0].y).
struct Args {
    const uint8_t* x;  // (m, ldx) bf16; FP8 arm: (m, k) e4m3 from tf_mg_pre_quant_rows
    const float* xsc;  // FP8 arm: (m) row scales; exact arm: unused
    Seg seg[4];
    int ldx, m, n, k, nseg, y_f32, rec, pad;
};
static_assert(sizeof(Seg) == 48 && sizeof(Args) == 240, "launches/mg_prefill.zig mirrors this ABI");

// 256 x 128 outputs a block, 16 waves of 64 x 32, K steps of 64 staged bytes (32 BF16 or 64 FP8) double-buffered in
// LDS, global reads two steps ahead. Rows of a staged step are padded 64 -> 80 bytes.
constexpr int BM = 256, BN = 128, RB = 64, RS = RB + 16;
constexpr int WM = 4, WN = 4, THREADS = 32 * WM * WN, PGR = 2;
constexpr int TM = BM / WM / 16, TN = BN / WN / 16;
constexpr int ACH = BM * 4 / THREADS;  // 16-byte activation chunks a thread a step
constexpr int BAND = 4;                // row blocks a band of the launch order walks the column blocks with

__device__ __forceinline__ float e4m3f(uint32_t b) { return __builtin_amdgcn_cvt_f32_fp8(b, 0); }

// 8 codes of a word (k order) times s: e = k 0,2,4,6 and o = k 1,3,5,7, all exact in fp32.
__device__ __forceinline__ void codes8(unsigned v, float s, float* e, float* o) {
    constexpr unsigned L0 = 0x3C383000u, L1 = 0x4C484440u;  // e2m1 magnitudes 0..7 as e4m3 bytes
    const unsigned eb = __builtin_amdgcn_perm(L1, L0, v & 0x07070707u) | ((v << 4) & 0x80808080u);
    const unsigned ob = __builtin_amdgcn_perm(L1, L0, (v >> 4) & 0x07070707u) | (v & 0x80808080u);
    const f32x2 e0 = __builtin_amdgcn_cvt_pk_f32_fp8(eb, false), e1 = __builtin_amdgcn_cvt_pk_f32_fp8(eb, true);
    const f32x2 o0 = __builtin_amdgcn_cvt_pk_f32_fp8(ob, false), o1 = __builtin_amdgcn_cvt_pk_f32_fp8(ob, true);
    e[0] = e0[0] * s, e[1] = e0[1] * s, e[2] = e1[0] * s, e[3] = e1[1] * s;
    o[0] = o0[0] * s, o[1] = o0[1] * s, o[2] = o1[0] * s, o[3] = o1[1] * s;
}

// The exact arm's 8 BF16: each product's low half is zero, so the BF16 is the fp32's high half.
__device__ __forceinline__ u32x4 dq8_bf16(unsigned v, float s) {
    float e[4], o[4];
    codes8(v, s, e, o);
    u32x4 r;
#pragma unroll
    for (int i = 0; i < 4; ++i) r[i] = __builtin_amdgcn_perm(__float_as_uint(o[i]), __float_as_uint(e[i]), 0x07060302u);
    return r;
}

// The FP8 arm's 8 e4m3, rounded to nearest even.
__device__ __forceinline__ u32x2 dq8_fp8(unsigned v, float s) {
    float e[4], o[4];
    codes8(v, s, e, o);
    unsigned lo = __builtin_amdgcn_cvt_pk_fp8_f32(e[0], o[0], 0, false);
    lo = __builtin_amdgcn_cvt_pk_fp8_f32(e[1], o[1], lo, true);
    unsigned hi = __builtin_amdgcn_cvt_pk_fp8_f32(e[2], o[2], 0, false);
    hi = __builtin_amdgcn_cvt_pk_fp8_f32(e[3], o[3], hi, true);
    return u32x2{lo, hi};
}

// c10::BFloat16's round to nearest even, NaN to 0x7fc0 (ops/common.hpp's float_to_bf16).
__device__ __forceinline__ uint16_t f2bf(float f) {
    if (f != f) return 0x7fc0;
    const uint32_t u = __float_as_uint(f);
    return static_cast<uint16_t>((u + (((u >> 16) & 1u) + 0x7fffu)) >> 16);
}
__device__ __forceinline__ float bf2f(uint16_t h) { return __uint_as_float(static_cast<uint32_t>(h) << 16); }
__device__ __forceinline__ float silu(float x) { return x / (1.0f + expf(-x)); }

// The served tile; a planted control flips one of these (contract: each must go red).
struct Exact {
    static constexpr bool ordered = true;    // the K loop's barriers order LDS
    static constexpr bool full_tail = true;  // the last K step is summed
    static constexpr bool fp32_sums = true;  // the accumulators stay fp32 between K steps
    static constexpr bool keep_nan = true;   // a NaN product is stored as NaN
    static constexpr bool round_gu = true;   // SwiGLU's gate and up products are rounded to bf16 first
};

template <class Fault>
__device__ __forceinline__ void lds_sync() {
    if constexpr (Fault::ordered) {
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
        __builtin_amdgcn_s_barrier();
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
    }
}

// Block (x, y) in launch order takes tile (bx, by): bands of BAND row blocks share each column block's weights.
__device__ __forceinline__ void band(int& bx, int& by) {
    const int cols = gridDim.x, rows = gridDim.y;
    const int b = blockIdx.y * cols + blockIdx.x;
    const int first = b / (BAND * cols) * BAND;
    const int in_band = b % (BAND * cols);
    const int height = min(BAND, rows - first);
    by = first + in_band % height;
    bx = in_band / height;
}

// PAIR: seg[0] gate and seg[1] up of BN / 2 features a block, out = bf16(bf16(silu(g)) * u) with g and u the bf16
// products (ops/elementwise.hpp's tf_silu_mul on bf16 operands). F8: the FP8 arm.
template <bool PAIR, bool F8, bool REC, class Fault>
__device__ __forceinline__ void gemm_body(const Args& a, uint8_t (*xs)[BM * RS], uint8_t (*ws)[BN * RS]) {
    constexpr int E = F8 ? 1 : 2;           // operand bytes
    constexpr int KS = RB / E;              // K a step
    constexpr int WPC = KS / 8;             // code words a column a step
    constexpr int BU = BN * WPC / THREADS;  // code words a thread a step
    constexpr int KK = 16 * E;              // bytes of a WMMA's K
    static_assert(ACH >= 1 && BU >= 1, "staging divides the block");
    int bx, by;
    band(bx, by);
    const int m0 = by * BM, n0 = bx * BN;
    const int tid = threadIdx.x, lane = tid & 31;
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int wr = wave / WN, wc = wave % WN;
    const int K = a.k;

    // constant-index selection keeps the descriptors out of scratch
    int si = 0;
    if constexpr (!PAIR) {
#pragma unroll
        for (int q = 1; q < 4; ++q)
            if (q < a.nseg && n0 >= a.seg[q].n0) si = q;
    }
    const Seg sg = (si == 0) ? a.seg[0] : (si == 1) ? a.seg[1] : (si == 2) ? a.seg[2] : a.seg[3];

    // Word u of a step: column u / WPC, its word u % WPC. Record (t, b) sits at (t * K/256 + b) * 2304: four 512-byte
    // code pieces (lane l: column 16t + l%16, K 256b + 128(l/16) + 32q, 16 bytes) then 256 bytes of scales (lane l:
    // groups 16b + 8(l/16) on); the offsets here are step 0's, fetch adds the step's.
    const uint8_t* wrow[BU];
    const uint8_t* srow[BU];
    float cfold[BU];
#pragma unroll
    for (int q = 0; q < BU; ++q) {
        const int u = tid + q * THREADS, c = u / WPC, w = u % WPC;
        const Seg* p = &sg;
        int col = n0 - sg.n0 + c;
        if constexpr (PAIR) {
            p = c < BN / 2 ? &a.seg[0] : &a.seg[1];
            col = n0 / 2 + (c & (BN / 2 - 1));
        }
        if constexpr (REC) {
            const long long rec = static_cast<long long>(col >> 4) * (K / 256) * 2304;
            wrow[q] = p->w + rec + (col & 15) * 16 + 4 * (w & 3) + 512 * (w >> 2);
            srow[q] = p->w + rec + 2048 + (col & 15) * 8 + (w >> 1);
        } else {
            wrow[q] = p->w + static_cast<long long>(col) * (K / 2) + 4 * w;
            srow[q] = p->s + static_cast<long long>(col) * (K / 16) + (w >> 1);
        }
        cfold[q] = F8 ? 1.0f / p->c[col] : 1.0f;
    }
    const u32x4* xsrc[ACH];
#pragma unroll
    for (int q = 0; q < ACH; ++q) {
        const int p = tid + q * THREADS;
        const int r = m0 + (p >> 2);
        xsrc[q] = reinterpret_cast<const u32x4*>(a.x + static_cast<long long>(r < a.m ? r : a.m - 1) * a.ldx * E) + (p & 3);
    }
    u32x4 rx[PGR][ACH];
    unsigned rw[PGR][BU], rs[PGR][BU];
    auto fetch = [&](int s, int sl) {
#pragma unroll
        for (int q = 0; q < ACH; ++q) rx[sl][q] = xsrc[q][s * 4];
#pragma unroll
        for (int q = 0; q < BU; ++q) {
            if constexpr (REC) {
                const int kb = s * KS, p32 = (kb & 255) >> 5;  // the step's 32-K piece in its block
                const long long rb = static_cast<long long>(kb >> 8) * 2304;
                rw[sl][q] = *reinterpret_cast<const unsigned*>(wrow[q] + rb + 256 * (p32 >> 2) + 512 * (p32 & 3));
                rs[sl][q] = srow[q][rb + 128 * (p32 >> 2) + 2 * (p32 & 3)];
            } else {
                rw[sl][q] = *reinterpret_cast<const unsigned*>(wrow[q] + s * (KS / 2));
                rs[sl][q] = srow[q][s * (KS / 16)];
            }
        }
    };
    auto stash = [&](int buf, int sl) {
#pragma unroll
        for (int q = 0; q < ACH; ++q) {
            const int p = tid + q * THREADS;
            *reinterpret_cast<u32x4*>(&xs[buf][(p >> 2) * RS + 16 * (p & 3)]) = rx[sl][q];
        }
#pragma unroll
        for (int q = 0; q < BU; ++q) {
            const int u = tid + q * THREADS, c = u / WPC, w = u % WPC;
            const float s = e4m3f(rs[sl][q]) * cfold[q];
            if constexpr (F8) *reinterpret_cast<u32x2*>(&ws[buf][c * RS + 8 * w]) = dq8_fp8(rw[sl][q], s);
            else *reinterpret_cast<u32x4*>(&ws[buf][c * RS + 16 * w]) = dq8_bf16(rw[sl][q], s);
        }
    };

    f32x8 acc[TM][TN];
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) acc[i][j] = f32x8{};
    const int steps = Fault::full_tail ? K / KS : K / KS - 1;
    const int arow = wr * (BM / WM) + (lane & 15);
    const int koff = (KK / 2) * (lane >> 4);
    int brow[TN];
#pragma unroll
    for (int j = 0; j < TN; ++j) {
        if constexpr (PAIR) brow[j] = (j < TN / 2 ? 0 : BN / 2) + wc * (BN / WN / 2) + 16 * (j % (TN / 2)) + (lane & 15);
        else brow[j] = wc * (BN / WN) + 16 * j + (lane & 15);
    }
    // gfx12 wave32 operands: A lane l holds row l%16 at k 8(l/16)..+8 (FP8: 8 bytes, BF16: 16), B column l%16 alike;
    // D lane l element e is row 8(l/16) + e, column l%16.
#pragma unroll
    for (int d = 0; d < PGR; ++d)
        if (d < steps) fetch(d, d);
    stash(0, 0);
    lds_sync<Fault>();
    for (int s0 = 0; s0 < steps; s0 += PGR) {
#pragma unroll
        for (int d = 0; d < PGR; ++d) {
            const int s = s0 + d;
            if (s >= steps) break;
            const int buf = s & 1;
            if (s + PGR < steps) fetch(s + PGR, d);
#pragma unroll
            for (int kk = 0; kk < RB; kk += KK) {
                if constexpr (F8) {
                    i32x2 av[TM], bv[TN];
#pragma unroll
                    for (int i = 0; i < TM; ++i) av[i] = *reinterpret_cast<const i32x2*>(&xs[buf][(arow + 16 * i) * RS + kk + koff]);
#pragma unroll
                    for (int j = 0; j < TN; ++j) bv[j] = *reinterpret_cast<const i32x2*>(&ws[buf][brow[j] * RS + kk + koff]);
#pragma unroll
                    for (int i = 0; i < TM; ++i)
#pragma unroll
                        for (int j = 0; j < TN; ++j) acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(av[i], bv[j], acc[i][j]);
                } else {
                    bf16x8 av[TM], bv[TN];
#pragma unroll
                    for (int i = 0; i < TM; ++i) av[i] = *reinterpret_cast<const bf16x8*>(&xs[buf][(arow + 16 * i) * RS + kk + koff]);
#pragma unroll
                    for (int j = 0; j < TN; ++j) bv[j] = *reinterpret_cast<const bf16x8*>(&ws[buf][brow[j] * RS + kk + koff]);
#pragma unroll
                    for (int i = 0; i < TM; ++i)
#pragma unroll
                        for (int j = 0; j < TN; ++j) acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(av[i], bv[j], acc[i][j]);
                }
            }
            if constexpr (!Fault::fp32_sums) {
#pragma unroll
                for (int i = 0; i < TM; ++i)
#pragma unroll
                    for (int j = 0; j < TN; ++j)
#pragma unroll
                        for (int e = 0; e < 8; ++e) acc[i][j][e] = bf2f(f2bf(acc[i][j][e]));
            }
            if (s + 1 < steps) stash(buf ^ 1, (d + 1) % PGR);
            lds_sync<Fault>();
        }
    }
    const int rbase = m0 + wr * (BM / WM) + 8 * (lane >> 4);
    if constexpr (PAIR) {
        uint16_t* y = static_cast<uint16_t*>(a.seg[0].y);
#pragma unroll
        for (int j = 0; j < TN / 2; ++j) {
            const int f = n0 / 2 + wc * (BN / WN / 2) + 16 * j + (lane & 15);
            const float fg = a.seg[0].s2 * (F8 ? a.seg[0].c[f] : 1.0f), fu = a.seg[1].s2 * (F8 ? a.seg[1].c[f] : 1.0f);
#pragma unroll
            for (int i = 0; i < TM; ++i)
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int row = rbase + 16 * i + e;
                    if (row >= a.m) continue;
                    const float xr = F8 ? a.xsc[row] : 1.0f;
                    float g = acc[i][j][e] * fg * xr, u = acc[i][j + TN / 2][e] * fu * xr;
                    if constexpr (Fault::round_gu) g = bf2f(f2bf(g)), u = bf2f(f2bf(u));
                    y[static_cast<long long>(row) * a.seg[0].ldy + f] = f2bf(bf2f(f2bf(silu(g))) * u);
                }
        }
    } else {
#pragma unroll
        for (int j = 0; j < TN; ++j) {
            const int col = n0 - sg.n0 + wc * (BN / WN) + 16 * j + (lane & 15);
            const float fc = sg.s2 * (F8 ? sg.c[col] : 1.0f);
#pragma unroll
            for (int i = 0; i < TM; ++i)
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int row = rbase + 16 * i + e;
                    if (row >= a.m) continue;
                    float v = acc[i][j][e] * fc * (F8 ? a.xsc[row] : 1.0f);
                    if constexpr (!Fault::keep_nan) v = v == v ? v : 0.0f;
                    const long long at = static_cast<long long>(row) * sg.ldy + col;
                    if (a.y_f32) static_cast<float*>(sg.y)[at] = v;
                    else static_cast<uint16_t*>(sg.y)[at] = f2bf(v);
                }
        }
    }
}

// The layout is a launch argument; each layout gets its own loop, both on the same LDS.
template <bool PAIR, bool F8, class Fault = Exact>
__device__ __forceinline__ void gemm(const Args& a) {
    __shared__ __attribute__((aligned(16))) uint8_t xs[2][BM * RS];
    __shared__ __attribute__((aligned(16))) uint8_t ws[2][BN * RS];
    if (a.rec) gemm_body<PAIR, F8, true, Fault>(a, xs, ws);
    else gemm_body<PAIR, F8, false, Fault>(a, xs, ws);
}

// The FP8 arm's activations: row r's e4m3 codes q = rne(x / sc[r]) with sc[r] = amax / 448 (1 for a zero row).
// One 256-thread block a row; k even.
__device__ __forceinline__ void quant_rows(const uint16_t* x, int ldx, int k, uint8_t* q, float* sc) {
    const int r = blockIdx.x;
    const uint16_t* xr = x + static_cast<long long>(r) * ldx;
    float m = 0.f;
    for (int i = threadIdx.x; i < k; i += blockDim.x) m = fmaxf(m, fabsf(bf2f(xr[i])));
    __shared__ float red[8];
    for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor(m, o));
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = m;
    __syncthreads();
    m = 0.f;
    for (int i = 0; i < static_cast<int>(blockDim.x >> 5); ++i) m = fmaxf(m, red[i]);
    const float s = m > 0.f ? m / 448.f : 1.f, inv = 1.f / s;
    if (threadIdx.x == 0) sc[r] = s;
    for (int i = 2 * threadIdx.x; i < k; i += 2 * blockDim.x) {
        const unsigned p = __builtin_amdgcn_cvt_pk_fp8_f32(bf2f(xr[i]) * inv, bf2f(xr[i + 1]) * inv, 0, false);
        *reinterpret_cast<uint16_t*>(q + static_cast<long long>(r) * k + i) = static_cast<uint16_t>(p);
    }
}

}  // namespace mg_pre
