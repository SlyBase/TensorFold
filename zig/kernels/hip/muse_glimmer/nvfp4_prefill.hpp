#pragma once

// Muse Glimmer prompt products on ModelOpt NVFP4 weights, gfx12 WMMA: y = x . W^T * weight_scale_2 for 512-8192 rows.
// Exact arm: each code becomes the exact BF16 of e2m1 * e4m3 (at most 6 significant bits) once a block, in fragment-order
// LDS (32 KiB BF16 / 16 KiB FP8, zero bank conflicts); BF16 activations; v_wmma_f32_16x16x16_bf16 sums every output's K
// in order into one fp32 accumulator; the global scale last.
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

// 256 x 128 outputs a block of 8 waves, <=192 VGPRs and <=32 KiB LDS so 2 blocks fit per gfx12 CU (16 waves/CU).
// Weights: K steps of 64; each thread reads 16 code bytes (u32x4) + 2 scale bytes (u16) and dequantises 4 words into
// conflict-free fragment-order LDS ws[2][4][8][32] (BF16: 32 KiB, FP8: 16 KiB), interleaved with WMMA compute.
// The exact arm's tall blocks take 512 rows on 16 waves: twice the products a weight unpacked, 2 words a thread.
constexpr int BN = 128, NW = 8, THREADS = 32 * NW, TALL = 16;
constexpr int KS = 64, NK = 4;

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
    } else if (threadIdx.x & 128) {
        __builtin_amdgcn_s_sleep(127);  // half the waves stage late, so the control is red on every run
    }
}

// Block (x, y) in launch order takes tile (bx, by): bands of BAND row blocks share each column block's weights.
template <int BAND>
__device__ __forceinline__ void band(int& bx, int& by) {
    const int cols = gridDim.x, rows = gridDim.y;
    const int b = blockIdx.y * cols + blockIdx.x;
    const int first = b / (BAND * cols) * BAND;
    const int in_band = b % (BAND * cols);
    const int height = min(BAND, rows - first);
    by = first + in_band % height;
    bx = in_band / height;
}

template <bool F8>
struct Operand {
    using x_t = u32x4;
    using b_t = bf16x8;
    using s_t = u32x4;
};
template <>
struct Operand<true> {
    using x_t = i32x2;
    using b_t = i32x2;
    using s_t = u32x2;
};

// The code words a thread reads a step: both scale groups of its 32 K, or one (tall blocks).
template <bool WHOLE>
struct Codes {
    using type = u32x4;
};
template <>
struct Codes<false> {
    using type = u32x2;
};

// 8x1 waves (TM=2, TN=8): BF16 double-buffers X, FP8 single-buffers X; all 4 GEMMs <=192 VGPRs, 0 spills, 2 WG/CU.
// PAIR: seg[0] gate and seg[1] up of BN / 2 features a block, out = bf16(bf16(silu(g)) * u) with g and u the bf16
// products (ops/elementwise.hpp's tf_silu_mul on bf16 operands). F8: the FP8 arm.
template <bool PAIR, bool F8, bool REC, class Fault, int NW>
__device__ __forceinline__ void gemm_body(const Args& a, typename Operand<F8>::s_t (*ws)[NK * 8 * 32]) {
    static_assert(NW == 8 || (NW == TALL && !F8));
    constexpr bool WHOLE = NW == 8;  // a thread unpacks both scale groups of its 32 K, or one of them
    constexpr int WN = 1;
    constexpr int BM = 32 * NW, BAND = (WHOLE || PAIR) ? 4 : 1;
    constexpr bool DBLX = !F8;
    constexpr int WM = NW / WN;
    constexpr int TM = BM / WM / 16;
    constexpr int TN = BN / WN / 16;
    constexpr int E = F8 ? 1 : 2;
    constexpr int RB = F8 ? 64 : 128;
    constexpr int KK = 16 * E;
    using XV = typename Operand<F8>::x_t;
    using BV = typename Operand<F8>::b_t;

    int bx, by;
    band<BAND>(bx, by);
    const int m0 = by * BM, n0 = bx * BN;
    const int tid = threadIdx.x, lane = tid & 31;
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int wm = (WN == 1) ? wave : (wave >> 1);
    const int wn = (WN == 1) ? 0 : (wave & 1);
    const int K = a.k;

    // constant-index selection keeps the descriptors out of scratch
    int si = 0;
    if constexpr (!PAIR) {
#pragma unroll
        for (int q = 1; q < 4; ++q)
            if (q < a.nseg && n0 >= a.seg[q].n0) si = q;
    }
    const Seg sg = (si == 0) ? a.seg[0] : (si == 1) ? a.seg[1] : (si == 2) ? a.seg[2] : a.seg[3];

    // BU = 1: thread tid reads 16 code bytes (32 nibbles = 4 words) + 2 scale bytes for column c = tid & 127,
    // half_k = tid >> 7 (0: k 0..31, 1: k 32..63). In REC mode sptr = wptr + sdelta avoids a second 64-bit pointer.
    const int c = tid & 127;
    const int hk = WHOLE ? tid >> 7 : (tid >> 7) & 1;
    const int part = WHOLE ? 0 : tid >> 8;  // tall blocks: which 16 of the 32 K, a scale byte each
    const Seg* wp = &sg;
    int wcol = n0 - sg.n0 + c;
    if constexpr (PAIR) {
        wp = c < 64 ? &a.seg[0] : &a.seg[1];
        wcol = n0 / 2 + (c & 63);
    }
    const uint8_t* wptr;
    const uint8_t* sptr = nullptr;
    const int sdelta = 2048 - (wcol & 15) * 8 - hk * 510;
    if constexpr (REC) {
        const long long rec = static_cast<long long>(wcol >> 4) * (K / 256) * 2304;
        wptr = wp->w + rec + (wcol & 15) * 16 + hk * 512;
    } else {
        wptr = wp->w + static_cast<long long>(wcol) * (K / 2) + hk * 16;
        sptr = wp->s + static_cast<long long>(wcol) * (K / 16) + hk * 2;
    }
    const float cfold = F8 ? (1.0f / wp->c[wcol]) : 1.0f;
    // Fragment-order LDS index of word 0: (kk=2*hk+part)*256 + (nb=c>>4)*32 + (cn=c&15); no bank conflicts either way.
    const int w_lds0 = (2 * hk + part) * 256 + ((c >> 4) * 32) + (c & 15);
    auto nb_of = [&](int j) -> int {
        if constexpr (PAIR && WN == 2) return (j & 1) + wn * 2 + (j >= 2 ? 4 : 0);
        else return wn * TN + j;
    };

    const uint8_t* xrow[TM];
#pragma unroll
    for (int i = 0; i < TM; ++i) {
        const int r = m0 + wm * (TM * 16) + 16 * i + (lane & 15);
        xrow[i] = a.x + static_cast<long long>(r < a.m ? r : a.m - 1) * a.ldx * E + (KK / 2) * (lane >> 4);
    }

    using RW = typename Codes<WHOLE>::type;
    RW rw;
    uint32_t rs;
    auto wfetch_rel = [&](int rel) {
        if constexpr (REC) {
            const long long rb = static_cast<long long>(rel >> 2) * 2304;
            const int sub = rel & 3;
            const int wo = (sub == 0) ? 0 : (sub == 1) ? 1024 : (sub == 2) ? 256 : 1280;
            const int so = (sub == 0) ? 0 : (sub == 1) ? 4 : (sub == 2) ? 128 : 132;
            rw = *reinterpret_cast<const RW*>(wptr + rb + wo + 8 * part);
            rs = *reinterpret_cast<const uint16_t*>(wptr + rb + sdelta + so);
        } else {
            rw = *reinterpret_cast<const RW*>(wptr + static_cast<long long>(rel) * 32 + 8 * part);
            rs = *reinterpret_cast<const uint16_t*>(sptr + static_cast<long long>(rel) * 4);
        }
    };
    auto stash_w = [&](int buf, int idx, unsigned word, float sc) {
        if constexpr (F8) ws[buf][idx] = dq8_fp8(word, sc);
        else ws[buf][idx] = dq8_bf16(word, sc);
    };
    auto scale0 = [&]() { return e4m3f((WHOLE ? rs : rs >> (8 * part)) & 0xffu) * cfold; };
    auto scale1 = [&]() { return WHOLE ? e4m3f(rs >> 8) * cfold : 0.f; };
    // word h of the thread's second scale group; tall blocks leave it to the other 256 threads
    auto stash_hi = [&](int buf, int h, float sc) {
        if constexpr (WHOLE) stash_w(buf, w_lds0 + 256 + 16 * h, rw[2 + h], sc);
    };

    f32x8 acc[TM][TN];
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) acc[i][j] = f32x8{};

    const int steps = Fault::full_tail ? K / KS : K / KS - 1;
    if (steps > 0) {
        wfetch_rel(0);
        {
            const float s0 = scale0();
            const float s1 = scale1();
            stash_w(0, w_lds0, rw[0], s0);
            stash_w(0, w_lds0 + 16, rw[1], s0);
            stash_hi(0, 0, s1);
            stash_hi(0, 1, s1);
        }
        lds_sync<Fault>();
        if (1 < steps) wfetch_rel(1);

        XV rx[DBLX ? 2 : 1][TM];
        auto xload_rel = [&](int slot, int byte_off) {
#pragma unroll
            for (int i = 0; i < TM; ++i) rx[slot][i] = *reinterpret_cast<const XV*>(xrow[i] + byte_off);
        };
        xload_rel(0, 0);
        if constexpr (DBLX) xload_rel(1, KK);

        auto round_acc = [&]() {
            if constexpr (!Fault::fp32_sums) {
#pragma unroll
                for (int i = 0; i < TM; ++i)
#pragma unroll
                    for (int j = 0; j < TN; ++j)
#pragma unroll
                        for (int e = 0; e < 8; ++e) acc[i][j][e] = bf2f(f2bf(acc[i][j][e]));
            }
        };

        auto run_step = [&](int rel, int buf, bool has_next, bool has_w2) {
            float s0 = 0.f, s1 = 0.f;
            if constexpr (!F8 && !WHOLE && REC) {
                BV bv[2];
                bv[0] = __builtin_bit_cast(BV, ws[buf][nb_of(0) * 32 + lane]);
#pragma unroll
                for (int kk = 0; kk < NK; ++kk) {
                    const int cur = kk & 1;
                    if (kk == 1 && has_next) s0 = scale0();
#pragma unroll
                    for (int j = 0; j < TN; ++j) {
                        const int bcur = j & 1, bnxt = bcur ^ 1;
                        if (j + 1 < TN) bv[bnxt] = __builtin_bit_cast(BV, ws[buf][kk * 256 + nb_of(j + 1) * 32 + lane]);
                        else if (kk + 1 < NK) bv[bnxt] = __builtin_bit_cast(BV, ws[buf][(kk + 1) * 256 + nb_of(0) * 32 + lane]);
                        if (j == 0 && has_next && kk == 1) stash_w(buf ^ 1, w_lds0, rw[0], s0);
                        else if (j == 2 && has_next && kk == 1) stash_w(buf ^ 1, w_lds0 + 16, rw[1], s0);
                        if ((j & 1) == 0) __builtin_amdgcn_sched_barrier(0);
#pragma unroll
                        for (int i = 0; i < TM; ++i) {
                            const bf16x8 av = __builtin_bit_cast(bf16x8, rx[cur][i]);
                            acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(av, bv[bcur], acc[i][j]);
                        }
                    }
                    __builtin_amdgcn_sched_barrier(0);
                    if (kk + 2 < NK) xload_rel(cur, rel * RB + (kk + 2) * KK);
                    else if (has_next) xload_rel(cur, (rel + 1) * RB + (kk - 2) * KK);
                    if (kk == 2 && has_w2) wfetch_rel(rel + 2);
                }
            } else {
#pragma unroll
                for (int kk = 0; kk < NK; ++kk) {
                    const int cur = DBLX ? (kk & 1) : 0;
                    if (kk == 1 && has_next) {
                        s0 = scale0();
                        s1 = scale1();
                    }
                    BV bv[2];
#pragma unroll
                    for (int jb = 0; jb < TN; jb += 2) {
                        bv[0] = __builtin_bit_cast(BV, ws[buf][kk * 256 + nb_of(jb) * 32 + lane]);
                        bv[1] = __builtin_bit_cast(BV, ws[buf][kk * 256 + nb_of(jb + 1) * 32 + lane]);
                        if (jb == 0 && has_next) {
                            if (kk == 1) stash_w(buf ^ 1, w_lds0, rw[0], s0);
                            else if (kk == 2) stash_hi(buf ^ 1, 0, s1);
                        } else if (jb == 2 && has_next) {
                            if (kk == 1) stash_w(buf ^ 1, w_lds0 + 16, rw[1], s0);
                            else if (kk == 2) stash_hi(buf ^ 1, 1, s1);
                        }
#pragma unroll
                        for (int i = 0; i < TM; ++i) {
                            if constexpr (F8) {
                                acc[i][jb] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(rx[cur][i], bv[0], acc[i][jb]);
                                acc[i][jb + 1] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(rx[cur][i], bv[1], acc[i][jb + 1]);
                            } else {
                                const bf16x8 av = __builtin_bit_cast(bf16x8, rx[cur][i]);
                                acc[i][jb] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(av, bv[0], acc[i][jb]);
                                acc[i][jb + 1] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(av, bv[1], acc[i][jb + 1]);
                            }
                        }
                    }
                    if constexpr (DBLX) {
                        if (kk + 2 < NK) xload_rel(cur, rel * RB + (kk + 2) * KK);
                        else if (has_next) xload_rel(cur, (rel + 1) * RB + (kk - 2) * KK);
                    } else {
                        if (kk + 1 < NK) xload_rel(0, rel * RB + (kk + 1) * KK);
                        else if (has_next) xload_rel(0, (rel + 1) * RB);
                    }
                    if (kk == 2 && has_w2) wfetch_rel(rel + 2);
                }
            }
            round_acc();
            if (has_next) lds_sync<Fault>();
        };

        int s = 0;
        for (; s + 4 <= steps - 2; s += 4) {
            run_step(0, 0, true, true);
            run_step(1, 1, true, true);
            run_step(2, 0, true, true);
            run_step(3, 1, true, true);
#pragma unroll
            for (int i = 0; i < TM; ++i) xrow[i] += 4 * RB;
            if constexpr (REC) {
                wptr += 2304;
            } else {
                wptr += 128;
                sptr += 16;
            }
        }
#pragma nounroll
        for (int t = 0; s + t < steps; ++t) {
            const int buf = (s + t) & 1;
            const bool hn = (s + t + 1 < steps);
            const bool hw2 = (s + t + 2 < steps);
            float s0 = 0.f, s1 = 0.f;
            if (hn) {
                s0 = scale0();
                s1 = scale1();
            }
            for (int kk = 0; kk < NK; ++kk) {
                const int cur = DBLX ? (kk & 1) : 0;
                for (int jb = 0; jb < TN; jb += 2) {
                    const BV b0 = __builtin_bit_cast(BV, ws[buf][kk * 256 + nb_of(jb) * 32 + lane]);
                    const BV b1 = __builtin_bit_cast(BV, ws[buf][kk * 256 + nb_of(jb + 1) * 32 + lane]);
#pragma unroll
                    for (int i = 0; i < TM; ++i) {
                        if constexpr (F8) {
                            acc[i][jb] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(rx[cur][i], b0, acc[i][jb]);
                            acc[i][jb + 1] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(rx[cur][i], b1, acc[i][jb + 1]);
                        } else {
                            const bf16x8 av = __builtin_bit_cast(bf16x8, rx[cur][i]);
                            acc[i][jb] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(av, b0, acc[i][jb]);
                            acc[i][jb + 1] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(av, b1, acc[i][jb + 1]);
                        }
                    }
                }
                if constexpr (DBLX) {
                    if (kk + 2 < NK) xload_rel(cur, t * RB + (kk + 2) * KK);
                    else if (hn) xload_rel(cur, (t + 1) * RB + (kk - 2) * KK);
                } else {
                    if (kk + 1 < NK) xload_rel(0, t * RB + (kk + 1) * KK);
                    else if (hn) xload_rel(0, (t + 1) * RB);
                }
            }
            round_acc();
            if (hn) {
                stash_w(buf ^ 1, w_lds0, rw[0], s0);
                stash_w(buf ^ 1, w_lds0 + 16, rw[1], s0);
                stash_hi(buf ^ 1, 0, s1);
                stash_hi(buf ^ 1, 1, s1);
                if (hw2) wfetch_rel(t + 2);
                lds_sync<Fault>();
            }
        }
    }

    const int rbase = m0 + wm * (TM * 16) + 8 * (lane >> 4);
    if constexpr (PAIR) {
        uint16_t* y = static_cast<uint16_t*>(a.seg[0].y);
        constexpr int HTN = TN / 2;
        float fg[HTN], fu[HTN];
#pragma unroll
        for (int j = 0; j < HTN; ++j) {
            const int f = n0 / 2 + wn * (HTN * 16) + 16 * j + (lane & 15);
            fg[j] = a.seg[0].s2 * (F8 ? a.seg[0].c[f] : 1.0f);
            fu[j] = a.seg[1].s2 * (F8 ? a.seg[1].c[f] : 1.0f);
        }
#pragma unroll
        for (int i = 0; i < TM; ++i)
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int row = rbase + 16 * i + e;
                if (row >= a.m) continue;
                const float xr = F8 ? a.xsc[row] : 1.0f;
#pragma unroll
                for (int j = 0; j < HTN; ++j) {
                    const int f = n0 / 2 + wn * (HTN * 16) + 16 * j + (lane & 15);
                    float g = acc[i][j][e] * fg[j] * xr, u = acc[i][j + HTN][e] * fu[j] * xr;
                    if constexpr (Fault::round_gu) g = bf2f(f2bf(g)), u = bf2f(f2bf(u));
                    y[static_cast<long long>(row) * a.seg[0].ldy + f] = f2bf(bf2f(f2bf(silu(g))) * u);
                }
            }
    } else {
        float fc[TN];
#pragma unroll
        for (int j = 0; j < TN; ++j) {
            const int col = n0 - sg.n0 + wn * (TN * 16) + 16 * j + (lane & 15);
            fc[j] = sg.s2 * (F8 ? sg.c[col] : 1.0f);
        }
#pragma unroll
        for (int i = 0; i < TM; ++i)
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int row = rbase + 16 * i + e;
                if (row >= a.m) continue;
                const float xr = F8 ? a.xsc[row] : 1.0f;
#pragma unroll
                for (int j = 0; j < TN; ++j) {
                    const int col = n0 - sg.n0 + wn * (TN * 16) + 16 * j + (lane & 15);
                    float v = acc[i][j][e] * fc[j] * xr;
                    if constexpr (!Fault::keep_nan) v = v == v ? v : 0.0f;
                    const long long at = static_cast<long long>(row) * sg.ldy + col;
                    if (a.y_f32) static_cast<float*>(sg.y)[at] = v;
                    else static_cast<uint16_t*>(sg.y)[at] = f2bf(v);
                }
            }
    }
}

// The layout is a launch argument; each layout gets its own loop, both on the same LDS.
template <bool PAIR, bool F8, class Fault = Exact, int NW = mg_pre::NW>
__device__ __forceinline__ void gemm(const Args& a) {
    __shared__ __attribute__((aligned(16))) typename Operand<F8>::s_t ws[2][NK * 8 * 32];
    if (a.rec) gemm_body<PAIR, F8, true, Fault, NW>(a, ws);
    else gemm_body<PAIR, F8, false, Fault, NW>(a, ws);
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
