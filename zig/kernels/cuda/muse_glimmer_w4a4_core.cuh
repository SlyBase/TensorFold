// Shared device helpers, tile geometries, mainloops, and epilogues for Muse Glimmer 1.5 W4A4 prompt GEMMs.
#pragma once

#include <cuda_bf16.h>
#include <stddef.h>
#include <stdint.h>

#include "mma4.cuh"
#include "nvfp4q.cuh"
#include "common/l2_policy.cuh"
#include "common/qmm_frag.cuh"
#include "common/act.cuh"
#include "norms_tail.cuh"

namespace tf_mg4 {

__device__ __forceinline__ void unpack8(uint4 v, float (&f)[8]) {
    const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&v);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 p = __bfloat1622float2(h[i]);
        f[2 * i] = p.x;
        f[2 * i + 1] = p.y;
    }
}

// The larger, or a NaN when either is: a row or block holding a NaN keeps it.
__device__ __forceinline__ float max_nan(float a, float b) { return (a > b || a != a) ? a : b; }

// Hardware E2M1x2 conversion on sm_12xa with -0 nibble cleared to +0: bit-exact to nvfp4q::e2m1 on all inputs.
__device__ __forceinline__ uint32_t cvt_e2m1x2(float a, float b) {
    uint32_t r;
    asm("{ .reg .b8 d; cvt.rn.satfinite.e2m1x2.f32 d, %2, %1; cvt.u32.u8 %0, d; }\n" : "=r"(r) : "f"(a), "f"(b));
    return r;
}

__device__ __forceinline__ uint32_t clear_neg_zero(uint32_t w) {
    const uint32_t nz = (w | (w >> 1) | (w >> 2)) & 0x11111111u;
    return w & ~((~nz & 0x11111111u) << 3);
}

// One 16-input block of floats as e2m1 codes under global scale g; f becomes the residual f - decoded when RES.
template <bool RES>
__device__ __forceinline__ uint32_t block4f(float (&f)[16], float g, uint2& w) {
    float amax = 0.0f;
#pragma unroll
    for (int j = 0; j < 16; ++j) amax = max_nan(amax, fabsf(f[j]));
    const nvfp4q::Scale sc = nvfp4q::block_scale(amax, g);
    uint32_t c[2] = {0u, 0u};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        c[0] |= cvt_e2m1x2(f[2 * j] * sc.mul, f[2 * j + 1] * sc.mul) << (8 * j);
        c[1] |= cvt_e2m1x2(f[8 + 2 * j] * sc.mul, f[8 + 2 * j + 1] * sc.mul) << (8 * j);
    }
    c[0] = clear_neg_zero(c[0]);
    c[1] = clear_neg_zero(c[1]);
    w = make_uint2(c[0], c[1]);
    if constexpr (RES) {
        const float deq = sc.mul != 0.0f ? __fdiv_rn(1.0f, sc.mul) : 0.0f;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const uint32_t q = (c[j / 8] >> (4 * (j % 8))) & 15u;
            const float v = nvfp4q::e2m1_mag(q) * deq;
            f[j] -= (q & 8u) ? -v : v;
        }
    }
    return sc.sf8;
}

// One 16-input bf16 block as e2m1 codes under global scale g: its e4m3 scale byte and two code words.
__device__ __forceinline__ uint32_t block4(const uint4* src, float g, uint2& w) {
    float f[16];
    unpack8(src[0], *reinterpret_cast<float(*)[8]>(f));
    unpack8(src[1], *reinterpret_cast<float(*)[8]>(f + 8));
    return block4f<false>(f, g, w);
}

__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) {
    uint32_t r;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(s));
    return r;
}

// Lane (g, t)\x27s B fragment (inputs 8t..8t+7, +32), qmm.pack quad lanes 2q + {0,8,16,24,1,9,17,25}, nibble by nibble.
__device__ __forceinline__ uint2 frag_b1(const uint2* tile, int g, int t) {
    uint32_t x[4], y[4];
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const uint2 w = tile[g * 4 + q];
        const uint32_t a = (w.x >> (4 * t)) & 0x000F000Fu, b = (w.y >> (4 * t)) & 0x000F000Fu;
        x[q] = a | (a >> 12);
        y[q] = b | (b >> 12);
    }
    return make_uint2(prmt(prmt(x[0], x[1], 0x0040), prmt(x[2], x[3], 0x0040), 0x5410),
                      prmt(prmt(y[0], y[1], 0x0040), prmt(y[2], y[3], 0x0040), 0x5410));
}

// Two quads\x27 word: prmt (sel) takes the bytes holding nibbles t and t + 4, shift sh and mask, pairs into bytes 0, 2.
__device__ __forceinline__ uint32_t fold(uint32_t w0, uint32_t w1, uint32_t sel, int sh) {
    const uint32_t d = (prmt(w0, w1, sel) >> sh) & 0x0F0F0F0Fu;
    return d + (d >> 4);
}

// One-prmt word-pair regroup for qmm.pack words; equals frag_b1 bit for bit.
__device__ __forceinline__ uint2 frag_b2(const uint2* tile, int g, uint32_t sel, int sh) {
    const uint4 a = reinterpret_cast<const uint4*>(tile + g * 4)[0];
    const uint4 b = reinterpret_cast<const uint4*>(tile + g * 4)[1];
    return make_uint2(prmt(fold(a.x, a.z, sel, sh), fold(b.x, b.z, sel, sh), 0x6420),
                      prmt(fold(a.y, a.w, sel, sh), fold(b.y, b.w, sel, sh), 0x6420));
}

// A shared address by a volatile cvta, as l2_policy.cuh cp16_l2 takes it (ptxas 13.0 sm_121a folds it otherwise).
__device__ __forceinline__ uint32_t shared_of(const void* p) {
    uint64_t d;
    asm volatile("cvta.to.shared.u64 %0, %1;\n" : "=l"(d) : "l"(p));
    return static_cast<uint32_t>(d);
}

enum Out : int { BF16 = 0, SWIGLU = 1, SWIGLU_Q2 = 2 };

// Row `row` block `blk` in gemm tiles: [M/128][K/64][128][32] codes (swizzled) and [..][4] scales.
__device__ __forceinline__ void put(uint8_t* codes, uint8_t* scales, int row, int blk, int K, uint2 w, uint32_t sf) {
    const int r = row & 127, kg = K / 64, g = blk >> 2, c = blk & 3;
    const size_t base = (static_cast<size_t>(row >> 7) * kg + g) * 128 + r;
    const int ch = mma4::chunk<mma4::A4>(r, c >> 1);
    reinterpret_cast<uint2*>(codes + base * 32)[ch * 2 + (c & 1)] = w;
    scales[base * 4 + c] = static_cast<uint8_t>(sf);
}

__device__ __forceinline__ void mbar_init(uint32_t a, int count) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(a), "r"(count) : "memory");
}
__device__ __forceinline__ void mbar_expect(uint32_t a, int bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(a), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint32_t a) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(a) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint32_t a, int phase) {
    asm volatile(
        "{ .reg .pred p; L%=: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1, 10000000; @!p bra L%=; }\n" ::"r"(a),
        "r"(phase)
        : "memory");
}
__device__ __forceinline__ void bulk(uint32_t dst, const void* src, int bytes, uint32_t bar, uint64_t pol) {
    asm volatile(
        "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\n" ::"r"(
            dst),
        "l"(src), "r"(bytes), "r"(bar), "l"(pol)
        : "memory");
}

// Tile geometry: BMxBN, WMxWN compute warps (+1 copy warp when COPY), STAGES of KS 64-input steps, PAIR A planes.
template <int BM_, int BN_, int WM_, int WN_, int STAGES_, int KS_ = 2, int PAIR_ = 1, bool COPY_ = false,
          bool DB_A_ = false>
struct Geo {
    static constexpr int BM = BM_, BN = BN_, WM = WM_, WN = WN_, STAGES = STAGES_, KS = KS_, PAIR = PAIR_;
    static constexpr bool COPY = COPY_, DB_A = DB_A_;
    static constexpr int WARPS = WM * WN, THREADS = (WARPS + (COPY ? 1 : 0)) * 32;
    static constexpr int MT = BM / WM / 16, NT = BN / WN / 8, NB = BN / 64;
    static constexpr int AH = BM == 256 ? 2 : 1, A_BM = BM / AH;  // BM 256: two 128-row tiles
    struct Stage {
        uint4 a[AH][KS * PAIR][A_BM][2];  // PAIR 2: a 64-input step's hi then lo rows
        uint32_t sa[AH][KS * PAIR][A_BM];
        uint2 b[NB][KS][256];
        uint32_t sb[NB][KS][64];
    };
    static constexpr int BYTES = sizeof(Stage), BAR = STAGES * BYTES;
    // Warp wn j-th 8-col fragment; SwiGLU pairs NT/2 gate and up fragments in place.
    template <int OUT>
    __device__ static constexpr int frag(int wn, int j) {
        return OUT != BF16 ? (j < NT / 2 ? wn * (NT / 2) + j : (NB / 2) * 8 + wn * (NT / 2) + j - NT / 2) : wn * NT + j;
    }
    static constexpr int SMEM = BAR + 2 * STAGES * 8;
    static_assert(BYTES == KS * (PAIR * BM * 36 + NB * 2304), "a stage is exactly its bulk copies");
    static_assert(((BM <= 128 && 128 % BM == 0) || BM == 256) && BM >= 16 && STAGES >= 3 &&
                      (BM == 128 || PAIR == 2) && (BM != 256 || KS == 1) && (BM == 128 || (!COPY && !DB_A)),
                  "tf_mg4_quant 128-row blocks: BM < 128 slices one, BM 256 pairs two; a stage refilled before use");
};

using Wide = Geo<128, 256, 1, 8, 3, 2>;
using Narrow = Geo<128, 192, 1, 8, 4, 2>;
using Decode = Geo<128, 128, 1, 8, 3, 2>;
using Pair1 = Geo<128, 128, 1, 8, 4, 1, 1, true, true>;
using Pair1Swi = Geo<128, 128, 1, 8, 3, 2, 1, true, true>;
using Narrow2 = Geo<128, 192, 1, 8, 5, 1, 2>;
using Pair2 = Geo<128, 128, 1, 8, 3, 1, 2, true, true>;
// Decode and verify two-term tiles for 1 to 256 rows: the same sums in the same order as Narrow2 and Pair2.
using Dec2Swi16 = Geo<16, 128, 1, 4, 4, 2, 2>;
using Dec2Swi64 = Geo<64, 128, 1, 8, 4, 1, 2>;
using Dec2Swi256 = Geo<256, 128, 2, 4, 4, 1, 2>;
using Dec2Out16 = Geo<16, 64, 1, 4, 4, 2, 2>;
using Dec2Out64 = Geo<64, 64, 2, 2, 4, 1, 2>;
using Dec2Out64W = Geo<64, 128, 1, 8, 4, 1, 2>;
static_assert(Wide::SMEM == 82992 && Narrow::SMEM == 92224 && Decode::SMEM == 55344 && Pair1::SMEM == 36928 &&
              Pair1Swi::SMEM == 55344 && Narrow2::SMEM == 80720 && Pair2::SMEM == 41520 && Pair2::THREADS == 288);
static_assert(Dec2Swi16::SMEM == 46144 && Dec2Swi64::SMEM == 36928 && Dec2Swi256::SMEM == 92224 &&
              Dec2Out16::SMEM == 27712 && Dec2Out64::SMEM == 27712 && Dec2Out64W::SMEM == 36928);

struct Operands {
    const uint8_t* codes;
    const uint8_t* xs;
    const uint32_t* w;
    const uint8_t* ws;
    const uint32_t* w2;
    const uint8_t* ws2;
    int M, N, K;
};

// acc = tile A x B^T, term 0 then 1 per 64-input step (contract order); false on COPY warp.
template <class G, int OUT, bool B1 = false>
struct Mainloop {
    __device__ __forceinline__ static bool run(const Operands& o, int m0, int n0,
                                               float (&acc)[G::MT][G::NT][4]) {
        const uint8_t* __restrict__ codes = o.codes;
        const uint8_t* __restrict__ xs = o.xs;
        const uint32_t* __restrict__ w = o.w;
        const uint8_t* __restrict__ ws = o.ws;
        const uint32_t* __restrict__ w2 = o.w2;
        const uint8_t* __restrict__ ws2 = o.ws2;
        const int N = o.N, K = o.K;
        constexpr int BM = G::BM, STAGES = G::STAGES, KS = G::KS, PAIR = G::PAIR;
        constexpr int MT = G::MT, NT = G::NT, NB = G::NB, BYTES = G::BYTES, WM = G::WM, WN = G::WN;
        using Stage = typename G::Stage;
        extern __shared__ __align__(128) unsigned char smem_raw[];
        Stage* st = reinterpret_cast<Stage*>(smem_raw);
        const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
        const int wm = warp / WN, wn = warp % WN;
        const int KG = K / 64, NBt = (N + 63) / 64, steps = KG / KS;
        const int rt = m0 >> 7, rm = m0 & 127;
#if !TF_QMM_FRAG
        const uint32_t sel = 0x6420u + (t >> 1) * 0x1111u;
        const int sh = 4 * (t & 1);
#endif
        const uint32_t base = shared_of(smem_raw), full = base + G::BAR, empty = full + STAGES * 8;
        const int lrow = (lane & 7) + ((lane >> 3) & 1) * 8, lchunk = lane >> 4;
        if (tid == 0) {
#pragma unroll
            for (int s = 0; s < STAGES; ++s) {
                mbar_init(full + s * 8, 1);
                mbar_init(empty + s * 8, G::WARPS);
            }
            asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
        }
        __syncthreads();
        tf_common::pdl_wait();
        // A pieces: BM 128 codes and scales; BM 256 both for two row tiles; BM < 128 a slice of each step's plane
        constexpr int A_PIECES = BM == 128 ? 2 : (BM == 256 ? 4 : 2 * KS * PAIR);
        constexpr int PROD = G::COPY ? G::WARPS : 0, PIECES = A_PIECES + 2 * NB;
        static_assert(PIECES <= 32, "a lane a piece");
        const uint8_t* src = nullptr;
        uint32_t dst = 0, stride = 0, xfer = 0;
        uint64_t pol = 0;
        if (warp == PROD && lane < PIECES) {
            if (lane < A_PIECES) {
                if constexpr (BM == 128) {
                    stride = (lane == 0 ? 4096 : 512) * PAIR;
                    xfer = KS * stride;
                    src = (lane == 0 ? codes : xs) + static_cast<size_t>(rt) * KG * stride;
                    dst = lane == 0 ? offsetof(Stage, a) : offsetof(Stage, sa);
                } else if constexpr (BM == 256) {
                    const bool is_sa = lane >= 2;
                    const int ah = lane & 1, rtile = min(rt + ah, (o.M - 1) >> 7);
                    stride = (is_sa ? 512 : 4096) * PAIR;
                    xfer = KS * stride;
                    src = (is_sa ? xs : codes) + static_cast<size_t>(rtile) * KG * stride;
                    dst = (is_sa ? offsetof(Stage, sa) : offsetof(Stage, a)) + ah * xfer;
                } else {
                    const bool is_sa = lane >= KS * PAIR;
                    const int uh = is_sa ? lane - KS * PAIR : lane, chunk = is_sa ? 512 : 4096;
                    stride = chunk * PAIR;
                    xfer = is_sa ? BM * 4 : BM * 32;
                    src = (is_sa ? xs : codes) + static_cast<size_t>(rt) * KG * stride + static_cast<size_t>(uh) * chunk +
                          static_cast<size_t>(rm) * (is_sa ? 4 : 32);
                    dst = (is_sa ? offsetof(Stage, sa) : offsetof(Stage, a)) + uh * xfer;
                }
                pol = tf_common::l2_evict_last_policy();
            } else {
                const int bt = (lane - A_PIECES) % NB, sc = (lane - A_PIECES) / NB;
                const bool second = OUT != BF16 && bt >= NB / 2;
                const int tile = min(n0 / 64 + (OUT != BF16 ? bt % (NB / 2) : bt), NBt - 1);
                stride = sc ? 256 : 2048;
                xfer = KS * stride;
                src = (sc ? (second ? ws2 : ws) : reinterpret_cast<const uint8_t*>(second ? w2 : w)) +
                      static_cast<size_t>(tile) * KG * stride;
                dst = sc ? offsetof(Stage, sb) + bt * KS * 256 : offsetof(Stage, b) + bt * KS * 2048;
                pol = tf_common::l2_evict_first_policy();
            }
        }
        auto issue = [&](int s, int step) {
            const uint32_t bar = full + s * 8;
            if (lane == 0) mbar_expect(bar, BYTES);
            __syncwarp();
            if (lane < PIECES) bulk(base + s * BYTES + dst, src + static_cast<size_t>(step) * KS * stride, xfer, bar, pol);
        };
        if constexpr (G::COPY) {
            if (warp == PROD) {
                for (int step = 0; step < steps; ++step) {
                    const int s = step % STAGES;
                    if (step >= STAGES) mbar_wait(empty + s * 8, (step / STAGES - 1) & 1);
                    issue(s, step);
                }
                for (int step = steps > STAGES ? steps - STAGES : 0; step < steps; ++step)
                    mbar_wait(full + (step % STAGES) * 8, (step / STAGES) & 1);
                return false;
            }
        } else if (warp == 0) {
#pragma unroll
            for (int s = 0; s < STAGES - 1; ++s)
                if (s < steps) issue(s, s);
        }
#pragma unroll
        for (int i = 0; i < MT; ++i)
#pragma unroll
            for (int j = 0; j < NT; ++j)
#pragma unroll
                for (int e = 0; e < 4; ++e) acc[i][j][e] = 0.0f;
        for (int step = 0; step < steps; ++step) {
            const int s = step % STAGES;
            mbar_wait(full + s * 8, (step / STAGES) & 1);
            const Stage& p = st[s];
#pragma unroll
            for (int u = 0; u < KS; ++u) {
                uint2 b[NT];
                uint32_t sb[NT];
#pragma unroll
                for (int j = 0; j < NT; ++j) {
                    const int nt = G::template frag<OUT>(wn, j);
#if TF_QMM_FRAG
                    b[j] = p.b[nt >> 3][u][(nt & 7) * 32 + g * 4 + t];
#else
                    b[j] = B1 ? frag_b1(&p.b[nt >> 3][u][(nt & 7) * 32], g, t)
                              : frag_b2(&p.b[nt >> 3][u][(nt & 7) * 32], g, sel, sh);
#endif
                    sb[j] = p.sb[nt >> 3][u][(nt & 7) * 8 + g];
                }
                if constexpr (G::DB_A) {
                    uint32_t a[2][4], sa[2];
                    const int r0_0 = wm * (BM / WM), r_0 = r0_0 + lrow;
                    qmm_frag::ldmatrix4(a[0], &p.a[0][u * PAIR][r_0][mma4::chunk<mma4::A4>(r_0, lchunk)]);
                    sa[0] = p.sa[0][u * PAIR][r0_0 + g + (t & 1) * 8];
#pragma unroll
                    for (int idx = 0; idx < MT * PAIR; ++idx) {
                        const int i = idx / PAIR, cur = idx & 1;
                        if (idx + 1 < MT * PAIR) {
                            const int ni = (idx + 1) / PAIR, nh = (idx + 1) % PAIR, nxt = cur ^ 1;
                            const int nr0 = wm * (BM / WM) + ni * 16, nr = nr0 + lrow;
                            qmm_frag::ldmatrix4(a[nxt], &p.a[0][u * PAIR + nh][nr][mma4::chunk<mma4::A4>(nr, lchunk)]);
                            sa[nxt] = p.sa[0][u * PAIR + nh][nr0 + g + (t & 1) * 8];
                        }
#pragma unroll
                        for (int j = 0; j < NT; ++j) mma4::mma_fp4(acc[i][j], a[cur], b[j].x, b[j].y, sa[cur], sb[j]);
                    }
                } else {
#pragma unroll
                    for (int i = 0; i < MT; ++i) {
                        const int r0 = wm * (BM / WM) + i * 16;
                        const int ah = BM == 256 ? r0 >> 7 : 0, rm0 = BM == 256 ? r0 & 127 : r0, r = rm0 + lrow;
#pragma unroll
                        for (int h = 0; h < PAIR; ++h) {
                            uint32_t a[4];
                            qmm_frag::ldmatrix4(a, &p.a[ah][u * PAIR + h][r][mma4::chunk<mma4::A4>(r, lchunk)]);
                            const uint32_t sa = p.sa[ah][u * PAIR + h][rm0 + g + (t & 1) * 8];
#pragma unroll
                            for (int j = 0; j < NT; ++j) mma4::mma_fp4(acc[i][j], a, b[j].x, b[j].y, sa, sb[j]);
                        }
                    }
                }
            }
            asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
            __syncwarp();
            if (lane == 0) mbar_arrive(empty + s * 8);
            if constexpr (!G::COPY) {
                const int next = step + STAGES - 1;
                if (warp == 0 && next < steps) {
                    const int ns = next % STAGES;
                    if (step >= 1) mbar_wait(empty + ns * 8, ((step - 1) / STAGES) & 1);
                    issue(ns, next);
                }
            }
        }
        return true;
    }
};

// y = bf16(alpha * inv[row] * rows x w^T), or SWIGLU's bf16(silu(gate) * up) as tf_swiglu_rows; K % (64 KS) == 0.
template <class G, int OUT, bool B1 = false, bool AMAX = false>
__device__ __forceinline__ void gemm(const uint8_t* __restrict__ codes, const uint8_t* __restrict__ xs,
                                     const float* __restrict__ inv, const uint32_t* __restrict__ w,
                                     const uint8_t* __restrict__ ws, float alpha, const uint32_t* __restrict__ w2,
                                     const uint8_t* __restrict__ ws2, float alpha2, __nv_bfloat16* __restrict__ out,
                                     int M, int N, int K, int group, uint32_t* __restrict__ row_amax = nullptr) {
    constexpr int BM = G::BM, BN = G::BN, WM = G::WM, MT = G::MT, NT = G::NT, NB = G::NB;
    static_assert(OUT != SWIGLU || NT % 2 == 0, "SwiGLU pairs half a warp's fragments with the other half");
    static_assert(!AMAX || (WM == 1 && OUT == SWIGLU), "AMAX assumes 1xWN SwiGLU tile");
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;
    const int wm = warp / G::WN, wn = warp % G::WN;
    constexpr int TN = OUT == SWIGLU ? BN / 2 : BN;
    const int2 at = qmm_frag::tile_of(blockIdx.x, M, N, BM, TN, group);
    const int m0 = at.x, n0 = at.y;
    float acc[MT][NT][4];
    if (!Mainloop<G, OUT, B1>::run(Operands{codes, xs, w, ws, w2, ws2, M, N, K}, m0, n0, acc)) return;
    if constexpr (!AMAX) tf_common::pdl_launch();
    extern __shared__ __align__(128) unsigned char smem_raw[];
    uint32_t* s_max = nullptr;
    if constexpr (AMAX) {
        asm volatile("bar.sync 1, 256;\n" ::: "memory");
        s_max = reinterpret_cast<uint32_t*>(smem_raw);
    }
#pragma unroll
    for (int i = 0; i < MT; ++i)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int r_loc = wm * (BM / WM) + i * 16 + g + h * 8;
            const int row = m0 + r_loc;
            uint32_t rm = 0u;
            if (row < M) {
                const float iv = inv ? inv[row] : 1.0f;
#pragma unroll
                for (int j = 0; j < (OUT == SWIGLU ? NT / 2 : NT); ++j) {
                    const int col =
                        n0 + (G::template frag<OUT>(wn, j) % (OUT == SWIGLU ? NB * 4 : NB * 8)) * 8 + t * 2;
                    if (col >= N) continue;
                    float v[2];
#pragma unroll
                    for (int e = 0; e < 2; ++e) {
                        if constexpr (OUT == SWIGLU) {
                            const float gt = __bfloat162float(__float2bfloat16_rn(acc[i][j][2 * h + e] * alpha * iv));
                            const float u =
                                __bfloat162float(__float2bfloat16_rn(acc[i][j + NT / 2][2 * h + e] * alpha2 * iv));
                            v[e] = __fmul_rn(__fmul_rn(gt, tf_common::sigmoid_rn(gt)), u);
                        } else {
                            v[e] = acc[i][j][2 * h + e] * alpha * iv;
                        }
                    }
                    const __nv_bfloat162 out2 = __floats2bfloat162_rn(v[0], v[1]);
                    *reinterpret_cast<__nv_bfloat162*>(out + static_cast<size_t>(row) * N + col) = out2;
                    if constexpr (AMAX) {
                        const uint32_t raw = *reinterpret_cast<const uint32_t*>(&out2);
                        const uint32_t a0 = raw & 0x7fffu, a1 = (raw >> 16) & 0x7fffu;
                        const uint32_t u2 = a0 > a1 ? a0 : a1;
                        if (u2 > rm) rm = u2;
                    }
                }
            }
            if constexpr (AMAX) {
                const uint32_t o1 = __shfl_xor_sync(0xffffffffu, rm, 1);
                if (o1 > rm) rm = o1;
                const uint32_t o2 = __shfl_xor_sync(0xffffffffu, rm, 2);
                if (o2 > rm) rm = o2;
                if (t == 0) s_max[wn * BM + r_loc] = rm;
            }
        }
    if constexpr (AMAX) {
        asm volatile("bar.sync 1, 256;\n" ::: "memory");
        const int tid = threadIdx.x;
        if (tid < BM && m0 + tid < M) {
            uint32_t m = s_max[tid];
#pragma unroll
            for (int w_i = 1; w_i < G::WN; ++w_i) {
                const uint32_t v = s_max[w_i * BM + tid];
                if (v > m) m = v;
            }
            const uint32_t out_m = (m > 0x7f80u) ? 0x7fc00000u : (m << 16);
            if (out_m != 0u) atomicMax(row_amax + m0 + tid, out_m);
        }
        tf_common::pdl_launch();
    }
}

__device__ __forceinline__ void load8w(const float* __restrict__ w, float (&v)[8]) {
    const float4 a = reinterpret_cast<const float4*>(w)[0], b = reinterpret_cast<const float4*>(w)[1];
    v[0] = a.x, v[1] = a.y, v[2] = a.z, v[3] = a.w, v[4] = b.x, v[5] = b.y, v[6] = b.z, v[7] = b.w;
}

}  // namespace tf_mg4
