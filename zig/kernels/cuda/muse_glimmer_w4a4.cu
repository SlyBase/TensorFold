// Muse Glimmer 1.5 prompt MLP as trained: NVFP4 rows x NVFP4 qmm.pack weights (W4A4) on the block-scaled FP4 mma.

#include <cuda_bf16.h>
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

// One 16-input block of floats as e2m1 codes under global scale g; f becomes the residual f - decoded when RES.
template <bool RES>
__device__ __forceinline__ uint32_t block4f(float (&f)[16], float g, uint2& w) {
    float amax = 0.0f;
#pragma unroll
    for (int j = 0; j < 16; ++j) amax = max_nan(amax, fabsf(f[j]));
    const nvfp4q::Scale sc = nvfp4q::block_scale(amax, g);
    uint32_t c[2] = {0u, 0u};
#pragma unroll
    for (int j = 0; j < 16; ++j) c[j / 8] |= nvfp4q::e2m1(f[j] * sc.mul) << (4 * (j % 8));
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

// Lane (g, t)'s B fragment (inputs 8t..8t+7, +32), qmm.pack quad lanes 2q + {0,8,16,24,1,9,17,25}, nibble by nibble.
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

// Two quads' word: prmt (sel) takes the bytes holding nibbles t and t + 4, shift sh and mask, pairs into bytes 0, 2.
__device__ __forceinline__ uint32_t fold(uint32_t w0, uint32_t w1, uint32_t sel, int sh) {
    const uint32_t d = (prmt(w0, w1, sel) >> sh) & 0x0F0F0F0Fu;
    return d + (d >> 4);
}

// frag_b1's fragment from byte gathers: about half its operations.
__device__ __forceinline__ uint2 frag_b(const uint2* tile, int g, uint32_t sel, int sh) {
    const uint2 w0 = tile[g * 4], w1 = tile[g * 4 + 1], w2 = tile[g * 4 + 2], w3 = tile[g * 4 + 3];
    return make_uint2(prmt(fold(w0.x, w1.x, sel, sh), fold(w2.x, w3.x, sel, sh), 0x6420),
                      prmt(fold(w0.y, w1.y, sel, sh), fold(w2.y, w3.y, sel, sh), 0x6420));
}

// A shared address by a volatile cvta, as l2_policy.cuh cp16_l2 takes it (ptxas 13.0 sm_121a folds it otherwise).
__device__ __forceinline__ uint32_t shared_of(const void* p) {
    uint64_t d;
    asm volatile("cvta.to.shared.u64 %0, %1;\n" : "=l"(d) : "l"(p));
    return static_cast<uint32_t>(d);
}

enum Out : int { BF16 = 0, SWIGLU = 1 };

// Row `row`'s 16-input block `blk` in gemm's tiles: [M/128][K/64] blocks of 128 swizzled 32 B rows, 128 scale words.
__device__ __forceinline__ void put(uint8_t* codes, uint8_t* scales, int row, int blk, int K, uint2 w, uint32_t sf) {
    const int kg = blk >> 2, q = blk & 3, r = row & 127;
    const size_t at = static_cast<size_t>(row >> 7) * (K / 64) + kg;
    *reinterpret_cast<uint2*>(codes + (at * 128 + r) * 32 + mma4::chunk<mma4::A4>(r, q >> 1) * 16 + (q & 1) * 8) = w;
    scales[(at * 128 + r) * 4 + q] = static_cast<uint8_t>(sf);
}

// mbarrier and bulk-copy (TMA, sm_90+) primitives: warp 0 fills a stage, every warp waits on its barrier.
__device__ __forceinline__ void mbar_init(uint32_t bar, int count) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(bar), "r"(count) : "memory");
}
__device__ __forceinline__ void mbar_expect(uint32_t bar, uint32_t bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(bar), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint32_t bar) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(bar) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
    uint32_t ok = 0;
    while (!ok)
        asm volatile(
            "{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
            : "=r"(ok)
            : "r"(bar), "r"(parity)
            : "memory");
}
__device__ __forceinline__ void bulk(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint64_t pol) {
    asm volatile(
        "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\n" ::"r"(dst),
        "l"(src), "r"(bytes), "r"(bar), "l"(pol)
        : "memory");
}

// BM x BN outputs on WM x WN warps, STAGES stages of KS 64-input steps; PAIR 2 rows: hi + lo terms, 2 mma a fragment.
template <int BM_, int BN_, int WM_, int WN_, int STAGES_, int KS_, int PAIR_ = 1>
struct Geo {
    static constexpr int BM = BM_, BN = BN_, WM = WM_, WN = WN_, STAGES = STAGES_, KS = KS_, PAIR = PAIR_;
    static constexpr int THREADS = WM * WN * 32;
    static constexpr int WARPS = WM * WN, MT = BM / WM / 16, NT = BN / WN / 8, NB = BN / 64;
    struct Stage {
        uint4 a[KS * PAIR][BM][2];  // PAIR 2: a 64-input step's hi then lo rows
        uint32_t sa[KS * PAIR][BM];
        uint2 b[NB][KS][256];
        uint32_t sb[NB][KS][64];
    };
    static constexpr int BYTES = sizeof(Stage), BAR = STAGES * BYTES;
    // Warp wn's j-th 8-column fragment; SwiGLU: NT / 2 gate ones, then up's at the same features, paired in place.
    template <int OUT>
    __device__ static constexpr int frag(int wn, int j) {
        return OUT == SWIGLU ? (j < NT / 2 ? wn * (NT / 2) + j : NB * 4 + wn * (NT / 2) + j - NT / 2) : wn * NT + j;
    }
    static constexpr int SMEM = BAR + 2 * STAGES * 8;                 // full and empty barriers a stage
    static_assert(BM == 128 && STAGES >= 3, "tf_mg4_quant 128-row blocks; a stage refilled one step before its use");
};

// One A plane (TERMS = G::PAIR: plane 1 the two-term residual) by B: the operands, K and the tile origin.
struct Operands {
    const uint8_t* codes;  // A codes, put()'s 128-row tiles, TERMS 64-input steps a K step
    const uint8_t* xs;     // A e4m3 scales, the same tiles
    const uint32_t* w;     // B qmm.pack words; SWIGLU: gate's, up's in w2
    const uint8_t* ws;
    const uint32_t* w2;
    const uint8_t* ws2;
    int M, N, K;
};

// acc = tile A x B^T, term 0 then 1 each 64-input step into one accumulator (contract order); B1: frag_b1 baselines.
template <class G, int OUT, bool B1 = false>
struct Mainloop {
    __device__ __forceinline__ static void run(const Operands& o, int m0, int n0,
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
        const int rt = m0 / BM;
        const uint32_t sel = 0x6420u + (t >> 1) * 0x1111u;
        const int sh = 4 * (t & 1);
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
        // warp 0 fills stages, lane c copying piece c: codes, row scales, NB weight tiles, NB weight scale tiles
        constexpr int PIECES = 2 + 2 * NB;
        static_assert(PIECES <= 32, "a lane a piece");
        const uint8_t* src = nullptr;
        uint32_t dst = 0, stride = 0;
        uint64_t pol = 0;
        if (warp == 0 && lane < PIECES) {
            if (lane < 2) {
                stride = (lane == 0 ? 4096 : 512) * PAIR;
                src = (lane == 0 ? codes : xs) + static_cast<size_t>(rt) * KG * stride;
                dst = lane == 0 ? offsetof(Stage, a) : offsetof(Stage, sa);
                pol = tf_common::l2_evict_last_policy();
            } else {
                const int bt = (lane - 2) % NB, sc = (lane - 2) / NB;
                const bool second = OUT == SWIGLU && bt >= NB / 2;
                const int tile = min(n0 / 64 + (OUT == SWIGLU ? bt % (NB / 2) : bt), NBt - 1);
                stride = sc ? 256 : 2048;
                src = (sc ? (second ? ws2 : ws) : reinterpret_cast<const uint8_t*>(second ? w2 : w)) +
                      static_cast<size_t>(tile) * KG * stride;
                dst = sc ? offsetof(Stage, sb) + bt * KS * 256 : offsetof(Stage, b) + bt * KS * 2048;
                pol = tf_common::l2_evict_first_policy();
            }
        }
        auto issue = [&](int s, int step) {  // warp 0, converged
            const uint32_t bar = full + s * 8;
            if (lane == 0) mbar_expect(bar, BYTES);
            __syncwarp();
            if (lane < PIECES) bulk(base + s * BYTES + dst, src + static_cast<size_t>(step) * KS * stride, KS * stride, bar, pol);
        };
        if (warp == 0)
#pragma unroll
            for (int s = 0; s < STAGES - 1; ++s)
                if (s < steps) issue(s, s);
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
                    b[j] = B1 ? frag_b1(&p.b[nt >> 3][u][(nt & 7) * 32], g, t)
                              : frag_b(&p.b[nt >> 3][u][(nt & 7) * 32], g, sel, sh);
                    sb[j] = p.sb[nt >> 3][u][(nt & 7) * 8 + g];
                }
#pragma unroll
                for (int i = 0; i < MT; ++i) {
                    const int r0 = wm * (BM / WM) + i * 16, r = r0 + lrow;
#pragma unroll
                    for (int h = 0; h < PAIR; ++h) {
                        uint32_t a[4];
                        qmm_frag::ldmatrix4(a, &p.a[u * PAIR + h][r][mma4::chunk<mma4::A4>(r, lchunk)]);
                        const uint32_t sa = p.sa[u * PAIR + h][r0 + g + (t & 1) * 8];
#pragma unroll
                        for (int j = 0; j < NT; ++j) mma4::mma_fp4(acc[i][j], a, b[j].x, b[j].y, sa, sb[j]);
                    }
                }
            }
            __syncwarp();
            if (lane == 0) mbar_arrive(empty + s * 8);
            // refill the slot step - 1 used, for step + STAGES - 1: its warps are most likely done with it by now
            const int next = step + STAGES - 1;
            if (warp == 0 && next < steps) {
                const int ns = next % STAGES;
                if (step >= 1) mbar_wait(empty + ns * 8, ((step - 1) / STAGES) & 1);
                issue(ns, next);
            }
        }
    }
};

// y = bf16(alpha * inv[row] * rows x w^T), or SWIGLU's bf16(silu(gate) * up) as tf_swiglu_rows; K % (64 KS) == 0.
template <class G, int OUT, bool B1 = false>
__device__ __forceinline__ void gemm(const uint8_t* __restrict__ codes, const uint8_t* __restrict__ xs,
                                          const float* __restrict__ inv, const uint32_t* __restrict__ w,
                                          const uint8_t* __restrict__ ws, float alpha, const uint32_t* __restrict__ w2,
                                          const uint8_t* __restrict__ ws2, float alpha2, __nv_bfloat16* __restrict__ out,
                                          int M, int N, int K, int group) {
    constexpr int BM = G::BM, BN = G::BN, WM = G::WM, MT = G::MT, NT = G::NT, NB = G::NB;
    static_assert(OUT != SWIGLU || NT % 2 == 0, "SwiGLU pairs half a warp's fragments with the other half");
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;
    const int wm = warp / G::WN, wn = warp % G::WN;
    constexpr int TN = OUT == SWIGLU ? BN / 2 : BN;
    const int2 at = qmm_frag::tile_of(blockIdx.x, M, N, BM, TN, group);
    const int m0 = at.x, n0 = at.y;
    float acc[MT][NT][4];
    Mainloop<G, OUT, B1>::run(Operands{codes, xs, w, ws, w2, ws2, M, N, K}, m0, n0, acc);
    tf_common::pdl_launch();
#pragma unroll
    for (int i = 0; i < MT; ++i)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int row = m0 + wm * (BM / WM) + i * 16 + g + h * 8;
            if (row >= M) continue;
            const float iv = inv ? inv[row] : 1.0f;
#pragma unroll
            for (int j = 0; j < (OUT == SWIGLU ? NT / 2 : NT); ++j) {
                const int col = n0 + (G::template frag<OUT>(wn, j) % (OUT == SWIGLU ? NB * 4 : NB * 8)) * 8 + t * 2;
                if (col >= N) continue;
                float v[2];
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    if constexpr (OUT == SWIGLU) {
                        const float gt = __bfloat162float(__float2bfloat16_rn(acc[i][j][2 * h + e] * alpha * iv));
                        const float u = __bfloat162float(__float2bfloat16_rn(acc[i][j + NT / 2][2 * h + e] * alpha2 * iv));
                        v[e] = __fmul_rn(__fmul_rn(gt, tf_common::sigmoid_rn(gt)), u);
                    } else {
                        v[e] = acc[i][j][2 * h + e] * alpha * iv;
                    }
                }
                *reinterpret_cast<__nv_bfloat162*>(out + static_cast<size_t>(row) * N + col) = __floats2bfloat162_rn(v[0], v[1]);
            }
        }
}

// GB10 cold M 512-4096: gate|up 245-260 TF (frag_b1 232-234); down 234-236 TF at 192 columns, 246-248 at 256 past 1K.
using Wide = Geo<128, 256, 1, 8, 3, 2>;    // SMEM 82992: muse_glimmer kernels.zig W4a4.smem
using Narrow = Geo<128, 192, 1, 8, 4, 2>;  // SMEM 92224: kernels.zig W4a4.smem_narrow
// Two-term rows (hi + lo): twice the mma per weight byte, the FP8 tensor rate, about FP4-squared row error.
using Wide2 = Geo<128, 256, 1, 8, 4, 1, 2>;    // SMEM 73792: kernels.zig W4a4.smem2
using Narrow2 = Geo<128, 192, 1, 8, 5, 1, 2>;  // SMEM 80720: kernels.zig W4a4.smem2_narrow
// Decode gate|up (<= 128 rows): half Wide's columns a block, twice the blocks, same K order and bits (644-672 us).
using Decode = Geo<128, 128, 1, 8, 3, 2>;  // SMEM 55344: kernels.zig W4a4.smem_decode
static_assert(Wide::SMEM == 82992 && Narrow::SMEM == 92224 && Decode::SMEM == 55344 && Wide::THREADS == 256 &&
              Narrow::THREADS == 256 && Decode::THREADS == 256);
static_assert(Wide2::SMEM == 73792 && Narrow2::SMEM == 80720 && Wide2::THREADS == 256 && Narrow2::THREADS == 256);
constexpr int THREADS = 256;
}  // namespace tf_mg4

// Static scale rows (the serving package's input_scale, g = 1 / input_scale), laid out by put() for the GEMMs.
extern "C" __global__ void __launch_bounds__(128)
    tf_mg4_quant(const __nv_bfloat16* __restrict__ x, int ldx, int M, int K, float g, uint8_t* __restrict__ codes,
                 uint8_t* __restrict__ scales) {
    tf_common::pdl_wait();  // a dependent decode launch reads the rows its predecessor wrote
    tf_common::pdl_launch();
    const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= static_cast<long long>(M) * (K / 16)) return;
    const int row = static_cast<int>(i / (K / 16)), blk = static_cast<int>(i % (K / 16));
    uint2 w;
    const uint32_t sf = tf_mg4::block4(reinterpret_cast<const uint4*>(x + static_cast<size_t>(row) * ldx + blk * 16), g, w);
    tf_mg4::put(codes, scales, row, blk, K, w, sf);
}

// Dynamic per-token rows (the QAT recipe): g = 2688 / row amax, inv[row] = 1 / g; one block a row.
extern "C" __global__ void __launch_bounds__(256)
    tf_mg4_quant_row(const __nv_bfloat16* __restrict__ x, int ldx, int K, uint8_t* __restrict__ codes,
                     uint8_t* __restrict__ scales, float* __restrict__ inv) {
    const int row = blockIdx.x, nb = K / 16;
    const uint4* src = reinterpret_cast<const uint4*>(x + static_cast<size_t>(row) * ldx);
    float amax = 0.0f;
    for (int c = threadIdx.x; c < K / 8; c += 256) {
        float f[8];
        tf_mg4::unpack8(src[c], f);
#pragma unroll
        for (int j = 0; j < 8; ++j) amax = tf_mg4::max_nan(amax, fabsf(f[j]));
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) amax = tf_mg4::max_nan(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    __shared__ float red[8];
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = amax;
    __syncthreads();
    amax = red[0];
#pragma unroll
    for (int w = 1; w < 8; ++w) amax = tf_mg4::max_nan(amax, red[w]);
    const float g = 2688.0f / fmaxf(amax, 1e-12f);
    if (threadIdx.x == 0) inv[row] = 1.0f / g;
    for (int blk = threadIdx.x; blk < nb; blk += 256) {
        uint2 w;
        const uint32_t sf = tf_mg4::block4(src + 2 * blk, g, w);
        tf_mg4::put(codes, scales, row, blk, K, w, sf);
    }
}

// Two-term per-token rows for gemm2: hi codes, then the residual's on the same g, at 64-input steps 2s and 2s + 1.
extern "C" __global__ void __launch_bounds__(256)
    tf_mg4_quant_row2(const __nv_bfloat16* __restrict__ x, int ldx, int K, uint8_t* __restrict__ codes,
                     uint8_t* __restrict__ scales, float* __restrict__ inv) {
    const int row = blockIdx.x, nb = K / 16;
    const uint4* src = reinterpret_cast<const uint4*>(x + static_cast<size_t>(row) * ldx);
    float amax = 0.0f;
    for (int c = threadIdx.x; c < K / 8; c += 256) {
        float f[8];
        tf_mg4::unpack8(src[c], f);
#pragma unroll
        for (int j = 0; j < 8; ++j) amax = tf_mg4::max_nan(amax, fabsf(f[j]));
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) amax = tf_mg4::max_nan(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    __shared__ float red[8];
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = amax;
    __syncthreads();
    amax = red[0];
#pragma unroll
    for (int w = 1; w < 8; ++w) amax = tf_mg4::max_nan(amax, red[w]);
    const float g = 2688.0f / fmaxf(amax, 1e-12f);
    if (threadIdx.x == 0) inv[row] = 1.0f / g;
    for (int blk = threadIdx.x; blk < nb; blk += 256) {
        float f[16];
        tf_mg4::unpack8(src[2 * blk], *reinterpret_cast<float(*)[8]>(f));
        tf_mg4::unpack8(src[2 * blk + 1], *reinterpret_cast<float(*)[8]>(f + 8));
        const int at = (blk >> 2) * 8 + (blk & 3);
        uint2 w;
        uint32_t sf = tf_mg4::block4f<true>(f, g, w);
        tf_mg4::put(codes, scales, row, at, 2 * K, w, sf);
        sf = tf_mg4::block4f<false>(f, g, w);
        tf_mg4::put(codes, scales, row, at + 4, 2 * K, w, sf);
    }
}

namespace tf_mg4 {
__device__ __forceinline__ void load8w(const float* __restrict__ w, float (&v)[8]) {
    const float4 a = reinterpret_cast<const float4*>(w)[0], b = reinterpret_cast<const float4*>(w)[1];
    v[0] = a.x, v[1] = a.y, v[2] = a.z, v[3] = a.w, v[4] = b.x, v[5] = b.y, v[6] = b.z, v[7] = b.w;
}

// RMS: x is the branch's input, first normed as tf_rms_rows_bf16 (wb, eps_b) stores it, its bf16 kept in registers.
template <bool RMS>
__device__ __forceinline__ void add_rms_quant2(const __nv_bfloat16* __restrict__ x, const float* __restrict__ wb,
                                               float eps_b, const __nv_bfloat16* __restrict__ r,
                                               const float* __restrict__ w, __nv_bfloat16* __restrict__ h,
                                               __nv_bfloat16* __restrict__ y, int width, float eps,
                                               uint8_t* __restrict__ codes, uint8_t* __restrict__ scales,
                                               float* __restrict__ inv) {
    constexpr int NT = tf_rms_tail::NT, MOST = tf_rms_tail::MOST;
    tf_common::pdl_wait();  // the previous kernel's rows first
    tf_common::pdl_launch();
    const int row = blockIdx.x;
    const int64_t at = static_cast<int64_t>(row) * width;
    const int chunks = width / 8;
    float v[MOST][8], wv[MOST][8], bv[RMS ? MOST : 1][8];
    uint4 xp[MOST], rp[MOST];
#pragma unroll
    for (int j = 0; j < MOST; ++j) {  // every load issued before any is used
        const int c = threadIdx.x + j * NT;
        if (c < chunks) {
            xp[j] = reinterpret_cast<const uint4*>(x + at)[c];
            if constexpr (RMS) load8w(wb + 8 * c, bv[j]);
            rp[j] = reinterpret_cast<const uint4*>(r + at)[c];
            load8w(w + 8 * c, wv[j]);
        }
    }
    if constexpr (RMS) {
        float part = 0.f;
#pragma unroll
        for (int j = 0; j < MOST; ++j)
            if (threadIdx.x + j * NT < chunks) {
                tf_common::unpack8(xp[j], v[j]);
#pragma unroll
                for (int i = 0; i < 8; ++i) part = __fmaf_rn(v[j][i], v[j][i], part);
            }
        const float rb = tf_rms_tail::inv_rms<false>(part, width, eps_b);
#pragma unroll
        for (int j = 0; j < MOST; ++j) {
            float b[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) b[i] = __fmul_rn(__fmul_rn(v[j][i], rb), bv[j][i]);
            xp[j] = tf_common::pack8(b);  // the branch as tf_rms_rows_bf16 stores it
        }
    }
#pragma unroll
    for (int j = 0; j < MOST; ++j) {
        const int c = threadIdx.x + j * NT;
        if (c < chunks) {
            float rv[8];
            tf_common::unpack8(xp[j], v[j]);
            tf_common::unpack8(rp[j], rv);
#pragma unroll
            for (int i = 0; i < 8; ++i) v[j][i] = __fadd_rn(v[j][i], rv[i]);
            const uint4 hp = tf_common::pack8(v[j]);
            reinterpret_cast<uint4*>(h + at)[c] = hp;
            tf_common::unpack8(hp, v[j]);  // the norm reads h as stored
        }
    }
    float part = 0.f;
#pragma unroll
    for (int j = 0; j < MOST; ++j)
        if (threadIdx.x + j * NT < chunks)
#pragma unroll
            for (int i = 0; i < 8; ++i) part = __fmaf_rn(v[j][i], v[j][i], part);
    const float rs = tf_rms_tail::inv_rms<true>(part, width, eps);
    float amax = 0.0f;
#pragma unroll
    for (int j = 0; j < MOST; ++j) {
        const int c = threadIdx.x + j * NT;
        float o[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) o[i] = __fmul_rn(__fmul_rn(v[j][i], rs), wv[j][i]);
        const uint4 yp = tf_common::pack8(o);
        if (c < chunks) {
            if (y != nullptr) reinterpret_cast<uint4*>(y + at)[c] = yp;
            tf_common::unpack8(yp, v[j]);  // the quantizer reads y as stored
#pragma unroll
            for (int i = 0; i < 8; ++i) amax = tf_mg4::max_nan(amax, fabsf(v[j][i]));
        }
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) amax = tf_mg4::max_nan(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    __shared__ float red[NT / 32];
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = amax;
    __syncthreads();
    amax = red[0];
#pragma unroll
    for (int k = 1; k < NT / 32; ++k) amax = tf_mg4::max_nan(amax, red[k]);
    const float g = 2688.0f / fmaxf(amax, 1e-12f);
    if (threadIdx.x == 0) inv[row] = 1.0f / g;
    // a 16-input block is chunks 2b and 2b + 1: this lane's and its odd neighbour's, at the same j
#pragma unroll
    for (int j = 0; j < MOST; ++j) {
        const int c = threadIdx.x + j * NT;
        float f[16];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            f[i] = v[j][i];
            f[8 + i] = __shfl_xor_sync(0xffffffffu, v[j][i], 1);
        }
        if (c < chunks && (c & 1) == 0) {
            const int blk = c / 2, at2 = (blk >> 2) * 8 + (blk & 3);
            uint2 q;
            uint32_t sf = tf_mg4::block4f<true>(f, g, q);
            tf_mg4::put(codes, scales, row, at2, 2 * width, q, sf);
            sf = tf_mg4::block4f<false>(f, g, q);
            tf_mg4::put(codes, scales, row, at2 + 4, 2 * width, q, sf);
        }
    }
}
}  // namespace tf_mg4

// tf_add_rms_rows_bf16h_f32w then tf_mg4_quant_row2 in one launch, their bytes (h, codes, scales, inv; y if not null).
extern "C" __global__ void __launch_bounds__(tf_rms_tail::NT)
    tf_mg4_add_rms_quant2(const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ r,
                          const float* __restrict__ w, __nv_bfloat16* __restrict__ h, __nv_bfloat16* __restrict__ y,
                          int width, float eps, uint8_t* __restrict__ codes, uint8_t* __restrict__ scales,
                          float* __restrict__ inv) {
    tf_mg4::add_rms_quant2<false>(x, nullptr, 0.f, r, w, h, y, width, eps, codes, scales, inv);
}

// tf_rms_rows_bf16 (o, wb, eps_b) ahead of tf_mg4_add_rms_quant2 in the same launch: the branch never reaches DRAM.
extern "C" __global__ void __launch_bounds__(tf_rms_tail::NT)
    tf_mg4_rms_add_rms_quant2(const __nv_bfloat16* __restrict__ o, const float* __restrict__ wb, float eps_b,
                              const __nv_bfloat16* __restrict__ r, const float* __restrict__ w,
                              __nv_bfloat16* __restrict__ h, __nv_bfloat16* __restrict__ y, int width, float eps,
                              uint8_t* __restrict__ codes, uint8_t* __restrict__ scales, float* __restrict__ inv) {
    tf_mg4::add_rms_quant2<true>(o, wb, eps_b, r, w, h, y, width, eps, codes, scales, inv);
}

#define TF_MG4_ARGS                                                                                                   \
    const uint8_t *__restrict__ codes, const uint8_t *__restrict__ xs, const float *__restrict__ inv,                \
        const uint32_t *__restrict__ w, const uint8_t *__restrict__ ws, float alpha, const uint32_t *__restrict__ w2, \
        const uint8_t *__restrict__ ws2, float alpha2, __nv_bfloat16 *__restrict__ out, int M, int N, int K, int group
#define TF_MG4_PASS codes, xs, inv, w, ws, alpha, w2, ws2, alpha2, out, M, N, K, group

extern "C" __global__ void __launch_bounds__(tf_mg4::THREADS, 1) tf_mg4_gemm(TF_MG4_ARGS) {
    tf_mg4::gemm<tf_mg4::Wide, tf_mg4::BF16>(TF_MG4_PASS);
}
extern "C" __global__ void __launch_bounds__(tf_mg4::THREADS, 1) tf_mg4_gemm_narrow(TF_MG4_ARGS) {
    tf_mg4::gemm<tf_mg4::Narrow, tf_mg4::BF16>(TF_MG4_PASS);
}
extern "C" __global__ void __launch_bounds__(tf_mg4::THREADS, 1) tf_mg4_gemm_swiglu(TF_MG4_ARGS) {
    tf_mg4::gemm<tf_mg4::Wide, tf_mg4::SWIGLU>(TF_MG4_PASS);
}
extern "C" __global__ void __launch_bounds__(tf_mg4::THREADS, 1) tf_mg4_gemm2(TF_MG4_ARGS) {
    tf_mg4::gemm<tf_mg4::Wide2, tf_mg4::BF16>(TF_MG4_PASS);
}
extern "C" __global__ void __launch_bounds__(tf_mg4::THREADS, 1) tf_mg4_gemm2_narrow(TF_MG4_ARGS) {
    tf_mg4::gemm<tf_mg4::Narrow2, tf_mg4::BF16>(TF_MG4_PASS);
}
extern "C" __global__ void __launch_bounds__(tf_mg4::THREADS, 1) tf_mg4_gemm2_swiglu(TF_MG4_ARGS) {
    tf_mg4::gemm<tf_mg4::Wide2, tf_mg4::SWIGLU>(TF_MG4_PASS);
}
extern "C" __global__ void __launch_bounds__(tf_mg4::THREADS, 1) tf_mg4_gemm_swiglu_decode(TF_MG4_ARGS) {
    tf_mg4::gemm<tf_mg4::Decode, tf_mg4::SWIGLU>(TF_MG4_PASS);
}

// The gate-3 baselines: the same GEMMs with B fragments by frag_b1; the contract wants every output byte equal.
#define TF_MG4_B1(name, G, OUT)                                                     \
    extern "C" __global__ void __launch_bounds__(tf_mg4::THREADS, 1) name(TF_MG4_ARGS) { \
        tf_mg4::gemm<tf_mg4::G, tf_mg4::OUT, true>(TF_MG4_PASS);                    \
    }
TF_MG4_B1(tf_mg4_gemm_b1, Wide, BF16)
TF_MG4_B1(tf_mg4_gemm_narrow_b1, Narrow, BF16)
TF_MG4_B1(tf_mg4_gemm_swiglu_b1, Wide, SWIGLU)
TF_MG4_B1(tf_mg4_gemm2_b1, Wide2, BF16)
TF_MG4_B1(tf_mg4_gemm2_narrow_b1, Narrow2, BF16)
TF_MG4_B1(tf_mg4_gemm2_swiglu_b1, Wide2, SWIGLU)
