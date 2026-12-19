// Muse Glimmer 1.5 prompt MLP as trained: NVFP4 rows x NVFP4 qmm.pack weights (W4A4) on the block-scaled FP4 mma.

#include <cuda_bf16.h>
#include <stdint.h>

#include "mma4.cuh"
#include "nvfp4q.cuh"
#include "common/l2_policy.cuh"
#include "common/qmm_frag.cuh"
#include "common/act.cuh"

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

// One 16-input block as e2m1 codes under global scale g: its e4m3 scale byte and two code words.
__device__ __forceinline__ uint32_t block4(const uint4* src, float g, uint2& w) {
    float f[16];
    unpack8(src[0], *reinterpret_cast<float(*)[8]>(f));
    unpack8(src[1], *reinterpret_cast<float(*)[8]>(f + 8));
    float amax = 0.0f;
#pragma unroll
    for (int j = 0; j < 16; ++j) amax = max_nan(amax, fabsf(f[j]));
    const nvfp4q::Scale sc = nvfp4q::block_scale(amax, g);
    uint32_t c[2] = {0u, 0u};
#pragma unroll
    for (int j = 0; j < 16; ++j) c[j / 8] |= nvfp4q::e2m1(f[j] * sc.mul) << (4 * (j % 8));
    w = make_uint2(c[0], c[1]);
    return sc.sf8;
}

__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) {
    uint32_t r;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(s));
    return r;
}

// Lane (g, t)'s B fragment (inputs 8t..8t+7, +32) from qmm.pack quad lanes holding 2q + {0,8,16,24,1,9,17,25}.
__device__ __forceinline__ uint2 frag_b(const uint2* tile, int g, int t) {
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

// Volatile cvta as in l2_policy.cuh cp16_l2: ptxas 13.0 sm_121a otherwise emits an illegal LDGSTS [R+UR] desc[UR].
__device__ __forceinline__ uint32_t shared_of(const void* p) {
    uint64_t d;
    asm volatile("cvta.to.shared.u64 %0, %1;\n" : "=l"(d) : "l"(p));
    return static_cast<uint32_t>(d);
}
__device__ __forceinline__ void cp16(const void* dst, const void* src, uint64_t pol) {
    asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, 16, %2;\n" ::"r"(shared_of(dst)), "l"(src), "l"(pol));
}
template <int BYTES>
__device__ __forceinline__ void cp_small(const void* dst, const void* src) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], %2;\n" ::"r"(shared_of(dst)), "l"(src), "n"(BYTES));
}

// A tile geometry: BM x BN outputs on WM x WN warps, STAGES stages of KS 64-input steps each.
template <int BM_, int BN_, int WM_, int WN_, int STAGES_, int KS_ = 2>
struct Geo {
    static constexpr int BM = BM_, BN = BN_, WM = WM_, WN = WN_, STAGES = STAGES_, KS = KS_, THREADS = WM * WN * 32;
    static constexpr int MT = BM / WM / 16, NT = BN / WN / 8, NB = BN / 64;
    struct Stage {
        uint4 a[KS][BM][2];  // 32-byte rows of codes a step, chunks swizzled for ldmatrix
        uint32_t sa[BM][KS];
        uint2 b[KS][NB][256];  // qmm.pack words of NB 64-column tiles
        uint32_t sb[KS][NB][64];
    };
    static constexpr int STAGED = STAGES * sizeof(Stage);
    static constexpr int SMEM = STAGED > BM * BN ? STAGED : BM * BN;  // and the SwiGLU epilogue's up rows
    // copies a thread issues a step: code rows, weight chunks
    static constexpr int AN = BM * 2 / THREADS, BC = NB * 128 / THREADS;
    static_assert(BM * 2 % THREADS == 0 && NB * 128 % THREADS == 0 && THREADS >= BM, "whole copies a thread");
};
// Measured on GB10 at M 512..4096 (pre-bench sweep3): gate|up 197-200 TF with 2 stages, down 146-182 TF with 3.
using Served = Geo<128, 256, 2, 4, 3, 2>;  // SMEM 82944: muse_glimmer kernels.zig W4a4.smem
using ServedSwiglu = Geo<128, 256, 2, 4, 2, 2>;  // SMEM 55296: kernels.zig W4a4.smem_swiglu
static_assert(Served::SMEM == 82944 && ServedSwiglu::SMEM == 55296 && ServedSwiglu::THREADS == Served::THREADS);
constexpr int THREADS = Served::THREADS;

enum Out : int { BF16 = 0, SWIGLU = 1 };

// y = bf16(alpha * inv[row] * rows x w^T), or SWIGLU's bf16(silu(gate) * up) as tf_swiglu_rows; K % (64 KS) == 0.
template <class G, int OUT>
__device__ __forceinline__ void gemm(const uint8_t* __restrict__ codes, const uint8_t* __restrict__ xs,
                                     const float* __restrict__ inv, const uint32_t* __restrict__ w,
                                     const uint8_t* __restrict__ ws, float alpha, const uint32_t* __restrict__ w2,
                                     const uint8_t* __restrict__ ws2, float alpha2, __nv_bfloat16* __restrict__ out,
                                     int M, int N, int K, int group) {
    constexpr int BM = G::BM, BN = G::BN, WM = G::WM, WN = G::WN, STAGES = G::STAGES, KS = G::KS, THREADS = G::THREADS;
    constexpr int MT = G::MT, NT = G::NT, NB = G::NB, SMEM = G::SMEM, AN = G::AN, BC = G::BC;
    using Stage = typename G::Stage;
    extern __shared__ __align__(128) unsigned char smem_raw[];
    Stage* st = reinterpret_cast<Stage*>(smem_raw);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
    const int wm = warp / WN, wn = warp % WN;
    const int KG = K / 64, NBt = (N + 63) / 64, steps = KG / KS;
    constexpr int TN = OUT == SWIGLU ? BN / 2 : BN;  // output columns a tile
    const int2 at = qmm_frag::tile_of(blockIdx.x, M, N, BM, TN, group);
    const int m0 = at.x, n0 = at.y;
    const uint64_t pol_w = tf_common::l2_evict_first_policy();
    const uint64_t pol_a = tf_common::l2_evict_last_policy();
    const int lrow = (lane & 7) + ((lane >> 3) & 1) * 8, lchunk = lane >> 4;
    // this thread's copies, as source pointers at step 0 and shared offsets in stage 0
    const uint8_t* a_src[AN];
    uint32_t a_dst[AN];
#pragma unroll
    for (int i = 0; i < AN; ++i) {
        const int c = tid + i * THREADS, r = c >> 1, h = c & 1;
        a_src[i] = codes + static_cast<size_t>(min(m0 + r, M - 1)) * (K / 2) + h * 16;
        a_dst[i] = static_cast<uint32_t>(reinterpret_cast<const unsigned char*>(&st[0].a[0][r][mma4::chunk<mma4::A4>(r, h)]) - smem_raw);
    }
    const bool sa_on = tid < BM;
    const uint8_t* sa_src = xs + static_cast<size_t>(min(m0 + (sa_on ? tid : 0), M - 1)) * (K / 16);
    const uint32_t sa_dst = static_cast<uint32_t>(reinterpret_cast<const unsigned char*>(&st[0].sa[sa_on ? tid : 0][0]) - smem_raw);
    const uint4* b_src[BC];
    uint32_t b_dst[BC];
    const uint4* sb_src[BC];
    uint32_t sb_dst[BC];
    bool sb_on[BC];
#pragma unroll
    for (int i = 0; i < BC; ++i) {
        const int c = tid + i * THREADS, bt = c >> 7, bq = c & 127;
        const bool second = OUT == SWIGLU && bt >= NB / 2;
        const int tile = min(n0 / 64 + (OUT == SWIGLU ? bt % (NB / 2) : bt), NBt - 1);
        b_src[i] = reinterpret_cast<const uint4*>(second ? w2 : w) + static_cast<size_t>(tile) * KG * 128 + bq;
        b_dst[i] = static_cast<uint32_t>(reinterpret_cast<const unsigned char*>(&st[0].b[0][bt][0]) - smem_raw) + bq * 16;
        sb_on[i] = bq < 16;
        sb_src[i] = reinterpret_cast<const uint4*>(second ? ws2 : ws) + static_cast<size_t>(tile) * KG * 16 + (bq & 15);
        sb_dst[i] = static_cast<uint32_t>(reinterpret_cast<const unsigned char*>(&st[0].sb[0][bt][0]) - smem_raw) + (bq & 15) * 16;
    }
    tf_common::pdl_wait();
    auto load = [&](int s, int step) {
        unsigned char* so = smem_raw + s * sizeof(Stage);
        const int kg = step * KS;
#pragma unroll
        for (int u = 0; u < KS; ++u) {
#pragma unroll
            for (int i = 0; i < AN; ++i) cp16(so + a_dst[i] + u * BM * 32, a_src[i] + (kg + u) * 32, pol_a);
#pragma unroll
            for (int i = 0; i < BC; ++i) {
                cp16(so + b_dst[i] + u * NB * 2048, b_src[i] + (kg + u) * 128, pol_w);
                if (sb_on[i]) cp16(so + sb_dst[i] + u * NB * 256, sb_src[i] + (kg + u) * 16, pol_w);
            }
        }
        if (sa_on) cp_small<4 * KS>(so + sa_dst, sa_src + kg * 4);
    };
    float acc[MT][NT][4];
#pragma unroll
    for (int i = 0; i < MT; ++i)
#pragma unroll
        for (int j = 0; j < NT; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[i][j][e] = 0.0f;
#pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        if (s < steps) load(s, s);
        qmm_frag::commit();
    }
    for (int step = 0; step < steps; ++step) {
        qmm_frag::wait<STAGES - 2>();
        __syncthreads();
        if (step + STAGES - 1 < steps) load((step + STAGES - 1) % STAGES, step + STAGES - 1);
        qmm_frag::commit();
        const Stage& p = st[step % STAGES];
#pragma unroll
        for (int u = 0; u < KS; ++u) {
            uint2 b[NT];
            uint32_t sb[NT];
#pragma unroll
            for (int j = 0; j < NT; ++j) {
                const int nt = wn * NT + j;
                b[j] = frag_b(&p.b[u][nt >> 3][(nt & 7) * 32], g, t);
                sb[j] = p.sb[u][nt >> 3][(nt & 7) * 8 + g];
            }
#pragma unroll
            for (int i = 0; i < MT; ++i) {
                const int r0 = wm * (BM / WM) + i * 16;
                uint32_t a[4];
                const int r = r0 + lrow;
                qmm_frag::ldmatrix4(a, &p.a[u][r][mma4::chunk<mma4::A4>(r, lchunk)]);
                const uint32_t sa = p.sa[r0 + g + (t & 1) * 8][u];
#pragma unroll
                for (int j = 0; j < NT; ++j) mma4::mma_fp4(acc[i][j], a, b[j].x, b[j].y, sa, sb[j]);
            }
        }
    }
    qmm_frag::wait<0>();
    tf_common::pdl_launch();
    if constexpr (OUT == BF16) {
#pragma unroll
        for (int i = 0; i < MT; ++i)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int row = m0 + wm * (BM / WM) + i * 16 + g + h * 8;
                if (row >= M) continue;
                const float f = inv ? alpha * inv[row] : alpha;
#pragma unroll
                for (int j = 0; j < NT; ++j) {
                    const int col = n0 + wn * (BN / WN) + j * 8 + t * 2;
                    if (col < N)
                        *reinterpret_cast<__nv_bfloat162*>(out + static_cast<size_t>(row) * N + col) =
                            __floats2bfloat162_rn(acc[i][j][2 * h] * f, acc[i][j][2 * h + 1] * f);
                }
            }
    } else {
        // Warps wn < WN / 2 hold gate's BN / 2 features, the rest up's: paired through shared memory.
        __syncthreads();
        constexpr int HALF = WN / 2, PAIRS = BN / 4;
        static_assert(WN % 2 == 0 && BM * PAIRS * 4 <= SMEM, "the up rows fit in the stages");
        __nv_bfloat162* up = reinterpret_cast<__nv_bfloat162*>(smem_raw);  // [BM][BN / 4] bf16 pairs of up
        if (wn >= HALF) {
#pragma unroll
            for (int i = 0; i < MT; ++i)
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int r = wm * (BM / WM) + i * 16 + g + h * 8, row = m0 + r;
                    const float f = alpha2 * (inv && row < M ? inv[row] : 1.0f);
#pragma unroll
                    for (int j = 0; j < NT; ++j) {
                        const int c = (wn - HALF) * (BN / WN) + j * 8 + t * 2;
                        up[r * PAIRS + c / 2] = __floats2bfloat162_rn(acc[i][j][2 * h] * f, acc[i][j][2 * h + 1] * f);
                    }
                }
        }
        __syncthreads();
        if (wn < HALF) {
#pragma unroll
            for (int i = 0; i < MT; ++i)
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int r = wm * (BM / WM) + i * 16 + g + h * 8, row = m0 + r;
                    if (row >= M) continue;
                    const float iv = inv ? inv[row] : 1.0f;
#pragma unroll
                    for (int j = 0; j < NT; ++j) {
                        const int c = wn * (BN / WN) + j * 8 + t * 2, col = n0 + c;
                        if (col >= N) continue;
                        const float2 u = __bfloat1622float2(up[r * PAIRS + c / 2]);
                        float v[2];
#pragma unroll
                        for (int e = 0; e < 2; ++e) {
                            const float gt = __bfloat162float(__float2bfloat16_rn(acc[i][j][2 * h + e] * alpha * iv));
                            v[e] = __fmul_rn(__fmul_rn(gt, tf_common::sigmoid_rn(gt)), e ? u.y : u.x);
                        }
                        *reinterpret_cast<__nv_bfloat162*>(out + static_cast<size_t>(row) * N + col) = __floats2bfloat162_rn(v[0], v[1]);
                    }
                }
        }
    }
}

}  // namespace tf_mg4

// Static scale rows (the serving package's input_scale, g = 1 / input_scale): codes [M][K/2], e4m3 scales [M][K/16].
extern "C" __global__ void __launch_bounds__(128)
    tf_mg4_quant(const __nv_bfloat16* __restrict__ x, int ldx, int M, int K, float g, uint8_t* __restrict__ codes,
                 uint8_t* __restrict__ scales) {
    const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= static_cast<long long>(M) * (K / 16)) return;
    const int row = static_cast<int>(i / (K / 16)), blk = static_cast<int>(i % (K / 16));
    uint2 w;
    const uint32_t sf = tf_mg4::block4(reinterpret_cast<const uint4*>(x + static_cast<size_t>(row) * ldx + blk * 16), g, w);
    *reinterpret_cast<uint2*>(codes + static_cast<size_t>(row) * (K / 2) + blk * 8) = w;
    scales[static_cast<size_t>(row) * (K / 16) + blk] = static_cast<uint8_t>(sf);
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
        *reinterpret_cast<uint2*>(codes + static_cast<size_t>(row) * (K / 2) + blk * 8) = w;
        scales[static_cast<size_t>(row) * nb + blk] = static_cast<uint8_t>(sf);
    }
}

#define TF_MG4_ARGS                                                                                                   \
    const uint8_t *__restrict__ codes, const uint8_t *__restrict__ xs, const float *__restrict__ inv,                \
        const uint32_t *__restrict__ w, const uint8_t *__restrict__ ws, float alpha, const uint32_t *__restrict__ w2, \
        const uint8_t *__restrict__ ws2, float alpha2, __nv_bfloat16 *__restrict__ out, int M, int N, int K, int group
#define TF_MG4_PASS codes, xs, inv, w, ws, alpha, w2, ws2, alpha2, out, M, N, K, group

extern "C" __global__ void __launch_bounds__(tf_mg4::THREADS, 1) tf_mg4_gemm(TF_MG4_ARGS) {
    tf_mg4::gemm<tf_mg4::Served, tf_mg4::BF16>(TF_MG4_PASS);
}
extern "C" __global__ void __launch_bounds__(tf_mg4::THREADS, 1) tf_mg4_gemm_swiglu(TF_MG4_ARGS) {
    tf_mg4::gemm<tf_mg4::ServedSwiglu, tf_mg4::SWIGLU>(TF_MG4_PASS);
}
