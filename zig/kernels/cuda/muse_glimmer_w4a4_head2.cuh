// Per-head (128-col) two-term NVFP4 GEMM for Muse Glimmer 1.5 attention o_proj.
#pragma once

#include "muse_glimmer_w4a4_core.cuh"

namespace tf_mg4 {

using Head2_64s3 = Geo<64, 128, 2, 4, 3, 1, 2>;
using Head2_64s4 = Geo<64, 128, 2, 4, 4, 1, 2>;
using Head2_128_192 = Geo<128, 192, 2, 4, 3, 1, 2>;
static_assert(Head2_64s3::SMEM == 27696 && Head2_64s4::SMEM == 36928 && Head2_128_192::SMEM == 48432);

// Per-head (128-col) two-term NVFP4 GEMM: scales each 128-input head's two-term sub-sum by inv_head[row, head].
template <class G, bool B1 = false>
__device__ __forceinline__ void gemm2_head128(const uint8_t* __restrict__ codes, const uint8_t* __restrict__ xs,
                                              const float* __restrict__ inv_head, const uint32_t* __restrict__ w,
                                              const uint8_t* __restrict__ ws, float alpha,
                                              __nv_bfloat16* __restrict__ out, int M, int N, int K, int group) {
    static_assert(G::PAIR == 2 && G::KS == 1 && !G::COPY && G::BM <= 128, "head128");
    const int2 at = qmm_frag::tile_of(blockIdx.x, M, N, G::BM, G::BN, group);
    const int m0 = at.x, n0 = at.y;
    constexpr int BM = G::BM, STAGES = G::STAGES, PAIR = G::PAIR;
    constexpr int MT = G::MT, NT = G::NT, NB = G::NB, BYTES = G::BYTES, WM = G::WM, WN = G::WN;
    using Stage = typename G::Stage;
    extern __shared__ __align__(128) unsigned char smem_raw[];
    Stage* st = reinterpret_cast<Stage*>(smem_raw);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
    const int wm = warp / WN, wn = warp % WN;
    const int KG = K / 64, NBt = (N + 63) / 64, steps = KG, n_heads = K / 128;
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
    constexpr int A_PIECES = BM == 128 ? 2 : 2 * PAIR;
    constexpr int PIECES = A_PIECES + 2 * NB;
    const uint8_t* src = nullptr;
    uint32_t dst = 0, stride = 0, xfer = 0;
    uint64_t pol = 0;
    if (warp == 0 && lane < PIECES) {
        if (lane < A_PIECES) {
            if constexpr (BM == 128) {
                stride = (lane == 0 ? 4096 : 512) * PAIR;
                xfer = stride;
                src = (lane == 0 ? codes : xs) + static_cast<size_t>(rt) * KG * stride;
                dst = lane == 0 ? offsetof(Stage, a) : offsetof(Stage, sa);
            } else {
                const bool is_sa = lane >= PAIR;
                const int uh = is_sa ? lane - PAIR : lane, chunk = is_sa ? 512 : 4096;
                stride = chunk * PAIR;
                xfer = is_sa ? BM * 4 : BM * 32;
                src = (is_sa ? xs : codes) + static_cast<size_t>(rt) * KG * stride + static_cast<size_t>(uh) * chunk +
                      static_cast<size_t>(rm) * (is_sa ? 4 : 32);
                dst = (is_sa ? offsetof(Stage, sa) : offsetof(Stage, a)) + uh * xfer;
            }
            pol = tf_common::l2_evict_last_policy();
        } else {
            const int bt = (lane - A_PIECES) % NB, sc = (lane - A_PIECES) / NB;
            const int tile = min(n0 / 64 + bt, NBt - 1);
            stride = sc ? 256 : 2048;
            xfer = stride;
            src = (sc ? ws : reinterpret_cast<const uint8_t*>(w)) + static_cast<size_t>(tile) * KG * stride;
            dst = sc ? offsetof(Stage, sb) + bt * 256 : offsetof(Stage, b) + bt * 2048;
            pol = tf_common::l2_evict_first_policy();
        }
    }
    auto issue = [&](int s, int step) {
        const uint32_t bar = full + s * 8;
        if (lane == 0) mbar_expect(bar, BYTES);
        __syncwarp();
        if (lane < PIECES) bulk(base + s * BYTES + dst, src + static_cast<size_t>(step) * stride, xfer, bar, pol);
    };
    if (warp == 0) {
#pragma unroll
        for (int s = 0; s < STAGES - 1; ++s)
            if (s < steps) issue(s, s);
    }
    float acc[MT][NT][4];
#pragma unroll
    for (int i = 0; i < MT; ++i)
#pragma unroll
        for (int j = 0; j < NT; ++j) acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.0f;

    float sub[MT][NT][4];
    for (int step = 0; step < steps; ++step) {
        if ((step & 1) == 0) {
#pragma unroll
            for (int i = 0; i < MT; ++i)
#pragma unroll
                for (int j = 0; j < NT; ++j) sub[i][j][0] = sub[i][j][1] = sub[i][j][2] = sub[i][j][3] = 0.0f;
        }
        const int s = step % STAGES;
        mbar_wait(full + s * 8, (step / STAGES) & 1);
        const Stage& p = st[s];
        uint2 b[NT];
        uint32_t sb[NT];
#pragma unroll
        for (int j = 0; j < NT; ++j) {
            const int nt_idx = G::template frag<BF16>(wn, j);
#if TF_QMM_FRAG
            b[j] = p.b[nt_idx >> 3][0][(nt_idx & 7) * 32 + g * 4 + t];
#else
            b[j] = B1 ? frag_b1(&p.b[nt_idx >> 3][0][(nt_idx & 7) * 32], g, t)
                      : frag_b2(&p.b[nt_idx >> 3][0][(nt_idx & 7) * 32], g, sel, sh);
#endif
            sb[j] = p.sb[nt_idx >> 3][0][(nt_idx & 7) * 8 + g];
        }
#pragma unroll
        for (int i = 0; i < MT; ++i) {
            const int r0 = wm * (BM / WM) + i * 16;
            const int r = r0 + lrow;
#pragma unroll
            for (int h = 0; h < PAIR; ++h) {
                uint32_t a[4];
                qmm_frag::ldmatrix4(a, &p.a[0][h][r][mma4::chunk<mma4::A4>(r, lchunk)]);
                const uint32_t sa = p.sa[0][h][r0 + g + (t & 1) * 8];
#pragma unroll
                for (int j = 0; j < NT; ++j) mma4::mma_fp4(sub[i][j], a, b[j].x, b[j].y, sa, sb[j]);
            }
        }
        if ((step & 1) == 1) {
            const int kh = step >> 1;
#pragma unroll
            for (int i = 0; i < MT; ++i) {
                const int r0 = m0 + wm * (BM / WM) + i * 16 + g;
                const int r1 = r0 + 8;
                const float sc0 = (r0 < M) ? inv_head[static_cast<size_t>(r0) * n_heads + kh] : 0.0f;
                const float sc1 = (r1 < M) ? inv_head[static_cast<size_t>(r1) * n_heads + kh] : 0.0f;
#pragma unroll
                for (int j = 0; j < NT; ++j) {
                    acc[i][j][0] = __fmaf_rn(sub[i][j][0], sc0, acc[i][j][0]);
                    acc[i][j][1] = __fmaf_rn(sub[i][j][1], sc0, acc[i][j][1]);
                    acc[i][j][2] = __fmaf_rn(sub[i][j][2], sc1, acc[i][j][2]);
                    acc[i][j][3] = __fmaf_rn(sub[i][j][3], sc1, acc[i][j][3]);
                }
            }
        }
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        __syncwarp();
        if (lane == 0) mbar_arrive(empty + s * 8);
        const int next = step + STAGES - 1;
        if (warp == 0 && next < steps) {
            const int ns = next % STAGES;
            if (step >= 1) mbar_wait(empty + ns * 8, ((step - 1) / STAGES) & 1);
            issue(ns, next);
        }
    }
    tf_common::pdl_launch();
#pragma unroll
    for (int i = 0; i < MT; ++i) {
        const int r0 = m0 + wm * (BM / WM) + i * 16 + g;
        const int r1 = r0 + 8;
#pragma unroll
        for (int j = 0; j < NT; ++j) {
            const int nt_idx = G::template frag<BF16>(wn, j);
            const int c = n0 + nt_idx * 8 + t * 2;
            if (r0 < M && c < N)
                *reinterpret_cast<__nv_bfloat162*>(out + static_cast<size_t>(r0) * N + c) =
                    __floats2bfloat162_rn(acc[i][j][0] * alpha, acc[i][j][1] * alpha);
            if (r1 < M && c < N)
                *reinterpret_cast<__nv_bfloat162*>(out + static_cast<size_t>(r1) * N + c) =
                    __floats2bfloat162_rn(acc[i][j][2] * alpha, acc[i][j][3] * alpha);
        }
    }
}

}  // namespace tf_mg4
