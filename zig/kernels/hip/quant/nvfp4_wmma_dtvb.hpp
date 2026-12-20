#pragma once

// Exact DTVB1 wide-row NVFP4 W4A16 WMMA for gfx12: activations read straight from global/L2 into VGPRs while four
// waves cooperatively dequantize each 64-column weight block once into double-buffered LDS, preserving r16 K order.

namespace tf {
namespace rocm {

constexpr int kNv4DtvbWaves = 4;

template <int TM, bool PAIR, class Step = Nv4Exact>
__device__ __forceinline__ void nv4_wmma_dtvb(const Nv4Wmma& a) {
#if TF_DEVICE_WMMA_GFX12
    constexpr int NP = PAIR ? 2 : 1;
    constexpr int BM = 2 * TM * 16;
    __shared__ nv4_u32x4 bs[2][NP * 4][4][32];

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int wm = wave >> 1, wn = wave & 1;
    const int c16 = lane & 15, h = lane >> 4;

    const int m_slices = (a.m + BM - 1) / BM;
    const int by = static_cast<int>(blockIdx.x) % m_slices;
    const int bx = static_cast<int>(blockIdx.x) / m_slices;
    const int row0 = by * BM;

    const int t_load = bx * 4 + wave;
    const bool load_active = t_load < a.tiles;
    const Nv4Tile ltile = nv4_tile<1>(a, load_active ? t_load : 0);

    const uint8_t* rec[NP];
#pragma unroll
    for (int p = 0; p < NP; ++p) rec[p] = ltile.rec[p];

    const int ldx4 = a.ldx >> 3;
    const nv4_u32x4* x_base = reinterpret_cast<const nv4_u32x4*>(a.x) + h * 16;
    long long x_off[TM];
#pragma unroll
    for (int mt = 0; mt < TM; ++mt) {
        const int r = row0 + (wm * TM + mt) * 16 + c16;
        const int rs = r < a.m ? r : a.m - 1;
        x_off[mt] = static_cast<long long>(rs) * ldx4;
    }

    nv4_f32x8 acc[NP][2][TM];
#pragma unroll
    for (int p = 0; p < NP; ++p) {
#pragma unroll
        for (int u = 0; u < 2; ++u) {
#pragma unroll
            for (int mt = 0; mt < TM; ++mt) acc[p][u][mt] = nv4_f32x8{0, 0, 0, 0, 0, 0, 0, 0};
        }
    }

    auto fetch_w = [&](int b, int q, nv4_u32x4 (&dst)[NP]) {
        if (!load_active) return;
        const long long off = static_cast<long long>(b) * kNv4Record + q * 512 + lane * 16;
#pragma unroll
        for (int p = 0; p < NP; ++p) dst[p] = *reinterpret_cast<const nv4_u32x4*>(rec[p] + off);
    };
    auto fetch_s = [&](int b, nv4_u32x2 (&dst)[NP]) {
        if (!load_active) return;
        const long long off = static_cast<long long>(b) * kNv4Record + 2048 + lane * 8;
#pragma unroll
        for (int p = 0; p < NP; ++p) dst[p] = *reinterpret_cast<const nv4_u32x2*>(rec[p] + off);
    };
    auto dequant_q = [&](int buf, int q_piece, const nv4_u32x4 (&wc)[NP], const nv4_u32x2 (&sc)[NP]) {
        if (!load_active) return;
#pragma unroll
        for (int p = 0; p < NP; ++p) {
            const unsigned sw = sc[p][q_piece >> 1];
            const Nv4Table t0 = (q_piece & 1) == 0 ? nv4_table<0>(sw) : nv4_table<2>(sw);
            const Nv4Table t1 = (q_piece & 1) == 0 ? nv4_table<1>(sw) : nv4_table<3>(sw);
            bs[buf][p * 4 + wave][0][lane] = __builtin_bit_cast(nv4_u32x4, nv4_dequant(t0, wc[p][0]));
            bs[buf][p * 4 + wave][1][lane] = __builtin_bit_cast(nv4_u32x4, nv4_dequant(t0, wc[p][1]));
            bs[buf][p * 4 + wave][2][lane] = __builtin_bit_cast(nv4_u32x4, nv4_dequant(t1, wc[p][2]));
            bs[buf][p * 4 + wave][3][lane] = __builtin_bit_cast(nv4_u32x4, nv4_dequant(t1, wc[p][3]));
        }
    };
    auto load_a = [&](int k_off, nv4_bf16x8 (&xa)[TM]) {
#pragma unroll
        for (int mt = 0; mt < TM; ++mt) xa[mt] = __builtin_bit_cast(nv4_bf16x8, x_base[x_off[mt] + k_off]);
    };
    auto mma_step = [&](int cur, int j, const nv4_bf16x8 (&xa)[TM]) {
        nv4_bf16x8 bf[NP][2];
#pragma unroll
        for (int p = 0; p < NP; ++p) {
#pragma unroll
            for (int u = 0; u < 2; ++u) bf[p][u] = __builtin_bit_cast(nv4_bf16x8, bs[cur][p * 4 + wn * 2 + u][j][lane]);
        }
#pragma unroll
        for (int p = 0; p < NP; ++p) {
#pragma unroll
            for (int u = 0; u < 2; ++u) {
#pragma unroll
                for (int mt = 0; mt < TM; ++mt) acc[p][u][mt] = Step::mma(xa[mt], bf[p][u], acc[p][u][mt]);
            }
        }
    };

    const int blocks = a.k / kNv4Block;
    nv4_u32x2 sc_cur[NP], sc_nxt[NP];
    nv4_u32x4 wc_cur[NP], wc_nxt[NP];
    fetch_s(0, sc_cur);
    fetch_w(0, 0, wc_cur);
    fetch_w(0, 1, wc_nxt);
    dequant_q(0, 0, wc_cur, sc_cur);
    __syncthreads();

    for (int b = 0; b < blocks; ++b) {
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int cur = q & 1, nxt = cur ^ 1;
            const int k_off = b * 32 + q * 4;
            if (q == 0) {
                fetch_w(b, 2, wc_cur);
            } else if (q == 1) {
                fetch_w(b, 3, wc_cur);
            } else if (q == 2) {
                if (b + 1 < blocks) {
                    fetch_s(b + 1, sc_nxt);
                    fetch_w(b + 1, 0, wc_cur);
                }
            } else {
                if (b + 1 < blocks) fetch_w(b + 1, 1, wc_cur);
            }

            if constexpr (TM <= 2 || !PAIR) {
                // Double-buffered A fragment prefetch across j=0..3 hides L2/global latency behind WMMAs.
                nv4_bf16x8 xa0[TM], xa1[TM];
                load_a(k_off + 0, xa0);
                load_a(k_off + 1, xa1);
                mma_step(cur, 0, xa0);
                load_a(k_off + 2, xa0);
                mma_step(cur, 1, xa1);

                if (q < 3) {
                    dequant_q(nxt, q + 1, wc_nxt, sc_cur);
                } else if (b + 1 < blocks) {
#pragma unroll
                    for (int p = 0; p < NP; ++p) sc_cur[p] = sc_nxt[p];
                    dequant_q(nxt, 0, wc_nxt, sc_cur);
                }

                load_a(k_off + 3, xa1);
                mma_step(cur, 2, xa0);
                mma_step(cur, 3, xa1);
            } else {
                // d128_pair keeps A single-buffered so VGPRs stay comfortably under 256 with zero spills.
                nv4_bf16x8 xa[TM];
                load_a(k_off + 0, xa);
                mma_step(cur, 0, xa);
                load_a(k_off + 1, xa);
                mma_step(cur, 1, xa);

                if (q < 3) {
                    dequant_q(nxt, q + 1, wc_nxt, sc_cur);
                } else if (b + 1 < blocks) {
#pragma unroll
                    for (int p = 0; p < NP; ++p) sc_cur[p] = sc_nxt[p];
                    dequant_q(nxt, 0, wc_nxt, sc_cur);
                }

                load_a(k_off + 2, xa);
                mma_step(cur, 2, xa);
                load_a(k_off + 3, xa);
                mma_step(cur, 3, xa);
            }

#pragma unroll
            for (int p = 0; p < NP; ++p) wc_nxt[p] = wc_cur[p];
            if (q < 3 || b + 1 < blocks) __syncthreads();
        }
    }

#pragma unroll
    for (int u = 0; u < 2; ++u) {
        const int t_out = bx * 4 + wn * 2 + u;
        if (t_out >= a.tiles) continue;
        const Nv4Tile otile = nv4_tile<1>(a, t_out);
        if constexpr (PAIR) {
            const float g0 = a.mem[0].global, g1 = a.mem[1].global;
            unsigned short* out0 = static_cast<unsigned short*>(a.mem[0].out);
            const int ldo = a.mem[0].ldo;
#pragma unroll
            for (int mt = 0; mt < TM; ++mt) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int r = row0 + (wm * TM + mt) * 16 + h * 8 + i;
                    if (r >= a.m) continue;
                    const float gt = acc[0][u][mt][i] * g0;
                    const float up = acc[1][u][mt][i] * g1;
                    const float v = gt / (1.0f + __expf(-gt)) * up;
                    out0[static_cast<long long>(r) * ldo + otile.col + c16] = nv4_bf16_bits(v);
                }
            }
        } else {
            const int mi = otile.mi;
            const float g0 = nv4_pick(a, mi, [](const Nv4Member& m) { return m.global; });
            void* out0 = nv4_pick(a, mi, [](const Nv4Member& m) { return m.out; });
            const int ldo = nv4_pick(a, mi, [](const Nv4Member& m) { return m.ldo; });
#pragma unroll
            for (int mt = 0; mt < TM; ++mt) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int r = row0 + (wm * TM + mt) * 16 + h * 8 + i;
                    if (r >= a.m) continue;
                    const float v = acc[0][u][mt][i] * g0;
                    const long long at = static_cast<long long>(r) * ldo + otile.col + c16;
                    if (a.epi == 1) static_cast<unsigned short*>(out0)[at] = nv4_bf16_bits(v);
                    else static_cast<float*>(out0)[at] = v;
                }
            }
        }
    }
#else
    __builtin_trap();
#endif
}

}  // namespace rocm
}  // namespace tf
