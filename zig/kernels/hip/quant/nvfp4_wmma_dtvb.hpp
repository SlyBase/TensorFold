#pragma once

// Exact 8-wave DTVB1 wide-row NVFP4 W4A16 WMMA for gfx12: activations stream from L1/L2 into double-buffered VGPRs
// while eight waves cooperatively dequantize 8 weight tiles (128 cols, or 64 paired gate|up cols) into 32 KiB
// double-buffered LDS, preserving r16 K order at 2 WGs/CU (16 waves/CU) with zero spills.

namespace tf {
namespace rocm {

constexpr int kNv4DtvbWaves = 8;

template <int TM, bool PAIR, class Step = Nv4Exact>
__device__ __forceinline__ void nv4_wmma_dtvb(const Nv4Wmma& a) {
#if TF_DEVICE_WMMA_GFX12
    constexpr int BM = 4 * TM * 16;
    constexpr int TILES_PER_WG = PAIR ? 4 : 8;
    __shared__ nv4_u32x4 bs[2][8][4][32];

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int wm = wave >> 1, wn = wave & 1;
    const int c16 = lane & 15, h = lane >> 4;

    const int m_slices = (a.m + BM - 1) / BM;
    const int by = static_cast<int>(blockIdx.x) % m_slices;
    const int bx = static_cast<int>(blockIdx.x) / m_slices;
    const int row0 = by * BM;

    const int t_load = bx * TILES_PER_WG + (PAIR ? (wave & 3) : wave);
    const bool load_active = t_load < a.tiles;
    const Nv4Tile ltile = nv4_tile<1>(a, load_active ? t_load : 0);
    const uint8_t* rec = (PAIR && wave >= 4) ? ltile.rec[1] : ltile.rec[0];

    const int ldx4 = a.ldx >> 3;
    const nv4_u32x4* x_base = reinterpret_cast<const nv4_u32x4*>(a.x) + h * 16;
    long long x_off[TM];
#pragma unroll
    for (int mt = 0; mt < TM; ++mt) {
        const int r = row0 + (wm * TM + mt) * 16 + c16;
        const int rs = r < a.m ? r : a.m - 1;
        x_off[mt] = static_cast<long long>(rs) * ldx4;
    }

    nv4_f32x8 acc[4][TM];
#pragma unroll
    for (int u = 0; u < 4; ++u) {
#pragma unroll
        for (int mt = 0; mt < TM; ++mt) acc[u][mt] = nv4_f32x8{0, 0, 0, 0, 0, 0, 0, 0};
    }

    auto fetch_w = [&](int b, int q, nv4_u32x4& dst) {
        if (!load_active) return;
        const long long off = static_cast<long long>(b) * kNv4Record + q * 512 + lane * 16;
        dst = *reinterpret_cast<const nv4_u32x4*>(rec + off);
    };
    auto fetch_s = [&](int b, nv4_u32x2& dst) {
        if (!load_active) return;
        const long long off = static_cast<long long>(b) * kNv4Record + 2048 + lane * 8;
        dst = *reinterpret_cast<const nv4_u32x2*>(rec + off);
    };
    auto dequant_q = [&](int buf, int q_piece, const nv4_u32x4& wc, const nv4_u32x2& sc) {
        if (!load_active) return;
        const unsigned sw = sc[q_piece >> 1];
        const Nv4Table t0 = (q_piece & 1) == 0 ? nv4_table<0>(sw) : nv4_table<2>(sw);
        const Nv4Table t1 = (q_piece & 1) == 0 ? nv4_table<1>(sw) : nv4_table<3>(sw);
        bs[buf][wave][0][lane] = __builtin_bit_cast(nv4_u32x4, nv4_dequant(t0, wc[0]));
        bs[buf][wave][1][lane] = __builtin_bit_cast(nv4_u32x4, nv4_dequant(t0, wc[1]));
        bs[buf][wave][2][lane] = __builtin_bit_cast(nv4_u32x4, nv4_dequant(t1, wc[2]));
        bs[buf][wave][3][lane] = __builtin_bit_cast(nv4_u32x4, nv4_dequant(t1, wc[3]));
    };
    auto load_a = [&](int k_off, nv4_bf16x8 (&xa)[TM]) {
#pragma unroll
        for (int mt = 0; mt < TM; ++mt) xa[mt] = __builtin_bit_cast(nv4_bf16x8, x_base[x_off[mt] + k_off]);
    };
    auto lds_sync = [&]() {
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
        __builtin_amdgcn_s_barrier();
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
    };

    const int slot0 = PAIR ? (wn * 2) : (wn * 4);
    const int slot1 = PAIR ? (4 + wn * 2) : (wn * 4 + 2);
    auto mma_step = [&](int cur, int j, const nv4_bf16x8 (&xa)[TM]) {
        const nv4_bf16x8 bf0 = __builtin_bit_cast(nv4_bf16x8, bs[cur][slot0 + 0][j][lane]);
        const nv4_bf16x8 bf1 = __builtin_bit_cast(nv4_bf16x8, bs[cur][slot0 + 1][j][lane]);
#pragma unroll
        for (int mt = 0; mt < TM; ++mt) {
            acc[0][mt] = Step::mma(xa[mt], bf0, acc[0][mt]);
            acc[1][mt] = Step::mma(xa[mt], bf1, acc[1][mt]);
        }
        const nv4_bf16x8 bf2 = __builtin_bit_cast(nv4_bf16x8, bs[cur][slot1 + 0][j][lane]);
        const nv4_bf16x8 bf3 = __builtin_bit_cast(nv4_bf16x8, bs[cur][slot1 + 1][j][lane]);
#pragma unroll
        for (int mt = 0; mt < TM; ++mt) {
            acc[2][mt] = Step::mma(xa[mt], bf2, acc[2][mt]);
            acc[3][mt] = Step::mma(xa[mt], bf3, acc[3][mt]);
        }
    };

    const int blocks = a.k / kNv4Block;
    nv4_u32x2 sc_cur, sc_nxt;
    nv4_u32x4 wc_cur, wc_nxt;
    fetch_s(0, sc_cur);
    fetch_w(0, 0, wc_cur);
    fetch_w(0, 1, wc_nxt);
    dequant_q(0, 0, wc_cur, sc_cur);
    lds_sync();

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

            nv4_bf16x8 xa0[TM], xa1[TM];
            load_a(k_off + 0, xa0);
            load_a(k_off + 1, xa1);
            mma_step(cur, 0, xa0);
            load_a(k_off + 2, xa0);
            mma_step(cur, 1, xa1);

            if (q < 3) {
                dequant_q(nxt, q + 1, wc_nxt, sc_cur);
            } else if (b + 1 < blocks) {
                sc_cur = sc_nxt;
                dequant_q(nxt, 0, wc_nxt, sc_cur);
            }

            load_a(k_off + 3, xa1);
            mma_step(cur, 2, xa0);
            mma_step(cur, 3, xa1);

            wc_nxt = wc_cur;
            if (q < 3 || b + 1 < blocks) lds_sync();
        }
    }

    if constexpr (PAIR) {
        const float g0 = a.mem[0].global, g1 = a.mem[1].global;
        unsigned short* out0 = static_cast<unsigned short*>(a.mem[0].out);
        const int ldo = a.mem[0].ldo;
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            const int t_out = bx * 4 + wn * 2 + u;
            if (t_out >= a.tiles) continue;
            const Nv4Tile otile = nv4_tile<1>(a, t_out);
#pragma unroll
            for (int mt = 0; mt < TM; ++mt) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int r = row0 + (wm * TM + mt) * 16 + h * 8 + i;
                    if (r >= a.m) continue;
                    const float gt = acc[u][mt][i] * g0;
                    const float up = acc[u + 2][mt][i] * g1;
                    const float v = gt / (1.0f + __expf(-gt)) * up;
                    out0[static_cast<long long>(r) * ldo + otile.col + c16] = nv4_bf16_bits(v);
                }
            }
        }
    } else {
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int t_out = bx * 8 + wn * 4 + u;
            if (t_out >= a.tiles) continue;
            const Nv4Tile otile = nv4_tile<1>(a, t_out);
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
                    const float v = acc[u][mt][i] * g0;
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
