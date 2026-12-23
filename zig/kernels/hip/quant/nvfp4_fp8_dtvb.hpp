#pragma once

// 256x128 FP8 DTVB (8x1 waves, TM=2, TN=8, 16 KiB LDS) over 2304-byte records, for M > 128.
// Included from quant/nvfp4_fp8.hpp after its shared helpers and ABI structs.

namespace tf {
namespace rocm {

#if TF_DEVICE_WMMA_GFX12
template <int BAND>
__device__ __forceinline__ void nv4f_band(int& bx, int& by) {
    const int cols = static_cast<int>(gridDim.x);
    const int rows = static_cast<int>(gridDim.y);
    const int b = static_cast<int>(blockIdx.y) * cols + static_cast<int>(blockIdx.x);
    const int first = b / (BAND * cols) * BAND;
    const int in_band = b % (BAND * cols);
    const int height = min(BAND, rows - first);
    by = first + in_band % height;
    bx = in_band / height;
}

// Per-tile bounds support any N % 32 == 0 (including lm_head N = 202048) and any 1..4 grouped members.
template <bool PAIR>
__device__ __forceinline__ void nv4_fp8_dtvb256(const Nv4Fp8Args& a) {
    constexpr int BM = 256;
    constexpr int TM = 2;
    constexpr int TN = 8;
    constexpr int KS = 64;
    constexpr int NK = 4;
    constexpr int RB = 64;
    constexpr int KK = 16;

    __shared__ __attribute__((aligned(16))) nv4f_u32x2 ws[2][NK * 8 * 32];

    int bx, by;
    nv4f_band<4>(bx, by);
    const int m0 = by * BM;
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int K = a.k;

    const int c = tid & 127;
    const int hk = tid >> 7;
    const uint8_t* wptr = nullptr;
    int sdelta = 0;
    float cfold = 0.0f;
    bool live_w = false;
    if constexpr (PAIR) {
        const int is_up = c >= 64 ? 1 : 0;
        const int c64 = c & 63;
        const int t_load = bx * 4 + (c64 >> 4);
        live_w = t_load < a.tiles;
        const int c_in = c64 & 15;
        const long long tile_bytes = static_cast<long long>(K / kNv4Fp8Block) * kNv4Fp8Record;
        const uint8_t* rec = (is_up ? a.mem[1].pack : a.mem[0].pack) + static_cast<long long>(live_w ? t_load : 0) * tile_bytes;
        wptr = rec + c_in * 16 + hk * 512;
        sdelta = 2048 - c_in * 8 - hk * 510;
        cfold = live_w ? (1.0f / (is_up ? a.mem[1].cfold : a.mem[0].cfold)[t_load * 16 + c_in]) : 0.0f;
    } else {
        const int t_load = bx * 8 + (c >> 4);
        live_w = t_load < a.tiles;
        const Nv4Fp8Tile wt = nv4f_tile(a, live_w ? t_load : 0);
        const int c_in = c & 15;
        wptr = wt.rec + c_in * 16 + hk * 512;
        sdelta = 2048 - c_in * 8 - hk * 510;
        cfold = live_w ? (1.0f / wt.cfold[c_in]) : 0.0f;
    }
    const int w_lds0 = (2 * hk) * 256 + ((c >> 4) * 32) + (c & 15);

    const uint8_t* xrow[TM];
#pragma unroll
    for (int i = 0; i < TM; ++i) {
        const int r = m0 + wave * 32 + 16 * i + (lane & 15);
        xrow[i] = a.x + static_cast<long long>(r < a.m ? r : a.m - 1) * K + (KK / 2) * (lane >> 4);
    }

    nv4f_u32x4 rw;
    uint32_t rs;
    auto wfetch_rel = [&](int rel) {
        if (!live_w) {
            rw = nv4f_u32x4{0, 0, 0, 0};
            rs = 0;
            return;
        }
        const long long rb = static_cast<long long>(rel >> 2) * kNv4Fp8Record;
        const int sub = rel & 3;
        const int wo = (sub == 0) ? 0 : (sub == 1) ? 1024 : (sub == 2) ? 256 : 1280;
        const int so = (sub == 0) ? 0 : (sub == 1) ? 4 : (sub == 2) ? 128 : 132;
        rw = *reinterpret_cast<const nv4f_u32x4*>(wptr + rb + wo);
        rs = *reinterpret_cast<const uint16_t*>(wptr + rb + sdelta + so);
    };
    auto stash_w = [&](int buf, int idx, unsigned word, float sc) {
        ws[buf][idx] = nv4f_dq8_fp8(word, sc);
    };

    nv4f_f32x8 acc[TM][TN];
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) acc[i][j] = nv4f_f32x8{0, 0, 0, 0, 0, 0, 0, 0};

    const int steps = K / KS;
    if (steps > 0) {
        wfetch_rel(0);
        {
            const float s0 = nv4f_e4m3f(rs & 0xffu) * cfold;
            const float s1 = nv4f_e4m3f(rs >> 8) * cfold;
            stash_w(0, w_lds0, rw[0], s0);
            stash_w(0, w_lds0 + 16, rw[1], s0);
            stash_w(0, w_lds0 + 256, rw[2], s1);
            stash_w(0, w_lds0 + 272, rw[3], s1);
        }
        nv4f_lds_sync();
        if (1 < steps) wfetch_rel(1);

        nv4f_i32x2 rx[TM];
        auto xload_rel = [&](int byte_off) {
#pragma unroll
            for (int i = 0; i < TM; ++i) rx[i] = *reinterpret_cast<const nv4f_i32x2*>(xrow[i] + byte_off);
        };
        xload_rel(0);

        auto run_step = [&](int rel, int buf, bool has_next, bool has_w2) {
            float s0 = 0.f, s1 = 0.f;
#pragma unroll
            for (int kk = 0; kk < NK; ++kk) {
                if (kk == 1 && has_next) {
                    s0 = nv4f_e4m3f(rs & 0xffu) * cfold;
                    s1 = nv4f_e4m3f(rs >> 8) * cfold;
                }
                nv4f_i32x2 bv[2];
#pragma unroll
                for (int jb = 0; jb < TN; jb += 2) {
                    bv[0] = __builtin_bit_cast(nv4f_i32x2, ws[buf][kk * 256 + jb * 32 + lane]);
                    bv[1] = __builtin_bit_cast(nv4f_i32x2, ws[buf][kk * 256 + (jb + 1) * 32 + lane]);
                    if (jb == 0 && has_next) {
                        if (kk == 1) stash_w(buf ^ 1, w_lds0, rw[0], s0);
                        else if (kk == 2) stash_w(buf ^ 1, w_lds0 + 256, rw[2], s1);
                    } else if (jb == 2 && has_next) {
                        if (kk == 1) stash_w(buf ^ 1, w_lds0 + 16, rw[1], s0);
                        else if (kk == 2) stash_w(buf ^ 1, w_lds0 + 272, rw[3], s1);
                    }
#pragma unroll
                    for (int i = 0; i < TM; ++i) {
                        acc[i][jb] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(rx[i], bv[0], acc[i][jb]);
                        acc[i][jb + 1] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(rx[i], bv[1], acc[i][jb + 1]);
                    }
                }
                if (kk + 1 < NK) xload_rel(rel * RB + (kk + 1) * KK);
                else if (has_next) xload_rel((rel + 1) * RB);
                if (kk == 2 && has_w2) wfetch_rel(rel + 2);
            }
            if (has_next) nv4f_lds_sync();
        };

        int s = 0;
        for (; s + 4 <= steps - 2; s += 4) {
            run_step(0, 0, true, true);
            run_step(1, 1, true, true);
            run_step(2, 0, true, true);
            run_step(3, 1, true, true);
#pragma unroll
            for (int i = 0; i < TM; ++i) xrow[i] += 4 * RB;
            wptr += kNv4Fp8Record;
        }
#pragma nounroll
        for (int t = 0; s + t < steps; ++t) {
            const int buf = (s + t) & 1;
            const bool hn = (s + t + 1 < steps);
            const bool hw2 = (s + t + 2 < steps);
            float s0 = 0.f, s1 = 0.f;
            if (hn) {
                s0 = nv4f_e4m3f(rs & 0xffu) * cfold;
                s1 = nv4f_e4m3f(rs >> 8) * cfold;
            }
            for (int kk = 0; kk < NK; ++kk) {
                for (int jb = 0; jb < TN; jb += 2) {
                    const nv4f_i32x2 b0 = __builtin_bit_cast(nv4f_i32x2, ws[buf][kk * 256 + jb * 32 + lane]);
                    const nv4f_i32x2 b1 = __builtin_bit_cast(nv4f_i32x2, ws[buf][kk * 256 + (jb + 1) * 32 + lane]);
#pragma unroll
                    for (int i = 0; i < TM; ++i) {
                        acc[i][jb] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(rx[i], b0, acc[i][jb]);
                        acc[i][jb + 1] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(rx[i], b1, acc[i][jb + 1]);
                    }
                }
                if (kk + 1 < NK) xload_rel(t * RB + (kk + 1) * KK);
                else if (hn) xload_rel((t + 1) * RB);
            }
            if (hn) {
                stash_w(buf ^ 1, w_lds0, rw[0], s0);
                stash_w(buf ^ 1, w_lds0 + 16, rw[1], s0);
                stash_w(buf ^ 1, w_lds0 + 256, rw[2], s1);
                stash_w(buf ^ 1, w_lds0 + 272, rw[3], s1);
                if (hw2) wfetch_rel(t + 2);
                nv4f_lds_sync();
            }
        }
    }

    const int rbase = m0 + wave * 32 + 8 * (lane >> 4);
    const int c16 = lane & 15;
    if constexpr (PAIR) {
        uint16_t* out = static_cast<uint16_t*>(a.mem[0].out);
        const int ldo = a.mem[0].ldo;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int t_out = bx * 4 + j;
            if (t_out >= a.tiles) break;
            const int f = t_out * 16 + c16;
            const float fg = a.mem[0].global * a.mem[0].cfold[f];
            const float fu = a.mem[1].global * a.mem[1].cfold[f];
#pragma unroll
            for (int i = 0; i < TM; ++i) {
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int row = rbase + 16 * i + e;
                    if (row >= a.m) continue;
                    const float xr = a.xsc[row];
                    const float gt = acc[i][j][e] * fg * xr;
                    const float up = acc[i][j + 4][e] * fu * xr;
                    out[static_cast<long long>(row) * ldo + f] = nv4f_bf16_bits(gt / (1.0f + __expf(-gt)) * up);
                }
            }
        }
    } else {
#pragma unroll
        for (int j = 0; j < TN; ++j) {
            const int t_out = bx * 8 + j;
            if (t_out >= a.tiles) break;
            const Nv4Fp8Tile ot = nv4f_tile(a, t_out);
            const int col = ot.col + c16;
            const float fc = ot.global * ot.cfold[c16];
#pragma unroll
            for (int i = 0; i < TM; ++i) {
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int row = rbase + 16 * i + e;
                    if (row >= a.m) continue;
                    const float v = acc[i][j][e] * fc * a.xsc[row];
                    const long long at = static_cast<long long>(row) * ot.ldo + col;
                    if (a.epi == 0) static_cast<float*>(ot.out)[at] = v;
                    else static_cast<uint16_t*>(ot.out)[at] = nv4f_bf16_bits(v);
                }
            }
        }
    }
}
#endif

}  // namespace rocm
}  // namespace tf
