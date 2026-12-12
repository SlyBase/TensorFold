#pragma once

// gfx12 WMMA tile for 4-bit MLX affine products of up to 64 rows outside a lane round (a drafter frame, an absorb).
// A block owns 16 columns of one side; its 8 waves split K by groups and fold their sums through LDS. In a group a
// lane half takes the codes of its half of K, a word a step, and x of the same K, so a lane reads its words in order.

#include "common/vec.hpp"
#include "quant/mlx_decoder.hpp"
#include "tiles/epilogue.hpp"

namespace tf {
namespace rocm {

constexpr int kAw12Waves = 8;
constexpr int kAw12Tiles = 4;  // 16-row tiles: 64 rows at most

#if TF_DEVICE_WMMA_GFX12

typedef short aw12_bf16x8 __attribute__((ext_vector_type(8)));
typedef float aw12_f32x8 __attribute__((ext_vector_type(8)));

// A word's 8 codes in order as BF16: a byte's float is exact and its top half is the BF16.
__device__ __forceinline__ aw12_bf16x8 aw12_codes(uint32_t w) {
    auto f = [](uint32_t v, int b) {
        uint32_t r;
        switch (b) {
            case 0: asm("v_cvt_f32_ubyte0 %0, %1" : "=v"(r) : "v"(v)); break;
            case 1: asm("v_cvt_f32_ubyte1 %0, %1" : "=v"(r) : "v"(v)); break;
            case 2: asm("v_cvt_f32_ubyte2 %0, %1" : "=v"(r) : "v"(v)); break;
            default: asm("v_cvt_f32_ubyte3 %0, %1" : "=v"(r) : "v"(v)); break;
        }
        return r;
    };
    const uint32_t e = w & 0x0F0F0F0Fu;         // codes 0, 2, 4, 6
    const uint32_t o = (w >> 4) & 0x0F0F0F0Fu;  // codes 1, 3, 5, 7
    u32x4 r;
    r.x = __builtin_amdgcn_perm(f(o, 0), f(e, 0), 0x07060302u);
    r.y = __builtin_amdgcn_perm(f(o, 1), f(e, 1), 0x07060302u);
    r.z = __builtin_amdgcn_perm(f(o, 2), f(e, 2), 0x07060302u);
    r.w = __builtin_amdgcn_perm(f(o, 3), f(e, 3), 0x07060302u);
    return __builtin_bit_cast(aw12_bf16x8, r);
}

// A lane half's words of one group: G / 16 of them.
template <int G>
struct Aw12Words {
    static constexpr int kN = G / 16;
    uint32_t w[kN];
    __device__ __forceinline__ void load(const uint32_t* p) {
        if constexpr (kN == 2) {
            const uint2 v = *reinterpret_cast<const uint2*>(p);
            w[0] = v.x;
            w[1] = v.y;
        } else {
#pragma unroll
            for (int i = 0; i < kN / 4; ++i) {
                const u32x4 v = reinterpret_cast<const u32x4*>(p)[i];
                w[4 * i] = v.x;
                w[4 * i + 1] = v.y;
                w[4 * i + 2] = v.z;
                w[4 * i + 3] = v.w;
            }
        }
    }
};

// Sides: a group launch's products (count 0: the Affine's one). A block: 16 NT columns of one side, MT row tiles.
// PAIR: sides 0 and 1 are gate and up, a block the same 16 columns of each; out is silu(gate) * up as tf_silu_mul.
template <int MT, int NT, int G, class Sides, bool PAIR = false>
__device__ __forceinline__ void affine_wmma12_tile(const Affine& a, const Sides& sides) {
    static_assert(!PAIR || NT == 2);
    using Dec = MlxDecoder<4>;
    constexpr int T = MT * NT;  // 16 x 16 tiles a wave sums
    __shared__ float red[kAw12Waves / 2][T * 8][32];
    int bx = blockIdx.x;
    const uint32_t* words = a.words;
    GroupTable st = a.scale, bt = a.bias;
    void* out = a.out16 != nullptr ? static_cast<void*>(a.out16) : static_cast<void*>(a.out);
    int n = a.n;
    bool half = a.out16 != nullptr;
    const uint32_t* wside[NT];
    GroupTable sside[NT], bside[NT];
    if constexpr (PAIR) {
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            wside[nt] = static_cast<const uint32_t*>(sides.words[nt]);
            sside[nt] = st;
            sside[nt].p = sides.scale[nt];
            bside[nt] = bt;
            bside[nt].p = sides.bias[nt];
        }
        out = sides.out[0];
        n = sides.n[0];
        half = true;
    } else if (sides.count > 0) {
        int s = 0;
        while (s + 1 < sides.count && bx >= sides.first[s + 1]) ++s;
        bx -= sides.first[s];
        words = sides.words[s];
        st.p = sides.scale[s];
        bt.p = sides.bias[s];
        out = sides.out[s];
        n = sides.n[s];
        half = sides.out_half != 0;
    }
    if constexpr (!PAIR) {
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            wside[nt] = words;
            sside[nt] = st;
            bside[nt] = bt;
        }
    }
    constexpr int kTileStep = PAIR ? 0 : 16;
    const int n0 = bx * 16 * (PAIR ? 1 : NT);
    const int tid = threadIdx.x, lane = tid & 31;
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int cl = lane & 15, rh = lane >> 4;
    const int K = a.k, groups = K / G;
    constexpr int kSteps = G / 16;
    const uint32_t* wcol[NT];
    long long tcol[NT];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        const int c = n0 + nt * kTileStep + cl < n ? n0 + nt * kTileStep + cl : n - 1;
        wcol[nt] = wside[nt] + static_cast<long long>(c) * (K / 8) + rh * kSteps;
        tcol[nt] = static_cast<long long>(c) * groups;
    }
    const int g0 = wave * groups / kAw12Waves, g1 = (wave + 1) * groups / kAw12Waves;
    const short* xr[MT];
    bool live[MT];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        const int r = mt * 16 + cl;
        live[mt] = r < a.m;
        xr[mt] = static_cast<const short*>(a.x) + static_cast<long long>(live[mt] ? r : 0) * K + rh * (G / 2);
    }
    const aw12_bf16x8 zero8 = {0, 0, 0, 0, 0, 0, 0, 0};
    const short one = 0x3F80;
    const aw12_bf16x8 ones = {one, one, one, one, one, one, one, one};
    const aw12_f32x8 zf = {0, 0, 0, 0, 0, 0, 0, 0};
    aw12_f32x8 acc[MT][NT];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) acc[mt][nt] = zf;

    // one group's loads a wave at a time: the registers a second set would take buy more waves in flight instead
    Aw12Words<G> cur[NT];
    TableBits cs[NT], cb[NT];
    aw12_bf16x8 cx[MT][kSteps];
    auto fetch = [&](int g, Aw12Words<G> (&w)[NT], TableBits (&s)[NT], TableBits (&b)[NT], aw12_bf16x8 (&xa)[MT][kSteps]) {
#pragma unroll
        for (int mt = 0; mt < MT; ++mt)
#pragma unroll
            for (int st_ = 0; st_ < kSteps; ++st_)
                xa[mt][st_] = live[mt] ? *reinterpret_cast<const aw12_bf16x8*>(xr[mt] + static_cast<long long>(g) * G + st_ * 8) : zero8;
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            w[nt].load(wcol[nt] + static_cast<long long>(g) * (G / 8));
            s[nt] = Dec::table_bits(sside[nt], tcol[nt] + g);
            b[nt] = Dec::table_bits(bside[nt], tcol[nt] + g);
        }
    };
    for (int g = g0; g < g1; ++g) {
        fetch(g, cur, cs, cb, cx);
        aw12_f32x8 d[MT][NT], sx[MT];
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            sx[mt] = zf;
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) d[mt][nt] = zf;
        }
#pragma unroll
        for (int s = 0; s < kSteps; ++s) {
            aw12_bf16x8 af[MT];
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) af[mt] = cx[mt][s];
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                const aw12_bf16x8 b = aw12_codes(cur[nt].w[s]);
#pragma unroll
                for (int mt = 0; mt < MT; ++mt) d[mt][nt] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(af[mt], b, d[mt][nt]);
            }
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) sx[mt] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(af[mt], ones, sx[mt]);
        }
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            const float sc = Dec::table_float(sside[nt], cs[nt]), bi = Dec::table_float(bside[nt], cb[nt]);
#pragma unroll
            for (int mt = 0; mt < MT; ++mt)
#pragma unroll
                for (int i = 0; i < 8; ++i)
                    acc[mt][nt][i] = Dec::fold_bias(Dec::fold_scale(acc[mt][nt][i], d[mt][nt][i], sc), sx[mt][i], bi);
        }
    }
    // the waves' sums folded in halves through LDS: 8 -> 4 -> 2 -> 1
#pragma unroll
    for (int live_w = kAw12Waves / 2; live_w >= 1; live_w >>= 1) {
        if (wave >= live_w && wave < 2 * live_w) {
#pragma unroll
            for (int mt = 0; mt < MT; ++mt)
#pragma unroll
                for (int nt = 0; nt < NT; ++nt)
#pragma unroll
                    for (int i = 0; i < 8; ++i) red[wave - live_w][(mt * NT + nt) * 8 + i][lane] = acc[mt][nt][i];
        }
        __syncthreads();
        if (wave < live_w) {
#pragma unroll
            for (int mt = 0; mt < MT; ++mt)
#pragma unroll
                for (int nt = 0; nt < NT; ++nt)
#pragma unroll
                    for (int i = 0; i < 8; ++i) acc[mt][nt][i] += red[wave][(mt * NT + nt) * 8 + i][lane];
        }
        __syncthreads();
    }
    if (wave != 0) return;
    if constexpr (PAIR) {
        // g and u rounded as the group launch writes them, silu(g) rounded, then that times u rounded
        auto wide = [](float v) { return __uint_as_float(static_cast<uint32_t>(__builtin_bit_cast(unsigned short, narrow<DotBF16>(v))) << 16); };
        const int c = n0 + cl;
        if (c >= n) return;
#pragma unroll
        for (int mt = 0; mt < MT; ++mt)
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int row = mt * 16 + 8 * rh + i;
                if (row >= a.m) continue;
                const float g = wide(acc[mt][0][i]), u = wide(acc[mt][1][i]);
                static_cast<__bf16*>(out)[static_cast<long long>(row) * n + c] = narrow<DotBF16>(wide(g / (1.0f + expf(-g))) * u);
            }
        return;
    }
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            const int c = n0 + nt * 16 + cl;
            if (c >= n) continue;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int row = mt * 16 + 8 * rh + i;
                if (row >= a.m) continue;
                const long long at = static_cast<long long>(row) * n + c;
                if (half) {
                    static_cast<__bf16*>(out)[at] = narrow<DotBF16>(acc[mt][nt][i]);
                } else {
                    static_cast<float*>(out)[at] = acc[mt][nt][i];
                }
            }
        }
    }
}

#endif

}  // namespace rocm
}  // namespace tf
