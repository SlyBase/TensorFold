#pragma once

// ModelOpt NVFP4 W4A16 on gfx12 WMMA over the checkpoint's bytes repacked once at load into fragment records.
// Each code becomes the exact BF16 of level x group scale in registers, and every row count runs the same WMMA steps,
// and K order, so a row's bits never depend on how many rows share the launch.
//
// Record (tile t of 16 columns, block b of 256 K) at (t * k / 256 + b) * 2304 bytes: four 512-byte code pieces q, lane l
// holding column 16t + l % 16's codes at K 256b + 128 (l / 16) + 32q .. +32 (16 bytes, checkpoint nibble order), then
// 256 bytes of E4M3 scales, lane l's 8 for groups 16b + 8 (l / 16) .. +8. A wave reads each record as one stream.

#include <hip/hip_runtime.h>

#include <cstdint>

#include "common/arch.hpp"

namespace tf {
namespace rocm {

constexpr int kNv4Block = 256;    // K a record covers
constexpr int kNv4Record = 2304;  // bytes a record: 2048 of codes, 256 of scales
constexpr int kNv4Members = 4;    // projections one launch may group
constexpr int kNv4Threads = 128;  // four waves a workgroup, one tile each

// One projection of a grouped launch: its codes, scales, global scale, outputs and their row stride.
struct Nv4Member {
    const uint8_t* pack;    // (n / 16, k / 256) records of tf_nv4_pack
    void* out;              // (m, ldo) f32 or bf16 by epi
    float global;           // weight_scale_2
    int n;                  // columns, a multiple of 32
    int ldo;                // out's row stride in elements
    int tiles;              // first tile past this member: cumulative 16-column tiles (32 with pairs)
};

// out = x . W^T for BF16 x (m, k); epi 0 stores f32, 1 BF16, 2 BF16 silu(member 0) * member 1 into member 0's out.
struct Nv4Wmma {
    const void* x;  // (m, ldx) bf16
    int ldx;
    int m;
    int k;          // a multiple of kNv4Block
    int members;
    int epi;
    int tiles;      // the launch's tiles: the last member's cumulative count
    int pad;
    Nv4Member mem[kNv4Members];
};

typedef __bf16 nv4_bf16x8 __attribute__((ext_vector_type(8)));
typedef float nv4_f32x8 __attribute__((ext_vector_type(8)));
typedef unsigned nv4_u32x4 __attribute__((ext_vector_type(4)));
typedef unsigned nv4_u32x2 __attribute__((ext_vector_type(2)));

// Member `i`'s field by constant index, so the launch argument never moves to scratch.
template <class F>
__device__ __forceinline__ auto nv4_pick(const Nv4Wmma& a, int i, F f) {
    return i == 0 ? f(a.mem[0]) : i == 1 ? f(a.mem[1]) : i == 2 ? f(a.mem[2]) : f(a.mem[3]);
}

// A group's eight magnitudes times its scale as BF16, split into low and high byte tables for v_perm lookups.
struct Nv4Table {
    unsigned lo_l, lo_h, hi_l, hi_h;
};

template <int BYTE>
__device__ __forceinline__ Nv4Table nv4_table(unsigned scale_word) {
#if TF_DEVICE_WMMA_GFX12
    const float s = __builtin_amdgcn_cvt_f32_fp8(static_cast<int>(scale_word), BYTE);
#else
    const float s = 0.f;
#endif
    const unsigned s0 = __float_as_uint(s) >> 16;
    const unsigned s1 = __float_as_uint(s * 1.5f) >> 16;
    const unsigned inc = s0 != 0u ? 0x00800080u : 0u;
    const unsigned p23 = s0 | (s1 << 16);
    const unsigned p45 = p23 + inc;
    const unsigned p67 = p45 + inc;
    const unsigned p01 = (s0 - (inc & 0xffffu)) << 16;
    Nv4Table t;
    t.lo_l = __builtin_amdgcn_perm(p23, p01, 0x06040200u);
    t.hi_l = __builtin_amdgcn_perm(p23, p01, 0x07050301u);
    t.lo_h = __builtin_amdgcn_perm(p67, p45, 0x06040200u);
    t.hi_h = __builtin_amdgcn_perm(p67, p45, 0x07050301u);
    return t;
}

// Four codes (one a byte, low three bits the magnitude, bit 3 the sign) as two words of BF16 pairs.
__device__ __forceinline__ void nv4_four(const Nv4Table& t, unsigned s, unsigned& d0, unsigned& d1) {
    const unsigned i = s & 0x07070707u;
    const unsigned lo = __builtin_amdgcn_perm(t.lo_h, t.lo_l, i);
    const unsigned hi = __builtin_amdgcn_perm(t.hi_h, t.hi_l, i) | ((s << 4) & 0x80808080u);
    d0 = __builtin_amdgcn_perm(hi, lo, 0x05010400u);
    d1 = __builtin_amdgcn_perm(hi, lo, 0x07030602u);
}

// Eight codes of one word as the B fragment's eight BF16, in K order.
__device__ __forceinline__ nv4_bf16x8 nv4_dequant(const Nv4Table& t, unsigned w) {
    const unsigned e = w & 0x0f0f0f0fu;
    const unsigned o = (w >> 4) & 0x0f0f0f0fu;
    unsigned d0, d1, d2, d3;
    nv4_four(t, __builtin_amdgcn_perm(o, e, 0x05010400u), d0, d1);
    nv4_four(t, __builtin_amdgcn_perm(o, e, 0x07030602u), d2, d3);
    return __builtin_bit_cast(nv4_bf16x8, nv4_u32x4{d0, d1, d2, d3});
}

__device__ __forceinline__ nv4_f32x8 nv4_mma(nv4_bf16x8 a, nv4_bf16x8 b, nv4_f32x8 c) {
#if TF_DEVICE_WMMA_GFX12
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, c);
#else
    return c;
#endif
}

// The served step: products and sums in fp32 on the WMMA unit. The contract's control swaps in a narrower one.
struct Nv4Exact {
    __device__ static nv4_f32x8 mma(nv4_bf16x8 a, nv4_bf16x8 b, nv4_f32x8 c) { return nv4_mma(a, b, c); }
};

__device__ __forceinline__ unsigned short nv4_bf16_bits(float f) {
    const unsigned u = __float_as_uint(f);
    return f != f ? 0x7fc0 : static_cast<unsigned short>((u + ((u >> 16) & 1u) + 0x7fffu) >> 16);
}

// The tile's columns: member, its first column and its pointers. Pairs (epi 2) take member 1's matching tile too.
struct Nv4Tile {
    const uint8_t* rec[2];
    int col;
    int mi;
};

template <int NT>
__device__ __forceinline__ Nv4Tile nv4_tile(const Nv4Wmma& a, int t) {
    int mi = 0;
#pragma unroll
    for (int i = 0; i < kNv4Members - 1; ++i) mi += (i + 1 < a.members && t >= nv4_pick(a, i, [](const Nv4Member& m) { return m.tiles; })) ? 1 : 0;
    const int first = mi == 0 ? 0 : nv4_pick(a, mi - 1, [](const Nv4Member& m) { return m.tiles; });
    Nv4Tile r;
    r.mi = mi;
    const int cols_per = a.epi == 2 ? 16 : 16 * NT;
    r.col = (t - first) * cols_per;
    const long long tile_bytes = static_cast<long long>(a.k / kNv4Block) * kNv4Record;
    const uint8_t* p0 = nv4_pick(a, mi, [](const Nv4Member& m) { return m.pack; });
    r.rec[0] = p0 + (r.col / 16) * tile_bytes;
    r.rec[1] = a.epi == 2 ? a.mem[1].pack + (r.col / 16) * tile_bytes : r.rec[0] + tile_bytes;
    return r;
}

// The epilogue: x global, then f32, BF16, or BF16 silu(gate) * up; D lane l, element i is row 8 (l / 16) + i.
template <int MT, int NT>
__device__ __forceinline__ void nv4_store(const Nv4Wmma& a, const Nv4Tile& tile, const nv4_f32x8 (&acc)[NT][MT], int c16, int h, int row0 = 0) {
    const int mi = tile.mi;
    const float g0 = nv4_pick(a, mi, [](const Nv4Member& m) { return m.global; });
    void* out0 = nv4_pick(a, mi, [](const Nv4Member& m) { return m.out; });
    const int ldo = nv4_pick(a, mi, [](const Nv4Member& m) { return m.ldo; });
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int r = row0 + mt * 16 + h * 8 + i;
            if (r >= a.m) continue;
            if (a.epi == 2) {
                const float gt = acc[0][mt][i] * g0;
                const float up = acc[NT - 1][mt][i] * a.mem[1].global;
                const float v = gt / (1.0f + __expf(-gt)) * up;
                static_cast<unsigned short*>(out0)[static_cast<long long>(r) * ldo + tile.col + c16] = nv4_bf16_bits(v);
                continue;
            }
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                const float v = acc[nt][mt][i] * g0;
                const long long at = static_cast<long long>(r) * ldo + tile.col + nt * 16 + c16;
                if (a.epi == 1) static_cast<unsigned short*>(out0)[at] = nv4_bf16_bits(v);
                else static_cast<float*>(out0)[at] = v;
            }
        }
    }
}

// One wave a tile of NT 16-column pieces and MT 16-row pieces, each output one WMMA chain over all of K in order.
template <int MT, int NT, class Step = Nv4Exact, int DEPTH = 2>
__device__ __forceinline__ void nv4_wmma_tile(const Nv4Wmma& a) {
#if TF_DEVICE_WMMA_GFX12
    const int lane = threadIdx.x & 31;
    const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5);
    const int c16 = lane & 15, h = lane >> 4;
    const int t = blockIdx.x * (blockDim.x >> 5) + wave;
    if (t >= a.tiles) return;
    const Nv4Tile tile = nv4_tile<NT>(a, t);
    const int b0 = 0, b1 = a.k / kNv4Block;
    const nv4_u32x4* wp[NT];
    const nv4_u32x2* sp[NT];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        wp[nt] = reinterpret_cast<const nv4_u32x4*>(tile.rec[nt]) + lane;
        sp[nt] = reinterpret_cast<const nv4_u32x2*>(tile.rec[nt] + 2048) + lane;
    }
    const __bf16* x = static_cast<const __bf16*>(a.x);
    const nv4_u32x4* xp[MT];
    bool live[MT];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        const int r = mt * 16 + c16;
        live[mt] = r < a.m;
        xp[mt] = reinterpret_cast<const nv4_u32x4*>(x + static_cast<long long>(live[mt] ? r : 0) * a.ldx + h * 128);
    }

    nv4_f32x8 acc[NT][MT];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) acc[nt][mt] = nv4_f32x8{0, 0, 0, 0, 0, 0, 0, 0};
    }

    // Weights run DEPTH blocks ahead; a block's activations load before the next weights so waits never cover them.
    constexpr bool kWhole = MT <= 2;
    nv4_u32x4 wn[DEPTH][NT][4];
    nv4_u32x2 sn[DEPTH][NT];
    auto fetch = [&](int d, int b) {
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
#pragma unroll
            for (int q = 0; q < 4; ++q) wn[d][nt][q] = __builtin_nontemporal_load(wp[nt] + b * (kNv4Record / 16) + q * 32);
            sn[d][nt] = __builtin_nontemporal_load(sp[nt] + b * (kNv4Record / 8));
        }
    };
#pragma unroll
    for (int d = 0; d < DEPTH; ++d) {
        if (b0 + d < b1) fetch(d, b0 + d);
    }
    for (int b = b0; b < b1; ++b) {
        nv4_u32x4 xw[kWhole ? MT : 1][kWhole ? 16 : 1];
        if constexpr (kWhole) {
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
                for (int j = 0; j < 16; ++j) xw[mt][j] = live[mt] ? xp[mt][b * 32 + j] : nv4_u32x4{0, 0, 0, 0};
            }
        }
        nv4_u32x4 wc[NT][4];
        nv4_u32x2 sc[NT];
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
#pragma unroll
            for (int q = 0; q < 4; ++q) wc[nt][q] = wn[0][nt][q];
            sc[nt] = sn[0][nt];
        }
#pragma unroll
        for (int d = 0; d + 1 < DEPTH; ++d) {
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
#pragma unroll
                for (int q = 0; q < 4; ++q) wn[d][nt][q] = wn[d + 1][nt][q];
                sn[d][nt] = sn[d + 1][nt];
            }
        }
        if (b + DEPTH < b1) fetch(DEPTH - 1, b + DEPTH);
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            nv4_u32x4 xa[MT][4];
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    if constexpr (kWhole) xa[mt][j] = xw[mt][q * 4 + j];
                    else xa[mt][j] = live[mt] ? xp[mt][b * 32 + q * 4 + j] : nv4_u32x4{0, 0, 0, 0};
                }
            }
#pragma unroll
            for (int gg = 0; gg < 2; ++gg) {
                Nv4Table tb[NT];
#pragma unroll
                for (int nt = 0; nt < NT; ++nt) {
                    const unsigned sw = sc[nt][q >> 1];
                    const int by = (q & 1) * 2 + gg;
                    tb[nt] = by == 0 ? nv4_table<0>(sw) : by == 1 ? nv4_table<1>(sw) : by == 2 ? nv4_table<2>(sw) : nv4_table<3>(sw);
                }
#pragma unroll
                for (int hs = 0; hs < 2; ++hs) {
                    const int j = gg * 2 + hs;
#pragma unroll
                    for (int nt = 0; nt < NT; ++nt) {
                        const nv4_bf16x8 bf = nv4_dequant(tb[nt], wc[nt][q][j]);
#pragma unroll
                        for (int mt = 0; mt < MT; ++mt) {
                            acc[nt][mt] = Step::mma(__builtin_bit_cast(nv4_bf16x8, xa[mt][j]), bf, acc[nt][mt]);
                        }
                    }
                }
            }
        }
    }

    nv4_store<MT, NT>(a, tile, acc, c16, h);
#else
    __builtin_trap();
#endif
}

// More rows: the workgroup stages each block's activations in LDS once for its kNv4LdsWaves waves, then every wave
// runs the register path's exact WMMA sequence on its own tile and its MT / MS row pieces. Slot h * 16 + (c16 ^ (4q + j))
// keeps both the row stores and the fragment reads free of bank conflicts. SwiGLU with NT = 1 puts gate and up tiles on
// different waves and hands the up sums over in LDS.
constexpr int kNv4LdsWaves = 8;

template <int MT, int NT, int MS = 1, int W = kNv4LdsWaves, class Step = Nv4Exact, int DEPTH = 2>
__device__ __forceinline__ void nv4_wmma_lds(const Nv4Wmma& a) {
#if TF_DEVICE_WMMA_GFX12
    constexpr int kUnits = MT * 16 * 32;                 // 16-byte pieces of a block's activations
    constexpr int kPer = kUnits / (W * 32);   // pieces a thread stages
    constexpr int MW = MT / MS;                          // row pieces a wave
    __shared__ nv4_u32x4 xs[kUnits];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int c16 = lane & 15, h = lane >> 4;
    const int parts = NT == 1 && a.epi == 2 ? 2 : 1;
    const int roles = parts * MS, groups = W / roles;
    const int g = wave / roles, part = wave % roles / MS, mh = wave % MS;
    const int t = blockIdx.x * groups + g;
    const bool active = t < a.tiles;
    Nv4Tile tile = nv4_tile<NT>(a, active ? t : 0);
    if (parts == 2) {
        const long long tile_bytes = static_cast<long long>(a.k / kNv4Block) * kNv4Record;
        tile.rec[0] = (part == 0 ? a.mem[0].pack : a.mem[1].pack) + (active ? t : 0) * tile_bytes;
    }
    const int blocks = a.k / kNv4Block;
    const __bf16* x = static_cast<const __bf16*>(a.x);

    const nv4_u32x4* src[kPer];
    int dst[kPer];
    bool live[kPer];
#pragma unroll
    for (int i = 0; i < kPer; ++i) {
        const int u = tid + i * W * 32;
        const int row = u >> 5, c = u & 31;
        const int mt = row >> 4, r16 = row & 15, hh = c >> 4, q = (c >> 2) & 3, j = c & 3;
        live[i] = row < a.m;
        src[i] = reinterpret_cast<const nv4_u32x4*>(x + static_cast<long long>(live[i] ? row : 0) * a.ldx) + c;
        dst[i] = ((mt * 4 + q) * 4 + j) * 32 + hh * 16 + (r16 ^ (q * 4 + j));
    }
    nv4_u32x4 stage[kPer];
    auto load_x = [&](int b) {
#pragma unroll
        for (int i = 0; i < kPer; ++i) stage[i] = live[i] ? src[i][b * 32] : nv4_u32x4{0, 0, 0, 0};
    };
    auto store_x = [&]() {
#pragma unroll
        for (int i = 0; i < kPer; ++i) xs[dst[i]] = stage[i];
    };

    const nv4_u32x4* wp[NT];
    const nv4_u32x2* sp[NT];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        wp[nt] = reinterpret_cast<const nv4_u32x4*>(tile.rec[nt]) + lane;
        sp[nt] = reinterpret_cast<const nv4_u32x2*>(tile.rec[nt] + 2048) + lane;
    }
    nv4_f32x8 acc[NT][MW];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
#pragma unroll
        for (int mt = 0; mt < MW; ++mt) acc[nt][mt] = nv4_f32x8{0, 0, 0, 0, 0, 0, 0, 0};
    }
    nv4_u32x4 wn[DEPTH][NT][4];
    nv4_u32x2 sn[DEPTH][NT];
    auto fetch = [&](int d, int b) {
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
#pragma unroll
            for (int q = 0; q < 4; ++q) wn[d][nt][q] = __builtin_nontemporal_load(wp[nt] + b * (kNv4Record / 16) + q * 32);
            sn[d][nt] = __builtin_nontemporal_load(sp[nt] + b * (kNv4Record / 8));
        }
    };

    load_x(0);
    store_x();
    if (active) {
#pragma unroll
        for (int d = 0; d < DEPTH; ++d) {
            if (d < blocks) fetch(d, d);
        }
    }
    __syncthreads();
    for (int b = 0; b < blocks; ++b) {
        if (b + 1 < blocks) load_x(b + 1);
        if (active) {
            nv4_u32x4 wc[NT][4];
            nv4_u32x2 sc[NT];
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
#pragma unroll
                for (int q = 0; q < 4; ++q) wc[nt][q] = wn[0][nt][q];
                sc[nt] = sn[0][nt];
            }
#pragma unroll
            for (int d = 0; d + 1 < DEPTH; ++d) {
#pragma unroll
                for (int nt = 0; nt < NT; ++nt) {
#pragma unroll
                    for (int q = 0; q < 4; ++q) wn[d][nt][q] = wn[d + 1][nt][q];
                    sn[d][nt] = sn[d + 1][nt];
                }
            }
            if (b + DEPTH < blocks) fetch(DEPTH - 1, b + DEPTH);
#pragma unroll
            for (int q = 0; q < 4; ++q) {
#pragma unroll
                for (int gg = 0; gg < 2; ++gg) {
                    Nv4Table tb[NT];
#pragma unroll
                    for (int nt = 0; nt < NT; ++nt) {
                        const unsigned sw = sc[nt][q >> 1];
                        const int by = (q & 1) * 2 + gg;
                        tb[nt] = by == 0 ? nv4_table<0>(sw) : by == 1 ? nv4_table<1>(sw) : by == 2 ? nv4_table<2>(sw) : nv4_table<3>(sw);
                    }
#pragma unroll
                    for (int hs = 0; hs < 2; ++hs) {
                        const int j = gg * 2 + hs;
                        nv4_bf16x8 bf[NT];
#pragma unroll
                        for (int nt = 0; nt < NT; ++nt) bf[nt] = nv4_dequant(tb[nt], wc[nt][q][j]);
#pragma unroll
                        for (int mt = 0; mt < MW; ++mt) {
                            const nv4_u32x4 xa = xs[(((mh * MW + mt) * 4 + q) * 4 + j) * 32 + h * 16 + (c16 ^ (q * 4 + j))];
#pragma unroll
                            for (int nt = 0; nt < NT; ++nt) acc[nt][mt] = Step::mma(__builtin_bit_cast(nv4_bf16x8, xa), bf[nt], acc[nt][mt]);
                        }
                    }
                }
            }
        }
        __syncthreads();
        if (b + 1 < blocks) {
            store_x();
            __syncthreads();
        }
    }
    if (parts == 2) {
        nv4_f32x8* ups = reinterpret_cast<nv4_f32x8*>(xs);
        if (part == 1) {
#pragma unroll
            for (int mt = 0; mt < MW; ++mt) ups[((g * MS + mh) * MW + mt) * 32 + lane] = acc[0][mt];
        }
        __syncthreads();
        if (part == 1 || !active) return;
        const long long base = static_cast<long long>(t) * 16 + c16;
        unsigned short* out = static_cast<unsigned short*>(a.mem[0].out);
#pragma unroll
        for (int mt = 0; mt < MW; ++mt) {
            const nv4_f32x8 u = ups[((g * MS + mh) * MW + mt) * 32 + lane];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int r = (mh * MW + mt) * 16 + h * 8 + i;
                if (r >= a.m) continue;
                const float gt = acc[0][mt][i] * a.mem[0].global;
                const float up = u[i] * a.mem[1].global;
                out[static_cast<long long>(r) * a.mem[0].ldo + base] = nv4_bf16_bits(gt / (1.0f + __expf(-gt)) * up);
            }
        }
        return;
    }
    if (!active) return;
    nv4_store<MW, NT>(a, tile, acc, c16, h, mh * MW * 16);
#else
    __builtin_trap();
#endif
}

// The load-time repack: one thread a (tile, block, lane) moves its 64 code bytes and 8 scale bytes into the record.
__device__ __forceinline__ void nv4_pack(const uint8_t* codes, const uint8_t* scales, uint8_t* pack, int n, int k) {
    const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int blocks = k / kNv4Block;
    if (i >= static_cast<long long>(n / 16) * blocks * 32) return;
    const int lane = static_cast<int>(i & 31);
    const long long rec = i >> 5;
    const int b = static_cast<int>(rec % blocks);
    const long long col = (rec / blocks) * 16 + (lane & 15);
    const int h = lane >> 4;
    const nv4_u32x4* src = reinterpret_cast<const nv4_u32x4*>(codes + col * (k / 2) + b * 128 + h * 64);
    nv4_u32x4* dst = reinterpret_cast<nv4_u32x4*>(pack + rec * kNv4Record) + lane;
#pragma unroll
    for (int q = 0; q < 4; ++q) dst[q * 32] = src[q];
    const nv4_u32x2* ss = reinterpret_cast<const nv4_u32x2*>(scales + col * (k / 16) + b * 16 + h * 8);
    reinterpret_cast<nv4_u32x2*>(pack + rec * kNv4Record + 2048)[lane] = *ss;
}

}  // namespace rocm
}  // namespace tf

// Up to 16 rows each wave reads its own activations; past 16 the workgroup shares them through LDS. Pairs read two
// 16-column tiles a wave (adjacent tiles, or gate and up for the SwiGLU epilogue).
extern "C" __global__ void __launch_bounds__(tf::rocm::kNv4Threads) tf_nv4_r16(tf::rocm::Nv4Wmma a) {
    tf::rocm::nv4_wmma_tile<1, 1>(a);
}
extern "C" __global__ void __launch_bounds__(tf::rocm::kNv4Threads) tf_nv4_r16_pair(tf::rocm::Nv4Wmma a) {
    tf::rocm::nv4_wmma_tile<1, 2>(a);
}
extern "C" __global__ void __launch_bounds__(tf::rocm::kNv4LdsWaves * 32) tf_nv4_r32(tf::rocm::Nv4Wmma a) {
    tf::rocm::nv4_wmma_lds<2, 1>(a);
}
extern "C" __global__ void __launch_bounds__(tf::rocm::kNv4LdsWaves * 32) tf_nv4_r32_pair(tf::rocm::Nv4Wmma a) {
    tf::rocm::nv4_wmma_lds<2, 2>(a);
}
extern "C" __global__ void __launch_bounds__(tf::rocm::kNv4LdsWaves * 32) tf_nv4_r64(tf::rocm::Nv4Wmma a) {
    tf::rocm::nv4_wmma_lds<4, 1>(a);
}
extern "C" __global__ void __launch_bounds__(tf::rocm::kNv4LdsWaves * 32) tf_nv4_r128(tf::rocm::Nv4Wmma a) {
    tf::rocm::nv4_wmma_lds<8, 1>(a);
}

extern "C" __global__ void __launch_bounds__(256) tf_nv4_pack(const uint8_t* codes, const uint8_t* scales, uint8_t* pack, int n, int k) {
    tf::rocm::nv4_pack(codes, scales, pack, n, k);
}
