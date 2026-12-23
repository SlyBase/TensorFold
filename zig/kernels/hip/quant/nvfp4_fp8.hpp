#pragma once

// ModelOpt NVFP4 W4A8 FP8 WMMA on gfx12 over the same load-time 2304-byte records as quant/nvfp4_wmma.hpp.
// Each column's E4M3 group scales are folded once at load time by a power-of-two cfold[col] so 6 * max_s / cfold <= 448;
// activations are quantized per row to E4M3 (sc[r] = amax / 448); outputs multiply back xsc[r] * cfold[col] * global.
//
// Two families cover all row counts past 32 without losing roof or rejecting partial 128-col tails (e.g. N = 202048):
//   - nv4_fp8_lds128<MT, PAIR, 8> (MT = 4, 6, 8 for M <= 64, 96, 128): 128-K double-buffered coalesced A-in-LDS +
//     nontemporal B-in-reg, 107-153 VGPRs, 0 spills, 16-32 KiB LDS (8-12 waves/SIMD).
//   - nv4_fp8_dtvb256<PAIR> (M > 128): 256x128 8x1-wave B-in-LDS DTVB, 16 KiB LDS, <=192 VGPRs, 0 spills, with per-tile
//     bounds so any N % 32 == 0 and any grouped 1..4 members run cleanly.

#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>

#include "common/arch.hpp"

namespace tf {
namespace rocm {

constexpr int kNv4Fp8Block = 256;
constexpr int kNv4Fp8Record = 2304;
constexpr int kNv4Fp8Members = 4;

struct Nv4Fp8Member {
    const uint8_t* pack;   // (n / 16, k / 256) records of tf_nv4_pack
    const float* cfold;    // (n) power-of-two column folds from tf_nv4_col_fold
    void* out;             // (m, ldo) f32 or bf16 by epi
    float global;          // weight_scale_2
    int n;                 // columns, a multiple of 32
    int ldo;               // out's row stride in elements
    int tiles;             // cumulative 16-column tiles (SwiGLU: gate's tiles only)
};

struct Nv4Fp8Args {
    const uint8_t* x;      // (m, k) e4m3 from tf_nv4_quant_x
    const float* xsc;      // (m) f32 row scales from tf_nv4_quant_x
    int m;
    int k;                 // a multiple of 256
    int members;           // 1..4
    int epi;               // 0: f32, 1: bf16, 2: swiglu (bf16)
    int tiles;             // total 16-column tiles
    int pad;
    Nv4Fp8Member mem[kNv4Fp8Members];
};
static_assert(sizeof(Nv4Fp8Member) == 40 && sizeof(Nv4Fp8Args) == 200, "launches/nvfp4_fp8.zig mirrors this ABI");

typedef float nv4f_f32x8 __attribute__((ext_vector_type(8)));
typedef float nv4f_f32x2 __attribute__((ext_vector_type(2)));
typedef unsigned nv4f_u32x4 __attribute__((ext_vector_type(4)));
typedef unsigned nv4f_u32x2 __attribute__((ext_vector_type(2)));
typedef int nv4f_i32x2 __attribute__((ext_vector_type(2)));

template <class F>
__device__ __forceinline__ auto nv4f_pick(const Nv4Fp8Args& a, int i, F f) {
    return i == 0 ? f(a.mem[0]) : i == 1 ? f(a.mem[1]) : i == 2 ? f(a.mem[2]) : f(a.mem[3]);
}

__device__ __forceinline__ uint16_t nv4f_bf16_bits(float f) {
    const unsigned u = __float_as_uint(f);
    return f != f ? 0x7fc0 : static_cast<uint16_t>((u + ((u >> 16) & 1u) + 0x7fffu) >> 16);
}

__device__ __forceinline__ float nv4f_bf2f(uint16_t h) {
    return __uint_as_float(static_cast<uint32_t>(h) << 16);
}

#if TF_DEVICE_WMMA_GFX12
__device__ __forceinline__ float nv4f_e4m3f(uint32_t b) {
    return __builtin_amdgcn_cvt_f32_fp8(static_cast<int>(b), 0);
}

// 8 e2m1 codes of one word times s, rounded to 8 e4m3 bytes (2 u32 words) in K order.
__device__ __forceinline__ nv4f_u32x2 nv4f_dq8_fp8(unsigned v, float s) {
    constexpr unsigned L0 = 0x3C383000u, L1 = 0x4C484440u;  // e2m1 magnitudes 0..7 as e4m3 bytes
    const unsigned eb = __builtin_amdgcn_perm(L1, L0, v & 0x07070707u) | ((v << 4) & 0x80808080u);
    const unsigned ob = __builtin_amdgcn_perm(L1, L0, (v >> 4) & 0x07070707u) | (v & 0x80808080u);
    const nv4f_f32x2 e0 = __builtin_amdgcn_cvt_pk_f32_fp8(eb, false);
    const nv4f_f32x2 e1 = __builtin_amdgcn_cvt_pk_f32_fp8(eb, true);
    const nv4f_f32x2 o0 = __builtin_amdgcn_cvt_pk_f32_fp8(ob, false);
    const nv4f_f32x2 o1 = __builtin_amdgcn_cvt_pk_f32_fp8(ob, true);
    unsigned lo = __builtin_amdgcn_cvt_pk_fp8_f32(e0[0] * s, o0[0] * s, 0, false);
    lo = __builtin_amdgcn_cvt_pk_fp8_f32(e0[1] * s, o0[1] * s, lo, true);
    unsigned hi = __builtin_amdgcn_cvt_pk_fp8_f32(e1[0] * s, o1[0] * s, 0, false);
    hi = __builtin_amdgcn_cvt_pk_fp8_f32(e1[1] * s, o1[1] * s, hi, true);
    return nv4f_u32x2{lo, hi};
}

__device__ __forceinline__ void nv4f_lds_sync() {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}

struct Nv4Fp8Tile {
    const uint8_t* rec;
    const float* cfold;
    void* out;
    float global;
    int col;
    int ldo;
};

__device__ __forceinline__ Nv4Fp8Tile nv4f_tile(const Nv4Fp8Args& a, int t) {
    int mi = 0;
#pragma unroll
    for (int i = 0; i < kNv4Fp8Members - 1; ++i) {
        mi += (i + 1 < a.members && t >= nv4f_pick(a, i, [](const Nv4Fp8Member& m) { return m.tiles; })) ? 1 : 0;
    }
    const int first = mi == 0 ? 0 : nv4f_pick(a, mi - 1, [](const Nv4Fp8Member& m) { return m.tiles; });
    const int col = (t - first) * 16;
    const long long tile_bytes = static_cast<long long>(a.k / kNv4Fp8Block) * kNv4Fp8Record;
    Nv4Fp8Tile r;
    r.rec = nv4f_pick(a, mi, [](const Nv4Fp8Member& m) { return m.pack; }) + static_cast<long long>(col / 16) * tile_bytes;
    r.cfold = nv4f_pick(a, mi, [](const Nv4Fp8Member& m) { return m.cfold; }) + col;
    r.out = nv4f_pick(a, mi, [](const Nv4Fp8Member& m) { return m.out; });
    r.global = nv4f_pick(a, mi, [](const Nv4Fp8Member& m) { return m.global; });
    r.col = col;
    r.ldo = nv4f_pick(a, mi, [](const Nv4Fp8Member& m) { return m.ldo; });
    return r;
}

// Load-time per-column power-of-two fold from packed 2304-byte records so 6 * max_s / cfold <= 448.
__device__ __forceinline__ void nv4_col_fold(const uint8_t* pack, int n, int k, float* c_out) {
    const int col = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (col >= n) return;
    const int t = col >> 4;
    const int c = col & 15;
    const int blocks = k / kNv4Fp8Block;
    float mx = 0.0f;
    for (int b = 0; b < blocks; ++b) {
        const uint8_t* sc = pack + (static_cast<long long>(t) * blocks + b) * kNv4Fp8Record + 2048;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const uint32_t* sw = reinterpret_cast<const uint32_t*>(sc + h * 128 + c * 8);
#pragma unroll
            for (int w = 0; w < 2; ++w) {
                const uint32_t word = sw[w];
                mx = fmaxf(mx, fmaxf(nv4f_e4m3f(word & 0xffu), nv4f_e4m3f((word >> 8) & 0xffu)));
                mx = fmaxf(mx, fmaxf(nv4f_e4m3f((word >> 16) & 0xffu), nv4f_e4m3f(word >> 24)));
            }
        }
    }
    const float need = (6.0f * mx) / 448.0f;
    float fold = 1.0f;
    if (need > 0.0f) {
        int exp = 0;
        const float mant = frexpf(need, &exp);
        int p = (mant == 0.5f) ? (exp - 1) : exp;
        if (p < -12) p = -12;
        fold = ldexpf(1.0f, p);
    }
    c_out[col] = fold;
}

// Per-row BF16 -> E4M3 quantization: one 256-thread block per row, k even; sc[r] = amax / 448 (1 for zero row).
__device__ __forceinline__ void nv4_quant_x(const uint16_t* x, int ldx, int k, uint8_t* q, float* sc) {
    const int r = static_cast<int>(blockIdx.x);
    const uint16_t* xr = x + static_cast<long long>(r) * ldx;
    float m = 0.f;
    for (int i = 2 * static_cast<int>(threadIdx.x); i < k; i += 2 * static_cast<int>(blockDim.x)) {
        const uint32_t pair = *reinterpret_cast<const uint32_t*>(xr + i);
        m = fmaxf(m, fabsf(nv4f_bf2f(static_cast<uint16_t>(pair & 0xffffu))));
        m = fmaxf(m, fabsf(nv4f_bf2f(static_cast<uint16_t>(pair >> 16))));
    }
    __shared__ float red[8];
    for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor(m, o));
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = m;
    __syncthreads();
    m = 0.f;
    for (int i = 0; i < static_cast<int>(blockDim.x >> 5); ++i) m = fmaxf(m, red[i]);
    const float s = m > 0.f ? m / 448.f : 1.f;
    const float inv = 1.f / s;
    if (threadIdx.x == 0) sc[r] = s;
    for (int i = 2 * static_cast<int>(threadIdx.x); i < k; i += 2 * static_cast<int>(blockDim.x)) {
        const uint32_t pair = *reinterpret_cast<const uint32_t*>(xr + i);
        const float v0 = nv4f_bf2f(static_cast<uint16_t>(pair & 0xffffu)) * inv;
        const float v1 = nv4f_bf2f(static_cast<uint16_t>(pair >> 16)) * inv;
        const unsigned p = __builtin_amdgcn_cvt_pk_fp8_f32(v0, v1, 0, false);
        *reinterpret_cast<uint16_t*>(q + static_cast<long long>(r) * k + i) = static_cast<uint16_t>(p);
    }
}

// 128-K double-buffered coalesced A-in-LDS + nontemporal B-in-reg FP8 WMMA for M <= 128.
// MT = 4 (M <= 64, 16 KiB LDS), MT = 6 (M <= 96, 24 KiB LDS), MT = 8 (M <= 128, 32 KiB LDS); 8 waves/WG.
template <int MT, bool PAIR>
__device__ __forceinline__ void nv4_fp8_lds128(const Nv4Fp8Args& a) {
    constexpr int W = 8;
    constexpr int BM = MT * 16;
    constexpr int ROWS_STEP = (W * 32) / 8;  // 32 rows per step
    static_assert(BM % ROWS_STEP == 0);
    constexpr int KPER = BM / ROWS_STEP;     // MT=4 -> 2, MT=6 -> 3, MT=8 -> 4
    constexpr int GROUPS = PAIR ? (W / 2) : W;

    __shared__ __attribute__((aligned(16))) nv4f_u32x2 xs[2][MT * 256];

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int c16 = lane & 15, h = lane >> 4;
    const int g = PAIR ? (wave >> 1) : wave;
    const int part = PAIR ? (wave & 1) : 0;

    const int m_slices = (a.m + BM - 1) / BM;
    const int by = static_cast<int>(blockIdx.x) % m_slices;
    const int bx = static_cast<int>(blockIdx.x) / m_slices;
    const int row0 = by * BM;

    const int blocks = a.k / kNv4Fp8Block;
    const int t = bx * GROUPS + g;
    const bool active = t < a.tiles;

    Nv4Fp8Tile tile{};
    const uint8_t* rec = nullptr;
    float inv_cfold = 0.0f;
    if constexpr (PAIR) {
        const long long tile_bytes = static_cast<long long>(blocks) * kNv4Fp8Record;
        const int col = (active ? t : 0) * 16 + c16;
        rec = (part == 1 ? a.mem[1].pack : a.mem[0].pack) + static_cast<long long>(active ? t : 0) * tile_bytes;
        inv_cfold = active ? (1.0f / (part == 1 ? a.mem[1].cfold : a.mem[0].cfold)[col]) : 0.0f;
    } else {
        tile = nv4f_tile(a, active ? t : 0);
        rec = tile.rec;
        inv_cfold = active ? (1.0f / tile.cfold[c16]) : 0.0f;
    }

    // Coalesced X loading: 8 threads/row read 128 bytes/row (half of one 256-K block).
    const int lrow0 = tid >> 3;
    const int c8 = tid & 7;
    const int hh = c8 >> 2;
    const int ql = (c8 >> 1) & 1;
    const int gg = c8 & 1;
    const int j0 = gg * 2, j1 = gg * 2 + 1;
    const int r16_0 = lrow0 & 15;
    const int mt0 = lrow0 >> 4;
    const int dst0_base = ((mt0 * 2 + ql) * 4 + j0) * 32 + hh * 16 + (r16_0 ^ (ql * 4 + j0));
    const int dst1_base = ((mt0 * 2 + ql) * 4 + j1) * 32 + hh * 16 + (r16_0 ^ (ql * 4 + j1));
    const int dst_step = (ROWS_STEP >> 4) * 256;
    const int x_col_byte0 = hh * 128 + (c8 & 3) * 16;

    auto load_store_x = [&](int b, int hq, int buf) {
        const long long kb = static_cast<long long>(b) * 256 + hq * 64 + x_col_byte0;
#pragma unroll
        for (int i = 0; i < KPER; ++i) {
            const int grow = row0 + lrow0 + i * ROWS_STEP;
            const nv4f_u32x4 v = (grow < a.m)
                ? *reinterpret_cast<const nv4f_u32x4*>(a.x + static_cast<long long>(grow) * a.k + kb)
                : nv4f_u32x4{0, 0, 0, 0};
            xs[buf][dst0_base + i * dst_step] = nv4f_u32x2{v[0], v[1]};
            xs[buf][dst1_base + i * dst_step] = nv4f_u32x2{v[2], v[3]};
        }
    };

    const nv4f_u32x4* wp = reinterpret_cast<const nv4f_u32x4*>(rec) + lane;
    const nv4f_u32x2* sp = reinterpret_cast<const nv4f_u32x2*>(rec + 2048) + lane;

    nv4f_f32x8 acc[MT];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) acc[mt] = nv4f_f32x8{0, 0, 0, 0, 0, 0, 0, 0};

    load_store_x(0, 0, 0);
    nv4f_u32x4 w_cur[2], w_nxt[2];
    nv4f_u32x2 sc_cur, sc_nxt;
    if (active) {
        sc_cur = __builtin_nontemporal_load(sp);
        w_cur[0] = __builtin_nontemporal_load(wp + 0 * 32);
        w_cur[1] = __builtin_nontemporal_load(wp + 1 * 32);
    }
    nv4f_lds_sync();

    for (int b = 0; b < blocks; ++b) {
        if (active) {
            w_nxt[0] = __builtin_nontemporal_load(wp + b * (kNv4Fp8Record / 16) + 2 * 32);
            w_nxt[1] = __builtin_nontemporal_load(wp + b * (kNv4Fp8Record / 16) + 3 * 32);
        }
        load_store_x(b, 1, 1);
        if (active) {
            const uint32_t sw = sc_cur[0];
#pragma unroll
            for (int ql_i = 0; ql_i < 2; ++ql_i) {
                const int sh0 = ql_i * 16;
                const float s0 = nv4f_e4m3f((sw >> sh0) & 0xffu) * inv_cfold;
                const float s1 = nv4f_e4m3f((sw >> (sh0 + 8)) & 0xffu) * inv_cfold;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float sc_j = (j < 2) ? s0 : s1;
                    const nv4f_i32x2 bf = __builtin_bit_cast(nv4f_i32x2, nv4f_dq8_fp8(w_cur[ql_i][j], sc_j));
                    const int slot = h * 16 + (c16 ^ (ql_i * 4 + j));
#pragma unroll
                    for (int mt = 0; mt < MT; ++mt) {
                        const nv4f_i32x2 xa = __builtin_bit_cast(nv4f_i32x2, xs[0][((mt * 2 + ql_i) * 4 + j) * 32 + slot]);
                        acc[mt] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(xa, bf, acc[mt]);
                    }
                }
            }
        }
        nv4f_lds_sync();

        const bool has_next = (b + 1 < blocks);
        if (has_next) {
            if (active) {
                sc_nxt = __builtin_nontemporal_load(sp + (b + 1) * (kNv4Fp8Record / 8));
                w_cur[0] = __builtin_nontemporal_load(wp + (b + 1) * (kNv4Fp8Record / 16) + 0 * 32);
                w_cur[1] = __builtin_nontemporal_load(wp + (b + 1) * (kNv4Fp8Record / 16) + 1 * 32);
            }
            load_store_x(b + 1, 0, 0);
        }
        if (active) {
            const uint32_t sw = sc_cur[1];
#pragma unroll
            for (int ql_i = 0; ql_i < 2; ++ql_i) {
                const int sh0 = ql_i * 16;
                const float s0 = nv4f_e4m3f((sw >> sh0) & 0xffu) * inv_cfold;
                const float s1 = nv4f_e4m3f((sw >> (sh0 + 8)) & 0xffu) * inv_cfold;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float sc_j = (j < 2) ? s0 : s1;
                    const nv4f_i32x2 bf = __builtin_bit_cast(nv4f_i32x2, nv4f_dq8_fp8(w_nxt[ql_i][j], sc_j));
                    const int slot = h * 16 + (c16 ^ (ql_i * 4 + j));
#pragma unroll
                    for (int mt = 0; mt < MT; ++mt) {
                        const nv4f_i32x2 xa = __builtin_bit_cast(nv4f_i32x2, xs[1][((mt * 2 + ql_i) * 4 + j) * 32 + slot]);
                        acc[mt] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(xa, bf, acc[mt]);
                    }
                }
            }
            if (has_next) sc_cur = sc_nxt;
        }
        if (has_next) nv4f_lds_sync();
    }

    if constexpr (PAIR) {
        nv4f_lds_sync();
        nv4f_f32x8* ups = reinterpret_cast<nv4f_f32x8*>(&xs[0][0]);
        if (part == 1) {
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) ups[(g * MT + mt) * 32 + lane] = acc[mt];
        }
        nv4f_lds_sync();
        if (part == 1 || !active) return;
        const int col = t * 16 + c16;
        const float cf0 = a.mem[0].cfold[col] * a.mem[0].global;
        const float cf1 = a.mem[1].cfold[col] * a.mem[1].global;
        uint16_t* out = static_cast<uint16_t*>(a.mem[0].out);
        const int ldo = a.mem[0].ldo;
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            const nv4f_f32x8 u = ups[(g * MT + mt) * 32 + lane];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int r = row0 + mt * 16 + h * 8 + i;
                if (r >= a.m) continue;
                const float xsc = a.xsc[r];
                const float gt = acc[mt][i] * xsc * cf0;
                const float up = u[i] * xsc * cf1;
                out[static_cast<long long>(r) * ldo + col] = nv4f_bf16_bits(gt / (1.0f + __expf(-gt)) * up);
            }
        }
    } else {
        if (!active) return;
        const float fc = tile.cfold[c16] * tile.global;
        const int col = tile.col + c16;
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int r = row0 + mt * 16 + h * 8 + i;
                if (r >= a.m) continue;
                const float v = acc[mt][i] * a.xsc[r] * fc;
                const long long at = static_cast<long long>(r) * tile.ldo + col;
                if (a.epi == 0) static_cast<float*>(tile.out)[at] = v;
                else static_cast<uint16_t*>(tile.out)[at] = nv4f_bf16_bits(v);
            }
        }
    }
}

#endif

}  // namespace rocm
}  // namespace tf

#include "quant/nvfp4_fp8_dtvb.hpp"
