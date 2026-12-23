#pragma once

// ModelOpt NVFP4 W4A8 FP8 WMMA on gfx12 over the same load-time 2304-byte records as quant/nvfp4_wmma.hpp.
// Each column's E4M3 group scales are folded once at load time by a power-of-two cfold[col] so 6 * max_s / cfold <= 448;
// activations are quantized per row to E4M3 (sc[r] = amax / 448); outputs multiply back xsc[r] * cfold[col] * global.
//
// Two families cover all row counts with bit-for-bit identical K-accumulation order (100% batch-invariant M = 1..256+):
//   - nv4_fp8_lds128<MT, PAIR, W> (MT=1,2,6, W=8 for M<=16,32,96):
//     128-K double-buffered coalesced A-in-LDS (split load/store to overlap X loads with WMMA) + nontemporal B-in-reg.
//   - nv4_fp8_dtvb<4, WM, WN, TM, TN, PAIR> (M=33..64, 97..128, 129..192, >192):
//     128-K-per-sync BN=64 B-in-LDS DTVB using the exact same K-order and epilogue order, 16 KiB LDS, 0 spills.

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
    float softcap;         // >0: bf16 softcap * tanh(bf16(v) / softcap) in epilogue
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

__device__ __forceinline__ uint32_t nv4f_swap16(uint32_t x) {
    return static_cast<uint32_t>(
        __builtin_amdgcn_permlanex16(static_cast<int>(x), static_cast<int>(x), 0x76543210, 0xfedcba98, false, false));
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
// Vectorized uint4 loads (8 BF16/step) + uint2 stores for k % 8 == 0, 0 spills.
__device__ __forceinline__ void nv4_quant_x(const uint16_t* x, int ldx, int k, uint8_t* q, float* sc) {
    const int r = static_cast<int>(blockIdx.x);
    const uint16_t* xr = x + static_cast<long long>(r) * ldx;
    uint8_t* qr = q + static_cast<long long>(r) * k;
    __shared__ float red[8];
    const int tid = static_cast<int>(threadIdx.x);
    float m = 0.f;
    if ((k & 7) == 0) {
        for (int i = tid * 8; i < k; i += 256 * 8) {
            const nv4f_u32x4 v = *reinterpret_cast<const nv4f_u32x4*>(xr + i);
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                m = fmaxf(m, fabsf(nv4f_bf2f(static_cast<uint16_t>(v[w] & 0xffffu))));
                m = fmaxf(m, fabsf(nv4f_bf2f(static_cast<uint16_t>(v[w] >> 16))));
            }
        }
    } else {
        for (int i = 2 * tid; i < k; i += 2 * static_cast<int>(blockDim.x)) {
            const uint32_t pair = *reinterpret_cast<const uint32_t*>(xr + i);
            m = fmaxf(m, fabsf(nv4f_bf2f(static_cast<uint16_t>(pair & 0xffffu))));
            m = fmaxf(m, fabsf(nv4f_bf2f(static_cast<uint16_t>(pair >> 16))));
        }
    }
    for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor(m, o));
    if ((tid & 31) == 0) red[tid >> 5] = m;
    __syncthreads();
    m = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) m = fmaxf(m, red[i]);
    const float s = m > 0.f ? m / 448.f : 1.f;
    const float inv = 1.f / s;
    if (tid == 0) sc[r] = s;
    if ((k & 7) == 0) {
        for (int i = tid * 8; i < k; i += 256 * 8) {
            const nv4f_u32x4 v = *reinterpret_cast<const nv4f_u32x4*>(xr + i);
            unsigned p0 = __builtin_amdgcn_cvt_pk_fp8_f32(
                nv4f_bf2f(static_cast<uint16_t>(v[0] & 0xffffu)) * inv,
                nv4f_bf2f(static_cast<uint16_t>(v[0] >> 16)) * inv, 0, false);
            p0 = __builtin_amdgcn_cvt_pk_fp8_f32(
                nv4f_bf2f(static_cast<uint16_t>(v[1] & 0xffffu)) * inv,
                nv4f_bf2f(static_cast<uint16_t>(v[1] >> 16)) * inv, p0, true);
            unsigned p1 = __builtin_amdgcn_cvt_pk_fp8_f32(
                nv4f_bf2f(static_cast<uint16_t>(v[2] & 0xffffu)) * inv,
                nv4f_bf2f(static_cast<uint16_t>(v[2] >> 16)) * inv, 0, false);
            p1 = __builtin_amdgcn_cvt_pk_fp8_f32(
                nv4f_bf2f(static_cast<uint16_t>(v[3] & 0xffffu)) * inv,
                nv4f_bf2f(static_cast<uint16_t>(v[3] >> 16)) * inv, p1, true);
            *reinterpret_cast<nv4f_u32x2*>(qr + i) = nv4f_u32x2{p0, p1};
        }
        return;
    }
    for (int i = 2 * tid; i < k; i += 2 * static_cast<int>(blockDim.x)) {
        const uint32_t pair = *reinterpret_cast<const uint32_t*>(xr + i);
        const unsigned p = __builtin_amdgcn_cvt_pk_fp8_f32(
            nv4f_bf2f(static_cast<uint16_t>(pair & 0xffffu)) * inv,
            nv4f_bf2f(static_cast<uint16_t>(pair >> 16)) * inv, 0, false);
        *reinterpret_cast<uint16_t*>(qr + i) = static_cast<uint16_t>(p);
    }
}

// 4-step 16-K WMMA on one 64-K record piece q: (0..15, 16..31, 128..143, 144..159), matching nv4_fp8_dtvb256.
template <int MT, int QSTRIDE>
__device__ __forceinline__ void nv4f_step_q(const nv4f_u32x4& w, float s0, float s1, int h, int c16, int q_idx,
                                            const nv4f_u32x2* xs_buf, nv4f_f32x8 (&acc)[MT]) {
    const float s0o = __uint_as_float(nv4f_swap16(__float_as_uint(s0)));
    const float s1o = __uint_as_float(nv4f_swap16(__float_as_uint(s1)));
    const unsigned sw0 = nv4f_swap16(w[0]);
    const unsigned sw1 = nv4f_swap16(w[1]);
    const unsigned sw2 = nv4f_swap16(w[2]);
    const unsigned sw3 = nv4f_swap16(w[3]);
    const unsigned ws[4] = {
        h ? sw1 : w[0],
        h ? sw3 : w[2],
        h ? w[1] : sw0,
        h ? w[3] : sw2,
    };
    const float ss[4] = {h ? s0o : s0, h ? s1o : s1, h ? s0 : s0o, h ? s1 : s1o};
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
        const nv4f_i32x2 bf = __builtin_bit_cast(nv4f_i32x2, nv4f_dq8_fp8(ws[kk], ss[kk]));
        const int slot = h * 16 + (c16 ^ (q_idx * 4 + kk));
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            const nv4f_i32x2 xa = __builtin_bit_cast(nv4f_i32x2, xs_buf[((mt * QSTRIDE + q_idx) * 4 + kk) * 32 + slot]);
            acc[mt] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(xa, bf, acc[mt]);
        }
    }
}

template <int MT, bool PAIR>
__device__ __forceinline__ void nv4f_epilogue(const Nv4Fp8Args& a, const Nv4Fp8Tile& tile, nv4f_u32x2* xs_base,
                                              const nv4f_f32x8 (&acc)[MT], int row0, int t, int g, int part, int lane,
                                              int c16, int h, bool active) {
    if constexpr (PAIR) {
        nv4f_lds_sync();
        nv4f_f32x8* ups = reinterpret_cast<nv4f_f32x8*>(xs_base);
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
                if (a.epi == 0) {
                    static_cast<float*>(tile.out)[at] = v;
                } else {
                    uint16_t b = nv4f_bf16_bits(v);
                    if (a.softcap > 0.0f) b = nv4f_bf16_bits(a.softcap * tanhf(nv4f_bf2f(b) / a.softcap));
                    static_cast<uint16_t*>(tile.out)[at] = b;
                }
            }
        }
    }
}

// 128-K double-buffered coalesced A-in-LDS (split load/store to overlap X global loads with WMMA) + nontemporal B.
// (MT=1,2,6, W=8): M<=16 (4 KiB LDS), M<=32 (8 KiB LDS), M<=96 (24 KiB LDS).
template <int MT, bool PAIR, int W = 8>
__device__ __forceinline__ void nv4_fp8_lds128(const Nv4Fp8Args& a) {
    constexpr int BM = MT * 16;
    constexpr int ROWS_STEP = (W * 32) / 8;  // W=8 -> 32 rows/step
    static_assert(BM % ROWS_STEP == 0 || ROWS_STEP % BM == 0);
    constexpr int KPER = (BM >= ROWS_STEP) ? (BM / ROWS_STEP) : 1;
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
    const int kk_x = hh * 2 + (c8 & 1);
    const int r16_0 = lrow0 & 15;
    const int mt0 = lrow0 >> 4;
    const int dst0_base = ((mt0 * 2 + ql) * 4 + kk_x) * 32 + (r16_0 ^ (ql * 4 + kk_x));
    const int dst1_base = dst0_base + 16;
    const int dst_step = (ROWS_STEP >> 4) * 256;
    const int x_col_byte0 = hh * 128 + (c8 & 3) * 16;

    const uint8_t* xsrc[KPER];
    bool xlive[KPER];
#pragma unroll
    for (int i = 0; i < KPER; ++i) {
        const int lr = lrow0 + i * ROWS_STEP;
        const int grow = row0 + lr;
        xlive[i] = (lr < BM) && (grow < a.m);
        xsrc[i] = a.x + static_cast<long long>(xlive[i] ? grow : 0) * a.k + x_col_byte0;
    }

    nv4f_u32x4 xstage[KPER];
    auto load_x = [&](int b, int hq) {
        const long long kb = static_cast<long long>(b) * 256 + hq * 64;
#pragma unroll
        for (int i = 0; i < KPER; ++i) {
            xstage[i] = xlive[i]
                ? *reinterpret_cast<const nv4f_u32x4*>(xsrc[i] + kb)
                : nv4f_u32x4{0, 0, 0, 0};
        }
    };
    auto store_x = [&](int buf) {
#pragma unroll
        for (int i = 0; i < KPER; ++i) {
            if (lrow0 + i * ROWS_STEP < BM) {
                xs[buf][dst0_base + i * dst_step] = nv4f_u32x2{xstage[i][0], xstage[i][1]};
                xs[buf][dst1_base + i * dst_step] = nv4f_u32x2{xstage[i][2], xstage[i][3]};
            }
        }
    };

    const nv4f_u32x4* wp = reinterpret_cast<const nv4f_u32x4*>(rec) + lane;
    const nv4f_u32x2* sp = reinterpret_cast<const nv4f_u32x2*>(rec + 2048) + lane;

    nv4f_f32x8 acc[MT];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) acc[mt] = nv4f_f32x8{0, 0, 0, 0, 0, 0, 0, 0};

    load_x(0, 0);
    store_x(0);
    nv4f_u32x4 w_cur[2], w_nxt[2];
    nv4f_u32x2 sc_cur, sc_nxt;
    if (active) {
        sc_cur = __builtin_nontemporal_load(sp);
        w_cur[0] = __builtin_nontemporal_load(wp + 0 * 32);
        w_cur[1] = __builtin_nontemporal_load(wp + 1 * 32);
    }
    nv4f_lds_sync();

    for (int b = 0; b < blocks; ++b) {
        load_x(b, 1);
        if (active) {
            w_nxt[0] = __builtin_nontemporal_load(wp + static_cast<long long>(b) * (kNv4Fp8Record / 16) + 2 * 32);
            w_nxt[1] = __builtin_nontemporal_load(wp + static_cast<long long>(b) * (kNv4Fp8Record / 16) + 3 * 32);
            const uint32_t sw = sc_cur[0];
#pragma unroll
            for (int ql_i = 0; ql_i < 2; ++ql_i) {
                const int sh0 = ql_i * 16;
                const float s0 = nv4f_e4m3f((sw >> sh0) & 0xffu) * inv_cfold;
                const float s1 = nv4f_e4m3f((sw >> (sh0 + 8)) & 0xffu) * inv_cfold;
                nv4f_step_q<MT, 2>(w_cur[ql_i], s0, s1, h, c16, ql_i, xs[0], acc);
            }
        }
        store_x(1);
        nv4f_lds_sync();

        const bool has_next = (b + 1 < blocks);
        if (has_next) load_x(b + 1, 0);
        if (active) {
            if (has_next) {
                sc_nxt = __builtin_nontemporal_load(sp + static_cast<long long>(b + 1) * (kNv4Fp8Record / 8));
                w_cur[0] = __builtin_nontemporal_load(wp + static_cast<long long>(b + 1) * (kNv4Fp8Record / 16) + 0 * 32);
                w_cur[1] = __builtin_nontemporal_load(wp + static_cast<long long>(b + 1) * (kNv4Fp8Record / 16) + 1 * 32);
            }
            const uint32_t sw = sc_cur[1];
#pragma unroll
            for (int ql_i = 0; ql_i < 2; ++ql_i) {
                const int sh0 = ql_i * 16;
                const float s0 = nv4f_e4m3f((sw >> sh0) & 0xffu) * inv_cfold;
                const float s1 = nv4f_e4m3f((sw >> (sh0 + 8)) & 0xffu) * inv_cfold;
                nv4f_step_q<MT, 2>(w_nxt[ql_i], s0, s1, h, c16, ql_i, xs[1], acc);
            }
            if (has_next) sc_cur = sc_nxt;
        }
        if (has_next) {
            store_x(0);
            nv4f_lds_sync();
        }
    }
    nv4f_epilogue<MT, PAIR>(a, tile, &xs[0][0], acc, row0, t, g, part, lane, c16, h, active);
}

#endif

}  // namespace rocm
}  // namespace tf

#include "quant/nvfp4_fp8_dtvb.hpp"
