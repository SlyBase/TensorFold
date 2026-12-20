// Muse Glimmer attention on gfx12: 32 query heads over 2 KV heads (GQA-16), head dim 128, BF16 KV in 64-key pages.
// S^T = K Q^T with a row's 16 heads as the WMMA columns, so P^T stays in registers as the B operand of O^T = V^T P^T.
// K pages are [64 keys][128 d] and V pages d-major [128 d][64 keys], so every fragment is one 16-byte read.
// Prefill: a block's 8 waves are 8 rows of one KV head over LDS-staged tiles. Decode and verify split each row at
// fixed chunks of absolute positions and merge them in order, so a row's bits never depend on the rows beside it.
// The _fp8 entries read an e4m3 cache (same page geometry, one byte an element) with a per-key scale for K and V.
#pragma once

#include <hip/hip_runtime.h>
#include <stdint.h>

#include "common/arch.hpp"

namespace mg_attn {

constexpr int kD = 128, kG = 16, kPage = 64, kHeads = 32;
typedef __bf16 bf16x8 __attribute__((ext_vector_type(8)));
typedef float f32x8 __attribute__((ext_vector_type(8)));
typedef unsigned u32x4 __attribute__((ext_vector_type(4)));

// The served arithmetic; the contract's controls each break one piece.
struct Exact {
    static constexpr bool keep_masked_v = false;  // a masked key's V reaches the product (0 x NaN leaks)
    static constexpr bool drop_last_tile = false;  // a row skips its last visible tile
    static constexpr bool merge_drop_last = false; // the merge skips a row's last chunk
    static constexpr bool kv_plain_v = false;      // kv_write stores V key-major
};

struct PrefillArgs {
    const __bf16* q;  // [rows][q_ld], head h at h * 128
    const __bf16* kpool;
    const __bf16* vpool;
    const float* kscale;  // FP8 caches only; null for BF16
    const float* vscale;
    const unsigned* table;  // the sequence's pages, one a 64 positions
    const __bf16* gate;     // optional [rows][g_ld]: out = attention * sigmoid(gate)
    __bf16* out;            // [rows][o_ld]
    int q_ld, g_ld, o_ld;
    int wrap;  // ring: position p's page is table[(p / 64) % wrap]; 0: table[p / 64]
    unsigned count;  // pages a KV head in the pool
    int rows, p0, window;  // rows at positions p0 .. p0 + rows - 1; window 0 (full) or keys > pos - window
    float scale_log2;      // softmax scale * log2(e)
    int pad;
};

struct RowMeta {
    int pos;
    int seq;
};

struct DecodeArgs {
    const __bf16* q;  // [rows][q_ld]
    const __bf16* kpool;
    const __bf16* vpool;
    const float* kscale;
    const float* vscale;
    const unsigned* tables;  // [seqs][table_ld]
    const RowMeta* meta;     // [rows]
    const int2* groups;      // verify: (first row, rows) of consecutive rows of one sequence, at most 16
    float* part_o;           // [rows][32][max_chunks][128]
    float* part_ml;          // [rows][32][max_chunks][2]
    int q_ld, table_ld, wrap;
    unsigned count;
    int window, max_chunks;
    float scale_log2;
    int pad;
};

struct MergeArgs {
    const float* part_o;
    const float* part_ml;
    const RowMeta* meta;
    const __bf16* gate;  // optional [rows][g_ld]
    __bf16* out;         // [rows][o_ld]
    int g_ld, o_ld, window, max_chunks;
};

struct KvWriteArgs {
    const __bf16* k;  // [rows][ld], KV head h at h * 128
    const __bf16* v;
    const RowMeta* meta;
    const unsigned* tables;
    __bf16* kpool;
    __bf16* vpool;
    float* kscale;
    float* vscale;
    int ld, table_ld, wrap;
    unsigned count;
    int rows, pad;
};

constexpr int kPrefillWaves = 8;  // rows a prefill block
constexpr int kVerifyWaves = 16;  // rows a verify group at most

// A row's split: chunks of chunk_keys keys at absolute positions (1024 on full layers from 64K, else 256).
constexpr int kLongPos = 65536;
__host__ __device__ __forceinline__ int chunk_keys(int pos, int window) { return window == 0 && pos >= kLongPos ? 1024 : 256; }
// Keys a verify block covers: a whole number of chunks.
__host__ __device__ __forceinline__ int super_keys(int window) { return window == 0 ? 1024 : 256; }
__host__ __device__ __forceinline__ int row_lo(int pos, int window) {
    return window > 0 && pos - window + 1 > 0 ? pos - window + 1 : 0;
}
__host__ __device__ __forceinline__ int row_chunks(int pos, int window) {
    const int c = chunk_keys(pos, window);
    return pos / c - row_lo(pos, window) / c + 1;
}

#if TF_DEVICE_WMMA_GFX12

__device__ __forceinline__ f32x8 mma(bf16x8 a, bf16x8 b, f32x8 c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, c);
}

// lane l's x from lane l ^ 16
__device__ __forceinline__ float swap16(float x) {
    return __int_as_float(__builtin_amdgcn_permlanex16(__float_as_int(x), __float_as_int(x), 0x76543210, 0xfedcba98, false, false));
}

// two finite non-negative floats as a bf16 pair (a low), each to nearest with ties away from zero
__device__ __forceinline__ unsigned pack2(float a, float b) {
    return __builtin_amdgcn_perm(__float_as_uint(b) + 0x8000u, __float_as_uint(a) + 0x8000u, 0x07060302u);
}

__device__ __forceinline__ bf16x8 pack8(const f32x8& p) {
    u32x4 w;
    w.x = pack2(p[0], p[1]);
    w.y = pack2(p[2], p[3]);
    w.z = pack2(p[4], p[5]);
    w.w = pack2(p[6], p[7]);
    return __builtin_bit_cast(bf16x8, w);
}

__device__ __forceinline__ unsigned page_of(const unsigned* table, int wrap, int p) {
    int t = p >> 6;
    if (wrap > 0) t %= wrap;
    return table[t];
}

__device__ __forceinline__ long long page_base(unsigned pg, unsigned count, int kvh) {
    return (static_cast<long long>(kvh) * count + pg) * (kPage * kD);
}

__device__ __forceinline__ float sigmoid(float x) { return 1.f / (1.f + __expf(-x)); }

// The bf16 lanes of a V^T fragment whose keys k .. k + 7 lie in [lo, P]; the others read 0.
template <class F>
__device__ __forceinline__ bf16x8 keep_keys(bf16x8 f, int k, int lo, int P) {
    if constexpr (F::keep_masked_v) return f;
    u32x4 w = __builtin_bit_cast(u32x4, f);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int a = k + 2 * i;
        w[i] &= (a >= lo && a <= P ? 0xffffu : 0u) | (a + 1 >= lo && a + 1 <= P ? 0xffff0000u : 0u);
    }
    return __builtin_bit_cast(bf16x8, w);
}

// Per-key scales of an FP8 tile (k: scores, v: probabilities) for the lane's keys 16 b + 8 hi .. + 7; BF16 has none.
struct NoScale {
    static constexpr bool on = false;
};

// One 64-key tile at k0 for a wave's 16 heads of one row at position P seeing keys [lo, P]: scores, online softmax,
// P^T V. kf(b, st): K fragment of key block b, dims 16 st; vf(b, j): V^T fragment of dims 16 j, key block b.
// A tile the row sees none of leaves m, l and o unchanged bit for bit.
template <bool PART, class F, class KF, class VF, class SF>
__device__ __forceinline__ void tile_step(const bf16x8 (&qf)[8], f32x8 (&o)[8], float& m, float& l, int k0, int lo, int P,
                                          float sl, KF kf, VF vf, SF sf) {
    const int hi = (threadIdx.x & 31) >> 4;
    f32x8 s[4];
#pragma unroll
    for (int b = 0; b < 4; ++b) s[b] = f32x8{};
#pragma unroll
    for (int st = 0; st < 8; ++st)
#pragma unroll
        for (int b = 0; b < 4; ++b) s[b] = mma(kf(b, st), qf[st], s[b]);
#pragma unroll
    for (int st = 0; st < 8; ++st) {
        __builtin_amdgcn_sched_group_barrier(0x100, 4, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
    }
    if constexpr (SF::on) {
#pragma unroll
        for (int b = 0; b < 4; ++b) s[b] *= sf.k(b);
    }
    if constexpr (PART) {
#pragma unroll
        for (int b = 0; b < 4; ++b)
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int key = k0 + 16 * b + 8 * hi + i;
                if (key < lo || key > P) s[b][i] = -INFINITY;
            }
    }
    float tm = -INFINITY;
#pragma unroll
    for (int b = 0; b < 4; ++b)
#pragma unroll
        for (int i = 0; i < 8; ++i) tm = fmaxf(tm, s[b][i]);
    tm = fmaxf(tm, swap16(tm));
    const float mn = fmaxf(m, tm);
    const float msub = mn == -INFINITY ? 0.f : mn * sl;
    const float alpha = __builtin_amdgcn_exp2f(m * sl - msub);
    float ls = 0.f;
#pragma unroll
    for (int b = 0; b < 4; ++b)
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            s[b][i] = __builtin_amdgcn_exp2f(fmaf(s[b][i], sl, -msub));
            ls += s[b][i];
        }
    l = fmaf(l, alpha, ls);
    m = mn;
    // o * 1 is o bit for bit, so skipping the rescale when no lane's max moved changes nothing
    if (__builtin_amdgcn_ballot_w32(alpha != 1.f)) {
#pragma unroll
        for (int j = 0; j < 8; ++j) o[j] *= alpha;
    }
#pragma unroll
    for (int b = 0; b < 4; ++b) {
        bf16x8 pf;
        if constexpr (SF::on) pf = pack8(s[b] * sf.v(b));
        else pf = pack8(s[b]);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            bf16x8 v = vf(b, j);
            if constexpr (PART) v = keep_keys<F>(v, k0 + 16 * b + 8 * hi, lo, P);
            o[j] = mma(v, pf, o[j]);
        }
    }
    if constexpr (!PART) {
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            __builtin_amdgcn_sched_group_barrier(0x100, 2, 1);
            __builtin_amdgcn_sched_group_barrier(0x008, 2, 1);
        }
    }
}

template <class F, class KF, class VF, class SF = NoScale>
__device__ __forceinline__ void tile(const bf16x8 (&qf)[8], f32x8 (&o)[8], float& m, float& l, int k0, int lo, int P, float sl,
                                     KF kf, VF vf, SF sf = {}) {
    if (k0 >= lo && k0 + 63 <= P) tile_step<false, F>(qf, o, m, l, k0, lo, P, sl, kf, vf, sf);
    else tile_step<true, F>(qf, o, m, l, k0, lo, P, sl, kf, vf, sf);
}

// The last tile a row at P reads; Exact reads through P, the drop control stops a tile short.
template <class F>
__device__ __forceinline__ int last_tile(int P) {
    return (P >> 6) - (F::drop_last_tile ? 1 : 0);
}

// 1024 16-byte pieces of a page pair staged by T threads into the swizzled LDS tiles.
template <int T>
struct Stage {
    static constexpr int KC = 1024 / T;
    u32x4 rk[KC], rv[KC];
    __device__ __forceinline__ void fetch(const __bf16* kpool, const __bf16* vpool, long long base) {
        const u32x4* kp = reinterpret_cast<const u32x4*>(kpool + base);
        const u32x4* vp = reinterpret_cast<const u32x4*>(vpool + base);
#pragma unroll
        for (int i = 0; i < KC; ++i) rk[i] = kp[threadIdx.x + i * T], rv[i] = vp[threadIdx.x + i * T];
    }
    __device__ __forceinline__ void stash(u32x4* sK, u32x4* sV) const {
#pragma unroll
        for (int i = 0; i < KC; ++i) {
            const int e = threadIdx.x + i * T;
            const int key = e >> 4, ck = e & 15;
            sK[key * 16 + (ck ^ (key & 15))] = rk[i];
            const int dr = e >> 3, cv = e & 7;
            sV[dr * 8 + (cv ^ ((dr >> 1) & 7))] = rv[i];
        }
    }
};

// Eight e4m3 bytes as bf16, exactly (3 mantissa bits fit in 7).
template <bool HI>
__device__ __forceinline__ unsigned fp8_pair(unsigned x) {
    const auto f = __builtin_amdgcn_cvt_pk_f32_fp8(static_cast<int>(x), HI);
    return __builtin_amdgcn_perm(__float_as_uint(f[1]), __float_as_uint(f[0]), 0x07060302u);
}
__device__ __forceinline__ u32x4 fp8x8(unsigned x, unsigned y) {
    return u32x4{fp8_pair<false>(x), fp8_pair<true>(x), fp8_pair<false>(y), fp8_pair<true>(y)};
}

// An FP8 page pair (512 16-byte pieces each) and its 128 key scales, staged as the BF16 tiles plus sS[k 64 | v 64].
template <int T>
struct Stage8 {
    static constexpr int KC = 512 / T;
    u32x4 rk[KC], rv[KC], rs;
    __device__ __forceinline__ void fetch(const __bf16* kpool, const __bf16* vpool, const float* ks, const float* vs, long long base) {
        const u32x4* kp = reinterpret_cast<const u32x4*>(reinterpret_cast<const uint8_t*>(kpool) + base);
        const u32x4* vp = reinterpret_cast<const u32x4*>(reinterpret_cast<const uint8_t*>(vpool) + base);
#pragma unroll
        for (int i = 0; i < KC; ++i) rk[i] = kp[threadIdx.x + i * T], rv[i] = vp[threadIdx.x + i * T];
        const int e = threadIdx.x & 31;
        if (threadIdx.x < 32) rs = reinterpret_cast<const u32x4*>((e < 16 ? ks : vs) + base / kD)[e & 15];
    }
    __device__ __forceinline__ void stash(u32x4* sK, u32x4* sV, u32x4* sS) const {
#pragma unroll
        for (int i = 0; i < KC; ++i) {
            const int e = threadIdx.x + i * T;
            const int key = e >> 3, ck = 2 * (e & 7);
            sK[key * 16 + (ck ^ (key & 15))] = fp8x8(rk[i].x, rk[i].y);
            sK[key * 16 + ((ck + 1) ^ (key & 15))] = fp8x8(rk[i].z, rk[i].w);
            const int dr = e >> 2, cv = 2 * (e & 3);
            sV[dr * 8 + (cv ^ ((dr >> 1) & 7))] = fp8x8(rv[i].x, rv[i].y);
            sV[dr * 8 + ((cv + 1) ^ ((dr >> 1) & 7))] = fp8x8(rv[i].z, rv[i].w);
        }
        if (threadIdx.x < 32) sS[threadIdx.x] = rs;
    }
};

// Scales of the lane's keys from a staged sS, or straight from the pool's scale arrays.
struct LdsScale {
    static constexpr bool on = true;
    const float* s;
    __device__ __forceinline__ f32x8 k(int b) const { return *reinterpret_cast<const f32x8*>(s + 16 * b + 8 * ((threadIdx.x & 31) >> 4)); }
    __device__ __forceinline__ f32x8 v(int b) const { return *reinterpret_cast<const f32x8*>(s + 64 + 16 * b + 8 * ((threadIdx.x & 31) >> 4)); }
};
struct PoolScale {
    static constexpr bool on = true;
    const float* ks;
    const float* vs;
    __device__ __forceinline__ f32x8 k(int b) const { return *reinterpret_cast<const f32x8*>(ks + 16 * b + 8 * ((threadIdx.x & 31) >> 4)); }
    __device__ __forceinline__ f32x8 v(int b) const { return *reinterpret_cast<const f32x8*>(vs + 16 * b + 8 * ((threadIdx.x & 31) >> 4)); }
};

template <bool Q8, int T>
struct StageOf {
    using type = Stage<T>;
};
template <int T>
struct StageOf<true, T> {
    using type = Stage8<T>;
};

// Fetch / stash the page pair at base for either cache; FP8 also stages the scales.
template <bool Q8, class St, class A>
__device__ __forceinline__ void fetch_tile(St& st, const A& a, long long base) {
    if constexpr (Q8) st.fetch(a.kpool, a.vpool, a.kscale, a.vscale, base);
    else st.fetch(a.kpool, a.vpool, base);
}
template <bool Q8, class St>
__device__ __forceinline__ void stash_tile(const St& st, u32x4* sK, u32x4* sV, u32x4* sS) {
    if constexpr (Q8) st.stash(sK, sV, sS);
    else st.stash(sK, sV);
}
template <bool Q8, class F, class KF, class VF>
__device__ __forceinline__ void lds_tile(const bf16x8 (&qf)[8], f32x8 (&o)[8], float& m, float& l, int k0, int lo, int P, float sl,
                                         KF kf, VF vf, const u32x4* sS) {
    if constexpr (Q8) tile<F>(qf, o, m, l, k0, lo, P, sl, kf, vf, LdsScale{reinterpret_cast<const float*>(sS)});
    else tile<F>(qf, o, m, l, k0, lo, P, sl, kf, vf);
}

// K fragment (key block b, dims 16 st) and V^T fragment (dims 16 j, key block b) of the staged tile.
__device__ __forceinline__ bf16x8 lds_k(const u32x4* sK, int b, int st) {
    const int lane = threadIdx.x & 31, c16 = lane & 15, hi = lane >> 4;
    return __builtin_bit_cast(bf16x8, sK[(16 * b + c16) * 16 + ((2 * st + hi) ^ c16)]);
}
__device__ __forceinline__ bf16x8 lds_v(const u32x4* sV, int b, int j) {
    const int lane = threadIdx.x & 31, c16 = lane & 15, hi = lane >> 4;
    const int dr = 16 * j + c16;
    return __builtin_bit_cast(bf16x8, sV[dr * 8 + ((2 * b + hi) ^ ((dr >> 1) & 7))]);
}

__device__ __forceinline__ void load_q(const __bf16* q, int q_ld, int row, int kvh, bf16x8 (&qf)[8]) {
    const int lane = threadIdx.x & 31;
    const __bf16* qr = q + static_cast<long long>(row) * q_ld + (kvh * kG + (lane & 15)) * kD + 8 * (lane >> 4);
#pragma unroll
    for (int s = 0; s < 8; ++s) qf[s] = *reinterpret_cast<const bf16x8*>(qr + 16 * s);
}

// o / l (times sigmoid(gate)) as bf16 at the row's 16 heads of KV head kvh.
__device__ __forceinline__ void store_row(__bf16* out, int o_ld, const __bf16* gate, int g_ld, int row, int kvh, const f32x8 (&o)[8],
                                          float l) {
    const int lane = threadIdx.x & 31, c16 = lane & 15, hi = lane >> 4;
    l += swap16(l);
    const float inv = 1.f / l;
    const long long h = kvh * kG + c16;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int d0 = 16 * j + 8 * hi;
        f32x8 v = o[j] * inv;
        if (gate) {
            const bf16x8 g = *reinterpret_cast<const bf16x8*>(gate + static_cast<long long>(row) * g_ld + h * kD + d0);
#pragma unroll
            for (int i = 0; i < 8; ++i) v[i] *= sigmoid(static_cast<float>(g[i]));
        }
        bf16x8 ob;
#pragma unroll
        for (int i = 0; i < 8; ++i) ob[i] = static_cast<__bf16>(v[i]);
        *reinterpret_cast<bf16x8*>(out + static_cast<long long>(row) * o_ld + h * kD + d0) = ob;
    }
}

// grid (ceil(rows / 8), 2), 256 threads: a wave a row's 16 heads, 64-key tiles staged once for the block's 8 rows.
template <class F, bool Q8>
__device__ __forceinline__ void prefill(const PrefillArgs& a) {
    __shared__ u32x4 sK[64 * 16];
    __shared__ u32x4 sV[128 * 8];
    __shared__ u32x4 sS[Q8 ? 32 : 1];
    constexpr int W = kPrefillWaves;
    const int kvh = blockIdx.y;
    const int r0 = (gridDim.x - 1 - blockIdx.x) * W;  // longest rows first
    const int wave = threadIdx.x >> 5;
    const int row = r0 + wave;
    const bool live = row < a.rows;
    const int rr = live ? row : a.rows - 1;
    const int P = a.p0 + rr, lo = row_lo(P, a.window), tl = last_tile<F>(P);
    const int last = min(r0 + W, a.rows) - 1;
    const int t0 = row_lo(a.p0 + r0, a.window) >> 6, t1 = (a.p0 + last) >> 6;
    bf16x8 qf[8];
    load_q(a.q, a.q_ld, rr, kvh, qf);
    f32x8 o[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) o[j] = f32x8{};
    float m = -INFINITY, l = 0.f;
    typename StageOf<Q8, W * 32>::type st;
    fetch_tile<Q8>(st, a, page_base(page_of(a.table, a.wrap, t0 * 64), a.count, kvh));
    const auto kf = [&](int b, int s) { return lds_k(sK, b, s); };
    const auto vf = [&](int b, int j) { return lds_v(sV, b, j); };
    for (int t = t0; t <= t1; ++t) {
        __syncthreads();
        stash_tile<Q8>(st, sK, sV, sS);
        __syncthreads();
        if (t < t1) fetch_tile<Q8>(st, a, page_base(page_of(a.table, a.wrap, (t + 1) * 64), a.count, kvh));
        const int k0 = t * 64;
        if (!live || k0 + 63 < lo || t > tl) continue;
        lds_tile<Q8, F>(qf, o, m, l, k0, lo, P, a.scale_log2, kf, vf, sS);
    }
    if (live) store_row(a.out, a.o_ld, a.gate, a.g_ld, row, kvh, o, l);
}

// A chunk's partial (m * scale_log2, l over both half-waves, o) at the row's slot j.
__device__ __forceinline__ void store_partial(const DecodeArgs& a, int row, int kvh, int j, float m, float l, const f32x8 (&o)[8]) {
    const int lane = threadIdx.x & 31, c16 = lane & 15, hi = lane >> 4;
    l += swap16(l);
    const long long slot = (static_cast<long long>(row) * kHeads + kvh * kG + c16) * a.max_chunks + j;
    if (hi == 0) {
        a.part_ml[slot * 2] = m == -INFINITY ? -INFINITY : m * a.scale_log2;
        a.part_ml[slot * 2 + 1] = l;
    }
    float* po = a.part_o + slot * kD + 8 * hi;
#pragma unroll
    for (int jj = 0; jj < 8; ++jj) *reinterpret_cast<f32x8*>(po + 16 * jj) = o[jj];
}

// grid (ceil(max_chunks / 4), 2, rows), 128 threads: a wave one chunk of one row, fragments straight from the pages.
template <class F, bool Q8>
__device__ __forceinline__ void decode(const DecodeArgs& a) {
    const int row = blockIdx.z, kvh = blockIdx.y, wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const RowMeta mt = a.meta[row];
    const int P = mt.pos, lo = row_lo(P, a.window), C = chunk_keys(P, a.window);
    const int j = blockIdx.x * 4 + wave;
    const int c = lo / C + j;
    if (c > P / C) return;
    const int c16 = lane & 15, hi = lane >> 4;
    const unsigned* table = a.tables + static_cast<long long>(mt.seq) * a.table_ld;
    bf16x8 qf[8];
    load_q(a.q, a.q_ld, row, kvh, qf);
    f32x8 o[8];
#pragma unroll
    for (int jj = 0; jj < 8; ++jj) o[jj] = f32x8{};
    float m = -INFINITY, l = 0.f;
    const int t0 = max(c * C, lo) >> 6, t1 = min(min(c * C + C - 1, P) >> 6, last_tile<F>(P));
#pragma unroll 1
    for (int t = t0; t <= t1; ++t) {
        const int k0 = t * 64;
        const long long base = page_base(page_of(table, a.wrap, k0), a.count, kvh);
        if constexpr (Q8) {
            const uint8_t* kp = reinterpret_cast<const uint8_t*>(a.kpool) + base + c16 * kD + 8 * hi;
            const uint8_t* vp = reinterpret_cast<const uint8_t*>(a.vpool) + base + c16 * kPage + 8 * hi;
            const auto kf = [&](int b, int s) {
                const uint2 w = *reinterpret_cast<const uint2*>(kp + (16 * b) * kD + 16 * s);
                return __builtin_bit_cast(bf16x8, fp8x8(w.x, w.y));
            };
            const auto vf = [&](int b, int jj) {
                const uint2 w = *reinterpret_cast<const uint2*>(vp + (16 * jj) * kPage + 16 * b);
                return __builtin_bit_cast(bf16x8, fp8x8(w.x, w.y));
            };
            tile<F>(qf, o, m, l, k0, lo, P, a.scale_log2, kf, vf, PoolScale{a.kscale + base / kD, a.vscale + base / kD});
        } else {
            const __bf16* kp = a.kpool + base + c16 * kD + 8 * hi;
            const __bf16* vp = a.vpool + base + c16 * kPage + 8 * hi;
            const auto kf = [&](int b, int s) { return *reinterpret_cast<const bf16x8*>(kp + (16 * b) * kD + 16 * s); };
            const auto vf = [&](int b, int jj) { return *reinterpret_cast<const bf16x8*>(vp + (16 * jj) * kPage + 16 * b); };
            tile<F>(qf, o, m, l, k0, lo, P, a.scale_log2, kf, vf);
        }
    }
    store_partial(a, row, kvh, j, m, l, o);
}

// grid (super-chunks from each group's first row on, 2, groups), 512 threads: a wave a row of the group, each tile staged
// once for all of them; a row flushes a partial at each of its chunk boundaries, so its bits equal decode's.
template <class F, bool Q8>
__device__ __forceinline__ void verify(const DecodeArgs& a) {
    __shared__ u32x4 sK[64 * 16];
    __shared__ u32x4 sV[128 * 8];
    __shared__ u32x4 sS[Q8 ? 32 : 1];
    constexpr int W = kVerifyWaves;
    const int kvh = blockIdx.y, wave = threadIdx.x >> 5;
    const int2 g = a.groups[blockIdx.z];
    const RowMeta first = a.meta[g.x];
    const int glo = row_lo(first.pos, a.window), S = super_keys(a.window);
    const int sc = glo / S + blockIdx.x;
    const int plast = a.meta[g.x + g.y - 1].pos;
    if (sc * S > plast) return;
    const bool live = wave < g.y;
    const int row = g.x + min(wave, g.y - 1);
    const int P = a.meta[row].pos, lo = row_lo(P, a.window), C = chunk_keys(P, a.window), tl = last_tile<F>(P);
    const unsigned* table = a.tables + static_cast<long long>(first.seq) * a.table_ld;
    bf16x8 qf[8];
    load_q(a.q, a.q_ld, row, kvh, qf);
    f32x8 o[8];
#pragma unroll
    for (int jj = 0; jj < 8; ++jj) o[jj] = f32x8{};
    float m = -INFINITY, l = 0.f;
    int cur = -1;
    const int t0 = max(sc * S, glo) >> 6, t1 = min(sc * S + S - 1, plast) >> 6;
    typename StageOf<Q8, W * 32>::type st;
    fetch_tile<Q8>(st, a, page_base(page_of(table, a.wrap, t0 * 64), a.count, kvh));
    const auto kf = [&](int b, int s) { return lds_k(sK, b, s); };
    const auto vf = [&](int b, int jj) { return lds_v(sV, b, jj); };
    for (int t = t0; t <= t1; ++t) {
        __syncthreads();
        stash_tile<Q8>(st, sK, sV, sS);
        __syncthreads();
        if (t < t1) fetch_tile<Q8>(st, a, page_base(page_of(table, a.wrap, (t + 1) * 64), a.count, kvh));
        const int k0 = t * 64;
        if (!live || k0 + 63 < lo || k0 > P) continue;
        if (k0 / C != cur) {
            if (cur >= 0) {
                store_partial(a, row, kvh, cur - lo / C, m, l, o);
#pragma unroll
                for (int jj = 0; jj < 8; ++jj) o[jj] = f32x8{};
                m = -INFINITY;
                l = 0.f;
            }
            cur = k0 / C;
        }
        if (t <= tl) lds_tile<Q8, F>(qf, o, m, l, k0, lo, P, a.scale_log2, kf, vf, sS);
    }
    if (cur >= 0) store_partial(a, row, kvh, cur - lo / C, m, l, o);
}

#endif  // TF_DEVICE_WMMA_GFX12

// grid (32 heads, rows), 512 threads: 4 groups of 128 (a d each) take chunks j = group mod 4 in order, then the groups'
// sums add in group order. The split depends only on the row's own chunk count.
template <class F>
__device__ __forceinline__ void merge(const MergeArgs& a) {
    __shared__ float smax[4], sl[4], so[4][kD];
    const int h = blockIdx.x, row = blockIdx.y, d = threadIdx.x & 127, gq = threadIdx.x >> 7;
    const int P = a.meta[row].pos;
    const int n = row_chunks(P, a.window) - (F::merge_drop_last ? 1 : 0);
    const long long slot = (static_cast<long long>(row) * kHeads + h) * a.max_chunks;
    float M = -INFINITY;
    for (int j = gq; j < n; j += 4) M = fmaxf(M, a.part_ml[(slot + j) * 2]);
    if (d == 0) smax[gq] = M;
    __syncthreads();
    M = fmaxf(fmaxf(smax[0], smax[1]), fmaxf(smax[2], smax[3]));
    float L = 0.f, O = 0.f;
    for (int j = gq; j < n; j += 4) {
        const float e = __builtin_amdgcn_exp2f(a.part_ml[(slot + j) * 2] - M);
        L = fmaf(a.part_ml[(slot + j) * 2 + 1], e, L);
        O = fmaf(a.part_o[(slot + j) * kD + d], e, O);
    }
    so[gq][d] = O;
    if (d == 0) sl[gq] = L;
    __syncthreads();
    if (gq != 0) return;
    const float Lt = ((sl[0] + sl[1]) + sl[2]) + sl[3];
    const float Ot = ((so[0][d] + so[1][d]) + so[2][d]) + so[3][d];
    float v = Ot / Lt;
    if (a.gate) v *= 1.f / (1.f + __expf(-static_cast<float>(a.gate[static_cast<long long>(row) * a.g_ld + h * kD + d])));
    a.out[static_cast<long long>(row) * a.o_ld + h * kD + d] = static_cast<__bf16>(v);
}

// grid ceil(rows * 32 / 256), 256 threads: a thread a (row, KV head, 8-dim piece); V lands d-major in its page.
template <class F>
__device__ __forceinline__ void kv_write(const KvWriteArgs& a) {
    const int e = blockIdx.x * 256 + threadIdx.x;
    if (e >= a.rows * 2 * 16) return;
    const int row = e / 32, kvh = (e / 16) % 2, ch = e % 16;
    const RowMeta mt = a.meta[row];
    const unsigned* table = a.tables + static_cast<long long>(mt.seq) * a.table_ld;
    int t = mt.pos >> 6;
    if (a.wrap > 0) t %= a.wrap;
    const long long base = (static_cast<long long>(kvh) * a.count + table[t]) * (kPage * kD);
    const int slot = mt.pos & 63;
    const long long src = static_cast<long long>(row) * a.ld + kvh * kD + 8 * ch;
    *reinterpret_cast<uint4*>(a.kpool + base + slot * kD + 8 * ch) = *reinterpret_cast<const uint4*>(a.k + src);
    const uint4 w = *reinterpret_cast<const uint4*>(a.v + src);
    const unsigned short* vv = reinterpret_cast<const unsigned short*>(&w);
    unsigned short* vp = reinterpret_cast<unsigned short*>(a.vpool + base);
#pragma unroll
    for (int i = 0; i < 8; ++i) vp[F::kv_plain_v ? slot * kD + 8 * ch + i : (8 * ch + i) * kPage + slot] = vv[i];
}

// kv_write for an FP8 cache: each (row, KV head) of K and of V as e4m3 at scale absmax / 448, kept in kscale / vscale
// [2][count][64]; dequantized value = byte * scale.
template <class F>
__device__ __forceinline__ void kv_write_fp8(const KvWriteArgs& a) {
    const int e = blockIdx.x * 256 + threadIdx.x;
    if (e >= a.rows * 2 * 16) return;
    const int row = e / 32, kvh = (e / 16) % 2, ch = e % 16;
    const RowMeta mt = a.meta[row];
    const unsigned* table = a.tables + static_cast<long long>(mt.seq) * a.table_ld;
    int t = mt.pos >> 6;
    if (a.wrap > 0) t %= a.wrap;
    const long long base = (static_cast<long long>(kvh) * a.count + table[t]) * (kPage * kD);
    const int slot = mt.pos & 63;
    const long long src = static_cast<long long>(row) * a.ld + kvh * kD + 8 * ch;
    uint8_t* kp = reinterpret_cast<uint8_t*>(a.kpool) + base;
    uint8_t* vp = reinterpret_cast<uint8_t*>(a.vpool) + base;
#pragma unroll
    for (int w = 0; w < 2; ++w) {
        const bf16x8 x = *reinterpret_cast<const bf16x8*>((w ? a.v : a.k) + src);
        float amax = 0.f;
#pragma unroll
        for (int i = 0; i < 8; ++i) amax = fmaxf(amax, fabsf(static_cast<float>(x[i])));
#pragma unroll
        for (int msk = 1; msk < 16; msk <<= 1) amax = fmaxf(amax, __shfl_xor(amax, msk, 16));
        const float inv = amax > 0.f ? 448.f / amax : 0.f;
        float y[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) y[i] = fminf(fmaxf(static_cast<float>(x[i]) * inv, -448.f), 448.f);
        int q[2];
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            q[h] = __builtin_amdgcn_cvt_pk_fp8_f32(y[4 * h], y[4 * h + 1], 0, false);
            q[h] = __builtin_amdgcn_cvt_pk_fp8_f32(y[4 * h + 2], y[4 * h + 3], q[h], true);
        }
        if (ch == 0) (w ? a.vscale : a.kscale)[base / kD + slot] = amax / 448.f;
        if (w == 0) {
            *reinterpret_cast<uint2*>(kp + slot * kD + 8 * ch) = uint2{static_cast<unsigned>(q[0]), static_cast<unsigned>(q[1])};
        } else {
#pragma unroll
            for (int i = 0; i < 8; ++i) vp[(8 * ch + i) * kPage + slot] = static_cast<uint8_t>(static_cast<unsigned>(q[i / 4]) >> (8 * (i & 3)));
        }
    }
}

}  // namespace mg_attn
