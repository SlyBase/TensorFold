// Muse Glimmer attention on gfx12: 32 query heads over 2 KV heads (GQA-16), head dim 128, BF16 KV in 64-key pages.
// S^T = K Q^T with a row's 16 heads as the WMMA columns, so P^T stays in registers as the B operand of O^T = V^T P^T.
// Pages store K and V^T fragments in WMMA order, so every fragment is one contiguous wave read.
// Prefill: a block's 8 waves are 8 rows of one KV head sharing an LDS-staged K page; V^T fragments come straight from
// the V page. Decode and verify split each row at fixed chunks of absolute positions and merge them in order, so a
// row's bits never depend on the rows beside it.
// The _fp8 entries read an e4m3 cache (same page geometry, one byte an element) with a per-key scale for K and V.
#pragma once

#include "muse_glimmer/attention_abi.hpp"

namespace mg_attn {

// Pages hold WMMA fragments in order, lane l's 8 elements at (fragment * 32 + l) * 8. K fragment (key block b, dims
// 16 st) is 8 b + st with lane (key & 15) + 16 (dim bit 3); V^T fragment (dims 16 j, key block b) is 4 j + b with
// lane (dim & 15) + 16 (key bit 3).
__host__ __device__ __forceinline__ int k_at(int key, int d) {
    return (((key >> 4) * 8 + (d >> 4)) * 32 + ((d >> 3) & 1) * 16 + (key & 15)) * 8 + (d & 7);
}
__host__ __device__ __forceinline__ int v_at(int key, int d) {
    return (((d >> 4) * 4 + (key >> 4)) * 32 + ((key >> 3) & 1) * 16 + (d & 15)) * 8 + (key & 7);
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

// Eight e4m3 bytes as bf16, exactly (3 mantissa bits fit in 7).
template <bool HI>
__device__ __forceinline__ unsigned fp8_pair(unsigned x) {
    const auto f = __builtin_amdgcn_cvt_pk_f32_fp8(static_cast<int>(x), HI);
    return __builtin_amdgcn_perm(__float_as_uint(f[1]), __float_as_uint(f[0]), 0x07060302u);
}
__device__ __forceinline__ u32x4 fp8x8(unsigned x, unsigned y) {
    return u32x4{fp8_pair<false>(x), fp8_pair<true>(x), fp8_pair<false>(y), fp8_pair<true>(y)};
}
// A fragment as read from a page: BF16 as is, FP8 as its 8 bytes.
__device__ __forceinline__ bf16x8 as_bf16(bf16x8 f) { return f; }
__device__ __forceinline__ bf16x8 as_bf16(uint2 w) { return __builtin_bit_cast(bf16x8, fp8x8(w.x, w.y)); }

// Scheduling masks of K fragment reads: LDS or global.
constexpr int kDs = 0x100, kVm = 0x020;

// One 64-key tile at k0 for a wave's 16 heads of one row at position P seeing keys [lo, P]: scores, online softmax,
// P^T V. kf(b, st): K fragment of key block b, dims 16 st; vf(b, j): V^T fragment of dims 16 j, key block b, a global
// read issued one key block ahead. A tile the row sees none of leaves m, l and o unchanged bit for bit.
template <bool PART, class F, int KM, class KF, class VF, class SF>
__device__ __forceinline__ void tile_step(const bf16x8 (&qf)[8], f32x8 (&o)[8], float& m, float& l, int k0, int lo, int P,
                                          float sl, KF kf, VF vf, SF sf) {
    const int hi = (threadIdx.x & 31) >> 4;
    decltype(vf(0, 0)) vc[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) vc[j] = vf(0, j);
    __builtin_amdgcn_sched_barrier(0);
    f32x8 s[4];
#pragma unroll
    for (int b = 0; b < 4; ++b) s[b] = f32x8{};
#pragma unroll
    for (int st = 0; st < 8; ++st)
#pragma unroll
        for (int b = 0; b < 4; ++b) s[b] = mma(kf(b, st), qf[st], s[b]);
#pragma unroll
    for (int st = 0; st < 8; ++st) {
        __builtin_amdgcn_sched_group_barrier(KM, 4, 0);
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
        if constexpr (SF::on) {
            f32x8 pv = s[b] * sf.v(b);
            if constexpr (PART) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int key = k0 + 16 * b + 8 * hi + i;
                    if (key < lo || key > P) pv[i] = 0.f;  // an unwritten key's scale may be NaN
                }
            }
            pf = pack8(pv);
        } else {
            pf = pack8(s[b]);
        }
        if constexpr (KM == kDs) {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                bf16x8 v = as_bf16(vc[j]);
                if constexpr (PART) v = keep_keys<F>(v, k0 + 16 * b + 8 * hi, lo, P);
                o[j] = mma(v, pf, o[j]);
                if (b < 3) vc[j] = vf(b + 1, j);
            }
        } else {
            decltype(vf(0, 0)) vn[8];
            if (b < 3) {
#pragma unroll
                for (int j = 0; j < 8; ++j) vn[j] = vf(b + 1, j);
            }
            __builtin_amdgcn_sched_barrier(0);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                bf16x8 v = as_bf16(vc[j]);
                if constexpr (PART) v = keep_keys<F>(v, k0 + 16 * b + 8 * hi, lo, P);
                o[j] = mma(v, pf, o[j]);
            }
            if (b < 3) {
#pragma unroll
                for (int j = 0; j < 8; ++j) vc[j] = vn[j];
            }
        }
    }
}

template <class F, int KM, class KF, class VF, class SF = NoScale>
__device__ __forceinline__ void tile(const bf16x8 (&qf)[8], f32x8 (&o)[8], float& m, float& l, int k0, int lo, int P, float sl,
                                     KF kf, VF vf, SF sf = {}) {
    if (k0 >= lo && k0 + 63 <= P) tile_step<false, F, KM>(qf, o, m, l, k0, lo, P, sl, kf, vf, sf);
    else tile_step<true, F, KM>(qf, o, m, l, k0, lo, P, sl, kf, vf, sf);
}

// The last tile a row at P reads; Exact reads through P, the drop control stops a tile short.
template <class F>
__device__ __forceinline__ int last_tile(int P) {
    return (P >> 6) - (F::drop_last_tile ? 1 : 0);
}

// A K page's 1024 16-byte pieces staged by T threads into LDS, in fragment order.
template <int T>
struct Stage {
    static constexpr int KC = 1024 / T;
    u32x4 rk[KC];
    __device__ __forceinline__ void fetch(const __bf16* kpool, long long base) {
        const u32x4* kp = reinterpret_cast<const u32x4*>(kpool + base);
#pragma unroll
        for (int i = 0; i < KC; ++i) rk[i] = kp[threadIdx.x + i * T];
    }
    __device__ __forceinline__ void stash(u32x4* sK) const {
#pragma unroll
        for (int i = 0; i < KC; ++i) sK[threadIdx.x + i * T] = rk[i];
    }
};

// An FP8 K page (512 16-byte pieces, two lanes each) staged as the BF16 tile, and the page's 128 key scales as sS[k 64 | v 64].
template <int T>
struct Stage8 {
    static constexpr int KC = (512 + T - 1) / T;
    u32x4 rk[KC], rs;
    __device__ __forceinline__ void fetch(const __bf16* kpool, const float* ks, const float* vs, long long base) {
        const u32x4* kp = reinterpret_cast<const u32x4*>(reinterpret_cast<const uint8_t*>(kpool) + base);
#pragma unroll
        for (int i = 0; i < KC; ++i)
            if (KC * T == 512 || threadIdx.x + i * T < 512) rk[i] = kp[threadIdx.x + i * T];
        const int e = threadIdx.x & 31;
        if (threadIdx.x < 32) rs = reinterpret_cast<const u32x4*>((e < 16 ? ks : vs) + base / kD)[e & 15];
    }
    __device__ __forceinline__ void stash(u32x4* sK, u32x4* sS) const {
#pragma unroll
        for (int i = 0; i < KC; ++i) {
            const int e = threadIdx.x + i * T;
            if (KC * T != 512 && e >= 512) continue;
            sK[2 * e] = fp8x8(rk[i].x, rk[i].y);
            sK[2 * e + 1] = fp8x8(rk[i].z, rk[i].w);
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

// Fetch / stash the K page at base for either cache; FP8 also stages the scales.
template <bool Q8, class St, class A>
__device__ __forceinline__ void fetch_tile(St& st, const A& a, long long base) {
    if constexpr (Q8) st.fetch(a.kpool, a.kscale, a.vscale, base);
    else st.fetch(a.kpool, base);
}
template <bool Q8, class St>
__device__ __forceinline__ void stash_tile(const St& st, u32x4* sK, u32x4* sS) {
    if constexpr (Q8) st.stash(sK, sS);
    else st.stash(sK);
}

// Fragment f of the page at base, straight from the pool, as read (see as_bf16).
template <bool Q8>
__device__ __forceinline__ auto page_frag(const __bf16* pool, long long base, int f) {
    const int lane = threadIdx.x & 31;
    if constexpr (Q8) return *reinterpret_cast<const uint2*>(reinterpret_cast<const uint8_t*>(pool) + base + (f * 32 + lane) * 8);
    else return *reinterpret_cast<const bf16x8*>(pool + base + (f * 32 + lane) * 8);
}

// A tile with K from the staged LDS page and V^T straight from the V page at vbase.
template <bool Q8, class F, class A>
__device__ __forceinline__ void lds_tile(const A& a, const bf16x8 (&qf)[8], f32x8 (&o)[8], float& m, float& l, int k0, int lo, int P,
                                         const u32x4* sK, long long vbase, const u32x4* sS) {
    const int lane = threadIdx.x & 31;
    const auto kf = [&](int b, int st) { return __builtin_bit_cast(bf16x8, sK[(8 * b + st) * 32 + lane]); };
    const auto vf = [&](int b, int j) { return page_frag<Q8>(a.vpool, vbase, 4 * j + b); };
    if constexpr (Q8) tile<F, kDs>(qf, o, m, l, k0, lo, P, a.scale_log2, kf, vf, LdsScale{reinterpret_cast<const float*>(sS)});
    else tile<F, kDs>(qf, o, m, l, k0, lo, P, a.scale_log2, kf, vf);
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

// grid (ceil(rows / 8), 2), 256 threads: a wave a row's 16 heads, each K page staged once for the block's 8 rows.
template <class F, bool Q8>
__device__ __forceinline__ void prefill(const PrefillArgs& a) {
    __shared__ u32x4 sK[2][1024];
    __shared__ u32x4 sS[2][Q8 ? 32 : 1];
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
    long long base = page_base(page_of(a.table, a.wrap, t0 * 64), a.count, kvh);
    fetch_tile<Q8>(st, a, base);
    stash_tile<Q8>(st, sK[0], sS[0]);
    __syncthreads();
    int buf = 0;
    for (int t = t0; t <= t1; ++t) {
        const long long vbase = base;
        const bool has_next = t < t1;
        if (has_next) {
            base = page_base(page_of(a.table, a.wrap, (t + 1) * 64), a.count, kvh);
            fetch_tile<Q8>(st, a, base);
        }
        const int k0 = t * 64;
        if (live && k0 + 63 >= lo && t <= tl) lds_tile<Q8, F>(a, qf, o, m, l, k0, lo, P, sK[buf], vbase, sS[buf]);
        if (has_next) {
            stash_tile<Q8>(st, sK[buf ^ 1], sS[buf ^ 1]);
            __syncthreads();
        }
        buf ^= 1;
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
    const int row = blockIdx.z, kvh = blockIdx.y, wave = threadIdx.x >> 5;
    const RowMeta mt = a.meta[row];
    const int P = mt.pos, lo = row_lo(P, a.window), C = chunk_keys(P, a.window);
    const int j = blockIdx.x * 4 + wave;
    const int c = lo / C + j;
    if (c > P / C) return;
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
        const auto kf = [&](int b, int s) { return as_bf16(page_frag<Q8>(a.kpool, base, 8 * b + s)); };
        const auto vf = [&](int b, int jj) { return page_frag<Q8>(a.vpool, base, 4 * jj + b); };
        if constexpr (Q8) tile<F, kVm>(qf, o, m, l, k0, lo, P, a.scale_log2, kf, vf, PoolScale{a.kscale + base / kD, a.vscale + base / kD});
        else tile<F, kVm>(qf, o, m, l, k0, lo, P, a.scale_log2, kf, vf);
    }
    store_partial(a, row, kvh, j, m, l, o);
}

// grid (super-chunks from each group's first row on, 2, groups), 512 threads: a wave a row of the group, each K page staged
// once for all of them; a row flushes a partial at each of its chunk boundaries, so its bits equal decode's.
template <class F, bool Q8>
__device__ __forceinline__ void verify(const DecodeArgs& a) {
    __shared__ u32x4 sK[1024];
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
    long long base = page_base(page_of(table, a.wrap, t0 * 64), a.count, kvh);
    fetch_tile<Q8>(st, a, base);
    for (int t = t0; t <= t1; ++t) {
        __syncthreads();
        stash_tile<Q8>(st, sK, sS);
        __syncthreads();
        const long long vbase = base;
        if (t < t1) {
            base = page_base(page_of(table, a.wrap, (t + 1) * 64), a.count, kvh);
            fetch_tile<Q8>(st, a, base);
        }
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
        if (t <= tl) lds_tile<Q8, F>(a, qf, o, m, l, k0, lo, P, sK, vbase, sS);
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

// grid ceil(rows * 32 / 256), 256 threads: a thread a (row, KV head, 8-dim piece) into its pages' fragment order.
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
    *reinterpret_cast<uint4*>(a.kpool + base + k_at(slot, 8 * ch)) = *reinterpret_cast<const uint4*>(a.k + src);
    const uint4 w = *reinterpret_cast<const uint4*>(a.v + src);
    const unsigned short* vv = reinterpret_cast<const unsigned short*>(&w);
    unsigned short* vp = reinterpret_cast<unsigned short*>(a.vpool + base);
#pragma unroll
    for (int i = 0; i < 8; ++i) vp[F::kv_plain_v ? k_at(slot, 8 * ch + i) : v_at(slot, 8 * ch + i)] = vv[i];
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
            *reinterpret_cast<uint2*>(kp + k_at(slot, 8 * ch)) = uint2{static_cast<unsigned>(q[0]), static_cast<unsigned>(q[1])};
        } else {
#pragma unroll
            for (int i = 0; i < 8; ++i) vp[v_at(slot, 8 * ch + i)] = static_cast<uint8_t>(static_cast<unsigned>(q[i / 4]) >> (8 * (i & 3)));
        }
    }
}

}  // namespace mg_attn
