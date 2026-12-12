#pragma once

// Fused M=1 GDN gnorm_out + rot_in + EXL3 Split-K dense out_proj (256T 4x2, Pair12Map D=4 prefetch).
// Hides tf_gnorm_out + fwht128 completely behind the first 4 HBM weight tile fetches (-30 launches/token, 0-ULP bit-exact).

#include "dense.hpp"

namespace tf_exl3 {

struct Exl3DenseGnormM1Args {
    const float* gnorm_y;   // [K] fp32 GDN output (K = value_heads * 128)
    const float* gnorm_w;   // [128] fp32 head RMS norm weight (or nullptr)
    const void* gnorm_z;    // [K] f16/bf16 gate input
    const __half* suh;      // [K] fp16 input rotation scale
    const uint32_t* T;      // EXL3 trellis weights
    long long stride_k;
    long long stride_nb;
    const __half* svh;      // [N] fp16 output rotation scale
    void* y;                // [N] output
    float* z;               // [SK, N] fp32 Split-K partials
    unsigned int* flags;    // [N/128] Last-Split arrival counters
    int x_kind;             // 1 = f16, 2 = bf16 (matches gnorm_z and rounding kind)
    int y_kind;             // 0 = f32, 1 = f16, 2 = bf16
    int gnorm_sig;          // 1 = sigmoid gate, 0 = SiLU gate
    float gnorm_eps;
    int K;
    int N;
    int SK;
};

__device__ __forceinline__ float df_round_kind(float v, int kind) {
    if (kind == 1) return __half2float(__float2half_rn(v));
    if (v != v) return __uint_as_float(0x7fc00000u);
    const uint32_t u = __float_as_uint(v);
    return __uint_as_float(((u + (((u >> 16) & 1u) + 0x7fffu)) >> 16) << 16);
}

// 256T (WN=4, WK=2, NT=2, K2=12): exact tf_gnorm_out (stride-32 sum order) + Pair12Map D=4 EXL3 Split-K.
template <int K2>
__device__ __forceinline__ void dense_rot_sk_gnorm_m1_body(const Exl3DenseGnormM1Args a) {
    constexpr int WN = 4, WK = 2, NT = 2, NW = WN * WK, TW = 4 * K2;
    const int nb = blockIdx.x;
    const int split = static_cast<int>(blockIdx.y);
    const int eff_sk = a.SK;
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int wn = wave / WK, wk = wave % WK;
    const int t0 = wn * NT;
    const int t4 = lane & 3;
    if (nb * 128 >= a.N) return;

    const int k_slice = a.K / eff_sk;
    const int k_start = split * k_slice;
    const int n_blks = k_slice >> 7;
    int kt0, per_wave;
    split_wave_k(a.K >> 4, eff_sk, split, WK, wk, kt0, per_wave);
    const int kt_base = kt0 - (k_start >> 4);

    __shared__ union {
        struct {
            __attribute__((aligned(16))) __half sh_xh[2048];
            __attribute__((aligned(16))) float sh_gn[NW][128];
        } prep;
        __attribute__((aligned(16))) float red[WK][128];
    } sm;

    const uint32_t* strip = a.T + (long long)nb * a.stride_nb + (long long)kt0 * a.stride_k + (long long)t0 * TW;
    float acc0[NT], acc1[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        acc0[t] = 0.f;
        acc1[t] = 0.f;
    }

    const bool active = (wave < n_blks);
    const int head_base = k_start + wave * 128;

    // 1. Load L2-hot gnorm inputs FIRST (stride-32 exact tf_gnorm_out order), THEN issue initial HBM weight fetches.
    float yv[4], nw[4], zv[4];
    if (active) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int i = lane + 32 * j;
            yv[j] = a.gnorm_y[head_base + i];
            nw[j] = a.gnorm_w != nullptr ? a.gnorm_w[i] : 1.f;
            zv[j] = load(a.gnorm_z, a.x_kind, head_base + i);
        }
    }

    auto finish_gnorm_rot = [&]() {
        if (active) {
            float sum = 0.f;
#pragma unroll
            for (int j = 0; j < 4; ++j) sum += yv[j] * yv[j];
#pragma unroll
            for (int m = 16; m > 0; m >>= 1) sum += __shfl_xor(sum, m, 32);
            const float inv = rsqrtf(__shfl(sum, 0, 32) / 128.f + a.gnorm_eps);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int i = lane + 32 * j;
                const float val = yv[j] * inv * nw[j];
                const float gv = a.gnorm_sig ? (1.f / (1.f + expf(-zv[j]))) : (zv[j] / (1.f + expf(-zv[j])));
                sm.prep.sh_gn[wave][i] = df_round_kind(val * df_round_kind(gv, a.x_kind), a.x_kind);
            }
            __builtin_amdgcn_wave_barrier();
            const int off = wave * 128 + 4 * lane;
            float vs[4], v[4], out[4];
            load4_h(a.suh, k_start + off, vs);
#pragma unroll
            for (int j = 0; j < 4; ++j) v[j] = sm.prep.sh_gn[wave][4 * lane + j] * vs[j];
            fwht128(v, lane);
#pragma unroll
            for (int j = 0; j < 4; ++j) out[j] = v[j] * kHadScale;
            store4_h(sm.prep.sh_xh, off, out);
        }
        for (int blk = wave + NW; blk < n_blks; blk += NW) {
            const int hb = k_start + blk * 128;
            float by[4], bw[4], bz[4];
            float sum = 0.f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int i = lane + 32 * j;
                by[j] = a.gnorm_y[hb + i];
                bw[j] = a.gnorm_w != nullptr ? a.gnorm_w[i] : 1.f;
                bz[j] = load(a.gnorm_z, a.x_kind, hb + i);
                sum += by[j] * by[j];
            }
#pragma unroll
            for (int m = 16; m > 0; m >>= 1) sum += __shfl_xor(sum, m, 32);
            const float inv = rsqrtf(__shfl(sum, 0, 32) / 128.f + a.gnorm_eps);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int i = lane + 32 * j;
                const float val = by[j] * inv * bw[j];
                const float gv = a.gnorm_sig ? (1.f / (1.f + expf(-bz[j]))) : (bz[j] / (1.f + expf(-bz[j])));
                sm.prep.sh_gn[wave][i] = df_round_kind(val * df_round_kind(gv, a.x_kind), a.x_kind);
            }
            __builtin_amdgcn_wave_barrier();
            const int boff = blk * 128 + 4 * lane;
            float vs[4], v[4], out[4];
            load4_h(a.suh, k_start + boff, vs);
#pragma unroll
            for (int j = 0; j < 4; ++j) v[j] = sm.prep.sh_gn[wave][4 * lane + j] * vs[j];
            fwht128(v, lane);
#pragma unroll
            for (int j = 0; j < 4; ++j) out[j] = v[j] * kHadScale;
            store4_h(sm.prep.sh_xh, boff, out);
        }
        lds_barrier();
    };

    const uint32_t* xh32 = reinterpret_cast<const uint32_t*>(sm.prep.sh_xh);
    if constexpr (K2 == 12) {
        constexpr int D = 4;
        const Pair12Map pmap(lane);
        u32x4 pf[D];
#pragma unroll
        for (int p = 0; p < D; ++p) {
            if (p < per_wave) pf[p] = pmap.fetch(strip + (long long)p * a.stride_k);
        }
        finish_gnorm_rot();
        auto dot_p12 = [&](const uint32_t (&p0)[4], const uint32_t (&p1)[4], int jj) {
            const int xoff = (kt_base + jj) * 8 + t4;
            const uint32_t xlo = xh32[xoff];
            const uint32_t xhi = xh32[xoff + 4];
            acc0[0] = dot2(p0[1], xhi, dot2(p0[0], xlo, acc0[0]));
            acc1[0] = dot2(p0[3], xhi, dot2(p0[2], xlo, acc1[0]));
            acc0[1] = dot2(p1[1], xhi, dot2(p1[0], xlo, acc0[1]));
            acc1[1] = dot2(p1[3], xhi, dot2(p1[2], xlo, acc1[1]));
        };
        int j0 = 0;
        for (; j0 + D <= per_wave - D; j0 += D) {
#pragma unroll
            for (int p = 0; p < D; ++p) {
                uint32_t p0[4], p1[4];
                pmap.decode<0>(pf[p], p0);
                pmap.decode<1>(pf[p], p1);
                pf[p] = pmap.fetch(strip + (long long)(j0 + p + D) * a.stride_k);
                dot_p12(p0, p1, j0 + p);
                __builtin_amdgcn_sched_barrier(0);
            }
        }
        for (int jj = j0; jj < per_wave; ++jj) {
            const int p = jj & (D - 1);
            uint32_t p0[4], p1[4];
            pmap.decode<0>(pf[p], p0);
            pmap.decode<1>(pf[p], p1);
            if (jj + D < per_wave) pf[p] = pmap.fetch(strip + (long long)(jj + D) * a.stride_k);
            dot_p12(p0, p1, jj);
        }
    } else {
        RawTile<K2> pf[NT];
        if (per_wave > 0) {
#pragma unroll
            for (int t = 0; t < NT; ++t) pf[t].fetch(strip + t * TW, lane);
        }
        finish_gnorm_rot();
        for (int j = 0; j < per_wave; ++j) {
            const int xoff = (kt_base + j) * 8 + t4;
            const uint32_t xlo = xh32[xoff];
            const uint32_t xhi = xh32[xoff + 4];
            RawTile<K2> cur[NT];
#pragma unroll
            for (int t = 0; t < NT; ++t) cur[t] = pf[t];
            if (j + 1 < per_wave) {
                const uint32_t* np = strip + (long long)(j + 1) * a.stride_k;
#pragma unroll
                for (int t = 0; t < NT; ++t) pf[t].fetch(np + t * TW, lane);
            }
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                uint32_t p[4];
                cur[t].decode(lane, p);
                acc0[t] = dot2(p[0], xlo, acc0[t]);
                acc0[t] = dot2(p[1], xhi, acc0[t]);
                acc1[t] = dot2(p[2], xlo, acc1[t]);
                acc1[t] = dot2(p[3], xhi, acc1[t]);
            }
        }
    }

#pragma unroll
    for (int t = 0; t < NT; ++t) k_reduce4(acc0[t], acc1[t]);

    lds_barrier();
    if ((lane & 3) == 0) {
        const int c0 = lane >> 2;
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            const int col_in = (t0 + t) * 16 + c0;
            sm.red[wk][col_in] = acc0[t];
            sm.red[wk][col_in + 8] = acc1[t];
        }
    }
    lds_barrier();

    const int col = nb * 128 + 4 * lane;
    if (eff_sk == 1) {
        if (wave == 0) {
            const float4 u0 = *reinterpret_cast<const float4*>(&sm.red[0][4 * lane]);
            float v[4] = {u0.x, u0.y, u0.z, u0.w};
#pragma unroll
            for (int w = 1; w < WK; ++w) {
                const float4 q = *reinterpret_cast<const float4*>(&sm.red[w][4 * lane]);
                v[0] += q.x; v[1] += q.y; v[2] += q.z; v[3] += q.w;
            }
            float sv[4], o[4];
            load4_h(a.svh, col, sv);
            fwht128(v, lane);
#pragma unroll
            for (int j = 0; j < 4; ++j) o[j] = v[j] * kHadScale * sv[j];
            store4_y(a.y, a.y_kind, col, o);
        }
        return;
    }

    if (wave == 0) {
        const float4 u0 = *reinterpret_cast<const float4*>(&sm.red[0][4 * lane]);
        float v[4] = {u0.x, u0.y, u0.z, u0.w};
#pragma unroll
        for (int w = 1; w < WK; ++w) {
            const float4 q = *reinterpret_cast<const float4*>(&sm.red[w][4 * lane]);
            v[0] += q.x; v[1] += q.y; v[2] += q.z; v[3] += q.w;
        }
        *reinterpret_cast<float4*>(a.z + (long long)split * a.N + col) = make_float4(v[0], v[1], v[2], v[3]);
    }
    __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
    __syncthreads();
    __shared__ int is_last;
    if (threadIdx.x == 0) {
        const unsigned int prev = __scoped_atomic_fetch_add(&a.flags[nb], 1u, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_DEVICE);
        is_last = (static_cast<int>(prev) == eff_sk - 1) ? 1 : 0;
        if (is_last) __scoped_atomic_store_n(&a.flags[nb], 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
    }
    __syncthreads();
    if (!is_last || wave != 0) return;
    __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE);

    float v[4] = {0.f, 0.f, 0.f, 0.f};
    for (int s = 0; s < eff_sk; ++s) {
        const float4 q = *reinterpret_cast<const float4*>(a.z + (long long)s * a.N + col);
        v[0] += q.x; v[1] += q.y; v[2] += q.z; v[3] += q.w;
    }
    float sv[4], o[4];
    load4_h(a.svh, col, sv);
    fwht128(v, lane);
#pragma unroll
    for (int j = 0; j < 4; ++j) o[j] = v[j] * kHadScale * sv[j];
    store4_y(a.y, a.y_kind, col, o);
}


struct Exl3DenseGnormM16Args {
    const float* gnorm_y;   // [M, K] fp32 GDN output (K = value_heads * 128)
    const float* gnorm_w;   // [128] fp32 head RMS norm weight (or nullptr)
    const void* gnorm_z;    // [M, K] f16/bf16 gate input
    const __half* suh;      // [K] fp16 input rotation scale
    const uint32_t* T;      // EXL3 trellis weights
    long long stride_k;
    long long stride_nb;
    const __half* svh;      // [N] fp16 output rotation scale
    void* y;                // [M, N] output
    float* z;               // [SK, M, N] fp32 Split-K partials
    unsigned int* flags;    // [N/128] Last-Split arrival counters
    int x_kind;             // 1 = f16, 2 = bf16
    int y_kind;             // 0 = f32, 1 = f16, 2 = bf16
    int gnorm_sig;          // 1 = sigmoid gate, 0 = SiLU gate
    float gnorm_eps;
    int M;                  // 2..16
    int K;
    int N;
    int SK;
};

// A workgroup of 256 * nbw threads (nbw <= NBW) holds nbw adjacent output blocks of one K split: they share the
// split's staged x, each block on its own 8 waves.
template <int K2, int RT, int NBW>
__device__ __forceinline__ void dense_rot_sk_gnorm_m16_tile(
    const Exl3DenseGnormM16Args& a, __half* sh_xh, float (&sh_gn)[8 * NBW][128], float (&red_all)[NBW][2][8][128],
    int (&is_last_all)[NBW]) {
    constexpr int WN = 4, WK = 2, NT = 2, NW = WN * WK, TW = 4 * K2;
    const int nbw = NBW == 1 ? 1 : static_cast<int>(blockDim.x) >> 8;
    const int wave_all = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int nbl = wave_all / NW, wave = wave_all % NW;
    const int nb = blockIdx.x * nbw + nbl;
    float (&red)[2][8][128] = red_all[nbl];
    int& is_last = is_last_all[nbl];
    const int split = static_cast<int>(blockIdx.y);
    const int eff_sk = a.SK;
    const int wn = wave / WK, wk = wave % WK;
    const int t0 = wn * NT;
    const int t4 = lane & 3;
    if (nb * 128 >= a.N) return;

    const int kt_total = a.K >> 4;
    const int kt_split = kt_total / eff_sk;
    int kt0, per_wave;
    split_wave_k(kt_total, eff_sk, split, WK, wk, kt0, per_wave);

    const int k_slice = kt_split << 4;
    const int k_start = split * k_slice;
    const int n_blks = k_slice >> 7;
    const int M = a.M;

    // 1. Exact stride-32 tf_gnorm_out + suh + fwht128 into sh_xh[M, k_slice] across all the workgroup's waves.
    for (int idx = wave_all; idx < M * n_blks; idx += NW * nbw) {
        const int r = idx / n_blks;
        const int blk = idx % n_blks;
        const int head_base = r * a.K + k_start + blk * 128;
        float by[4], bw[4], bz[4];
        float sum = 0.f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int i = lane + 32 * j;
            by[j] = a.gnorm_y[head_base + i];
            bw[j] = a.gnorm_w != nullptr ? a.gnorm_w[i] : 1.f;
            bz[j] = load(a.gnorm_z, a.x_kind, head_base + i);
            sum += by[j] * by[j];
        }
#pragma unroll
        for (int m = 16; m > 0; m >>= 1) sum += __shfl_xor(sum, m, 32);
        const float inv = rsqrtf(__shfl(sum, 0, 32) / 128.f + a.gnorm_eps);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int i = lane + 32 * j;
            const float val = by[j] * inv * bw[j];
            const float gv = a.gnorm_sig ? (1.f / (1.f + expf(-bz[j]))) : (bz[j] / (1.f + expf(-bz[j])));
            sh_gn[wave_all][i] = df_round_kind(val * df_round_kind(gv, a.x_kind), a.x_kind);
        }
        __builtin_amdgcn_wave_barrier();
        const int off = blk * 128 + 4 * lane;
        float vs[4], v[4], out[4];
        load4_h(a.suh, k_start + off, vs);
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] = sh_gn[wave_all][4 * lane + j] * vs[j];
        fwht128(v, lane);
#pragma unroll
        for (int j = 0; j < 4; ++j) out[j] = v[j] * kHadScale;
        store4_h(sh_xh, (long long)r * k_slice + off, out);
    }
    __syncthreads();

    // 2. Exact dense_512_m16_tile dot2 + k_reduce4 + Split-K Last-Split order.
    const uint32_t* strip = a.T + (long long)nb * a.stride_nb + (long long)kt0 * a.stride_k + (long long)t0 * TW;
    const uint32_t* xh32 = reinterpret_cast<const uint32_t*>(sh_xh);
    const int k_u32 = k_slice >> 1;
    const int kt_base = kt0 - (k_start >> 4);

    float acc0[NT][RT], acc1[NT][RT];
#pragma unroll
    for (int t = 0; t < NT; ++t)
#pragma unroll
        for (int r = 0; r < RT; ++r) {
            acc0[t][r] = 0.f;
            acc1[t][r] = 0.f;
        }

    RawTile<K2> pf[NT];
    if (per_wave > 0) {
#pragma unroll
        for (int t = 0; t < NT; ++t) pf[t].fetch(strip + t * TW, lane);
    }
    for (int j = 0; j < per_wave; ++j) {
        RawTile<K2> cur[NT];
#pragma unroll
        for (int t = 0; t < NT; ++t) cur[t] = pf[t];
        if (j + 1 < per_wave) {
            const uint32_t* np = strip + (long long)(j + 1) * a.stride_k;
#pragma unroll
            for (int t = 0; t < NT; ++t) pf[t].fetch(np + t * TW, lane);
        }
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            uint32_t p[4];
            cur[t].decode(lane, p);
#pragma unroll
            for (int r = 0; r < RT; ++r) {
                const int xoff = (r < M) ? (r * k_u32 + (kt_base + j) * 8 + t4) : 0;
                const uint32_t xlo = (r < M) ? xh32[xoff] : 0u;
                const uint32_t xhi = (r < M) ? xh32[xoff + 4] : 0u;
                acc0[t][r] = dot2(p[0], xlo, acc0[t][r]);
                acc0[t][r] = dot2(p[1], xhi, acc0[t][r]);
                acc1[t][r] = dot2(p[2], xlo, acc1[t][r]);
                acc1[t][r] = dot2(p[3], xhi, acc1[t][r]);
            }
        }
    }

    const int col = nb * 128 + 4 * lane;
    const int c0 = lane >> 2;
    const bool write_z = (eff_sk > 1);
    constexpr int HP_N = (RT <= 8) ? 1 : 2;
    constexpr int HP_SPAN = (RT < 8) ? RT : 8;
#pragma unroll
    for (int hp = 0; hp < HP_N; ++hp) {
        const int rlo = 8 * hp;
        if (rlo >= M) break;
        const int rn = min(M - rlo, HP_SPAN);
#pragma unroll
        for (int t = 0; t < NT; ++t)
#pragma unroll
            for (int i = 0; i < HP_SPAN; ++i) k_reduce4(acc0[t][rlo + i], acc1[t][rlo + i]);
        __syncthreads();
        if ((lane & 3) == 0) {
#pragma unroll
            for (int t = 0; t < NT; ++t)
#pragma unroll
                for (int i = 0; i < HP_SPAN; ++i) {
                    if (i < rn) {
                        const int col_in = (t0 + t) * 16 + c0;
                        red[wk][i][col_in] = acc0[t][rlo + i];
                        red[wk][i][col_in + 8] = acc1[t][rlo + i];
                    }
                }
        }
        __syncthreads();
        for (int r = wave; r < rn; r += NW) {
            const float4 u0 = *reinterpret_cast<const float4*>(&red[0][r][4 * lane]);
            const float4 u1 = *reinterpret_cast<const float4*>(&red[1][r][4 * lane]);
            float v[4] = {u0.x + u1.x, u0.y + u1.y, u0.z + u1.z, u0.w + u1.w};
            if (write_z) {
                const long long dst = ((long long)split * M + rlo + r) * a.N + col;
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    __scoped_atomic_store_n(a.z + dst + j, v[j], __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
            } else {
                fwht128(v, lane);
                const long long row = (long long)(rlo + r) * a.N + col;
#pragma unroll
                for (int j = 0; j < 4; ++j) store(a.y, a.y_kind, row + j, v[j] * kHadScale * __half2float(a.svh[col + j]));
            }
        }
    }
    if (eff_sk == 1) return;

    __syncthreads();
    if ((threadIdx.x & 255) == 0) {
        const unsigned int prev = __scoped_atomic_fetch_add(&a.flags[nb], 1u, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_DEVICE);
        is_last = (static_cast<int>(prev) == eff_sk - 1) ? 1 : 0;
        if (is_last) __scoped_atomic_store_n(&a.flags[nb], 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
    }
    __syncthreads();
    if (!is_last) return;

    for (int r = wave; r < M; r += NW) {
        float v[4] = {0.f, 0.f, 0.f, 0.f};
        // Eight splits' partials are loaded together, then summed in split order.
        for (int s0 = 0; s0 < eff_sk; s0 += 8) {
            float u[8][4];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const long long src = ((long long)min(s0 + i, eff_sk - 1) * M + r) * a.N + col;
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    u[i][j] = __scoped_atomic_load_n(a.z + src + j, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
            }
#pragma unroll
            for (int i = 0; i < 8; ++i)
                if (s0 + i < eff_sk) {
#pragma unroll
                    for (int j = 0; j < 4; ++j) v[j] += u[i][j];
                }
        }
        fwht128(v, lane);
        const long long row = (long long)r * a.N + col;
#pragma unroll
        for (int j = 0; j < 4; ++j) store(a.y, a.y_kind, row + j, v[j] * kHadScale * __half2float(a.svh[col + j]));
    }
}

template <int K2, int NBW>
__device__ __forceinline__ void dense_rot_sk_gnorm_m16_body(const Exl3DenseGnormM16Args a) {
    __shared__ union {
        struct {
            __attribute__((aligned(16))) __half sh_xh[8192];
            __attribute__((aligned(16))) float sh_gn[8 * NBW][128];
        } prep;
        __attribute__((aligned(16))) float red[NBW][2][8][128];
    } sm;
    __shared__ int is_last[NBW];
    if (a.M <= 4) {
        dense_rot_sk_gnorm_m16_tile<K2, 4, NBW>(a, sm.prep.sh_xh, sm.prep.sh_gn, sm.red, is_last);
    } else if (a.M <= 8) {
        dense_rot_sk_gnorm_m16_tile<K2, 8, NBW>(a, sm.prep.sh_xh, sm.prep.sh_gn, sm.red, is_last);
    } else {
        dense_rot_sk_gnorm_m16_tile<K2, 16, NBW>(a, sm.prep.sh_xh, sm.prep.sh_gn, sm.red, is_last);
    }
}

}  // namespace tf_exl3
