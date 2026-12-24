#pragma once

// M=1 EXL3 MoE kernels: 256T WN=2 WK=4 NT=4 gate/up (shared-first, skips top-k when logits==null),
// 128T WN=2 WK=2 NT=4 SK=2 down (shared-first, zero epilogue/fence), and 512T parallel-slot finish+combine.

#include "decode.hpp"
#include "deep_pass.hpp"
#include "dense.hpp"
#include "experts.hpp"

namespace tf_exl3 {

struct Exl3FusedGateUpM1Args {
    const float* logits;
    const void* x;
    const __half* suh_g;
    const __half* suh_u;
    const uint64_t* tp_g;
    const uint64_t* tp_u;
    const int* k2_g;
    const int* k2_u;
    int* pick;
    float* wts;
    float* z_gu;
    const __half* svh_g;
    const __half* svh_u;
    const __half* suh_d;
    __half* xd;
    unsigned int* flags;
    int x_kind;
    int E;
    int top_k;
    int include_shared;
    int K;
    int N;
    int SK;
    int strips;
    float limit;
};

struct Exl3FusedDownM1Args {
    const float* z_gu;
    const __half* svh_g;
    const __half* svh_u;
    const __half* suh_d;
    const uint64_t* tp_d;
    const int* k2_d;
    const __half* svh_d;
    const int* pick;
    const float* wts;
    float* y_out;
    float* z_down;
    unsigned int* flags;
    int I;
    int D;
    int slots;
    int SK_gu;
    int SK_down;
    int strips;
    float limit;
};

struct Exl3DownSk2M1Args {
    const __half* xd;
    const uint64_t* tp_d;
    const int* k2_d;
    const int* pick;
    float* z_down;
    int I;
    int D;
    int slots;
    int strips;
};

// One wave's NT-tile EXL3 dot2 pass from tile t0 over rotated fp16 activations in LDS sh_x32, in two halves:
// start() issues the first K-step's tiles (before the caller stages x, so they land while it rotates), finish() sums.
template <int K2, int NT>
struct NtPass {
    RawTile<K2> pf[NT];
    const uint32_t* strip;
    long long stride_k;

    __device__ __forceinline__ void start(const uint32_t* T, int K, int N, int strips, int nb, int t0, int kt0,
                                          int per_wave, int lane) {
        constexpr int TW = 4 * K2;
        stride_k = strips ? (8LL * TW) : ((long long)(N >> 4) * TW);
        const long long stride_nb = strips ? ((long long)(K >> 4) * 8LL * TW) : (8LL * TW);
        strip = T + (long long)nb * stride_nb + (long long)kt0 * stride_k + (long long)t0 * TW;
        if (per_wave <= 0) return;
#pragma unroll
        for (int t = 0; t < NT; ++t) pf[t].fetch(strip + t * TW, lane);
    }

    __device__ __forceinline__ void finish(int kt0, int kt_lds_start, int per_wave, const uint32_t* sh_x32, int lane,
                                           float (&acc0)[NT], float (&acc1)[NT]);
};

template <int K2, int NT>
__device__ __forceinline__ void NtPass<K2, NT>::finish(int kt0, int kt_lds_start, int per_wave,
                                                       const uint32_t* sh_x32, int lane, float (&acc0)[NT],
                                                       float (&acc1)[NT]) {
    constexpr int TW = 4 * K2;
    const int t4 = lane & 3;
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        acc0[t] = 0.f;
        acc1[t] = 0.f;
    }
    if (per_wave <= 0) return;

    for (int j = 0; j < per_wave; ++j) {
        const int xoff = ((kt0 - kt_lds_start) + j) * 8 + t4;
        const uint32_t xlo = sh_x32[xoff];
        const uint32_t xhi = sh_x32[xoff + 4];
        RawTile<K2> cur[NT];
#pragma unroll
        for (int t = 0; t < NT; ++t) cur[t] = pf[t];
        if (j + 1 < per_wave) {
            const uint32_t* np = strip + (long long)(j + 1) * stride_k;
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
#pragma unroll
    for (int t = 0; t < NT; ++t) k_reduce4(acc0[t], acc1[t]);
}

template <int K2, int NT>
__device__ __forceinline__ void lds_nt_tiles(const uint32_t* T, int K, int N, int strips, int nb, int t0, int kt0,
                                             int kt_lds_start, int per_wave, const uint32_t* sh_x32, int lane,
                                             float (&acc0)[NT], float (&acc1)[NT]) {
    NtPass<K2, NT> pass;
    pass.start(T, K, N, strips, nb, t0, kt0, per_wave, lane);
    pass.finish(kt0, kt_lds_start, per_wave, sh_x32, lane, acc0, acc1);
}

template <int NT>
__device__ __forceinline__ bool lds_nt_dispatch(int k2, const uint32_t* T, int K, int N, int strips, int nb, int t0,
                                                int kt0, int kt_lds_start, int per_wave, const uint32_t* sh_x32,
                                                int lane, float (&acc0)[NT], float (&acc1)[NT]) {
    switch (k2) {
        case 4:
            lds_nt_tiles<4, NT>(T, K, N, strips, nb, t0, kt0, kt_lds_start, per_wave, sh_x32, lane, acc0, acc1);
            return true;
        case 6:
            lds_nt_tiles<6, NT>(T, K, N, strips, nb, t0, kt0, kt_lds_start, per_wave, sh_x32, lane, acc0, acc1);
            return true;
        case 8:
            lds_nt_tiles<8, NT>(T, K, N, strips, nb, t0, kt0, kt_lds_start, per_wave, sh_x32, lane, acc0, acc1);
            return true;
        case 10:
            lds_nt_tiles<10, NT>(T, K, N, strips, nb, t0, kt0, kt_lds_start, per_wave, sh_x32, lane, acc0, acc1);
            return true;
        case 12:
            lds_nt_tiles<12, NT>(T, K, N, strips, nb, t0, kt0, kt_lds_start, per_wave, sh_x32, lane, acc0, acc1);
            return true;
        case 16:
            lds_nt_tiles<16, NT>(T, K, N, strips, nb, t0, kt0, kt_lds_start, per_wave, sh_x32, lane, acc0, acc1);
            return true;
        default:
            return false;
    }
}

// Fast-path NT=4 dispatch: inline k2=8 (4bpw routed) & k2=12 (6bpw shared) to stay <=52 VGPRs; rare widths use 2x NT=2.
__device__ __forceinline__ bool lds_nt_dispatch_fast4(int k2, const uint32_t* T, int K, int N, int strips, int nb,
                                                      int t0, int kt0, int kt_lds_start, int per_wave,
                                                      const uint32_t* sh_x32, int lane, float (&acc0)[4],
                                                      float (&acc1)[4]) {
    if (k2 == 8) {
        lds_nt_tiles<8, 4>(T, K, N, strips, nb, t0, kt0, kt_lds_start, per_wave, sh_x32, lane, acc0, acc1);
        return true;
    }
    if (k2 == 12) {
        lds_nt_tiles<12, 4>(T, K, N, strips, nb, t0, kt0, kt_lds_start, per_wave, sh_x32, lane, acc0, acc1);
        return true;
    }
    float p0[2], p1[2], q0[2], q1[2];
    if (!lds_nt_dispatch<2>(k2, T, K, N, strips, nb, t0, kt0, kt_lds_start, per_wave, sh_x32, lane, p0, p1))
        return false;
    lds_nt_dispatch<2>(k2, T, K, N, strips, nb, t0 + 2, kt0, kt_lds_start, per_wave, sh_x32, lane, q0, q1);
    acc0[0] = p0[0];
    acc0[1] = p0[1];
    acc0[2] = q0[0];
    acc0[3] = q0[1];
    acc1[0] = p1[0];
    acc1[1] = p1[1];
    acc1[2] = q1[0];
    acc1[3] = q1[1];
    return true;
}

// Launch 1 (M=1, 256T, WN=2 WK=4 NT=4): 1-wave register top-k (~0.15us) + shared-first + rot_in(LDS) + gate/up EXL3.
__device__ __forceinline__ void moe_gateup_fused_m1_body(const Exl3FusedGateUpM1Args a) {
    const int slots = a.top_k + a.include_shared;
    if (static_cast<int>(blockIdx.y) >= slots) return;
    // Schedule the heavier shared expert (slot = top_k, 6 bpw) FIRST to eliminate tail-wave imbalance on 64 CUs.
    const int slot = (slots - 1) - static_cast<int>(blockIdx.y);
    const int nb = blockIdx.x;
    const int zz = blockIdx.z, split = zz % a.SK, mat = zz / a.SK;
    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
    const int wn = wave >> 2, wk = wave & 3;
    const int t0 = wn * 4;

    __shared__ int sh_e;
    __shared__ union {
        __attribute__((aligned(16))) __half sh_xh[2048];
        __attribute__((aligned(16))) float red[4][128];
    } sm;

    int e;
    if (a.logits == nullptr) {
        e = a.pick[slot];
    } else {
        const bool is_writer = (nb == 0 && slot == 0 && zz == 0);
        if (slot == a.top_k && a.include_shared && !is_writer) {
            e = a.E;
        } else {
            if (wave == 0) {
                float lv[8];
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int id = lane + j * 32;
                    lv[j] = (id < a.E) ? a.logits[id] : -INFINITY;
                }
                float top = 0.f, total = 0.f;
                float ex[8];
                int picked = a.E;
                const int need = is_writer ? a.top_k : (slot + 1);
                for (int k = 0; k < need; ++k) {
                    float best = -INFINITY;
                    int idx = 0x7fffffff;
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const int id = lane + j * 32;
                        const float v = lv[j];
                        if (v > best || (v == best && id < idx)) {
                            best = v;
                            idx = id;
                        }
                    }
#pragma unroll
                    for (int m = 16; m > 0; m >>= 1) {
                        const float o = __shfl_xor(best, m, 32);
                        const int at = __shfl_xor(idx, m, 32);
                        if (o > best || (o == best && at < idx)) {
                            best = o;
                            idx = at;
                        }
                    }
                    if (k == slot) picked = idx;
                    if (is_writer) {
                        if (k == 0) top = best;
                        const float ev = expf(best - top);
                        total += ev;
                        ex[k] = ev;
                        if (lane == 0) a.pick[k] = idx;
                    }
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        if (lane + j * 32 == idx) lv[j] = -INFINITY;
                    }
                }
                if (lane == 0) {
                    sh_e = (slot == a.top_k && a.include_shared) ? a.E : picked;
                    if (is_writer) {
                        for (int k = 0; k < a.top_k; ++k) a.wts[k] = round_bf16(ex[k] / total);
                        if (a.include_shared) {
                            const float gate = round_bf16(a.logits[a.E]);
                            a.pick[a.top_k] = a.E;
                            a.wts[a.top_k] = round_bf16(1.f / (1.f + expf(-gate)));
                        }
                    }
                }
            }
            lds_barrier();
            e = sh_e;
        }
    }

    const int k_slice = a.K / a.SK;
    const int k_start = split * k_slice;
    const int n_blks = k_slice >> 7;
    const __half* suh_base = (mat ? a.suh_u : a.suh_g) + (long long)e * a.K + k_start;
    const uint32_t* T = reinterpret_cast<const uint32_t*>(mat ? a.tp_u[e] : a.tp_g[e]);
    const int k2 = mat ? a.k2_u[e] : a.k2_g[e];
    int kt0, per_wave;
    split_wave_k(a.K >> 4, a.SK, split, 4, wk, kt0, per_wave);
    const uint32_t* sh_x32 = reinterpret_cast<const uint32_t*>(sm.sh_xh);
    auto stage = [&]() {
        for (int blk = wave; blk < n_blks; blk += 8) {
            const int off = blk * 128 + 4 * lane;
            float vx[4], vs[4], v[4], o[4];
            load4_x(a.x, a.x_kind, k_start + off, vx);
            load4_h(suh_base, off, vs);
#pragma unroll
            for (int j = 0; j < 4; ++j) v[j] = vx[j] * vs[j];
            fwht128(v, lane);
#pragma unroll
            for (int j = 0; j < 4; ++j) o[j] = v[j] * kHadScale;
            store4_h(sm.sh_xh, off, o);
        }
        lds_barrier();
    };
    float acc0[4], acc1[4];
    if (k2 == 8) {
        NtPass<8, 4> pass;
        pass.start(T, a.K, a.N, a.strips, nb, t0, kt0, per_wave, lane);
        stage();
        pass.finish(kt0, k_start >> 4, per_wave, sh_x32, lane, acc0, acc1);
    } else if (k2 == 12) {
        NtPass<12, 4> pass;
        pass.start(T, a.K, a.N, a.strips, nb, t0, kt0, per_wave, lane);
        stage();
        pass.finish(kt0, k_start >> 4, per_wave, sh_x32, lane, acc0, acc1);
    } else if (k2 == 10 || k2 == 16) {
        const int kt_lds = kt0 - (k_start >> 4);
        auto xs = [&](int j, uint32_t& xlo, uint32_t& xhi) {
            const int xoff = (kt_lds + j) * 8 + (lane & 3);
            xlo = sh_x32[xoff];
            xhi = sh_x32[xoff + 4];
        };
        if (k2 == 10)
            deep_nt4<10, 2>(T, a.K, a.N, a.strips, nb, t0, kt0, per_wave, lane, stage, xs, acc0, acc1);
        else
            deep_nt4<16, 2>(T, a.K, a.N, a.strips, nb, t0, kt0, per_wave, lane, stage, xs, acc0, acc1);
    } else {
        stage();
        if (!lds_nt_dispatch_fast4(k2, T, a.K, a.N, a.strips, nb, t0, kt0, k_start >> 4, per_wave, sh_x32, lane, acc0,
                                   acc1))
            return;
    }
    lds_barrier();

    if ((lane & 3) == 0) {
        const int c0 = lane >> 2;
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            sm.red[wk][(t0 + t) * 16 + c0] = acc0[t];
            sm.red[wk][(t0 + t) * 16 + c0 + 8] = acc1[t];
        }
    }
    lds_barrier();
    if (wave != 0) return;
    const float4 u0 = *reinterpret_cast<const float4*>(&sm.red[0][4 * lane]);
    const float4 u1 = *reinterpret_cast<const float4*>(&sm.red[1][4 * lane]);
    const float4 u2 = *reinterpret_cast<const float4*>(&sm.red[2][4 * lane]);
    const float4 u3 = *reinterpret_cast<const float4*>(&sm.red[3][4 * lane]);
    const long long dst = ((long long)(mat * a.SK + split) * slots + slot) * a.N + nb * 128 + 4 * lane;
    *reinterpret_cast<float4*>(a.z_gu + dst) =
        make_float4((u0.x + u1.x) + (u2.x + u3.x), (u0.y + u1.y) + (u2.y + u3.y), (u0.z + u1.z) + (u2.z + u3.z),
                    (u0.w + u1.w) + (u2.w + u3.w));
    if (a.xd == nullptr || a.flags == nullptr) return;
    __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
    int is_ep_last = 0;
    const int fidx = slot * static_cast<int>(gridDim.x) + nb;
    if (lane == 0) {
        const unsigned int prev = __scoped_atomic_fetch_add(&a.flags[fidx], 1u, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_DEVICE);
        is_ep_last = (static_cast<int>(prev) == a.SK * 2 - 1) ? 1 : 0;
        if (is_ep_last) __scoped_atomic_store_n(&a.flags[fidx], 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
    }
    is_ep_last = __shfl(is_ep_last, 0, 32);
    if (!is_ep_last) return;
    __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE);
    const int n = nb * 128 + 4 * lane;
    float gv[4] = {0.f, 0.f, 0.f, 0.f};
    float uv[4] = {0.f, 0.f, 0.f, 0.f};
    for (int s = 0; s < a.SK; ++s) {
        const float4 g4 = *reinterpret_cast<const float4*>(a.z_gu + ((long long)s * slots + slot) * a.N + n);
        const float4 u4 = *reinterpret_cast<const float4*>(a.z_gu + ((long long)(a.SK + s) * slots + slot) * a.N + n);
        gv[0] += g4.x;
        gv[1] += g4.y;
        gv[2] += g4.z;
        gv[3] += g4.w;
        uv[0] += u4.x;
        uv[1] += u4.y;
        uv[2] += u4.z;
        uv[3] += u4.w;
    }
    fwht128(gv, lane);
    fwht128(uv, lane);
    float sg[4], su[4], sd[4], v[4], out[4];
    load4_h(a.svh_g + (long long)e * a.N, n, sg);
    load4_h(a.svh_u + (long long)e * a.N, n, su);
    load4_h(a.suh_d + (long long)e * a.N, n, sd);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float g = gv[j] * kHadScale * sg[j];
        float uu = uv[j] * kHadScale * su[j];
        if (a.limit > 0.f) {
            g = (g < a.limit || g != g) ? g : a.limit;
            if (uu == uu) uu = fminf(fmaxf(uu, -a.limit), a.limit);
        }
        v[j] = __half2float(__float2half_rn((g / (1.f + expf(-g))) * uu)) * sd[j];
    }
    fwht128(v, lane);
#pragma unroll
    for (int j = 0; j < 4; ++j) out[j] = v[j] * kHadScale;
    store4_h(a.xd + (long long)slot * a.N, n, out);
}

// Legacy fused M=1 down (128T, SK=1): SwiGLU + rot_d(LDS) + down EXL3 + fwht128 + svh_d * wts.
__device__ __forceinline__ void moe_down_fused_m1_body(const Exl3FusedDownM1Args a) {
    if (static_cast<int>(blockIdx.y) >= a.slots) return;
    const int slot = (a.slots - 1) - static_cast<int>(blockIdx.y);
    const int nb = blockIdx.x;
    const int e = a.pick[slot];
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;

    __shared__ union {
        __attribute__((aligned(16))) __half sh_xd[1024];
        __attribute__((aligned(16))) float red[4][128];
    } sm;

    const int n_blks = a.I >> 7;
    for (int blk = wave; blk < n_blks; blk += 4) {
        const int n = blk * 128 + 4 * lane;
        float gv[4] = {0.f, 0.f, 0.f, 0.f};
        float uv[4] = {0.f, 0.f, 0.f, 0.f};
        for (int s = 0; s < a.SK_gu; ++s) {
            const float4 g4 = *reinterpret_cast<const float4*>(a.z_gu + ((long long)s * a.slots + slot) * a.I + n);
            const float4 u4 =
                *reinterpret_cast<const float4*>(a.z_gu + ((long long)(a.SK_gu + s) * a.slots + slot) * a.I + n);
            gv[0] += g4.x;
            gv[1] += g4.y;
            gv[2] += g4.z;
            gv[3] += g4.w;
            uv[0] += u4.x;
            uv[1] += u4.y;
            uv[2] += u4.z;
            uv[3] += u4.w;
        }
        fwht128(gv, lane);
        fwht128(uv, lane);
        const long long eo = (long long)e * a.I + n;
        float v[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float g = gv[j] * kHadScale * __half2float(a.svh_g[eo + j]);
            float uu = uv[j] * kHadScale * __half2float(a.svh_u[eo + j]);
            if (a.limit > 0.f) {
                g = (g < a.limit || g != g) ? g : a.limit;
                if (uu == uu) uu = fminf(fmaxf(uu, -a.limit), a.limit);
            }
            const float act = __half2float(__float2half_rn((g / (1.f + expf(-g))) * uu));
            v[j] = act * __half2float(a.suh_d[eo + j]);
        }
        fwht128(v, lane);
#pragma unroll
        for (int j = 0; j < 4; ++j) sm.sh_xd[n + j] = __float2half_rn(opaque(v[j] * kHadScale));
    }
    __syncthreads();

    const uint32_t* T = reinterpret_cast<const uint32_t*>(a.tp_d[e]);
    const int k2 = a.k2_d[e];
    const int col = nb * 128 + 4 * lane;
    int kt0, per_wave;
    split_wave_k(a.I >> 4, 1, 0, 4, wave, kt0, per_wave);

    float p0[4], p1[4], q0[4], q1[4];
    if (!lds_nt_dispatch<4>(k2, T, a.I, a.D, a.strips, nb, 0, kt0, 0, per_wave,
                            reinterpret_cast<const uint32_t*>(sm.sh_xd), lane, p0, p1))
        return;
    lds_nt_dispatch<4>(k2, T, a.I, a.D, a.strips, nb, 4, kt0, 0, per_wave,
                       reinterpret_cast<const uint32_t*>(sm.sh_xd), lane, q0, q1);
    __syncthreads();
    if ((lane & 3) == 0) {
        const int c0 = lane >> 2;
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            sm.red[wave][t * 16 + c0] = p0[t];
            sm.red[wave][t * 16 + c0 + 8] = p1[t];
            sm.red[wave][(4 + t) * 16 + c0] = q0[t];
            sm.red[wave][(4 + t) * 16 + c0 + 8] = q1[t];
        }
    }
    __syncthreads();
    if (wave == 0) {
        const float4 u0 = *reinterpret_cast<const float4*>(&sm.red[0][4 * lane]);
        const float4 u1 = *reinterpret_cast<const float4*>(&sm.red[1][4 * lane]);
        const float4 u2 = *reinterpret_cast<const float4*>(&sm.red[2][4 * lane]);
        const float4 u3 = *reinterpret_cast<const float4*>(&sm.red[3][4 * lane]);
        float v[4] = {(u0.x + u1.x) + (u2.x + u3.x), (u0.y + u1.y) + (u2.y + u3.y),
                      (u0.z + u1.z) + (u2.z + u3.z), (u0.w + u1.w) + (u2.w + u3.w)};
        fwht128(v, lane);
        const __half* svh = a.svh_d + (long long)e * a.D + col;
        const float wt = a.wts ? a.wts[slot] : 1.f;
        const long long out_off = (long long)slot * a.D + col;
#pragma unroll
        for (int j = 0; j < 4; ++j) a.y_out[out_off + j] = (v[j] * kHadScale * __half2float(svh[j])) * wt;
    }
}

// Fast M=1 SK=2 down EXL3 (128T, WN=2 WK=2 NT=4, 1 KiB LDS, shared-first 288 WGs): reads L2-hot xd, zero fence/atomics.
__device__ __forceinline__ void moe_down_sk2_m1_body(const Exl3DownSk2M1Args a) {
    if (static_cast<int>(blockIdx.y) >= a.slots) return;
    const int slot = (a.slots - 1) - static_cast<int>(blockIdx.y);
    const int nb = blockIdx.x;
    const int split = blockIdx.z;
    const int e = a.pick[slot];
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int wn = wave >> 1, wk = wave & 1;
    const int t0 = wn * 4;

    const uint32_t* T = reinterpret_cast<const uint32_t*>(a.tp_d[e]);
    const int k2 = a.k2_d[e];
    const uint32_t* x32 = reinterpret_cast<const uint32_t*>(a.xd + (long long)slot * a.I);
    int kt0, per_wave;
    split_wave_k(a.I >> 4, 2, split, 2, wk, kt0, per_wave);

    float acc0[4], acc1[4];
    if (!lds_nt_dispatch_fast4(k2, T, a.I, a.D, a.strips, nb, t0, kt0, 0, per_wave, x32, lane, acc0, acc1)) return;

    __shared__ __attribute__((aligned(16))) float red[2][128];
    if ((lane & 3) == 0) {
        const int c0 = lane >> 2;
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            red[wk][(t0 + t) * 16 + c0] = acc0[t];
            red[wk][(t0 + t) * 16 + c0 + 8] = acc1[t];
        }
    }
    __syncthreads();
    if (wave == 0) {
        const float4 u0 = *reinterpret_cast<const float4*>(&red[0][4 * lane]);
        const float4 u1 = *reinterpret_cast<const float4*>(&red[1][4 * lane]);
        const int col = nb * 128 + 4 * lane;
        const long long dst = ((long long)split * a.slots + slot) * a.D + col;
        *reinterpret_cast<float4*>(a.z_down + dst) = make_float4(u0.x + u1.x, u0.y + u1.y, u0.z + u1.z, u0.w + u1.w);
    }
}

// Parallel-slot M=1 down finish + combine (512T, 16 WGs): SK-sum + fwht128 + svh_d per slot, then ascending slot combine.
__device__ __forceinline__ void moe_finish_combine_m1_body(const float* z_down, const __half* svh_d, const int* pick,
                                                           const float* wts, void* out, int y_kind, int D, int slots,
                                                           int sk_down) {
    const int nb = blockIdx.x;
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int col = nb * 128 + 4 * lane;
    __shared__ __attribute__((aligned(16))) float sh[16][128];
    if (wave < slots) {
        const int e = pick[wave];
        float v[4] = {0.f, 0.f, 0.f, 0.f};
        for (int s = 0; s < sk_down; ++s) {
            const float4 q = *reinterpret_cast<const float4*>(z_down + ((long long)s * slots + wave) * D + col);
            v[0] += q.x;
            v[1] += q.y;
            v[2] += q.z;
            v[3] += q.w;
        }
        fwht128(v, lane);
        const __half* svh = svh_d + (long long)e * D + col;
#pragma unroll
        for (int j = 0; j < 4; ++j) sh[wave][4 * lane + j] = v[j] * kHadScale * __half2float(svh[j]);
    }
    __syncthreads();
    if (wave == 0) {
        float acc[4] = {0.f, 0.f, 0.f, 0.f};
        for (int s = 0; s < slots; ++s) {
            const float w = wts[s];
            const float4 q = *reinterpret_cast<const float4*>(&sh[s][4 * lane]);
            acc[0] += q.x * w;
            acc[1] += q.y * w;
            acc[2] += q.z * w;
            acc[3] += q.w * w;
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) store(out, y_kind, col + j, acc[j]);
    }
}

}  // namespace tf_exl3
