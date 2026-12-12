#pragma once

// Fused M=1 SK=2 MoE down + Last-Split finish_combine (128T, WN=2 WK=2 NT=4, shared-first, b128 Quad8/Pair12 loads).
#include "experts_m1.hpp"

namespace tf_exl3 {

struct Exl3DownSk2CombineM1Args {
    const __half* xd;
    const uint64_t* tp_d;
    const int* k2_d;
    const __half* svh_d;
    const int* pick;
    const float* wts;
    float* z_down;
    unsigned int* flags;
    void* out;
    int y_kind;
    int I;
    int D;
    int slots;
    int strips;
};

__device__ __forceinline__ u32x4 m5_quad8_fetch(const uint32_t* base, int lane) {
    return __builtin_nontemporal_load(gl(reinterpret_cast<const u32x4*>(base + 4 * lane)));
}

__device__ __forceinline__ void m5_quad8_decode_acc(u32x4 q, uint32_t* wave_ws, int lane, uint32_t xlo, uint32_t xhi,
                                                    float (&acc0)[4], float (&acc1)[4]) {
    *reinterpret_cast<u32x4*>(wave_ws + 4 * lane) = q;
    const int lprev = (lane + 31) & 31;
#pragma unroll
    for (int t = 0; t < 4; ++t) {
        const uint32_t w1 = wave_ws[t * 32 + lane];
        const uint32_t w0 = wave_ws[t * 32 + lprev];
        acc0[t] = dot2(decode_pair<4>(__builtin_amdgcn_alignbit(w0, w1, 12)), xlo, acc0[t]);
        acc0[t] = dot2(decode_pair<4>(__builtin_amdgcn_alignbit(w0, w1, 4)), xhi, acc0[t]);
        acc1[t] = dot2(decode_pair<4>(w1 << 4), xlo, acc1[t]);
        acc1[t] = dot2(decode_pair<4>(w1 << 12), xhi, acc1[t]);
    }
}

__device__ __forceinline__ void m5_quad12_decode_acc(const Pair12Map& pm, u32x4 q0, u32x4 q1, uint32_t xlo,
                                                     uint32_t xhi, float (&acc0)[4], float (&acc1)[4]) {
    uint32_t p[4];
    pm.decode<0>(q0, p);
    acc0[0] = dot2(p[0], xlo, acc0[0]);
    acc0[0] = dot2(p[1], xhi, acc0[0]);
    acc1[0] = dot2(p[2], xlo, acc1[0]);
    acc1[0] = dot2(p[3], xhi, acc1[0]);
    pm.decode<1>(q0, p);
    acc0[1] = dot2(p[0], xlo, acc0[1]);
    acc0[1] = dot2(p[1], xhi, acc0[1]);
    acc1[1] = dot2(p[2], xlo, acc1[1]);
    acc1[1] = dot2(p[3], xhi, acc1[1]);
    pm.decode<0>(q1, p);
    acc0[2] = dot2(p[0], xlo, acc0[2]);
    acc0[2] = dot2(p[1], xhi, acc0[2]);
    acc1[2] = dot2(p[2], xlo, acc1[2]);
    acc1[2] = dot2(p[3], xhi, acc1[2]);
    pm.decode<1>(q1, p);
    acc0[3] = dot2(p[0], xlo, acc0[3]);
    acc0[3] = dot2(p[1], xhi, acc0[3]);
    acc1[3] = dot2(p[2], xlo, acc1[3]);
    acc1[3] = dot2(p[3], xhi, acc1[3]);
}

__device__ __forceinline__ void moe_down_sk2_combine_m1_body(const Exl3DownSk2CombineM1Args a) {
    if (static_cast<int>(blockIdx.y) >= a.slots) return;
    const int slot = (a.slots - 1) - static_cast<int>(blockIdx.y);
    const int nb = blockIdx.x;
    const int split = blockIdx.z;
    const int e = a.pick[slot];
    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
    const int wn = wave >> 1, wk = wave & 1;
    const int t0 = wn * 4, t4 = lane & 3;

    const uint32_t* T = reinterpret_cast<const uint32_t*>(a.tp_d[e]);
    const int k2 = a.k2_d[e];
    const uint32_t* x32 = reinterpret_cast<const uint32_t*>(a.xd + (long long)slot * a.I);
    int kt0, per_wave;
    split_wave_k(a.I >> 4, 2, split, 2, wk, kt0, per_wave);

    __shared__ union {
        __attribute__((aligned(16))) float red[2][128];
        __attribute__((aligned(16))) float sh_slot[4][128];
        __attribute__((aligned(16))) uint32_t tile_ws[4][128];
    } sm;

    float acc0[4] = {0.f, 0.f, 0.f, 0.f};
    float acc1[4] = {0.f, 0.f, 0.f, 0.f};
    if (k2 == 8) {
        constexpr int TW = 32;
        const long long stride_k = a.strips ? (8LL * TW) : ((long long)(a.D >> 4) * TW);
        const long long stride_nb = a.strips ? ((long long)(a.I >> 4) * 8LL * TW) : (8LL * TW);
        const uint32_t* strip = T + (long long)nb * stride_nb + (long long)kt0 * stride_k + (long long)t0 * TW;
        u32x4 pf = (per_wave > 0) ? m5_quad8_fetch(strip, lane) : u32x4{0u, 0u, 0u, 0u};
        for (int j = 0; j < per_wave; ++j) {
            const int xoff = (kt0 + j) * 8 + t4;
            const uint32_t xlo = x32[xoff], xhi = x32[xoff + 4];
            const u32x4 cur = pf;
            if (j + 1 < per_wave) pf = m5_quad8_fetch(strip + (long long)(j + 1) * stride_k, lane);
            m5_quad8_decode_acc(cur, sm.tile_ws[wave], lane, xlo, xhi, acc0, acc1);
        }
#pragma unroll
        for (int t = 0; t < 4; ++t) k_reduce4(acc0[t], acc1[t]);
    } else if (k2 == 12) {
        constexpr int TW = 48;
        const long long stride_k = a.strips ? (8LL * TW) : ((long long)(a.D >> 4) * TW);
        const long long stride_nb = a.strips ? ((long long)(a.I >> 4) * 8LL * TW) : (8LL * TW);
        const uint32_t* strip = T + (long long)nb * stride_nb + (long long)kt0 * stride_k + (long long)t0 * TW;
        const Pair12Map pm(lane);
        u32x4 q0, q1;
        if (per_wave > 0) {
            q0 = pm.fetch(strip);
            q1 = pm.fetch(strip + 2 * TW);
        }
        for (int j = 0; j < per_wave; ++j) {
            const int xoff = (kt0 + j) * 8 + t4;
            const uint32_t xlo = x32[xoff], xhi = x32[xoff + 4];
            const u32x4 c0 = q0, c1 = q1;
            if (j + 1 < per_wave) {
                const uint32_t* np = strip + (long long)(j + 1) * stride_k;
                q0 = pm.fetch(np);
                q1 = pm.fetch(np + 2 * TW);
            }
            m5_quad12_decode_acc(pm, c0, c1, xlo, xhi, acc0, acc1);
        }
#pragma unroll
        for (int t = 0; t < 4; ++t) k_reduce4(acc0[t], acc1[t]);
    } else if (k2 == 10 || k2 == 16) {
        auto xs = [&](int j, uint32_t& xlo, uint32_t& xhi) {
            const int xoff = (kt0 + j) * 8 + t4;
            xlo = x32[xoff];
            xhi = x32[xoff + 4];
        };
        auto none = [] {};
        if (k2 == 10)
            deep_nt4<10, 2>(T, a.I, a.D, a.strips, nb, t0, kt0, per_wave, lane, none, xs, acc0, acc1);
        else
            deep_nt4<16, 2>(T, a.I, a.D, a.strips, nb, t0, kt0, per_wave, lane, none, xs, acc0, acc1);
    } else {
        if (!lds_nt_dispatch_fast4(k2, T, a.I, a.D, a.strips, nb, t0, kt0, 0, per_wave, x32, lane, acc0, acc1)) return;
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

    const int col = nb * 128 + 4 * lane;
    __shared__ int is_last;
    if (wave == 0) {
        const float4 u0 = *reinterpret_cast<const float4*>(&sm.red[0][4 * lane]);
        const float4 u1 = *reinterpret_cast<const float4*>(&sm.red[1][4 * lane]);
        const long long dst = ((long long)split * a.slots + slot) * a.D + col;
        *reinterpret_cast<float4*>(a.z_down + dst) = make_float4(u0.x + u1.x, u0.y + u1.y, u0.z + u1.z, u0.w + u1.w);
        __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
        if (lane == 0) {
            const unsigned int prev = __scoped_atomic_fetch_add(&a.flags[nb], 1u, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_DEVICE);
            is_last = (static_cast<int>(prev) == a.slots * 2 - 1) ? 1 : 0;
            if (is_last) __scoped_atomic_store_n(&a.flags[nb], 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
        }
    }
    lds_barrier();
    if (!is_last) return;
    __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE);

    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    for (int s0 = 0; s0 < a.slots; s0 += 4) {
        const int sl = s0 + wave;
        if (sl < a.slots) {
            const int se = a.pick[sl];
            const float4 p0 = *reinterpret_cast<const float4*>(a.z_down + (long long)sl * a.D + col);
            const float4 p1 = *reinterpret_cast<const float4*>(a.z_down + ((long long)a.slots + sl) * a.D + col);
            float v[4] = {p0.x + p1.x, p0.y + p1.y, p0.z + p1.z, p0.w + p1.w};
            fwht128(v, lane);
            float sv[4];
            load4_h(a.svh_d + (long long)se * a.D, col, sv);
#pragma unroll
            for (int j = 0; j < 4; ++j) sm.sh_slot[wave][4 * lane + j] = v[j] * kHadScale * sv[j];
        }
        lds_barrier();
        if (wave == 0) {
            const int cnt = min(4, a.slots - s0);
            for (int k = 0; k < cnt; ++k) {
                const float w = a.wts[s0 + k];
                const float4 q = *reinterpret_cast<const float4*>(&sm.sh_slot[k][4 * lane]);
                acc[0] += q.x * w;
                acc[1] += q.y * w;
                acc[2] += q.z * w;
                acc[3] += q.w * w;
            }
        }
        lds_barrier();
    }
    if (wave == 0) store4_y(a.out, a.y_kind, col, acc);
}

}  // namespace tf_exl3
