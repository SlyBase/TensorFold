#pragma once

// Fused HC norm + gates + mix + 68-WG gfx12 BF16 WMMA MoE router (17 expert-tiles x 4 K-splits) +
// router_select_group_fast in ONE launch (M=1..16, E<=257). Per-quarter HC_MIX_DONE, zero x/w LDS staging,
// 4 WMMA instructions/wave, deterministic (ks0+ks1)+(ks2+ks3) order, 100% batch-invariant M=1==M=16.

#include "plain_hc_wmma_i8.hpp"
#include "router16.hpp"

namespace tf_exl3 {

constexpr int HC_RT_TILE = 17;   // [17..33]
constexpr int HC_MIX_DONE = 34;  // [34..37] per quarter
constexpr int HC_MIX_PAST = 38;  // [38..41] per quarter

struct HcNormGatesMixRouterWmmaArgs {
    HcGatesMixWmmaArgs<HcNormGatesWmmaArgs> hc;
    const void* router_rows;
    float* router_logits;
    int* router_pick;
    float* router_wts;
    int* router_uids;
    int* router_ucount;
    int* router_members;
    unsigned int* router_flag;
    int* router_xitems;
    int router_e;
    int router_top_k;
    int router_chunk;
    int router_row_kind;  // must be 2 (bf16)
};

#if TF_DEVICE_WMMA_GFX12

template <int MAX_R = 16>
union HcRouterSmT {
    HcGatesWmmaSmT<MAX_R> g;
    HcMixWmmaSm<4, 256, MAX_R> m;
    __attribute__((aligned(16))) float r_red[8][MAX_R][16];
    RouterSelectSm<5> sel;
    int is_last;
};
using HcRouterSm = HcRouterSmT<16>;

template <int MAX_R = 16>
__device__ __forceinline__ void hc_router_bf16_tail(const HcNormGatesMixRouterWmmaArgs& a, HcRouterSmT<MAX_R>& sm, int bx,
                                                    unsigned int* flags, int n_tiles) {
    const int tid = threadIdx.x, lane = tid & 31, wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int cl = lane & 15, rh = lane >> 4;
    const int M = a.hc.gates.rows;
    const int E = a.router_e;
    constexpr int D = 2048;

    if (bx < 64) {
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
        lds_barrier();
        if (tid == 0) __scoped_atomic_fetch_add(flags + HC_MIX_DONE + (bx >> 4), 1u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
    }

    const int tile = bx >> 2;
    const int ks = bx & 3;
    if (tile >= n_tiles) return;
    const int e_col = tile * 16 + cl;
    const bool e_live = (e_col < E);
    const int k_w = ks * 512 + wave * 64;
    const uint16_t* wb =
        static_cast<const uint16_t*>(a.router_rows) + static_cast<long long>(e_live ? e_col : 0) * D + k_w + 8 * rh;
    u32x4 pf[4];
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        pf[s] = e_live ? __builtin_nontemporal_load(gl(reinterpret_cast<const u32x4*>(wb + s * 16)))
                       : u32x4{0u, 0u, 0u, 0u};
    }

    if (tid == 0) {
        while (__scoped_atomic_load_n(flags + HC_MIX_DONE + ks, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE) < 16u)
            __builtin_amdgcn_s_sleep(1);
        if (__scoped_atomic_fetch_add(flags + HC_MIX_PAST + ks, 1u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE) ==
            static_cast<unsigned>(n_tiles - 1)) {
            __scoped_atomic_store_n(flags + HC_MIX_DONE + ks, 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
            __scoped_atomic_store_n(flags + HC_MIX_PAST + ks, 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
        }
    }
    lds_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");

    const bool m_live = (cl < M);
    const uint16_t* xb =
        static_cast<const uint16_t*>(a.hc.mixed) + static_cast<long long>(m_live ? cl : 0) * D + k_w + 8 * rh;
    const hc_bf16x8 zero8 = {};
    hc_f32x8 acc = hc_f32x8{};
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        const hc_bf16x8 xa = m_live ? *gl(reinterpret_cast<const hc_bf16x8*>(xb + s * 16)) : zero8;
        acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(xa, __builtin_bit_cast(hc_bf16x8, pf[s]), acc);
    }

#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int r = 8 * rh + i;
        if (r < M && e_live) sm.r_red[wave][r][cl] = acc[i];
    }
    lds_barrier();

    float* part = reinterpret_cast<float*>(static_cast<uint8_t*>(a.hc.gates.work) + 512);
    const int rr = tid >> 4, cc = tid & 15;
    if (rr < M && tile * 16 + cc < E) {
        const float sum = ((sm.r_red[0][rr][cc] + sm.r_red[1][rr][cc]) + (sm.r_red[2][rr][cc] + sm.r_red[3][rr][cc])) +
                          ((sm.r_red[4][rr][cc] + sm.r_red[5][rr][cc]) + (sm.r_red[6][rr][cc] + sm.r_red[7][rr][cc]));
        part[((tile * 4 + ks) * MAX_R + rr) * 16 + cc] = sum;
    }
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    lds_barrier();
    if (tid == 0) {
        const unsigned int prev =
            __scoped_atomic_fetch_add(flags + HC_RT_TILE + tile, 1u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
        sm.is_last = (prev == 3u) ? 1 : 0;
        if (sm.is_last) __scoped_atomic_store_n(flags + HC_RT_TILE + tile, 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
    }
    lds_barrier();
    const int tile_last = sm.is_last;
    lds_barrier();
    if (!tile_last) return;
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");

    if (rr < M && tile * 16 + cc < E) {
        const float v = (part[((tile * 4 + 0) * MAX_R + rr) * 16 + cc] + part[((tile * 4 + 1) * MAX_R + rr) * 16 + cc]) +
                        (part[((tile * 4 + 2) * MAX_R + rr) * 16 + cc] + part[((tile * 4 + 3) * MAX_R + rr) * 16 + cc]);
        __scoped_atomic_store_n(a.router_logits + static_cast<long long>(rr) * E + tile * 16 + cc, v,
                                __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
    }

    if (a.router_pick == nullptr) return;
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    lds_barrier();
    if (tid == 0) {
        const unsigned int prev = __scoped_atomic_fetch_add(a.router_flag, 1u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
        const int last = (prev == static_cast<unsigned>(n_tiles - 1)) ? 1 : 0;
        sm.is_last = last;
        if (last) __scoped_atomic_store_n(a.router_flag, 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
    }
    lds_barrier();
    const int last = sm.is_last;
    lds_barrier();
    if (!last) return;
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
    router_select_group_fast<256, 5>(sm.sel, a.router_logits, a.router_pick, a.router_wts, a.router_uids,
                                     a.router_ucount, a.router_members, M, E - 1, a.router_top_k, 1, M,
                                     a.router_xitems, a.router_chunk);
}

template <int MAX_R = 16>
__device__ __forceinline__ void hc_norm_gates_mix_router_i8_wmma_exec(const HcNormGatesMixRouterWmmaArgs& a,
                                                                      HcRouterSmT<MAX_R>& sm, int b, int tot_g) {
    constexpr int DIMS = 2048, STREAMS = 4, LOW = 256;
    unsigned int* flags = static_cast<unsigned int*>(a.hc.gates.work);
    const int nt = b / STREAMS, s = b % STREAMS, R = a.hc.gates.rows;
    const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5), lane = threadIdx.x & 31;
    const int col0 = nt * 16, C = min(16, a.hc.gates.n_down - col0), wm_c = lane & 15;
    const int kb_g0 = (s * DIMS + wave * 256) >> 7;
    if (nt < R) {
        hc_norm_one_row<DIMS, STREAMS>(a.hc.gates, sm.g.red[0][0], nt, s);
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
        lds_barrier();
        if (threadIdx.x == 0) __scoped_atomic_fetch_add(flags + HC_NORM_DONE + s, 1u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
    }
    const u32x4* dnw = reinterpret_cast<const u32x4*>(a.hc.gates.dn_q + ((long long)nt * DIMS * STREAMS * 16) +
                                                      (long long)(s * 8 + wave) * 4096);
    const u32x4 pw0 = (nt >= 16) ? u32x4{0u, 0u, 0u, 0u} : __builtin_nontemporal_load(gl(dnw + lane));
    const u32x4 pw1 = (nt >= 16) ? u32x4{0u, 0u, 0u, 0u} : __builtin_nontemporal_load(gl(dnw + 32 + lane));
    const float wsc0 = (wm_c < C) ? a.hc.gates.dn_sc[(long long)(col0 + wm_c) * ((DIMS * STREAMS) >> 7) + kb_g0] : 0.f;
    const float wsc1 = (wm_c < C) ? a.hc.gates.dn_sc[(long long)(col0 + wm_c) * ((DIMS * STREAMS) >> 7) + kb_g0 + 1] : 0.f;
    if (threadIdx.x == 0) {
        while (__scoped_atomic_load_n(flags + HC_NORM_DONE + s, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE) <
               static_cast<unsigned>(R))
            __builtin_amdgcn_s_sleep(1);
        if (__scoped_atomic_fetch_add(flags + HC_NORM_PAST, 1u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE) ==
            static_cast<unsigned>(tot_g - 1)) {
#pragma unroll
            for (int k = 0; k < STREAMS; ++k)
                __scoped_atomic_store_n(flags + HC_NORM_DONE + k, 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
            __scoped_atomic_store_n(flags + HC_NORM_PAST, 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
        }
    }
    lds_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
    HcGatesWmmaArgs ga{a.hc.gates.x_out, a.hc.gates.dn_q, a.hc.gates.dn_sc, a.hc.gates.act,
                       a.hc.gates.inj_out, a.hc.gates.work, a.hc.gates.rows, a.hc.gates.n_down};
    hc_gates_i8_wmma_body<DIMS, STREAMS, LOW, false, HcGatesWmmaArgs, true, MAX_R>(ga, sm.g, nt, s, 0, flags + HC_GM_DONE,
                                                                                   pw0, pw1, wsc0, wsc1);
    const int n_tiles = (a.router_e + 15) >> 4;
    const int n_wait = max(64, 4 * n_tiles);
    if (b >= n_wait) return;
    lds_barrier();
    if (b < 64) {
        hc_mix_i8_wmma_body<DIMS, STREAMS, LOW, true, MAX_R>(a.hc.gates.act, a.hc.up_q, a.hc.up_sc, a.hc.gates.x_out,
                                                             a.hc.mixed, a.hc.gates.rows, sm.m, b, 0, flags + HC_GM_DONE,
                                                             flags + HC_GM_PAST);
    }
    hc_router_bf16_tail(a, sm, b, flags, n_tiles);
}

__device__ __forceinline__ void hc_norm_gates_mix_router_i8_wmma_body(const HcNormGatesMixRouterWmmaArgs& a) {
    __shared__ HcRouterSm sm;
    hc_norm_gates_mix_router_i8_wmma_exec(a, sm, static_cast<int>(blockIdx.x), static_cast<int>(gridDim.x));
}


// Multi-tile (M=1..64) parallel-tile fused HC norm + gates + mix + router + select_group_fast in ONE launch.
// Grid: n_par_mt * g_base WGs (136 WGs = 2.1 WGs/CU for M=17..64, 100% co-resident).
// Note: flags[0..67] are 100% cleared by hc_gates before hc_mix/router begin, so router reuses flags[0..67] for (mt*17 + tile).
constexpr int HC_M64_MIX_DONE = 85;  // [85..88]
constexpr int HC_M64_MIX_PAST = 89;  // [89..92]

union HcRouterM64Sm {
    HcGatesWmmaSmT<16> g;
    HcMixWmmaSm<4, 256, 16> m;
    __attribute__((aligned(16))) float r_red[8][16][16];
    RouterSelectSm<18> sel;
    int is_last;
};

__device__ __forceinline__ void hc_router_bf16_tail_m64(const HcNormGatesMixRouterWmmaArgs& a, HcRouterM64Sm& sm,
                                                        int lb, int mt_slot, int n_par_mt, unsigned int* flags, int n_tiles) {
    const int tid = threadIdx.x, lane = tid & 31, wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int cl = lane & 15, rh = lane >> 4;
    const int M = a.hc.gates.rows;
    const int E = a.router_e;
    const int n_mt = (M + 15) >> 4;
    constexpr int D = 2048;

    if (lb < 64) {
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
        lds_barrier();
        if (tid == 0) __scoped_atomic_fetch_add(flags + HC_M64_MIX_DONE + (lb >> 4), 1u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
    }

    if (mt_slot != 0) return;
    const int tile = lb >> 2;
    const int ks = lb & 3;
    if (tile >= n_tiles) return;
    const int e_col = tile * 16 + cl;
    const bool e_live = (e_col < E);
    const int k_w = ks * 512 + wave * 64;
    const uint16_t* wb =
        static_cast<const uint16_t*>(a.router_rows) + static_cast<long long>(e_live ? e_col : 0) * D + k_w + 8 * rh;
    u32x4 pf[4];
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        pf[s] = e_live ? __builtin_nontemporal_load(gl(reinterpret_cast<const u32x4*>(wb + s * 16)))
                       : u32x4{0u, 0u, 0u, 0u};
    }

    const unsigned int need_mix = static_cast<unsigned>(16 * n_par_mt);
    const unsigned int last_past = static_cast<unsigned>(n_tiles - 1);
    if (tid == 0) {
        while (__scoped_atomic_load_n(flags + HC_M64_MIX_DONE + ks, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE) < need_mix)
            __builtin_amdgcn_s_sleep(1);
        if (__scoped_atomic_fetch_add(flags + HC_M64_MIX_PAST + ks, 1u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE) == last_past) {
            __scoped_atomic_store_n(flags + HC_M64_MIX_DONE + ks, 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
            __scoped_atomic_store_n(flags + HC_M64_MIX_PAST + ks, 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
        }
    }
    lds_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");

    const hc_bf16x8 zero8 = {};
    float* part = reinterpret_cast<float*>(static_cast<uint8_t*>(a.hc.gates.work) + 512);
    const int rr = tid >> 4, cc = tid & 15;
    const bool is_sel = (a.router_pick != nullptr);
    int last_any = 0;

    for (int mt = 0; mt < n_mt; ++mt) {
        if (mt > 0) lds_barrier();
        const int m0 = mt * 16;
        const int R = min(16, M - m0);
        const bool m_live = (cl < R);
        const uint16_t* xb =
            static_cast<const uint16_t*>(a.hc.mixed) + static_cast<long long>(m0 + (m_live ? cl : 0)) * D + k_w + 8 * rh;
        hc_f32x8 acc = hc_f32x8{};
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const hc_bf16x8 xa = m_live ? *gl(reinterpret_cast<const hc_bf16x8*>(xb + s * 16)) : zero8;
            acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(xa, __builtin_bit_cast(hc_bf16x8, pf[s]), acc);
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int r = 8 * rh + i;
            if (r < R && e_live) sm.r_red[wave][r][cl] = acc[i];
        }
        lds_barrier();
        const int rslot = mt * 17 + tile;
        if (rr < R && tile * 16 + cc < E) {
            const float sum = ((sm.r_red[0][rr][cc] + sm.r_red[1][rr][cc]) + (sm.r_red[2][rr][cc] + sm.r_red[3][rr][cc])) +
                              ((sm.r_red[4][rr][cc] + sm.r_red[5][rr][cc]) + (sm.r_red[6][rr][cc] + sm.r_red[7][rr][cc]));
            part[((rslot * 4 + ks) * 16 + rr) * 16 + cc] = sum;
        }
    }
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    lds_barrier();
    if (tid == 0) {
        const unsigned int prev = __scoped_atomic_fetch_add(flags + tile, 1u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
        sm.is_last = (prev == 3u) ? 1 : 0;
        if (sm.is_last) __scoped_atomic_store_n(flags + tile, 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
    }
    lds_barrier();
    if (sm.is_last) {
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
        if (tile * 16 + cc < E) {
            const int idx = rr * 16 + cc;
            for (int mt = 0; mt < n_mt; ++mt) {
                const int m0 = mt * 16;
                const int R = min(16, M - m0);
                if (rr < R) {
                    const int rslot = mt * 17 + tile;
                    const float* base = part + static_cast<long long>(rslot) * 4 * 256;
                    const float v = (base[0 * 256 + idx] + base[1 * 256 + idx]) + (base[2 * 256 + idx] + base[3 * 256 + idx]);
                    a.router_logits[static_cast<long long>(m0 + rr) * E + tile * 16 + cc] = v;
                }
            }
        }
        if (is_sel) {
            __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
            lds_barrier();
            if (tid == 0) {
                const unsigned int prev = __scoped_atomic_fetch_add(a.router_flag, 1u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
                const int last = (prev == static_cast<unsigned>(n_tiles - 1)) ? 1 : 0;
                sm.is_last = last;
                if (last) __scoped_atomic_store_n(a.router_flag, 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
            }
            lds_barrier();
            if (sm.is_last) last_any = 1;
            lds_barrier();
        }
    }

    if (!last_any) return;
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
    router_select_group_fast<256, 18>(sm.sel, a.router_logits, a.router_pick, a.router_wts, a.router_uids,
                                      a.router_ucount, a.router_members, M, E - 1, a.router_top_k, 1, M,
                                      a.router_xitems, a.router_chunk);
}

__device__ __forceinline__ void hc_norm_gates_mix_router_i8_wmma_m64_body(const HcNormGatesMixRouterWmmaArgs& a) {
    __shared__ HcRouterM64Sm sm;
    constexpr int DIMS = 2048, STREAMS = 4, LOW = 256;
    const int tot_g = static_cast<int>(gridDim.x);
    const int b = static_cast<int>(blockIdx.x);
    const int g_base = ((a.hc.gates.n_down + 15) >> 4) * STREAMS;  // 64 or 68
    const int n_par_mt = tot_g / g_base;                           // 1, 2, or 3
    const int mt_slot = b / g_base;
    const int lb = b - mt_slot * g_base;
    const int nt = lb / STREAMS, s = lb % STREAMS;
    const int norm_nt = b / STREAMS, norm_s = b % STREAMS;
    const int n_norm_nt = tot_g / STREAMS;
    unsigned int* flags = static_cast<unsigned int*>(a.hc.gates.work);
    const int R = a.hc.gates.rows;
    const int n_mt = (R + 15) >> 4;
    unsigned int rows_done = 0u;
    for (int r = norm_nt; r < R; r += n_norm_nt) {
        if (r != norm_nt) lds_barrier();
        hc_norm_one_row<DIMS, STREAMS>(a.hc.gates, sm.g.red[0][0], r, norm_s);
        ++rows_done;
    }
    if (rows_done > 0u) {
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
        lds_barrier();
        if (threadIdx.x == 0) __scoped_atomic_fetch_add(flags + HC_NORM_DONE + norm_s, rows_done, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
    }
    if (threadIdx.x == 0) {
        while (__scoped_atomic_load_n(flags + HC_NORM_DONE + norm_s, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE) < static_cast<unsigned>(R))
            __builtin_amdgcn_s_sleep(1);
        if (__scoped_atomic_fetch_add(flags + HC_NORM_PAST, 1u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE) == static_cast<unsigned>(tot_g - 1)) {
#pragma unroll
            for (int k = 0; k < STREAMS; ++k) __scoped_atomic_store_n(flags + HC_NORM_DONE + k, 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
            __scoped_atomic_store_n(flags + HC_NORM_PAST, 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
        }
    }
    lds_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
    HcGatesWmmaArgs ga{a.hc.gates.x_out, a.hc.gates.dn_q, a.hc.gates.dn_sc, a.hc.gates.act,
                       a.hc.gates.inj_out, a.hc.gates.work, a.hc.gates.rows, a.hc.gates.n_down};
    for (int mt = mt_slot; mt < n_mt; mt += n_par_mt) {
        if (mt != mt_slot) lds_barrier();
        hc_gates_i8_wmma_body<DIMS, STREAMS, LOW, false, HcGatesWmmaArgs, false, 16, true>(ga, sm.g, nt, s, mt, flags + HC_GM_DONE);
    }
    const int n_tiles = (a.router_e + 15) >> 4;
    const int n_wait = max(64, 4 * n_tiles);
    if (lb >= n_wait) return;
    if (lb < 64) {
        const unsigned int n_mix_wg = static_cast<unsigned>(64 * n_par_mt);
        if (threadIdx.x == 0) {
            while (__scoped_atomic_load_n(flags + HC_GM_DONE, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE) < static_cast<unsigned>((LOW / 16) * n_mt))
                __builtin_amdgcn_s_sleep(1);
            if (__scoped_atomic_fetch_add(flags + HC_GM_PAST, 1u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE) == n_mix_wg - 1u) {
                __scoped_atomic_store_n(flags + HC_GM_DONE, 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
                __scoped_atomic_store_n(flags + HC_GM_PAST, 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
            }
        }
        lds_barrier();
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
        for (int mt = mt_slot; mt < n_mt; mt += n_par_mt) {
            if (mt != mt_slot) lds_barrier();
            hc_mix_i8_wmma_body<DIMS, STREAMS, LOW, false, 16, true>(a.hc.gates.act, a.hc.up_q, a.hc.up_sc, a.hc.gates.x_out,
                                                                     a.hc.mixed, R, sm.m, lb, mt, nullptr, nullptr);
        }
    }
    hc_router_bf16_tail_m64(a, sm, lb, mt_slot, n_par_mt, flags, n_tiles);
}

#endif  // TF_DEVICE_WMMA_GFX12

}  // namespace tf_exl3

extern "C" __global__ void __launch_bounds__(256, 3)
tf_exl3_hc_norm_gates_mix_router_i8_wmma_b(const tf_exl3::HcNormGatesMixRouterWmmaArgs a) {
#if TF_DEVICE_WMMA_GFX12
    tf_exl3::hc_norm_gates_mix_router_i8_wmma_body(a);
#else
    (void)a; __builtin_trap();
#endif
}

extern "C" __global__ void __launch_bounds__(256, 3)
tf_exl3_hc_norm_gates_mix_router_i8_wmma_m64_b(const tf_exl3::HcNormGatesMixRouterWmmaArgs a) {
#if TF_DEVICE_WMMA_GFX12
    tf_exl3::hc_norm_gates_mix_router_i8_wmma_m64_body(a);
#else
    (void)a; __builtin_trap();
#endif
}
