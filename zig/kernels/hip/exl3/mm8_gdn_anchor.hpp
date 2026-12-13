#pragma once

// One-launch fused GDN layer: qkv + z + deferred-anchor GDN conv/a/b/replay/verify + optional gnorm_out_proj (DK=128).
// Grid = ((nb0 + nb1) * SK, 1, 1) = (192, 1, 1) on 64 CUs (3 WGs/CU co-resident):
//   Stage 1: b in [0, 128) runs qkv at 100% DRAM BW -> QKV_DONE; b in [128, 192) sleeps on QKV_DONE.
//   Stage 2: b in [0, 128) runs gdn_conv_anchor (preloaded state) || b in [128, 192) runs z -> GDN_Z_DONE.
//   Stage 3 (when a.out.N > 0): b in [0, 128) runs mm_gnorm_out_proj (16x8 = 128 WGs, y & z hot in L2, 0 AQL gap).

#include "recurrence/gdn_conv_anchor.hpp"

namespace tf_exl3 {

struct Exl3Mm8GdnAnchorArgs {
    Exl3MmArgs mm;
    tf::rocm::GdnConvAnchorArgs gdn;
    Exl3DenseGnormM16Args out;
};

template <int K2, int MR>
__device__ __forceinline__ void mm_rot_gdn_anchor_body(const Exl3Mm8GdnAnchorArgs& a) {
#if TF_DEVICE_WMMA_GFX12
    constexpr int STEPS = MR;
    __shared__ union {
        MmSm<1, MR> m;
        tf::rocm::GdnConvAnchorSm<32, STEPS> g;
        MmGnormSm<MR> o;
    } u;

    const int nb0 = a.mm.nb_prefix[1];
    const int nb_tot = a.mm.nb_prefix[2];
    const int nb1 = nb_tot - nb0;
    const int sk = a.mm.SK;
    const int qkv_wgs = nb0 * sk;
    const int total_wgs = nb_tot * sk;
    const int b = static_cast<int>(blockIdx.x);
    const int qkv_done_idx = nb_tot;
    const int qkv_past_idx = nb_tot + 1;
    const int gdn_flags_off = qkv_past_idx + 1;
    const int gdn_z_done_idx = gdn_flags_off + a.gdn.key_heads;
    const int gdn_z_past_idx = gdn_z_done_idx + 1;
    const bool fuse_out = (a.out.N > 0);

    if (b >= qkv_wgs) {
        if (threadIdx.x == 0) {
            while (__scoped_atomic_load_n(&a.mm.flags[qkv_done_idx], __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE) <
                   static_cast<unsigned int>(nb0)) {
                __builtin_amdgcn_s_sleep(2);
            }
            const unsigned int past =
                __scoped_atomic_fetch_add(&a.mm.flags[qkv_past_idx], 1u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
            if (past + 1u == static_cast<unsigned int>(total_wgs)) {
                __scoped_atomic_store_n(&a.mm.flags[qkv_done_idx], 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
                __scoped_atomic_store_n(&a.mm.flags[qkv_past_idx], 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
            }
        }
        lds_barrier();
        const int b1 = b - qkv_wgs;
        const bool wrote_z = mm16_core<K2, true, 4, 1, MR>(a.mm, nb0 + b1 / sk, b1 % sk, u.m);
        if (fuse_out && wrote_z) {
            __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
            lds_barrier();
            if (threadIdx.x == 0) {
                __scoped_atomic_fetch_add(&a.mm.flags[gdn_z_done_idx], 1u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
            }
        }
        return;
    }

    const bool wrote_qkv = mm16_core<K2, true, 4, 1, MR>(a.mm, b / sk, b % sk, u.m);
    if (wrote_qkv) {
        __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
        lds_barrier();
        if (threadIdx.x == 0) {
            __scoped_atomic_fetch_add(&a.mm.flags[qkv_done_idx], 1u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
        }
    }

    {
        const int n_bx = a.gdn.dv >> 5;
        const int gdn_bx = b % n_bx;
        const int gdn_hv = b / n_bx;
        const int length = a.gdn.round.count[0];
        const int prev_n = a.gdn.round.prev_n[0];
        const AnchorSlot as = a.gdn.round.layer_slots[static_cast<size_t>(a.gdn.li) * a.gdn.slots];
        float s[4][4];
        if (length > 0 || prev_n > 0) {
            tf::rocm::gca_load_state<32>(reinterpret_cast<float*>(as.state), a.gdn.dv, gdn_bx, gdn_hv,
                                         threadIdx.x >> 5, threadIdx.x & 31, s);
            if (prev_n > 0) {
                lds_barrier();
                tf::rocm::gca_replay_phase1<32, STEPS>(a.gdn, u.g, gdn_bx, gdn_hv, 0, s, as, length, prev_n);
            }
        }

        if (threadIdx.x == 0) {
            while (__scoped_atomic_load_n(&a.mm.flags[qkv_done_idx], __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE) <
                   static_cast<unsigned int>(nb0)) {
                __builtin_amdgcn_s_sleep(1);
            }
            const unsigned int past =
                __scoped_atomic_fetch_add(&a.mm.flags[qkv_past_idx], 1u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
            if (past + 1u == static_cast<unsigned int>(total_wgs)) {
                __scoped_atomic_store_n(&a.mm.flags[qkv_done_idx], 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
                __scoped_atomic_store_n(&a.mm.flags[qkv_past_idx], 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
            }
        }
        lds_barrier();
        __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE);

        if (length > 0) {
            tf::rocm::GdnConvAnchorArgs ga = a.gdn;
            ga.flags = a.mm.flags + gdn_flags_off;
            tf::rocm::gdn_conv_anchor_128_core<32, STEPS, false>(ga, u.g, gdn_bx, gdn_hv, 0, s, as, length, prev_n);
        }
    }

    if (!fuse_out) return;

    __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
    lds_barrier();
    if (threadIdx.x == 0) {
        __scoped_atomic_fetch_add(&a.mm.flags[gdn_z_done_idx], 1u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
        const unsigned int need = static_cast<unsigned int>(qkv_wgs + nb1);
        while (__scoped_atomic_load_n(&a.mm.flags[gdn_z_done_idx], __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE) < need) {
            __builtin_amdgcn_s_sleep(1);
        }
        const unsigned int past =
            __scoped_atomic_fetch_add(&a.mm.flags[gdn_z_past_idx], 1u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
        if (past + 1u == static_cast<unsigned int>(qkv_wgs)) {
            __scoped_atomic_store_n(&a.mm.flags[gdn_z_done_idx], 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
            __scoped_atomic_store_n(&a.mm.flags[gdn_z_past_idx], 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
        }
    }
    lds_barrier();
    __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE);

    Exl3DenseGnormM16Args oa = a.out;
    oa.flags = a.mm.flags + gdn_z_past_idx + 1;
    (void)mm16_gnorm_core<K2, 4, MR>(oa, b / oa.SK, b % oa.SK, u.o);
#else
    (void)a;
    __builtin_trap();
#endif
}

}  // namespace tf_exl3

#define TF_EXL3_MM_GDN_ANCHOR(K2_)     extern "C" __global__ void __launch_bounds__(256, 3)         tf_exl3_mm8_rot_gdn_anchor_k##K2_##_w4(const tf_exl3::Exl3Mm8GdnAnchorArgs a) {         tf_exl3::mm_rot_gdn_anchor_body<K2_, 8>(a);     }     extern "C" __global__ void __launch_bounds__(256, 3)         tf_exl3_mm16_rot_gdn_anchor_k##K2_##_w4(const tf_exl3::Exl3Mm8GdnAnchorArgs a) {         tf_exl3::mm_rot_gdn_anchor_body<K2_, 16>(a);     }
TF_EXL3_MM_GDN_ANCHOR(10)
TF_EXL3_MM_GDN_ANCHOR(12)
TF_EXL3_MM_GDN_ANCHOR(16)
#undef TF_EXL3_MM_GDN_ANCHOR
