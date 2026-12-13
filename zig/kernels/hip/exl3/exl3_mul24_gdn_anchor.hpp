// One-launch fused EXL3-INT8 (mul24) GDN layer: qkv + (gdn_conv_anchor || z) [+ gnorm_out_proj] (DK=128).
// Grid = ((nb0 + nb1) * SK, 1, 1) = (192, 1, 1) on 64 CUs.

struct Exl3M24GdnOutArgs {
    const float* gnorm_w;
    const __half* suh;
    const uint32_t* T;
    long long stride_k;
    long long stride_nb;
    const __half* svh;
    void* y;
    float* z;
    float gnorm_eps;
    int gnorm_sig;
    int K;
    int N;
    int SK;
};

struct Exl3M24GdnAnchorArgs {
    Exl3M24MmArgs qkv;
    Exl3M24MmArgs z;
    tf::rocm::GdnConvAnchorArgs gdn;
    Exl3M24GdnOutArgs out;
};

template <int K2, int STEPS>
__device__ __forceinline__ void m24_dec_i8_gdn_anchor_body(const Exl3M24GdnAnchorArgs& a) {
#if TF_DEVICE_WMMA_GFX12
    __shared__ union {
        M24DecSmT<(STEPS <= 8) ? 64 : 120> m;
        tf::rocm::GdnConvAnchorSm<32, STEPS> g;
    } u;

    const int nb0 = a.qkv.N >> 7;
    const int nb1 = a.z.N >> 7;
    const int nb_tot = nb0 + nb1;
    const int sk = a.qkv.SK;
    const int qkv_wgs = nb0 * sk;
    const int total_wgs = nb_tot * sk;
    const int b = static_cast<int>(blockIdx.x);
    const int qkv_done_idx = nb_tot;
    const int qkv_past_idx = nb_tot + 1;
    const int gdn_flags_off = qkv_past_idx + 1;
    const int gdn_z_done_idx = gdn_flags_off + a.gdn.key_heads;
    const int gdn_z_past_idx = gdn_z_done_idx + 1;
    const bool is_z = (b >= qkv_wgs);
    const bool fuse_out = (STEPS <= 8) && (a.out.N > 0);

    (void)total_wgs;
    if (is_z) lds_barrier();

    // Single shared m24_dec_i8_core call site for both qkv (b < qkv_wgs) and z (b >= qkv_wgs) -> halves SGPR pressure.
    {
        const int lb = is_z ? (b - qkv_wgs) : b;
        const int nb = lb / sk;
        const Exl3M24MmArgs mm = is_z ? a.z : a.qkv;
        const bool wrote = m24_dec_i8_core<K2>(mm, nb, nb, lb % sk, u.m);
        if (wrote && (!is_z || fuse_out)) {
            __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
            lds_barrier();
            if (threadIdx.x == 0) {
                __scoped_atomic_fetch_add(&a.qkv.flags[is_z ? gdn_z_done_idx : qkv_done_idx], 1u, __ATOMIC_RELAXED,
                                          __MEMORY_SCOPE_DEVICE);
            }
        }
    }
    if (is_z) return;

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
            while (__scoped_atomic_load_n(&a.qkv.flags[qkv_done_idx], __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE) <
                   static_cast<unsigned int>(nb0)) {
                __builtin_amdgcn_s_sleep(1);
            }
            const unsigned int past =
                __scoped_atomic_fetch_add(&a.qkv.flags[qkv_past_idx], 1u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
            if (past + 1u == static_cast<unsigned int>(qkv_wgs)) {
                __scoped_atomic_store_n(&a.qkv.flags[qkv_done_idx], 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
                __scoped_atomic_store_n(&a.qkv.flags[qkv_past_idx], 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
            }
        }
        lds_barrier();
        __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE);

        if (length > 0) {
            tf::rocm::GdnConvAnchorArgs ga = a.gdn;
            ga.flags = a.qkv.flags + gdn_flags_off;
            tf::rocm::gdn_conv_anchor_128_core<32, STEPS, false>(ga, u.g, gdn_bx, gdn_hv, 0, s, as, length, prev_n);
        }
    }

    if constexpr (STEPS <= 8) {
        if (!fuse_out) return;
        __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
        lds_barrier();
        if (threadIdx.x == 0) {
            __scoped_atomic_fetch_add(&a.qkv.flags[gdn_z_done_idx], 1u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
            const unsigned int need = static_cast<unsigned int>(qkv_wgs + nb1);
            while (__scoped_atomic_load_n(&a.qkv.flags[gdn_z_done_idx], __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE) < need) {
                __builtin_amdgcn_s_sleep(1);
            }
            const unsigned int past =
                __scoped_atomic_fetch_add(&a.qkv.flags[gdn_z_past_idx], 1u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
            if (past + 1u == static_cast<unsigned int>(qkv_wgs)) {
                __scoped_atomic_store_n(&a.qkv.flags[gdn_z_done_idx], 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
                __scoped_atomic_store_n(&a.qkv.flags[gdn_z_past_idx], 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
            }
        }
        lds_barrier();
        __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE);

        Exl3M24GnormArgs oa;
        oa.gnorm_y = a.gdn.y;
        oa.gnorm_w = a.out.gnorm_w;
        oa.gnorm_z = a.z.y;
        oa.suh = a.out.suh;
        oa.T = a.out.T;
        oa.stride_k = a.out.stride_k;
        oa.stride_nb = a.out.stride_nb;
        oa.svh = a.out.svh;
        oa.y = a.out.y;
        oa.z = a.out.z;
        oa.flags = a.qkv.flags + gdn_z_past_idx + 1;
        oa.x_kind = a.qkv.x_kind;
        oa.y_kind = a.qkv.y_kind;
        oa.gnorm_sig = a.out.gnorm_sig;
        oa.gnorm_eps = a.out.gnorm_eps;
        oa.M = a.qkv.M;
        oa.K = a.out.K;
        oa.N = a.out.N;
        oa.SK = a.out.SK;
        (void)m24_dec_i8_gnorm_core<K2>(oa, b / oa.SK, b % oa.SK, u.m);
    }
#else
    (void)a;
    __builtin_trap();
#endif
}
