// Small-M (1..16) hardware gfx1201 i8a8 WMMA decode for mul24 (dense + 128-col deduplicated K4/K6/mixed MoE).

template <int CAP = 120>
struct M24DecSmT {
    union {
        struct {
            int8_t xs[CAP * 128];
            float xsc[CAP];
        } k;
        float red[2][8][128];
    } sm;
    unsigned int last;
};
using M24DecSm = M24DecSmT<120>;

template <int K2, int CAP = 120>
__device__ __forceinline__ bool m24_dec_i8_core(const Exl3M24MmArgs& a, int nb, int slot_id, int split, M24DecSmT<CAP>& st) {
#if TF_DEVICE_WMMA_GFX12
    constexpr int TW = 4 * K2;
    constexpr int kWaves = 8, kWN = 4, kWK = 2, kNT = 2;
    const int wave = uniform_i32(threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int wn = wave / kWK, wk = wave % kWK;
    const int m = lane & 15, h = lane >> 4;
    const int M = a.M, K = a.K, N = a.N;
    const int kslice = K / a.SK, k0 = split * kslice;
    const int n_kb = kslice >> 7;
    const int max_kb = CAP / M;

    auto& sm = st.sm;

    f32x8 acc[kNT] = {f32x8{}, f32x8{}};
    const int mr = (m < M) ? m : 0;

    const uint32_t* t_nb = a.T + static_cast<long long>(nb) * a.stride_nb;
    for (int kb0 = 0; kb0 < n_kb; kb0 += max_kb) {
        const int cur_kb = min(max_kb, n_kb - kb0);
        const int jobs = cur_kb * M;
        const uint32_t* wp0 = t_nb + static_cast<long long>((((k0 >> 7) + kb0) << 3) + wk) * a.stride_k + wn * 2 * TW;
        uint32_t pre0 = 0u, pre1 = 0u, pre2 = 0u, pre3 = 0u;
        m24_prefetch_w0<K2>(wp0, lane, pre0, pre1, pre2, pre3);
        if (kb0 > 0) lds_barrier();
        for (int j = wave; j < jobs; j += kWaves) {
            const int lkb = j / M;
            const int r = j - lkb * M;
            const int kbase = k0 + (kb0 + lkb) * 128;
            const long long at = static_cast<long long>(r) * K + kbase + 4 * lane;
            float v[4];
            if (a.rot) {
                float vx[4], vs[4];
                load4(a.x, a.x_kind, at, vx);
                load4_f16(a.suh, kbase + 4 * lane, vs);
                v[0] = vx[0] * vs[0]; v[1] = vx[1] * vs[1]; v[2] = vx[2] * vs[2]; v[3] = vx[3] * vs[3];
                fwht128(v, lane);
                v[0] *= kHadScale; v[1] *= kHadScale; v[2] *= kHadScale; v[3] *= kHadScale;
            } else {
                load4(a.x, a.x_kind, at, v);
            }
            float am = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
            am = wave_max_f32(am);
            const float sc = am > 0.f ? (am * (1.f / 127.f)) : 0.f;
            const float inv = am > 0.f ? (127.f / am) : 0.f;
            int dummy = 0;
            *reinterpret_cast<uint32_t*>(sm.k.xs + j * 128 + 4 * lane) = quant4_i8(v, inv, dummy);
            if (lane == 0) sm.k.xsc[j] = sc * kW8Scale;
        }
        lds_barrier();

        m24_dec_kloop_i8<K2, kWK, true>(t_nb, a.stride_k, (k0 >> 7) + kb0, wn, sm.k.xs, sm.k.xsc, cur_kb, M, M, mr, wk, h, lane, acc, pre0, pre1, pre2, pre3);
    }

    const int col0 = nb * 128 + 4 * lane;
    const int n_hp = (M > 8) ? 2 : 1;
    if (a.SK == 1) {
        float sv[4];
        load4_f16(a.svh, col0, sv);
        for (int hp = 0; hp < n_hp; ++hp) {
            lds_barrier();
            if (h == hp) {
#pragma unroll
                for (int t = 0; t < kNT; ++t) {
                    const int col = wn * 32 + t * 16 + m;
#pragma unroll
                    for (int r = 0; r < 8; ++r) sm.red[wk][r][col] = acc[t][r];
                }
            }
            lds_barrier();
            const int r = hp * 8 + wave;
            if (r < M) {
                const f32x4 u0 = *reinterpret_cast<const f32x4*>(&sm.red[0][wave][4 * lane]);
                const f32x4 u1 = *reinterpret_cast<const f32x4*>(&sm.red[1][wave][4 * lane]);
                float v[4] = {u0[0] + u1[0], u0[1] + u1[1], u0[2] + u1[2], u0[3] + u1[3]};
                fwht128(v, lane);
                float o4[4] = {v[0] * kHadScale * sv[0], v[1] * kHadScale * sv[1],
                               v[2] * kHadScale * sv[2], v[3] * kHadScale * sv[3]};
                store4_out(a.y, a.y_kind, static_cast<long long>(r) * N + col0, o4);
            }
        }
    } else {
        const long long s_stride = static_cast<long long>(M) * 128;
        float* z_blk = a.z + static_cast<long long>(slot_id) * a.SK * s_stride;
        for (int hp = 0; hp < n_hp; ++hp) {
            lds_barrier();
            if (h == hp) {
#pragma unroll
                for (int t = 0; t < kNT; ++t) {
                    const int col = wn * 32 + t * 16 + m;
#pragma unroll
                    for (int r = 0; r < 8; ++r) sm.red[wk][r][col] = acc[t][r];
                }
            }
            lds_barrier();
            const int r = hp * 8 + wave;
            if (r < M) {
                const f32x4 u0 = *reinterpret_cast<const f32x4*>(&sm.red[0][wave][4 * lane]);
                const f32x4 u1 = *reinterpret_cast<const f32x4*>(&sm.red[1][wave][4 * lane]);
                *reinterpret_cast<f32x4*>(z_blk + split * s_stride + r * 128 + 4 * lane) =
                    f32x4{u0[0] + u1[0], u0[1] + u1[1], u0[2] + u1[2], u0[3] + u1[3]};
            }
        }
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
        lds_barrier();
        if (threadIdx.x == 0) {
            const unsigned int prev = __scoped_atomic_fetch_add(&a.flags[slot_id], 1u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
            st.last = (prev + 1u == static_cast<unsigned int>(a.SK)) ? 1u : 0u;
            if (st.last) __scoped_atomic_store_n(&a.flags[slot_id], 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
        }
        lds_barrier();
        if (!st.last) return false;
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
        float sv[4];
        load4_f16(a.svh, col0, sv);
        for (int r = wave; r < M; r += kWaves) {
            float v[4] = {0.f, 0.f, 0.f, 0.f};
            for (int sk = 0; sk < a.SK; ++sk) {
                const f32x4 u = *reinterpret_cast<const f32x4*>(z_blk + sk * s_stride + r * 128 + 4 * lane);
                v[0] += u[0]; v[1] += u[1]; v[2] += u[2]; v[3] += u[3];
            }
            fwht128(v, lane);
            float o4[4] = {v[0] * kHadScale * sv[0], v[1] * kHadScale * sv[1],
                           v[2] * kHadScale * sv[2], v[3] * kHadScale * sv[3]};
            store4_out(a.y, a.y_kind, static_cast<long long>(r) * N + col0, o4);
        }
    }
    return true;
#else
    (void)a; (void)nb; (void)slot_id; (void)split; (void)st;
    __builtin_trap();
    return false;
#endif
}

template <int K2>
__device__ __forceinline__ void m24_dec_i8_slot(const Exl3M24MmArgs& a, int nb, int slot_id) {
    __shared__ M24DecSm st;
    (void)m24_dec_i8_core<K2>(a, nb, slot_id, blockIdx.y, st);
}

template <int K2>
__device__ __forceinline__ void m24_dec_i8_body(const Exl3M24MmArgs& a, int nb) {
    m24_dec_i8_slot<K2>(a, nb, nb);
}

template <int K2, int CAP = 120>
__device__ __forceinline__ bool m24_dec_i8_m32_core(const Exl3M24MmArgs& a, int nb, int slot_id, int split, M24DecSmT<CAP>& st) {
#if TF_DEVICE_WMMA_GFX12
    constexpr int TW = 4 * K2;
    constexpr int kWaves = 8, kWN = 4, kWK = 2, kNT = 2;
    const int wave = uniform_i32(threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int wn = wave / kWK, wk = wave % kWK;
    const int m = lane & 15, h = lane >> 4;
    const int M = a.M, K = a.K, N = a.N;
    const int kslice = K / a.SK, k0 = split * kslice;
    const int n_kb = kslice >> 7;
    const int max_kb = CAP / M;

    auto& sm = st.sm;
    f32x8 acc0[kNT] = {f32x8{}, f32x8{}};
    f32x8 acc1[kNT] = {f32x8{}, f32x8{}};
    const int mr0 = m;
    const int mr1 = (16 + m < M) ? (16 + m) : 0;
    const int m1_valid = M - 16;

    const uint32_t* t_nb = a.T + static_cast<long long>(nb) * a.stride_nb;
    for (int kb0 = 0; kb0 < n_kb; kb0 += max_kb) {
        const int cur_kb = min(max_kb, n_kb - kb0);
        const int jobs = cur_kb * M;
        const uint32_t* wp0 = t_nb + static_cast<long long>((((k0 >> 7) + kb0) << 3) + wk) * a.stride_k + wn * 2 * TW;
        uint32_t pre0 = 0u, pre1 = 0u, pre2 = 0u, pre3 = 0u;
        m24_prefetch_w0<K2>(wp0, lane, pre0, pre1, pre2, pre3);
        if (kb0 > 0) lds_barrier();
        for (int j = wave; j < jobs; j += kWaves) {
            const int lkb = j / M;
            const int r = j - lkb * M;
            const int kbase = k0 + (kb0 + lkb) * 128;
            const long long at = static_cast<long long>(r) * K + kbase + 4 * lane;
            float v[4];
            if (a.rot) {
                float vx[4], vs[4];
                load4(a.x, a.x_kind, at, vx);
                load4_f16(a.suh, kbase + 4 * lane, vs);
                v[0] = vx[0] * vs[0]; v[1] = vx[1] * vs[1]; v[2] = vx[2] * vs[2]; v[3] = vx[3] * vs[3];
                fwht128(v, lane);
                v[0] *= kHadScale; v[1] *= kHadScale; v[2] *= kHadScale; v[3] *= kHadScale;
            } else {
                load4(a.x, a.x_kind, at, v);
            }
            float am = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
            am = wave_max_f32(am);
            const float sc = am > 0.f ? (am * (1.f / 127.f)) : 0.f;
            const float inv = am > 0.f ? (127.f / am) : 0.f;
            int dummy = 0;
            *reinterpret_cast<uint32_t*>(sm.k.xs + j * 128 + 4 * lane) = quant4_i8(v, inv, dummy);
            if (lane == 0) sm.k.xsc[j] = sc * kW8Scale;
        }
        lds_barrier();
        m24_dec_kloop_i8_m32<K2, kWK, true>(t_nb, a.stride_k, (k0 >> 7) + kb0, wn, sm.k.xs, sm.k.xsc,
                                            cur_kb, M, m1_valid, mr0, mr1, wk, h, lane, acc0, acc1,
                                            pre0, pre1, pre2, pre3);
    }

    const int col0 = nb * 128 + 4 * lane;
    const int n_hp = (M + 7) >> 3;
    if (a.SK == 1) {
        float sv[4];
        load4_f16(a.svh, col0, sv);
        for (int hp = 0; hp < n_hp; ++hp) {
            const int ti = hp >> 1, hh = hp & 1;
            lds_barrier();
            if (h == hh) {
#pragma unroll
                for (int t = 0; t < kNT; ++t) {
                    const int col = wn * 32 + t * 16 + m;
                    const f32x8& av = (ti == 0) ? acc0[t] : acc1[t];
#pragma unroll
                    for (int r = 0; r < 8; ++r) sm.red[wk][r][col] = av[r];
                }
            }
            lds_barrier();
            const int r = hp * 8 + wave;
            if (r < M) {
                const f32x4 u0 = *reinterpret_cast<const f32x4*>(&sm.red[0][wave][4 * lane]);
                const f32x4 u1 = *reinterpret_cast<const f32x4*>(&sm.red[1][wave][4 * lane]);
                float v[4] = {u0[0] + u1[0], u0[1] + u1[1], u0[2] + u1[2], u0[3] + u1[3]};
                fwht128(v, lane);
                float o4[4] = {v[0] * kHadScale * sv[0], v[1] * kHadScale * sv[1],
                               v[2] * kHadScale * sv[2], v[3] * kHadScale * sv[3]};
                store4_out(a.y, a.y_kind, static_cast<long long>(r) * N + col0, o4);
            }
        }
    } else {
        const long long s_stride = static_cast<long long>(M) * 128;
        float* z_blk = a.z + static_cast<long long>(slot_id) * a.SK * s_stride;
        for (int hp = 0; hp < n_hp; ++hp) {
            const int ti = hp >> 1, hh = hp & 1;
            lds_barrier();
            if (h == hh) {
#pragma unroll
                for (int t = 0; t < kNT; ++t) {
                    const int col = wn * 32 + t * 16 + m;
                    const f32x8& av = (ti == 0) ? acc0[t] : acc1[t];
#pragma unroll
                    for (int r = 0; r < 8; ++r) sm.red[wk][r][col] = av[r];
                }
            }
            lds_barrier();
            const int r = hp * 8 + wave;
            if (r < M) {
                const f32x4 u0 = *reinterpret_cast<const f32x4*>(&sm.red[0][wave][4 * lane]);
                const f32x4 u1 = *reinterpret_cast<const f32x4*>(&sm.red[1][wave][4 * lane]);
                *reinterpret_cast<f32x4*>(z_blk + split * s_stride + r * 128 + 4 * lane) =
                    f32x4{u0[0] + u1[0], u0[1] + u1[1], u0[2] + u1[2], u0[3] + u1[3]};
            }
        }
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
        lds_barrier();
        if (threadIdx.x == 0) {
            const unsigned int prev = __scoped_atomic_fetch_add(&a.flags[slot_id], 1u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
            st.last = (prev + 1u == static_cast<unsigned int>(a.SK)) ? 1u : 0u;
            if (st.last) __scoped_atomic_store_n(&a.flags[slot_id], 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
        }
        lds_barrier();
        if (!st.last) return false;
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
        float sv[4];
        load4_f16(a.svh, col0, sv);
        for (int r = wave; r < M; r += kWaves) {
            float v[4] = {0.f, 0.f, 0.f, 0.f};
            for (int sk = 0; sk < a.SK; ++sk) {
                const f32x4 u = *reinterpret_cast<const f32x4*>(z_blk + sk * s_stride + r * 128 + 4 * lane);
                v[0] += u[0]; v[1] += u[1]; v[2] += u[2]; v[3] += u[3];
            }
            fwht128(v, lane);
            float o4[4] = {v[0] * kHadScale * sv[0], v[1] * kHadScale * sv[1],
                           v[2] * kHadScale * sv[2], v[3] * kHadScale * sv[3]};
            store4_out(a.y, a.y_kind, static_cast<long long>(r) * N + col0, o4);
        }
    }
    return true;
#else
    (void)a; (void)nb; (void)slot_id; (void)split; (void)st;
    __builtin_trap();
    return false;
#endif
}

template <int K2>
__device__ __forceinline__ void m24_dec_i8_m32_slot(const Exl3M24MmArgs& a, int nb, int slot_id) {
    __shared__ M24DecSm st;
    (void)m24_dec_i8_m32_core<K2>(a, nb, slot_id, blockIdx.y, st);
}

template <int K2>
__device__ __forceinline__ void m24_dec_i8_m32_body(const Exl3M24MmArgs& a, int nb) {
    m24_dec_i8_m32_slot<K2>(a, nb, nb);
}


struct Exl3M24MoeDecGuArgs {
    const void* x;
    const __half* suh_g;
    const __half* suh_u;
    const uint64_t* tp_g;
    const uint64_t* tp_u;
    const __half* svh_g;
    const __half* svh_u;
    const __half* suh_d;
    const int* uids;
    const int* ucount;
    const int* members;
    int8_t* xd_q;
    float* xd_sc;
    float* z;
    unsigned int* flags;
    const int* k2_g;
    int x_kind;
    int K;
    int N;
    int maxm;
    int slots;
    int SK;
    float limit;
    int packed_nb;
};

struct Exl3M24MoeDecDnArgs {
    const int8_t* xd_q;
    const float* xd_sc;
    const uint64_t* tp_d;
    const __half* svh_d;
    const int* uids;
    const int* ucount;
    const int* members;
    void* y;
    const int* k2_d;
    const float* wts;
    void* out;
    unsigned int* flags;
    int y_kind;
    int K;
    int D;
    int maxm;
    int packed_nb;
    int out_kind;
    int slots;
};

union M24MoeDecGuSm {
    struct { int8_t xs[2][60 * 128]; float xsc[2][60]; } k;
    float epi[2][8][128];
};

template <int K2>
__device__ __forceinline__ void m24_moe_dec_gu_kloop_exec(
    const Exl3M24MoeDecGuArgs& a, M24MoeDecGuSm& sm, const int* s_mem,
    int e, int nb, int split, int mat, int wn, int m, int h, int lane, int cnt, f32x8 (&acc)[2]) {
#if TF_DEVICE_WMMA_GFX12
    constexpr int TW = 4 * K2;
    const uint32_t* t_mat = uniform_ptr(reinterpret_cast<const uint32_t*>((mat ? a.tp_u : a.tp_g)[e]));
    const __half* suh_m = mat ? a.suh_u : a.suh_g;
    const long long stride_k = a.packed_nb ? static_cast<long long>(8 * TW) : static_cast<long long>(a.N >> 4) * TW;
    const long long stride_nb = a.packed_nb ? static_cast<long long>(a.K >> 4) * (8 * TW) : static_cast<long long>(8 * TW);
    const int kslice = a.K / a.SK;
    const int k0 = split * kslice;
    const int n_kb = kslice >> 7;
    const int mr = (m < cnt) ? m : 0;
    const int max_kb = 60 / cnt;

    int ref_sk = 4;
    while (ref_sk > 1 && (a.K % (ref_sk * 128) != 0 || a.K < ref_sk * 128)) ref_sk >>= 1;
    const int chunk_kb = (a.SK == 1 && ref_sk > 1) ? ((a.K / ref_sk) >> 7) : n_kb;

    bool staged_any = false;
    const uint32_t* t_nb = t_mat + static_cast<long long>(nb) * stride_nb;
    for (int cb = 0; cb < n_kb; cb += chunk_kb) {
        const int c_end = min(cb + chunk_kb, n_kb);
        f32x8 cacc[2] = {f32x8{}, f32x8{}};
        for (int kb0 = cb; kb0 < c_end; kb0 += max_kb) {
            const int cur_kb = min(max_kb, c_end - kb0);
            const int jobs = cur_kb * cnt;
            uint32_t pre0 = 0u, pre1 = 0u, pre2 = 0u, pre3 = 0u;
            const uint32_t* wp0 = t_nb + static_cast<long long>((((k0 >> 7) + kb0) << 3)) * stride_k + wn * 2 * TW;
            m24_prefetch_w0<K2>(wp0, lane, pre0, pre1, pre2, pre3);
            if (staged_any) lds_barrier();
            staged_any = true;
            for (int j = wn; j < jobs; j += 4) {
                const int lkb = j / cnt;
                const int r = j - lkb * cnt;
                const int kbase = k0 + (kb0 + lkb) * 128;
                const int tok = s_mem[r] / a.slots;
                const long long x_at = static_cast<long long>(tok) * a.K + kbase + 4 * lane;
                const long long s_at = static_cast<long long>(e) * a.K + kbase + 4 * lane;
                float vx[4], vs[4];
                load4(a.x, a.x_kind, x_at, vx);
                load4_f16(suh_m, s_at, vs);
                float v[4] = {vx[0] * vs[0], vx[1] * vs[1], vx[2] * vs[2], vx[3] * vs[3]};
                fwht128(v, lane);
                v[0] *= kHadScale; v[1] *= kHadScale; v[2] *= kHadScale; v[3] *= kHadScale;
                float am = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
                am = wave_max_f32(am);
                const float sc = am > 0.f ? (am * (1.f / 127.f)) : 0.f;
                const float inv = am > 0.f ? (127.f / am) : 0.f;
                int dummy = 0;
                *reinterpret_cast<uint32_t*>(sm.k.xs[mat] + j * 128 + 4 * lane) = quant4_i8(v, inv, dummy);
                if (lane == 0) sm.k.xsc[mat][j] = sc * kW8Scale;
            }
            lds_barrier();
            m24_dec_kloop_i8<K2, 1, true>(t_nb, stride_k, (k0 >> 7) + kb0, wn, sm.k.xs[mat], sm.k.xsc[mat], cur_kb, cnt, cnt, mr, 0, h, lane, cacc, pre0, pre1, pre2, pre3);
        }
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            acc[0][r] += cacc[0][r];
            acc[1][r] += cacc[1][r];
        }
    }
#endif
}

// 128-col deduplicated MoE gate+up+SiLU+suh_d+FWHT+quant decode: MODE=8 (all K=4), MODE=12 (all K=6), MODE=0 (mixed).
// Schedules u = uc-1 (shared expert, longest-pole cnt=M) at raw_u==0 so it runs in Wave 0 hidden behind routed experts.
template <int MODE>
__device__ __forceinline__ void m24_moe_dec_gu_i8_body(const Exl3M24MoeDecGuArgs& a) {
#if TF_DEVICE_WMMA_GFX12
    const int n_nb = a.N >> 7;
    const int nb = static_cast<int>(blockIdx.x) % n_nb;
    const int raw_u = static_cast<int>(blockIdx.x) / n_nb;
    const int split = static_cast<int>(blockIdx.y);
    const int uc = uniform_i32(a.ucount[0]);
    if (raw_u >= uc) return;
    const int u = (raw_u == 0) ? (uc - 1) : (raw_u - 1);
    const int e = uniform_i32(a.uids[u]);
    const int k2 = (MODE != 0) ? MODE : uniform_i32(a.k2_g[e]);
    const int wave = uniform_i32(threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int mat = wave >> 2;
    const int wn = wave & 3;
    const int m = lane & 15, h = lane >> 4;

    __shared__ int s_mem[16];
    __shared__ int s_cnt;
    if (threadIdx.x == 0) {
        int c = 0;
        const int base = u * a.maxm;
        for (int i = 0; i < a.maxm && i < 16; ++i) {
            const int p = a.members[base + i];
            if (p < 0) break;
            s_mem[c++] = p;
        }
        s_cnt = c;
    }
    lds_barrier();
    const int cnt = s_cnt;
    if (cnt <= 0) return;

    __shared__ M24MoeDecGuSm sm;
    f32x8 acc[2] = {f32x8{}, f32x8{}};
    if constexpr (MODE == 8) {
        m24_moe_dec_gu_kloop_exec<8>(a, sm, s_mem, e, nb, split, mat, wn, m, h, lane, cnt, acc);
    } else if constexpr (MODE == 12) {
        m24_moe_dec_gu_kloop_exec<12>(a, sm, s_mem, e, nb, split, mat, wn, m, h, lane, cnt, acc);
    } else if (k2 == 8) {
        m24_moe_dec_gu_kloop_exec<8>(a, sm, s_mem, e, nb, split, mat, wn, m, h, lane, cnt, acc);
    } else {
        m24_moe_dec_gu_kloop_exec<12>(a, sm, s_mem, e, nb, split, mat, wn, m, h, lane, cnt, acc);
    }

    const int col0 = nb * 128 + 4 * lane;
    const int n_hp = (cnt > 8) ? 2 : 1;
    if (a.SK == 1) {
        for (int hp = 0; hp < n_hp; ++hp) {
            lds_barrier();
            if (h == hp) {
#pragma unroll
                for (int t = 0; t < 2; ++t) {
                    const int col = wn * 32 + t * 16 + m;
#pragma unroll
                    for (int r = 0; r < 8; ++r) sm.epi[mat][r][col] = acc[t][r];
                }
            }
            lds_barrier();
            const int r = hp * 8 + wave;
            if (r < cnt) {
                const int p = s_mem[r];
                float svg[4], svu[4], sud[4];
                load4_f16(a.svh_g, static_cast<long long>(e) * a.N + col0, svg);
                load4_f16(a.svh_u, static_cast<long long>(e) * a.N + col0, svu);
                load4_f16(a.suh_d, static_cast<long long>(e) * a.N + col0, sud);
                const f32x4 ug = *reinterpret_cast<const f32x4*>(&sm.epi[0][wave][4 * lane]);
                const f32x4 uu = *reinterpret_cast<const f32x4*>(&sm.epi[1][wave][4 * lane]);
                float vg[4] = {ug[0], ug[1], ug[2], ug[3]};
                float vu[4] = {uu[0], uu[1], uu[2], uu[3]};
                fwht128(vg, lane);
                fwht128(vu, lane);
                float vd[4];
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    vd[j] = silu_f32(vg[j] * kHadScale * svg[j], vu[j] * kHadScale * svu[j], a.limit) * sud[j];
                fwht128(vd, lane);
                vd[0] *= kHadScale; vd[1] *= kHadScale; vd[2] *= kHadScale; vd[3] *= kHadScale;
                float am = fmaxf(fmaxf(fabsf(vd[0]), fabsf(vd[1])), fmaxf(fabsf(vd[2]), fabsf(vd[3])));
                am = wave_max_f32(am);
                const float sc = am > 0.f ? (am * (1.f / 127.f)) : 0.f;
                const float inv = am > 0.f ? (127.f / am) : 0.f;
                int dummy = 0;
                *reinterpret_cast<uint32_t*>(a.xd_q + static_cast<long long>(p) * a.N + col0) = quant4_i8(vd, inv, dummy);
                if (lane == 0) a.xd_sc[static_cast<long long>(p) * n_nb + nb] = sc * kW8Scale;
            }
        }
    } else {
        const int slot_id = raw_u * n_nb + nb;
        const long long s_stride = static_cast<long long>(2) * a.maxm * 128;
        float* z_blk = a.z + static_cast<long long>(slot_id) * a.SK * s_stride;
        for (int hp = 0; hp < n_hp; ++hp) {
            lds_barrier();
            if (h == hp) {
#pragma unroll
                for (int t = 0; t < 2; ++t) {
                    const int col = wn * 32 + t * 16 + m;
#pragma unroll
                    for (int r = 0; r < 8; ++r) sm.epi[mat][r][col] = acc[t][r];
                }
            }
            lds_barrier();
            const int r = hp * 8 + wave;
            if (r < cnt) {
                *reinterpret_cast<f32x4*>(z_blk + split * s_stride + r * 128 + 4 * lane) =
                    *reinterpret_cast<const f32x4*>(&sm.epi[0][wave][4 * lane]);
                *reinterpret_cast<f32x4*>(z_blk + split * s_stride + (a.maxm + r) * 128 + 4 * lane) =
                    *reinterpret_cast<const f32x4*>(&sm.epi[1][wave][4 * lane]);
            }
        }
        __shared__ unsigned int last;
        __threadfence();
        lds_barrier();
        if (threadIdx.x == 0) {
            const unsigned int prev = atomicAdd(&a.flags[slot_id], 1u);
            last = (prev + 1u == static_cast<unsigned int>(a.SK)) ? 1u : 0u;
            if (last) a.flags[slot_id] = 0u;
        }
        lds_barrier();
        if (!last) return;
        float svg[4], svu[4], sud[4];
        load4_f16(a.svh_g, static_cast<long long>(e) * a.N + col0, svg);
        load4_f16(a.svh_u, static_cast<long long>(e) * a.N + col0, svu);
        load4_f16(a.suh_d, static_cast<long long>(e) * a.N + col0, sud);
        for (int r = wave; r < cnt; r += 8) {
            const int p = s_mem[r];
            float vg[4] = {0.f, 0.f, 0.f, 0.f};
            float vu[4] = {0.f, 0.f, 0.f, 0.f};
            for (int sk = 0; sk < a.SK; ++sk) {
                const f32x4 qg = *reinterpret_cast<const f32x4*>(z_blk + sk * s_stride + r * 128 + 4 * lane);
                const f32x4 qu = *reinterpret_cast<const f32x4*>(z_blk + sk * s_stride + (a.maxm + r) * 128 + 4 * lane);
                vg[0] += qg[0]; vg[1] += qg[1]; vg[2] += qg[2]; vg[3] += qg[3];
                vu[0] += qu[0]; vu[1] += qu[1]; vu[2] += qu[2]; vu[3] += qu[3];
            }
            fwht128(vg, lane);
            fwht128(vu, lane);
            float vd[4];
#pragma unroll
            for (int j = 0; j < 4; ++j)
                vd[j] = silu_f32(vg[j] * kHadScale * svg[j], vu[j] * kHadScale * svu[j], a.limit) * sud[j];
            fwht128(vd, lane);
            vd[0] *= kHadScale; vd[1] *= kHadScale; vd[2] *= kHadScale; vd[3] *= kHadScale;
            float am = fmaxf(fmaxf(fabsf(vd[0]), fabsf(vd[1])), fmaxf(fabsf(vd[2]), fabsf(vd[3])));
            am = wave_max_f32(am);
            const float sc = am > 0.f ? (am * (1.f / 127.f)) : 0.f;
            const float inv = am > 0.f ? (127.f / am) : 0.f;
            int dummy = 0;
            *reinterpret_cast<uint32_t*>(a.xd_q + static_cast<long long>(p) * a.N + col0) = quant4_i8(vd, inv, dummy);
            if (lane == 0) a.xd_sc[static_cast<long long>(p) * n_nb + nb] = sc * kW8Scale;
        }
    }
#else
    (void)a;
    __builtin_trap();
#endif
}

union M24MoeDecDnSm {
    struct { int8_t xs[64 * 128]; float xsc[64]; } k;
    float red[2][8][128];
};

template <int K2>
__device__ __forceinline__ void m24_moe_dec_dn_kloop_exec(
    const Exl3M24MoeDecDnArgs& a, M24MoeDecDnSm& sm, const int* s_mem,
    int e, int nb, int wave, int wn, int wk, int m, int h, int lane, int cnt, f32x8 (&acc)[2]) {
#if TF_DEVICE_WMMA_GFX12
    constexpr int TW = 4 * K2;
    const uint32_t* td = uniform_ptr(reinterpret_cast<const uint32_t*>(a.tp_d[e]));
    const long long stride_k = a.packed_nb ? static_cast<long long>(8 * TW) : static_cast<long long>(a.D >> 4) * TW;
    const long long stride_nb = a.packed_nb ? static_cast<long long>(a.K >> 4) * (8 * TW) : static_cast<long long>(8 * TW);
    const int n_kb = a.K >> 7;
    const int mr = (m < cnt) ? m : 0;
    const int max_kb = 64 / cnt;
    const uint32_t* t_nb = td + static_cast<long long>(nb) * stride_nb;

    for (int kb0 = 0; kb0 < n_kb; kb0 += max_kb) {
        const int cur_kb = min(max_kb, n_kb - kb0);
        const int jobs = cur_kb * cnt;
        if (kb0 > 0) lds_barrier();
        uint32_t pre0 = 0u, pre1 = 0u, pre2 = 0u, pre3 = 0u;
        if (wk < cur_kb * 8) {
            const uint32_t* w0 = t_nb + static_cast<long long>(kb0 * 8 + wk) * stride_k + (wn * 2) * TW;
            m24_prefetch_w0<K2>(w0, lane, pre0, pre1, pre2, pre3);
        }
        for (int j = wave; j < jobs; j += 8) {
            const int lkb = j / cnt;
            const int r = j - lkb * cnt;
            const int kb = kb0 + lkb;
            const int p = s_mem[r];
            *reinterpret_cast<uint32_t*>(sm.k.xs + j * 128 + 4 * lane) =
                *gl(reinterpret_cast<const uint32_t*>(a.xd_q + static_cast<long long>(p) * a.K + kb * 128 + 4 * lane));
            if (lane == 0) sm.k.xsc[j] = a.xd_sc[static_cast<long long>(p) * n_kb + kb];
        }
        lds_barrier();
        m24_dec_kloop_i8<K2, 2, true>(t_nb, stride_k, kb0, wn, sm.k.xs, sm.k.xsc, cur_kb, cnt, cnt, mr, wk, h, lane, acc, pre0, pre1, pre2, pre3);
    }
#endif
}

// 128-col deduplicated MoE down_proj decode: MODE=8 (all K=4), MODE=12 (all K=6), MODE=0 (mixed).
// Schedules u = uc-1 (shared expert, longest-pole cnt=M) at raw_u==0 so it runs in Wave 0 hidden behind routed experts.
template <int MODE>
__device__ __forceinline__ void m24_moe_dec_dn_i8_body(const Exl3M24MoeDecDnArgs& a) {
#if TF_DEVICE_WMMA_GFX12
    const int n_nb = a.D >> 7;
    const int nb = static_cast<int>(blockIdx.x) % n_nb;
    const int raw_u = static_cast<int>(blockIdx.x) / n_nb;
    const int uc = uniform_i32(a.ucount[0]);
    if (raw_u >= uc) return;
    const int u = (raw_u == 0) ? (uc - 1) : (raw_u - 1);
    const int e = uniform_i32(a.uids[u]);
    const int k2 = (MODE != 0) ? MODE : uniform_i32(a.k2_d[e]);
    const int wave = uniform_i32(threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int wn = wave >> 1, wk = wave & 1;
    const int m = lane & 15, h = lane >> 4;

    __shared__ int s_mem[16];
    __shared__ int s_cnt;
    __shared__ int s_last;
    if (threadIdx.x == 0) {
        int c = 0;
        const int base = u * a.maxm;
        for (int i = 0; i < a.maxm && i < 16; ++i) {
            const int p = a.members[base + i];
            if (p < 0) break;
            s_mem[c++] = p;
        }
        s_cnt = c;
    }
    lds_barrier();
    const int cnt = s_cnt;
    const int col0 = nb * 128 + 4 * lane;
    if (cnt > 0) {
        __shared__ M24MoeDecDnSm sm;
        f32x8 acc[2] = {f32x8{}, f32x8{}};
        if constexpr (MODE == 8) {
            m24_moe_dec_dn_kloop_exec<8>(a, sm, s_mem, e, nb, wave, wn, wk, m, h, lane, cnt, acc);
        } else if constexpr (MODE == 12) {
            m24_moe_dec_dn_kloop_exec<12>(a, sm, s_mem, e, nb, wave, wn, wk, m, h, lane, cnt, acc);
        } else if (k2 == 8) {
            m24_moe_dec_dn_kloop_exec<8>(a, sm, s_mem, e, nb, wave, wn, wk, m, h, lane, cnt, acc);
        } else {
            m24_moe_dec_dn_kloop_exec<12>(a, sm, s_mem, e, nb, wave, wn, wk, m, h, lane, cnt, acc);
        }
        float sv[4];
        load4_f16(a.svh_d, static_cast<long long>(e) * a.D + col0, sv);
        const int n_hp = (cnt > 8) ? 2 : 1;
        for (int hp = 0; hp < n_hp; ++hp) {
            lds_barrier();
            if (h == hp) {
#pragma unroll
                for (int t = 0; t < 2; ++t) {
                    const int col = wn * 32 + t * 16 + m;
#pragma unroll
                    for (int r = 0; r < 8; ++r) sm.red[wk][r][col] = acc[t][r];
                }
            }
            lds_barrier();
            const int r = hp * 8 + wave;
            if (r < cnt) {
                const int p = s_mem[r];
                const f32x4 u0 = *reinterpret_cast<const f32x4*>(&sm.red[0][wave][4 * lane]);
                const f32x4 u1 = *reinterpret_cast<const f32x4*>(&sm.red[1][wave][4 * lane]);
                float v[4] = {u0[0] + u1[0], u0[1] + u1[1], u0[2] + u1[2], u0[3] + u1[3]};
                fwht128(v, lane);
                float o4[4] = {v[0] * kHadScale * sv[0], v[1] * kHadScale * sv[1],
                               v[2] * kHadScale * sv[2], v[3] * kHadScale * sv[3]};
                store4_out(a.y, a.y_kind, static_cast<long long>(p) * a.D + col0, o4);
            }
        }
    }
    if (a.out == nullptr) return;
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    lds_barrier();
    if (threadIdx.x == 0) {
        const unsigned int prev = __scoped_atomic_fetch_add(&a.flags[nb], 1u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
        s_last = (static_cast<int>(prev) + 1 == uc) ? 1 : 0;
        if (s_last) __scoped_atomic_store_n(&a.flags[nb], 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
    }
    lds_barrier();
    if (!s_last) return;
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
    const float* yf = static_cast<const float*>(a.y);
    for (int row = wave; row < a.maxm; row += 8) {
        float acc4[4] = {0.f, 0.f, 0.f, 0.f};
        for (int s = 0; s < a.slots; ++s) {
            const float w = a.wts[row * a.slots + s];
            const f32x4 y4 = *reinterpret_cast<const f32x4*>(yf + (static_cast<long long>(row) * a.slots + s) * a.D + col0);
            acc4[0] += y4[0] * w;
            acc4[1] += y4[1] * w;
            acc4[2] += y4[2] * w;
            acc4[3] += y4[3] * w;
        }
        store4_out(a.out, a.out_kind, static_cast<long long>(row) * a.D + col0, acc4);
    }
#else
    (void)a;
    __builtin_trap();
#endif
}
