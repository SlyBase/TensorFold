#pragma once

// Fused per-expert gfx12 FP16 WMMA MoE Gate+Up (SK=4) + Down + Last-Slot Combine in ONE launch (M=1..16, K=2048, N=512).
// Persistent <=12-slot grid (n_slots * 16 <= 192 co-resident WGs) x 256T: deadlock-free dynamic work-stealing across
// experts with 1.5MB L2-resident z_gu and hot L2 xd handoff. 0-ULP M=1==M=16, 0 spills.

#include "experts_wmma.hpp"

namespace tf_exl3 {

struct Exl3MoeWmmaGuDnArgs {
    const void* x;
    const __half* suh_g;
    const __half* suh_u;
    const uint64_t* tp_g;
    const uint64_t* tp_u;
    const int* k2_g;
    const int* k2_u;
    const __half* svh_g;
    const __half* svh_u;
    const __half* suh_d;
    __half* xd;
    float* z_gu;
    const uint64_t* tp_d;
    const int* k2_d;
    const __half* svh_d;
    const int* uids;
    const int* ucount;
    const int* members;
    float* y_out;
    void* out;
    const float* comb_wts;
    unsigned int* flags;
    int x_kind;
    int out_kind;
    int slots;
    int maxm;
    int K;
    int N;
    int n_slots;
    int gu_strips;
    int dn_strips;
    float limit;
};

#if TF_DEVICE_WMMA_GFX12

union MoeWmmaGuDnSm {
    struct {
        __attribute__((aligned(16))) _Float16 xs[2][16 * kMoeWmmaLdx];
        __attribute__((aligned(16))) uint32_t ws[8][128];
    } gu_k;
    MoeWmmaDnSm dn;
    int flag_tmp;
};

template <int K2>
__device__ __forceinline__ void moe_wmma_gu_kloop(const Exl3MoeWmmaGuDnArgs& a, MoeWmmaGuDnSm& sm, const int* s_mem,
                                                  int e, int nb_gu, int split, int wave, int mat, int wn, int m, int h,
                                                  int lane, int cnt, tf::exl3::f32x8 (&acc)[2]) {
    constexpr int TW = 4 * K2;
    constexpr int W = 2 * TW;
    using PF = MoeTilePrefetch<K2>;
    using Vec = typename PF::Vec;

    const uint32_t* t_mat = moe_wmma_uptr((mat ? a.tp_u : a.tp_g)[e]);
    const __half* suh_m = mat ? a.suh_u : a.suh_g;
    const long long sk_ = a.gu_strips ? (8LL * TW) : (static_cast<long long>(a.N >> 4) * TW);
    const long long snb = a.gu_strips ? (static_cast<long long>(a.K >> 4) * 8LL * TW) : (8LL * TW);
    const int kslice = a.K >> 2;
    const int k0 = split * kslice;
    const int kb_start = k0 >> 7;
    const int n_kb = kslice >> 7;
    const int mr = (m < cnt) ? m : 0;
    const int max_kb = 16 / cnt;

    const tf::exl3::CompactWin<K2> win(lane);
    const uint32_t* t_nb = t_mat + static_cast<long long>(nb_gu) * snb + static_cast<long long>(wn) * W;

    for (int kb0 = 0; kb0 < n_kb; kb0 += max_kb) {
        const int cur_kb = min(max_kb, n_kb - kb0);
        const int jobs = cur_kb * cnt;
        const int mine = cur_kb << 3;
        const uint32_t* strip = t_nb + static_cast<long long>((kb_start + kb0) * 8) * sk_;
        auto fetch = [&](int jj) -> Vec {
            const int cl = (jj < mine) ? jj : (mine - 1);
            return PF::load(strip + static_cast<long long>(cl) * sk_, lane);
        };
        if (kb0 > 0) lds_barrier();
        Vec pf0 = fetch(0);
        Vec pf1 = fetch(1);
        for (int j = wn; j < jobs; j += 4) {
            const int lkb = j / cnt;
            const int r = j - lkb * cnt;
            const int kbase = k0 + (kb0 + lkb) * 128;
            const int tok = s_mem[r] / a.slots;
            float vx[4], vs[4];
            load4_x(a.x, a.x_kind, static_cast<long long>(tok) * a.K + kbase + 4 * lane, vx);
            load4_h(suh_m, static_cast<long long>(e) * a.K + kbase + 4 * lane, vs);
            float v[4] = {vx[0] * vs[0], vx[1] * vs[1], vx[2] * vs[2], vx[3] * vs[3]};
            fwht128(v, lane);
            const __half2 h0 = __halves2half2(__float2half_rn(v[0] * kHadScale), __float2half_rn(v[1] * kHadScale));
            const __half2 h1 = __halves2half2(__float2half_rn(v[2] * kHadScale), __float2half_rn(v[3] * kHadScale));
            *reinterpret_cast<uint2*>(&sm.gu_k.xs[mat][j * kMoeWmmaLdx + 4 * lane]) =
                make_uint2(__builtin_bit_cast(uint32_t, h0), __builtin_bit_cast(uint32_t, h1));
        }
        lds_barrier();
        for (int lkb = 0; lkb < cur_kb; ++lkb) {
            const int row_base = (lkb * cnt + mr) * kMoeWmmaLdx + 8 * h;
#pragma unroll
            for (int kk = 0; kk < 8; kk += 2) {
                const int jj0 = lkb * 8 + kk;
                __builtin_amdgcn_wave_barrier();
                PF::store_ws(sm.gu_k.ws[wave], lane, pf0);
                pf0 = fetch(jj0 + 2);
                __builtin_amdgcn_wave_barrier();
                const tf::exl3::f16x8 xa0 =
                    *reinterpret_cast<const tf::exl3::f16x8*>(&sm.gu_k.xs[mat][row_base + kk * 16]);
                {
                    const tf::exl3::f16x8 b00 = decode_tile_b_dn<K2>(&sm.gu_k.ws[wave][0], win);
                    acc[0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(xa0, b00, acc[0]);
                    __builtin_amdgcn_sched_barrier(0);
                    const tf::exl3::f16x8 b01 = decode_tile_b_dn<K2>(&sm.gu_k.ws[wave][PF::TILE1_OFF], win);
                    acc[1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(xa0, b01, acc[1]);
                }

                const int jj1 = jj0 + 1;
                __builtin_amdgcn_wave_barrier();
                PF::store_ws(sm.gu_k.ws[wave], lane, pf1);
                pf1 = fetch(jj1 + 2);
                __builtin_amdgcn_wave_barrier();
                const tf::exl3::f16x8 xa1 =
                    *reinterpret_cast<const tf::exl3::f16x8*>(&sm.gu_k.xs[mat][row_base + (kk + 1) * 16]);
                {
                    const tf::exl3::f16x8 b10 = decode_tile_b_dn<K2>(&sm.gu_k.ws[wave][0], win);
                    acc[0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(xa1, b10, acc[0]);
                    __builtin_amdgcn_sched_barrier(0);
                    const tf::exl3::f16x8 b11 = decode_tile_b_dn<K2>(&sm.gu_k.ws[wave][PF::TILE1_OFF], win);
                    acc[1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(xa1, b11, acc[1]);
                }
            }
        }
    }
}

template <int MODE>
__device__ __forceinline__ void moe_wmma_gudn_body(const Exl3MoeWmmaGuDnArgs& arg) {
    __shared__ Exl3MoeWmmaGuDnArgs a;
    if (threadIdx.x < static_cast<int>(sizeof(Exl3MoeWmmaGuDnArgs) / sizeof(uint32_t))) {
        reinterpret_cast<uint32_t*>(&a)[threadIdx.x] = reinterpret_cast<const uint32_t*>(&arg)[threadIdx.x];
    }
    lds_barrier();

    const int bx = static_cast<int>(blockIdx.x);
    const int slot = bx >> 4;
    const int uc = (a.ucount != nullptr) ? __builtin_amdgcn_readfirstlane(a.ucount[0]) : a.slots;
    if (slot >= uc) return;

    constexpr int kMaxSlots = 16;
    constexpr int kSlotDone = 128;
    constexpr int kSlotPast = 160;
    constexpr int kSlotClaim = 192;
    constexpr int kSlotU = 224;
    constexpr int kSlotRead = 256;
    constexpr int kWorkCtr = 288;
    constexpr int kSlotsDone = 289;
    constexpr int kDnComb = 320;

    __shared__ int s_mem[16];
    __shared__ int s_cnt;
    __shared__ MoeWmmaGuDnSm sm;

    int raw_u = slot;
    for (int iter = 0;; ++iter) {
        const int nb_dn = static_cast<int>(blockIdx.x) & 15;
        const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5);
        const int lane = threadIdx.x & 31;
        const int m = lane & 15, h = lane >> 4;
        const int nb_gu = nb_dn & 3;
        const int split = nb_dn >> 2;
        const int mat = wave >> 2;
        const int wn = wave & 3;
        const int wn_d = wave >> 1, wk_d = wave & 1;
        const int col0 = nb_dn * 128 + 4 * lane;
        const int col_gu = nb_gu * 128 + 4 * lane;
        const int n_slots = a.n_slots;
        const int bank = iter & 1;
        const int sb = bank * kMaxSlots + slot;
        const int slot_id = slot * 4 + nb_gu;
        const int gu_flg = bank * 64 + slot_id;
        const long long s_stride = static_cast<long long>(2) * a.maxm * 128;
        float* z_blk = const_cast<float*>(tf::exl3::uniform_ptr(a.z_gu)) + static_cast<long long>(slot_id) * 4 * s_stride;
        unsigned int* flg = const_cast<unsigned int*>(tf::exl3::uniform_ptr(a.flags));
        const int u = (raw_u == 0) ? (uc - 1) : (raw_u - 1);
        const int e = __builtin_amdgcn_readfirstlane(a.uids[u]);
        if (threadIdx.x == 0) {
            if (a.ucount == nullptr) {
                s_mem[0] = u;
                s_cnt = 1;
            } else {
                int c = 0;
                const int base = u * a.maxm;
                for (int i = 0; i < a.maxm && i < 16; ++i) {
                    const int p = a.members[base + i];
                    if (p < 0) break;
                    s_mem[c++] = p;
                }
                s_cnt = c;
            }
        }
        lds_barrier();
        const int cnt = s_cnt;

        // Stage 1: Gate+Up (SK=4: 4 nb_gu x 4 splits = 16 WGs/slot)
        if (cnt > 0) {
            const int k2g = __builtin_amdgcn_readfirstlane((mat ? a.k2_u : a.k2_g)[e]);
            tf::exl3::f32x8 acc[2] = {tf::exl3::f32x8{}, tf::exl3::f32x8{}};
            if constexpr (MODE == 8) {
                if (k2g == 8) moe_wmma_gu_kloop<8>(a, sm, s_mem, e, nb_gu, split, wave, mat, wn, m, h, lane, cnt, acc);
                else moe_wmma_gu_kloop<16>(a, sm, s_mem, e, nb_gu, split, wave, mat, wn, m, h, lane, cnt, acc);
            } else if constexpr (MODE == 10) {
                if (k2g == 10) moe_wmma_gu_kloop<10>(a, sm, s_mem, e, nb_gu, split, wave, mat, wn, m, h, lane, cnt, acc);
                else moe_wmma_gu_kloop<16>(a, sm, s_mem, e, nb_gu, split, wave, mat, wn, m, h, lane, cnt, acc);
            } else {
                if (k2g == 8) moe_wmma_gu_kloop<8>(a, sm, s_mem, e, nb_gu, split, wave, mat, wn, m, h, lane, cnt, acc);
                else if (k2g == 10) moe_wmma_gu_kloop<10>(a, sm, s_mem, e, nb_gu, split, wave, mat, wn, m, h, lane, cnt, acc);
                else if (k2g == 12) moe_wmma_gu_kloop<12>(a, sm, s_mem, e, nb_gu, split, wave, mat, wn, m, h, lane, cnt, acc);
                else moe_wmma_gu_kloop<16>(a, sm, s_mem, e, nb_gu, split, wave, mat, wn, m, h, lane, cnt, acc);
            }

            const int n_hp = (cnt > 8) ? 2 : 1;
            for (int hp = 0; hp < n_hp; ++hp) {
                lds_barrier();
                if (h == hp) {
#pragma unroll
                    for (int t = 0; t < 2; ++t) {
                        const int col = wn * 32 + t * 16 + m;
#pragma unroll
                        for (int r = 0; r < 8; ++r) sm.dn.red[mat][r][col] = acc[t][r];
                    }
                }
                lds_barrier();
                const int r = hp * 8 + wave;
                if (r < cnt) {
                    *reinterpret_cast<float4*>(z_blk + split * s_stride + r * 128 + 4 * lane) =
                        *reinterpret_cast<const float4*>(&sm.dn.red[0][wave][4 * lane]);
                    *reinterpret_cast<float4*>(z_blk + split * s_stride + (a.maxm + r) * 128 + 4 * lane) =
                        *reinterpret_cast<const float4*>(&sm.dn.red[1][wave][4 * lane]);
                }
            }
            __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
            lds_barrier();
            if (threadIdx.x == 0) {
                const unsigned int prev =
                    __scoped_atomic_fetch_add(&flg[gu_flg], 1u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
                sm.flag_tmp = (prev == 3u) ? 1 : 0;
                if (sm.flag_tmp) __scoped_atomic_store_n(&flg[gu_flg], 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
            }
            lds_barrier();
            if (sm.flag_tmp) {
                __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE);
                const long long eo = static_cast<long long>(e) * a.N + col_gu;
                float sg[4], su[4], sd[4];
                load4_h(a.svh_g, eo, sg);
                load4_h(a.svh_u, eo, su);
                load4_h(a.suh_d, eo, sd);
                for (int r = wave; r < cnt; r += 8) {
                    const int p = s_mem[r];
                    float gv[4] = {0.f, 0.f, 0.f, 0.f};
                    float uv[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
                    for (int sk = 0; sk < 4; ++sk) {
                        const float4 qg = *gl(reinterpret_cast<const float4*>(z_blk + sk * s_stride + r * 128 + 4 * lane));
                        const float4 qu = *gl(reinterpret_cast<const float4*>(z_blk + sk * s_stride + (a.maxm + r) * 128 + 4 * lane));
                        gv[0] += qg.x; gv[1] += qg.y; gv[2] += qg.z; gv[3] += qg.w;
                        uv[0] += qu.x; uv[1] += qu.y; uv[2] += qu.z; uv[3] += qu.w;
                    }
                    fwht128(gv, lane);
                    fwht128(uv, lane);
                    float v[4];
#pragma unroll
                    for (int j = 0; j < 4; ++j)
                        v[j] = moe_wmma_swiglu(gv[j] * kHadScale * sg[j], uv[j] * kHadScale * su[j], a.limit) * sd[j];
                    fwht128(v, lane);
                    float out4[4] = {v[0] * kHadScale, v[1] * kHadScale, v[2] * kHadScale, v[3] * kHadScale};
                    store4_h(a.xd, static_cast<long long>(p) * a.N + col_gu, out4);
                }
                __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
                lds_barrier();
                if (threadIdx.x == 0)
                    __scoped_atomic_fetch_add(&flg[kSlotDone + sb], 1u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
            }

            if (threadIdx.x == 0) {
                while (__scoped_atomic_load_n(&flg[kSlotDone + sb], __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE) < 4u)
                    __builtin_amdgcn_s_sleep(1);
                if (__scoped_atomic_fetch_add(&flg[kSlotPast + sb], 1u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE) == 15u) {
                    __scoped_atomic_store_n(&flg[kSlotDone + sb], 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
                    __scoped_atomic_store_n(&flg[kSlotPast + sb], 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
                }
            }
            lds_barrier();
            __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE);
        }

        // Stage 2: Down (16 nb_dn = 16 WGs/slot) + Last-Slot Combine
        if (cnt > 0) {
            Exl3MoeWmmaDnArgs da;
            da.xd = a.xd; da.tp_d = a.tp_d; da.k2_d = a.k2_d; da.svh_d = a.svh_d;
            da.uids = a.uids; da.ucount = a.ucount; da.members = a.members; da.wts = nullptr;
            da.y_out = a.y_out; da.out = a.out; da.comb_wts = a.comb_wts; da.flags = flg + kDnComb;
            da.out_kind = a.out_kind; da.slots = a.slots; da.maxm = a.maxm;
            da.K = a.N; da.D = a.K; da.strips = a.dn_strips;

            const int k2d = __builtin_amdgcn_readfirstlane(a.k2_d[e]);
            tf::exl3::f32x8 acc[2] = {tf::exl3::f32x8{}, tf::exl3::f32x8{}};
            if constexpr (MODE == 8) {
                if (k2d == 8) moe_wmma_dn_kloop<8>(da, sm.dn, s_mem, e, nb_dn, wave, wn_d, wk_d, m, h, lane, cnt, acc);
                else moe_wmma_dn_kloop<16>(da, sm.dn, s_mem, e, nb_dn, wave, wn_d, wk_d, m, h, lane, cnt, acc);
            } else if constexpr (MODE == 10) {
                if (k2d == 10) moe_wmma_dn_kloop<10>(da, sm.dn, s_mem, e, nb_dn, wave, wn_d, wk_d, m, h, lane, cnt, acc);
                else moe_wmma_dn_kloop<16>(da, sm.dn, s_mem, e, nb_dn, wave, wn_d, wk_d, m, h, lane, cnt, acc);
            } else {
                if (k2d == 8) moe_wmma_dn_kloop<8>(da, sm.dn, s_mem, e, nb_dn, wave, wn_d, wk_d, m, h, lane, cnt, acc);
                else if (k2d == 10) moe_wmma_dn_kloop<10>(da, sm.dn, s_mem, e, nb_dn, wave, wn_d, wk_d, m, h, lane, cnt, acc);
                else if (k2d == 12) moe_wmma_dn_kloop<12>(da, sm.dn, s_mem, e, nb_dn, wave, wn_d, wk_d, m, h, lane, cnt, acc);
                else moe_wmma_dn_kloop<16>(da, sm.dn, s_mem, e, nb_dn, wave, wn_d, wk_d, m, h, lane, cnt, acc);
            }

            float sv[4];
            load4_h(a.svh_d, static_cast<long long>(e) * a.K + col0, sv);
            const int n_hp = (cnt > 8) ? 2 : 1;
            for (int hp = 0; hp < n_hp; ++hp) {
                lds_barrier();
                if (h == hp) {
#pragma unroll
                    for (int t = 0; t < 2; ++t) {
                        const int col = wn_d * 32 + t * 16 + m;
#pragma unroll
                        for (int r = 0; r < 8; ++r) sm.dn.red[wk_d][r][col] = acc[t][r];
                    }
                }
                lds_barrier();
                const int r = hp * 8 + wave;
                if (r < cnt) {
                    const int p = s_mem[r];
                    const float4 u0 = *reinterpret_cast<const float4*>(&sm.dn.red[0][wave][4 * lane]);
                    const float4 u1 = *reinterpret_cast<const float4*>(&sm.dn.red[1][wave][4 * lane]);
                    float v[4] = {u0.x + u1.x, u0.y + u1.y, u0.z + u1.z, u0.w + u1.w};
                    fwht128(v, lane);
                    *reinterpret_cast<float4*>(a.y_out + static_cast<long long>(p) * a.K + col0) = make_float4(
                        v[0] * kHadScale * sv[0], v[1] * kHadScale * sv[1],
                        v[2] * kHadScale * sv[2], v[3] * kHadScale * sv[3]);
                }
            }
            if (a.out != nullptr && a.flags != nullptr) {
                __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
                lds_barrier();
                if (threadIdx.x == 0) {
                    const unsigned int prev =
                        __scoped_atomic_fetch_add(&flg[kDnComb + nb_dn], 1u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
                    sm.flag_tmp = (static_cast<int>(prev) + 1 == uc) ? 1 : 0;
                    if (sm.flag_tmp) __scoped_atomic_store_n(&flg[kDnComb + nb_dn], 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
                }
                lds_barrier();
                if (sm.flag_tmp) {
                    __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE);
                    for (int row = wave; row < a.maxm; row += 8) {
                        float acc4[4] = {0.f, 0.f, 0.f, 0.f};
                        for (int sl = 0; sl < a.slots; ++sl) {
                            const float w = a.comb_wts[static_cast<long long>(row) * a.slots + sl];
                            const float4 q = *gl(reinterpret_cast<const float4*>(
                                a.y_out + (static_cast<long long>(row) * a.slots + sl) * a.K + col0));
                            acc4[0] += q.x * w; acc4[1] += q.y * w; acc4[2] += q.z * w; acc4[3] += q.w * w;
                        }
                        store4_y(a.out, a.out_kind, static_cast<long long>(row) * a.K + col0, acc4);
                    }
                }
            }
        }

        if (uc <= n_slots) break;
        lds_barrier();
        if (threadIdx.x == 0) {
            if (__scoped_atomic_fetch_add(&flg[kSlotClaim + sb], 1u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE) == 0u) {
                const unsigned int nu = static_cast<unsigned int>(n_slots) +
                    __scoped_atomic_fetch_add(&flg[kWorkCtr], 1u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
                __scoped_atomic_store_n(&flg[kSlotU + sb], nu + 1u, __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
            }
            unsigned int u1;
            while ((u1 = __scoped_atomic_load_n(&flg[kSlotU + sb], __ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE)) == 0u)
                __builtin_amdgcn_s_sleep(1);
            sm.flag_tmp = static_cast<int>(u1 - 1u);
            if (__scoped_atomic_fetch_add(&flg[kSlotRead + sb], 1u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE) == 15u) {
                __scoped_atomic_store_n(&flg[kSlotU + sb], 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
                __scoped_atomic_store_n(&flg[kSlotClaim + sb], 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
                __scoped_atomic_store_n(&flg[kSlotRead + sb], 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
            }
        }
        lds_barrier();
        raw_u = sm.flag_tmp;
        if (raw_u >= uc) {
            if (threadIdx.x == 0 &&
                __scoped_atomic_fetch_add(&flg[kSlotsDone], 1u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE) + 1u ==
                    static_cast<unsigned int>(n_slots * 16)) {
                __scoped_atomic_store_n(&flg[kWorkCtr], 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
                __scoped_atomic_store_n(&flg[kSlotsDone], 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
            }
            break;
        }
    }
}

#endif  // TF_DEVICE_WMMA_GFX12


#if TF_DEVICE_WMMA_GFX12
// Multi-row (M=17..128) SK=4 persistent MoE fused Gate+Up+Down with <=16-row member chunking (keeps baseline
// moe_wmma_gudn_body bit-identical for M<=16).
template <int MODE>
__device__ __forceinline__ void moe_wmma_gudn_m32_body(const Exl3MoeWmmaGuDnArgs& arg) {
    __shared__ Exl3MoeWmmaGuDnArgs a;
    if (threadIdx.x < static_cast<int>(sizeof(Exl3MoeWmmaGuDnArgs) / sizeof(uint32_t))) {
        reinterpret_cast<uint32_t*>(&a)[threadIdx.x] = reinterpret_cast<const uint32_t*>(&arg)[threadIdx.x];
    }
    lds_barrier();

    const int bx = static_cast<int>(blockIdx.x);
    const int slot = bx >> 4;
    const int uc = (a.ucount != nullptr) ? __builtin_amdgcn_readfirstlane(a.ucount[0]) : a.slots;
    if (slot >= uc) return;

    constexpr int kMaxSlots = 16;
    constexpr int kSlotDone = 128;
    constexpr int kSlotPast = 160;
    constexpr int kSlotClaim = 192;
    constexpr int kSlotU = 224;
    constexpr int kSlotRead = 256;
    constexpr int kWorkCtr = 288;
    constexpr int kSlotsDone = 289;
    constexpr int kDnComb = 320;

    __shared__ int s_mem_all[128];
    __shared__ int s_cnt;
    __shared__ MoeWmmaGuDnSm sm;

    int raw_u = slot;
    int gu_iter = 0;
    for (int iter = 0;; ++iter) {
        const int nb_dn = static_cast<int>(blockIdx.x) & 15;
        const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5);
        const int lane = threadIdx.x & 31;
        const int m = lane & 15, h = lane >> 4;
        const int nb_gu = nb_dn & 3;
        const int split = nb_dn >> 2;
        const int mat = wave >> 2;
        const int wn = wave & 3;
        const int wn_d = wave >> 1, wk_d = wave & 1;
        const int col0 = nb_dn * 128 + 4 * lane;
        const int col_gu = nb_gu * 128 + 4 * lane;
        const int n_slots = a.n_slots;
        const int slot_bank = iter & 1;
        const int slot_sb = slot_bank * kMaxSlots + slot;
        const int slot_id = slot * 4 + nb_gu;
        const int c_cap = (a.maxm < 16) ? a.maxm : 16;
        const long long s_stride = static_cast<long long>(2) * c_cap * 128;
        float* z_blk = const_cast<float*>(tf::exl3::uniform_ptr(a.z_gu)) + static_cast<long long>(slot_id) * 4 * s_stride;
        unsigned int* flg = const_cast<unsigned int*>(tf::exl3::uniform_ptr(a.flags));
        const int u = (raw_u == 0) ? (uc - 1) : (raw_u - 1);
        const int e = __builtin_amdgcn_readfirstlane(a.uids[u]);
        if (threadIdx.x == 0) {
            if (a.ucount == nullptr) {
                s_mem_all[0] = u;
                s_cnt = 1;
            } else {
                int c = 0;
                const int base = u * a.maxm;
                for (int i = 0; i < a.maxm && i < 128; ++i) {
                    const int p = a.members[base + i];
                    if (p < 0) break;
                    s_mem_all[c++] = p;
                }
                s_cnt = c;
            }
        }
        lds_barrier();
        const int total_cnt = s_cnt;

        for (int c0 = 0; c0 < total_cnt; c0 += 16) {
            const int cnt = ((total_cnt - c0) < 16) ? (total_cnt - c0) : 16;
            const int* s_mem = s_mem_all + c0;
            const int gu_bank = gu_iter & 1;
            const int sb = gu_bank * kMaxSlots + slot;
            const int gu_flg = gu_bank * 64 + slot_id;

            const int k2g = __builtin_amdgcn_readfirstlane((mat ? a.k2_u : a.k2_g)[e]);
            tf::exl3::f32x8 acc[2] = {tf::exl3::f32x8{}, tf::exl3::f32x8{}};
            if constexpr (MODE == 8) {
                if (k2g == 8) moe_wmma_gu_kloop<8>(a, sm, s_mem, e, nb_gu, split, wave, mat, wn, m, h, lane, cnt, acc);
                else moe_wmma_gu_kloop<16>(a, sm, s_mem, e, nb_gu, split, wave, mat, wn, m, h, lane, cnt, acc);
            } else if constexpr (MODE == 10) {
                if (k2g == 10) moe_wmma_gu_kloop<10>(a, sm, s_mem, e, nb_gu, split, wave, mat, wn, m, h, lane, cnt, acc);
                else moe_wmma_gu_kloop<16>(a, sm, s_mem, e, nb_gu, split, wave, mat, wn, m, h, lane, cnt, acc);
            } else {
                if (k2g == 8) moe_wmma_gu_kloop<8>(a, sm, s_mem, e, nb_gu, split, wave, mat, wn, m, h, lane, cnt, acc);
                else if (k2g == 10) moe_wmma_gu_kloop<10>(a, sm, s_mem, e, nb_gu, split, wave, mat, wn, m, h, lane, cnt, acc);
                else if (k2g == 12) moe_wmma_gu_kloop<12>(a, sm, s_mem, e, nb_gu, split, wave, mat, wn, m, h, lane, cnt, acc);
                else moe_wmma_gu_kloop<16>(a, sm, s_mem, e, nb_gu, split, wave, mat, wn, m, h, lane, cnt, acc);
            }

            const int n_hp = (cnt > 8) ? 2 : 1;
            for (int hp = 0; hp < n_hp; ++hp) {
                lds_barrier();
                if (h == hp) {
#pragma unroll
                    for (int t = 0; t < 2; ++t) {
                        const int col = wn * 32 + t * 16 + m;
#pragma unroll
                        for (int r = 0; r < 8; ++r) sm.dn.red[mat][r][col] = acc[t][r];
                    }
                }
                lds_barrier();
                const int r = hp * 8 + wave;
                if (r < cnt) {
                    *reinterpret_cast<float4*>(z_blk + split * s_stride + r * 128 + 4 * lane) =
                        *reinterpret_cast<const float4*>(&sm.dn.red[0][wave][4 * lane]);
                    *reinterpret_cast<float4*>(z_blk + split * s_stride + (c_cap + r) * 128 + 4 * lane) =
                        *reinterpret_cast<const float4*>(&sm.dn.red[1][wave][4 * lane]);
                }
            }
            __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
            lds_barrier();
            if (threadIdx.x == 0) {
                const unsigned int prev =
                    __scoped_atomic_fetch_add(&flg[gu_flg], 1u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
                sm.flag_tmp = (prev == 3u) ? 1 : 0;
                if (sm.flag_tmp) __scoped_atomic_store_n(&flg[gu_flg], 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
            }
            lds_barrier();
            if (sm.flag_tmp) {
                __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE);
                float sg[4], su[4], sd[4];
                load4_h(a.svh_g, static_cast<long long>(e) * a.N + col_gu, sg);
                load4_h(a.svh_u, static_cast<long long>(e) * a.N + col_gu, su);
                load4_h(a.suh_d, static_cast<long long>(e) * a.N + col_gu, sd);
                for (int r = wave; r < cnt; r += 8) {
                    float gv[4] = {0.f, 0.f, 0.f, 0.f};
                    float uv[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
                    for (int sk = 0; sk < 4; ++sk) {
                        const float4 qg = *gl(reinterpret_cast<const float4*>(z_blk + sk * s_stride + r * 128 + 4 * lane));
                        const float4 qu =
                            *gl(reinterpret_cast<const float4*>(z_blk + sk * s_stride + (c_cap + r) * 128 + 4 * lane));
                        gv[0] += qg.x; gv[1] += qg.y; gv[2] += qg.z; gv[3] += qg.w;
                        uv[0] += qu.x; uv[1] += qu.y; uv[2] += qu.z; uv[3] += qu.w;
                    }
                    fwht128(gv, lane);
                    fwht128(uv, lane);
                    float v[4];
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        v[j] = moe_wmma_swiglu(gv[j] * kHadScale * sg[j], uv[j] * kHadScale * su[j], a.limit) * sd[j];
                    }
                    fwht128(v, lane);
                    const int p = s_mem[r];
                    float out4[4] = {v[0] * kHadScale, v[1] * kHadScale, v[2] * kHadScale, v[3] * kHadScale};
                    store4_h(a.xd, static_cast<long long>(p) * a.N + col_gu, out4);
                }
                __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
                lds_barrier();
                if (threadIdx.x == 0) {
                    __scoped_atomic_fetch_add(&flg[kSlotDone + sb], 1u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
                }
            }
            if (threadIdx.x == 0) {
                while (__scoped_atomic_load_n(&flg[kSlotDone + sb], __ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE) < 4u)
                    __builtin_amdgcn_s_sleep(1);
                if (__scoped_atomic_fetch_add(&flg[kSlotPast + sb], 1u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE) == 15u) {
                    __scoped_atomic_store_n(&flg[kSlotDone + sb], 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
                    __scoped_atomic_store_n(&flg[kSlotPast + sb], 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
                }
            }
            lds_barrier();
            __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE);
            ++gu_iter;
        }

        if (total_cnt > 0) {
            Exl3MoeWmmaDnArgs da;
            da.xd = a.xd; da.tp_d = a.tp_d; da.k2_d = a.k2_d; da.svh_d = a.svh_d;
            da.uids = a.uids; da.ucount = a.ucount; da.members = a.members; da.wts = nullptr;
            da.y_out = a.y_out; da.out = a.out; da.comb_wts = a.comb_wts; da.flags = flg + kDnComb;
            da.out_kind = a.out_kind; da.slots = a.slots; da.maxm = a.maxm;
            da.K = a.N; da.D = a.K; da.strips = a.dn_strips;

            const int k2d = __builtin_amdgcn_readfirstlane(a.k2_d[e]);
            float sv[4];
            load4_h(a.svh_d, static_cast<long long>(e) * a.K + col0, sv);
            for (int c0 = 0; c0 < total_cnt; c0 += 16) {
                if (c0 > 0) lds_barrier();
                const int cnt = ((total_cnt - c0) < 16) ? (total_cnt - c0) : 16;
                const int* s_mem = s_mem_all + c0;
                tf::exl3::f32x8 acc[2] = {tf::exl3::f32x8{}, tf::exl3::f32x8{}};
                if constexpr (MODE == 8) {
                    if (k2d == 8) moe_wmma_dn_kloop<8>(da, sm.dn, s_mem, e, nb_dn, wave, wn_d, wk_d, m, h, lane, cnt, acc);
                    else moe_wmma_dn_kloop<16>(da, sm.dn, s_mem, e, nb_dn, wave, wn_d, wk_d, m, h, lane, cnt, acc);
                } else if constexpr (MODE == 10) {
                    if (k2d == 10) moe_wmma_dn_kloop<10>(da, sm.dn, s_mem, e, nb_dn, wave, wn_d, wk_d, m, h, lane, cnt, acc);
                    else moe_wmma_dn_kloop<16>(da, sm.dn, s_mem, e, nb_dn, wave, wn_d, wk_d, m, h, lane, cnt, acc);
                } else {
                    if (k2d == 8) moe_wmma_dn_kloop<8>(da, sm.dn, s_mem, e, nb_dn, wave, wn_d, wk_d, m, h, lane, cnt, acc);
                    else if (k2d == 10) moe_wmma_dn_kloop<10>(da, sm.dn, s_mem, e, nb_dn, wave, wn_d, wk_d, m, h, lane, cnt, acc);
                    else if (k2d == 12) moe_wmma_dn_kloop<12>(da, sm.dn, s_mem, e, nb_dn, wave, wn_d, wk_d, m, h, lane, cnt, acc);
                    else moe_wmma_dn_kloop<16>(da, sm.dn, s_mem, e, nb_dn, wave, wn_d, wk_d, m, h, lane, cnt, acc);
                }

                const int n_hp = (cnt > 8) ? 2 : 1;
                for (int hp = 0; hp < n_hp; ++hp) {
                    lds_barrier();
                    if (h == hp) {
#pragma unroll
                        for (int t = 0; t < 2; ++t) {
                            const int col = wn_d * 32 + t * 16 + m;
#pragma unroll
                            for (int r = 0; r < 8; ++r) sm.dn.red[wk_d][r][col] = acc[t][r];
                        }
                    }
                    lds_barrier();
                    const int r = hp * 8 + wave;
                    if (r < cnt) {
                        const int p = s_mem[r];
                        const float4 u0 = *reinterpret_cast<const float4*>(&sm.dn.red[0][wave][4 * lane]);
                        const float4 u1 = *reinterpret_cast<const float4*>(&sm.dn.red[1][wave][4 * lane]);
                        float v[4] = {u0.x + u1.x, u0.y + u1.y, u0.z + u1.z, u0.w + u1.w};
                        fwht128(v, lane);
                        *reinterpret_cast<float4*>(a.y_out + static_cast<long long>(p) * a.K + col0) = make_float4(
                            v[0] * kHadScale * sv[0], v[1] * kHadScale * sv[1],
                            v[2] * kHadScale * sv[2], v[3] * kHadScale * sv[3]);
                    }
                }
            }
            if (a.out != nullptr && a.flags != nullptr) {
                __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
                lds_barrier();
                if (threadIdx.x == 0) {
                    const unsigned int prev =
                        __scoped_atomic_fetch_add(&flg[kDnComb + nb_dn], 1u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
                    sm.flag_tmp = (static_cast<int>(prev) + 1 == uc) ? 1 : 0;
                    if (sm.flag_tmp) __scoped_atomic_store_n(&flg[kDnComb + nb_dn], 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
                }
                lds_barrier();
                if (sm.flag_tmp) {
                    __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE);
                    for (int row = wave; row < a.maxm; row += 8) {
                        float acc4[4] = {0.f, 0.f, 0.f, 0.f};
                        for (int sl = 0; sl < a.slots; ++sl) {
                            const float w = a.comb_wts[static_cast<long long>(row) * a.slots + sl];
                            const float4 q = *gl(reinterpret_cast<const float4*>(
                                a.y_out + (static_cast<long long>(row) * a.slots + sl) * a.K + col0));
                            acc4[0] += q.x * w; acc4[1] += q.y * w; acc4[2] += q.z * w; acc4[3] += q.w * w;
                        }
                        store4_y(a.out, a.out_kind, static_cast<long long>(row) * a.K + col0, acc4);
                    }
                }
            }
        }

        if (uc <= n_slots) break;
        lds_barrier();
        if (threadIdx.x == 0) {
            if (__scoped_atomic_fetch_add(&flg[kSlotClaim + slot_sb], 1u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE) == 0u) {
                const unsigned int nu = static_cast<unsigned int>(n_slots) +
                    __scoped_atomic_fetch_add(&flg[kWorkCtr], 1u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
                __scoped_atomic_store_n(&flg[kSlotU + slot_sb], nu + 1u, __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
            }
            unsigned int u1;
            while ((u1 = __scoped_atomic_load_n(&flg[kSlotU + slot_sb], __ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE)) == 0u)
                __builtin_amdgcn_s_sleep(1);
            sm.flag_tmp = static_cast<int>(u1 - 1u);
            if (__scoped_atomic_fetch_add(&flg[kSlotRead + slot_sb], 1u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE) == 15u) {
                __scoped_atomic_store_n(&flg[kSlotU + slot_sb], 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
                __scoped_atomic_store_n(&flg[kSlotClaim + slot_sb], 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
                __scoped_atomic_store_n(&flg[kSlotRead + slot_sb], 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
            }
        }
        lds_barrier();
        raw_u = sm.flag_tmp;
        if (raw_u >= uc) break;
    }

    if (uc > a.n_slots) {
        unsigned int* flg = const_cast<unsigned int*>(tf::exl3::uniform_ptr(a.flags));
        if (threadIdx.x == 0) {
            if (__scoped_atomic_fetch_add(&flg[kSlotsDone], 1u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE) + 1u ==
                static_cast<unsigned int>(a.n_slots * 16)) {
                __scoped_atomic_store_n(&flg[kWorkCtr], 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
                __scoped_atomic_store_n(&flg[kSlotsDone], 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
            }
        }
    }
}

#endif  // TF_DEVICE_WMMA_GFX12

}  // namespace tf_exl3

extern "C" __global__ void __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(16, 16)))
tf_exl3_moe_wmma_gudn_8(const tf_exl3::Exl3MoeWmmaGuDnArgs a) {
#if TF_DEVICE_WMMA_GFX12
    tf_exl3::moe_wmma_gudn_body<8>(a);
#else
    (void)a; __builtin_trap();
#endif
}

extern "C" __global__ void __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(16, 16)))
tf_exl3_moe_wmma_gudn_10(const tf_exl3::Exl3MoeWmmaGuDnArgs a) {
#if TF_DEVICE_WMMA_GFX12
    tf_exl3::moe_wmma_gudn_body<10>(a);
#else
    (void)a; __builtin_trap();
#endif
}

extern "C" __global__ void __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(12, 16)))
tf_exl3_moe_wmma_gudn_mix(const tf_exl3::Exl3MoeWmmaGuDnArgs a) {
#if TF_DEVICE_WMMA_GFX12
    tf_exl3::moe_wmma_gudn_body<0>(a);
#else
    (void)a; __builtin_trap();
#endif
}

extern "C" __global__ void __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(12, 16)))
tf_exl3_moe_wmma_gudn_m32_8(const tf_exl3::Exl3MoeWmmaGuDnArgs a) {
#if TF_DEVICE_WMMA_GFX12
    tf_exl3::moe_wmma_gudn_m32_body<8>(a);
#else
    (void)a; __builtin_trap();
#endif
}

extern "C" __global__ void __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(12, 16)))
tf_exl3_moe_wmma_gudn_m32_10(const tf_exl3::Exl3MoeWmmaGuDnArgs a) {
#if TF_DEVICE_WMMA_GFX12
    tf_exl3::moe_wmma_gudn_m32_body<10>(a);
#else
    (void)a; __builtin_trap();
#endif
}

extern "C" __global__ void __launch_bounds__(256)
tf_exl3_moe_wmma_gudn_m32_mix(const tf_exl3::Exl3MoeWmmaGuDnArgs a) {
#if TF_DEVICE_WMMA_GFX12
    tf_exl3::moe_wmma_gudn_m32_body<0>(a);
#else
    (void)a; __builtin_trap();
#endif
}
