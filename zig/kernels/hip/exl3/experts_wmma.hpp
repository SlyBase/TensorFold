#pragma once

// gfx12 FP16 WMMA deduplicated MoE decode (M = 1..16, K2 in {8, 10, 12, 16}):
//   - tf_exl3_moe_wmma_gu_sk1 / tf_exl3_moe_wmma_gu_sk: fused Gate+Up+SwiGLU+suh_d+FWHT (Wave-0 shared, 0 dup loads)
//   - tf_exl3_moe_wmma_dn: fused Down+FWHT+svh_d+Last-Slot Combine (Wave-0 shared, 0 dup loads, 0-ULP M=1==M=16)

#include "decode.hpp"
#include "exl3/exl3_common.hpp"

namespace tf_exl3 {

struct Exl3MoeWmmaDnArgs {
    const __half* xd;
    const uint64_t* tp_d;
    const int* k2_d;
    const __half* svh_d;
    const int* uids;
    const int* ucount;
    const int* members;
    const float* wts;
    float* y_out;
    void* out;
    const float* comb_wts;
    unsigned int* flags;
    int out_kind;
    int slots;
    int maxm;
    int K;
    int D;
    int strips;
};

#if TF_DEVICE_WMMA_GFX12

__device__ __forceinline__ const uint32_t* moe_wmma_uptr(uint64_t v) {
    const uint32_t lo = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(v));
    const uint32_t hi = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(v >> 32));
    return reinterpret_cast<const uint32_t*>((static_cast<uint64_t>(hi) << 32) | lo);
}

constexpr int kMoeWmmaLdx = 136;

union MoeWmmaDnSm {
    struct {
        __attribute__((aligned(16))) _Float16 xs[32 * kMoeWmmaLdx];
        __attribute__((aligned(16))) uint32_t ws[8][128];
    } k;
    __attribute__((aligned(16))) float red[2][8][128];
};

__device__ __forceinline__ float moe_wmma_swiglu(float g, float u, float limit) {
    if (limit > 0.f) {
        g = (g < limit || g != g) ? g : limit;
        if (u == u) u = fminf(fmaxf(u, -limit), limit);
    }
    return __half2float(__float2half_rn((g / (1.f + expf(-g))) * u));
}

// Zero-duplicate-load tile pair fetch (W = 8*K2 u32 words): K2=8 uses coalesced u32x2 across all 32 lanes;
// K2=10/12 guard active lanes (< 20 / < 24); K2=16 uses coalesced u32x4 across all 32 lanes.
template <int K2>
struct MoeTilePrefetch {
    using Vec = typename std::conditional<K2 == 8, u32x2, u32x4>::type;
    static constexpr int W = 8 * K2;
    static constexpr int ACTIVE = (K2 == 8) ? 32 : (W / 4);
    static constexpr int TILE1_OFF = (K2 == 10) ? 48 : (4 * K2);

    static __device__ __forceinline__ Vec load(const uint32_t* base, int lane) {
        if constexpr (K2 == 8) {
            return __builtin_nontemporal_load(gl(reinterpret_cast<const u32x2*>(base + 2 * lane)));
        } else if constexpr (K2 == 16) {
            return __builtin_nontemporal_load(gl(reinterpret_cast<const u32x4*>(base + 4 * lane)));
        } else {
            return (lane < ACTIVE)
                       ? __builtin_nontemporal_load(gl(reinterpret_cast<const u32x4*>(base + 4 * lane)))
                       : u32x4{0u, 0u, 0u, 0u};
        }
    }

    static __device__ __forceinline__ void store_ws(uint32_t* ws_row, int lane, Vec v) {
        if constexpr (K2 == 8) {
            *reinterpret_cast<u32x2*>(ws_row + 2 * lane) = v;
        } else if constexpr (K2 == 16) {
            *reinterpret_cast<u32x4*>(ws_row + 4 * lane) = v;
        } else if constexpr (K2 == 10) {
            if (lane < 10) {
                *reinterpret_cast<u32x4*>(ws_row + 4 * lane) = v;
                if (lane < 2) *reinterpret_cast<u32x4*>(ws_row + 40 + 4 * lane) = v;
            } else if (lane < 20) {
                const int j = lane - 10;
                *reinterpret_cast<u32x4*>(ws_row + 48 + 4 * j) = v;
                if (j < 2) *reinterpret_cast<u32x4*>(ws_row + 88 + 4 * j) = v;
            }
        } else {
            if (lane < ACTIVE) *reinterpret_cast<u32x4*>(ws_row + 4 * lane) = v;
        }
    }
};

template <int K2>
__device__ __forceinline__ tf::exl3::f16x8 decode_tile_b_dn(const uint32_t* tw, const tf::exl3::CompactWin<K2>& w) {
    if constexpr (K2 == 10) {
        constexpr int D = tf::exl3::CompactWin<10>::D;
        const int hi0 = w.s0 >> 5, o0 = w.s0 & 31;
        const uint32_t r0 = tw[hi0], r1 = tw[hi0 + 1], r2 = tw[hi0 + 2];
        const uint32_t r3 = tw[hi0 + 3], r4 = tw[hi0 + 4], r5 = tw[hi0 + 5];
        const bool c1 = (o0 >= 24), c2 = (o0 >= 16), c3 = (o0 >= 8);
        tf::exl3::u32x4 own;
        own[0] = tf::exl3::decode_pair<D>(__builtin_amdgcn_alignbit(r0, r1, w.sh0));
        own[1] = tf::exl3::decode_pair<D>(__builtin_amdgcn_alignbit(c1 ? r2 : r1, c1 ? r3 : r2, (w.sh0 - 8) & 31));
        own[2] = tf::exl3::decode_pair<D>(__builtin_amdgcn_alignbit(c2 ? r3 : r2, c2 ? r4 : r3, (w.sh0 - 16) & 31));
        own[3] = tf::exl3::decode_pair<D>(__builtin_amdgcn_alignbit(c3 ? r4 : r3, c3 ? r5 : r4, (w.sh0 - 24) & 31));
        return __builtin_bit_cast(tf::exl3::f16x8, own);
    } else {
        return tf::exl3::decode_tile_b<K2>(tw, w);
    }
}

template <int K2>
__device__ __forceinline__ void moe_wmma_dn_kloop(const Exl3MoeWmmaDnArgs& a, MoeWmmaDnSm& sm, const int* s_mem,
                                                  int e, int nb, int wave, int wn, int wk, int m, int h, int lane,
                                                  int cnt, tf::exl3::f32x8 (&acc)[2]) {
    constexpr int TW = 4 * K2;
    constexpr int W = 2 * TW;
    using PF = MoeTilePrefetch<K2>;
    using Vec = typename PF::Vec;

    const uint32_t* td = moe_wmma_uptr(a.tp_d[e]);
    const long long sk_ = a.strips ? (8LL * TW) : (static_cast<long long>(a.D >> 4) * TW);
    const long long snb = a.strips ? (static_cast<long long>(a.K >> 4) * 8LL * TW) : (8LL * TW);
    const int n_kb = a.K >> 7;
    const int mr = (m < cnt) ? m : 0;
    const int max_kb = 32 / cnt;

    const tf::exl3::CompactWin<K2> win(lane);
    const uint32_t* t_nb = td + static_cast<long long>(nb) * snb + static_cast<long long>(wn) * W;

    for (int kb0 = 0; kb0 < n_kb; kb0 += max_kb) {
        const int cur_kb = min(max_kb, n_kb - kb0);
        const int jobs = cur_kb * cnt;
        const int mine = cur_kb << 2;
        const uint32_t* strip = t_nb + static_cast<long long>(kb0 * 8 + wk) * sk_;
        auto fetch = [&](int jj) -> Vec {
            const int cl = (jj < mine) ? jj : (mine - 1);
            return PF::load(strip + static_cast<long long>(cl) * 2 * sk_, lane);
        };
        if (kb0 > 0) lds_barrier();
        Vec pf0 = fetch(0);
        Vec pf1 = fetch(1);
        for (int j = wave; j < jobs; j += 8) {
            const int lkb = j / cnt;
            const int r = j - lkb * cnt;
            const int kb = kb0 + lkb;
            const int p = s_mem[r];
            *reinterpret_cast<uint2*>(&sm.k.xs[j * kMoeWmmaLdx + 4 * lane]) =
                *gl(reinterpret_cast<const uint2*>(a.xd + static_cast<long long>(p) * a.K + kb * 128 + 4 * lane));
        }
        lds_barrier();
        for (int lkb = 0; lkb < cur_kb; ++lkb) {
            const int row_base = (lkb * cnt + mr) * kMoeWmmaLdx + 8 * h;
#pragma unroll
            for (int kk = 0; kk < 4; kk += 2) {
                const int jj0 = lkb * 4 + kk;
                __builtin_amdgcn_wave_barrier();
                PF::store_ws(sm.k.ws[wave], lane, pf0);
                pf0 = fetch(jj0 + 2);
                __builtin_amdgcn_wave_barrier();
                const tf::exl3::f16x8 xa0 =
                    *reinterpret_cast<const tf::exl3::f16x8*>(&sm.k.xs[row_base + (2 * kk + wk) * 16]);
                {
                    const tf::exl3::f16x8 b00 = decode_tile_b_dn<K2>(&sm.k.ws[wave][0], win);
                    acc[0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(xa0, b00, acc[0]);
                    __builtin_amdgcn_sched_barrier(0);
                    const tf::exl3::f16x8 b01 = decode_tile_b_dn<K2>(&sm.k.ws[wave][PF::TILE1_OFF], win);
                    acc[1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(xa0, b01, acc[1]);
                }

                const int jj1 = jj0 + 1;
                __builtin_amdgcn_wave_barrier();
                PF::store_ws(sm.k.ws[wave], lane, pf1);
                pf1 = fetch(jj1 + 2);
                __builtin_amdgcn_wave_barrier();
                const tf::exl3::f16x8 xa1 =
                    *reinterpret_cast<const tf::exl3::f16x8*>(&sm.k.xs[row_base + (2 * (kk + 1) + wk) * 16]);
                {
                    const tf::exl3::f16x8 b10 = decode_tile_b_dn<K2>(&sm.k.ws[wave][0], win);
                    acc[0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(xa1, b10, acc[0]);
                    __builtin_amdgcn_sched_barrier(0);
                    const tf::exl3::f16x8 b11 = decode_tile_b_dn<K2>(&sm.k.ws[wave][PF::TILE1_OFF], win);
                    acc[1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(xa1, b11, acc[1]);
                }
            }
        }
    }
}

__device__ __forceinline__ void moe_wmma_dn_body(const Exl3MoeWmmaDnArgs& a) {
    const int n_nb = a.D >> 7;
    const int nb = static_cast<int>(blockIdx.x) % n_nb;
    const int raw_u = static_cast<int>(blockIdx.x) / n_nb;
    const int uc = (a.ucount != nullptr) ? __builtin_amdgcn_readfirstlane(a.ucount[0]) : a.slots;
    if (raw_u >= uc) return;
    const int u = (raw_u == 0) ? (uc - 1) : (raw_u - 1);
    const int e = __builtin_amdgcn_readfirstlane(a.uids[u]);
    const int k2 = __builtin_amdgcn_readfirstlane(a.k2_d[e]);
    const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int wn = wave >> 1, wk = wave & 1;
    const int m = lane & 15, h = lane >> 4;

    __shared__ int s_mem[16];
    __shared__ int s_cnt;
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
    if (cnt <= 0) return;

    __shared__ MoeWmmaDnSm sm;
    tf::exl3::f32x8 acc[2] = {tf::exl3::f32x8{}, tf::exl3::f32x8{}};
    if (k2 == 8) moe_wmma_dn_kloop<8>(a, sm, s_mem, e, nb, wave, wn, wk, m, h, lane, cnt, acc);
    else if (k2 == 10) moe_wmma_dn_kloop<10>(a, sm, s_mem, e, nb, wave, wn, wk, m, h, lane, cnt, acc);
    else if (k2 == 12) moe_wmma_dn_kloop<12>(a, sm, s_mem, e, nb, wave, wn, wk, m, h, lane, cnt, acc);
    else moe_wmma_dn_kloop<16>(a, sm, s_mem, e, nb, wave, wn, wk, m, h, lane, cnt, acc);

    const int col0 = nb * 128 + 4 * lane;
    float sv[4];
    load4_h(a.svh_d, static_cast<long long>(e) * a.D + col0, sv);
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
            const float4 u0 = *reinterpret_cast<const float4*>(&sm.red[0][wave][4 * lane]);
            const float4 u1 = *reinterpret_cast<const float4*>(&sm.red[1][wave][4 * lane]);
            float v[4] = {u0.x + u1.x, u0.y + u1.y, u0.z + u1.z, u0.w + u1.w};
            fwht128(v, lane);
            const float wt = a.wts ? a.wts[p] : 1.f;
            *reinterpret_cast<float4*>(a.y_out + static_cast<long long>(p) * a.D + col0) = make_float4(
                (v[0] * kHadScale * sv[0]) * wt, (v[1] * kHadScale * sv[1]) * wt,
                (v[2] * kHadScale * sv[2]) * wt, (v[3] * kHadScale * sv[3]) * wt);
        }
    }
    if (a.out == nullptr || a.flags == nullptr) return;
    __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
    lds_barrier();
    int* sh_done_rows = reinterpret_cast<int*>(&sm.red[0][0][0]);
    int& sh_done_n = sh_done_rows[16];
    if (wave == 0) {
        int done_row = -1;
        if (lane < cnt) {
            const int row = s_mem[lane] / a.slots;
            const int fidx = row * n_nb + nb;
            const unsigned int prev = __scoped_atomic_fetch_add(&a.flags[fidx], 1u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
            if (static_cast<int>(prev) == a.slots - 1) {
                __scoped_atomic_store_n(&a.flags[fidx], 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
                done_row = row;
            }
        }
        const uint64_t mask = __ballot(done_row >= 0);
        if (done_row >= 0) sh_done_rows[__popcll(mask & ((1ULL << lane) - 1ULL))] = done_row;
        if (lane == 0) sh_done_n = __popcll(mask);
    }
    lds_barrier();
    const int n_done = sh_done_n;
    if (n_done > 0) {
        __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE);
        for (int di = wave; di < n_done; di += 8) {
            const int row = sh_done_rows[di];
            float acc4[4] = {0.f, 0.f, 0.f, 0.f};
            for (int sl = 0; sl < a.slots; ++sl) {
                const float w = a.comb_wts[static_cast<long long>(row) * a.slots + sl];
                const float4 q = *gl(reinterpret_cast<const float4*>(
                    a.y_out + (static_cast<long long>(row) * a.slots + sl) * a.D + col0));
                acc4[0] += q.x * w; acc4[1] += q.y * w; acc4[2] += q.z * w; acc4[3] += q.w * w;
            }
            store4_y(a.out, a.out_kind, static_cast<long long>(row) * a.D + col0, acc4);
        }
    }
}

#endif  // TF_DEVICE_WMMA_GFX12

}  // namespace tf_exl3

extern "C" __global__ void __launch_bounds__(256, 3)
tf_exl3_moe_wmma_dn(const tf_exl3::Exl3MoeWmmaDnArgs a) {
#if TF_DEVICE_WMMA_GFX12
    tf_exl3::moe_wmma_dn_body(a);
#else
    (void)a; __builtin_trap();
#endif
}
