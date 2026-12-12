#pragma once

// Single-stream multi-row verify EXL3 MoE kernels (M = 2..16, fallback 17..128), 0-ULP bit-exact to M = 1:
//   - M = 2..8:  256T (WN=2, WK=4, NT=4), dynamic LDS (4..16 KiB), 1x EXL3 weight stream for all 1..8 members.
//   - M = 9..16: 512T (WN=4, WK=4, NT=2), dynamic LDS (<=16 KiB), 1x EXL3 weight stream for all 1..16 members.

#include "decode.hpp"
#include "dense.hpp"
#include "experts.hpp"
#include "experts_verify_items.hpp"
#include "experts_verify_tiles.hpp"

namespace tf_exl3 {

struct Exl3FusedGateUpVerifyArgs {
    const void* x;
    const __half* suh_g;
    const __half* suh_u;
    const uint64_t* tp_g;
    const uint64_t* tp_u;
    const int* k2_g;
    const int* k2_u;
    const int* uids;
    const int* ucount;
    const int* members;
    float* z_gu;
    int x_kind;
    int K;
    int N;
    int P;
    int SK;
    int maxm;
    int slots;
    int strips;
    const __half* svh_g;
    const __half* svh_u;
    const __half* suh_d;
    __half* xd;
    unsigned int* flags;
    float limit;
    const int* xitems;
    int xcap;
    int chunk;
};

struct Exl3FusedDownVerifyArgs {
    const float* z_gu;
    const __half* svh_g;
    const __half* svh_u;
    const __half* suh_d;
    const uint64_t* tp_d;
    const int* k2_d;
    const __half* svh_d;
    const float* wts;
    const int* uids;
    const int* ucount;
    const int* members;
    float* y_out;
    int I;
    int D;
    int P;
    int SK_gu;
    int maxm;
    int strips;
    float limit;
    const __half* xd;
    void* out;
    unsigned int* flags;
    const float* comb_wts;
    int out_kind;
    int slots;
    const int* xitems;
    int xcap;
    int chunk;
};

// Reduce WK=4 accumulators across up to RM members through dynamic LDS red[4][red_rows][128] and store z_gu.
template <int NT, int RM, int MAX_RED, int NWAVES>
__device__ __forceinline__ void gateup_verify_epi(const Exl3FusedGateUpVerifyArgs& a, int mat, int split, int col,
                                                  int t0, int wk, int wave, int lane, int my_p, int sub, int red_rows,
                                                  float* red, const float (&acc0)[NT][RM],
                                                  const float (&acc1)[NT][RM]) {
    lds_barrier();
    const int c0 = lane >> 2;
    const bool wlane = (lane & 3) == 0;
#pragma unroll
    for (int r0 = 0; r0 < RM; r0 += MAX_RED) {
        if (r0 >= sub) break;
        if (wlane) {
            constexpr int span = (RM < MAX_RED) ? RM : MAX_RED;
#pragma unroll
            for (int t = 0; t < NT; ++t)
#pragma unroll
                for (int m = 0; m < span; ++m) {
                    if (r0 + m < sub) {
                        const int base = (wk * red_rows + m) * 128 + (t0 + t) * 16 + c0;
                        red[base] = acc0[t][r0 + m];
                        red[base + 8] = acc1[t][r0 + m];
                    }
                }
        }
        lds_barrier();
        const int batch = (sub - r0 < MAX_RED) ? (sub - r0) : MAX_RED;
        for (int m = wave; m < batch; m += NWAVES) {
            const float4 u0 = *reinterpret_cast<const float4*>(red + m * 128 + 4 * lane);
            const float4 u1 = *reinterpret_cast<const float4*>(red + (red_rows + m) * 128 + 4 * lane);
            const float4 u2 = *reinterpret_cast<const float4*>(red + (2 * red_rows + m) * 128 + 4 * lane);
            const float4 u3 = *reinterpret_cast<const float4*>(red + (3 * red_rows + m) * 128 + 4 * lane);
            const int pm = __shfl(my_p, r0 + m, 32);
            const long long dst = ((long long)(mat * a.SK + split) * a.P + pm) * a.N + col;
            *reinterpret_cast<float4*>(a.z_gu + dst) =
                make_float4((u0.x + u1.x) + (u2.x + u3.x), (u0.y + u1.y) + (u2.y + u3.y),
                            (u0.z + u1.z) + (u2.z + u3.z), (u0.w + u1.w) + (u2.w + u3.w));
        }
        if (r0 + MAX_RED < sub) lds_barrier();
    }
}

// Reduce WK=4 accumulators through red[4][red_rows][128], apply fwht128 + svh_d * wts, and store y_out.
template <int NT, int RM, int MAX_RED, int NWAVES>
__device__ __forceinline__ void down_verify_epi(const Exl3FusedDownVerifyArgs& a, int e, int nb, int col, int t0, int wk,
                                                int wave, int lane, int my_p, int sub, int red_rows, float* red,
                                                const float (&acc0)[NT][RM], const float (&acc1)[NT][RM]) {
    lds_barrier();
    const int c0 = lane >> 2;
    const bool wlane = (lane & 3) == 0;
    const __half* svh = a.svh_d + (long long)e * a.D + col;
#pragma unroll
    for (int r0 = 0; r0 < RM; r0 += MAX_RED) {
        if (r0 >= sub) break;
        if (wlane) {
            constexpr int span = (RM < MAX_RED) ? RM : MAX_RED;
#pragma unroll
            for (int t = 0; t < NT; ++t)
#pragma unroll
                for (int m = 0; m < span; ++m) {
                    if (r0 + m < sub) {
                        const int base = (wk * red_rows + m) * 128 + (t0 + t) * 16 + c0;
                        red[base] = acc0[t][r0 + m];
                        red[base + 8] = acc1[t][r0 + m];
                    }
                }
        }
        lds_barrier();
        const int batch = (sub - r0 < MAX_RED) ? (sub - r0) : MAX_RED;
        float sv[4];
        if (wave < batch) load4_h(svh, 0, sv);
        for (int m = wave; m < batch; m += NWAVES) {
            const float4 u0 = *reinterpret_cast<const float4*>(red + m * 128 + 4 * lane);
            const float4 u1 = *reinterpret_cast<const float4*>(red + (red_rows + m) * 128 + 4 * lane);
            const float4 u2 = *reinterpret_cast<const float4*>(red + (2 * red_rows + m) * 128 + 4 * lane);
            const float4 u3 = *reinterpret_cast<const float4*>(red + (3 * red_rows + m) * 128 + 4 * lane);
            float v[4] = {(u0.x + u1.x) + (u2.x + u3.x), (u0.y + u1.y) + (u2.y + u3.y),
                          (u0.z + u1.z) + (u2.z + u3.z), (u0.w + u1.w) + (u2.w + u3.w)};
            fwht128(v, lane);
            const int pm = __shfl(my_p, r0 + m, 32);
            const float wt = a.wts ? a.wts[pm] : 1.f;
            const long long out_off = (long long)pm * a.D + col;
            *reinterpret_cast<float4*>(a.y_out + out_off) =
                make_float4((v[0] * kHadScale * sv[0]) * wt, (v[1] * kHadScale * sv[1]) * wt,
                            (v[2] * kHadScale * sv[2]) * wt, (v[3] * kHadScale * sv[3]) * wt);
        }
        if (r0 + MAX_RED < sub) lds_barrier();
    }
    if (a.out != nullptr && a.flags != nullptr) {
        __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
        lds_barrier();
        int* sh_done_rows = reinterpret_cast<int*>(red);
        int& sh_done_n = sh_done_rows[16];
        if (wave == 0) {
            int done_row = -1;
            if (lane < sub) {
                const int row = my_p / a.slots;
                const int fidx = row * (a.D >> 7) + nb;
                const unsigned int prev =
                    __scoped_atomic_fetch_add(&a.flags[fidx], 1u, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_DEVICE);
                if (static_cast<int>(prev) == a.slots - 1) {
                    __scoped_atomic_store_n(&a.flags[fidx], 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
                    done_row = row;
                }
            }
            const uint64_t mask = __ballot(done_row >= 0);
            if (done_row >= 0) {
                const int pos = __popcll(mask & ((1ULL << lane) - 1ULL));
                sh_done_rows[pos] = done_row;
            }
            if (lane == 0) sh_done_n = __popcll(mask);
        }
        lds_barrier();
        const int n_done = sh_done_n;
        if (n_done > 0) {
            __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE);
            for (int di = wave; di < n_done; di += NWAVES) {
                const int row = sh_done_rows[di];
                float acc[4] = {0.f, 0.f, 0.f, 0.f};
                for (int sl = 0; sl < a.slots; ++sl) {
                    const float w = a.comb_wts[(long long)row * a.slots + sl];
                    const float4 q =
                        *gl(reinterpret_cast<const float4*>(a.y_out + ((long long)row * a.slots + sl) * a.D + col));
                    acc[0] += q.x * w;
                    acc[1] += q.y * w;
                    acc[2] += q.z * w;
                    acc[3] += q.w * w;
                }
                store4_y(a.out, a.out_kind, (long long)row * a.D + col, acc);
            }
        }
    }
}

// Vectorized rot_in staging of sub members into LDS sh_xh across NWAVES waves in parallel.
template <int NWAVES>
__device__ __forceinline__ void stage_gateup_x(const Exl3FusedGateUpVerifyArgs& a, const __half* suh_base, int k_slice,
                                               int k_start, int n_blks, int my_p, int sub, int wave, int lane,
                                               __half* sh_xh) {
    for (int idx = wave; idx < sub * n_blks; idx += NWAVES) {
        const int m = idx / n_blks;
        const int blk = idx % n_blks;
        const int row = __shfl(my_p, m, 32) / a.slots;
        const int off = blk * 128 + 4 * lane;
        const long long at = (long long)row * a.K + k_start + off;
        float vx[4], vs[4], v[4];
        load4_x(a.x, a.x_kind, at, vx);
        load4_h(suh_base, off, vs);
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] = vx[j] * vs[j];
        fwht128(v, lane);
        float out[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) out[j] = v[j] * kHadScale;
        store4_h(sh_xh, (long long)m * k_slice + off, out);
    }
}

// Vectorized SK-sum + SwiGLU + rot_d staging of sub members into LDS sh_xd across NWAVES waves in parallel.
template <int NWAVES>
__device__ __forceinline__ void stage_down_x(const Exl3FusedDownVerifyArgs& a, int e, int n_blks, int my_p, int sub,
                                             int wave, int lane, __half* sh_xd) {
    if (a.xd != nullptr) {
        for (int idx = wave; idx < sub * n_blks; idx += NWAVES) {
            const int m = idx / n_blks;
            const int blk = idx % n_blks;
            const int p = __shfl(my_p, m, 32);
            const int off = blk * 128 + 4 * lane;
            *reinterpret_cast<uint2*>(sh_xd + (long long)m * a.I + off) =
                *gl(reinterpret_cast<const uint2*>(a.xd + (long long)p * a.I + off));
        }
        return;
    }
    for (int idx = wave; idx < sub * n_blks; idx += NWAVES) {
        const int m = idx / n_blks;
        const int blk = idx % n_blks;
        const int p = __shfl(my_p, m, 32);
        const int n = blk * 128 + 4 * lane;
        float gv[4] = {0.f, 0.f, 0.f, 0.f};
        float uv[4] = {0.f, 0.f, 0.f, 0.f};
        for (int s = 0; s < a.SK_gu; ++s) {
            const float4 g4 = *gl(reinterpret_cast<const float4*>(a.z_gu + ((long long)s * a.P + p) * a.I + n));
            const float4 u4 =
                *gl(reinterpret_cast<const float4*>(a.z_gu + ((long long)(a.SK_gu + s) * a.P + p) * a.I + n));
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
        float sg[4], su[4], sd[4], v[4];
        load4_h(a.svh_g, eo, sg);
        load4_h(a.svh_u, eo, su);
        load4_h(a.suh_d, eo, sd);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float g = gv[j] * kHadScale * sg[j];
            float uu = uv[j] * kHadScale * su[j];
            if (a.limit > 0.f) {
                g = (g < a.limit || g != g) ? g : a.limit;
                if (uu == uu) uu = fminf(fmaxf(uu, -a.limit), a.limit);
            }
            const float act = __half2float(__float2half_rn((g / (1.f + expf(-g))) * uu));
            v[j] = act * sd[j];
        }
        fwht128(v, lane);
        float out[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) out[j] = v[j] * kHadScale;
        store4_h(sh_xd, (long long)m * a.I + n, out);
    }
}

// Per-width gate/up pass loop: keeps each K2 width isolated outside the m0 loop so constants never co-live.
template <int MODE, int WN, int MAX_GRP, int MAX_RED>
__device__ __forceinline__ void gateup_verify_kloop(const Exl3FusedGateUpVerifyArgs& a, const uint32_t* T, int k2,
                                                    const __half* suh_base, int u, int m_lo, int m_hi, int nb,
                                                    int mat, int split,
                                                    int k_slice, int k_start, int n_blks, int t0, int wk, int wave,
                                                    int lane, int kt0, int per_wave, int col, int grp, int red_rows,
                                                    __half* sh_xh, uint32_t* sh_x32, float* red) {
    constexpr int NT = 8 / WN;
    constexpr int NWAVES = WN * 4;
    const int k_u32 = k_slice >> 1;
    const int kt_lds = k_start >> 4;

    for (int m0 = m_lo; m0 < m_hi; m0 += grp) {
        if (m0 != m_lo) lds_barrier();
        const int my_p = (lane < grp && m0 + lane < m_hi) ? a.members[(long long)u * a.maxm + m0 + lane] : -1;
        const int sub = __builtin_amdgcn_readfirstlane(__popcll(__ballot(my_p >= 0)));
        if (sub == 0) break;

        stage_gateup_x<NWAVES>(a, suh_base, k_slice, k_start, n_blks, my_p, sub, wave, lane, sh_xh);

        if constexpr (MODE == 8 || MODE == 10 || MODE == 16) {
            VerifyRingN<MODE, NT> ring;
            ring.start(T, a.K, a.N, a.strips, nb, t0, kt0, per_wave, lane);
            lds_barrier();
            auto run_rm = [&](auto rm_tag) {
                constexpr int RM = decltype(rm_tag)::value;
                float acc0[NT][RM], acc1[NT][RM];
                ring.template finish<RM>(kt0, kt_lds, per_wave, sh_x32, k_u32, sub, lane, acc0, acc1);
                gateup_verify_epi<NT, RM, MAX_RED, NWAVES>(a, mat, split, col, t0, wk, wave, lane, my_p, sub, red_rows,
                                                           red, acc0, acc1);
            };
            if (sub == 1) run_rm(std::integral_constant<int, 1>{});
            else if (MAX_GRP == 8 && sub == 2) run_rm(std::integral_constant<int, 2>{});
            else if (sub <= 4) run_rm(std::integral_constant<int, 4>{});
            else if (sub <= 8) run_rm(std::integral_constant<int, 8>{});
            else if constexpr (MAX_GRP == 16) run_rm(std::integral_constant<int, 16>{});
        } else if constexpr (MODE == 12) {
            VerifyRing12<NT> ring(lane);
            ring.start(T, a.K, a.N, a.strips, nb, t0, kt0, per_wave);
            lds_barrier();
            auto run_rm = [&](auto rm_tag) {
                constexpr int RM = decltype(rm_tag)::value;
                float acc0[NT][RM], acc1[NT][RM];
                ring.template finish<RM>(kt0, kt_lds, per_wave, sh_x32, k_u32, sub, lane, acc0, acc1);
                gateup_verify_epi<NT, RM, MAX_RED, NWAVES>(a, mat, split, col, t0, wk, wave, lane, my_p, sub, red_rows,
                                                           red, acc0, acc1);
            };
            if (sub == 1) run_rm(std::integral_constant<int, 1>{});
            else if (MAX_GRP == 8 && sub == 2) run_rm(std::integral_constant<int, 2>{});
            else if (sub <= 4) run_rm(std::integral_constant<int, 4>{});
            else if (sub <= 8) run_rm(std::integral_constant<int, 8>{});
            else if constexpr (MAX_GRP == 16) run_rm(std::integral_constant<int, 16>{});
        } else {
            lds_barrier();
            auto run_rm = [&](auto rm_tag) {
                constexpr int RM = decltype(rm_tag)::value;
                float acc0[NT][RM], acc1[NT][RM];
                if (!verify_roll_dispatch<NT, RM>(k2, T, a.K, a.N, a.strips, nb, t0, kt0, kt_lds, per_wave, sh_x32,
                                                  k_u32, sub, lane, acc0, acc1))
                    return;
                gateup_verify_epi<NT, RM, MAX_RED, NWAVES>(a, mat, split, col, t0, wk, wave, lane, my_p, sub, red_rows,
                                                           red, acc0, acc1);
            };
            if (sub == 1) run_rm(std::integral_constant<int, 1>{});
            else if (MAX_GRP == 8 && sub == 2) run_rm(std::integral_constant<int, 2>{});
            else if (sub <= 4) run_rm(std::integral_constant<int, 4>{});
            else if (sub <= 8) run_rm(std::integral_constant<int, 8>{});
            else if constexpr (MAX_GRP == 16) run_rm(std::integral_constant<int, 16>{});
        }
    }
}

// Per-width down pass loop: keeps each K2 width isolated outside the m0 loop so constants never co-live.
template <int MODE, int WN, int MAX_GRP, int MAX_RED>
__device__ __forceinline__ void down_verify_kloop(const Exl3FusedDownVerifyArgs& a, const uint32_t* T, int k2, int u,
                                                  int m_lo, int m_hi,
                                                  int e, int nb, int n_blks, int t0, int wk, int wave, int lane,
                                                  int kt0, int per_wave, int col, int grp, int red_rows, __half* sh_xd,
                                                  uint32_t* sh_x32, float* red) {
    constexpr int NT = 8 / WN;
    constexpr int NWAVES = WN * 4;
    const int i_u32 = a.I >> 1;

    for (int m0 = m_lo; m0 < m_hi; m0 += grp) {
        if (m0 != m_lo) lds_barrier();
        const int my_p = (lane < grp && m0 + lane < m_hi) ? a.members[(long long)u * a.maxm + m0 + lane] : -1;
        const int sub = __builtin_amdgcn_readfirstlane(__popcll(__ballot(my_p >= 0)));
        if (sub == 0) break;

        stage_down_x<NWAVES>(a, e, n_blks, my_p, sub, wave, lane, sh_xd);

        if constexpr (MODE == 8 || MODE == 10 || MODE == 16) {
            VerifyRingN<MODE, NT> ring;
            ring.start(T, a.I, a.D, a.strips, nb, t0, kt0, per_wave, lane);
            lds_barrier();
            auto run_rm = [&](auto rm_tag) {
                constexpr int RM = decltype(rm_tag)::value;
                float acc0[NT][RM], acc1[NT][RM];
                ring.template finish<RM>(kt0, 0, per_wave, sh_x32, i_u32, sub, lane, acc0, acc1);
                down_verify_epi<NT, RM, MAX_RED, NWAVES>(a, e, nb, col, t0, wk, wave, lane, my_p, sub, red_rows, red, acc0,
                                                         acc1);
            };
            if (sub == 1) run_rm(std::integral_constant<int, 1>{});
            else if (MAX_GRP == 8 && sub == 2) run_rm(std::integral_constant<int, 2>{});
            else if (sub <= 4) run_rm(std::integral_constant<int, 4>{});
            else if (sub <= 8) run_rm(std::integral_constant<int, 8>{});
            else if constexpr (MAX_GRP == 16) run_rm(std::integral_constant<int, 16>{});
        } else if constexpr (MODE == 12) {
            VerifyRing12<NT> ring(lane);
            ring.start(T, a.I, a.D, a.strips, nb, t0, kt0, per_wave);
            lds_barrier();
            auto run_rm = [&](auto rm_tag) {
                constexpr int RM = decltype(rm_tag)::value;
                float acc0[NT][RM], acc1[NT][RM];
                ring.template finish<RM>(kt0, 0, per_wave, sh_x32, i_u32, sub, lane, acc0, acc1);
                down_verify_epi<NT, RM, MAX_RED, NWAVES>(a, e, nb, col, t0, wk, wave, lane, my_p, sub, red_rows, red, acc0,
                                                         acc1);
            };
            if (sub == 1) run_rm(std::integral_constant<int, 1>{});
            else if (MAX_GRP == 8 && sub == 2) run_rm(std::integral_constant<int, 2>{});
            else if (sub <= 4) run_rm(std::integral_constant<int, 4>{});
            else if (sub <= 8) run_rm(std::integral_constant<int, 8>{});
            else if constexpr (MAX_GRP == 16) run_rm(std::integral_constant<int, 16>{});
        } else {
            lds_barrier();
            auto run_rm = [&](auto rm_tag) {
                constexpr int RM = decltype(rm_tag)::value;
                float acc0[NT][RM], acc1[NT][RM];
                if (!verify_roll_dispatch<NT, RM>(k2, T, a.I, a.D, a.strips, nb, t0, kt0, 0, per_wave, sh_x32, i_u32,
                                                  sub, lane, acc0, acc1))
                    return;
                down_verify_epi<NT, RM, MAX_RED, NWAVES>(a, e, nb, col, t0, wk, wave, lane, my_p, sub, red_rows, red, acc0,
                                                         acc1);
            };
            if (sub == 1) run_rm(std::integral_constant<int, 1>{});
            else if (MAX_GRP == 8 && sub == 2) run_rm(std::integral_constant<int, 2>{});
            else if (sub <= 4) run_rm(std::integral_constant<int, 4>{});
            else if (sub <= 8) run_rm(std::integral_constant<int, 8>{});
            else if constexpr (MAX_GRP == 16) run_rm(std::integral_constant<int, 16>{});
        }
    }
}

template <int WN, int MAX_GRP, int MAX_RED>
__device__ __forceinline__ void moe_gateup_verify_body(const Exl3FusedGateUpVerifyArgs& a) {
    VerifyItem it;
    if (!verify_item(a, a.ucount[0], it)) return;
    const int nb = blockIdx.x, u = it.u;
    const int zz = blockIdx.z, split = zz % a.SK, mat = zz / a.SK;
    const int e = __builtin_amdgcn_readfirstlane(a.uids[u]);
    const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5), lane = threadIdx.x & 31;
    const int wn = wave >> 2, wk = wave & 3;
    const int t0 = wn * (8 / WN);

    const int k_slice = a.K / a.SK;
    const int k_start = split * k_slice;
    const int n_blks = k_slice >> 7;
    const __half* suh_base = (mat ? a.suh_u : a.suh_g) + (long long)e * a.K + k_start;
    const uint32_t* T = reinterpret_cast<const uint32_t*>(mat ? a.tp_u[e] : a.tp_g[e]);
    const int k2 = __builtin_amdgcn_readfirstlane(mat ? a.k2_u[e] : a.k2_g[e]);
    int kt0, per_wave;
    split_wave_k(a.K >> 4, a.SK, split, 4, wk, kt0, per_wave);
    const int col = nb * 128 + 4 * lane;

    const int grp_fit = 8192 / k_slice;
    const int grp = (grp_fit < MAX_GRP) ? grp_fit : MAX_GRP;
    const int red_rows = (a.maxm < MAX_RED) ? a.maxm : MAX_RED;

    extern __shared__ __attribute__((aligned(16))) uint32_t dyn_sm[];
    __half* sh_xh = reinterpret_cast<__half*>(dyn_sm);
    uint32_t* sh_x32 = dyn_sm;
    float* red = reinterpret_cast<float*>(dyn_sm);

    auto gu = [&](auto mode) {
        gateup_verify_kloop<decltype(mode)::value, WN, MAX_GRP, MAX_RED>(a, T, k2, suh_base, u, it.m_lo, it.m_hi, nb,
                                                                         mat, split, k_slice,
                                                                         k_start, n_blks, t0, wk, wave, lane, kt0,
                                                                         per_wave, col, grp, red_rows, sh_xh, sh_x32,
                                                                         red);
    };
    constexpr int R10 = WN == 4 ? 10 : 0, R16 = WN == 4 ? 16 : 0;
    if (k2 == 8) gu(std::integral_constant<int, 8>{});
    else if (k2 == 10) gu(std::integral_constant<int, R10>{});
    else if (k2 == 12) gu(std::integral_constant<int, 12>{});
    else if (k2 == 16) gu(std::integral_constant<int, R16>{});
    else gu(std::integral_constant<int, 0>{});
    if (a.xd == nullptr || a.flags == nullptr) return;
    __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
    lds_barrier();
    int& is_last = *reinterpret_cast<int*>(dyn_sm);
    const int fidx = static_cast<int>(blockIdx.y) * (a.N >> 7) + nb;
    if (threadIdx.x == 0) {
        const unsigned int prev =
            __scoped_atomic_fetch_add(&a.flags[fidx], 1u, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_DEVICE);
        is_last = (static_cast<int>(prev) == 2 * a.SK - 1) ? 1 : 0;
        if (is_last) __scoped_atomic_store_n(&a.flags[fidx], 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
    }
    lds_barrier();
    if (!is_last) return;
    __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE);
    constexpr int NWAVES = WN * 4;
    const long long eo = (long long)e * a.N + col;
    float sg[4], su[4], sd[4];
    load4_h(a.svh_g, eo, sg);
    load4_h(a.svh_u, eo, su);
    load4_h(a.suh_d, eo, sd);
    for (int m = it.m_lo + wave; m < it.m_hi; m += NWAVES) {
        const int p = a.members[(long long)u * a.maxm + m];
        if (p < 0) break;
        float gv[4] = {0.f, 0.f, 0.f, 0.f};
        float uv[4] = {0.f, 0.f, 0.f, 0.f};
        for (int s = 0; s < a.SK; ++s) {
            const float4 g4 = *gl(reinterpret_cast<const float4*>(a.z_gu + ((long long)s * a.P + p) * a.N + col));
            const float4 u4 =
                *gl(reinterpret_cast<const float4*>(a.z_gu + ((long long)(a.SK + s) * a.P + p) * a.N + col));
            gv[0] += g4.x; gv[1] += g4.y; gv[2] += g4.z; gv[3] += g4.w;
            uv[0] += u4.x; uv[1] += u4.y; uv[2] += u4.z; uv[3] += u4.w;
        }
        fwht128(gv, lane);
        fwht128(uv, lane);
        float v[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float g = gv[j] * kHadScale * sg[j];
            float uu = uv[j] * kHadScale * su[j];
            if (a.limit > 0.f) {
                g = (g < a.limit || g != g) ? g : a.limit;
                if (uu == uu) uu = fminf(fmaxf(uu, -a.limit), a.limit);
            }
            const float act = __half2float(__float2half_rn((g / (1.f + expf(-g))) * uu));
            v[j] = act * sd[j];
        }
        fwht128(v, lane);
        float out[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) out[j] = v[j] * kHadScale;
        store4_h(a.xd, (long long)p * a.N + col, out);
    }
}

template <int WN, int MAX_GRP, int MAX_RED>
__device__ __forceinline__ void moe_down_verify_body(const Exl3FusedDownVerifyArgs& a) {
    VerifyItem it;
    if (!verify_item(a, a.ucount[0], it)) return;
    const int nb = blockIdx.x, u = it.u;
    const int e = __builtin_amdgcn_readfirstlane(a.uids[u]);
    const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5), lane = threadIdx.x & 31;
    const int wn = wave >> 2, wk = wave & 3;
    const int t0 = wn * (8 / WN);

    const uint32_t* T = reinterpret_cast<const uint32_t*>(a.tp_d[e]);
    const int k2 = __builtin_amdgcn_readfirstlane(a.k2_d[e]);
    int kt0, per_wave;
    split_wave_k(a.I >> 4, 1, 0, 4, wk, kt0, per_wave);
    const int n_blks = a.I >> 7;
    const int col = nb * 128 + 4 * lane;

    const int grp_fit = 8192 / a.I;
    const int grp = (grp_fit < MAX_GRP) ? grp_fit : MAX_GRP;
    const int red_rows = (a.maxm < MAX_RED) ? a.maxm : MAX_RED;

    extern __shared__ __attribute__((aligned(16))) uint32_t dyn_sm[];
    __half* sh_xd = reinterpret_cast<__half*>(dyn_sm);
    uint32_t* sh_x32 = dyn_sm;
    float* red = reinterpret_cast<float*>(dyn_sm);

    auto dn = [&](auto mode) {
        down_verify_kloop<decltype(mode)::value, WN, MAX_GRP, MAX_RED>(a, T, k2, u, it.m_lo, it.m_hi, e, nb, n_blks,
                                                                       t0, wk, wave, lane,
                                                                       kt0, per_wave, col, grp, red_rows, sh_xd, sh_x32,
                                                                       red);
    };
    constexpr int R10 = WN == 4 ? 10 : 0, R16 = WN == 4 ? 16 : 0;
    if (k2 == 8) dn(std::integral_constant<int, 8>{});
    else if (k2 == 10) dn(std::integral_constant<int, R10>{});
    else if (k2 == 12) dn(std::integral_constant<int, 12>{});
    else if (k2 == 16) dn(std::integral_constant<int, R16>{});
    else dn(std::integral_constant<int, 0>{});
}

__device__ __forceinline__ void moe_gateup_fused_m4_body(const Exl3FusedGateUpVerifyArgs a) {
    moe_gateup_verify_body<2, 8, 4>(a);
}

__device__ __forceinline__ void moe_down_fused_m4_body(const Exl3FusedDownVerifyArgs a) {
    moe_down_verify_body<2, 8, 4>(a);
}

__device__ __forceinline__ void moe_gateup_fused_m16_body(const Exl3FusedGateUpVerifyArgs a) {
    moe_gateup_verify_body<4, 16, 8>(a);
}

__device__ __forceinline__ void moe_down_fused_m16_body(const Exl3FusedDownVerifyArgs a) {
    moe_down_verify_body<4, 16, 8>(a);
}

}  // namespace tf_exl3
