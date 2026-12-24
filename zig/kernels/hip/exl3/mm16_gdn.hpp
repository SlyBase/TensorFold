#pragma once

// Fused gfx12 small-M (1..16 rows) EXL3 mm16_rot (qkv + z) + depthwise conv + SiLU + Q/K RMSNorm +
// idle-wave FP16 gdn.a+b dot + pipelined non-temporal Gated DeltaNet state update (FP32 and FP16 state).
// Zero spin-wait (atomicOr arrival masks), zero qkv global round-trip, zero extra LDS (unioned onto sm.xs),
// and 0-ULP bit-exact to mm16_rot(qkv, z) + tf_gdn_conv_plan1_128(_f16) across M = 1..16.

#include "exl3/mm16.hpp"
#include "exl3/mm16_gdn_helpers.hpp"

namespace tf_exl3 {

template <int K2, bool F16_STATE>
__device__ __forceinline__ void mm16_rot_gdn_body(const Exl3MmGdnArgs& a, int gnb, int split) {
#if TF_DEVICE_WMMA_GFX12
    constexpr int WN = 4, TW = 4 * K2, WK = kMmWaves / WN, NT = 8 / WN, W = NT * TW, D = 2;
    static_assert(W <= 128 && (W % 4) == 0, "mm16_rot_gdn requires K2 in {12, 16}");
    const int mat = (gnb >= a.nb0) ? 1 : 0;
    const int nb = mat ? (gnb - a.nb0) : gnb;
    const int tid = threadIdx.x, wave = __builtin_amdgcn_readfirstlane(tid >> 5), lane = tid & 31, M = a.M;

    __shared__ union {
        __attribute__((aligned(16))) _Float16 xs[16 * kMmLdx];
        __attribute__((aligned(16))) float red[16][128];
        struct {
            __attribute__((aligned(16))) float samp[16][128];
            __attribute__((aligned(16))) float q_sh[128];
            __attribute__((aligned(16))) float k_sh[128];
            __attribute__((aligned(16))) float v_sh[128];
            float sh_a[4];
            float sh_b[4];
            float inv_sh;
            int nwork;
            uint16_t work[256];
        } g;
    } sm;
    __shared__ __attribute__((aligned(16))) uint32_t ws[kMmWaves][128];
    __shared__ int sh_flag;

    {
        const int N = a.N[mat], wn = wave / WK, wk = wave % WK, K = a.K;
        const int kslice = K / a.SK, k0 = split * kslice;
        const bool single_chunk = (M <= 8 && kslice <= 1024) || (M <= 4 && kslice <= 2048);
        const int kc = single_chunk ? kslice : (kslice < kMmChunk ? kslice : kMmChunk);
        const int ldx = single_chunk ? (kslice + 8) : kMmLdx;
        const int steps = kslice >> 4, chunk_steps = kc >> 4, mine = steps / WK, chunk_mine = chunk_steps / WK;

        const tf::exl3::CompactWin<K2> win(lane);
        const long long sk_ = a.stride_k[mat];
        const uint32_t* strip = a.T[mat] + (long long)nb * a.stride_nb[mat] + (long long)((k0 >> 4) + wk) * sk_ +
                                (long long)wn * W;
        const int m = lane & 15, h = lane >> 4, mr = (m < M) ? m : 0;
        const int fetch_off = (4 * lane < W) ? (4 * lane) : 0;
        tf::exl3::f32x8 acc[NT];
#pragma unroll
        for (int t = 0; t < NT; ++t) acc[t] = tf::exl3::f32x8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

        auto fetch128 = [&](int jj) -> u32x4 {
            const uint32_t* at = strip + (long long)jj * WK * sk_ + fetch_off;
            return __builtin_nontemporal_load(gl(reinterpret_cast<const u32x4*>(at)));
        };

        u32x4 pf[D];
        if (M == 1 && kc == 1024) {
            const int off = wave * 128 + 4 * lane;
            float vx[4], vs[4], v[4], out[4];
            load4_x(a.x, a.x_kind, k0 + off, vx);
            load4_h(a.suh[mat], k0 + off, vs);
#pragma unroll
            for (int p = 0; p < D; ++p) { if (p < mine) pf[p] = fetch128(p); }
#pragma unroll
            for (int j = 0; j < 4; ++j) v[j] = vx[j] * vs[j];
            fwht128(v, lane);
#pragma unroll
            for (int j = 0; j < 4; ++j) out[j] = v[j] * kHadScale;
            store4_h(reinterpret_cast<__half*>(sm.xs), off, out);
            lds_barrier();
        } else {
            mm_stage_x<true>(a.x, a.x_kind, a.suh[mat], sm.xs, M, K, k0, kc, ldx, wave, lane);
            lds_barrier();
#pragma unroll
            for (int p = 0; p < D; ++p) { if (p < mine) pf[p] = fetch128(p); }
        }
        for (int c0 = 0; c0 < mine; c0 += chunk_mine) {
            if (c0 > 0) {
                lds_barrier();
                mm_stage_x<true>(a.x, a.x_kind, a.suh[mat], sm.xs, M, K, k0 + ((c0 * WK) << 4), kc, ldx, wave, lane);
                lds_barrier();
            }
            const int c_end = (c0 + chunk_mine < mine) ? (c0 + chunk_mine) : mine;
            for (int jj = c0; jj < c_end; ++jj) {
                const int p = jj & (D - 1);
                const u32x4 cur = pf[p];
                if (jj + D < mine) pf[p] = fetch128(jj + D);
                __builtin_amdgcn_wave_barrier();
                if (4 * lane < W) *reinterpret_cast<u32x4*>(&ws[wave][4 * lane]) = cur;
                __builtin_amdgcn_wave_barrier();
                const int kx = (((jj - c0) * WK + wk) << 4) + 8 * h;
                const tf::exl3::f16x8 xa = *reinterpret_cast<const tf::exl3::f16x8*>(&sm.xs[mr * ldx + kx]);
#pragma unroll
                for (int t = 0; t < NT; ++t) {
                    const tf::exl3::f16x8 b = tf::exl3::decode_tile_b<K2>(&ws[wave][t * TW], win);
                    acc[t] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(xa, b, acc[t]);
                }
            }
        }

        lds_barrier();
        const bool fast_red = (M <= 8);
        if (fast_red) {
            if (h == 0) {
#pragma unroll
                for (int t = 0; t < NT; ++t)
#pragma unroll
                    for (int i = 0; i < 8; ++i)
                        if (i < M) sm.red[wk * 8 + i][(wn * NT + t) * 16 + m] = acc[t][i];
            }
            lds_barrier();
        } else {
#pragma unroll
            for (int w = 0; w < WK; ++w) {
                if (wk == w) {
#pragma unroll
                    for (int t = 0; t < NT; ++t)
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            const int r = 8 * h + i, c = (wn * NT + t) * 16 + m;
                            if (r < M) sm.red[r][c] = w == 0 ? acc[t][i] : sm.red[r][c] + acc[t][i];
                        }
                }
                lds_barrier();
            }
        }

        const int col = nb * 128 + 4 * lane;
        auto load_row = [&](int r, float (&v)[4]) {
            const float4 u0 = *reinterpret_cast<const float4*>(&sm.red[r][4 * lane]);
            if (fast_red) {
                const float4 u1 = *reinterpret_cast<const float4*>(&sm.red[8 + r][4 * lane]);
                v[0] = u0.x + u1.x; v[1] = u0.y + u1.y; v[2] = u0.z + u1.z; v[3] = u0.w + u1.w;
            } else {
                v[0] = u0.x; v[1] = u0.y; v[2] = u0.z; v[3] = u0.w;
            }
        };

        if (a.SK == 1) {
            if (mat == 1) {
                for (int r = wave; r < M; r += kMmWaves) {
                    float v[4];
                    load_row(r, v);
                    mm_store(v, a.svh[1], a.y_z, a.y_kind, (long long)r * N, col, lane);
                }
            } else {
                float tmp[2][4];
                int cnt_r = 0;
                for (int r = wave; r < M; r += kMmWaves) {
                    float v[4], sv[4];
                    load_row(r, v);
                    load4_h(a.svh[0], col, sv);
                    fwht128(v, lane);
#pragma unroll
                    for (int j = 0; j < 4; ++j) tmp[cnt_r][j] = mm_gdn_round_kind(v[j] * kHadScale * sv[j], a.y_kind);
                    cnt_r++;
                }
                __syncthreads();
                cnt_r = 0;
                for (int r = wave; r < M; r += kMmWaves) {
#pragma unroll
                    for (int j = 0; j < 4; ++j) sm.g.samp[r][4 * lane + j] = tmp[cnt_r][j];
                    cnt_r++;
                }
                __syncthreads();
            }
        } else {
            const long long zs = (long long)a.nb_total * 128;
            const int zc = gnb * 128 + 4 * lane;
            for (int r = wave; r < M; r += kMmWaves) {
                float v[4];
                load_row(r, v);
                *reinterpret_cast<float4*>(a.z_sk + ((long long)split * M + r) * zs + zc) = make_float4(v[0], v[1], v[2], v[3]);
            }
            __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
            __syncthreads();
            if (tid == 0) {
                const unsigned int prev = __scoped_atomic_fetch_add(&a.flags[gnb], 1u, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_DEVICE);
                sh_flag = (static_cast<int>(prev) == a.SK - 1) ? 1 : 0;
                if (sh_flag) __scoped_atomic_store_n(&a.flags[gnb], 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
            }
            __syncthreads();
            if (!sh_flag) return;
            __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE);

            for (int r = wave; r < M; r += kMmWaves) {
                float v[4] = {0.f, 0.f, 0.f, 0.f};
                for (int s = 0; s < a.SK; ++s) {
                    const float4 q = *reinterpret_cast<const float4*>(a.z_sk + ((long long)s * M + r) * zs + zc);
                    v[0] += q.x; v[1] += q.y; v[2] += q.z; v[3] += q.w;
                }
                float sv[4];
                load4_h(a.svh[mat], col, sv);
                fwht128(v, lane);
#pragma unroll
                for (int j = 0; j < 4; ++j) v[j] = v[j] * kHadScale * sv[j];
                if (mat == 1) store4_y(a.y_z, a.y_kind, (long long)r * N + col, v);
                else {
#pragma unroll
                    for (int j = 0; j < 4; ++j) sm.g.samp[r][4 * lane + j] = mm_gdn_round_kind(v[j], a.y_kind);
                }
            }
            __syncthreads();
        }
    }

    if (tid == 0) sm.g.nwork = 0;
    __syncthreads();

    const int kh_total = a.key_heads, vh_total = a.value_heads, ratio = vh_total / kh_total;
    const int kw = kh_total * 128, ch = 2 * kw + vh_total * 128;
    unsigned int* flag0 = a.flags + a.nb_total;
    unsigned int* flag1 = flag0 + M * vh_total;

    if (mat == 1) {
        const int hv = nb;
        if (tid == 0) {
            int nw = 0;
            for (int slot = 0; slot < M; ++slot)
                nw = mm_gdn_signal(&flag1[slot * vh_total + hv], 8u, 15u, slot, hv, 1, sm.g.work, nw);
            sm.g.nwork = nw;
        }
    } else if (nb < 2 * kh_total) {
        const bool is_q = (nb < kh_total);
        const int hk = is_q ? nb : (nb - kh_total);
        const int base_ch = (is_q ? 0 : kw) + hk * 128;
        const unsigned int my_bit = is_q ? 1u : 2u;
        const float* nw_ptr = is_q ? a.qw : a.kw_w;
        const int sub0 = is_q ? 0 : 1;

        for (int slot = 0; slot < M; ++slot) {
            if (a.plan.count[slot] > 0) {
                const int row0 = a.plan.first[slot];
                const auto* desc = plan_desc(a.plan, slot);
                float* __restrict__ conv_state = reinterpret_cast<float*>(desc[plan_first(a.layer)]);
                if (tid < 128) {
                    float yv;
                    mm_gdn_conv_ch(a, conv_state, ch, base_ch + tid, sm.g.samp[row0][tid], yv);
                    sm.g.v_sh[tid] = yv;
                    sm.g.q_sh[tid] = yv * yv;
                } else if (sub0 < ratio) {
                    mm_gdn_ab_dot_128t(a, slot, hk * ratio + sub0, tid - 128, wave - 4, lane, sm.g.sh_a, sm.g.sh_b);
                }
                __syncthreads();
                if (wave == 0) {
                    float sum = 0.f;
                    for (int j = 0; j < 4; ++j) sum += sm.g.q_sh[lane + 32 * j];
#pragma unroll
                    for (int mask = 16; mask > 0; mask >>= 1) sum += __shfl_xor(sum, mask, 32);
                    if (lane == 0) sm.g.inv_sh = rsqrtf(sum / 128.f + a.qk_eps);
                } else if (tid == 32 && sub0 < ratio) {
                    mm_gdn_write_gb(a, slot, hk * ratio + sub0, sm.g.sh_a, sm.g.sh_b);
                }
                __syncthreads();
                if (tid < 128)
                    a.qkv_norm[static_cast<long long>(slot) * ch + base_ch + tid] = sm.g.v_sh[tid] * sm.g.inv_sh * nw_ptr[tid];
                for (int sub = sub0 + 2; sub < ratio; sub += 2) {
                    const int hv_e = hk * ratio + sub;
                    if (tid >= 128) mm_gdn_ab_dot_128t(a, slot, hv_e, tid - 128, wave - 4, lane, sm.g.sh_a, sm.g.sh_b);
                    __syncthreads();
                    if (tid == 0) mm_gdn_write_gb(a, slot, hv_e, sm.g.sh_a, sm.g.sh_b);
                    __syncthreads();
                }
            }
            __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
            __syncthreads();
            if (tid == 0) {
                int nw = sm.g.nwork;
                for (int sub = 0; sub < ratio; ++sub) {
                    const int hv = hk * ratio + sub;
                    nw = mm_gdn_signal(&flag0[slot * vh_total + hv], my_bit, 7u, slot, hv, 0, sm.g.work, nw);
                    nw = mm_gdn_signal(&flag1[slot * vh_total + hv], my_bit, 15u, slot, hv, 1, sm.g.work, nw);
                }
                sm.g.nwork = nw;
            }
            __syncthreads();
        }
    } else {
        const int hv = nb - 2 * kh_total;
        const int base_ch = 2 * kw + hv * 128;
        for (int slot = 0; slot < M; ++slot) {
            if (a.plan.count[slot] > 0) {
                const int row0 = a.plan.first[slot];
                const auto* desc = plan_desc(a.plan, slot);
                float* __restrict__ conv_state = reinterpret_cast<float*>(desc[plan_first(a.layer)]);
                if (tid < 128) {
                    float yv;
                    mm_gdn_conv_ch(a, conv_state, ch, base_ch + tid, sm.g.samp[row0][tid], yv);
                    a.qkv_norm[static_cast<long long>(slot) * ch + base_ch + tid] = yv;
                }
            }
            __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
            __syncthreads();
            if (tid == 0) {
                int nw = sm.g.nwork;
                nw = mm_gdn_signal(&flag0[slot * vh_total + hv], 4u, 7u, slot, hv, 0, sm.g.work, nw);
                nw = mm_gdn_signal(&flag1[slot * vh_total + hv], 4u, 15u, slot, hv, 1, sm.g.work, nw);
                sm.g.nwork = nw;
            }
            __syncthreads();
        }
    }

    __syncthreads();
    const int nwork = sm.g.nwork;
    if (nwork > 0) {
        __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE);
        for (int wi = 0; wi < nwork; ++wi) {
            const uint32_t w = sm.g.work[wi];
            mm_gdn_run_half<F16_STATE>(a, static_cast<int>(w >> 8), static_cast<int>((w >> 1) & 0x7fu), static_cast<int>(w & 1u),
                                       sm.g.q_sh, sm.g.k_sh, sm.g.v_sh);
            __syncthreads();
        }
    }
#else
    (void)a; (void)gnb; (void)split; __builtin_trap();
#endif
}

} // namespace tf_exl3

#define TF_EXL3_MM16_GDN(K2_)                                                                                          \
    extern "C" __global__ void __launch_bounds__(256)                                                                  \
    tf_exl3_mm16_rot_gdn_k##K2_##_w4(const tf_exl3::Exl3MmGdnArgs a) {                                                 \
        tf_exl3::mm16_rot_gdn_body<K2_, false>(a, blockIdx.x, blockIdx.y);                                             \
    }                                                                                                                  \
    extern "C" __global__ void __launch_bounds__(256)                                                                  \
    tf_exl3_mm16_rot_gdn_k##K2_##_w4_f16(const tf_exl3::Exl3MmGdnArgs a) {                                             \
        tf_exl3::mm16_rot_gdn_body<K2_, true>(a, blockIdx.x, blockIdx.y);                                              \
    }
TF_EXL3_MM16_GDN(10)
TF_EXL3_MM16_GDN(12)
TF_EXL3_MM16_GDN(16)
#undef TF_EXL3_MM16_GDN
