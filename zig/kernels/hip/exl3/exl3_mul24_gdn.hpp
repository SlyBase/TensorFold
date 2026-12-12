// Fused gfx1201 small-M mul24 i8a8 WMMA (qkv + z) + depthwise conv + Q/K RMSNorm + a/b + plan1(_f16) state update.
// 0-ULP bit-exact to m24_dec_i8_group(qkv, z) + tf_gdn_conv_plan1_128(_f16).

template <int K2, bool F16_STATE>
__device__ __forceinline__ void m24_dec_i8_gdn_body(const tf_exl3::Exl3MmGdnArgs& a, int gnb, int split) {
#if TF_DEVICE_WMMA_GFX12
    using namespace tf_exl3;
    constexpr int TW = 4 * K2;
    constexpr int kWaves = 8, kWN = 4, kWK = 2, kNT = 2;
    const int mat = (gnb >= a.nb0) ? 1 : 0;
    const int nb = mat ? (gnb - a.nb0) : gnb;
    const int tid = static_cast<int>(threadIdx.x);
    const int wave = uniform_i32(tid >> 5);
    const int lane = tid & 31;
    const int wn = wave / kWK, wk = wave % kWK;
    const int m = lane & 15, h = lane >> 4;
    const int M = a.M, K = a.K, N = a.N[mat];
    const int kslice = K / a.SK, k0 = split * kslice;
    const int n_kb = kslice >> 7;
    const int lhi = 32 + (lane & 15);

    __shared__ union {
        struct {
            int8_t xs[16][128];
            float xsc[16];
        } k;
        float red[kWK][16][128];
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
    __shared__ int sh_flag;

    {
        const uint32_t* t_mat = a.T[mat];
        const long long sk_ = a.stride_k[mat];
        const long long snb_ = a.stride_nb[mat];
        f32x8 acc[kNT] = {f32x8{}, f32x8{}};
        const int mr = (m < M) ? m : 0;

        for (int kb = 0; kb < n_kb; ++kb) {
            const int kbase = k0 + kb * 128;
            const uint32_t* row0 = t_mat + static_cast<long long>(nb) * snb_ +
                                   static_cast<long long>((kbase >> 4) + wk) * sk_ + wn * kNT * TW;
            uint32_t w1_0 = 0, w1_1 = 0, hi0 = 0, hi1 = 0;
            if constexpr (K2 == 8) {
                w1_0 = __builtin_nontemporal_load(gl(row0 + lane));
                w1_1 = __builtin_nontemporal_load(gl(row0 + TW + lane));
            } else {
                w1_0 = __builtin_nontemporal_load(gl(row0 + lane));
                hi0 = __builtin_nontemporal_load(gl(row0 + lhi));
                w1_1 = __builtin_nontemporal_load(gl(row0 + TW + lane));
                hi1 = __builtin_nontemporal_load(gl(row0 + TW + lhi));
            }

            lds_barrier();
            for (int r = wave; r < M; r += kWaves) {
                const long long at = static_cast<long long>(r) * K + kbase + 4 * lane;
                float vx[4], vs[4];
                load4(a.x, a.x_kind, at, vx);
                load4_f16(a.suh[mat], kbase + 4 * lane, vs);
                float v[4] = {vx[0] * vs[0], vx[1] * vs[1], vx[2] * vs[2], vx[3] * vs[3]};
                fwht128(v, lane);
                v[0] *= kHadScale; v[1] *= kHadScale; v[2] *= kHadScale; v[3] *= kHadScale;
                float am = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
                am = wave_max_f32(am);
                const float sc = am > 0.f ? (am * (1.f / 127.f)) : 0.f;
                const float inv = am > 0.f ? (127.f / am) : 0.f;
                int dummy = 0;
                *reinterpret_cast<uint32_t*>(&sm.k.xs[r][4 * lane]) = quant4_i8(v, inv, dummy);
                if (lane == 0) sm.k.xsc[r] = sc * kW8Scale;
            }
            lds_barrier();

            i32x8 gacc[kNT] = {i32x8{}, i32x8{}};
            if constexpr (K2 == 8) {
                for (int ks = wk; ks < 8; ks += kWK) {
                    const i32x2 xa = *reinterpret_cast<const i32x2*>(&sm.k.xs[mr][ks * 16 + 8 * h]);
                    uint32_t n0 = 0, n1 = 0;
                    if (ks + kWK < 8) {
                        const uint32_t* nr = t_mat + static_cast<long long>(nb) * snb_ +
                                             static_cast<long long>((kbase >> 4) + ks + kWK) * sk_ + wn * kNT * TW;
                        n0 = __builtin_nontemporal_load(gl(nr + lane));
                        n1 = __builtin_nontemporal_load(gl(nr + TW + lane));
                    }
                    const uint32_t w0_0 = __shfl(w1_0, (lane - 1) & 31, 32);
                    const uint32_t w0_1 = __shfl(w1_1, (lane - 1) & 31, 32);
                    gacc[0] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, xa, true, decode_mul24_i8_k8_words(w0_0, w1_0), gacc[0], false);
                    gacc[1] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, xa, true, decode_mul24_i8_k8_words(w0_1, w1_1), gacc[1], false);
                    w1_0 = n0; w1_1 = n1;
                }
            } else {
                for (int ks = wk; ks < 8; ks += kWK) {
                    const i32x2 xa = *reinterpret_cast<const i32x2*>(&sm.k.xs[mr][ks * 16 + 8 * h]);
                    uint32_t nlo0 = 0, nhi0 = 0, nlo1 = 0, nhi1 = 0;
                    if (ks + kWK < 8) {
                        const uint32_t* nr = t_mat + static_cast<long long>(nb) * snb_ +
                                             static_cast<long long>((kbase >> 4) + ks + kWK) * sk_ + wn * kNT * TW;
                        nlo0 = __builtin_nontemporal_load(gl(nr + lane));
                        nhi0 = __builtin_nontemporal_load(gl(nr + lhi));
                        nlo1 = __builtin_nontemporal_load(gl(nr + TW + lane));
                        nhi1 = __builtin_nontemporal_load(gl(nr + TW + lhi));
                    }
                    gacc[0] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, xa, true, decode_mul24_i8_k12_words(w1_0, hi0, lane), gacc[0], false);
                    gacc[1] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, xa, true, decode_mul24_i8_k12_words(w1_1, hi1, lane), gacc[1], false);
                    w1_0 = nlo0; hi0 = nhi0; w1_1 = nlo1; hi1 = nhi1;
                }
            }
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int rr = 8 * h + r;
                const float sc = (rr < M) ? sm.k.xsc[rr] : 0.f;
#pragma unroll
                for (int t = 0; t < kNT; ++t)
                    acc[t][r] = __builtin_fmaf(sc, static_cast<float>(gacc[t][r]), acc[t][r]);
            }
        }

        lds_barrier();
#pragma unroll
        for (int t = 0; t < kNT; ++t) {
            const int col = wn * 32 + t * 16 + m;
#pragma unroll
            for (int r = 0; r < 8; ++r) sm.red[wk][8 * h + r][col] = acc[t][r];
        }
        lds_barrier();

        const int col0 = nb * 128 + 4 * lane;
        if (a.SK == 1) {
            float sv[4];
            load4_f16(a.svh[mat], col0, sv);
            if (mat == 1) {
                for (int r = wave; r < M; r += kWaves) {
                    const f32x4 u0 = *reinterpret_cast<const f32x4*>(&sm.red[0][r][4 * lane]);
                    const f32x4 u1 = *reinterpret_cast<const f32x4*>(&sm.red[1][r][4 * lane]);
                    float v[4] = {u0[0] + u1[0], u0[1] + u1[1], u0[2] + u1[2], u0[3] + u1[3]};
                    fwht128(v, lane);
                    float o4[4] = {v[0] * kHadScale * sv[0], v[1] * kHadScale * sv[1],
                                   v[2] * kHadScale * sv[2], v[3] * kHadScale * sv[3]};
                    store4_out(a.y_z, a.y_kind, static_cast<long long>(r) * N + col0, o4);
                }
            } else {
                float tmp[2][4];
                int cnt_r = 0;
                for (int r = wave; r < M; r += kWaves) {
                    const f32x4 u0 = *reinterpret_cast<const f32x4*>(&sm.red[0][r][4 * lane]);
                    const f32x4 u1 = *reinterpret_cast<const f32x4*>(&sm.red[1][r][4 * lane]);
                    float v[4] = {u0[0] + u1[0], u0[1] + u1[1], u0[2] + u1[2], u0[3] + u1[3]};
                    fwht128(v, lane);
#pragma unroll
                    for (int j = 0; j < 4; ++j) tmp[cnt_r][j] = mm_gdn_round_kind(v[j] * kHadScale * sv[j], a.y_kind);
                    cnt_r++;
                }
                __syncthreads();
                cnt_r = 0;
                for (int r = wave; r < M; r += kWaves) {
#pragma unroll
                    for (int j = 0; j < 4; ++j) sm.g.samp[r][4 * lane + j] = tmp[cnt_r][j];
                    cnt_r++;
                }
                __syncthreads();
            }
        } else {
            const long long zs = static_cast<long long>(a.nb_total) * 128;
            const int zc = gnb * 128 + 4 * lane;
            for (int r = wave; r < M; r += kWaves) {
                const f32x4 u0 = *reinterpret_cast<const f32x4*>(&sm.red[0][r][4 * lane]);
                const f32x4 u1 = *reinterpret_cast<const f32x4*>(&sm.red[1][r][4 * lane]);
                *reinterpret_cast<f32x4*>(a.z_sk + (static_cast<long long>(split) * M + r) * zs + zc) =
                    f32x4{u0[0] + u1[0], u0[1] + u1[1], u0[2] + u1[2], u0[3] + u1[3]};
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

            float sv[4];
            load4_f16(a.svh[mat], col0, sv);
            for (int r = wave; r < M; r += kWaves) {
                float v[4] = {0.f, 0.f, 0.f, 0.f};
                for (int s = 0; s < a.SK; ++s) {
                    const f32x4 q = *reinterpret_cast<const f32x4*>(a.z_sk + (static_cast<long long>(s) * M + r) * zs + zc);
                    v[0] += q[0]; v[1] += q[1]; v[2] += q[2]; v[3] += q[3];
                }
                fwht128(v, lane);
                float o4[4] = {v[0] * kHadScale * sv[0], v[1] * kHadScale * sv[1],
                               v[2] * kHadScale * sv[2], v[3] * kHadScale * sv[3]};
                if (mat == 1) {
                    store4_out(a.y_z, a.y_kind, static_cast<long long>(r) * N + col0, o4);
                } else {
#pragma unroll
                    for (int j = 0; j < 4; ++j) sm.g.samp[r][4 * lane + j] = mm_gdn_round_kind(o4[j], a.y_kind);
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
    (void)a, (void)gnb, (void)split;
    __builtin_trap();
#endif
}
