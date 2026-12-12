// Small-M (1..16) hardware gfx1201 i8a8 WMMA decode for mul24 (dense + 128-col deduplicated K4/K6/mixed MoE).

template <int K2>
__device__ __forceinline__ void m24_dec_i8_slot(const Exl3M24MmArgs& a, int nb, int slot_id) {
#if TF_DEVICE_WMMA_GFX12
    constexpr int TW = 4 * K2;
    constexpr int kWaves = 8, kWN = 4, kWK = 2, kNT = 2;
    const int split = blockIdx.y;
    const int wave = uniform_i32(threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int wn = wave / kWK, wk = wave % kWK;
    const int m = lane & 15, h = lane >> 4;
    const int M = a.M, K = a.K, N = a.N;
    const int kslice = K / a.SK, k0 = split * kslice;
    const int n_kb = kslice >> 7;
    const int lhi = 32 + (lane & 15);

    __shared__ union {
        struct {
            int8_t xs[16][128];
            float xsc[16];
        } k;
        float red[kWK][16][128];
    } sm;

    f32x8 acc[kNT] = {f32x8{}, f32x8{}};
    const int mr = (m < M) ? m : 0;

    for (int kb = 0; kb < n_kb; ++kb) {
        const int kbase = k0 + kb * 128;
        const uint32_t* row0 = a.T + static_cast<long long>(nb) * a.stride_nb +
                               static_cast<long long>((kbase >> 4) + wk) * a.stride_k + wn * kNT * TW;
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
                    const uint32_t* nxt_row = a.T + static_cast<long long>(nb) * a.stride_nb +
                                              static_cast<long long>((kbase >> 4) + ks + kWK) * a.stride_k + wn * kNT * TW;
                    n0 = __builtin_nontemporal_load(gl(nxt_row + lane));
                    n1 = __builtin_nontemporal_load(gl(nxt_row + TW + lane));
                }
                const uint32_t w0_0 = __shfl(w1_0, (lane - 1) & 31, 32);
                const uint32_t w0_1 = __shfl(w1_1, (lane - 1) & 31, 32);
                gacc[0] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, xa, true, decode_mul24_i8_k8_words(w0_0, w1_0), gacc[0], false);
                gacc[1] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, xa, true, decode_mul24_i8_k8_words(w0_1, w1_1), gacc[1], false);
                w1_0 = n0;
                w1_1 = n1;
            }
        } else {
            for (int ks = wk; ks < 8; ks += kWK) {
                const i32x2 xa = *reinterpret_cast<const i32x2*>(&sm.k.xs[mr][ks * 16 + 8 * h]);
                uint32_t nlo0 = 0, nhi0 = 0, nlo1 = 0, nhi1 = 0;
                if (ks + kWK < 8) {
                    const uint32_t* nxt_row = a.T + static_cast<long long>(nb) * a.stride_nb +
                                              static_cast<long long>((kbase >> 4) + ks + kWK) * a.stride_k + wn * kNT * TW;
                    nlo0 = __builtin_nontemporal_load(gl(nxt_row + lane));
                    nhi0 = __builtin_nontemporal_load(gl(nxt_row + lhi));
                    nlo1 = __builtin_nontemporal_load(gl(nxt_row + TW + lane));
                    nhi1 = __builtin_nontemporal_load(gl(nxt_row + TW + lhi));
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
        load4_f16(a.svh, col0, sv);
        for (int r = wave; r < M; r += kWaves) {
            const f32x4 u0 = *reinterpret_cast<const f32x4*>(&sm.red[0][r][4 * lane]);
            const f32x4 u1 = *reinterpret_cast<const f32x4*>(&sm.red[1][r][4 * lane]);
            float v[4] = {u0[0] + u1[0], u0[1] + u1[1], u0[2] + u1[2], u0[3] + u1[3]};
            fwht128(v, lane);
            float o4[4] = {v[0] * kHadScale * sv[0], v[1] * kHadScale * sv[1],
                           v[2] * kHadScale * sv[2], v[3] * kHadScale * sv[3]};
            store4_out(a.y, a.y_kind, static_cast<long long>(r) * N + col0, o4);
        }
    } else {
        const long long s_stride = static_cast<long long>(M) * 128;
        float* z_blk = a.z + static_cast<long long>(slot_id) * a.SK * s_stride;
        for (int r = wave; r < M; r += kWaves) {
            const f32x4 u0 = *reinterpret_cast<const f32x4*>(&sm.red[0][r][4 * lane]);
            const f32x4 u1 = *reinterpret_cast<const f32x4*>(&sm.red[1][r][4 * lane]);
            *reinterpret_cast<f32x4*>(z_blk + split * s_stride + r * 128 + 4 * lane) =
                f32x4{u0[0] + u1[0], u0[1] + u1[1], u0[2] + u1[2], u0[3] + u1[3]};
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
#else
    (void)a, (void)nb, (void)slot_id;
    __builtin_trap();
#endif
}

template <int K2>
__device__ __forceinline__ void m24_dec_i8_body(const Exl3M24MmArgs& a, int nb) {
    m24_dec_i8_slot<K2>(a, nb, nb);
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
    const uint8_t* k2_g;
    int x_kind;
    int K;
    int N;
    int maxm;
    int slots;
    int SK;
    float limit;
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
    const uint8_t* k2_d;
    int y_kind;
    int K;
    int D;
    int maxm;
};

// 128-col deduplicated MoE gate+up+SiLU+suh_d+FWHT+quant decode: MODE=8 (all K=4), MODE=12 (all K=6), MODE=0 (mixed).
template <int MODE>
__device__ __forceinline__ void m24_moe_dec_gu_i8_body(const Exl3M24MoeDecGuArgs& a) {
#if TF_DEVICE_WMMA_GFX12
    const int n_nb = a.N >> 7;
    const int nb = static_cast<int>(blockIdx.x) % n_nb;
    const int u = static_cast<int>(blockIdx.x) / n_nb;
    const int split = static_cast<int>(blockIdx.y);
    if (u >= a.ucount[0]) return;
    const int e = uniform_i32(a.uids[u]);
    const int k2 = (MODE != 0) ? MODE : uniform_i32(static_cast<int>(a.k2_g[e]));
    const int wave = uniform_i32(threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int mat = wave >> 2;
    const int wn = wave & 3;
    const int m = lane & 15, h = lane >> 4;
    const int lhi = 32 + (lane & 15);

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

    __shared__ union {
        struct { int8_t xs[2][16][128]; float xsc[2][16]; } k;
        float epi[2][16][128];
    } sm;

    const uint32_t* tg = uniform_ptr(reinterpret_cast<const uint32_t*>(a.tp_g[e]));
    const uint32_t* tu = uniform_ptr(reinterpret_cast<const uint32_t*>(a.tp_u[e]));
    const uint32_t* t_mat = mat ? tu : tg;
    const int tw = 4 * k2;
    const long long stride_k = static_cast<long long>(a.N >> 4) * tw;
    const long long stride_nb = 8 * tw;
    const int kslice = a.K / a.SK;
    const int k0 = split * kslice;
    const int n_kb = kslice >> 7;
    const int mr = (m < cnt) ? m : 0;

    f32x8 acc[2] = {f32x8{}, f32x8{}};
    for (int kb = 0; kb < n_kb; ++kb) {
        const int kbase = k0 + kb * 128;
        const int kt0 = kbase >> 4;
        const uint32_t* row0 = t_mat + nb * stride_nb + static_cast<long long>(kt0) * stride_k + wn * 2 * tw;
        uint32_t w1_0 = 0, w1_1 = 0, hi0 = 0, hi1 = 0;
        if (k2 == 8) {
            w1_0 = __builtin_nontemporal_load(gl(row0 + lane));
            w1_1 = __builtin_nontemporal_load(gl(row0 + 32 + lane));
        } else {
            w1_0 = __builtin_nontemporal_load(gl(row0 + lane));
            hi0 = __builtin_nontemporal_load(gl(row0 + lhi));
            w1_1 = __builtin_nontemporal_load(gl(row0 + 48 + lane));
            hi1 = __builtin_nontemporal_load(gl(row0 + 48 + lhi));
        }

        lds_barrier();
        for (int r = wn; r < cnt; r += 4) {
            const int tok = s_mem[r] / a.slots;
            const long long x_at = static_cast<long long>(tok) * a.K + kbase + 4 * lane;
            const long long s_at = static_cast<long long>(e) * a.K + kbase + 4 * lane;
            float vx[4], vs[4];
            load4(a.x, a.x_kind, x_at, vx);
            load4_f16(mat ? a.suh_u : a.suh_g, s_at, vs);
            float v[4] = {vx[0] * vs[0], vx[1] * vs[1], vx[2] * vs[2], vx[3] * vs[3]};
            fwht128(v, lane);
            v[0] *= kHadScale; v[1] *= kHadScale; v[2] *= kHadScale; v[3] *= kHadScale;
            float am = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
            am = wave_max_f32(am);
            const float sc = am > 0.f ? (am * (1.f / 127.f)) : 0.f;
            const float inv = am > 0.f ? (127.f / am) : 0.f;
            int dummy = 0;
            *reinterpret_cast<uint32_t*>(&sm.k.xs[mat][r][4 * lane]) = quant4_i8(v, inv, dummy);
            if (lane == 0) sm.k.xsc[mat][r] = sc * kW8Scale;
        }
        lds_barrier();

        i32x8 gacc[2] = {i32x8{}, i32x8{}};
        if (k2 == 8) {
            for (int ks = 0; ks < 8; ++ks) {
                const i32x2 xa = *reinterpret_cast<const i32x2*>(&sm.k.xs[mat][mr][ks * 16 + 8 * h]);
                uint32_t n0 = 0, n1 = 0;
                if (ks + 1 < 8) {
                    const uint32_t* nr = t_mat + nb * stride_nb + static_cast<long long>(kt0 + ks + 1) * stride_k + wn * 64;
                    n0 = __builtin_nontemporal_load(gl(nr + lane));
                    n1 = __builtin_nontemporal_load(gl(nr + 32 + lane));
                }
                const uint32_t w0_0 = __shfl(w1_0, (lane - 1) & 31, 32);
                const uint32_t w0_1 = __shfl(w1_1, (lane - 1) & 31, 32);
                gacc[0] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, xa, true, decode_mul24_i8_k8_words(w0_0, w1_0), gacc[0], false);
                gacc[1] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, xa, true, decode_mul24_i8_k8_words(w0_1, w1_1), gacc[1], false);
                w1_0 = n0; w1_1 = n1;
            }
        } else {
            for (int ks = 0; ks < 8; ++ks) {
                const i32x2 xa = *reinterpret_cast<const i32x2*>(&sm.k.xs[mat][mr][ks * 16 + 8 * h]);
                uint32_t nlo0 = 0, nhi0 = 0, nlo1 = 0, nhi1 = 0;
                if (ks + 1 < 8) {
                    const uint32_t* nr = t_mat + nb * stride_nb + static_cast<long long>(kt0 + ks + 1) * stride_k + wn * 96;
                    nlo0 = __builtin_nontemporal_load(gl(nr + lane));
                    nhi0 = __builtin_nontemporal_load(gl(nr + lhi));
                    nlo1 = __builtin_nontemporal_load(gl(nr + 48 + lane));
                    nhi1 = __builtin_nontemporal_load(gl(nr + 48 + lhi));
                }
                gacc[0] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, xa, true, decode_mul24_i8_k12_words(w1_0, hi0, lane), gacc[0], false);
                gacc[1] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, xa, true, decode_mul24_i8_k12_words(w1_1, hi1, lane), gacc[1], false);
                w1_0 = nlo0; hi0 = nhi0; w1_1 = nlo1; hi1 = nhi1;
            }
        }
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int rr = 8 * h + r;
            const float sc = (rr < cnt) ? sm.k.xsc[mat][rr] : 0.f;
            acc[0][r] = __builtin_fmaf(sc, static_cast<float>(gacc[0][r]), acc[0][r]);
            acc[1][r] = __builtin_fmaf(sc, static_cast<float>(gacc[1][r]), acc[1][r]);
        }
    }

    const int col0 = nb * 128 + 4 * lane;
    lds_barrier();
#pragma unroll
    for (int t = 0; t < 2; ++t) {
        const int col = wn * 32 + t * 16 + m;
#pragma unroll
        for (int r = 0; r < 8; ++r) sm.epi[mat][8 * h + r][col] = acc[t][r];
    }
    lds_barrier();

    if (a.SK == 1) {
        float svg[4], svu[4], sud[4];
        load4_f16(a.svh_g, static_cast<long long>(e) * a.N + col0, svg);
        load4_f16(a.svh_u, static_cast<long long>(e) * a.N + col0, svu);
        load4_f16(a.suh_d, static_cast<long long>(e) * a.N + col0, sud);
        for (int r = wave; r < cnt; r += 8) {
            const int p = s_mem[r];
            const f32x4 ug = *reinterpret_cast<const f32x4*>(&sm.epi[0][r][4 * lane]);
            const f32x4 uu = *reinterpret_cast<const f32x4*>(&sm.epi[1][r][4 * lane]);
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
    } else {
        const int slot_id = u * n_nb + nb;
        const long long s_stride = static_cast<long long>(2) * a.maxm * 128;
        float* z_blk = a.z + static_cast<long long>(slot_id) * a.SK * s_stride;
        for (int r = wave; r < cnt; r += 8) {
            *reinterpret_cast<f32x4*>(z_blk + split * s_stride + r * 128 + 4 * lane) =
                *reinterpret_cast<const f32x4*>(&sm.epi[0][r][4 * lane]);
            *reinterpret_cast<f32x4*>(z_blk + split * s_stride + (a.maxm + r) * 128 + 4 * lane) =
                *reinterpret_cast<const f32x4*>(&sm.epi[1][r][4 * lane]);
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

// 128-col deduplicated MoE down_proj decode: MODE=8 (all K=4), MODE=12 (all K=6), MODE=0 (mixed).
template <int MODE>
__device__ __forceinline__ void m24_moe_dec_dn_i8_body(const Exl3M24MoeDecDnArgs& a) {
#if TF_DEVICE_WMMA_GFX12
    const int n_nb = a.D >> 7;
    const int nb = static_cast<int>(blockIdx.x) % n_nb;
    const int u = static_cast<int>(blockIdx.x) / n_nb;
    if (u >= a.ucount[0]) return;
    const int e = uniform_i32(a.uids[u]);
    const int k2 = (MODE != 0) ? MODE : uniform_i32(static_cast<int>(a.k2_d[e]));
    const int wave = uniform_i32(threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int wn = wave >> 1, wk = wave & 1;
    const int m = lane & 15, h = lane >> 4;
    const int lhi = 32 + (lane & 15);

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

    __shared__ union {
        struct { int8_t xs[16][128]; float xsc[16]; } k;
        float red[2][16][128];
    } sm;

    const uint32_t* td = uniform_ptr(reinterpret_cast<const uint32_t*>(a.tp_d[e]));
    const int tw = 4 * k2;
    const long long stride_k = static_cast<long long>(a.D >> 4) * tw;
    const long long stride_nb = 8 * tw;
    const int n_kb = a.K >> 7;
    const int mr = (m < cnt) ? m : 0;

    f32x8 acc[2] = {f32x8{}, f32x8{}};
    for (int kb = 0; kb < n_kb; ++kb) {
        const int kbase = kb * 128;
        const int kt0 = kbase >> 4;
        const uint32_t* row0 = td + nb * stride_nb + static_cast<long long>(kt0 + wk) * stride_k + wn * 2 * tw;
        uint32_t w1_0 = 0, w1_1 = 0, hi0 = 0, hi1 = 0;
        if (k2 == 8) {
            w1_0 = __builtin_nontemporal_load(gl(row0 + lane));
            w1_1 = __builtin_nontemporal_load(gl(row0 + 32 + lane));
        } else {
            w1_0 = __builtin_nontemporal_load(gl(row0 + lane));
            hi0 = __builtin_nontemporal_load(gl(row0 + lhi));
            w1_1 = __builtin_nontemporal_load(gl(row0 + 48 + lane));
            hi1 = __builtin_nontemporal_load(gl(row0 + 48 + lhi));
        }

        lds_barrier();
        for (int r = wave; r < cnt; r += 8) {
            const int p = s_mem[r];
            *reinterpret_cast<uint32_t*>(&sm.k.xs[r][4 * lane]) =
                *gl(reinterpret_cast<const uint32_t*>(a.xd_q + static_cast<long long>(p) * a.K + kbase + 4 * lane));
            if (lane == 0) sm.k.xsc[r] = a.xd_sc[static_cast<long long>(p) * n_kb + kb];
        }
        lds_barrier();

        i32x8 gacc[2] = {i32x8{}, i32x8{}};
        if (k2 == 8) {
            for (int ks = wk; ks < 8; ks += 2) {
                const i32x2 xa = *reinterpret_cast<const i32x2*>(&sm.k.xs[mr][ks * 16 + 8 * h]);
                uint32_t n0 = 0, n1 = 0;
                if (ks + 2 < 8) {
                    const uint32_t* nr = td + nb * stride_nb + static_cast<long long>(kt0 + ks + 2) * stride_k + wn * 64;
                    n0 = __builtin_nontemporal_load(gl(nr + lane));
                    n1 = __builtin_nontemporal_load(gl(nr + 32 + lane));
                }
                const uint32_t w0_0 = __shfl(w1_0, (lane - 1) & 31, 32);
                const uint32_t w0_1 = __shfl(w1_1, (lane - 1) & 31, 32);
                gacc[0] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, xa, true, decode_mul24_i8_k8_words(w0_0, w1_0), gacc[0], false);
                gacc[1] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, xa, true, decode_mul24_i8_k8_words(w0_1, w1_1), gacc[1], false);
                w1_0 = n0; w1_1 = n1;
            }
        } else {
            for (int ks = wk; ks < 8; ks += 2) {
                const i32x2 xa = *reinterpret_cast<const i32x2*>(&sm.k.xs[mr][ks * 16 + 8 * h]);
                uint32_t nlo0 = 0, nhi0 = 0, nlo1 = 0, nhi1 = 0;
                if (ks + 2 < 8) {
                    const uint32_t* nr = td + nb * stride_nb + static_cast<long long>(kt0 + ks + 2) * stride_k + wn * 96;
                    nlo0 = __builtin_nontemporal_load(gl(nr + lane));
                    nhi0 = __builtin_nontemporal_load(gl(nr + lhi));
                    nlo1 = __builtin_nontemporal_load(gl(nr + 48 + lane));
                    nhi1 = __builtin_nontemporal_load(gl(nr + 48 + lhi));
                }
                gacc[0] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, xa, true, decode_mul24_i8_k12_words(w1_0, hi0, lane), gacc[0], false);
                gacc[1] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, xa, true, decode_mul24_i8_k12_words(w1_1, hi1, lane), gacc[1], false);
                w1_0 = nlo0; hi0 = nhi0; w1_1 = nlo1; hi1 = nhi1;
            }
        }
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int rr = 8 * h + r;
            const float sc = (rr < cnt) ? sm.k.xsc[rr] : 0.f;
            acc[0][r] = __builtin_fmaf(sc, static_cast<float>(gacc[0][r]), acc[0][r]);
            acc[1][r] = __builtin_fmaf(sc, static_cast<float>(gacc[1][r]), acc[1][r]);
        }
    }

    const int col0 = nb * 128 + 4 * lane;
    lds_barrier();
#pragma unroll
    for (int t = 0; t < 2; ++t) {
        const int col = wn * 32 + t * 16 + m;
#pragma unroll
        for (int r = 0; r < 8; ++r) sm.red[wk][8 * h + r][col] = acc[t][r];
    }
    lds_barrier();

    float sv[4];
    load4_f16(a.svh_d, static_cast<long long>(e) * a.D + col0, sv);
    for (int r = wave; r < cnt; r += 8) {
        const int p = s_mem[r];
        const f32x4 u0 = *reinterpret_cast<const f32x4*>(&sm.red[0][r][4 * lane]);
        const f32x4 u1 = *reinterpret_cast<const f32x4*>(&sm.red[1][r][4 * lane]);
        float v[4] = {u0[0] + u1[0], u0[1] + u1[1], u0[2] + u1[2], u0[3] + u1[3]};
        fwht128(v, lane);
        float o4[4] = {v[0] * kHadScale * sv[0], v[1] * kHadScale * sv[1],
                       v[2] * kHadScale * sv[2], v[3] * kHadScale * sv[3]};
        store4_out(a.y, a.y_kind, static_cast<long long>(p) * a.D + col0, o4);
    }
#else
    (void)a;
    __builtin_trap();
#endif
}
