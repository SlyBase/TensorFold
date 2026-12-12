struct Exl3M24MmArgs {
    const void* x;
    const __half* suh;
    const uint32_t* T;
    long long stride_k;
    long long stride_nb;
    const __half* svh;
    void* y;
    float* z;
    unsigned int* flags;
    int N;
    int x_kind;
    int y_kind;
    int M;
    int K;
    int SK;
    int rot;
};

// Exact FP16 small-M (1..16) gfx1201 WMMA for mul24 (dense fallback + QSA group + LM-head rescore).
#if TF_DEVICE_WMMA_GFX12
union Exl3M24Mm16F16Sm {
    struct {
        _Float16 xs[16][128];
    } k;
    float red[2][16][128];
};
#endif

template <int K2>
__device__ __forceinline__ void m24_mm16_f16_slot(const Exl3M24MmArgs& a, int nb, int slot_id
#if TF_DEVICE_WMMA_GFX12
    , Exl3M24Mm16F16Sm& sm
#endif
) {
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
            if (a.rot) {
                float vx[4], vs[4];
                load4(a.x, a.x_kind, at, vx);
                load4_f16(a.suh, kbase + 4 * lane, vs);
                float v[4] = {vx[0] * vs[0], vx[1] * vs[1], vx[2] * vs[2], vx[3] * vs[3]};
                fwht128(v, lane);
                float o[4] = {v[0] * kHadScale, v[1] * kHadScale, v[2] * kHadScale, v[3] * kHadScale};
                store4_f16(reinterpret_cast<__half*>(&sm.k.xs[r][0]), 4 * lane, o);
            } else {
                const u32x2 u = *gl(reinterpret_cast<const u32x2*>(static_cast<const __half*>(a.x) + at));
                *reinterpret_cast<u32x2*>(&sm.k.xs[r][4 * lane]) = u;
            }
        }
        lds_barrier();

        if constexpr (K2 == 8) {
            for (int ks = wk; ks < 8; ks += kWK) {
                const f16x8 xa = *reinterpret_cast<const f16x8*>(&sm.k.xs[mr][ks * 16 + 8 * h]);
                uint32_t n0 = 0, n1 = 0;
                if (ks + kWK < 8) {
                    const uint32_t* nr = a.T + static_cast<long long>(nb) * a.stride_nb +
                                         static_cast<long long>((kbase >> 4) + ks + kWK) * a.stride_k + wn * kNT * TW;
                    n0 = __builtin_nontemporal_load(gl(nr + lane));
                    n1 = __builtin_nontemporal_load(gl(nr + TW + lane));
                }
                const uint32_t w0_0 = __shfl(w1_0, (lane - 1) & 31, 32);
                const uint32_t w0_1 = __shfl(w1_1, (lane - 1) & 31, 32);
                acc[0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(xa, i8_frag_to_f16(decode_mul24_i8_k8_words(w0_0, w1_0)), acc[0]);
                acc[1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(xa, i8_frag_to_f16(decode_mul24_i8_k8_words(w0_1, w1_1)), acc[1]);
                w1_0 = n0;
                w1_1 = n1;
            }
        } else {
            for (int ks = wk; ks < 8; ks += kWK) {
                const f16x8 xa = *reinterpret_cast<const f16x8*>(&sm.k.xs[mr][ks * 16 + 8 * h]);
                uint32_t nlo0 = 0, nhi0 = 0, nlo1 = 0, nhi1 = 0;
                if (ks + kWK < 8) {
                    const uint32_t* nr = a.T + static_cast<long long>(nb) * a.stride_nb +
                                         static_cast<long long>((kbase >> 4) + ks + kWK) * a.stride_k + wn * kNT * TW;
                    nlo0 = __builtin_nontemporal_load(gl(nr + lane));
                    nhi0 = __builtin_nontemporal_load(gl(nr + lhi));
                    nlo1 = __builtin_nontemporal_load(gl(nr + TW + lane));
                    nhi1 = __builtin_nontemporal_load(gl(nr + TW + lhi));
                }
                acc[0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(xa, i8_frag_to_f16(decode_mul24_i8_k12_words(w1_0, hi0, lane)), acc[0]);
                acc[1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(xa, i8_frag_to_f16(decode_mul24_i8_k12_words(w1_1, hi1, lane)), acc[1]);
                w1_0 = nlo0; hi0 = nhi0; w1_1 = nlo1; hi1 = nhi1;
            }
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
__device__ __forceinline__ void m24_mm16_f16_body(const Exl3M24MmArgs& a, int nb) {
#if TF_DEVICE_WMMA_GFX12
    __shared__ Exl3M24Mm16F16Sm sm;
    m24_mm16_f16_slot<K2>(a, nb, nb, sm);
#else
    (void)a, (void)nb;
    __builtin_trap();
#endif
}
