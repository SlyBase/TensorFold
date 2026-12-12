// Grouped small-M mul24 dense decode (i8a8 & exact FP16) + fused GDN gnorm_out + out_proj (M=1..16).

struct Exl3M24GroupMat {
    const __half* suh;
    const uint32_t* T;
    long long stride_k;
    long long stride_nb;
    const __half* svh;
    void* y;
    int N;
    int nb_off;
    int k2;
    int _pad;
};

struct Exl3M24GroupArgs {
    const void* x;
    Exl3M24GroupMat mats[4];
    float* z;
    unsigned int* flags;
    int count;
    int x_kind;
    int y_kind;
    int M;
    int K;
    int SK;
};

struct Exl3M24GnormArgs {
    const float* gnorm_y;
    const float* gnorm_w;
    const void* gnorm_z;
    const __half* suh;
    const uint32_t* T;
    long long stride_k;
    long long stride_nb;
    const __half* svh;
    void* y;
    float* z;
    unsigned int* flags;
    int x_kind;
    int y_kind;
    int gnorm_sig;
    float gnorm_eps;
    int M;
    int K;
    int N;
    int SK;
};

__device__ __forceinline__ float m24_round_kind(float v, int kind) {
    if (kind == 1) return __half2float(__float2half_rn(v));
    if (v != v) return __uint_as_float(0x7fc00000u);
    const uint32_t u = __float_as_uint(v);
    return __uint_as_float(((u + (((u >> 16) & 1u) + 0x7fffu)) >> 16) << 16);
}

template <int K2>
__device__ __forceinline__ void m24_dec_i8_group_body(const Exl3M24GroupArgs& a) {
#if TF_DEVICE_WMMA_GFX12
    const int gnb = static_cast<int>(blockIdx.x);
    int mi = 0;
#pragma unroll
    for (int i = 1; i < 4; ++i) {
        if (i < a.count && gnb >= a.mats[i].nb_off) mi = i;
    }
    mi = uniform_i32(mi);
    const Exl3M24GroupMat& m = a.mats[mi];
    const int nb = gnb - m.nb_off;
    if (nb < 0 || nb * 128 >= m.N) return;
    Exl3M24MmArgs one{};
    one.x = a.x;
    one.suh = m.suh;
    one.T = m.T;
    one.stride_k = m.stride_k;
    one.stride_nb = m.stride_nb;
    one.svh = m.svh;
    one.y = m.y;
    one.z = a.z;
    one.flags = a.flags;
    one.N = m.N;
    one.x_kind = a.x_kind;
    one.y_kind = a.y_kind;
    one.M = a.M;
    one.K = a.K;
    one.SK = a.SK;
    one.rot = 1;
    m24_dec_i8_slot<K2>(one, nb, gnb);
#else
    (void)a;
    __builtin_trap();
#endif
}

__device__ __forceinline__ void m24_mm16_f16_group_body(const Exl3M24GroupArgs& a) {
#if TF_DEVICE_WMMA_GFX12
    __shared__ Exl3M24Mm16F16Sm sm;
    const int gnb = static_cast<int>(blockIdx.x);
    int mi = 0;
#pragma unroll
    for (int i = 1; i < 4; ++i) {
        if (i < a.count && gnb >= a.mats[i].nb_off) mi = i;
    }
    mi = uniform_i32(mi);
    const Exl3M24GroupMat& m = a.mats[mi];
    const int nb = gnb - m.nb_off;
    if (nb < 0 || nb * 128 >= m.N) return;
    Exl3M24MmArgs one{};
    one.x = a.x;
    one.suh = m.suh;
    one.T = m.T;
    one.stride_k = m.stride_k;
    one.stride_nb = m.stride_nb;
    one.svh = m.svh;
    one.y = m.y;
    one.z = a.z;
    one.flags = a.flags;
    one.N = m.N;
    one.x_kind = a.x_kind;
    one.y_kind = a.y_kind;
    one.M = a.M;
    one.K = a.K;
    one.SK = a.SK;
    one.rot = 1;
    if (m.k2 == 8) m24_mm16_f16_slot<8>(one, nb, gnb, sm);
    else m24_mm16_f16_slot<12>(one, nb, gnb, sm);
#else
    (void)a;
    __builtin_trap();
#endif
}

// Fused M=1..16 GDN gnorm_out + rot_in + i8a8 WMMA mul24 out_proj (0-ULP identical to tf_gnorm_out + m24_dec_i8).
template <int K2>
__device__ __forceinline__ void m24_dec_i8_gnorm_body(const Exl3M24GnormArgs& a) {
#if TF_DEVICE_WMMA_GFX12
    constexpr int TW = 4 * K2;
    constexpr int kWaves = 8, kWN = 4, kWK = 2, kNT = 2;
    const int nb = static_cast<int>(blockIdx.x);
    const int split = static_cast<int>(blockIdx.y);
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
        const float wv[4] = {
            a.gnorm_w[4 * lane + 0], a.gnorm_w[4 * lane + 1],
            a.gnorm_w[4 * lane + 2], a.gnorm_w[4 * lane + 3],
        };
        float vs[4];
        load4_f16(a.suh, kbase + 4 * lane, vs);
        for (int r = wave; r < M; r += kWaves) {
            const long long at = static_cast<long long>(r) * K + kbase + 4 * lane;
            const f32x4 yv = *gl(reinterpret_cast<const f32x4*>(a.gnorm_y + at));
            float sq = yv[0] * yv[0] + yv[1] * yv[1] + yv[2] * yv[2] + yv[3] * yv[3];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor(sq, off, 32);
            const float inv_rms = rsqrtf(sq * (1.f / 128.f) + a.gnorm_eps);
            float zv[4];
            if (a.x_kind == 1) {
                load4_f16(reinterpret_cast<const __half*>(a.gnorm_z), at, zv);
            } else {
                const uint16_t* zp = reinterpret_cast<const uint16_t*>(a.gnorm_z) + at;
                const u32x2 raw = *gl(reinterpret_cast<const u32x2*>(zp));
                zv[0] = __uint_as_float(static_cast<uint32_t>(raw[0] & 0xffffu) << 16);
                zv[1] = __uint_as_float(static_cast<uint32_t>(raw[0] >> 16) << 16);
                zv[2] = __uint_as_float(static_cast<uint32_t>(raw[1] & 0xffffu) << 16);
                zv[3] = __uint_as_float(static_cast<uint32_t>(raw[1] >> 16) << 16);
            }
            float v[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float g = a.gnorm_sig ? (1.f / (1.f + expf(-zv[j]))) : (zv[j] / (1.f + expf(-zv[j])));
                const float xq = m24_round_kind((yv[j] * inv_rms) * wv[j] * m24_round_kind(g, a.x_kind), a.x_kind);
                v[j] = xq * vs[j];
            }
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
                    const uint32_t* nr = a.T + static_cast<long long>(nb) * a.stride_nb +
                                         static_cast<long long>((kbase >> 4) + ks + kWK) * a.stride_k + wn * kNT * TW;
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
                    const uint32_t* nr = a.T + static_cast<long long>(nb) * a.stride_nb +
                                         static_cast<long long>((kbase >> 4) + ks + kWK) * a.stride_k + wn * kNT * TW;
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
        float* z_blk = a.z + static_cast<long long>(nb) * a.SK * s_stride;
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
            const unsigned int prev = atomicAdd(&a.flags[nb], 1u);
            last = (prev + 1u == static_cast<unsigned int>(a.SK)) ? 1u : 0u;
            if (last) a.flags[nb] = 0u;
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
    (void)a;
    __builtin_trap();
#endif
}
