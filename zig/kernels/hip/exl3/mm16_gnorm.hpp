#pragma once
// Fused M=1..16 GDN gnorm_out + rot_in + gfx12 WMMA EXL3 Split-K out_proj (0-ULP bit-exact M=1..16).
namespace tf_exl3 {
#if TF_DEVICE_WMMA_GFX12
__device__ __forceinline__ void mm_stage_gnorm(const Exl3DenseGnormM16Args& a, _Float16* xs, float (&sh_gn)[kMmWaves][128],
                                               int k, int kc, int ldx, int wave, int lane) {
    const int blks = kc >> 7, M = a.M, K = a.K;
    for (int idx = wave; idx < M * blks; idx += kMmWaves) {
        const int r = idx / blks, blk = idx % blks;
        const long long head_base = (long long)r * K + k + blk * 128;
        float by[4], bw[4], bz[4], sum = 0.f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int i = lane + 32 * j;
            by[j] = a.gnorm_y[head_base + i];
            bw[j] = a.gnorm_w != nullptr ? a.gnorm_w[i] : 1.f;
            bz[j] = load(a.gnorm_z, a.x_kind, head_base + i);
            sum += by[j] * by[j];
        }
        auto wstep = [&](auto xchg) { sum += __uint_as_float(xchg(__float_as_uint(sum))); };
        wstep([](uint32_t u) { return static_cast<uint32_t>(__builtin_amdgcn_permlanex16(u, u, 0x76543210u, 0xfedcba98u, false, false)); });
        wstep([](uint32_t u) { return static_cast<uint32_t>(__builtin_amdgcn_permlane16(u, u, 0xfedcba98u, 0x76543210u, false, false)); });
        wstep([](uint32_t u) { return static_cast<uint32_t>(__builtin_amdgcn_permlane16(u, u, 0x32107654u, 0xba98fedcu, false, false)); });
        wstep([](uint32_t u) { return static_cast<uint32_t>(__builtin_amdgcn_mov_dpp(u, 0x4e, 0xf, 0xf, true)); });
        wstep([](uint32_t u) { return static_cast<uint32_t>(__builtin_amdgcn_mov_dpp(u, 0xb1, 0xf, 0xf, true)); });
        const float inv = rsqrtf(sum / 128.f + a.gnorm_eps);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int i = lane + 32 * j;
            const float val = by[j] * inv * bw[j];
            const float gv = a.gnorm_sig ? (1.f / (1.f + expf(-bz[j]))) : (bz[j] / (1.f + expf(-bz[j])));
            sh_gn[wave][i] = df_round_kind(val * df_round_kind(gv, a.x_kind), a.x_kind);
        }
        __builtin_amdgcn_wave_barrier();
        const int off = blk * 128 + 4 * lane;
        float vs[4], v[4], out[4];
        load4_h(a.suh, k + off, vs);
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] = sh_gn[wave][4 * lane + j] * vs[j];
        fwht128(v, lane);
#pragma unroll
        for (int j = 0; j < 4; ++j) out[j] = v[j] * kHadScale;
        store4_h(reinterpret_cast<__half*>(xs), (long long)r * ldx + off, out);
    }
}
#endif

template <int MR>
struct MmGnormSm {
    union {
        __attribute__((aligned(16))) _Float16 xs[MR * kMmLdx];
        __attribute__((aligned(16))) float red[2][MR][128];
    } sm;
    union {
        __attribute__((aligned(16))) uint32_t ws[kMmWaves][128];
        __attribute__((aligned(16))) float gn[kMmWaves][128];
    } wsm;
    int is_last;
};

// Fused M=1..16 GDN gnorm_out + rot_in + gfx12 WMMA EXL3 Split-K out_proj (0-ULP bit-exact across M=1..16).
template <int K2, int WN, int MR = 16>
__device__ __forceinline__ bool mm16_gnorm_core(const Exl3DenseGnormM16Args& a, int nb, int split, MmGnormSm<MR>& st) {
#if TF_DEVICE_WMMA_GFX12
    constexpr int TW = 4 * K2, WK = kMmWaves / WN, NT = 8 / WN, W = NT * TW, D = kMmDepth;
    const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5);
    const int lane = threadIdx.x & 31, wn = wave / WK, wk = wave % WK;
    const int M = a.M, K = a.K, N = a.N;
    const int kslice = K / a.SK, k0 = split * kslice;
    const int kc = (MR == 16 && M <= 8 && kslice <= 1024) ? kslice : (kslice < kMmChunk ? kslice : kMmChunk);
    const int ldx = kc + 8;
    const int mine = (kslice >> 4) / WK, chunk_mine = (kc >> 4) / WK;

    auto& sm = st.sm;
    auto& wsm = st.wsm;

    const tf::exl3::CompactWin<K2> win(lane);
    const long long sk_ = a.stride_k;
    const uint32_t* strip = a.T + (long long)nb * a.stride_nb + (long long)((k0 >> 4) + wk) * sk_ + (long long)wn * W;
    const int m = lane & 15, h = lane >> 4;
    const int fetch_off = (4 * lane < W) ? (4 * lane) : 0;
    const int mr = (m < M) ? m * ldx : 0;
    tf::exl3::f32x8 acc[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = tf::exl3::f32x8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    auto fetch = [&](int jj) -> u32x4 {
        const uint32_t* at = strip + (long long)(jj < mine ? jj : mine - 1) * WK * sk_ + fetch_off;
        return __builtin_nontemporal_load(gl(reinterpret_cast<const u32x4*>(at)));
    };
    u32x4 pf[D];
#pragma unroll
    for (int p = 0; p < D; ++p) pf[p] = fetch(p);
    mm_stage_gnorm(a, sm.xs, wsm.gn, k0, kc, ldx, wave, lane);
    lds_barrier();
    for (int c0 = 0; c0 < mine; c0 += chunk_mine) {
        if (c0 > 0) {
            lds_barrier();
            mm_stage_gnorm(a, sm.xs, wsm.gn, k0 + ((c0 * WK) << 4), kc, ldx, wave, lane);
            lds_barrier();
        }
        for (int j0 = c0; j0 < c0 + chunk_mine; j0 += D) {
#pragma unroll
            for (int p = 0; p < D; ++p) {
                const int jj = j0 + p;
                __builtin_amdgcn_wave_barrier();
                *reinterpret_cast<u32x4*>(&wsm.ws[wave][4 * lane]) = pf[p];
                pf[p] = fetch(jj + D);
                __builtin_amdgcn_wave_barrier();
                const int kx = (((jj - c0) * WK + wk) << 4) + 8 * h;
                const tf::exl3::f16x8 xa = *reinterpret_cast<const tf::exl3::f16x8*>(&sm.xs[mr + kx]);
#pragma unroll
                for (int t = 0; t < NT; ++t) {
                    const tf::exl3::f16x8 b = tf::exl3::decode_tile_b<K2>(&wsm.ws[wave][t * TW], win);
                    acc[t] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(xa, b, acc[t]);
                }
                __builtin_amdgcn_sched_barrier(0);
            }
        }
    }

    const int col = nb * 128 + 4 * lane;
    const long long s_stride = (long long)M * 128;
    float* z_blk = a.z + (long long)nb * a.SK * s_stride;
    lds_barrier();
#pragma unroll
    for (int t = 0; t < NT; ++t)
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            if (8 * h + i < M) sm.red[wk][8 * h + i][(wn * NT + t) * 16 + m] = acc[t][i];
        }
    lds_barrier();
    for (int r = wave; r < M; r += kMmWaves) {
        const float4 u0 = *reinterpret_cast<const float4*>(&sm.red[0][r][4 * lane]);
        const float4 u1 = *reinterpret_cast<const float4*>(&sm.red[1][r][4 * lane]);
        float v[4] = {u0.x + u1.x, u0.y + u1.y, u0.z + u1.z, u0.w + u1.w};
        if (a.SK == 1) {
            mm_store(v, a.svh, a.y, a.y_kind, (long long)r * N, col, lane);
        } else {
            float* dst = z_blk + (long long)split * s_stride + (long long)r * 128 + 4 * lane;
            *reinterpret_cast<float4*>(dst) = make_float4(v[0], v[1], v[2], v[3]);
        }
    }
    if (a.SK == 1) return true;
    __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
    lds_barrier();
    if (threadIdx.x == 0) {
        const unsigned int prev = __scoped_atomic_fetch_add(&a.flags[nb], 1u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
        st.is_last = (static_cast<int>(prev) == a.SK - 1) ? 1 : 0;
        if (st.is_last) __scoped_atomic_store_n(&a.flags[nb], 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
    }
    lds_barrier();
    if (!st.is_last) return false;
    __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE);
    for (int r = wave; r < M; r += kMmWaves) {
        float v[4] = {0.f, 0.f, 0.f, 0.f};
        for (int s = 0; s < a.SK; ++s) {
            const float4 q = *reinterpret_cast<const float4*>(z_blk + (long long)s * s_stride + (long long)r * 128 + 4 * lane);
            v[0] += q.x; v[1] += q.y; v[2] += q.z; v[3] += q.w;
        }
        mm_store(v, a.svh, a.y, a.y_kind, (long long)r * N, col, lane);
    }
    return true;
#else
    (void)a; (void)nb; (void)split; (void)st; __builtin_trap(); return false;
#endif
}

template <int K2, int WN, int MR = 16>
__device__ __forceinline__ void mm16_gnorm_body(const Exl3DenseGnormM16Args& a) {
    __shared__ MmGnormSm<MR> st;
    mm16_gnorm_core<K2, WN, MR>(a, blockIdx.x, blockIdx.y, st);
}

}  // namespace tf_exl3

#define TF_EXL3_MM16_GNORM(K2_, WN_)                                                                                   \
    extern "C" __global__ void __launch_bounds__(256, 3)                                                               \
        tf_exl3_mm16_gnorm_k##K2_##_w##WN_(const tf_exl3::Exl3DenseGnormM16Args a) {                                   \
        tf_exl3::mm16_gnorm_body<K2_, WN_, 16>(a);                                                                     \
    }                                                                                                                  \
    extern "C" __global__ void __launch_bounds__(256, 4)                                                               \
        tf_exl3_mm8_gnorm_k##K2_##_w##WN_(const tf_exl3::Exl3DenseGnormM16Args a) {                                    \
        tf_exl3::mm16_gnorm_body<K2_, WN_, 8>(a);                                                                      \
    }
TF_EXL3_MM16_GNORM(12, 4)
TF_EXL3_MM16_GNORM(16, 4)
#undef TF_EXL3_MM16_GNORM
