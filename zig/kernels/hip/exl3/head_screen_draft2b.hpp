#pragma once

// Fast 2-bit head screen for the drafter head only (lossy top-hot rescore; target greedy head stays exact).

namespace tf_exl3 {

struct HeadScreen2bArgs {
    const __half* xh;      // [M, K] rotated fp16 rows (rot_in's bits)
    const u32x4* codes;    // [K / 64, N] 64 2-bit codes a column
    const __half* scales;  // [K / 128, N] a column's step for 128 rows of K
    void* y;               // [M, N] screened scores
    float* bmax;           // [M, N / 128] each block's best screened score
    int y_kind;
    int M;
    int K;
    int N;
};

#if TF_DEVICE_WMMA_GFX12

// A column's 128 weights of K group g (w [128, N], fp32) to symmetric 2-bit codes: level (c - 1.5) * step.
__device__ __forceinline__ void screen_2b_pack_body(const float* w, u32x4* codes, __half* scales, int g, int N) {
    const int j = blockIdx.x * 128 + threadIdx.x;
    if (j >= N) return;
    float ss = 0.f;
    for (int i = 0; i < 128; ++i) {
        const float v = w[(long long)i * N + j];
        ss += v * v;
    }
    float s = 0.9957f * sqrtf(ss * (1.0f / 128.0f));
    for (int it = 0; it < 4 && s > 0.f; ++it) {
        const float inv = 1.0f / s;
        float num = 0.f, den = 0.f;
        for (int i = 0; i < 128; ++i) {
            const float v = w[(long long)i * N + j];
            const float l = fminf(fmaxf(rintf(v * inv + 1.5f), 0.f), 3.f) - 1.5f;
            num += v * l;
            den += l * l;
        }
        if (!(num > 0.f) || !(den > 0.f)) break;
        s = num / den;
    }
    const __half sh = __float2half_rn(s);
    const float sq = __half2float(sh);
    scales[(long long)g * N + j] = sh;
    const float inv = sq > 0.f ? 1.0f / sq : 0.f;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        uint32_t word[4] = {0u, 0u, 0u, 0u};
        for (int i = 0; i < 64; ++i) {
            const float v = w[(long long)(h * 64 + i) * N + j];
            const uint32_t c = static_cast<uint32_t>(fminf(fmaxf(rintf(v * inv + 1.5f), 0.f), 3.f));
            const int r = i & 15;
            word[i >> 4] |= c << (2 * (r >> 1) + 16 * (r & 1));
        }
        codes[(long long)(2 * g + h) * N + j] = u32x4{word[0], word[1], word[2], word[3]};
    }
}

// Fast 2-bit screened scores of rows [0, M) for this workgroup's 128 columns and each row's block max.
template <int MR, int PF>
__device__ __forceinline__ void screen_2b_body(const HeadScreen2bArgs& a) {
    __shared__ float gsum[MR][kScreenMaxK / 128];
    __shared__ float wmax[MR][4];
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const int M = a.M, K = a.K, N = a.N, G = K >> 7;
    const int j = blockIdx.x * 128 + tid;
    for (int i = tid; i < M * G; i += 128) {
        const int r = i / G, g = i % G;
        const _Float16* xr = reinterpret_cast<const _Float16*>(a.xh) + (long long)r * K + g * 128;
        float s = 0.f;
        for (int k = 0; k < 128; ++k) s += static_cast<float>(xr[k]);
        gsum[r][g] = s;
    }
    lds_barrier();

    float out[MR];
#pragma unroll
    for (int r = 0; r < MR; ++r) out[r] = 0.f;
    const u32x4* col = a.codes + j;
    u32x4 ring[PF][2];
#pragma unroll
    for (int p = 0; p < PF; ++p) {
        const int g = p < G ? p : G - 1;
        ring[p][0] = __builtin_nontemporal_load(gl(col + (long long)(2 * g) * N));
        ring[p][1] = __builtin_nontemporal_load(gl(col + (long long)(2 * g + 1) * N));
    }
    for (int g0 = 0; g0 < G; g0 += PF) {
#pragma unroll
        for (int pp = 0; pp < PF; ++pp) {
            const int g = g0 + pp;
            const u32x4 cur[2] = {ring[pp][0], ring[pp][1]};
            const int gn = (g + PF < G) ? g + PF : G - 1;
            ring[pp][0] = __builtin_nontemporal_load(gl(col + (long long)(2 * gn) * N));
            ring[pp][1] = __builtin_nontemporal_load(gl(col + (long long)(2 * gn + 1) * N));
            const float s = __half2float(a.scales[(long long)g * N + j]);
            float acc[MR];
#pragma unroll
            for (int r = 0; r < MR; ++r) acc[r] = 0.f;
#pragma unroll
            for (int h = 0; h < 2; ++h) {
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const int k0 = g * 128 + h * 64 + q * 16;
                    uint32_t hb[8];
#pragma unroll
                    for (int p = 0; p < 8; ++p) hb[p] = ((cur[h][q] >> (2 * p)) & 0x00030003u) | 0x64006400u;
#pragma unroll
                    for (int r = 0; r < MR; ++r) {
                        if (r < M) {
                            const cu32p xr = (cu32p)(a.xh + (long long)r * K + k0);
#pragma unroll
                            for (int p = 0; p < 8; ++p) {
                                acc[r] = __builtin_amdgcn_fdot2(__builtin_bit_cast(h2_t, hb[p]),
                                                                __builtin_bit_cast(h2_t, xr[p]), acc[r], false);
                            }
                        }
                    }
                }
            }
#pragma unroll
            for (int r = 0; r < MR; ++r) out[r] += s * (acc[r] - 1025.5f * (r < M ? gsum[r][g] : 0.f));
        }
    }

#pragma unroll
    for (int r = 0; r < MR; ++r) {
        if (r < M) {
            const float v = out[r];
            const long long at = (long long)r * N + j;
            if (a.y_kind == 2) {
                static_cast<uint16_t*>(a.y)[at] = float_to_bf16(v);
            } else if (a.y_kind == 0) {
                static_cast<float*>(a.y)[at] = v;
            } else {
                static_cast<__half*>(a.y)[at] = __float2half_rn(v);
            }
            float m = a.y_kind == 2 ? __uint_as_float(static_cast<uint32_t>(float_to_bf16(v)) << 16) : v;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor(m, o, 32));
            if (lane == 0) wmax[r][wave] = m;
        }
    }
    lds_barrier();
    if (tid < M) {
        const float m = fmaxf(fmaxf(wmax[tid][0], wmax[tid][1]), fmaxf(wmax[tid][2], wmax[tid][3]));
        a.bmax[(long long)tid * (N >> 7) + blockIdx.x] = m;
    }
}


// The same screen on gfx12's matrix cores for 9 to 32 rows: one pass over the codes for every row. A block owns 128
// columns, four waves of 32; a lane half takes 8 of a word's 16 codes (1024 + c in FP16, the bias removed per group by
// the rows' group sums, which a product with ones gives).
template <int MT>
__device__ __forceinline__ void screen_2b_w12_body(const HeadScreen2bArgs& a) {
    typedef _Float16 f16x8 __attribute__((ext_vector_type(8)));
    typedef float f32x8 __attribute__((ext_vector_type(8)));
    constexpr int NT = 2;
    __shared__ float wmax[MT * 16][4];
    const int tid = threadIdx.x, lane = tid & 31;
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int cl = lane & 15, rh = lane >> 4;
    const int M = a.M, K = a.K, N = a.N, G = K >> 7;
    const int j0 = blockIdx.x * 128 + wave * 16 * NT;
    const _Float16* xr[MT];
    bool live[MT];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        const int r = mt * 16 + cl;
        live[mt] = r < M;
        xr[mt] = reinterpret_cast<const _Float16*>(a.xh) + (long long)(live[mt] ? r : 0) * K + 8 * rh;
    }
    const f16x8 zero8 = {0, 0, 0, 0, 0, 0, 0, 0};
    const _Float16 one = 1.0f;
    const f16x8 ones = {one, one, one, one, one, one, one, one};
    const f32x8 zf = {0, 0, 0, 0, 0, 0, 0, 0};
    f32x8 out[MT][NT];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) out[mt][nt] = zf;
    const u32x4* col[NT];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) col[nt] = a.codes + j0 + nt * 16 + cl;
    const int sh = 8 * rh;  // a lane half's codes: pairs 4 rh .. 4 rh + 3 of a word
    u32x4 cur[NT][2], nxt[NT][2];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        cur[nt][0] = __builtin_nontemporal_load(gl(col[nt]));
        cur[nt][1] = __builtin_nontemporal_load(gl(col[nt] + N));
    }
    for (int g = 0; g < G; ++g) {
        const int gn = g + 1 < G ? g + 1 : g;
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            nxt[nt][0] = __builtin_nontemporal_load(gl(col[nt] + (long long)(2 * gn) * N));
            nxt[nt][1] = __builtin_nontemporal_load(gl(col[nt] + (long long)(2 * gn + 1) * N));
        }
        f32x8 d[MT][NT], sx[MT];
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            sx[mt] = zf;
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) d[mt][nt] = zf;
        }
#pragma unroll
        for (int h = 0; h < 2; ++h) {
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const int k0 = g * 128 + h * 64 + q * 16;
                f16x8 af[MT];
#pragma unroll
                for (int mt = 0; mt < MT; ++mt) af[mt] = live[mt] ? *reinterpret_cast<const f16x8*>(xr[mt] + k0) : zero8;
#pragma unroll
                for (int nt = 0; nt < NT; ++nt) {
                    const uint32_t w = cur[nt][h][q] >> sh;
                    u32x4 hb;
                    hb.x = (w & 0x00030003u) | 0x64006400u;
                    hb.y = ((w >> 2) & 0x00030003u) | 0x64006400u;
                    hb.z = ((w >> 4) & 0x00030003u) | 0x64006400u;
                    hb.w = ((w >> 6) & 0x00030003u) | 0x64006400u;
                    const f16x8 b = __builtin_bit_cast(f16x8, hb);
#pragma unroll
                    for (int mt = 0; mt < MT; ++mt) d[mt][nt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(af[mt], b, d[mt][nt]);
                }
#pragma unroll
                for (int mt = 0; mt < MT; ++mt) sx[mt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(af[mt], ones, sx[mt]);
            }
        }
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            const float s = __half2float(a.scales[(long long)g * N + j0 + nt * 16 + cl]);
#pragma unroll
            for (int mt = 0; mt < MT; ++mt)
#pragma unroll
                for (int i = 0; i < 8; ++i) out[mt][nt][i] += s * (d[mt][nt][i] - 1025.5f * sx[mt][i]);
            cur[nt][0] = nxt[nt][0];
            cur[nt][1] = nxt[nt][1];
        }
    }
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int r = mt * 16 + 8 * rh + i;
            float m = -INFINITY;
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                const float v = out[mt][nt][i];
                const long long at = (long long)r * N + j0 + nt * 16 + cl;
                float kept = v;
                if (r < M) {
                    if (a.y_kind == 2) {
                        const uint16_t b = float_to_bf16(v);
                        static_cast<uint16_t*>(a.y)[at] = b;
                        kept = __uint_as_float(static_cast<uint32_t>(b) << 16);
                    } else if (a.y_kind == 0) {
                        static_cast<float*>(a.y)[at] = v;
                    } else {
                        static_cast<__half*>(a.y)[at] = __float2half_rn(v);
                    }
                }
                m = fmaxf(m, kept);
            }
#pragma unroll
            for (int o = 8; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor(m, o, 32));
            if (cl == 0) wmax[r][wave] = m;
        }
    }
    lds_barrier();
    if (tid < M) {
        const float m = fmaxf(fmaxf(wmax[tid][0], wmax[tid][1]), fmaxf(wmax[tid][2], wmax[tid][3]));
        a.bmax[(long long)tid * (N >> 7) + blockIdx.x] = m;
    }
}

#endif

}  // namespace tf_exl3

extern "C" __global__ void __launch_bounds__(128)
    tf_exl3_head_screen_2b_pack(const float* __restrict__ w, tf_exl3::u32x4* __restrict__ codes,
                                __half* __restrict__ scales, int g, int n) {
#if TF_DEVICE_WMMA_GFX12
    tf_exl3::screen_2b_pack_body(w, codes, scales, g, n);
#else
    (void)w, (void)codes, (void)scales, (void)g, (void)n;
    __builtin_trap();
#endif
}
#if TF_DEVICE_WMMA_GFX12
#define TF_EXL3_SCREEN2B_BODY(MR_, PF_) tf_exl3::screen_2b_body<MR_, PF_>(a);
#else
#define TF_EXL3_SCREEN2B_BODY(MR_, PF_) (void)a, __builtin_trap();
#endif
extern "C" __global__ void __launch_bounds__(128) tf_exl3_head_screen_2b_m1(const tf_exl3::HeadScreen2bArgs a) {
    TF_EXL3_SCREEN2B_BODY(1, 1)
}
extern "C" __global__ void __launch_bounds__(128) tf_exl3_head_screen_2b_m4(const tf_exl3::HeadScreen2bArgs a) {
    TF_EXL3_SCREEN2B_BODY(4, 1)
}
extern "C" __global__ void __launch_bounds__(128) tf_exl3_head_screen_2b_m8(const tf_exl3::HeadScreen2bArgs a) {
    TF_EXL3_SCREEN2B_BODY(8, 2)
}
#undef TF_EXL3_SCREEN2B_BODY
#if TF_DEVICE_WMMA_GFX12
#define TF_EXL3_SCREEN2B_W12_BODY(MT_) tf_exl3::screen_2b_w12_body<MT_>(a);
#else
#define TF_EXL3_SCREEN2B_W12_BODY(MT_) (void)a, __builtin_trap();
#endif
extern "C" __global__ void __launch_bounds__(128) tf_exl3_head_screen_2b_w12_m16(const tf_exl3::HeadScreen2bArgs a) {
    TF_EXL3_SCREEN2B_W12_BODY(1)
}
extern "C" __global__ void __launch_bounds__(128) tf_exl3_head_screen_2b_w12_m32(const tf_exl3::HeadScreen2bArgs a) {
    TF_EXL3_SCREEN2B_W12_BODY(2)
}
#undef TF_EXL3_SCREEN2B_W12_BODY
