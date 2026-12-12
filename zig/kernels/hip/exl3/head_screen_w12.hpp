// Stage 1 (gfx12 FP16 WMMA): 4-bit screened scores + exact Cauchy-Schwarz upper bounds per 32-col wave + xstats.
// Uses v_wmma_f32_16x16x16_f16 on the exact same codes4 layout -> DRAM-bound across M=1..8, 100% batch-invariant.
__device__ __forceinline__ void screen4_w12_body(const HeadScreenArgs& a) {
    typedef _Float16 f16x8 __attribute__((ext_vector_type(8)));
    typedef float f32x8 __attribute__((ext_vector_type(8)));
    constexpr int MR = kScreenMaxRows;
    constexpr int NT = 2;
    __shared__ float gsum[MR][kScreenMaxK / 128];
    __shared__ float gnorm2[MR][kScreenMaxK / 128];
    __shared__ float xnorm[MR];
    __shared__ float wmax[MR][4];
    __shared__ float wub[MR][4];
    const int tid = threadIdx.x, lane = tid & 31;
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int cl = lane & 15, rh = lane >> 4;
    const int M = a.M, K = a.K, N = a.N, G = K >> 7;
    const int j0 = blockIdx.x * 128 + wave * 32;
    const bool save_stats = (blockIdx.x == 0 && a.xstats != nullptr);

    for (int i = tid; i < M * G; i += 128) {
        const int r = i / G, g = i % G;
        const _Float16* xr = reinterpret_cast<const _Float16*>(a.xh) + (long long)r * K + g * 128;
        float s = 0.f, ss = 0.f;
        for (int k = 0; k < 128; ++k) {
            const float xv = static_cast<float>(xr[k]);
            s += xv;
            ss += xv * xv;
        }
        gsum[r][g] = s;
        gnorm2[r][g] = ss;
    }
    if (save_stats) {
        const int n_q = 4 * G;
        for (int i = tid; i < M * n_q; i += 128) {
            const int r = i / n_q, gh = i - r * n_q;
            const _Float16* xr = reinterpret_cast<const _Float16*>(a.xh) + (long long)r * K + gh * 32;
            float sh = 0.f;
            for (int k = 0; k < 32; ++k) sh += static_cast<float>(xr[k]);
            a.xstats[M + i] = sh;
        }
    }
    lds_barrier();
    if (tid < M) {
        float tot = 0.f;
        for (int g = 0; g < G; ++g) tot += gnorm2[tid][g];
        const float xn = sqrtf(tot) * 1.0001f;
        xnorm[tid] = xn;
        if (save_stats) a.xstats[tid] = xn;
    }
    lds_barrier();

    const bool live_a = (cl < M);
    const _Float16* xr = reinterpret_cast<const _Float16*>(a.xh) + (long long)(live_a ? cl : 0) * K + 8 * rh;
    const f16x8 zero8 = {0, 0, 0, 0, 0, 0, 0, 0};
    const f32x8 zf = {0, 0, 0, 0, 0, 0, 0, 0};
    f32x8 out[NT] = {zf, zf};
    const u32x4* col[NT] = {a.codes + j0 + cl, a.codes + j0 + 16 + cl};
    u32x4 nxt[NT] = {__builtin_nontemporal_load(gl(col[0])), __builtin_nontemporal_load(gl(col[1]))};
    const int n_chunks = 4 * G;

    for (int g = 0; g < G; ++g) {
        f32x8 d[NT] = {zf, zf};
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            const u32x4 cur[NT] = {nxt[0], nxt[1]};
            const int idx_n = 4 * g + h + 1;
            if (idx_n < n_chunks) {
                nxt[0] = __builtin_nontemporal_load(gl(col[0] + (long long)idx_n * N));
                nxt[1] = __builtin_nontemporal_load(gl(col[1] + (long long)idx_n * N));
            }
#pragma unroll
            for (int k16 = 0; k16 < 2; ++k16) {
                const int k0 = g * 128 + h * 32 + k16 * 16;
                const f16x8 af = live_a ? *reinterpret_cast<const f16x8*>(xr + k0) : zero8;
#pragma unroll
                for (int nt = 0; nt < NT; ++nt) {
                    const uint32_t w = rh ? cur[nt][2 * k16 + 1] : cur[nt][2 * k16];
                    u32x4 hb;
                    hb.x = ((w & 0x000F000Fu) << 6) | 0x4C004C00u;
                    hb.y = ((w & 0x00F000F0u) << 2) | 0x4C004C00u;
                    hb.z = ((w & 0x0F000F00u) >> 2) | 0x4C004C00u;
                    hb.w = ((w & 0xF000F000u) >> 6) | 0x4C004C00u;
                    d[nt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(af, __builtin_bit_cast(f16x8, hb), d[nt]);
                }
            }
        }
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            const float s = __half2float(a.scales[(long long)g * N + j0 + nt * 16 + cl]);
            if (rh == 0) {
#pragma unroll
                for (int i = 0; i < MR; ++i) {
                    if (i < M) out[nt][i] += s * (d[nt][i] - 23.5f * gsum[i][g]);
                }
            }
        }
    }

    const float e4[NT] = {a.enorm[j0 + cl], a.enorm[j0 + 16 + cl]};
#pragma unroll
    for (int i = 0; i < MR; ++i) {
        if (i < M) {
            const float xn = xnorm[i];
            float m = -INFINITY;
            float u = -INFINITY;
            if (rh == 0) {
#pragma unroll
                for (int nt = 0; nt < NT; ++nt) {
                    const float v = out[nt][i];
                    const long long at = (long long)i * N + j0 + nt * 16 + cl;
                    if (a.y_f32 != nullptr) a.y_f32[at] = v;
                    const float kept = screen_store_y(a.y, a.y_kind, at, v);
                    const float ub = screen_ub_safe(v, xn, e4[nt]);
                    m = fmaxf(m, kept);
                    u = fmaxf(u, ub);
                }
            }
#pragma unroll
            for (int o = 8; o > 0; o >>= 1) {
                m = fmaxf(m, __shfl_xor(m, o, 32));
                u = fmaxf(u, __shfl_xor(u, o, 32));
            }
            if (rh == 0 && cl == 0) {
                wmax[i][wave] = m;
                wub[i][wave] = u;
            }
        }
    }
    lds_barrier();
    if (tid < M) {
        const long long at = (long long)tid * (N >> 7) + blockIdx.x;
        a.bmax[at] = fmaxf(fmaxf(wmax[tid][0], wmax[tid][1]), fmaxf(wmax[tid][2], wmax[tid][3]));
        const long long uat = at * 4;
        a.bub[uat + 0] = wub[tid][0];
        a.bub[uat + 1] = wub[tid][1];
        a.bub[uat + 2] = wub[tid][2];
        a.bub[uat + 3] = wub[tid][3];
    }
}
