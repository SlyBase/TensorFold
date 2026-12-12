// The 512T 16-row dense body and its 8-row tile: dense.hpp includes it inside namespace tf_exl3,
// after the helpers it uses.
#pragma once

template <bool FUSE_ROT, int NW, int WK>
union M16Smem {
    __attribute__((aligned(16))) __half sh_xh[FUSE_ROT ? (16 * 1024) : 4];
    __attribute__((aligned(16))) uint32_t sh_x[FUSE_ROT ? 4 : (NW * 16 * 8)];
    __attribute__((aligned(16))) float red[WK][8][128];
};

template <int K2, int WN, int WK, bool FUSE_ROT, bool ALLOW_SK, bool WRITE_PARTIAL_ONLY, int RT>
__device__ __forceinline__ void dense_512_m16_tile(M16Smem<FUSE_ROT, WN * WK, WK>& sm, int& is_last,
                                                   const void* x_or_xh, int x_kind, const __half* suh,
                                                   const uint32_t* T, long long stride_k, long long stride_nb,
                                                   const __half* svh, void* y, float* z, unsigned int* flags,
                                                   int y_kind, int M, int K, int N, int nb, int split, int SK) {
    constexpr int NT = 8 / WN;
    constexpr int TW = 4 * K2;
    constexpr int NW = WN * WK;
    const int eff_sk = ALLOW_SK ? SK : 1;
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int wn = wave / WK, wk = wave % WK;
    const int t0 = wn * NT;
    const int t4 = lane & 3;
    const int kt_total = K >> 4;
    const int kt_split = kt_total / eff_sk;
    int kt0, per_wave;
    split_wave_k(kt_total, eff_sk, ALLOW_SK ? split : 0, WK, wk, kt0, per_wave);


    const int k_slice = kt_split << 4;
    const int k_start = (ALLOW_SK ? split : 0) * k_slice;
    if constexpr (FUSE_ROT) {
        // a wave's blocks 4 at a time: every load in flight before the first rotation (the same products and rounding)
        const int n_blks = k_slice >> 7, total = M * n_blks;
        for (int idx0 = wave; idx0 < total; idx0 += 4 * NW) {
            float vx[4][4], vs[4][4];
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const int idx = idx0 + u * NW;
                if (idx < total) {
                    const int k = k_start + (idx % n_blks) * 128 + 4 * lane;
                    load4_x(x_or_xh, x_kind, (long long)(idx / n_blks) * K + k, vx[u]);
                    load4_h(suh, k, vs[u]);
                }
            }
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const int idx = idx0 + u * NW;
                if (idx < total) {
                    float v[4], out[4];
#pragma unroll
                    for (int j = 0; j < 4; ++j) v[j] = vx[u][j] * vs[u][j];
                    fwht128(v, lane);
#pragma unroll
                    for (int j = 0; j < 4; ++j) out[j] = v[j] * kHadScale;
                    store4_h(sm.sh_xh, (long long)(idx / n_blks) * k_slice + (idx % n_blks) * 128 + 4 * lane, out);
                }
            }
        }
        __syncthreads();
    }

    const uint32_t* strip = T + (long long)nb * stride_nb + (long long)kt0 * stride_k + (long long)t0 * TW;
    const uint32_t* xh32 = reinterpret_cast<const uint32_t*>(FUSE_ROT ? static_cast<const void*>(sm.sh_xh) : x_or_xh);
    const int k_u32 = (FUSE_ROT ? k_slice : K) >> 1;
    const int kt_base = FUSE_ROT ? (kt0 - (k_start >> 4)) : kt0;
    uint32_t* wave_x = FUSE_ROT ? nullptr : (&sm.sh_x[wave * 16 * 8]);

    float acc0[NT][RT], acc1[NT][RT];
#pragma unroll
    for (int t = 0; t < NT; ++t)
#pragma unroll
        for (int r = 0; r < RT; ++r) {
            acc0[t][r] = 0.f;
            acc1[t][r] = 0.f;
        }

    if constexpr (FUSE_ROT && NT == 2 && RT > 4) {
        if (per_wave > 0) {
            int roff[RT];
#pragma unroll
            for (int r = 0; r < RT; ++r) roff[r] = __builtin_amdgcn_readfirstlane(((r < M) ? r : 0) * k_u32);
            const int xbase = kt_base * 8 + t4;
            const int last = per_wave - 1;
            RawTile<K2> ring[2][2];
            const uint32_t* s1 = (per_wave > 1) ? (strip + stride_k) : strip;
            ring[0][0].fetch(strip, lane);
            ring[0][1].fetch(strip + TW, lane);
            ring[1][0].fetch(s1, lane);
            ring[1][1].fetch(s1 + TW, lane);

            auto step_refill = [&](int slot, int j, int next_j) {
                const uint32_t* np = strip + (long long)next_j * stride_k;
                uint32_t p0[4], p1[4];
                ring[slot][0].decode(lane, p0);
                ring[slot][0].fetch(np, lane);
                ring[slot][1].decode(lane, p1);
                ring[slot][1].fetch(np + TW, lane);
                const int xoff = xbase + j * 8;
#pragma unroll
                for (int r = 0; r < RT; ++r) {
                    const int at = roff[r] + xoff;
                    const uint32_t xlo = xh32[at];
                    const uint32_t xhi = xh32[at + 4];
                    acc0[0][r] = dot2(p0[0], xlo, acc0[0][r]);
                    acc0[0][r] = dot2(p0[1], xhi, acc0[0][r]);
                    acc1[0][r] = dot2(p0[2], xlo, acc1[0][r]);
                    acc1[0][r] = dot2(p0[3], xhi, acc1[0][r]);
                    acc0[1][r] = dot2(p1[0], xlo, acc0[1][r]);
                    acc0[1][r] = dot2(p1[1], xhi, acc0[1][r]);
                    acc1[1][r] = dot2(p1[2], xlo, acc1[1][r]);
                    acc1[1][r] = dot2(p1[3], xhi, acc1[1][r]);
                }
            };

            int j0 = 0;
            for (; j0 + 1 < per_wave; j0 += 2) {
                __builtin_amdgcn_wave_barrier();
                step_refill(0, j0, (j0 + 2 < per_wave) ? (j0 + 2) : last);
                __builtin_amdgcn_wave_barrier();
                step_refill(1, j0 + 1, (j0 + 3 < per_wave) ? (j0 + 3) : last);
            }
            if (j0 < per_wave) {
                uint32_t p0[4], p1[4];
                ring[0][0].decode(lane, p0);
                ring[0][1].decode(lane, p1);
                const int xoff = xbase + j0 * 8;
#pragma unroll
                for (int r = 0; r < RT; ++r) {
                    const int at = roff[r] + xoff;
                    const uint32_t xlo = xh32[at];
                    const uint32_t xhi = xh32[at + 4];
                    acc0[0][r] = dot2(p0[0], xlo, acc0[0][r]);
                    acc0[0][r] = dot2(p0[1], xhi, acc0[0][r]);
                    acc1[0][r] = dot2(p0[2], xlo, acc1[0][r]);
                    acc1[0][r] = dot2(p0[3], xhi, acc1[0][r]);
                    acc0[1][r] = dot2(p1[0], xlo, acc0[1][r]);
                    acc0[1][r] = dot2(p1[1], xhi, acc0[1][r]);
                    acc1[1][r] = dot2(p1[2], xlo, acc1[1][r]);
                    acc1[1][r] = dot2(p1[3], xhi, acc1[1][r]);
                }
            }
        }
    } else {
        RawTile<K2> pf[NT];
        if (per_wave > 0) {
#pragma unroll
            for (int t = 0; t < NT; ++t) pf[t].fetch(strip + t * TW, lane);
        }
        const int lr = lane >> 3;
        const int l8 = lane & 7;
        for (int j = 0; j < per_wave; ++j) {
            if constexpr (!FUSE_ROT) {
#pragma unroll
                for (int r0 = 0; r0 < RT; r0 += 4) {
                    const int rr = r0 + lr;
                    wave_x[rr * 8 + l8] = (rr < M) ? gl(xh32)[(long long)rr * k_u32 + (kt_base + j) * 8 + l8] : 0u;
                }
                __builtin_amdgcn_wave_barrier();
            }
            RawTile<K2> cur[NT];
#pragma unroll
            for (int t = 0; t < NT; ++t) cur[t] = pf[t];
            if (j + 1 < per_wave) {
                const uint32_t* np = strip + (long long)(j + 1) * stride_k;
#pragma unroll
                for (int t = 0; t < NT; ++t) pf[t].fetch(np + t * TW, lane);
            }
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                uint32_t p[4];
                cur[t].decode(lane, p);
#pragma unroll
                for (int r = 0; r < RT; ++r) {
                    uint32_t xlo, xhi;
                    if constexpr (FUSE_ROT) {
                        const int xoff = (r < M) ? (r * k_u32 + (kt_base + j) * 8 + t4) : 0;
                        xlo = (r < M) ? xh32[xoff] : 0u;
                        xhi = (r < M) ? xh32[xoff + 4] : 0u;
                    } else {
                        xlo = wave_x[r * 8 + t4];
                        xhi = wave_x[r * 8 + t4 + 4];
                    }
                    acc0[t][r] = dot2(p[0], xlo, acc0[t][r]);
                    acc0[t][r] = dot2(p[1], xhi, acc0[t][r]);
                    acc1[t][r] = dot2(p[2], xlo, acc1[t][r]);
                    acc1[t][r] = dot2(p[3], xhi, acc1[t][r]);
                }
            }
        }
    }

    const int col = nb * 128 + 4 * lane;
    const int c0 = lane >> 2;
    const bool write_z = WRITE_PARTIAL_ONLY || (ALLOW_SK && eff_sk > 1);
#pragma unroll
    for (int hp = 0; hp < RT / 8; ++hp) {
        const int rlo = 8 * hp;
        if (rlo >= M) break;
        const int rn = min(M - rlo, 8);
#pragma unroll
        for (int t = 0; t < NT; ++t)
#pragma unroll
            for (int i = 0; i < 8; ++i) k_reduce4(acc0[t][rlo + i], acc1[t][rlo + i]);
        __syncthreads();
        if ((lane & 3) == 0) {
#pragma unroll
            for (int t = 0; t < NT; ++t)
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    if (i < rn) {
                        const int col_in = (t0 + t) * 16 + c0;
                        sm.red[wk][i][col_in] = acc0[t][rlo + i];
                        sm.red[wk][i][col_in + 8] = acc1[t][rlo + i];
                    }
                }
        }
        __syncthreads();
        for (int r = wave; r < rn; r += NW) {
            const float4 u0 = *reinterpret_cast<const float4*>(&sm.red[0][r][4 * lane]);
            float v[4] = {u0.x, u0.y, u0.z, u0.w};
#pragma unroll
            for (int w = 1; w < WK; ++w) {
                const float4 q = *reinterpret_cast<const float4*>(&sm.red[w][r][4 * lane]);
                v[0] += q.x;
                v[1] += q.y;
                v[2] += q.z;
                v[3] += q.w;
            }
            if (write_z) {
                const long long dst = ((long long)split * M + rlo + r) * N + col;
                if constexpr (WRITE_PARTIAL_ONLY) {
                    *reinterpret_cast<float4*>(z + dst) = make_float4(v[0], v[1], v[2], v[3]);
                } else {
#pragma unroll
                    for (int j = 0; j < 4; ++j)
                        __scoped_atomic_store_n(z + dst + j, v[j], __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
                }
            } else {
                fwht128(v, lane);
                const long long row = (long long)(rlo + r) * N + col;
#pragma unroll
                for (int j = 0; j < 4; ++j) store(y, y_kind, row + j, v[j] * kHadScale * __half2float(svh[col + j]));
            }
        }
    }

    if constexpr (WRITE_PARTIAL_ONLY || !ALLOW_SK) return;
    if (eff_sk == 1) return;

    __syncthreads();
    if (threadIdx.x == 0) {
        const unsigned int prev = __scoped_atomic_fetch_add(&flags[nb], 1u, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_DEVICE);
        is_last = (static_cast<int>(prev) == eff_sk - 1) ? 1 : 0;
        if (is_last) __scoped_atomic_store_n(&flags[nb], 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
    }
    __syncthreads();
    if (!is_last) return;

    for (int r = wave; r < M; r += NW) {
        float v[4] = {0.f, 0.f, 0.f, 0.f};
        for (int s = 0; s < eff_sk; ++s) {
            const long long src = ((long long)s * M + r) * N + col;
#pragma unroll
            for (int j = 0; j < 4; ++j) v[j] += __scoped_atomic_load_n(z + src + j, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
        }
        fwht128(v, lane);
        const long long row = (long long)r * N + col;
#pragma unroll
        for (int j = 0; j < 4; ++j) store(y, y_kind, row + j, v[j] * kHadScale * __half2float(svh[col + j]));
    }
}

// M <= 8 runs an 8-row tile (half the dot2 work and accumulators); each row's K order is the 16-row tile's.
template <int K2, int WN, int WK, bool FUSE_ROT, bool ALLOW_SK, bool WRITE_PARTIAL_ONLY>
__device__ __forceinline__ void dense_512_m16_body(const void* x_or_xh, int x_kind, const __half* suh,
                                                   const uint32_t* T, long long stride_k, long long stride_nb,
                                                   const __half* svh, void* y, float* z, unsigned int* flags,
                                                   int y_kind, int M, int K, int N, int nb, int split, int SK) {
    __shared__ M16Smem<FUSE_ROT, WN * WK, WK> sm;
    __shared__ int is_last;
    if (M <= 8) {
        dense_512_m16_tile<K2, WN, WK, FUSE_ROT, ALLOW_SK, WRITE_PARTIAL_ONLY, 8>(
            sm, is_last, x_or_xh, x_kind, suh, T, stride_k, stride_nb, svh, y, z, flags, y_kind, M, K, N, nb, split, SK);
    } else {
        dense_512_m16_tile<K2, WN, WK, FUSE_ROT, ALLOW_SK, WRITE_PARTIAL_ONLY, 16>(
            sm, is_last, x_or_xh, x_kind, suh, T, stride_k, stride_nb, svh, y, z, flags, y_kind, M, K, N, nb, split, SK);
    }
}

