#pragma once

// Decode router for 1..16 rows (the window router's sums, bit for bit) with the pick fused into the last block.

#include "exl3/router_select.hpp"

namespace tf_exl3 {

// x [M, d] (fp16 kind 1, bf16 kind 2) times router rows [e, d] (fp32, fp16, or bf16) to logits [M, e].
// With `pick`, the block finishing last runs router_select_group_fast over the logits (top_k + shared gate + grouping).
struct Exl3RouterArgs {
    const void* x;
    const void* rows;
    float* logits;
    int* pick;
    float* wts;
    int* uids;
    int* ucount;
    int* members;
    unsigned int* flag;
    int M;
    int d;
    int e;
    int top_k;
    int maxm;
    int* xitems;
    int chunk;
};

typedef float rt_f32x4 __attribute__((ext_vector_type(4)));
constexpr int kRtExperts = 4;
constexpr int kRtGroups = 16;
constexpr int kRtChunk = 512;

__device__ __forceinline__ float4 rt_widen(u32x2 v, int kind) {
    const uint32_t w0 = v[0];
    const uint32_t w1 = v[1];
    if (kind == 1) {
        const __half2 a = __builtin_bit_cast(__half2, w0);
        const __half2 b = __builtin_bit_cast(__half2, w1);
        return make_float4(__low2float(a), __high2float(a), __low2float(b), __high2float(b));
    }
    return make_float4(__uint_as_float(w0 << 16), __uint_as_float(w0 & 0xffff0000u), __uint_as_float(w1 << 16),
                       __uint_as_float(w1 & 0xffff0000u));
}

// Wave-32 xor-butterfly sum in exact 16->8->4->2->1 order (bit-exact with routerWindow, 0 ds_bpermute on gfx11/12).
__device__ __forceinline__ float rt_wave_sum(float v) {
#if defined(__GFX11__) || defined(__GFX12__)
    auto step = [&](auto xchg) { v += __uint_as_float(xchg(__float_as_uint(v))); };
    step([](uint32_t u) {
        return static_cast<uint32_t>(__builtin_amdgcn_permlanex16(u, u, 0x76543210u, 0xfedcba98u, false, false));
    });
    step([](uint32_t u) {
        return static_cast<uint32_t>(__builtin_amdgcn_permlane16(u, u, 0xfedcba98u, 0x76543210u, false, false));
    });
    step([](uint32_t u) {
        return static_cast<uint32_t>(__builtin_amdgcn_permlane16(u, u, 0x32107654u, 0xba98fedcu, false, false));
    });
    step([](uint32_t u) { return static_cast<uint32_t>(__builtin_amdgcn_mov_dpp(u, 0x4e, 0xf, 0xf, true)); });
    step([](uint32_t u) { return static_cast<uint32_t>(__builtin_amdgcn_mov_dpp(u, 0xb1, 0xf, 0xf, true)); });
#else
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) v += __shfl_xor(v, mask, 32);
#endif
    return v;
}

template <int RKIND>
__device__ __forceinline__ float4 rt_load_row4(const void* rows, long long at) {
    if constexpr (RKIND == 0) {
        const rt_f32x4 v = *gl(reinterpret_cast<const rt_f32x4*>(static_cast<const float*>(rows) + at));
        return make_float4(v[0], v[1], v[2], v[3]);
    } else {
        return rt_widen(*gl(reinterpret_cast<const u32x2*>(static_cast<const uint16_t*>(rows) + at)), RKIND);
    }
}

// Fast 256T M=1..4 decode router: 4 experts/WG (65 WGs on E=257 -> all 64 CUs active) x 2 row-halves.
// M==1 skips x LDS staging/barrier entirely (direct L1-cached x + NT row loads); last block runs router_select_group_fast<256, 2>.
template <int RKIND, int KIND>
__device__ __forceinline__ void router4_body(const Exl3RouterArgs& a) {
#if TF_DEVICE_WMMA_GFX12
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const int M = a.M, d = a.d, groups = d >> 7;
    const int expert = blockIdx.x * 4 + (wave & 3);
    const int r0 = (wave >> 2) * 2;
    const bool live = (expert < a.e && r0 < M);

    __shared__ union {
        __attribute__((aligned(16))) u32x4 sx4[4][256];
        __attribute__((aligned(16))) u32x2 sx2[4][512];
        RouterSelectSm<2> sel;
        int is_last;
    } sm;

    const long long rbase = (long long)expert * d + 4 * lane;
    if (M == 1) {
        if (live) {
            const u32x2* xb2 = reinterpret_cast<const u32x2*>(a.x) + lane;
            float a0 = 0.f;
            if constexpr (RKIND == 0) {
                rt_f32x4 pf[4];
                const float* rb = static_cast<const float*>(a.rows) + rbase;
#pragma unroll
                for (int p = 0; p < 4; ++p)
                    if (p < groups) pf[p] = __builtin_nontemporal_load(gl(reinterpret_cast<const rt_f32x4*>(rb + p * 128)));
                for (int g0 = 0; g0 < groups; g0 += 4) {
#pragma unroll
                    for (int p = 0; p < 4; ++p) {
                        const int g = g0 + p;
                        if (g < groups) {
                            const rt_f32x4 rv = pf[p];
                            if (g + 4 < groups)
                                pf[p] = __builtin_nontemporal_load(gl(reinterpret_cast<const rt_f32x4*>(rb + (g + 4) * 128)));
                            const float4 v0 = rt_widen(*gl(xb2 + g * 32), KIND);
                            a0 = fmaf(v0.w, rv[3], fmaf(v0.z, rv[2], fmaf(v0.y, rv[1], fmaf(v0.x, rv[0], a0))));
                        }
                    }
                }
            } else {
                u32x2 pf[8];
                const uint16_t* rb = static_cast<const uint16_t*>(a.rows) + rbase;
#pragma unroll
                for (int p = 0; p < 8; ++p)
                    if (p < groups) pf[p] = __builtin_nontemporal_load(gl(reinterpret_cast<const u32x2*>(rb + p * 128)));
                if (groups == 16) {
#pragma unroll
                    for (int p = 0; p < 8; ++p) {
                        const float4 wv = rt_widen(pf[p], RKIND);
                        pf[p] = __builtin_nontemporal_load(gl(reinterpret_cast<const u32x2*>(rb + (p + 8) * 128)));
                        const float4 v0 = rt_widen(*gl(xb2 + p * 32), KIND);
                        a0 = fmaf(v0.w, wv.w, fmaf(v0.z, wv.z, fmaf(v0.y, wv.y, fmaf(v0.x, wv.x, a0))));
                    }
#pragma unroll
                    for (int p = 0; p < 8; ++p) {
                        const float4 wv = rt_widen(pf[p], RKIND);
                        const float4 v0 = rt_widen(*gl(xb2 + (p + 8) * 32), KIND);
                        a0 = fmaf(v0.w, wv.w, fmaf(v0.z, wv.z, fmaf(v0.y, wv.y, fmaf(v0.x, wv.x, a0))));
                    }
                } else {
                    for (int g0 = 0; g0 < groups; g0 += 8) {
#pragma unroll
                        for (int p = 0; p < 8; ++p) {
                            const int g = g0 + p;
                            if (g < groups) {
                                const float4 wv = rt_widen(pf[p], RKIND);
                                if (g + 8 < groups)
                                    pf[p] = __builtin_nontemporal_load(gl(reinterpret_cast<const u32x2*>(rb + (g + 8) * 128)));
                                const float4 v0 = rt_widen(*gl(xb2 + g * 32), KIND);
                                a0 = fmaf(v0.w, wv.w, fmaf(v0.z, wv.z, fmaf(v0.y, wv.y, fmaf(v0.x, wv.x, a0))));
                            }
                        }
                    }
                }
            }
            a0 = rt_wave_sum(a0);
            if (lane == 0)
                __scoped_atomic_store_n(a.logits + expert, a0, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
        }
    } else {
        if ((reinterpret_cast<uintptr_t>(a.x) & 15u) == 0u) {
            const int nq4 = d >> 3;
            const u32x4* xb4 = reinterpret_cast<const u32x4*>(a.x);
            for (int it = tid; it < M * nq4; it += 256) {
                const int r = it / nq4;
                const int q = it - r * nq4;
                sm.sx4[r][q] = *gl(xb4 + (long long)r * nq4 + q);
            }
        } else {
            const int nq2 = d >> 2;
            const u32x2* xb2 = reinterpret_cast<const u32x2*>(a.x);
            for (int it = tid; it < M * nq2; it += 256) {
                const int r = it / nq2;
                const int q = it - r * nq2;
                sm.sx2[r][q] = *gl(xb2 + (long long)r * nq2 + q);
            }
        }

        if constexpr (RKIND == 0) {
            rt_f32x4 pf[4];
            const float* rb = static_cast<const float*>(a.rows) + rbase;
            if (live) {
#pragma unroll
                for (int p = 0; p < 4; ++p)
                    if (p < groups) pf[p] = __builtin_nontemporal_load(gl(reinterpret_cast<const rt_f32x4*>(rb + p * 128)));
            }
            __syncthreads();
            if (live) {
                const int r1 = (r0 + 1 < M) ? (r0 + 1) : r0;
                float a0 = 0.f, a1 = 0.f;
                for (int g0 = 0; g0 < groups; g0 += 4) {
#pragma unroll
                    for (int p = 0; p < 4; ++p) {
                        const int g = g0 + p;
                        if (g < groups) {
                            const rt_f32x4 rv = pf[p];
                            if (g + 4 < groups)
                                pf[p] = __builtin_nontemporal_load(gl(reinterpret_cast<const rt_f32x4*>(rb + (g + 4) * 128)));
                            const int q = g * 32 + lane;
                            const float4 v0 = rt_widen(sm.sx2[r0][q], KIND);
                            const float4 v1 = rt_widen(sm.sx2[r1][q], KIND);
                            a0 = fmaf(v0.w, rv[3], fmaf(v0.z, rv[2], fmaf(v0.y, rv[1], fmaf(v0.x, rv[0], a0))));
                            a1 = fmaf(v1.w, rv[3], fmaf(v1.z, rv[2], fmaf(v1.y, rv[1], fmaf(v1.x, rv[0], a1))));
                        }
                    }
                }
                a0 = rt_wave_sum(a0);
                if (lane == 0)
                    __scoped_atomic_store_n(a.logits + (long long)r0 * a.e + expert, a0, __ATOMIC_RELAXED,
                                            __MEMORY_SCOPE_DEVICE);
                if (r0 + 1 < M) {
                    a1 = rt_wave_sum(a1);
                    if (lane == 0)
                        __scoped_atomic_store_n(a.logits + (long long)(r0 + 1) * a.e + expert, a1, __ATOMIC_RELAXED,
                                                __MEMORY_SCOPE_DEVICE);
                }
            }
        } else {
            u32x2 pf[8];
            const uint16_t* rb = static_cast<const uint16_t*>(a.rows) + rbase;
            if (live) {
#pragma unroll
                for (int p = 0; p < 8; ++p)
                    if (p < groups) pf[p] = __builtin_nontemporal_load(gl(reinterpret_cast<const u32x2*>(rb + p * 128)));
            }
            __syncthreads();
            if (live) {
                const int r1 = (r0 + 1 < M) ? (r0 + 1) : r0;
                float a0 = 0.f, a1 = 0.f;
                auto mac = [&](float4 wv, int g) {
                    const int q = g * 32 + lane;
                    const float4 v0 = rt_widen(sm.sx2[r0][q], KIND);
                    const float4 v1 = rt_widen(sm.sx2[r1][q], KIND);
                    a0 = fmaf(v0.w, wv.w, fmaf(v0.z, wv.z, fmaf(v0.y, wv.y, fmaf(v0.x, wv.x, a0))));
                    a1 = fmaf(v1.w, wv.w, fmaf(v1.z, wv.z, fmaf(v1.y, wv.y, fmaf(v1.x, wv.x, a1))));
                };
                if (groups == 16) {
#pragma unroll
                    for (int p = 0; p < 8; ++p) {
                        const float4 wv = rt_widen(pf[p], RKIND);
                        pf[p] = __builtin_nontemporal_load(gl(reinterpret_cast<const u32x2*>(rb + (p + 8) * 128)));
                        mac(wv, p);
                    }
#pragma unroll
                    for (int p = 0; p < 8; ++p) mac(rt_widen(pf[p], RKIND), p + 8);
                } else {
                    for (int g0 = 0; g0 < groups; g0 += 8) {
#pragma unroll
                        for (int p = 0; p < 8; ++p) {
                            const int g = g0 + p;
                            if (g < groups) {
                                const float4 wv = rt_widen(pf[p], RKIND);
                                if (g + 8 < groups)
                                    pf[p] = __builtin_nontemporal_load(gl(reinterpret_cast<const u32x2*>(rb + (g + 8) * 128)));
                                mac(wv, g);
                            }
                        }
                    }
                }
                a0 = rt_wave_sum(a0);
                if (lane == 0)
                    __scoped_atomic_store_n(a.logits + (long long)r0 * a.e + expert, a0, __ATOMIC_RELAXED,
                                            __MEMORY_SCOPE_DEVICE);
                if (r0 + 1 < M) {
                    a1 = rt_wave_sum(a1);
                    if (lane == 0)
                        __scoped_atomic_store_n(a.logits + (long long)(r0 + 1) * a.e + expert, a1, __ATOMIC_RELAXED,
                                                __MEMORY_SCOPE_DEVICE);
                }
            }
        }
    }

    if (a.pick == nullptr) return;
    __syncthreads();
    if (tid == 0) {
        const unsigned int prev = __scoped_atomic_fetch_add(a.flag, 1u, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_DEVICE);
        const int last = (prev == gridDim.x - 1) ? 1 : 0;
        sm.is_last = last;
        if (last) __scoped_atomic_store_n(a.flag, 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
    }
    __syncthreads();
    const int last = sm.is_last;
    __syncthreads();
    if (!last) return;
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
    router_select_group_fast<256, 2>(sm.sel, a.logits, a.pick, a.wts, a.uids, a.ucount, a.members, M, a.e - 1, a.top_k,
                                     1, a.maxm, a.xitems, a.chunk);
#else
    (void)a;
    __builtin_trap();
#endif
}

// 512T M=1..16 decode router: 4 experts/WG x 4 row-quarters (4 rows/wave), 16 KiB unioned LDS, overlapped D=4 rows.
// RKIND: 0 = fp32 rows, 1 = fp16 rows, 2 = bf16 rows (all bit-exact to widening rows to fp32).
template <int RKIND, int KIND>
__device__ __forceinline__ void router16_body(const Exl3RouterArgs& a) {
#if TF_DEVICE_WMMA_GFX12
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const int expert = blockIdx.x * kRtExperts + (wave & 3), r0 = 4 * (wave >> 2);
    const int M = a.M, d = a.d, groups = d >> 7;
    const bool live = expert < a.e && r0 < M;

    __shared__ union {
        __attribute__((aligned(16))) u32x4 sx4[16][64];
        __attribute__((aligned(16))) u32x2 sx2[16][128];
        RouterSelectSm<5> sel;
        int is_last;
    } sm;

    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    const bool x_a16 = (reinterpret_cast<uintptr_t>(a.x) & 15u) == 0u;
    const u32x4* xb4 = reinterpret_cast<const u32x4*>(a.x);
    const u32x2* xb2 = reinterpret_cast<const u32x2*>(a.x);
    const int d4 = d >> 3, d2 = d >> 2;
    const long long rbase = (long long)expert * d + 4 * lane;

    // One chunk of 4 K-groups: stage x rows in LDS, then 4 rows of FMAs against the chunk's router rows.
    auto chunk = [&](int c, int cg, const float4 (&wv)[4]) {
        if (x_a16) {
            const int nq4 = cg * 16;
            for (int it = tid; it < M * nq4; it += 512) {
                const int r = it / nq4;
                const int q = it - r * nq4;
                sm.sx4[r][q] = *gl(xb4 + (long long)r * d4 + c * 16 + q);
            }
        } else {
            const int nq2 = cg * 32;
            for (int it = tid; it < M * nq2; it += 512) {
                const int r = it / nq2;
                const int q = it - r * nq2;
                sm.sx2[r][q] = *gl(xb2 + (long long)r * d2 + c * 32 + q);
            }
        }
        __syncthreads();
        if (live) {
            const int r1 = (r0 + 1 < M) ? (r0 + 1) : r0;
            const int r2 = (r0 + 2 < M) ? (r0 + 2) : r0;
            const int r3 = (r0 + 3 < M) ? (r0 + 3) : r0;
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                if (s < cg) {
                    const int q = s * 32 + lane;
                    const float4 v0 = rt_widen(sm.sx2[r0][q], KIND);
                    const float4 v1 = rt_widen(sm.sx2[r1][q], KIND);
                    const float4 v2 = rt_widen(sm.sx2[r2][q], KIND);
                    const float4 v3 = rt_widen(sm.sx2[r3][q], KIND);
                    acc[0] = fmaf(v0.w, wv[s].w, fmaf(v0.z, wv[s].z, fmaf(v0.y, wv[s].y, fmaf(v0.x, wv[s].x, acc[0]))));
                    acc[1] = fmaf(v1.w, wv[s].w, fmaf(v1.z, wv[s].z, fmaf(v1.y, wv[s].y, fmaf(v1.x, wv[s].x, acc[1]))));
                    acc[2] = fmaf(v2.w, wv[s].w, fmaf(v2.z, wv[s].z, fmaf(v2.y, wv[s].y, fmaf(v2.x, wv[s].x, acc[2]))));
                    acc[3] = fmaf(v3.w, wv[s].w, fmaf(v3.z, wv[s].z, fmaf(v3.y, wv[s].y, fmaf(v3.x, wv[s].x, acc[3]))));
                }
            }
        }
        if (c + 4 < groups) __syncthreads();
    };
    if (groups == 16) {
        // d = 2048: all 16 router-row groups load at entry, so the chain holds one DRAM round trip.
        float4 wall[16];
        if (live) {
#pragma unroll
            for (int p = 0; p < 16; ++p) wall[p] = rt_load_row4<RKIND>(a.rows, rbase + p * 128);
        }
#pragma unroll
        for (int ci = 0; ci < 4; ++ci) {
            const float4 wv[4] = {wall[4 * ci], wall[4 * ci + 1], wall[4 * ci + 2], wall[4 * ci + 3]};
            chunk(4 * ci, 4, wv);
        }
    } else {
        for (int c = 0; c < groups; c += 4) {
            const int cg = (groups - c < 4) ? (groups - c) : 4;
            float4 wv[4];
            if (live) {
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    if (p < cg) wv[p] = rt_load_row4<RKIND>(a.rows, rbase + (c + p) * 128);
                }
            }
            chunk(c, cg, wv);
        }
    }
    if (live) {
#pragma unroll
        for (int rr = 0; rr < 4; ++rr) {
            if (r0 + rr < M) {
                const float v = rt_wave_sum(acc[rr]);
                if (lane == 0) {
                    __scoped_atomic_store_n(a.logits + (long long)(r0 + rr) * a.e + expert, v, __ATOMIC_RELAXED,
                                            __MEMORY_SCOPE_DEVICE);
                }
            }
        }
    }
    if (a.pick == nullptr) return;
    __syncthreads();
    if (tid == 0) {
        const unsigned int prev = __scoped_atomic_fetch_add(a.flag, 1u, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_DEVICE);
        const int last = (prev == gridDim.x - 1) ? 1 : 0;
        sm.is_last = last;
        if (last) __scoped_atomic_store_n(a.flag, 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
    }
    __syncthreads();
    const int last = sm.is_last;
    __syncthreads();
    if (!last) return;
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
    router_select_group_fast<512, 5>(sm.sel, a.logits, a.pick, a.wts, a.uids, a.ucount, a.members, M, a.e - 1, a.top_k,
                                     1, a.maxm, a.xitems, a.chunk);
#else
    (void)a;
    __builtin_trap();
#endif
}

// 64T M=1 decode router (2 experts/WG -> 129 WGs = 2 WGs/CU): 0 LDS, 0 barriers, 100% active waves, bit-exact to router16.
template <int RKIND, int KIND>
__device__ __forceinline__ void router1_body(const void* x, const void* rows, float* logits, int d, int e) {
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    const int expert = blockIdx.x * 2 + wave;
    if (expert >= e) return;
    const int groups = d >> 7;
    const long long rbase = (long long)expert * d + 4 * lane;
    const uint16_t* xb = static_cast<const uint16_t*>(x) + 4 * lane;
    float acc = 0.f;
    if constexpr (RKIND == 0) {
        constexpr int D = 4;
        const float* rb = static_cast<const float*>(rows) + rbase;
        rt_f32x4 pf[D];
        u32x2 xf[D];
        if (groups >= D) {
#pragma unroll
            for (int p = 0; p < D; ++p) {
                pf[p] = __builtin_nontemporal_load(gl(reinterpret_cast<const rt_f32x4*>(rb + p * 128)));
                xf[p] = *gl(reinterpret_cast<const u32x2*>(xb + p * 128));
            }
            int g0 = 0;
            for (; g0 + 2 * D <= groups; g0 += D) {
#pragma unroll
                for (int p = 0; p < D; ++p) {
                    const rt_f32x4 rv = pf[p];
                    const float4 xv = rt_widen(xf[p], KIND);
                    pf[p] = __builtin_nontemporal_load(gl(reinterpret_cast<const rt_f32x4*>(rb + (g0 + p + D) * 128)));
                    xf[p] = *gl(reinterpret_cast<const u32x2*>(xb + (g0 + p + D) * 128));
                    acc = fmaf(xv.w, rv[3], fmaf(xv.z, rv[2], fmaf(xv.y, rv[1], fmaf(xv.x, rv[0], acc))));
                }
            }
#pragma unroll
            for (int p = 0; p < D; ++p) {
                const rt_f32x4 rv = pf[p];
                const float4 xv = rt_widen(xf[p], KIND);
                acc = fmaf(xv.w, rv[3], fmaf(xv.z, rv[2], fmaf(xv.y, rv[1], fmaf(xv.x, rv[0], acc))));
            }
            for (int g = g0 + D; g < groups; ++g) {
                const rt_f32x4 rv = __builtin_nontemporal_load(gl(reinterpret_cast<const rt_f32x4*>(rb + g * 128)));
                const float4 xv = rt_widen(*gl(reinterpret_cast<const u32x2*>(xb + g * 128)), KIND);
                acc = fmaf(xv.w, rv[3], fmaf(xv.z, rv[2], fmaf(xv.y, rv[1], fmaf(xv.x, rv[0], acc))));
            }
        } else {
            for (int g = 0; g < groups; ++g) {
                const rt_f32x4 rv = __builtin_nontemporal_load(gl(reinterpret_cast<const rt_f32x4*>(rb + g * 128)));
                const float4 xv = rt_widen(*gl(reinterpret_cast<const u32x2*>(xb + g * 128)), KIND);
                acc = fmaf(xv.w, rv[3], fmaf(xv.z, rv[2], fmaf(xv.y, rv[1], fmaf(xv.x, rv[0], acc))));
            }
        }
    } else {
        constexpr int D = 8;
        const uint16_t* rb = static_cast<const uint16_t*>(rows) + rbase;
        u32x2 pf[D];
        u32x2 xf[D];
        if (groups >= D) {
#pragma unroll
            for (int p = 0; p < D; ++p) {
                pf[p] = __builtin_nontemporal_load(gl(reinterpret_cast<const u32x2*>(rb + p * 128)));
                xf[p] = *gl(reinterpret_cast<const u32x2*>(xb + p * 128));
            }
            int g0 = 0;
            for (; g0 + 2 * D <= groups; g0 += D) {
#pragma unroll
                for (int p = 0; p < D; ++p) {
                    const float4 wv = rt_widen(pf[p], RKIND);
                    const float4 xv = rt_widen(xf[p], KIND);
                    pf[p] = __builtin_nontemporal_load(gl(reinterpret_cast<const u32x2*>(rb + (g0 + p + D) * 128)));
                    xf[p] = *gl(reinterpret_cast<const u32x2*>(xb + (g0 + p + D) * 128));
                    acc = fmaf(xv.w, wv.w, fmaf(xv.z, wv.z, fmaf(xv.y, wv.y, fmaf(xv.x, wv.x, acc))));
                }
            }
#pragma unroll
            for (int p = 0; p < D; ++p) {
                const float4 wv = rt_widen(pf[p], RKIND);
                const float4 xv = rt_widen(xf[p], KIND);
                acc = fmaf(xv.w, wv.w, fmaf(xv.z, wv.z, fmaf(xv.y, wv.y, fmaf(xv.x, wv.x, acc))));
            }
            for (int g = g0 + D; g < groups; ++g) {
                const float4 wv = rt_widen(__builtin_nontemporal_load(gl(reinterpret_cast<const u32x2*>(rb + g * 128))), RKIND);
                const float4 xv = rt_widen(*gl(reinterpret_cast<const u32x2*>(xb + g * 128)), KIND);
                acc = fmaf(xv.w, wv.w, fmaf(xv.z, wv.z, fmaf(xv.y, wv.y, fmaf(xv.x, wv.x, acc))));
            }
        } else {
            for (int g = 0; g < groups; ++g) {
                const float4 wv = rt_widen(__builtin_nontemporal_load(gl(reinterpret_cast<const u32x2*>(rb + g * 128))), RKIND);
                const float4 xv = rt_widen(*gl(reinterpret_cast<const u32x2*>(xb + g * 128)), KIND);
                acc = fmaf(xv.w, wv.w, fmaf(xv.z, wv.z, fmaf(xv.y, wv.y, fmaf(xv.x, wv.x, acc))));
            }
        }
    }
    acc = rt_wave_sum(acc);
    if (lane == 0) logits[expert] = acc;
}

template <int KIND>
__device__ __forceinline__ void router1_rows(const void* x, const void* rows, float* logits, int d, int e, int row_kind) {
    if (row_kind == 1) {
        router1_body<1, KIND>(x, rows, logits, d, e);
    } else if (row_kind == 2) {
        router1_body<2, KIND>(x, rows, logits, d, e);
    } else {
        router1_body<0, KIND>(x, rows, logits, d, e);
    }
}


// Fast 64T M=1 decode router + fused select (2 experts/WG, 129 WGs on E=257, ~1 KiB LDS, zero idle waves).
template <int RKIND, int KIND>
__device__ __forceinline__ void router1_sel_body(const Exl3RouterArgs& a) {
#if TF_DEVICE_WMMA_GFX12
    router1_body<RKIND, KIND>(a.x, a.rows, a.logits, a.d, a.e);
    if (a.pick == nullptr) return;
    __syncthreads();
    __shared__ union {
        RouterSelectSm<1> sel;
        int is_last;
    } sm;
    if (threadIdx.x == 0) {
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
        const unsigned int prev = __scoped_atomic_fetch_add(a.flag, 1u, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_DEVICE);
        const int last = (prev == gridDim.x - 1) ? 1 : 0;
        sm.is_last = last;
        if (last) __scoped_atomic_store_n(a.flag, 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
    }
    __syncthreads();
    const int last = sm.is_last;
    __syncthreads();
    if (!last) return;
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
    router_select_group_fast<64, 1>(sm.sel, a.logits, a.pick, a.wts, a.uids, a.ucount, a.members, 1, a.e - 1, a.top_k,
                                    1, a.maxm, a.xitems, a.chunk);
#else
    (void)a;
    __builtin_trap();
#endif
}

}  // namespace tf_exl3

#define TF_EXL3_ROUTER4(NAME_, RKIND_, KIND_)                                                                          \
    extern "C" __global__ void __launch_bounds__(256) NAME_(const tf_exl3::Exl3RouterArgs a) {                         \
        tf_exl3::router4_body<RKIND_, KIND_>(a);                                                                       \
    }
TF_EXL3_ROUTER4(tf_exl3_router4_f32_h, 0, 1)
TF_EXL3_ROUTER4(tf_exl3_router4_f32_b, 0, 2)
TF_EXL3_ROUTER4(tf_exl3_router4_f16_h, 1, 1)
TF_EXL3_ROUTER4(tf_exl3_router4_f16_b, 1, 2)
TF_EXL3_ROUTER4(tf_exl3_router4_b16_h, 2, 1)
TF_EXL3_ROUTER4(tf_exl3_router4_b16_b, 2, 2)
#undef TF_EXL3_ROUTER4

#define TF_EXL3_ROUTER1_SEL(NAME_, RKIND_, KIND_)                                                                      \
    extern "C" __global__ void __launch_bounds__(64) NAME_(const tf_exl3::Exl3RouterArgs a) {                          \
        tf_exl3::router1_sel_body<RKIND_, KIND_>(a);                                                                   \
    }
TF_EXL3_ROUTER1_SEL(tf_exl3_router1_sel_f32_h, 0, 1)
TF_EXL3_ROUTER1_SEL(tf_exl3_router1_sel_f32_b, 0, 2)
TF_EXL3_ROUTER1_SEL(tf_exl3_router1_sel_f16_h, 1, 1)
TF_EXL3_ROUTER1_SEL(tf_exl3_router1_sel_f16_b, 1, 2)
TF_EXL3_ROUTER1_SEL(tf_exl3_router1_sel_b16_h, 2, 1)
TF_EXL3_ROUTER1_SEL(tf_exl3_router1_sel_b16_b, 2, 2)
#undef TF_EXL3_ROUTER1_SEL
