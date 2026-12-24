#pragma once

// Fast 2-barrier, zero-ds_bpermute, popcount-ranked top-k + bf16 softmax + shared gate + expert grouping.
// 0-ULP bit-exact to select_group_body in experts.hpp for M <= 16, E <= 256, top_k <= 8, include_shared in {0, 1}.

#include "exl3/experts.hpp"

namespace tf_exl3 {

template <int NWORDS>
struct RouterSelectSm {
    __attribute__((aligned(8))) uint32_t mask[257][NWORDS];
    uint32_t active_bits[9];
    int xcnt;
    int tot_active;
};

template <>
struct RouterSelectSm<18> {
    __attribute__((aligned(8))) uint32_t row_mask[256][2];
    __attribute__((aligned(8))) uint8_t row_pick[64][8];
    uint32_t active_bits[9];
    int xcnt;
    int tot_active;
};

__device__ __forceinline__ float rt_readlane(float v, int lane) {
#if defined(__GFX11__) || defined(__GFX12__)
    return __uint_as_float(__builtin_amdgcn_readlane(__float_as_uint(v), lane));
#else
    return __shfl(v, lane, 32);
#endif
}

// Wave-32 argmax reduction (tie-breaks to smaller idx, zero ds_bpermute on gfx11/12).
__device__ __forceinline__ void rt_wave_argmax(float& best, int& idx) {
#if defined(__GFX11__) || defined(__GFX12__)
    auto step = [&](auto xchg) {
        const float o = __uint_as_float(xchg(__float_as_uint(best)));
        const int at = static_cast<int>(xchg(static_cast<uint32_t>(idx)));
        if (o > best || (o == best && at < idx)) {
            best = o;
            idx = at;
        }
    };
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
    for (int m = 16; m > 0; m >>= 1) {
        const float o = __shfl_xor(best, m, 32);
        const int at = __shfl_xor(idx, m, 32);
        if (o > best || (o == best && at < idx)) {
            best = o;
            idx = at;
        }
    }
#endif
}

template <int THREADS, int NWORDS>
__device__ __forceinline__ void router_select_group_fast(
    RouterSelectSm<NWORDS>& sm, const float* __restrict__ logits, int* __restrict__ pick, float* __restrict__ wts,
    int* __restrict__ uids, int* __restrict__ ucount, int* __restrict__ members,
    int M, int E, int top_k, int include_shared, int maxm, int* __restrict__ xitems = nullptr, int chunk = 0) {
    constexpr int kWaves = THREADS / 32;
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const int slots = top_k + include_shared;
    const int E_tot = E + include_shared;

    if constexpr (NWORDS == 18) {
        for (int e = tid; e < 256; e += THREADS) {
            *reinterpret_cast<uint64_t*>(&sm.row_mask[e][0]) = 0ull;
        }
    } else {
        const int nwords = (NWORDS == 2) ? 2 : min(NWORDS, (M * slots + 31) >> 5);
        for (int e = tid; e < E_tot; e += THREADS) {
            if constexpr (NWORDS == 2) {
                *reinterpret_cast<uint64_t*>(&sm.mask[e][0]) = 0ull;
            } else {
                for (int w = 0; w < nwords; ++w) sm.mask[e][w] = 0u;
            }
        }
    }
    if (tid < 9) sm.active_bits[tid] = 0u;
    if (tid == 0) sm.xcnt = 0;
    lds_barrier();

    for (int row = wave; row < M; row += kWaves) {
        const float* row_l = logits + (long long)row * (E + 1);
        float lv[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int id = lane + j * 32;
            lv[j] = (id < E) ? row_l[id] : -INFINITY;
        }
        float my_top = 0.f;
        int my_idx = 0;
        if (top_k == 8) {
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                float best = lv[0];
                int idx = lane;
#pragma unroll
                for (int j = 1; j < 8; ++j) {
                    if (lv[j] > best) {
                        best = lv[j];
                        idx = lane + j * 32;
                    }
                }
                rt_wave_argmax(best, idx);
                if (lane == k) {
                    my_top = best;
                    my_idx = idx;
                }
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    if (lane + j * 32 == idx) lv[j] = -INFINITY;
                }
            }
            const float top0 = rt_readlane(my_top, 0);
            const float my_ev = (lane < 8) ? expf(my_top - top0) : 0.f;
            float total = 0.f;
#pragma unroll
            for (int k = 0; k < 8; ++k) total += rt_readlane(my_ev, k);
            if (lane < 8) {
                const int q = row * slots + lane;
                pick[q] = my_idx;
                wts[q] = round_bf16(my_ev / total);
                if constexpr (NWORDS == 18) {
                    sm.row_pick[row][lane] = static_cast<uint8_t>(my_idx);
                    atomicOr(&sm.row_mask[my_idx][row >> 5], 1u << (row & 31));
                } else {
                    atomicOr(&sm.mask[my_idx][q >> 5], 1u << (q & 31));
                }
                atomicOr(&sm.active_bits[my_idx >> 5], 1u << (my_idx & 31));
            }
        } else {
            for (int k = 0; k < top_k; ++k) {
                float best = lv[0];
                int idx = lane;
#pragma unroll
                for (int j = 1; j < 8; ++j) {
                    if (lv[j] > best) {
                        best = lv[j];
                        idx = lane + j * 32;
                    }
                }
                rt_wave_argmax(best, idx);
                if (lane == k) {
                    my_top = best;
                    my_idx = idx;
                }
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    if (lane + j * 32 == idx) lv[j] = -INFINITY;
                }
            }
            const float top0 = rt_readlane(my_top, 0);
            const float my_ev = (lane < top_k) ? expf(my_top - top0) : 0.f;
            float total = 0.f;
            for (int k = 0; k < top_k; ++k) total += rt_readlane(my_ev, k);
            if (lane < top_k) {
                const int q = row * slots + lane;
                pick[q] = my_idx;
                wts[q] = round_bf16(my_ev / total);
                if constexpr (NWORDS == 18) {
                    sm.row_pick[row][lane] = static_cast<uint8_t>(my_idx);
                    atomicOr(&sm.row_mask[my_idx][row >> 5], 1u << (row & 31));
                } else {
                    atomicOr(&sm.mask[my_idx][q >> 5], 1u << (q & 31));
                }
                atomicOr(&sm.active_bits[my_idx >> 5], 1u << (my_idx & 31));
            }
        }
        if (lane == top_k && include_shared) {
            const float gate = round_bf16(row_l[E]);
            const int q = row * slots + top_k;
            pick[q] = E;
            wts[q] = round_bf16(1.f / (1.f + expf(-gate)));
            if constexpr (NWORDS != 18) {
                atomicOr(&sm.mask[E][q >> 5], 1u << (q & 31));
            }
            atomicOr(&sm.active_bits[E >> 5], 1u << (E & 31));
        }
    }
    lds_barrier();

    if (tid == 0) {
        int tot = 0;
#pragma unroll
        for (int w = 0; w < 9; ++w) tot += __popc(sm.active_bits[w]);
        ucount[0] = tot;
        sm.tot_active = tot;
    }
    lds_barrier();

    for (int e = tid; e < E; e += THREADS) {
        const int bw = e >> 5;
        const uint32_t abw = sm.active_bits[bw];
        const uint32_t bit = 1u << (e & 31);
        if (abw & bit) {
            int place = __popc(abw & (bit - 1u));
            for (int w = 0; w < bw; ++w) place += __popc(sm.active_bits[w]);
            uids[place] = e;
            if constexpr (NWORDS == 18) {
                int j = 0;
                const uint8_t eb = static_cast<uint8_t>(e);
#pragma unroll
                for (int w = 0; w < 2; ++w) {
                    uint32_t m = sm.row_mask[e][w];
                    while (m && j < maxm) {
                        const int r = (w << 5) + (__ffs(m) - 1);
                        m &= m - 1u;
                        const uint64_t pk = *reinterpret_cast<const uint64_t*>(&sm.row_pick[r][0]);
                        int k_found = 0;
#pragma unroll
                        for (int k = 0; k < 8; ++k) {
                            if (static_cast<uint8_t>((pk >> (k * 8)) & 0xffu) == eb && k < top_k) {
                                k_found = k;
                                break;
                            }
                        }
                        members[place * maxm + j++] = r * slots + k_found;
                    }
                }
                append_chunks(xitems, &sm.xcnt, chunk, place, j);
                if (xitems == nullptr && maxm > 16) {
                    if (j < maxm) members[place * maxm + j] = -1;
                } else {
                    for (; j < maxm; ++j) members[place * maxm + j] = -1;
                }
            } else if (maxm == 4 && NWORDS == 2 && (reinterpret_cast<uintptr_t>(members) & 15u) == 0u) {
                int out[4] = {-1, -1, -1, -1};
                int j = 0;
                uint32_t m0 = sm.mask[e][0], m1 = sm.mask[e][1];
                while (m0 && j < 4) {
                    out[j++] = __ffs(m0) - 1;
                    m0 &= m0 - 1u;
                }
                while (m1 && j < 4) {
                    out[j++] = 32 + (__ffs(m1) - 1);
                    m1 &= m1 - 1u;
                }
                *reinterpret_cast<int4*>(members + place * 4) = make_int4(out[0], out[1], out[2], out[3]);
            } else {
                const int nwords = (NWORDS == 2) ? 2 : min(NWORDS, (M * slots + 31) >> 5);
                int j = 0;
                for (int w = 0; w < nwords; ++w) {
                    uint32_t m = sm.mask[e][w];
                    while (m && j < maxm) {
                        const int b = __ffs(m) - 1;
                        members[place * maxm + j++] = (w << 5) + b;
                        m &= m - 1u;
                    }
                }
                append_chunks(xitems, &sm.xcnt, chunk, place, j);
                if (xitems == nullptr && maxm > 16) {
                    if (j < maxm) members[place * maxm + j] = -1;
                } else {
                    for (; j < maxm; ++j) members[place * maxm + j] = -1;
                }
            }
        }
    }
    if (include_shared && M > 0) {
        const int place = sm.tot_active - 1;
        if (tid == 0) {
            uids[place] = E;
            append_chunks(xitems, &sm.xcnt, chunk, place, M < maxm ? M : maxm);
        }
        const int n_sh = M < maxm ? M : maxm;
        for (int j = tid; j < n_sh; j += THREADS) members[place * maxm + j] = j * slots + top_k;
        if (xitems == nullptr && maxm > 16) {
            if (tid == 0 && n_sh < maxm) members[place * maxm + n_sh] = -1;
        } else {
            for (int j = n_sh + tid; j < maxm; j += THREADS) members[place * maxm + j] = -1;
        }
    }
    if (xitems != nullptr) {
        lds_barrier();
        if (tid == 0) xitems[0] = sm.xcnt;
    }
}

}  // namespace tf_exl3
