#pragma once

// Two-pass split-vocab exact top-k (included inside draw.hpp's anonymous namespace).

constexpr int kTopkPartThreads = 256;
constexpr int kTopkPartPer = 4096;
constexpr int kTopkPartMaxK = 64;

__device__ __forceinline__ bool topk_pair_better(uint32_t ka, int ia, uint32_t kb, int ib) {
    return ka > kb || (ka == kb && ia < ib);
}

__device__ __forceinline__ int topk_excl_scan_256(int val, int* wsum, int& total) {
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    int x = val;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const int up = __shfl_up(x, off, 32);
        if (lane >= off) x += up;
    }
    if (lane == 31) wsum[wave] = x;
    __syncthreads();
    int prefix = 0, tot = 0;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
        if (w < wave) prefix += wsum[w];
        tot += wsum[w];
    }
    total = tot;
    __syncthreads();
    return prefix + x - val;
}

template <int N>
__device__ __forceinline__ void topk_bitonic_u32(uint32_t* s) {
    const int t = threadIdx.x;
    for (int size = 2; size <= N; size <<= 1) {
        const bool desc = (t & size) == 0;
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            __syncthreads();
            const int ixj = t ^ stride;
            if (t < N && ixj > t) {
                const uint32_t a = s[t], b = s[ixj];
                if (desc ? (a < b) : (a > b)) {
                    s[t] = b;
                    s[ixj] = a;
                }
            }
        }
    }
    __syncthreads();
}

template <int N>
__device__ __forceinline__ void topk_bitonic_pairs(uint32_t* sk, int* si, uint16_t* sb) {
    const int t = threadIdx.x;
    for (int size = 2; size <= N; size <<= 1) {
        const bool desc = (t & size) == 0;
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            __syncthreads();
            const int ixj = t ^ stride;
            if (t < N && ixj > t) {
                const uint32_t ka = sk[t], kb = sk[ixj];
                const int ia = si[t], ib = si[ixj];
                if (desc ? topk_pair_better(kb, ib, ka, ia) : topk_pair_better(ka, ia, kb, ib)) {
                    sk[t] = kb;
                    sk[ixj] = ka;
                    si[t] = ib;
                    si[ixj] = ia;
                    const uint16_t ba = sb[t];
                    sb[t] = sb[ixj];
                    sb[ixj] = ba;
                }
            }
        }
    }
    __syncthreads();
}

// Exact top-k (1 <= k <= 64) over up to 4096 register-held elements (16/thread, half 0 then half 1 in ascending id
// order for equal keys). Writes k winners sorted by (value desc, id asc) into s_ci[0..k-1] and s_cb[0..k-1].
__device__ __forceinline__ void topk_select_256(const uint16_t (&r_bits)[16], const int (&r_id)[16], int k,
                                                uint32_t (&s_ck)[256], int (&s_ci)[256], uint16_t (&s_cb)[256],
                                                int (&s_w)[8], uint32_t (&s_meta)[4]) {
    const int t = threadIdx.x;
    uint32_t tmax = 0;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        if (r_id[j] >= 0) {
            const uint32_t vk = order_key(r_bits[j]) + 1u;
            if (vk > tmax) tmax = vk;
        }
    }
    s_ck[t] = tmax;
    topk_bitonic_u32<256>(s_ck);
    uint32_t tau = s_ck[k - 1];
    if (tau == 0) tau = 1u;

    int my_gt = 0, my_eq0 = 0, my_eq1 = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        if (r_id[j] >= 0) {
            const uint32_t vk = order_key(r_bits[j]) + 1u;
            my_gt += (vk > tau);
            my_eq0 += (vk == tau);
        }
    }
#pragma unroll
    for (int j = 8; j < 16; ++j) {
        if (r_id[j] >= 0) {
            const uint32_t vk = order_key(r_bits[j]) + 1u;
            my_gt += (vk > tau);
            my_eq1 += (vk == tau);
        }
    }
    int tot_gt = 0, tot_eq0 = 0, tot_eq1 = 0;
    int gt_off = topk_excl_scan_256(my_gt, s_w, tot_gt);
    int eq0_off = topk_excl_scan_256(my_eq0, s_w, tot_eq0);
    int eq1_off = topk_excl_scan_256(my_eq1, s_w, tot_eq1);

    if (tot_gt > 256) {
        // Rare adversarial fallback: 2-pass 8-bit radix over register-held elements (zero global reads).
        s_ck[t] = 0;
        __syncthreads();
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            if (r_id[j] >= 0) atomicAdd(&s_ck[order_key(r_bits[j]) >> 8], 1u);
        }
        __syncthreads();
        if (t == 0) {
            int above = 0, b = 255;
            for (; b > 0 && above + static_cast<int>(s_ck[b]) < k; --b) above += static_cast<int>(s_ck[b]);
            s_meta[0] = static_cast<uint32_t>(b);
            s_meta[2] = static_cast<uint32_t>(above);
        }
        __syncthreads();
        const uint32_t high = s_meta[0];
        s_ck[t] = 0;
        __syncthreads();
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            if (r_id[j] >= 0) {
                const uint32_t key = order_key(r_bits[j]);
                if ((key >> 8) == high) atomicAdd(&s_ck[key & 255u], 1u);
            }
        }
        __syncthreads();
        if (t == 0) {
            int above = static_cast<int>(s_meta[2]), b = 255;
            for (; b > 0 && above + static_cast<int>(s_ck[b]) < k; --b) above += static_cast<int>(s_ck[b]);
            s_meta[1] = static_cast<uint32_t>(b);
            s_meta[2] = static_cast<uint32_t>(above);
        }
        __syncthreads();
        tau = ((high << 8) | s_meta[1]) + 1u;
        my_gt = 0;
        my_eq0 = 0;
        my_eq1 = 0;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (r_id[j] >= 0) {
                const uint32_t vk = order_key(r_bits[j]) + 1u;
                my_gt += (vk > tau);
                my_eq0 += (vk == tau);
            }
        }
#pragma unroll
        for (int j = 8; j < 16; ++j) {
            if (r_id[j] >= 0) {
                const uint32_t vk = order_key(r_bits[j]) + 1u;
                my_gt += (vk > tau);
                my_eq1 += (vk == tau);
            }
        }
        gt_off = topk_excl_scan_256(my_gt, s_w, tot_gt);
        eq0_off = topk_excl_scan_256(my_eq0, s_w, tot_eq0);
        eq1_off = topk_excl_scan_256(my_eq1, s_w, tot_eq1);
    }

    s_ck[t] = 0;
    s_ci[t] = -1;
    s_cb[t] = 0;
    __syncthreads();

    if (tot_gt < k) {
        const int take = k - tot_gt;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (r_id[j] >= 0) {
                const uint32_t vk = order_key(r_bits[j]) + 1u;
                if (vk > tau) {
                    const int slot = gt_off++;
                    s_ck[slot] = vk;
                    s_ci[slot] = r_id[j];
                    s_cb[slot] = r_bits[j];
                } else if (vk == tau) {
                    const int rank = eq0_off++;
                    if (rank < take) {
                        const int slot = tot_gt + rank;
                        s_ck[slot] = vk;
                        s_ci[slot] = r_id[j];
                        s_cb[slot] = r_bits[j];
                    }
                }
            }
        }
#pragma unroll
        for (int j = 8; j < 16; ++j) {
            if (r_id[j] >= 0) {
                const uint32_t vk = order_key(r_bits[j]) + 1u;
                if (vk > tau) {
                    const int slot = gt_off++;
                    s_ck[slot] = vk;
                    s_ci[slot] = r_id[j];
                    s_cb[slot] = r_bits[j];
                } else if (vk == tau) {
                    const int rank = tot_eq0 + eq1_off++;
                    if (rank < take) {
                        const int slot = tot_gt + rank;
                        s_ck[slot] = vk;
                        s_ci[slot] = r_id[j];
                        s_cb[slot] = r_bits[j];
                    }
                }
            }
        }
        topk_bitonic_pairs<64>(s_ck, s_ci, s_cb);
    } else {
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            if (r_id[j] >= 0) {
                const uint32_t vk = order_key(r_bits[j]) + 1u;
                if (vk > tau) {
                    const int slot = gt_off++;
                    s_ck[slot] = vk;
                    s_ci[slot] = r_id[j];
                    s_cb[slot] = r_bits[j];
                }
            }
        }
        topk_bitonic_pairs<256>(s_ck, s_ci, s_cb);
    }
}

// Pass 1 of split-vocab top-k: exact top-k of slice [part * per, min(n, (part + 1) * per)), per <= 4096, k <= 64.
extern "C" __global__ void __launch_bounds__(kTopkPartThreads)
tf_topk_part(const uint16_t* logits, int n, int per, const int* ks, int stride, int* part_ids, uint16_t* part_vals) {
    const int r = blockIdx.y, p = blockIdx.x, k = ks[r];
    if (k <= 0 || k > stride || k > kTopkPartMaxK) return;
    const uint16_t* row = logits + static_cast<long long>(r) * n;
    const int from = p * per;
    const int len = from < n ? min(per, n - from) : 0;
    const int t = threadIdx.x;
    uint16_t r_bits[16];
    int r_id[16];
    if (len == kTopkPartPer && (reinterpret_cast<uintptr_t>(row + from) & 15u) == 0u) {
        const uint4 v0 = *reinterpret_cast<const uint4*>(row + from + t * 8);
        const uint4 v1 = *reinterpret_cast<const uint4*>(row + from + 2048 + t * 8);
        const uint16_t* p0 = reinterpret_cast<const uint16_t*>(&v0);
        const uint16_t* p1 = reinterpret_cast<const uint16_t*>(&v1);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            r_bits[j] = p0[j];
            r_id[j] = from + t * 8 + j;
            r_bits[8 + j] = p1[j];
            r_id[8 + j] = from + 2048 + t * 8 + j;
        }
    } else {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int i0 = t * 8 + j;
            const int i1 = 2048 + t * 8 + j;
            if (i0 < len) {
                r_bits[j] = row[from + i0];
                r_id[j] = from + i0;
            } else {
                r_bits[j] = 0;
                r_id[j] = -1;
            }
            if (i1 < len) {
                r_bits[8 + j] = row[from + i1];
                r_id[8 + j] = from + i1;
            } else {
                r_bits[8 + j] = 0;
                r_id[8 + j] = -1;
            }
        }
    }
    __shared__ uint32_t s_ck[256];
    __shared__ int s_ci[256];
    __shared__ uint16_t s_cb[256];
    __shared__ int s_w[8];
    __shared__ uint32_t s_meta[4];
    topk_select_256(r_bits, r_id, k, s_ck, s_ci, s_cb, s_w, s_meta);
    if (t < k) {
        const long long out = (static_cast<long long>(r) * gridDim.x + p) * stride + t;
        part_ids[out] = s_ci[t];
        part_vals[out] = s_cb[t];
    }
}

// Pass 2 of split-vocab top-k: exact top-k over parts * k candidates (parts * k <= 4096, k <= 64).
extern "C" __global__ void __launch_bounds__(kTopkPartThreads)
tf_topk_join(const int* part_ids, const uint16_t* part_vals, int parts, const int* ks, int stride, int* ids,
             uint16_t* values) {
    const int r = blockIdx.x, k = ks[r];
    if (k <= 0 || k > stride || k > kTopkPartMaxK) return;
    const long long base = static_cast<long long>(r) * parts * stride;
    const int total = parts * k;
    const int t = threadIdx.x;
    uint16_t r_bits[16];
    int r_id[16];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int i0 = t * 8 + j;
        const int i1 = 2048 + t * 8 + j;
        if (i0 < total) {
            const int src = (i0 / k) * stride + (i0 % k);
            r_id[j] = part_ids[base + src];
            r_bits[j] = part_vals[base + src];
        } else {
            r_id[j] = -1;
            r_bits[j] = 0;
        }
        if (i1 < total) {
            const int src = (i1 / k) * stride + (i1 % k);
            r_id[8 + j] = part_ids[base + src];
            r_bits[8 + j] = part_vals[base + src];
        } else {
            r_id[8 + j] = -1;
            r_bits[8 + j] = 0;
        }
    }
    __shared__ uint32_t s_ck[256];
    __shared__ int s_ci[256];
    __shared__ uint16_t s_cb[256];
    __shared__ int s_w[8];
    __shared__ uint32_t s_meta[4];
    topk_select_256(r_bits, r_id, k, s_ck, s_ci, s_cb, s_w, s_meta);
    if (t < k) {
        const long long out = static_cast<long long>(r) * stride + t;
        ids[out] = s_ci[t];
        values[out] = s_cb[t];
    }
}

