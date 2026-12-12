#pragma once

#include "../ops/common.hpp"

// Tiered sparse KV kernels: block-addressed K/V write, block-table resolve (NVMe miss list),
// and compact K/V gather feeding fn_sparse_attention unchanged (exact summation order).
// Block layout (8 KiB for Qwen4 bf16: ratio=4, kv_heads=2, dims=256):
//   [K: kv_heads * ratio * dims uint16][V: kv_heads * ratio * dims uint16], head-major [h][rem][d].
// Block table entry encoding:
//   entry >= 0 : device slot `entry` in `dev_kv`
//   entry <= -2: mapped host LRU slot `-(entry + 2)` in `host_kv` (zero-copy PCIe read)
//   entry == -1: cold on NVMe only (appended to device miss_list for host O_DIRECT fill)

namespace {

using KvU32x4 = uint32_t __attribute__((ext_vector_type(4), aligned(4)));

// Grid (rows, kv_heads, 1), block (256): write K (fp32 rotated) and V (act kind) into each token's device block slot.
extern "C" __global__ void __launch_bounds__(256)
tf_fn_kv_write_blk(const float* __restrict__ k_in, const void* __restrict__ v_in, void* __restrict__ dev_kv,
                   const int* __restrict__ table, const int* __restrict__ pos, int kind, int rows, int kv_heads,
                   int dims, int ratio, int max_blocks, int dev_slots) {
    const int r = blockIdx.x, h = blockIdx.y, t = threadIdx.x;
    if (r >= rows || h >= kv_heads) return;
    const int p = pos[r];
    if (p < 0) return;
    const int b = p / ratio;
    if (b < 0 || b >= max_blocks) return;
    const int rem = p - b * ratio;
    const int slot = ((const __attribute__((address_space(1))) int*)table)[b];
    if (slot < 0 || slot >= dev_slots) return;

    const long long half_elems = static_cast<long long>(kv_heads) * ratio * dims;
    const long long blk_elems = 2 * half_elems;
    const long long blk_off = static_cast<long long>(slot) * blk_elems + (static_cast<long long>(h) * ratio + rem) * dims;
    const long long in_off = (static_cast<long long>(r) * kv_heads + h) * dims;

    uint16_t* dst_k = static_cast<uint16_t*>(dev_kv) + blk_off;
    uint16_t* dst_v = dst_k + half_elems;
    const uint16_t* src_v = static_cast<const uint16_t*>(v_in) + in_off;
    const float* src_k = k_in + in_off;

    for (int d = t; d < dims; d += 256) {
        store(dst_k, kind, d, src_k[d]);
        dst_v[d] = src_v[d];
    }
}

// Grid (rows, 1, 1), block (512): check selected blocks against `table`, append NVMe-only (-1) blocks to `miss_list`.
// `miss_list` and `miss_count` reside in device VRAM (no PCIe atomics). Optionally records picked blocks for hot LRU.
extern "C" __global__ void __launch_bounds__(512)
tf_fn_kv_resolve(const int* __restrict__ ids, long long id_stride, const int* __restrict__ count,
                 const int* __restrict__ sparse, const int* __restrict__ complete, const int* __restrict__ ends,
                 const int* __restrict__ table, int* __restrict__ miss_list, int* __restrict__ miss_count,
                 int max_misses, int* __restrict__ picked, int* __restrict__ picked_cnt, int top, int ratio,
                 int max_blocks) {
    const int r = blockIdx.x, t = threadIdx.x;
    const int n = count[r];
    const bool listed = ids != nullptr && sparse != nullptr && sparse[r] != 0;
    const __attribute__((address_space(1))) int* gtbl = (const __attribute__((address_space(1))) int*)table;

    int n_blks = 0;
    int nb = 0;
    if (listed) {
        nb = complete[r];
        const int end = ends[r];
        n_blks = top + (end > nb * ratio ? 1 : 0);
    } else {
        n_blks = (n + ratio - 1) / ratio;
    }
    for (int idx = t; idx < n_blks; idx += 512) {
        int b = -1;
        if (listed) {
            if (idx < top) {
                const int tok = ids[r * id_stride + static_cast<long long>(idx) * ratio];
                b = tok >= 0 ? tok / ratio : -1;
            } else {
                b = nb;
            }
        } else {
            b = idx;
        }
        if (b < 0 || b >= max_blocks) continue;
        if (picked != nullptr && picked_cnt != nullptr) {
            const int pi = atomicAdd(picked_cnt, 1);
            if (pi < max_misses) picked[pi] = b;
        }
        if (miss_list != nullptr && miss_count != nullptr) {
            const int entry = gtbl[b];
            if (entry == -1) {
                const int out_i = atomicAdd(miss_count, 1);
                if (out_i < max_misses) miss_list[out_i] = b;
            }
        }
    }
}

// Grid (cdiv(compact_cap, 8), rows, kv_heads), block (256): gather selected K/V in exact indexer list order
// from device slots (entry >= 0) or mapped host LRU (entry <= -2) into compact buffers for fn_sparse_attention.
extern "C" __global__ void __launch_bounds__(256)
tf_fn_kv_gather(const void* __restrict__ dev_kv, const void* __restrict__ host_kv, const int* __restrict__ table,
                const int* __restrict__ ids, long long id_stride, const int* __restrict__ count,
                const int* __restrict__ sparse, void* __restrict__ compact_k, void* __restrict__ compact_v,
                int* __restrict__ compact_ids, long long compact_id_stride, int* __restrict__ compact_sparse,
                int rows, int kv_heads, int dims, int ratio, int compact_cap, int max_blocks, int dev_slots,
                int host_slots) {
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    const int j = blockIdx.x * 8 + wave;
    const int r = blockIdx.y, h = blockIdx.z;
    if (r >= rows || h >= kv_heads) return;
    const int n = count[r];
    if (rows > 1 && blockIdx.x == 0 && h == 0 && threadIdx.x == 0 && compact_sparse != nullptr) {
        compact_sparse[r] = 1;
    }
    if (j >= n || j >= compact_cap) return;
    const long long total_cap = static_cast<long long>(rows) * compact_cap;
    const long long dst_pos = rows == 1 ? static_cast<long long>(j) : static_cast<long long>(r) * compact_cap + j;
    // Always initialize compact_ids before any early exit so sparse attention can never read uninitialized garbage.
    if (rows > 1 && h == 0 && lane == 0 && compact_ids != nullptr) {
        compact_ids[r * compact_id_stride + j] = static_cast<int>(dst_pos);
    }

    const bool listed = ids != nullptr && sparse != nullptr && sparse[r] != 0;
    const int tok = listed ? ids[r * id_stride + j] : j;
    if (tok < 0) return;
    const int b = tok / ratio;
    if (b < 0 || b >= max_blocks) return;
    const int rem = tok - b * ratio;
    const int entry = ((const __attribute__((address_space(1))) int*)table)[b];
    if (entry == -1) return;

    const bool on_dev = entry >= 0;
    const int slot = on_dev ? entry : (-entry - 2);
    if (on_dev ? (slot >= dev_slots) : (slot < 0 || slot >= host_slots)) return;

    const long long half_elems = static_cast<long long>(kv_heads) * ratio * dims;
    const long long blk_elems = 2 * half_elems;
    const __attribute__((address_space(1))) uint16_t* src_pool =
        on_dev ? (const __attribute__((address_space(1))) uint16_t*)dev_kv
               : (const __attribute__((address_space(1))) uint16_t*)host_kv;
    const long long src_off = static_cast<long long>(slot) * blk_elems + (static_cast<long long>(h) * ratio + rem) * dims;
    const long long dst_off = (static_cast<long long>(h) * total_cap + dst_pos) * dims;

    __attribute__((address_space(1))) uint16_t* dk = (__attribute__((address_space(1))) uint16_t*)compact_k + dst_off;
    __attribute__((address_space(1))) uint16_t* dv = (__attribute__((address_space(1))) uint16_t*)compact_v + dst_off;
    const __attribute__((address_space(1))) uint16_t* sk = src_pool + src_off;
    const __attribute__((address_space(1))) uint16_t* sv = sk + half_elems;

    const int vecs = dims >> 3;
    for (int c = lane; c < vecs; c += 32) {
        *((__attribute__((address_space(1))) KvU32x4*)(dk + c * 8)) =
            *((const __attribute__((address_space(1))) KvU32x4*)(sk + c * 8));
        *((__attribute__((address_space(1))) KvU32x4*)(dv + c * 8)) =
            *((const __attribute__((address_space(1))) KvU32x4*)(sv + c * 8));
    }
}

// Grid (rows, 1, 1), block (512): mark blocks a prefill row reads (ratio<0: i32 compact; ratio<-64: u16 compact).
extern "C" __global__ void __launch_bounds__(512)
tf_fn_kv_mark(const int* __restrict__ ids, long long id_stride, const int* __restrict__ count,
              const int* __restrict__ sparse, unsigned char* __restrict__ mark, int ratio, int max_blocks) {
    const int r = blockIdx.x, t = threadIdx.x;
    const int n = count[r];
    if (n <= 0) return;
    const int cmp = ratio < -64 ? 2 : (ratio < 0 ? 1 : 0);
    const int r_abs = cmp == 2 ? -(ratio + 64) : (cmp == 1 ? -ratio : ratio);
    if (ids != nullptr && sparse != nullptr && sparse[r] != 0) {
        if (cmp != 0) {
            const int nb = n / r_abs;
            const int n_entries = nb + (n - nb * r_abs);
            const int* row = ids + r * id_stride;
            if (cmp == 2) {
                const uint16_t* row16 = reinterpret_cast<const uint16_t*>(row);
                const int tail_off = (nb + 1) >> 1;
                for (int j = t; j < n_entries; j += 512) {
                    const int b = j < nb ? static_cast<int>(row16[j]) : (row[tail_off + j - nb] >= 0 ? row[tail_off + j - nb] / r_abs : -1);
                    if (b >= 0 && b < max_blocks) mark[b] = 1;
                }
            } else {
                for (int j = t; j < n_entries; j += 512) {
                    const int val = row[j];
                    const int b = j < nb ? val : (val >= 0 ? val / r_abs : -1);
                    if (b >= 0 && b < max_blocks) mark[b] = 1;
                }
            }
            return;
        }
        for (int j = t; j < n; j += 512) {
            const int tok = ids[r * id_stride + j];
            const int b = tok >= 0 ? tok / r_abs : -1;
            if (b >= 0 && b < max_blocks) mark[b] = 1;
        }
        return;
    }
    const int nb = min((n + r_abs - 1) / r_abs, max_blocks);
    for (int b = t; b < nb; b += 512) mark[b] = 1;
}

// Grid (cdiv(n_blocks, 8)), block (256): a wave copies a marked block to flat [h][tok][d] K/V or lists an NVMe miss.
extern "C" __global__ void __launch_bounds__(256)
tf_fn_kv_stage(const void* __restrict__ dev_kv, const void* __restrict__ host_kv, const int* __restrict__ table,
               unsigned char* __restrict__ mark, void* __restrict__ flat_k, void* __restrict__ flat_v, int flat_cap,
               int* __restrict__ miss_list, int* __restrict__ miss_count, int max_misses, int n_blocks, int kv_heads,
               int dims, int ratio, int dev_slots, int host_slots) {
    const int lane = threadIdx.x & 31;
    const int b = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (b >= n_blocks || mark[b] == 0 || (b + 1) * ratio > flat_cap) return;
    const int entry = ((const __attribute__((address_space(1))) int*)table)[b];
    if (entry == -1) {
        if (lane == 0 && miss_list != nullptr) {
            const int at = atomicAdd(miss_count, 1);
            if (at < max_misses) miss_list[at] = b;
        }
        return;
    }
    const bool on_dev = entry >= 0;
    const int slot = on_dev ? entry : (-entry - 2);
    if (on_dev ? (slot >= dev_slots) : (slot < 0 || slot >= host_slots)) return;
    const long long half_elems = static_cast<long long>(kv_heads) * ratio * dims;
    const __attribute__((address_space(1))) uint16_t* src =
        (on_dev ? (const __attribute__((address_space(1))) uint16_t*)dev_kv
                : (const __attribute__((address_space(1))) uint16_t*)host_kv) +
        static_cast<long long>(slot) * 2 * half_elems;
    if (dims == 256 && kv_heads == 2 && ratio == 4) {
        const long long b4 = static_cast<long long>(b) * 4;
        const long long d0 = b4 * 256 + lane * 8;
        const long long d1 = (static_cast<long long>(flat_cap) + b4) * 256 + lane * 8;
        __attribute__((address_space(1))) uint16_t* fk = (__attribute__((address_space(1))) uint16_t*)flat_k;
        __attribute__((address_space(1))) uint16_t* fv = (__attribute__((address_space(1))) uint16_t*)flat_v;
        const __attribute__((address_space(1))) uint16_t* sk = src + lane * 8;
        const __attribute__((address_space(1))) uint16_t* sv = sk + half_elems;
        KvU32x4 k0 = *((const __attribute__((address_space(1))) KvU32x4*)(sk + 0 * 256));
        KvU32x4 k1 = *((const __attribute__((address_space(1))) KvU32x4*)(sk + 1 * 256));
        KvU32x4 k2 = *((const __attribute__((address_space(1))) KvU32x4*)(sk + 2 * 256));
        KvU32x4 k3 = *((const __attribute__((address_space(1))) KvU32x4*)(sk + 3 * 256));
        KvU32x4 k4 = *((const __attribute__((address_space(1))) KvU32x4*)(sk + 4 * 256));
        KvU32x4 k5 = *((const __attribute__((address_space(1))) KvU32x4*)(sk + 5 * 256));
        KvU32x4 k6 = *((const __attribute__((address_space(1))) KvU32x4*)(sk + 6 * 256));
        KvU32x4 k7 = *((const __attribute__((address_space(1))) KvU32x4*)(sk + 7 * 256));
        KvU32x4 v0 = *((const __attribute__((address_space(1))) KvU32x4*)(sv + 0 * 256));
        KvU32x4 v1 = *((const __attribute__((address_space(1))) KvU32x4*)(sv + 1 * 256));
        KvU32x4 v2 = *((const __attribute__((address_space(1))) KvU32x4*)(sv + 2 * 256));
        KvU32x4 v3 = *((const __attribute__((address_space(1))) KvU32x4*)(sv + 3 * 256));
        KvU32x4 v4 = *((const __attribute__((address_space(1))) KvU32x4*)(sv + 4 * 256));
        KvU32x4 v5 = *((const __attribute__((address_space(1))) KvU32x4*)(sv + 5 * 256));
        KvU32x4 v6 = *((const __attribute__((address_space(1))) KvU32x4*)(sv + 6 * 256));
        KvU32x4 v7 = *((const __attribute__((address_space(1))) KvU32x4*)(sv + 7 * 256));
#if defined(__HIP_DEVICE_COMPILE__)
        __builtin_amdgcn_sched_barrier(0);
#endif
        *((__attribute__((address_space(1))) KvU32x4*)(fk + d0 + 0 * 256)) = k0;
        *((__attribute__((address_space(1))) KvU32x4*)(fk + d0 + 1 * 256)) = k1;
        *((__attribute__((address_space(1))) KvU32x4*)(fk + d0 + 2 * 256)) = k2;
        *((__attribute__((address_space(1))) KvU32x4*)(fk + d0 + 3 * 256)) = k3;
        *((__attribute__((address_space(1))) KvU32x4*)(fk + d1 + 0 * 256)) = k4;
        *((__attribute__((address_space(1))) KvU32x4*)(fk + d1 + 1 * 256)) = k5;
        *((__attribute__((address_space(1))) KvU32x4*)(fk + d1 + 2 * 256)) = k6;
        *((__attribute__((address_space(1))) KvU32x4*)(fk + d1 + 3 * 256)) = k7;
        *((__attribute__((address_space(1))) KvU32x4*)(fv + d0 + 0 * 256)) = v0;
        *((__attribute__((address_space(1))) KvU32x4*)(fv + d0 + 1 * 256)) = v1;
        *((__attribute__((address_space(1))) KvU32x4*)(fv + d0 + 2 * 256)) = v2;
        *((__attribute__((address_space(1))) KvU32x4*)(fv + d0 + 3 * 256)) = v3;
        *((__attribute__((address_space(1))) KvU32x4*)(fv + d1 + 0 * 256)) = v4;
        *((__attribute__((address_space(1))) KvU32x4*)(fv + d1 + 1 * 256)) = v5;
        *((__attribute__((address_space(1))) KvU32x4*)(fv + d1 + 2 * 256)) = v6;
        *((__attribute__((address_space(1))) KvU32x4*)(fv + d1 + 3 * 256)) = v7;
    } else {
        const int n_rows = kv_heads * ratio;
        const int vecs = dims >> 3;
        for (int row = 0; row < n_rows; ++row) {
            const int h = row / ratio, rem = row - h * ratio;
            const long long so = static_cast<long long>(row) * dims;
            const long long dst = (static_cast<long long>(h) * flat_cap + static_cast<long long>(b) * ratio + rem) * dims;
            __attribute__((address_space(1))) uint16_t* dk = (__attribute__((address_space(1))) uint16_t*)flat_k + dst;
            __attribute__((address_space(1))) uint16_t* dv = (__attribute__((address_space(1))) uint16_t*)flat_v + dst;
            for (int c = lane; c < vecs; c += 32) {
                *((__attribute__((address_space(1))) KvU32x4*)(dk + c * 8)) =
                    *((const __attribute__((address_space(1))) KvU32x4*)(src + so + c * 8));
                *((__attribute__((address_space(1))) KvU32x4*)(dv + c * 8)) =
                    *((const __attribute__((address_space(1))) KvU32x4*)(src + half_elems + so + c * 8));
            }
        }
    }
    if (lane == 0) mark[b] = 0;
}

}  // namespace
