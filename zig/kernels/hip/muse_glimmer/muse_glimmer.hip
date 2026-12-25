// Muse-Glimmer text-only kernels (strict IEEE FP32 math, bf16/f32 storage, ring KV, warp-parallel Split-KV attn).
#include "../ops/common.hpp"
#include <cmath>
#include <cstdint>

namespace {

constexpr int kBlock = 256;
constexpr int kAttnWarps = 4;
constexpr int kAttnThreads = kAttnWarps * 32;

__device__ __forceinline__ float wave_reduce_sum(float v) {
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) v += __shfl_xor(v, mask, 32);
    return v;
}

__device__ __forceinline__ float block_reduce_sum(float v, float* smem) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    v = wave_reduce_sum(v);
    if (lane == 0) smem[warp] = v;
    __syncthreads();
    float out = 0.0f;
    if (warp == 0) {
        out = (lane < (blockDim.x >> 5)) ? smem[lane] : 0.0f;
        out = wave_reduce_sum(out);
        if (lane == 0) smem[0] = out;
    }
    __syncthreads();
    return smem[0];
}

__device__ __forceinline__ int ring_slot(int pos, int total_slots, int window, bool pow2, int slot_mask) {
    return (window > 0) ? (pow2 ? (pos & slot_mask) : (pos % total_slots)) : pos;
}

__device__ __forceinline__ void load_bf16x4(const uint16_t* p, float& x0, float& x1, float& x2, float& x3) {
    const ushort4 raw = *reinterpret_cast<const ushort4*>(p);
    x0 = bf16_to_float(raw.x);
    x1 = bf16_to_float(raw.y);
    x2 = bf16_to_float(raw.z);
    x3 = bf16_to_float(raw.w);
}

__device__ __forceinline__ void argmax_pick(float v, int i, bool& have, float& best_v, int& best_i) {
    if (!have || argmaxBetter(v, i, best_v, best_i)) {
        best_v = v;
        best_i = i;
        have = true;
    }
}

__device__ __forceinline__ void block_argmax_reduce(
    bool have, float best_v, int best_i, int vocab, float* sv, int* si, float& out_v, int& out_i) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        const float ov = __shfl_xor(best_v, mask, 32);
        const int oi = __shfl_xor(best_i, mask, 32);
        const int oh = __shfl_xor(static_cast<int>(have), mask, 32);
        if (oh && (!have || argmaxBetter(ov, oi, best_v, best_i))) {
            best_v = ov;
            best_i = oi;
            have = true;
        }
    }
    if (lane == 0) {
        sv[warp] = have ? best_v : -INFINITY;
        si[warp] = have ? best_i : vocab;
    }
    __syncthreads();
    if (warp == 0) {
        const int nwarps = blockDim.x >> 5;
        bool wh = (lane < nwarps) && (si[lane] < vocab);
        float wv = wh ? sv[lane] : -INFINITY;
        int wi = wh ? si[lane] : vocab;
#pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
            const float ov = __shfl_xor(wv, mask, 32);
            const int oi = __shfl_xor(wi, mask, 32);
            const int oh = __shfl_xor(static_cast<int>(wh), mask, 32);
            if (oh && (!wh || argmaxBetter(ov, oi, wv, wi))) {
                wv = ov;
                wi = oi;
                wh = true;
            }
        }
        out_v = wv;
        out_i = wi;
    } else {
        out_v = -INFINITY;
        out_i = vocab;
    }
}
template <int Mode>
__device__ __forceinline__ long long kv_row_off_d128(int kp, int total_slots, int slot_mask, int pos_base) {
    const int s = (Mode == 0) ? (kp - pos_base) : (Mode == 1 ? (kp & slot_mask) : (kp % total_slots));
    return static_cast<long long>(s) * 128;
}

template <int Mode>
__device__ __forceinline__ void attn_accum_d128(
    const uint16_t* k_base, const uint16_t* v_base, int lo, int hi,
    int total_slots, int slot_mask, int pos_base, int lane4,
    float q0, float q1, float q2, float q3,
    float& m, float& l, float& acc0, float& acc1, float& acc2, float& acc3) {
    int kp = lo;
    for (; kp + 4 <= hi; kp += 4) {
        const long long o0 = kv_row_off_d128<Mode>(kp, total_slots, slot_mask, pos_base) + lane4;
        const long long o1 = kv_row_off_d128<Mode>(kp + 1, total_slots, slot_mask, pos_base) + lane4;
        const long long o2 = kv_row_off_d128<Mode>(kp + 2, total_slots, slot_mask, pos_base) + lane4;
        const long long o3 = kv_row_off_d128<Mode>(kp + 3, total_slots, slot_mask, pos_base) + lane4;

        float k0, k1, k2, k3;
        load_bf16x4(k_base + o0, k0, k1, k2, k3);
        float s0 = fmaf(q0, k0, fmaf(q1, k1, fmaf(q2, k2, q3 * k3)));
        load_bf16x4(k_base + o1, k0, k1, k2, k3);
        float s1 = fmaf(q0, k0, fmaf(q1, k1, fmaf(q2, k2, q3 * k3)));
        load_bf16x4(k_base + o2, k0, k1, k2, k3);
        float s2 = fmaf(q0, k0, fmaf(q1, k1, fmaf(q2, k2, q3 * k3)));
        load_bf16x4(k_base + o3, k0, k1, k2, k3);
        float s3 = fmaf(q0, k0, fmaf(q1, k1, fmaf(q2, k2, q3 * k3)));

#pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
            s0 += __shfl_xor(s0, mask, 32);
            s1 += __shfl_xor(s1, mask, 32);
            s2 += __shfl_xor(s2, mask, 32);
            s3 += __shfl_xor(s3, mask, 32);
        }

        const float m_tile = fmaxf(fmaxf(s0, s1), fmaxf(s2, s3));
        const float m_new = fmaxf(m, m_tile);
        const float alpha = (m == -INFINITY) ? 0.0f : expf(m - m_new);
        const float p0 = expf(s0 - m_new);
        const float p1 = expf(s1 - m_new);
        const float p2 = expf(s2 - m_new);
        const float p3 = expf(s3 - m_new);
        l = l * alpha + ((p0 + p1) + (p2 + p3));

        float v0, v1, v2, v3;
        load_bf16x4(v_base + o0, v0, v1, v2, v3);
        float a0 = p0 * v0, a1 = p0 * v1, a2 = p0 * v2, a3 = p0 * v3;
        load_bf16x4(v_base + o1, v0, v1, v2, v3);
        a0 = fmaf(p1, v0, a0); a1 = fmaf(p1, v1, a1); a2 = fmaf(p1, v2, a2); a3 = fmaf(p1, v3, a3);
        load_bf16x4(v_base + o2, v0, v1, v2, v3);
        a0 = fmaf(p2, v0, a0); a1 = fmaf(p2, v1, a1); a2 = fmaf(p2, v2, a2); a3 = fmaf(p2, v3, a3);
        load_bf16x4(v_base + o3, v0, v1, v2, v3);
        a0 = fmaf(p3, v0, a0); a1 = fmaf(p3, v1, a1); a2 = fmaf(p3, v2, a2); a3 = fmaf(p3, v3, a3);

        acc0 = fmaf(acc0, alpha, a0);
        acc1 = fmaf(acc1, alpha, a1);
        acc2 = fmaf(acc2, alpha, a2);
        acc3 = fmaf(acc3, alpha, a3);
        m = m_new;
    }
    for (; kp < hi; ++kp) {
        const long long off = kv_row_off_d128<Mode>(kp, total_slots, slot_mask, pos_base) + lane4;
        float k0, k1, k2, k3;
        load_bf16x4(k_base + off, k0, k1, k2, k3);
        float s = fmaf(q0, k0, fmaf(q1, k1, fmaf(q2, k2, q3 * k3)));
        s = wave_reduce_sum(s);
        const float m_new = fmaxf(m, s);
        const float alpha = (m == -INFINITY) ? 0.0f : expf(m - m_new);
        const float beta = expf(s - m_new);
        l = l * alpha + beta;
        float v0, v1, v2, v3;
        load_bf16x4(v_base + off, v0, v1, v2, v3);
        acc0 = fmaf(acc0, alpha, beta * v0);
        acc1 = fmaf(acc1, alpha, beta * v1);
        acc2 = fmaf(acc2, alpha, beta * v2);
        acc3 = fmaf(acc3, alpha, beta * v3);
        m = m_new;
    }
}

__device__ __forceinline__ void attn_accum_gen(
    const uint16_t* k_base, const uint16_t* v_base, int lo, int hi,
    int d, int total_slots, int window, bool pow2, int slot_mask, int pos_base, int lane,
    const float (&qreg)[8], float& m, float& l, float (&acc)[8]) {
    for (int kp = lo; kp < hi; ++kp) {
        const int slot = (pos_base >= 0) ? (kp - pos_base) : ring_slot(kp, total_slots, window, pow2, slot_mask);
        const long long row = static_cast<long long>(slot) * d;
        float dot = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int col = lane + j * 32;
            if (col < d) dot = fmaf(qreg[j], bf16_to_float(k_base[row + col]), dot);
        }
        const float s = wave_reduce_sum(dot);
        const float m_new = fmaxf(m, s);
        const float alpha = (m == -INFINITY) ? 0.0f : expf(m - m_new);
        const float beta = expf(s - m_new);
        l = l * alpha + beta;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int col = lane + j * 32;
            if (col < d) acc[j] = fmaf(acc[j], alpha, beta * bf16_to_float(v_base[row + col]));
        }
        m = m_new;
    }
}

}  // namespace
extern "C" __global__ void __launch_bounds__(kBlock) mg_embed_norm(
    const uint16_t* table, const int32_t* ids, float* out,
    int rows, int hidden, int vocab, float eps) {
    __shared__ float smem[32];
    const int r = blockIdx.x;
    if (r >= rows) return;
    const int id = ids[r];
    if (id < 0 || id >= vocab) return;
    const uint16_t* src = table + static_cast<long long>(id) * hidden;
    float* dst = out + static_cast<long long>(r) * hidden;
    float sum = 0.0f;
    for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
        const float v = bf16_to_float(src[i]);
        sum += v * v;
    }
    const float inv = rsqrtf(block_reduce_sum(sum, smem) / static_cast<float>(hidden) + eps);
    for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
        dst[i] = bf16_to_float(src[i]) * inv;
    }
}

__device__ __forceinline__ ushort4 pack_bf16x4(float a, float b, float c, float d) {
    return make_ushort4(float_to_bf16(a), float_to_bf16(b), float_to_bf16(c), float_to_bf16(d));
}

extern "C" __global__ void __launch_bounds__(kBlock) mg_rms_bias1(
    const float* x, const float* w, uint16_t* y,
    int rows, int hidden, float eps) {
    __shared__ float smem[32];
    const int r = blockIdx.x;
    if (r >= rows) return;
    const float* src = x + static_cast<long long>(r) * hidden;
    uint16_t* dst = y + static_cast<long long>(r) * hidden;
    if ((hidden & 3) == 0 && hidden <= 8192) {
        const int n4 = hidden >> 2;
        const float4* src4 = reinterpret_cast<const float4*>(src);
        const float4* w4 = reinterpret_cast<const float4*>(w);
        ushort4* dst4 = reinterpret_cast<ushort4*>(dst);
        float4 buf[8];
        float sum = 0.0f;
        int cnt = 0;
#pragma unroll
        for (int it = 0; it < 8; ++it) {
            const int idx = it * kBlock + threadIdx.x;
            if (idx < n4) {
                const float4 v = src4[idx];
                buf[it] = v;
                sum = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, sum))));
                cnt = it + 1;
            }
        }
        const float inv = rsqrtf(block_reduce_sum(sum, smem) / static_cast<float>(hidden) + eps);
#pragma unroll
        for (int it = 0; it < 8; ++it) {
            if (it < cnt) {
                const int idx = it * kBlock + threadIdx.x;
                const float4 v = buf[it];
                const float4 ww = w4[idx];
                dst4[idx] = pack_bf16x4(
                    v.x * inv * (1.0f + ww.x),
                    v.y * inv * (1.0f + ww.y),
                    v.z * inv * (1.0f + ww.z),
                    v.w * inv * (1.0f + ww.w));
            }
        }
        return;
    }
    float sum = 0.0f;
    for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
        const float v = src[i];
        sum += v * v;
    }
    const float inv = rsqrtf(block_reduce_sum(sum, smem) / static_cast<float>(hidden) + eps);
    for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
        dst[i] = float_to_bf16(src[i] * inv * (1.0f + w[i]));
    }
}

extern "C" __global__ void __launch_bounds__(kBlock) mg_rms_plain(
    const float* x, const float* w, uint16_t* y,
    int rows, int hidden, float eps) {
    __shared__ float smem[32];
    const int r = blockIdx.x;
    if (r >= rows) return;
    const float* src = x + static_cast<long long>(r) * hidden;
    uint16_t* dst = y + static_cast<long long>(r) * hidden;
    if ((hidden & 3) == 0 && hidden <= 8192) {
        const int n4 = hidden >> 2;
        const float4* src4 = reinterpret_cast<const float4*>(src);
        const float4* w4 = reinterpret_cast<const float4*>(w);
        ushort4* dst4 = reinterpret_cast<ushort4*>(dst);
        float4 buf[8];
        float sum = 0.0f;
        int cnt = 0;
#pragma unroll
        for (int it = 0; it < 8; ++it) {
            const int idx = it * kBlock + threadIdx.x;
            if (idx < n4) {
                const float4 v = src4[idx];
                buf[it] = v;
                sum = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, sum))));
                cnt = it + 1;
            }
        }
        const float inv = rsqrtf(block_reduce_sum(sum, smem) / static_cast<float>(hidden) + eps);
#pragma unroll
        for (int it = 0; it < 8; ++it) {
            if (it < cnt) {
                const int idx = it * kBlock + threadIdx.x;
                const float4 v = buf[it];
                const float4 ww = w4[idx];
                dst4[idx] = pack_bf16x4(v.x * inv * ww.x, v.y * inv * ww.y, v.z * inv * ww.z, v.w * inv * ww.w);
            }
        }
        return;
    }
    float sum = 0.0f;
    for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
        const float v = src[i];
        sum += v * v;
    }
    const float inv = rsqrtf(block_reduce_sum(sum, smem) / static_cast<float>(hidden) + eps);
    for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
        dst[i] = float_to_bf16(src[i] * inv * w[i]);
    }
}

extern "C" __global__ void __launch_bounds__(kBlock) mg_post_norm_add(
    float* res, const void* sub, const float* w,
    int rows, int hidden, float eps, int sub_kind) {
    __shared__ float smem[32];
    const int r = blockIdx.x;
    if (r >= rows) return;
    float* dst = res + static_cast<long long>(r) * hidden;
    const long long base = static_cast<long long>(r) * hidden;
    if ((hidden & 3) == 0 && hidden <= 8192 && sub_kind == 2) {
        const int n4 = hidden >> 2;
        float4* dst4 = reinterpret_cast<float4*>(dst);
        const ushort4* sub4 = reinterpret_cast<const ushort4*>(static_cast<const uint16_t*>(sub) + base);
        const float4* w4 = reinterpret_cast<const float4*>(w);
        float4 buf[8];
        float sum = 0.0f;
        int cnt = 0;
#pragma unroll
        for (int it = 0; it < 8; ++it) {
            const int idx = it * kBlock + threadIdx.x;
            if (idx < n4) {
                const ushort4 raw = sub4[idx];
                const float4 v = make_float4(bf16_to_float(raw.x), bf16_to_float(raw.y), bf16_to_float(raw.z), bf16_to_float(raw.w));
                buf[it] = v;
                sum = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, sum))));
                cnt = it + 1;
            }
        }
        const float inv = rsqrtf(block_reduce_sum(sum, smem) / static_cast<float>(hidden) + eps);
#pragma unroll
        for (int it = 0; it < 8; ++it) {
            if (it < cnt) {
                const int idx = it * kBlock + threadIdx.x;
                const float4 v = buf[it];
                const float4 ww = w4[idx];
                float4 rv = dst4[idx];
                rv.x += v.x * inv * (1.0f + ww.x);
                rv.y += v.y * inv * (1.0f + ww.y);
                rv.z += v.z * inv * (1.0f + ww.z);
                rv.w += v.w * inv * (1.0f + ww.w);
                dst4[idx] = rv;
            }
        }
        return;
    }
    float sum = 0.0f;
    for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
        const float v = load(sub, sub_kind, base + i);
        sum += v * v;
    }
    const float inv = rsqrtf(block_reduce_sum(sum, smem) / static_cast<float>(hidden) + eps);
    for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
        dst[i] += load(sub, sub_kind, base + i) * inv * (1.0f + w[i]);
    }
}

// Fused post_norm_add(res, sub, w_post, post_eps) + rms_bias1(res, w_next, y_next, next_eps) in one single-pass kernel.
extern "C" __global__ void __launch_bounds__(kBlock) mg_post_norm_add_rms(
    float* res, const void* sub, const float* w_post, const float* w_next, uint16_t* y_next,
    int rows, int hidden, float post_eps, float next_eps, int sub_kind) {
    __shared__ float smem[32];
    const int r = blockIdx.x;
    if (r >= rows) return;
    float* dst = res + static_cast<long long>(r) * hidden;
    uint16_t* ydst = y_next + static_cast<long long>(r) * hidden;
    const long long base = static_cast<long long>(r) * hidden;
    if ((hidden & 3) == 0 && hidden <= 8192 && sub_kind == 2) {
        const int n4 = hidden >> 2;
        float4* dst4 = reinterpret_cast<float4*>(dst);
        ushort4* ydst4 = reinterpret_cast<ushort4*>(ydst);
        const ushort4* sub4 = reinterpret_cast<const ushort4*>(static_cast<const uint16_t*>(sub) + base);
        const float4* wp4 = reinterpret_cast<const float4*>(w_post);
        const float4* wn4 = reinterpret_cast<const float4*>(w_next);
        float4 buf[8];
        float sum_sub = 0.0f;
        int cnt = 0;
#pragma unroll
        for (int it = 0; it < 8; ++it) {
            const int idx = it * kBlock + threadIdx.x;
            if (idx < n4) {
                const ushort4 raw = sub4[idx];
                const float4 v = make_float4(bf16_to_float(raw.x), bf16_to_float(raw.y), bf16_to_float(raw.z), bf16_to_float(raw.w));
                buf[it] = v;
                sum_sub = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, sum_sub))));
                cnt = it + 1;
            }
        }
        const float inv_sub = rsqrtf(block_reduce_sum(sum_sub, smem) / static_cast<float>(hidden) + post_eps);
        float sum_res = 0.0f;
#pragma unroll
        for (int it = 0; it < 8; ++it) {
            if (it < cnt) {
                const int idx = it * kBlock + threadIdx.x;
                const float4 v = buf[it];
                const float4 wp = wp4[idx];
                float4 rv = dst4[idx];
                rv.x += v.x * inv_sub * (1.0f + wp.x);
                rv.y += v.y * inv_sub * (1.0f + wp.y);
                rv.z += v.z * inv_sub * (1.0f + wp.z);
                rv.w += v.w * inv_sub * (1.0f + wp.w);
                dst4[idx] = rv;
                buf[it] = rv;
                sum_res = fmaf(rv.x, rv.x, fmaf(rv.y, rv.y, fmaf(rv.z, rv.z, fmaf(rv.w, rv.w, sum_res))));
            }
        }
        const float inv_res = rsqrtf(block_reduce_sum(sum_res, smem) / static_cast<float>(hidden) + next_eps);
#pragma unroll
        for (int it = 0; it < 8; ++it) {
            if (it < cnt) {
                const int idx = it * kBlock + threadIdx.x;
                const float4 rv = buf[it];
                const float4 wn = wn4[idx];
                ydst4[idx] = pack_bf16x4(
                    rv.x * inv_res * (1.0f + wn.x),
                    rv.y * inv_res * (1.0f + wn.y),
                    rv.z * inv_res * (1.0f + wn.z),
                    rv.w * inv_res * (1.0f + wn.w));
            }
        }
        return;
    }
    float sum_sub = 0.0f;
    for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
        const float v = load(sub, sub_kind, base + i);
        sum_sub += v * v;
    }
    const float inv_sub = rsqrtf(block_reduce_sum(sum_sub, smem) / static_cast<float>(hidden) + post_eps);
    float sum_res = 0.0f;
    for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
        const float nv = dst[i] + load(sub, sub_kind, base + i) * inv_sub * (1.0f + w_post[i]);
        dst[i] = nv;
        sum_res += nv * nv;
    }
    const float inv_res = rsqrtf(block_reduce_sum(sum_res, smem) / static_cast<float>(hidden) + next_eps);
    for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
        ydst[i] = float_to_bf16(dst[i] * inv_res * (1.0f + w_next[i]));
    }
}

extern "C" __global__ void __launch_bounds__(256) mg_qk_norm_rope(
    const void* q_in, const void* k_in, const void* v_in,
    float* q_out, uint16_t* k_cache, uint16_t* v_cache,
    uint16_t* k_stage, uint16_t* v_stage,
    int rows, int n_q, int n_kv, int d, int pos0_arg, int total_slots,
    float eps, float theta, int window, int q_kind, int k_kind, int v_kind,
    const int32_t* pos0_ptr, const int32_t* tree) {
    const int pos0 = pos0_ptr ? *pos0_ptr : pos0_arg;
    const int r = blockIdx.y;
    const int h = blockIdx.x;
    if (r >= rows) return;
    const int half = d >> 1;
    const int tid = threadIdx.x;
    if (tid >= d) return;
    const bool is_q = (h < n_q);
    const int kh = h - n_q;
    if (!is_q && kh >= n_kv) return;
    const void* src = is_q ? q_in : k_in;
    const int src_kind = is_q ? q_kind : k_kind;
    const long long src_off = is_q
        ? (static_cast<long long>(r) * n_q + h) * d
        : (static_cast<long long>(r) * n_kv + kh) * d;
    __shared__ float smem[256];
    __shared__ float rsum[8];
    const float v = load(src, src_kind, src_off + tid);
    const float sq = wave_reduce_sum(v * v);
    if ((tid & 31) == 0) rsum[tid >> 5] = sq;
    __syncthreads();
    const int nwarps = (d + 31) >> 5;
    float tot = 0.0f;
    for (int w = 0; w < nwarps; ++w) tot += rsum[w];
    const float inv = rsqrtf(tot / static_cast<float>(d) + eps);
    smem[tid] = v * inv;
    __syncthreads();

    const bool use_stage = (!is_q && k_stage != nullptr);
    const bool pow2 = (total_slots & (total_slots - 1)) == 0;
    const long long k_row_off = use_stage
        ? (static_cast<long long>(kh) * rows + r) * d
        : (static_cast<long long>(kh) * total_slots + ring_slot(pos0 + r, total_slots, window, pow2, total_slots - 1)) * d;
    const long long q_row_off = (static_cast<long long>(r) * n_q + h) * d;

    if (tid < half) {
        float o0 = smem[tid];
        float o1 = smem[tid + half];
        if (theta > 0.0f) {
            const float inv_freq = exp2f(static_cast<float>(-2 * tid) / static_cast<float>(d) * log2f(theta));
            const int depth = tree ? tree[r * 19 + 1] : r;
            const float angle = static_cast<float>(pos0 + depth) * inv_freq;
            float s, c;
            sincosf(angle, &s, &c);
            const float x0 = o0;
            const float x1 = o1;
            o0 = fmaf(x0, c, -x1 * s);
            o1 = fmaf(x1, c, x0 * s);
        }
        if (is_q) {
            q_out[q_row_off + tid] = o0;
            q_out[q_row_off + tid + half] = o1;
        } else {
            uint16_t* kdst = use_stage ? k_stage : k_cache;
            kdst[k_row_off + tid] = float_to_bf16(o0);
            kdst[k_row_off + tid + half] = float_to_bf16(o1);
        }
    }
    if (!is_q) {
        uint16_t* vdst = use_stage ? v_stage : v_cache;
        vdst[k_row_off + tid] = float_to_bf16(load(v_in, v_kind, (static_cast<long long>(r) * n_kv + kh) * d + tid));
    }
}

extern "C" __global__ void __launch_bounds__(256) mg_kv_commit(
    const uint16_t* k_stage, const uint16_t* v_stage,
    uint16_t* k_cache, uint16_t* v_cache,
    int rows, int n_kv, int d, int pos0_arg, int total_slots, int window,
    const int32_t* pos0_ptr) {
    const int pos0 = pos0_ptr ? *pos0_ptr : pos0_arg;
    const int kh = blockIdx.x;
    const int r = blockIdx.y;
    const int tid = threadIdx.x;
    if (kh >= n_kv || r >= rows || tid >= d) return;
    const bool pow2 = (total_slots & (total_slots - 1)) == 0;
    const int slot = ring_slot(pos0 + r, total_slots, window, pow2, total_slots - 1);
    const long long s_off = (static_cast<long long>(kh) * rows + r) * d + tid;
    const long long c_off = (static_cast<long long>(kh) * total_slots + slot) * d + tid;
    k_cache[c_off] = k_stage[s_off];
    v_cache[c_off] = v_stage[s_off];
}
extern "C" __global__ void __launch_bounds__(kAttnThreads) mg_causal_attn(
    const float* q_in, const uint16_t* k_cache, const uint16_t* v_cache,
    const uint16_t* k_stage, const uint16_t* v_stage,
    float* out, float* part_ml, float* part_acc,
    int rows, int n_q, int n_kv, int d, int pos0_arg, int total_slots,
    float sm_scale, int window, int num_splits, const int32_t* pos0_ptr) {
    const int pos0 = pos0_ptr ? *pos0_ptr : pos0_arg;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int h = static_cast<int>(blockIdx.x) * kAttnWarps + warp;
    const int r = static_cast<int>(blockIdx.y);
    const int sp = static_cast<int>(blockIdx.z);
    if (h >= n_q || r >= rows || sp >= num_splits) return;

    const int gqa = n_q / n_kv;
    const int kh = h / gqa;
    const int q_pos = pos0 + r;
    const int k_start = (window > 0 && q_pos > window) ? (q_pos - window) : 0;
    const int k_end = q_pos + 1;
    const int total_k = k_end - k_start;
    const int chunk = (total_k + num_splits - 1) / num_splits;
    const int k_lo = k_start + sp * chunk;
    const int k_hi = (k_lo + chunk < k_end) ? (k_lo + chunk) : k_end;

    const float* q_row = q_in + (static_cast<long long>(r) * n_q + h) * d;
    float* o_row = out + (static_cast<long long>(r) * n_q + h) * d;
    const long long part_idx = (static_cast<long long>(sp) * rows + r) * n_q + h;

    if (k_lo >= k_hi) {
        if (num_splits > 1) {
            if (lane == 0) {
                part_ml[part_idx * 2] = -INFINITY;
                part_ml[part_idx * 2 + 1] = 0.0f;
            }
            float* a_row = part_acc + part_idx * d;
            for (int col = lane; col < d; col += 32) a_row[col] = 0.0f;
        } else {
            for (int col = lane; col < d; col += 32) o_row[col] = 0.0f;
        }
        return;
    }

    const uint16_t* k_base = k_cache + static_cast<long long>(kh) * total_slots * d;
    const uint16_t* v_base = v_cache + static_cast<long long>(kh) * total_slots * d;
    const uint16_t* ks_base = k_stage ? (k_stage + static_cast<long long>(kh) * rows * d) : nullptr;
    const uint16_t* vs_base = v_stage ? (v_stage + static_cast<long long>(kh) * rows * d) : nullptr;
    const bool pow2 = (total_slots & (total_slots - 1)) == 0;
    const int slot_mask = total_slots - 1;
    const int cache_hi = (ks_base != nullptr && pos0 < k_hi) ? pos0 : k_hi;
    const int stage_lo = (ks_base != nullptr && pos0 > k_lo) ? pos0 : k_lo;

    if (d == 128) {
        const int lane4 = lane << 2;
        const float4 qv = *reinterpret_cast<const float4*>(q_row + lane4);
        const float q0 = qv.x * sm_scale;
        const float q1 = qv.y * sm_scale;
        const float q2 = qv.z * sm_scale;
        const float q3 = qv.w * sm_scale;
        float m = -INFINITY, l = 0.0f;
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        if (k_lo < cache_hi) {
            if (window == 0) {
                attn_accum_d128<0>(k_base, v_base, k_lo, cache_hi, total_slots, slot_mask, 0, lane4,
                                   q0, q1, q2, q3, m, l, acc0, acc1, acc2, acc3);
            } else if (pow2) {
                attn_accum_d128<1>(k_base, v_base, k_lo, cache_hi, total_slots, slot_mask, 0, lane4,
                                   q0, q1, q2, q3, m, l, acc0, acc1, acc2, acc3);
            } else {
                attn_accum_d128<2>(k_base, v_base, k_lo, cache_hi, total_slots,
                                   slot_mask, 0, lane4, q0, q1, q2, q3, m, l, acc0, acc1, acc2, acc3);
            }
        }
        if (ks_base != nullptr && stage_lo < k_hi) {
            attn_accum_d128<0>(ks_base, vs_base, stage_lo, k_hi, total_slots, slot_mask, pos0, lane4,
                               q0, q1, q2, q3, m, l, acc0, acc1, acc2, acc3);
        }
        if (num_splits > 1) {
            if (lane == 0) {
                part_ml[part_idx * 2] = m;
                part_ml[part_idx * 2 + 1] = l;
            }
            *reinterpret_cast<float4*>(part_acc + part_idx * 128 + lane4) = make_float4(acc0, acc1, acc2, acc3);
        } else {
            const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
            *reinterpret_cast<float4*>(o_row + lane4) = make_float4(acc0 * inv_l, acc1 * inv_l, acc2 * inv_l, acc3 * inv_l);
        }
        return;
    }

    float qreg[8] = {};
    float acc[8] = {};
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int col = lane + j * 32;
        if (col < d) qreg[j] = q_row[col] * sm_scale;
    }
    float m = -INFINITY, l = 0.0f;
    if (k_lo < cache_hi) {
        attn_accum_gen(k_base, v_base, k_lo, cache_hi, d, total_slots, window, pow2, slot_mask, -1, lane,
                       qreg, m, l, acc);
    }
    if (ks_base != nullptr && stage_lo < k_hi) {
        attn_accum_gen(ks_base, vs_base, stage_lo, k_hi, d, total_slots, 0, false, 0, pos0, lane,
                       qreg, m, l, acc);
    }
    if (num_splits > 1) {
        if (lane == 0) {
            part_ml[part_idx * 2] = m;
            part_ml[part_idx * 2 + 1] = l;
        }
        float* a_row = part_acc + part_idx * d;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int col = lane + j * 32;
            if (col < d) a_row[col] = acc[j];
        }
    } else {
        const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int col = lane + j * 32;
            if (col < d) o_row[col] = acc[j] * inv_l;
        }
    }
}
extern "C" __global__ void __launch_bounds__(kAttnThreads) mg_causal_attn_reduce(
    const float* part_ml, const float* part_acc, float* out,
    int rows, int n_q, int d, int num_splits) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int h = static_cast<int>(blockIdx.x) * kAttnWarps + warp;
    const int r = static_cast<int>(blockIdx.y);
    if (h >= n_q || r >= rows) return;

    const long long hr_stride = static_cast<long long>(rows) * n_q;
    const long long base_hr = static_cast<long long>(r) * n_q + h;
    float* o_row = out + base_hr * d;

    if (d == 128) {
        const int lane4 = lane << 2;
        float m = -INFINITY, l = 0.0f;
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        for (int sp = 0; sp < num_splits; ++sp) {
            const long long p_idx = static_cast<long long>(sp) * hr_stride + base_hr;
            const float ms = part_ml[p_idx * 2];
            const float ls = part_ml[p_idx * 2 + 1];
            if (ls <= 0.0f) continue;
            const float m_new = fmaxf(m, ms);
            const float alpha = (m == -INFINITY) ? 0.0f : expf(m - m_new);
            const float beta = expf(ms - m_new);
            l = l * alpha + ls * beta;
            const float4 pv = *reinterpret_cast<const float4*>(part_acc + p_idx * 128 + lane4);
            acc0 = fmaf(acc0, alpha, beta * pv.x);
            acc1 = fmaf(acc1, alpha, beta * pv.y);
            acc2 = fmaf(acc2, alpha, beta * pv.z);
            acc3 = fmaf(acc3, alpha, beta * pv.w);
            m = m_new;
        }
        const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
        *reinterpret_cast<float4*>(o_row + lane4) = make_float4(acc0 * inv_l, acc1 * inv_l, acc2 * inv_l, acc3 * inv_l);
        return;
    }

    float acc[8] = {};
    float m = -INFINITY, l = 0.0f;
    for (int sp = 0; sp < num_splits; ++sp) {
        const long long p_idx = static_cast<long long>(sp) * hr_stride + base_hr;
        const float ms = part_ml[p_idx * 2];
        const float ls = part_ml[p_idx * 2 + 1];
        if (ls <= 0.0f) continue;
        const float m_new = fmaxf(m, ms);
        const float alpha = (m == -INFINITY) ? 0.0f : expf(m - m_new);
        const float beta = expf(ms - m_new);
        l = l * alpha + ls * beta;
        const float* a_row = part_acc + p_idx * d;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int col = lane + j * 32;
            if (col < d) acc[j] = fmaf(acc[j], alpha, beta * a_row[col]);
        }
        m = m_new;
    }
    const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int col = lane + j * 32;
        if (col < d) o_row[col] = acc[j] * inv_l;
    }
}

extern "C" __global__ void __launch_bounds__(kBlock) mg_mul_sigmoid(
    const float* att, const void* gate, uint16_t* out, long long count, int gate_kind) {
    const long long i = gid();
    if (gate_kind == 2 && (count & 3) == 0) {
        if (i < (count >> 2)) {
            const float4 a = reinterpret_cast<const float4*>(att)[i];
            const ushort4 g = reinterpret_cast<const ushort4*>(gate)[i];
            reinterpret_cast<ushort4*>(out)[i] = pack_bf16x4(
                a.x * sigmoid(bf16_to_float(g.x)),
                a.y * sigmoid(bf16_to_float(g.y)),
                a.z * sigmoid(bf16_to_float(g.z)),
                a.w * sigmoid(bf16_to_float(g.w)));
        }
        return;
    }
    if (i < count) out[i] = float_to_bf16(att[i] * sigmoid(load(gate, gate_kind, i)));
}

extern "C" __global__ void __launch_bounds__(kBlock) mg_swiglu(
    const void* gate, const void* up, uint16_t* out, long long count, int gate_kind, int up_kind) {
    const long long i = gid();
    if (gate_kind == 2 && up_kind == 2 && (count & 3) == 0) {
        if (i < (count >> 2)) {
            const ushort4 g = reinterpret_cast<const ushort4*>(gate)[i];
            const ushort4 u = reinterpret_cast<const ushort4*>(up)[i];
            reinterpret_cast<ushort4*>(out)[i] = pack_bf16x4(
                silu(bf16_to_float(g.x)) * bf16_to_float(u.x),
                silu(bf16_to_float(g.y)) * bf16_to_float(u.y),
                silu(bf16_to_float(g.z)) * bf16_to_float(u.z),
                silu(bf16_to_float(g.w)) * bf16_to_float(u.w));
        }
        return;
    }
    if (i < count) out[i] = float_to_bf16(silu(load(gate, gate_kind, i)) * load(up, up_kind, i));
}

extern "C" __global__ void __launch_bounds__(kBlock) mg_softcap_slice(
    const void* in, float* out, int rows, int in_stride, int vocab,
    float out_mult, float softcap, int in_kind) {
    const long long idx = gid();
    const long long total = static_cast<long long>(rows) * vocab;

    if (idx >= total) return;
    const int r = static_cast<int>(idx / vocab);
    const int c = static_cast<int>(idx - static_cast<long long>(r) * vocab);
    float v = load(in, in_kind, static_cast<long long>(r) * in_stride + c) * out_mult;
    if (softcap > 0.0f) v = softcap * tanhf(v / softcap);
    out[idx] = v;
}

extern "C" __global__ void __launch_bounds__(kBlock) mg_argmax(
    const float* logits, int32_t* out, int rows, int vocab) {
    const int r = blockIdx.x;
    if (r >= rows) return;
    const float* row = logits + static_cast<long long>(r) * vocab;
    float best_v = -INFINITY;
    int best_i = 0;
    bool have = false;
    for (int i = threadIdx.x; i < vocab; i += blockDim.x) {
        argmax_pick(row[i], i, have, best_v, best_i);
    }
    __shared__ float sv[32];
    __shared__ int si[32];
    float out_v;
    int out_i;
    block_argmax_reduce(have, best_v, best_i, vocab, sv, si, out_v, out_i);
    if (threadIdx.x == 0) out[r] = out_i;
}

extern "C" __global__ void __launch_bounds__(kBlock) mg_argmax_part(
    const float* logits, float* part_v, int32_t* part_i, int rows, int vocab, int per) {
    const int r = blockIdx.y;
    const int p = blockIdx.x;
    if (r >= rows) return;
    const float* row = logits + static_cast<long long>(r) * vocab;
    const int from = p * per;
    const int to = (from + per < vocab) ? (from + per) : vocab;
    float best_v = -INFINITY;
    int best_i = 0;
    bool have = false;
    if ((vocab & 3) == 0 && (from & 3) == 0 && (to & 3) == 0 && (reinterpret_cast<uintptr_t>(logits) & 15u) == 0) {
        const float4* row4 = reinterpret_cast<const float4*>(row);
        const int from4 = from >> 2;
        const int to4 = to >> 2;
        for (int i4 = from4 + threadIdx.x; i4 < to4; i4 += blockDim.x) {
            const float4 v4 = row4[i4];
            const int base = i4 << 2;
            argmax_pick(v4.x, base, have, best_v, best_i);
            argmax_pick(v4.y, base + 1, have, best_v, best_i);
            argmax_pick(v4.z, base + 2, have, best_v, best_i);
            argmax_pick(v4.w, base + 3, have, best_v, best_i);
        }
    } else {
        for (int i = from + threadIdx.x; i < to; i += blockDim.x) {
            argmax_pick(row[i], i, have, best_v, best_i);
        }
    }
    __shared__ float sv[32];
    __shared__ int si[32];
    float out_v;
    int out_i;
    block_argmax_reduce(have, best_v, best_i, vocab, sv, si, out_v, out_i);
    if (threadIdx.x == 0) {
        const long long o = static_cast<long long>(r) * gridDim.x + p;
        part_v[o] = out_v;
        part_i[o] = out_i;
    }
}

extern "C" __global__ void __launch_bounds__(kBlock) mg_argmax_join(
    const float* part_v, const int32_t* part_i, int32_t* out, int rows, int parts, int vocab) {
    const int r = blockIdx.x;
    if (r >= rows) return;
    const long long base = static_cast<long long>(r) * parts;
    float best_v = -INFINITY;
    int best_i = 0;
    bool have = false;
    for (int p = threadIdx.x; p < parts; p += blockDim.x) {
        const int idx = part_i[base + p];
        if (idx < vocab) {
            argmax_pick(part_v[base + p], idx, have, best_v, best_i);
        }
    }
    __shared__ float sv[32];
    __shared__ int si[32];
    float out_v;
    int out_i;
    block_argmax_reduce(have, best_v, best_i, vocab, sv, si, out_v, out_i);
    if (threadIdx.x == 0) out[r] = out_i;
}

#if defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx12_generic__)
namespace {
typedef short mg_bf16x8 __attribute__((ext_vector_type(8)));
typedef float mg_f32x8 __attribute__((ext_vector_type(8)));

__device__ __forceinline__ uint32_t mg_pk_bf16(float x, float y) {
    return static_cast<uint32_t>(float_to_bf16(x)) | (static_cast<uint32_t>(float_to_bf16(y)) << 16);
}

__device__ __forceinline__ float mg_swap16(float x) {
    return __uint_as_float(static_cast<uint32_t>(__builtin_amdgcn_permlanex16(
        static_cast<int>(__float_as_uint(x)), static_cast<int>(__float_as_uint(x)),
        0x76543210u, 0xFEDCBA98u, false, false)));
}
}  // namespace
#endif

// gfx12 BF16 WMMA FlashAttention prefill for Muse-Glimmer (d=128, gqa=16, 8 rows/block = 1 row x 16 heads/wave).
// Grid: (n_kv, cdiv(rows, 8), 1), Block: (256, 1, 1). Supports full + sliding ring KV + staging buffer.
extern "C" __global__ void __launch_bounds__(256) mg_causal_attn_wmma12(
    const float* __restrict__ q_in,
    const uint16_t* __restrict__ k_cache, const uint16_t* __restrict__ v_cache,
    const uint16_t* __restrict__ k_stage, const uint16_t* __restrict__ v_stage,
    float* __restrict__ out,
    int rows, int n_q, int n_kv, int d, int pos0, int total_slots,
    float sm_scale, int window) {
#if defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx12_generic__)
    (void)d;
    constexpr int kDim = 128, kGqa = 16, kNks = 8, kBR = 8, kBK = 16;
    constexpr float kGrow = 14.0f;
    constexpr float kLog2e = 1.44269504089f;

    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int c = lane & 15;
    const int h = lane >> 4;
    const int kh = static_cast<int>(blockIdx.x);
    // Launch longest causal query blocks first to minimize wave tail imbalance.
    const int q_blk = static_cast<int>(gridDim.y - 1 - blockIdx.y);
    const int r_base = q_blk * kBR;
    const int r = r_base + wave;
    const bool live = (r < rows);
    const int q_pos = pos0 + r;
    const int q_k_start = (window > 0 && q_pos > window) ? (q_pos - window) : 0;
    const int q_k_end = q_pos + 1;

    const int r_last = (r_base + kBR - 1 < rows) ? (r_base + kBR - 1) : (rows - 1);
    const int blk_k_start = (window > 0 && (pos0 + r_base) > window) ? (pos0 + r_base - window) : 0;
    const int blk_k_end = pos0 + r_last + 1;

    const uint16_t* k_base = k_cache + static_cast<long long>(kh) * total_slots * kDim;
    const uint16_t* v_base = v_cache + static_cast<long long>(kh) * total_slots * kDim;
    const uint16_t* ks_base = k_stage ? (k_stage + static_cast<long long>(kh) * rows * kDim) : nullptr;
    const uint16_t* vs_base = v_stage ? (v_stage + static_cast<long long>(kh) * rows * kDim) : nullptr;
    const bool pow2 = (total_slots & (total_slots - 1)) == 0;
    const int slot_mask = total_slots - 1;

    // 4 KiB K + 6 KiB transposed V (stride 24 keeps 16B alignment for ds_load_b128).
    __shared__ uint16_t k_smem[kBK][kDim];
    __shared__ uint16_t vt_smem[kDim][24];

    mg_bf16x8 qv[kNks];
    if (live) {
        const float mul = sm_scale * kLog2e;
        const float* q_row = q_in + (static_cast<long long>(r) * n_q + kh * kGqa + c) * kDim;
#pragma unroll
        for (int kt = 0; kt < kNks; ++kt) {
            const float4 a4 = *reinterpret_cast<const float4*>(q_row + 16 * kt + 8 * h);
            const float4 b4 = *reinterpret_cast<const float4*>(q_row + 16 * kt + 8 * h + 4);
            const uint4 qw = make_uint4(
                mg_pk_bf16(a4.x * mul, a4.y * mul),
                mg_pk_bf16(a4.z * mul, a4.w * mul),
                mg_pk_bf16(b4.x * mul, b4.y * mul),
                mg_pk_bf16(b4.z * mul, b4.w * mul));
            qv[kt] = __builtin_bit_cast(mg_bf16x8, qw);
        }
    }

    mg_f32x8 acc[kNks];
#pragma unroll
    for (int t = 0; t < kNks; ++t) acc[t] = mg_f32x8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float m_ref = -3.0e38f;
    float off = 3.0e38f;
    float l_i = 0.f;

    const int row_t = tid >> 4;
    const int col_t = (tid & 15) * 8;

    for (int t0 = blk_k_start; t0 < blk_k_end; t0 += kBK) {
        const int kp = t0 + row_t;
        if (kp < blk_k_end) {
            const bool in_stage = (ks_base != nullptr && kp >= pos0);
            const long long off_kv = in_stage
                ? (static_cast<long long>(kp - pos0) * kDim + col_t)
                : (static_cast<long long>(ring_slot(kp, total_slots, window, pow2, slot_mask)) * kDim + col_t);
            const uint4 kv = *reinterpret_cast<const uint4*>((in_stage ? ks_base : k_base) + off_kv);
            *reinterpret_cast<uint4*>(&k_smem[row_t][col_t]) = kv;
            const uint4 vv = *reinterpret_cast<const uint4*>((in_stage ? vs_base : v_base) + off_kv);
            vt_smem[col_t + 0][row_t] = static_cast<uint16_t>(vv.x & 0xffffu);
            vt_smem[col_t + 1][row_t] = static_cast<uint16_t>(vv.x >> 16);
            vt_smem[col_t + 2][row_t] = static_cast<uint16_t>(vv.y & 0xffffu);
            vt_smem[col_t + 3][row_t] = static_cast<uint16_t>(vv.y >> 16);
            vt_smem[col_t + 4][row_t] = static_cast<uint16_t>(vv.z & 0xffffu);
            vt_smem[col_t + 5][row_t] = static_cast<uint16_t>(vv.z >> 16);
            vt_smem[col_t + 6][row_t] = static_cast<uint16_t>(vv.w & 0xffffu);
            vt_smem[col_t + 7][row_t] = static_cast<uint16_t>(vv.w >> 16);
        } else {
            *reinterpret_cast<uint4*>(&k_smem[row_t][col_t]) = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
            for (int j = 0; j < 8; ++j) vt_smem[col_t + j][row_t] = 0u;
        }
        __syncthreads();

        if (live && t0 < q_k_end && t0 + kBK > q_k_start) {
            mg_f32x8 s = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int kt = 0; kt < kNks; ++kt) {
                const mg_bf16x8 kb = *reinterpret_cast<const mg_bf16x8*>(&k_smem[c][16 * kt + 8 * h]);
                s = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(kb, qv[kt], s);
            }
            const bool full_tile = (t0 >= q_k_start && t0 + kBK <= q_k_end);
            float sc[8];
            if (full_tile) {
#pragma unroll
                for (int e = 0; e < 8; ++e) sc[e] = s[e];
            } else {
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int ke = t0 + 8 * h + e;
                    sc[e] = (ke >= q_k_start && ke < q_k_end) ? s[e] : -INFINITY;
                }
            }
            float smax = sc[0];
#pragma unroll
            for (int e = 1; e < 8; ++e) smax = fmaxf(smax, sc[e]);

            if (__builtin_amdgcn_ballot_w32(smax > m_ref + kGrow)) {
                const float rmax = fmaxf(smax, mg_swap16(smax));
                const float mnew = fmaxf(fmaxf(m_ref, rmax), -3.0e38f);
                const float alpha = exp2f(m_ref - mnew);
#pragma unroll
                for (int dt = 0; dt < kNks; ++dt)
#pragma unroll
                    for (int e = 0; e < 8; ++e) acc[dt][e] *= alpha;
                l_i *= alpha;
                m_ref = mnew;
                off = -mnew;
            }

            uint32_t pw[4];
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const float p0 = (sc[2 * e] > -3.0e38f) ? exp2f(sc[2 * e] + off) : 0.f;
                const float p1 = (sc[2 * e + 1] > -3.0e38f) ? exp2f(sc[2 * e + 1] + off) : 0.f;
                l_i += (p0 + p1);
                pw[e] = mg_pk_bf16(p0, p1);
            }
            const mg_bf16x8 p16 = __builtin_bit_cast(mg_bf16x8, make_uint4(pw[0], pw[1], pw[2], pw[3]));

#pragma unroll
            for (int dt = 0; dt < kNks; ++dt) {
                const mg_bf16x8 vb = *reinterpret_cast<const mg_bf16x8*>(&vt_smem[dt * 16 + c][8 * h]);
                acc[dt] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(vb, p16, acc[dt]);
            }
        }
        __syncthreads();
    }

    if (live) {
        const float lrow = l_i + mg_swap16(l_i);
        const float inv_l = (lrow > 0.f) ? (1.f / lrow) : 0.f;
        float* o_row = out + (static_cast<long long>(r) * n_q + kh * kGqa + c) * kDim;
#pragma unroll
        for (int dt = 0; dt < kNks; ++dt) {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                o_row[dt * 16 + 8 * h + e] = acc[dt][e] * inv_l;
            }
        }
    }
#else
    (void)q_in; (void)k_cache; (void)v_cache; (void)k_stage; (void)v_stage; (void)out;
    (void)rows; (void)n_q; (void)n_kv; (void)d; (void)pos0; (void)total_slots;
    (void)sm_scale; (void)window;
    __builtin_trap();
#endif
}

extern "C" __global__ void __launch_bounds__(256) mg_causal_attn_wmma12_split(
    const float* __restrict__ q_in,
    const uint16_t* __restrict__ k_cache, const uint16_t* __restrict__ v_cache,
    const uint16_t* __restrict__ k_stage, const uint16_t* __restrict__ v_stage,
    float* __restrict__ out, float* __restrict__ part_ml, float* __restrict__ part_acc,
    int rows, int n_q, int n_kv, int d, int pos0_arg, int total_slots,
    float sm_scale, int window, int num_splits,
    const int32_t* __restrict__ pos0_ptr, const int32_t* __restrict__ tree) {
#if defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx12_generic__)
    (void)d;
    constexpr int kDim = 128, kGqa = 16, kNks = 8, kBR = 8, kBK = 16;
    constexpr float kGrow = 14.0f;
    constexpr float kLog2e = 1.44269504089f;
    constexpr float kLn2 = 0.6931471805599453f;

    const int pos0 = pos0_ptr ? *pos0_ptr : pos0_arg;
    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int c = lane & 15;
    const int h = lane >> 4;
    const int kh = static_cast<int>(blockIdx.x);
    const int q_blk = static_cast<int>(blockIdx.y);
    const int sp = static_cast<int>(blockIdx.z);
    if (sp >= num_splits) return;

    const int r_base = q_blk * kBR;
    const int r = r_base + wave;
    const bool live = (r < rows);
    const int* rt = (tree != nullptr && live) ? (tree + r * 19) : nullptr;
    const int depth = (rt != nullptr) ? rt[1] : r;
    const int q_pos = pos0 + depth;
    const int q_k_start = (window > 0 && q_pos > window) ? (q_pos - window) : 0;
    const int q_k_end = q_pos + 1;

    const int r_last = (r_base + kBR - 1 < rows) ? (r_base + kBR - 1) : (rows - 1);
    const int blk_min_pos = (tree != nullptr) ? pos0 : (pos0 + r_base);
    const int blk_k_start = (window > 0 && blk_min_pos > window) ? (blk_min_pos - window) : 0;
    const int blk_k_end = (tree != nullptr) ? (pos0 + (rows < 16 ? rows : 16)) : (pos0 + r_last + 1);

    const int first_tile = blk_k_start >> 4;
    const int sp_rem = (sp - (first_tile % num_splits) + num_splits) % num_splits;
    const int first_sp_t0 = (first_tile + sp_rem) * kBK;

    if (first_sp_t0 >= blk_k_end) {
        if (live) {
            if (num_splits > 1) {
                const long long part_idx = (static_cast<long long>(sp) * rows + r) * n_q + kh * kGqa + c;
                if (h == 0) {
                    part_ml[part_idx * 2] = -INFINITY;
                    part_ml[part_idx * 2 + 1] = 0.0f;
                }
                float* a_row = part_acc + part_idx * kDim;
#pragma unroll
                for (int dt = 0; dt < kNks; ++dt)
#pragma unroll
                    for (int e = 0; e < 8; ++e) a_row[dt * 16 + 8 * h + e] = 0.0f;
            } else {
                float* o_row = out + (static_cast<long long>(r) * n_q + kh * kGqa + c) * kDim;
#pragma unroll
                for (int dt = 0; dt < kNks; ++dt)
#pragma unroll
                    for (int e = 0; e < 8; ++e) o_row[dt * 16 + 8 * h + e] = 0.0f;
            }
        }
        return;
    }

    const uint16_t* k_base = k_cache + static_cast<long long>(kh) * total_slots * kDim;
    const uint16_t* v_base = v_cache + static_cast<long long>(kh) * total_slots * kDim;
    const uint16_t* ks_base = k_stage ? (k_stage + static_cast<long long>(kh) * rows * kDim) : nullptr;
    const uint16_t* vs_base = v_stage ? (v_stage + static_cast<long long>(kh) * rows * kDim) : nullptr;
    const bool pow2 = (total_slots & (total_slots - 1)) == 0;
    const int slot_mask = total_slots - 1;

    __shared__ uint16_t k_smem[kBK][kDim];
    __shared__ uint16_t vt_smem[kDim][24];
    __shared__ uint16_t k_tree[32][kDim];
    __shared__ uint16_t v_tree[32][kDim];

    const int row_t = tid >> 4;
    const int col_t = (tid & 15) * 8;
    if (tree != nullptr) {
        for (int rr = row_t; rr < rows; rr += 16) {
            const bool in_stage = (ks_base != nullptr);
            const long long off_kv = in_stage
                ? (static_cast<long long>(rr) * kDim + col_t)
                : (static_cast<long long>(ring_slot(pos0 + rr, total_slots, window, pow2, slot_mask)) * kDim + col_t);
            *reinterpret_cast<uint4*>(&k_tree[rr][col_t]) = *reinterpret_cast<const uint4*>((in_stage ? ks_base : k_base) + off_kv);
            *reinterpret_cast<uint4*>(&v_tree[rr][col_t]) = *reinterpret_cast<const uint4*>((in_stage ? vs_base : v_base) + off_kv);
        }
        __syncthreads();
    }

    mg_bf16x8 qv[kNks];
    if (live) {
        const float mul = sm_scale * kLog2e;
        const float* q_row = q_in + (static_cast<long long>(r) * n_q + kh * kGqa + c) * kDim;
#pragma unroll
        for (int kt = 0; kt < kNks; ++kt) {
            const float4 a4 = *reinterpret_cast<const float4*>(q_row + 16 * kt + 8 * h);
            const float4 b4 = *reinterpret_cast<const float4*>(q_row + 16 * kt + 8 * h + 4);
            const uint4 qw = make_uint4(
                mg_pk_bf16(a4.x * mul, a4.y * mul),
                mg_pk_bf16(a4.z * mul, a4.w * mul),
                mg_pk_bf16(b4.x * mul, b4.y * mul),
                mg_pk_bf16(b4.z * mul, b4.w * mul));
            qv[kt] = __builtin_bit_cast(mg_bf16x8, qw);
        }
    }

    mg_f32x8 acc[kNks];
#pragma unroll
    for (int t = 0; t < kNks; ++t) acc[t] = mg_f32x8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float m_ref = -3.0e38f;
    float off = 3.0e38f;
    float l_i = 0.f;
    const mg_bf16x8 zero_bf = __builtin_bit_cast(mg_bf16x8, make_uint4(0u, 0u, 0u, 0u));

    for (int t0 = first_sp_t0; t0 < blk_k_end; t0 += num_splits * kBK) {
        const bool tree_tail = (tree != nullptr && t0 + kBK > pos0);
        const int kp = t0 + row_t;
        if (kp < blk_k_end && (!tree_tail || kp < pos0)) {
            const bool in_stage = (ks_base != nullptr && kp >= pos0);
            const long long off_kv = in_stage
                ? (static_cast<long long>(kp - pos0) * kDim + col_t)
                : (static_cast<long long>(ring_slot(kp, total_slots, window, pow2, slot_mask)) * kDim + col_t);
            const uint4 kv = *reinterpret_cast<const uint4*>((in_stage ? ks_base : k_base) + off_kv);
            *reinterpret_cast<uint4*>(&k_smem[row_t][col_t]) = kv;
            const uint4 vv = *reinterpret_cast<const uint4*>((in_stage ? vs_base : v_base) + off_kv);
            vt_smem[col_t + 0][row_t] = static_cast<uint16_t>(vv.x & 0xffffu);
            vt_smem[col_t + 1][row_t] = static_cast<uint16_t>(vv.x >> 16);
            vt_smem[col_t + 2][row_t] = static_cast<uint16_t>(vv.y & 0xffffu);
            vt_smem[col_t + 3][row_t] = static_cast<uint16_t>(vv.y >> 16);
            vt_smem[col_t + 4][row_t] = static_cast<uint16_t>(vv.z & 0xffffu);
            vt_smem[col_t + 5][row_t] = static_cast<uint16_t>(vv.z >> 16);
            vt_smem[col_t + 6][row_t] = static_cast<uint16_t>(vv.w & 0xffffu);
            vt_smem[col_t + 7][row_t] = static_cast<uint16_t>(vv.w >> 16);
        } else {
            *reinterpret_cast<uint4*>(&k_smem[row_t][col_t]) = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
            for (int j = 0; j < 8; ++j) vt_smem[col_t + j][row_t] = 0u;
        }
        __syncthreads();

        if (live && t0 < q_k_end && t0 + kBK > q_k_start) {
            mg_f32x8 s = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            if (!tree_tail) {
#pragma unroll
                for (int kt = 0; kt < kNks; ++kt) {
                    const mg_bf16x8 kb = *reinterpret_cast<const mg_bf16x8*>(&k_smem[c][16 * kt + 8 * h]);
                    s = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(kb, qv[kt], s);
                }
            } else {
                const int ke_c = t0 + c;
                const int phys_c = (ke_c >= pos0 && ke_c <= q_pos) ? rt[3 + (ke_c - pos0)] : -1;
#pragma unroll
                for (int kt = 0; kt < kNks; ++kt) {
                    mg_bf16x8 kb;
                    if (ke_c < pos0) {
                        kb = *reinterpret_cast<const mg_bf16x8*>(&k_smem[c][16 * kt + 8 * h]);
                    } else if (phys_c >= 0) {
                        kb = *reinterpret_cast<const mg_bf16x8*>(&k_tree[phys_c][16 * kt + 8 * h]);
                    } else {
                        kb = zero_bf;
                    }
                    s = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(kb, qv[kt], s);
                }
            }
            const bool full_tile = (t0 >= q_k_start && t0 + kBK <= q_k_end && t0 + kBK <= blk_k_end);
            float sc[8];
            if (full_tile) {
#pragma unroll
                for (int e = 0; e < 8; ++e) sc[e] = s[e];
            } else {
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int ke = t0 + 8 * h + e;
                    const bool ok = (ke >= q_k_start && ke < blk_k_end && ke < q_k_end);
                    sc[e] = ok ? s[e] : -INFINITY;
                }
            }
            float smax = sc[0];
#pragma unroll
            for (int e = 1; e < 8; ++e) smax = fmaxf(smax, sc[e]);

            if (__builtin_amdgcn_ballot_w32(smax > m_ref + kGrow)) {
                const float rmax = fmaxf(smax, mg_swap16(smax));
                const float mnew = fmaxf(fmaxf(m_ref, rmax), -3.0e38f);
                const float alpha = exp2f(m_ref - mnew);
#pragma unroll
                for (int dt = 0; dt < kNks; ++dt)
#pragma unroll
                    for (int e = 0; e < 8; ++e) acc[dt][e] *= alpha;
                l_i *= alpha;
                m_ref = mnew;
                off = -mnew;
            }

            uint32_t pw[4];
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const float p0 = (sc[2 * e] > -3.0e38f) ? exp2f(sc[2 * e] + off) : 0.f;
                const float p1 = (sc[2 * e + 1] > -3.0e38f) ? exp2f(sc[2 * e + 1] + off) : 0.f;
                l_i += (p0 + p1);
                pw[e] = mg_pk_bf16(p0, p1);
            }
            const mg_bf16x8 p16 = __builtin_bit_cast(mg_bf16x8, make_uint4(pw[0], pw[1], pw[2], pw[3]));

            if (!tree_tail) {
#pragma unroll
                for (int dt = 0; dt < kNks; ++dt) {
                    const mg_bf16x8 vb = *reinterpret_cast<const mg_bf16x8*>(&vt_smem[dt * 16 + c][8 * h]);
                    acc[dt] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(vb, p16, acc[dt]);
                }
            } else {
                int phys_e[8];
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int ke = t0 + 8 * h + e;
                    phys_e[e] = (ke >= pos0 && ke <= q_pos) ? rt[3 + (ke - pos0)] : -1;
                }
#pragma unroll
                for (int dt = 0; dt < kNks; ++dt) {
                    const int dc = dt * 16 + c;
                    uint32_t vw[4];
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        const int e0 = 2 * e, e1 = 2 * e + 1;
                        const uint16_t v0 = (t0 + 8 * h + e0 < pos0) ? vt_smem[dc][8 * h + e0] : ((phys_e[e0] >= 0) ? v_tree[phys_e[e0]][dc] : 0u);
                        const uint16_t v1 = (t0 + 8 * h + e1 < pos0) ? vt_smem[dc][8 * h + e1] : ((phys_e[e1] >= 0) ? v_tree[phys_e[e1]][dc] : 0u);
                        vw[e] = static_cast<uint32_t>(v0) | (static_cast<uint32_t>(v1) << 16);
                    }
                    const mg_bf16x8 vb = __builtin_bit_cast(mg_bf16x8, make_uint4(vw[0], vw[1], vw[2], vw[3]));
                    acc[dt] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(vb, p16, acc[dt]);
                }
            }
        }
        __syncthreads();
    }

    if (live) {
        const float lrow = l_i + mg_swap16(l_i);
        if (num_splits > 1) {
            const long long part_idx = (static_cast<long long>(sp) * rows + r) * n_q + kh * kGqa + c;
            if (h == 0) {
                part_ml[part_idx * 2] = (lrow > 0.f) ? (m_ref * kLn2) : -INFINITY;
                part_ml[part_idx * 2 + 1] = lrow;
            }
            float* a_row = part_acc + part_idx * kDim;
            const float keep = (lrow > 0.f) ? 1.f : 0.f;
#pragma unroll
            for (int dt = 0; dt < kNks; ++dt)
#pragma unroll
                for (int e = 0; e < 8; ++e) a_row[dt * 16 + 8 * h + e] = acc[dt][e] * keep;
        } else {
            const float inv_l = (lrow > 0.f) ? (1.f / lrow) : 0.f;
            float* o_row = out + (static_cast<long long>(r) * n_q + kh * kGqa + c) * kDim;
#pragma unroll
            for (int dt = 0; dt < kNks; ++dt)
#pragma unroll
                for (int e = 0; e < 8; ++e) o_row[dt * 16 + 8 * h + e] = acc[dt][e] * inv_l;
        }
    }
#else
    (void)q_in; (void)k_cache; (void)v_cache; (void)k_stage; (void)v_stage;
    (void)out; (void)part_ml; (void)part_acc; (void)rows; (void)n_q; (void)n_kv;
    (void)d; (void)pos0_arg; (void)total_slots; (void)sm_scale; (void)window;
    (void)num_splits; (void)pos0_ptr; (void)tree;
    __builtin_trap();
#endif
}

struct MgTreePath {
    int len;
    int rows[16];
};

extern "C" __global__ void __launch_bounds__(256) mg_tree_kv_keep(
    uint16_t* k_cache, uint16_t* v_cache,
    int n_kv, int d, int total_slots, int window, int pos0, MgTreePath path) {
    const int kh = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    if (kh >= n_kv || tid >= d) return;
    const bool pow2 = (total_slots & (total_slots - 1)) == 0;
    const int slot_mask = total_slots - 1;
    uint16_t* kb = k_cache + static_cast<long long>(kh) * total_slots * d;
    uint16_t* vb = v_cache + static_cast<long long>(kh) * total_slots * d;
    for (int i = 1; i < path.len; ++i) {
        const int src_row = path.rows[i];
        if (src_row == i) continue;
        const int src = ring_slot(pos0 + src_row, total_slots, window, pow2, slot_mask);
        const int dst = ring_slot(pos0 + i, total_slots, window, pow2, slot_mask);
        if (src == dst) continue;
        kb[static_cast<long long>(dst) * d + tid] = kb[static_cast<long long>(src) * d + tid];
        vb[static_cast<long long>(dst) * d + tid] = vb[static_cast<long long>(src) * d + tid];
    }
}

extern "C" __global__ void __launch_bounds__(kBlock) mg_tap_ring_row(
    const float* res, uint16_t* ring,
    int rows, int hidden, int n_taps, int slot, int pos0_arg, int ring_rows,
    const int32_t* pos0_ptr) {
    const int pos0 = pos0_ptr ? *pos0_ptr : pos0_arg;
    const int r = blockIdx.x;
    if (r >= rows) return;
    const int ring_row = (pos0 + r) % ring_rows;
    const float* src = res + static_cast<long long>(r) * hidden;
    uint16_t* dst = ring + (static_cast<long long>(ring_row) * n_taps + slot) * hidden;
    for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
        dst[i] = float_to_bf16(src[i]);
    }
}

// ---- 8-bit KV (i8_wht) ----
// Same format as the NVFP4 family (tf_mg_qk_kv_i8_wht / attention.hpp): Q/K/V go through an
// orthonormal WHT-128 (butterfly x 1/sqrt(128), H^T = H, H^2 = I), then each key position is
// quantized to symmetric INT8 with a per-position f32 scale (amax/127). Because WHT is
// orthonormal, dot products in WHT space equal the originals; the attention output is
// inverse-WHT'd once before the sigmoid gate. Full-attention layers only (window == 0,
// d == 128); sliding layers keep the bf16 ring.

namespace {

__device__ __forceinline__ float wave_reduce_max(float v) {
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) v = fmaxf(v, __shfl_xor(v, mask, 32));
    return v;
}

// In-place orthonormal WHT-128: smem[0..127] is one row, 128 threads each hold one entry.
__device__ __forceinline__ void smem_wht128(float* smem, int tid) {
#pragma unroll
    for (int len = 1; len < 128; len <<= 1) {
        const int k = __builtin_ctz(len);
        if (tid < 64) {
            const int j = ((tid >> k) << (k + 1)) | (tid & ((1 << k) - 1));
            const int o = j | (1 << k);
            const float a = smem[j], b = smem[o];
            smem[j] = a + b;
            smem[o] = a - b;
        }
        __syncthreads();
    }
    smem[tid] *= 0.08838834764831844f;  // 1/sqrt(128)
}

// Orthonormal WHT-128 on a row held as float4 per lane (lane l holds dims 4l..4l+3).
// Same butterfly as smem_wht128; used to inverse-WHT the attention output (H is self-inverse).
__device__ __forceinline__ void wht128_f4(float4& v, int lane) {
    float t;
    t = v.x + v.y; v.y = v.x - v.y; v.x = t;  // len=1, pairs (0,1)(2,3)
    t = v.z + v.w; v.w = v.z - v.w; v.z = t;
    t = v.x + v.z; v.z = v.x - v.z; v.x = t;  // len=2, pairs (0,2)(1,3)
    t = v.y + v.w; v.w = v.y - v.w; v.y = t;
#pragma unroll
    for (int len = 4; len < 128; len <<= 1) {  // cross-lane stages via shfl_xor
        const int mask = len >> 2;
        const float4 b = make_float4(__shfl_xor(v.x, mask, 32), __shfl_xor(v.y, mask, 32),
                                     __shfl_xor(v.z, mask, 32), __shfl_xor(v.w, mask, 32));
        if ((lane & mask) == 0) {  // leader lane keeps the sum
            v.x += b.x; v.y += b.y; v.z += b.z; v.w += b.w;
        } else {  // partner lane computes the difference (b - v)
            v.x = b.x - v.x; v.y = b.y - v.y; v.z = b.z - v.z; v.w = b.w - v.w;
        }
    }
    v *= 0.08838834764831844f;  // 1/sqrt(128)
}

__device__ __forceinline__ void load_i8x4(const uint8_t* p, float scale, float& x0, float& x1, float& x2, float& x3) {
    const int8_t* pi = reinterpret_cast<const int8_t*>(p);
    x0 = static_cast<float>(pi[0]) * scale;
    x1 = static_cast<float>(pi[1]) * scale;
    x2 = static_cast<float>(pi[2]) * scale;
    x3 = static_cast<float>(pi[3]) * scale;
}

// Symmetric INT8 code for the WHT'd row smem[0..127] holds; tid holds one entry.
// Codes: codes[(kh*total_slots + slot)*d + tid]; scale: scales[kh*total_slots + slot] (f32).
__device__ __forceinline__ void store_row_i8(
    const float* smem, uint8_t* codes, float* scales, int tid, int kh,
    int total_slots, int slot, int d, float* rmax) {
    float amax = wave_reduce_max(fabsf(smem[tid]));
    if ((tid & 31) == 0) rmax[tid >> 5] = amax;
    __syncthreads();
    float tot = 0.0f;
    for (int w = 0; w < (blockDim.x >> 5); ++w) tot = fmaxf(tot, rmax[w]);
    __syncthreads();  // rmax is reused for the next row (V)
    const float scale = tot > 0.0f ? tot / 127.0f : 0.0f;
    const float inv = scale > 0.0f ? 1.0f / scale : 0.0f;
    float c = rintf(smem[tid] * inv);
    c = fminf(fmaxf(c, -127.0f), 127.0f);
    const long long off = (static_cast<long long>(kh) * total_slots + slot) * d + tid;
    codes[off] = static_cast<uint8_t>(static_cast<int8_t>(static_cast<int>(c)));
    if (tid == 0) scales[kh * total_slots + slot] = scale;
}

// Accumulate one split of the attention for d == 128, full layers: direct slot == position,
// keys/values dequantized on read, PV kept in WHT space (inverse WHT happens at the end).
__device__ __forceinline__ void attn_accum_d128_i8(
    const uint8_t* k_base, const uint8_t* v_base, const float* ks_base, const float* vs_base,
    int lo, int hi, int lane4,
    float q0, float q1, float q2, float q3,
    float& m, float& l, float& acc0, float& acc1, float& acc2, float& acc3) {
    int kp = lo;
    for (; kp + 4 <= hi; kp += 4) {
        const float sk0 = ks_base[kp], sk1 = ks_base[kp + 1], sk2 = ks_base[kp + 2], sk3 = ks_base[kp + 3];
        const float sv0 = vs_base[kp], sv1 = vs_base[kp + 1], sv2 = vs_base[kp + 2], sv3 = vs_base[kp + 3];
        const long long o0 = static_cast<long long>(kp) * 128 + lane4;
        const long long o1 = static_cast<long long>(kp + 1) * 128 + lane4;
        const long long o2 = static_cast<long long>(kp + 2) * 128 + lane4;
        const long long o3 = static_cast<long long>(kp + 3) * 128 + lane4;
        float k0, k1, k2, k3;
        load_i8x4(k_base + o0, sk0, k0, k1, k2, k3);
        float s0 = fmaf(q0, k0, fmaf(q1, k1, fmaf(q2, k2, q3 * k3)));
        load_i8x4(k_base + o1, sk1, k0, k1, k2, k3);
        float s1 = fmaf(q0, k0, fmaf(q1, k1, fmaf(q2, k2, q3 * k3)));
        load_i8x4(k_base + o2, sk2, k0, k1, k2, k3);
        float s2 = fmaf(q0, k0, fmaf(q1, k1, fmaf(q2, k2, q3 * k3)));
        load_i8x4(k_base + o3, sk3, k0, k1, k2, k3);
        float s3 = fmaf(q0, k0, fmaf(q1, k1, fmaf(q2, k2, q3 * k3)));
#pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
            s0 += __shfl_xor(s0, mask, 32);
            s1 += __shfl_xor(s1, mask, 32);
            s2 += __shfl_xor(s2, mask, 32);
            s3 += __shfl_xor(s3, mask, 32);
        }
        const float m_tile = fmaxf(fmaxf(s0, s1), fmaxf(s2, s3));
        const float m_new = fmaxf(m, m_tile);
        const float alpha = (m == -INFINITY) ? 0.0f : expf(m - m_new);
        const float p0 = expf(s0 - m_new);
        const float p1 = expf(s1 - m_new);
        const float p2 = expf(s2 - m_new);
        const float p3 = expf(s3 - m_new);
        l = l * alpha + ((p0 + p1) + (p2 + p3));
        float v0, v1, v2, v3;
        load_i8x4(v_base + o0, sv0, v0, v1, v2, v3);
        float a0 = p0 * v0, a1 = p0 * v1, a2 = p0 * v2, a3 = p0 * v3;
        load_i8x4(v_base + o1, sv1, v0, v1, v2, v3);
        a0 = fmaf(p1, v0, a0); a1 = fmaf(p1, v1, a1); a2 = fmaf(p1, v2, a2); a3 = fmaf(p1, v3, a3);
        load_i8x4(v_base + o2, sv2, v0, v1, v2, v3);
        a0 = fmaf(p2, v0, a0); a1 = fmaf(p2, v1, a1); a2 = fmaf(p2, v2, a2); a3 = fmaf(p2, v3, a3);
        load_i8x4(v_base + o3, sv3, v0, v1, v2, v3);
        a0 = fmaf(p3, v0, a0); a1 = fmaf(p3, v1, a1); a2 = fmaf(p3, v2, a2); a3 = fmaf(p3, v3, a3);
        acc0 = fmaf(acc0, alpha, a0);
        acc1 = fmaf(acc1, alpha, a1);
        acc2 = fmaf(acc2, alpha, a2);
        acc3 = fmaf(acc3, alpha, a3);
        m = m_new;
    }
    for (; kp < hi; ++kp) {
        const float sk = ks_base[kp], sv = vs_base[kp];
        const long long off = static_cast<long long>(kp) * 128 + lane4;
        float k0, k1, k2, k3;
        load_i8x4(k_base + off, sk, k0, k1, k2, k3);
        float s = fmaf(q0, k0, fmaf(q1, k1, fmaf(q2, k2, q3 * k3)));
        s = wave_reduce_sum(s);
        const float m_new = fmaxf(m, s);
        const float alpha = (m == -INFINITY) ? 0.0f : expf(m - m_new);
        const float beta = expf(s - m_new);
        l = l * alpha + beta;
        float v0, v1, v2, v3;
        load_i8x4(v_base + off, sv, v0, v1, v2, v3);
        acc0 = fmaf(acc0, alpha, beta * v0);
        acc1 = fmaf(acc1, alpha, beta * v1);
        acc2 = fmaf(acc2, alpha, beta * v2);
        acc3 = fmaf(acc3, alpha, beta * v3);
        m = m_new;
    }
}

}  // namespace

// Fused QKV norm+rope with i8_wht cache write (full-attention layers).
// q_out is the WHT-rotated Q in f32; K/V are WHT'd, quantized to INT8 with per-position f32 scales.
extern "C" __global__ void __launch_bounds__(kBlock) mg_qk_norm_rope_i8(
    const void* q_in, const void* k_in, const void* v_in,
    float* q_out, uint8_t* k_cache, uint8_t* v_cache,
    float* kscale, float* vscale,
    int rows, int n_q, int n_kv, int d, int pos0_arg, int total_slots,
    float eps, float theta, int window, int q_kind, int k_kind, int v_kind,
    const int32_t* pos0_ptr) {
    if (d != 128) return;  // WHT-128 only; the Zig side guards this
    if (window != 0) return;  // full-attention layers only; sliding stays bf16
    const int pos0 = pos0_ptr ? *pos0_ptr : pos0_arg;
    const int r = blockIdx.y;
    const int h = blockIdx.x;
    if (r >= rows) return;
    const int tid = threadIdx.x;
    const int half = d >> 1;
    const bool is_q = (h < n_q);
    const int kh = is_q ? h : h - n_q;
    if (!is_q && kh >= n_kv) return;
    const int slot = pos0 + r;  // direct: window 0
    __shared__ float smem[256];
    __shared__ float rsum[8];
    __shared__ float rmax[8];

    if (is_q) {
        const float v = load(q_in, q_kind, (static_cast<long long>(r) * n_q + h) * d + tid);
        const float sq = wave_reduce_sum(v * v);
        if ((tid & 31) == 0) rsum[tid >> 5] = sq;
        __syncthreads();
        float tot = 0.0f;
        for (int w = 0; w < (d + 31) >> 5; ++w) tot += rsum[w];
        const float inv = rsqrtf(tot / static_cast<float>(d) + eps);
        smem[tid] = v * inv;
        __syncthreads();
        if (tid < half) {
            float o0 = smem[tid], o1 = smem[tid + half];
            if (theta > 0.0f) {
                const float inv_freq = exp2f(static_cast<float>(-2 * tid) / static_cast<float>(d) * log2f(theta));
                const float angle = static_cast<float>(pos0 + r) * inv_freq;
                float s, c;
                sincosf(angle, &s, &c);
                const float x0 = o0, x1 = o1;
                o0 = fmaf(x0, c, -x1 * s);
                o1 = fmaf(x1, c, x0 * s);
            }
            smem[tid] = o0;
            smem[tid + half] = o1;
        }
        __syncthreads();
        smem_wht128(smem, tid);
        q_out[(static_cast<long long>(r) * n_q + h) * d + tid] = smem[tid];
        return;
    }

    // K: norm + rope + WHT + quantize
    {
        const float v = load(k_in, k_kind, (static_cast<long long>(r) * n_kv + kh) * d + tid);
        const float sq = wave_reduce_sum(v * v);
        if ((tid & 31) == 0) rsum[tid >> 5] = sq;
        __syncthreads();
        float tot = 0.0f;
        for (int w = 0; w < (d + 31) >> 5; ++w) tot += rsum[w];
        const float inv = rsqrtf(tot / static_cast<float>(d) + eps);
        smem[tid] = v * inv;
        __syncthreads();
        if (tid < half) {
            float o0 = smem[tid], o1 = smem[tid + half];
            if (theta > 0.0f) {
                const float inv_freq = exp2f(static_cast<float>(-2 * tid) / static_cast<float>(d) * log2f(theta));
                const float angle = static_cast<float>(pos0 + r) * inv_freq;
                float s, c;
                sincosf(angle, &s, &c);
                const float x0 = o0, x1 = o1;
                o0 = fmaf(x0, c, -x1 * s);
                o1 = fmaf(x1, c, x0 * s);
            }
            smem[tid] = o0;
            smem[tid + half] = o1;
        }
        __syncthreads();
        smem_wht128(smem, tid);
        store_row_i8(smem, k_cache, kscale, tid, kh, total_slots, slot, d, rmax);
    }
    // V: raw (no norm, no rope — mirrors the bf16 kernel) + WHT + quantize
    smem[tid] = load(v_in, v_kind, (static_cast<long long>(r) * n_kv + kh) * d + tid);
    __syncthreads();
    smem_wht128(smem, tid);
    store_row_i8(smem, v_cache, vscale, tid, kh, total_slots, slot, d, rmax);
}

// i8_wht causal attention for full-attention layers: dequantized K/V, online softmax,
// PV in WHT space, inverse WHT on the output row (or via the reduce kernel when split).
extern "C" __global__ void __launch_bounds__(kAttnThreads) mg_causal_attn_i8(
    const float* q_in, const uint8_t* k_cache, const uint8_t* v_cache,
    const float* kscale, const float* vscale,
    float* out, float* part_ml, float* part_acc,
    int rows, int n_q, int n_kv, int d, int pos0_arg, int total_slots,
    float sm_scale, int num_splits, const int32_t* pos0_ptr) {
    if (d != 128) return;  // WHT-128 only; the Zig side guards this
    const int pos0 = pos0_ptr ? *pos0_ptr : pos0_arg;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int h = static_cast<int>(blockIdx.x) * kAttnWarps + warp;
    const int r = static_cast<int>(blockIdx.y);
    const int sp = static_cast<int>(blockIdx.z);
    if (h >= n_q || r >= rows || sp >= num_splits) return;

    const int gqa = n_q / n_kv;
    const int kh = h / gqa;
    const int q_pos = pos0 + r;
    const int k_end = q_pos + 1;  // full attention: everything before q_pos
    const int chunk = (k_end + num_splits - 1) / num_splits;
    const int k_lo = sp * chunk;
    const int k_hi = (k_lo + chunk < k_end) ? (k_lo + chunk) : k_end;

    const float* q_row = q_in + (static_cast<long long>(r) * n_q + h) * d;
    float* o_row = out + (static_cast<long long>(r) * n_q + h) * d;
    const long long part_idx = (static_cast<long long>(sp) * rows + r) * n_q + h;

    const uint8_t* k_base = k_cache + static_cast<long long>(kh) * total_slots * d;
    const uint8_t* v_base = v_cache + static_cast<long long>(kh) * total_slots * d;
    const float* ks_base = kscale + static_cast<long long>(kh) * total_slots;
    const float* vs_base = vscale + static_cast<long long>(kh) * total_slots;

    if (k_lo >= k_hi) {
        if (num_splits > 1) {
            if (lane == 0) {
                part_ml[part_idx * 2] = -INFINITY;
                part_ml[part_idx * 2 + 1] = 0.0f;
            }
            float* a_row = part_acc + part_idx * d;
            for (int col = lane; col < d; col += 32) a_row[col] = 0.0f;
        } else {
            for (int col = lane; col < d; col += 32) o_row[col] = 0.0f;
        }
        return;
    }

    const int lane4 = lane << 2;
    const float4 qv = *reinterpret_cast<const float4*>(q_row + lane4);
    const float q0 = qv.x * sm_scale;
    const float q1 = qv.y * sm_scale;
    const float q2 = qv.z * sm_scale;
    const float q3 = qv.w * sm_scale;
    float m = -INFINITY, l = 0.0f;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    attn_accum_d128_i8(k_base, v_base, ks_base, vs_base, k_lo, k_hi, lane4,
                       q0, q1, q2, q3, m, l, acc0, acc1, acc2, acc3);
    if (num_splits > 1) {
        if (lane == 0) {
            part_ml[part_idx * 2] = m;
            part_ml[part_idx * 2 + 1] = l;
        }
        *reinterpret_cast<float4*>(part_acc + part_idx * 128 + lane4) = make_float4(acc0, acc1, acc2, acc3);
    } else {
        const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
        float4 res = make_float4(acc0 * inv_l, acc1 * inv_l, acc2 * inv_l, acc3 * inv_l);
        wht128_f4(res, lane);  // inverse WHT back to the original basis
        *reinterpret_cast<float4*>(o_row + lane4) = res;
    }
}

// Merge split partials (WHT space) and inverse-WHT the output row. d == 128 only.
extern "C" __global__ void __launch_bounds__(kAttnThreads) mg_causal_attn_reduce_i8(
    const float* part_ml, const float* part_acc, float* out,
    int rows, int n_q, int d, int num_splits) {
    if (d != 128) return;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int h = static_cast<int>(blockIdx.x) * kAttnWarps + warp;
    const int r = static_cast<int>(blockIdx.y);
    if (h >= n_q || r >= rows) return;

    const long long hr_stride = static_cast<long long>(rows) * n_q;
    const long long base_hr = static_cast<long long>(r) * n_q + h;
    float* o_row = out + base_hr * d;
    const int lane4 = lane << 2;
    float m = -INFINITY, l = 0.0f;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (int sp = 0; sp < num_splits; ++sp) {
        const long long p_idx = static_cast<long long>(sp) * hr_stride + base_hr;
        const float ms = part_ml[p_idx * 2];
        const float ls = part_ml[p_idx * 2 + 1];
        if (ls <= 0.0f) continue;
        const float m_new = fmaxf(m, ms);
        const float alpha = (m == -INFINITY) ? 0.0f : expf(m - m_new);
        const float beta = expf(ms - m_new);
        l = l * alpha + ls * beta;
        const float4 pv = *reinterpret_cast<const float4*>(part_acc + p_idx * 128 + lane4);
        acc0 = fmaf(acc0, alpha, beta * pv.x);
        acc1 = fmaf(acc1, alpha, beta * pv.y);
        acc2 = fmaf(acc2, alpha, beta * pv.z);
        acc3 = fmaf(acc3, alpha, beta * pv.w);
        m = m_new;
    }
    const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    float4 res = make_float4(acc0 * inv_l, acc1 * inv_l, acc2 * inv_l, acc3 * inv_l);
    wht128_f4(res, lane);
    *reinterpret_cast<float4*>(o_row + lane4) = res;
}
