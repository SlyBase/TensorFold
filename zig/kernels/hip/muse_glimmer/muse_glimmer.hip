// Muse-Glimmer text-only MVP kernels (strict IEEE FP32 math, bf16/f32 storage).
#include "../ops/common.hpp"
#include <cmath>

namespace {

constexpr int kBlock = 256;

__device__ __forceinline__ float block_reduce_sum(float v, float* smem) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) v += __shfl_xor(v, mask, 32);
    if (lane == 0) smem[warp] = v;
    __syncthreads();
    float out = 0.0f;
    if (warp == 0) {
        out = (lane < (blockDim.x >> 5)) ? smem[lane] : 0.0f;
#pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) out += __shfl_xor(out, mask, 32);
        if (lane == 0) smem[0] = out;
    }
    __syncthreads();
    return smem[0];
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

extern "C" __global__ void __launch_bounds__(kBlock) mg_rms_bias1(
    const float* x, const float* w, uint16_t* y,
    int rows, int hidden, float eps) {
    __shared__ float smem[32];
    const int r = blockIdx.x;
    if (r >= rows) return;
    const float* src = x + static_cast<long long>(r) * hidden;
    uint16_t* dst = y + static_cast<long long>(r) * hidden;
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
    float* res, const float* sub, const float* w,
    int rows, int hidden, float eps) {
    __shared__ float smem[32];
    const int r = blockIdx.x;
    if (r >= rows) return;
    float* dst = res + static_cast<long long>(r) * hidden;
    const float* src = sub + static_cast<long long>(r) * hidden;
    float sum = 0.0f;
    for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
        const float v = src[i];
        sum += v * v;
    }
    const float inv = rsqrtf(block_reduce_sum(sum, smem) / static_cast<float>(hidden) + eps);
    for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
        dst[i] += src[i] * inv * (1.0f + w[i]);
    }
}

extern "C" __global__ void __launch_bounds__(128) mg_qk_norm_rope(
    const float* q_in, const float* k_in, const float* v_in,
    float* q_out, uint16_t* k_cache, uint16_t* v_cache,
    int rows, int n_q, int n_kv, int d, int pos0, int total_slots,
    float eps, float theta) {
    const int r = blockIdx.y;
    const int h = blockIdx.x;
    if (r >= rows) return;
    const int half = d >> 1;
    const int tid = threadIdx.x;
    if (tid >= d) return;
    const bool is_q = (h < n_q);
    const int kh = h - n_q;
    if (!is_q && kh >= n_kv) return;
    const float* src = is_q
        ? q_in + (static_cast<long long>(r) * n_q + h) * d
        : k_in + (static_cast<long long>(r) * n_kv + kh) * d;
    __shared__ float smem[256];
    __shared__ float rsum[8];
    const float v = src[tid];
    float sq = v * v;
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) sq += __shfl_xor(sq, mask, 32);
    if ((tid & 31) == 0) rsum[tid >> 5] = sq;
    __syncthreads();
    const int nwarps = (d + 31) >> 5;
    float tot = 0.0f;
    for (int w = 0; w < nwarps; ++w) tot += rsum[w];
    const float inv = rsqrtf(tot / static_cast<float>(d) + eps);
    smem[tid] = v * inv;
    __syncthreads();
    float out_v = smem[tid];
    if (theta > 0.0f) {
        const int pair = (tid < half) ? tid : (tid - half);
        const float freq = powf(theta, -static_cast<float>(2 * pair) / static_cast<float>(d));
        const float angle = static_cast<float>(pos0 + r) * freq;
        const float c = cosf(angle);
        const float s = sinf(angle);
        const float x0 = smem[pair];
        const float x1 = smem[pair + half];
        out_v = (tid < half) ? (x0 * c - x1 * s) : (x1 * c + x0 * s);
    }
    if (is_q) {
        q_out[(static_cast<long long>(r) * n_q + h) * d + tid] = out_v;
    } else {
        const long long ci = (static_cast<long long>(kh) * total_slots + (pos0 + r)) * d + tid;
        k_cache[ci] = float_to_bf16(out_v);
        v_cache[ci] = float_to_bf16(v_in[(static_cast<long long>(r) * n_kv + kh) * d + tid]);
    }
}

extern "C" __global__ void __launch_bounds__(128) mg_causal_attn(
    const float* q_in, const uint16_t* k_cache, const uint16_t* v_cache, float* out,
    int rows, int n_q, int n_kv, int d, int pos0, int total_slots,
    float sm_scale, int window) {
    const int h = blockIdx.x;
    const int r = blockIdx.y;
    const int tid = threadIdx.x;
    if (h >= n_q || r >= rows || tid >= d) return;
    const int gqa = n_q / n_kv;
    const int kh = h / gqa;
    const int q_pos = pos0 + r;
    const int k_start = (window > 0 && q_pos > window) ? (q_pos - window) : 0;
    const int k_end = q_pos + 1;
    const float qv = q_in[(static_cast<long long>(r) * n_q + h) * d + tid] * sm_scale;
    const uint16_t* k_base = k_cache + static_cast<long long>(kh) * total_slots * d;
    const uint16_t* v_base = v_cache + static_cast<long long>(kh) * total_slots * d;
    __shared__ float rsum[8];
    const int nwarps = (d + 31) >> 5;
    float m = -INFINITY;
    float l = 0.0f;
    float acc = 0.0f;
    for (int kp = k_start; kp < k_end; ++kp) {
        const long long off = static_cast<long long>(kp) * d + tid;
        float dot = qv * bf16_to_float(k_base[off]);
#pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) dot += __shfl_xor(dot, mask, 32);
        if ((tid & 31) == 0) rsum[tid >> 5] = dot;
        __syncthreads();
        float s = 0.0f;
        for (int w = 0; w < nwarps; ++w) s += rsum[w];
        const float m_new = fmaxf(m, s);
        const float alpha = (m == -INFINITY) ? 0.0f : expf(m - m_new);
        const float beta = expf(s - m_new);
        l = l * alpha + beta;
        acc = acc * alpha + beta * bf16_to_float(v_base[off]);
        m = m_new;
        __syncthreads();
    }
    out[(static_cast<long long>(r) * n_q + h) * d + tid] = (l > 0.0f) ? (acc / l) : 0.0f;
}

extern "C" __global__ void __launch_bounds__(kBlock) mg_mul_sigmoid(
    const float* att, const float* gate, uint16_t* out, long long count) {
    const long long i = gid();
    if (i < count) out[i] = float_to_bf16(att[i] * sigmoid(gate[i]));
}

extern "C" __global__ void __launch_bounds__(kBlock) mg_swiglu(
    const float* gate, const float* up, uint16_t* out, long long count) {
    const long long i = gid();
    if (i < count) out[i] = float_to_bf16(silu(gate[i]) * up[i]);
}

extern "C" __global__ void __launch_bounds__(kBlock) mg_softcap_slice(
    const float* in, float* out, int rows, int in_stride, int vocab,
    float out_mult, float softcap) {
    const long long idx = gid();
    const long long total = static_cast<long long>(rows) * vocab;
    if (idx >= total) return;
    const int r = static_cast<int>(idx / vocab);
    const int c = static_cast<int>(idx - static_cast<long long>(r) * vocab);
    float v = in[static_cast<long long>(r) * in_stride + c] * out_mult;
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
        const float v = row[i];
        if (!have || argmaxBetter(v, i, best_v, best_i)) {
            best_v = v;
            best_i = i;
            have = true;
        }
    }
    __shared__ float sv[kBlock];
    __shared__ int si[kBlock];
    sv[threadIdx.x] = have ? best_v : -INFINITY;
    si[threadIdx.x] = have ? best_i : vocab;
    __syncthreads();
    for (int s = kBlock >> 1; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            const float ov = sv[threadIdx.x + s];
            const int oi = si[threadIdx.x + s];
            if (oi < vocab && (si[threadIdx.x] >= vocab || argmaxBetter(ov, oi, sv[threadIdx.x], si[threadIdx.x]))) {
                sv[threadIdx.x] = ov;
                si[threadIdx.x] = oi;
            }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) out[r] = si[0];
}
