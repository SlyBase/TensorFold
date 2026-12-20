// Muse Glimmer 1.5's text decoder on HIP: ModelOpt NVFP4 products, sandwich norms, QK norms, ring/linear KV attention.

#include <hip/hip_bfloat16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstdint>

#include "quant/e4m3_decode.hpp"

using B = hip_bfloat16;

namespace {

constexpr int kThreads = 256;
constexpr int kHeadDim = 128;
constexpr int kKvHeads = 2;
constexpr int kGroupHeads = 16;  // query heads a key head serves
constexpr int kSlotBytes = 2 * kKvHeads * kHeadDim * 2;  // one position's K then V, both heads, bf16
constexpr int kKeys = 64;        // keys an attention step stages
constexpr int kPart = kHeadDim + 2;  // a split's partial: o[128], m, l

// An e2m1 nibble's exact value: 0, 0.5, 1, 1.5, 2, 3, 4, 6 and the sign in bit 3.
__device__ __forceinline__ float e2m1(uint32_t nib) {
    const uint32_t mag = nib & 7u;
    const float big = __uint_as_float((((mag >> 1) + 126u) << 23) | ((mag & 1u) << 22));
    const float v = mag < 2u ? 0.5f * static_cast<float>(mag) : big;
    return (nib & 8u) ? -v : v;
}

__device__ __forceinline__ float e4m3(uint8_t b) { return tf::rocm::e4m3_to_f32_branchless(b); }

__device__ __forceinline__ float bf(uint32_t bits16) { return __uint_as_float(bits16 << 16); }

// The block's sum of `v` (256 threads, wave32), returned to every thread.
__device__ __forceinline__ float block_sum(float v, float* red) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor(v, o, 32);
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    __syncthreads();
    if (lane == 0) red[wave] = v;
    __syncthreads();
    float t = 0.f;
#pragma unroll
    for (int w = 0; w < kThreads / 32; ++w) t += red[w];
    return t;
}

}  // namespace

// The embedding row of each id, dequantized (level x E4M3 scale x global) and rounded, then a weight-less RMSNorm.
extern "C" __global__ void __launch_bounds__(kThreads) tf_mg_embed_norm(const int* ids, const uint8_t* codes,
                                                                        const uint8_t* scales, float global, B* h,
                                                                        int n, float eps) {
    __shared__ float red[kThreads / 32];
    const long long row = blockIdx.x;
    const long long id = ids[row];
    const uint8_t* c = codes + id * (n / 2);
    const uint8_t* s = scales + id * (n / 16);
    B* out = h + row * n;
    float sq = 0.f;
    for (int i = threadIdx.x; i < n; i += kThreads) {
        const float v = float(B(e2m1((c[i >> 1] >> ((i & 1) * 4)) & 0xfu) * e4m3(s[i >> 4]) * global));
        out[i] = B(v);
        sq += v * v;
    }
    const float inv = rsqrtf(block_sum(sq, red) / static_cast<float>(n) + eps);
    for (int i = threadIdx.x; i < n; i += kThreads) out[i] = B(float(out[i]) * inv);
}

// out = x * rsqrt(mean(x^2) + eps) * w (w null: weight-less), rounded once; a block a row.
extern "C" __global__ void __launch_bounds__(kThreads) tf_mg_rms(const B* x, const float* w, B* out, int n, float eps) {
    __shared__ float red[kThreads / 32];
    const B* xr = x + static_cast<long long>(blockIdx.x) * n;
    B* yr = out + static_cast<long long>(blockIdx.x) * n;
    float sq = 0.f;
    for (int i = threadIdx.x; i < n; i += kThreads) {
        const float v = float(xr[i]);
        sq += v * v;
    }
    const float inv = rsqrtf(block_sum(sq, red) / static_cast<float>(n) + eps);
    for (int i = threadIdx.x; i < n; i += kThreads) yr[i] = B(float(xr[i]) * inv * (w ? w[i] : 1.f));
}

// A sublayer's tail: r = rms(o) * pw (peps), h += r rounded, x = rms(h) * nw (neps) for the next sublayer or the head.
extern "C" __global__ void __launch_bounds__(kThreads) tf_mg_post_add_rms(const B* o, B* h, const float* pw, float peps,
                                                                          const float* nw, float neps, B* x, int n) {
    __shared__ float red[kThreads / 32];
    const long long base = static_cast<long long>(blockIdx.x) * n;
    float sq = 0.f;
    for (int i = threadIdx.x; i < n; i += kThreads) {
        const float v = float(o[base + i]);
        sq += v * v;
    }
    const float inv = rsqrtf(block_sum(sq, red) / static_cast<float>(n) + peps);
    float sq2 = 0.f;
    for (int i = threadIdx.x; i < n; i += kThreads) {
        const float r = float(B(float(o[base + i]) * inv * pw[i]));
        const float v = float(B(float(h[base + i]) + r));
        h[base + i] = B(v);
        sq2 += v * v;
    }
    const float inv2 = rsqrtf(block_sum(sq2, red) / static_cast<float>(n) + neps);
    for (int i = threadIdx.x; i < n; i += kThreads) x[base + i] = B(float(h[base + i]) * inv2 * nw[i]);
}

// W4A16 NVFP4 product of R rows: a wave a column, lanes over 16-code groups, scale on each group, folded by shuffle.
template <int R>
__device__ __forceinline__ void nvfp4_rows(const B* x, const uint8_t* codes, const uint8_t* scales, float global,
                                           B* out, int n, int k, int ldo) {
    const int lane = threadIdx.x & 31;
    const int col = blockIdx.x * (kThreads / 32) + (threadIdx.x >> 5);
    if (col >= n) return;
    const int groups = k >> 4;
    const uint2* w = reinterpret_cast<const uint2*>(codes + static_cast<long long>(col) * (k >> 1));
    const uint8_t* s = scales + static_cast<long long>(col) * groups;
    float acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0.f;
#pragma unroll 2
    for (int g = lane; g < groups; g += 32) {
        const uint2 cw = w[g];
        const float sc = e4m3(s[g]);
        float lv[16];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            lv[j] = e2m1(cw.x >> (4 * j));
            lv[8 + j] = e2m1(cw.y >> (4 * j));
        }
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const uint4* xp = reinterpret_cast<const uint4*>(x + static_cast<long long>(r) * k + g * 16);
            const uint4 a = xp[0], b = xp[1];
            const uint32_t xw[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
            float q = 0.f;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                q = fmaf(lv[2 * j], bf(xw[j] & 0xffffu), q);
                q = fmaf(lv[2 * j + 1], bf(xw[j] >> 16), q);
            }
            acc[r] = fmaf(q, sc, acc[r]);
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
        float v = acc[r];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) v += __shfl_xor(v, o, 32);
        if (lane == 0) out[static_cast<long long>(r) * ldo + col] = B(v * global);
    }
}

#define TF_MG_ROWS(R)                                                                                           \
    extern "C" __global__ void __launch_bounds__(kThreads)                                                      \
        tf_mg_nvfp4_rows##R(const B* x, const uint8_t* codes, const uint8_t* scales, float global, B* out, int n, \
                            int k, int ldo) {                                                                   \
        nvfp4_rows<R>(x, codes, scales, global, out, n, k, ldo);                                                \
    }
TF_MG_ROWS(1)
TF_MG_ROWS(2)
TF_MG_ROWS(3)
TF_MG_ROWS(4)
TF_MG_ROWS(5)
TF_MG_ROWS(6)
TF_MG_ROWS(7)
TF_MG_ROWS(8)
#undef TF_MG_ROWS

// Each 16-code group as level x E4M3 scale in BF16 (exact: at most five significant bits); the global stays out.
extern "C" __global__ void __launch_bounds__(kThreads) tf_mg_nvfp4_dequant(const uint8_t* codes, const uint8_t* scales,
                                                                           B* out, long long groups) {
    const long long g = static_cast<long long>(blockIdx.x) * kThreads + threadIdx.x;
    if (g >= groups) return;
    const uint2 cw = reinterpret_cast<const uint2*>(codes)[g];
    const float sc = e4m3(scales[g]);
    uint32_t words[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const uint32_t src = j < 4 ? cw.x : cw.y;
        const int sh = (j & 3) * 8;
        const B lo(e2m1(src >> sh) * sc), hi(e2m1(src >> (sh + 4)) * sc);
        words[j] = static_cast<uint32_t>(__builtin_bit_cast(uint16_t, lo)) |
                   (static_cast<uint32_t>(__builtin_bit_cast(uint16_t, hi)) << 16);
    }
    uint4* o = reinterpret_cast<uint4*>(out + g * 16);
    o[0] = make_uint4(words[0], words[1], words[2], words[3]);
    o[1] = make_uint4(words[4], words[5], words[6], words[7]);
}

// QK norms (q x qk_scale), RoPE where inv is set, K/V into slot base[row] + layer + (pos % cap); grid (rows, 34).
extern "C" __global__ void __launch_bounds__(kHeadDim) tf_mg_qk(const B* q, const B* k, const B* v, const int* pos,
                                                                const unsigned long long* base, long long layer,
                                                                int cap, const float* inv, float qk_scale, float eps,
                                                                B* q_out) {
    __shared__ float red[4];
    __shared__ float y[kHeadDim];
    const int row = blockIdx.x, head = blockIdx.y, t = threadIdx.x;
    const bool is_q = head < 32;
    const int kh = head - 32;
    const float x = is_q ? float(q[static_cast<long long>(row) * 32 * kHeadDim + head * kHeadDim + t])
                         : float(k[static_cast<long long>(row) * kKvHeads * kHeadDim + kh * kHeadDim + t]);
    float sq = x * x;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor(sq, o, 32);
    if ((t & 31) == 0) red[t >> 5] = sq;
    __syncthreads();
    const float total = red[0] + red[1] + red[2] + red[3];
    const float scaled = x * rsqrtf(total / kHeadDim + eps) * (is_q ? qk_scale : 1.f);
    float out = scaled;
    const int p = pos[row];
    if (inv) {
        y[t] = scaled;
        __syncthreads();
        const int i = t & 63;
        const float f = static_cast<float>(p) * inv[i];
        const float c = cosf(f), s = sinf(f);
        out = t < 64 ? scaled * c - y[t + 64] * s : scaled * c + y[t - 64] * s;
    }
    if (is_q) {
        q_out[static_cast<long long>(row) * 32 * kHeadDim + head * kHeadDim + t] = B(out);
        return;
    }
    char* slot = reinterpret_cast<char*>(base[row] + layer) + static_cast<long long>(p % cap) * kSlotBytes;
    reinterpret_cast<B*>(slot + kh * kHeadDim * 2)[t] = B(out);
    reinterpret_cast<B*>(slot + kKvHeads * kHeadDim * 2 + kh * kHeadDim * 2)[t] =
        v[static_cast<long long>(row) * kKvHeads * kHeadDim + kh * kHeadDim + t];
}

// One split of a row's attention over keys (pos - window, pos] for a key head's 16 query heads; grid (splits, 2, rows).
extern "C" __global__ void __launch_bounds__(kThreads) tf_mg_attend(const B* q, const int* pos,
                                                                    const unsigned long long* base, long long layer,
                                                                    int cap, int window, int span, float scale,
                                                                    float* part) {
    __shared__ float qs[kGroupHeads][kHeadDim];
    __shared__ uint4 ks[kKeys][kHeadDim / 8];
    __shared__ uint4 vs[kKeys][kHeadDim / 8];
    __shared__ float ps[kGroupHeads][kKeys];
    const int split = blockIdx.x, kvh = blockIdx.y, row = blockIdx.z;
    const int splits = gridDim.x;
    const int t = threadIdx.x, hl = t >> 4, sub = t & 15;
    const int head = kvh * kGroupHeads + hl;
    const int p = pos[row];
    const int lo = window > 0 ? max(0, p - window + 1) : 0;
    const int k0 = lo + split * span;
    const int k1 = min(p + 1, k0 + span);
    for (int i = t; i < kGroupHeads * kHeadDim; i += kThreads) {
        const int h = i / kHeadDim, d = i % kHeadDim;
        qs[h][d] = float(q[static_cast<long long>(row) * 32 * kHeadDim + (kvh * kGroupHeads + h) * kHeadDim + d]) * scale;
    }
    float m = -INFINITY, l = 0.f, o[8];
#pragma unroll
    for (int d = 0; d < 8; ++d) o[d] = 0.f;
    const char* layer_base = reinterpret_cast<const char*>(base[row] + layer);
    for (int c = k0; c < k1; c += kKeys) {
        const int nk = min(kKeys, k1 - c);
        __syncthreads();
        for (int i = t; i < nk * (kHeadDim / 8); i += kThreads) {
            const int j = i / (kHeadDim / 8), w = i % (kHeadDim / 8);
            const char* slot = layer_base + static_cast<long long>((c + j) % cap) * kSlotBytes;
            ks[j][w] = reinterpret_cast<const uint4*>(slot + kvh * kHeadDim * 2)[w];
            vs[j][w] = reinterpret_cast<const uint4*>(slot + kKvHeads * kHeadDim * 2 + kvh * kHeadDim * 2)[w];
        }
        __syncthreads();
        float sc[4];
        float cmax = -INFINITY;
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int j = sub + 16 * u;
            float dot = -INFINITY;
            if (j < nk) {
                dot = 0.f;
#pragma unroll 4
                for (int w = 0; w < kHeadDim / 8; ++w) {
                    const uint4 kw = ks[j][w];
                    const uint32_t e[4] = {kw.x, kw.y, kw.z, kw.w};
#pragma unroll
                    for (int z = 0; z < 4; ++z) {
                        dot = fmaf(qs[hl][w * 8 + 2 * z], bf(e[z] & 0xffffu), dot);
                        dot = fmaf(qs[hl][w * 8 + 2 * z + 1], bf(e[z] >> 16), dot);
                    }
                }
            }
            sc[u] = dot;
            cmax = fmaxf(cmax, dot);
        }
#pragma unroll
        for (int off = 1; off < 16; off <<= 1) cmax = fmaxf(cmax, __shfl_xor(cmax, off, 32));
        const float mn = fmaxf(m, cmax);
        const float corr = expf(m - mn);
        float lsum = 0.f;
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int j = sub + 16 * u;
            const float e = j < nk ? expf(sc[u] - mn) : 0.f;
            ps[hl][j] = e;
            lsum += e;
        }
#pragma unroll
        for (int off = 1; off < 16; off <<= 1) lsum += __shfl_xor(lsum, off, 32);
        l = l * corr + lsum;
        m = mn;
        __syncthreads();
#pragma unroll
        for (int d = 0; d < 8; ++d) o[d] *= corr;
        for (int j = 0; j < nk; ++j) {
            const float pj = ps[hl][j];
            const uint4 vw = vs[j][sub];
            const uint32_t e[4] = {vw.x, vw.y, vw.z, vw.w};
#pragma unroll
            for (int z = 0; z < 4; ++z) {
                o[2 * z] = fmaf(pj, bf(e[z] & 0xffffu), o[2 * z]);
                o[2 * z + 1] = fmaf(pj, bf(e[z] >> 16), o[2 * z + 1]);
            }
        }
    }
    float* out = part + ((static_cast<long long>(row) * 32 + head) * splits + split) * kPart;
#pragma unroll
    for (int d = 0; d < 8; ++d) out[sub * 8 + d] = o[d];
    if (sub == 0) {
        out[kHeadDim] = m;
        out[kHeadDim + 1] = l;
    }
}

// The splits' partials merged per head and dim, times sigmoid(gate), rounded: o_proj's input; grid (rows, 32).
extern "C" __global__ void __launch_bounds__(kHeadDim) tf_mg_combine_gate(const float* part, int splits, const B* gate,
                                                                          B* out) {
    const int row = blockIdx.x, head = blockIdx.y, d = threadIdx.x;
    const float* p = part + (static_cast<long long>(row) * 32 + head) * splits * kPart;
    float mx = -INFINITY;
    for (int s = 0; s < splits; ++s) mx = fmaxf(mx, p[s * kPart + kHeadDim]);
    float l = 0.f, o = 0.f;
    for (int s = 0; s < splits; ++s) {
        const float ms = p[s * kPart + kHeadDim];
        if (ms == -INFINITY) continue;
        const float w = expf(ms - mx);
        l = fmaf(p[s * kPart + kHeadDim + 1], w, l);
        o = fmaf(p[s * kPart + d], w, o);
    }
    const long long i = static_cast<long long>(row) * 32 * kHeadDim + head * kHeadDim + d;
    const float g = float(gate[i]);
    out[i] = B(o / l * (1.f / (1.f + expf(-g))));
}

// SwiGLU: out = silu(gate) * up in fp32, rounded once.
extern "C" __global__ void __launch_bounds__(kThreads) tf_mg_swiglu(const B* gate, const B* up, B* out, long long n) {
    const long long i = static_cast<long long>(blockIdx.x) * kThreads + threadIdx.x;
    if (i >= n) return;
    const float g = float(gate[i]);
    out[i] = B(g / (1.f + expf(-g)) * float(up[i]));
}

// The head's tanh softcap in place: cap * tanh(x / cap).
extern "C" __global__ void __launch_bounds__(kThreads) tf_mg_softcap(B* x, long long n, float cap) {
    const long long i = static_cast<long long>(blockIdx.x) * kThreads + threadIdx.x;
    if (i < n) x[i] = B(cap * tanhf(float(x[i]) / cap));
}
