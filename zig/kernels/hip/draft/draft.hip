// The DFlash2 drafter's kernels (cuda_draft*.zig's design): tap gathers, key ring, dynamic conv, block attention.

#include "ops/common.hpp"

namespace {

constexpr int kHead = 128;   // the drafter's head width (q, k, v)
constexpr int kChunk = 256;  // keys a partial block scores
constexpr int kChunks = 9;   // partials a row: a 2048-row window and a block of up to 256 rows
constexpr int kWaves = 4;    // waves a partial block, each a slice of its chunk
constexpr int kSlice = kChunk / kWaves;
constexpr int kPer = kSlice / 32;  // keys a lane scores
constexpr int kDpl = kHead / 32;   // head dims a lane accumulates
constexpr int kGroup = 8;          // query heads a partial block scores against one key head

__device__ __forceinline__ float wave_sum(float x) {
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) x += __shfl_xor(x, mask, 32);
    return x;
}

__device__ __forceinline__ float wave_max(float x) {
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) x = fmaxf(x, __shfl_xor(x, mask, 32));
    return x;
}

// q (fp32 LDS rows, one a head) dot one 16-bit key of `kind`, eight values a 16-byte load, each value loaded once.
__device__ __forceinline__ void dot16g(const float (*q)[kHead], const uint16_t* k, int kind, float (&dot)[kGroup]) {
#pragma unroll
    for (int g = 0; g < kGroup; ++g) dot[g] = 0.0f;
    for (int c = 0; c < kHead / 8; ++c) {
        const uint4 w = reinterpret_cast<const uint4*>(k)[c];
        const uint16_t* h = reinterpret_cast<const uint16_t*>(&w);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float kv = load(h, kind, i);
#pragma unroll
            for (int g = 0; g < kGroup; ++g) dot[g] = fmaf(q[g][8 * c + i], kv, dot[g]);
        }
    }
}

// q (fp32 LDS rows, one a head) dot one fp32 key, four values a 16-byte load, each value loaded once.
__device__ __forceinline__ void dot32g(const float (*q)[kHead], const float* k, float (&dot)[kGroup]) {
#pragma unroll
    for (int g = 0; g < kGroup; ++g) dot[g] = 0.0f;
    for (int c = 0; c < kHead / 4; ++c) {
        const float4 w = reinterpret_cast<const float4*>(k)[c];
        const float kv[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int g = 0; g < kGroup; ++g) dot[g] = fmaf(q[g][4 * c + i], kv[i], dot[g]);
    }
}

}  // namespace

// Rows of a window to gather, by value (a tree's kept path); n 0: rows 0, 1, 2, ... in order.
struct DraftRows {
    int n;
    int rows[64];
};

// A stream's slice of a frame: its drafter ring, and the context's first and next positions.
struct DraftSegment {
    unsigned long long ring;
    long long begin, position;
};

// Absorb pass streams: stream s owns rows [row0[s], row0[s+1]); gather reads tap ring a, ring put writes k/v rings a/b.
struct DraftPass {
    int count;
    int row0[17];
    unsigned long long a[16], b[16];
    long long start[16];
    int ring[16];
};

__device__ inline int draft_pass_seg(const DraftPass& p, int row) {
    int s = 0;
    while (s + 1 < p.count && row >= p.row0[s + 1]) ++s;
    return s;
}

extern "C" {

// Tap ring rows start + i (start + rows.rows[i]) of R rows, `words` 32-bit words each, into OUT rows 0..n. Grid (n).
__global__ void __launch_bounds__(256)
tf_draft_gather(const unsigned* ring, int R, long long start, DraftRows rows, int words, unsigned* out) {
    const long long row = start + (rows.n > 0 ? rows.rows[blockIdx.x] : static_cast<int>(blockIdx.x));
    const unsigned* src = ring + (row % R) * words;
    unsigned* dst = out + static_cast<long long>(blockIdx.x) * words;
    for (int i = threadIdx.x; i < words; i += blockDim.x) dst[i] = src[i];
}

// tf_draft_gather over a pass's streams, each its own tap ring's rows in order. Grid (rows).
__global__ void __launch_bounds__(256) tf_draft_gather_pass(const DraftPass p, int words, unsigned* out) {
    const int r = blockIdx.x;
    const int s = draft_pass_seg(p, r);
    const long long row = p.start[s] + (r - p.row0[s]);
    const unsigned* src = reinterpret_cast<const unsigned*>(p.a[s]) + (row % p.ring[s]) * words;
    unsigned* dst = out + static_cast<long long>(r) * words;
    for (int i = threadIdx.x; i < words; i += blockDim.x) dst[i] = src[i];
}

// tf_draft_ring_put over a pass's streams, each into its own layer rings. Grid (rows).
__global__ void __launch_bounds__(256)
tf_draft_ring_put_pass(const float* K, const uint16_t* V, int kind, const DraftPass p, int width, int W) {
    const int r = blockIdx.x;
    const int s = draft_pass_seg(p, r);
    const long long slot = (p.start[s] + (r - p.row0[s])) % W;
    void* RK = reinterpret_cast<void*>(p.a[s]);
    uint16_t* RV = reinterpret_cast<uint16_t*>(p.b[s]);
    for (int c = threadIdx.x; c < width; c += blockDim.x) {
        store(RK, kind, slot * width + c, K[static_cast<long long>(r) * width + c]);
        RV[slot * width + c] = V[static_cast<long long>(r) * width + c];
    }
}

// fp32 keys (stored as `kind`) and values of positions pos0 + i into a layer's rings at pos % W. Grid (rows).
__global__ void __launch_bounds__(256)
tf_draft_ring_put(const float* K, const uint16_t* V, int kind, void* RK, uint16_t* RV, int width, long long pos0, int W) {
    const long long i = blockIdx.x;
    const long long slot = (pos0 + i) % W;
    for (int c = threadIdx.x; c < width; c += blockDim.x) {
        store(RK, kind, slot * width + c, K[i * width + c]);
        RV[slot * width + c] = V[i * width + c];
    }
}

// y[t, c] = sum of (BASE[b, l, c] + DYN[t, b, l, c / group]) * x[t - l, c] over its block's lags, + RES, CUDA's steps.
__global__ void __launch_bounds__(256)
tf_draft_dyn_conv(const void* X, const void* DYN, const float* BASE, const void* RES, void* OUT, int kind, int D,
                  int group, int branch, int block_rows) {
    const int t = blockIdx.x;
    const int groups = D / group;
    for (int c = blockIdx.y * blockDim.x + threadIdx.x; c < D; c += gridDim.y * blockDim.x) {
        const int g = c / group;
        float total = 0.0f;
#pragma unroll
        for (int l = 0; l < 2; l++) {
            if (t % block_rows - l < 0) continue;
            const float x = load(X, kind, static_cast<long long>(t - l) * D + c);
            const float base = BASE[(branch * 2 + l) * D + c];
            const float dyn = load(DYN, kind, static_cast<long long>(t) * (4 * groups) + (branch * 2 + l) * groups + g);
            total = rounded(total + rounded(base * x, kind), kind);
            total = rounded(total + rounded(dyn * x, kind), kind);
        }
        if (RES != nullptr) total = rounded(total + load(RES, kind, static_cast<long long>(t) * D + c), kind);
        store(OUT, kind, static_cast<long long>(t) * D + c, total);
    }
}

// Each stream's block rows but its first (the pending token), packed in stream order. Grid (rows out).
__global__ void __launch_bounds__(256) tf_draft_mask_rows(const uint16_t* X, uint16_t* OUT, int D, int block_rows) {
    const long long row = blockIdx.x;
    const long long source = row / (block_rows - 1) * block_rows + 1 + row % (block_rows - 1);
    for (int c = threadIdx.x; c < D; c += blockDim.x) OUT[row * D + c] = X[source * D + c];
}

// 256 of row m's keys for kGroup heads of a key head, each key read once, into PM, PL, PO. Grid (rows, groups, 9).
__global__ void __launch_bounds__(128)
tf_draft_attn_partial(const float* Q, const float* KB, const uint16_t* VB, const unsigned* mask,
                      const DraftSegment* segments, int kind, int block_rows, int heads, int kv_heads, int W, int window,
                      int layer, float* PM, float* PL, float* PO) {
    __shared__ float qs[kGroup][kHead];
    __shared__ float ps[kGroup][kChunk];
    __shared__ float wm[kWaves][kGroup], wl[kWaves][kGroup];
    __shared__ float wo[kWaves][kGroup][kHead];
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    const int m = blockIdx.x, chunk = blockIdx.z;
    const int per_kv = heads / kv_heads, groups = (per_kv + kGroup - 1) / kGroup;
    const int kvh = blockIdx.y / groups, h0 = kvh * per_kv + (blockIdx.y % groups) * kGroup;
    const int ng = min(kGroup, kvh * per_kv + per_kv - h0);
    const int stream = m / block_rows, local = m % block_rows;
    const DraftSegment sg = segments[stream];
    const int width = kv_heads * kHead;
    const uint16_t* RK = reinterpret_cast<const uint16_t*>(sg.ring) + static_cast<long long>(layer) * 2 * W * width;
    const uint16_t* RV = RK + static_cast<long long>(W) * width;
    long long first = max(sg.begin, sg.position + local - window + 1);
    if (first > sg.position) first = sg.position;
    const int ring_keys = static_cast<int>(sg.position - first), keys = ring_keys + block_rows;
    auto slot_of = [&](int g) { return (static_cast<long long>(m) * heads + h0 + g) * kChunks + chunk; };
    if (chunk * kChunk >= keys) {  // past the row's keys: empty partials, which the merge skips
        if (threadIdx.x < ng) {
            PM[slot_of(threadIdx.x)] = -INFINITY;
            PL[slot_of(threadIdx.x)] = 0.0f;
        }
        return;
    }
    const unsigned seen = mask != nullptr ? mask[m] : 0u;
    const int start = chunk * kChunk + wave * kSlice, n = max(min(keys - start, kSlice), 0);  // this wave's keys
    auto visible = [&](int index) {
        return index < ring_keys || mask == nullptr || ((seen >> (index - ring_keys)) & 1u) != 0;
    };
    auto ring_row = [&](int index) { return static_cast<long long>((first + index) % W) * width + kvh * kHead; };
    auto block_row = [&](int index) {
        return (static_cast<long long>(stream * block_rows + index - ring_keys) * kv_heads + kvh) * kHead;
    };
    for (int i = threadIdx.x; i < kGroup * kHead; i += 32 * kWaves) {
        const int g = i / kHead;
        qs[g][i % kHead] = g < ng ? Q[(static_cast<long long>(m) * heads + h0 + g) * kHead + i % kHead] : 0.0f;
    }
    __syncthreads();
    float mx[kGroup], score[kGroup][kPer];
#pragma unroll
    for (int g = 0; g < kGroup; ++g) mx[g] = -INFINITY;
#pragma unroll
    for (int j = 0; j < kPer; ++j) {
        const int e = lane + 32 * j, index = start + e;
#pragma unroll
        for (int g = 0; g < kGroup; ++g) score[g][j] = -INFINITY;
        if (e >= n || !visible(index)) continue;
        float dot[kGroup];
        if (index < ring_keys) dot16g(qs, RK + ring_row(index), kind, dot);
        else dot32g(qs, KB + block_row(index), dot);
#pragma unroll
        for (int g = 0; g < kGroup; ++g) {
            score[g][j] = dot[g] * rsqrtf(static_cast<float>(kHead));
            mx[g] = fmaxf(mx[g], score[g][j]);
        }
    }
    float sum[kGroup];
#pragma unroll
    for (int g = 0; g < kGroup; ++g) {
        mx[g] = wave_max(mx[g]);
        sum[g] = 0.0f;
#pragma unroll
        for (int j = 0; j < kPer; ++j) {
            const int e = lane + 32 * j;
            const float p = e < n && visible(start + e) ? expf(score[g][j] - mx[g]) : 0.0f;
            ps[g][wave * kSlice + e] = p;
            sum[g] += p;
        }
        sum[g] = wave_sum(sum[g]);
    }
    __syncthreads();
    float o[kGroup][kDpl];
#pragma unroll
    for (int g = 0; g < kGroup; ++g)
#pragma unroll
        for (int i = 0; i < kDpl; ++i) o[g][i] = 0.0f;
    for (int e = 0; e < n; ++e) {
        const int index = start + e;
        if (!visible(index)) continue;
        const uint16_t* v = index < ring_keys ? RV + ring_row(index) : VB + block_row(index);
        const uint2 w = *reinterpret_cast<const uint2*>(v + lane * kDpl);
        const uint16_t* vh = reinterpret_cast<const uint16_t*>(&w);
        float vf[kDpl];
#pragma unroll
        for (int i = 0; i < kDpl; ++i) vf[i] = load(vh, kind, i);
#pragma unroll
        for (int g = 0; g < kGroup; ++g) {
            const float p = ps[g][wave * kSlice + e];
#pragma unroll
            for (int i = 0; i < kDpl; ++i) o[g][i] = fmaf(p, vf[i], o[g][i]);
        }
    }
#pragma unroll
    for (int g = 0; g < kGroup; ++g) {
        if (lane == 0) {
            wm[wave][g] = n > 0 ? mx[g] : -INFINITY;
            wl[wave][g] = n > 0 ? sum[g] : 0.0f;
        }
#pragma unroll
        for (int i = 0; i < kDpl; ++i) wo[wave][g][lane * kDpl + i] = o[g][i];
    }
    __syncthreads();
    for (int g = wave; g < ng; g += kWaves) {  // wave g's head: the one-head kernel's wave-0 join
        float top = -INFINITY;
#pragma unroll
        for (int w = 0; w < kWaves; ++w)
            if (wl[w][g] > 0.0f) top = fmaxf(top, wm[w][g]);
        float total = 0.0f, out[kDpl];
#pragma unroll
        for (int i = 0; i < kDpl; ++i) out[i] = 0.0f;
#pragma unroll
        for (int w = 0; w < kWaves; ++w) {
            if (wl[w][g] == 0.0f) continue;
            const float scale = expf(wm[w][g] - top);
            total = fmaf(wl[w][g], scale, total);
#pragma unroll
            for (int i = 0; i < kDpl; ++i) out[i] = fmaf(wo[w][g][lane * kDpl + i], scale, out[i]);
        }
        const long long slot = slot_of(g);
        if (lane == 0) {
            PM[slot] = total > 0.0f ? top : -INFINITY;
            PL[slot] = total;
        }
#pragma unroll
        for (int i = 0; i < kDpl; ++i) PO[slot * kHead + lane * kDpl + i] = out[i];
    }
}

// Row m's nine partials for head h merged and normalized into OUT (rows, heads, 128) of `kind`. Grid (rows, heads).
__global__ void __launch_bounds__(32)
tf_draft_attn_merge(const float* PM, const float* PL, const float* PO, int heads, int kind, void* OUT) {
    const int lane = threadIdx.x, m = blockIdx.x, h = blockIdx.y;
    const long long base = (static_cast<long long>(m) * heads + h) * kChunks;
    float mx = -INFINITY, sum = 0.0f, out[kDpl];
#pragma unroll
    for (int i = 0; i < kDpl; ++i) out[i] = 0.0f;
    for (int chunk = 0; chunk < kChunks; ++chunk) {
        const long long slot = base + chunk;
        if (PL[slot] == 0.0f) continue;
        const float next = fmaxf(mx, PM[slot]), a = expf(mx - next), b = expf(PM[slot] - next);
        sum = sum * a + PL[slot] * b;
#pragma unroll
        for (int i = 0; i < kDpl; ++i) out[i] = fmaf(b, PO[slot * kHead + lane * kDpl + i], out[i] * a);
        mx = next;
    }
    const long long at = (static_cast<long long>(m) * heads + h) * kHead + lane * kDpl;
#pragma unroll
    for (int i = 0; i < kDpl; ++i) store(OUT, kind, at + i, out[i] / sum);
}

}  // extern "C"

#include "draft_fused.hpp"
#include "draft_attn12.hpp"
