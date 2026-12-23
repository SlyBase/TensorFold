// gfx12 BF16 WMMA partial for DFlash2 drafter block attention (block_rows == 16, gqa == 4, kind == 2).

#include "common/arch.hpp"
#include "ops/common.hpp"

struct DraftSegment {
    unsigned long long ring;
    long long begin, position;
};

namespace {

constexpr int kHead = 128;
constexpr int kChunk = 256;
constexpr int kChunks = 9;
constexpr int kKTile = 32;
constexpr int kStride16 = kHead + 8;  // 136 uint16 (16-byte aligned; 4-way spread on uint4 LDS reads)
constexpr int kStrideV = kKTile + 8;  // 40 uint16 = 20 banks: zero bank conflicts on uint4 V^T WMMA reads

__device__ __forceinline__ uint32_t pack2(float a, float b) {
    return static_cast<uint32_t>(float_to_bf16(a)) | (static_cast<uint32_t>(float_to_bf16(b)) << 16);
}

__device__ __forceinline__ uint4 pack8_f4(float4 a, float4 b) {
    return make_uint4(pack2(a.x, a.y), pack2(a.z, a.w), pack2(b.x, b.y), pack2(b.z, b.w));
}

__device__ __forceinline__ float unpack_u4(uint4 u, int idx) {
    const uint32_t w = (idx < 2) ? u.x : (idx < 4) ? u.y : (idx < 6) ? u.z : u.w;
    return bf16_to_float(static_cast<uint16_t>((idx & 1) ? (w >> 16) : (w & 0xffffu)));
}

}  // namespace

extern "C" {

// 4 waves = 4 GQA heads of one (stream, kv_head) over a 256-key chunk; grid (streams, kv_heads, 9).
__global__ void __launch_bounds__(128, 3)
tf_draft_attn_partial_wmma(const float* __restrict__ Q, const float* __restrict__ KB, const uint16_t* __restrict__ VB,
                           const unsigned* __restrict__ mask, const DraftSegment* __restrict__ segments, int kind,
                           int block_rows, int heads, int kv_heads, int W, int window, int layer,
                           float* __restrict__ PM, float* __restrict__ PL, float* __restrict__ PO) {
#if TF_DEVICE_WMMA_GFX12
    typedef __bf16 d_bf16x8 __attribute__((ext_vector_type(8)));
    typedef float d_f32x8 __attribute__((ext_vector_type(8)));
    union SharedKV {
        uint16_t sk[kKTile][kStride16];
        uint16_t sv[kHead][kStrideV];
    };
    __shared__ alignas(16) SharedKV sh;
    __shared__ int v_bad;
    (void)kind;
    (void)block_rows;

    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const int c16 = lane & 15, h = lane >> 4;
    const int stream = blockIdx.x, kvh = blockIdx.y, chunk = blockIdx.z;
    const int head_id = kvh * 4 + wave;
    const int m_q = stream * 16 + c16;
    const DraftSegment sg = segments[stream];
    const int width = kv_heads * kHead;
    const uint16_t* __restrict__ RK =
        reinterpret_cast<const uint16_t*>(sg.ring) + static_cast<long long>(layer) * 2 * W * width;
    const uint16_t* __restrict__ RV = RK + static_cast<long long>(W) * width;

    long long first_min = max(sg.begin, sg.position - window + 1);
    if (first_min > sg.position) first_min = sg.position;
    const int ring_total = static_cast<int>(sg.position - first_min);
    const int total_keys = ring_total + 16;
    const int chunk_start = chunk * kChunk;
    const int chunk_n = max(min(total_keys - chunk_start, kChunk), 0);
    const long long slot = (static_cast<long long>(m_q) * heads + head_id) * kChunks + chunk;
    if (chunk_n == 0) {
        if (h == 0) {
            PM[slot] = -INFINITY;
            PL[slot] = 0.0f;
        }
        return;
    }

    long long fl = max(sg.begin, sg.position + c16 - window + 1);
    if (fl > sg.position) fl = sg.position;
    const int q_skip = static_cast<int>(fl - first_min);
    const unsigned q_seen = mask != nullptr ? mask[m_q] : 0u;
    const float* qrow = Q + (static_cast<long long>(m_q) * heads + head_id) * kHead;

    d_bf16x8 q_reg[8];
#pragma unroll
    for (int ds = 0; ds < 8; ++ds) {
        const float4 qa = *reinterpret_cast<const float4*>(qrow + ds * 16 + h * 8);
        const float4 qb = *reinterpret_cast<const float4*>(qrow + ds * 16 + h * 8 + 4);
        q_reg[ds] = __builtin_bit_cast(d_bf16x8, pack8_f4(qa, qb));
    }

    d_f32x8 acc_o[8];
#pragma unroll
    for (int do_t = 0; do_t < 8; ++do_t) acc_o[do_t] = d_f32x8{0, 0, 0, 0, 0, 0, 0, 0};
    float mx = -INFINITY, sum = 0.0f;
    const float inv_sqrt_d = rsqrtf(static_cast<float>(kHead));
    const int st_k = tid >> 4, st_c16 = (tid & 15) * 8;

    for (int t0 = 0; t0 < chunk_n; t0 += kKTile) {
        const int tn = min(kKTile, chunk_n - t0), t_base = chunk_start + t0;
#pragma unroll
        for (int kk = 0; kk < kKTile; kk += 8) {
            const int k = kk + st_k;
            uint4 kv = make_uint4(0, 0, 0, 0);
            if (k < tn) {
                const int idx = t_base + k;
                if (idx < ring_total) {
                    kv = *reinterpret_cast<const uint4*>(
                        RK + static_cast<long long>((first_min + idx) % W) * width + kvh * kHead + st_c16);
                } else {
                    const float* kp =
                        KB + (static_cast<long long>(stream * 16 + idx - ring_total) * kv_heads + kvh) * kHead + st_c16;
                    kv = pack8_f4(*reinterpret_cast<const float4*>(kp), *reinterpret_cast<const float4*>(kp + 4));
                }
            }
            *reinterpret_cast<uint4*>(&sh.sk[k][st_c16]) = kv;
        }
        __syncthreads();

        d_f32x8 s0 = {0, 0, 0, 0, 0, 0, 0, 0}, s1 = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
        for (int ds = 0; ds < 8; ++ds) {
            const d_bf16x8 ka0 =
                __builtin_bit_cast(d_bf16x8, *reinterpret_cast<const uint4*>(&sh.sk[c16][ds * 16 + h * 8]));
            const d_bf16x8 ka1 =
                __builtin_bit_cast(d_bf16x8, *reinterpret_cast<const uint4*>(&sh.sk[16 + c16][ds * 16 + h * 8]));
            s0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(ka0, q_reg[ds], s0);
            s1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(ka1, q_reg[ds], s1);
        }

        float local_mx = -INFINITY;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int k0 = h * 8 + e, idx0 = t_base + k0;
            const bool v0 =
                k0 < tn && (idx0 < ring_total ? (idx0 >= q_skip) : (!mask || ((q_seen >> (idx0 - ring_total)) & 1u)));
            s0[e] = v0 ? s0[e] * inv_sqrt_d : -INFINITY;
            local_mx = fmaxf(local_mx, s0[e]);
            const int k1 = 16 + h * 8 + e, idx1 = t_base + k1;
            const bool v1 =
                k1 < tn && (idx1 < ring_total ? (idx1 >= q_skip) : (!mask || ((q_seen >> (idx1 - ring_total)) & 1u)));
            s1[e] = v1 ? s1[e] * inv_sqrt_d : -INFINITY;
            local_mx = fmaxf(local_mx, s1[e]);
        }
        const float tmx = fmaxf(local_mx, __shfl_xor(local_mx, 16, 32));
        const bool tile_has = tmx > -INFINITY;
        uint4 pb0_u = make_uint4(0, 0, 0, 0), pb1_u = make_uint4(0, 0, 0, 0);
        if (tile_has) {
            const float new_mx = fmaxf(mx, tmx);
            const float alpha = mx > -INFINITY ? expf(mx - new_mx) : 0.0f;
            auto ex = [&](float s) { return s > -INFINITY ? expf(s - new_mx) : 0.0f; };
            pb0_u = make_uint4(pack2(ex(s0[0]), ex(s0[1])), pack2(ex(s0[2]), ex(s0[3])),
                               pack2(ex(s0[4]), ex(s0[5])), pack2(ex(s0[6]), ex(s0[7])));
            pb1_u = make_uint4(pack2(ex(s1[0]), ex(s1[1])), pack2(ex(s1[2]), ex(s1[3])),
                               pack2(ex(s1[4]), ex(s1[5])), pack2(ex(s1[6]), ex(s1[7])));
            float local_sum = 0.0f;
#pragma unroll
            for (int e = 0; e < 8; ++e) local_sum += unpack_u4(pb0_u, e) + unpack_u4(pb1_u, e);
            sum = fmaf(sum, alpha, local_sum + __shfl_xor(local_sum, 16, 32));
#pragma unroll
            for (int do_t = 0; do_t < 8; ++do_t)
#pragma unroll
                for (int e = 0; e < 8; ++e) acc_o[do_t][e] *= alpha;
            mx = new_mx;
        }

        if (tid == 0) v_bad = 0;
        __syncthreads();
        int local_bad = 0;
#pragma unroll
        for (int kk = 0; kk < kKTile; kk += 8) {
            const int k = kk + st_k;
            uint4 v4 = make_uint4(0, 0, 0, 0);
            if (k < tn) {
                const int idx = t_base + k;
                const uint16_t* vsrc =
                    idx < ring_total
                        ? (RV + static_cast<long long>((first_min + idx) % W) * width + kvh * kHead + st_c16)
                        : (VB + (static_cast<long long>(stream * 16 + idx - ring_total) * kv_heads + kvh) * kHead +
                           st_c16);
                v4 = *reinterpret_cast<const uint4*>(vsrc);
            }
            const uint32_t w0 = v4.x, w1 = v4.y, w2 = v4.z, w3 = v4.w;
            const uint16_t h0 = w0 & 0xffffu, h1 = w0 >> 16, h2 = w1 & 0xffffu, h3 = w1 >> 16;
            const uint16_t h4 = w2 & 0xffffu, h5 = w2 >> 16, h6 = w3 & 0xffffu, h7 = w3 >> 16;
            local_bad |= ((h0 & 0x7f80u) == 0x7f80u) | ((h1 & 0x7f80u) == 0x7f80u) |
                         ((h2 & 0x7f80u) == 0x7f80u) | ((h3 & 0x7f80u) == 0x7f80u) |
                         ((h4 & 0x7f80u) == 0x7f80u) | ((h5 & 0x7f80u) == 0x7f80u) |
                         ((h6 & 0x7f80u) == 0x7f80u) | ((h7 & 0x7f80u) == 0x7f80u);
            sh.sv[st_c16 + 0][k] = h0;
            sh.sv[st_c16 + 1][k] = h1;
            sh.sv[st_c16 + 2][k] = h2;
            sh.sv[st_c16 + 3][k] = h3;
            sh.sv[st_c16 + 4][k] = h4;
            sh.sv[st_c16 + 5][k] = h5;
            sh.sv[st_c16 + 6][k] = h6;
            sh.sv[st_c16 + 7][k] = h7;
        }
        if (local_bad) v_bad = 1;
        __syncthreads();

        if (!v_bad) {
            if (__any(tile_has)) {
                const d_bf16x8 pb0 = __builtin_bit_cast(d_bf16x8, pb0_u);
                const d_bf16x8 pb1 = __builtin_bit_cast(d_bf16x8, pb1_u);
#pragma unroll
                for (int do_t = 0; do_t < 8; ++do_t) {
                    const d_bf16x8 va0 =
                        __builtin_bit_cast(d_bf16x8, *reinterpret_cast<const uint4*>(&sh.sv[do_t * 16 + c16][h * 8]));
                    const d_bf16x8 va1 = __builtin_bit_cast(
                        d_bf16x8, *reinterpret_cast<const uint4*>(&sh.sv[do_t * 16 + c16][16 + h * 8]));
                    acc_o[do_t] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(va0, pb0, acc_o[do_t]);
                    acc_o[do_t] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(va1, pb1, acc_o[do_t]);
                }
            }
        } else {
#pragma unroll 1
            for (int kt = 0; kt < 2; ++kt) {
                const uint4 pbu = (kt == 0) ? pb0_u : pb1_u;
#pragma unroll 1
                for (int hk = 0; hk < 2; ++hk) {
#pragma unroll 1
                    for (int e = 0; e < 8; ++e) {
                        const int k = kt * 16 + hk * 8 + e;
                        const float pm = unpack_u4(pbu, e);
                        const float pm_other = __shfl_xor(pm, 16, 32);
                        const float p = (hk == h) ? pm : pm_other;
                        if (p == 0.0f) continue;
#pragma unroll
                        for (int do_t = 0; do_t < 8; ++do_t) {
                            const int d0 = do_t * 16 + h * 8;
                            acc_o[do_t][0] = fmaf(p, bf16_to_float(sh.sv[d0 + 0][k]), acc_o[do_t][0]);
                            acc_o[do_t][1] = fmaf(p, bf16_to_float(sh.sv[d0 + 1][k]), acc_o[do_t][1]);
                            acc_o[do_t][2] = fmaf(p, bf16_to_float(sh.sv[d0 + 2][k]), acc_o[do_t][2]);
                            acc_o[do_t][3] = fmaf(p, bf16_to_float(sh.sv[d0 + 3][k]), acc_o[do_t][3]);
                            acc_o[do_t][4] = fmaf(p, bf16_to_float(sh.sv[d0 + 4][k]), acc_o[do_t][4]);
                            acc_o[do_t][5] = fmaf(p, bf16_to_float(sh.sv[d0 + 5][k]), acc_o[do_t][5]);
                            acc_o[do_t][6] = fmaf(p, bf16_to_float(sh.sv[d0 + 6][k]), acc_o[do_t][6]);
                            acc_o[do_t][7] = fmaf(p, bf16_to_float(sh.sv[d0 + 7][k]), acc_o[do_t][7]);
                        }
                    }
                }
            }
        }
        if (t0 + kKTile < chunk_n) __syncthreads();
    }

    if (h == 0) {
        PM[slot] = sum > 0.0f ? mx : -INFINITY;
        PL[slot] = sum;
    }
    float* po_dst = PO + slot * kHead;
#pragma unroll
    for (int do_t = 0; do_t < 8; ++do_t) {
        const int d0 = do_t * 16 + h * 8;
        *reinterpret_cast<float4*>(po_dst + d0 + 0) =
            make_float4(acc_o[do_t][0], acc_o[do_t][1], acc_o[do_t][2], acc_o[do_t][3]);
        *reinterpret_cast<float4*>(po_dst + d0 + 4) =
            make_float4(acc_o[do_t][4], acc_o[do_t][5], acc_o[do_t][6], acc_o[do_t][7]);
    }
#else
    (void)Q; (void)KB; (void)VB; (void)mask; (void)segments; (void)kind; (void)block_rows;
    (void)heads; (void)kv_heads; (void)W; (void)window; (void)layer; (void)PM; (void)PL; (void)PO;
#endif
}

}  // extern "C"
