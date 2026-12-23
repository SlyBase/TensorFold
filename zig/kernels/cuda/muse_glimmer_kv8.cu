// Muse Glimmer 1.5 global NoPE i8_wht & fp8_wht KV cache kernels: QK-norm+WHT+KV write, prefill GQA, decode.

#include "muse_glimmer_kv8_fp8.cuh"

// Fused NoPE QK-norm + WHT-128 + paged INT8 K/V cache write (4 warps/block, 1 warp/head, 0 smem).
extern "C" __global__ void __launch_bounds__(128) tf_mg_qk_kv_i8_wht(const tf_qk::QkSrc in, const tf_qk::QkW nw,
                                                                     const tf_mg_kv8::AttnSegsI8 sg,
                                                                     __nv_bfloat16* __restrict__ q_out,
                                                                     long long q_out_ld, int h, int hk, float eps) {
#if __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;\n" ::: "memory");
    asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
#endif
    using namespace tf_mg_kv8;
    const int lane = threadIdx.x & 31;
    const int rq = blockIdx.x;
    const int hd = static_cast<int>(blockIdx.y) * 4 + (threadIdx.x >> 5);
    if (hd >= h + 2 * hk) return;
    const __nv_bfloat16* src = tf_qk::head_src(in, rq, hd, h, hk);
    const uint2 raw = *reinterpret_cast<const uint2*>(src + 4 * lane);
    const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
    const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
    float v[4] = {f0.x, f0.y, f1.x, f1.y};

    if (hd < h + hk && nw.q != nullptr) {
        const bool is_k = hd >= h;
        float w[4];
#pragma unroll
        for (int e = 0; e < 4; ++e) w[e] = tf_qk::wv(nw, is_k, 4 * lane + e);
        float part = __fadd_rn(__fadd_rn(__fmul_rn(v[0], v[0]), __fmul_rn(v[1], v[1])),
                               __fadd_rn(__fmul_rn(v[2], v[2]), __fmul_rn(v[3], v[3])));
#pragma unroll
        for (int m = 16; m > 0; m >>= 1) part = __fadd_rn(part, __shfl_xor_sync(0xffffffffu, part, m));
        const float rstd = tf_common::rms_scale(part, D, eps);
#pragma unroll
        for (int e = 0; e < 4; ++e) v[e] = __fmul_rn(__fmul_rn(v[e], rstd), w[e]);
    }

    wht128_warp4(v, lane);

    if (hd < h) {
        const uint2 out2 = make_uint2(tf_prefill_attention::pack(v[0], v[1]), tf_prefill_attention::pack(v[2], v[3]));
        *reinterpret_cast<uint2*>(q_out + static_cast<int64_t>(rq) * q_out_ld + hd * D + 4 * lane) = out2;
        return;
    }

    float sc = 0.0f;
    const uint32_t packed = quant4_i8(v, sc);
    const int k = seg_of(sg, rq);
    const int pos = sg.META[k][0] + (rq - sg.ROW0[k]);
    const int64_t pg = sg.PT[k] ? static_cast<int64_t>(sg.PT[k][pos / PAGE]) : static_cast<int64_t>(pos / PAGE);
    const int64_t page_off = pg * sg.PS;
    const int into = pos % PAGE;
    const bool is_v = hd >= h + hk;
    const int kh = is_v ? (hd - h - hk) : (hd - h);
    int8_t* dst_c = reinterpret_cast<int8_t*>(reinterpret_cast<char*>(is_v ? sg.VC[k] : sg.KC[k]) + page_off) +
                    (static_cast<int64_t>(into) * hk + kh) * D;
    *reinterpret_cast<uint32_t*>(dst_c + 4 * lane) = packed;
    if (lane == 0) {
        float* dst_s = reinterpret_cast<float*>(reinterpret_cast<char*>(is_v ? sg.VS[k] : sg.KS[k]) + page_off) +
                       static_cast<int64_t>(into) * hk + kh;
        *dst_s = sc;
    }
}

// Prefill GQA attention over paged i8_wht KV caches with in-register inverse WHT-128 epilogue.
extern "C" __global__ void __launch_bounds__(128, 2)
tf_mg_pattn_gqa_128_i8_wht(const __nv_bfloat16* __restrict__ q, const int8_t* __restrict__ kc,
                           const int8_t* __restrict__ vc, const float* __restrict__ ks, const float* __restrict__ vs,
                           __nv_bfloat16* __restrict__ out, int p0, int W, int H, int HK, int G, float scale,
                           const int* __restrict__ PT, long long PS) {
    tf_mg_kv8::gqa_rows_i8_wht<false>(q, kc, vc, ks, vs, out, p0, W, H, HK, G, scale, PT, PS);
}

// Prefill GQA attention over paged i8_wht KV caches with inverse WHT-128 and fused output sigmoid gate.
extern "C" __global__ void __launch_bounds__(128, 2)
tf_mg_pattn_gqa_128_i8_wht_gate(const __nv_bfloat16* __restrict__ q, const int8_t* __restrict__ kc,
                                const int8_t* __restrict__ vc, const float* __restrict__ ks,
                                const float* __restrict__ vs, const __nv_bfloat16* __restrict__ gate, int gate_ld,
                                __nv_bfloat16* __restrict__ out, int p0, int W, int H, int HK, int G, float scale,
                                const int* __restrict__ PT, long long PS) {
    tf_mg_kv8::gqa_rows_i8_wht<true>(q, kc, vc, ks, vs, out, p0, W, H, HK, G, scale, PT, PS, gate, gate_ld);
}

// Decode/verify split-K attention chunk kernel over paged i8_wht KV caches (28.75 KiB smem).
extern "C" __global__ void __launch_bounds__(256)
tf_mg_attn_chunk_segs_i8(const tf_mg_kv8::AttnSegsI8 sg, const __nv_bfloat16* __restrict__ QKV,
                         float* __restrict__ PO, float* __restrict__ PM, float* __restrict__ PL, int NQKV, int H,
                         int HK, int G, int CH, int NCH, float scale) {
    using namespace tf_mg_kv8;
    __shared__ __align__(16) float qs[GMAX][D];
    __shared__ __align__(16) uint32_t kw[TILE][33];
    __shared__ __align__(16) uint32_t vw[TILE][32];
    __shared__ float ks_s[TILE];
    __shared__ float vs_s[TILE];
    __shared__ float ps[GMAX][TILE];

    const int rq = blockIdx.x, k = seg_of(sg, rq), r = rq - sg.ROW0[k], hk = blockIdx.y, t = threadIdx.x;
    const int limit = sg.META[k][0] + r + 1;
    if (static_cast<int>(blockIdx.z) * CH >= limit) return;

    const int g = t / 16, jj = t % 16;
    const int key = t % TILE, quad = t / TILE;
    for (int i = t; i < GMAX * D; i += 256) {
        const int gg = i / D, d = i % D;
        qs[gg][d] = gg < G ? bf(QKV[static_cast<int64_t>(rq) * NQKV + (hk * G + gg) * D + d]) : 0.0f;
    }

    for (int c = blockIdx.z; c * CH < limit; c += gridDim.z) {
        float m = -INFINITY, den = 0.0f, o[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        const int64_t pg = sg.PT[k] ? static_cast<int64_t>(sg.PT[k][c]) : static_cast<int64_t>(c);
        const int64_t page_off = pg * sg.PS;
        const int8_t* kc_pg = reinterpret_cast<const int8_t*>(reinterpret_cast<const char*>(sg.KC[k]) + page_off);
        const int8_t* vc_pg = reinterpret_cast<const int8_t*>(reinterpret_cast<const char*>(sg.VC[k]) + page_off);
        const float* ks_pg = reinterpret_cast<const float*>(reinterpret_cast<const char*>(sg.KS[k]) + page_off);
        const float* vs_pg = reinterpret_cast<const float*>(reinterpret_cast<const char*>(sg.VS[k]) + page_off);

        for (int key0 = c * CH; key0 < (c + 1) * CH && key0 < limit; key0 += TILE) {
            const int into0 = key0 - c * CH;
            __syncthreads();
#pragma unroll
            for (int iter = 0; iter < 2; ++iter) {
                const int i = t + iter * 256, j = i / 8, u = i % 8;
                const bool in = key0 + j < limit;
                const int64_t at = (static_cast<int64_t>(into0 + j) * HK + hk) * D;
                const uint4 k4 = in ? reinterpret_cast<const uint4*>(kc_pg + at)[u] : make_uint4(0u, 0u, 0u, 0u);
                const uint4 v4 = in ? reinterpret_cast<const uint4*>(vc_pg + at)[u] : make_uint4(0u, 0u, 0u, 0u);
                kw[j][4 * u + 0] = k4.x;
                kw[j][4 * u + 1] = k4.y;
                kw[j][4 * u + 2] = k4.z;
                kw[j][4 * u + 3] = k4.w;
                vw[j][4 * u + 0] = v4.x;
                vw[j][4 * u + 1] = v4.y;
                vw[j][4 * u + 2] = v4.z;
                vw[j][4 * u + 3] = v4.w;
            }
            if (t < TILE) {
                ks_s[t] = key0 + t < limit ? ks_pg[static_cast<int64_t>(into0 + t) * HK + hk] : 0.0f;
            } else if (t < 2 * TILE) {
                const int j = t - TILE;
                vs_s[j] = key0 + j < limit ? vs_pg[static_cast<int64_t>(into0 + j) * HK + hk] : 0.0f;
            }
            __syncthreads();

            float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll 4
            for (int w = 0; w < 32; ++w) {
                const uint32_t pk = kw[key][w];
                const float k0 = static_cast<float>(static_cast<int8_t>(pk & 0xffu));
                const float k1 = static_cast<float>(static_cast<int8_t>((pk >> 8) & 0xffu));
                const float k2 = static_cast<float>(static_cast<int8_t>((pk >> 16) & 0xffu));
                const float k3 = static_cast<float>(static_cast<int8_t>(pk >> 24));
#pragma unroll
                for (int h = 0; h < 4; ++h) {
                    const float4 q = *reinterpret_cast<const float4*>(&qs[4 * quad + h][4 * w]);
                    acc[h] = __fmaf_rn(q.x, k0, acc[h]);
                    acc[h] = __fmaf_rn(q.y, k1, acc[h]);
                    acc[h] = __fmaf_rn(q.z, k2, acc[h]);
                    acc[h] = __fmaf_rn(q.w, k3, acc[h]);
                }
            }
            const float ksc = __fmul_rn(ks_s[key], scale);
#pragma unroll
            for (int h = 0; h < 4; ++h) ps[4 * quad + h][key] = key0 + key < limit ? __fmul_rn(acc[h], ksc) : -INFINITY;
            __syncthreads();

            float sc[4];
#pragma unroll
            for (int u = 0; u < 4; ++u) sc[u] = ps[g][jj + 16 * u];
            const float tile_m = half_max_nan(fmax_nan(fmax_nan(sc[0], sc[1]), fmax_nan(sc[2], sc[3])));
            const bool active = tile_m != -INFINITY;
            const float next = active ? fmax_nan(m, tile_m) : m;
            const float alpha = active ? (m == -INFINITY ? 0.0f : tf_exp(__fsub_rn(m, next))) : 1.0f;
            float local = 0.0f;
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const int col = jj + 16 * u;
                const bool valid = active && key0 + col < limit;
                const float p = valid ? tf_exp(__fsub_rn(sc[u], next)) : 0.0f;
                ps[g][col] = valid ? __fmul_rn(p, vs_s[col]) : 0.0f;
                local = __fadd_rn(local, p);
            }
            den = __fmaf_rn(den, alpha, half_sum(local));
            m = next;
            __syncthreads();

            float pv[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            for (int j = 0; j < TILE; ++j) {
                const float p = ps[g][j];
                const uint2 v = *reinterpret_cast<const uint2*>(&vw[j][2 * jj]);
                const uint32_t vv[2] = {v.x, v.y};
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    pv[4 * e + 0] = __fmaf_rn(p, static_cast<float>(static_cast<int8_t>(vv[e] & 0xffu)), pv[4 * e + 0]);
                    pv[4 * e + 1] = __fmaf_rn(p, static_cast<float>(static_cast<int8_t>((vv[e] >> 8) & 0xffu)), pv[4 * e + 1]);
                    pv[4 * e + 2] = __fmaf_rn(p, static_cast<float>(static_cast<int8_t>((vv[e] >> 16) & 0xffu)), pv[4 * e + 2]);
                    pv[4 * e + 3] = __fmaf_rn(p, static_cast<float>(static_cast<int8_t>(vv[e] >> 24)), pv[4 * e + 3]);
                }
            }
#pragma unroll
            for (int e = 0; e < 8; ++e) o[e] = __fmaf_rn(o[e], alpha, pv[e]);
        }

        if (g >= G) continue;
        const int64_t base = (static_cast<int64_t>(rq) * NCH + c) * H + hk * G + g;
        float4* out = reinterpret_cast<float4*>(PO + base * D + 8 * jj);
        out[0] = make_float4(o[0], o[1], o[2], o[3]);
        out[1] = make_float4(o[4], o[5], o[6], o[7]);
        if (jj == 0) {
            PM[base] = m;
            PL[base] = den;
        }
    }
}

// Decode/verify split-K merge + in-half-warp inverse WHT-128 to bf16 output (0 smem).
extern "C" __global__ void __launch_bounds__(256)
tf_mg_attn_merge_segs_wht(const tf_mg_kv8::AttnSegsI8 sg, const float* __restrict__ PO, const float* __restrict__ PM,
                          const float* __restrict__ PL, __nv_bfloat16* __restrict__ OUT, int H, int HK, int G, int CH,
                          int NCH) {
    using namespace tf_mg_kv8;
    const int rq = blockIdx.x, k = seg_of(sg, rq), r = rq - sg.ROW0[k], hk = blockIdx.y, t = threadIdx.x;
    const int g = t / 16, jj = t % 16, head = hk * G + g;
    const int limit = sg.META[k][0] + r + 1, nch = (limit + CH - 1) / CH;
    float m = -INFINITY, den = 0.0f, o[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    if (g < G) {
        for (int c = 0; c < nch; ++c) {
            const int64_t base = (static_cast<int64_t>(rq) * NCH + c) * H + head;
            const float cm = PM[base], cl = PL[base];
            const bool active = !(cl <= 0.0f);
            const float next = active ? fmax_nan(m, cm) : m;
            const float a = active ? (m == -INFINITY ? 0.0f : tf_exp(__fsub_rn(m, next))) : 1.0f;
            const float b = active ? tf_exp(__fsub_rn(cm, next)) : 0.0f;
            const float4* po = reinterpret_cast<const float4*>(PO + base * D + 8 * jj);
            const float4 p0 = po[0], p1 = po[1];
            const float co[8] = {p0.x, p0.y, p0.z, p0.w, p1.x, p1.y, p1.z, p1.w};
#pragma unroll
            for (int e = 0; e < 8; ++e) o[e] = __fmaf_rn(o[e], a, __fmul_rn(co[e], b));
            den = __fmaf_rn(den, a, __fmul_rn(cl, b));
            m = next;
        }
#pragma unroll
        for (int e = 0; e < 8; ++e) o[e] = __fdiv_rn(o[e], den);
    }
    wht128_half8(o, jj);
    if (g < G) {
        const uint4 out4 = make_uint4(tf_prefill_attention::pack(o[0], o[1]), tf_prefill_attention::pack(o[2], o[3]),
                                      tf_prefill_attention::pack(o[4], o[5]), tf_prefill_attention::pack(o[6], o[7]));
        *reinterpret_cast<uint4*>(OUT + (static_cast<int64_t>(rq) * H + head) * D + 8 * jj) = out4;
    }
}

// Fused NoPE QK-norm + WHT-128 + paged FP8 E4M3 K/V cache write (4 warps/block, 1 warp/head, 0 smem, sm_89+).
extern "C" __global__ void __launch_bounds__(128)
tf_mg_qk_kv_fp8_wht(const tf_qk::QkSrc in, const tf_qk::QkW nw, const tf_mg_kv8::AttnSegsI8 sg,
                    __nv_bfloat16* __restrict__ q_out, long long q_out_ld, int h, int hk, float eps) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
#if __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;\n" ::: "memory");
    asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
#endif
    using namespace tf_mg_kv8;
    const int lane = threadIdx.x & 31;
    const int rq = blockIdx.x;
    const int hd = static_cast<int>(blockIdx.y) * 4 + (threadIdx.x >> 5);
    if (hd >= h + 2 * hk) return;
    const __nv_bfloat16* src = tf_qk::head_src(in, rq, hd, h, hk);
    const uint2 raw = *reinterpret_cast<const uint2*>(src + 4 * lane);
    const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
    const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
    float v[4] = {f0.x, f0.y, f1.x, f1.y};

    if (hd < h + hk && nw.q != nullptr) {
        const bool is_k = hd >= h;
        float w[4];
#pragma unroll
        for (int e = 0; e < 4; ++e) w[e] = tf_qk::wv(nw, is_k, 4 * lane + e);
        float part = __fadd_rn(__fadd_rn(__fmul_rn(v[0], v[0]), __fmul_rn(v[1], v[1])),
                               __fadd_rn(__fmul_rn(v[2], v[2]), __fmul_rn(v[3], v[3])));
#pragma unroll
        for (int m = 16; m > 0; m >>= 1) part = __fadd_rn(part, __shfl_xor_sync(0xffffffffu, part, m));
        const float rstd = tf_common::rms_scale(part, D, eps);
#pragma unroll
        for (int e = 0; e < 4; ++e) v[e] = __fmul_rn(__fmul_rn(v[e], rstd), w[e]);
    }

    wht128_warp4(v, lane);

    if (hd < h) {
        const uint2 out2 = make_uint2(tf_prefill_attention::pack(v[0], v[1]), tf_prefill_attention::pack(v[2], v[3]));
        *reinterpret_cast<uint2*>(q_out + static_cast<int64_t>(rq) * q_out_ld + hd * D + 4 * lane) = out2;
        return;
    }

    const uint32_t packed = pack_e4m3_4_nan_safe(v[0], v[1], v[2], v[3]);
    const int k = seg_of(sg, rq);
    const int pos = sg.META[k][0] + (rq - sg.ROW0[k]);
    const int64_t pg = sg.PT[k] ? static_cast<int64_t>(sg.PT[k][pos / PAGE]) : static_cast<int64_t>(pos / PAGE);
    const int64_t page_off = pg * sg.PS;
    const int into = pos % PAGE;
    const bool is_v = hd >= h + hk;
    const int kh = is_v ? (hd - h - hk) : (hd - h);
    uint8_t* dst_c = reinterpret_cast<uint8_t*>(reinterpret_cast<char*>(is_v ? sg.VC[k] : sg.KC[k]) + page_off) +
                     (static_cast<int64_t>(into) * hk + kh) * D;
    *reinterpret_cast<uint32_t*>(dst_c + 4 * lane) = packed;
#else
    (void)in;
    (void)nw;
    (void)sg;
    (void)q_out;
    (void)q_out_ld;
    (void)h;
    (void)hk;
    (void)eps;
    __trap();
#endif
}

// Prefill GQA attention over paged fp8_wht KV caches with in-register inverse WHT-128 epilogue (sm_89+).
extern "C" __global__ void __launch_bounds__(256, 1)
tf_mg_pattn_gqa_128_fp8_wht(const __nv_bfloat16* __restrict__ q, const uint8_t* __restrict__ kc,
                            const uint8_t* __restrict__ vc, __nv_bfloat16* __restrict__ out, int p0, int W, int H,
                            int HK, int G, float scale, const int* __restrict__ PT, long long PS) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    tf_mg_kv8::gqa_rows_fp8_wht<false>(q, kc, vc, out, p0, W, H, HK, G, scale, PT, PS);
#else
    (void)q;
    (void)kc;
    (void)vc;
    (void)out;
    (void)p0;
    (void)W;
    (void)H;
    (void)HK;
    (void)G;
    (void)scale;
    (void)PT;
    (void)PS;
    __trap();
#endif
}

// Prefill GQA attention over paged fp8_wht KV caches with inverse WHT-128 and fused output sigmoid gate (sm_89+).
extern "C" __global__ void __launch_bounds__(256, 1)
tf_mg_pattn_gqa_128_fp8_wht_gate(const __nv_bfloat16* __restrict__ q, const uint8_t* __restrict__ kc,
                                 const uint8_t* __restrict__ vc, const __nv_bfloat16* __restrict__ gate, int gate_ld,
                                 __nv_bfloat16* __restrict__ out, int p0, int W, int H, int HK, int G, float scale,
                                 const int* __restrict__ PT, long long PS) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    tf_mg_kv8::gqa_rows_fp8_wht<true>(q, kc, vc, out, p0, W, H, HK, G, scale, PT, PS, gate, gate_ld);
#else
    (void)q;
    (void)kc;
    (void)vc;
    (void)gate;
    (void)gate_ld;
    (void)out;
    (void)p0;
    (void)W;
    (void)H;
    (void)HK;
    (void)G;
    (void)scale;
    (void)PT;
    (void)PS;
    __trap();
#endif
}

// Decode/verify split-K attention chunk kernel over paged fp8_wht KV caches (sm_89+, reuses merge_segs_wht).
extern "C" __global__ void __launch_bounds__(256)
tf_mg_attn_chunk_segs_fp8(const tf_mg_kv8::AttnSegsI8 sg, const __nv_bfloat16* __restrict__ QKV,
                          float* __restrict__ PO, float* __restrict__ PM, float* __restrict__ PL, int NQKV, int H,
                          int HK, int G, int CH, int NCH, float scale) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    using namespace tf_mg_kv8;
    __shared__ __align__(16) float qs[GMAX][D];
    __shared__ __align__(16) uint32_t kw[TILE][33];
    __shared__ __align__(16) uint32_t vw[TILE][32];
    __shared__ float ps[GMAX][TILE];

    const int rq = blockIdx.x, k = seg_of(sg, rq), r = rq - sg.ROW0[k], hk = blockIdx.y, t = threadIdx.x;
    const int limit = sg.META[k][0] + r + 1;
    if (static_cast<int>(blockIdx.z) * CH >= limit) return;

    const int g = t / 16, jj = t % 16;
    const int key = t % TILE, quad = t / TILE;
    for (int i = t; i < GMAX * D; i += 256) {
        const int gg = i / D, d = i % D;
        qs[gg][d] = gg < G ? bf(QKV[static_cast<int64_t>(rq) * NQKV + (hk * G + gg) * D + d]) : 0.0f;
    }

    for (int c = blockIdx.z; c * CH < limit; c += gridDim.z) {
        float m = -INFINITY, den = 0.0f, o[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        const int64_t pg = sg.PT[k] ? static_cast<int64_t>(sg.PT[k][c]) : static_cast<int64_t>(c);
        const int64_t page_off = pg * sg.PS;
        const uint8_t* kc_pg = reinterpret_cast<const uint8_t*>(reinterpret_cast<const char*>(sg.KC[k]) + page_off);
        const uint8_t* vc_pg = reinterpret_cast<const uint8_t*>(reinterpret_cast<const char*>(sg.VC[k]) + page_off);

        for (int key0 = c * CH; key0 < (c + 1) * CH && key0 < limit; key0 += TILE) {
            const int into0 = key0 - c * CH;
            __syncthreads();
#pragma unroll
            for (int iter = 0; iter < 2; ++iter) {
                const int i = t + iter * 256, j = i / 8, u = i % 8;
                const bool in = key0 + j < limit;
                const int64_t at = (static_cast<int64_t>(into0 + j) * HK + hk) * D;
                const uint4 k4 = in ? reinterpret_cast<const uint4*>(kc_pg + at)[u] : make_uint4(0u, 0u, 0u, 0u);
                const uint4 v4 = in ? reinterpret_cast<const uint4*>(vc_pg + at)[u] : make_uint4(0u, 0u, 0u, 0u);
                kw[j][4 * u + 0] = k4.x;
                kw[j][4 * u + 1] = k4.y;
                kw[j][4 * u + 2] = k4.z;
                kw[j][4 * u + 3] = k4.w;
                vw[j][4 * u + 0] = v4.x;
                vw[j][4 * u + 1] = v4.y;
                vw[j][4 * u + 2] = v4.z;
                vw[j][4 * u + 3] = v4.w;
            }
            __syncthreads();

            float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll 4
            for (int w = 0; w < 32; ++w) {
                float k0, k1, k2, k3;
                unpack_e4m3_4(kw[key][w], k0, k1, k2, k3);
#pragma unroll
                for (int h = 0; h < 4; ++h) {
                    const float4 q = *reinterpret_cast<const float4*>(&qs[4 * quad + h][4 * w]);
                    acc[h] = __fmaf_rn(q.x, k0, acc[h]);
                    acc[h] = __fmaf_rn(q.y, k1, acc[h]);
                    acc[h] = __fmaf_rn(q.z, k2, acc[h]);
                    acc[h] = __fmaf_rn(q.w, k3, acc[h]);
                }
            }
#pragma unroll
            for (int h = 0; h < 4; ++h)
                ps[4 * quad + h][key] = key0 + key < limit ? __fmul_rn(acc[h], scale) : -INFINITY;
            __syncthreads();

            float sc[4];
#pragma unroll
            for (int u = 0; u < 4; ++u) sc[u] = ps[g][jj + 16 * u];
            const float tile_m = half_max_nan(fmax_nan(fmax_nan(sc[0], sc[1]), fmax_nan(sc[2], sc[3])));
            const bool active = tile_m != -INFINITY;
            const float next = active ? fmax_nan(m, tile_m) : m;
            const float alpha = active ? (m == -INFINITY ? 0.0f : tf_exp(__fsub_rn(m, next))) : 1.0f;
            float local = 0.0f;
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const int col = jj + 16 * u;
                const bool valid = active && key0 + col < limit;
                const float p = valid ? tf_exp(__fsub_rn(sc[u], next)) : 0.0f;
                ps[g][col] = p;
                local = __fadd_rn(local, p);
            }
            den = __fmaf_rn(den, alpha, half_sum(local));
            m = next;
            __syncthreads();

            float pv[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            for (int j = 0; j < TILE; ++j) {
                const float p = ps[g][j];
                const uint2 v = *reinterpret_cast<const uint2*>(&vw[j][2 * jj]);
                float v0, v1, v2, v3, v4, v5, v6, v7;
                unpack_e4m3_4(v.x, v0, v1, v2, v3);
                unpack_e4m3_4(v.y, v4, v5, v6, v7);
                pv[0] = __fmaf_rn(p, v0, pv[0]);
                pv[1] = __fmaf_rn(p, v1, pv[1]);
                pv[2] = __fmaf_rn(p, v2, pv[2]);
                pv[3] = __fmaf_rn(p, v3, pv[3]);
                pv[4] = __fmaf_rn(p, v4, pv[4]);
                pv[5] = __fmaf_rn(p, v5, pv[5]);
                pv[6] = __fmaf_rn(p, v6, pv[6]);
                pv[7] = __fmaf_rn(p, v7, pv[7]);
            }
#pragma unroll
            for (int e = 0; e < 8; ++e) o[e] = __fmaf_rn(o[e], alpha, pv[e]);
        }

        if (g >= G) continue;
        const int64_t base = (static_cast<int64_t>(rq) * NCH + c) * H + hk * G + g;
        float4* out = reinterpret_cast<float4*>(PO + base * D + 8 * jj);
        out[0] = make_float4(o[0], o[1], o[2], o[3]);
        out[1] = make_float4(o[4], o[5], o[6], o[7]);
        if (jj == 0) {
            PM[base] = m;
            PL[base] = den;
        }
    }
#else
    (void)sg;
    (void)QKV;
    (void)PO;
    (void)PM;
    (void)PL;
    (void)NQKV;
    (void)H;
    (void)HK;
    (void)G;
    (void)CH;
    (void)NCH;
    (void)scale;
    __trap();
#endif
}
