// Copyright (c) 2026 TensorFold
// GFX12 BF16 WMMA one-launch M=1 fused hc_norm + W_down + gates + W_up + mix (dims=2048, streams=4, low=256).
// Reads load-time packed WMMA fragment layouts (0 extra VRAM) with 100% 512B coalesced wave bursts, zero LDS
// weight staging, pre-barrier W_up prefetch, full-wave 128B up_part stores, single-round-trip Phase-4 reduction,
// and earliest-arriver (prev<2) inj tail (never collides with prev==15 last-arriver; 0-ULP M=1..112).

#pragma once

namespace tf_exl3 {

#if TF_DEVICE_WMMA_GFX12

// Grid (16, 2, 1) x 1024T (32 waves/WG): 83 VGPRs, 46 SGPRs, 32.8 KB LDS, 16 waves/SIMD, 0 spills.
template <int DIMS, int STREAMS, int LOW>
__device__ __forceinline__ void hc_norm_gates_mix_i8_wmma_m1_body(const HcNormGatesMixArgs& a) {
    constexpr int K = DIMS * STREAMS;
    constexpr int N_KB = K >> 7;
    constexpr int DIMS_Q = DIMS / 2;
    constexpr int ROWS_Q = DIMS_Q * STREAMS;
    constexpr int STRIDE_P = ROWS_Q + 32;
    constexpr int STRIDE_P4 = STRIDE_P / 4;

    const int tid = threadIdx.x;
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int lane = tid & 31;
    const int p = blockIdx.x;
    const int q = blockIdx.y;
    const int col0 = p * 16;
    const int d_base = q * DIMS_Q;
    const bool has_b = (a.branch != nullptr && a.inj_in != nullptr);
    const bool write_hx = (p == 0 && q == 0);

    unsigned int* flags = static_cast<unsigned int*>(a.work);
    float* up_part = reinterpret_cast<float*>(static_cast<uint8_t*>(a.work) + 512);

    __shared__ __attribute__((aligned(16))) uint16_t sm_x[STREAMS][DIMS];
    __shared__ int sm_rank;
    __shared__ union {
        float sq[STREAMS][8];
        __attribute__((aligned(16))) float red[16][36];
        struct {
            __attribute__((aligned(16))) int8_t buf[32][256];
            float red[32];
        } inj;
        __attribute__((aligned(16))) float g[STREAMS][DIMS_Q];
    } sm_u;

    // 1) Norm: all 1024T norm all 4 streams in parallel (exact tf_fn_hc_norm_bf16 order).
    {
        const int s = tid >> 8;
        const int dt = tid & 255;
        const int dn = dt * 8;
        const int nw = dt >> 5;
        const int nlane = dt & 31;
        const long long base = (long long)s * DIMS + dn;
        float v[8];
        hc_fuse_unpack8<2>(*gl(reinterpret_cast<const u32x4*>(static_cast<const uint16_t*>(a.h_in) + base)), v);
        if (has_b) {
            float bv[8];
            hc_fuse_unpack8<2>(*gl(reinterpret_cast<const u32x4*>(static_cast<const uint16_t*>(a.branch) + dn)), bv);
            const float inj = bf16_to_float(static_cast<const uint16_t*>(a.inj_in)[s]);
#pragma unroll
            for (int j = 0; j < 8; ++j) v[j] = round_k<2>(v[j] + round_k<2>(bv[j] * inj));
            if (write_hx && a.h_out != nullptr) {
                *reinterpret_cast<u32x4*>(static_cast<uint16_t*>(a.h_out) + base) = hc_fuse_pack8<2>(v);
            }
        }
        float sq = 0.f;
#pragma unroll
        for (int k = 0; k < 4; ++k) sq += v[2 * k] * v[2 * k] + v[2 * k + 1] * v[2 * k + 1];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor(sq, off, 32);
        if (nlane == 0) sm_u.sq[s][nw] = sq;
        const float4 sc0 = *gl(reinterpret_cast<const float4*>(a.scale + base));
        const float4 sc1 = *gl(reinterpret_cast<const float4*>(a.scale + base + 4));
        __syncthreads();
        float total = 0.f;
#pragma unroll
        for (int w = 0; w < 8; ++w) total += sm_u.sq[s][w];
        const float rinv = rsqrtf(total / static_cast<float>(DIMS) + a.eps);
        const float sc[8] = {sc0.x, sc0.y, sc0.z, sc0.w, sc1.x, sc1.y, sc1.z, sc1.w};
        float xf[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) xf[j] = round_k<2>((v[j] * rinv) * sc[j]);
        const u32x4 po = hc_fuse_pack8<2>(xf);
        *reinterpret_cast<u32x4*>(&sm_x[s][dn]) = po;
        if (write_hx) *reinterpret_cast<u32x4*>(static_cast<uint16_t*>(a.x_out) + base) = po;
    }

    // 2) Packed W_down WMMA: 8 contiguous 512B bursts/wave, rolled loops keep VGPRs <= 96 (16 waves/SIMD).
    const int s_w = wave >> 3;
    const int w_in = wave & 7;
    const int k_wave = s_w * DIMS + w_in * 256;
    const int kb_g0 = k_wave >> 7;
    const int wm_c = lane & 15;
    const int wm_h = lane >> 4;
    const u32x4* dn_wave = reinterpret_cast<const u32x4*>(a.dn_q + ((long long)p * K * 16) + (long long)wave * 4096);
    const u32x4* up_wave = reinterpret_cast<const u32x4*>(
        a.up_q + (((long long)q * 16 + p) * 65536) + (long long)wave * 2048);
    const float wsc0 = a.dn_sc[(long long)(col0 + wm_c) * N_KB + kb_g0];
    const float wsc1 = a.dn_sc[(long long)(col0 + wm_c) * N_KB + kb_g0 + 1];

    u32x4 pw0 = *gl(dn_wave + 0 * 32 + lane);
    u32x4 pw1 = *gl(dn_wave + 1 * 32 + lane);
    __syncthreads();

    u32x4 u0 = u32x4{}, u1 = u32x4{};
    hc_f32x8 acc = hc_f32x8{};
#pragma clang loop unroll(disable)
    for (int kb = 0; kb < 2; ++kb) {
        hc_f32x8 d_blk = hc_f32x8{};
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
            const int c64 = kb * 2 + hh;
            const u32x4 cur0 = pw0, cur1 = pw1;
            if (c64 + 1 < 4) {
                pw0 = *gl(dn_wave + ((c64 + 1) * 2 + 0) * 32 + lane);
                pw1 = *gl(dn_wave + ((c64 + 1) * 2 + 1) * 32 + lane);
            } else {
                // Overlap first two cold W_up 512B bursts with c64=3 WMMAs + sm_u.red barrier + silu + shfl.
                u0 = *gl(up_wave + 0 * 32 + lane);
                u1 = *gl(up_wave + 1 * 32 + lane);
            }
            const int k_in_s = w_in * 256 + c64 * 64;
            d_blk = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(
                *reinterpret_cast<const hc_bf16x8*>(&sm_x[s_w][k_in_s + 0 + 8 * wm_h]),
                hc_i8x8_to_bf16x8(make_uint2(cur0[0], cur0[1])), d_blk);
            d_blk = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(
                *reinterpret_cast<const hc_bf16x8*>(&sm_x[s_w][k_in_s + 16 + 8 * wm_h]),
                hc_i8x8_to_bf16x8(make_uint2(cur0[2], cur0[3])), d_blk);
            d_blk = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(
                *reinterpret_cast<const hc_bf16x8*>(&sm_x[s_w][k_in_s + 32 + 8 * wm_h]),
                hc_i8x8_to_bf16x8(make_uint2(cur1[0], cur1[1])), d_blk);
            d_blk = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(
                *reinterpret_cast<const hc_bf16x8*>(&sm_x[s_w][k_in_s + 48 + 8 * wm_h]),
                hc_i8x8_to_bf16x8(make_uint2(cur1[2], cur1[3])), d_blk);
        }
        acc[0] = fmaf(d_blk[0], (kb == 0) ? wsc0 : wsc1, acc[0]);
    }

    if (wm_h == 0) sm_u.red[wm_c][wave] = acc[0];
    __syncthreads();

    // Only wm_h==0 reduces its 16 act cols (8 x ds_load_b128) and computes silu; __shfl broadcasts from lanes 0..15.
    uint16_t b_mine = 0;
    if (wm_h == 0) {
        const float4* rc = reinterpret_cast<const float4*>(&sm_u.red[wm_c][0]);
        float st[4];
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const float4 v0 = rc[s * 2 + 0];
            const float4 v1 = rc[s * 2 + 1];
            st[s] = ((v0.x + v0.y) + (v0.z + v0.w)) + ((v1.x + v1.y) + (v1.z + v1.w));
        }
        const float sum = (st[0] + st[1]) + (st[2] + st[3]);
        const float v = round_k<2>(round_k<2>(sum) * 0.25f);
        b_mine = float_to_bf16(silu(v));
        if (wave == 0 && q == 0 && a.act != nullptr) static_cast<uint16_t*>(a.act)[col0 + wm_c] = b_mine;
    }
    uint16_t xa_u16[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) xa_u16[j] = static_cast<uint16_t>(__shfl(static_cast<int>(b_mine), 8 * wm_h + j, 32));
    const hc_bf16x8 xa = *reinterpret_cast<const hc_bf16x8*>(xa_u16);

    // 3) Packed W_up WMMA: issue u2/u3 while computing u0/u1; full-wave 128B coalesced stores via __shfl.
    const u32x4 u2 = *gl(up_wave + 2 * 32 + lane);
    const u32x4 u3 = *gl(up_wave + 3 * 32 + lane);
    const int d_up0 = w_in * 128;
    float* dst_p = up_part + ((long long)q * 16 + p) * STRIDE_P + s_w * DIMS_Q;
    const u32x4 u_raw[4] = {u0, u1, u2, u3};
#pragma unroll
    for (int t = 0; t < 4; ++t) {
        const hc_f32x8 da = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(
            xa, hc_i8x8_to_bf16x8(make_uint2(u_raw[t][0], u_raw[t][1])), hc_f32x8{});
        const hc_f32x8 db = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(
            xa, hc_i8x8_to_bf16x8(make_uint2(u_raw[t][2], u_raw[t][3])), hc_f32x8{});
        const float db_hi = __shfl(db[0], wm_c, 32);
        dst_p[d_up0 + t * 32 + lane] = (wm_h == 0) ? da[0] : db_hi;
    }

    __syncthreads();
    if (tid == 0) {
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
        const unsigned int prev = __scoped_atomic_fetch_add(flags + q, 1u, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_DEVICE);
        sm_rank = static_cast<int>(prev);
        if (prev == 15u) __scoped_atomic_store_n(flags + q, 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
    }
    __syncthreads();

    // Earliest two arrivers per half q (rank 0, 1) compute the 4 inj rows (256..259): 0% collision with rank==15.
    const int rank = sm_rank;
    if (rank < 2) {
        const int inj_idx = q * 2 + rank;
        if ((LOW + inj_idx) < a.n_down && a.inj_out != nullptr) {
            if (lane < 16) {
                const u32x4 vi =
                    *gl(reinterpret_cast<const u32x4*>(a.dn_q + (long long)(LOW + inj_idx) * K + k_wave + lane * 16));
                *reinterpret_cast<u32x4*>(&sm_u.inj.buf[wave][lane * 16]) = vi;
            }
            __builtin_amdgcn_wave_barrier();
            const float isc0 = a.dn_sc[(long long)(LOW + inj_idx) * N_KB + kb_g0];
            const float isc1 = a.dn_sc[(long long)(LOW + inj_idx) * N_KB + kb_g0 + 1];
            float acc_inj = 0.f;
#pragma unroll
            for (int kb = 0; kb < 2; ++kb) {
                hc_f32x8 d_inj = hc_f32x8{};
#pragma unroll
                for (int kk = 0; kk < 8; ++kk) {
                    const int koff = kb * 128 + kk * 16 + 8 * wm_h;
                    const hc_bf16x8 xa_i = *reinterpret_cast<const hc_bf16x8*>(&sm_x[s_w][w_in * 256 + koff]);
                    const uint2 wi_raw =
                        (wm_c == 0) ? *reinterpret_cast<const uint2*>(&sm_u.inj.buf[wave][koff]) : make_uint2(0u, 0u);
                    d_inj = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(xa_i, hc_i8x8_to_bf16x8(wi_raw), d_inj);
                }
                acc_inj = fmaf(d_inj[0], (kb == 0) ? isc0 : isc1, acc_inj);
            }
            if (lane == 0) sm_u.inj.red[wave] = acc_inj;
            __syncthreads();
            if (tid == 0) {
                float st[4];
#pragma unroll
                for (int s = 0; s < 4; ++s) {
                    const float w01 = sm_u.inj.red[s * 8 + 0] + sm_u.inj.red[s * 8 + 1];
                    const float w23 = sm_u.inj.red[s * 8 + 2] + sm_u.inj.red[s * 8 + 3];
                    const float w45 = sm_u.inj.red[s * 8 + 4] + sm_u.inj.red[s * 8 + 5];
                    const float w67 = sm_u.inj.red[s * 8 + 6] + sm_u.inj.red[s * 8 + 7];
                    st[s] = (w01 + w23) + (w45 + w67);
                }
                const float sum = (st[0] + st[1]) + (st[2] + st[3]);
                const float v = round_k<2>(round_k<2>(sum) * 0.25f);
                static_cast<uint16_t*>(a.inj_out)[inj_idx] = float_to_bf16(2.f * round_k<2>(sigmoid(v)));
            }
        }
        return;
    }

    if (rank != 15) return;
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");

    // 4) Last arriver (rank==15): single-round-trip 16-way load + vectorized up_sc + exact left-to-right sum.
    const int s_out = tid >> 8;
    const int dl4 = tid & 255;
    const long long rbase = (long long)s_out * DIMS + d_base + dl4 * 4;
    const float4 sc01 = *gl(reinterpret_cast<const float4*>(a.up_sc + rbase * 2));
    const float4 sc23 = *gl(reinterpret_cast<const float4*>(a.up_sc + rbase * 2 + 4));
    const float4* base_q4 = reinterpret_cast<const float4*>(up_part + (long long)q * 16 * STRIDE_P);
    float4 vals[16];
#pragma unroll
    for (int pp = 0; pp < 16; ++pp) vals[pp] = *gl(base_q4 + (long long)pp * STRIDE_P4 + tid);

    float4 lo = vals[0];
    float4 hi = vals[8];
#pragma unroll
    for (int pp = 1; pp < 8; ++pp) {
        lo = hc_fuse_add4(lo, vals[pp]);
        hi = hc_fuse_add4(hi, vals[pp + 8]);
    }
    const float4 g4 = make_float4(lo.x * sc01.x + hi.x * sc01.y, lo.y * sc01.z + hi.y * sc01.w,
                                  lo.z * sc23.x + hi.z * sc23.y, lo.w * sc23.z + hi.w * sc23.w);
    *reinterpret_cast<float4*>(&sm_u.g[s_out][dl4 * 4]) = g4;
    __syncthreads();

    static_cast<uint16_t*>(a.mixed)[d_base + tid] = hc_fuse_mix_one<2>(
        sm_u.g[0][tid], sm_u.g[1][tid], sm_u.g[2][tid], sm_u.g[3][tid],
        sm_x[0][d_base + tid], sm_x[1][d_base + tid], sm_x[2][d_base + tid], sm_x[3][d_base + tid]);
}

#endif  // TF_DEVICE_WMMA_GFX12

}  // namespace tf_exl3

extern "C" __global__ void __launch_bounds__(1024)
tf_exl3_hc_norm_gates_mix_i8_wmma_m1_b(const tf_exl3::HcNormGatesMixArgs a) {
#if TF_DEVICE_WMMA_GFX12
    tf_exl3::hc_norm_gates_mix_i8_wmma_m1_body<2048, 4, 256>(a);
#else
    (void)a;
    __builtin_trap();
#endif
}
