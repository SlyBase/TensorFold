// Copyright (c) 2026 TensorFold
// GFX12 BF16 WMMA one-launch M=1 fused hc_norm + W_down + gates + W_up + mix (dims=2048, streams=4, low=256).
// Grid (64, 1, 1) x 256T:
//   Phase 1: p = bx>>2, s = bx&3 — all 64 CUs read W_down ONCE (2.13 MB) + compute inject on p<4;
//            4th WG of each p writes 16 BF16s to act_buf (512 B) and increments act_ready (0..16).
//   Phase 2: q = bx>>5, chunk32 = bx&31 — all 64 CUs read W_up ONCE (2.10 MB, pre-issued BEFORE act_ready wait!),
//            reduce 16 p-tiles in LDS (ZERO up_part global traffic!), apply up_sc & 4-stream mix, store mixed[32].
// Total: 4.23 MB DRAM (read once), 1 global sync, 8 KiB LDS, 0-ULP bit-exact.

#pragma once

namespace tf_exl3 {

#if TF_DEVICE_WMMA_GFX12

// Work layout (fits easily in 528,896 B == hc_fuse_work_bytes):
//   flags[0..15]  = dn_done[p] (0..4)     flags[16]     = act_ready (0..16)
//   flags[17]     = exit_done (0..64)     flags[20..23] = inj_done[0..3] (0..4)
//   act_buf[256]  = uint16_t at +256 B (512 B)
//   inj_part[16]  = float at +768 B (64 B)
//   dn_part[1024] = float at +1024 B (4096 B)
__device__ __forceinline__ void hc_norm_gates_mix_i8_wmma_m1_body(const HcNormGatesMixArgs& a) {
    constexpr int DIMS = 2048;
    constexpr int STREAMS = 4;
    constexpr int K = STREAMS * DIMS;
    constexpr int N_KB = K / 128;
    constexpr int LOW = 256;

    const int bx = static_cast<int>(blockIdx.x);
    const int p = bx >> 2;
    const int s = bx & 3;
    const int q_up = bx >> 5;
    const int chunk32 = bx & 31;
    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int col0 = p * 16;
    const bool has_b = (a.branch != nullptr && a.inj_in != nullptr);
    const bool write_hx = (p == 0);

    uint8_t* work_b = static_cast<uint8_t*>(a.work);
    unsigned int* flags = reinterpret_cast<unsigned int*>(work_b);
    uint16_t* act_buf = reinterpret_cast<uint16_t*>(work_b + 512);
    float* inj_part = reinterpret_cast<float*>(work_b + 1024);
    float* dn_part = reinterpret_cast<float*>(work_b + 1280);

    __shared__ __attribute__((aligned(16))) union {
        struct {
            __attribute__((aligned(16))) uint16_t x[DIMS];
            union {
                float sq[8];
                __attribute__((aligned(16))) float red[16][8];
                struct {
                    __attribute__((aligned(16))) int8_t buf[8][256];
                    float red[8];
                } inj;
            } u;
        } p1;
        __attribute__((aligned(16))) float up[4][2][8][32];
    } sm;

    // 1) Norm stream `s` (256T x 8 = 2048 dims, exact tf_fn_hc_norm_bf16 order).
    {
        const int dn = tid * 8;
        const long long base = static_cast<long long>(s) * DIMS + dn;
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
        if (lane == 0) sm.p1.u.sq[wave] = sq;
        const float4 sc0 = *gl(reinterpret_cast<const float4*>(a.scale + base));
        const float4 sc1 = *gl(reinterpret_cast<const float4*>(a.scale + base + 4));
        __syncthreads();
        float total = 0.f;
#pragma unroll
        for (int w = 0; w < 8; ++w) total += sm.p1.u.sq[w];
        const float rinv = rsqrtf(total / static_cast<float>(DIMS) + a.eps);
        const float sc[8] = {sc0.x, sc0.y, sc0.z, sc0.w, sc1.x, sc1.y, sc1.z, sc1.w};
        float xf[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) xf[j] = round_k<2>((v[j] * rinv) * sc[j]);
        const u32x4 po = hc_fuse_pack8<2>(xf);
        *reinterpret_cast<u32x4*>(&sm.p1.x[dn]) = po;
        if (write_hx) *reinterpret_cast<u32x4*>(static_cast<uint16_t*>(a.x_out) + base) = po;
    }

    // 2) Packed W_down WMMA for tile p, stream s (8 waves x 256 dims = 2048 dims, read ONCE across GPU).
    const int k_wave = s * DIMS + wave * 256;
    const int kb_g0 = k_wave >> 7;
    const int wm_c = lane & 15;
    const int wm_h = lane >> 4;
    const u32x4* dn_wave = reinterpret_cast<const u32x4*>(a.dn_q + (static_cast<long long>(p) * K * 16) +
                                                          static_cast<long long>(k_wave) * 16);
    u32x4 pw0 = __builtin_nontemporal_load(gl(dn_wave + 0 * 32 + lane));
    u32x4 pw1 = __builtin_nontemporal_load(gl(dn_wave + 1 * 32 + lane));
    const float wsc0 = a.dn_sc[static_cast<long long>(col0 + wm_c) * N_KB + kb_g0];
    const float wsc1 = a.dn_sc[static_cast<long long>(col0 + wm_c) * N_KB + kb_g0 + 1];
    __syncthreads();

    hc_f32x8 acc = hc_f32x8{};
#pragma clang loop unroll(disable)
    for (int kb = 0; kb < 2; ++kb) {
        hc_f32x8 d_blk = hc_f32x8{};
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
            const int c64 = kb * 2 + hh;
            const u32x4 cur0 = pw0, cur1 = pw1;
            if (c64 + 1 < 4) {
                pw0 = __builtin_nontemporal_load(gl(dn_wave + ((c64 + 1) * 2 + 0) * 32 + lane));
                pw1 = __builtin_nontemporal_load(gl(dn_wave + ((c64 + 1) * 2 + 1) * 32 + lane));
            }
            const int k_in_s = wave * 256 + c64 * 64;
            d_blk = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(
                *reinterpret_cast<const hc_bf16x8*>(&sm.p1.x[k_in_s + 0 + 8 * wm_h]),
                hc_i8x8_to_bf16x8(make_uint2(cur0[0], cur0[1])), d_blk);
            d_blk = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(
                *reinterpret_cast<const hc_bf16x8*>(&sm.p1.x[k_in_s + 16 + 8 * wm_h]),
                hc_i8x8_to_bf16x8(make_uint2(cur0[2], cur0[3])), d_blk);
            d_blk = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(
                *reinterpret_cast<const hc_bf16x8*>(&sm.p1.x[k_in_s + 32 + 8 * wm_h]),
                hc_i8x8_to_bf16x8(make_uint2(cur1[0], cur1[1])), d_blk);
            d_blk = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(
                *reinterpret_cast<const hc_bf16x8*>(&sm.p1.x[k_in_s + 48 + 8 * wm_h]),
                hc_i8x8_to_bf16x8(make_uint2(cur1[2], cur1[3])), d_blk);
        }
        acc[0] = fmaf(d_blk[0], (kb == 0) ? wsc0 : wsc1, acc[0]);
    }

    if (wm_h == 0) sm.p1.u.red[wm_c][wave] = acc[0];
    __syncthreads();
    if (tid < 16) {
        const float4* rc = reinterpret_cast<const float4*>(&sm.p1.u.red[tid][0]);
        const float4 v0 = rc[0];
        const float4 v1 = rc[1];
        dn_part[(p * STREAMS + s) * 16 + tid] = ((v0.x + v0.y) + (v0.z + v0.w)) + ((v1.x + v1.y) + (v1.z + v1.w));
    }
    __syncthreads();

    // Publish dn_part; 4th WG of tile p reduces 4 streams -> act_buf[p*16..+15] and increments act_ready.
    __shared__ int sm_p_last;
    if (tid == 0) {
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
        const unsigned int prev = __scoped_atomic_fetch_add(&flags[p], 1u, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_DEVICE);
        sm_p_last = (prev == 3u) ? 1 : 0;
        if (prev == 3u) __scoped_atomic_store_n(&flags[p], 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
    }
    __syncthreads();
    if (sm_p_last) {
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
        if (tid < 16) {
            const float* dnp = dn_part + p * STREAMS * 16;
            const float sum = (dnp[0 * 16 + tid] + dnp[1 * 16 + tid]) + (dnp[2 * 16 + tid] + dnp[3 * 16 + tid]);
            const float v = round_k<2>(round_k<2>(sum) * 0.25f);
            const uint16_t b = float_to_bf16(silu(v));
            act_buf[col0 + tid] = b;
            if (a.act != nullptr) static_cast<uint16_t*>(a.act)[col0 + tid] = b;
        }
        __syncthreads();
        if (tid == 0) {
            __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
            __scoped_atomic_fetch_add(&flags[16], 1u, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_DEVICE);
        }
    }

    // Compute inject rows 256..259 on p = 0..3 BEFORE discarding sm.p1.x (overlaps with other p tiles!).
    if (p < STREAMS && (LOW + p) < a.n_down && a.inj_out != nullptr) {
        __syncthreads();
        if (lane < 16) {
            const u32x4 vi =
                *gl(reinterpret_cast<const u32x4*>(a.dn_q + static_cast<long long>(LOW + p) * K + k_wave + lane * 16));
            *reinterpret_cast<u32x4*>(&sm.p1.u.inj.buf[wave][lane * 16]) = vi;
        }
        __builtin_amdgcn_wave_barrier();
        const float isc0 = a.dn_sc[static_cast<long long>(LOW + p) * N_KB + kb_g0];
        const float isc1 = a.dn_sc[static_cast<long long>(LOW + p) * N_KB + kb_g0 + 1];
        float acc_inj = 0.f;
#pragma unroll
        for (int kb = 0; kb < 2; ++kb) {
            hc_f32x8 d_inj = hc_f32x8{};
#pragma unroll
            for (int kk = 0; kk < 8; ++kk) {
                const int koff = kb * 128 + kk * 16 + 8 * wm_h;
                const hc_bf16x8 xa_i = *reinterpret_cast<const hc_bf16x8*>(&sm.p1.x[wave * 256 + koff]);
                const uint2 wi_raw =
                    (wm_c == 0) ? *reinterpret_cast<const uint2*>(&sm.p1.u.inj.buf[wave][koff]) : make_uint2(0u, 0u);
                d_inj = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(xa_i, hc_i8x8_to_bf16x8(wi_raw), d_inj);
            }
            acc_inj = fmaf(d_inj[0], (kb == 0) ? isc0 : isc1, acc_inj);
        }
        if (lane == 0) sm.p1.u.inj.red[wave] = acc_inj;
        __syncthreads();
        if (tid == 0) {
            const float w01 = sm.p1.u.inj.red[0] + sm.p1.u.inj.red[1];
            const float w23 = sm.p1.u.inj.red[2] + sm.p1.u.inj.red[3];
            const float w45 = sm.p1.u.inj.red[4] + sm.p1.u.inj.red[5];
            const float w67 = sm.p1.u.inj.red[6] + sm.p1.u.inj.red[7];
            inj_part[p * STREAMS + s] = (w01 + w23) + (w45 + w67);
            __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
            const unsigned int iprev =
                __scoped_atomic_fetch_add(&flags[20 + p], 1u, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_DEVICE);
            if (iprev == 3u) {
                __scoped_atomic_store_n(&flags[20 + p], 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
                __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
                const float sum = (inj_part[p * STREAMS + 0] + inj_part[p * STREAMS + 1]) +
                                  (inj_part[p * STREAMS + 2] + inj_part[p * STREAMS + 3]);
                const float v = round_k<2>(round_k<2>(sum) * 0.25f);
                static_cast<uint16_t*>(a.inj_out)[p] = float_to_bf16(2.f * round_k<2>(sigmoid(v)));
            }
        }
    }

    // 3) Phase 2: Pre-issue W_up NT loads for this WG's 32 dims BEFORE waiting on act_ready == 16!
    const long long up_lo_base = static_cast<long long>(q_up * 16 + wave) * 65536 + static_cast<long long>(chunk32) * 512;
    const long long up_hi_base = static_cast<long long>(q_up * 16 + wave + 8) * 65536 + static_cast<long long>(chunk32) * 512;
    u32x4 ul[4], uh[4];
#pragma unroll
    for (int st = 0; st < 4; ++st) {
        ul[st] = __builtin_nontemporal_load(
            gl(reinterpret_cast<const u32x4*>(a.up_q + up_lo_base + static_cast<long long>(st) * 16384) + lane));
        uh[st] = __builtin_nontemporal_load(
            gl(reinterpret_cast<const u32x4*>(a.up_q + up_hi_base + static_cast<long long>(st) * 16384) + lane));
    }

    if (tid == 0) {
        while (__scoped_atomic_load_n(&flags[16], __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE) < 16u)
            __builtin_amdgcn_s_sleep(1);
    }
    __syncthreads();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");

    // Wave `wave` owns p_lo = wave (0..7) and p_hi = wave + 8 (8..15) across all 4 streams for dims d0..d0+31.
    const hc_bf16x8 xa_lo = *gl(reinterpret_cast<const hc_bf16x8*>(act_buf + wave * 16 + 8 * wm_h));
    const hc_bf16x8 xa_hi = *gl(reinterpret_cast<const hc_bf16x8*>(act_buf + (wave + 8) * 16 + 8 * wm_h));
#pragma unroll
    for (int st = 0; st < 4; ++st) {
        const hc_f32x8 da0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(
            xa_lo, hc_i8x8_to_bf16x8(make_uint2(ul[st][0], ul[st][1])), hc_f32x8{});
        const hc_f32x8 db0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(
            xa_lo, hc_i8x8_to_bf16x8(make_uint2(ul[st][2], ul[st][3])), hc_f32x8{});
        const float db0_hi = __shfl(db0[0], wm_c, 32);
        sm.up[st][0][wave][lane] = (wm_h == 0) ? da0[0] : db0_hi;

        const hc_f32x8 da1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(
            xa_hi, hc_i8x8_to_bf16x8(make_uint2(uh[st][0], uh[st][1])), hc_f32x8{});
        const hc_f32x8 db1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(
            xa_hi, hc_i8x8_to_bf16x8(make_uint2(uh[st][2], uh[st][3])), hc_f32x8{});
        const float db1_hi = __shfl(db1[0], wm_c, 32);
        sm.up[st][1][wave][lane] = (wm_h == 0) ? da1[0] : db1_hi;
    }
    __syncthreads();

    // 4) Waves 0..3 reduce 1 stream each in parallel (4x up_sc MLP + sum), wave 0 mixes 4 streams -> mixed[32].
    const int d_out = q_up * 1024 + chunk32 * 32 + lane;
    if (wave < 4) {
        const int st = wave;
        const float2 sc = *gl(reinterpret_cast<const float2*>(a.up_sc + (static_cast<long long>(st) * DIMS + d_out) * 2));
        float lo = sm.up[st][0][0][lane];
        float hi = sm.up[st][1][0][lane];
#pragma unroll
        for (int pp = 1; pp < 8; ++pp) {
            lo += sm.up[st][0][pp][lane];
            hi += sm.up[st][1][pp][lane];
        }
        sm.up[st][0][0][lane] = lo * sc.x + hi * sc.y;
    }
    __syncthreads();
    if (wave == 0) {
        const uint16_t* x_out16 = static_cast<const uint16_t*>(a.x_out);
        const uint16_t x0 = x_out16[0LL * DIMS + d_out];
        const uint16_t x1 = x_out16[1LL * DIMS + d_out];
        const uint16_t x2 = x_out16[2LL * DIMS + d_out];
        const uint16_t x3 = x_out16[3LL * DIMS + d_out];
        static_cast<uint16_t*>(a.mixed)[d_out] = hc_fuse_mix_one<2>(
            sm.up[0][0][0][lane], sm.up[1][0][0][lane], sm.up[2][0][0][lane], sm.up[3][0][0][lane], x0, x1, x2, x3);
    }

    // Race-free reset of flags[16] & flags[17] by the 64th and final WG after all 64 WGs have passed the barrier.
    if (tid == 0) {
        if (__scoped_atomic_fetch_add(&flags[17], 1u, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_DEVICE) == 63u) {
            __scoped_atomic_store_n(&flags[16], 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
            __scoped_atomic_store_n(&flags[17], 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
        }
    }
}

#endif  // TF_DEVICE_WMMA_GFX12

}  // namespace tf_exl3

extern "C" __global__ void __launch_bounds__(256)
tf_exl3_hc_norm_gates_mix_i8_wmma_m1_b(const tf_exl3::HcNormGatesMixArgs a) {
#if TF_DEVICE_WMMA_GFX12
    tf_exl3::hc_norm_gates_mix_i8_wmma_m1_body(a);
#else
    (void)a;
    __builtin_trap();
#endif
}
