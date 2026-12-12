#pragma once

// FP16 Gated DeltaNet recurrent state kernels (DK = 128, [Hv, dv, 128] row-major fp16):
//   - All 6 kernels use 16-lane half-waves with 128-bit (u32x4 = 8 fp16s/lane) NT loads/stores and per-step fp16
//     state rounding so single-token decode (plan1), deferred anchor replay/verify, legacy plan/replay, and tile
//     are bit-exact. plan1 processes 4 rows/half-wave (32 rows/WG, 4x MLP, 4x k/q register reuse).

#include <hip/hip_fp16.h>
#include <cstdint>

namespace tf {
namespace rocm {

typedef uint32_t gdn_u32x4 __attribute__((ext_vector_type(4)));

__device__ __forceinline__ float clamp_f16(float x) {
    return fminf(fmaxf(x, -65504.f), 65504.f);
}

__device__ __forceinline__ float gdn_half_sum(float v) {
    v += __shfl_xor(v, 8, 32);
    v += __shfl_xor(v, 4, 32);
    v += __shfl_xor(v, 2, 32);
    v += __shfl_xor(v, 1, 32);
    return v;
}

__device__ __forceinline__ void gdn_f16_unpack8(gdn_u32x4 raw, float (&s)[8]) {
    // Extract scalar uint32_t before __builtin_bit_cast: ROCm Clang miscompiles bit_cast(T, ext_vec[i]) to ext_vec[0].
    const uint32_t w0 = raw[0];
    const uint32_t w1 = raw[1];
    const uint32_t w2 = raw[2];
    const uint32_t w3 = raw[3];
    const float2 a = __half22float2(__builtin_bit_cast(__half2, w0));
    const float2 b = __half22float2(__builtin_bit_cast(__half2, w1));
    const float2 c = __half22float2(__builtin_bit_cast(__half2, w2));
    const float2 d = __half22float2(__builtin_bit_cast(__half2, w3));
    s[0] = a.x;
    s[1] = a.y;
    s[2] = b.x;
    s[3] = b.y;
    s[4] = c.x;
    s[5] = c.y;
    s[6] = d.x;
    s[7] = d.y;
}

__device__ __forceinline__ gdn_u32x4 gdn_f16_raw_load8_nt(const uint16_t* row_ptr, int hlane) {
    const __attribute__((address_space(1))) gdn_u32x4* g =
        (const __attribute__((address_space(1))) gdn_u32x4*)(row_ptr + 8 * hlane);
    return __builtin_nontemporal_load(g);
}

__device__ __forceinline__ void gdn_f16_load8_nt(const uint16_t* row_ptr, int hlane, float (&s)[8]) {
    gdn_f16_unpack8(gdn_f16_raw_load8_nt(row_ptr, hlane), s);
}

__device__ __forceinline__ void gdn_f16_store8_nt(uint16_t* row_ptr, int hlane, const float (&s)[8]) {
    float s0 = s[0], s1 = s[1], s2 = s[2], s3 = s[3];
    float s4 = s[4], s5 = s[5], s6 = s[6], s7 = s[7];
#ifdef __HIP_DEVICE_COMPILE__
    asm("" : "+v"(s0), "+v"(s1), "+v"(s2), "+v"(s3), "+v"(s4), "+v"(s5), "+v"(s6), "+v"(s7));
#endif
    gdn_u32x4 raw;
    raw[0] = __builtin_bit_cast(uint32_t, __float22half2_rn(make_float2(clamp_f16(s0), clamp_f16(s1))));
    raw[1] = __builtin_bit_cast(uint32_t, __float22half2_rn(make_float2(clamp_f16(s2), clamp_f16(s3))));
    raw[2] = __builtin_bit_cast(uint32_t, __float22half2_rn(make_float2(clamp_f16(s4), clamp_f16(s5))));
    raw[3] = __builtin_bit_cast(uint32_t, __float22half2_rn(make_float2(clamp_f16(s6), clamp_f16(s7))));
    __attribute__((address_space(1))) gdn_u32x4* g =
        (__attribute__((address_space(1))) gdn_u32x4*)(row_ptr + 8 * hlane);
    __builtin_nontemporal_store(raw, g);
}

__device__ __forceinline__ void gdn_f16_round8(float (&s)[8]) {
#ifdef __HIP_DEVICE_COMPILE__
    // Prevent v_fma_mix_f16 single-rounding fusion in no-Q replay paths so all paths match FP32-then-FP16 bits.
    asm("" : "+v"(s[0]), "+v"(s[1]), "+v"(s[2]), "+v"(s[3]), "+v"(s[4]), "+v"(s[5]), "+v"(s[6]), "+v"(s[7]));
#endif
    const float2 a = __half22float2(__float22half2_rn(make_float2(clamp_f16(s[0]), clamp_f16(s[1]))));
    const float2 b = __half22float2(__float22half2_rn(make_float2(clamp_f16(s[2]), clamp_f16(s[3]))));
    const float2 c = __half22float2(__float22half2_rn(make_float2(clamp_f16(s[4]), clamp_f16(s[5]))));
    const float2 d = __half22float2(__float22half2_rn(make_float2(clamp_f16(s[6]), clamp_f16(s[7]))));
    s[0] = a.x;
    s[1] = a.y;
    s[2] = b.x;
    s[3] = b.y;
    s[4] = c.x;
    s[5] = c.y;
    s[6] = d.x;
    s[7] = d.y;
}

__device__ __forceinline__ void gdn_f16_step8(float (&s)[8], const float4 k0, const float4 k1, float decay,
                                              float step_beta, float value) {
    s[0] = s[0] * decay;
    s[1] = s[1] * decay;
    s[2] = s[2] * decay;
    s[3] = s[3] * decay;
    s[4] = s[4] * decay;
    s[5] = s[5] * decay;
    s[6] = s[6] * decay;
    s[7] = s[7] * decay;
    float remembered = 0.f;
    remembered = remembered + s[0] * k0.x;
    remembered = remembered + s[1] * k0.y;
    remembered = remembered + s[2] * k0.z;
    remembered = remembered + s[3] * k0.w;
    remembered = remembered + s[4] * k1.x;
    remembered = remembered + s[5] * k1.y;
    remembered = remembered + s[6] * k1.z;
    remembered = remembered + s[7] * k1.w;
    const float delta = (value - gdn_half_sum(remembered)) * step_beta;
    s[0] = s[0] + k0.x * delta;
    s[1] = s[1] + k0.y * delta;
    s[2] = s[2] + k0.z * delta;
    s[3] = s[3] + k0.w * delta;
    s[4] = s[4] + k1.x * delta;
    s[5] = s[5] + k1.y * delta;
    s[6] = s[6] + k1.z * delta;
    s[7] = s[7] + k1.w * delta;
}

__device__ __forceinline__ float gdn_f16_readout8(const float (&s)[8], const float4 q0, const float4 q1) {
    float readout = 0.f;
    readout = readout + s[0] * q0.x;
    readout = readout + s[1] * q0.y;
    readout = readout + s[2] * q0.z;
    readout = readout + s[3] * q0.w;
    readout = readout + s[4] * q1.x;
    readout = readout + s[5] * q1.y;
    readout = readout + s[6] * q1.z;
    readout = readout + s[7] * q1.w;
    return gdn_half_sum(readout);
}

// ROWS must be even (2 rows per 32-lane wave, 16 lanes per row); blockDim = (32, ROWS/2, 1).
template <int ROWS, int STEPS>
__device__ __forceinline__ void gated_delta_tile_f16_body(const float* __restrict__ q, const float* __restrict__ k,
                                                          const float* __restrict__ v, const float* __restrict__ gate,
                                                          const float* __restrict__ beta, uint16_t* __restrict__ state,
                                                          float* __restrict__ y, int length, int key_heads,
                                                          int value_heads, int dv, uint16_t* __restrict__ states,
                                                          int batch, bool write_back = true) {
    constexpr int DK = 128;
    constexpr int WIDTH = 16 * ROWS;
    const int lane = threadIdx.x;
    const int hlane = lane & 15;
    const int local = threadIdx.y * 2 + (lane >> 4);
    const int row = blockIdx.x * ROWS + local;
    const int head = blockIdx.y;
    if (row >= dv) return;
    const int key_head = head / (value_heads / key_heads);
    const int tid = threadIdx.y * 32 + lane;

    __shared__ __attribute__((aligned(16))) float ks[STEPS][DK];
    __shared__ __attribute__((aligned(16))) float qs[STEPS][DK];
    __shared__ float gs[STEPS];
    __shared__ float bs[STEPS];
    __shared__ float vs[STEPS][ROWS];

    const size_t state_row = ((static_cast<size_t>(batch) * value_heads + head) * dv + row) * DK;
    float s[8];
    gdn_f16_load8_nt(state + state_row, hlane, s);

    for (int base = 0; base < length; base += STEPS) {
        const int count = min(STEPS, length - base);
        const int nvec = count * (DK / 4);
        for (int i = tid; i < nvec; i += WIDTH) {
            const int elem = i * 4;
            const int step = elem / DK;
            const int col = elem - step * DK;
            const size_t at = ((static_cast<size_t>(batch) * length + base + step) * key_heads + key_head) * DK + col;
            *reinterpret_cast<float4*>(&ks[step][col]) = *reinterpret_cast<const float4*>(k + at);
            if (q != nullptr) {
                *reinterpret_cast<float4*>(&qs[step][col]) = *reinterpret_cast<const float4*>(q + at);
            }
        }
        for (int i = tid; i < count; i += WIDTH) {
            const size_t step = (static_cast<size_t>(batch) * length + base + i) * value_heads + head;
            gs[i] = gate[step];
            bs[i] = beta[step];
        }
        for (int i = tid; i < count * ROWS; i += WIDTH) {
            const int step = i / ROWS;
            const int which = i - step * ROWS;
            const size_t at =
                ((static_cast<size_t>(batch) * length + base + step) * value_heads + head) * dv + blockIdx.x * ROWS +
                which;
            vs[step][which] = v[at];
        }
        __syncthreads();
        for (int tt = 0; tt < count; ++tt) {
            const float4 k0 = *reinterpret_cast<const float4*>(&ks[tt][8 * hlane]);
            const float4 k1 = *reinterpret_cast<const float4*>(&ks[tt][8 * hlane + 4]);
            gdn_f16_step8(s, k0, k1, gs[tt], bs[tt], vs[tt][local]);
            if (q != nullptr) {
                const float4 q0 = *reinterpret_cast<const float4*>(&qs[tt][8 * hlane]);
                const float4 q1 = *reinterpret_cast<const float4*>(&qs[tt][8 * hlane + 4]);
                const float readout = gdn_f16_readout8(s, q0, q1);
                if (hlane == 0) {
                    y[((static_cast<size_t>(batch) * length + base + tt) * value_heads + head) * dv + row] = readout;
                }
            }
            if (states != nullptr) {
                const size_t dst = (((static_cast<size_t>(batch) * length + base + tt) * value_heads + head) * dv +
                                    row) *
                                   DK;
                gdn_f16_store8_nt(states + dst, hlane, s);
            }
            if (base + tt + 1 < length || !write_back) gdn_f16_round8(s);
        }
        if (base + STEPS < length) __syncthreads();
    }
    if (write_back) gdn_f16_store8_nt(state + state_row, hlane, s);
}

// Deferred-anchor FP16-state recurrence (DK = 128, ROWS = 8, 128T = 4 waves, 16 lanes/row).
__device__ __forceinline__ void gdn_anchor_128_f16_body(const float* __restrict__ q, float* __restrict__ y,
                                                        AnchorRound r, int li, int slot, int slots, int key_heads,
                                                        int vh, int dv, int max_window, bool flush_only) {
    constexpr int DK = 128;
    constexpr int ROWS = 8;
    constexpr int WIDTH = 128;
    const int length = flush_only ? 0 : r.count[slot];
    const int prev_n = r.prev_n[slot];
    if (length == 0 && prev_n <= 0) return;

    const int lane = threadIdx.x;
    const int hlane = lane & 15;
    const int local = threadIdx.y * 2 + (lane >> 4);
    const int row = blockIdx.x * ROWS + local;
    const int head = blockIdx.y;
    if (row >= dv) return;
    const int key_head = head / (vh / key_heads);
    const int tid = threadIdx.y * 32 + lane;
    const size_t kw = static_cast<size_t>(key_heads) * DK;
    const size_t vw = static_cast<size_t>(vh) * dv;

    const AnchorSlot as = r.layer_slots[static_cast<size_t>(li) * slots + slot];
    uint16_t* __restrict__ state = reinterpret_cast<uint16_t*>(as.state);
    const size_t state_row = (static_cast<size_t>(head) * dv + row) * DK;

    __shared__ __attribute__((aligned(16))) float ks[16][DK];
    __shared__ __attribute__((aligned(16))) float qs[16][DK];
    __shared__ float gs[16];
    __shared__ float bs[16];
    __shared__ float vs[16][ROWS];

    float s[8];
    gdn_f16_load8_nt(state + state_row, hlane, s);

    if (prev_n > 0) {
        const float* pk = reinterpret_cast<const float*>(as.prev_kept);
        const float* pv = pk + static_cast<size_t>(max_window) * kw;
        const float* pg = pv + static_cast<size_t>(max_window) * vw;
        const float* pb = pg + static_cast<size_t>(max_window) * vh;
        const int* pidx = r.prev_idx + static_cast<size_t>(slot) * max_window;
        const int nvec = prev_n * (DK / 4);
        for (int i = tid; i < nvec; i += WIDTH) {
            const int elem = i * 4;
            const int step = elem / DK;
            const int col = elem - step * DK;
            const int src_row = pidx[step];
            const size_t at = (static_cast<size_t>(src_row) * key_heads + key_head) * DK + col;
            *reinterpret_cast<float4*>(&ks[step][col]) = *reinterpret_cast<const float4*>(pk + at);
        }
        for (int i = tid; i < prev_n; i += WIDTH) {
            const int src_row = pidx[i];
            const size_t step = static_cast<size_t>(src_row) * vh + head;
            gs[i] = pg[step];
            bs[i] = pb[step];
        }
        for (int i = tid; i < prev_n * ROWS; i += WIDTH) {
            const int step = i / ROWS;
            const int which = i - step * ROWS;
            const int src_row = pidx[step];
            vs[step][which] = pv[(static_cast<size_t>(src_row) * vh + head) * dv + blockIdx.x * ROWS + which];
        }
        __syncthreads();
        for (int tt = 0; tt < prev_n; ++tt) {
            const float4 k0 = *reinterpret_cast<const float4*>(&ks[tt][8 * hlane]);
            const float4 k1 = *reinterpret_cast<const float4*>(&ks[tt][8 * hlane + 4]);
            gdn_f16_step8(s, k0, k1, gs[tt], bs[tt], vs[tt][local]);
            gdn_f16_round8(s);
        }
        if (length != 1) gdn_f16_store8_nt(state + state_row, hlane, s);
        if (length == 0) return;
        __syncthreads();
    }
    if (length == 0) return;

    const long long row0 = r.first[slot];
    const float* q0 = q + row0 * kw;
    float* y0 = y + row0 * vw;
    const float* ck = reinterpret_cast<const float*>(as.cur_kept);
    const float* cv = ck + static_cast<size_t>(max_window) * kw;
    const float* cg = cv + static_cast<size_t>(max_window) * vw;
    const float* cb = cg + static_cast<size_t>(max_window) * vh;

    const int nvec = length * (DK / 4);
    for (int i = tid; i < nvec; i += WIDTH) {
        const int elem = i * 4;
        const int step = elem / DK;
        const int col = elem - step * DK;
        const size_t at = (static_cast<size_t>(step) * key_heads + key_head) * DK + col;
        *reinterpret_cast<float4*>(&ks[step][col]) = *reinterpret_cast<const float4*>(ck + at);
        *reinterpret_cast<float4*>(&qs[step][col]) = *reinterpret_cast<const float4*>(q0 + at);
    }
    for (int i = tid; i < length; i += WIDTH) {
        const size_t step = static_cast<size_t>(i) * vh + head;
        gs[i] = cg[step];
        bs[i] = cb[step];
    }
    for (int i = tid; i < length * ROWS; i += WIDTH) {
        const int step = i / ROWS;
        const int which = i - step * ROWS;
        vs[step][which] = cv[(static_cast<size_t>(step) * vh + head) * dv + blockIdx.x * ROWS + which];
    }
    __syncthreads();
    for (int tt = 0; tt < length; ++tt) {
        const float4 k0 = *reinterpret_cast<const float4*>(&ks[tt][8 * hlane]);
        const float4 k1 = *reinterpret_cast<const float4*>(&ks[tt][8 * hlane + 4]);
        const float4 q0v = *reinterpret_cast<const float4*>(&qs[tt][8 * hlane]);
        const float4 q1v = *reinterpret_cast<const float4*>(&qs[tt][8 * hlane + 4]);
        gdn_f16_step8(s, k0, k1, gs[tt], bs[tt], vs[tt][local]);
        const float readout = gdn_f16_readout8(s, q0v, q1v);
        if (hlane == 0) y0[(static_cast<size_t>(tt) * vh + head) * dv + row] = readout;
        gdn_f16_round8(s);
    }
    if (length == 1) gdn_f16_store8_nt(state + state_row, hlane, s);
}

}  // namespace rocm
}  // namespace tf

// Single-token (length == 1) multi-slot FP16-state DeltaNet step for DK = 128:
// 128T (8 half-waves) x 4 rows/half-wave = 32 rows/WG (128 WGs for dv=128, Hv=32), 128-bit NT state I/O,
// 4x MLP prefetch, 4x k/q register reuse, 0 LDS, 0 barriers. Bit-exact with tile and anchor.
extern "C" __global__ void __launch_bounds__(128)
tf_gdn_plan1_128_f16(const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
                     const float* __restrict__ gate, const float* __restrict__ beta, float* __restrict__ y,
                     int key_heads, int value_heads, int dv, PlanArgs plan, int layer) {
    constexpr int RPW = 4;
    const int slot = blockIdx.z;
    if (plan.count[slot] == 0) return;
    const long long row0 = plan.first[slot];
    uint16_t* __restrict__ state = reinterpret_cast<uint16_t*>(plan_desc(plan, slot)[plan_second(layer)]);
    const int lane = threadIdx.x;
    const int hlane = lane & 15;
    const int local = threadIdx.y * 2 + (lane >> 4);
    const int row_base = (blockIdx.x * 8 + local) * RPW;
    const int head = blockIdx.y;
    if (row_base >= dv) return;
    const int key_head = head / (value_heads / key_heads);
    const size_t key_at = (static_cast<size_t>(row0) * key_heads + key_head) * 128;
    const size_t step = static_cast<size_t>(row0) * value_heads + head;
    const float decay = gate[step];
    const float step_beta = beta[step];

    const float4 k0 = *reinterpret_cast<const float4*>(k + key_at + 8 * hlane);
    const float4 k1 = *reinterpret_cast<const float4*>(k + key_at + 8 * hlane + 4);
    const float4 q0 = *reinterpret_cast<const float4*>(q + key_at + 8 * hlane);
    const float4 q1 = *reinterpret_cast<const float4*>(q + key_at + 8 * hlane + 4);

    tf::rocm::gdn_u32x4 raw_s[RPW];
    float vals[RPW];
#pragma unroll
    for (int r = 0; r < RPW; ++r) {
        const int row = row_base + r;
        if (row < dv) {
            const size_t state_row = (static_cast<size_t>(head) * dv + row) * 128;
            raw_s[r] = tf::rocm::gdn_f16_raw_load8_nt(state + state_row, hlane);
            vals[r] = v[step * dv + row];
        }
    }
#pragma unroll
    for (int r = 0; r < RPW; ++r) {
        const int row = row_base + r;
        if (row < dv) {
            float s[8];
            tf::rocm::gdn_f16_unpack8(raw_s[r], s);
            tf::rocm::gdn_f16_step8(s, k0, k1, decay, step_beta, vals[r]);
            const float readout = tf::rocm::gdn_f16_readout8(s, q0, q1);
            const size_t state_row = (static_cast<size_t>(head) * dv + row) * 128;
            tf::rocm::gdn_f16_store8_nt(state + state_row, hlane, s);
            if (hlane == 0) y[step * dv + row] = readout;
        }
    }
}

extern "C" __global__ void __launch_bounds__(128)
tf_gdn_plan_128_f16(const float* q, const float* k, const float* v, const float* gate, const float* beta, float* y,
                    int key_heads, int value_heads, int dv, PlanArgs plan, int layer) {
    const int slot = blockIdx.z;
    const int length = plan.count[slot];
    if (length == 0) return;
    const long long row0 = plan.first[slot];
    uint16_t* state = reinterpret_cast<uint16_t*>(plan_desc(plan, slot)[plan_second(layer)]);
    const bool replayed = length > 1 && slot + 1 < static_cast<int>(gridDim.z);
    tf::rocm::gated_delta_tile_f16_body<8, 16>(q + row0 * key_heads * 128, k + row0 * key_heads * 128,
                                               v + row0 * value_heads * dv, gate + row0 * value_heads,
                                               beta + row0 * value_heads, state, y + row0 * value_heads * dv, length,
                                               key_heads, value_heads, dv, nullptr, 0, !replayed);
}

extern "C" __global__ void __launch_bounds__(128)
tf_gdn_replay_128_f16(const int* keep, int rows, int key_heads, int value_heads, int dv, PlanArgs plan, int slots) {
    const int slot = blockIdx.z % slots;
    const int layer = blockIdx.z / slots;
    const int n = keep[slot];
    if (n <= 0 || plan.count[slot] <= 1 || plan.snaps[2 * layer + 1] == 0) return;
    const long long row0 = plan.first[slot];
    const float* k = reinterpret_cast<const float*>(plan.snaps[2 * layer + 1]);
    const float* v = k + static_cast<long long>(rows) * key_heads * 128;
    const float* gate = v + static_cast<long long>(rows) * value_heads * dv;
    const float* beta = gate + static_cast<long long>(rows) * value_heads;
    uint16_t* state = reinterpret_cast<uint16_t*>(plan_desc(plan, slot)[plan_second(layer)]);
    tf::rocm::gated_delta_tile_f16_body<8, 16>(nullptr, k + row0 * key_heads * 128, v + row0 * value_heads * dv,
                                               gate + row0 * value_heads, beta + row0 * value_heads, state, nullptr, n,
                                               key_heads, value_heads, dv, nullptr, 0);
}

extern "C" __global__ void __launch_bounds__(128)
tf_gdn_tile_128_f16(const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
                    const float* __restrict__ gate, const float* __restrict__ beta, uint16_t* __restrict__ state,
                    float* __restrict__ y, int length, int key_heads, int value_heads, int dv,
                    uint16_t* __restrict__ states) {
    tf::rocm::gated_delta_tile_f16_body<8, 16>(q, k, v, gate, beta, state, y, length, key_heads, value_heads, dv,
                                               states, blockIdx.z);
}

extern "C" __global__ void __launch_bounds__(128)
tf_gdn_anchor_128_f16(const float* __restrict__ q, float* __restrict__ y, AnchorRound r, int li, int slots,
                      int key_heads, int value_heads, int dv, int max_window) {
    tf::rocm::gdn_anchor_128_f16_body(q, y, r, li, blockIdx.z, slots, key_heads, value_heads, dv, max_window, false);
}

extern "C" __global__ void __launch_bounds__(128)
tf_gdn_anchor_flush_128_f16(AnchorRound r, int slots, int key_heads, int value_heads, int dv, int max_window) {
    const int slot = blockIdx.z % slots;
    const int li = blockIdx.z / slots;
    tf::rocm::gdn_anchor_128_f16_body(nullptr, nullptr, r, li, slot, slots, key_heads, value_heads, dv, max_window,
                                      true);
}
