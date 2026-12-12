#pragma once

// gfx12 WMMA BF16 GEMM tiles for Qwen vision linear layers: FP32 out = BF16 x [rows, k] . FP32 w [n, k]^T.
// Uses the same wave32 16x16x16 BF16 WMMA, 4-row-block band order, swizzled double-buffered LDS, and
// local-only barriers as tiles/wmma12_gemm.hpp, while supporting arbitrary K (including fc2 K=4304 and odd tails).

#include "common/arch.hpp"
#include "common/vec.hpp"
#include "tiles/wmma12_step.hpp"
#include <cstdint>

namespace {

template <int BM_, int BN_, int BK_, int WM_, int WN_, bool Padded_>
struct QvhW12Geo {
    static constexpr int BM = BM_, BN = BN_, BK = BK_, WM = WM_, WN = WN_;
    static constexpr bool Padded = Padded_;
    static constexpr int Ld = Padded ? BK + 8 : BK;
    static constexpr int Threads = 32 * WM * WN;
    static_assert(BM % (16 * WM) == 0 && BN % (16 * WN) == 0, "wave sub-tile must be whole 16x16 products");
    static_assert(BK % 16 == 0, "K step must be whole 16-deep products");
    static_assert(Padded || BK % 64 == 0, "unpadded swizzle needs 8-chunk groups");
    static_assert(2 * (BM + BN) * Ld * 2 <= 64 * 1024, "double-buffered LDS must fit 64 KiB");
};

using QvhW12Small = QvhW12Geo<16, 64, 64, 1, 4, true>;
using QvhW12Mid = QvhW12Geo<64, 64, 64, 2, 2, false>;
using QvhW12Big = QvhW12Geo<128, 128, 64, 2, 4, false>;

__device__ __forceinline__ uint32_t qvh_f32bits_to_bf16(uint32_t u) {
    if ((u & 0x7fffffffu) > 0x7f800000u) return 0x7fc0u;
    return (u + 0x7fffu + ((u >> 16) & 1u)) >> 16;
}

__device__ __forceinline__ tf::rocm::u32x4 qvh_f32x8_to_bf16x8(tf::rocm::u32x4 lo, tf::rocm::u32x4 hi) {
    tf::rocm::u32x4 out;
    out[0] = qvh_f32bits_to_bf16(lo[0]) | (qvh_f32bits_to_bf16(lo[1]) << 16);
    out[1] = qvh_f32bits_to_bf16(lo[2]) | (qvh_f32bits_to_bf16(lo[3]) << 16);
    out[2] = qvh_f32bits_to_bf16(hi[0]) | (qvh_f32bits_to_bf16(hi[1]) << 16);
    out[3] = qvh_f32bits_to_bf16(hi[2]) | (qvh_f32bits_to_bf16(hi[3]) << 16);
    return out;
}

__device__ __forceinline__ void qvh_w12_band(int& bx, int& by) {
    constexpr int kBand = 4;
    const int cols = gridDim.x, rblks = gridDim.y;
    const int b = blockIdx.y * cols + blockIdx.x;
    const int first = b / (kBand * cols) * kBand;
    const int in_band = b % (kBand * cols);
    const int height = min(kBand, rblks - first);
    by = first + in_band % height;
    bx = in_band / height;
}

template <class G>
__device__ __forceinline__ void qvh_wmma12_linear(
    const uint16_t* x, const float* w, float* out, int rows, int n, int k) {
#if TF_DEVICE_WMMA_GFX12
    using namespace tf::rocm;
    constexpr int kM = G::BM, kN = G::BN, kK = G::BK, kLd = G::Ld;
    constexpr int kWM = G::WM, kWN = G::WN, kThreads = G::Threads;
    constexpr int TM = kM / kWM / 16, TN = kN / kWN / 16;
    constexpr int PR = kK / 8;
    constexpr int XP = kM * kK / 8, WP = kN * kK / 8;
    constexpr int XPT = (XP + kThreads - 1) / kThreads;
    constexpr int WPT = (WP + kThreads - 1) / kThreads;
    __shared__ __attribute__((aligned(16))) unsigned short xs[2][kM * kLd];
    __shared__ __attribute__((aligned(16))) unsigned short ws[2][kN * kLd];

    int bx, by;
    qvh_w12_band(bx, by);
    const int m0 = by * kM, n0 = bx * kN;
    if (m0 >= rows || n0 >= n) return;
    const int tid = threadIdx.x, lane = tid & 31;
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int wr = wave / kWN, wc = wave % kWN;
    const int arow = wr * (kM / kWM) + (lane & 15);
    const int bcol = wc * (kN / kWN) + (lane & 15);
    const int koff = 8 * (lane >> 4);

    f32x8 acc[TM][TN];
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) acc[i][j] = f32x8{};

    auto mma_stage = [&](int buf) {
#pragma unroll
        for (int kk = 0; kk < kK; kk += 16) {
            bf16x8 av[TM], bv[TN];
#pragma unroll
            for (int i = 0; i < TM; ++i) av[i] = w12_load<G, W12Exact>(xs[buf], arow + 16 * i, (kk + koff) / 8);
#pragma unroll
            for (int j = 0; j < TN; ++j) bv[j] = w12_load<G, W12Exact>(ws[buf], bcol + 16 * j, (kk + koff) / 8);
#pragma unroll
            for (int i = 0; i < TM; ++i)
#pragma unroll
                for (int j = 0; j < TN; ++j) acc[i][j] = W12Step::mma(av[i], bv[j], acc[i][j]);
        }
    };

    const bool aligned16 = ((reinterpret_cast<uintptr_t>(x) & 15u) == 0) &&
                           ((reinterpret_cast<uintptr_t>(w) & 15u) == 0);
    const int full_steps = ((k & 7) == 0 && aligned16) ? (k / kK) : 0;
    if (full_steps > 0) {
        const u32x4* xsrc[XPT];
        const u32x4* wsrc[WPT];
#pragma unroll
        for (int q = 0; q < XPT; ++q) {
            const int p = min(tid + q * kThreads, XP - 1);
            const int r = m0 + p / PR;
            xsrc[q] = reinterpret_cast<const u32x4*>(x + static_cast<long long>(r < rows ? r : 0) * k) + (p % PR);
        }
#pragma unroll
        for (int q = 0; q < WPT; ++q) {
            const int p = min(tid + q * kThreads, WP - 1);
            const int c = n0 + p / PR;
            wsrc[q] = reinterpret_cast<const u32x4*>(w + static_cast<long long>(c < n ? c : n - 1) * k) + 2 * (p % PR);
        }
        u32x4 rx[XPT], rw0[WPT], rw1[WPT];
        auto fetch = [&](int s) {
#pragma unroll
            for (int q = 0; q < XPT; ++q) rx[q] = xsrc[q][s * PR];
#pragma unroll
            for (int q = 0; q < WPT; ++q) {
                rw0[q] = wsrc[q][s * 2 * PR];
                rw1[q] = wsrc[q][s * 2 * PR + 1];
            }
        };
        auto stash = [&](int buf) {
#pragma unroll
            for (int q = 0; q < XPT; ++q) {
                const int p = tid + q * kThreads;
                if (XP % kThreads == 0 || p < XP) w12_store<G>(xs[buf], p / PR, p % PR, rx[q]);
            }
#pragma unroll
            for (int q = 0; q < WPT; ++q) {
                const int p = tid + q * kThreads;
                if (WP % kThreads == 0 || p < WP)
                    w12_store<G>(ws[buf], p / PR, p % PR, qvh_f32x8_to_bf16x8(rw0[q], rw1[q]));
            }
        };
        fetch(0);
        stash(0);
        w12_sync<W12Exact>();
        for (int s = 0; s < full_steps; ++s) {
            const int buf = s & 1;
            if (s + 1 < full_steps) fetch(s + 1);
            mma_stage(buf);
            if (s + 1 < full_steps) stash(buf ^ 1);
            w12_sync<W12Exact>();
        }
    }

    // Masked K tail for K not divisible by 64 (e.g. Qwen4 fc2 K=4304) or unaligned/odd contract shapes.
    const uint32_t* wu = reinterpret_cast<const uint32_t*>(w);
    for (int k0 = full_steps * kK; k0 < k; k0 += kK) {
#pragma unroll
        for (int q = 0; q < XPT; ++q) {
            const int p = tid + q * kThreads;
            if (XP % kThreads != 0 && p >= XP) continue;
            const int r = m0 + p / PR, col = k0 + (p % PR) * 8;
            u32x4 v = {0, 0, 0, 0};
            if (r < rows) {
                const uint16_t* rowp = x + static_cast<long long>(r) * k;
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const uint32_t h0 = (col + 2 * e < k) ? rowp[col + 2 * e] : 0u;
                    const uint32_t h1 = (col + 2 * e + 1 < k) ? rowp[col + 2 * e + 1] : 0u;
                    v[e] = h0 | (h1 << 16);
                }
            }
            w12_store<G>(xs[0], p / PR, p % PR, v);
        }
#pragma unroll
        for (int q = 0; q < WPT; ++q) {
            const int p = tid + q * kThreads;
            if (WP % kThreads != 0 && p >= WP) continue;
            const int c = n0 + p / PR, col = k0 + (p % PR) * 8;
            u32x4 v = {0, 0, 0, 0};
            if (c < n) {
                const uint32_t* colp = wu + static_cast<long long>(c) * k;
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const uint32_t h0 = (col + 2 * e < k) ? qvh_f32bits_to_bf16(colp[col + 2 * e]) : 0u;
                    const uint32_t h1 = (col + 2 * e + 1 < k) ? qvh_f32bits_to_bf16(colp[col + 2 * e + 1]) : 0u;
                    v[e] = h0 | (h1 << 16);
                }
            }
            w12_store<G>(ws[0], p / PR, p % PR, v);
        }
        w12_sync<W12Exact>();
        mma_stage(0);
        w12_sync<W12Exact>();
    }

#pragma unroll
    for (int i = 0; i < TM; ++i) {
#pragma unroll
        for (int j = 0; j < TN; ++j) {
            const int col = n0 + wc * (kN / kWN) + 16 * j + (lane & 15);
            if (col >= n) continue;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int row = m0 + wr * (kM / kWM) + 16 * i + koff + e;
                if (row < rows) out[static_cast<long long>(row) * n + col] = acc[i][j][e];
            }
        }
    }
#else
    (void)x;
    (void)w;
    (void)out;
    (void)rows;
    (void)n;
    (void)k;
    __builtin_trap();
#endif
}

// gfx12 WMMA FlashAttention for 72-wide vision heads (padded to 80 = 5x16), Br=64, Bc=64, 4 waves (16 queries/wave).
// Dual-transpose layout: S^T = K @ Q^T and O^T = V^T @ P^T keep each lane l pinned to one query q = l % 16 across
// softmax, P packing, and O rescaling, needing only two __shfl_xor(..., 16, 32) per 64-key tile.
__device__ __forceinline__ void qvh_wmma12_attention72(
    const uint16_t* q, const uint16_t* k, const uint16_t* v, uint16_t* out,
    int rows, int heads, int start, int count, float scale) {
#if TF_DEVICE_WMMA_GFX12
    using namespace tf::rocm;
    constexpr int kBr = 64, kBc = 64, kD = 72, kDT = 5;
    constexpr int kKLd = 88, kVLd = 72;  // 16-byte aligned LDS strides (22.25 KiB total -> 2 CTAs/CU)
    __shared__ __attribute__((aligned(16))) uint16_t ks[kBc][kKLd];
    __shared__ __attribute__((aligned(16))) uint16_t vt[80][kVLd];

    const int head = blockIdx.y;
    const int q_block = blockIdx.x * kBr;
    const int tid = threadIdx.x, lane = tid & 31;
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int q_local = lane & 15;
    const int koff = 8 * (lane >> 4);
    const int qi = q_block + wave * 16 + q_local;
    const bool live_q = qi < count;
    const long long base = static_cast<long long>(head) * rows + start;

    // Zero-pad D=72..79 rows of vt once before the KV loop.
    if (tid < kBc) {
#pragma unroll
        for (int d = kD; d < 80; ++d) vt[d][tid] = 0;
    }

    // Load Q [16, 80] permanently into registers as 5 bf16x8 B-fragments (lane l holds q = l%16, d = koff + 0..7).
    bf16x8 qf[kDT];
#pragma unroll
    for (int dt = 0; dt < kDT; ++dt) {
        const int d0 = dt * 16 + koff;
        u32x4 bits = {0, 0, 0, 0};
        if (live_q && d0 < kD) {
            bits = *reinterpret_cast<const u32x4*>(q + (base + qi) * kD + d0);
        }
        qf[dt] = __builtin_bit_cast(bf16x8, bits);
    }

    f32x8 o_acc[kDT];
#pragma unroll
    for (int dt = 0; dt < kDT; ++dt) o_acc[dt] = f32x8{};
    float m_cur = -INFINITY, l_cur = 0.0f;
    bool bad = false;

    for (int kv0 = 0; kv0 < count; kv0 += kBc) {
        // Cooperatively stage K [64, 72] into ks[r][0..71] and V [64, 72] transposed into vt[0..71][r].
        // 64 rows * 9 chunks of 8 BF16s = 576 chunks across 128 threads.
#pragma unroll
        for (int it = 0; it < 5; ++it) {
            const int idx = tid + it * 128;
            if (idx >= 576) break;
            const int r = idx / 9, d0 = (idx % 9) * 8;
            const bool valid = (kv0 + r) < count;
            u32x4 kv = {0, 0, 0, 0}, vv = {0, 0, 0, 0};
            if (valid) {
                const long long off = (base + kv0 + r) * kD + d0;
                kv = *reinterpret_cast<const u32x4*>(k + off);
                vv = *reinterpret_cast<const u32x4*>(v + off);
            }
            *reinterpret_cast<u32x4*>(&ks[r][d0]) = kv;
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                vt[d0 + 2 * e][r] = static_cast<uint16_t>(vv[e] & 0xffffu);
                vt[d0 + 2 * e + 1][r] = static_cast<uint16_t>(vv[e] >> 16);
            }
        }
        if (tid < kBc) *reinterpret_cast<u32x4*>(&ks[tid][kD]) = u32x4{0, 0, 0, 0};
        w12_sync<W12Exact>();

        // 1. S^T = K @ Q^T: 4 sub-tiles of 16 keys, contracting over D=80 in 5 steps of 16.
        f32x8 sc[4];
#pragma unroll
        for (int kt = 0; kt < 4; ++kt) sc[kt] = f32x8{};
#pragma unroll
        for (int dt = 0; dt < kDT; ++dt) {
            const int d0 = dt * 16 + koff;
#pragma unroll
            for (int kt = 0; kt < 4; ++kt) {
                const bf16x8 kf = *reinterpret_cast<const bf16x8*>(&ks[kt * 16 + q_local][d0]);
                sc[kt] = W12Step::mma(kf, qf[dt], sc[kt]);
            }
        }

        // 2. Online softmax per query q = l % 16 (shared with partner lane l ^ 16).
        float m_tile = -INFINITY;
#pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            const int k_base = kv0 + kt * 16 + koff;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                if (k_base + e < count) {
                    const float s = bf16_to_float(float_to_bf16(bf16_to_float(float_to_bf16(sc[kt][e])) * scale));
                    sc[kt][e] = s;
                    bad |= !isfinite(s);
                    m_tile = fmaxf(m_tile, s);
                } else {
                    sc[kt][e] = -INFINITY;
                }
            }
        }
        m_tile = fmaxf(m_tile, __shfl_xor(m_tile, 16, 32));
        const float m_new = fmaxf(m_cur, m_tile);
        const float alpha = (m_cur == -INFINITY) ? 0.0f : expf(m_cur - m_new);
        l_cur *= alpha;
#pragma unroll
        for (int dt = 0; dt < kDT; ++dt) o_acc[dt] *= alpha;

        bf16x8 pf[4];
        float l_tile = 0.0f;
#pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            const int k_base = kv0 + kt * 16 + koff;
            u32x4 pbits;
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const float p0 = (k_base + 2 * e < count) ? expf(sc[kt][2 * e] - m_new) : 0.0f;
                const float p1 = (k_base + 2 * e + 1 < count) ? expf(sc[kt][2 * e + 1] - m_new) : 0.0f;
                l_tile += p0 + p1;
                pbits[e] = static_cast<unsigned>(float_to_bf16(p0)) | (static_cast<unsigned>(float_to_bf16(p1)) << 16);
            }
            pf[kt] = __builtin_bit_cast(bf16x8, pbits);
        }
        l_tile += __shfl_xor(l_tile, 16, 32);
        l_cur += l_tile;
        m_cur = m_new;

        // 3. O^T += V^T @ P^T: pf[kt] is already in B-fragment layout for query q = l % 16.
#pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            const int k0 = kt * 16 + koff;
#pragma unroll
            for (int dt = 0; dt < kDT; ++dt) {
                const bf16x8 vf = *reinterpret_cast<const bf16x8*>(&vt[dt * 16 + q_local][k0]);
                o_acc[dt] = W12Step::mma(vf, pf[kt], o_acc[dt]);
            }
        }
        w12_sync<W12Exact>();
    }

    bad = bad || (__shfl_xor(static_cast<int>(bad), 16, 32) != 0) || !isfinite(l_cur) || (l_cur == 0.0f);
    if (live_q) {
        const float inv_l = 1.0f / l_cur;
        const long long dst_base = (static_cast<long long>(start + qi) * heads + head) * kD;
#pragma unroll
        for (int dt = 0; dt < kDT; ++dt) {
            const int d0 = dt * 16 + koff;
            if (d0 >= kD) continue;
            u32x4 obits;
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const uint16_t h0 = float_to_bf16(bad ? NAN : o_acc[dt][2 * e] * inv_l);
                const uint16_t h1 = float_to_bf16(bad ? NAN : o_acc[dt][2 * e + 1] * inv_l);
                obits[e] = static_cast<unsigned>(h0) | (static_cast<unsigned>(h1) << 16);
            }
            *reinterpret_cast<u32x4*>(out + dst_base + d0) = obits;
        }
    }
#else
    (void)q;
    (void)k;
    (void)v;
    (void)out;
    (void)rows;
    (void)heads;
    (void)start;
    (void)count;
    (void)scale;
    __builtin_trap();
#endif
}

}  // namespace
