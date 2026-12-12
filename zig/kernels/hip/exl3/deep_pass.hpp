#pragma once

// D-deep EXL3 dot2 tile pass: D K-steps of NT tiles in flight a wave, every lane's sum order that of the 1-deep pass.

#include "decode.hpp"

namespace tf_exl3 {

template <int K2, int NT, int D>
struct DeepPass {
    RawTile<K2> pf[D][NT];
    const uint32_t* strip;
    long long stride_k;
    int per_wave;

    // Issue the first D steps' tiles (before the caller stages x, so they land while it rotates).
    __device__ __forceinline__ void start(const uint32_t* s, long long sk, int pw, int lane) {
        strip = s;
        stride_k = sk;
        per_wave = pw;
#pragma unroll
        for (int p = 0; p < D; ++p) {
            if (p < pw) {
#pragma unroll
                for (int t = 0; t < NT; ++t) pf[p][t].fetch(s + p * sk + t * 4 * K2, lane);
            }
        }
    }

    // Sum every step into acc0/acc1 (not reset); xs(j, xlo, xhi) gives step j's two activation pairs.
    template <typename X>
    __device__ __forceinline__ void finish(X xs, int lane, float (&acc0)[NT], float (&acc1)[NT]) {
        for (int j0 = 0; j0 < per_wave; j0 += D) {
#pragma unroll
            for (int p = 0; p < D; ++p) {
                const int j = j0 + p;
                if (j < per_wave) {
                    uint32_t xlo, xhi;
                    xs(j, xlo, xhi);
                    RawTile<K2> cur[NT];
#pragma unroll
                    for (int t = 0; t < NT; ++t) cur[t] = pf[p][t];
                    if (j + D < per_wave) {
                        const uint32_t* np = strip + (long long)(j + D) * stride_k;
#pragma unroll
                        for (int t = 0; t < NT; ++t) pf[p][t].fetch(np + t * 4 * K2, lane);
                    }
#pragma unroll
                    for (int t = 0; t < NT; ++t) {
                        uint32_t q[4];
                        cur[t].decode(lane, q);
                        acc0[t] = dot2(q[0], xlo, acc0[t]);
                        acc0[t] = dot2(q[1], xhi, acc0[t]);
                        acc1[t] = dot2(q[2], xlo, acc1[t]);
                        acc1[t] = dot2(q[3], xhi, acc1[t]);
                    }
                }
            }
        }
    }
};

// One wave's NT=4 tiles t0.. of block nb from K-step kt0 (stored or strip layout), zeroed, D-deep, then k_reduce4.
template <int K2, int D, typename Stage, typename X>
__device__ __forceinline__ void deep_nt4(const uint32_t* T, int K, int N, int strips, int nb, int t0, int kt0,
                                         int per_wave, int lane, Stage stage, X xs, float (&acc0)[4],
                                         float (&acc1)[4]) {
    constexpr int TW = 4 * K2;
    const long long stride_k = strips ? (8LL * TW) : ((long long)(N >> 4) * TW);
    const long long stride_nb = strips ? ((long long)(K >> 4) * 8LL * TW) : (8LL * TW);
    DeepPass<K2, 4, D> pass;
    const uint32_t* strip = T + (long long)nb * stride_nb + (long long)kt0 * stride_k + (long long)t0 * TW;
    pass.start(strip, stride_k, per_wave, lane);
    stage();
#pragma unroll
    for (int t = 0; t < 4; ++t) {
        acc0[t] = 0.f;
        acc1[t] = 0.f;
    }
    pass.finish(xs, lane, acc0, acc1);
#pragma unroll
    for (int t = 0; t < 4; ++t) k_reduce4(acc0[t], acc1[t]);
}

}  // namespace tf_exl3
