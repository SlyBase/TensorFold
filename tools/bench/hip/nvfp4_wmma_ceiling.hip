// The BF16 WMMA rate a wide NVFP4 kernel can reach on one gfx12 card, built up one ingredient at a time:
// activation fragments from LDS, NVFP4 dequantization of the weight fragment (quant/nvfp4_wmma.hpp), a barrier every
// record piece, and weight words streamed from memory, at the grid the real shapes launch (128 resident workgroups).
// hipcc -O3 -mno-wavefrontsize64 -DTF_WAVE=32 -DTF_MATRIX=1 --offload-arch=gfx1201 -I zig/kernels/hip
//   tools/bench/hip/nvfp4_wmma_ceiling.hip -o nv4ceiling

#include <hip/hip_runtime.h>

#include <cstdio>

#include "quant/nvfp4_wmma.hpp"

typedef __bf16 bf8 __attribute__((ext_vector_type(8)));
typedef float f8 __attribute__((ext_vector_type(8)));
typedef unsigned u4 __attribute__((ext_vector_type(4)));

// MW row tiles x NT column tiles a wave, WV waves a workgroup. DQ: dequantize the B fragment; BAR: a barrier every
// four steps; GW: B words from memory, one record piece a lane every 16 steps.
template <int MW, int NT, int DQ, int BAR, int GW, int WV>
__global__ void __launch_bounds__(WV * 32) rate(int steps, float* out, const u4* w) {
    constexpr int XS = MW * 256;
    __shared__ u4 xs[XS];
    const int lane = threadIdx.x & 31;
    for (int i = threadIdx.x; i < XS; i += WV * 32) xs[i] = u4{unsigned(i), unsigned(i * 3), 0x3f803f80u, 0x3f803f80u};
    __syncthreads();
    f8 acc[NT][MW];
    for (int n = 0; n < NT; ++n)
        for (int m = 0; m < MW; ++m) acc[n][m] = f8{0, 0, 0, 0, 0, 0, 0, 0};
    const u4 bw = u4{0x3f803f80u ^ lane, 0x3f80u, 0x3f800000u, unsigned(lane)};
    u4 wreg[NT] = {};
    for (int s = 0; s < steps; ++s) {
        if (GW && (s & 15) == 0) {
            for (int n = 0; n < NT; ++n)
                wreg[n] = __builtin_nontemporal_load(w + ((long long)(blockIdx.x * WV + (threadIdx.x >> 5)) * NT + n) * 65536 + (s >> 4) * 128 + lane);
        }
        if (BAR && (s & 3) == 0) __syncthreads();
        bf8 b[NT];
        if (DQ) {
            tf::rocm::Nv4Table tb[NT];
            for (int n = 0; n < NT; ++n) tb[n] = tf::rocm::nv4_table<1>(bw[0] + s * 77 + n);
            for (int n = 0; n < NT; ++n) b[n] = tf::rocm::nv4_dequant(tb[n], GW ? wreg[n][s & 3] : bw[1] * (s + n));
        } else {
            for (int n = 0; n < NT; ++n) b[n] = __builtin_bit_cast(bf8, bw + u4{unsigned(n), unsigned(s), GW ? wreg[n][s & 3] : 0u, 0});
        }
#pragma unroll
        for (int m = 0; m < MW; ++m) {
            const u4 xa = xs[(((s & 15) * MW + m) * 32 + lane) % XS];
#pragma unroll
            for (int n = 0; n < NT; ++n) acc[n][m] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(__builtin_bit_cast(bf8, xa), b[n], acc[n][m]);
        }
    }
    float t = 0;
    for (int n = 0; n < NT; ++n)
        for (int m = 0; m < MW; ++m) t += acc[n][m][lane & 7];
    if (t == 1.2345f) out[0] = t;
}

static u4* g_w;
static float* g_o;

template <int MW, int NT, int DQ, int BAR, int GW, int WV>
static void run(const char* what, int grid, int steps) {
    hipEvent_t a, b;
    (void)hipEventCreate(&a);
    (void)hipEventCreate(&b);
    rate<MW, NT, DQ, BAR, GW, WV><<<grid, WV * 32>>>(steps, g_o, g_w);
    float best = 1e30f;
    for (int r = 0; r < 3; ++r) {
        (void)hipEventRecord(a);
        rate<MW, NT, DQ, BAR, GW, WV><<<grid, WV * 32>>>(steps, g_o, g_w);
        (void)hipEventRecord(b);
        (void)hipEventSynchronize(b);
        float ms;
        (void)hipEventElapsedTime(&ms, a, b);
        best = ms < best ? ms : best;
    }
    const double fl = 2.0 * 4096 * MW * NT * double(steps) * grid * WV;
    printf("%-44s MW=%2d NT=%d waves=%2d grid=%4d  %6.1f TFLOPS\n", what, MW, NT, WV, grid, fl / best / 1e9);
}

int main() {
    (void)hipMalloc(&g_w, 128ull * 16 * 2 * 65536 * 16);
    (void)hipMalloc(&g_o, 4);
    run<8, 2, 0, 0, 0, 8>("WMMA + LDS fragments, full card", 2048, 4096);
    run<8, 2, 1, 0, 0, 8>("+ NVFP4 dequant, full card", 2048, 4096);
    run<8, 2, 0, 0, 0, 8>("WMMA + LDS, 128 workgroups", 128, 2048);
    run<8, 2, 1, 0, 0, 8>("+ dequant, 128 workgroups", 128, 2048);
    run<8, 2, 1, 1, 1, 8>("+ barriers + streamed weights (w128_pair)", 128, 2048);
    run<8, 1, 1, 1, 1, 8>("same, one tile a wave (w128)", 128, 2048);
    run<4, 2, 1, 1, 1, 16>("same, 16 waves of 64 rows", 128, 2048);
    run<16, 1, 1, 1, 1, 8>("same, 256 rows a wave", 128, 2048);
    run<16, 1, 0, 1, 1, 8>("256 rows a wave without dequant", 128, 2048);
    return 0;
}
