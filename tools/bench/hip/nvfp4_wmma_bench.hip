// Cold microbench and exactness check for quant/nvfp4_wmma.hpp on one gfx12 card.
// hipcc -O3 --offload-arch=gfx1201 -I zig/kernels/hip tools/bench/hip/nvfp4_wmma_bench.hip -o nv4bench
// ./nv4bench [shape ...]: shape = name:N:K[:members[:epi]]; prints us, GB/s of weight bytes, exactness, invariance.

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "quant/nvfp4_tiles.hpp"
#include "quant/nvfp4_wmma.hpp"

using tf::rocm::Nv4Wmma;

#define CK(x)                                                                         \
    do {                                                                              \
        hipError_t e_ = (x);                                                          \
        if (e_ != hipSuccess) {                                                       \
            fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, hipGetErrorString(e_)); \
            exit(1);                                                                  \
        }                                                                             \
    } while (0)

__global__ void __launch_bounds__(256) bench_pack(const uint8_t* c, const uint8_t* s, uint8_t* p, int n, int k) {
    tf::rocm::nv4_pack(c, s, p, n, k);
}

// The kernel's weight reads alone (no dequant, no WMMA): the access pattern's own roof. V = 16-byte loads a lane makes
// per row visit (native layout); V = 0 reads the same bytes as one contiguous stream a wave (a repacked layout).
template <int V>
__global__ void __launch_bounds__(256) bench_pattern(Nv4Wmma a, int tiles) {
    using namespace tf::rocm;
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5, c16 = lane & 15, h = lane >> 4;
    const long long krow = a.k / 2, srow = a.k / 16;
    const int col = blockIdx.x * 16;
    unsigned acc = 0;
    if constexpr (V == 0) {
        const long long bytes = 16 * (krow + srow) / 16;  // u32x4 a tile
        const long long c0 = 0, c1 = bytes;
        const nv4_u32x4* p = reinterpret_cast<const nv4_u32x4*>(a.mem[0].pack) + col * (krow + srow) / 16;
        for (long long i = c0 + lane; i < c1; i += 32 * 4) {
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                if (i + u * 32 < c1) {
                    nv4_u32x4 v = __builtin_nontemporal_load(p + i + u * 32);
                    acc ^= v[0] ^ v[1] ^ v[2] ^ v[3];
                }
            }
        }
    } else {
        const int span = 32 * V;  // K a lane half covers a visit
        const int blocks = a.k / (2 * span), b0 = 0, b1 = blocks;
        const nv4_u32x4* wp = reinterpret_cast<const nv4_u32x4*>(a.mem[0].pack + (col + c16) * krow + h * span / 2);
        const unsigned char* sp = a.mem[0].pack + (col + c16) * srow + h * span / 16;
        for (int b = b0; b < b1; ++b) {
#pragma unroll
            for (int q = 0; q < V; ++q) {
                nv4_u32x4 v = __builtin_nontemporal_load(wp + b * V * 2 + q);
                acc ^= v[0] ^ v[1] ^ v[2] ^ v[3];
            }
#pragma unroll
            for (int q = 0; q < V / 4; ++q) {
                nv4_u32x2 sv = __builtin_nontemporal_load(reinterpret_cast<const nv4_u32x2*>(sp + b * span / 8) + q);
                acc ^= sv[0] ^ sv[1];
            }
        }
    }
    if (acc == 0x12345678u) static_cast<float*>(a.mem[0].out)[0] = 1.f;
}

// A plain grid-stride read of the same bytes: what one launch of this size can reach at all.
__global__ void __launch_bounds__(256) bench_linear(const tf::rocm::nv4_u32x4* p, long long n, unsigned* out) {
    unsigned acc = 0;
    for (long long i = blockIdx.x * 256ll + threadIdx.x; i < n; i += gridDim.x * 256ll) {
        tf::rocm::nv4_u32x4 v = __builtin_nontemporal_load(p + i);
        acc ^= v[0] ^ v[1] ^ v[2] ^ v[3];
    }
    if (acc == 0x12345678u) out[0] = acc;
}

static double e4m3(uint8_t b) {
    int s = b >> 7, e = (b >> 3) & 15, m = b & 7;
    double v = e == 0 ? std::ldexp(m / 8.0, -6) : std::ldexp(1 + m / 8.0, e - 7);
    return s ? -v : v;
}
static double e2m1(int c) {
    static const double l[8] = {0, 0.5, 1, 1.5, 2, 3, 4, 6};
    return (c & 8) ? -l[c & 7] : l[c & 7];
}
static float bf2f(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}
static uint16_t f2bf(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    return static_cast<uint16_t>((u + ((u >> 16) & 1u) + 0x7fffu) >> 16);
}

struct Shape {
    std::string name;
    int n, k, members, epi;
};

static uint64_t rng = 0x9e3779b97f4a7c15ull;
static uint32_t rnd() {
    rng ^= rng << 13;
    rng ^= rng >> 7;
    rng ^= rng << 17;
    return static_cast<uint32_t>(rng >> 16);
}


// The launch policy of zig/src/hip/launches/nvfp4_wmma.zig: one tile a wave on eight-wave workgroups, SwiGLU's gate
// and up meeting in LDS except at 17 to 32 rows, where one wave reads both.
// The launch policy of zig/src/hip/launches/nvfp4_wmma.zig. Up to 64 rows: one tile a wave on eight-wave
// workgroups (four up to 16 rows), SwiGLU's gate and up meeting in LDS except at 17 to 32 rows, where one wave reads both. More rows: the
// wide kernels with row slices in the grid, picked by tile count.
enum Kind { R16, R32, R32_PAIR, R64, W64, W128, W128_PAIR };
static Kind choose(int m, int epi, int tiles16) {
    if (m <= 16) return R16;
    if (m <= 32) return epi == 2 ? R32_PAIR : R32;
    if (m <= 64) return R64;
    if (epi == 2 || tiles16 >= 2048 || (tiles16 <= 480 && m > 128)) return W128_PAIR;
    return tiles16 > 480 ? W64 : W128;
}
// Columns one tile unit covers: two tiles for the pair kernel off SwiGLU.
static int unit_cols(Kind k, int epi) { return k == W128_PAIR && epi != 2 ? 32 : 16; }

static void launch(const Nv4Wmma& a, Kind k, hipStream_t s) {
    if (k <= R64) {
        const int waves = k == R16 ? 4 : 8;
        const int per = a.epi == 2 && k != R32_PAIR ? waves / 2 : waves;
        const int grid = (a.tiles + per - 1) / per;
        if (k == R16) tf_nv4_r16<<<grid, 128, 0, s>>>(a);
        else if (k == R32) tf_nv4_r32<<<grid, 256, 0, s>>>(a);
        else if (k == R32_PAIR) tf_nv4_r32_pair<<<grid, 256, 0, s>>>(a);
        else tf_nv4_r64<<<grid, 256, 0, s>>>(a);
        return;
    }
    const int rows = k == W64 ? 64 : 128, slices = (a.m + rows - 1) / rows;
    const int grid = (a.tiles + 7) / 8 * slices;
    if (k == W64) tf_nv4_w64<<<grid, 256, 0, s>>>(a);
    else if (k == W128) tf_nv4_w128<<<grid, 256, 0, s>>>(a);
    else tf_nv4_w128_pair<<<grid, 256, 0, s>>>(a);
}

int main(int argc, char** argv) {
    std::vector<Shape> shapes;
    const char* defs[] = {"qkvg:8704:6656", "qg:8192:6656:2", "kv:512:6656:2", "o:6656:4096", "gateup:39936:6656:2:2",
                          "gu_plain:39936:6656:2", "down:6656:19968", "lm_head:202048:6656", "dkv:2048:6656:2"};
    std::vector<std::string> args;
    int reps = 20;
    std::vector<int> ms = {1, 2, 4, 8, 16, 32, 64, 128, 256};
    bool check = true;
    for (int i = 1; i < argc; ++i) {
        std::string s = argv[i];
        if (s.rfind("--reps=", 0) == 0) reps = atoi(s.c_str() + 7);
        else if (s == "--nocheck") check = false;
        else if (s.rfind("--m=", 0) == 0) {
            ms.clear();
            for (char* p = argv[i] + 4; *p;) {
                ms.push_back(strtol(p, &p, 10));
                if (*p == ',') ++p;
            }
        } else args.push_back(s);
    }
    if (args.empty())
        for (auto d : defs) args.push_back(d);
    for (auto& s : args) {
        Shape sh{"", 0, 0, 1, 0};
        char nm[64];
        int n = 0, k = 0, mem = 1, epi = 0;
        int got = sscanf(s.c_str(), "%63[^:]:%d:%d:%d:%d", nm, &n, &k, &mem, &epi);
        if (got < 3) {
            fprintf(stderr, "bad shape %s\n", s.c_str());
            return 2;
        }
        sh.name = nm;
        sh.n = n;
        sh.k = k;
        sh.members = mem;
        sh.epi = epi;
        shapes.push_back(sh);
    }

    setvbuf(stdout, nullptr, _IOLBF, 0);
    hipStream_t st;
    CK(hipStreamCreate(&st));
    hipEvent_t e0, e1;
    CK(hipEventCreate(&e0));
    CK(hipEventCreate(&e1));
    const int MMAX = 256;

    for (const Shape& sh : shapes) {
        const int N = sh.n, K = sh.k, mem = sh.members;
        const int nper = N / mem;  // columns a member
        const size_t cbytes = static_cast<size_t>(N) * K / 2, sbytes = static_cast<size_t>(N) * K / 16;
        const size_t wbytes = cbytes + sbytes;
        const int L = std::max<int>(8, static_cast<int>((512ull << 20) / wbytes + 1));
        std::vector<uint8_t> hc(cbytes), hs(sbytes);
        for (auto& b : hc) b = static_cast<uint8_t>(rnd());
        for (auto& b : hs) {
            uint32_t r = rnd() % 64;
            b = r == 0 ? 0 : static_cast<uint8_t>(0x18 + rnd() % 0x30);
        }
        std::vector<float> globals(mem);
        for (int i = 0; i < mem; ++i) globals[i] = 0.0003f * (i + 1);
        std::vector<uint16_t> hx(static_cast<size_t>(MMAX) * K);
        for (auto& v : hx) v = f2bf((static_cast<int>(rnd() % 20001) - 10000) / 2500.0f);

        std::vector<uint8_t*> dc(L);
        uint8_t *tc, *ts;
        CK(hipMalloc(&tc, cbytes));
        CK(hipMalloc(&ts, sbytes));
        CK(hipMemcpy(tc, hc.data(), cbytes, hipMemcpyHostToDevice));
        CK(hipMemcpy(ts, hs.data(), sbytes, hipMemcpyHostToDevice));
        const long long pth = static_cast<long long>(N / 16) * (K / 256) * 32;
        for (int l = 0; l < L; ++l) {
            CK(hipMalloc(&dc[l], cbytes + sbytes));
            bench_pack<<<static_cast<unsigned>((pth + 255) / 256), 256, 0, st>>>(tc, ts, dc[l], N, K);
        }
        CK(hipStreamSynchronize(st));
        CK(hipFree(tc));
        CK(hipFree(ts));
        void* dx;
        CK(hipMalloc(&dx, hx.size() * 2));
        CK(hipMemcpy(dx, hx.data(), hx.size() * 2, hipMemcpyHostToDevice));
        const int osz = sh.epi == 0 ? 4 : 2;
        const int ocols = sh.epi == 2 ? nper : N;
        void* dout;
        CK(hipMalloc(&dout, static_cast<size_t>(MMAX) * N * 4));

        auto make = [&](int l, int m) {
            Nv4Wmma a{};
            a.x = dx;
            a.ldx = K;
            a.m = m;
            a.k = K;
            a.members = sh.epi == 2 ? 2 : mem;
            a.epi = sh.epi;
            int tiles = 0;
            const int cols_per = unit_cols(choose(m, sh.epi, (sh.epi == 2 ? nper : N) / 16), sh.epi);
            for (int i = 0; i < a.members; ++i) {
                auto& M = a.mem[i];
                M.pack = dc[l] + static_cast<size_t>(i) * nper * K / 16 * 9;
                M.global = globals[i];
                M.n = nper;
                M.ldo = ocols;
                M.out = static_cast<char*>(dout) + static_cast<size_t>(sh.epi == 2 ? 0 : i * nper) * osz;
                if (sh.epi != 2 || i == 0) tiles += nper / cols_per;
                M.tiles = tiles;
            }
            if (sh.epi == 2) a.mem[1].tiles = tiles;
            a.tiles = tiles;
            return std::make_pair(a, choose(m, sh.epi, (sh.epi == 2 ? nper : N) / 16));
        };

        // exactness and row invariance
        std::vector<std::vector<uint8_t>> outs;
        double worst = 0;
        long long bad = 0;
        if (check) {
            for (int m : ms) {
                auto [a, kind] = make(0, m);
                CK(hipMemsetAsync(dout, 0xff, static_cast<size_t>(MMAX) * N * 4, st));
                launch(a, kind, st);
                CK(hipStreamSynchronize(st));
                std::vector<uint8_t> o(static_cast<size_t>(m) * ocols * osz);
                CK(hipMemcpy(o.data(), dout, o.size(), hipMemcpyDeviceToHost));
                outs.push_back(o);
            }
            // invariance: row r of every m equals the widest run's row r
            const auto& wide = outs.back();
            for (size_t i = 0; i < ms.size(); ++i) {
                const size_t rb = static_cast<size_t>(ocols) * osz;
                for (int r = 0; r < ms[i]; ++r) bad += memcmp(outs[i].data() + r * rb, wide.data() + r * rb, rb) != 0;
            }
            // f64 reference on sampled columns of the widest run
            const int mw = ms.back();
            const int csample = std::min(ocols, 384);
            for (int ci = 0; ci < csample; ++ci) {
                const int col = static_cast<int>((static_cast<long long>(ci) * 7919) % ocols);
                for (int r = 0; r < mw; r += std::max(1, mw / 8)) {
                    double ref[2], mag[2];
                    const int parts = sh.epi == 2 ? 2 : 1;
                    for (int p = 0; p < parts; ++p) {
                        const int gcol = sh.epi == 2 ? p * nper + col : col;
                        const int mi = gcol / nper;
                        double acc = 0, ab = 0;
                        for (int j = 0; j < K; ++j) {
                            uint8_t byte = hc[static_cast<size_t>(gcol) * K / 2 + j / 2];
                            int code = (j & 1) ? byte >> 4 : byte & 15;
                            double w = e2m1(code) * e4m3(hs[static_cast<size_t>(gcol) * K / 16 + j / 16]);
                            double t = w * bf2f(hx[static_cast<size_t>(r) * K + j]);
                            acc += t;
                            ab += std::fabs(t);
                        }
                        ref[p] = acc * globals[mi];
                        mag[p] = ab * globals[mi];
                    }
                    const double u = std::ldexp(1.0, -24);
                    const double gam = (K / 16.0 + 32) * u;
                    double got, want, bound;
                    if (sh.epi == 2) {
                        uint16_t b;
                        memcpy(&b, wide.data() + (static_cast<size_t>(r) * ocols + col) * 2, 2);
                        got = bf2f(b);
                        double g = ref[0], up = ref[1];
                        double sg = 1 / (1 + std::exp(-g));
                        want = g * sg * up;
                        double dsil = std::fabs(sg * (1 + g * (1 - sg)));
                        bound = gam * (mag[0] * dsil * std::fabs(up) + mag[1] * std::fabs(g * sg)) + std::fabs(want) * (std::ldexp(1.0, -8) + 1e-6);
                    } else if (sh.epi == 1) {
                        uint16_t b;
                        memcpy(&b, wide.data() + (static_cast<size_t>(r) * ocols + col) * 2, 2);
                        got = bf2f(b);
                        want = ref[0];
                        bound = gam * mag[0] + std::fabs(want) * std::ldexp(1.0, -8);
                    } else {
                        float f;
                        memcpy(&f, wide.data() + (static_cast<size_t>(r) * ocols + col) * 4, 4);
                        got = f;
                        want = ref[0];
                        bound = gam * mag[0] + std::fabs(want) * u;
                    }
                    const double ratio = std::fabs(got - want) / std::max(bound, 1e-30);
                    worst = std::max(worst, std::isfinite(got) ? ratio : 1e30);
                }
            }
        }

        printf("%-9s N=%6d K=%5d mem=%d epi=%d L=%d  exact(f64 bound ratio max)=%.3f %s  invariance mismatched rows=%lld %s\n",
               sh.name.c_str(), N, K, mem, sh.epi, L, worst, worst <= 1 ? "PASS" : "FAIL", bad,
               bad == 0 ? "PASS" : "FAIL");
        {
            std::vector<std::pair<Nv4Wmma, Kind>> as;
            for (int l = 0; l < L; ++l) as.push_back(make(l, 1));
            const int pt = N / 16;
            for (int v : {0, -1, -2}) {
            std::vector<float> t;
            for (int rr = 0; rr < 5; ++rr) {
                CK(hipEventRecord(e0, st));
                for (int i = 0; i < reps; ++i)
                    for (int l = 0; l < L; ++l) {
                        if (v == 4) bench_pattern<4><<<pt, 32, 0, st>>>(as[l].first, pt);
                        if (v == 8) bench_pattern<8><<<pt, 32, 0, st>>>(as[l].first, pt);
                        if (v == 16) bench_pattern<16><<<pt, 32, 0, st>>>(as[l].first, pt);
                        if (v == 0) bench_pattern<0><<<pt, 32, 0, st>>>(as[l].first, pt);
                        if (v < 0) bench_linear<<<v == -1 ? 1024 : 4096, 256, 0, st>>>(reinterpret_cast<const tf::rocm::nv4_u32x4*>(dc[l]), static_cast<long long>(wbytes / 16), static_cast<unsigned*>(dout));
                    }
                CK(hipEventRecord(e1, st));
                CK(hipEventSynchronize(e1));
                float ms_;
                CK(hipEventElapsedTime(&ms_, e0, e1));
                t.push_back(ms_ * 1000.f / (reps * L));
            }
            std::sort(t.begin(), t.end());
            printf("  pattern V=%2d %8.2f us  %6.1f GB/s  %5.1f%% of 635\n", v, t[2], wbytes / t[2] / 1e3, wbytes / t[2] / 1e3 / 635 * 100);
            }
        }
        for (int m : ms) {
            std::vector<std::pair<Nv4Wmma, Kind>> as;
            for (int l = 0; l < L; ++l) as.push_back(make(l, m));
            for (int l = 0; l < L; ++l) launch(as[l].first, as[l].second, st);
            CK(hipStreamSynchronize(st));
            std::vector<float> t;
            for (int rr = 0; rr < 5; ++rr) {
                CK(hipEventRecord(e0, st));
                for (int i = 0; i < reps; ++i)
                    for (int l = 0; l < L; ++l) launch(as[l].first, as[l].second, st);
                CK(hipEventRecord(e1, st));
                CK(hipEventSynchronize(e1));
                float ms_;
                CK(hipEventElapsedTime(&ms_, e0, e1));
                t.push_back(ms_ * 1000.f / (reps * L));
            }
            std::sort(t.begin(), t.end());
            const double us = t[2];
            printf("  M=%3d  %8.2f us  %6.1f GB/s  %5.1f%% of 635\n", m, us, wbytes / us / 1e3, wbytes / us / 1e3 / 635 * 100);
        }
        for (int l = 0; l < L; ++l) {
            CK(hipFree(dc[l]));
        }
        CK(hipFree(dx));
        CK(hipFree(dout));
    }
    return 0;
}
