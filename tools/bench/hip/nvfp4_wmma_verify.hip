// Whole-verify timing for quant/nvfp4_wmma.hpp (52 distinct layers + lm_head, the real 14.9 GB) and the scalar
// tf_nvfp4_* baseline per shape, on one gfx12 card.
// hipcc -O2 -ffp-contract=off --offload-arch=gfx1201 -I zig/kernels/hip <caps -D flags> nvfp4_wmma_verify.hip -o nv4verify
// ./nv4verify verify [m,...] | ./nv4verify baseline [m,...]

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <vector>

#include "quant/nvfp4_tiles.hpp"
#include "quant/nvfp4_wmma.hpp"

using tf::rocm::Nv4Wmma;

#define CK(x)                                                                                    \
    do {                                                                                         \
        hipError_t e_ = (x);                                                                     \
        if (e_ != hipSuccess) {                                                                  \
            fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, hipGetErrorString(e_));    \
            exit(1);                                                                             \
        }                                                                                        \
    } while (0)

constexpr int H = 6656, F = 19968, QKVG = 8704, Q = 4096, V = 202048, LAYERS = 52;

template <int MT, int MS, int W>
__global__ void __launch_bounds__(256) v_lds(Nv4Wmma a) {
    tf::rocm::nv4_wmma_lds<MT, 1, MS, W>(a);
}
static int g_ms64 = 1, g_ms128 = 1, g_w = 8;

struct Part {
    uint8_t* pack;
    void* out;
    float global;
    int n, ldo;
};

// The launch policy of zig/src/hip/launches/nvfp4_wmma.zig: register path to 16 rows, LDS path past it.
static void go(const void* x, int m, int k, const Part* parts, int np, int epi, hipStream_t s) {
    const int width = epi == 0 ? 4 : 2;
    const int slice = 128;
    for (int done = 0; done < m; done += slice) {
        const int rows = std::min(slice, m - done);
        const bool pair = rows <= 32 && (epi == 2 || k >= 16384);
        Nv4Wmma a{};
        a.x = static_cast<const char*>(x) + static_cast<size_t>(done) * k * 2;
        a.ldx = k;
        a.m = rows;
        a.k = k;
        a.members = np;
        a.epi = epi;
        const int cols = pair && epi != 2 ? 32 : 16;
        int tiles = 0;
        for (int i = 0; i < np; ++i) {
            auto& M = a.mem[i];
            M.pack = parts[i].pack;
            M.out = static_cast<char*>(parts[i].out) + static_cast<size_t>(done) * parts[i].ldo * width;
            M.global = parts[i].global;
            M.n = parts[i].n;
            M.ldo = parts[i].ldo;
            if (!(epi == 2 && i == 1)) tiles += parts[i].n / cols;
            M.tiles = tiles;
        }
        a.tiles = tiles;
        const int which = rows <= 16 ? 0 : rows <= 32 ? 1 : rows <= 64 ? 2 : 3;
        const int ms = which == 2 ? g_ms64 : which == 3 ? g_ms128 : 1;
        const int per = which == 0 ? 4 : which == 1 ? 8 : g_w / (ms * (epi == 2 ? 2 : 1));
        const int grid = (tiles + per - 1) / per;
        if (which == 0) {
            if (pair) tf_nv4_r16_pair<<<grid, 128, 0, s>>>(a);
            else tf_nv4_r16<<<grid, 128, 0, s>>>(a);
        } else if (which == 1) {
            if (pair) tf_nv4_r32_pair<<<grid, 256, 0, s>>>(a);
            else tf_nv4_r32<<<grid, 256, 0, s>>>(a);
        } else if (g_w == 8) {
            if (which == 2) {
                if (ms == 1) v_lds<4, 1, 8><<<grid, 256, 0, s>>>(a);
                else v_lds<4, 2, 8><<<grid, 256, 0, s>>>(a);
            } else {
                if (ms == 1) v_lds<8, 1, 8><<<grid, 256, 0, s>>>(a);
                else v_lds<8, 2, 8><<<grid, 256, 0, s>>>(a);
            }
        } else {
            if (which == 2) {
                if (ms == 1) v_lds<4, 1, 4><<<grid, 128, 0, s>>>(a);
                else v_lds<4, 2, 4><<<grid, 128, 0, s>>>(a);
            } else {
                if (ms == 1) v_lds<8, 1, 4><<<grid, 128, 0, s>>>(a);
                else v_lds<8, 2, 4><<<grid, 128, 0, s>>>(a);
            }
        }
    }
}

// Random bytes: constant fills can read faster than real weights. Scale bytes have their top bits cleared so no NaN.
__global__ void fill_random(uint32_t* p, size_t words, uint32_t seed) {
    for (size_t i = blockIdx.x * 256ull + threadIdx.x; i < words; i += gridDim.x * 256ull) {
        uint32_t x = static_cast<uint32_t>(i) * 2654435761u ^ seed;
        x ^= x >> 15;
        x *= 2246822519u;
        x ^= x >> 13;
        x *= 3266489917u;
        x ^= x >> 16;
        p[i] = x;
    }
}
__global__ void tame_scales(uint8_t* p, size_t records) {
    for (size_t i = blockIdx.x * 256ull + threadIdx.x; i < records * 256; i += gridDim.x * 256ull) {
        uint8_t* b = p + (i / 256) * 2304 + 2048 + i % 256;
        *b = static_cast<uint8_t>(0x20 + (*b & 0x1f));
    }
}
static uint32_t g_seed = 1;
static uint8_t* make_pack(int n, int k) {
    uint8_t* p;
    const size_t bytes = static_cast<size_t>(n) * k / 16 * 9;
    CK(hipMalloc(&p, bytes));
    fill_random<<<4096, 256>>>(reinterpret_cast<uint32_t*>(p), bytes / 4, g_seed++ * 0x9e3779b9u);
    tame_scales<<<4096, 256>>>(p, bytes / 2304);
    CK(hipDeviceSynchronize());
    return p;
}

static float timed(hipStream_t s, int reps, const std::function<void()>& f) {
    hipEvent_t e0, e1;
    CK(hipEventCreate(&e0));
    CK(hipEventCreate(&e1));
    f();
    CK(hipStreamSynchronize(s));
    std::vector<float> t;
    for (int r = 0; r < reps; ++r) {
        CK(hipEventRecord(e0, s));
        f();
        CK(hipEventRecord(e1, s));
        CK(hipEventSynchronize(e1));
        float ms;
        CK(hipEventElapsedTime(&ms, e0, e1));
        t.push_back(ms);
    }
    std::sort(t.begin(), t.end());
    return t[t.size() / 2];
}

static void verify(const std::vector<int>& ms) {
    hipStream_t s;
    CK(hipStreamCreate(&s));
    struct Layer {
        uint8_t *qkvg, *o, *gate, *up, *down;
    };
    std::vector<Layer> L(LAYERS);
    for (auto& l : L) {
        l.qkvg = make_pack(QKVG, H);
        l.o = make_pack(H, Q);
        l.gate = make_pack(F, H);
        l.up = make_pack(F, H);
        l.down = make_pack(H, F);
    }
    uint8_t* head = make_pack(V, H);
    const int MM = 128;
    void *xh, *xq, *xf, *oq, *oh, *of, *ol;
    CK(hipMalloc(&xh, MM * H * 2));
    CK(hipMalloc(&xq, MM * Q * 2));
    CK(hipMalloc(&xf, MM * F * 2));
    CK(hipMemset(xh, 0x3c, MM * H * 2));  // activations stay cached; their values do not matter to the timing
    CK(hipMemset(xq, 0x3c, MM * Q * 2));
    CK(hipMemset(xf, 0x3c, MM * F * 2));
    CK(hipMalloc(&oq, MM * QKVG * 2));
    CK(hipMalloc(&oh, MM * H * 4));
    CK(hipMalloc(&of, MM * F * 2));
    CK(hipMalloc(&ol, static_cast<size_t>(MM) * V * 4));
    const double layer_bytes = (static_cast<double>(QKVG) * H + static_cast<double>(H) * Q + 2.0 * F * H + static_cast<double>(H) * F) * 9 / 16;
    const double head_bytes = static_cast<double>(V) * H * 9 / 16;
    const double total = layer_bytes * LAYERS + head_bytes;
    printf("whole verify: %d layers x %.1f MB + lm_head %.1f MB = %.3f GB; roof at 635 GB/s %.2f ms\n", LAYERS, layer_bytes / 1e6,
           head_bytes / 1e6, total / 1e9, total / 635e6);
    for (int m : ms) {
        auto layer = [&](const Layer& l) {
            Part pq{l.qkvg, oq, 0.01f, QKVG, QKVG};
            go(xh, m, H, &pq, 1, 1, s);
            Part po{l.o, oh, 0.01f, H, H};
            go(xq, m, Q, &po, 1, 0, s);
            Part pg[2] = {{l.gate, of, 0.01f, F, F}, {l.up, of, 0.01f, F, F}};
            go(xh, m, H, pg, 2, 2, s);
            Part pd{l.down, oh, 0.01f, H, H};
            go(xf, m, F, &pd, 1, 0, s);
        };
        Part ph{head, ol, 0.01f, V, V};
        const float one = timed(s, 5, [&] { layer(L[0]); });
        const float all = timed(s, 5, [&] {
            for (auto& l : L) layer(l);
            go(xh, m, H, &ph, 1, 0, s);
        });
        const float hd = timed(s, 5, [&] { go(xh, m, H, &ph, 1, 0, s); });
        printf("  m=%3d  verify %7.3f ms (%5.1f%% of roof)  52 layers %7.3f ms  lm_head %6.3f ms  one layer (warm-ish) %6.1f us\n", m, all,
               total / 635e6 / all * 100, all - hd, hd, one * 1000);
    }
}

static void baseline(const std::vector<int>& ms) {
    hipStream_t s;
    CK(hipStreamCreate(&s));
    struct Sh {
        const char* name;
        int n, k;
    } shapes[] = {{"qkvg", QKVG, H}, {"o", H, Q}, {"gateup", 2 * F, H}, {"down", H, F}};
    for (auto sh : shapes) {
        const size_t cb = static_cast<size_t>(sh.n) * sh.k / 2, tb = static_cast<size_t>(sh.n) * sh.k / 16 * 2;
        const int copies = std::max<int>(8, static_cast<int>((512ull << 20) / (cb + tb) + 1));
        std::vector<uint8_t*> c(copies), t(copies), p(copies);
        for (int i = 0; i < copies; ++i) {
            CK(hipMalloc(&c[i], cb));
            CK(hipMalloc(&t[i], tb));
            fill_random<<<4096, 256>>>(reinterpret_cast<uint32_t*>(c[i]), cb / 4, g_seed++);
            CK(hipMemset(t[i], 0x3f, tb));
            p[i] = make_pack(sh.n, sh.k);
        }
        void *x, *out;
        CK(hipMalloc(&x, 128 * sh.k * 2));
        CK(hipMemset(x, 0x3c, 128 * sh.k * 2));
        CK(hipMalloc(&out, static_cast<size_t>(128) * sh.n * 4));
        const double wb = static_cast<double>(sh.n) * sh.k * 9 / 16;
        for (int m : ms) {
            tf::rocm::Nvfp4 a{};
            a.x = x;
            a.scale.p = nullptr;
            a.scale.kind = 1;
            a.out = static_cast<float*>(out);
            a.m = m;
            a.n = sh.n;
            a.k = sh.k;
            a.group = 16;
            a.global = 0.01f;
            const float ms_old = timed(s, 3, [&] {
                for (int i = 0; i < copies; ++i) {
                    a.words = reinterpret_cast<const uint32_t*>(c[i]);
                    a.scale.p = t[i];
                    if (m == 1) tf_nvfp4_col1<<<(sh.n + 255) / 256, 256, 0, s>>>(a);
                    else if (m == 2) tf_nvfp4_col2<<<(sh.n + 255) / 256, 256, 0, s>>>(a);
                    else if (m == 3) tf_nvfp4_col3<<<(sh.n + 255) / 256, 256, 0, s>>>(a);
                    else if (m == 4) tf_nvfp4_col4<<<(sh.n + 255) / 256, 256, 0, s>>>(a);
                    else tf_nvfp4_gemm<<<dim3((sh.n + 63) / 64, (m + 63) / 64), 256, 0, s>>>(a);
                }
            }) / copies;
            const float ms_new = timed(s, 3, [&] {
                for (int i = 0; i < copies; ++i) {
                    Part pp{p[i], out, 0.01f, sh.n, sh.n};
                    go(x, m, sh.k, &pp, 1, 0, s);
                }
            }) / copies;
            printf("  %-7s m=%3d  scalar tf_nvfp4 %8.1f us (%5.1f%% of 635, BF16-table bytes %5.1f%%)  wmma %7.1f us (%5.1f%%)  x%.1f\n", sh.name,
                   m, ms_old * 1000, wb / (ms_old * 1e-3) / 635e9 * 100, (cb + tb) / (ms_old * 1e-3) / 635e9 * 100, ms_new * 1000,
                   wb / (ms_new * 1e-3) / 635e9 * 100, ms_old / ms_new);
        }
        for (int i = 0; i < copies; ++i) {
            CK(hipFree(c[i]));
            CK(hipFree(t[i]));
            CK(hipFree(p[i]));
        }
        CK(hipFree(x));
        CK(hipFree(out));
    }
}

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IOLBF, 0);
    if (argc < 2) {
        fprintf(stderr, "usage: %s verify|baseline [m,...]\n", argv[0]);
        return 2;
    }
    std::vector<int> ms = {1, 2, 4, 8, 16, 32, 64, 128};
    if (argc > 2) {
        ms.clear();
        for (char* p = argv[2]; *p;) {
            ms.push_back(strtol(p, &p, 10));
            if (*p == ',') ++p;
        }
    }
    if (argc > 3) g_ms64 = atoi(argv[3]);
    if (argc > 4) g_ms128 = atoi(argv[4]);
    if (argc > 5) g_w = atoi(argv[5]);
    if (!strcmp(argv[1], "verify")) verify(ms);
    else baseline(ms);
    return 0;
}
