# ModelOpt NVFP4 W4A16 WMMA decode and verify GEMM on gfx1201

Kernel `zig/kernels/hip/quant/nvfp4_wmma.hpp`, launch `zig/src/hip/launches/nvfp4_wmma.zig`.
Benches `tools/bench/hip/nvfp4_wmma_bench.hip` (per shape) and `tools/bench/hip/nvfp4_wmma_verify.hip` (whole verify, baseline).

## Setup

- One AMD Radeon AI PRO R9700 (gfx1201, 32 GiB, stock 300 W), ROCm 7 hipcc, `-O2 -ffp-contract=off`, wave32.
- Measured roof: 635 GB/s DRAM (nontemporal 16-byte reads over 12 × 512 MiB), BF16 WMMA 196 TFLOPS.
- Shapes are Muse-Glimmer-1.5-30B's: hidden 6656, ffn 19968, q|k|v|gate 8704, o 6656 × 4096, vocab 202048.
- Cold: per shape at least 8 distinct weight copies totalling at least 512 MiB, rotated across back-to-back launches.
  Whole verify: 52 distinct layers plus lm_head, 14.911 GB of random weights, the model's own byte count.
- Weight bytes are n × k × 9 / 16 (codes and E4M3 scales); % of roof = those bytes / time / 635 GB/s.

## Whole verify (`verify.txt`)

Four launches a layer (q|k|v|gate BF16, o f32, gate|up with the SwiGLU epilogue, down f32), 52 layers, then lm_head.

| rows | ms | % of 23.48 ms roof |
|---:|---:|---:|
| 1 | 25.22 | 93.1 |
| 2 | 25.28 | 92.9 |
| 4 | 25.38 | 92.5 |
| 8 | 25.61 | 91.7 |
| 16 | 26.00 | 90.3 |
| 32 | 28.23 | 83.2 |
| 64 | 39.71 | 59.1 |
| 128 | 80.98 | 29.0 (BF16 WMMA compute roof 34.6 ms: 43%) |

Rows 1 to 16 stay within 3% of each other, flat on bandwidth. The bend starts past 32 rows. By 64 rows the
time follows compute: per-wave dequantization plus WMMA, with one wave a 16-column tile (416 tiles for o and down).

## Per shape (`shapes.txt`)

Exactness and invariance are checked on every shape. f64 reference with BF16 dequantization:
max |error| / (Σ|term| · (k/16 + 32) · 2⁻²⁴ plus the output's rounding) is ≤ 0.005 for f32 out and 0.755 for SwiGLU BF16.
Invariance: 0 rows differ in bits across m = 1, 2, 4, 8, 16, 32, 64, 128, on every launch path.

One path serves all rows: eight waves a workgroup share the activation block in LDS, and each wave streams one 16-column
tile's records (two blocks prefetched). SwiGLU exchanges gate and up between wave halves through LDS, except at 17–32
rows, where one wave computes both tiles. An LDS-free register path was measured slower at every row count and removed.

| shape | m=1 | m=16 | m=32 | m=64 | m=128 |
|---|---:|---:|---:|---:|---:|
| gate\|up + SwiGLU 2×19968×6656 | 93.5% | 90.6% | 89.9% | 58.5% | 28.0% |
| gate\|up plain 2×19968×6656 | 93.2% | 89.4% | 76.4% | 58.3% | 28.6% |
| down 6656×19968 | 96.1% | 95.2% | 74.4% | 48.9% | 25.8% |
| q\|k\|v\|gate 8704×6656 | 89.0% | 84.8% | 67.7% | 45.1% | 19.5% |
| q\|gate 2×4096×6656 | 90.5% | 88.9% | 79.8% | 53.7% | 28.5% |
| o 6656×4096 | 81.3% | 77.6% | 64.6% | 44.0% | 23.8% |
| lm_head 202048×6656 (8 rotating copies) | 82.1% | 76.3% | 73.4% | 55.5% | 27.9% |
| k\|v 2×256×6656 | 14.3% | 14.0% | 10.4% | 7.1% | 2.7% |
| drafter k\|v 2×1024×6656 | 53.9% | 52.7% | 39.5% | 26.9% | 10.4% |

Read-pattern ceilings from the same buffers: on the 17 MB o, a plain linear read reaches 89% and the record pattern 87%.
o is limited by launch ramp and drain, not by its loop. lm_head reaches 98% inside the whole verify (1.21 ms), where it
is one buffer read once. Rotating 8 × 757 MB copies costs it the difference in this table.
A lone small projection, such as k|v (1.7 MB) or drafter k|v, cannot fill the card. Group it with its q (and gate) in one launch.

## Layout finding

The checkpoint layout (codes (n, k/2), scales (n, k/16)) gives each wave 16 rows × 128-byte visits.
The read pattern alone, with no math, then reaches 33–60% of roof; 512-byte visits reach 79–87%.
The load-time records (`pack`, same bytes) stream one contiguous region a wave and reach 86–99%.

## Baseline (`baseline.txt`)

Scalar `tf_nvfp4_col1..4` / `tf_nvfp4_gemm` (native layout, BF16-widened scales), same cold method:

Speedup of the WMMA kernel over the scalar kernel (scalar µs in brackets):

| shape | m=1 | m=4 | m=16 | m=64 |
|---|---:|---:|---:|---:|
| q\|k\|v\|gate | 1.7× (98) | 2.6× (151) | 57.0× (3771) | 36.6× (3751) |
| o | 2.3× (69) | 2.6× (77) | 57.6× (1779) | 37.2× (1787) |
| gate\|up 39936×6656 | 5.8× (1456) | 6.4× (1625) | 27.7× (7313) | 23.6× (7656) |
| down | 1.7× (240) | 2.5× (303) | 36.5× (4505) | 23.4× (4658) |

The scalar decode columns reach 34–53% of roof at m=1. Its 64-row tile, used from 16 rows up, reaches 1–3%.

## Not covered here

Attention, norms and the other kernels between projections. The served verify is these 25.2–26.0 ms (rows 1–16) plus those.
