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
| 1 | 25.54 | 91.9 |
| 2 | 25.75 | 91.2 |
| 4 | 25.85 | 90.8 |
| 8 | 26.08 | 90.0 |
| 16 | 26.59 | 88.3 |
| 32 | 28.71 | 81.8 |
| 64 | 40.73 | 57.7 |
| 128 | 82.82 | 28.4 (BF16 WMMA compute roof 34.6 ms: 42%) |

Rows 1 to 16 stay within 4% of each other, flat on bandwidth. The bend starts past 32 rows. By 64 rows the
time follows compute: per-wave dequantization plus WMMA, with one wave a 16-column tile (416 tiles for o and down).

## Per shape (`shapes.txt`)

Exactness and invariance are checked on every shape. f64 reference with BF16 dequantization:
max |error| / (Σ|term| · (k/16 + 32) · 2⁻²⁴ plus the output's rounding) is ≤ 0.006 for f32 out and 0.705 for SwiGLU BF16.
Invariance: 0 rows differ in bits across m = 1, 2, 4, 8, 16, 32, 64, 128, on both the register path and the LDS path.

| shape | m=1 | m=16 | m=32 | m=64 | m=128 |
|---|---:|---:|---:|---:|---:|
| gate\|up + SwiGLU 2×19968×6656 | 93.5% | 90.2% | 89.7% | 58.0% | 23.9% |
| down 6656×19968 (pairs) | 94.7% | 92.8% | 78.9% | 48.9% | 21.4% |
| q\|k\|v\|gate 8704×6656 | 86.5% | 84.1% | 71.1% | 45.2% | 20.4% |
| o 6656×4096 | 74.9% | 70.7% | 67.7% | 44.1% | 20.5% |
| lm_head 202048×6656 (8 rotating copies) | 82.5% | 74.2% | 73.7% | 55.6% | 24.0% |
| drafter k\|v 2×1024×6656 | 54.7% | 53.2% | 38.6% | 26.7% | 16.9% |

Read-pattern ceilings from the same buffers: on the 17 MB o, a plain linear read reaches 89% and the record pattern 86%.
o is limited by launch ramp and drain, not by its loop. lm_head reaches 98% inside the whole verify (1.21 ms), where it
is one buffer read once. Rotating 8 × 757 MB copies costs it the difference in this table.
A lone small projection, such as drafter k|v, cannot fill the card. Group it with its q (and gate) in one launch.

## Layout finding

The checkpoint layout (codes (n, k/2), scales (n, k/16)) gives each wave 16 rows × 128-byte visits.
The read pattern alone, with no math, then reaches 33–60% of roof; 512-byte visits reach 79–87%.
The load-time records (`pack`, same bytes) stream one contiguous region a wave and reach 86–99%.

## Baseline (`baseline.txt`)

Scalar `tf_nvfp4_col1..4` / `tf_nvfp4_gemm` (native layout, BF16-widened scales), same cold method:

Speedup of the WMMA kernel over the scalar kernel (scalar µs in brackets):

| shape | m=1 | m=4 | m=16 | m=64 |
|---|---:|---:|---:|---:|
| q\|k\|v\|gate | 1.6× (97) | 2.4× (146) | 55.8× (3742) | 36.3× (3707) |
| o | 2.1× (70) | 2.3× (77) | 51.8× (1790) | 36.1× (1775) |
| gate\|up 39936×6656 | 5.8× (1460) | 6.5× (1617) | 27.5× (7388) | 24.2× (7653) |
| down | 1.7× (239) | 2.1× (310) | 35.4× (4497) | 23.5× (4678) |

The scalar decode columns reach 34–53% of roof at m=1. Its 64-row tile, used from 16 rows up, reaches 1–3%.

## Not covered here

Attention, norms and the other kernels between projections. The served verify is these 25.5–26.6 ms plus those.
