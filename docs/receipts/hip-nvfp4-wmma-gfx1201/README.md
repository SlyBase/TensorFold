# ModelOpt NVFP4 W4A16 WMMA decode and verify GEMM on gfx1201

Kernel `zig/kernels/hip/quant/nvfp4_wmma.hpp`, launch `zig/src/hip/launches/nvfp4_wmma.zig`.
Benches `tools/bench/hip/nvfp4_wmma_bench.hip` (per shape), `tools/bench/hip/nvfp4_wmma_verify.hip` (whole verify,
baseline) and `tools/bench/hip/nvfp4_wmma_ceiling.hip` (the WMMA rate a wide kernel can reach).

## Setup

- One AMD Radeon AI PRO R9700 (gfx1201, 32 GiB, stock 300 W), ROCm 7 hipcc, `-O2 -ffp-contract=off`, wave32.
- Measured roofs: 635 GB/s DRAM (nontemporal 16-byte reads over 12 × 512 MiB); BF16 WMMA 196 TFLOPS, with 185 TFLOPS
  held over a 190 ms run (no throttling seen).
- Shapes are Muse-Glimmer-1.5-30B's: hidden 6656, ffn 19968, q|k|v|gate 8704, o 6656 × 4096, vocab 202048.
- Cold: per shape at least 8 distinct weight copies totalling at least 512 MiB, rotated across back-to-back launches.
  Whole verify: 52 distinct layers plus lm_head, 14.911 GB of random weights, the model's own byte count.
- Weight bytes are n × k × 9 / 16 (codes and E4M3 scales); % of roof = those bytes / time / 635 GB/s.
  The whole-verify roof is max(bytes / 635 GB/s, 2 · rows · weights / 196 TFLOPS).

## Kernels and the pick

| rows | kernel | workgroup |
|---|---|---|
| 1–16 | `tf_nv4_r16` | 4 waves, one 16-column tile a wave, activations shared in LDS |
| 17–32 | `tf_nv4_r32`, SwiGLU `tf_nv4_r32_pair` | 8 waves; pair: gate and up tiles on one wave |
| 33–64 | `tf_nv4_r64` | 8 waves |
| 65+ | `tf_nv4_w64`, `tf_nv4_w128`, `tf_nv4_w128_pair` | 8 waves on 64 or 128 rows, row slices in the grid |

Up to 64 rows a block's activations sit in LDS and each wave streams its tile's records two blocks ahead; SwiGLU's
gate and up meet in LDS, except at 17–32 rows. Past 64 rows the wide kernels stage activations one record piece (64 K)
at a time through two LDS buffers and reload each record piece for the next block once it is used.
The wide pick is by tile count (measured): SwiGLU, lm_head-sized (≥ 2048 tiles) and o/down-sized past 128 rows take
`w128_pair` (two tiles a wave); 481–2047 tiles (q|k|v|gate) `w64`; ≤ 480 tiles up to 128 rows `w128`.
Every kernel runs the same 16-K steps in the same order into one fp32 chain per output, so a row's bits never depend
on the kernel or the row count.

## Whole verify (`verify.txt`, `abba.txt`)

Four launches a layer (q|k|v|gate BF16, o f32, gate|up with the SwiGLU epilogue, down f32), 52 layers, then lm_head.

| rows | ms | % of roof (roof) | TFLOPS | round 1, same session |
|---:|---:|---:|---:|---:|
| 1 | 24.80 | 94.7 (23.48 ms) | 2.1 | 25.33 |
| 2 | 24.87 | 94.4 | 4.3 | |
| 4 | 24.93 | 94.2 | 8.5 | |
| 8 | 25.13 | 93.5 | 16.9 | |
| 16 | 25.63 | 91.6 | 33.1 | 26.10 |
| 32 | 28.60 | 82.1 | 59.3 | |
| 64 | 41.05 | 57.2 (23.48 ms) | 82.7 | 41.09 |
| 128 | 69.00 | 50.2 (34.62 ms) | 98.4 | 83.42 |
| 256 | 134.81 | 51.4 (69.25 ms) | 100.7 | no 256-row run |

Round 1 is the mean of the two old arms of an old/new/new/old run in one session (`abba.txt`).
Rows 1–16 stay within 3% of each other, flat on bandwidth; the bend starts past 32 rows. 64 rows is no faster than
round 1: no wide variant beat `tf_nv4_r64` there.

## Per shape (`shapes.txt`)

Exactness and invariance are checked on every shape. f64 reference with BF16 dequantization:
max |error| / (Σ|term| · (k/16 + 32) · 2⁻²⁴ plus the output's rounding) is ≤ 0.004 for f32 out and 0.735 for SwiGLU BF16.
Invariance: 0 rows differ in bits across m = 1, 2, 4, 8, 16, 32, 64, 65, 128, 129, 256 (every kernel above).

% of the 635 GB/s roof up to 64 rows, TFLOPS past it:

| shape | m=1 | m=16 | m=32 | m=64 | m=128 | m=256 |
|---|---:|---:|---:|---:|---:|---:|
| gate\|up + SwiGLU 2×19968×6656 | 96.7% | 94.6% | 89.3% | 57.8% | 101 TF | 94 TF |
| gate\|up plain 2×19968×6656 | 96.6% | 91.5% | 77.3% | 57.1% | 99 TF | 93 TF |
| down 6656×19968 | 95.8% | 93.5% | 73.1% | 48.2% | 77 TF | 87 TF |
| q\|k\|v\|gate 8704×6656 | 90.4% | 85.2% | 66.4% | 44.0% | 74 TF | 83 TF |
| q\|gate 2×4096×6656 | 90.5% | 88.5% | 78.7% | 52.9% | 80 TF | 86 TF |
| o 6656×4096 | 82.1% | 77.6% | 63.9% | 43.5% | 71 TF | 81 TF |
| lm_head 202048×6656 (8 rotating copies) | 83.4% | 77.1% | 74.1% | 55.2% | 102 TF | 106 TF |
| k\|v 2×256×6656 | 17.2% | 16.6% | 10.4% | 7.1% | | |
| drafter k\|v 2×1024×6656 | 64.9% | 59.7% | 38.8% | 26.6% | | |

o and down have 416 tiles: 52 eight-wave workgroups for 64 CUs at 128 rows. Past 128 rows a row count just over a
multiple of 128 pays for the whole next slice (129 rows cost about what 256 do).
Read-pattern ceilings from the same buffers: on the 17 MB o, a plain linear read reaches 89% and the record pattern 87%;
o is limited by launch ramp and drain, not by its loop. lm_head reaches 98% inside the whole verify (1.21 ms), where it
is one buffer read once. A lone small projection, such as k|v (1.7 MB) or drafter k|v, cannot fill the card; group it
with its q (and gate) in one launch.

## Wide rows: where the time goes (`ceiling.txt`)

The served wide kernels reach 71–106 TFLOPS on the real shapes, about half of 196. The ceiling bench builds the inner
loop up one ingredient at a time at the real grid (128 resident workgroups, best of 3):

| loop | TFLOPS |
|---|---:|
| WMMA, activation fragments from LDS | 174 |
| + NVFP4 dequant of the weight fragment | 146 |
| + a barrier every record piece, weights streamed from memory (w128_pair's shape) | 143 |
| same with 256 rows a wave (one dequant per 16 WMMAs) | 150 |

Dequant costs about 16%, barriers plus streaming about 2%. The rest, from about 143 to about 100, is in the served
kernel's own instruction stream: hipcc issues its activation-fragment reads two at a time and waits on each pair, where
the ceiling loop issues all 8 of a step at once. Reading fragments a step ahead, a `sched_barrier` between reads and
WMMAs, and `sched_group_barrier` interleaving were each measured; none produced the batched form, and the barrier forms
ran up to 1.5× slower. Ablations on the served kernel (no dequant, no activation staging, weights from L2, no barriers)
each moved it by at most 10%. Hardware counters read zero on this host, so the split of that last third is not measured.

## Layout finding

The checkpoint layout (codes (n, k/2), scales (n, k/16)) gives each wave 16 rows × 128-byte visits.
The read pattern alone, with no math, then reaches 33–60% of roof; 512-byte visits reach 79–87%.
The load-time records (`pack`, same bytes) stream one contiguous region a wave and reach 86–99%.

## Baseline (`baseline.txt`)

Scalar `tf_nvfp4_col1..4` / `tf_nvfp4_gemm` (native layout, BF16-widened scales), same cold method.
Speedup of the WMMA kernels over the scalar kernels:

| shape | m=1 | m=4 | m=16 | m=64 | m=128 | m=256 |
|---|---:|---:|---:|---:|---:|---:|
| q\|k\|v\|gate | 1.7× | 2.8× | 61.9× | 36.3× | 31.4× | 27.3× |
| o | 2.4× | 2.6× | 57.5× | 37.5× | 41.5× | 41.3× |
| gate\|up 39936×6656 | 6.0× | 6.7× | 29.0× | 23.9× | 25.8× | 21.9× |
| down | 1.7× | 2.2× | 32.6× | 23.5× | 26.5× | 32.4× |

The scalar decode columns reach 34–53% of roof at m=1; its 64-row tile, used from 5 rows up, reaches 1–3%.
`baseline.txt` was measured before the final wide-kernel change (one-piece-ahead staging), which only made the WMMA
side faster.

## Not covered here

Attention, norms and the other kernels between projections. The served verify is these 24.8–25.6 ms (rows 1–16)
plus those.
