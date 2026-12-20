# Muse Glimmer NVFP4 prompt GEMMs on R9700 (gfx1201)

Kernel-level receipts for `zig/kernels/hip/muse_glimmer/nvfp4_prefill.{hpp,hip}`.
One Radeon AI PRO R9700 (gfx1201, 300 W board cap), ROCm hipcc, `-O3 -ffp-contract=off`.
These are GEMM timings only; they are not an end-to-end prefill receipt and they
exclude attention, norms and the router.

## Method

- Weights are ModelOpt NVFP4 (packed e2m1, E4M3 per-16-K scales, fp32
  `weight_scale_2`), read in place, either in the native tensor layout or in the
  decode lane's 2304-byte records (`rec = 1`).
- Cold: every timed launch rotates through 8 distinct weight sets
  (8 x ~272 MB per layer, far above the 64 MB infinity cache).
- Exactness: 64 rows per shape (first 32, last 32) against a float64 GPU
  reference; bound is half a BF16 ulp plus `K * 2^-24 * sum|x*w|`. SwiGLU is
  checked at the corners of the rounded gate/up interval.
- Roof: sustained register-only WMMA with random operands at the 300 W cap,
  BF16 162 TF (about 2.67 GHz). Burst constant-operand roof is 196 TF.

## Exact arm (BF16 WMMA, fp32 accumulate)

0 rows outside the float64 bound for every shape at M = 512, 1000, 2048, 4096,
native and records layouts.

The tile follows hipBLASLt's gfx1201 winners for these shapes (`MT96x128x64` and
`MT128x256x32`, both with activations read straight into registers, `DTVB1`): 8 waves
own 32 rows x 128 columns each, activations go global -> registers in WMMA operand
order, and only the dequantised weight tile is staged in LDS (K steps of 64).

Cold TF, native layout. The current tile and the previous LDS-staged tile (16 waves,
both operands in LDS, K steps of 32) were run in the same session, as A B B A:

| M | q/k/v/gate | o | gate/up + SwiGLU | down | layer |
|---|---|---|---|---|---|
| 2048 | 114.2 (108.0) | 115.1 (109.6) | 120.3 (113.8) | 122.5 (112.3) | 16.54 ms (17.64) |
| 4096 | 121.2 (110.8) | 110.7 (106.5) | 126.0 (117.7) | 125.0 (115.8) | 31.94 ms (34.29) |
| 8192 | 123.0 (114.4) | 117.0 (110.1) | 125.0 (115.2) | 129.7 (119.6) | 63.18 ms (68.38) |

Previous tile in parentheses. The sustained BF16 roof is 162 TF; this kernel holds
about 2.43 GHz at the 300 W cap, where that roof scales to about 146 TF. Gate/up
held 118.3 TF over a 40 s run at 298-309 W.

Reference point: hipBLASLt on dense BF16 copies of the same shapes, random data,
best of 16 algorithms, M = 4096: 137.9 / 131.0 / 136.5 / 134.2 TF.

## 52-layer prefill-linear sequence (measured)

Every layer runs q/k/v/gate -> o -> gate/up+SwiGLU -> down on chained activation
buffers in passes of 8192 rows; layer L uses weight set L % 8. 50.33 GFLOP/row.
Medians, same session as A B B A (previous tile in parentheses):

| rows | native | records |
|---|---|---|
| 8192 | 3388 ms, 121.6 TF (3681 ms) | 3470 ms, 118.8 TF (3700 ms) |
| 32768 | 13606 ms, 121.2 TF (14764 ms) | |

One 32K run of the current tile took 15468 ms. It did not recur across four
further runs in the same session (13521-13694 ms).

## Fast arm (FP8, opt-in, lossy, needs the KL gate)

Folds e2m1 x E4M3 into one e4m3 per weight with a per-column power-of-two `c`,
activations quantised per row (amax / 448). Cold at M = 4096: 141-162 TF.
Relative MSE against the exact arm on real layers 0/26/51 at M = 1024:
q/k/v/gate 1.0e-3, o 0.9e-3, gate/up+SwiGLU 2.0e-3, down 0.8-1.1e-3, chained
FFN 2.4-3.1e-3. Not qualified; it must pass a KL gate before any default use.

On gfx1201 VALU work does not overlap WMMA, so an exact W4A8 path that applies
per-16-K scales to the accumulator runs at about the BF16 rate (158 TF register
bound against 284 TF chained FP8). That is why the fast arm folds scales into
the weights instead.

## W4A8 INT8 probe (not built)

Weights exact as int8 (2 x e2m1) with their E4M3 group scale; activations int8
per row per G-K group (round to nearest even, scale amax / 127). One IU8 WMMA
covers one 16-K group, so each group's i32 sums need a convert and a scaled
add on the fp32 accumulator.

Relative MSE against the exact arm, real layers 0/26/51, M = 256, three
synthetic activation shapes (1/64 outliers x8, 16 hot channels x40, Student t3):

| group | q/k/v/gate slice | down (exact SwiGLU input) |
|---|---|---|
| 16 K | 4.2e-5 - 6.9e-5 | 2.9e-5 - 4.9e-5 |
| 32 K | 7.1e-5 - 1.4e-4 | 4.6e-5 - 8.3e-5 |
| 64 K | 1.2e-4 - 2.6e-4 | 7.0e-5 - 1.3e-4 |
| row | 1.3e-3 - 8.2e-3 | 6.1e-4 - 1.7e-3 |

Register-only bound, 4 x 4 WMMA tile, same session: BF16 chained 161-163 TF;
IU8 with a column-scale fma per group 104-105 TF; IU8 with row and column scales
per group 77-78 TF. VALU does not overlap WMMA on gfx1201, so the per-group
epilogue costs more than the doubled IU8 rate gains. 16-K groups meet a 1e-4
error bar, but the best case is slower than the exact arm, so the path was not
built.
