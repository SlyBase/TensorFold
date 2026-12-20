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

Cold TF at M = 4096, native layout (same session):

| shape | TF | % of 162 |
|---|---|---|
| q/k/v/gate 8704 x 6656 | 112.1 | 69 |
| o 6656 x 4096 | 104.9 | 65 |
| gate/up 2 x 19968 x 6656 + SwiGLU | 119.0 | 73 |
| down 6656 x 19968 | 116.9 | 72 |

Records layout, same session: 108.5 / 102.1 / 116.0 / 112.8 TF (2.5-3.5% slower).

Reference point: hipBLASLt on dense BF16 copies of the same shapes, random data,
best of 16 algorithms: 132-139 TF.

## 52-layer prefill-linear sequence (measured)

Every layer runs q/k/v/gate -> o -> gate/up+SwiGLU -> down on chained activation
buffers in passes of 8192 rows; layer L uses weight set L % 8. 50.33 GFLOP/row.
Median of 3 runs:

| rows | native | records |
|---|---|---|
| 8192 | 3617 ms (114.0 TF, 2265 rows/s) | 3663 ms (112.6 TF) |
| 32768 | 14733 ms (111.9 TF, 2224 rows/s) | 14991 ms (110.0 TF) |

The 32K run is about 45 s of continuous load: the board sat at 290-317 W with
the shader clock at 2.38-2.52 GHz throughout. The projection from the M = 4096
microbench (2 x 52 x 33.97 ms = 3533 ms for 8K) is within 2.4% of the measured
8K sequence.

## Fast arm (FP8, opt-in, lossy, needs the KL gate)

Folds e2m1 x E4M3 into one e4m3 per weight with a per-column power-of-two `c`,
activations quantised per row (amax / 448). Cold: 134-172 TF across shapes and M.
Relative MSE against the exact arm on real layers 0/26/51 at M = 1024:
q/k/v/gate 1.0e-3, o 0.9e-3, gate/up+SwiGLU 2.0e-3, down 0.8-1.1e-3, chained
FFN 2.4-3.1e-3. Not qualified; it must pass a KL gate before any default use.

On gfx1201 VALU work does not overlap WMMA, so an exact W4A8 path that applies
per-16-K scales to the accumulator runs at about the BF16 rate (158 TF register
bound against 284 TF chained FP8). That is why the fast arm folds scales into
the weights instead.
