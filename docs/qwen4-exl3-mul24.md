# Serving Qwen4-35B-A3B EXL3 `mul24` on AMD RDNA4 (ROCm / HIP)

This branch (`qwen4-exl3-mul24`) extends TensorFold with RDNA4 (`gfx1201`) HIP/INT8 kernels for the
mixed-codebook EXL3 `mul24` (`0x00DCD12D`) + `mul1` format used by
[`slybase/Qwen4-35B-A3B-EXL3-4bpw-v2`](https://huggingface.co/slybase/Qwen4-35B-A3B-EXL3-4bpw-v2)
(and [`v1`](https://huggingface.co/slybase/Qwen4-35B-A3B-EXL3-4bpw)).

## Why this fork is required

- **Serving requires this fork.** Upstream `ashhart/TensorFold` explicitly rejects `mul24` checkpoints
  (`error.UnsupportedExl3Codebook` in `zig/src/families/flashnext/hip/exl3_load.zig`, and `error.BadShape`
  in `zig/src/hip/ops/exl3.zig`). This branch adds the `exl3_mul24` HIP/INT8 decode, prefill, MoE,
  shared-expert, and split-router kernels plus opt-in runtime flags (`TF_R1_*`).
- **Self-quantizing only:** [`turboderp-org/exllamav3`](https://github.com/turboderp-org/exllamav3)
  (`v1.7.4` with `mul24` quantization patches) is only needed if you want to quantize a BF16 checkpoint
  yourself. End users serving prebuilt `v1`/`v2` weights do **not** need Python or `exllamav3`.

## Build (Linux x86_64, ROCm / HIP)

Prerequisites: Zig `0.17.0`, ROCm/HIP (`hipcc`, `libamdhip64.so`), and user membership in the `render`
and `video` groups. Set `-Dgpu` to the target reported by `rocminfo` (e.g. `gfx1201` for Radeon AI PRO R9700).

```sh
ROCM_PATH=/opt/rocm zig build -Dgpu=gfx1201 -Dhipcc=/opt/rocm/bin/hipcc
```

If ROCm is installed in a versioned directory (for example `/opt/rocm/core-10.2`), pass that path to
both `ROCM_PATH` and `-Dhipcc`, and set `LD_LIBRARY_PATH=<rocm-path>/lib` at runtime.

The resulting binary is `./zig-out/native-hip/bin/tensorfold-native`.

## Vision (`--vision`) requires BF16 vision splice

The published Hugging Face `v2` checkpoint stores `model.visual.*` as 6-bit EXL3 `mul1`
(`987` tensors, all finite in `exllamav3`). TensorFold's HIP `--vision` path expects unquantized
BF16 vision weights in shard 3 (`model-00003-of-00003.safetensors`).

Before serving with `--vision`, create a serving directory that symlinks shards 1-2,
`ngram_embedding.safetensors`, and config/tokenizer files from the HF `v2` checkpoint, and splices
`model.visual.*` from the BF16 base model [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B):

- Non-`model.visual.*` tensors from `v2` shard 3: `21,822` tensors (`3,751,652,300` bytes).
- `model.visual.*` BF16 tensors from base shard 3: `333` tensors (`893,142,496` bytes), replacing the
  `987` EXL3 6-bit vision tensors.
- Resulting shard 3: `22,155` tensors (`4,647,666,596` bytes).
- Update `model.safetensors.index.json` `weight_map` to match all `128,018` tensors across shards 1-3.

If you omit `--vision`, you can serve the HF `v2` directory directly without splicing.

## Serve `slybase/Qwen4-35B-A3B-EXL3-4bpw-v2`

```sh
LD_LIBRARY_PATH=/opt/rocm/lib \
TF_R1_HEADREF=1 TF_R1_F1=1 TF_R1_PREMAP=1 TF_R1_VCACHE=enc \
./zig-out/native-hip/bin/tensorfold-native serve /path/to/qwen4-v2-serving-dir \
  --name qwen4-v2 --alias qwen4 \
  --chat-template /path/to/qwen4-v2-serving-dir/chat_template.jinja \
  --context 262144 --parallel 4 --prompt-cache-gib 6 \
  --drafter /path/to/Qwen4-35B-A3B-Dflash2 --drafter-bits 4 \
  --policy exl3_int8=on,hc_i8=on,head_screen=on \
  --no-update-check --host 0.0.0.0 --port 8080 --vision
```

### Opt-in runtime environment variables

All four flags default to off and preserve base behavior when unset:

| Variable | Purpose |
|---|---|
| `TF_R1_F1=1` | Load-time uint8 prepack copy of GDN `linear_attn.out_proj` for prefill rows `17..511` outside windows. |
| `TF_R1_HEADREF=1` | Skips the exact head screen on wide rounds and runs the full head directly. |
| `TF_R1_PREMAP=1` | Keeps grown KV pages mapped and zeroed across streams on a slot to avoid remap/TLB flush overhead. |
| `TF_R1_VCACHE=1` / `enc` | `1`: skip vision encoding for images inside a restored prompt-cache prefix. `enc`: host-side LRU cache of vision-tower encoder outputs (SHA-256 keyed). |

### Model layout

- **GPU shards:** `21.14 GB` (`19.69 GiB`) across 3 safetensors shards.
- **Host-RAM n-gram table:** `10.56 GB` (`9.84 GiB`, K=4 `mul1`). Lock or warm into page cache after load
  for consistent decode latency.
- **Quantization layout:** routed experts L2-38 4-bit `mul24`, L0/L1/L39 6-bit `mul24`; shared experts
  6-bit `mul24`; GDN / attention / indexer / `lm_head` / vision 6-bit `mul1`; MTP 4-bit `mul1`.

## Expected performance and quality (Radeon AI PRO R9700, 210 W)

- **Throughput (BetterBench `v0.6.1`, ABBA vs. `v1`):** `291.35 tok/s` decode (`+0.38%`),
  `48.0 ms` TTFT p50, `0` GPU faults.
- **QuantMark `fast_core` (70 public rows, 72,743 tokens):**

| Model | Policy | Top-1 | Macro-KL `lumped_20` | Macro-KL `api_k20` | `agentic` KL (`api_k20`) |
|---|---|---:|---:|---:|---:|
| **v2** | OFF | **`92.26%`** | `0.03511` | **`0.02776`** | **`0.02231`** |
| **v2** | ON | **`92.00%`** | **`0.03550`** | **`0.02822`** | `0.02758` |
| v1 | OFF | `92.02%` | **`0.03492`** | `0.02781` | `0.02518` |
| v1 | ON | `91.91%` | `0.03614` | `0.02878` | `0.02718` |
| Mia v2 (`v2-24GB`, `20.70 GB`) | OFF | `91.86%` | `0.03734` | `0.02969` | `0.02341` |
| Mia v2 (`v2-24GB`, `20.70 GB`) | ON | `91.68%` | `0.03850` | `0.03062` | `0.02513` |

Policy ON = `exl3_int8=on,hc_i8=on,head_screen=on`.

- **Additional benchmarks (same engine, Policy ON):**
  - `domains-v1` (25,361 tokens, `exact_top128`): `0.01964` (`97.40%` Top-1) vs. `0.02036` (`v1`) and `0.02005` (Mia v2).
  - WikiText-2 (8x2048): `0.04376` (`92.47%` Top-1) vs. `0.04269` (`v1`) and `0.04551` (Mia v2).

## License and attribution

TensorFold is licensed under the **Apache License 2.0** (see [LICENSE](../LICENSE) and
[NOTICE](../NOTICE)). This branch builds on upstream [`ashhart/TensorFold`](https://github.com/ashhart/TensorFold)
and preserves attribution for the R9700 series contributions by Jay Leaton (`rc3o`) alongside the
`mul24` HIP/INT8, n-gram trellis, and runtime-flag additions.
