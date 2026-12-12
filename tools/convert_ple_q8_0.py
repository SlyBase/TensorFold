#!/usr/bin/env python3
"""Convert a BF16 Flash Next ngram_embedding.safetensors table to symmetric int8 Q8 safetensors.

For each group of `group_size` (default 32) BF16 values x:
  scale = fp16(max(|x|) / 127.0)
  q     = int8(clamp(round_to_nearest_even(x / fp32(scale)), -127, 127))
Dequantization (CPU reference & HIP tf_embed_rows_q8_wave32):
  y     = fp32(q) * fp32(scale)   (stored in activation dtype: BF16/FP16/FP32)

For each original BF16 tensor `<name>` of shape [rows, dims], emits:
  `<name>`       : I8  [rows, dims]
  `<name>.scale` : F16 [rows, dims // group_size]
Preserves I64 metadata tensors (`layer_multipliers`, `ngram_heads_offsets`, `ngram_heads_vocab_sizes`).
"""
import argparse
import json
import os
import struct
import sys
import time
import numpy as np


def bf16_to_f32(u16: np.ndarray) -> np.ndarray:
    return (u16.astype(np.uint32) << 16).view(np.float32)


def f32_to_bf16_u16(v: np.ndarray) -> np.ndarray:
    u = np.ascontiguousarray(v, dtype=np.float32).view(np.uint32)
    lsb = (u >> 16) & np.uint32(1)
    return ((u + np.uint32(0x7FFF) + lsb) >> 16).astype(np.uint16)


def quantize_chunk(u16_rows: np.ndarray, group: int):
    """Quantize [M, D] uint16 BF16 rows -> (q: int8 [M, D], scales: float16 [M, D // group])."""
    m, d = u16_rows.shape
    if d % group != 0:
        raise ValueError(f"dims {d} not divisible by group {group}")
    x = bf16_to_f32(u16_rows)
    xg = x.reshape(m, d // group, group)
    amax = np.max(np.abs(xg), axis=-1, keepdims=True)
    sc_f16 = (amax / np.float32(127.0)).astype(np.float16)
    sc_f32 = sc_f16.astype(np.float32)
    inv = np.where(sc_f32 > np.float32(0.0), np.float32(1.0) / sc_f32, np.float32(0.0))
    q = np.clip(np.rint(xg * inv), -127, 127).astype(np.int8).reshape(m, d)
    return q, sc_f16.reshape(m, d // group), x


def dequant_chunk_f32(q: np.ndarray, sc_f16: np.ndarray, group: int) -> np.ndarray:
    m, d = q.shape
    sc_f32 = sc_f16.astype(np.float32)[:, :, None]
    return (q.reshape(m, d // group, group).astype(np.float32) * sc_f32).reshape(m, d)


def read_header(path: str):
    with open(path, "rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hlen))
    return hdr, 8 + hlen


def classify_tensors(hdr: dict):
    shards = []
    meta_tensors = []
    for k, v in hdr.items():
        if k == "__metadata__":
            continue
        if ".ngram_embedding." in k and k.endswith(".weight"):
            shards.append((k, v))
        else:
            meta_tensors.append((k, v))
    shards.sort(key=lambda kv: int(kv[0].rsplit("_", 1)[1].split(".")[0]))
    meta_tensors.sort(key=lambda kv: kv[0])
    return shards, meta_tensors


def compare_groups(src_path: str, samples_per_shard: int = 200):
    hdr, data_start = read_header(src_path)
    shards, _ = classify_tensors(hdr)
    total_rows = sum(v["shape"][0] for _, v in shards)
    dims = shards[0][1]["shape"][1]
    rows = []
    with open(src_path, "rb") as f:
        for _, info in shards:
            nrows = info["shape"][0]
            off0 = data_start + info["data_offsets"][0]
            for idx in np.linspace(0, nrows - 1, samples_per_shard, dtype=np.int64):
                f.seek(off0 + int(idx) * dims * 2)
                rows.append(np.frombuffer(f.read(dims * 2), dtype="<u2"))
    u16 = np.stack(rows, axis=0)
    print(f"Sampled {u16.shape[0]:,} rows across {len(shards)} shards (total_rows={total_rows:,}, dims={dims})")
    for g in (32, 128):
        q, sc, x = quantize_chunk(u16, g)
        dq_f32 = dequant_chunk_f32(q, sc, g)
        dq_bf16 = bf16_to_f32(f32_to_bf16_u16(dq_f32))
        row_bytes = dims + (dims // g) * 2
        gib = total_rows * row_bytes / (1024 ** 3)
        for tag, dq in (("fp32_dq", dq_f32), ("bf16_dq", dq_bf16)):
            err = dq - x
            rmse = float(np.sqrt(np.mean(err ** 2)))
            max_abs = float(np.max(np.abs(err)))
            rel_l2 = float(np.linalg.norm(err) / np.linalg.norm(x))
            snr = float(-20.0 * np.log10(rel_l2))
            cos = float(np.sum(dq * x) / (np.linalg.norm(dq) * np.linalg.norm(x)))
            print(
                f"g={g:3d} [{tag}] row={row_bytes:3d}B total={gib:.2f}GiB | "
                f"rmse={rmse:.6e} max_abs={max_abs:.6e} rel_l2={rel_l2:.6f} snr={snr:.2f}dB cos={cos:.8f}"
            )


def convert(src_path: str, dst_path: str, group: int, chunk_rows: int = 65536):
    t0 = time.monotonic()
    hdr, src_data = read_header(src_path)
    shards, meta_tensors = classify_tensors(hdr)
    if not shards:
        raise RuntimeError("No ngram_embedding shard weights found")

    out_hdr = {
        "__metadata__": {
            "format": "pt",
            "ngram_source": "q8_0",
            "quantization": "symmetric_int8_fp16_scale",
            "group_size": str(group),
            "dequant": "fp32(weight) * fp32(scale)",
        }
    }
    plan = []  # (kind, src_key, dst_keys, shape, src_off, dst_offs, nbytes)
    cur = 0
    # Emit shards first (exact multiples of 16B) then I64 metadata tensors with zero gaps (strict safetensors spec).
    for k, info in shards:
        if info["dtype"] != "BF16" or len(info["shape"]) != 2:
            raise RuntimeError(f"Unexpected shard {k}: {info}")
        nrows, dims = info["shape"]
        if dims % group != 0:
            raise RuntimeError(f"dims {dims} not divisible by group {group}")
        w_key = k
        s_key = k + ".scale"
        w_bytes = nrows * dims
        s_bytes = nrows * (dims // group) * 2
        w_off = cur
        cur += w_bytes
        s_off = cur
        cur += s_bytes
        out_hdr[w_key] = {"dtype": "I8", "shape": [nrows, dims], "data_offsets": [w_off, w_off + w_bytes]}
        out_hdr[s_key] = {"dtype": "F16", "shape": [nrows, dims // group], "data_offsets": [s_off, s_off + s_bytes]}
        plan.append(("shard", k, (w_key, s_key), (nrows, dims), info["data_offsets"][0], (w_off, s_off), w_bytes + s_bytes))

    for k, info in meta_tensors:
        s0, s1 = info["data_offsets"]
        nbytes = s1 - s0
        out_hdr[k] = {"dtype": info["dtype"], "shape": info["shape"], "data_offsets": [cur, cur + nbytes]}
        plan.append(("meta", k, (k,), info["shape"], s0, (cur,), nbytes))
        cur += nbytes

    hdr_bytes = json.dumps(out_hdr, separators=(",", ":")).encode("utf-8")
    pad = (-((8 + len(hdr_bytes)) % 16)) % 16
    hdr_bytes += b" " * pad
    dst_data = 8 + len(hdr_bytes)

    os.makedirs(os.path.dirname(os.path.abspath(dst_path)), exist_ok=True)
    tmp_path = dst_path + ".tmp"
    sq_err_sum = 0.0
    sq_ref_sum = 0.0
    max_abs_err = 0.0
    total_vals = 0

    with open(src_path, "rb") as fin, open(tmp_path, "wb") as fout:
        fout.write(struct.pack("<Q", len(hdr_bytes)))
        fout.write(hdr_bytes)
        fout.truncate(dst_data + cur)

        done_shards = 0
        for kind, src_key, _, shape, src_off, dst_offs, nbytes in plan:
            if kind == "meta":
                fin.seek(src_data + src_off)
                buf = fin.read(nbytes)
                fout.seek(dst_data + dst_offs[0])
                fout.write(buf)
                continue

            nrows, dims = shape
            w_off, s_off = dst_offs
            groups = dims // group
            for r0 in range(0, nrows, chunk_rows):
                rn = min(chunk_rows, nrows - r0)
                fin.seek(src_data + src_off + r0 * dims * 2)
                raw = np.frombuffer(fin.read(rn * dims * 2), dtype="<u2").reshape(rn, dims)
                q, sc, x = quantize_chunk(raw, group)
                fout.seek(dst_data + w_off + r0 * dims)
                fout.write(q.tobytes())
                fout.seek(dst_data + s_off + r0 * groups * 2)
                fout.write(sc.astype("<f2").tobytes())

                # Exact full-table error accounting on every 16th chunk (keeps overhead tiny)
                if (r0 // chunk_rows) % 16 == 0:
                    dq = dequant_chunk_f32(q, sc, group)
                    err = dq - x
                    sq_err_sum += float(np.sum(err.astype(np.float64) ** 2))
                    sq_ref_sum += float(np.sum(x.astype(np.float64) ** 2))
                    max_abs_err = max(max_abs_err, float(np.max(np.abs(err))))
                    total_vals += err.size

            done_shards += 1
            if done_shards % 16 == 0 or done_shards == len(shards):
                dt = time.monotonic() - t0
                print(
                    f"[{done_shards:3d}/{len(shards)}] elapsed={dt:5.1f}s "
                    f"out_gib={(dst_data + cur) / (1024**3):.2f}GiB",
                    flush=True,
                )

    os.replace(tmp_path, dst_path)
    dt = time.monotonic() - t0
    rmse = float(np.sqrt(sq_err_sum / max(total_vals, 1)))
    rel_l2 = float(np.sqrt(sq_err_sum / max(sq_ref_sum, 1e-30)))
    snr = float(-20.0 * np.log10(rel_l2))
    out_sz = os.path.getsize(dst_path)
    print(
        f"CONVERTED {dst_path}: size={out_sz / (1024**3):.2f} GiB ({out_sz:,} B) in {dt:.1f}s "
        f"| group={group} rmse={rmse:.6e} max_abs={max_abs_err:.6e} rel_l2={rel_l2:.6f} snr={snr:.2f}dB",
        flush=True,
    )


def verify(src_path: str, dst_path: str, group: int, rows_per_shard: int = 32):
    shdr, sdata = read_header(src_path)
    dhdr, ddata = read_header(dst_path)
    meta = dhdr.get("__metadata__", {})
    assert int(meta.get("group_size", "0")) == group, f"metadata group_size mismatch: {meta}"
    shards, meta_tensors = classify_tensors(shdr)
    sq_err = 0.0
    sq_ref = 0.0
    dot = 0.0
    sq_dq = 0.0
    max_diff = 0.0
    checked = 0
    with open(src_path, "rb") as fs, open(dst_path, "rb") as fd:
        for mk, minfo in meta_tensors:
            dminfo = dhdr[mk]
            assert dminfo["dtype"] == minfo["dtype"] and dminfo["shape"] == minfo["shape"]
            s0, s1 = minfo["data_offsets"]
            d0, d1 = dminfo["data_offsets"]
            fs.seek(sdata + s0)
            fd.seek(ddata + d0)
            assert fs.read(s1 - s0) == fd.read(d1 - d0), f"meta tensor mismatch: {mk}"
        for k, sinfo in shards:
            nrows, dims = sinfo["shape"]
            winfo = dhdr[k]
            scinfo = dhdr[k + ".scale"]
            assert winfo["dtype"] == "I8" and winfo["shape"] == [nrows, dims]
            assert scinfo["dtype"] == "F16" and scinfo["shape"] == [nrows, dims // group]
            for idx in np.linspace(0, nrows - 1, rows_per_shard, dtype=np.int64):
                fs.seek(sdata + sinfo["data_offsets"][0] + int(idx) * dims * 2)
                raw = np.frombuffer(fs.read(dims * 2), dtype="<u2").reshape(1, dims)
                want_q, want_sc, ref_x = quantize_chunk(raw, group)
                fd.seek(ddata + winfo["data_offsets"][0] + int(idx) * dims)
                got_q = np.frombuffer(fd.read(dims), dtype=np.int8).reshape(1, dims)
                fd.seek(ddata + scinfo["data_offsets"][0] + int(idx) * (dims // group) * 2)
                got_sc = np.frombuffer(fd.read((dims // group) * 2), dtype="<f2").reshape(1, dims // group)
                assert np.array_equal(want_q, got_q), f"weight mismatch at {k} row {idx}"
                assert np.array_equal(want_sc.view(np.uint16), got_sc.view(np.uint16)), f"scale mismatch at {k} row {idx}"
                dq = dequant_chunk_f32(got_q, got_sc, group)
                err = dq - ref_x
                sq_err += float(np.sum(err.astype(np.float64) ** 2))
                sq_ref += float(np.sum(ref_x.astype(np.float64) ** 2))
                sq_dq += float(np.sum(dq.astype(np.float64) ** 2))
                dot += float(np.sum(dq.astype(np.float64) * ref_x.astype(np.float64)))
                max_diff = max(max_diff, float(np.max(np.abs(err))))
                checked += 1
    rmse = float(np.sqrt(sq_err / (checked * dims)))
    rel_l2 = float(np.sqrt(sq_err / max(sq_ref, 1e-30)))
    snr = float(-20.0 * np.log10(rel_l2))
    cos = float(dot / np.sqrt(max(sq_dq * sq_ref, 1e-30)))
    print(
        f"VERIFY_OK checked={checked} rows ({checked * dims:,} values) across {len(shards)} shards "
        f"| rmse={rmse:.6e} max_abs={max_diff:.6e} rel_l2={rel_l2:.6f} snr={snr:.2f}dB cos={cos:.8f}",
        flush=True,
    )


def main():
    p = argparse.ArgumentParser(description="Convert BF16 Flash Next ngram_embedding.safetensors to Q8_0 safetensors")
    p.add_argument("--src", required=True, help="Source BF16 ngram_embedding.safetensors")
    p.add_argument("--dst", help="Destination Q8_0 safetensors (required unless --compare only)")
    p.add_argument("--group", type=int, default=32, choices=(32, 128), help="Quantization group size (default 32)")
    p.add_argument("--compare", action="store_true", help="Measure round-trip error for group=32 and group=128")
    p.add_argument("--verify", action="store_true", help="Spot-check converted file against source")
    args = p.parse_args()
    if args.compare:
        compare_groups(args.src)
    if args.dst:
        convert(args.src, args.dst, args.group)
        if args.verify:
            verify(args.src, args.dst, args.group)
    elif args.verify:
        raise SystemExit("--verify requires --dst")


if __name__ == "__main__":
    main()
