//! Muse-Glimmer-1.5-30B text-only forward pass (EXL3 mul1/mul24 on HIP, ring KV for sliding layers).

const std = @import("std");
const hip = @import("hip");
const load = @import("load.zig");
const config = @import("config.zig");
const taps_mod = @import("taps.zig");
const mgl = hip.launches.muse_glimmer;

const Weights = load.Weights;
const Config = config.Config;
const Ops = hip.ops.Ops;
const Tensor = hip.ops.Tensor;
const Runtime = hip.Runtime;

pub const max_streams: usize = taps_mod.max_streams;

/// KV slots allocated for a layer: full_attention gets `slots`, sliding_attention gets a `window + 1` ring buffer.
pub fn layerSlots(cfg: Config, layer: usize, slots: usize) usize {
    return if (cfg.full[layer]) slots else @min(slots, cfg.window + 1);
}

pub const KvLayout = struct {
    layer_offsets: [config.max_layers]usize,
    layer_slots: [config.max_layers]usize,
    total_bytes_one: usize,
};

fn computeKvLayout(cfg: Config, slots: usize) KvLayout {
    var lay: KvLayout = .{
        .layer_offsets = @splat(0),
        .layer_slots = @splat(0),
        .total_bytes_one = 0,
    };
    var off: usize = 0;
    for (0..cfg.layers) |i| {
        const ls = layerSlots(cfg, i, slots);
        lay.layer_offsets[i] = off;
        lay.layer_slots[i] = ls;
        off += cfg.kv_heads * ls * cfg.head_dim * 2;
    }
    lay.total_bytes_one = off;
    return lay;
}

pub fn kvStreamLayerOffset(lay: KvLayout, streams: usize, layers: usize, slot: usize, layer: usize) !usize {
    try taps_mod.checkSlot(streams, slot);
    if (layer >= layers) return error.InvalidLayer;
    const stream_off = try std.math.mul(usize, slot, lay.total_bytes_one);
    return std.math.add(usize, stream_off, lay.layer_offsets[layer]);
}

pub const KvCache = struct {
    k: hip.DeviceBuffer,
    v: hip.DeviceBuffer,
    slots: usize,
    streams: usize = 1,
    layers: usize,
    kv_heads: usize,
    head_dim: usize,
    layer_offsets: [config.max_layers]usize,
    layer_slots: [config.max_layers]usize,
    total_bytes_one: usize,

    pub fn init(r: *const Runtime, cfg: Config, slots: usize, streams: usize) !KvCache {
        try taps_mod.checkSlot(streams, 0);
        const lay = computeKvLayout(cfg, slots);
        const total = try std.math.mul(usize, lay.total_bytes_one, streams);
        var k = try hip.DeviceBuffer.alloc(r, total);
        errdefer k.free();
        const v = try hip.DeviceBuffer.alloc(r, total);
        return .{
            .k = k,
            .v = v,
            .slots = slots,
            .streams = streams,
            .layers = cfg.layers,
            .kv_heads = cfg.kv_heads,
            .head_dim = cfg.head_dim,
            .layer_offsets = lay.layer_offsets,
            .layer_slots = lay.layer_slots,
            .total_bytes_one = lay.total_bytes_one,
        };
    }

    pub fn deinit(c: *KvCache) void {
        c.v.free();
        c.k.free();
        c.* = undefined;
    }

    pub fn layerPtrSlot(c: *const KvCache, base: hip.DeviceBuffer, slot: usize, layer: usize) !u64 {
        try taps_mod.checkSlot(c.streams, slot);
        if (layer >= c.layers) return error.InvalidLayer;
        return base.base() + slot * c.total_bytes_one + c.layer_offsets[layer];
    }

    pub fn layerPtr(c: *const KvCache, base: hip.DeviceBuffer, layer: usize) u64 {
        return base.base() + c.layer_offsets[layer];
    }

    pub fn layerSlotCount(c: *const KvCache, layer: usize) usize {
        return c.layer_slots[layer];
    }
};

pub fn kvBytesFor(cfg: Config, slots: usize, streams: usize) usize {
    return computeKvLayout(cfg, slots).total_bytes_one * 2 * streams;
}

pub fn kvBytes(cfg: Config, slots: usize) usize {
    return kvBytesFor(cfg, slots, 1);
}

/// Optional hooks for DFlash2 tap capture and non-final prefill chunk skips.
pub const Options = struct {
    taps: ?*const taps_mod.TapRing = null,
    tap_skip_rows: usize = 0,
    kv_only_final_layer: bool = false,
    emit_logits: bool = true,
    stream_slot: usize = 0,
    /// Optional device int32 holding live pos0 for cached HIP graph replay (0: use host pos0).
    pos0_dev: u64 = 0,
    /// Optional fixed Split-KV count for full-attention layers during graph capture (0: auto).
    attn_splits: usize = 0,
    /// Explicit sliding-window staging override for cached graphs (null: true under pos0_dev, else pos0+rows > lslots).
    sliding_stage: ?bool = null,
};

/// Whether sliding-window K/V writes wrap over live keys and require k_stage/v_stage + kvCommit.
pub fn needsSlidingStage(window: usize, rows: usize, pos0: usize, sliding_slots: usize) bool {
    return window > 0 and rows > 1 and pos0 + rows > sliding_slots;
}

/// Resolve staging policy for a layer under optional device pos0 and explicit graph key override.
pub fn resolveSlidingStage(win: usize, rows: usize, pos0: usize, lslots: usize, pos0_dev: u64, override: ?bool) bool {
    if (win == 0 or rows <= 1) return false;
    if (override) |ov| return ov;
    return pos0_dev != 0 or pos0 + rows > lslots;
}

/// Run one text-only forward pass for `rows` tokens at positions `[pos0, pos0 + rows)`.
pub fn forward(
    o: Ops,
    w: *const Weights,
    kv: *const KvCache,
    ids_dev: u64,
    pos0: usize,
    rows: usize,
    logits_out: u64,
    last_only: bool,
) !void {
    return forwardOpts(o, w, kv, ids_dev, pos0, rows, logits_out, last_only, .{});
}

pub fn forwardOpts(
    o: Ops,
    w: *const Weights,
    kv: *const KvCache,
    ids_dev: u64,
    pos0: usize,
    rows: usize,
    logits_out: u64,
    last_only: bool,
    opts: Options,
) !void {
    const cfg = w.cfg;
    const h = cfg.hidden;
    const inter = cfg.intermediate;
    const q_dim = cfg.heads * cfg.head_dim;
    const kv_dim = cfg.kv_heads * cfg.head_dim;
    const eps: f32 = @floatCast(cfg.eps);
    const post_eps: f32 = @floatCast(cfg.post_eps);
    const sm_scale = cfg.smScale();
    try taps_mod.checkSlot(kv.streams, opts.stream_slot);
    const tap_base: u64 = if (opts.taps) |tr| try tr.slotBase(opts.stream_slot) else 0;

    const res = try o.arena.of(f32, rows * h);
    const norm_bf16 = try o.arena.take(rows * h * 2);
    const att_f32 = try o.arena.of(f32, rows * q_dim);
    const gate_bf16 = try o.arena.take(rows * q_dim * 2);
    const q_rot = try o.arena.of(f32, rows * q_dim);
    const mlp_bf16 = try o.arena.take(rows * inter * 2);

    try mgl.embedNorm(o.l, w.embed_tokens, ids_dev, res, rows, h, cfg.vocab, eps, o.stream);

    for (w.layers, 0..) |L, i| {
        const mark = o.arena.mark();
        defer o.arena.release(mark);

        try mgl.rmsBias1(o.l, res, L.input_norm, norm_bf16, rows, h, eps, o.stream);
        const x_norm: Tensor = .{ .ptr = norm_bf16, .kind = .bf16 };
        var qkvg: [4]Tensor = undefined;
        const qkvg_ps = [_]hip.ops.Projection{ L.q, L.k, L.v, L.g };
        if (!try hip.ops.exl3.projectGroup(o, x_norm, &qkvg_ps, rows, &qkvg)) {
            qkvg[0] = try hip.ops.exl3.project(o, x_norm, L.q, L.q.exl3.?, rows, false);
            qkvg[1] = try hip.ops.exl3.project(o, x_norm, L.k, L.k.exl3.?, rows, false);
            qkvg[2] = try hip.ops.exl3.project(o, x_norm, L.v, L.v.exl3.?, rows, false);
            qkvg[3] = try hip.ops.exl3.project(o, x_norm, L.g, L.g.exl3.?, rows, false);
        }
        const q = qkvg[0];
        const k = qkvg[1];
        const v = qkvg[2];
        const g = qkvg[3];

        const kc = try kv.layerPtrSlot(kv.k, opts.stream_slot, i);
        const vc = try kv.layerPtrSlot(kv.v, opts.stream_slot, i);
        const lslots = kv.layerSlotCount(i);
        const win = cfg.windowPast(i);
        // Only stage sliding layers when wrapping (or forced); avoids splitting online softmax at pos0 under <= 2048.
        const needs_stage = resolveSlidingStage(win, rows, pos0, lslots, opts.pos0_dev, opts.sliding_stage);
        const k_stage: u64 = if (needs_stage) try o.arena.take(rows * kv_dim * 2) else 0;
        const v_stage: u64 = if (needs_stage) try o.arena.take(rows * kv_dim * 2) else 0;
        try mgl.qkNormRopePos(o.l, q.ptr, @backingInt(q.kind), k.ptr, @backingInt(k.kind), v.ptr, @backingInt(v.kind), q_rot, kc, vc, k_stage, v_stage, rows, cfg.heads, cfg.kv_heads, cfg.head_dim, pos0, lslots, eps, cfg.ropeTheta(i), win, opts.pos0_dev, o.stream);

        // PR #11120: on non-final single-slot prefill chunks, break after layer 51 writes K/V (unless tapped).
        if (opts.kv_only_final_layer and i + 1 == cfg.layers and (opts.taps == null or opts.taps.?.slotOf(i) == null)) {
            if (needs_stage) {
                try mgl.kvCommitPos(o.l, k_stage, v_stage, kc, vc, rows, cfg.kv_heads, cfg.head_dim, pos0, lslots, win, opts.pos0_dev, o.stream);
            }
            break;
        }

        if (mgl.canUseWmmaPrefillAttn(o.l.dense.wmma12, o.prefill, o.window, rows, cfg.heads, cfg.kv_heads, cfg.head_dim)) {
            try mgl.causalAttnWmma12(o.l, q_rot, kc, vc, k_stage, v_stage, att_f32, rows, cfg.heads, cfg.kv_heads, cfg.head_dim, pos0, lslots, sm_scale, win, o.stream);
        } else {
            const max_klen = if (win > 0) @min(pos0 + rows, win + 1) else (pos0 + rows);
            const splits = if (win > 0) 1 else if (opts.attn_splits > 0) opts.attn_splits else mgl.attnSplits(rows, cfg.heads, max_klen);
            const part_ml: u64 = if (splits > 1) try o.arena.of(f32, splits * rows * cfg.heads * 2) else 0;
            const part_acc: u64 = if (splits > 1) try o.arena.of(f32, splits * rows * cfg.heads * cfg.head_dim) else 0;
            try mgl.causalAttnPos(o.l, q_rot, kc, vc, k_stage, v_stage, att_f32, part_ml, part_acc, rows, cfg.heads, cfg.kv_heads, cfg.head_dim, pos0, lslots, sm_scale, win, splits, opts.pos0_dev, o.stream);
        }
        if (needs_stage) {
            try mgl.kvCommitPos(o.l, k_stage, v_stage, kc, vc, rows, cfg.kv_heads, cfg.head_dim, pos0, lslots, win, opts.pos0_dev, o.stream);
        }
        try mgl.mulSigmoid(o.l, att_f32, g.ptr, @backingInt(g.kind), gate_bf16, rows * q_dim, o.stream);

        const o_in: Tensor = .{ .ptr = gate_bf16, .kind = .bf16 };
        const attn_out = try hip.ops.exl3.project(o, o_in, L.o, L.o.exl3.?, rows, false);
        try mgl.postNormAdd(o.l, res, attn_out.ptr, @backingInt(attn_out.kind), L.post_attn_norm, rows, h, post_eps, o.stream);

        try mgl.rmsBias1(o.l, res, L.pre_ffn_norm, norm_bf16, rows, h, eps, o.stream);
        const ffn_in: Tensor = .{ .ptr = norm_bf16, .kind = .bf16 };
        var gu: [2]Tensor = undefined;
        const gu_ps = [_]hip.ops.Projection{ L.mlp_gate, L.mlp_up };
        if (!try hip.ops.exl3.projectGroup(o, ffn_in, &gu_ps, rows, &gu)) {
            gu[0] = try hip.ops.exl3.project(o, ffn_in, L.mlp_gate, L.mlp_gate.exl3.?, rows, false);
            gu[1] = try hip.ops.exl3.project(o, ffn_in, L.mlp_up, L.mlp_up.exl3.?, rows, false);
        }
        const mg = gu[0];
        const mu = gu[1];
        try mgl.swiglu(o.l, mg.ptr, @backingInt(mg.kind), mu.ptr, @backingInt(mu.kind), mlp_bf16, rows * inter, o.stream);
        const md = try hip.ops.exl3.project(o, .{ .ptr = mlp_bf16, .kind = .bf16 }, L.mlp_down, L.mlp_down.exl3.?, rows, false);
        try mgl.postNormAdd(o.l, res, md.ptr, @backingInt(md.kind), L.post_ffn_norm, rows, h, post_eps, o.stream);
        if (opts.taps) |tr| {
            if (tr.slotOf(i)) |slot| {
                if (opts.tap_skip_rows < rows) {
                    const keep_rows = rows - opts.tap_skip_rows;
                    const res_src = res + opts.tap_skip_rows * h * 4;
                    const tap_pos_dev: u64 = if (opts.tap_skip_rows == 0) opts.pos0_dev else 0;
                    try mgl.tapRingRowPos(o.l, res_src, tap_base, keep_rows, h, tr.n_taps, slot, pos0 + opts.tap_skip_rows, tr.rows, tap_pos_dev, o.stream);
                }
            }
        }
    }

    if (!opts.emit_logits) return;
    const head_rows: usize = if (last_only) 1 else rows;
    const res_head = if (last_only) res + (rows - 1) * h * 4 else res;
    try mgl.rmsPlain(o.l, res_head, w.final_norm, norm_bf16, head_rows, h, eps, o.stream);
    const raw_logits = try hip.ops.exl3.project(o, .{ .ptr = norm_bf16, .kind = .bf16 }, w.lm_head, w.lm_head.exl3.?, head_rows, false);
    try mgl.softcapSlice(o.l, raw_logits.ptr, @backingInt(raw_logits.kind), logits_out, head_rows, w.lm_head.n, cfg.vocab, @floatCast(cfg.out_mult), @floatCast(cfg.softcap), o.stream);
}

/// One contiguous token segment for one stream inside a batched multi-stream forward pass.
pub const BatchSeg = struct {
    slot: usize,
    pos0: usize,
    rows: usize,
    row_off: usize,
    tap_skip_rows: usize = 0,
};

/// Pack per-stream segments into `out` and return total batched rows (checks bounds and slot validity).
pub fn packBatchSegs(
    streams: usize,
    context: usize,
    slots: []const usize,
    pos0s: []const usize,
    row_counts: []const usize,
    out: []BatchSeg,
) !usize {
    if (slots.len == 0 or slots.len != pos0s.len or slots.len != row_counts.len or out.len < slots.len)
        return error.BadWindow;
    var off: usize = 0;
    for (slots, pos0s, row_counts, out[0..slots.len]) |slot, pos0, rows, *dst| {
        try taps_mod.checkSlot(streams, slot);
        if (rows == 0) return error.BadWindow;
        if (pos0 + rows > context) return error.ContextOverflow;
        dst.* = .{ .slot = slot, .pos0 = pos0, .rows = rows, .row_off = off };
        off = try std.math.add(usize, off, rows);
    }
    return off;
}

/// Batched multi-stream forward pass: runs all norms, EXL3 projections (QKVg, O, MLP, lm_head),
/// activations, and softcap ONCE over `total_rows` (1x weight read), iterating per-segment only
/// for qkNormRope, causalAttn (+ optional kvCommit), and tapRingRow.
pub fn forwardBatch(
    o: Ops,
    w: *const Weights,
    kv: *const KvCache,
    ids_dev: u64,
    segs: []const BatchSeg,
    total_rows: usize,
    logits_out: u64,
    opts: Options,
) !void {
    if (segs.len == 0 or total_rows == 0) return error.BadWindow;
    var check_rows: usize = 0;
    for (segs) |seg| {
        try taps_mod.checkSlot(kv.streams, seg.slot);
        if (seg.rows == 0 or seg.row_off != check_rows) return error.BadWindow;
        check_rows = try std.math.add(usize, check_rows, seg.rows);
    }
    if (check_rows != total_rows) return error.BadWindow;

    const cfg = w.cfg;
    const h = cfg.hidden;
    const inter = cfg.intermediate;
    const q_dim = cfg.heads * cfg.head_dim;
    const kv_dim = cfg.kv_heads * cfg.head_dim;
    const eps: f32 = @floatCast(cfg.eps);
    const post_eps: f32 = @floatCast(cfg.post_eps);
    const sm_scale = cfg.smScale();

    const res = try o.arena.of(f32, total_rows * h);
    const norm_bf16 = try o.arena.take(total_rows * h * 2);
    const att_f32 = try o.arena.of(f32, total_rows * q_dim);
    const gate_bf16 = try o.arena.take(total_rows * q_dim * 2);
    const q_rot = try o.arena.of(f32, total_rows * q_dim);
    const mlp_bf16 = try o.arena.take(total_rows * inter * 2);

    try mgl.embedNorm(o.l, w.embed_tokens, ids_dev, res, total_rows, h, cfg.vocab, eps, o.stream);

    for (w.layers, 0..) |L, i| {
        const mark = o.arena.mark();
        defer o.arena.release(mark);

        try mgl.rmsBias1(o.l, res, L.input_norm, norm_bf16, total_rows, h, eps, o.stream);
        const x_norm: Tensor = .{ .ptr = norm_bf16, .kind = .bf16 };
        var qkvg: [4]Tensor = undefined;
        const qkvg_ps = [_]hip.ops.Projection{ L.q, L.k, L.v, L.g };
        if (!try hip.ops.exl3.projectGroup(o, x_norm, &qkvg_ps, total_rows, &qkvg)) {
            qkvg[0] = try hip.ops.exl3.project(o, x_norm, L.q, L.q.exl3.?, total_rows, false);
            qkvg[1] = try hip.ops.exl3.project(o, x_norm, L.k, L.k.exl3.?, total_rows, false);
            qkvg[2] = try hip.ops.exl3.project(o, x_norm, L.v, L.v.exl3.?, total_rows, false);
            qkvg[3] = try hip.ops.exl3.project(o, x_norm, L.g, L.g.exl3.?, total_rows, false);
        }
        const q = qkvg[0];
        const k = qkvg[1];
        const v = qkvg[2];
        const g = qkvg[3];

        const lslots = kv.layerSlotCount(i);
        const win = cfg.windowPast(i);
        for (segs) |seg| {
            const seg_mark = o.arena.mark();
            defer o.arena.release(seg_mark);
            const q_seg = q.ptr + seg.row_off * q_dim * q.kind.size();
            const k_seg = k.ptr + seg.row_off * kv_dim * k.kind.size();
            const v_seg = v.ptr + seg.row_off * kv_dim * v.kind.size();
            const q_rot_seg = q_rot + seg.row_off * q_dim * 4;
            const att_seg = att_f32 + seg.row_off * q_dim * 4;
            const kc = try kv.layerPtrSlot(kv.k, seg.slot, i);
            const vc = try kv.layerPtrSlot(kv.v, seg.slot, i);
            const needs_stage = needsSlidingStage(win, seg.rows, seg.pos0, lslots);
            const k_stage: u64 = if (needs_stage) try o.arena.take(seg.rows * kv_dim * 2) else 0;
            const v_stage: u64 = if (needs_stage) try o.arena.take(seg.rows * kv_dim * 2) else 0;
            try mgl.qkNormRopePos(o.l, q_seg, @backingInt(q.kind), k_seg, @backingInt(k.kind), v_seg, @backingInt(v.kind), q_rot_seg, kc, vc, k_stage, v_stage, seg.rows, cfg.heads, cfg.kv_heads, cfg.head_dim, seg.pos0, lslots, eps, cfg.ropeTheta(i), win, 0, o.stream);
            const max_klen = if (win > 0) @min(seg.pos0 + seg.rows, win + 1) else (seg.pos0 + seg.rows);
            const splits = if (win > 0) 1 else mgl.attnSplits(seg.rows, cfg.heads, max_klen);
            const part_ml: u64 = if (splits > 1) try o.arena.of(f32, splits * seg.rows * cfg.heads * 2) else 0;
            const part_acc: u64 = if (splits > 1) try o.arena.of(f32, splits * seg.rows * cfg.heads * cfg.head_dim) else 0;
            try mgl.causalAttnPos(o.l, q_rot_seg, kc, vc, k_stage, v_stage, att_seg, part_ml, part_acc, seg.rows, cfg.heads, cfg.kv_heads, cfg.head_dim, seg.pos0, lslots, sm_scale, win, splits, 0, o.stream);
            if (needs_stage) {
                try mgl.kvCommitPos(o.l, k_stage, v_stage, kc, vc, seg.rows, cfg.kv_heads, cfg.head_dim, seg.pos0, lslots, win, 0, o.stream);
            }
        }
        try mgl.mulSigmoid(o.l, att_f32, g.ptr, @backingInt(g.kind), gate_bf16, total_rows * q_dim, o.stream);

        const o_in: Tensor = .{ .ptr = gate_bf16, .kind = .bf16 };
        const attn_out = try hip.ops.exl3.project(o, o_in, L.o, L.o.exl3.?, total_rows, false);
        try mgl.postNormAdd(o.l, res, attn_out.ptr, @backingInt(attn_out.kind), L.post_attn_norm, total_rows, h, post_eps, o.stream);

        try mgl.rmsBias1(o.l, res, L.pre_ffn_norm, norm_bf16, total_rows, h, eps, o.stream);
        const ffn_in: Tensor = .{ .ptr = norm_bf16, .kind = .bf16 };
        var gu: [2]Tensor = undefined;
        const gu_ps = [_]hip.ops.Projection{ L.mlp_gate, L.mlp_up };
        if (!try hip.ops.exl3.projectGroup(o, ffn_in, &gu_ps, total_rows, &gu)) {
            gu[0] = try hip.ops.exl3.project(o, ffn_in, L.mlp_gate, L.mlp_gate.exl3.?, total_rows, false);
            gu[1] = try hip.ops.exl3.project(o, ffn_in, L.mlp_up, L.mlp_up.exl3.?, total_rows, false);
        }
        const mg = gu[0];
        const mu = gu[1];
        try mgl.swiglu(o.l, mg.ptr, @backingInt(mg.kind), mu.ptr, @backingInt(mu.kind), mlp_bf16, total_rows * inter, o.stream);
        const md = try hip.ops.exl3.project(o, .{ .ptr = mlp_bf16, .kind = .bf16 }, L.mlp_down, L.mlp_down.exl3.?, total_rows, false);
        try mgl.postNormAdd(o.l, res, md.ptr, @backingInt(md.kind), L.post_ffn_norm, total_rows, h, post_eps, o.stream);
        if (opts.taps) |tr| {
            if (tr.slotOf(i)) |tap_slot| {
                for (segs) |seg| {
                    if (seg.tap_skip_rows < seg.rows) {
                        const keep_rows = seg.rows - seg.tap_skip_rows;
                        const res_src = res + (seg.row_off + seg.tap_skip_rows) * h * 4;
                        const tap_base = try tr.slotBase(seg.slot);
                        try mgl.tapRingRowPos(o.l, res_src, tap_base, keep_rows, h, tr.n_taps, tap_slot, seg.pos0 + seg.tap_skip_rows, tr.rows, 0, o.stream);
                    }
                }
            }
        }
    }

    if (!opts.emit_logits) return;
    try mgl.rmsPlain(o.l, res, w.final_norm, norm_bf16, total_rows, h, eps, o.stream);
    const raw_logits = try hip.ops.exl3.project(o, .{ .ptr = norm_bf16, .kind = .bf16 }, w.lm_head, w.lm_head.exl3.?, total_rows, false);
    try mgl.softcapSlice(o.l, raw_logits.ptr, @backingInt(raw_logits.kind), logits_out, total_rows, w.lm_head.n, cfg.vocab, @floatCast(cfg.out_mult), @floatCast(cfg.softcap), o.stream);
}
test "kvBytes matches Muse-Glimmer-1.5-30B 39xsliding(2048)+13xfull math" {
    var c: Config = .{
        .layers = 52,
        .hidden = 6656,
        .intermediate = 19968,
        .heads = 32,
        .kv_heads = 2,
        .head_dim = 128,
        .window = 2047,
        .vocab = 202048,
        .eps = 1e-5,
        .post_eps = 1e-8,
        .qk_scale = 3.87,
        .out_mult = 0.19611613513818404,
        .softcap = 20.0,
    };
    for (0..52) |i| c.full[i] = (i % 4 == 3);
    // 13 full layers * 1024 B/tok + 39 sliding layers * 2048 * 1024 B
    try std.testing.expectEqual(@as(usize, 13 * 32768 * 1024 + 39 * 2048 * 1024), kvBytes(c, 32768));
    try std.testing.expectEqual(@as(usize, 1826619392), kvBytes(c, 131072)); // 1.70 GiB
    try std.testing.expectEqual(@as(usize, 2808086528), kvBytes(c, 204800)); // 2.62 GiB
    try std.testing.expectEqual(@as(usize, 2048), layerSlots(c, 0, 131072));
    try std.testing.expectEqual(@as(usize, 131072), layerSlots(c, 3, 131072));
    try std.testing.expectEqual(@as(usize, 512), layerSlots(c, 0, 512));
    try std.testing.expectEqual(@as(usize, 0), c.windowPast(3));
    try std.testing.expectEqual(@as(usize, 2047), c.windowPast(0));
    // Check non-overlapping layer offsets.
    const lay = computeKvLayout(c, 131072);
    try std.testing.expectEqual(@as(usize, 1826619392 / 2), lay.total_bytes_one);
    try std.testing.expectEqual(@as(usize, 3 * 2048 * 512), lay.layer_offsets[3]);
    try std.testing.expectEqual(@as(usize, 3 * 2048 * 512 + 131072 * 512), lay.layer_offsets[4]);
    // Multi-stream VRAM: c=4 @ 128K BF16 = 6.81 GiB, @ 200K BF16 = 10.46 GiB.
    try std.testing.expectEqual(@as(usize, 4 * 1826619392), kvBytesFor(c, 131072, 4));
    try std.testing.expectEqual(@as(usize, 4 * 2808086528), kvBytesFor(c, 204800, 4));
    // Every (stream, layer) byte range is disjoint and stays inside total_bytes_one * 4.
    var prev_end: usize = 0;
    for (0..4) |s| {
        for (0..c.layers) |l| {
            const off = try kvStreamLayerOffset(lay, 4, c.layers, s, l);
            const bytes = c.kv_heads * lay.layer_slots[l] * c.head_dim * 2;
            try std.testing.expectEqual(prev_end, off);
            prev_end = off + bytes;
        }
    }
    try std.testing.expectEqual(lay.total_bytes_one * 4, prev_end);
    try std.testing.expectError(error.InvalidStreamSlot, kvStreamLayerOffset(lay, 4, c.layers, 4, 0));
    try std.testing.expectError(error.InvalidStreamCount, kvStreamLayerOffset(lay, 5, c.layers, 0, 0));
    try std.testing.expectError(error.InvalidLayer, kvStreamLayerOffset(lay, 4, c.layers, 0, 52));
}

test "canUseWmmaPrefillAttn selects WMMA12 only for Muse prefill geometry" {
    try std.testing.expect(mgl.canUseWmmaPrefillAttn(true, true, false, 2048, 32, 2, 128));
    try std.testing.expect(mgl.canUseWmmaPrefillAttn(true, true, false, 16, 32, 2, 128));
    try std.testing.expect(!mgl.canUseWmmaPrefillAttn(true, true, false, 15, 32, 2, 128));
    try std.testing.expect(!mgl.canUseWmmaPrefillAttn(true, false, false, 2048, 32, 2, 128));
    try std.testing.expect(!mgl.canUseWmmaPrefillAttn(true, true, true, 2048, 32, 2, 128));
    try std.testing.expect(!mgl.canUseWmmaPrefillAttn(false, true, false, 2048, 32, 2, 128));
    try std.testing.expect(!mgl.canUseWmmaPrefillAttn(true, true, false, 2048, 32, 4, 128));
    try std.testing.expect(!mgl.canUseWmmaPrefillAttn(true, true, false, 2048, 32, 2, 64));
}

test "resolveSlidingStage keeps pre-wrap decode unstaged to match single-pass softmax" {
    try std.testing.expect(!needsSlidingStage(2047, 7, 165, 2048));
    try std.testing.expect(!needsSlidingStage(2047, 8, 2040, 2048));
    try std.testing.expect(needsSlidingStage(2047, 8, 2041, 2048));
    try std.testing.expect(!needsSlidingStage(2047, 1, 2048, 2048));
    try std.testing.expect(!needsSlidingStage(0, 16, 4096, 4096));
    try std.testing.expect(!resolveSlidingStage(2047, 7, 165, 2048, 0x1000, false));
    try std.testing.expect(resolveSlidingStage(2047, 7, 165, 2048, 0x1000, true));
    try std.testing.expect(resolveSlidingStage(2047, 7, 165, 2048, 0x1000, null));
    try std.testing.expect(!resolveSlidingStage(2047, 1, 2048, 2048, 0x1000, true));
    try std.testing.expect(!resolveSlidingStage(0, 16, 165, 2048, 0x1000, true));
}

test "packBatchSegs computes contiguous row offsets across active streams and checks bounds" {
    var segs: [4]BatchSeg = undefined;
    const total = try packBatchSegs(4, 204800, &.{ 0, 2, 1, 3 }, &.{ 100, 2050, 500, 0 }, &.{ 8, 16, 1, 4 }, &segs);
    try std.testing.expectEqual(@as(usize, 29), total);
    try std.testing.expectEqual(@as(usize, 0), segs[0].row_off);
    try std.testing.expectEqual(@as(usize, 8), segs[1].row_off);
    try std.testing.expectEqual(@as(usize, 24), segs[2].row_off);
    try std.testing.expectEqual(@as(usize, 25), segs[3].row_off);
    try std.testing.expectEqual(@as(usize, 2), segs[1].slot);
    try std.testing.expectEqual(@as(usize, 2050), segs[1].pos0);
    try std.testing.expectError(error.BadWindow, packBatchSegs(4, 204800, &.{0}, &.{0}, &.{0}, &segs));
    try std.testing.expectError(error.InvalidStreamSlot, packBatchSegs(4, 204800, &.{4}, &.{0}, &.{1}, &segs));
    try std.testing.expectError(error.ContextOverflow, packBatchSegs(4, 100, &.{0}, &.{98}, &.{3}, &segs));
}
