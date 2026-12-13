//! Flash Next's two mixers on a HIP rank: the Gated DeltaNet and the sparse attention with its indexer.
const std = @import("std");
const hip = @import("hip");
const model = @import("model.zig");
const cache = @import("cache.zig");
const forward = @import("forward.zig");
const exl3_path = @import("exl3_fused_path.zig");
const anchor = @import("anchor.zig");
const gdn = @import("gdn_replay.zig");
const gdn_wy = @import("gdn_wy.zig");
const mrope = @import("mixers_mrope.zig");
const qsa_prefill = @import("qsa_prefill.zig");
const qsa_batch = @import("qsa_batch.zig");
const sparse_tier = @import("sparse_tier.zig");
const decode_m5 = @import("decode_m5.zig");

const Ops = hip.ops.Ops;
const Tensor = hip.ops.Tensor;
const take = forward.take;
pub const updateIndexer = mrope.updateIndexer;

/// normalize_qk's constants: q and k scaled by rsqrt(sum + 1e-6) (q also by dk^-0.5) as an RMS norm with a weight.
pub fn qkConstants(key_dim: usize) struct { q: f32, k: f32, eps: f32 } {
    const inv = std.math.pow(f64, @floatFromInt(key_dim), -0.5);
    return .{ .q = @floatCast(inv * inv), .k = @floatCast(inv), .eps = @floatCast(1e-6 * inv * inv) };
}

/// Optional fused EXL3 prefill I/O: pre-rotated `xh` (FP16/FP8) or W4A8 `in_proj` and HC-write epilogue.
pub const FusedIo = struct {
    pre_xh: ?[4]u64 = null,
    pre_xa: ?[4]u64 = null,
    w4a8_in: bool = false,
    hc_h: u64 = 0,
    hc_inject: u64 = 0,
    hc_part_sq: u64 = 0,
    hc_layout: hip.ops.exl3.HcLayout = .{},
};

/// The Gated DeltaNet over every segment: products and norms on all rows, conv and recurrence a stream at a time.
pub fn linear(
    o: Ops,
    m: *const model.Model,
    l: model.Linear,
    segs: []const forward.Seg,
    index: usize,
    x: Tensor,
    rows: usize,
    window: bool,
) !Tensor {
    return linearFused(o, m, l, segs, index, x, rows, window, null);
}

/// `linear`, with optional fused EXL3 pre-rotated input (`qkv`, `z`) + paired F16 (`a`, `b`) and HC-write `out_proj`.
pub fn linearFused(
    o: Ops,
    m: *const model.Model,
    l: model.Linear,
    segs: []const forward.Seg,
    index: usize,
    x: Tensor,
    rows: usize,
    window: bool,
    fused_io: ?FusedIo,
) !Tensor {
    const d = m.dims;
    if (window and fused_io == null and decode_m5.canConvPlan1(o, m, l, segs, x, rows)) return decode_m5.linearConvPlan1(o, m, l, segs, index, x, rows);
    if (window and fused_io == null) if (m.anchor) |st| if (anchor.canFuseAb(o, m, l, segs, index, x, rows, st)) {
        if (try decode_m5.tryLinearAnchorFused(o, m, l, segs, index, x, rows, st)) |res| return res;
        var qz: [2]Tensor = undefined;
        if (!try o.projectGroup(x, &.{ l.qkv, l.z }, rows, &qz)) {
            qz[0] = try o.project(x, l.qkv, rows, false);
            qz[1] = try o.project(x, l.z, rows, false);
        }
        return anchor.linear(o, m, l, segs, index, qz[0], qz[1], x, x, rows, st, true);
    };
    const ch = d.convWidth();
    const kw = d.key_heads * d.key_dim;
    const vw = d.value_heads * d.value_dim;
    var outs: [4]Tensor = undefined;
    if (fused_io != null and (fused_io.?.pre_xh != null or fused_io.?.w4a8_in)) {
        try exl3_path.linearInProj(o, l, x, rows, fused_io.?, &outs);
    } else if (!try o.projectGroup(x, &.{ l.qkv, l.z, l.a, l.b }, rows, &outs)) {
        for (&outs, [_]model.Projection{ l.qkv, l.z, l.a, l.b }) |*t, p| t.* = try o.project(x, p, rows, false);
    }
    const qkv, const z, const a, const b = outs;
    if (window) if (m.anchor) |st| return anchor.linear(o, m, l, segs, index, qkv, z, a, b, rows, st, false);
    if (window) if (m.gdn) |s| return gdn.linear(o, m, l, segs, index, qkv, z, a, b, rows, s);
    if (gdn_wy.eligible(o, m, rows, window)) return gdn_wy.linear(o, m, l, segs, index, qkv, z, a, b, rows, fused_io);
    const q = try o.arena.of(f32, rows * kw);
    const k = try o.arena.of(f32, rows * kw);
    const v = try o.arena.of(f32, rows * vw);
    const gate = try o.arena.of(f32, rows * d.value_heads);
    const beta = try o.arena.of(f32, rows * d.value_heads);
    if (window) {
        // a window's conv, split, q and k norms and gates in one launch a stream, each row's conv state kept aside
        var at_row: usize = 0;
        for (segs) |g| {
            const n = g.tokens.len;
            const nh = n * d.value_heads;
            try o.l.tf_conv_split(.{
                .x = forward.at(qkv, at_row * ch).ptr,
                .kind = @backingInt(m.act),
                .weight = l.conv,
                .state = g.c.linearAt(index).conv,
                .states = g.c.snapshot(index, 0).conv,
                .qn = q + at_row * kw * 4,
                .kn = k + at_row * kw * 4,
                .v = v + at_row * vw * 4,
                .channels = @intCast(ch),
                .kernel = @intCast(d.conv),
                .rows = @intCast(n),
                .kw = @intCast(kw),
                .vw = @intCast(vw),
                .qw = m.qk.q,
                .kw_w = m.qk.k,
                .eps = m.qk.eps,
                .norm = 128,
                .ga = forward.at(a, at_row * d.value_heads).ptr,
                .gb = forward.at(b, at_row * d.value_heads).ptr,
                .a_log = l.a_log,
                .dt_bias = l.dt_bias,
                .gate = gate + at_row * d.value_heads * 4,
                .beta = beta + at_row * d.value_heads * 4,
                .gcount = @intCast(nh),
                .heads = @intCast(d.value_heads),
            }, o.stream);
            at_row += n;
        }
        return recur(o, m, l, segs, index, q, k, v, gate, beta, z, rows, true, null);
    }
    if (o.fused() and d.key_dim == 128 and d.conv <= 8) {
        // a stream's conv, split, q and k norms and gates in one launch (tf_gdn_prompt_prep: the chain's values)
        var at_row: usize = 0;
        for (segs) |g| {
            const n = g.tokens.len;
            const st = g.c.linearAt(index);
            const conv_bytes = (d.conv - 1) * ch * 4;
            const next = try o.arena.take(conv_bytes);
            // each kept row inside the chunk: the prep to it, its conv state aside, then on (a part's launches each)
            var from: usize = 0;
            var state = st.conv;
            for (g.marks) |mk| {
                const side = g.c.sideLinear(mk.side, index).conv;
                try gdnPrep(o, m, l, qkv, a, b, q, k, v, gate, beta, at_row + from, mk.row - from, state, side);
                from = mk.row;
                state = side;
            }
            try gdnPrep(o, m, l, qkv, a, b, q, k, v, gate, beta, at_row + from, n - from, state, next);
            if (o.stream != hip.counting) try hip.runtime.check(o.l.r.api.hipMemcpyDtoDAsync(@ptrFromInt(st.conv), @ptrFromInt(next), conv_bytes, o.stream));
            at_row += n;
        }
        return recur(o, m, l, segs, index, q, k, v, gate, beta, z, rows, false, fused_io);
    }
    const mixed = try o.arena.of(f32, rows * ch);
    var off: usize = 0;
    for (segs) |g| {
        const n = g.tokens.len;
        const st = g.c.linearAt(index);
        const out = mixed + off * ch * 4;
        const conv_bytes = (d.conv - 1) * ch * 4;
        const next = try o.arena.take(conv_bytes);
        // each kept row inside the chunk: the conv to it, its state aside, then on (the sums of chunks split there)
        var from: usize = 0;
        var state = st.conv;
        for (g.marks) |mk| {
            const side = g.c.sideLinear(mk.side, index).conv;
            try o.convPrefill(forward.at(qkv, (off + from) * ch), l.conv, state, out + from * ch * 4, side, mk.row - from, ch, d.conv, null);
            from = mk.row;
            state = side;
        }
        try o.convPrefill(forward.at(qkv, (off + from) * ch), l.conv, state, out + from * ch * 4, next, n - from, ch, d.conv, null);
        if (o.stream != hip.counting) try hip.runtime.check(o.l.r.api.hipMemcpyDtoDAsync(
            @ptrFromInt(st.conv),
            @ptrFromInt(next),
            conv_bytes,
            o.stream,
        ));
        off += n;
    }
    const mixed_t: Tensor = .{ .ptr = mixed, .kind = .f32 };
    const qc = try o.arena.of(f32, rows * kw);
    const kc = try o.arena.of(f32, rows * kw);
    try o.copyCols(mixed_t, ch, 0, qc, rows, kw);
    try o.copyCols(mixed_t, ch, kw, kc, rows, kw);
    try o.copyCols(mixed_t, ch, 2 * kw, v, rows, vw);
    try o.rms(
        .{ .ptr = qc, .kind = .f32 },
        m.qk.q,
        .{ .ptr = q, .kind = .f32 },
        rows * d.key_heads,
        d.key_dim,
        m.qk.eps,
    );
    try o.rms(
        .{ .ptr = kc, .kind = .f32 },
        m.qk.k,
        .{ .ptr = k, .kind = .f32 },
        rows * d.key_heads,
        d.key_dim,
        m.qk.eps,
    );
    try o.gdnGatePrefill(a, b, l.a_log, l.dt_bias, gate, beta, rows, d.value_heads);
    return recur(o, m, l, segs, index, q, k, v, gate, beta, z, rows, false, fused_io);
}

/// tf_gdn_prompt_prep over `n` rows from `row`: conv from `state` (its next state to `next`), split, q/k norms, gates.
fn gdnPrep(
    o: Ops,
    m: *const model.Model,
    l: model.Linear,
    qkv: Tensor,
    a: Tensor,
    b: Tensor,
    q: u64,
    k: u64,
    v: u64,
    gate: u64,
    beta: u64,
    row: usize,
    n: usize,
    state: u64,
    next: u64,
) !void {
    const d = m.dims;
    const ch = d.convWidth();
    const kw = d.key_heads * d.key_dim;
    const vw = d.value_heads * d.value_dim;
    try o.l.tf_gdn_prompt_prep(
        @ptrFromInt(forward.at(qkv, row * ch).ptr),
        @backingInt(m.act),
        @ptrFromInt(l.conv),
        @ptrFromInt(state),
        @ptrFromInt(next),
        @ptrFromInt(q + row * kw * 4),
        @ptrFromInt(k + row * kw * 4),
        @ptrFromInt(v + row * vw * 4),
        @ptrFromInt(m.qk.q),
        @ptrFromInt(m.qk.k),
        m.qk.eps,
        @intCast(n),
        @intCast(kw),
        @intCast(vw),
        @intCast(d.conv),
        @ptrFromInt(forward.at(a, row * d.value_heads).ptr),
        @ptrFromInt(forward.at(b, row * d.value_heads).ptr),
        @ptrFromInt(l.a_log),
        @ptrFromInt(l.dt_bias),
        @ptrFromInt(gate + row * d.value_heads * 4),
        @ptrFromInt(beta + row * d.value_heads * 4),
        @intCast(d.value_heads),
        o.stream,
    );
}

/// The delta rule a stream at a time (a window's rows each with its state kept aside), the gated norm, the out product.
fn recur(
    o: Ops,
    m: *const model.Model,
    l: model.Linear,
    segs: []const forward.Seg,
    index: usize,
    q: u64,
    k: u64,
    v: u64,
    gate: u64,
    beta: u64,
    z: Tensor,
    rows: usize,
    window: bool,
    fused_io: ?FusedIo,
) !Tensor {
    const d = m.dims;
    const kw = d.key_heads * d.key_dim;
    const vw = d.value_heads * d.value_dim;
    const y = try o.arena.of(f32, rows * vw);
    var off: usize = 0;
    for (segs) |g| {
        const n = g.tokens.len;
        const snaps: ?u64 = if (window) g.c.snapshot(index, 0).state else null;
        var from: usize = 0;
        for (g.marks) |mk| {
            // each kept row inside the chunk: the rule to it, its state aside, the rule on from there
            const st = g.c.linearAt(index).state;
            const part = o.arena.mark();
            const p0 = off + from;
            if (m.gdn_state_f16)
                try o.gatedDeltaF16(q + p0 * kw * 4, k + p0 * kw * 4, v + p0 * vw * 4, gate + p0 * d.value_heads * 4, beta + p0 * d.value_heads * 4, st, y + p0 * vw * 4, mk.row - from, d.key_heads, d.value_heads, d.value_dim, null)
            else
                try o.gatedDelta(q + p0 * kw * 4, k + p0 * kw * 4, v + p0 * vw * 4, gate + p0 * d.value_heads * 4, beta + p0 * d.value_heads * 4, st, y + p0 * vw * 4, mk.row - from, d.key_heads, d.value_heads, d.key_dim, d.value_dim, null);
            o.arena.release(part); // its scratch: the next launches on the stream run after it
            if (o.stream != hip.counting) try hip.runtime.check(o.l.r.api.hipMemcpyDtoDAsync(
                @ptrFromInt(g.c.sideLinear(mk.side, index).state),
                @ptrFromInt(st),
                g.c.layout.state_bytes,
                o.stream,
            ));
            from = mk.row;
        }
        const r0 = off + from;
        if (m.gdn_state_f16)
            try o.gatedDeltaF16(q + r0 * kw * 4, k + r0 * kw * 4, v + r0 * vw * 4, gate + r0 * d.value_heads * 4, beta + r0 * d.value_heads * 4, g.c.linearAt(index).state, y + r0 * vw * 4, n - from, d.key_heads, d.value_heads, d.value_dim, snaps)
        else
            try o.gatedDelta(q + r0 * kw * 4, k + r0 * kw * 4, v + r0 * vw * 4, gate + r0 * d.value_heads * 4, beta + r0 * d.value_heads * 4, g.c.linearAt(index).state, y + r0 * vw * 4, n - from, d.key_heads, d.value_heads, d.key_dim, d.value_dim, snaps);
        off += n;
    }
    if (fused_io) |io| if (io.hc_h != 0 and l.out.exl3 != null and !l.out.partial and d.value_dim == 128) {
        try exl3_path.gdnOutFused(o, m, l, y, z, rows, io);
        return .{ .ptr = 0, .kind = m.act };
    };
    const out = try take(o, m.act, rows * vw);
    try o.gnormOut(y, l.norm, z, out, rows * d.value_heads, d.value_dim, d.eps, d.gate);
    return o.project(out, l.out, rows, l.out.partial);
}

/// Rows of a prompt's attention a slice: the indexer's scores and the attention's parts stay bounded.
pub const slice_rows = 64;
const parts = 16;

/// The rows' ends and complete blocks on the device, and the blocks a window's scores walk (see forward.Staged).
pub const Rows = struct { ends: u64, complete: u64, bound: usize, sparse_slots: u64 = 0 };

/// The sparse attention over every segment's rows; with `staged`, a window's launches read positions from the device.
pub fn sparse(
    o: Ops,
    m: *const model.Model,
    d: model.Dims,
    s: model.Sparse,
    segs: []const forward.Seg,
    layer: usize,
    x: Tensor,
    rows: usize,
    dev_pos: u64,
    host: *forward.Host,
    staged: ?Rows,
) !Tensor {
    if (m.kv_tier != .device and !qsaPrefill(o, m, d, segs, staged)) return switch (m.kv_tier) {
        .host => sparse_tier.run(.host, o, m, d, s, segs, layer, x, rows, dev_pos, host, staged),
        .nvme => sparse_tier.run(.nvme, o, m, d, s, segs, layer, x, rows, dev_pos, host, staged),
        .device => unreachable,
    };
    return sparseFused(o, m, d, s, segs, layer, x, rows, dev_pos, host, staged, null);
}

/// Whether a prompt step's sparse attention takes the WMMA `qsa_prefill` path; tiered streams stage into flat K/V.
pub fn qsaPrefill(o: Ops, m: *const model.Model, d: model.Dims, segs: []const forward.Seg, staged: ?Rows) bool {
    if (o.window or !o.fused() or mrope.hasMedia(segs) or staged == null or d.rotary != 64) return false;
    const act = @backingInt(m.act);
    if (!o.l.fn_qsa_prefill_eligible(act, d.heads, d.kv_heads, d.head_dim, d.index_heads, d.index_dim, d.index_top)) return false;
    if (m.kv_tier == .device) return true;
    if (hip.vote.active_recorder != null or m.tier_flat.k == 0) return false;
    for (segs) |g| if (g.c.tier == null or g.pos + g.tokens.len > m.tier_flat.cap) return false;
    return true;
}

/// `sparse`, with optional fused EXL3 pre-rotated `q/k/v/index` inputs and `attnGateRotIn + denseFusedHcWrite` on `o`.
pub fn sparseFused(
    o_in: Ops,
    m: *const model.Model,
    d: model.Dims,
    s: model.Sparse,
    segs: []const forward.Seg,
    layer: usize,
    x: Tensor,
    rows: usize,
    dev_pos: u64,
    host: *forward.Host,
    staged: ?Rows,
    fused_io: ?FusedIo,
) !Tensor {
    const o = o_in.exactDense();
    if (decode_m5.canSparseBranched(o, m, d, s, segs, rows, staged, fused_io)) {
        return decode_m5.sparseBranched(o, m, d, s, segs, layer, x, dev_pos, staged.?);
    }
    const hd = d.head_dim;
    const di = d.index_dim;
    const width = (d.index_heads + 1) * di;
    var outs: [4]Tensor = undefined;
    if (if (fused_io) |io| io.pre_xh else null) |px| {
        try hip.ops.exl3.denseGroupPreRotatedMaybeFp8(o, &.{ s.q, s.k, s.v, s.index }, &px, fused_io.?.pre_xa, rows, &outs);
    } else if (!try o.projectGroup(x, &.{ s.q, s.k, s.v, s.index }, rows, &outs)) {
        for (&outs, [_]model.Projection{ s.q, s.k, s.v, s.index }) |*t, p| t.* = try o.project(x, p, rows, false);
    }
    const qg, const keys, const values, const idx = outs;
    const graphed = o.window and staged != null;
    if (qsaPrefill(o, m, d, segs, staged)) {
        const o_width = d.heads * hd;
        const fuse_rot = fused_io != null and fused_io.?.hc_h != 0 and s.o.exl3 != null and !s.o.partial and
            hd == 256 and !(m.act == .bf16 and (hip.ops.exl3.useW4A8Dense(o, o_width) or hip.ops.exl3.useFp8Out(o, o_width)));
        const suh: u64 = if (fuse_rot) s.o.exl3.?.suh else 0;
        const gated = try qsa_prefill.run(o, m, d, s, segs, layer, qg, keys, values, idx, rows, dev_pos, staged.?, suh);
        if (fused_io) |io| if (io.hc_h != 0 and s.o.exl3 != null and !s.o.partial and hd % 128 == 0) {
            if (fuse_rot) {
                try hip.ops.exl3.denseFusedHcWrite(o, gated.ptr, s.o, rows, io.hc_h, io.hc_inject, io.hc_part_sq, m.act, d.streams, io.hc_layout);
            } else {
                try exl3_path.sparseGatedOutFused(o, m, d, s, gated, rows, io);
            }
            return .{ .ptr = 0, .kind = m.act };
        };
        return o.project(gated, s.o, rows, s.o.partial);
    }
    const q32 = try o.arena.of(f32, rows * d.heads * hd);
    const iq = try o.arena.of(f32, rows * d.index_heads * di);
    const fused_prep = o.l.fuse and graphed and fused_io == null and !mrope.hasMedia(segs) and
        hd == 256 and di == 128 and d.rotary == 64 and m.act != .f32 and
        ((qg.ptr | keys.ptr | values.ptr | idx.ptr) & 15) == 0;
    if (fused_prep and qsa_batch.canBatch(o, m, d, segs, rows, staged)) {
        const gated = try qsa_batch.runBatch(o, m, d, s, qg, keys, values, idx, rows, dev_pos, staged.?);
        return o.project(gated, s.o, rows, s.o.partial);
    }
    if (fused_prep) {
        const gated = try take(o, m.act, rows * d.heads * hd);
        var off_f: usize = 0;
        for (segs) |g| {
            const n = g.tokens.len;
            if (staged != null and try decode_m5.sparseFusedPrepIdx(o, m, d, s, g, layer, qg, keys, values, idx, dev_pos, staged.?, q32, gated, off_f)) {
                off_f += n;
                continue;
            }
            const kv = g.c.sparse(layer);
            const q_off = q32 + off_f * d.heads * hd * 4;
            const iq_off = iq + off_f * d.index_heads * di * 4;
            const qg_off = forward.at(qg, off_f * d.heads * 2 * hd).ptr;
            const gt_off = forward.at(gated, off_f * d.heads * hd).ptr;
            try hip.launches.flashnext.sparsePrepAt(
                o.l,
                @ptrFromInt(qg_off),
                @ptrFromInt(forward.at(keys, off_f * d.kv_heads * hd).ptr),
                @ptrFromInt(forward.at(values, off_f * d.kv_heads * hd).ptr),
                @ptrFromInt(forward.at(idx, off_f * width).ptr),
                @ptrFromInt(s.q_norm),
                @ptrFromInt(s.k_norm),
                @ptrFromInt(s.iq_norm),
                @ptrFromInt(s.ik_norm),
                @ptrFromInt(dev_pos + off_f * 4),
                @ptrFromInt(q_off),
                @ptrFromInt(iq_off),
                @ptrFromInt(kv.k),
                @ptrFromInt(kv.v),
                @ptrFromInt(kv.raw),
                @ptrFromInt(kv.pooled),
                @backingInt(m.act),
                @intCast(n),
                @intCast(d.heads),
                @intCast(d.kv_heads),
                @intCast(d.index_heads),
                @intCast(g.c.layout.cap),
                @intCast(g.c.layout.raw_cap),
                @intCast(d.index_ratio),
                d.theta,
                d.eps,
                o.stream,
            );
            const r: ?Rows = if (staged) |st| .{ .ends = st.ends + off_f * 4, .complete = st.complete + off_f * 4, .bound = st.bound } else null;
            try attend(o, m, d, kv, g.c.layout.cap, q_off, iq_off, 0, qg_off, gt_off, n, g.pos, host, r, true);
            off_f += n;
        }
        return o.project(gated, s.o, rows, s.o.partial);
    }
    if (mrope.hasMedia(segs)) {
        var r0: usize = 0;
        for (segs) |g| {
            const n = g.tokens.len;
            const at_pos = dev_pos + r0 * 4;
            try mrope.qk(o, forward.at(qg, r0 * d.heads * 2 * hd), d.heads * 2 * hd, 2 * hd, s.q_norm, d.eps, n, d.heads, hd, d.rotary, d.theta, at_pos, g.media, q32 + r0 * d.heads * hd * 4, null, 0);
            try mrope.qk(o, forward.at(idx, r0 * width), width, di, s.iq_norm, d.eps, n, d.index_heads, di, d.rotary, d.theta, at_pos, g.media, iq + r0 * d.index_heads * di * 4, null, 0);
            r0 += n;
        }
    } else {
        try o.qkRope(qg, d.heads * 2 * hd, 2 * hd, s.q_norm, d.eps, rows, d.heads, hd, d.rotary, d.theta, dev_pos, q32, null, 0);
        try o.qkRope(idx, width, di, s.iq_norm, d.eps, rows, d.index_heads, di, d.rotary, d.theta, dev_pos, iq, null, 0);
    }
    const att = try o.arena.of(f32, rows * d.heads * hd);
    var off: usize = 0;
    for (segs) |g| {
        const n = g.tokens.len;
        const kv = g.c.sparse(layer);
        const cap = g.c.layout.cap;
        const pos = g.pos;
        const at_pos = dev_pos + off * 4;
        try mrope.qk(o, forward.at(keys, off * d.kv_heads * hd), d.kv_heads * hd, hd, s.k_norm, d.eps, n, d.kv_heads, hd, d.rotary, d.theta, at_pos, g.media, null, kv.k, cap);
        const raw_cap = g.c.layout.raw_cap;
        if (graphed) {
            try o.kvWriteAt(forward.at(values, off * d.kv_heads * hd), kv.v, n, d.kv_heads, hd, cap, at_pos);
        } else {
            try o.kvWrite(forward.at(values, off * d.kv_heads * hd), kv.v, n, d.kv_heads, hd, cap, pos);
        }
        try updateIndexer(o, m, d, s, kv, raw_cap, idx, off, n, pos, at_pos, graphed, g.media);
        const r: ?Rows = if (staged) |st| .{
            .ends = st.ends + off * 4,
            .complete = st.complete + off * 4,
            .bound = st.bound,
        } else null;
        try attend(o, m, d, kv, cap, q32 + off * d.heads * hd * 4, iq + off * d.index_heads * di * 4, att + off * d.heads * hd * 4, 0, 0, n, pos, host, r, graphed);
        off += n;
    }
    if (fused_io) |io| if (io.hc_h != 0 and s.o.exl3 != null and !s.o.partial and hd % 128 == 0) {
        try exl3_path.sparseOutFused(o, m, d, s, att, qg, rows, io);
        return .{ .ptr = 0, .kind = m.act };
    };
    const gated = try take(o, m.act, rows * d.heads * hd);
    try o.attnGate(att, qg, gated, rows, d.heads, hd, true);
    return o.project(gated, s.o, rows, s.o.partial);
}

/// One stream's `rows` rows from `pos` in slices; `graphed`: every row scored and selected over `staged.bound` blocks.
fn attend(
    o: Ops,
    m: *const model.Model,
    d: model.Dims,
    kv: cache.SparseView,
    cap: usize,
    q32: u64,
    iq: u64,
    att: u64,
    qg: u64,
    gated: u64,
    rows: usize,
    pos: usize,
    host: *forward.Host,
    staged: ?Rows,
    graphed: bool,
) !void {
    const hd = d.head_dim;
    const di = d.index_dim;
    const kind = @backingInt(m.act);
    const key_stride = d.index_top * d.index_ratio + d.index_ratio;
    var r0: usize = 0;
    while (r0 < rows) : (r0 += slice_rows) {
        const n = @min(slice_rows, rows - r0);
        const mark = o.arena.mark();
        defer o.arena.release(mark);
        var complete: [slice_rows]i32 = undefined;
        var ends: [slice_rows]i32 = undefined;
        var sparse_rows = graphed and staged.?.bound > d.index_top;
        for (0..n) |r| {
            ends[r] = @intCast(pos + r0 + r + 1);
            complete[r] = @divFloor(ends[r], @as(i32, @intCast(d.index_ratio)));
            sparse_rows = sparse_rows or complete[r] > d.index_top;
        }
        const dev_complete = if (staged) |st| st.complete + r0 * 4 else try host.put(
            o,
            std.mem.sliceAsBytes(complete[0..n]),
        );
        const dev_ends = if (staged) |st| st.ends + r0 * 4 else try host.put(o, std.mem.sliceAsBytes(ends[0..n]));
        var ids: ?u64 = null;
        var sparse_flags: ?u64 = null;
        var count = dev_ends;
        if (sparse_rows) {
            const nb: usize = if (graphed) staged.?.bound else @intCast(complete[n - 1]);
            const scores = try o.arena.of(f32, n * nb);
            try o.l.fn_idx_scores(
                @ptrFromInt(iq + r0 * d.index_heads * di * 4),
                @ptrFromInt(kv.pooled),
                @ptrFromInt(dev_complete),
                @ptrFromInt(scores),
                kind,
                @intCast(n),
                @intCast(d.index_heads),
                @intCast(di),
                @intCast(nb),
                @intCast(nb),
                @intCast(d.index_top),
                o.stream,
            );
            const list = try o.arena.of(i32, n * key_stride);
            const counts = try o.arena.of(i32, n);
            const flags = try o.arena.of(i32, n);
            try o.l.fn_idx_select_work(
                @ptrFromInt(scores),
                @intCast(nb),
                @ptrFromInt(dev_complete),
                @ptrFromInt(dev_ends),
                @ptrFromInt(list),
                @intCast(key_stride),
                @ptrFromInt(counts),
                @ptrFromInt(flags),
                @intCast(n),
                @intCast(d.index_top),
                @intCast(d.index_ratio),
                if (m.idx_work != 0) @ptrFromInt(m.idx_work) else null,
                @intCast(nb),
                o.stream,
            );
            ids = list;
            sparse_flags = flags;
            count = counts;
        }
        const po = try o.arena.of(f32, n * d.heads * parts * hd);
        const pm = try o.arena.of(f32, n * d.heads * parts * 2);
        const scale: f32 = @floatCast(1.0 / std.math.sqrt(@as(f64, @floatFromInt(hd))));
        const ids_p: ?[*]const i32 = if (ids) |i| @ptrFromInt(i) else null;
        const flg_p: ?[*]const i32 = if (sparse_flags) |f| @ptrFromInt(f) else null;
        if (qg != 0) {
            try hip.launches.flashnext.sparseAttentionGated(o.l, @ptrFromInt(q32 + r0 * d.heads * hd * 4), @ptrFromInt(kv.k), @ptrFromInt(kv.v), @backingInt(m.act), ids_p, @intCast(key_stride), @ptrFromInt(count), flg_p, @ptrFromInt(po), @ptrFromInt(pm), @ptrFromInt(qg + r0 * d.heads * 2 * hd * m.act.size()), @ptrFromInt(gated + r0 * d.heads * hd * m.act.size()), @intCast(n), @intCast(d.heads), @intCast(d.kv_heads), @intCast(hd), @intCast(cap), scale, parts, o.stream);
        } else {
            try o.l.fn_sparse_attention(@ptrFromInt(q32 + r0 * d.heads * hd * 4), @ptrFromInt(kv.k), @ptrFromInt(kv.v), @backingInt(m.act), ids_p, @intCast(key_stride), @ptrFromInt(count), flg_p, @ptrFromInt(po), @ptrFromInt(pm), @ptrFromInt(att + r0 * d.heads * hd * 4), @intCast(n), @intCast(d.heads), @intCast(d.kv_heads), @intCast(hd), @intCast(cap), scale, parts, o.stream);
        }
    }
}
