//! The drafter's launches (cuda_draft_frame.zig's design): an absorb's key ring rows, and one five-layer block frame.
const std = @import("std");
const hip = @import("hip");
const config = @import("config.zig");
const weights = @import("weights.zig");
const context = @import("context.zig");

const Ops = hip.ops.Ops;
const Tensor = hip.ops.Tensor;
const dops = hip.draft_ops;

/// The drafter's head width (qkRope rotates all of it).
const head = dops.head;

/// The scalars a frame or absorb uploads and a frame downloads, by byte offset in one pinned and one device buffer.
pub const Layout = struct {
    ids: usize, // u32 a frame row
    pos: usize, // i32 a frame row
    ks: usize, // i32 a draft row: the selector's top-k
    segs: usize, // a Segment a stream
    mask: usize, // u32 a frame row: the block rows it sees (causal drafters)
    absorb: usize, // i32 an absorbed row's position, `window` rows
    top_ids: usize, // i32 (draft rows, topk), downloaded
    top_vals: usize, // 16-bit logits (draft rows, topk)
    hp: usize, // 16-bit selector rows (draft rows, rank)
    total: usize,

    pub fn of(c: config.Config, streams: usize) Layout {
        const rows = streams * c.block;
        const drafts = streams * (c.block - 1);
        const a = std.mem.alignForward;
        var l: Layout = undefined;
        l.ids = 0;
        l.pos = l.ids + 4 * rows;
        l.ks = l.pos + 4 * rows;
        l.segs = a(usize, l.ks + 4 * drafts, 8);
        l.mask = l.segs + @sizeOf(context.Segment) * streams;
        l.absorb = l.mask + 4 * rows;
        l.top_ids = a(usize, l.absorb + 4 * c.window, 256);
        l.top_vals = l.top_ids + 4 * drafts * c.topk;
        l.hp = a(usize, l.top_vals + 2 * drafts * c.topk, 256);
        l.total = a(usize, l.hp + 2 * drafts * c.rank, 256);
        return l;
    }
};

/// A target's screened head: logits rows of `x`, or null where its full head takes them.
pub const ScreenedHead = *const fn (ctx: *anyopaque, o: Ops, x: Tensor, rows: usize) anyerror!?Tensor;
pub const ScreenedTopk = *const fn (ctx: *anyopaque, o: Ops, x: Tensor, rows: usize, topk: usize, out_ids: u64, out_vals: u64) anyerror!bool;

/// What the launches read: the drafter, the target's embedding and head it shares, the activation kind.
pub const Net = struct {
    c: config.Config,
    w: *const weights.Weights,
    embed: hip.ops.Projection,
    head: hip.ops.Projection,
    screened: ?ScreenedHead = null,
    screened_topk: ?ScreenedTopk = null,
    ctx: *anyopaque = undefined,
    act: hip.ops.Kind,
    /// Each block row sees the rows before it only (the checkpoint's is_causal); else its whole block.
    causal: bool = false,
};

const fwd = struct {
    fn take(o: Ops, kind: hip.ops.Kind, n: usize) !Tensor {
        return .{ .ptr = try o.arena.take(n * kind.size()), .kind = kind };
    }
};

/// A layer's key and value rings in a context's ring buffer.
pub fn rings(c: config.Config, ring: u64, layer: usize) [2]u64 {
    const half = c.ringRows() * c.kvWidth() * 2;
    const k = ring + layer * 2 * half;
    return .{ k, k + half };
}

/// Bytes from a layer's rings to the next layer's.
pub fn ringLayer(c: config.Config) usize {
    return 2 * c.ringRows() * c.kvWidth() * 2;
}

/// What an absorb chunk reads: the target's tap ring, its rows, the chunk's first position and its rows' positions.
pub const Chunk = struct {
    taps: u64,
    tap_rows: usize,
    start: u64, // the gather's first ring row (rows index from it)
    rows: ?[]const u32, // a kept path's ring rows (start + rows[i]); null: start + i
    n: usize,
    put: u64, // the first absorbed position (ring slot and rope)
    pos: u64, // device i32 positions put + i
    ring: u64, // the context's ring
};

/// An absorb chunk: the taps through fc and the hidden norm, then every layer's keys (normed, rotated) and values.
pub fn absorb(o: Ops, net: Net, k: Chunk) !void {
    const c = net.c;
    const width = c.n_taps * c.hidden;
    const taps = try fwd.take(o, net.act, k.n * width);
    if (k.rows) |rs| {
        try dops.gatherRows(o, k.taps, k.tap_rows, k.start, rs, width, taps.ptr);
    } else try dops.gatherTaps(o, k.taps, k.tap_rows, k.start, k.n, width, taps.ptr);
    const thn = try fwd.take(o, net.act, k.n * c.hidden);
    if (!(try dops.projectN1RmsTail(o, taps, net.w.fc, null, 0, null, net.w.hidden_norm, null, thn, k.n, c.hidden, 0, 0, false, c.eps))) {
        const th = try o.project(taps, net.w.fc, k.n, false);
        try o.rms(th, net.w.hidden_norm, thn, k.n, c.hidden, c.eps);
    }
    const kvw = c.kvWidth();
    if (o.fused()) {
        const kv = try o.project(thn, net.w.kv, k.n, false);
        if (kv.kind == net.act) {
            var p: dops.Pass = .{};
            const r = rings(c, k.ring, 0);
            p.add(r[0], r[1], k.put, c.ringRows(), k.n);
            return dops.absorbKvPass(o, kv, net.w.k_norms, k.pos, p, c.layers, ringLayer(c), c.kv_heads, c.ringRows(), c.theta, c.eps);
        }
    }
    for (net.w.layers, 0..) |l, i| {
        const mark = o.arena.mark();
        defer o.arena.release(mark);
        var outs: [4]Tensor = undefined;
        const keys, const values = if (try o.projectGroup(thn, &.{ l.k, l.v }, k.n, &outs))
            .{ outs[0], outs[1] }
        else
            .{ try o.project(thn, l.k, k.n, false), try o.project(thn, l.v, k.n, false) };
        const r = rings(c, k.ring, i);
        if (o.fused()) {
            try dops.absorbKv(o, keys, values, l.k_norm, k.pos, r[0], r[1], k.n, c.kv_heads, k.put, c.ringRows(), c.theta, c.eps);
        } else {
            const k32 = try o.arena.of(f32, k.n * kvw);
            try o.qkRope(keys, kvw, head, l.k_norm, c.eps, k.n, c.kv_heads, head, head, c.theta, k.pos, k32, null, 0);
            try dops.ringPut(o, k32, values, r[0], r[1], k.n, kvw, k.put, c.ringRows());
        }
    }
}

/// Row m of a frame of `block`-row blocks sees its block's rows up to itself: bits 0..m % block.
pub fn causalMask(block: usize, out: []u32) void {
    for (out, 0..) |*m, i| m.* = @truncate((@as(u64, 2) << @intCast(i % block)) - 1);
}

/// The device addresses a frame leaves its drafts' candidates at.
pub const Out = struct { top_ids: u64, top_vals: u64, hp: u64 };

/// One frame of `streams` streams, `block` rows each (2 to the config's), over the scalars at `dev`: candidates.
pub fn forward(o: Ops, net: Net, l: Layout, dev: u64, streams: usize, block: usize) !Out {
    const c = net.c;
    if (block < 2 or block > c.block) return error.BadDraftFrame;
    const B = streams * block;
    const hd = c.hidden;
    const h = try fwd.take(o, net.act, B * hd);
    try o.embedRows(net.embed, dev + l.ids, B, h);
    const x = try fwd.take(o, net.act, B * hd);
    const h2 = try fwd.take(o, net.act, B * hd);
    const at: dops.Attention = .{
        .rows = B,
        .block_rows = block,
        .heads = c.heads,
        .kv_heads = c.kv_heads,
        .ring_rows = c.ringRows(),
        .window = c.window,
        .layer = 0,
    };
    const fused_conv_rms = o.fused() and hd <= dops.dyn_conv_rms_max_d and net.w.layers.len > 0;
    const xin = try fwd.take(o, net.act, B * hd);
    const attn_dyn_buf = try fwd.take(o, net.act, B * 4 * (hd / c.group));
    var attn_pre_fused = false;
    if (fused_conv_rms) {
        if (try dops.rmsProjectDynConv(o, h, net.w.layers[0].input_norm, x, net.w.layers[0].attn_conv, net.w.layers[0].attn_base, xin, attn_dyn_buf, B, hd, c.group, block, c.eps) != null) {
            attn_pre_fused = true;
        } else {
            try o.rms(h, net.w.layers[0].input_norm, x, B, hd, c.eps);
        }
    }
    for (net.w.layers, 0..) |w, i| {
        const mark = o.arena.mark();
        defer o.arena.release(mark);
        if (!fused_conv_rms) try o.rms(h, w.input_norm, x, B, hd, c.eps);
        const dyn = if (attn_pre_fused) attn_dyn_buf else if (try dops.projectDynConv(o, x, w.attn_conv, w.attn_base, xin, B, hd, c.group, block)) |d| d else blk: {
            const d = try o.project(x, w.attn_conv, B, false);
            try dops.dynConv(o, x, d, w.attn_base, null, xin, B, hd, c.group, 0, block);
            break :blk d;
        };
        attn_pre_fused = false;
        var outs: [4]Tensor = undefined;
        const q, const k, const v = if (try o.projectGroup(xin, &.{ w.q, w.k, w.v }, B, &outs))
            .{ outs[0], outs[1], outs[2] }
        else
            .{
                try o.project(xin, w.q, B, false),
                try o.project(xin, w.k, B, false),
                try o.project(xin, w.v, B, false),
            };
        const pos = dev + l.pos;
        const att = try fwd.take(o, net.act, B * c.qWidth());
        const parts = dops.Partials.at(try o.arena.take(dops.Partials.bytes(B, c.heads)), B, c.heads);
        var shape = at;
        shape.layer = i;
        const mask = if (net.causal) dev + l.mask else null;
        // the ring holds absorbed rows only (block keys come from k and v); a causal row sees the block up to itself
        if (!(o.fused() and try dops.attentionRope(o, q, k, v, .{ w.q_norm, w.k_norm }, pos, c.theta, c.eps, mask, dev + l.segs, shape, parts, att))) {
            const q32 = try o.arena.of(f32, B * c.qWidth());
            const k32 = try o.arena.of(f32, B * c.kvWidth());
            if (o.fused()) {
                try dops.qkRope(o, q, k, w.q_norm, w.k_norm, pos, q32, k32, B, c.heads, c.kv_heads, c.theta, c.eps);
            } else {
                try o.qkRope(q, c.qWidth(), head, w.q_norm, c.eps, B, c.heads, head, head, c.theta, pos, q32, null, 0);
                try o.qkRope(k, c.kvWidth(), head, w.k_norm, c.eps, B, c.kv_heads, head, head, c.theta, pos, k32, null, 0);
            }
            try dops.attention(o, q32, k32, v, mask, dev + l.segs, shape, parts, att);
        }
        const mdyn = if (fused_conv_rms) (try dops.projectN1RmsDynConv(o, att, w.o, dyn, w.attn_base, h, w.post_norm, h2, x, w.mlp_conv, w.mlp_base, xin, null, B, hd, c.group, block, c.eps)) orelse blk: {
            const attn = try o.project(att, w.o, B, false);
            if (try dops.projectRmsDynConv(o, attn, dyn, w.attn_base, h, w.post_norm, h2, x, w.mlp_conv, w.mlp_base, xin, null, B, hd, c.group, block, c.eps)) |d| break :blk d;
            try dops.dynConvRms(o, attn, dyn, w.attn_base, h, w.post_norm, h2, x, B, hd, c.group, 1, block, false, c.eps);
            if (try dops.projectDynConv(o, x, w.mlp_conv, w.mlp_base, xin, B, hd, c.group, block)) |d| break :blk d;
            const d = try o.project(x, w.mlp_conv, B, false);
            try dops.dynConv(o, x, d, w.mlp_base, null, xin, B, hd, c.group, 0, block);
            break :blk d;
        } else blk: {
            const attn = try o.project(att, w.o, B, false);
            try dops.dynConv(o, attn, dyn, w.attn_base, h, h2, B, hd, c.group, 1, block);
            try o.rms(h2, w.post_norm, x, B, hd, c.eps);
            if (try dops.projectDynConv(o, x, w.mlp_conv, w.mlp_base, xin, B, hd, c.group, block)) |d| break :blk d;
            const d = try o.project(x, w.mlp_conv, B, false);
            try dops.dynConv(o, x, d, w.mlp_base, null, xin, B, hd, c.group, 0, block);
            break :blk d;
        };
        const act = if (try o.projectPairSilu(xin, w.gate, w.up, B)) |a| a else blk: {
            const gate, const up = if (try o.projectGroup(xin, &.{ w.gate, w.up }, B, &outs))
                .{ outs[0], outs[1] }
            else
                .{ try o.project(xin, w.gate, B, false), try o.project(xin, w.up, B, false) };
            const a = try fwd.take(o, net.act, B * c.intermediate);
            try o.siluMul(gate, up, a, B * c.intermediate);
            break :blk a;
        };
        if (fused_conv_rms) {
            if (i + 1 < net.w.layers.len) {
                const nw = net.w.layers[i + 1];
                if (try dops.projectN1RmsDynConv(o, act, w.down, mdyn, w.mlp_base, h2, nw.input_norm, h, x, nw.attn_conv, nw.attn_base, xin, attn_dyn_buf, B, hd, c.group, block, c.eps) != null) {
                    attn_pre_fused = true;
                } else {
                    const down = try o.project(act, w.down, B, false);
                    if (try dops.projectRmsDynConv(o, down, mdyn, w.mlp_base, h2, nw.input_norm, h, x, nw.attn_conv, nw.attn_base, xin, attn_dyn_buf, B, hd, c.group, block, c.eps) != null) {
                        attn_pre_fused = true;
                    } else {
                        try dops.dynConvRms(o, down, mdyn, w.mlp_base, h2, nw.input_norm, h, x, B, hd, c.group, 1, block, false, c.eps);
                    }
                }
            } else if (!(try dops.projectN1RmsTail(o, act, w.down, mdyn, w.mlp_base, h2, net.w.final_norm, null, x, B, hd, c.group, block, true, c.eps))) {
                const down = try o.project(act, w.down, B, false);
                try dops.dynConvRms(o, down, mdyn, w.mlp_base, h2, net.w.final_norm, null, x, B, hd, c.group, 1, block, true, c.eps);
            }
        } else {
            const down = try o.project(act, w.down, B, false);
            try dops.dynConv(o, down, mdyn, w.mlp_base, h2, h, B, hd, c.group, 1, block);
        }
    }
    // the draft rows: every stream's block but its pending row, final-normed, through the target's head
    const rows = streams * (block - 1);
    if (!fused_conv_rms) {
        const masked = try fwd.take(o, net.act, rows * hd);
        try dops.maskRows(o, h, masked, streams, hd, block);
        try o.rms(masked, net.w.final_norm, x, rows, hd, c.eps);
    }
    // write top ids/vals directly into mapped scalars (arena fallback on counting stream)
    const direct = o.stream != hip.counting;
    const top_ids = if (direct) dev + l.top_ids else try o.arena.take(l.hp - l.top_ids);
    const top_vals = top_ids + (l.top_vals - l.top_ids);
    // Chunk lm_head + topk at 32 rows when head_screen is active, else 64 for EXL3 mm16 and compact scratch.
    const head_chunk: usize = if (net.screened != null) 32 else 64;
    var r0: usize = 0;
    while (r0 < rows) : (r0 += head_chunk) {
        const k = @min(head_chunk, rows - r0);
        const mark = o.arena.mark();
        defer o.arena.release(mark);
        const xk: Tensor = .{ .ptr = x.ptr + r0 * hd * net.act.size(), .kind = net.act };
        const oid = top_ids + 4 * r0 * c.topk;
        const ovl = top_vals + 2 * r0 * c.topk;
        if (net.screened_topk) |ft| {
            if (try ft(net.ctx, o, xk, k, c.topk, oid, ovl)) continue;
        }
        const screened = if (net.screened) |f| try f(net.ctx, o, xk, k) else null;
        const logits = screened orelse try o.project(xk, net.head, k, false);
        const row_stride = if (screened != null) c.vocab else net.head.n;
        try o.topkRowsStrided(logits, k, c.vocab, row_stride, dev + l.ks + 4 * r0, c.topk, oid, ovl);
    }
    const hp = (if (direct) try dops.projectInto(o, x, net.w.selector, rows, dev + l.hp) else null) orelse try o.project(x, net.w.selector, rows, false);
    return .{ .top_ids = top_ids, .top_vals = top_vals, .hp = hp.ptr };
}

test "the scalars' layout keeps every region apart and aligned" {
    var c: config.Config = undefined;
    c.block = 8;
    c.window = 2048;
    c.topk = 16;
    c.rank = 256;
    const l = Layout.of(c, 3);
    try std.testing.expect(l.pos >= l.ids + 4 * 24 and l.ks >= l.pos + 4 * 24 and l.segs >= l.ks + 4 * 21);
    try std.testing.expect(l.mask >= l.segs + 24 * 3 and l.absorb >= l.mask + 4 * 24 and l.top_ids >= l.absorb + 4 * 2048);
    try std.testing.expect(l.top_vals >= l.top_ids + 4 * 21 * 16 and l.hp >= l.top_vals + 2 * 21 * 16);
    try std.testing.expect(l.total >= l.hp + 2 * 21 * 256);
    for ([_]usize{ l.segs, l.top_ids, l.hp }) |o| try std.testing.expectEqual(@as(usize, 0), o % 8);
}

test "a causal frame's rows see their block up to themselves" {
    var m: [8]u32 = undefined;
    causalMask(4, &m);
    try std.testing.expectEqualSlices(u32, &.{ 1, 3, 7, 15, 1, 3, 7, 15 }, &m);
}

test "a frame refuses a block under two rows or past the config's, before it takes or launches anything" {
    var net: Net = undefined;
    net.c.block = 8;
    var arena = hip.Arena.counting();
    const o: Ops = .{ .l = undefined, .bf16 = true, .stream = hip.counting, .arena = &arena };
    var l: Layout = undefined;
    l.ids = 0;
    for ([_]usize{ 0, 1, 9, 16 }) |block| {
        try std.testing.expectError(error.BadDraftFrame, forward(o, net, l, 1 << 40, 2, block));
        try std.testing.expectEqual(@as(usize, 0), arena.peak);
    }
}
