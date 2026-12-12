//! Tiered sparse attention path (`kv=host` and `kv=nvme`): zero impact on `kv=device`.
const std = @import("std");
const hip = @import("hip");
const model = @import("model.zig");
const cache = @import("cache.zig");
const forward = @import("forward.zig");
const kv_tier = @import("../kv_tier_store.zig");
const mixers = @import("mixers.zig");
const mrope = @import("mixers_mrope.zig");

const Ops = hip.ops.Ops;
const Tensor = hip.ops.Tensor;
const take = forward.take;
const parts = 16;

/// Tiered sparse attention over every segment's rows; `mode` is comptime so `.host` has zero graph cuts or syncs.
pub fn run(
    comptime mode: hip.Policy.KvTier,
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
    staged: ?mixers.Rows,
) !Tensor {
    const hd = d.head_dim;
    const di = d.index_dim;
    const width = (d.index_heads + 1) * di;
    var outs: [4]Tensor = undefined;
    if (!try o.projectGroup(x, &.{ s.q, s.k, s.v, s.index }, rows, &outs)) {
        for (&outs, [_]model.Projection{ s.q, s.k, s.v, s.index }) |*t, p| t.* = try o.project(x, p, rows, false);
    }
    const qg, const keys, const values, const idx = outs;
    const q32 = try o.arena.of(f32, rows * d.heads * hd);
    const iq = try o.arena.of(f32, rows * d.index_heads * di);
    // a segment with an image rotates at its M-RoPE coordinates (mixers.sparse's split)
    var r0: usize = 0;
    for (segs) |g| {
        const n = if (mrope.hasMedia(segs)) g.tokens.len else rows;
        const at_pos = dev_pos + r0 * 4;
        try mrope.qk(o, forward.at(qg, r0 * d.heads * 2 * hd), d.heads * 2 * hd, 2 * hd, s.q_norm, d.eps, n, d.heads, hd, d.rotary, d.theta, at_pos, g.media, q32 + r0 * d.heads * hd * 4, null, 0);
        try mrope.qk(o, forward.at(idx, r0 * width), width, di, s.iq_norm, d.eps, n, d.index_heads, di, d.rotary, d.theta, at_pos, g.media, iq + r0 * d.index_heads * di * 4, null, 0);
        r0 += n;
        if (r0 == rows) break;
    }
    const att = try o.arena.of(f32, rows * d.heads * hd);
    const graphed = o.window and staged != null;

    var off: usize = 0;
    for (segs) |g| {
        const n = g.tokens.len;
        const tier = g.c.tier orelse return error.MissingTieredKv;
        const sl = g.c.slot[layer];
        const kv = g.c.sparse(layer);
        const pos = g.pos;
        const at_pos = dev_pos + off * 4;
        try writeKv(o, m, d, s, g, layer, keys, values, off, at_pos);
        try mixers.updateIndexer(o, m, d, s, kv, g.c.layout.raw_cap, idx, off, n, pos, at_pos, graphed, g.media);
        const r: ?mixers.Rows = if (staged) |st| .{
            .ends = st.ends + off * 4,
            .complete = st.complete + off * 4,
            .bound = st.bound,
        } else null;
        try attendTiered(
            mode,
            o,
            m,
            d,
            kv,
            tier,
            sl,
            q32 + off * d.heads * hd * 4,
            iq + off * d.index_heads * di * 4,
            att + off * d.heads * hd * 4,
            n,
            pos,
            host,
            r,
            graphed,
        );
        off += n;
    }
    const gated = try take(o, m.act, rows * d.heads * hd);
    try o.attnGate(att, qg, gated, rows, d.heads, hd, true);
    return o.project(gated, s.o, rows, s.o.partial);
}

/// Rotates segment `g`'s keys at rows `off..` and writes them with its values into the stream's tiered blocks.
pub fn writeKv(o: Ops, m: *const model.Model, d: model.Dims, s: model.Sparse, g: forward.Seg, layer: usize, keys: Tensor, values: Tensor, off: usize, at_pos: u64) !void {
    const hd = d.head_dim;
    const n = g.tokens.len;
    const tier = g.c.tier orelse return error.MissingTieredKv;
    const sl = g.c.slot[layer];
    const k_mark = o.arena.mark();
    defer o.arena.release(k_mark);
    const k32 = try o.arena.of(f32, n * d.kv_heads * hd);
    try mrope.qk(o, forward.at(keys, off * d.kv_heads * hd), d.kv_heads * hd, hd, s.k_norm, d.eps, n, d.kv_heads, hd, d.rotary, d.theta, at_pos, g.media, k32, null, 0);
    try o.l.fn_kv_write_blk(
        @ptrFromInt(k32),
        @ptrFromInt(forward.at(values, off * d.kv_heads * hd).ptr),
        @ptrFromInt(tier.devLayer(sl)),
        @ptrFromInt(tier.tableLayerDev(sl)),
        @ptrFromInt(at_pos),
        @backingInt(m.act),
        @intCast(n),
        @intCast(d.kv_heads),
        @intCast(hd),
        @intCast(d.index_ratio),
        @intCast(tier.max_blocks),
        @intCast(tier.dev_slots),
        o.stream,
    );
}

fn attendTiered(
    comptime mode: hip.Policy.KvTier,
    o: Ops,
    m: *const model.Model,
    d: model.Dims,
    kv: cache.SparseView,
    tier: *kv_tier.StreamTier,
    sl: usize,
    q32: u64,
    iq: u64,
    att: u64,
    rows: usize,
    pos: usize,
    host: *forward.Host,
    staged: ?mixers.Rows,
    graphed: bool,
) !void {
    const hd = d.head_dim;
    const di = d.index_dim;
    const kind = @backingInt(m.act);
    const key_stride = d.index_top * d.index_ratio + d.index_ratio;
    const sub_max = tier.maxSliceRows();
    const dev_kv = tier.devLayer(sl);
    const tbl_dev = tier.tableLayerDev(sl);

    var r0: usize = 0;
    while (r0 < rows) : (r0 += sub_max) {
        const n = @min(sub_max, rows - r0);
        const mark = o.arena.mark();
        defer o.arena.release(mark);
        var complete: [kv_tier.max_tier_slice_rows]i32 = undefined;
        var ends: [kv_tier.max_tier_slice_rows]i32 = undefined;
        var sparse_rows = graphed;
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

        if (comptime mode == .nvme) {
            try o.l.fn_kv_resolve(
                if (ids) |i| @ptrFromInt(i) else null,
                @intCast(key_stride),
                @ptrFromInt(count),
                if (sparse_flags) |f| @ptrFromInt(f) else null,
                @ptrFromInt(dev_complete),
                @ptrFromInt(dev_ends),
                @ptrFromInt(tbl_dev),
                @ptrFromInt(tier.dev_miss_list.base()),
                @ptrFromInt(tier.dev_miss_count.base()),
                @intCast(kv_tier.max_misses_per_launch),
                @ptrFromInt(tier.dev_picked.base()),
                @ptrFromInt(tier.dev_picked_cnt.base()),
                @intCast(n),
                @intCast(d.index_top),
                @intCast(d.index_ratio),
                @intCast(tier.max_blocks),
                o.stream,
            );
            if (o.stream != hip.counting) {
                if (hip.vote.active_recorder) |rec| {
                    try rec.cutHost(.{ .call = kv_tier.StreamTier.fillCutFn, .ctx = &tier.cuts[sl] });
                } else {
                    try tier.fillMisses(sl, o.stream);
                }
            }
        }

        const total_cap = n * key_stride;
        const compact_k = try o.arena.take(d.kv_heads * total_cap * hd * m.act.size());
        const compact_v = try o.arena.take(d.kv_heads * total_cap * hd * m.act.size());
        const compact_ids: ?u64 = if (n > 1) try o.arena.of(i32, n * key_stride) else null;
        const compact_sparse: ?u64 = if (n > 1) try o.arena.of(i32, n) else null;
        try o.l.fn_kv_gather(
            @ptrFromInt(dev_kv),
            @ptrFromInt(tier.host_blocks_dev),
            @ptrFromInt(tbl_dev),
            if (ids) |i| @ptrFromInt(i) else null,
            @intCast(key_stride),
            @ptrFromInt(count),
            if (sparse_flags) |f| @ptrFromInt(f) else null,
            @ptrFromInt(compact_k),
            @ptrFromInt(compact_v),
            if (compact_ids) |ci| @ptrFromInt(ci) else null,
            @intCast(key_stride),
            if (compact_sparse) |cs| @ptrFromInt(cs) else null,
            @intCast(n),
            @intCast(d.kv_heads),
            @intCast(hd),
            @intCast(d.index_ratio),
            @intCast(key_stride),
            @intCast(tier.max_blocks),
            @intCast(tier.dev_slots),
            @intCast(tier.host_slots),
            o.stream,
        );

        const po = try o.arena.of(f32, n * d.heads * parts * hd);
        const pm = try o.arena.of(f32, n * d.heads * parts * 2);
        const scale: f32 = @floatCast(1.0 / std.math.sqrt(@as(f64, @floatFromInt(hd))));
        try o.l.fn_sparse_attention(
            @ptrFromInt(q32 + r0 * d.heads * hd * 4),
            @ptrFromInt(compact_k),
            @ptrFromInt(compact_v),
            @backingInt(m.act),
            if (compact_ids) |ci| @ptrFromInt(ci) else null,
            @intCast(key_stride),
            @ptrFromInt(count),
            if (compact_sparse) |cs| @ptrFromInt(cs) else null,
            @ptrFromInt(po),
            @ptrFromInt(pm),
            @ptrFromInt(att + r0 * d.heads * hd * 4),
            @intCast(n),
            @intCast(d.heads),
            @intCast(d.kv_heads),
            @intCast(hd),
            @intCast(total_cap),
            scale,
            parts,
            o.stream,
        );
    }
}

/// Device bytes a stream's tiered sparse KV holds for `sparse` layers at `cap` positions (0 for flat device KV).
pub fn deviceBytes(d: model.Dims, sparse: usize, cap: usize, act: usize, p: hip.Policy) usize {
    if (p.kv == .device) return 0;
    return kv_tier.StreamTier.deviceBytesOf(.{
        .tier = p.kv,
        .sparse_layers = sparse,
        .kv_heads = d.kv_heads,
        .head_dim = d.head_dim,
        .ratio = d.index_ratio,
        .act_bytes = act,
        .cap = cap,
        .window_tokens = p.kv_window,
        .hot_blocks = p.kv_hot_blocks,
        .host_mib = p.kv_host_mib,
        .dir = "",
    });
}
