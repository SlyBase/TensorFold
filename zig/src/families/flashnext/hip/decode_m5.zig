//! M5 plain-x1 decode fast paths: fused GDN conv+a/b+plan1+gnorm_out, PLE aux_stream prefetch, and 2-branch QSA.
const std = @import("std");
const hip = @import("hip");
const model = @import("model.zig");
const forward = @import("forward.zig");
const ple_layer = @import("ple_layer.zig");
const ple_late = @import("ple_late.zig");
const gdn = @import("gdn_replay.zig");
const anchor = @import("anchor.zig");
const mrope = @import("mixers_mrope.zig");
const mixers = @import("mixers.zig");

const pops = hip.plan_ops;
const Ops = hip.ops.Ops;
const Tensor = hip.ops.Tensor;
const take = forward.take;

/// Plain fp16 weight address of a non-EXL3 dense projection, or null if ineligible for fused gdn.a+b.
fn plainF16Weight(p: model.Projection, k: usize, n: usize) ?u64 {
    if (p.exl3 != null or p.partial or p.k != k or p.n != n) return null;
    return switch (p.handle orelse return null) {
        .dense => |d| if (d.dtype == .f16 and d.weight % 16 == 0) d.weight else null,
        else => null,
    };
}

/// Whether this single-token window linear layer can fuse gdn.a+b + conv + Q/K norm + GDN recurrence (+ gnorm_out).
pub fn canConvPlan1(
    o: Ops,
    m: *const model.Model,
    l: model.Linear,
    segs: []const forward.Seg,
    x: Tensor,
    rows: usize,
) bool {
    const st = m.anchor orelse return false;
    const d = m.dims;
    if (st.active or !gdn.allSingle(segs) or st.round.ready != segs.len) return false;
    if (!o.fused() or d.key_dim != 128 or d.value_dim != 128 or d.conv < 1 or d.conv > 8) return false;
    if (m.act == .f32 or x.kind != m.act or x.ptr % 16 != 0 or d.hidden % 8 != 0) return false;
    if (o.l.exl3.flags == 0 or rows * d.key_heads > hip.launches.exl3.Fns.flags_cap) return false;
    if (plainF16Weight(l.a, d.hidden, d.value_heads) == null) return false;
    if (plainF16Weight(l.b, d.hidden, d.value_heads) == null) return false;
    return true;
}

/// Fused single-token GDN: `qkv+z` only -> 1-launch conv+a/b+plan1(_f16) -> 1-launch gnorm_out+out_proj (at M=1).
pub fn linearConvPlan1(
    o: Ops,
    m: *const model.Model,
    l: model.Linear,
    segs: []const forward.Seg,
    index: usize,
    x: Tensor,
    rows: usize,
) !Tensor {
    const d = m.dims;
    const ch = d.convWidth();
    const vw = d.value_heads * d.value_dim;
    const wa = plainF16Weight(l.a, d.hidden, d.value_heads).?;
    const wb = plainF16Weight(l.b, d.hidden, d.value_heads).?;
    const rp = m.anchor.?.round.ref(segs.len);
    // Batched decode (slots >= 4): 1 WG per value head fuses gnorm_out directly into `out`, skipping y FP32 and tf_gnorm_out.
    if (rows == segs.len and d.value_dim == 128 and ((segs.len >= 4 and segs.len <= 8) or (segs.len >= 16 and (l.out.exl3 == null or !l.out.exl3.?.mul24)))) {
        var qz: [2]Tensor = undefined;
        if (!try o.projectGroup(x, &.{ l.qkv, l.z }, rows, &qz)) {
            qz[0] = try o.project(x, l.qkv, rows, false);
            qz[1] = try o.project(x, l.z, rows, false);
        }
        const out = try take(o, m.act, rows * vw);
        try pops.gdnConvSingle(o, m.gdn_state_f16, .{
            .x = qz[0].ptr,
            .kind = @backingInt(m.act),
            .weight = l.conv,
            .qw = m.qk.q,
            .kw_w = m.qk.k,
            .eps = m.qk.eps,
            .x_in = x.ptr,
            .ga = wa,
            .gb = wb,
            .a_log = l.a_log,
            .dt_bias = l.dt_bias,
            .y = 0,
            .flags = o.l.exl3.flags,
            .plan = rp.args,
            .layer = @intCast(index),
            .channels = @intCast(ch),
            .kernel = @intCast(d.conv),
            .key_heads = @intCast(d.key_heads),
            .value_heads = @intCast(d.value_heads),
            .dv = @intCast(d.value_dim),
            .x_k = @intCast(d.hidden),
            .norm_w = l.norm,
            .z_gate = qz[1].ptr,
            .out = out.ptr,
            .norm_eps = d.eps,
            .sigmoid_gate = @intFromBool(d.gate == .sigmoid),
        }, segs.len);
        return o.project(out, l.out, rows, l.out.partial);
    }
    const y = try o.arena.of(f32, rows * vw);
    const z: Tensor = if (try hip.ops.exl3.projectGroupGdn(o, x, l.qkv, l.z, .{
        .conv_weight = l.conv,
        .qw = m.qk.q,
        .kw_w = m.qk.k,
        .qk_eps = m.qk.eps,
        .wa = wa,
        .wb = wb,
        .a_log = l.a_log,
        .dt_bias = l.dt_bias,
        .y_gdn = y,
        .plan = rp.args,
        .layer = index,
        .kernel = d.conv,
        .key_heads = d.key_heads,
        .value_heads = d.value_heads,
        .rows = rows,
        .slots = segs.len,
        .f16_state = m.gdn_state_f16,
    })) |fused_z| fused_z else blk: {
        var qz: [2]Tensor = undefined;
        if (!try o.projectGroup(x, &.{ l.qkv, l.z }, rows, &qz)) {
            qz[0] = try o.project(x, l.qkv, rows, false);
            qz[1] = try o.project(x, l.z, rows, false);
        }
        try pops.gdnConvSingle(o, m.gdn_state_f16, .{
            .x = qz[0].ptr,
            .kind = @backingInt(m.act),
            .weight = l.conv,
            .qw = m.qk.q,
            .kw_w = m.qk.k,
            .eps = m.qk.eps,
            .x_in = x.ptr,
            .ga = wa,
            .gb = wb,
            .a_log = l.a_log,
            .dt_bias = l.dt_bias,
            .y = y,
            .flags = o.l.exl3.flags,
            .plan = rp.args,
            .layer = @intCast(index),
            .channels = @intCast(ch),
            .kernel = @intCast(d.conv),
            .key_heads = @intCast(d.key_heads),
            .value_heads = @intCast(d.value_heads),
            .dv = @intCast(d.value_dim),
            .x_k = @intCast(d.hidden),
        }, segs.len);
        break :blk qz[1];
    };
    if (rows == 1) {
        if (try hip.ops.exl3.denseGnormOutM1(o, y, l.norm, z, d.eps, d.gate, l.out)) |res| return res;
    } else if (rows <= 64 and l.out.exl3 != null and l.out.exl3.?.mul24) {
        if (try hip.ops.exl3.denseGnormOutM16(o, y, l.norm, z, d.eps, d.gate, l.out, rows)) |res| return res;
    }
    const out = try take(o, m.act, rows * vw);
    try o.gnormOut(y, l.norm, z, out, rows * d.value_heads, d.value_dim, d.eps, d.gate);
    return o.project(out, l.out, rows, l.out.partial);
}

/// Optional `aux_stream` prefetch of `pleKv` overlapped with Layer 0 inside the HIP graph, or after a late gather.
pub const PlePrefetch = struct {
    kv: ?Tensor = null,
    late: ?ple_late.Late = null,

    pub fn start(
        o: Ops,
        m: *const model.Model,
        host: *forward.Host,
        in: forward.Inputs,
        segs: []const forward.Seg,
        rows: usize,
        window: bool,
        async_ple: bool,
    ) !PlePrefetch {
        if (!window or async_ple or m.kv_tier != .device) return .{};
        if (host.late.on) {
            const late = try ple_late.Late.plan(o, m, host, in, rows);
            return .{ .kv = late.kv, .late = late };
        }
        if (m.ple.layer == 0 or m.ple.layer >= m.layers.len or m.ple.kv.exl3 != null) return .{};
        if (o.stream == hip.counting or o.l.exl3.m5.aux_stream == null) return .{};
        const aux = try hip.launches.exl3.m5.forkAux(o.l, o.stream);
        var o_aux = o;
        o_aux.stream = aux;
        return .{ .kv = try ple_layer.pleKv(o_aux, m, host, in, segs, 0, rows) };
    }

    pub fn finish(p: *PlePrefetch, o: Ops) !?Tensor {
        const kv = p.kv orelse return null;
        p.kv = null;
        if (p.late) |late| try late.issue(o.stream) else try hip.launches.exl3.m5.joinAux(o.l, o.stream);
        return kv;
    }
};

/// Whether a 1-row graphed QSA layer can run indexer work on `aux_stream` in parallel with `s.q/k/v + qkv_prep`.
pub fn canSparseBranched(
    o: Ops,
    m: *const model.Model,
    d: model.Dims,
    s: model.Sparse,
    segs: []const forward.Seg,
    rows: usize,
    staged: ?mixers.Rows,
    fused_io: ?mixers.FusedIo,
) bool {
    if (rows != 1 or segs.len != 1 or !o.window or staged == null or fused_io != null) return false;
    if (!o.fused() or mrope.hasMedia(segs) or m.kv_tier != .device or m.act == .f32) return false;
    if (d.head_dim != 256 or d.index_dim != 128 or d.rotary != 64) return false;
    if (o.stream == hip.counting or o.l.exl3.m5.aux_stream == null or o.l.exl3.flags == 0) return false;
    const hi = s.index.exl3 orelse return false;
    if (s.index.partial or hi.experts != 1 or hip.launches.exl3.groupWidthIndex(hi.halves) == null) return false;
    if (!hip.launches.exl3.fits(1, s.index.k, s.index.n) or s.index.n / 128 >= 64) return false;
    const hq = s.q.exl3 orelse return false;
    const hk = s.k.exl3 orelse return false;
    const hv = s.v.exl3 orelse return false;
    if (hi.mul24 or hq.mul24 or hk.mul24 or hv.mul24) return false;
    if (s.q.partial or s.k.partial or s.v.partial or hq.halves != hk.halves or hq.halves != hv.halves) return false;
    return true;
}

/// 2-branch QSA decode: `aux_stream` runs index+prep+scores+select while `main` runs q/k/v+prep, then joins.
pub fn sparseBranched(
    o: Ops,
    m: *const model.Model,
    d: model.Dims,
    s: model.Sparse,
    segs: []const forward.Seg,
    layer: usize,
    x: Tensor,
    dev_pos: u64,
    staged: mixers.Rows,
) !Tensor {
    const hd = d.head_dim;
    const di = d.index_dim;
    const kind = @backingInt(m.act);
    const g = segs[0];
    const kv = g.c.sparse(layer);
    const cap = g.c.layout.cap;
    const raw_cap = g.c.layout.raw_cap;

    const mark = o.arena.mark();
    defer o.arena.release(mark);

    const q32 = try o.arena.of(f32, d.heads * hd);
    const iq = try o.arena.of(f32, d.index_heads * di);
    const gated = try take(o, m.act, d.heads * hd);
    const key_stride = d.index_top * d.index_ratio + d.index_ratio;
    const sparse_rows = staged.bound > d.index_top;
    const nb = staged.bound;
    const scores: u64 = if (sparse_rows) try o.arena.of(f32, nb) else 0;
    const list: u64 = if (sparse_rows) try o.arena.of(i32, key_stride) else 0;
    const counts: u64 = if (sparse_rows) try o.arena.of(i32, 1) else 0;
    const flags: u64 = if (sparse_rows) try o.arena.of(i32, 1) else 0;
    const parts: usize = 16;
    const po = try o.arena.of(f32, d.heads * parts * hd);
    const pm = try o.arena.of(f32, d.heads * parts * 2);

    const aux = try hip.launches.exl3.m5.forkAux(o.l, o.stream);
    var o_aux = o;
    o_aux.stream = aux;

    // Branch B (aux_stream): s.index (disjoint aux_flags) -> fused 1-launch IK+IQ+scores+select (or 5-launch fallback).
    const aux_flags = o.l.exl3.flags + hip.launches.exl3.Fns.aux_flags * 4;
    const idx = (try hip.ops.exl3.projectM1WithFlags(o_aux, x, s.index, aux_flags)) orelse
        return error.BadShape;
    if (sparse_rows and m.act == .bf16 and d.index_heads == 4 and d.index_top == 512 and d.index_ratio == 4 and
        m.idx_work != 0 and raw_cap >= 4)
    {
        try hip.launches.flashnext.sparsePrepIdxSelBf16(o.l, .{
            .idx = idx.ptr,
            .iq_norm = s.iq_norm,
            .ik_norm = s.ik_norm,
            .pos = dev_pos,
            .complete = staged.complete,
            .ends = staged.ends,
            .raw = kv.raw,
            .pooled = kv.pooled,
            .scores = scores,
            .work = m.idx_work,
            .keys_out = list,
            .count_out = counts,
            .sparse_out = flags,
            .score_stride = @intCast(nb),
            .key_stride = @intCast(key_stride),
            .rows = 1,
            .raw_cap = @intCast(raw_cap),
            .do_qkv = 0,
            .theta = d.theta,
            .eps = d.eps,
        }, nb, aux);
    } else {
        try hip.launches.flashnext.sparsePrepIdxAt(
            o.l,
            @ptrFromInt(idx.ptr),
            @ptrFromInt(s.iq_norm),
            @ptrFromInt(s.ik_norm),
            @ptrFromInt(dev_pos),
            @ptrFromInt(iq),
            @ptrFromInt(kv.raw),
            @ptrFromInt(kv.pooled),
            kind,
            1,
            @intCast(d.index_heads),
            @intCast(raw_cap),
            @intCast(d.index_ratio),
            d.theta,
            d.eps,
            aux,
        );
        if (sparse_rows) {
            try o.l.fn_idx_scores(
                @ptrFromInt(iq),
                @ptrFromInt(kv.pooled),
                @ptrFromInt(staged.complete),
                @ptrFromInt(scores),
                kind,
                1,
                @intCast(d.index_heads),
                @intCast(di),
                @intCast(nb),
                @intCast(nb),
                @intCast(d.index_top),
                aux,
            );
            try o.l.fn_idx_select_work(
                @ptrFromInt(scores),
                @intCast(nb),
                @ptrFromInt(staged.complete),
                @ptrFromInt(staged.ends),
                @ptrFromInt(list),
                @intCast(key_stride),
                @ptrFromInt(counts),
                @ptrFromInt(flags),
                1,
                @intCast(d.index_top),
                @intCast(d.index_ratio),
                if (m.idx_work != 0) @ptrFromInt(m.idx_work) else null,
                @intCast(nb),
                aux,
            );
        }
    }

    // Branch A (main stream): s.q + s.k + s.v (main flags) -> Q/K/V prep.
    var qkv_outs: [3]Tensor = undefined;
    if (!try o.projectGroup(x, &.{ s.q, s.k, s.v }, 1, &qkv_outs)) {
        for (&qkv_outs, [_]model.Projection{ s.q, s.k, s.v }) |*t, p| t.* = try o.project(x, p, 1, false);
    }
    const qg, const keys, const values = qkv_outs;
    try hip.launches.flashnext.sparsePrepQkvAt(
        o.l,
        @ptrFromInt(qg.ptr),
        @ptrFromInt(keys.ptr),
        @ptrFromInt(values.ptr),
        @ptrFromInt(s.q_norm),
        @ptrFromInt(s.k_norm),
        @ptrFromInt(dev_pos),
        @ptrFromInt(q32),
        @ptrFromInt(kv.k),
        @ptrFromInt(kv.v),
        kind,
        1,
        @intCast(d.heads),
        @intCast(d.kv_heads),
        @intCast(cap),
        d.theta,
        d.eps,
        o.stream,
    );

    try hip.launches.exl3.m5.joinAux(o.l, o.stream);

    const scale: f32 = @floatCast(1.0 / std.math.sqrt(@as(f64, @floatFromInt(hd))));
    const ids_p: ?[*]const i32 = if (sparse_rows) @ptrFromInt(list) else null;
    const flg_p: ?[*]const i32 = if (sparse_rows) @ptrFromInt(flags) else null;
    const cnt_p: [*]const i32 = @ptrFromInt(if (sparse_rows) counts else staged.ends);
    try hip.launches.flashnext.sparseAttentionGated(
        o.l,
        @ptrFromInt(q32),
        @ptrFromInt(kv.k),
        @ptrFromInt(kv.v),
        kind,
        ids_p,
        @intCast(key_stride),
        cnt_p,
        flg_p,
        @ptrFromInt(po),
        @ptrFromInt(pm),
        @ptrFromInt(qg.ptr),
        @ptrFromInt(gated.ptr),
        1,
        @intCast(d.heads),
        @intCast(d.kv_heads),
        @intCast(hd),
        @intCast(cap),
        scale,
        @intCast(parts),
        o.stream,
    );
    return o.project(gated, s.o, 1, s.o.partial);
}

/// Fused 5-to-1 BF16 QSA verify/decode prep + indexer scores + top-512 select + gated sparse attention.
pub fn sparseFusedPrepIdx(
    o: Ops,
    m: *const model.Model,
    d: model.Dims,
    s: model.Sparse,
    g: forward.Seg,
    layer: usize,
    qg: Tensor,
    keys: Tensor,
    values: Tensor,
    idx: Tensor,
    dev_pos: u64,
    staged: mixers.Rows,
    q32: u64,
    gated: Tensor,
    off: usize,
) !bool {
    const n = g.tokens.len;
    if (!o.fused() or m.act != .bf16 or g.media != null or m.kv_tier != .device) return false;
    if (d.head_dim != 256 or d.index_dim != 128 or d.rotary != 64) return false;
    if (d.index_heads != 4 or d.index_top != 512 or d.index_ratio != 4) return false;
    if (m.idx_work == 0 or staged.bound <= d.index_top or n == 0 or n > mixers.slice_rows) return false;
    if (g.c.layout.raw_cap < n + 3 or @rem(g.c.layout.raw_cap, 4) != 0) return false;
    const mark = o.arena.mark();
    defer o.arena.release(mark);
    const kv = g.c.sparse(layer);
    const hd = d.head_dim;
    const di = d.index_dim;
    const width = (d.index_heads + 1) * di;
    const nb = staged.bound;
    const key_stride = d.index_top * d.index_ratio + d.index_ratio;
    const q_off = q32 + off * d.heads * hd * 4;
    const qg_off = forward.at(qg, off * d.heads * 2 * hd).ptr;
    const keys_off = forward.at(keys, off * d.kv_heads * hd).ptr;
    const vals_off = forward.at(values, off * d.kv_heads * hd).ptr;
    const idx_off = forward.at(idx, off * width).ptr;
    const gt_off = forward.at(gated, off * d.heads * hd).ptr;
    const scores = try o.arena.of(f32, n * nb);
    const list = try o.arena.of(i32, n * key_stride);
    const counts = try o.arena.of(i32, n);
    const flags = try o.arena.of(i32, n);
    const parts: usize = 16;
    const po = try o.arena.of(f32, n * d.heads * parts * hd);
    const pm = try o.arena.of(f32, n * d.heads * parts * 2);
    try hip.launches.flashnext.sparsePrepIdxSelBf16(o.l, .{
        .qg = qg_off,
        .keys = keys_off,
        .values = vals_off,
        .idx = idx_off,
        .q_norm = s.q_norm,
        .k_norm = s.k_norm,
        .iq_norm = s.iq_norm,
        .ik_norm = s.ik_norm,
        .pos = dev_pos + off * 4,
        .complete = staged.complete + off * 4,
        .ends = staged.ends + off * 4,
        .q32 = q_off,
        .kv_k = kv.k,
        .kv_v = kv.v,
        .raw = kv.raw,
        .pooled = kv.pooled,
        .scores = scores,
        .work = m.idx_work,
        .keys_out = list,
        .count_out = counts,
        .sparse_out = flags,
        .score_stride = @intCast(nb),
        .key_stride = @intCast(key_stride),
        .rows = @intCast(n),
        .heads = @intCast(d.heads),
        .kv_heads = @intCast(d.kv_heads),
        .cap = @intCast(g.c.layout.cap),
        .raw_cap = @intCast(g.c.layout.raw_cap),
        .do_qkv = 1,
        .theta = d.theta,
        .eps = d.eps,
    }, nb, o.stream);
    const scale: f32 = @floatCast(1.0 / std.math.sqrt(@as(f64, @floatFromInt(hd))));
    try hip.launches.flashnext.sparseAttentionGated(
        o.l,
        @ptrFromInt(q_off),
        @ptrFromInt(kv.k),
        @ptrFromInt(kv.v),
        @backingInt(m.act),
        @ptrFromInt(list),
        @intCast(key_stride),
        @ptrFromInt(counts),
        @ptrFromInt(flags),
        @ptrFromInt(po),
        @ptrFromInt(pm),
        @ptrFromInt(qg_off),
        @ptrFromInt(gt_off),
        @intCast(n),
        @intCast(d.heads),
        @intCast(d.kv_heads),
        @intCast(hd),
        @intCast(g.c.layout.cap),
        scale,
        @intCast(parts),
        o.stream,
    );
    return true;
}

/// Fused 1-launch deferred-anchor GDN conv + a/b + replay + verify (`DK=128`, fp32 state); returns true if launched.
pub fn tryGdnConvAnchor(o: Ops, m: *const model.Model, l: model.Linear, qkv: Tensor, a_t: Tensor, wa: u64, wb: u64, y: u64, rr: hip.launches.AnchorRound, li: usize, segs: []const forward.Seg, max_w: usize, fuse_ab: bool) !bool {
    const slots = segs.len;
    var max_seg: usize = 0;
    for (segs) |g| max_seg = @max(max_seg, g.tokens.len);
    const d = m.dims;
    if (!o.fused() or m.gdn_state_f16 or d.key_dim != 128 or d.value_dim % 32 != 0 or o.l.exl3.flags == 0 or
        slots * d.key_heads > hip.launches.exl3.Fns.flags_cap) return false;
    const gca_args: hip.launches.GdnConvAnchorArgs = .{
        .x = qkv.ptr,
        .kind = @backingInt(qkv.kind),
        .weight = l.conv,
        .qw = m.qk.q,
        .kw_w = m.qk.k,
        .eps = m.qk.eps,
        .ga = wa,
        .gb = wb,
        .a_log = l.a_log,
        .dt_bias = l.dt_bias,
        .x_in = if (fuse_ab) a_t.ptr else 0,
        .x_k = if (fuse_ab) @intCast(d.hidden) else 0,
        .y = y,
        .flags = o.l.exl3.flags,
        .round = rr,
        .li = @intCast(li),
        .slots = @intCast(slots),
        .max_window = @intCast(max_w),
        .channels = @intCast(d.convWidth()),
        .kernel = @intCast(d.conv),
        .key_heads = @intCast(d.key_heads),
        .value_heads = @intCast(d.value_heads),
        .dv = @intCast(d.value_dim),
    };
    if (max_seg <= 8) try pops.gdnConvAnchorM8(o, gca_args) else try pops.gdnConvAnchor(o, gca_args);
    return true;
}

/// Fused 1-launch `qkv + z + gdn_conv_anchor` + `denseGnormOutM16` across ALL 30 GDN layers (`slots == 1`, `M = 2..16`).
pub fn tryLinearAnchorFused(
    o: Ops,
    m: *const model.Model,
    l: model.Linear,
    segs: []const forward.Seg,
    index: usize,
    x: Tensor,
    rows: usize,
    st: *anchor.State,
) !?Tensor {
    const d = m.dims;
    if (rows < 2 or rows > 16 or segs.len != 1 or !o.fused() or !st.active or m.gdn_state_f16) return null;
    if (o.l.exl3.flags == 0 or d.key_dim != 128 or d.value_dim != 128 or x.kind != .bf16) return null;
    if (l.qkv.exl3 == null or l.z.exl3 == null) return null;
    const li = st.layer_to_lin[index];
    if (li == 0xffff) return null;
    const wa = plainF16Weight(l.a, d.hidden, d.value_heads) orelse return null;
    const wb = plainF16Weight(l.b, d.hidden, d.value_heads) orelse return null;
    const vw = d.value_heads * d.value_dim;
    const y = try o.arena.of(f32, rows * vw);
    const rr = st.roundRef();
    const gca: hip.launches.GdnConvAnchorArgs = .{
        .x = 0,
        .kind = @backingInt(x.kind),
        .weight = l.conv,
        .qw = m.qk.q,
        .kw_w = m.qk.k,
        .eps = m.qk.eps,
        .ga = wa,
        .gb = wb,
        .a_log = l.a_log,
        .dt_bias = l.dt_bias,
        .x_in = x.ptr,
        .x_k = @intCast(d.hidden),
        .y = y,
        .flags = o.l.exl3.flags,
        .round = rr,
        .li = @intCast(li),
        .slots = 1,
        .max_window = @intCast(anchor.max_window),
        .channels = @intCast(d.convWidth()),
        .kernel = @intCast(d.conv),
        .key_heads = @intCast(d.key_heads),
        .value_heads = @intCast(d.value_heads),
        .dv = @intCast(d.value_dim),
    };
    const fused = (try hip.ops.exl3.projectGroupGdnAnchor(o, x, l.qkv, l.z, gca, .{
        .proj = l.out,
        .norm_w = l.norm,
        .eps = d.eps,
        .sig = d.gate == .sigmoid,
    }, rows)) orelse return null;
    if (fused.out) |res| return res;
    if (try hip.ops.exl3.denseGnormOutM16(o, y, l.norm, fused.z, d.eps, d.gate, l.out, rows)) |res| return res;
    const out = try take(o, m.act, rows * vw);
    try o.gnormOut(y, l.norm, fused.z, out, rows * d.value_heads, d.value_dim, d.eps, d.gate);
    return try o.project(out, l.out, rows, l.out.partial);
}
