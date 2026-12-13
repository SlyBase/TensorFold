//! Fused EXL3 prefill path for Flash Next: 2-WG/CU HC GEMMs, pre-rotated GDN/QSA inputs, and HC-write epilogues.
const hip = @import("hip");
const model = @import("model.zig");
const forward = @import("forward.zig");
const mixers = @import("mixers.zig");

const Ops = hip.ops.Ops;
const Tensor = hip.ops.Tensor;
const Projection = model.Projection;
const fus = hip.launches.exl3_fused;
const fp8 = hip.launches.exl3_fp8;
const w4a8 = hip.launches.exl3_w4a8;
const exl3 = hip.launches.exl3;

const HcLayout = hip.ops.exl3.HcLayout;

/// Row and stream padding (elements) for planar `[S, M, H + row_pad]` prefill streams (2176 = 17*256B, 0 bank camp).
pub const h_row_pad: usize = 128;
pub const h_stream_pad: usize = 256;

/// Returns padded planar `[S, M, H_pad]` layout when eligible for fused prefill, else default `[M, S, H]`.
pub fn planarLayout(m: *const model.Model, rows: usize, has_media: bool) HcLayout {
    const d = m.dims;
    if (has_media or m.act != .bf16 or d.streams < 2 or d.hidden == 0 or d.hidden % 128 != 0 or rows == 0) return .{};
    if (planarEmbed(m) == null) return .{};
    const row_stride = d.hidden + h_row_pad;
    const stream_stride = rows * row_stride + h_stream_pad;
    if (d.streams * stream_stride > @as(usize, @intCast(std.math.maxInt(c_int)))) return .{};
    return .{ .row_stride = row_stride, .stream_stride = stream_stride };
}

pub fn planarEmbed(m: *const model.Model) ?u64 {
    if (m.embed.k != m.dims.hidden) return null;
    return switch (m.embed.handle orelse return null) {
        .dense => |h| if (h.dtype == .bf16 and (h.weight & 15) == 0) h.weight else null,
        .bf16 => |h| if ((h.weight & 15) == 0) h.weight else null,
        .mlx => null,
    };
}

const std = @import("std");

const DenseWeight = struct { ptr: u64, kind: c_int };

fn denseWeight(p: Projection) ?DenseWeight {
    const h = p.handle orelse return null;
    return switch (h) {
        .dense => |d| switch (d.dtype) {
            .f16 => .{ .ptr = d.weight, .kind = 1 },
            .bf16 => .{ .ptr = d.weight, .kind = 2 },
            else => null,
        },
        else => null,
    };
}

fn hcFits(hc: model.Hc, d: model.Dims, has_inject: bool) ?c_int {
    const wd = denseWeight(hc.down) orelse return null;
    const wu = denseWeight(hc.up) orelse return null;
    if (wd.kind != wu.kind) return null;
    const want_down = d.low + (if (has_inject) d.streams else 0);
    if (hc.down.n != want_down or hc.down.k != d.wide() or hc.up.n != d.wide() or hc.up.k != d.low) return null;
    return wd.kind;
}

/// Whether `m` and `rows` qualify for the fused EXL3 prefill HC + GDN/QSA WMMA pipeline.
pub fn eligible(o: Ops, m: *const model.Model, rows: usize) bool {
    if (!o.prefill or o.window or !o.l.exl3_prefill_on or !o.fused() or m.tp != null or rows < hip.ops.exl3.prefill_wmma_min_rows) return false;
    if (m.act != .bf16 and m.act != .f16) return false;
    const d = m.dims;
    if (d.streams == 0 or d.streams > 8 or d.hidden == 0 or d.hidden % 128 != 0 or d.low == 0 or d.low % 32 != 0)
        return false;
    if (m.layers.len == 0) return false;
    return hcFits(m.layers[0].ahc, d, true) != null;
}

pub fn canFuseLinear(l: model.Linear, d: model.Dims, rows: usize) bool {
    const hq = l.qkv.exl3 orelse return false;
    const hz = l.z.exl3 orelse return false;
    const ho = l.out.exl3 orelse return false;
    if (hq.experts != 1 or hz.experts != 1 or ho.experts != 1) return false;
    if (l.qkv.partial or l.z.partial or l.out.partial) return false;
    if (hq.halves != hz.halves or l.qkv.k != d.hidden or l.z.k != d.hidden) return false;
    if (!exl3.fits(rows, l.qkv.k, l.qkv.n) or !exl3.fits(rows, l.z.k, l.z.n) or !exl3.fits(rows, l.out.k, l.out.n))
        return false;
    if (d.value_dim != 128 or l.a.k != d.hidden or l.b.k != d.hidden or d.hidden % 32 != 0) return false;
    const wa = denseWeight(l.a) orelse return false;
    const wb = denseWeight(l.b) orelse return false;
    return wa.kind == 1 and wb.kind == 1;
}

pub fn canFuseSparse(s: model.Sparse, d: model.Dims, rows: usize) bool {
    const hq = s.q.exl3 orelse return false;
    const hk = s.k.exl3 orelse return false;
    const hv = s.v.exl3 orelse return false;
    const hi = s.index.exl3 orelse return false;
    const ho = s.o.exl3 orelse return false;
    if (hq.experts != 1 or hk.experts != 1 or hv.experts != 1 or hi.experts != 1 or ho.experts != 1) return false;
    if (s.q.partial or s.k.partial or s.v.partial or s.index.partial or s.o.partial) return false;
    if (hq.mul24 or hk.mul24 or hv.mul24 or hi.mul24 or ho.mul24) return false;
    if (hq.halves != hk.halves or hq.halves != hv.halves or hq.halves != hi.halves) return false;
    if (s.q.k != d.hidden or s.k.k != d.hidden or s.v.k != d.hidden or s.index.k != d.hidden) return false;
    if (d.head_dim == 0 or d.head_dim % 128 != 0) return false;
    return exl3.fits(rows, s.q.k, s.q.n) and exl3.fits(rows, s.k.k, s.k.n) and exl3.fits(rows, s.v.k, s.v.n) and
        exl3.fits(rows, s.index.k, s.index.n) and exl3.fits(rows, s.o.k, s.o.n);
}

pub const HcOut = struct {
    mixed: Tensor,
    xh: [fus.max_group]u64 = @splat(0),
    xa: [fus.max_group]u64 = @splat(0),
    fp8: bool = false,
};

/// Fused HC down+norm+gates + up+norm+mix+rot_in_group directly from raw streams `h` and `part_sq`.
pub fn hcPreFused(
    o: Ops,
    m: *const model.Model,
    hc: model.Hc,
    h: Tensor,
    part_sq: u64,
    rows: usize,
    inject: ?Tensor,
    suhs: []const u64,
    want_mixed: bool,
    hl: HcLayout,
) !HcOut {
    const d = m.dims;
    const w_kind = hcFits(hc, d, inject != null) orelse return error.BadShape;
    const wd = denseWeight(hc.down).?.ptr;
    const wu = denseWeight(hc.up).?.ptr;
    const rinv = try o.arena.of(f32, rows * d.streams);
    const kind = @backingInt(m.act);
    const nb_h = d.hidden / 128;
    const mixed: Tensor = if (want_mixed) try forward.take(o, m.act, rows * d.hidden) else .{ .ptr = 0, .kind = m.act };
    var suh_arr: [fus.max_group]u64 = @splat(0);
    var xh_arr: [fus.max_group]u64 = @splat(0);
    var xa_arr: [fus.max_group]u64 = @splat(0);
    const use_fp8 = m.act == .bf16 and suhs.len > 0 and hip.ops.exl3.useFp8Group(o, d.hidden);
    const act = try forward.take(o, m.act, rows * d.low);

    const dn_args: fus.HcDownArgs = .{
        .h = h.ptr,
        .part_sq = part_sq,
        .scale = hc.scale,
        .rinv_out = rinv,
        .w = wd,
        .act = act.ptr,
        .inject = if (inject) |i| i.ptr else 0,
        .kind = kind,
        .m = @intCast(rows),
        .streams = @intCast(d.streams),
        .hidden = @intCast(d.hidden),
        .low = @intCast(d.low),
        .nb_h = @intCast(nb_h),
        .eps = d.eps,
        .m0 = 0,
        .m_count = @intCast(rows),
        .h_row_stride = @intCast(hl.row_stride),
        .h_stream_stride = @intCast(hl.stream_stride),
    };
    if (use_fp8) {
        try fus.hcDownGates(o.l, w_kind, dn_args, o.stream);
        for (suhs, 0..) |su, idx| {
            suh_arr[idx] = su;
            xh_arr[idx] = try o.arena.take(rows * d.hidden);
            xa_arr[idx] = try o.arena.of(f32, rows * nb_h);
        }
        const up8_args: fus.HcUpMixRotFp8Args = .{
            .act = act.ptr,
            .w_up = wu,
            .h = h.ptr,
            .rinv = rinv,
            .scale = hc.scale,
            .mixed_out = mixed.ptr,
            .suh = suh_arr,
            .xh_fp8 = xh_arr,
            .xa_blk = xa_arr,
            .rot_count = @intCast(suhs.len),
            .kind = kind,
            .m = @intCast(rows),
            .streams = @intCast(d.streams),
            .hidden = @intCast(d.hidden),
            .low = @intCast(d.low),
            .m0 = 0,
            .m_count = @intCast(rows),
            .h_row_stride = @intCast(hl.row_stride),
            .h_stream_stride = @intCast(hl.stream_stride),
        };
        if (fus.hc_pre.useUp(w_kind, kind, @intCast(d.streams), @intCast(d.hidden), @intCast(d.low))) {
            try fus.hc_pre.launchUpFp8(o.l, up8_args, o.stream);
        } else {
            try fus.hcUpMixRotFp8(o.l, w_kind, up8_args, o.stream);
        }
        return .{ .mixed = mixed, .xh = xh_arr, .xa = xa_arr, .fp8 = true };
    }
    for (suhs, 0..) |su, idx| {
        suh_arr[idx] = su;
        xh_arr[idx] = try o.arena.take(rows * d.hidden * 2);
    }

    const up_args: fus.HcUpMixRotArgs = .{
        .act = act.ptr,
        .w_up = wu,
        .h = h.ptr,
        .rinv = rinv,
        .scale = hc.scale,
        .mixed_out = mixed.ptr,
        .suh = suh_arr,
        .xh = xh_arr,
        .rot_count = @intCast(suhs.len),
        .kind = kind,
        .m = @intCast(rows),
        .streams = @intCast(d.streams),
        .hidden = @intCast(d.hidden),
        .low = @intCast(d.low),
        .m0 = 0,
        .m_count = @intCast(rows),
        .h_row_stride = @intCast(hl.row_stride),
        .h_stream_stride = @intCast(hl.stream_stride),
    };
    try fus.hcDownGates(o.l, w_kind, dn_args, o.stream);
    if (fus.hc_pre.useUp(w_kind, kind, @intCast(d.streams), @intCast(d.hidden), @intCast(d.low))) {
        try fus.hc_pre.launchUp(o.l, up_args, o.stream);
    } else {
        try fus.hcUpMixRot(o.l, w_kind, up_args, o.stream);
    }

    return .{ .mixed = mixed, .xh = xh_arr };
}

/// Coalesced HC branch update (optional) + deterministic `part_sq` without writing the 4-stream `x` buffer.
pub fn hcBranchSq(
    o: Ops,
    m: *const model.Model,
    h: Tensor,
    branch: ?Tensor,
    inject: ?Tensor,
    part_sq: u64,
    rows: usize,
    hl: HcLayout,
) !void {
    const d = m.dims;
    try fus.hcBranchSq(o.l, .{
        .h = h.ptr,
        .branch = if (branch) |b| b.ptr else 0,
        .inject = if (inject) |i| i.ptr else 0,
        .part_sq = part_sq,
        .kind = @backingInt(m.act),
        .m = @intCast(rows),
        .d = @intCast(d.hidden),
        .streams = @intCast(d.streams),
        .m0 = 0,
        .h_row_stride = @intCast(hl.row_stride),
        .h_stream_stride = @intCast(hl.stream_stride),
    }, rows, o.stream);
}

/// Fused GDN gated norm + rot_in + out_proj HC-write epilogue (direct FP8 quant when exl3_fp8=dense|on).
pub fn gdnOutFused(o: Ops, m: *const model.Model, l: model.Linear, y: u64, z: Tensor, rows: usize, io: mixers.FusedIo) !void {
    const d = m.dims;
    const width = d.value_heads * d.value_dim;
    if (m.act == .bf16 and hip.ops.exl3.useW4A8Dense(o, width)) {
        const xh = try o.arena.take(rows * width * 2);
        try fus.gnormRotIn(o.l, .{
            .y = y,
            .weight = l.norm,
            .z = z.ptr,
            .suh = l.out.exl3.?.suh,
            .xh = xh,
            .kind = @backingInt(m.act),
            .m = @intCast(rows),
            .heads = @intCast(d.value_heads),
            .eps = d.eps,
            .sigmoid_gate = @intFromBool(d.gate == .sigmoid),
            .m0 = 0,
        }, rows, o.stream);
        const xq = try o.arena.take(rows * width);
        const xsc = try o.arena.of(f32, rows);
        const xsm = try o.arena.of(f32, rows);
        _ = try w4a8.quantRowsSubMs(o.l, xh, 1, xq, xsc, xsm, rows, width, o.stream);
        try hip.ops.exl3.denseHcW4A8(o, xq, xsc, xsm, l.out, rows, io.hc_h, io.hc_inject, io.hc_part_sq, m.act, d.streams, io.hc_layout);
        return;
    }
    if (m.act == .bf16 and hip.ops.exl3.useFp8Out(o, width)) {
        const xh8 = try o.arena.take(rows * width);
        const xa = try o.arena.of(f32, rows * d.value_heads);
        try fus.gnormRotInFp8(o.l, .{
            .y = y,
            .weight = l.norm,
            .z = z.ptr,
            .suh = l.out.exl3.?.suh,
            .xh_fp8 = xh8,
            .xa_blk = xa,
            .kind = @backingInt(m.act),
            .m = @intCast(rows),
            .heads = @intCast(d.value_heads),
            .eps = d.eps,
            .sigmoid_gate = @intFromBool(d.gate == .sigmoid),
            .m0 = 0,
        }, rows, o.stream);
        try hip.ops.exl3.denseFusedHcWriteFp8(o, xh8, xa, l.out, rows, io.hc_h, io.hc_inject, io.hc_part_sq, m.act, d.streams, io.hc_layout);
        return;
    }
    const xh = try o.arena.take(rows * width * 2);
    try fus.gnormRotIn(o.l, .{
        .y = y,
        .weight = l.norm,
        .z = z.ptr,
        .suh = l.out.exl3.?.suh,
        .xh = xh,
        .kind = @backingInt(m.act),
        .m = @intCast(rows),
        .heads = @intCast(d.value_heads),
        .eps = d.eps,
        .sigmoid_gate = @intFromBool(d.gate == .sigmoid),
        .m0 = 0,
    }, rows, o.stream);
    try hip.ops.exl3.denseFusedHcWrite(o, xh, l.out, rows, io.hc_h, io.hc_inject, io.hc_part_sq, m.act, d.streams, io.hc_layout);
}

/// rot_in + out_proj HC-write epilogue on a GDN branch already gated and normed (the WY path's output).
pub fn gatedOutFused(o: Ops, m: *const model.Model, l: model.Linear, y: Tensor, rows: usize, io: mixers.FusedIo) !void {
    try outFused(o, m, l.out, y, m.dims.value_heads * m.dims.value_dim, rows, io);
}

/// rot_in of a gated 16-bit `y` (`k` wide) + `p`'s HC-write epilogue (W4A8 / FP8 when bound, else FP16).
pub fn outFused(o: Ops, m: *const model.Model, p: model.Projection, y: Tensor, k: usize, rows: usize, io: mixers.FusedIo) !void {
    if (m.act == .bf16 and hip.ops.exl3.useW4A8Dense(o, k)) {
        const xq = try o.arena.take(rows * k);
        const xsc = try o.arena.of(f32, rows);
        const xsm = try o.arena.of(f32, rows);
        _ = try w4a8.rotInGroupSubMs(o.l, .{
            .x = y.ptr,
            .x_kind = @backingInt(y.kind),
            .suh = .{ p.exl3.?.suh, 0, 0, 0 },
            .xq = .{ xq, 0, 0, 0 },
            .x_scale = .{ xsc, 0, 0, 0 },
            .x_sum = .{ xsm, 0, 0, 0 },
            .count = 1,
            .m = @intCast(rows),
            .k = @intCast(k),
            .m0 = 0,
        }, o.stream);
        try hip.ops.exl3.denseHcW4A8(o, xq, xsc, xsm, p, rows, io.hc_h, io.hc_inject, io.hc_part_sq, m.act, m.dims.streams, io.hc_layout);
        return;
    }
    if (m.act == .bf16 and hip.ops.exl3.useFp8Out(o, k)) {
        const xh8 = try o.arena.take(rows * k);
        const xa = try o.arena.of(f32, rows * (k / 128));
        try fp8.rotInGroup(o.l, .{
            .x = y.ptr,
            .x_kind = @backingInt(y.kind),
            .suh = .{ p.exl3.?.suh, 0, 0, 0 },
            .xh_fp8 = .{ xh8, 0, 0, 0 },
            .xa_blk = .{ xa, 0, 0, 0 },
            .count = 1,
            .m = @intCast(rows),
            .k = @intCast(k),
            .m0 = 0,
        }, rows, o.stream);
        try hip.ops.exl3.denseFusedHcWriteFp8(o, xh8, xa, p, rows, io.hc_h, io.hc_inject, io.hc_part_sq, m.act, m.dims.streams, io.hc_layout);
        return;
    }
    const xh = try o.arena.take(rows * k * 2);
    try exl3.rotIn(o.l, y.ptr, @backingInt(y.kind), p.exl3.?.suh, xh, rows, k, o.stream);
    try hip.ops.exl3.denseFusedHcWrite(o, xh, p, rows, io.hc_h, io.hc_inject, io.hc_part_sq, m.act, m.dims.streams, io.hc_layout);
}

/// Fused QSA attention gate + rot_in + o_proj HC-write epilogue (direct FP8 quant when exl3_fp8=dense|on).
pub fn sparseOutFused(o: Ops, m: *const model.Model, d: model.Dims, s: model.Sparse, att: u64, qg: Tensor, rows: usize, io: mixers.FusedIo) !void {
    const width = d.heads * d.head_dim;
    if (m.act == .bf16 and hip.ops.exl3.useW4A8Dense(o, width)) {
        const xh = try o.arena.take(rows * width * 2);
        try fus.attnGateRotIn(o.l, .{
            .att = att,
            .qg = qg.ptr,
            .suh = s.o.exl3.?.suh,
            .xh = xh,
            .kind = @backingInt(m.act),
            .m = @intCast(rows),
            .heads = @intCast(d.heads),
            .d = @intCast(d.head_dim),
            .rows_major = 1,
            .m0 = 0,
        }, rows, o.stream);
        const xq = try o.arena.take(rows * width);
        const xsc = try o.arena.of(f32, rows);
        const xsm = try o.arena.of(f32, rows);
        _ = try w4a8.quantRowsSubMs(o.l, xh, 1, xq, xsc, xsm, rows, width, o.stream);
        try hip.ops.exl3.denseHcW4A8(o, xq, xsc, xsm, s.o, rows, io.hc_h, io.hc_inject, io.hc_part_sq, m.act, d.streams, io.hc_layout);
        return;
    }
    if (m.act == .bf16 and hip.ops.exl3.useFp8Out(o, width)) {
        const xh8 = try o.arena.take(rows * width);
        const xa = try o.arena.of(f32, rows * (width / 128));
        try fus.attnGateRotInFp8(o.l, .{
            .att = att,
            .qg = qg.ptr,
            .suh = s.o.exl3.?.suh,
            .xh_fp8 = xh8,
            .xa_blk = xa,
            .kind = @backingInt(m.act),
            .m = @intCast(rows),
            .heads = @intCast(d.heads),
            .d = @intCast(d.head_dim),
            .rows_major = 1,
            .m0 = 0,
        }, rows, o.stream);
        try hip.ops.exl3.denseFusedHcWriteFp8(o, xh8, xa, s.o, rows, io.hc_h, io.hc_inject, io.hc_part_sq, m.act, d.streams, io.hc_layout);
        return;
    }
    const xh = try o.arena.take(rows * width * 2);
    try fus.attnGateRotIn(o.l, .{
        .att = att,
        .qg = qg.ptr,
        .suh = s.o.exl3.?.suh,
        .xh = xh,
        .kind = @backingInt(m.act),
        .m = @intCast(rows),
        .heads = @intCast(d.heads),
        .d = @intCast(d.head_dim),
        .rows_major = 1,
        .m0 = 0,
    }, rows, o.stream);
    try hip.ops.exl3.denseFusedHcWrite(o, xh, s.o, rows, io.hc_h, io.hc_inject, io.hc_part_sq, m.act, d.streams, io.hc_layout);
}

/// rot_in + o_proj HC-write epilogue on a QSA branch already gated to 16-bit (`qsa_prefill`).
pub fn sparseGatedOutFused(o: Ops, m: *const model.Model, d: model.Dims, s: model.Sparse, gated: Tensor, rows: usize, io: mixers.FusedIo) !void {
    try outFused(o, m, s.o, gated, d.heads * d.head_dim, rows, io);
}

/// Runs GDN `qkv+z` + paired fp16 `a+b` for the fused prefill path (pre-rotated FP16/FP8 or W4A8 INT8).
pub fn linearInProj(o: Ops, l: model.Linear, x: Tensor, rows: usize, io: mixers.FusedIo, outs: *[4]Tensor) !void {
    if (io.pre_xh) |px| {
        try hip.ops.exl3.denseGroupPreRotatedMaybeFp8(o, &.{ l.qkv, l.z }, px[0..2], io.pre_xa, rows, outs[0..2]);
    } else if (io.w4a8_in) {
        if (!try hip.ops.exl3.projectGroupW4A8Direct(o, x, &.{ l.qkv, l.z }, rows, outs[0..2])) return error.BadShape;
    } else return error.BadShape;
    const ab = try hip.ops.exl3.plainPair(o, x, l.a, l.b, rows);
    outs[2] = ab[0];
    outs[3] = ab[1];
}

/// Runs one Flash Next layer on the fused EXL3 prefill path (zero standalone HC elementwise / rot_in).
pub fn runLayer(
    o: Ops,
    m: *const model.Model,
    layer: model.Layer,
    index: usize,
    segs: []const forward.Seg,
    h: Tensor,
    part_sq: u64,
    rows: usize,
    dev_pos: u64,
    host: *forward.Host,
    in: forward.Inputs,
    hl: HcLayout,
) !void {
    const d = m.dims;
    const inject = try forward.take(o, m.act, rows * d.streams);

    switch (layer.mixer) {
        .linear => |l| {
            if (canFuseLinear(l, d, rows)) {
                if (m.act == .bf16 and (hip.ops.exl3.useGdnInW4A8(o, d.hidden) or hip.ops.exl3.useW4A8Dense(o, d.hidden))) {
                    const ahc = try hcPreFused(o, m, layer.ahc, h, part_sq, rows, inject, &.{}, true, hl);
                    _ = try mixers.linearFused(o, m, l, segs, index, ahc.mixed, rows, false, .{
                        .w4a8_in = true,
                        .hc_h = h.ptr,
                        .hc_inject = inject.ptr,
                        .hc_part_sq = part_sq,
                        .hc_layout = hl,
                    });
                } else {
                    const suhs = [_]u64{ l.qkv.exl3.?.suh, l.z.exl3.?.suh };
                    const ahc = try hcPreFused(o, m, layer.ahc, h, part_sq, rows, inject, &suhs, true, hl);
                    _ = try mixers.linearFused(o, m, l, segs, index, ahc.mixed, rows, false, .{
                        .pre_xh = ahc.xh,
                        .pre_xa = if (ahc.fp8) ahc.xa else null,
                        .hc_h = h.ptr,
                        .hc_inject = inject.ptr,
                        .hc_part_sq = part_sq,
                        .hc_layout = hl,
                    });
                }
            } else {
                const ahc = try hcPreFused(o, m, layer.ahc, h, part_sq, rows, inject, &.{}, true, hl);
                const branch = try mixers.linear(o, m, l, segs, index, ahc.mixed, rows, false);
                try hcBranchSq(o, m, h, branch, inject, part_sq, rows, hl);
            }
        },
        .sparse => |s| {
            const qsa = m.kv_tier == .device or mixers.qsaPrefill(o, m, d, segs, .{ .ends = in.ends, .complete = in.complete, .bound = in.bound });
            if (qsa and canFuseSparse(s, d, rows)) {
                const suhs = [_]u64{ s.q.exl3.?.suh, s.k.exl3.?.suh, s.v.exl3.?.suh, s.index.exl3.?.suh };
                const ahc = try hcPreFused(o, m, layer.ahc, h, part_sq, rows, inject, &suhs, false, hl);
                _ = try mixers.sparseFused(
                    o,
                    m,
                    d,
                    s,
                    segs,
                    index,
                    ahc.mixed,
                    rows,
                    dev_pos,
                    host,
                    .{ .ends = in.ends, .complete = in.complete, .bound = in.bound },
                    .{
                        .pre_xh = ahc.xh,
                        .pre_xa = if (ahc.fp8) ahc.xa else null,
                        .hc_h = h.ptr,
                        .hc_inject = inject.ptr,
                        .hc_part_sq = part_sq,
                        .hc_layout = hl,
                    },
                );
            } else {
                const ahc = try hcPreFused(o, m, layer.ahc, h, part_sq, rows, inject, &.{}, true, hl);
                const branch = try mixers.sparse(
                    o,
                    m,
                    d,
                    s,
                    segs,
                    index,
                    ahc.mixed,
                    rows,
                    dev_pos,
                    host,
                    .{ .ends = in.ends, .complete = in.complete, .bound = in.bound },
                );
                try hcBranchSq(o, m, h, branch, inject, part_sq, rows, hl);
            }
        },
    }

    const mhc = try hcPreFused(o, m, layer.mhc, h, part_sq, rows, inject, &.{}, true, hl);
    if (!try hip.moe.runHc(o, m.act, layer.moe, mhc.mixed, rows, h.ptr, inject.ptr, part_sq, d.streams, hl)) {
        const y = try hip.moe.run(o, m.act, layer.moe, mhc.mixed, rows, true);
        try hcBranchSq(o, m, h, y, inject, part_sq, rows, hl);
    }
}
