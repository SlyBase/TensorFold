//! The DFlash2 drafter's ops between projections; its q, k heads go through `qkRope` into fp32 rows these read.

const std = @import("std");
const t = @import("types.zig");
const quant = @import("core").quant;
const Ops = @import("ops.zig").Ops;
const aw12 = @import("../launches/affine_wmma12.zig");
const launches = @import("../launches/draft.zig");
const Error = t.Error;
const Tensor = t.Tensor;

pub const head = launches.head;
pub const most_rows = launches.most_rows;
pub const batch_max = launches.batch_max;
/// The hidden width the fused RMS+dyn_conv tile takes.
pub const dyn_conv_rms_max_d = 2048;
pub const Segment = launches.Segment;
pub const GatherBatch = launches.GatherBatch;
pub const RingPutBatch = launches.RingPutBatch;
pub const Partials = launches.Partials;
pub const Attention = launches.Attention;

fn half(x: Tensor) Error!void {
    if (x.kind.size() != 2) return error.BadShape;
}

/// out (n, width) 16-bit = a tap ring's rows (start + i) % ring_rows, each `width` 16-bit values (taps * hidden).
pub fn gatherTaps(o: Ops, ring: u64, ring_rows: usize, start: u64, n: usize, width: usize, out: u64) Error!void {
    if (width % 2 != 0) return error.BadShape;
    try launches.gather(o.l, ring, ring_rows, start, null, n, width / 2, out, o.stream);
}

/// gatherTaps of ring rows (start + rows[i]) % ring_rows: a kept path's rows in order, at most `most_rows`.
pub fn gatherRows(o: Ops, ring: u64, ring_rows: usize, start: u64, rows: []const u32, width: usize, out: u64) Error!void {
    if (width % 2 != 0 or rows.len > most_rows) return error.BadShape;
    try launches.gather(o.l, ring, ring_rows, start, rows, rows.len, width / 2, out, o.stream);
}

/// Batched contiguous tap gather of up to `batch_max` stream slices into `out` in one launch.
pub fn gatherTapsBatch(o: Ops, batch: GatherBatch, total_rows: usize, width: usize, out: u64) Error!void {
    if (width % 2 != 0) return error.BadShape;
    try launches.gatherBatch(o.l, batch, total_rows, width / 2, out, o.stream);
}

/// Batched ringPut of up to `batch_max` stream slices for one layer in one launch.
pub fn ringPutBatch(o: Ops, keys: u64, values: Tensor, batch: RingPutBatch, total_rows: usize, width: usize, ring_rows: usize) Error!void {
    try half(values);
    try launches.ringPutBatch(o.l, keys, values.ptr, @backingInt(values.kind), batch, total_rows, width, ring_rows, o.stream);
}

/// keys (fp32, from qkRope) and values of `rows` rows of `width` into a layer's rings at (pos0 + i) % ring_rows.
pub fn ringPut(o: Ops, keys: u64, values: Tensor, k_ring: u64, v_ring: u64, rows: usize, width: usize, pos0: u64, ring_rows: usize) Error!void {
    try half(values);
    try launches.ringPut(o.l, keys, values.ptr, @backingInt(values.kind), k_ring, v_ring, rows, width, pos0, ring_rows, o.stream);
}

/// out = the dynamic conv's `branch` of x with the coefficients `dyn` and fp32 `base` kernel, plus `res` when given.
pub fn dynConv(o: Ops, x: Tensor, dyn: Tensor, base: u64, res: ?Tensor, out: Tensor, rows: usize, hidden: usize, group: usize, branch: usize, block_rows: usize) Error!void {
    try half(x);
    if (dyn.kind != x.kind or out.kind != x.kind) return error.BadShape;
    if (res) |r| if (r.kind != x.kind) return error.BadShape;
    const r = if (res) |v| v.ptr else 0;
    try launches.dynConv(o.l, x.ptr, dyn.ptr, base, r, out.ptr, @backingInt(x.kind), rows, hidden, group, branch, block_rows, o.stream);
}

/// out = every stream's block rows but the first (its pending token), packed: streams * (block_rows - 1) rows.
pub fn maskRows(o: Ops, x: Tensor, out: Tensor, streams: usize, hidden: usize, block_rows: usize) Error!void {
    try half(x);
    if (out.kind != x.kind) return error.BadShape;
    try launches.maskRows(o.l, x.ptr, out.ptr, streams, hidden, block_rows, o.stream);
}

/// out (rows, heads, 128) = q (fp32) over each row's ring window and block (kb fp32, vb); `mask` bits: block rows seen.
pub fn attention(o: Ops, q: u64, kb: u64, vb: Tensor, mask: ?u64, segments: u64, at: Attention, p: Partials, out: Tensor) Error!void {
    try half(vb);
    if (out.kind != vb.kind or !at.check(mask != null)) return error.BadShape;
    const kind = @backingInt(vb.kind);
    try launches.attention(o.l, q, kb, vb.ptr, mask orelse 0, segments, kind, at, p, out.ptr, o.stream);
}

pub fn projectDynConv(o: Ops, x: Tensor, conv_proj: quant.Projection, base: u64, xin: Tensor, rows: usize, hidden: usize, group: usize, block_rows: usize) Error!?Tensor {
    const fs = if (o.l.affine.wmma12) |*f| f else return null;
    if (o.prefill or o.window or !o.fused() or x.kind != .bf16 or xin.kind != .bf16 or x.ptr % 16 != 0) return null;
    if (rows == 0 or rows > 16 or group == 0 or hidden % group != 0 or block_rows == 0) return null;
    const conv_groups = hidden / group;
    if (conv_groups % 16 != 0 or conv_proj.partial or conv_proj.k != hidden or conv_proj.n != 4 * conv_groups) return null;
    const h = switch (conv_proj.handle orelse return null) {
        .mlx => |m| m,
        .dense, .bf16 => return null,
    };
    if (h.tables == .f32 or h.words % 16 != 0 or !aw12.takes(rows, conv_proj.k, h.bits, h.group, true)) return null;
    const dyn: Tensor = .{ .ptr = try o.arena.take(rows * conv_proj.n * 2), .kind = .bf16 };
    const kind: c_int = if (h.packed_w12) 3 else switch (h.tables) {
        .f32 => 0,
        .bf16 => 1,
        .f16 => 2,
    };
    try fs.goDynConv(o.l.r, .{
        .x = x.ptr,
        .words = h.words,
        .scale = .{ .p = h.scale, .kind = kind },
        .bias = .{ .p = h.bias, .kind = kind },
        .out = 0,
        .out16 = dyn.ptr,
        .m = @intCast(rows),
        .n = @intCast(conv_proj.n),
        .k = @intCast(conv_proj.k),
        .bits = @intCast(h.bits),
        .group = @intCast(h.group),
        .fp16 = 0,
    }, base, xin.ptr, group, block_rows, o.stream);
    return dyn;
}

/// Fused prev dyn_conv(branch=1)+res->`h_out`+RMSNorm->`x_out` + next conv projection + dyn_conv(branch=0)->`xin`.
pub fn projectRmsDynConv(
    o: Ops,
    prev_x: Tensor,
    prev_dyn: Tensor,
    prev_base: u64,
    res: ?Tensor,
    norm_w: u64,
    h_out: ?Tensor,
    x_out: Tensor,
    conv_proj: quant.Projection,
    base: u64,
    xin: Tensor,
    dyn_dst: ?Tensor,
    rows: usize,
    hidden: usize,
    group: usize,
    block_rows: usize,
    eps: f32,
) Error!?Tensor {
    const fs = if (o.l.affine.wmma12) |*f| f else return null;
    if (o.prefill or o.window or !o.fused()) return null;
    if (prev_x.kind != .bf16 or prev_dyn.kind != .bf16 or x_out.kind != .bf16 or xin.kind != .bf16 or x_out.ptr % 16 != 0) return null;
    if (res) |r| if (r.kind != .bf16) return null;
    if (h_out) |ho| if (ho.kind != .bf16) return null;
    if (rows == 0 or rows > 16 or group == 0 or hidden == 0 or hidden > dyn_conv_rms_max_d or hidden % group != 0 or block_rows == 0) return null;
    const conv_groups = hidden / group;
    const blocks = 4 * (conv_groups / 16);
    if (conv_groups % 16 != 0 or rows > blocks or blocks > 32 or conv_proj.partial or conv_proj.k != hidden or conv_proj.n != 4 * conv_groups) return null;
    const dyn: Tensor = dyn_dst orelse .{ .ptr = try o.arena.take(rows * conv_proj.n * 2), .kind = .bf16 };
    const ca = mlxArg(x_out, conv_proj, dyn.ptr, rows) orelse return null;
    try fs.goRmsDynConv(o.l.r, ca, .{
        .x = prev_x.ptr,
        .dyn = prev_dyn.ptr,
        .base = prev_base,
        .res = if (res) |v| v.ptr else 0,
        .norm_w = norm_w,
        .h_out = if (h_out) |v| v.ptr else 0,
        .flags = o.l.exl3.flags,
        .eps = eps,
    }, base, xin.ptr, group, block_rows, o.stream);
    return dyn;
}

/// Fused RMSNorm(res -> x_out) + conv projection + dyn_conv(branch=0) -> xin in one launch (layer 0 entry).
pub fn rmsProjectDynConv(
    o: Ops,
    res: Tensor,
    norm_w: u64,
    x_out: Tensor,
    conv_proj: quant.Projection,
    base: u64,
    xin: Tensor,
    dyn_dst: ?Tensor,
    rows: usize,
    hidden: usize,
    group: usize,
    block_rows: usize,
    eps: f32,
) Error!?Tensor {
    const fs = if (o.l.affine.wmma12) |*f| f else return null;
    if (o.prefill or o.window or !o.fused()) return null;
    if (res.kind != .bf16 or x_out.kind != .bf16 or xin.kind != .bf16 or x_out.ptr % 16 != 0) return null;
    if (rows == 0 or rows > 16 or group == 0 or hidden == 0 or hidden > dyn_conv_rms_max_d or hidden % group != 0 or block_rows == 0) return null;
    const conv_groups = hidden / group;
    const blocks = 4 * (conv_groups / 16);
    if (conv_groups % 16 != 0 or rows > blocks or blocks > 32 or conv_proj.partial or conv_proj.k != hidden or conv_proj.n != 4 * conv_groups) return null;
    const dyn: Tensor = dyn_dst orelse .{ .ptr = try o.arena.take(rows * conv_proj.n * 2), .kind = .bf16 };
    const ca = mlxArg(x_out, conv_proj, dyn.ptr, rows) orelse return null;
    try fs.goRmsDynConv(o.l.r, ca, .{
        .x = 0,
        .dyn = 0,
        .base = 0,
        .res = res.ptr,
        .norm_w = norm_w,
        .h_out = 0,
        .flags = o.l.exl3.flags,
        .eps = eps,
    }, base, xin.ptr, group, block_rows, o.stream);
    return dyn;
}

fn mlxArg(x: Tensor, proj: quant.Projection, out_ptr: u64, rows: usize) ?@import("../launches/affine.zig").Arg {
    if (proj.partial or x.kind != .bf16 or x.ptr % 16 != 0) return null;
    const h = switch (proj.handle orelse return null) {
        .mlx => |m| m,
        .dense, .bf16 => return null,
    };
    if (h.tables == .f32 or h.words % 16 != 0 or !aw12.takes(rows, proj.k, h.bits, h.group, true)) return null;
    const kind: c_int = if (h.packed_w12) 3 else switch (h.tables) {
        .f32 => 0,
        .bf16 => 1,
        .f16 => 2,
    };
    return .{
        .x = x.ptr,
        .words = h.words,
        .scale = .{ .p = h.scale, .kind = kind },
        .bias = .{ .p = h.bias, .kind = kind },
        .out = 0,
        .out16 = out_ptr,
        .m = @intCast(rows),
        .n = @intCast(proj.n),
        .k = @intCast(proj.k),
        .bits = @intCast(h.bits),
        .group = @intCast(h.group),
        .fp16 = 0,
    };
}
