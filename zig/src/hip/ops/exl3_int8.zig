//! EXL3 W4A8 INT8 prefill projections (exl3_int8 adapter): single, grouped, and fused HC-write dense paths.
const t = @import("types.zig");
const quant = @import("core").quant;
const launch = @import("../launches/exl3.zig");
const w4a8 = @import("../launches/exl3_w4a8.zig");
const ptw1 = @import("../launches/exl3_w4a8_ptw1.zig");
const Ops = @import("ops.zig").Ops;
const Error = t.Error;
const Tensor = t.Tensor;
const Projection = quant.Projection;
const Matrix = quant.exl3.Matrix;
const exl3_ops = @import("exl3.zig");
const w4a8_min_rows = exl3_ops.w4a8_min_rows;
const storedMatrix = exl3_ops.storedMatrix;
const f1 = @import("exl3_f1.zig");

/// Rows from which a dense prompt GEMM decodes its trellis once into an int8 scratch instead of per 256-row tile.
pub const prepack_min_rows: usize = 512;

/// A GEMM's B: an arena int8 copy from `prepack_min_rows` rows when the arena has room, else the stored trellis.
const B = struct { t: u64, stride_k: i64, stride_nb: i64, pre: bool };

fn weights(o: Ops, h: Matrix, k: usize, n: usize, m: usize) Error!B {
    const st = storedMatrix(h, k, n);
    const stored: B = .{ .t = st.words, .stride_k = @intCast(st.stride_k), .stride_nb = @intCast(st.stride_nb), .pre = false };
    if (m < prepack_min_rows or n % 128 != 0 or k % 64 != 0) return stored;
    const q = o.arena.take(k * n) catch return stored;
    try ptw1.prepack(o.l, h.halves, h.trellis, q, k, n, o.stream);
    if (h.packed_nb) {
        const sk: i64 = 8 * 64;
        return .{ .t = q, .stride_k = sk, .stride_nb = @as(i64, @intCast(k / 16)) * sk, .pre = true };
    }
    const pst = ptw1.prepackedStrides(n);
    return .{ .t = q, .stride_k = pst.stride_k, .stride_nb = pst.stride_nb, .pre = true };
}

/// Prepacks `hs` (1..4 mats, same K and width) in one N-block-major launch when eligible and arena has room.
fn prepackNbMats(o: Ops, halves: u32, hs: []const Matrix, mats: []w4a8.DenseMat, k: usize, m: usize) Error!bool {
    if (m < prepack_min_rows or k % 64 != 0 or hs.len == 0 or hs.len > ptw1.max_group) return false;
    for (mats[0..hs.len]) |mat| if (@rem(mat.n, 128) != 0) return false;
    const mark = o.arena.mark();
    var p_args: ptw1.PrepackGroupArgs = .{
        .t = @splat(0),
        .q = @splat(0),
        .stride_k = @splat(0),
        .n_nb = @splat(0),
        .n_k32 = @intCast(k / 32),
        .count = @intCast(hs.len),
    };
    for (hs, mats[0..hs.len], 0..) |h, *mat, idx| {
        const n: usize = @intCast(mat.n);
        const q = o.arena.take(k * n) catch {
            o.arena.release(mark);
            return false;
        };
        const st = storedMatrix(h, k, n);
        p_args.t[idx] = st.words;
        p_args.q[idx] = q;
        p_args.stride_k[idx] = @intCast(st.stride_k);
        p_args.n_nb[idx] = @intCast(n / 128);
        mat.t = q;
        mat.stride_k = 1024;
        mat.stride_nb = @intCast((k / 32) * 1024);
    }
    try ptw1.prepackNbGroup(o.l, halves, p_args, o.stream);
    return true;
}

/// The ptw1 grouped dense launch on `grp` (stored trellis mats of `hs`), on wide N-block-major prepacked B when fit.
pub fn denseGroup(o: Ops, halves: u32, grp: w4a8.DenseGroupArgs, hs: []const Matrix) Error!void {
    var g = grp;
    if (try prepackNbMats(o, halves, hs, g.mats[0..hs.len], @intCast(grp.k), @intCast(grp.m_count))) {
        _ = try ptw1.denseGroupWideSubMs(o.l, halves, g, o.stream);
        return;
    }
    _ = try ptw1.denseGroupSubMs(o.l, halves, false, grp, o.stream);
}

/// The ptw1 dense launch on `args` (stored trellis of `h`), on wide N-block-major prepacked B from `prepack_min_rows`.
pub fn dense(o: Ops, halves: u32, args: w4a8.DenseArgs, h: Matrix) Error!void {
    var a = args;
    var mats = [1]w4a8.DenseMat{a.mat};
    if (try prepackNbMats(o, halves, &.{h}, &mats, @intCast(args.k), @intCast(args.m_count))) {
        a.mat = mats[0];
        _ = try ptw1.denseWideSubMs(o.l, halves, a, o.stream);
        return;
    }
    _ = try ptw1.denseSubMs(o.l, halves, false, args, o.stream);
}

/// Opt-in W4A8 INT8 dense EXL3 prefill projection (uses EXL3's existing Hadamard rotation, off by default).
pub fn project(o: Ops, x: Tensor, proj: Projection, h: Matrix, m: usize, f32_out: bool) Error!Tensor {
    const k: usize = proj.k;
    const n: usize = proj.n;
    const kind: t.Kind = if (f32_out or x.kind != .bf16) .f32 else .bf16;
    const out: Tensor = .{ .ptr = try o.arena.take(m * n * kind.size()), .kind = kind };
    {
        const mark = o.arena.mark();
        defer o.arena.release(mark);
        const xq = try o.arena.take(m * k);
        const xsc = try o.arena.of(f32, m);
        const xsm = try o.arena.of(f32, m);
        _ = try w4a8.rotInGroupSubMs(o.l, .{
            .x = x.ptr,
            .x_kind = @backingInt(x.kind),
            .suh = .{ h.suh, 0, 0, 0 },
            .xq = .{ xq, 0, 0, 0 },
            .x_scale = .{ xsc, 0, 0, 0 },
            .x_sum = .{ xsm, 0, 0, 0 },
            .count = 1,
            .m = @intCast(m),
            .k = @intCast(k),
            .m0 = 0,
        }, o.stream);
        const st = storedMatrix(h, k, n);
        try dense(o, h.halves, .{
            .mat = .{
                .xq = xq,
                .x_scale = xsc,
                .x_sum = xsm,
                .t = st.words,
                .stride_k = @intCast(st.stride_k),
                .stride_nb = @intCast(st.stride_nb),
                .svh = h.svh,
                .y = out.ptr,
                .y_kind = @backingInt(kind),
                .n = @intCast(n),
            },
            .m = @intCast(m),
            .k = @intCast(k),
            .m0 = 0,
            .m_count = @intCast(m),
            .nb0 = 0,
        }, h);
    }
    if (f32_out or kind == x.kind or x.kind == .f32) return out;
    const narrow: Tensor = .{ .ptr = try o.arena.take(m * n * 2), .kind = x.kind };
    try o.cast(out, narrow, m * n);
    return narrow;
}

/// Up to 4 same-width EXL3 dense projections in one W4A8 INT8 grouped launch during prefill; false when off/unfit.
pub fn projectGroup(o: Ops, x: Tensor, ps: []const Projection, m: usize, outs: []Tensor) Error!bool {
    if (!o.dense_int8 or !o.l.exl3_adapter.denseInt8()) return false;
    return projectGroupDirect(o, x, ps, m, outs);
}

/// Direct W4A8 INT8 grouped dense prefill launch (exl3_int8=on and hybrid exl3_fp8 GDN in_proj).
pub fn projectGroupDirect(o: Ops, x: Tensor, ps: []const Projection, m: usize, outs: []Tensor) Error!bool {
    if (!o.prefill or o.window or m < w4a8_min_rows) return false;
    if (ps.len < 2 or ps.len > w4a8.max_group or x.kind != .bf16) return false;
    const h0 = ps[0].exl3 orelse return false;
    const k: usize = ps[0].k;
    if (launch.widthIndex(h0.halves) == null) return false;
    for (ps) |pr| {
        const h = pr.exl3 orelse return false;
        if (h.experts != 1 or pr.partial or pr.k != k or h.halves != h0.halves) return false;
        if (!launch.fits(m, pr.k, pr.n)) return false;
    }
    for (ps, outs[0..ps.len]) |pr, *out| {
        out.* = .{ .ptr = try o.arena.take(m * pr.n * 2), .kind = .bf16 };
    }
    const mark = o.arena.mark();
    defer o.arena.release(mark);
    var rot: w4a8.RotGroupArgs = .{
        .x = x.ptr,
        .x_kind = 2,
        .suh = @splat(0),
        .xq = @splat(0),
        .x_scale = @splat(0),
        .x_sum = @splat(0),
        .count = @intCast(ps.len),
        .m = @intCast(m),
        .k = @intCast(k),
        .m0 = 0,
    };
    var grp: w4a8.DenseGroupArgs = .{
        .mats = undefined,
        .count = @intCast(ps.len),
        .m = @intCast(m),
        .k = @intCast(k),
        .m0 = 0,
        .m_count = @intCast(m),
        .nb0 = 0,
    };
    var hs: [w4a8.max_group]Matrix = undefined;
    for (ps, 0..) |pr, idx| {
        const h = pr.exl3.?;
        const xq = try o.arena.take(m * k);
        const xsc = try o.arena.of(f32, m);
        const xsm = try o.arena.of(f32, m);
        rot.suh[idx] = h.suh;
        rot.xq[idx] = xq;
        rot.x_scale[idx] = xsc;
        rot.x_sum[idx] = xsm;
        hs[idx] = h;
        const st = storedMatrix(h, k, pr.n);
        grp.mats[idx] = .{
            .xq = xq,
            .x_scale = xsc,
            .x_sum = xsm,
            .t = st.words,
            .stride_k = @intCast(st.stride_k),
            .stride_nb = @intCast(st.stride_nb),
            .svh = h.svh,
            .y = outs[idx].ptr,
            .y_kind = 2,
            .n = @intCast(pr.n),
        };
    }
    _ = try w4a8.rotInGroupSubMs(o.l, rot, o.stream);
    try denseGroup(o, h0.halves, grp, hs[0..ps.len]);
    return true;
}

/// Optional planar padded stream strides in elements of `h` (`0` = default `[M, S, H]` layout).
pub const HcLayout = struct {
    row_stride: usize = 0,
    stream_stride: usize = 0,

    pub fn isPlanar(self: HcLayout) bool {
        return self.row_stride != 0;
    }

    pub fn rowStride(self: HcLayout, streams: usize, hidden: usize) usize {
        return if (self.row_stride != 0) self.row_stride else streams * hidden;
    }

    pub fn streamStride(self: HcLayout, hidden: usize) usize {
        return if (self.stream_stride != 0) self.stream_stride else hidden;
    }
};

/// Fused EXL3 W4A8 INT8 dense GEMM with 4-stream HC write + deterministic `part_sq` epilogue.
pub fn denseHc(o: Ops, xq: u64, x_scale: u64, x_sum: u64, proj: Projection, m: usize, h_buf: u64, inject: u64, part_sq: u64, act_kind: t.Kind, streams: usize, hc_layout: HcLayout) Error!void {
    const h = proj.exl3 orelse return error.BadShape;
    if (m == 0 or h.experts != 1 or proj.partial or act_kind == .f32) return error.BadShape;
    const mark = o.arena.mark();
    defer o.arena.release(mark);
    var mats = [1]w4a8.DenseMat{.{ .xq = 0, .x_scale = 0, .x_sum = 0, .t = 0, .stride_k = 0, .stride_nb = 0, .svh = 0, .y = 0, .y_kind = 0, .n = @intCast(proj.n) }};
    const wide = try prepackNbMats(o, h.halves, &.{h}, &mats, proj.k, m);
    const b: B = if (wide) .{ .t = mats[0].t, .stride_k = mats[0].stride_k, .stride_nb = mats[0].stride_nb, .pre = true } else if (f1.usable(o.prefill, o.window, m, h.int8_pre, proj.k, proj.n)) blk: {
        // F1: the load-time uint8 copy for 17..511 prefill rows (dense_hc pre); decode and verify never get here
        const st = f1.strides(h.packed_nb, proj.k, proj.n);
        f1.recordHit();
        break :blk .{ .t = h.int8_pre, .stride_k = st.stride_k, .stride_nb = st.stride_nb, .pre = true };
    } else try weights(o, h, proj.k, proj.n, m);
    const args: ptw1.DenseHcArgs = .{
        .xq = xq,
        .x_scale = x_scale,
        .x_sum = x_sum,
        .t = b.t,
        .stride_k = b.stride_k,
        .stride_nb = b.stride_nb,
        .svh = h.svh,
        .h = h_buf,
        .inject = inject,
        .part_sq = part_sq,
        .kind = @backingInt(act_kind),
        .streams = @intCast(streams),
        .m = @intCast(m),
        .k = @intCast(proj.k),
        .n = @intCast(proj.n),
        .m0 = 0,
        .m_count = @intCast(m),
        .nb0 = 0,
        .h_row_stride = @intCast(hc_layout.row_stride),
        .h_stream_stride = @intCast(hc_layout.stream_stride),
    };
    _ = if (wide) try ptw1.denseHcWideSubMs(o.l, args, o.stream) else try ptw1.denseHcSubMs(o.l, h.halves, b.pre, args, o.stream);
}
