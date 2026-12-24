//! Prefill prepack and fused HC dense operations for EXL3-INT8 (mul24).
const std = @import("std");
const t = @import("types.zig");
const quant = @import("core").quant;
const pre = @import("../launches/exl3_prefill.zig");
const fus = @import("../launches/exl3_fused.zig");
const w4a8 = @import("../launches/exl3_w4a8.zig");
const ptw1 = @import("../launches/exl3_w4a8_ptw1.zig");
const m24 = @import("../launches/exl3_mul24.zig");
const HcLayout = @import("exl3_int8.zig").HcLayout;
const Ops = @import("ops.zig").Ops;
const storedM24 = @import("exl3_mul24.zig").storedM24;
const Error = t.Error;
const Tensor = t.Tensor;
const Projection = quant.Projection;
const Matrix = quant.exl3.Matrix;

pub const prepack_min_rows: usize = 512;

/// Prepacks 1..4 mul24 mats (possibly mixed K2 in {6, 8, 12}) into N-block-major signed int8 B fragments.
pub fn prepackI8Mats(o: Ops, hs: []const Matrix, mats: []w4a8.DenseMat, k: usize) Error!bool {
    if (k % 64 != 0 or hs.len == 0 or hs.len > m24.max_group) return false;
    for (hs, mats[0..hs.len]) |h, mat| {
        if (m24.widthIdx(h.halves) == null or @rem(mat.n, 128) != 0) return false;
    }
    const mark = o.arena.mark();
    var qs: [m24.max_group]u64 = @splat(0);
    for (mats[0..hs.len], 0..) |mat, idx| {
        const n: usize = @intCast(mat.n);
        qs[idx] = o.arena.take(k * n) catch {
            o.arena.release(mark);
            return false;
        };
    }
    inline for (m24.widths) |w_k2| {
        var p_args: ptw1.PrepackGroupArgs = .{
            .t = @splat(0),
            .q = @splat(0),
            .stride_k = @splat(0),
            .n_nb = @splat(0),
            .n_k32 = @intCast(k / 32),
            .count = 0,
        };
        var cnt: usize = 0;
        for (hs, mats[0..hs.len], 0..) |h, *mat, idx| {
            if (h.halves != w_k2) continue;
            const n: usize = @intCast(mat.n);
            const st = storedM24(h, k, n);
            p_args.t[cnt] = st.words;
            p_args.q[cnt] = qs[idx];
            p_args.stride_k[cnt] = @intCast(st.stride_k);
            p_args.n_nb[cnt] = @intCast(n / 128);
            cnt += 1;
            mat.t = qs[idx];
            mat.stride_k = 1024;
            mat.stride_nb = @intCast((k / 32) * 1024);
        }
        if (cnt > 0) {
            p_args.count = @intCast(cnt);
            try m24.prepackNbGroup(o.l, w_k2, p_args, o.stream);
        }
    }
    return true;
}

/// Prepacks 1..4 mul24 mats (possibly mixed K2 in {6, 8, 12}) into N-block-major exact f16x8 B fragments for ptw1 F16 wide.
pub fn prepackF16Mats(o: Ops, hs: []const Matrix, mats: []pre.DenseMat, k: usize) Error!bool {
    if (k % 32 != 0 or hs.len == 0 or hs.len > m24.max_group) return false;
    for (hs, mats[0..hs.len]) |h, mat| {
        if (m24.widthIdx(h.halves) == null or @rem(mat.n, 128) != 0) return false;
    }
    const mark = o.arena.mark();
    var bs: [m24.max_group]u64 = @splat(0);
    for (mats[0..hs.len], 0..) |mat, idx| {
        const n: usize = @intCast(mat.n);
        bs[idx] = o.arena.take(k * n * 2) catch {
            o.arena.release(mark);
            return false;
        };
    }
    inline for (m24.widths) |w_k2| {
        var p_args: ptw1.PrepackF16GroupArgs = .{
            .t = @splat(0),
            .b = @splat(0),
            .stride_k = @splat(0),
            .n_nb = @splat(0),
            .n_k16 = @intCast(k / 16),
            .count = 0,
        };
        var cnt: usize = 0;
        for (hs, mats[0..hs.len], 0..) |h, *mat, idx| {
            if (h.halves != w_k2) continue;
            const n: usize = @intCast(mat.n);
            const st = storedM24(h, k, n);
            p_args.t[cnt] = st.words;
            p_args.b[cnt] = bs[idx];
            p_args.stride_k[cnt] = @intCast(st.stride_k);
            p_args.n_nb[cnt] = @intCast(n / 128);
            cnt += 1;
            mat.t = bs[idx];
        }
        if (cnt > 0) {
            p_args.count = @intCast(cnt);
            try m24.prepackF16NbGroup(o.l, w_k2, p_args, o.stream);
        }
    }
    return true;
}

/// Grouped mul24 FP16 prefill consuming pre-rotated `xh` from `hcUpMixRot` (supports mixed K2=8/12 via F16 prepack).
pub fn denseGroupPreRotatedF16(o: Ops, ps: []const Projection, xh: []const u64, m: usize, outs: []Tensor) Error!void {
    if (ps.len == 0 or ps.len > m24.max_group or ps.len != xh.len or outs.len < ps.len) return error.BadShape;
    const h0 = ps[0].exl3 orelse return error.BadShape;
    const k: usize = ps[0].k;
    var hs: [m24.max_group]Matrix = undefined;
    var mats: [pre.max_group]pre.DenseMat = @splat(std.mem.zeroes(pre.DenseMat));
    for (ps, 0..) |pr, idx| {
        const h = pr.exl3 orelse return error.BadShape;
        if (!h.mul24 or h.experts != 1 or pr.partial or pr.k != k) return error.BadShape;
        const out: Tensor = .{ .ptr = try o.arena.take(m * pr.n * 2), .kind = .bf16 };
        outs[idx] = out;
        hs[idx] = h;
        const st = storedM24(h, pr.k, pr.n);
        mats[idx] = .{
            .xh = xh[idx],
            .t = st.words,
            .stride_k = @intCast(st.stride_k),
            .stride_nb = @intCast(st.stride_nb),
            .svh = h.svh,
            .y = out.ptr,
            .y_kind = 2,
            .n = @intCast(pr.n),
        };
    }
    const mark = o.arena.mark();
    defer o.arena.release(mark);
    if (m >= prepack_min_rows and try prepackF16Mats(o, hs[0..ps.len], mats[0..ps.len], k)) {
        _ = try ptw1.f16DenseGroupWideSubMs(o.l, h0.halves, .{
            .mats = mats,
            .count = @intCast(ps.len),
            .m = @intCast(m),
            .k = @intCast(k),
            .m0 = 0,
            .m_count = @intCast(m),
            .nb0 = 0,
        }, o.stream);
        return;
    }
    for (ps, 0..) |pr, idx| {
        const h = hs[idx];
        const st = storedM24(h, pr.k, pr.n);
        try m24.denseF16SubMs(o.l, h.halves, .{
            .xh = xh[idx],
            .t = st.words,
            .stride_k = @intCast(st.stride_k),
            .stride_nb = @intCast(st.stride_nb),
            .svh = h.svh,
            .y = outs[idx].ptr,
            .y_kind = 2,
            .m = @intCast(m),
            .k = @intCast(k),
            .n = @intCast(pr.n),
            .m0 = 0,
            .m_count = @intCast(m),
            .nb0 = 0,
        }, o.stream);
    }
}

/// Fused mul24 INT8 dense GEMM with 4-stream HC write + deterministic `part_sq` epilogue (prepacked 256x256x64 wide).
pub fn denseHcI8(
    o: Ops,
    xq: u64,
    x_scale: u64,
    x_sum: u64,
    proj: Projection,
    m: usize,
    h_buf: u64,
    inject: u64,
    part_sq: u64,
    act_kind: t.Kind,
    streams: usize,
    hc_layout: HcLayout,
) Error!void {
    const h = proj.exl3 orelse return error.BadShape;
    if (m == 0 or h.experts != 1 or proj.partial or act_kind == .f32) return error.BadShape;
    const mark = o.arena.mark();
    defer o.arena.release(mark);
    var mat = [1]w4a8.DenseMat{.{ .xq = 0, .x_scale = 0, .x_sum = 0, .t = 0, .stride_k = 0, .stride_nb = 0, .svh = 0, .y = 0, .y_kind = 0, .n = @intCast(proj.n) }};
    if (!try prepackI8Mats(o, &.{h}, &mat, proj.k)) return error.BadShape;
    try m24.denseHcWideSubMs(o.l, h.halves, .{
        .xq = xq,
        .x_scale = x_scale,
        .x_sum = x_sum,
        .t = mat[0].t,
        .stride_k = mat[0].stride_k,
        .stride_nb = mat[0].stride_nb,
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
    }, o.stream);
}

/// Fused mul24 exact FP16 dense GEMM with 4-stream HC write + `part_sq` epilogue (prepacked F16 + ptw1 denseFusedWide).
pub fn denseHcF16(
    o: Ops,
    xh: u64,
    proj: Projection,
    m: usize,
    h_buf: u64,
    inject: u64,
    part_sq: u64,
    act_kind: t.Kind,
    streams: usize,
    hc_layout: HcLayout,
) Error!void {
    const h = proj.exl3 orelse return error.BadShape;
    if (m == 0 or h.experts != 1 or proj.partial or act_kind == .f32) return error.BadShape;
    const mark = o.arena.mark();
    defer o.arena.release(mark);
    const tr = storedM24(h, proj.k, proj.n);
    var mat = [1]pre.DenseMat{.{ .xh = xh, .t = tr.words, .stride_k = @intCast(tr.stride_k), .stride_nb = @intCast(tr.stride_nb), .svh = h.svh, .y = 0, .y_kind = 2, .n = @intCast(proj.n) }};
    if (!try prepackF16Mats(o, &.{h}, &mat, proj.k)) return error.BadShape;
    _ = try ptw1.denseFusedWideSubMs(o.l, .{
        .xh = xh,
        .t = mat[0].t,
        .stride_k = @intCast(tr.stride_k),
        .stride_nb = @intCast(tr.stride_nb),
        .svh = h.svh,
        .rinv = 0,
        .out = h_buf,
        .aux = inject,
        .row_gate = 0,
        .part_sq = part_sq,
        .kind = @backingInt(act_kind),
        .epi_mode = @backingInt(fus.EpiMode.hc_write),
        .streams = @intCast(streams),
        .gate_stride = 1,
        .gate_off = 0,
        .m = @intCast(m),
        .k = @intCast(proj.k),
        .n = @intCast(proj.n),
        .m0 = 0,
        .m_count = @intCast(m),
        .nb0 = 0,
        .h_row_stride = @intCast(hc_layout.row_stride),
        .h_stream_stride = @intCast(hc_layout.stream_stride),
    }, o.stream);
}
