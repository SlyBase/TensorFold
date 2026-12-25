//! EXL3 products: trellis projections (FP16 WMMA, W4A8/FP8 prefill, low-M decode, scalar), routed stacks, fp16 plain.
const std = @import("std");
const t = @import("types.zig");
const quant = @import("core").quant;
const launch = @import("../launches/exl3.zig");
const pre = @import("../launches/exl3_prefill.zig");
const fus = @import("../launches/exl3_fused.zig");
const w4a8 = @import("../launches/exl3_w4a8.zig");
const ptw1 = @import("../launches/exl3_w4a8_ptw1.zig");
const int8 = @import("exl3_int8.zig");
const fp8 = @import("../launches/exl3_fp8.zig");
const dec = @import("exl3_decode.zig");
pub const mul24 = @import("exl3_mul24.zig");
const Ops = @import("ops.zig").Ops;
const Error = t.Error;
const Tensor = t.Tensor;
const Projection = quant.Projection;
const Matrix = quant.exl3.Matrix;

/// Minimum prefill row count where WMMA prefill tiles beat the scalar decode path.
pub const prefill_wmma_min_rows: usize = 16;

/// Rows the low-M decode kernels take at most (a shared round within it rounds each row as a lone one does).
pub const decode_max_rows: usize = dec.max_rows;

/// Minimum prompt rows to dispatch opt-in W4A8 INT8 dense prefill kernels.
pub const w4a8_min_rows: usize = 16;

pub fn storedMatrix(h: Matrix, k: usize, n: usize) launch.Trellis {
    if (h.packed_nb) {
        const sk: usize = 8 * 4 * @as(usize, h.halves);
        return .{ .words = h.trellis, .halves = h.halves, .stride_k = sk, .stride_nb = (k / 16) * sk };
    }
    return launch.stored(h.trellis, h.halves, n);
}

fn denseMatOf(xh: u64, proj: Projection, h: Matrix, y: Tensor) pre.DenseMat {
    const tr = storedMatrix(h, proj.k, proj.n);
    return .{
        .xh = xh,
        .t = tr.words,
        .stride_k = @intCast(tr.stride_k),
        .stride_nb = @intCast(tr.stride_nb),
        .svh = h.svh,
        .y = y.ptr,
        .y_kind = @backingInt(y.kind),
        .n = @intCast(proj.n),
    };
}

fn fp8MatOf(xh_fp8: u64, xa_blk: u64, proj: Projection, h: Matrix, y: Tensor) fp8.DenseMat {
    const tr = storedMatrix(h, proj.k, proj.n);
    return .{
        .xh_fp8 = xh_fp8,
        .xa_blk = xa_blk,
        .t = tr.words,
        .stride_k = @intCast(tr.stride_k),
        .stride_nb = @intCast(tr.stride_nb),
        .svh = h.svh,
        .y = y.ptr,
        .y_kind = @backingInt(y.kind),
        .n = @intCast(proj.n),
    };
}

pub fn useFp8Group(o: Ops, k: usize) bool {
    return o.prefill and !o.window and o.l.exl3_prefill_on and o.l.exl3_fp8_adapter.denseFp8() and k % 128 == 0;
}

pub fn useFp8Out(o: Ops, k: usize) bool {
    return o.prefill and !o.window and o.l.exl3_prefill_on and o.l.exl3_fp8_adapter.denseFp8() and k % 128 == 0;
}

/// GDN in_proj wins on W4A8 INT8 (faster without hc_up rot_in and 3.5x lower rel_l2 than FP8 on recurrent inputs).
pub fn useGdnInW4A8(o: Ops, k: usize) bool {
    return o.prefill and !o.window and o.l.exl3_prefill_on and o.l.exl3_fp8_adapter.denseFp8() and k % 128 == 0;
}

/// Full fused W4A8 INT8 dense prefill path (`exl3_int8=on`, gfx1201, K % 128 == 0).
pub fn useW4A8Dense(o: Ops, k: usize) bool {
    return o.prefill and !o.window and o.l.exl3_prefill_on and o.dense_int8 and o.l.exl3_adapter.denseInt8() and k % 128 == 0;
}

fn useFp8Standalone(o: Ops, k: usize, n: usize) bool {
    // Keep wide vocab output heads (e.g. lm_head, N=248320) exact FP16 even during multi-row logit dumps.
    return o.prefill and !o.window and o.l.exl3_prefill_on and o.l.exl3_fp8_adapter.allDenseFp8() and k % 128 == 0 and n <= 65536;
}

/// matmul(x, proj) on a trellis matrix: mul24, W4A8/FP8 when bound, FP16 WMMA prefill, low-M decode, else scalar.
pub fn project(o: Ops, x: Tensor, proj: Projection, h: Matrix, m: usize, f32_out: bool) Error!Tensor {
    if (m == 0 or h.experts != 1 or proj.partial) return error.BadShape;
    if (h.mul24) return mul24.project(o, x, proj, h, m, f32_out);
    if (o.dense_int8 and o.l.exl3_adapter.denseInt8() and o.prefill and !o.window and m >= w4a8_min_rows and proj.n <= 65536 and
        launch.widthIndex(h.halves) != null and launch.fits(m, proj.k, proj.n))
    {
        return int8.project(o, x, proj, h, m, f32_out);
    }
    if (wmma(o, proj, m) and useFp8Standalone(o, proj.k, proj.n)) return projectFp8(o, x, proj, h, m, f32_out);
    if (!wmma(o, proj, m) and dec.takes(o, h, m)) return dec.project(o, x, proj, h, m, f32_out);
    const xh = try o.arena.take(m * proj.k * 2);
    if (wmma(o, proj, m)) {
        try pre.rotInGroup(o.l, .{
            .x = x.ptr,
            .x_kind = @backingInt(x.kind),
            .suh = .{ h.suh, 0, 0, 0 },
            .xh = .{ xh, 0, 0, 0 },
            .count = 1,
            .m = @intCast(m),
            .k = @intCast(proj.k),
            .m0 = 0,
        }, m, o.stream);
    } else try launch.rotIn(o.l, x.ptr, @backingInt(x.kind), h.suh, xh, m, proj.k, o.stream);
    return projectRotated(o, xh, x.kind, proj, h, m, f32_out);
}

fn wmma(o: Ops, proj: Projection, m: usize) bool {
    return o.prefill and !o.window and o.l.exl3_prefill_on and o.fused() and m >= prefill_wmma_min_rows and launch.fits(m, proj.k, proj.n);
}

fn projectFp8(o: Ops, x: Tensor, proj: Projection, h: Matrix, m: usize, f32_out: bool) Error!Tensor {
    const k: usize = proj.k;
    const n: usize = proj.n;
    const kind: t.Kind = if (f32_out or x.kind != .bf16) .f32 else .bf16;
    const out: Tensor = .{ .ptr = try o.arena.take(m * n * kind.size()), .kind = kind };
    const xh8 = try o.arena.take(m * k);
    const xa = try o.arena.of(f32, m * (k / 128));
    try fp8.rotInGroup(o.l, .{
        .x = x.ptr,
        .x_kind = @backingInt(x.kind),
        .suh = .{ h.suh, 0, 0, 0 },
        .xh_fp8 = .{ xh8, 0, 0, 0 },
        .xa_blk = .{ xa, 0, 0, 0 },
        .count = 1,
        .m = @intCast(m),
        .k = @intCast(k),
        .m0 = 0,
    }, m, o.stream);
    _ = try fp8.denseSubMs(o.l, h.halves, .{
        .mat = fp8MatOf(xh8, xa, proj, h, out),
        .m = @intCast(m),
        .k = @intCast(k),
        .m0 = 0,
        .m_count = @intCast(m),
        .nb0 = 0,
    }, o.stream);
    if (f32_out or kind == x.kind or x.kind == .f32) return out;
    const narrow: Tensor = .{ .ptr = try o.arena.take(m * n * 2), .kind = x.kind };
    try o.cast(out, narrow, m * n);
    return narrow;
}

/// Trellis linear on an already-rotated fp16 input `xh` [m, k] (skips `rotIn` when a producer fused it).
pub fn projectRotated(o: Ops, xh: u64, x_kind: t.Kind, proj: Projection, h: Matrix, m: usize, f32_out: bool) Error!Tensor {
    if (m == 0 or h.experts != 1 or proj.partial) return error.BadShape;
    if (h.mul24) return mul24.projectRotated(o, xh, x_kind, proj, h, m, f32_out);
    const k: usize = proj.k;
    const n: usize = proj.n;
    const kind: t.Kind = if (f32_out or x_kind != .bf16) .f32 else .bf16;
    const out: Tensor = .{ .ptr = try o.arena.take(m * n * kind.size()), .kind = kind };
    if (wmma(o, proj, m)) {
        _ = try pre.denseSubMs(o.l, h.halves, .{
            .mat = denseMatOf(xh, proj, h, out),
            .m = @intCast(m),
            .k = @intCast(k),
            .m0 = 0,
            .m_count = @intCast(m),
            .nb0 = 0,
        }, o.stream);
    } else try launch.linear(o.l, xh, storedMatrix(h, k, n), h.svh, out.ptr, @backingInt(kind), m, k, n, o.stream);
    if (f32_out or kind == x_kind or x_kind == .f32) return out;
    const narrow: Tensor = .{ .ptr = try o.arena.take(m * n * 2), .kind = x_kind };
    try o.cast(out, narrow, m * n);
    return narrow;
}

/// Direct W4A8 INT8 grouped dense prefill launch (used by both exl3_int8=on and hybrid exl3_fp8=dense|on GDN in_proj).
pub fn projectGroupW4A8Direct(o: Ops, x: Tensor, ps: []const Projection, m: usize, outs: []Tensor) Error!bool {
    if (ps.len > 0) if (ps[0].exl3) |h0| if (h0.mul24) return mul24.projectGroup(o, x, ps, m, outs);
    return int8.projectGroupDirect(o, x, ps, m, outs);
}
/// Fused EXL3 W4A8 INT8 dense GEMM with 4-stream HC write + deterministic `part_sq` epilogue.
pub const HcLayout = int8.HcLayout;
pub fn denseHcW4A8(o: Ops, xq: u64, x_scale: u64, x_sum: u64, proj: Projection, m: usize, h_buf: u64, inject: u64, part_sq: u64, act_kind: t.Kind, streams: usize, hc_layout: HcLayout) Error!void {
    if (proj.exl3) |h| if (h.mul24) return mul24.denseHcI8(o, xq, x_scale, x_sum, proj, m, h_buf, inject, part_sq, act_kind, streams, hc_layout);
    return int8.denseHc(o, xq, x_scale, x_sum, proj, m, h_buf, inject, part_sq, act_kind, streams, hc_layout);
}
/// Fused M=1 GDN gnorm_out + rot_in + Split-K EXL3 out_proj.
pub const denseGnormOutM1 = dec.denseGnormOutM1;
pub const denseGnormOutM16 = dec.denseGnormOutM16;
pub const projectGroupGdn = dec.projectGroupGdn;
/// Single narrow EXL3 M=1 projection using caller-chosen Last-Split arrival flags.
pub const projectM1WithFlags = dec.projectM1WithFlags;
pub const projectGroupGdnAnchor = @import("exl3_gdn_anchor.zig").projectGroupGdnAnchor;

/// Up to 4 same-width EXL3 dense projections sharing `x`: grouped prefill (FP16, W4A8 or FP8), else grouped decode.
pub fn projectGroup(o: Ops, x: Tensor, ps: []const Projection, m: usize, outs: []Tensor) Error!bool {
    if (ps.len > 0) if (ps[0].exl3) |h0| if (h0.mul24) return mul24.projectGroup(o, x, ps, m, outs);
    if (try int8.projectGroup(o, x, ps, m, outs)) return true;
    if (!o.prefill or o.window or !o.l.exl3_prefill_on or !o.fused() or m < prefill_wmma_min_rows or ps.len < 2 or ps.len > pre.max_group or x.kind != .bf16)
        return dec.projectGroup(o, x, ps, m, outs);
    const h0 = ps[0].exl3 orelse return false;
    const k: usize = ps[0].k;
    for (ps) |pr| {
        const h = pr.exl3 orelse return false;
        if (h.experts != 1 or pr.partial or pr.k != k or h.halves != h0.halves or !launch.fits(m, k, pr.n)) return false;
    }
    if (useFp8Standalone(o, k, ps[0].n)) {
        var suh: [fp8.max_group]u64 = @splat(0);
        var xh8: [fp8.max_group]u64 = @splat(0);
        var xa: [fp8.max_group]u64 = @splat(0);
        var mats: [fp8.max_group]fp8.DenseMat = @splat(std.mem.zeroes(fp8.DenseMat));
        for (ps, 0..) |pr, idx| {
            const h = pr.exl3.?;
            suh[idx] = h.suh;
            xh8[idx] = try o.arena.take(m * k);
            xa[idx] = try o.arena.of(f32, m * (k / 128));
            const out: Tensor = .{ .ptr = try o.arena.take(m * pr.n * 2), .kind = .bf16 };
            outs[idx] = out;
            mats[idx] = fp8MatOf(xh8[idx], xa[idx], pr, h, out);
        }
        try fp8.rotInGroup(o.l, .{
            .x = x.ptr,
            .x_kind = @backingInt(x.kind),
            .suh = suh,
            .xh_fp8 = xh8,
            .xa_blk = xa,
            .count = @intCast(ps.len),
            .m = @intCast(m),
            .k = @intCast(k),
            .m0 = 0,
        }, m, o.stream);
        _ = try fp8.denseGroupSubMs(o.l, h0.halves, .{
            .mats = mats,
            .count = @intCast(ps.len),
            .m = @intCast(m),
            .k = @intCast(k),
            .m0 = 0,
            .m_count = @intCast(m),
            .nb0 = 0,
        }, o.stream);
        return true;
    }
    var suh: [pre.max_group]u64 = @splat(0);
    var xh: [pre.max_group]u64 = @splat(0);
    for (ps, 0..) |pr, idx| {
        suh[idx] = pr.exl3.?.suh;
        xh[idx] = try o.arena.take(m * k * 2);
    }
    try pre.rotInGroup(o.l, .{
        .x = x.ptr,
        .x_kind = @backingInt(x.kind),
        .suh = suh,
        .xh = xh,
        .count = @intCast(ps.len),
        .m = @intCast(m),
        .k = @intCast(k),
        .m0 = 0,
    }, m, o.stream);
    try denseGroupPreRotated(o, ps, xh[0..ps.len], m, outs);
    return true;
}

/// Grouped EXL3 FP8 dense WMMA consuming pre-rotated FP8 `xh_fp8` + `xa_blk` directly from `hcUpMixRotFp8`.
pub fn denseGroupPreRotatedFp8(
    o: Ops,
    ps: []const Projection,
    xh_fp8: []const u64,
    xa_blk: []const u64,
    m: usize,
    outs: []Tensor,
) Error!void {
    if (ps.len == 0 or ps.len > fp8.max_group or ps.len != xh_fp8.len or ps.len != xa_blk.len or outs.len < ps.len)
        return error.BadShape;
    const h0 = ps[0].exl3 orelse return error.BadShape;
    const k: usize = ps[0].k;
    var mats: [fp8.max_group]fp8.DenseMat = @splat(std.mem.zeroes(fp8.DenseMat));
    for (ps, 0..) |pr, idx| {
        const h = pr.exl3 orelse return error.BadShape;
        if (h.experts != 1 or pr.partial or pr.k != k or h.halves != h0.halves) return error.BadShape;
        const out: Tensor = .{ .ptr = try o.arena.take(m * pr.n * 2), .kind = .bf16 };
        outs[idx] = out;
        mats[idx] = fp8MatOf(xh_fp8[idx], xa_blk[idx], pr, h, out);
    }
    _ = try fp8.denseGroupSubMs(o.l, h0.halves, .{
        .mats = mats,
        .count = @intCast(ps.len),
        .m = @intCast(m),
        .k = @intCast(k),
        .m0 = 0,
        .m_count = @intCast(m),
        .nb0 = 0,
    }, o.stream);
}

/// Grouped EXL3 FP16 dense WMMA over up to 4 projections whose `xh` buffers were pre-rotated by `hcUpMixRot`.
pub fn denseGroupPreRotated(o: Ops, ps: []const Projection, xh: []const u64, m: usize, outs: []Tensor) Error!void {
    if (ps.len == 0 or ps.len > pre.max_group or ps.len != xh.len or outs.len < ps.len) return error.BadShape;
    const h0 = ps[0].exl3 orelse return error.BadShape;
    if (h0.mul24) return mul24.denseGroupPreRotatedF16(o, ps, xh, m, outs);
    const k: usize = ps[0].k;
    var mats: [pre.max_group]pre.DenseMat = @splat(std.mem.zeroes(pre.DenseMat));
    for (ps, 0..) |pr, idx| {
        const h = pr.exl3 orelse return error.BadShape;
        if (h.experts != 1 or pr.partial or pr.k != k or h.halves != h0.halves) return error.BadShape;
        const out: Tensor = .{ .ptr = try o.arena.take(m * pr.n * 2), .kind = .bf16 };
        outs[idx] = out;
        mats[idx] = denseMatOf(xh[idx], pr, h, out);
    }
    if (o.l.exl3_prefill_on and m >= int8.prepack_min_rows and k % 32 == 0 and launch.widthIndex(h0.halves) != null) {
        const mark = o.arena.mark();
        var p_args: ptw1.PrepackF16GroupArgs = .{
            .t = @splat(0),
            .b = @splat(0),
            .stride_k = @splat(0),
            .n_nb = @splat(0),
            .n_k16 = @intCast(k / 16),
            .count = @intCast(ps.len),
        };
        var ok = true;
        var wide_mats = mats;
        for (ps, 0..) |pr, idx| {
            if (pr.n % 128 != 0) {
                ok = false;
                break;
            }
            const b = o.arena.take(k * pr.n * 2) catch {
                ok = false;
                break;
            };
            const h = pr.exl3.?;
            const st = storedMatrix(h, k, pr.n);
            p_args.t[idx] = st.words;
            p_args.b[idx] = b;
            p_args.stride_k[idx] = @intCast(st.stride_k);
            p_args.n_nb[idx] = @intCast(pr.n / 128);
            wide_mats[idx].t = b;
        }
        if (ok) {
            defer o.arena.release(mark);
            try ptw1.prepackF16NbGroup(o.l, h0.halves, p_args, o.stream);
            _ = try ptw1.f16DenseGroupWideSubMs(o.l, h0.halves, .{
                .mats = wide_mats,
                .count = @intCast(ps.len),
                .m = @intCast(m),
                .k = @intCast(k),
                .m0 = 0,
                .m_count = @intCast(m),
                .nb0 = 0,
            }, o.stream);
            return;
        }
        o.arena.release(mark);
    }
    _ = try pre.denseGroupSubMs(o.l, h0.halves, .{
        .mats = mats,
        .count = @intCast(ps.len),
        .m = @intCast(m),
        .k = @intCast(k),
        .m0 = 0,
        .m_count = @intCast(m),
        .nb0 = 0,
    }, o.stream);
}

/// Dispatches pre-rotated EXL3 grouped dense directly to FP8 when `xa_opt` is set, else exact FP16.
pub fn denseGroupPreRotatedMaybeFp8(
    o: Ops,
    ps: []const Projection,
    xh: []const u64,
    xa_opt: ?[4]u64,
    m: usize,
    outs: []Tensor,
) Error!void {
    if (xa_opt) |xa| return denseGroupPreRotatedFp8(o, ps, xh, xa[0..ps.len], m, outs);
    return denseGroupPreRotated(o, ps, xh, m, outs);
}

/// Fused EXL3 FP8 dense GEMM with 4-stream HC write consuming pre-quantized FP8 inputs directly.
pub fn denseFusedHcWriteFp8(
    o: Ops,
    xh_fp8: u64,
    xa_blk: u64,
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
    const tr = storedMatrix(h, proj.k, proj.n);
    _ = try fp8.denseFusedSubMs(o.l, h.halves, .{
        .xh_fp8 = xh_fp8,
        .xa_blk = xa_blk,
        .t = tr.words,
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

/// Fused EXL3 FP16 dense GEMM with 4-stream HC write + deterministic `part_sq` epilogue.
pub fn denseFusedHcWrite(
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
    if (h.mul24) return mul24.denseHcF16(o, xh, proj, m, h_buf, inject, part_sq, act_kind, streams, hc_layout);
    if (m == 0 or h.experts != 1 or proj.partial or act_kind == .f32) return error.BadShape;
    const tr = storedMatrix(h, proj.k, proj.n);
    const args: fus.DenseFusedArgs = .{
        .xh = xh,
        .t = tr.words,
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
    };
    if (o.l.exl3_prefill_on and m >= int8.prepack_min_rows and proj.k % 32 == 0 and proj.n % 128 == 0) {
        const mark = o.arena.mark();
        defer o.arena.release(mark);
        if (o.arena.take(proj.k * proj.n * 2)) |b| {
            try ptw1.prepackF16NbGroup(o.l, h.halves, .{
                .t = .{ tr.words, 0, 0, 0 },
                .b = .{ b, 0, 0, 0 },
                .stride_k = .{ @intCast(tr.stride_k), 0, 0, 0 },
                .n_nb = .{ @intCast(proj.n / 128), 0, 0, 0 },
                .n_k16 = @intCast(proj.k / 16),
                .count = 1,
            }, o.stream);
            var wide = args;
            wide.t = b;
            _ = try ptw1.denseFusedWideSubMs(o.l, wide, o.stream);
            return;
        } else |_| {}
    }
    _ = try fus.denseFusedSubMs(o.l, h.halves, args, o.stream);
}

/// Each pair's product by its expert of a stack (`ids` int32 a pair, 0: expert 0 alone), fp32 at `y_stride` a row.
pub fn routed(o: Ops, x: Tensor, x_div: usize, proj: Projection, ids: u64, pairs: usize, y: u64, y_stride: usize) Error!void {
    const h = proj.exl3 orelse return error.BadShape;
    const k: usize = proj.k;
    if (x_div == 0) return error.BadShape;
    const xh = try o.arena.take(pairs * k * 2);
    // a pair a grid row: slabs within the grid's y limit, whole input rows each so p / x_div stays the slab's
    const step = slab(x_div);
    var p0: usize = 0;
    while (p0 < pairs) : (p0 += step) {
        const r: launch.Route = .{ .ids = ids + p0 * 4, .experts = h.experts, .pairs = @min(step, pairs - p0) };
        const at = xh + p0 * k * 2;
        try launch.rotInRouted(o.l, x.ptr + p0 / x_div * k * x.kind.size(), @backingInt(x.kind), x_div, h.suh, r, at, k, o.stream);
        try launch.linearRouted(o.l, at, h.trellis, h.halves, h.svh, r, y + p0 * y_stride * 4, 0, y_stride, k, proj.n, o.stream);
    }
}

/// The most pairs one routed launch takes: whole input rows of `x_div` pairs within the grid's y limit.
fn slab(x_div: usize) usize {
    return @max(1, most_yz / x_div) * x_div;
}

const most_yz = @import("../launch.zig").most_yz;

test "routed slabs keep whole input rows inside the grid's y limit" {
    try std.testing.expectEqual(@as(usize, 65529), slab(9));
    try std.testing.expectEqual(@as(usize, 65535), slab(1));
    try std.testing.expect(slab(9) % 9 == 0 and slab(9) <= most_yz);
}

/// matmul(x, w) on a checkpoint's fp16 matrix [N, K] as stored: WMMA prefill path when eligible, else scalar decode.
pub fn plain(o: Ops, x: Tensor, proj: Projection, w: u64, m: usize, f32_out: bool) Error!Tensor {
    if (m == 0 or proj.partial) return error.BadShape;
    const kind: t.Kind = if (f32_out) .f32 else x.kind;
    const out: Tensor = .{ .ptr = try o.arena.take(m * proj.n * kind.size()), .kind = kind };
    if (o.prefill and !o.window and o.l.exl3_prefill_on and o.fused() and m >= prefill_wmma_min_rows and proj.k % 32 == 0 and x.kind != .f32) {
        try fus.plainWmma(o.l, .{
            .x = x.ptr,
            .w1 = w,
            .w2 = 0,
            .y1 = out.ptr,
            .y2 = 0,
            .x_kind = @backingInt(x.kind),
            .y_kind = @backingInt(kind),
            .m = @intCast(m),
            .k = @intCast(proj.k),
            .n1 = @intCast(proj.n),
            .n2 = 0,
            .m0 = 0,
            .m_count = @intCast(m),
        }, o.stream);
        return out;
    }
    // windows and reference kernels round past 16 rows as lone rows (low-M kernels); only prompts take the WMMA tile
    const f = if (o.window or !o.fused() or !o.l.exl3_prefill_on) &launch.plainRows else &launch.plain;
    try f(o.l, x.ptr, @backingInt(x.kind), w, out.ptr, @backingInt(kind), m, proj.n, proj.k, o.stream);
    return out;
}

/// Paired fp16-weight WMMA matmul (e.g. GDN in_proj_a + in_proj_b) reading `x` once in a single launch.
pub fn plainPair(o: Ops, x: Tensor, p1: Projection, p2: Projection, m: usize) Error![2]Tensor {
    if (m == 0 or p1.partial or p2.partial or p1.k != p2.k or p1.k % 32 != 0 or x.kind == .f32) return error.BadShape;
    const w1 = switch (p1.handle orelse return error.BadShape) {
        .dense => |d| if (d.dtype == .f16) d.weight else return error.BadShape,
        else => return error.BadShape,
    };
    const w2 = switch (p2.handle orelse return error.BadShape) {
        .dense => |d| if (d.dtype == .f16) d.weight else return error.BadShape,
        else => return error.BadShape,
    };
    const y1: Tensor = .{ .ptr = try o.arena.take(m * p1.n * x.kind.size()), .kind = x.kind };
    const y2: Tensor = .{ .ptr = try o.arena.take(m * p2.n * x.kind.size()), .kind = x.kind };
    try fus.plainWmma(o.l, .{
        .x = x.ptr,
        .w1 = w1,
        .w2 = w2,
        .y1 = y1.ptr,
        .y2 = y2.ptr,
        .x_kind = @backingInt(x.kind),
        .y_kind = @backingInt(x.kind),
        .m = @intCast(m),
        .k = @intCast(p1.k),
        .n1 = @intCast(p1.n),
        .n2 = @intCast(p2.n),
        .m0 = 0,
        .m_count = @intCast(m),
    }, o.stream);
    return .{ y1, y2 };
}
