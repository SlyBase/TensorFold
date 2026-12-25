//! EXL3-INT8 (mul24 = 0x00DCD12D) dense trellis projections (prepacked wide i8a8/FP16 prefill + low-M decode).
const std = @import("std");
const t = @import("types.zig");
const quant = @import("core").quant;
const launch = @import("../launches/exl3.zig");
const pre = @import("../launches/exl3_prefill.zig");
const fus = @import("../launches/exl3_fused.zig");
const w4a8 = @import("../launches/exl3_w4a8.zig");
const ptw1 = @import("../launches/exl3_w4a8_ptw1.zig");
const m24 = @import("../launches/exl3_mul24.zig");
const Ops = @import("ops.zig").Ops;
const Error = t.Error;
const Tensor = t.Tensor;
const Projection = quant.Projection;
const Matrix = quant.exl3.Matrix;

/// Returns device trellis words + strides; packed N-block-major kb128 sets stride_k=0 and stride_nb=k*(16|24).
pub fn storedM24(h: Matrix, k: usize, n: usize) launch.Trellis {
    if (h.packed_nb) {
        const sk: usize = 8 * 4 * @as(usize, h.halves);
        return .{ .words = h.trellis, .halves = h.halves, .stride_k = sk, .stride_nb = (k / 16) * sk };
    }
    return launch.stored(h.trellis, h.halves, n);
}

const prefill_wmma_min_rows: usize = 16;
const prepack_min_rows: usize = 512;

const pf = @import("exl3_mul24_pf.zig");
pub const denseGroupPreRotatedF16 = pf.denseGroupPreRotatedF16;
pub const denseHcI8 = pf.denseHcI8;
pub const denseHcF16 = pf.denseHcF16;
const prepackI8Mats = pf.prepackI8Mats;
const prepackF16Mats = pf.prepackF16Mats;

pub fn project(o: Ops, x: Tensor, proj: Projection, h: Matrix, m: usize, f32_out: bool) Error!Tensor {
    const k: usize = proj.k;
    const n: usize = proj.n;
    const kind: t.Kind = if (f32_out or x.kind != .bf16) .f32 else .bf16;
    const out: Tensor = .{ .ptr = try o.arena.take(m * n * kind.size()), .kind = kind };
    const tr = storedM24(h, k, n);
    if (m >= prefill_wmma_min_rows and o.prefill and !o.window) {
        const mark = o.arena.mark();
        defer o.arena.release(mark);
        if (o.dense_int8 and o.l.exl3_adapter.denseInt8() and n % 128 == 0 and n / 128 <= launch.Fns.flags_cap) {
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
            var mat: [1]w4a8.DenseMat = .{.{
                .xq = xq,
                .x_scale = xsc,
                .x_sum = xsm,
                .t = tr.words,
                .stride_k = @intCast(tr.stride_k),
                .stride_nb = @intCast(tr.stride_nb),
                .svh = h.svh,
                .y = out.ptr,
                .y_kind = @backingInt(kind),
                .n = @intCast(n),
            }};
            if (m >= prepack_min_rows and (kind == .f32 or kind == .bf16) and try prepackI8Mats(o, &.{h}, &mat, k)) {
                try m24.denseWideSubMs(o.l, h.halves, .{
                    .mat = mat[0],
                    .m = @intCast(m),
                    .k = @intCast(k),
                    .m0 = 0,
                    .m_count = @intCast(m),
                    .nb0 = 0,
                }, o.stream);
            } else {
                try m24.denseI8SubMs(o.l, h.halves, .{
                    .mat = mat[0],
                    .m = @intCast(m),
                    .k = @intCast(k),
                    .m0 = 0,
                    .m_count = @intCast(m),
                    .nb0 = 0,
                }, o.stream);
            }
        } else {
            const xh = try o.arena.take(m * k * 2);
            try pre.rotInGroup(o.l, .{
                .x = x.ptr,
                .x_kind = @backingInt(x.kind),
                .suh = .{ h.suh, 0, 0, 0 },
                .xh = .{ xh, 0, 0, 0 },
                .count = 1,
                .m = @intCast(m),
                .k = @intCast(k),
                .m0 = 0,
            }, m, o.stream);
            var fmat: [1]pre.DenseMat = .{.{
                .xh = xh,
                .t = tr.words,
                .stride_k = @intCast(tr.stride_k),
                .stride_nb = @intCast(tr.stride_nb),
                .svh = h.svh,
                .y = out.ptr,
                .y_kind = @backingInt(kind),
                .n = @intCast(n),
            }};
            if (m >= prepack_min_rows and (kind == .f32 or kind == .bf16) and try prepackF16Mats(o, &.{h}, &fmat, k)) {
                var grp: [pre.max_group]pre.DenseMat = @splat(std.mem.zeroes(pre.DenseMat));
                grp[0] = fmat[0];
                _ = try ptw1.f16DenseGroupWideSubMs(o.l, h.halves, .{
                    .mats = grp,
                    .count = 1,
                    .m = @intCast(m),
                    .k = @intCast(k),
                    .m0 = 0,
                    .m_count = @intCast(m),
                    .nb0 = 0,
                }, o.stream);
            } else {
                try m24.denseF16SubMs(o.l, h.halves, .{
                    .xh = xh,
                    .t = tr.words,
                    .stride_k = @intCast(tr.stride_k),
                    .stride_nb = @intCast(tr.stride_nb),
                    .svh = h.svh,
                    .y = out.ptr,
                    .y_kind = @backingInt(kind),
                    .m = @intCast(m),
                    .k = @intCast(k),
                    .n = @intCast(n),
                    .m0 = 0,
                    .m_count = @intCast(m),
                    .nb0 = 0,
                }, o.stream);
            }
        }
    } else {
        const nb = n / 128;
        const use_i8 = o.dense_int8 and o.l.exl3_adapter.denseInt8() and nb <= launch.Fns.flags_cap;
        const use_pr_sk = use_i8 and (m > 16 or m24.prPathM16(m));
        const sk = if (o.l.exl3.flags != 0) (if (use_pr_sk) m24.splitKPr(k, nb, m) else m24.splitK(k, nb)) else 1;
        if (use_i8 and (m > 16 or m24.prPathM16(m))) {
            var r0: usize = 0;
            while (r0 < m) : (r0 += 64) {
                const rows = @min(64, m - r0);
                const mark = o.arena.mark();
                defer o.arena.release(mark);
                const z: u64 = if (sk > 1) try o.arena.take(sk * rows * nb * 128 * 4) else 0;
                if (rows > 16 or m24.prPathM16(rows)) {
                    const xq = try o.arena.take(rows * k);
                    const xsc = try o.arena.of(f32, (k / 128) * rows);
                    try m24.rotQ128Group(o.l, .{
                        .x = x.ptr + r0 * k * x.kind.size(),
                        .suh = .{ h.suh, 0, 0, 0 },
                        .xq = .{ xq, 0, 0, 0 },
                        .xsc = .{ xsc, 0, 0, 0 },
                        .count = 1,
                        .x_kind = @backingInt(x.kind),
                        .m = @intCast(rows),
                        .k = @intCast(k),
                    }, o.stream);
                    try m24.decI8Pr(o.l, h.halves, .{
                        .mat = .{
                            .xq = xq,
                            .xsc = xsc,
                            .t = tr.words,
                            .stride_k = @intCast(tr.stride_k),
                            .stride_nb = @intCast(tr.stride_nb),
                            .svh = h.svh,
                            .y = out.ptr + r0 * n * kind.size(),
                            .n = @intCast(n),
                            .nb_off = 0,
                        },
                        .z = z,
                        .flags = o.l.exl3.flags,
                        .y_kind = @backingInt(kind),
                        .m = @intCast(rows),
                        .k = @intCast(k),
                        .sk = @intCast(sk),
                    }, o.stream);
                } else {
                    try m24.decI8(o.l, h.halves, .{
                        .x = x.ptr + r0 * k * x.kind.size(),
                        .suh = h.suh,
                        .t = tr.words,
                        .stride_k = @intCast(tr.stride_k),
                        .stride_nb = @intCast(tr.stride_nb),
                        .svh = h.svh,
                        .y = out.ptr + r0 * n * kind.size(),
                        .z = z,
                        .flags = o.l.exl3.flags,
                        .n = @intCast(n),
                        .x_kind = @backingInt(x.kind),
                        .y_kind = @backingInt(kind),
                        .m = @intCast(rows),
                        .k = @intCast(k),
                        .sk = @intCast(sk),
                        .rot = 1,
                    }, o.stream);
                }
            }
        } else if (!use_i8 and m > 16) {
            var r0: usize = 0;
            while (r0 < m) : (r0 += 64) {
                const rows = @min(64, m - r0);
                const mark = o.arena.mark();
                defer o.arena.release(mark);
                const z: u64 = if (sk > 1) try o.arena.take(sk * rows * nb * 128 * 4) else 0;
                if (rows > 16) {
                    const xh = try o.arena.take(rows * k * 2);
                    try m24.rotF16Group(o.l, .{
                        .x = x.ptr + r0 * k * x.kind.size(),
                        .suh = .{ h.suh, 0, 0, 0 },
                        .xh = .{ xh, 0, 0, 0 },
                        .count = 1,
                        .x_kind = @backingInt(x.kind),
                        .m = @intCast(rows),
                        .k = @intCast(k),
                    }, o.stream);
                    try m24.mm16F16Pr(o.l, h.halves, .{
                        .mat = .{
                            .xh = xh,
                            .t = tr.words,
                            .stride_k = @intCast(tr.stride_k),
                            .stride_nb = @intCast(tr.stride_nb),
                            .svh = h.svh,
                            .y = out.ptr + r0 * n * kind.size(),
                            .n = @intCast(n),
                            .nb_off = 0,
                            .k2 = @intCast(h.halves),
                        },
                        .z = z,
                        .flags = o.l.exl3.flags,
                        .y_kind = @backingInt(kind),
                        .m = @intCast(rows),
                        .k = @intCast(k),
                        .sk = @intCast(sk),
                    }, o.stream);
                } else {
                    try m24.mm16F16(o.l, h.halves, .{
                        .x = x.ptr + r0 * k * x.kind.size(),
                        .suh = h.suh,
                        .t = tr.words,
                        .stride_k = @intCast(tr.stride_k),
                        .stride_nb = @intCast(tr.stride_nb),
                        .svh = h.svh,
                        .y = out.ptr + r0 * n * kind.size(),
                        .z = z,
                        .flags = o.l.exl3.flags,
                        .n = @intCast(n),
                        .x_kind = @backingInt(x.kind),
                        .y_kind = @backingInt(kind),
                        .m = @intCast(rows),
                        .k = @intCast(k),
                        .sk = @intCast(sk),
                        .rot = 1,
                    }, o.stream);
                }
            }
        } else {
            var r0: usize = 0;
            while (r0 < m) : (r0 += 32) {
                const rows = @min(32, m - r0);
                const mark = o.arena.mark();
                defer o.arena.release(mark);
                const z: u64 = if (sk > 1) try o.arena.take(sk * rows * nb * 128 * 4) else 0;
                const args: m24.MmArgs = .{
                    .x = x.ptr + r0 * k * x.kind.size(),
                    .suh = h.suh,
                    .t = tr.words,
                    .stride_k = @intCast(tr.stride_k),
                    .stride_nb = @intCast(tr.stride_nb),
                    .svh = h.svh,
                    .y = out.ptr + r0 * n * kind.size(),
                    .z = z,
                    .flags = o.l.exl3.flags,
                    .n = @intCast(n),
                    .x_kind = @backingInt(x.kind),
                    .y_kind = @backingInt(kind),
                    .m = @intCast(rows),
                    .k = @intCast(k),
                    .sk = @intCast(sk),
                    .rot = 1,
                };
                if (use_i8) try m24.decI8(o.l, h.halves, args, o.stream) else try m24.mm16F16(o.l, h.halves, args, o.stream);
            }
        }
    }
    return out;
}

pub fn projectRotated(o: Ops, xh: u64, x_kind: t.Kind, proj: Projection, h: Matrix, m: usize, f32_out: bool) Error!Tensor {
    const k: usize = proj.k;
    const n: usize = proj.n;
    const kind: t.Kind = if (f32_out or x_kind != .bf16) .f32 else .bf16;
    const out: Tensor = .{ .ptr = try o.arena.take(m * n * kind.size()), .kind = kind };
    const tr = storedM24(h, k, n);
    if (m >= prefill_wmma_min_rows and o.prefill and !o.window) {
        try m24.denseF16SubMs(o.l, h.halves, .{
            .xh = xh,
            .t = tr.words,
            .stride_k = @intCast(tr.stride_k),
            .stride_nb = @intCast(tr.stride_nb),
            .svh = h.svh,
            .y = out.ptr,
            .y_kind = @backingInt(kind),
            .m = @intCast(m),
            .k = @intCast(k),
            .n = @intCast(n),
            .m0 = 0,
            .m_count = @intCast(m),
            .nb0 = 0,
        }, o.stream);
    } else {
        const nb = n / 128;
        const sk = if (o.l.exl3.flags != 0) m24.splitK(k, nb) else 1;
        var r0: usize = 0;
        while (r0 < m) : (r0 += 32) {
            const rows = @min(32, m - r0);
            const mark = o.arena.mark();
            defer o.arena.release(mark);
            const z: u64 = if (sk > 1) try o.arena.take(sk * rows * nb * 128 * 4) else 0;
            try m24.mm16F16(o.l, h.halves, .{
                .x = xh + r0 * k * 2,
                .suh = h.suh,
                .t = tr.words,
                .stride_k = @intCast(tr.stride_k),
                .stride_nb = @intCast(tr.stride_nb),
                .svh = h.svh,
                .y = out.ptr + r0 * n * kind.size(),
                .z = z,
                .flags = o.l.exl3.flags,
                .n = @intCast(n),
                .x_kind = 1,
                .y_kind = @backingInt(kind),
                .m = @intCast(rows),
                .k = @intCast(k),
                .sk = @intCast(sk),
                .rot = 0,
            }, o.stream);
        }
    }
    return out;
}

/// Grouped mul24 dense projections sharing `x` (prepacked wide i8a8/FP16 prefill + small-M grouped decode).
pub fn projectGroup(o: Ops, x: Tensor, ps: []const Projection, m: usize, outs: []Tensor) Error!bool {
    if (!o.fused() or !o.l.dense.wmma12 or ps.len < 2 or ps.len > m24.max_group or outs.len < ps.len) return false;
    if (o.prefill and !o.window and m >= prefill_wmma_min_rows) {
        if (x.kind != .bf16) return false;
        const h0 = ps[0].exl3 orelse return false;
        if (!h0.mul24) return false;
        const k: usize = ps[0].k;
        if (k == 0 or k % 128 != 0) return false;
        var hs: [m24.max_group]Matrix = undefined;
        for (ps, 0..) |pr, idx| {
            const h = pr.exl3 orelse return false;
            if (!h.mul24 or h.experts != 1 or pr.partial or pr.k != k or pr.n == 0 or pr.n % 128 != 0 or pr.n > 65536) return false;
            if (m24.widthIdx(h.halves) == null) return false;
            hs[idx] = h;
        }
        var suhs: [4]u64 = @splat(0);
        for (ps, 0..) |pr, idx| {
            outs[idx] = .{ .ptr = try o.arena.take(m * pr.n * 2), .kind = .bf16 };
            suhs[idx] = hs[idx].suh;
        }
        const mark = o.arena.mark();
        defer o.arena.release(mark);
        if (o.dense_int8 and o.l.exl3_adapter.denseInt8()) {
            var xqs: [4]u64 = @splat(0);
            var xscs: [4]u64 = @splat(0);
            var xsms: [4]u64 = @splat(0);
            var mats: [w4a8.max_group]w4a8.DenseMat = @splat(std.mem.zeroes(w4a8.DenseMat));
            for (ps, 0..) |pr, idx| {
                xqs[idx] = try o.arena.take(m * k);
                xscs[idx] = try o.arena.of(f32, m);
                xsms[idx] = try o.arena.of(f32, m);
                const tr = storedM24(hs[idx], pr.k, pr.n);
                mats[idx] = .{
                    .xq = xqs[idx],
                    .x_scale = xscs[idx],
                    .x_sum = xsms[idx],
                    .t = tr.words,
                    .stride_k = @intCast(tr.stride_k),
                    .stride_nb = @intCast(tr.stride_nb),
                    .svh = hs[idx].svh,
                    .y = outs[idx].ptr,
                    .y_kind = 2,
                    .n = @intCast(pr.n),
                };
            }
            _ = try w4a8.rotInGroupSubMs(o.l, .{
                .x = x.ptr,
                .x_kind = @backingInt(x.kind),
                .suh = suhs,
                .xq = xqs,
                .x_scale = xscs,
                .x_sum = xsms,
                .count = @intCast(ps.len),
                .m = @intCast(m),
                .k = @intCast(k),
                .m0 = 0,
            }, o.stream);
            if (m >= prepack_min_rows and try prepackI8Mats(o, hs[0..ps.len], mats[0..ps.len], k)) {
                try m24.denseGroupWideSubMs(o.l, h0.halves, .{
                    .mats = mats,
                    .count = @intCast(ps.len),
                    .m = @intCast(m),
                    .k = @intCast(k),
                    .m0 = 0,
                    .m_count = @intCast(m),
                    .nb0 = 0,
                }, o.stream);
            } else {
                for (ps, 0..) |_, idx| {
                    try m24.denseI8SubMs(o.l, hs[idx].halves, .{
                        .mat = mats[idx],
                        .m = @intCast(m),
                        .k = @intCast(k),
                        .m0 = 0,
                        .m_count = @intCast(m),
                        .nb0 = 0,
                    }, o.stream);
                }
            }
        } else {
            var xhs: [4]u64 = @splat(0);
            var fmats: [pre.max_group]pre.DenseMat = @splat(std.mem.zeroes(pre.DenseMat));
            for (ps, 0..) |pr, idx| {
                xhs[idx] = try o.arena.take(m * k * 2);
                const tr = storedM24(hs[idx], pr.k, pr.n);
                fmats[idx] = .{
                    .xh = xhs[idx],
                    .t = tr.words,
                    .stride_k = @intCast(tr.stride_k),
                    .stride_nb = @intCast(tr.stride_nb),
                    .svh = hs[idx].svh,
                    .y = outs[idx].ptr,
                    .y_kind = 2,
                    .n = @intCast(pr.n),
                };
            }
            try pre.rotInGroup(o.l, .{
                .x = x.ptr,
                .x_kind = @backingInt(x.kind),
                .suh = suhs,
                .xh = xhs,
                .count = @intCast(ps.len),
                .m = @intCast(m),
                .k = @intCast(k),
                .m0 = 0,
            }, m, o.stream);
            if (m >= prepack_min_rows and try prepackF16Mats(o, hs[0..ps.len], fmats[0..ps.len], k)) {
                _ = try ptw1.f16DenseGroupWideSubMs(o.l, h0.halves, .{
                    .mats = fmats,
                    .count = @intCast(ps.len),
                    .m = @intCast(m),
                    .k = @intCast(k),
                    .m0 = 0,
                    .m_count = @intCast(m),
                    .nb0 = 0,
                }, o.stream);
            } else {
                for (ps, 0..) |pr, idx| {
                    const tr = storedM24(hs[idx], pr.k, pr.n);
                    try m24.denseF16SubMs(o.l, hs[idx].halves, .{
                        .xh = xhs[idx],
                        .t = tr.words,
                        .stride_k = @intCast(tr.stride_k),
                        .stride_nb = @intCast(tr.stride_nb),
                        .svh = hs[idx].svh,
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
        }
        return true;
    }
    if (m == 0 or m > 128 or x.kind != .bf16) return false;
    const h0 = ps[0].exl3 orelse return false;
    if (!h0.mul24) return false;
    const k: usize = ps[0].k;
    if (k == 0 or k % 128 != 0) return false;
    var total_nb: usize = 0;
    var uniform_k2 = true;
    for (ps) |pr| {
        const h = pr.exl3 orelse return false;
        if (!h.mul24 or h.experts != 1 or pr.partial or pr.k != k or pr.n == 0 or pr.n % 128 != 0 or pr.n > 65536)
            return false;
        if (m24.widthIdx(h.halves) == null) return false;
        if (h.halves != h0.halves) uniform_k2 = false;
        total_nb += pr.n / 128;
    }
    if (total_nb == 0 or total_nb > launch.Fns.flags_cap) return false;
    const use_i8 = o.dense_int8 and o.l.exl3_adapter.denseInt8() and uniform_k2;
    const use_pr_sk = use_i8 and (m > 16 or m24.prPathM16(m));
    const sk = if (o.l.exl3.flags != 0) (if (use_pr_sk) m24.splitKPr(k, total_nb, m) else m24.splitK(k, total_nb)) else 1;
    var base_mats: [m24.max_group]m24.GroupMat = @splat(.{});
    var nb_off: usize = 0;
    for (ps, 0..) |pr, idx| {
        const h = pr.exl3.?;
        const tr = storedM24(h, pr.k, pr.n);
        const out: Tensor = .{ .ptr = try o.arena.take(m * pr.n * 2), .kind = .bf16 };
        outs[idx] = out;
        base_mats[idx] = .{
            .suh = h.suh,
            .t = tr.words,
            .stride_k = @intCast(tr.stride_k),
            .stride_nb = @intCast(tr.stride_nb),
            .svh = h.svh,
            .y = out.ptr,
            .n = @intCast(pr.n),
            .nb_off = @intCast(nb_off),
            .k2 = @intCast(h.halves),
        };
        nb_off += pr.n / 128;
    }
    if (use_i8 and (m > 16 or m24.prPathM16(m))) {
        var r0: usize = 0;
        while (r0 < m) : (r0 += 64) {
            const rows = @min(64, m - r0);
            const mark = o.arena.mark();
            defer o.arena.release(mark);
            const z: u64 = if (sk > 1) try o.arena.take(sk * rows * total_nb * 128 * 4) else 0;
            if (rows > 16 or m24.prPathM16(rows)) {
                var rot_args: m24.RotQ128Args = .{
                    .x = x.ptr + r0 * k * x.kind.size(),
                    .count = @intCast(ps.len),
                    .x_kind = @backingInt(x.kind),
                    .m = @intCast(rows),
                    .k = @intCast(k),
                };
                var pr_mats: [m24.max_group]m24.PrMat = @splat(.{});
                for (ps, 0..) |pr, idx| {
                    const xq = try o.arena.take(rows * k);
                    const xsc = try o.arena.of(f32, (k / 128) * rows);
                    rot_args.suh[idx] = base_mats[idx].suh;
                    rot_args.xq[idx] = xq;
                    rot_args.xsc[idx] = xsc;
                    pr_mats[idx] = .{
                        .xq = xq,
                        .xsc = xsc,
                        .t = base_mats[idx].t,
                        .stride_k = base_mats[idx].stride_k,
                        .stride_nb = base_mats[idx].stride_nb,
                        .svh = base_mats[idx].svh,
                        .y = outs[idx].ptr + r0 * pr.n * 2,
                        .n = base_mats[idx].n,
                        .nb_off = base_mats[idx].nb_off,
                    };
                }
                try m24.rotQ128Group(o.l, rot_args, o.stream);
                try m24.decI8PrGroup(o.l, h0.halves, .{
                    .mats = pr_mats,
                    .z = z,
                    .flags = o.l.exl3.flags,
                    .count = @intCast(ps.len),
                    .y_kind = @backingInt(t.Kind.bf16),
                    .m = @intCast(rows),
                    .k = @intCast(k),
                    .sk = @intCast(sk),
                }, total_nb, o.stream);
            } else {
                var mats = base_mats;
                for (ps, 0..) |pr, idx| {
                    mats[idx].y = outs[idx].ptr + r0 * pr.n * 2;
                }
                try m24.decI8Group(o.l, h0.halves, .{
                    .x = x.ptr + r0 * k * x.kind.size(),
                    .mats = mats,
                    .z = z,
                    .flags = o.l.exl3.flags,
                    .count = @intCast(ps.len),
                    .x_kind = @backingInt(x.kind),
                    .y_kind = @backingInt(t.Kind.bf16),
                    .m = @intCast(rows),
                    .k = @intCast(k),
                    .sk = @intCast(sk),
                }, total_nb, o.stream);
            }
        }
    } else if (!use_i8 and m > 16) {
        var r0: usize = 0;
        while (r0 < m) : (r0 += 64) {
            const rows = @min(64, m - r0);
            const mark = o.arena.mark();
            defer o.arena.release(mark);
            const z: u64 = if (sk > 1) try o.arena.take(sk * rows * total_nb * 128 * 4) else 0;
            if (rows > 16) {
                var rot_args: m24.RotF16Args = .{
                    .x = x.ptr + r0 * k * x.kind.size(),
                    .count = @intCast(ps.len),
                    .x_kind = @backingInt(x.kind),
                    .m = @intCast(rows),
                    .k = @intCast(k),
                };
                var pr_mats: [m24.max_group]m24.PrF16Mat = @splat(.{});
                for (ps, 0..) |pr, idx| {
                    const xh = try o.arena.take(rows * k * 2);
                    rot_args.suh[idx] = base_mats[idx].suh;
                    rot_args.xh[idx] = xh;
                    pr_mats[idx] = .{
                        .xh = xh,
                        .t = base_mats[idx].t,
                        .stride_k = base_mats[idx].stride_k,
                        .stride_nb = base_mats[idx].stride_nb,
                        .svh = base_mats[idx].svh,
                        .y = outs[idx].ptr + r0 * pr.n * 2,
                        .n = base_mats[idx].n,
                        .nb_off = base_mats[idx].nb_off,
                        .k2 = base_mats[idx].k2,
                    };
                }
                try m24.rotF16Group(o.l, rot_args, o.stream);
                try m24.mm16F16PrGroup(o.l, .{
                    .mats = pr_mats,
                    .z = z,
                    .flags = o.l.exl3.flags,
                    .count = @intCast(ps.len),
                    .y_kind = @backingInt(t.Kind.bf16),
                    .m = @intCast(rows),
                    .k = @intCast(k),
                    .sk = @intCast(sk),
                }, total_nb, o.stream);
            } else {
                var mats = base_mats;
                for (ps, 0..) |pr, idx| {
                    mats[idx].y = outs[idx].ptr + r0 * pr.n * 2;
                }
                try m24.mm16F16Group(o.l, .{
                    .x = x.ptr + r0 * k * x.kind.size(),
                    .mats = mats,
                    .z = z,
                    .flags = o.l.exl3.flags,
                    .count = @intCast(ps.len),
                    .x_kind = @backingInt(x.kind),
                    .y_kind = @backingInt(t.Kind.bf16),
                    .m = @intCast(rows),
                    .k = @intCast(k),
                    .sk = @intCast(sk),
                }, total_nb, o.stream);
            }
        }
    } else {
        var r0: usize = 0;
        while (r0 < m) : (r0 += 32) {
            const rows = @min(32, m - r0);
            const mark = o.arena.mark();
            defer o.arena.release(mark);
            const z: u64 = if (sk > 1) try o.arena.take(sk * rows * total_nb * 128 * 4) else 0;
            var mats = base_mats;
            for (ps, 0..) |pr, idx| {
                mats[idx].y = outs[idx].ptr + r0 * pr.n * 2;
            }
            const args: m24.GroupArgs = .{
                .x = x.ptr + r0 * k * x.kind.size(),
                .mats = mats,
                .z = z,
                .flags = o.l.exl3.flags,
                .count = @intCast(ps.len),
                .x_kind = @backingInt(x.kind),
                .y_kind = @backingInt(t.Kind.bf16),
                .m = @intCast(rows),
                .k = @intCast(k),
                .sk = @intCast(sk),
            };
            if (use_i8) try m24.decI8Group(o.l, h0.halves, args, total_nb, o.stream) else try m24.mm16F16Group(o.l, args, total_nb, o.stream);
        }
    }
    return true;
}

/// Fused M=1..16 GDN gnorm_out + rot_in + i8a8 WMMA mul24 out_proj; returns null when ineligible.
pub fn denseGnormOut(
    o: Ops,
    y_gdn: u64,
    norm_w: u64,
    z_gate: Tensor,
    eps: f32,
    gate: @import("norms.zig").Gate,
    proj: Projection,
    rows: usize,
) Error!?Tensor {
    const h = proj.exl3 orelse return null;
    if (!h.mul24 or !o.fused() or !o.l.dense.wmma12 or !o.dense_int8 or !o.l.exl3_adapter.denseInt8()) return null;
    if (rows == 0 or rows > 64 or proj.partial or h.experts != 1 or z_gate.kind == .f32 or proj.n > 65536) return null;
    if (m24.widthIdx(h.halves) == null or proj.k == 0 or proj.k % 128 != 0 or proj.n == 0 or proj.n % 128 != 0) return null;
    const nb = proj.n / 128;
    const sk = if (o.l.exl3.flags != 0) m24.splitK(proj.k, nb) else 1;
    const kind: t.Kind = if (z_gate.kind != .bf16) .f32 else .bf16;
    const out: Tensor = .{ .ptr = try o.arena.take(rows * proj.n * kind.size()), .kind = kind };
    const mark = o.arena.mark();
    defer o.arena.release(mark);
    const z: u64 = if (sk > 1) try o.arena.take(sk * rows * nb * 128 * 4) else 0;
    const tr = storedM24(h, proj.k, proj.n);
    if (rows > 16) {
        const xq = try o.arena.take(rows * proj.k);
        const xsc = try o.arena.of(f32, (proj.k / 128) * rows);
        try m24.gnormRotQ128(o.l, .{
            .gnorm_y = y_gdn,
            .gnorm_w = norm_w,
            .gnorm_z = z_gate.ptr,
            .suh = h.suh,
            .xq = xq,
            .xsc = xsc,
            .x_kind = @backingInt(z_gate.kind),
            .gnorm_sig = @intFromBool(gate == .sigmoid),
            .gnorm_eps = eps,
            .m = @intCast(rows),
            .k = @intCast(proj.k),
        }, o.stream);
        try m24.decI8Pr(o.l, h.halves, .{
            .mat = .{
                .xq = xq,
                .xsc = xsc,
                .t = tr.words,
                .stride_k = @intCast(tr.stride_k),
                .stride_nb = @intCast(tr.stride_nb),
                .svh = h.svh,
                .y = out.ptr,
                .n = @intCast(proj.n),
                .nb_off = 0,
            },
            .z = z,
            .flags = o.l.exl3.flags,
            .y_kind = @backingInt(kind),
            .m = @intCast(rows),
            .k = @intCast(proj.k),
            .sk = @intCast(sk),
        }, o.stream);
    } else {
        try m24.decI8Gnorm(o.l, h.halves, .{
            .gnorm_y = y_gdn,
            .gnorm_w = norm_w,
            .gnorm_z = z_gate.ptr,
            .suh = h.suh,
            .t = tr.words,
            .stride_k = @intCast(tr.stride_k),
            .stride_nb = @intCast(tr.stride_nb),
            .svh = h.svh,
            .y = out.ptr,
            .z = z,
            .flags = o.l.exl3.flags,
            .x_kind = @backingInt(z_gate.kind),
            .y_kind = @backingInt(kind),
            .gnorm_sig = @intFromBool(gate == .sigmoid),
            .gnorm_eps = eps,
            .m = @intCast(rows),
            .k = @intCast(proj.k),
            .n = @intCast(proj.n),
            .sk = @intCast(sk),
        }, o.stream);
    }
    if (kind == z_gate.kind) return out;
    const narrow: Tensor = .{ .ptr = try o.arena.take(rows * proj.n * 2), .kind = z_gate.kind };
    try o.cast(out, narrow, rows * proj.n);
    return narrow;
}

/// Fused small-M mul24 i8a8 GDN qkv+z + conv + Q/K norm + a/b + plan1(_f16); returns z or null if ineligible.
pub fn projectGroupGdn(
    o: Ops,
    x: Tensor,
    qkv: Projection,
    z_proj: Projection,
    spec: @import("exl3_decode.zig").GdnSpec,
) Error!?Tensor {
    if (!o.fused() or !o.l.dense.wmma12 or !o.dense_int8 or !o.l.exl3_adapter.denseInt8() or o.l.exl3.flags == 0) return null;
    if (spec.rows != 1 or spec.rows != spec.slots) return null;
    if (x.kind == .f32 or x.ptr % 16 != 0) return null;
    const hq = qkv.exl3 orelse return null;
    const hz = z_proj.exl3 orelse return null;
    if (!hq.mul24 or !hz.mul24 or qkv.partial or z_proj.partial or hq.experts != 1 or hz.experts != 1) return null;
    if (hq.halves != hz.halves or qkv.k != z_proj.k or m24.widthIdx(hq.halves) == null) return null;
    const k = qkv.k;
    if (k == 0 or k % 128 != 0) return null;
    const kh = spec.key_heads;
    const vh = spec.value_heads;
    if (kh == 0 or vh == 0 or vh > 128 or vh % kh != 0 or vh / kh > 8) return null;
    if (spec.kernel < 1 or spec.kernel > 8) return null;
    const ch = (2 * kh + vh) * 128;
    const vw = vh * 128;
    if (qkv.n != ch or z_proj.n != vw or ch > 65536 or vw > 65536) return null;
    const nb0 = ch / 128;
    const nb_total = nb0 + vw / 128;
    if (nb_total + 2 * spec.rows * vh > launch.Fns.flags_cap) return null;
    const sk = m24.splitK(k, nb_total);
    const tr_q = storedM24(hq, qkv.k, qkv.n);
    const tr_z = storedM24(hz, z_proj.k, z_proj.n);
    const z_out: Tensor = .{ .ptr = try o.arena.take(spec.rows * vw * x.kind.size()), .kind = x.kind };
    const z_sk: u64 = if (sk > 1) try o.arena.take(sk * spec.rows * nb_total * 128 * 4) else 0;
    const qkv_norm = try o.arena.take(spec.rows * ch * 4);
    const gb_buf = try o.arena.take(spec.rows * vh * 2 * 4);
    try m24.decI8Gdn(o.l, hq.halves, spec.f16_state, .{
        .x = x.ptr,
        .suh = .{ hq.suh, hz.suh },
        .t = .{ tr_q.words, tr_z.words },
        .stride_k = .{ @intCast(tr_q.stride_k), @intCast(tr_z.stride_k) },
        .stride_nb = .{ @intCast(tr_q.stride_nb), @intCast(tr_z.stride_nb) },
        .svh = .{ hq.svh, hz.svh },
        .y_z = z_out.ptr,
        .z_sk = z_sk,
        .flags = o.l.exl3.flags,
        .conv_weight = spec.conv_weight,
        .qw = spec.qw,
        .kw_w = spec.kw_w,
        .wa = spec.wa,
        .wb = spec.wb,
        .a_log = spec.a_log,
        .dt_bias = spec.dt_bias,
        .qkv_norm = qkv_norm,
        .gb_buf = gb_buf,
        .y_gdn = spec.y_gdn,
        .plan = spec.plan,
        .n = .{ @intCast(qkv.n), @intCast(z_proj.n) },
        .nb0 = @intCast(nb0),
        .nb_total = @intCast(nb_total),
        .x_kind = @backingInt(x.kind),
        .y_kind = @backingInt(x.kind),
        .m = @intCast(spec.rows),
        .k = @intCast(k),
        .sk = @intCast(sk),
        .layer = @intCast(spec.layer),
        .kernel = @intCast(spec.kernel),
        .key_heads = @intCast(kh),
        .value_heads = @intCast(vh),
        .qk_eps = spec.qk_eps,
    }, o.stream);
    return z_out;
}

/// Fused mulSigmoid(att, gate) + rotQ128 + decI8Pr projection for decode/verify M<=64 (bit-exact BF16 rounding).
pub fn projectMulSigmoid(o: Ops, att_f32: u64, gate: Tensor, proj: Projection, h: Matrix, m: usize) Error!?Tensor {
    if ((o.prefill and !o.window) or m == 0 or m > 64 or !o.dense_int8 or !o.l.dense.wmma12 or !o.l.exl3_adapter.denseInt8()) return null;
    if (!h.mul24 or h.experts != 1 or proj.partial or proj.k == 0 or proj.k % 128 != 0 or proj.n == 0 or proj.n % 128 != 0) return null;
    if (m24.widthIdx(h.halves) == null) return null;
    if (m <= 16 and !m24.prPathM16(m)) return null;
    const k: usize = proj.k;
    const n: usize = proj.n;
    const nb = n / 128;
    if (nb > launch.Fns.flags_cap) return null;
    const sk = if (o.l.exl3.flags != 0) m24.splitKPr(k, nb, m) else 1;
    const out: Tensor = .{ .ptr = try o.arena.take(m * n * 2), .kind = .bf16 };
    const mark = o.arena.mark();
    defer o.arena.release(mark);
    const z: u64 = if (sk > 1) try o.arena.take(sk * m * nb * 128 * 4) else 0;
    const xq = try o.arena.take(m * k);
    const xsc = try o.arena.of(f32, (k / 128) * m);
    const tr = storedM24(h, k, n);
    try m24.mulSigRotQ128(o.l, .{
        .att = att_f32,
        .gate = gate.ptr,
        .suh = h.suh,
        .xq = xq,
        .xsc = xsc,
        .gate_kind = @backingInt(gate.kind),
        .m = @intCast(m),
        .k = @intCast(k),
    }, o.stream);
    try m24.decI8Pr(o.l, h.halves, .{
        .mat = .{
            .xq = xq,
            .xsc = xsc,
            .t = tr.words,
            .stride_k = @intCast(tr.stride_k),
            .stride_nb = @intCast(tr.stride_nb),
            .svh = h.svh,
            .y = out.ptr,
            .n = @intCast(n),
            .nb_off = 0,
        },
        .z = z,
        .flags = o.l.exl3.flags,
        .y_kind = @backingInt(t.Kind.bf16),
        .m = @intCast(m),
        .k = @intCast(k),
        .sk = @intCast(sk),
    }, o.stream);
    return out;
}

/// Fused swiglu(gate, up) + rotQ128 + decI8Pr projection for decode/verify M<=64 (bit-exact BF16 rounding).
pub fn projectSwiglu(o: Ops, gate: Tensor, up: Tensor, proj: Projection, h: Matrix, m: usize) Error!?Tensor {
    if ((o.prefill and !o.window) or m == 0 or m > 64 or !o.dense_int8 or !o.l.dense.wmma12 or !o.l.exl3_adapter.denseInt8()) return null;
    if (!h.mul24 or h.experts != 1 or proj.partial or proj.k == 0 or proj.k % 128 != 0 or proj.n == 0 or proj.n % 128 != 0) return null;
    if (m24.widthIdx(h.halves) == null) return null;
    if (m <= 16 and !m24.prPathM16(m)) return null;
    const k: usize = proj.k;
    const n: usize = proj.n;
    const nb = n / 128;
    if (nb > launch.Fns.flags_cap) return null;
    const sk = if (o.l.exl3.flags != 0) m24.splitKPr(k, nb, m) else 1;
    const out: Tensor = .{ .ptr = try o.arena.take(m * n * 2), .kind = .bf16 };
    const mark = o.arena.mark();
    defer o.arena.release(mark);
    const z: u64 = if (sk > 1) try o.arena.take(sk * m * nb * 128 * 4) else 0;
    const xq = try o.arena.take(m * k);
    const xsc = try o.arena.of(f32, (k / 128) * m);
    const tr = storedM24(h, k, n);
    try m24.swigluRotQ128(o.l, .{
        .gate = gate.ptr,
        .up = up.ptr,
        .suh = h.suh,
        .xq = xq,
        .xsc = xsc,
        .gate_kind = @backingInt(gate.kind),
        .up_kind = @backingInt(up.kind),
        .m = @intCast(m),
        .k = @intCast(k),
    }, o.stream);
    try m24.decI8Pr(o.l, h.halves, .{
        .mat = .{
            .xq = xq,
            .xsc = xsc,
            .t = tr.words,
            .stride_k = @intCast(tr.stride_k),
            .stride_nb = @intCast(tr.stride_nb),
            .svh = h.svh,
            .y = out.ptr,
            .n = @intCast(n),
            .nb_off = 0,
        },
        .z = z,
        .flags = o.l.exl3.flags,
        .y_kind = @backingInt(t.Kind.bf16),
        .m = @intCast(m),
        .k = @intCast(k),
        .sk = @intCast(sk),
    }, o.stream);
    return out;
}
