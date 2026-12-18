//! Shared-expert EXL3-INT8 (mul24) prefill path (prepacked 256x256x64 INT8 WMMA).
const std = @import("std");
const ops = @import("ops/ops.zig");
const exl3 = @import("ops/exl3.zig");
const exl3_launch = @import("launches/exl3.zig");
const w4a8 = @import("launches/exl3_w4a8.zig");
const m24 = @import("launches/exl3_mul24.zig");
const moe_exl3 = @import("moe_exl3.zig");
const storedM24 = @import("ops/exl3_mul24.zig").storedM24;

const Ops = ops.Ops;
const Tensor = ops.Tensor;
const Set = moe_exl3.Set;
const prepack_min_rows: usize = 512;

fn prepackOne(o: Ops, h: anytype, k: usize, n: usize) ops.Error!?u64 {
    if (k % 64 != 0 or n % 128 != 0 or m24.widthIdx(h.halves) == null) return null;
    const q = o.arena.take(k * n) catch return null;
    const st = storedM24(h, k, n);
    try m24.prepackNbGroup(o.l, h.halves, .{
        .t = .{ st.words, 0, 0, 0 },
        .q = .{ q, 0, 0, 0 },
        .stride_k = .{ @intCast(st.stride_k), 0, 0, 0 },
        .n_nb = .{ @intCast(n / 128), 0, 0, 0 },
        .n_k32 = @intCast(k / 32),
        .count = 1,
    }, o.stream);
    return q;
}

pub fn sharedMul24(o: Ops, e: Set, x: Tensor, rows: usize, d: usize, y_kind: c_int, limit: f32) ops.Error!u64 {
    const hg = e.gate.exl3 orelse return error.BadShape;
    const hu = e.up.exl3 orelse return error.BadShape;
    const hd = e.down.exl3 orelse return error.BadShape;
    const w: usize = e.gate.n;
    if (o.prefill and !o.window and rows >= 16 and o.dense_int8 and o.l.exl3_adapter.denseInt8() and limit == 0 and
        e.gate.k == d and e.up.k == d and e.down.k == w and e.down.n == d and
        m24.widthIdx(hg.halves) != null and m24.widthIdx(hu.halves) != null and m24.widthIdx(hd.halves) != null)
    {
        const out_sz: usize = if (y_kind == 2) 2 else 4;
        const shared = try o.arena.take(rows * d * out_sz);
        const mark = o.arena.mark();
        defer o.arena.release(mark);
        const xg_q = try o.arena.take(rows * d);
        const xg_sc = try o.arena.of(f32, rows);
        const xg_sm = try o.arena.of(f32, rows);
        const xu_q = try o.arena.take(rows * d);
        const xu_sc = try o.arena.of(f32, rows);
        const xu_sm = try o.arena.of(f32, rows);
        _ = try w4a8.rotInGroupSubMs(o.l, .{
            .x = x.ptr,
            .x_kind = @backingInt(x.kind),
            .suh = .{ hg.suh, hu.suh, 0, 0 },
            .xq = .{ xg_q, xu_q, 0, 0 },
            .x_scale = .{ xg_sc, xu_sc, 0, 0 },
            .x_sum = .{ xg_sm, xu_sm, 0, 0 },
            .count = 2,
            .m = @intCast(rows),
            .k = @intCast(d),
            .m0 = 0,
        }, o.stream);
        const g_out: Tensor = .{ .ptr = try o.arena.take(rows * w * 4), .kind = .f32 };
        const u_out: Tensor = .{ .ptr = try o.arena.take(rows * w * 4), .kind = .f32 };
        const tg = storedM24(hg, d, w);
        const tu = storedM24(hu, d, w);
        var mats: [w4a8.max_group]w4a8.DenseMat = @splat(std.mem.zeroes(w4a8.DenseMat));
        mats[0] = .{ .xq = xg_q, .x_scale = xg_sc, .x_sum = xg_sm, .t = tg.words, .stride_k = @intCast(tg.stride_k), .stride_nb = @intCast(tg.stride_nb), .svh = hg.svh, .y = g_out.ptr, .y_kind = 0, .n = @intCast(w) };
        mats[1] = .{ .xq = xu_q, .x_scale = xu_sc, .x_sum = xu_sm, .t = tu.words, .stride_k = @intCast(tu.stride_k), .stride_nb = @intCast(tu.stride_nb), .svh = hu.svh, .y = u_out.ptr, .y_kind = 0, .n = @intCast(w) };
        // split-K (int32 atomics, bit-exact) for small prefill; 16 < rows < 512. Falls back if the arena is short.
        const sk_shape = rows > 16 and rows < prepack_min_rows and hg.halves == hu.halves and hd.halves == hg.halves and
            d % 128 == 0 and w % 128 == 0;
        var sk_acc: u64 = 0;
        if (sk_shape) {
            if (o.arena.take(rows * (2 * w + d) * 4)) |slab| {
                sk_acc = slab;
            } else |_| {}
        }
        if (sk_acc != 0) {
            try m24.zeroAsync(o.l, sk_acc, rows * (2 * w + d) * 4, o.stream);
            try m24.denseI8SplitKSubMs(o.l, hg.halves, .{
                .mats = mats,
                .count = 2,
                .m = @intCast(rows),
                .k = @intCast(d),
                .m0 = 0,
                .m_count = @intCast(rows),
                .splits = 1,
                .acc = sk_acc,
                .acc_stride = @intCast(rows * w),
            }, o.stream);
        } else if (rows >= prepack_min_rows and hg.halves == hu.halves and d % 64 == 0 and w % 128 == 0) {
            if (o.arena.take(d * w)) |qg| {
                if (o.arena.take(d * w)) |qu| {
                    try m24.prepackNbGroup(o.l, hg.halves, .{
                        .t = .{ tg.words, tu.words, 0, 0 },
                        .q = .{ qg, qu, 0, 0 },
                        .stride_k = .{ @intCast(tg.stride_k), @intCast(tu.stride_k), 0, 0 },
                        .n_nb = .{ @intCast(w / 128), @intCast(w / 128), 0, 0 },
                        .n_k32 = @intCast(d / 32),
                        .count = 2,
                    }, o.stream);
                    mats[0].t = qg;
                    mats[0].stride_k = 1024;
                    mats[0].stride_nb = @intCast((d / 32) * 1024);
                    mats[1].t = qu;
                    mats[1].stride_k = 1024;
                    mats[1].stride_nb = @intCast((d / 32) * 1024);
                    try m24.denseGroupWideSubMs(o.l, hg.halves, .{ .mats = mats, .count = 2, .m = @intCast(rows), .k = @intCast(d), .m0 = 0, .m_count = @intCast(rows), .nb0 = 0 }, o.stream);
                } else |_| {
                    try m24.denseI8SubMs(o.l, hg.halves, .{ .mat = mats[0], .m = @intCast(rows), .k = @intCast(d), .m0 = 0, .m_count = @intCast(rows), .nb0 = 0 }, o.stream);
                    try m24.denseI8SubMs(o.l, hu.halves, .{ .mat = mats[1], .m = @intCast(rows), .k = @intCast(d), .m0 = 0, .m_count = @intCast(rows), .nb0 = 0 }, o.stream);
                }
            } else |_| {
                try m24.denseI8SubMs(o.l, hg.halves, .{ .mat = mats[0], .m = @intCast(rows), .k = @intCast(d), .m0 = 0, .m_count = @intCast(rows), .nb0 = 0 }, o.stream);
                try m24.denseI8SubMs(o.l, hu.halves, .{ .mat = mats[1], .m = @intCast(rows), .k = @intCast(d), .m0 = 0, .m_count = @intCast(rows), .nb0 = 0 }, o.stream);
            }
        } else {
            try m24.denseI8SubMs(o.l, hg.halves, .{ .mat = mats[0], .m = @intCast(rows), .k = @intCast(d), .m0 = 0, .m_count = @intCast(rows), .nb0 = 0 }, o.stream);
            try m24.denseI8SubMs(o.l, hu.halves, .{ .mat = mats[1], .m = @intCast(rows), .k = @intCast(d), .m0 = 0, .m_count = @intCast(rows), .nb0 = 0 }, o.stream);
        }
        const xd_q = try o.arena.take(rows * w);
        const xd_sc = try o.arena.of(f32, rows);
        const xd_sm = try o.arena.of(f32, rows);
        _ = try w4a8.siluRotInSubMs(o.l, g_out.ptr, u_out.ptr, 0, hd.suh, xd_q, xd_sc, xd_sm, rows, w, o.stream);
        const td = storedM24(hd, w, d);
        var dmat: w4a8.DenseMat = .{ .xq = xd_q, .x_scale = xd_sc, .x_sum = xd_sm, .t = td.words, .stride_k = @intCast(td.stride_k), .stride_nb = @intCast(td.stride_nb), .svh = hd.svh, .y = shared, .y_kind = y_kind, .n = @intCast(d) };
        if (sk_acc != 0) {
            var dm: [w4a8.max_group]w4a8.DenseMat = @splat(std.mem.zeroes(w4a8.DenseMat));
            dm[0] = dmat;
            try m24.denseI8SplitKSubMs(o.l, hd.halves, .{
                .mats = dm,
                .count = 1,
                .m = @intCast(rows),
                .k = @intCast(w),
                .m0 = 0,
                .m_count = @intCast(rows),
                .splits = 1,
                .acc = sk_acc + @as(u64, rows) * 2 * w * 4,
                .acc_stride = @intCast(rows * d),
            }, o.stream);
            return shared;
        }
        if (rows >= prepack_min_rows) {
            if (try prepackOne(o, hd, w, d)) |qd| {
                dmat.t = qd;
                dmat.stride_k = 1024;
                dmat.stride_nb = @intCast((w / 32) * 1024);
                try m24.denseWideSubMs(o.l, hd.halves, .{ .mat = dmat, .m = @intCast(rows), .k = @intCast(w), .m0 = 0, .m_count = @intCast(rows), .nb0 = 0 }, o.stream);
                return shared;
            }
        }
        try m24.denseI8SubMs(o.l, hd.halves, .{ .mat = dmat, .m = @intCast(rows), .k = @intCast(w), .m0 = 0, .m_count = @intCast(rows), .nb0 = 0 }, o.stream);
        return shared;
    }
    const gate = try exl3.project(o, x, e.gate, hg, rows, true);
    const up = try exl3.project(o, x, e.up, hu, rows, true);
    const act: Tensor = .{ .ptr = try o.arena.take(rows * w * 4), .kind = .f32 };
    try o.siluMul(gate, up, act, rows * w);
    const down = try exl3.project(o, act, e.down, hd, rows, true);
    return down.ptr;
}
