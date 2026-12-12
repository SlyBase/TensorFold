//! Lane N RC2 GPU bit-exactness checks: router1/router16, plainColI8, 256T SK=8 denseRotSplitK, mm16_rot_k12.
const std = @import("std");
const core = @import("core");
const rig = @import("rig.zig");
const exl3_test = @import("exl3.zig");
const exl3 = @import("../launches/exl3.zig");

const fmt = core.exl3_format;
const Rig = rig.Rig;
const gpa = rig.gpa;
const at = rig.at;

fn rneI8(x: f32) i8 {
    const c = std.math.clamp(x, -127.0, 127.0);
    const magic: f32 = 8388608.0;
    const r = if (c >= 0.0) (c + magic) - magic else (c - magic) + magic;
    return @intFromFloat(r);
}

fn quantRow128(rng: *rig.Rng, rows: usize, k: usize) !struct { q: []i8, sc: []f32 } {
    const n_kb = k / 128;
    const q = try gpa.alloc(i8, rows * k);
    errdefer gpa.free(q);
    const sc = try gpa.alloc(f32, rows * n_kb);
    errdefer gpa.free(sc);
    for (0..rows) |r| {
        for (0..n_kb) |kb| {
            var vals: [128]f32 = undefined;
            var am: f32 = 0;
            for (0..128) |j| {
                vals[j] = rng.unit() * 0.5;
                am = @max(am, @abs(vals[j]));
            }
            sc[r * n_kb + kb] = if (am > 0) am / 127.0 else 0;
            const inv: f32 = if (am > 0) 127.0 / am else 0;
            for (0..128) |j| q[r * k + kb * 128 + j] = rneI8(vals[j] * inv);
        }
    }
    return .{ .q = q, .sc = sc };
}

test "lane N RC2 router1/router16: f32, f16, bf16 rows are bit-exact across M=1 and M=16" {
    const t = try Rig.open(4 * 1024 * 1024);
    defer t.close();
    if (!t.on.dense.wmma12) return error.SkipZigTest;
    var rng: rig.Rng = .{ .state = 0x5243_3201 };

    const rows16: usize = 16;
    const d: usize = 2048;
    const e: usize = 257;

    const x_b16 = try gpa.alloc(u16, rows16 * d);
    defer gpa.free(x_b16);
    const x_f16 = try gpa.alloc(u16, rows16 * d);
    defer gpa.free(x_f16);
    for (0..rows16 * d) |i| {
        const v = rng.unit() * 0.5;
        x_b16[i] = rig.bf16Bits(v);
        x_f16[i] = @bitCast(@as(f16, @floatCast(v)));
    }

    // Build f16 rows + exact f32 widening, and bf16 rows + exact f32 widening.
    const w_f16 = try gpa.alloc(u16, e * d);
    defer gpa.free(w_f16);
    const w_f32_from_f16 = try gpa.alloc(f32, e * d);
    defer gpa.free(w_f32_from_f16);
    const w_b16 = try gpa.alloc(u16, e * d);
    defer gpa.free(w_b16);
    const w_f32_from_b16 = try gpa.alloc(f32, e * d);
    defer gpa.free(w_f32_from_b16);
    for (0..e * d) |i| {
        const v = rng.unit() * 0.25;
        const h: f16 = @floatCast(v);
        w_f16[i] = @bitCast(h);
        w_f32_from_f16[i] = @floatCast(h);
        const b = rig.bf16Bits(v);
        w_b16[i] = b;
        w_f32_from_b16[i] = @bitCast(@as(u32, b) << 16);
    }

    var dxb = try t.upload(x_b16);
    defer dxb.free();
    var dxh = try t.upload(x_f16);
    defer dxh.free();
    var dw_f16 = try t.upload(w_f16);
    defer dw_f16.free();
    var dw_f32h = try t.upload(w_f32_from_f16);
    defer dw_f32h.free();
    var dw_b16 = try t.upload(w_b16);
    defer dw_b16.free();
    var dw_f32b = try t.upload(w_f32_from_b16);
    defer dw_f32b.free();

    var dlog16_ref = try t.alloc(rows16 * e * 4);
    defer dlog16_ref.free();
    var dlog16_low = try t.alloc(rows16 * e * 4);
    defer dlog16_low.free();
    var dlog1_f32 = try t.alloc(rows16 * e * 4);
    defer dlog1_f32.free();
    var dlog1_low = try t.alloc(rows16 * e * 4);
    defer dlog1_low.free();

    for ([_]c_int{ 1, 2 }) |x_kind| {
        const dx_ptr = if (x_kind == 2) at(dxb) else at(dxh);
        // Check f16 rows (row_kind=1) vs exact f32 rows (row_kind=0), and bf16 rows (row_kind=2) vs exact f32 rows.
        for ([_]struct { rk: u8, dlow: u64, df32: u64 }{
            .{ .rk = 1, .dlow = at(dw_f16), .df32 = at(dw_f32h) },
            .{ .rk = 2, .dlow = at(dw_b16), .df32 = at(dw_f32b) },
        }) |case| {
            try std.testing.expect(try exl3.mm16.router(&t.on, dx_ptr, x_kind, case.df32, 0, at(dlog16_ref), null, 0, rows16, d, e, t.stream.handle));
            try std.testing.expect(try exl3.mm16.router(&t.on, dx_ptr, x_kind, case.dlow, case.rk, at(dlog16_low), null, 0, rows16, d, e, t.stream.handle));
            for (0..rows16) |r| {
                const xr = dx_ptr + r * d * 2;
                try std.testing.expect(try exl3.mm16.router(&t.on, xr, x_kind, case.df32, 0, at(dlog1_f32) + r * e * 4, null, 0, 1, d, e, t.stream.handle));
                try std.testing.expect(try exl3.mm16.router(&t.on, xr, x_kind, case.dlow, case.rk, at(dlog1_low) + r * e * 4, null, 0, 1, d, e, t.stream.handle));
            }
            try t.stream.synchronize();
            const ref16 = try rig.download(u32, dlog16_ref);
            defer gpa.free(ref16);
            const low16 = try rig.download(u32, dlog16_low);
            defer gpa.free(low16);
            const f32_1 = try rig.download(u32, dlog1_f32);
            defer gpa.free(f32_1);
            const low_1 = try rig.download(u32, dlog1_low);
            defer gpa.free(low_1);
            try std.testing.expectEqualSlices(u32, ref16, low16);
            try std.testing.expectEqualSlices(u32, ref16, f32_1);
            try std.testing.expectEqualSlices(u32, ref16, low_1);
        }
    }
}

test "lane N RC2 plainColI8: matches host fp32 ref and is bit-exact M=1 vs M=16" {
    const t = try Rig.open(4 * 1024 * 1024);
    defer t.close();
    var rng: rig.Rng = .{ .state = 0x5243_3202 };

    const rows16: usize = 16;
    const k: usize = 2048;
    const n: usize = 512;

    const hx = try gpa.alloc(u16, rows16 * k);
    defer gpa.free(hx);
    for (hx) |*v| v.* = rig.bf16Bits(rng.unit() * 0.5);
    const w = try quantRow128(&rng, n, k);
    defer gpa.free(w.q);
    defer gpa.free(w.sc);

    var dx = try t.upload(hx);
    defer dx.free();
    var dq = try t.upload(w.q);
    defer dq.free();
    var dsc = try t.upload(w.sc);
    defer dsc.free();
    var dy1 = try t.alloc(rows16 * n * 2);
    defer dy1.free();
    var dy16 = try t.alloc(rows16 * n * 2);
    defer dy16.free();

    for (0..rows16) |r| {
        try exl3.plainColI8(&t.on, at(dx) + r * k * 2, 2, at(dq), at(dsc), at(dy1) + r * n * 2, 2, 1, n, k, t.stream.handle);
    }
    try exl3.plainColI8(&t.on, at(dx), 2, at(dq), at(dsc), at(dy16), 2, rows16, n, k, t.stream.handle);
    try t.stream.synchronize();

    const y1 = try rig.download(u16, dy1);
    defer gpa.free(y1);
    const y16 = try rig.download(u16, dy16);
    defer gpa.free(y16);
    try std.testing.expectEqualSlices(u16, y1, y16);

    const n_kb = k / 128;
    for (0..rows16) |r| {
        for (0..n) |c| {
            var acc: f32 = 0;
            for (0..n_kb) |kb| {
                var sub: f32 = 0;
                for (0..128) |j| {
                    const xv: f32 = @bitCast(@as(u32, hx[r * k + kb * 128 + j]) << 16);
                    sub += xv * @as(f32, @floatFromInt(w.q[c * k + kb * 128 + j]));
                }
                acc += sub * w.sc[c * n_kb + kb];
            }
            const got: f32 = @bitCast(@as(u32, y1[r * n + c]) << 16);
            try std.testing.expectApproxEqAbs(acc, got, @max(0.05, @abs(acc) * 0.02));
        }
    }
}

test "lane N RC2 denseRotSplitK SK=8 256T and mm16_rot_k12 match reference bit-exact across M" {
    const t = try Rig.open(8 * 1024 * 1024);
    defer t.close();
    var rng: rig.Rng = .{ .state = 0x5243_3203 };

    const k: usize = 4096;
    const n: usize = 2048;
    const sk = exl3.splitK(n / 128, k);
    try std.testing.expectEqual(@as(usize, 8), sk);
    const w12 = fmt.Width{ .halves = 12 };

    const suh = try exl3_test.randomHalves(&rng, k);
    defer gpa.free(suh);
    const svh = try exl3_test.randomHalves(&rng, n);
    defer gpa.free(svh);
    const words = try exl3_test.randomTrellis(&rng, w12, k, n);
    defer gpa.free(words);
    var dsuh = try t.upload(suh);
    defer dsuh.free();
    var dsvh = try t.upload(svh);
    defer dsvh.free();
    var dtr = try t.upload(words);
    defer dtr.free();
    const st = exl3_test.layout(w12, k, n, false);
    const tr: exl3.Trellis = .{ .words = at(dtr), .halves = 12, .stride_k = st[0], .stride_nb = st[1] };

    var dflags = try t.alloc((n / 128) * 4);
    defer dflags.free();
    const zero_flags: [n / 128]u32 = @splat(0);
    try dflags.upload(0, std.mem.sliceAsBytes(&zero_flags));

    const x_all = try gpa.alloc(u16, 16 * k);
    defer gpa.free(x_all);
    for (x_all) |*v| v.* = rig.bf16Bits(rng.unit() * 0.5);
    var dx = try t.upload(x_all);
    defer dx.free();

    var row0_dense: ?[]u32 = null;
    defer if (row0_dense) |s| gpa.free(s);
    var row0_mm16: ?[]u32 = null;
    defer if (row0_mm16) |s| gpa.free(s);

    for ([_]usize{ 1, 4, 16 }) |rows| {
        var dxh = try t.alloc(rows * k * 2);
        defer dxh.free();
        var dy_ref = try t.alloc(rows * n * 4);
        defer dy_ref.free();
        var dy_got = try t.alloc(rows * n * 4);
        defer dy_got.free();
        var dz = try t.alloc(sk * rows * n * 4);
        defer dz.free();

        try exl3.rotIn(&t.on, at(dx), 2, at(dsuh), at(dxh), rows, k, t.stream.handle);
        try exl3.linear(&t.on, at(dxh), tr, at(dsvh), at(dy_ref), 0, rows, k, n, t.stream.handle);
        try exl3.denseRotSplitK(&t.on, at(dx), 2, at(dsuh), tr, at(dsvh), at(dy_got), at(dz), at(dflags), 0, rows, k, n, sk, t.stream.handle);
        try t.stream.synchronize();

        const ref = try rig.download(f32, dy_ref);
        defer gpa.free(ref);
        const got = try rig.download(f32, dy_got);
        defer gpa.free(got);
        for (ref, got) |a, b| try std.testing.expectApproxEqAbs(a, b, 2e-4);
        const got_u32: []const u32 = @ptrCast(got);
        if (row0_dense) |want| {
            try std.testing.expectEqualSlices(u32, want, got_u32[0..n]);
        } else {
            row0_dense = try gpa.dupe(u32, got_u32[0..n]);
        }

        if (t.on.dense.wmma12) {
            const sk_mm = exl3.mm16.splitK(k);
            const mb = [_]exl3.mm16.Member{.{ .suh = at(dsuh), .t = tr, .svh = at(dsvh), .y = at(dy_got), .n = n }};
            try exl3.mm16.project(&t.on, at(dx), 2, true, &mb, 0, rows, k, sk_mm, at(dz), at(dflags), t.stream.handle);
            try t.stream.synchronize();
            const got_mm = try rig.download(f32, dy_got);
            defer gpa.free(got_mm);
            for (ref, got_mm) |a, b| try std.testing.expectApproxEqAbs(a, b, 2e-4);
            const mm_u32: []const u32 = @ptrCast(got_mm);
            if (row0_mm16) |want| {
                try std.testing.expectEqualSlices(u32, want, mm_u32[0..n]);
            } else {
                row0_mm16 = try gpa.dupe(u32, mm_u32[0..n]);
            }
        }
    }
}
