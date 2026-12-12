//! GFX12 BF16 WMMA HC decode/verify tests: accuracy, M=1..32, M=1 invariance, one-launch gates+mix, flag clearing.
const std = @import("std");
const rig = @import("rig.zig");
const exl3 = @import("../launches/exl3_plain.zig");

const Rig = rig.Rig;
const gpa = rig.gpa;
const at = rig.at;

fn fillBf16(n: usize, seed: u64) ![]u16 {
    const out = try gpa.alloc(u16, n);
    var rng = rig.Rng{ .state = seed };
    for (out) |*v| v.* = rig.bf16Bits((rng.unit() * 2.0 - 1.0) * 0.6);
    return out;
}

fn fillF32(n: usize, lo: f32, hi: f32, seed: u64) ![]f32 {
    const out = try gpa.alloc(f32, n);
    var rng = rig.Rng{ .state = seed };
    for (out) |*v| v.* = lo + rng.unit() * (hi - lo);
    return out;
}

fn fillI8(n: usize, seed: u64) ![]i8 {
    const out = try gpa.alloc(i8, n);
    var rng = rig.Rng{ .state = seed };
    for (out) |*v| {
        const r = @as(i32, @intFromFloat(@round((rng.unit() * 2.0 - 1.0) * 125.0)));
        v.* = @intCast(std.math.clamp(r, -125, 125));
    }
    return out;
}

fn bf16Ordered(u: u16) u16 {
    return if ((u & 0x8000) != 0) ~u else u ^ 0x8000;
}

fn bf16ToF32(u: u16) f32 {
    return @bitCast(@as(u32, u) << 16);
}

fn expectBf16Near(ref: []const u16, got: []const u16, max_ulp: u16) !void {
    try std.testing.expectEqual(ref.len, got.len);
    for (ref, got, 0..) |a, b, idx| {
        if (a == b) continue;
        const fa = bf16ToF32(a);
        const fb = bf16ToF32(b);
        if (@abs(fa - fb) <= 1e-5) continue;
        const oa = bf16Ordered(a);
        const ob = bf16Ordered(b);
        const d: u16 = if (oa >= ob) oa - ob else ob - oa;
        if (d > max_ulp) {
            std.debug.print("bf16 mismatch at idx={d}: ref=0x{x:0>4} ({d:.6}) got=0x{x:0>4} ({d:.6}) ulp={d}\n", .{ idx, a, fa, b, fb, d });
            return error.TestExpectedEqual;
        }
    }
}

fn checkWmmaCase(t: *Rig, rows: usize, has_branch: bool, n_down: usize, seed: u64) !void {
    const dims: usize = 2048;
    const streams: usize = 4;
    const k_wide: usize = dims * streams;
    const low: usize = 256;
    const eps: f32 = 1e-6;
    const has_inj = (n_down == 260);

    const h_in = try fillBf16(rows * k_wide, seed + 1);
    defer gpa.free(h_in);
    const branch = try fillBf16(rows * dims, seed + 2);
    defer gpa.free(branch);
    const inj_in = try fillBf16(rows * streams, seed + 3);
    defer gpa.free(inj_in);
    const scale = try fillF32(k_wide, 0.5, 1.5, seed + 4);
    defer gpa.free(scale);
    const dn_q = try fillI8(n_down * k_wide, seed + 5);
    defer gpa.free(dn_q);
    const dn_q_pk = try gpa.alloc(u8, n_down * k_wide);
    defer gpa.free(dn_q_pk);
    exl3.packDownW12(std.mem.sliceAsBytes(dn_q), dn_q_pk, n_down);
    const dn_sc = try fillF32(n_down * (k_wide / 128), 0.001, 0.005, seed + 6);
    defer gpa.free(dn_sc);
    const up_q = try fillI8(k_wide * low, seed + 7);
    defer gpa.free(up_q);
    const up_q_pk = try gpa.alloc(u8, k_wide * low);
    defer gpa.free(up_q_pk);
    exl3.packUpW12(std.mem.sliceAsBytes(up_q), up_q_pk);
    const up_sc = try fillF32(k_wide * (low / 128), 0.001, 0.005, seed + 8);
    defer gpa.free(up_sc);

    var dh = try t.upload(h_in);
    defer dh.free();
    var db = try t.upload(branch);
    defer db.free();
    var dinj_in = try t.upload(inj_in);
    defer dinj_in.free();
    var dsc = try t.upload(scale);
    defer dsc.free();
    var ddn_q = try t.upload(dn_q);
    defer ddn_q.free();
    var ddn_q_pk = try t.upload(dn_q_pk);
    defer ddn_q_pk.free();
    var ddn_sc = try t.upload(dn_sc);
    defer ddn_sc.free();
    var dup_q = try t.upload(up_q);
    defer dup_q.free();
    var dup_q_pk = try t.upload(up_q_pk);
    defer dup_q_pk.free();
    var dup_sc = try t.upload(up_sc);
    defer dup_sc.free();

    var dwork = try t.alloc(exl3.hc_fuse_work_bytes);
    defer dwork.free();
    try dwork.fill8(0);

    // Reference: fn_hc_norm + scalar hcGatesI8 + scalar hcMixI8.
    var dh_r = try t.alloc(rows * k_wide * 2);
    defer dh_r.free();
    var dx_r = try t.alloc(rows * k_wide * 2);
    defer dx_r.free();
    var dact_r = try t.alloc(rows * low * 2);
    defer dact_r.free();
    var dinj_r = try t.alloc(rows * streams * 2);
    defer dinj_r.free();
    var dmix_r = try t.alloc(rows * dims * 2);
    defer dmix_r.free();
    try dh_r.fill8(0);
    try dinj_r.fill8(0);

    try t.on.fn_hc_norm(
        @ptrFromInt(at(dh)),
        if (has_branch) @ptrFromInt(at(db)) else null,
        if (has_branch) @ptrFromInt(at(dinj_in)) else null,
        if (has_branch) @ptrFromInt(at(dh_r)) else null,
        @ptrFromInt(at(dx_r)),
        @ptrFromInt(at(dsc)),
        2,
        @intCast(rows),
        streams,
        dims,
        eps,
        t.stream.handle,
    );
    try exl3.hcGatesI8(
        &t.on,
        at(dx_r),
        2,
        at(ddn_q),
        at(ddn_sc),
        at(dact_r),
        if (has_inj) at(dinj_r) else 0,
        2,
        rows,
        n_down,
        k_wide,
        low,
        streams,
        t.stream.handle,
    );
    try exl3.hcMixI8(
        &t.on,
        at(dact_r),
        2,
        at(dup_q),
        at(dup_sc),
        at(dx_r),
        at(dmix_r),
        2,
        rows,
        streams,
        dims,
        low,
        t.stream.handle,
    );

    // Candidate: 3 replay iterations on the same workspace to confirm self-clearing flags.
    var dh_w = try t.alloc(rows * k_wide * 2);
    defer dh_w.free();
    var dx_w = try t.alloc(rows * k_wide * 2);
    defer dx_w.free();
    var dact_w = try t.alloc(rows * low * 2);
    defer dact_w.free();
    var dinj_w = try t.alloc(rows * streams * 2);
    defer dinj_w.free();
    var dmix_w = try t.alloc(rows * dims * 2);
    defer dmix_w.free();
    try dh_w.fill8(0);
    try dinj_w.fill8(0);

    for (0..3) |_| {
        try t.on.fn_hc_norm(
            @ptrFromInt(at(dh)),
            if (has_branch) @ptrFromInt(at(db)) else null,
            if (has_branch) @ptrFromInt(at(dinj_in)) else null,
            if (has_branch) @ptrFromInt(at(dh_w)) else null,
            @ptrFromInt(at(dx_w)),
            @ptrFromInt(at(dsc)),
            2,
            @intCast(rows),
            streams,
            dims,
            eps,
            t.stream.handle,
        );
        try exl3.hcGatesI8Wmma(&t.on, .{
            .x = at(dx_w),
            .dn_q = at(ddn_q_pk),
            .dn_sc = at(ddn_sc),
            .act = at(dact_w),
            .inj_out = if (has_inj) at(dinj_w) else 0,
            .work = at(dwork),
            .rows = @intCast(rows),
            .n_down = @intCast(n_down),
        }, t.stream.handle);
        try exl3.hcMixI8Wmma(&t.on, at(dact_w), at(dup_q_pk), at(dup_sc), at(dx_w), at(dmix_w), rows, t.stream.handle);
    }
    try t.stream.synchronize();

    const hr = try rig.download(u16, dh_r);
    defer gpa.free(hr);
    const xr = try rig.download(u16, dx_r);
    defer gpa.free(xr);
    const ar = try rig.download(u16, dact_r);
    defer gpa.free(ar);
    const ir = try rig.download(u16, dinj_r);
    defer gpa.free(ir);
    const mr = try rig.download(u16, dmix_r);
    defer gpa.free(mr);

    const hw = try rig.download(u16, dh_w);
    defer gpa.free(hw);
    const xw = try rig.download(u16, dx_w);
    defer gpa.free(xw);
    const aw = try rig.download(u16, dact_w);
    defer gpa.free(aw);
    const iw = try rig.download(u16, dinj_w);
    defer gpa.free(iw);
    const mw = try rig.download(u16, dmix_w);
    defer gpa.free(mw);

    if (has_branch) try std.testing.expectEqualSlices(u16, hr, hw);
    try std.testing.expectEqualSlices(u16, xr, xw);
    try expectBf16Near(ar, aw, 1);
    if (has_inj) try expectBf16Near(ir, iw, 1);
    try expectBf16Near(mr, mw, 2);

    // The one-launch gates + mix (normed in it up to 4 rows): the same bytes as the launches above, three times over.
    if (rows <= exl3.hc_gates_mix_max_rows) {
        var dh_g = try t.alloc(rows * k_wide * 2);
        defer dh_g.free();
        var dx_g = try t.alloc(rows * k_wide * 2);
        defer dx_g.free();
        var dact_g = try t.alloc(rows * low * 2);
        defer dact_g.free();
        var dinj_g = try t.alloc(rows * streams * 2);
        defer dinj_g.free();
        var dmix_g = try t.alloc(rows * dims * 2);
        defer dmix_g.free();
        try dh_g.fill8(0);
        try dinj_g.fill8(0);
        const gates: exl3.HcGatesWmmaArgs = .{
            .x = at(dx_g),
            .dn_q = at(ddn_q_pk),
            .dn_sc = at(ddn_sc),
            .act = at(dact_g),
            .inj_out = if (has_inj) at(dinj_g) else 0,
            .work = at(dwork),
            .rows = @intCast(rows),
            .n_down = @intCast(n_down),
        };
        for (0..3) |_| {
            if (rows <= exl3.norm.hc_norm_gates_max_rows) {
                try exl3.norm.hcNormGatesMixRowsI8Wmma(&t.on, .{
                    .gates = .{
                        .gates = gates,
                        .h_in = at(dh),
                        .branch = if (has_branch) at(db) else 0,
                        .inj_in = if (has_branch) at(dinj_in) else 0,
                        .h_out = if (has_branch) at(dh_g) else 0,
                        .x_out = at(dx_g),
                        .scale = at(dsc),
                        .eps = eps,
                    },
                    .up_q = at(dup_q_pk),
                    .up_sc = at(dup_sc),
                    .mixed = at(dmix_g),
                }, t.stream.handle);
            } else {
                try t.on.fn_hc_norm(
                    @ptrFromInt(at(dh)),
                    if (has_branch) @ptrFromInt(at(db)) else null,
                    if (has_branch) @ptrFromInt(at(dinj_in)) else null,
                    if (has_branch) @ptrFromInt(at(dh_g)) else null,
                    @ptrFromInt(at(dx_g)),
                    @ptrFromInt(at(dsc)),
                    2,
                    @intCast(rows),
                    streams,
                    dims,
                    eps,
                    t.stream.handle,
                );
                try exl3.hcGatesMixI8Wmma(&t.on, .{ .gates = gates, .up_q = at(dup_q_pk), .up_sc = at(dup_sc), .mixed = at(dmix_g) }, t.stream.handle);
            }
        }
        try t.stream.synchronize();
        const hg = try rig.download(u16, dh_g);
        defer gpa.free(hg);
        const xg = try rig.download(u16, dx_g);
        defer gpa.free(xg);
        const ag = try rig.download(u16, dact_g);
        defer gpa.free(ag);
        const ig = try rig.download(u16, dinj_g);
        defer gpa.free(ig);
        const mg = try rig.download(u16, dmix_g);
        defer gpa.free(mg);
        if (has_branch) try std.testing.expectEqualSlices(u16, hw, hg);
        try std.testing.expectEqualSlices(u16, xw, xg);
        try std.testing.expectEqualSlices(u16, aw, ag);
        if (has_inj) try std.testing.expectEqualSlices(u16, iw, ig);
        try std.testing.expectEqualSlices(u16, mw, mg);
    }

    // Verify M=1 WMMA fused kernel is 0-ULP BIT-EXACT to row 0 of M=1..32 WMMA and shares workspace cleanly.
    try exl3.hcNormGatesMixI8Wmma(&t.on, .{
        .h_in = at(dh),
        .branch = if (has_branch) at(db) else 0,
        .inj_in = if (has_branch) at(dinj_in) else 0,
        .h_out = if (has_branch) at(dh_w) else 0,
        .x_out = at(dx_w),
        .scale = at(dsc),
        .dn_q = at(ddn_q_pk),
        .dn_sc = at(ddn_sc),
        .up_q = at(dup_q_pk),
        .up_sc = at(dup_sc),
        .act = at(dact_w),
        .inj_out = if (has_inj) at(dinj_w) else 0,
        .mixed = at(dmix_w),
        .work = at(dwork),
        .eps = eps,
        .n_down = @intCast(n_down),
    }, t.stream.handle);
    try t.stream.synchronize();
    const hw1 = try rig.download(u16, dh_w);
    defer gpa.free(hw1);
    const xw1 = try rig.download(u16, dx_w);
    defer gpa.free(xw1);
    const aw1 = try rig.download(u16, dact_w);
    defer gpa.free(aw1);
    const iw1 = try rig.download(u16, dinj_w);
    defer gpa.free(iw1);
    const mw1 = try rig.download(u16, dmix_w);
    defer gpa.free(mw1);
    if (has_branch) try std.testing.expectEqualSlices(u16, hw[0..k_wide], hw1[0..k_wide]);
    try std.testing.expectEqualSlices(u16, xw[0..k_wide], xw1[0..k_wide]);
    try std.testing.expectEqualSlices(u16, aw[0..low], aw1[0..low]);
    if (has_inj) try std.testing.expectEqualSlices(u16, iw[0..streams], iw1[0..streams]);
    try std.testing.expectEqualSlices(u16, mw[0..dims], mw1[0..dims]);

    const flags = try rig.download(u32, dwork);
    defer gpa.free(flags);
    for (flags[0..128]) |fv| try std.testing.expectEqual(@as(u32, 0), fv);
}

test "exl3 hc_wmma_i8: GFX12 BF16 WMMA HC matches scalar ref across M=1..32 and self-clears flags" {
    const t = try Rig.open(1 << 20);
    defer t.close();
    if (!t.on.dense.wmma12) return error.SkipZigTest;
    t.on.hc_i8 = true;

    try checkWmmaCase(t, 1, true, 260, 0x101);
    try checkWmmaCase(t, 2, true, 260, 0x202);
    try checkWmmaCase(t, 3, true, 260, 0x253);
    try checkWmmaCase(t, 4, false, 256, 0x303);
    try checkWmmaCase(t, 4, true, 260, 0x404);
    try checkWmmaCase(t, 5, true, 260, 0x455);
    try checkWmmaCase(t, 6, false, 260, 0x466);
    try checkWmmaCase(t, 7, false, 256, 0x477);
    try checkWmmaCase(t, 8, true, 260, 0x505);
    try checkWmmaCase(t, 9, true, 256, 0x519);
    try checkWmmaCase(t, 10, false, 260, 0x52a);
    try checkWmmaCase(t, 11, true, 260, 0x53b);
    try checkWmmaCase(t, 12, true, 256, 0x54c);
    try checkWmmaCase(t, 13, true, 260, 0x55d);
    try checkWmmaCase(t, 14, false, 260, 0x56e);
    try checkWmmaCase(t, 15, false, 260, 0x5ff);
    try checkWmmaCase(t, 16, true, 260, 0x606);
    try checkWmmaCase(t, 16, false, 256, 0x707);
    try checkWmmaCase(t, 17, true, 260, 0x771);
    try checkWmmaCase(t, 20, true, 260, 0x808);
    try checkWmmaCase(t, 32, true, 260, 0x909);
    try checkWmmaCase(t, 112, true, 260, 0xa12);
}
