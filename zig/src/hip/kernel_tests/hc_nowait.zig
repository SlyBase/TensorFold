//! Zero-spin-wait one-launch M=1 HC fusion (`hcNormGatesMixI8`): 0-ULP bit-exact vs 2-launch M=1 and M=16.
const std = @import("std");
const rig = @import("rig.zig");
const exl3 = @import("../launches/exl3_plain.zig");

const Rig = rig.Rig;
const gpa = rig.gpa;
const at = rig.at;

fn fillU16(n: usize, kind: c_int, seed: u64) ![]u16 {
    const out = try gpa.alloc(u16, n);
    var rng = rig.Rng{ .state = seed };
    for (out) |*v| {
        const x: f32 = (rng.unit() * 2.0 - 1.0) * 0.6;
        v.* = if (kind == 2) rig.bf16Bits(x) else rig.f16Bits(x);
    }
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

fn checkCase(t: *Rig, kind: c_int, has_branch: bool, n_down: usize, seed: u64) !void {
    const dims: usize = 2048;
    const streams: usize = 4;
    const k_wide: usize = dims * streams;
    const low: usize = 256;
    const rows16: usize = 16;
    const eps: f32 = 1e-6;
    const has_inj = (n_down == 260);

    const h_in = try fillU16(rows16 * k_wide, kind, seed + 1);
    defer gpa.free(h_in);
    const branch = try fillU16(rows16 * dims, kind, seed + 2);
    defer gpa.free(branch);
    const inj_in = try fillU16(rows16 * streams, kind, seed + 3);
    defer gpa.free(inj_in);
    const scale = try fillF32(k_wide, 0.5, 1.5, seed + 4);
    defer gpa.free(scale);
    const dn_q = try fillI8(n_down * k_wide, seed + 5);
    defer gpa.free(dn_q);
    const dn_sc = try fillF32(n_down * (k_wide / 128), 0.001, 0.005, seed + 6);
    defer gpa.free(dn_sc);
    const up_q = try fillI8(k_wide * low, seed + 7);
    defer gpa.free(up_q);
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
    var ddn_sc = try t.upload(dn_sc);
    defer ddn_sc.free();
    var dup_q = try t.upload(up_q);
    defer dup_q.free();
    var dup_sc = try t.upload(up_sc);
    defer dup_sc.free();

    var dwork = try t.alloc(exl3.hc_fuse_work_bytes);
    defer dwork.free();
    try dwork.fill8(0);

    // 1) Reference 2-launch M=1
    var dh1 = try t.alloc(k_wide * 2);
    defer dh1.free();
    var dx1 = try t.alloc(k_wide * 2);
    defer dx1.free();
    var dact1 = try t.alloc(low * 2);
    defer dact1.free();
    var dinj1 = try t.alloc(streams * 2);
    defer dinj1.free();
    var dmix1 = try t.alloc(dims * 2);
    defer dmix1.free();
    try dh1.fill8(0);
    try dinj1.fill8(0);

    try exl3.hcNormGatesI8(
        &t.on,
        at(dh),
        if (has_branch) at(db) else 0,
        if (has_branch) at(dinj_in) else 0,
        if (has_branch) at(dh1) else 0,
        at(dx1),
        at(dsc),
        eps,
        at(ddn_q),
        at(ddn_sc),
        at(dact1),
        if (has_inj) at(dinj1) else 0,
        kind,
        1,
        n_down,
        low,
        t.stream.handle,
    );
    try exl3.hcMixI8(&t.on, at(dact1), kind, at(dup_q), at(dup_sc), at(dx1), at(dmix1), kind, 1, streams, dims, low, t.stream.handle);

    // 2) Reference 2-launch M=16 (verify row 0 invariance M=1 == M=16)
    var dh16 = try t.alloc(rows16 * k_wide * 2);
    defer dh16.free();
    var dx16 = try t.alloc(rows16 * k_wide * 2);
    defer dx16.free();
    var dact16 = try t.alloc(rows16 * low * 2);
    defer dact16.free();
    var dinj16 = try t.alloc(rows16 * streams * 2);
    defer dinj16.free();
    var dmix16 = try t.alloc(rows16 * dims * 2);
    defer dmix16.free();
    try dh16.fill8(0);
    try dinj16.fill8(0);

    try exl3.hcNormGatesI8(
        &t.on,
        at(dh),
        if (has_branch) at(db) else 0,
        if (has_branch) at(dinj_in) else 0,
        if (has_branch) at(dh16) else 0,
        at(dx16),
        at(dsc),
        eps,
        at(ddn_q),
        at(ddn_sc),
        at(dact16),
        if (has_inj) at(dinj16) else 0,
        kind,
        rows16,
        n_down,
        low,
        t.stream.handle,
    );
    try exl3.hcMixI8(&t.on, at(dact16), kind, at(dup_q), at(dup_sc), at(dx16), at(dmix16), kind, rows16, streams, dims, low, t.stream.handle);

    // 3) Zero-spin-wait fused M=1 (3 back-to-back launches proving replay safety & self-cleared flags)
    var dhf = try t.alloc(k_wide * 2);
    defer dhf.free();
    var dxf = try t.alloc(k_wide * 2);
    defer dxf.free();
    var dactf = try t.alloc(low * 2);
    defer dactf.free();
    var dinjf = try t.alloc(streams * 2);
    defer dinjf.free();
    var dmixf = try t.alloc(dims * 2);
    defer dmixf.free();
    try dhf.fill8(0);
    try dinjf.fill8(0);

    for (0..3) |_| {
        try exl3.hcNormGatesMixI8(
            &t.on,
            at(dh),
            if (has_branch) at(db) else 0,
            if (has_branch) at(dinj_in) else 0,
            if (has_branch) at(dhf) else 0,
            at(dxf),
            at(dsc),
            eps,
            at(ddn_q),
            at(ddn_sc),
            at(dup_q),
            at(dup_sc),
            at(dactf),
            if (has_inj) at(dinjf) else 0,
            at(dmixf),
            at(dwork),
            kind,
            n_down,
            t.stream.handle,
        );
    }
    try t.stream.synchronize();

    const h1 = try rig.download(u16, dh1);
    defer gpa.free(h1);
    const x1 = try rig.download(u16, dx1);
    defer gpa.free(x1);
    const a1 = try rig.download(u16, dact1);
    defer gpa.free(a1);
    const inj1 = try rig.download(u16, dinj1);
    defer gpa.free(inj1);
    const m1 = try rig.download(u16, dmix1);
    defer gpa.free(m1);

    const h16 = try rig.download(u16, dh16);
    defer gpa.free(h16);
    const x16 = try rig.download(u16, dx16);
    defer gpa.free(x16);
    const a16 = try rig.download(u16, dact16);
    defer gpa.free(a16);
    const inj16 = try rig.download(u16, dinj16);
    defer gpa.free(inj16);
    const m16 = try rig.download(u16, dmix16);
    defer gpa.free(m16);

    const hf = try rig.download(u16, dhf);
    defer gpa.free(hf);
    const xf = try rig.download(u16, dxf);
    defer gpa.free(xf);
    const af = try rig.download(u16, dactf);
    defer gpa.free(af);
    const injf = try rig.download(u16, dinjf);
    defer gpa.free(injf);
    const mf = try rig.download(u16, dmixf);
    defer gpa.free(mf);

    if (has_branch) {
        try std.testing.expectEqualSlices(u16, h1, hf);
        try std.testing.expectEqualSlices(u16, h16[0..k_wide], hf);
    }
    try std.testing.expectEqualSlices(u16, x1, xf);
    try std.testing.expectEqualSlices(u16, x16[0..k_wide], xf);
    try std.testing.expectEqualSlices(u16, a1, af);
    try std.testing.expectEqualSlices(u16, a16[0..low], af);
    if (has_inj) {
        try std.testing.expectEqualSlices(u16, inj1, injf);
        try std.testing.expectEqualSlices(u16, inj16[0..streams], injf);
    }
    try std.testing.expectEqualSlices(u16, m1, mf);
    try std.testing.expectEqualSlices(u16, m16[0..dims], mf);

    const work_u32 = try rig.download(u32, dwork);
    defer gpa.free(work_u32);
    try std.testing.expectEqual(@as(u32, 0), work_u32[0]);
    try std.testing.expectEqual(@as(u32, 0), work_u32[1]);
}

test "exl3 hc_nowait: zero-spin-wait M=1 fused HC matches 2-launch M=1 and M=16 bit-exact (bf16 & f16)" {
    const t = try Rig.open(1 << 20);
    defer t.close();
    t.on.hc_i8 = true;

    try checkCase(t, 2, true, 260, 0x1111);
    try checkCase(t, 2, false, 260, 0x2222);
    try checkCase(t, 2, true, 256, 0x3333);
    try checkCase(t, 2, false, 256, 0x4444);
    try checkCase(t, 1, true, 260, 0x5555);
    try checkCase(t, 1, false, 256, 0x6666);
}

fn checkSplitCase(t: *Rig, rows: usize, kind: c_int, has_branch: bool, n_down: usize, seed: u64) !void {
    const dims: usize = 2048;
    const streams: usize = 4;
    const k_wide: usize = dims * streams;
    const low: usize = 256;
    const n_kb: usize = k_wide / 128;
    const eps: f32 = 1e-6;
    const has_inj = (n_down == 260);
    const h_host = try fillU16(rows * k_wide, kind, seed ^ 0x101);
    defer gpa.free(h_host);
    const b_host = try fillU16(rows * dims, kind, seed ^ 0x202);
    defer gpa.free(b_host);
    const inj_in_host = try fillU16(rows * streams, kind, seed ^ 0x303);
    defer gpa.free(inj_in_host);
    const sc_host = try fillF32(k_wide, 0.7, 1.3, seed ^ 0x404);
    defer gpa.free(sc_host);
    const dn_q_host = try fillI8(n_down * k_wide, seed ^ 0x505);
    defer gpa.free(dn_q_host);
    const dn_sc_host = try fillF32(n_down * n_kb, 0.002, 0.012, seed ^ 0x606);
    defer gpa.free(dn_sc_host);

    var dh = try t.upload(h_host);
    defer dh.free();
    var db = try t.upload(b_host);
    defer db.free();
    var dinj_in = try t.upload(inj_in_host);
    defer dinj_in.free();
    var dsc = try t.upload(sc_host);
    defer dsc.free();
    var ddn_q = try t.upload(dn_q_host);
    defer ddn_q.free();
    var ddn_sc = try t.upload(dn_sc_host);
    defer ddn_sc.free();

    var ref_h = try t.alloc(rows * k_wide * 2);
    defer ref_h.free();
    var ref_x = try t.alloc(rows * k_wide * 2);
    defer ref_x.free();
    var ref_act = try t.alloc(rows * low * 2);
    defer ref_act.free();
    var ref_inj = try t.alloc(rows * streams * 2);
    defer ref_inj.free();
    var sp_h = try t.alloc(rows * k_wide * 2);
    defer sp_h.free();
    var sp_x = try t.alloc(rows * k_wide * 2);
    defer sp_x.free();
    var sp_act = try t.alloc(rows * low * 2);
    defer sp_act.free();
    var sp_inj = try t.alloc(rows * streams * 2);
    defer sp_inj.free();

    try exl3.hcNormGatesI8On(&t.on, at(dh), if (has_branch) at(db) else 0, if (has_branch) at(dinj_in) else 0, if (has_branch) at(ref_h) else 0, at(ref_x), at(dsc), eps, at(ddn_q), at(ddn_sc), at(ref_act), if (has_inj) at(ref_inj) else 0, kind, rows, n_down, low, false, t.stream.handle);
    try t.on.fn_hc_norm(dh.ptr, if (has_branch) db.ptr else null, if (has_branch) dinj_in.ptr else null, if (has_branch) sp_h.ptr else null, sp_x.ptr, @ptrFromInt(at(dsc)), kind, @intCast(rows), @intCast(streams), @intCast(dims), eps, t.stream.handle);
    try exl3.hcGatesI8(&t.on, at(sp_x), kind, at(ddn_q), at(ddn_sc), at(sp_act), if (has_inj) at(sp_inj) else 0, kind, rows, n_down, k_wide, low, streams, t.stream.handle);
    try t.stream.synchronize();

    if (has_branch) {
        const a = try rig.download(u16, ref_h);
        defer gpa.free(a);
        const b = try rig.download(u16, sp_h);
        defer gpa.free(b);
        try std.testing.expectEqualSlices(u16, a, b);
    }
    {
        const a = try rig.download(u16, ref_x);
        defer gpa.free(a);
        const b = try rig.download(u16, sp_x);
        defer gpa.free(b);
        try std.testing.expectEqualSlices(u16, a, b);
    }
    {
        const a = try rig.download(u16, ref_act);
        defer gpa.free(a);
        const b = try rig.download(u16, sp_act);
        defer gpa.free(b);
        try std.testing.expectEqualSlices(u16, a, b);
    }
    if (has_inj) {
        const a = try rig.download(u16, ref_inj);
        defer gpa.free(a);
        const b = try rig.download(u16, sp_inj);
        defer gpa.free(b);
        try std.testing.expectEqualSlices(u16, a, b);
    }
}

fn checkGatesF16Case(t: *Rig, rows: usize, n_down: usize, seed: u64) !void {
    const dims: usize = 2048;
    const streams: usize = 4;
    const k_wide: usize = dims * streams;
    const low: usize = 256;
    const n_kb: usize = k_wide / 128;
    const x_host = try fillU16(rows * k_wide, 1, seed ^ 0x101);
    defer gpa.free(x_host);
    const dn_q_host = try fillI8(n_down * k_wide, seed ^ 0x505);
    defer gpa.free(dn_q_host);
    const dn_sc_host = try fillF32(n_down * n_kb, 0.002, 0.012, seed ^ 0x606);
    defer gpa.free(dn_sc_host);
    var dx = try t.upload(x_host);
    defer dx.free();
    var ddn_q = try t.upload(dn_q_host);
    defer ddn_q.free();
    var ddn_sc = try t.upload(dn_sc_host);
    defer ddn_sc.free();
    var ref_act = try t.alloc(rows * low * 2);
    defer ref_act.free();
    var ref_inj = try t.alloc(rows * streams * 2);
    defer ref_inj.free();
    var m16_act = try t.alloc(rows * low * 2);
    defer m16_act.free();
    var m16_inj = try t.alloc(rows * streams * 2);
    defer m16_inj.free();
    for (0..rows) |r| {
        try exl3.hcGatesI8(&t.on, at(dx) + r * k_wide * 2, 1, at(ddn_q), at(ddn_sc), at(ref_act) + r * low * 2, at(ref_inj) + r * streams * 2, 1, 1, n_down, k_wide, low, streams, t.stream.handle);
    }
    try exl3.hcGatesI8(&t.on, at(dx), 1, at(ddn_q), at(ddn_sc), at(m16_act), at(m16_inj), 1, rows, n_down, k_wide, low, streams, t.stream.handle);
    try t.stream.synchronize();
    const a1 = try rig.download(u16, ref_act);
    defer gpa.free(a1);
    const a2 = try rig.download(u16, m16_act);
    defer gpa.free(a2);
    try std.testing.expectEqualSlices(u16, a1, a2);
    const inj_a = try rig.download(u16, ref_inj);
    defer gpa.free(inj_a);
    const inj_b = try rig.download(u16, m16_inj);
    defer gpa.free(inj_b);
    try std.testing.expectEqualSlices(u16, inj_a, inj_b);
}

test "exl3 hc_nowait: fn_hc_norm + NC=1 hcGatesI8 matches hcNormGatesI8On(m1) bit-exact (M=2..16, bf16 & f16)" {
    const t = try Rig.open(1 << 20);
    defer t.close();
    t.on.hc_i8 = true;
    inline for (.{ 2, 3, 4, 5, 8, 16 }) |m| {
        try checkSplitCase(t, m, 2, true, 260, 0x4100 + m);
        try checkSplitCase(t, m, 2, false, 256, 0x4200 + m);
        try checkGatesF16Case(t, m, 260, 0x4300 + m);
    }
}

test "exl3 hc_nowait: cold-MALL bench M=2..16 (hcNormGatesI8 m1 vs fn_hc_norm + NC=1 hcGatesI8)" {
    if (std.c.getenv("TF_BENCH_HC_M16") == null) return;
    const t = try Rig.open(1 << 20);
    defer t.close();
    t.on.hc_i8 = true;
    const dims: usize = 2048;
    const streams: usize = 4;
    const k_wide: usize = dims * streams;
    const low: usize = 256;
    const n_down: usize = 260;
    const n_kb: usize = k_wide / 128;
    const eps: f32 = 1e-6;
    const slots: usize = 36;
    const dn_slot = n_down * k_wide;
    const dn_sc_slot = n_down * n_kb;
    const up_slot = k_wide * low;
    const up_sc_slot = k_wide * 2;
    const dn_q_big = try fillI8(slots * dn_slot, 0x9101);
    defer gpa.free(dn_q_big);
    const dn_sc_big = try fillF32(slots * dn_sc_slot, 0.002, 0.012, 0x9102);
    defer gpa.free(dn_sc_big);
    const up_q_big = try fillI8(slots * up_slot, 0x9103);
    defer gpa.free(up_q_big);
    const up_sc_big = try fillF32(slots * up_sc_slot, 0.002, 0.012, 0x9104);
    defer gpa.free(up_sc_big);
    var ddn_q = try t.upload(dn_q_big);
    defer ddn_q.free();
    var ddn_sc = try t.upload(dn_sc_big);
    defer ddn_sc.free();
    var dup_q = try t.upload(up_q_big);
    defer dup_q.free();
    var dup_sc = try t.upload(up_sc_big);
    defer dup_sc.free();

    inline for (.{ 2, 3, 4, 5, 8, 16 }) |rows| {
        const h_host = try fillU16(rows * k_wide, 2, 0x9201 + rows);
        defer gpa.free(h_host);
        const b_host = try fillU16(rows * dims, 2, 0x9202 + rows);
        defer gpa.free(b_host);
        const inj_host = try fillU16(rows * streams, 2, 0x9203 + rows);
        defer gpa.free(inj_host);
        const sc_host = try fillF32(k_wide, 0.7, 1.3, 0x9204 + rows);
        defer gpa.free(sc_host);
        var dh = try t.upload(h_host);
        defer dh.free();
        var db = try t.upload(b_host);
        defer db.free();
        var dinj = try t.upload(inj_host);
        defer dinj.free();
        var dsc = try t.upload(sc_host);
        defer dsc.free();
        var dh_out = try t.alloc(rows * k_wide * 2);
        defer dh_out.free();
        var dx_out = try t.alloc(rows * k_wide * 2);
        defer dx_out.free();
        var dact = try t.alloc(rows * low * 2);
        defer dact.free();
        var dinj_out = try t.alloc(rows * streams * 2);
        defer dinj_out.free();
        var dmix = try t.alloc(rows * dims * 2);
        defer dmix.free();
        const iters: usize = 36;
        for (0..8) |i| {
            const s = i % slots;
            try exl3.hcNormGatesI8On(&t.on, at(dh), at(db), at(dinj), at(dh_out), at(dx_out), at(dsc), eps, at(ddn_q) + s * dn_slot, at(ddn_sc) + s * dn_sc_slot * 4, at(dact), at(dinj_out), 2, rows, n_down, low, false, t.stream.handle);
            try t.on.fn_hc_norm(dh.ptr, db.ptr, dinj.ptr, dh_out.ptr, dx_out.ptr, @ptrFromInt(at(dsc)), 2, @intCast(rows), @intCast(streams), @intCast(dims), eps, t.stream.handle);
            try exl3.hcGatesI8(&t.on, at(dx_out), 2, at(ddn_q) + s * dn_slot, at(ddn_sc) + s * dn_sc_slot * 4, at(dact), at(dinj_out), 2, rows, n_down, k_wide, low, streams, t.stream.handle);
        }
        try t.stream.synchronize();

        const t0 = std.Io.Clock.awake.now(std.testing.io);
        for (0..iters) |i| {
            const s = i % slots;
            try exl3.hcNormGatesI8On(&t.on, at(dh), at(db), at(dinj), at(dh_out), at(dx_out), at(dsc), eps, at(ddn_q) + s * dn_slot, at(ddn_sc) + s * dn_sc_slot * 4, at(dact), at(dinj_out), 2, rows, n_down, low, false, t.stream.handle);
        }
        try t.stream.synchronize();
        const m1_us = @as(f64, @floatFromInt(t0.durationTo(std.Io.Clock.awake.now(std.testing.io)).nanoseconds)) / (1000.0 * @as(f64, @floatFromInt(iters)));

        const t1 = std.Io.Clock.awake.now(std.testing.io);
        for (0..iters) |i| {
            const s = i % slots;
            try t.on.fn_hc_norm(dh.ptr, db.ptr, dinj.ptr, dh_out.ptr, dx_out.ptr, @ptrFromInt(at(dsc)), 2, @intCast(rows), @intCast(streams), @intCast(dims), eps, t.stream.handle);
            try exl3.hcGatesI8(&t.on, at(dx_out), 2, at(ddn_q) + s * dn_slot, at(ddn_sc) + s * dn_sc_slot * 4, at(dact), at(dinj_out), 2, rows, n_down, k_wide, low, streams, t.stream.handle);
        }
        try t.stream.synchronize();
        const sp_us = @as(f64, @floatFromInt(t1.durationTo(std.Io.Clock.awake.now(std.testing.io)).nanoseconds)) / (1000.0 * @as(f64, @floatFromInt(iters)));

        const t2 = std.Io.Clock.awake.now(std.testing.io);
        for (0..iters) |i| {
            const s = i % slots;
            try exl3.hcNormGatesI8On(&t.on, at(dh), at(db), at(dinj), at(dh_out), at(dx_out), at(dsc), eps, at(ddn_q) + s * dn_slot, at(ddn_sc) + s * dn_sc_slot * 4, at(dact), at(dinj_out), 2, rows, n_down, low, false, t.stream.handle);
            try exl3.hcMixI8(&t.on, at(dact), 2, at(dup_q) + s * up_slot, at(dup_sc) + s * up_sc_slot * 4, at(dx_out), at(dmix), 2, rows, streams, dims, low, t.stream.handle);
        }
        try t.stream.synchronize();
        const f2_us = @as(f64, @floatFromInt(t2.durationTo(std.Io.Clock.awake.now(std.testing.io)).nanoseconds)) / (1000.0 * @as(f64, @floatFromInt(iters)));

        const t3 = std.Io.Clock.awake.now(std.testing.io);
        for (0..iters) |i| {
            const s = i % slots;
            try t.on.fn_hc_norm(dh.ptr, db.ptr, dinj.ptr, dh_out.ptr, dx_out.ptr, @ptrFromInt(at(dsc)), 2, @intCast(rows), @intCast(streams), @intCast(dims), eps, t.stream.handle);
            try exl3.hcGatesI8(&t.on, at(dx_out), 2, at(ddn_q) + s * dn_slot, at(ddn_sc) + s * dn_sc_slot * 4, at(dact), at(dinj_out), 2, rows, n_down, k_wide, low, streams, t.stream.handle);
            try exl3.hcMixI8(&t.on, at(dact), 2, at(dup_q) + s * up_slot, at(dup_sc) + s * up_sc_slot * 4, at(dx_out), at(dmix), 2, rows, streams, dims, low, t.stream.handle);
        }
        try t.stream.synchronize();
        const f3_us = @as(f64, @floatFromInt(t3.durationTo(std.Io.Clock.awake.now(std.testing.io)).nanoseconds)) / (1000.0 * @as(f64, @floatFromInt(iters)));

        std.debug.print("HC_SPLIT_BENCH M={d:2}: norm+g 1L={d:6.2} 2L={d:6.2} (save={d:6.1} us/81, {d:.2}x) | full 2L={d:6.2} 3L={d:6.2} (save={d:6.1} us/81, {d:.2}x)\n", .{
            rows,  m1_us, sp_us,                  (m1_us - sp_us) * 81.0, m1_us / sp_us,
            f2_us, f3_us, (f2_us - f3_us) * 81.0, f2_us / f3_us,
        });
    }
}
