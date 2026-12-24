//! EXL3 512T dense (Last-Split Finish, fused rot_in, wide SK=1) and verify MoE (M=9, rows to 128) GPU tests.
const std = @import("std");
const core = @import("core");
const rig = @import("rig.zig");
const exl3_test = @import("exl3.zig");
const exl3 = @import("../launches/exl3.zig");
const fmt = core.exl3_format;
const Rig = rig.Rig;
const DeviceBuffer = @import("../memory.zig").DeviceBuffer;
const gpa = rig.gpa;
const at = rig.at;

test "dense_sk, dense_rot_sk (self-resetting flags), dense_wide, and M=9 fused verify MoE match reference" {
    const t = try Rig.open(1 << 20);
    defer t.close();
    var rng: rig.Rng = .{ .state = 0xE3D6 };

    // 1. 512T denseSplitK, denseRotSplitK (self-resetting flags), denseWide at M=1,4,7,16 + bit-exactness across M.
    const k: usize = 512;
    const n: usize = 256;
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

    const x_bf16_all = try gpa.alloc(u16, 16 * k);
    defer gpa.free(x_bf16_all);
    for (x_bf16_all) |*v| v.* = rig.bf16Bits(rng.unit() * 1.5);
    var dx_all = try t.upload(x_bf16_all);
    defer dx_all.free();
    var row0_rot: ?[]f32 = null;
    defer if (row0_rot) |s| gpa.free(s);
    var row0_wide: ?[]f32 = null;
    defer if (row0_wide) |s| gpa.free(s);

    for ([_]usize{ 1, 4, 7, 16 }) |rows| {
        var dxh = try t.alloc(rows * k * 2);
        defer dxh.free();
        var dy_ref = try t.alloc(rows * n * 4);
        defer dy_ref.free();
        var dy_got = try t.alloc(rows * n * 4);
        defer dy_got.free();
        var dz = try t.alloc(4 * rows * n * 4);
        defer dz.free();

        try exl3.rotIn(&t.on, at(dx_all), 2, at(dsuh), at(dxh), rows, k, t.stream.handle);
        try exl3.linear(&t.on, at(dxh), tr, at(dsvh), at(dy_ref), 0, rows, k, n, t.stream.handle);
        try t.stream.synchronize();
        const ref = try rig.download(f32, dy_ref);
        defer gpa.free(ref);

        try exl3.denseSplitK(&t.on, at(dxh), tr, at(dsvh), at(dy_got), at(dz), at(dflags), 0, rows, k, n, 4, t.stream.handle);
        try exl3.denseSplitK(&t.on, at(dxh), tr, at(dsvh), at(dy_got), at(dz), at(dflags), 0, rows, k, n, 4, t.stream.handle);
        try t.stream.synchronize();
        const got_sk = try rig.download(f32, dy_got);
        defer gpa.free(got_sk);
        for (ref, got_sk) |a, b| try std.testing.expectApproxEqAbs(a, b, 1e-4);

        try exl3.denseRotSplitK(&t.on, at(dx_all), 2, at(dsuh), tr, at(dsvh), at(dy_got), at(dz), at(dflags), 0, rows, k, n, 4, t.stream.handle);
        try exl3.denseRotSplitK(&t.on, at(dx_all), 2, at(dsuh), tr, at(dsvh), at(dy_got), at(dz), at(dflags), 0, rows, k, n, 4, t.stream.handle);
        try t.stream.synchronize();
        const got_rot = try rig.download(f32, dy_got);
        defer gpa.free(got_rot);
        for (ref, got_rot) |a, b| try std.testing.expectApproxEqAbs(a, b, 1e-4);
        if (row0_rot) |want| {
            try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(want), std.mem.sliceAsBytes(got_rot[0..n]));
        } else {
            row0_rot = try gpa.dupe(f32, got_rot[0..n]);
        }

        try exl3.denseWide(&t.on, at(dxh), tr, at(dsvh), at(dy_got), 0, rows, k, n, t.stream.handle);
        try t.stream.synchronize();
        const got_wide = try rig.download(f32, dy_got);
        defer gpa.free(got_wide);
        for (ref, got_wide) |a, b| try std.testing.expectApproxEqAbs(a, b, 1e-4);
        if (row0_wide) |want| {
            try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(want), std.mem.sliceAsBytes(got_wide[0..n]));
        } else {
            row0_wide = try gpa.dupe(f32, got_wide[0..n]);
        }
    }

    // 2. M=9 (DFlash2 8+1) 4-launch verify MoE: 512T select_group + moeGateUpFusedM16 + epilogue + expertsDown.
    const rows9: usize = 9;
    const e_routed: usize = 12;
    const top_k: usize = 2;
    const slots: usize = top_k + 1;
    const e_tot: usize = e_routed + 1;
    const pairs9: usize = rows9 * slots;
    const km: usize = 256;
    const im: usize = 128;

    const logits = try gpa.alloc(f32, rows9 * (e_routed + 1));
    defer gpa.free(logits);
    for (logits) |*v| v.* = rng.unit() * 3.0;
    var dlogits = try t.upload(logits);
    defer dlogits.free();
    var dpick = try t.alloc(pairs9 * 4);
    defer dpick.free();
    var dwts = try t.alloc(pairs9 * 4);
    defer dwts.free();
    var duids = try t.alloc(e_tot * 4);
    defer duids.free();
    var ducount = try t.alloc(4);
    defer ducount.free();
    var dmembers = try t.alloc(e_tot * rows9 * 4);
    defer dmembers.free();
    try exl3.moeSelectGroup(&t.on, at(dlogits), at(dpick), at(dwts), at(duids), at(ducount), at(dmembers), rows9, e_routed, top_k, true, rows9, t.stream.handle);

    const x9 = try gpa.alloc(u16, rows9 * km);
    defer gpa.free(x9);
    for (x9) |*v| v.* = rig.bf16Bits(rng.unit());
    var dx9 = try t.upload(x9);
    defer dx9.free();
    const suh_g = try exl3_test.randomHalves(&rng, e_tot * km);
    defer gpa.free(suh_g);
    const suh_u = try exl3_test.randomHalves(&rng, e_tot * km);
    defer gpa.free(suh_u);
    const svh_g = try exl3_test.randomHalves(&rng, e_tot * im);
    defer gpa.free(svh_g);
    const svh_u = try exl3_test.randomHalves(&rng, e_tot * im);
    defer gpa.free(svh_u);
    const suh_d = try exl3_test.randomHalves(&rng, e_tot * im);
    defer gpa.free(suh_d);
    const svh_d = try exl3_test.randomHalves(&rng, e_tot * km);
    defer gpa.free(svh_d);
    var dsuh_g = try t.upload(suh_g);
    defer dsuh_g.free();
    var dsuh_u = try t.upload(suh_u);
    defer dsuh_u.free();
    var dsvh_g = try t.upload(svh_g);
    defer dsvh_g.free();
    var dsvh_u = try t.upload(svh_u);
    defer dsvh_u.free();
    var dsuh_d = try t.upload(suh_d);
    defer dsuh_d.free();
    var dsvh_d = try t.upload(svh_d);
    defer dsvh_d.free();

    var tg_b: [e_tot]DeviceBuffer = undefined;
    var tu_b: [e_tot]DeviceBuffer = undefined;
    var td_b: [e_tot]DeviceBuffer = undefined;
    var tpg: [e_tot]u64 = undefined;
    var tpu: [e_tot]u64 = undefined;
    var tpd: [e_tot]u64 = undefined;
    var k2s: [e_tot]i32 = undefined;
    var ea: usize = 0;
    defer for (0..ea) |e| {
        tg_b[e].free();
        tu_b[e].free();
        td_b[e].free();
    };
    for (0..e_tot) |e| {
        const k2: u32 = if (e == e_routed) 12 else 8;
        const w = fmt.Width{ .halves = @intCast(k2) };
        const wg = try exl3_test.randomTrellis(&rng, w, km, im);
        defer gpa.free(wg);
        const wu = try exl3_test.randomTrellis(&rng, w, km, im);
        defer gpa.free(wu);
        const wd = try exl3_test.randomTrellis(&rng, w, im, km);
        defer gpa.free(wd);
        tg_b[e] = try t.upload(wg);
        tu_b[e] = try t.upload(wu);
        td_b[e] = try t.upload(wd);
        tpg[e] = at(tg_b[e]);
        tpu[e] = at(tu_b[e]);
        tpd[e] = at(td_b[e]);
        k2s[e] = @intCast(k2);
        ea = e + 1;
    }
    var dtpg = try t.upload(&tpg);
    defer dtpg.free();
    var dtpu = try t.upload(&tpu);
    defer dtpu.free();
    var dtpd = try t.upload(&tpd);
    defer dtpd.free();
    var dk2 = try t.upload(&k2s);
    defer dk2.free();

    var dxh_g = try t.alloc(pairs9 * km * 2);
    defer dxh_g.free();
    var dxh_u = try t.alloc(pairs9 * km * 2);
    defer dxh_u.free();
    var dz_ref = try t.alloc(2 * 2 * pairs9 * im * 4);
    defer dz_ref.free();
    var dz_fused = try t.alloc(2 * 2 * pairs9 * im * 4);
    defer dz_fused.free();
    var dxd_ref = try t.alloc(pairs9 * im * 2);
    defer dxd_ref.free();
    var dxd_fused = try t.alloc(pairs9 * im * 2);
    defer dxd_fused.free();
    var dy_ref9 = try t.alloc(pairs9 * km * 4);
    defer dy_ref9.free();
    var dy_fused9 = try t.alloc(pairs9 * km * 4);
    defer dy_fused9.free();

    try exl3.expertsRotIn(&t.on, at(dx9), 2, at(dpick), at(dsuh_g), at(dsuh_u), at(dxh_g), at(dxh_u), pairs9, km, slots, e_tot, t.stream.handle);
    try exl3.expertsGateUp(&t.on, .{
        .x0 = at(dxh_g),
        .x1 = at(dxh_u),
        .tp0 = at(dtpg),
        .tp1 = at(dtpu),
        .k2_0 = at(dk2),
        .k2_1 = at(dk2),
        .uids = at(duids),
        .ucount = at(ducount),
        .members = at(dmembers),
        .z = at(dz_ref),
        .k = @intCast(km),
        .n = @intCast(im),
        .p = @intCast(pairs9),
        .sk = 2,
        .maxm = @intCast(rows9),
    }, e_tot, t.stream.handle);
    try exl3.expertsGateUpEpilogue(&t.on, at(dz_ref), at(dpick), at(dsvh_g), at(dsvh_u), at(dsuh_d), at(dxd_ref), pairs9, im, 2, e_tot, 0.0, t.stream.handle);
    try exl3.expertsDown(&t.on, .{
        .x0 = at(dxd_ref),
        .tp0 = at(dtpd),
        .k2_0 = at(dk2),
        .svh0 = at(dsvh_d),
        .uids = at(duids),
        .ucount = at(ducount),
        .members = at(dmembers),
        .z = at(dy_ref9),
        .k = @intCast(im),
        .n = @intCast(km),
        .p = @intCast(pairs9),
        .sk = 1,
        .maxm = @intCast(rows9),
    }, e_tot, t.stream.handle);

    try exl3.moeGateUpFusedM16(&t.on, .{
        .x = at(dx9),
        .suh_g = at(dsuh_g),
        .suh_u = at(dsuh_u),
        .tp_g = at(dtpg),
        .tp_u = at(dtpu),
        .k2_g = at(dk2),
        .k2_u = at(dk2),
        .uids = at(duids),
        .ucount = at(ducount),
        .members = at(dmembers),
        .z_gu = at(dz_fused),
        .x_kind = 2,
        .k = @intCast(km),
        .n = @intCast(im),
        .p = @intCast(pairs9),
        .sk = 2,
        .maxm = @intCast(rows9),
        .slots = @intCast(slots),
        .strips = 0,
    }, e_tot, t.stream.handle);
    try exl3.expertsGateUpEpilogue(&t.on, at(dz_fused), at(dpick), at(dsvh_g), at(dsvh_u), at(dsuh_d), at(dxd_fused), pairs9, im, 2, e_tot, 0.0, t.stream.handle);
    try exl3.expertsDown(&t.on, .{
        .x0 = at(dxd_fused),
        .tp0 = at(dtpd),
        .k2_0 = at(dk2),
        .svh0 = at(dsvh_d),
        .uids = at(duids),
        .ucount = at(ducount),
        .members = at(dmembers),
        .z = at(dy_fused9),
        .k = @intCast(im),
        .n = @intCast(km),
        .p = @intCast(pairs9),
        .sk = 1,
        .maxm = @intCast(rows9),
    }, e_tot, t.stream.handle);
    try t.stream.synchronize();

    const r9 = try rig.download(f32, dy_ref9);
    defer gpa.free(r9);
    const g9 = try rig.download(f32, dy_fused9);
    defer gpa.free(g9);
    for (r9, g9) |a, b| try std.testing.expectApproxEqAbs(a, b, 1e-4);

    // 3. Vectorized FP16 plain linear (plain_col, plain_col4, plain_row): exact M=1 vs M=16 + CPU match.
    for ([_][2]usize{ .{ 2048, 36 }, .{ 2048, 260 }, .{ 256, 260 } }) |sz| {
        const pk = sz[0];
        const pn = sz[1];
        const px = try gpa.alloc(u16, 16 * pk);
        defer gpa.free(px);
        for (px) |*v| v.* = rig.bf16Bits(rng.unit());
        const pw = try exl3_test.randomHalves(&rng, pn * pk);
        defer gpa.free(pw);
        var dpx = try t.upload(px);
        defer dpx.free();
        var dpw = try t.upload(pw);
        defer dpw.free();
        var dy1 = try t.alloc(pn * 4);
        defer dy1.free();
        var dy16 = try t.alloc(16 * pn * 4);
        defer dy16.free();
        try exl3.plain(&t.on, at(dpx), 2, at(dpw), at(dy1), 0, 1, pn, pk, t.stream.handle);
        try exl3.plain(&t.on, at(dpx), 2, at(dpw), at(dy16), 0, 16, pn, pk, t.stream.handle);
        try t.stream.synchronize();
        const got1 = try rig.download(f32, dy1);
        defer gpa.free(got1);
        const got16 = try rig.download(f32, dy16);
        defer gpa.free(got16);
        try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(got1), std.mem.sliceAsBytes(got16[0..pn]));
        for (0..pn) |col| {
            var acc: f32 = 0;
            for (0..pk) |j| acc += @as(f32, @floatCast(rig.bf16Value(px[j]))) * @as(f32, @floatCast(rig.f16Value(pw[col * pk + j])));
            try std.testing.expectApproxEqAbs(acc, got1[col], 5e-3);
        }
    }

    // 4. Fused plainHcGates, plainHcMix, and plainPair: bit-exact to unfused kernels + M=1 vs M=16 batch-invariant.
    {
        const rows16: usize = 16;
        const streams: usize = 4;
        const dims: usize = 256;
        const low: usize = 64;
        const k_wide: usize = streams * dims; // 1024
        const n_down: usize = low + streams;
        const n_up: usize = streams * dims;

        const hx = try gpa.alloc(u16, rows16 * k_wide);
        defer gpa.free(hx);
        for (hx) |*v| v.* = rig.bf16Bits(rng.unit());
        const hw_dn = try exl3_test.randomHalves(&rng, n_down * k_wide);
        defer gpa.free(hw_dn);
        const hw_up = try exl3_test.randomHalves(&rng, n_up * low);
        defer gpa.free(hw_up);
        const hw_a = try exl3_test.randomHalves(&rng, 48 * k_wide);
        defer gpa.free(hw_a);
        const hw_b = try exl3_test.randomHalves(&rng, 48 * k_wide);
        defer gpa.free(hw_b);

        var dx_h = try t.upload(hx);
        defer dx_h.free();
        var dw_dn = try t.upload(hw_dn);
        defer dw_dn.free();
        var dw_up = try t.upload(hw_up);
        defer dw_up.free();
        var dw_a = try t.upload(hw_a);
        defer dw_a.free();
        var dw_b = try t.upload(hw_b);
        defer dw_b.free();

        var dz = try t.alloc(rows16 * n_down * 4);
        defer dz.free();
        var dact_ref = try t.alloc(rows16 * low * 2);
        defer dact_ref.free();
        var dinj_ref = try t.alloc(rows16 * streams * 2);
        defer dinj_ref.free();
        var dact_f1 = try t.alloc(low * 2);
        defer dact_f1.free();
        var dinj_f1 = try t.alloc(streams * 2);
        defer dinj_f1.free();
        var dact_f16 = try t.alloc(rows16 * low * 2);
        defer dact_f16.free();
        var dinj_f16 = try t.alloc(rows16 * streams * 2);
        defer dinj_f16.free();

        try exl3.plain(&t.on, at(dx_h), 2, at(dw_dn), at(dz), 0, rows16, n_down, k_wide, t.stream.handle);
        try t.on.fn_hc_gates(@ptrFromInt(at(dz)), @ptrFromInt(at(dact_ref)), @ptrFromInt(at(dinj_ref)), 2, rows16, low, streams, t.stream.handle);
        try exl3.plainHcGates(&t.on, at(dx_h), 2, at(dw_dn), at(dact_f1), at(dinj_f1), 2, 1, n_down, k_wide, low, streams, t.stream.handle);
        try exl3.plainHcGates(&t.on, at(dx_h), 2, at(dw_dn), at(dact_f16), at(dinj_f16), 2, rows16, n_down, k_wide, low, streams, t.stream.handle);

        var dg = try t.alloc(rows16 * n_up * 4);
        defer dg.free();
        var dmix_ref = try t.alloc(rows16 * dims * 2);
        defer dmix_ref.free();
        var dmix_f1 = try t.alloc(dims * 2);
        defer dmix_f1.free();
        var dmix_f16 = try t.alloc(rows16 * dims * 2);
        defer dmix_f16.free();

        try exl3.plain(&t.on, at(dact_ref), 2, at(dw_up), at(dg), 0, rows16, n_up, low, t.stream.handle);
        try t.on.fn_hc_mix(@ptrFromInt(at(dg)), @ptrFromInt(at(dx_h)), @ptrFromInt(at(dmix_ref)), 2, rows16, streams, dims, t.stream.handle);
        try exl3.plainHcMix(&t.on, at(dact_ref), 2, at(dw_up), at(dx_h), at(dmix_f1), 2, 1, streams, dims, low, t.stream.handle);
        try exl3.plainHcMix(&t.on, at(dact_ref), 2, at(dw_up), at(dx_h), at(dmix_f16), 2, rows16, streams, dims, low, t.stream.handle);

        var dya_ref = try t.alloc(rows16 * 48 * 2);
        defer dya_ref.free();
        var dyb_ref = try t.alloc(rows16 * 48 * 2);
        defer dyb_ref.free();
        var dya_p1 = try t.alloc(48 * 2);
        defer dya_p1.free();
        var dyb_p1 = try t.alloc(48 * 2);
        defer dyb_p1.free();
        var dya_p16 = try t.alloc(rows16 * 48 * 2);
        defer dya_p16.free();
        var dyb_p16 = try t.alloc(rows16 * 48 * 2);
        defer dyb_p16.free();

        try exl3.plain(&t.on, at(dx_h), 2, at(dw_a), at(dya_ref), 2, rows16, 48, k_wide, t.stream.handle);
        try exl3.plain(&t.on, at(dx_h), 2, at(dw_b), at(dyb_ref), 2, rows16, 48, k_wide, t.stream.handle);
        try exl3.plainPair(&t.on, at(dx_h), 2, at(dw_a), at(dya_p1), 48, at(dw_b), at(dyb_p1), 48, 2, 1, k_wide, t.stream.handle);
        try exl3.plainPair(&t.on, at(dx_h), 2, at(dw_a), at(dya_p16), 48, at(dw_b), at(dyb_p16), 48, 2, rows16, k_wide, t.stream.handle);
        try t.stream.synchronize();

        const act_ref = try rig.download(u16, dact_ref);
        defer gpa.free(act_ref);
        const inj_ref = try rig.download(u16, dinj_ref);
        defer gpa.free(inj_ref);
        const act_f1 = try rig.download(u16, dact_f1);
        defer gpa.free(act_f1);
        const inj_f1 = try rig.download(u16, dinj_f1);
        defer gpa.free(inj_f1);
        const act_f16 = try rig.download(u16, dact_f16);
        defer gpa.free(act_f16);
        const inj_f16 = try rig.download(u16, dinj_f16);
        defer gpa.free(inj_f16);
        try std.testing.expectEqualSlices(u16, act_ref, act_f16);
        try std.testing.expectEqualSlices(u16, inj_ref, inj_f16);
        try std.testing.expectEqualSlices(u16, act_f1, act_f16[0..low]);
        try std.testing.expectEqualSlices(u16, inj_f1, inj_f16[0..streams]);

        const mix_ref = try rig.download(u16, dmix_ref);
        defer gpa.free(mix_ref);
        const mix_f1 = try rig.download(u16, dmix_f1);
        defer gpa.free(mix_f1);
        const mix_f16 = try rig.download(u16, dmix_f16);
        defer gpa.free(mix_f16);
        try std.testing.expectEqualSlices(u16, mix_ref, mix_f16);
        try std.testing.expectEqualSlices(u16, mix_f1, mix_f16[0..dims]);

        const ya_ref = try rig.download(u16, dya_ref);
        defer gpa.free(ya_ref);
        const yb_ref = try rig.download(u16, dyb_ref);
        defer gpa.free(yb_ref);
        const ya_p1 = try rig.download(u16, dya_p1);
        defer gpa.free(ya_p1);
        const yb_p1 = try rig.download(u16, dyb_p1);
        defer gpa.free(yb_p1);
        const ya_p16 = try rig.download(u16, dya_p16);
        defer gpa.free(ya_p16);
        const yb_p16 = try rig.download(u16, dyb_p16);
        defer gpa.free(yb_p16);
        try std.testing.expectEqualSlices(u16, ya_ref, ya_p16);
        try std.testing.expectEqualSlices(u16, yb_ref, yb_p16);
        try std.testing.expectEqualSlices(u16, ya_p1, ya_p16[0..48]);
        try std.testing.expectEqualSlices(u16, yb_p1, yb_p16[0..48]);
    }
}

/// Experts of the row-invariance test: random trellis stacks and scales shared by every batch size.
const VerifyMoe = struct {
    const e_routed: usize = 12;
    const e_tot: usize = e_routed + 1;
    const top_k: usize = 2;
    const slots: usize = top_k + 1;
    const km: usize = 256;
    const im: usize = 128;

    bufs: [3 * e_tot + 10]DeviceBuffer = undefined,
    held: usize = 0,

    fn keep(v: *VerifyMoe, b: DeviceBuffer) u64 {
        v.bufs[v.held] = b;
        v.held += 1;
        return at(b);
    }

    fn free(v: *VerifyMoe) void {
        for (v.bufs[0..v.held]) |*b| b.free();
    }
};

/// The 4-launch verify MoE (select_group, fused gate/up, epilogue, down) over `rows` rows: y [pairs, km].
fn verifyMoe(t: *Rig, w: [10]u64, x: u64, logits: u64, rows: usize) ![]f32 {
    const V = VerifyMoe;
    const pairs = rows * V.slots;
    var dpick = try t.alloc(pairs * 4);
    defer dpick.free();
    var dwts = try t.alloc(pairs * 4);
    defer dwts.free();
    var duids = try t.alloc(V.e_tot * 4);
    defer duids.free();
    var ducount = try t.alloc(4);
    defer ducount.free();
    var dmembers = try t.alloc(V.e_tot * rows * 4);
    defer dmembers.free();
    var dz = try t.alloc(2 * 2 * pairs * V.im * 4);
    defer dz.free();
    var dxd = try t.alloc(pairs * V.im * 2);
    defer dxd.free();
    var dy = try t.alloc(pairs * V.km * 4);
    defer dy.free();
    try exl3.moeSelectGroup(&t.on, logits, at(dpick), at(dwts), at(duids), at(ducount), at(dmembers), rows, V.e_routed, V.top_k, true, rows, t.stream.handle);
    try exl3.moeGateUpFusedM16(&t.on, .{
        .x = x,
        .suh_g = w[0],
        .suh_u = w[1],
        .tp_g = w[6],
        .tp_u = w[7],
        .k2_g = w[9],
        .k2_u = w[9],
        .uids = at(duids),
        .ucount = at(ducount),
        .members = at(dmembers),
        .z_gu = at(dz),
        .x_kind = 2,
        .k = @intCast(V.km),
        .n = @intCast(V.im),
        .p = @intCast(pairs),
        .sk = 2,
        .maxm = @intCast(rows),
        .slots = @intCast(V.slots),
        .strips = 0,
    }, V.e_tot, t.stream.handle);
    try exl3.expertsGateUpEpilogue(&t.on, at(dz), at(dpick), w[2], w[3], w[4], at(dxd), pairs, V.im, 2, V.e_tot, 0.0, t.stream.handle);
    try exl3.expertsDown(&t.on, .{
        .x0 = at(dxd),
        .tp0 = w[8],
        .k2_0 = w[9],
        .svh0 = w[5],
        .uids = at(duids),
        .ucount = at(ducount),
        .members = at(dmembers),
        .z = at(dy),
        .k = @intCast(V.im),
        .n = @intCast(V.km),
        .p = @intCast(pairs),
        .sk = 1,
        .maxm = @intCast(rows),
    }, V.e_tot, t.stream.handle);
    try t.stream.synchronize();
    return rig.download(f32, dy);
}

test "verify MoE: a row's output is bit-identical at 1, 9 and 128 rows" {
    const V = VerifyMoe;
    const t = try Rig.open(1 << 20);
    defer t.close();
    var rng: rig.Rng = .{ .state = 0x128E };
    var v: VerifyMoe = .{};
    defer v.free();

    var w: [10]u64 = undefined;
    for ([_]usize{ V.km, V.km, V.im, V.im, V.im, V.km }, 0..) |len, i| {
        const h = try exl3_test.randomHalves(&rng, V.e_tot * len);
        defer gpa.free(h);
        w[i] = v.keep(try t.upload(h));
    }
    var tp: [3][V.e_tot]u64 = undefined;
    var k2s: [V.e_tot]i32 = undefined;
    for (0..V.e_tot) |e| {
        const k2: u32 = if (e == V.e_routed) 12 else 8;
        const width = fmt.Width{ .halves = @intCast(k2) };
        for ([_][2]usize{ .{ V.km, V.im }, .{ V.km, V.im }, .{ V.im, V.km } }, 0..) |kn, m| {
            const words = try exl3_test.randomTrellis(&rng, width, kn[0], kn[1]);
            defer gpa.free(words);
            tp[m][e] = v.keep(try t.upload(words));
        }
        k2s[e] = @intCast(k2);
    }
    for (0..3) |m| w[6 + m] = v.keep(try t.upload(&tp[m]));
    w[9] = v.keep(try t.upload(&k2s));

    const most = exl3.verify_most_rows;
    const logits = try gpa.alloc(f32, most * (V.e_routed + 1));
    defer gpa.free(logits);
    for (logits) |*l| l.* = rng.unit() * 3.0;
    const x = try gpa.alloc(u16, most * V.km);
    defer gpa.free(x);
    for (x) |*e| e.* = rig.bf16Bits(rng.unit());
    var dlogits = try t.upload(logits);
    defer dlogits.free();
    var dx = try t.upload(x);
    defer dx.free();

    const all = try verifyMoe(t, w, at(dx), at(dlogits), most);
    defer gpa.free(all);
    const nine = try verifyMoe(t, w, at(dx), at(dlogits), 9);
    defer gpa.free(nine);
    try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(nine), std.mem.sliceAsBytes(all[0..nine.len]));
    const per_row = V.slots * V.km;
    for ([_]usize{ 0, 17, 64, most - 1 }) |r| {
        const one = try verifyMoe(t, w, at(dx) + r * V.km * 2, at(dlogits) + r * (V.e_routed + 1) * 4, 1);
        defer gpa.free(one);
        try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(one), std.mem.sliceAsBytes(all[r * per_row ..][0..per_row]));
    }
}
