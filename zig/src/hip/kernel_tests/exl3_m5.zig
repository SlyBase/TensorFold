//! Bit-exact GPU tests for M5 plain-x1 EXL3 kernels: dense_gnorm and MoE fused epilogue+combine.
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

test "exl3 m5: denseRotSkGnormM1 matches gnormOut + denseRotSplitK bit-exact" {
    const t = try Rig.open(1 << 20);
    defer t.close();
    var rng: rig.Rng = .{ .state = 0x5A02 };
    const k: usize = 4096;
    const n: usize = 2048;
    const sk: usize = 4;
    const w = fmt.Width{ .halves = 12 };

    const hy = try gpa.alloc(f32, k);
    defer gpa.free(hy);
    for (hy) |*v| v.* = rng.unit() * 2.0;
    const hw = try gpa.alloc(f32, 128);
    defer gpa.free(hw);
    for (hw) |*v| v.* = 0.5 + rng.unit() * 0.25;
    const hz = try gpa.alloc(u16, k);
    defer gpa.free(hz);
    for (hz) |*v| v.* = rig.bf16Bits(rng.unit() * 2.0);
    const suh = try exl3_test.randomHalves(&rng, k);
    defer gpa.free(suh);
    const svh = try exl3_test.randomHalves(&rng, n);
    defer gpa.free(svh);
    const words = try exl3_test.randomTrellis(&rng, w, k, n);
    defer gpa.free(words);

    var dy = try t.upload(hy);
    defer dy.free();
    var dw = try t.upload(hw);
    defer dw.free();
    var dz = try t.upload(hz);
    defer dz.free();
    var dsuh = try t.upload(suh);
    defer dsuh.free();
    var dsvh = try t.upload(svh);
    defer dsvh.free();
    var dtr = try t.upload(words);
    defer dtr.free();
    var dgn = try t.alloc(k * 2);
    defer dgn.free();
    var dpart = try t.alloc(sk * n * 4);
    defer dpart.free();
    var dref = try t.alloc(n * 2);
    defer dref.free();
    var dgot = try t.alloc(n * 2);
    defer dgot.free();

    const tr = exl3.stored(at(dtr), w.halves, n);
    const o = t.ops(&t.on);
    inline for ([_]@import("../ops/norms.zig").Gate{ .silu, .sigmoid }) |gate| {
        try o.gnormOut(at(dy), at(dw), .{ .ptr = at(dz), .kind = .bf16 }, .{ .ptr = at(dgn), .kind = .bf16 }, k / 128, 128, 1e-6, gate);
        try exl3.denseRotSplitK(&t.on, at(dgn), 2, at(dsuh), tr, at(dsvh), at(dref), at(dpart), t.on.exl3.flags, 2, 1, k, n, sk, t.stream.handle);
        try exl3.m5.denseRotSkGnormM1(&t.on, w.halves, .{
            .gnorm_y = at(dy),
            .gnorm_w = at(dw),
            .gnorm_z = at(dz),
            .suh = at(dsuh),
            .t = tr.words,
            .stride_k = @intCast(tr.stride_k),
            .stride_nb = @intCast(tr.stride_nb),
            .svh = at(dsvh),
            .y = at(dgot),
            .z = at(dpart),
            .flags = t.on.exl3.flags,
            .x_kind = 2,
            .y_kind = 2,
            .gnorm_sig = @intFromBool(gate == .sigmoid),
            .gnorm_eps = 1e-6,
            .k = @intCast(k),
            .n = @intCast(n),
            .sk = @intCast(sk),
        }, t.stream.handle);
        try t.stream.synchronize();
        const ref = try rig.download(u16, dref);
        defer gpa.free(ref);
        const got = try rig.download(u16, dgot);
        defer gpa.free(got);
        try std.testing.expectEqualSlices(u16, ref, got);
    }
}

test "exl3 m5: 1-row denseRotSkGnormM1 matches multi-row gnormOut + denseRotSplitK bit-exact across M and SK" {
    const t = try Rig.open(8 * 1024 * 1024);
    defer t.close();
    var rng: rig.Rng = .{ .state = 0x5A09 };
    const k: usize = 4096;
    const n: usize = 2048;
    const max_rows: usize = 16;
    const w = fmt.Width{ .halves = 12 };

    const hy = try gpa.alloc(f32, max_rows * k);
    defer gpa.free(hy);
    for (hy) |*v| v.* = rng.unit() * 2.0;
    const hw = try gpa.alloc(f32, 128);
    defer gpa.free(hw);
    for (hw) |*v| v.* = 0.5 + rng.unit() * 0.25;
    const hz = try gpa.alloc(u16, max_rows * k);
    defer gpa.free(hz);
    for (hz) |*v| v.* = rig.bf16Bits(rng.unit() * 2.0);
    const suh = try exl3_test.randomHalves(&rng, k);
    defer gpa.free(suh);
    const svh = try exl3_test.randomHalves(&rng, n);
    defer gpa.free(svh);
    const words = try exl3_test.randomTrellis(&rng, w, k, n);
    defer gpa.free(words);

    var dy = try t.upload(hy);
    defer dy.free();
    var dw = try t.upload(hw);
    defer dw.free();
    var dz = try t.upload(hz);
    defer dz.free();
    var dsuh = try t.upload(suh);
    defer dsuh.free();
    var dsvh = try t.upload(svh);
    defer dsvh.free();
    var dtr = try t.upload(words);
    defer dtr.free();
    var dgn = try t.alloc(max_rows * k * 2);
    defer dgn.free();
    var dpart = try t.alloc(8 * max_rows * n * 4);
    defer dpart.free();
    var dmulti = try t.alloc(max_rows * n * 2);
    defer dmulti.free();
    var dsingle = try t.alloc(n * 2);
    defer dsingle.free();

    const tr = exl3.stored(at(dtr), w.halves, n);
    const o = t.ops(&t.on);
    const sk_default = exl3.splitK(n / 128, k);
    try std.testing.expectEqual(@as(usize, 8), sk_default);

    // Check real Qwen4 SK=8 across M=1,4,9,16 (m1, m4, m16 buckets) + SK=2 (k_slice=2048 > 8*128 heads) at M=1,4.
    inline for ([_]@import("../ops/norms.zig").Gate{ .silu, .sigmoid }) |gate| {
        for ([_]struct { sk: usize, ms: []const usize }{
            .{ .sk = sk_default, .ms = &.{ 1, 4, 9, 16 } },
            .{ .sk = 2, .ms = &.{ 1, 4 } },
        }) |cfg| {
            for (cfg.ms) |rows| {
                try o.gnormOut(at(dy), at(dw), .{ .ptr = at(dz), .kind = .bf16 }, .{ .ptr = at(dgn), .kind = .bf16 }, rows * (k / 128), 128, 1e-6, gate);
                try exl3.denseRotSplitK(&t.on, at(dgn), 2, at(dsuh), tr, at(dsvh), at(dmulti), at(dpart), t.on.exl3.flags, 2, rows, k, n, cfg.sk, t.stream.handle);
                try t.stream.synchronize();
                const multi = try rig.download(u16, dmulti);
                defer gpa.free(multi);

                for ([_]usize{ 0, rows - 1 }) |r| {
                    try exl3.m5.denseRotSkGnormM1(&t.on, w.halves, .{
                        .gnorm_y = at(dy) + r * k * 4,
                        .gnorm_w = at(dw),
                        .gnorm_z = at(dz) + r * k * 2,
                        .suh = at(dsuh),
                        .t = tr.words,
                        .stride_k = @intCast(tr.stride_k),
                        .stride_nb = @intCast(tr.stride_nb),
                        .svh = at(dsvh),
                        .y = at(dsingle),
                        .z = at(dpart),
                        .flags = t.on.exl3.flags,
                        .x_kind = 2,
                        .y_kind = 2,
                        .gnorm_sig = @intFromBool(gate == .sigmoid),
                        .gnorm_eps = 1e-6,
                        .k = @intCast(k),
                        .n = @intCast(n),
                        .sk = @intCast(cfg.sk),
                    }, t.stream.handle);
                    try t.stream.synchronize();
                    const one = try rig.download(u16, dsingle);
                    defer gpa.free(one);
                    try std.testing.expectEqualSlices(u16, multi[r * n ..][0..n], one);
                }
            }
        }
    }
}

test "exl3 m5: moeGateUpFusedM1(epilogue) + moeDownSk2CombineM1 matches separate path bit-exact" {
    const t = try Rig.open(1 << 20);
    defer t.close();
    var rng: rig.Rng = .{ .state = 0x5A05 };
    const k: usize = 512;
    const inter: usize = 256;
    const experts: usize = 4;
    const e_tot: usize = experts + 1;
    const top_k: usize = 2;
    const slots: usize = top_k + 1;
    const sk_gu: usize = 2;
    const w = fmt.Width{ .halves = 8 };

    const hx = try gpa.alloc(u16, k);
    defer gpa.free(hx);
    for (hx) |*v| v.* = rig.bf16Bits(rng.unit());
    var dx = try t.upload(hx);
    defer dx.free();

    const hpick = [_]i32{ 1, 3, @intCast(experts) };
    const hwts = [_]f32{ 0.6, 0.4, 0.75 };
    var dpick = try t.upload(&hpick);
    defer dpick.free();
    var dwts = try t.upload(&hwts);
    defer dwts.free();

    const suh_g = try exl3_test.randomHalves(&rng, e_tot * k);
    defer gpa.free(suh_g);
    const suh_u = try exl3_test.randomHalves(&rng, e_tot * k);
    defer gpa.free(suh_u);
    const svh_g = try exl3_test.randomHalves(&rng, e_tot * inter);
    defer gpa.free(svh_g);
    const svh_u = try exl3_test.randomHalves(&rng, e_tot * inter);
    defer gpa.free(svh_u);
    const suh_d = try exl3_test.randomHalves(&rng, e_tot * inter);
    defer gpa.free(suh_d);
    const svh_d = try exl3_test.randomHalves(&rng, e_tot * k);
    defer gpa.free(svh_d);

    var tg_bufs: [e_tot]DeviceBuffer = undefined;
    var tu_bufs: [e_tot]DeviceBuffer = undefined;
    var td_bufs: [e_tot]DeviceBuffer = undefined;
    var tp_g: [e_tot]u64 = undefined;
    var tp_u: [e_tot]u64 = undefined;
    var tp_d: [e_tot]u64 = undefined;
    var k2s: [e_tot]c_int = @splat(@intCast(w.halves));
    var made: usize = 0;
    defer for (0..made) |e| {
        tg_bufs[e].free();
        tu_bufs[e].free();
        td_bufs[e].free();
    };
    for (0..e_tot) |e| {
        const wg = try exl3_test.randomTrellis(&rng, w, k, inter);
        defer gpa.free(wg);
        const wu = try exl3_test.randomTrellis(&rng, w, k, inter);
        defer gpa.free(wu);
        const wd = try exl3_test.randomTrellis(&rng, w, inter, k);
        defer gpa.free(wd);
        tg_bufs[e] = try t.upload(wg);
        tu_bufs[e] = try t.upload(wu);
        td_bufs[e] = try t.upload(wd);
        tp_g[e] = at(tg_bufs[e]);
        tp_u[e] = at(tu_bufs[e]);
        tp_d[e] = at(td_bufs[e]);
        made = e + 1;
    }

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
    var dtp_g = try t.upload(&tp_g);
    defer dtp_g.free();
    var dtp_u = try t.upload(&tp_u);
    defer dtp_u.free();
    var dtp_d = try t.upload(&tp_d);
    defer dtp_d.free();
    var dk2 = try t.upload(&k2s);
    defer dk2.free();
    var dz_gu = try t.alloc(2 * sk_gu * slots * inter * 4);
    defer dz_gu.free();
    var dxd_r = try t.alloc(slots * inter * 2);
    defer dxd_r.free();
    var dxd_g = try t.alloc(slots * inter * 2);
    defer dxd_g.free();
    var dz_dn = try t.alloc(2 * slots * k * 4);
    defer dz_dn.free();
    var dout_r = try t.alloc(k * 2);
    defer dout_r.free();
    var dout_g = try t.alloc(k * 2);
    defer dout_g.free();

    try exl3.moeGateUpFusedM1(&t.on, .{
        .logits = 0,
        .x = at(dx),
        .suh_g = at(dsuh_g),
        .suh_u = at(dsuh_u),
        .tp_g = at(dtp_g),
        .tp_u = at(dtp_u),
        .k2_g = at(dk2),
        .k2_u = at(dk2),
        .pick = at(dpick),
        .wts = at(dwts),
        .z_gu = at(dz_gu),
        .x_kind = 2,
        .e = @intCast(experts),
        .top_k = @intCast(top_k),
        .include_shared = 1,
        .k = @intCast(k),
        .n = @intCast(inter),
        .sk = @intCast(sk_gu),
        .strips = 0,
        .limit = 0.0,
    }, t.stream.handle);
    try exl3.expertsGateUpEpilogue(&t.on, at(dz_gu), at(dpick), at(dsvh_g), at(dsvh_u), at(dsuh_d), at(dxd_r), slots, inter, sk_gu, e_tot, 0.0, t.stream.handle);
    try exl3.moeDownSk2M1(&t.on, .{ .xd = at(dxd_r), .tp_d = at(dtp_d), .k2_d = at(dk2), .pick = at(dpick), .z_down = at(dz_dn), .i = @intCast(inter), .d = @intCast(k), .slots = @intCast(slots), .strips = 0 }, t.stream.handle);
    try exl3.moeFinishCombineM1(&t.on, at(dz_dn), at(dsvh_d), at(dpick), at(dwts), at(dout_r), 2, k, slots, 2, t.stream.handle);

    try exl3.moeGateUpFusedM1(&t.on, .{
        .logits = 0,
        .x = at(dx),
        .suh_g = at(dsuh_g),
        .suh_u = at(dsuh_u),
        .tp_g = at(dtp_g),
        .tp_u = at(dtp_u),
        .k2_g = at(dk2),
        .k2_u = at(dk2),
        .pick = at(dpick),
        .wts = at(dwts),
        .z_gu = at(dz_gu),
        .svh_g = at(dsvh_g),
        .svh_u = at(dsvh_u),
        .suh_d = at(dsuh_d),
        .xd = at(dxd_g),
        .flags = t.on.exl3.flags,
        .x_kind = 2,
        .e = @intCast(experts),
        .top_k = @intCast(top_k),
        .include_shared = 1,
        .k = @intCast(k),
        .n = @intCast(inter),
        .sk = @intCast(sk_gu),
        .strips = 0,
        .limit = 0.0,
    }, t.stream.handle);
    try exl3.m5.moeDownSk2CombineM1(&t.on, .{
        .xd = at(dxd_g),
        .tp_d = at(dtp_d),
        .k2_d = at(dk2),
        .svh_d = at(dsvh_d),
        .pick = at(dpick),
        .wts = at(dwts),
        .z_down = at(dz_dn),
        .flags = t.on.exl3.flags,
        .out = at(dout_g),
        .y_kind = 2,
        .i = @intCast(inter),
        .d = @intCast(k),
        .slots = @intCast(slots),
        .strips = 0,
    }, t.stream.handle);
    try t.stream.synchronize();

    inline for (.{ .{ dxd_r, dxd_g }, .{ dout_r, dout_g } }) |pair| {
        const r = try rig.download(u16, pair[0]);
        defer gpa.free(r);
        const g = try rig.download(u16, pair[1]);
        defer gpa.free(g);
        try std.testing.expectEqualSlices(u16, r, g);
    }
}
