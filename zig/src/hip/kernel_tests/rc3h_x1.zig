//! RC3H x1 verify fusion checks: MoE verify epilogue+combine, denseRotSkGnormM16, conv_split_ring a/b (0-ULP + bench).
const std = @import("std");
const core = @import("core");
const rig = @import("rig.zig");
const exl3_test = @import("exl3.zig");
const exl3 = @import("../launches/exl3.zig");
const moe = @import("../launches/exl3_moe.zig");
const anchor = @import("../launches/anchor.zig");

const fmt = core.exl3_format;
const Rig = rig.Rig;
const DeviceBuffer = @import("../memory.zig").DeviceBuffer;
const gpa = rig.gpa;
const at = rig.at;

fn checkDenseGnormM16(t: *Rig, rows: usize, halves: u32, seed: u64) !void {
    var rng: rig.Rng = .{ .state = seed };
    const k: usize = 4096;
    const n: usize = 2048;
    const sk: usize = exl3.splitK(n / 128, k);
    const w = fmt.Width{ .halves = @intCast(halves) };

    const hy = try gpa.alloc(f32, rows * k);
    defer gpa.free(hy);
    for (hy) |*v| v.* = (rng.unit() * 2.0 - 1.0) * 1.5;
    const hw = try gpa.alloc(f32, 128);
    defer gpa.free(hw);
    for (hw) |*v| v.* = 0.5 + rng.unit() * 0.5;
    const hz = try gpa.alloc(u16, rows * k);
    defer gpa.free(hz);
    for (hz) |*v| v.* = rig.bf16Bits((rng.unit() * 2.0 - 1.0) * 1.5);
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
    var dgn = try t.alloc(rows * k * 2);
    defer dgn.free();
    var dpart = try t.alloc(sk * rows * n * 4);
    defer dpart.free();
    var dref = try t.alloc(rows * n * 2);
    defer dref.free();
    var dgot = try t.alloc(rows * n * 2);
    defer dgot.free();

    const tr = exl3.stored(at(dtr), w.halves, n);
    const o = t.ops(&t.on);
    inline for ([_]@import("../ops/norms.zig").Gate{ .silu, .sigmoid }) |gate| {
        try o.gnormOut(at(dy), at(dw), .{ .ptr = at(dz), .kind = .bf16 }, .{ .ptr = at(dgn), .kind = .bf16 }, rows * (k / 128), 128, 1e-6, gate);
        try exl3.denseRotSplitK(&t.on, at(dgn), 2, at(dsuh), tr, at(dsvh), at(dref), at(dpart), t.on.exl3.flags, 2, rows, k, n, sk, t.stream.handle);
        for (0..3) |_| {
            try exl3.m5.denseRotSkGnormM16(&t.on, w.halves, .{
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
                .m = @intCast(rows),
                .k = @intCast(k),
                .n = @intCast(n),
                .sk = @intCast(sk),
            }, t.stream.handle);
        }
        try t.stream.synchronize();
        const ref = try rig.download(u16, dref);
        defer gpa.free(ref);
        const got = try rig.download(u16, dgot);
        defer gpa.free(got);
        try std.testing.expectEqualSlices(u16, ref, got);
    }
}

fn checkConvRingAb(t: *Rig, rows: usize, kind: c_int, seed: u64) !void {
    var rng: rig.Rng = .{ .state = seed };
    const kh: usize = 16;
    const vh: usize = 32;
    const kw: usize = kh * 128;
    const vw: usize = vh * 128;
    const ch: usize = 2 * kw + vw;
    const hidden: usize = 2048;
    const kernel: usize = 4;
    const max_win: usize = 16;

    const hx = try gpa.alloc(u16, rows * hidden);
    defer gpa.free(hx);
    for (hx) |*v| v.* = if (kind == 2) rig.bf16Bits((rng.unit() * 2.0 - 1.0) * 0.7) else rig.f16Bits((rng.unit() * 2.0 - 1.0) * 0.7);
    const hqkv = try gpa.alloc(u16, rows * ch);
    defer gpa.free(hqkv);
    for (hqkv) |*v| v.* = if (kind == 2) rig.bf16Bits((rng.unit() * 2.0 - 1.0) * 0.7) else rig.f16Bits((rng.unit() * 2.0 - 1.0) * 0.7);
    const hwa = try exl3_test.randomHalves(&rng, vh * hidden);
    defer gpa.free(hwa);
    const hwb = try exl3_test.randomHalves(&rng, vh * hidden);
    defer gpa.free(hwb);
    const hcw = try gpa.alloc(f32, ch * kernel);
    defer gpa.free(hcw);
    for (hcw) |*v| v.* = (rng.unit() * 2.0 - 1.0) * 0.3;
    const hqw = try gpa.alloc(f32, 128);
    defer gpa.free(hqw);
    const hkw = try gpa.alloc(f32, 128);
    defer gpa.free(hkw);
    for (hqw, hkw) |*a, *b| {
        a.* = 0.8 + rng.unit() * 0.4;
        b.* = 0.8 + rng.unit() * 0.4;
    }
    const halog = try gpa.alloc(f32, vh);
    defer gpa.free(halog);
    const hdt = try gpa.alloc(f32, vh);
    defer gpa.free(hdt);
    for (halog, hdt) |*a, *b| {
        a.* = -2.0 + rng.unit() * 2.0;
        b.* = (rng.unit() * 2.0 - 1.0) * 0.5;
    }

    var dx = try t.upload(hx);
    defer dx.free();
    var dqkv = try t.upload(hqkv);
    defer dqkv.free();
    var dwa = try t.upload(hwa);
    defer dwa.free();
    var dwb = try t.upload(hwb);
    defer dwb.free();
    var dcw = try t.upload(hcw);
    defer dcw.free();
    var dqw = try t.upload(hqw);
    defer dqw.free();
    var dkw = try t.upload(hkw);
    defer dkw.free();
    var dalog = try t.upload(halog);
    defer dalog.free();
    var ddt = try t.upload(hdt);
    defer ddt.free();

    const kept_floats = max_win * (kw + vw + 2 * vh);
    var dconv1 = try t.alloc((kernel - 1) * ch * 4);
    defer dconv1.free();
    var dconv2 = try t.alloc((kernel - 1) * ch * 4);
    defer dconv2.free();
    try dconv1.fill8(0);
    try dconv2.fill8(0);
    var dsamp1 = try t.alloc(max_win * ch * 4);
    defer dsamp1.free();
    var dsamp2 = try t.alloc(max_win * ch * 4);
    defer dsamp2.free();
    var dkept1 = try t.alloc(kept_floats * 4);
    defer dkept1.free();
    var dkept2 = try t.alloc(kept_floats * 4);
    defer dkept2.free();
    try dkept1.fill8(0);
    try dkept2.fill8(0);
    var dqn1 = try t.alloc(rows * kw * 4);
    defer dqn1.free();
    var dqn2 = try t.alloc(rows * kw * 4);
    defer dqn2.free();
    var da_out = try t.alloc(rows * vh * 2);
    defer da_out.free();
    var db_out = try t.alloc(rows * vh * 2);
    defer db_out.free();

    const first_h = [_]i32{0};
    const count_h = [_]i32{@intCast(rows)};
    const prevn_h = [_]i32{0};
    const pidx_h: [max_win]i32 = @splat(0);
    var dfirst = try t.upload(&first_h);
    defer dfirst.free();
    var dcount = try t.upload(&count_h);
    defer dcount.free();
    var dprevn = try t.upload(&prevn_h);
    defer dprevn.free();
    var dpidx = try t.upload(&pidx_h);
    defer dpidx.free();

    const slot1 = [_]anchor.AnchorSlot{.{ .state = 0, .conv = at(dconv1), .prev_kept = at(dkept1), .cur_kept = at(dkept1), .samples = at(dsamp1) }};
    const slot2 = [_]anchor.AnchorSlot{.{ .state = 0, .conv = at(dconv2), .prev_kept = at(dkept2), .cur_kept = at(dkept2), .samples = at(dsamp2) }};
    var dslot1 = try t.upload(&slot1);
    defer dslot1.free();
    var dslot2 = try t.upload(&slot2);
    defer dslot2.free();

    const r1: anchor.AnchorRound = .{ .layer_slots = at(dslot1), .first = at(dfirst), .count = at(dcount), .prev_n = at(dprevn), .prev_idx = at(dpidx) };
    const r2: anchor.AnchorRound = .{ .layer_slots = at(dslot2), .first = at(dfirst), .count = at(dcount), .prev_n = at(dprevn), .prev_idx = at(dpidx) };

    // Reference: plainPair + convSplitRing(x_in=0)
    try exl3.plainPair(&t.on, at(dx), kind, at(dwa), at(da_out), vh, at(dwb), at(db_out), vh, kind, rows, hidden, t.stream.handle);
    try t.on.tf_conv_split_ring(.{
        .x = at(dqkv),
        .kind = kind,
        .weight = at(dcw),
        .qn = at(dqn1),
        .channels = @intCast(ch),
        .kernel = @intCast(kernel),
        .kw = @intCast(kw),
        .vw = @intCast(vw),
        .qw = at(dqw),
        .kw_w = at(dkw),
        .eps = 1e-6,
        .norm = 128,
        .ga = at(da_out),
        .gb = at(db_out),
        .a_log = at(dalog),
        .dt_bias = at(ddt),
        .heads = @intCast(vh),
        .li = 0,
        .slots = 1,
        .max_window = max_win,
        .round = r1,
    }, t.stream.handle);

    // Fused: convSplitRing(x_in=x, ga=wa, gb=wb, x_k=hidden)
    try t.on.tf_conv_split_ring(.{
        .x = at(dqkv),
        .kind = kind,
        .weight = at(dcw),
        .qn = at(dqn2),
        .channels = @intCast(ch),
        .kernel = @intCast(kernel),
        .kw = @intCast(kw),
        .vw = @intCast(vw),
        .qw = at(dqw),
        .kw_w = at(dkw),
        .eps = 1e-6,
        .norm = 128,
        .ga = at(dwa),
        .gb = at(dwb),
        .a_log = at(dalog),
        .dt_bias = at(ddt),
        .heads = @intCast(vh),
        .li = 0,
        .slots = 1,
        .max_window = max_win,
        .round = r2,
        .x_in = at(dx),
        .x_k = @intCast(hidden),
    }, t.stream.handle);
    try t.stream.synchronize();

    const k1 = try rig.download(u32, dkept1);
    defer gpa.free(k1);
    const k2 = try rig.download(u32, dkept2);
    defer gpa.free(k2);
    try std.testing.expectEqualSlices(u32, k1, k2);
    const q1 = try rig.download(u32, dqn1);
    defer gpa.free(q1);
    const q2 = try rig.download(u32, dqn2);
    defer gpa.free(q2);
    try std.testing.expectEqualSlices(u32, q1, q2);
}

fn checkMoeVerifyFused(t: *Rig, rows: usize, widths: []const u32, seed: u64) !void {
    var rng: rig.Rng = .{ .state = seed };
    const e_routed: usize = 32;
    const e_tot: usize = e_routed + 1;
    const top_k: usize = 8;
    const slots: usize = top_k + 1;
    const d: usize = 2048;
    const inter: usize = 512;
    const sk: usize = 4;
    const pairs: usize = rows * slots;
    const max_u: usize = @min(e_tot, pairs);
    const limit: f32 = 7.0;

    var bufs: std.ArrayList(DeviceBuffer) = .empty;
    defer {
        for (bufs.items) |*b| b.free();
        bufs.deinit(gpa);
    }
    const keep = struct {
        fn add(list: *std.ArrayList(DeviceBuffer), b: DeviceBuffer) !u64 {
            try list.append(gpa, b);
            return at(b);
        }
    }.add;

    const upHalves = struct {
        fn go(rig_p: *Rig, r: *rig.Rng, list: *std.ArrayList(DeviceBuffer), len: usize) !u64 {
            const h = try exl3_test.randomHalves(r, len);
            defer gpa.free(h);
            const b = try rig_p.upload(h);
            try list.append(gpa, b);
            return at(b);
        }
    }.go;
    const suh_g = try upHalves(t, &rng, &bufs, e_tot * d);
    const suh_u = try upHalves(t, &rng, &bufs, e_tot * d);
    const svh_g = try upHalves(t, &rng, &bufs, e_tot * inter);
    const svh_u = try upHalves(t, &rng, &bufs, e_tot * inter);
    const suh_d = try upHalves(t, &rng, &bufs, e_tot * inter);
    const svh_d = try upHalves(t, &rng, &bufs, e_tot * d);

    const tp_g_h = try gpa.alloc(u64, e_tot);
    defer gpa.free(tp_g_h);
    const tp_u_h = try gpa.alloc(u64, e_tot);
    defer gpa.free(tp_u_h);
    const tp_d_h = try gpa.alloc(u64, e_tot);
    defer gpa.free(tp_d_h);
    const k2_h = try gpa.alloc(i32, e_tot);
    defer gpa.free(k2_h);
    for (0..e_tot) |e| {
        const hv = if (e == e_routed) @as(u32, 16) else widths[e % widths.len];
        k2_h[e] = @intCast(hv);
        const w = fmt.Width{ .halves = @intCast(hv) };
        const wg = try exl3_test.randomTrellis(&rng, w, d, inter);
        defer gpa.free(wg);
        const wu = try exl3_test.randomTrellis(&rng, w, d, inter);
        defer gpa.free(wu);
        const wd = try exl3_test.randomTrellis(&rng, w, inter, d);
        defer gpa.free(wd);
        tp_g_h[e] = try keep(&bufs, try t.upload(wg));
        tp_u_h[e] = try keep(&bufs, try t.upload(wu));
        tp_d_h[e] = try keep(&bufs, try t.upload(wd));
    }
    const tp_g = try keep(&bufs, try t.upload(tp_g_h));
    const tp_u = try keep(&bufs, try t.upload(tp_u_h));
    const tp_d = try keep(&bufs, try t.upload(tp_d_h));
    const k2_d = try keep(&bufs, try t.upload(k2_h));

    const hx = try gpa.alloc(u16, rows * d);
    defer gpa.free(hx);
    for (hx) |*v| v.* = rig.bf16Bits((rng.unit() * 2.0 - 1.0) * 0.5);
    const hlog = try gpa.alloc(f32, rows * e_tot);
    defer gpa.free(hlog);
    for (hlog) |*v| v.* = (rng.unit() * 2.0 - 1.0) * 3.0;
    const dx = try keep(&bufs, try t.upload(hx));
    const dlog = try keep(&bufs, try t.upload(hlog));

    const dpick = try keep(&bufs, try t.alloc(pairs * 4));
    const dwts = try keep(&bufs, try t.alloc(pairs * 4));
    const duids = try keep(&bufs, try t.alloc(e_tot * 4));
    const duc = try keep(&bufs, try t.alloc(4));
    const dmem = try keep(&bufs, try t.alloc(e_tot * rows * 4));
    const dz = try keep(&bufs, try t.alloc(2 * sk * pairs * inter * 4));
    const dxd = try keep(&bufs, try t.alloc(pairs * inter * 2));
    const dy_ref = try keep(&bufs, try t.alloc(pairs * d * 4));
    const dy_got = try keep(&bufs, try t.alloc(pairs * d * 4));
    var dout_ref = try t.alloc(rows * d * 2);
    defer dout_ref.free();
    var dout_got = try t.alloc(rows * d * 2);
    defer dout_got.free();
    var dflags = try t.alloc(exl3.Fns.flags_cap * 4);
    defer dflags.free();
    try dflags.fill8(0);

    try exl3.moeSelectGroup(&t.on, dlog, dpick, dwts, duids, duc, dmem, rows, e_routed, top_k, true, rows, t.stream.handle);

    const gu_base: moe.FusedGateUpVerifyArgs = .{
        .x = dx,
        .suh_g = suh_g,
        .suh_u = suh_u,
        .tp_g = tp_g,
        .tp_u = tp_u,
        .k2_g = k2_d,
        .k2_u = k2_d,
        .uids = duids,
        .ucount = duc,
        .members = dmem,
        .z_gu = dz,
        .x_kind = 2,
        .k = @intCast(d),
        .n = @intCast(inter),
        .p = @intCast(pairs),
        .sk = @intCast(sk),
        .maxm = @intCast(rows),
        .slots = @intCast(slots),
        .strips = 0,
    };
    const dn_base: moe.FusedDownVerifyArgs = .{
        .z_gu = dz,
        .svh_g = svh_g,
        .svh_u = svh_u,
        .suh_d = suh_d,
        .tp_d = tp_d,
        .k2_d = k2_d,
        .svh_d = svh_d,
        .wts = 0,
        .uids = duids,
        .ucount = duc,
        .members = dmem,
        .y_out = dy_ref,
        .i = @intCast(inter),
        .d = @intCast(d),
        .p = @intCast(pairs),
        .sk_gu = @intCast(sk),
        .maxm = @intCast(rows),
        .strips = 0,
        .limit = limit,
    };
    const o = t.ops(&t.on);
    if (rows <= 8) {
        try exl3.moeGateUpFusedM4(&t.on, gu_base, max_u, t.stream.handle);
        try exl3.moeDownFusedM4(&t.on, dn_base, max_u, t.stream.handle);
    } else {
        try exl3.moeGateUpFusedM16(&t.on, gu_base, max_u, t.stream.handle);
        try moe.moeDownFusedM16(&t.on, dn_base, max_u, t.stream.handle);
    }
    try o.moeCombine(dy_ref, dwts, .{ .ptr = at(dout_ref), .kind = .bf16 }, rows, slots, d);

    var gu_f = gu_base;
    gu_f.svh_g = svh_g;
    gu_f.svh_u = svh_u;
    gu_f.suh_d = suh_d;
    gu_f.xd = dxd;
    gu_f.flags = at(dflags);
    gu_f.limit = limit;
    var dn_f = dn_base;
    dn_f.y_out = dy_got;
    dn_f.xd = dxd;
    dn_f.out = at(dout_got);
    dn_f.flags = at(dflags);
    dn_f.comb_wts = dwts;
    dn_f.out_kind = 2;
    dn_f.slots = @intCast(slots);

    for (0..3) |_| {
        if (rows <= 8) {
            try exl3.moeGateUpFusedM4(&t.on, gu_f, max_u, t.stream.handle);
            try exl3.moeDownFusedM4(&t.on, dn_f, max_u, t.stream.handle);
        } else {
            try exl3.moeGateUpFusedM16(&t.on, gu_f, max_u, t.stream.handle);
            try moe.moeDownFusedM16(&t.on, dn_f, max_u, t.stream.handle);
        }
    }
    try t.stream.synchronize();

    const ref = try rig.download(u16, dout_ref);
    defer gpa.free(ref);
    const got = try rig.download(u16, dout_got);
    defer gpa.free(got);
    try std.testing.expectEqualSlices(u16, ref, got);
    const flg = try rig.download(u32, dflags);
    defer gpa.free(flg);
    for (flg) |v| try std.testing.expectEqual(@as(u32, 0), v);
}

test "rc3h_x1: MoE verify fused epilogue + combine matches 3-launch bit-exact (M=2..16, k2=8/10/12/16)" {
    const t = try Rig.open(1 << 20);
    defer t.close();
    const widths = [_]u32{ 8, 10, 8, 12 };
    for ([_]usize{ 2, 4, 5, 8, 9, 16 }) |m| {
        try checkMoeVerifyFused(t, m, &widths, 0xA100 + m);
    }
}

test "rc3h_x1: denseRotSkGnormM16 matches gnormOut + denseRotSplitK bit-exact (M=2..16, k12 & k16)" {
    const t = try Rig.open(1 << 20);
    defer t.close();
    for ([_]usize{ 2, 4, 5, 8, 9, 16 }) |m| {
        try checkDenseGnormM16(t, m, 16, 0xB100 + m);
        try checkDenseGnormM16(t, m, 12, 0xB200 + m);
    }
}

test "rc3h_x1: conv_split_ring fused a/b matches plainPair + conv_split_ring bit-exact (M=2..16, bf16 & f16)" {
    const t = try Rig.open(1 << 20);
    defer t.close();
    for ([_]usize{ 2, 4, 8, 16 }) |m| {
        try checkConvRingAb(t, m, 2, 0xC100 + m);
        try checkConvRingAb(t, m, 1, 0xC200 + m);
    }
}
