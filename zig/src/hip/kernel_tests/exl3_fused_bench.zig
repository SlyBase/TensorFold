//! Cold 2K/4K/8K/32K stacked HC microbenchmark on R9700: plain vs M2 FP16 vs M3 opt-in INT8 WMMA.

const std = @import("std");
const DeviceBuffer = @import("../memory.zig").DeviceBuffer;
const Event = @import("../stream.zig").Event;
const rig = @import("rig.zig");
const exl3 = @import("../launches/exl3.zig");
const fus = @import("../launches/exl3_fused.zig");

const Rig = rig.Rig;
const at = rig.at;
const bf16_roof_tf: f64 = 157.9;
const int8_roof_tops: f64 = 315.8;
const dram_roof_gbs: f64 = 629.9;
/// 128 MiB flush buffer (> 2x R9700 64 MiB L2) scrubbed before every timed rep for cold measurements.
const flush_elems: usize = 32 * 1024 * 1024;

fn ptr(b: DeviceBuffer) ?*anyopaque {
    return @ptrFromInt(at(b));
}

fn ptrCF(b: DeviceBuffer) ?[*]const f32 {
    return @ptrFromInt(at(b));
}

fn median(vals: []f64) f64 {
    std.mem.sort(f64, vals, {}, std.sort.asc(f64));
    return vals[vals.len / 2];
}

fn flushL2(t: *Rig, fl_a: DeviceBuffer, fl_b: DeviceBuffer) !void {
    try t.on.tf_add(ptr(fl_a), ptr(fl_b), ptr(fl_a), 0, @intCast(flush_elems), t.stream.handle);
}

fn timeCold(
    t: *Rig,
    fl_a: DeviceBuffer,
    fl_b: DeviceBuffer,
    warmup: usize,
    reps: usize,
    ctx: anytype,
    comptime body: fn (@TypeOf(ctx)) anyerror!void,
) !f64 {
    var start = try Event.init(&t.r, true);
    defer start.deinit();
    var stop = try Event.init(&t.r, true);
    defer stop.deinit();
    for (0..warmup) |_| {
        try flushL2(t, fl_a, fl_b);
        try body(ctx);
    }
    try t.stream.synchronize();
    var samples: [11]f64 = undefined;
    const n = @min(reps, samples.len);
    for (0..n) |i| {
        try flushL2(t, fl_a, fl_b);
        try start.record(t.stream);
        try body(ctx);
        try stop.record(t.stream);
        try stop.synchronize();
        samples[i] = @as(f64, @floatCast(try start.elapsedMs(stop))) * 1000.0;
    }
    return median(samples[0..n]);
}

fn printRow(name: []const u8, us: f64, launches: usize, flops: f64, bytes: f64) void {
    const tf = if (us > 0) (flops / (us * 1e6)) else 0;
    const gbs = if (us > 0) (bytes / (us * 1e3)) else 0;
    std.debug.print(
        "{s:<36} {d:8.1} us | {d:2} lnch | {d:6.2} TF ({d:4.1}%) | {d:6.1} GB/s ({d:4.1}%)\n",
        .{ name, us, launches, tf, 100.0 * tf / bf16_roof_tf, gbs, 100.0 * gbs / dram_roof_gbs },
    );
}

fn printSummary(tag: []const u8, m: usize, fl_site: f64, roof_tf: f64, plain_ustok: f64, gdn: f64, qsa: f64, moe: f64) void {
    const fm: f64 = @floatFromInt(m);
    const tot_us = 30.0 * gdn + 10.0 * qsa + 40.0 * moe;
    const ustok = tot_us / fm;
    const tf = (80.0 * fl_site) / (tot_us * 1e6);
    std.debug.print(
        "  {s:<28} {d:6.2} us/tok | {d:6.2} TF ({d:4.1}% roof) | {d:5.1}x vs plain | GDN={d:.1} QSA={d:.1} MoE={d:.1} us\n",
        .{ tag, ustok, tf, 100.0 * tf / roof_tf, plain_ustok / ustok, gdn, qsa, moe },
    );
}

fn benchM(t: *Rig, fl_a: DeviceBuffer, fl_b: DeviceBuffer, m: usize, reps: usize) !void {
    const streams: usize = 4;
    const hidden: usize = 2048;
    const wide = streams * hidden; // 8192
    const low: usize = 256;
    const n_down: usize = low + streams; // 260
    const nb_h = hidden / 128; // 16

    var dh = try t.alloc(m * wide * 2);
    defer dh.free();
    var dx = try t.alloc(m * wide * 2);
    defer dx.free();
    var dbr = try t.alloc(m * hidden * 2);
    defer dbr.free();
    var dinj = try t.alloc(m * streams * 2);
    defer dinj.free();
    var dsc = try t.alloc(wide * 4);
    defer dsc.free();
    var dpart = try t.alloc(m * streams * nb_h * 4);
    defer dpart.free();
    var drinv = try t.alloc(m * streams * 4);
    defer drinv.free();
    var dwd = try t.alloc(n_down * wide * 2);
    defer dwd.free();
    var dwu = try t.alloc(wide * low * 2);
    defer dwu.free();
    var dz = try t.alloc(m * n_down * 4);
    defer dz.free();
    var dact = try t.alloc(m * low * 2);
    defer dact.free();
    var dg = try t.alloc(m * wide * 4);
    defer dg.free();
    var dmix = try t.alloc(m * hidden * 2);
    defer dmix.free();
    var dsuh = try t.alloc(hidden * 2);
    defer dsuh.free();
    var dxh0 = try t.alloc(m * hidden * 2);
    defer dxh0.free();
    var dxh1 = try t.alloc(m * hidden * 2);
    defer dxh1.free();
    var dxh2 = try t.alloc(m * hidden * 2);
    defer dxh2.free();
    var dxh3 = try t.alloc(m * hidden * 2);
    defer dxh3.free();
    var dwd_q = try t.alloc(n_down * wide);
    defer dwd_q.free();
    var dwd_sc = try t.alloc(n_down * (wide / 128) * 4);
    defer dwd_sc.free();
    var dwu_q = try t.alloc(wide * low);
    defer dwu_q.free();
    var dwu_sc = try t.alloc(wide * (low / 128) * 4);
    defer dwu_sc.free();
    var dact_q = try t.alloc(m * low);
    defer dact_q.free();
    var dact_sc = try t.alloc(m * (low / 128) * 4);
    defer dact_sc.free();

    const dn_args: fus.HcDownArgs = .{
        .h = at(dh),
        .part_sq = at(dpart),
        .scale = at(dsc),
        .rinv_out = at(drinv),
        .w = at(dwd),
        .act = at(dact),
        .inject = at(dinj),
        .kind = 2,
        .m = @intCast(m),
        .streams = streams,
        .hidden = hidden,
        .low = low,
        .nb_h = nb_h,
        .eps = 1e-6,
        .m0 = 0,
        .m_count = @intCast(m),
    };
    const up_gdn: fus.HcUpMixRotArgs = .{
        .act = at(dact),
        .w_up = at(dwu),
        .h = at(dh),
        .rinv = at(drinv),
        .scale = at(dsc),
        .mixed_out = at(dmix),
        .suh = .{ at(dsuh), at(dsuh), at(dsuh), at(dsuh) },
        .xh = .{ at(dxh0), at(dxh1), at(dxh2), at(dxh3) },
        .rot_count = 2,
        .kind = 2,
        .m = @intCast(m),
        .streams = streams,
        .hidden = hidden,
        .low = low,
        .m0 = 0,
        .m_count = @intCast(m),
    };
    const dn_i8: fus.HcDownI8Args = .{
        .h = at(dh),
        .part_sq = at(dpart),
        .scale = at(dsc),
        .rinv_out = at(drinv),
        .w_q = at(dwd_q),
        .w_sc = at(dwd_sc),
        .w_raw = at(dwd),
        .act = 0,
        .act_q = at(dact_q),
        .act_sc = at(dact_sc),
        .inject = at(dinj),
        .z_out = 0,
        .kind = 2,
        .w_kind = 1,
        .m = @intCast(m),
        .streams = streams,
        .hidden = hidden,
        .low = low,
        .nb_h = nb_h,
        .eps = 1e-6,
        .m0 = 0,
        .m_count = @intCast(m),
    };
    const up_i8_gdn: fus.HcUpI8Args = .{
        .act = at(dact),
        .act_q = at(dact_q),
        .act_sc = at(dact_sc),
        .w_up_q = at(dwu_q),
        .w_up_sc = at(dwu_sc),
        .h = at(dh),
        .rinv = at(drinv),
        .scale = at(dsc),
        .mixed_out = at(dmix),
        .g_out = 0,
        .suh = .{ at(dsuh), at(dsuh), at(dsuh), at(dsuh) },
        .xh = .{ at(dxh0), at(dxh1), at(dxh2), at(dxh3) },
        .rot_count = 2,
        .kind = 2,
        .m = @intCast(m),
        .streams = streams,
        .hidden = hidden,
        .low = low,
        .m0 = 0,
        .m_count = @intCast(m),
    };

    const Ctx = struct {
        t: *Rig,
        m: usize,
        dh: DeviceBuffer,
        dx: DeviceBuffer,
        dbr: DeviceBuffer,
        dinj: DeviceBuffer,
        dsc: DeviceBuffer,
        dpart: DeviceBuffer,
        dwd: DeviceBuffer,
        dwu: DeviceBuffer,
        dwd_q: DeviceBuffer,
        dwd_sc: DeviceBuffer,
        dwu_q: DeviceBuffer,
        dwu_sc: DeviceBuffer,
        dz: DeviceBuffer,
        dact: DeviceBuffer,
        dg: DeviceBuffer,
        dn: fus.HcDownArgs,
        up: fus.HcUpMixRotArgs,
        dn8: fus.HcDownI8Args,
        up8: fus.HcUpI8Args,
    };
    const ctx: Ctx = .{
        .t = t,
        .m = m,
        .dh = dh,
        .dx = dx,
        .dbr = dbr,
        .dinj = dinj,
        .dsc = dsc,
        .dpart = dpart,
        .dwd = dwd,
        .dwu = dwu,
        .dwd_q = dwd_q,
        .dwd_sc = dwd_sc,
        .dwu_q = dwu_q,
        .dwu_sc = dwu_sc,
        .dz = dz,
        .dact = dact,
        .dg = dg,
        .dn = dn_args,
        .up = up_gdn,
        .dn8 = dn_i8,
        .up8 = up_i8_gdn,
    };

    // Loader baseline (1 rep since ~0.7 TF) + hc_norm + hc_branch_sq
    const us_plain_dn = try timeCold(t, fl_a, fl_b, 0, 1, ctx, struct {
        fn run(c: Ctx) !void {
            try exl3.plain(&c.t.on, at(c.dx), 2, at(c.dwd), at(c.dz), 0, c.m, 260, 8192, c.t.stream.handle);
        }
    }.run);
    const us_plain_up = try timeCold(t, fl_a, fl_b, 0, 1, ctx, struct {
        fn run(c: Ctx) !void {
            try exl3.plain(&c.t.on, at(c.dact), 2, at(c.dwu), at(c.dg), 0, c.m, 8192, 256, c.t.stream.handle);
        }
    }.run);
    const us_hc_norm = try timeCold(t, fl_a, fl_b, 1, reps, ctx, struct {
        fn run(c: Ctx) !void {
            try c.t.on.fn_hc_norm(ptr(c.dh), ptr(c.dbr), ptr(c.dinj), ptr(c.dh), ptr(c.dx), ptrCF(c.dsc), 2, @intCast(c.m), 4, 2048, 1e-6, c.t.stream.handle);
        }
    }.run);
    const us_hc_br_sq = try timeCold(t, fl_a, fl_b, 1, reps, ctx, struct {
        fn run(c: Ctx) !void {
            try fus.hcBranchSq(&c.t.on, .{ .h = at(c.dh), .branch = at(c.dbr), .inject = at(c.dinj), .part_sq = at(c.dpart), .kind = 2, .m = @intCast(c.m), .d = 2048, .streams = 4, .m0 = 0 }, c.m, c.t.stream.handle);
        }
    }.run);

    // M1/M2 FP16 baselines + M3 INT8 WMMA candidates
    const us_m2_dn = try timeCold(t, fl_a, fl_b, 1, reps, ctx, struct {
        fn run(c: Ctx) !void {
            try fus.hcDownGates(&c.t.on, 1, c.dn, c.t.stream.handle);
        }
    }.run);
    const us_m2_up_moe = try timeCold(t, fl_a, fl_b, 1, reps, ctx, struct {
        fn run(c: Ctx) !void {
            var u = c.up;
            u.rot_count = 0;
            try fus.hcUpMixRot(&c.t.on, 1, u, c.t.stream.handle);
        }
    }.run);
    const us_m2_gdn = try timeCold(t, fl_a, fl_b, 1, reps, ctx, struct {
        fn run(c: Ctx) !void {
            try fus.hcDownGates(&c.t.on, 1, c.dn, c.t.stream.handle);
            try fus.hcUpMixRot(&c.t.on, 1, c.up, c.t.stream.handle);
        }
    }.run);
    const us_m2_qsa = try timeCold(t, fl_a, fl_b, 1, reps, ctx, struct {
        fn run(c: Ctx) !void {
            var u = c.up;
            u.mixed_out = 0;
            u.rot_count = 4;
            try fus.hcDownGates(&c.t.on, 1, c.dn, c.t.stream.handle);
            try fus.hcUpMixRot(&c.t.on, 1, u, c.t.stream.handle);
        }
    }.run);
    const us_m2_moe = try timeCold(t, fl_a, fl_b, 1, reps, ctx, struct {
        fn run(c: Ctx) !void {
            var u = c.up;
            u.rot_count = 0;
            try fus.hcDownGates(&c.t.on, 1, c.dn, c.t.stream.handle);
            try fus.hcUpMixRot(&c.t.on, 1, u, c.t.stream.handle);
        }
    }.run);

    // M3 final INT8 path: auto dispatch (m64_ws32 @ M<=2048, n256 2WG @ M>=4096) + per-128 fast-FWHT up.
    const us_qw = try timeCold(t, fl_a, fl_b, 1, reps, ctx, struct {
        fn run(c: Ctx) !void {
            try fus.hcQuantRowsI8(&c.t.on, .{ .src = at(c.dwd), .dst_q = at(c.dwd_q), .dst_sc = at(c.dwd_sc), .kind = 1, .rows = 260, .k = 8192 }, c.t.stream.handle);
            try fus.hcQuantRowsI8(&c.t.on, .{ .src = at(c.dwu), .dst_q = at(c.dwu_q), .dst_sc = at(c.dwu_sc), .kind = 1, .rows = 8192, .k = 256 }, c.t.stream.handle);
        }
    }.run);
    const us_i8_dn128 = try timeCold(t, fl_a, fl_b, 1, reps, ctx, struct {
        fn run(c: Ctx) !void {
            try fus.hcDownGatesI8(&c.t.on, .n128, c.dn8, c.t.stream.handle);
        }
    }.run);
    const us_i8_dn256 = try timeCold(t, fl_a, fl_b, 1, reps, ctx, struct {
        fn run(c: Ctx) !void {
            try fus.hcDownGatesI8(&c.t.on, .n256, c.dn8, c.t.stream.handle);
        }
    }.run);
    const us_i8_dnm64 = try timeCold(t, fl_a, fl_b, 1, reps, ctx, struct {
        fn run(c: Ctx) !void {
            try fus.hcDownGatesI8(&c.t.on, .m64, c.dn8, c.t.stream.handle);
        }
    }.run);
    const us_i8_up_gdn = try timeCold(t, fl_a, fl_b, 1, reps, ctx, struct {
        fn run(c: Ctx) !void {
            try fus.hcUpMixRotI8(&c.t.on, c.up8, c.t.stream.handle);
        }
    }.run);
    const us_i8_up_qsa = try timeCold(t, fl_a, fl_b, 1, reps, ctx, struct {
        fn run(c: Ctx) !void {
            var u = c.up8;
            u.mixed_out = 0;
            u.rot_count = 4;
            try fus.hcUpMixRotI8(&c.t.on, u, c.t.stream.handle);
        }
    }.run);
    const us_i8_up_moe = try timeCold(t, fl_a, fl_b, 1, reps, ctx, struct {
        fn run(c: Ctx) !void {
            var u = c.up8;
            u.rot_count = 0;
            try fus.hcUpMixRotI8(&c.t.on, u, c.t.stream.handle);
        }
    }.run);
    const us_i8_auto_gdn = try timeCold(t, fl_a, fl_b, 1, reps, ctx, struct {
        fn run(c: Ctx) !void {
            try fus.hcDownGatesI8(&c.t.on, .auto, c.dn8, c.t.stream.handle);
            try fus.hcUpMixRotI8(&c.t.on, c.up8, c.t.stream.handle);
        }
    }.run);
    const us_i8_auto_qsa = try timeCold(t, fl_a, fl_b, 1, reps, ctx, struct {
        fn run(c: Ctx) !void {
            var u = c.up8;
            u.mixed_out = 0;
            u.rot_count = 4;
            try fus.hcDownGatesI8(&c.t.on, .auto, c.dn8, c.t.stream.handle);
            try fus.hcUpMixRotI8(&c.t.on, u, c.t.stream.handle);
        }
    }.run);
    const us_i8_auto_moe = try timeCold(t, fl_a, fl_b, 1, reps, ctx, struct {
        fn run(c: Ctx) !void {
            var u = c.up8;
            u.rot_count = 0;
            try fus.hcDownGatesI8(&c.t.on, .auto, c.dn8, c.t.stream.handle);
            try fus.hcUpMixRotI8(&c.t.on, u, c.t.stream.handle);
        }
    }.run);

    const fm: f64 = @floatFromInt(m);
    const fl_dn = 2.0 * fm * @as(f64, @floatFromInt(n_down)) * @as(f64, @floatFromInt(wide));
    const fl_up = 2.0 * fm * @as(f64, @floatFromInt(wide)) * @as(f64, @floatFromInt(low));
    const fl_site = fl_dn + fl_up;
    const b_dn = fm * (@as(f64, @floatFromInt(wide + n_down))) * 2.0 + @as(f64, @floatFromInt(n_down * wide * 2));
    const b_up_gdn = fm * (@as(f64, @floatFromInt(low + wide + 3 * hidden))) * 2.0 + @as(f64, @floatFromInt(wide * low * 2));
    const b_up_qsa = fm * (@as(f64, @floatFromInt(low + wide + 4 * hidden))) * 2.0 + @as(f64, @floatFromInt(wide * low * 2));
    const b_up_moe = fm * (@as(f64, @floatFromInt(low + wide + hidden))) * 2.0 + @as(f64, @floatFromInt(wide * low * 2));
    const plain_ustok = 80.0 * (us_plain_dn + us_plain_up) / fm;

    std.debug.print("\n================ COLD L2 M3 FINAL INT8 BENCH: M = {d} (Qwen4-35B-A3B, N_down={d}) ================\n", .{ m, n_down });
    printRow("LOADER  tf_exl3_plain down+up", us_plain_dn + us_plain_up, 2, fl_site, b_up_moe);
    printRow("FUSED   hc_branch_sq (post-MoE)", us_hc_br_sq, 1, 0, fm * (8192.0 * 4.0 + 2048.0 * 2.0));
    printRow("M3  quant_w (wd + wu per-128)", us_qw, 2, 0, @as(f64, @floatFromInt((n_down * wide + wide * low) * 3)));
    printRow("M2  down  FP16 BK=64 2WG", us_m2_dn, 1, fl_dn, b_dn);
    printRow("M3  down  INT8 n128  (64x128)", us_i8_dn128, 1, fl_dn, b_dn);
    printRow("M3  down  INT8 n256  (32x256 2WG)", us_i8_dn256, 1, fl_dn, b_dn);
    printRow("M3  down  INT8 m64   (64x256 ws32)", us_i8_dnm64, 1, fl_dn, b_dn);
    printRow("M2  up    FP16 MoE   (2WG 1pass)", us_m2_up_moe, 1, fl_up, b_up_moe);
    printRow("M3  up    INT8 GDN   (fast FWHT)", us_i8_up_gdn, 1, fl_up, b_up_gdn);
    printRow("M3  up    INT8 QSA   (fast FWHT)", us_i8_up_qsa, 1, fl_up, b_up_qsa);
    printRow("M3  up    INT8 MoE   (fast FWHT)", us_i8_up_moe, 1, fl_up, b_up_moe);
    std.debug.print("--> 40-LAYER HC SUMMARY @ M={d} (plain={d:.2} us/tok, HC_ew: {d:.2} -> {d:.2} us/tok):\n", .{
        m, plain_ustok, 80.0 * us_hc_norm / fm, 40.0 * us_hc_br_sq / fm,
    });
    printSummary("M2  FP16 BK=64 prod", m, fl_site, bf16_roof_tf, plain_ustok, us_m2_gdn, us_m2_qsa, us_m2_moe);
    printSummary("M3  INT8 auto  (pre-q)", m, fl_site, int8_roof_tops, plain_ustok, us_i8_auto_gdn, us_i8_auto_qsa, us_i8_auto_moe);
    printSummary("M3  INT8 auto  (+dyn qw)", m, fl_site, int8_roof_tops, plain_ustok, us_i8_auto_gdn + us_qw, us_i8_auto_qsa + us_qw, us_i8_auto_moe + us_qw);
}

test "Lane I cold Qwen4-35B-A3B fused HC M3 final INT8 benchmark" {
    const t = try Rig.open(1 << 20);
    defer t.close();
    var fl_a = try t.alloc(flush_elems * 4);
    defer fl_a.free();
    var fl_b = try t.alloc(flush_elems * 4);
    defer fl_b.free();

    try benchM(t, fl_a, fl_b, 2048, 7);
    try benchM(t, fl_a, fl_b, 4096, 7);
    try benchM(t, fl_a, fl_b, 8192, 7);
    try benchM(t, fl_a, fl_b, 32768, 3);
}
