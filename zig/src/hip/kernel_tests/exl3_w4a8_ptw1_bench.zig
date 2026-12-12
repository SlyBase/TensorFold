//! Cold L2 M=4096/8192 head-to-head dense benchmark: FP16 vs FP8 vs Lane A W4A8 vs W4A8 PTW=1 (and PTW=2 probe).

const std = @import("std");
const core = @import("core");
const DeviceBuffer = @import("../memory.zig").DeviceBuffer;
const Event = @import("../stream.zig").Event;
const rig = @import("rig.zig");
const pre = @import("../launches/exl3_prefill.zig");
const fus = @import("../launches/exl3_fused.zig");
const fp8 = @import("../launches/exl3_fp8.zig");
const w4a8 = @import("../launches/exl3_w4a8.zig");
const ptw1 = @import("../launches/exl3_w4a8_ptw1.zig");
const fmt = core.exl3_format;

const Rig = rig.Rig;
const at = rig.at;
const i8_roof: f64 = 315.8;
const fp8_roof: f64 = 366.4;
const fp16_roof: f64 = 157.9;
const flush_elems: usize = 32 * 1024 * 1024;

fn ptr(b: DeviceBuffer) ?*anyopaque {
    return @ptrFromInt(at(b));
}

fn median(vals: []f64) f64 {
    std.mem.sort(f64, vals, {}, std.sort.asc(f64));
    return vals[vals.len / 2];
}

fn flushL2(t: *Rig, fl_a: DeviceBuffer, fl_b: DeviceBuffer) !void {
    try t.on.tf_add(ptr(fl_a), ptr(fl_b), ptr(fl_a), 0, @intCast(flush_elems), t.stream.handle);
}

fn timeCold(t: *Rig, fl_a: DeviceBuffer, fl_b: DeviceBuffer, reps: usize, ctx: anytype, comptime body: fn (@TypeOf(ctx)) anyerror!void) !f64 {
    var start = try Event.init(&t.r, true);
    defer start.deinit();
    var stop = try Event.init(&t.r, true);
    defer stop.deinit();
    try flushL2(t, fl_a, fl_b);
    try body(ctx);
    try t.stream.synchronize();
    var samples: [9]f64 = undefined;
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

fn show(label: []const u8, us: f64, flops: f64, roof: f64) void {
    const tf = if (us > 0) flops / (us * 1e6) else 0;
    std.debug.print("  {s:<34} {d:7.1} us | {d:6.1} TF ({d:4.1}% roof)\n", .{ label, us, tf, 100.0 * tf / roof });
}

fn benchM(t: *Rig, fl_a: DeviceBuffer, fl_b: DeviceBuffer, m: usize, reps: usize) !void {
    const halves: u32 = 12;
    const w = fmt.Width{ .halves = halves };
    const tw: i64 = @intCast(w.tileWords() / 2);

    var dx4 = try t.alloc(m * 4096 * 2);
    defer dx4.free();
    var dxh0 = try t.alloc(m * 4096 * 2);
    defer dxh0.free();
    var dxh1 = try t.alloc(m * 2048 * 2);
    defer dxh1.free();
    var dxh2 = try t.alloc(m * 2048 * 2);
    defer dxh2.free();
    var dxh3 = try t.alloc(m * 2048 * 2);
    defer dxh3.free();
    var dxh8_0 = try t.alloc(m * 4096);
    defer dxh8_0.free();
    var dxh8_1 = try t.alloc(m * 2048);
    defer dxh8_1.free();
    var dxh8_2 = try t.alloc(m * 2048);
    defer dxh8_2.free();
    var dxh8_3 = try t.alloc(m * 2048);
    defer dxh8_3.free();
    var dxa0 = try t.alloc(m * 32 * 4);
    defer dxa0.free();
    var dxa1 = try t.alloc(m * 16 * 4);
    defer dxa1.free();
    var dxa2 = try t.alloc(m * 16 * 4);
    defer dxa2.free();
    var dxa3 = try t.alloc(m * 16 * 4);
    defer dxa3.free();
    var dxsc0 = try t.alloc(m * 4);
    defer dxsc0.free();
    var dxsm0 = try t.alloc(m * 4);
    defer dxsm0.free();
    var dh = try t.alloc(m * 8192 * 2);
    defer dh.free();
    var dinj = try t.alloc(m * 4 * 2);
    defer dinj.free();
    var dpart = try t.alloc(m * 4 * 16 * 4);
    defer dpart.free();
    var dact = try t.alloc(m * 384 * 2);
    defer dact.free();
    var dwup = try t.alloc(4 * 2048 * 384 * 2);
    defer dwup.free();
    var drinv = try t.alloc(m * 4 * 4);
    defer drinv.free();
    var dsc_hc = try t.alloc(4 * 2048 * 4);
    defer dsc_hc.free();
    var dsuh4 = try t.alloc(4096 * 2);
    defer dsuh4.free();
    var dsvh8 = try t.alloc(8192 * 2);
    defer dsvh8.free();
    var dt_qkv = try t.alloc((2048 / 16) * (8192 / 16) * w.tileWords() * 2);
    defer dt_qkv.free();
    var dt_z = try t.alloc((2048 / 16) * (4096 / 16) * w.tileWords() * 2);
    defer dt_z.free();
    var dt_out = try t.alloc((4096 / 16) * (2048 / 16) * w.tileWords() * 2);
    defer dt_out.free();
    var dy_qkv = try t.alloc(m * 8192 * 2);
    defer dy_qkv.free();
    var dy_z = try t.alloc(m * 4096 * 2);
    defer dy_z.free();
    var dy_k = try t.alloc(m * 512 * 2);
    defer dy_k.free();
    var dy_v = try t.alloc(m * 512 * 2);
    defer dy_v.free();
    var dy_idx = try t.alloc(m * 640 * 2);
    defer dy_idx.free();
    var dmix = try t.alloc(m * 2048 * 2);
    defer dmix.free();

    const gdn_in16: pre.DenseGroupArgs = .{
        .mats = .{
            .{ .xh = at(dxh0), .t = at(dt_qkv), .stride_k = (8192 / 16) * tw, .stride_nb = 8 * tw, .svh = at(dsvh8), .y = at(dy_qkv), .y_kind = 2, .n = 8192 },
            .{ .xh = at(dxh1), .t = at(dt_z), .stride_k = (4096 / 16) * tw, .stride_nb = 8 * tw, .svh = at(dsvh8), .y = at(dy_z), .y_kind = 2, .n = 4096 },
            std.mem.zeroes(pre.DenseMat),
            std.mem.zeroes(pre.DenseMat),
        },
        .count = 2,
        .m = @intCast(m),
        .k = 2048,
        .m0 = 0,
        .m_count = @intCast(m),
        .nb0 = 0,
    };
    const gdn_in8: fp8.DenseGroupArgs = .{
        .mats = .{
            .{ .xh_fp8 = at(dxh8_0), .xa_blk = at(dxa0), .t = at(dt_qkv), .stride_k = (8192 / 16) * tw, .stride_nb = 8 * tw, .svh = at(dsvh8), .y = at(dy_qkv), .y_kind = 2, .n = 8192 },
            .{ .xh_fp8 = at(dxh8_1), .xa_blk = at(dxa1), .t = at(dt_z), .stride_k = (4096 / 16) * tw, .stride_nb = 8 * tw, .svh = at(dsvh8), .y = at(dy_z), .y_kind = 2, .n = 4096 },
            std.mem.zeroes(fp8.DenseMat),
            std.mem.zeroes(fp8.DenseMat),
        },
        .count = 2,
        .m = @intCast(m),
        .k = 2048,
        .m0 = 0,
        .m_count = @intCast(m),
        .nb0 = 0,
    };
    const gdn_i8: w4a8.DenseGroupArgs = .{
        .mats = .{
            .{ .xq = at(dxh8_0), .x_scale = at(dxsc0), .x_sum = at(dxsm0), .t = at(dt_qkv), .stride_k = (8192 / 16) * tw, .stride_nb = 8 * tw, .svh = at(dsvh8), .y = at(dy_qkv), .y_kind = 2, .n = 8192 },
            .{ .xq = at(dxh8_1), .x_scale = at(dxsc0), .x_sum = at(dxsm0), .t = at(dt_z), .stride_k = (4096 / 16) * tw, .stride_nb = 8 * tw, .svh = at(dsvh8), .y = at(dy_z), .y_kind = 2, .n = 4096 },
            std.mem.zeroes(w4a8.DenseMat),
            std.mem.zeroes(w4a8.DenseMat),
        },
        .count = 2,
        .m = @intCast(m),
        .k = 2048,
        .m0 = 0,
        .m_count = @intCast(m),
        .nb0 = 0,
    };
    const qsa_in16: pre.DenseGroupArgs = .{
        .mats = .{
            .{ .xh = at(dxh0), .t = at(dt_qkv), .stride_k = (8192 / 16) * tw, .stride_nb = 8 * tw, .svh = at(dsvh8), .y = at(dy_qkv), .y_kind = 2, .n = 8192 },
            .{ .xh = at(dxh1), .t = at(dt_z), .stride_k = (512 / 16) * tw, .stride_nb = 8 * tw, .svh = at(dsvh8), .y = at(dy_k), .y_kind = 2, .n = 512 },
            .{ .xh = at(dxh2), .t = at(dt_z), .stride_k = (512 / 16) * tw, .stride_nb = 8 * tw, .svh = at(dsvh8), .y = at(dy_v), .y_kind = 2, .n = 512 },
            .{ .xh = at(dxh3), .t = at(dt_z), .stride_k = (640 / 16) * tw, .stride_nb = 8 * tw, .svh = at(dsvh8), .y = at(dy_idx), .y_kind = 2, .n = 640 },
        },
        .count = 4,
        .m = @intCast(m),
        .k = 2048,
        .m0 = 0,
        .m_count = @intCast(m),
        .nb0 = 0,
    };
    const qsa_in8: fp8.DenseGroupArgs = .{
        .mats = .{
            .{ .xh_fp8 = at(dxh8_0), .xa_blk = at(dxa0), .t = at(dt_qkv), .stride_k = (8192 / 16) * tw, .stride_nb = 8 * tw, .svh = at(dsvh8), .y = at(dy_qkv), .y_kind = 2, .n = 8192 },
            .{ .xh_fp8 = at(dxh8_1), .xa_blk = at(dxa1), .t = at(dt_z), .stride_k = (512 / 16) * tw, .stride_nb = 8 * tw, .svh = at(dsvh8), .y = at(dy_k), .y_kind = 2, .n = 512 },
            .{ .xh_fp8 = at(dxh8_2), .xa_blk = at(dxa2), .t = at(dt_z), .stride_k = (512 / 16) * tw, .stride_nb = 8 * tw, .svh = at(dsvh8), .y = at(dy_v), .y_kind = 2, .n = 512 },
            .{ .xh_fp8 = at(dxh8_3), .xa_blk = at(dxa3), .t = at(dt_z), .stride_k = (640 / 16) * tw, .stride_nb = 8 * tw, .svh = at(dsvh8), .y = at(dy_idx), .y_kind = 2, .n = 640 },
        },
        .count = 4,
        .m = @intCast(m),
        .k = 2048,
        .m0 = 0,
        .m_count = @intCast(m),
        .nb0 = 0,
    };
    const qsa_i8: w4a8.DenseGroupArgs = .{
        .mats = .{
            .{ .xq = at(dxh8_0), .x_scale = at(dxsc0), .x_sum = at(dxsm0), .t = at(dt_qkv), .stride_k = (8192 / 16) * tw, .stride_nb = 8 * tw, .svh = at(dsvh8), .y = at(dy_qkv), .y_kind = 2, .n = 8192 },
            .{ .xq = at(dxh8_1), .x_scale = at(dxsc0), .x_sum = at(dxsm0), .t = at(dt_z), .stride_k = (512 / 16) * tw, .stride_nb = 8 * tw, .svh = at(dsvh8), .y = at(dy_k), .y_kind = 2, .n = 512 },
            .{ .xq = at(dxh8_2), .x_scale = at(dxsc0), .x_sum = at(dxsm0), .t = at(dt_z), .stride_k = (512 / 16) * tw, .stride_nb = 8 * tw, .svh = at(dsvh8), .y = at(dy_v), .y_kind = 2, .n = 512 },
            .{ .xq = at(dxh8_3), .x_scale = at(dxsc0), .x_sum = at(dxsm0), .t = at(dt_z), .stride_k = (640 / 16) * tw, .stride_nb = 8 * tw, .svh = at(dsvh8), .y = at(dy_idx), .y_kind = 2, .n = 640 },
        },
        .count = 4,
        .m = @intCast(m),
        .k = 2048,
        .m0 = 0,
        .m_count = @intCast(m),
        .nb0 = 0,
    };
    const out16: fus.DenseFusedArgs = .{
        .xh = at(dxh0),
        .t = at(dt_out),
        .stride_k = (2048 / 16) * tw,
        .stride_nb = 8 * tw,
        .svh = at(dsvh8),
        .rinv = 0,
        .out = at(dh),
        .aux = at(dinj),
        .row_gate = 0,
        .part_sq = at(dpart),
        .kind = 2,
        .epi_mode = @backingInt(fus.EpiMode.hc_write),
        .streams = 4,
        .gate_stride = 1,
        .gate_off = 0,
        .m = @intCast(m),
        .k = 4096,
        .n = 2048,
        .m0 = 0,
        .m_count = @intCast(m),
        .nb0 = 0,
    };
    const out8: fp8.DenseFusedArgs = .{
        .xh_fp8 = at(dxh8_0),
        .xa_blk = at(dxa0),
        .t = at(dt_out),
        .stride_k = (2048 / 16) * tw,
        .stride_nb = 8 * tw,
        .svh = at(dsvh8),
        .rinv = 0,
        .out = at(dh),
        .aux = at(dinj),
        .row_gate = 0,
        .part_sq = at(dpart),
        .kind = 2,
        .epi_mode = @backingInt(fus.EpiMode.hc_write),
        .streams = 4,
        .gate_stride = 1,
        .gate_off = 0,
        .m = @intCast(m),
        .k = 4096,
        .n = 2048,
        .m0 = 0,
        .m_count = @intCast(m),
        .nb0 = 0,
    };
    const out_i8_unfused: w4a8.DenseArgs = .{
        .mat = .{ .xq = at(dxh8_0), .x_scale = at(dxsc0), .x_sum = at(dxsm0), .t = at(dt_out), .stride_k = (2048 / 16) * tw, .stride_nb = 8 * tw, .svh = at(dsvh8), .y = at(dmix), .y_kind = 2, .n = 2048 },
        .m = @intCast(m),
        .k = 4096,
        .m0 = 0,
        .m_count = @intCast(m),
        .nb0 = 0,
    };
    const out_ptw1: ptw1.DenseHcArgs = .{
        .xq = at(dxh8_0),
        .x_scale = at(dxsc0),
        .x_sum = at(dxsm0),
        .t = at(dt_out),
        .stride_k = (2048 / 16) * tw,
        .stride_nb = 8 * tw,
        .svh = at(dsvh8),
        .h = at(dh),
        .inject = at(dinj),
        .part_sq = at(dpart),
        .kind = 2,
        .streams = 4,
        .m = @intCast(m),
        .k = 4096,
        .n = 2048,
        .m0 = 0,
        .m_count = @intCast(m),
        .nb0 = 0,
    };
    const rot_gdn: w4a8.RotGroupArgs = .{
        .x = at(dmix),
        .x_kind = 2,
        .suh = .{ at(dsuh4), at(dsuh4), 0, 0 },
        .xq = .{ at(dxh8_0), at(dxh8_1), 0, 0 },
        .x_scale = .{ at(dxsc0), at(dxsc0), 0, 0 },
        .x_sum = .{ at(dxsm0), at(dxsm0), 0, 0 },
        .count = 2,
        .m = @intCast(m),
        .k = 2048,
        .m0 = 0,
    };
    const rot_qsa: w4a8.RotGroupArgs = .{
        .x = at(dmix),
        .x_kind = 2,
        .suh = .{ at(dsuh4), at(dsuh4), at(dsuh4), at(dsuh4) },
        .xq = .{ at(dxh8_0), at(dxh8_1), at(dxh8_2), at(dxh8_3) },
        .x_scale = .{ at(dxsc0), at(dxsc0), at(dxsc0), at(dxsc0) },
        .x_sum = .{ at(dxsm0), at(dxsm0), at(dxsm0), at(dxsm0) },
        .count = 4,
        .m = @intCast(m),
        .k = 2048,
        .m0 = 0,
    };
    const rot_out: w4a8.RotGroupArgs = .{
        .x = at(dx4),
        .x_kind = 2,
        .suh = .{ at(dsuh4), 0, 0, 0 },
        .xq = .{ at(dxh8_0), 0, 0, 0 },
        .x_scale = .{ at(dxsc0), 0, 0, 0 },
        .x_sum = .{ at(dxsm0), 0, 0, 0 },
        .count = 1,
        .m = @intCast(m),
        .k = 4096,
        .m0 = 0,
    };
    const hc_up0: fus.HcUpMixRotArgs = .{
        .act = at(dact),
        .w_up = at(dwup),
        .h = at(dh),
        .rinv = at(drinv),
        .scale = at(dsc_hc),
        .mixed_out = at(dmix),
        .suh = .{ 0, 0, 0, 0 },
        .xh = .{ 0, 0, 0, 0 },
        .rot_count = 0,
        .kind = 2,
        .m = @intCast(m),
        .streams = 4,
        .hidden = 2048,
        .low = 384,
        .m0 = 0,
        .m_count = @intCast(m),
    };
    const hc_up2_fp8: fus.HcUpMixRotFp8Args = .{
        .act = at(dact),
        .w_up = at(dwup),
        .h = at(dh),
        .rinv = at(drinv),
        .scale = at(dsc_hc),
        .mixed_out = at(dmix),
        .suh = .{ at(dsuh4), at(dsuh4), 0, 0 },
        .xh_fp8 = .{ at(dxh8_0), at(dxh8_1), 0, 0 },
        .xa_blk = .{ at(dxa0), at(dxa1), 0, 0 },
        .rot_count = 2,
        .kind = 2,
        .m = @intCast(m),
        .streams = 4,
        .hidden = 2048,
        .low = 384,
        .m0 = 0,
        .m_count = @intCast(m),
    };
    const hc_up4_fp8: fus.HcUpMixRotFp8Args = .{
        .act = at(dact),
        .w_up = at(dwup),
        .h = at(dh),
        .rinv = at(drinv),
        .scale = at(dsc_hc),
        .mixed_out = 0,
        .suh = .{ at(dsuh4), at(dsuh4), at(dsuh4), at(dsuh4) },
        .xh_fp8 = .{ at(dxh8_0), at(dxh8_1), at(dxh8_2), at(dxh8_3) },
        .xa_blk = .{ at(dxa0), at(dxa1), at(dxa2), at(dxa3) },
        .rot_count = 4,
        .kind = 2,
        .m = @intCast(m),
        .streams = 4,
        .hidden = 2048,
        .low = 384,
        .m0 = 0,
        .m_count = @intCast(m),
    };
    const hc_br: fus.HcBranchSqArgs = .{
        .h = at(dh),
        .branch = at(dmix),
        .inject = at(dinj),
        .part_sq = at(dpart),
        .kind = 2,
        .m = @intCast(m),
        .d = 2048,
        .streams = 4,
        .m0 = 0,
    };

    const Ctx = struct {
        t: *Rig,
        m: usize,
        gdn16: pre.DenseGroupArgs,
        gdn8: fp8.DenseGroupArgs,
        gdni8: w4a8.DenseGroupArgs,
        qsa16: pre.DenseGroupArgs,
        qsa8: fp8.DenseGroupArgs,
        qsai8: w4a8.DenseGroupArgs,
        out16: fus.DenseFusedArgs,
        out8: fp8.DenseFusedArgs,
        outi8: w4a8.DenseArgs,
        outp1: ptw1.DenseHcArgs,
        rgdn: w4a8.RotGroupArgs,
        rqsa: w4a8.RotGroupArgs,
        rout: w4a8.RotGroupArgs,
        up0: fus.HcUpMixRotArgs,
        up2_8: fus.HcUpMixRotFp8Args,
        up4_8: fus.HcUpMixRotFp8Args,
        hcbr: fus.HcBranchSqArgs,
    };
    const ctx: Ctx = .{
        .t = t,
        .m = m,
        .gdn16 = gdn_in16,
        .gdn8 = gdn_in8,
        .gdni8 = gdn_i8,
        .qsa16 = qsa_in16,
        .qsa8 = qsa_in8,
        .qsai8 = qsa_i8,
        .out16 = out16,
        .out8 = out8,
        .outi8 = out_i8_unfused,
        .outp1 = out_ptw1,
        .rgdn = rot_gdn,
        .rqsa = rot_qsa,
        .rout = rot_out,
        .up0 = hc_up0,
        .up2_8 = hc_up2_fp8,
        .up4_8 = hc_up4_fp8,
        .hcbr = hc_br,
    };

    const fm: f64 = @floatFromInt(m);
    const fl_gdn = 2.0 * fm * 12288.0 * 2048.0;
    const fl_qsa = 2.0 * fm * 9856.0 * 2048.0;
    const fl_out = 2.0 * fm * 2048.0 * 4096.0;

    const Op = enum { gdn16, gdn8, gdn_old, gdn_fast, qsa16, qsa8, qsa_old, qsa_fast, o16, o8, o_old, o_fast, up0, up2_8, up4_8, rgdn, rqsa, rout, hcbr };
    const runOp = struct {
        fn go(c: Ctx, op: Op) !void {
            const s = c.t.stream.handle;
            switch (op) {
                .gdn16 => _ = try pre.denseGroupSubMs(&c.t.on, 12, c.gdn16, s),
                .gdn8 => _ = try fp8.denseGroupSubMs(&c.t.on, 12, c.gdn8, s),
                .gdn_old => _ = try w4a8.denseGroupSubMs(&c.t.on, 12, c.gdni8, s),
                .gdn_fast => _ = try ptw1.denseGroupSubMs(&c.t.on, 12, false, c.gdni8, s),
                .qsa16 => _ = try pre.denseGroupSubMs(&c.t.on, 12, c.qsa16, s),
                .qsa8 => _ = try fp8.denseGroupSubMs(&c.t.on, 12, c.qsa8, s),
                .qsa_old => _ = try w4a8.denseGroupSubMs(&c.t.on, 12, c.qsai8, s),
                .qsa_fast => _ = try ptw1.denseGroupSubMs(&c.t.on, 12, false, c.qsai8, s),
                .o16 => _ = try fus.denseFusedSubMs(&c.t.on, 12, c.out16, s),
                .o8 => _ = try fp8.denseFusedSubMs(&c.t.on, 12, c.out8, s),
                .o_old => _ = try w4a8.denseSubMs(&c.t.on, 12, c.outi8, s),
                .o_fast => _ = try ptw1.denseHcSubMs(&c.t.on, 12, false, c.outp1, s),
                .up0 => try fus.hcUpMixRot(&c.t.on, 1, c.up0, s),
                .up2_8 => try fus.hcUpMixRotFp8(&c.t.on, 1, c.up2_8, s),
                .up4_8 => try fus.hcUpMixRotFp8(&c.t.on, 1, c.up4_8, s),
                .rgdn => _ = try w4a8.rotInGroupSubMs(&c.t.on, c.rgdn, s),
                .rqsa => _ = try w4a8.rotInGroupSubMs(&c.t.on, c.rqsa, s),
                .rout => _ = try w4a8.rotInGroupSubMs(&c.t.on, c.rout, s),
                .hcbr => try fus.hcBranchSq(&c.t.on, c.hcbr, c.m, s),
            }
        }
    };
    const Pair = struct { c: Ctx, op: Op };
    const call = struct {
        fn run(p: Pair) !void {
            try runOp.go(p.c, p.op);
        }
    }.run;

    std.debug.print("\n=== Cold L2 Head-to-Head Dense W4A8 Fast vs FP8 vs Old W4A8 vs FP16 (M={d}, k12) ===\n", .{m});

    const gdn_fp16 = try timeCold(t, fl_a, fl_b, reps, Pair{ .c = ctx, .op = .gdn16 }, call);
    const gdn_fp8 = try timeCold(t, fl_a, fl_b, reps, Pair{ .c = ctx, .op = .gdn8 }, call);
    const gdn_old = try timeCold(t, fl_a, fl_b, reps, Pair{ .c = ctx, .op = .gdn_old }, call);
    const gdn_ptw1 = try timeCold(t, fl_a, fl_b, reps, Pair{ .c = ctx, .op = .gdn_fast }, call);
    std.debug.print("[GDN in_proj: 8192+4096 x 2048]\n", .{});
    show("Exact FP16 WMMA", gdn_fp16, fl_gdn, fp16_roof);
    show("Lane J FP8 WMMA", gdn_fp8, fl_gdn, fp8_roof);
    show("Lane A W4A8 (generic k12 NT)", gdn_old, fl_gdn, i8_roof);
    show("W4A8 Fast 16x1 (k12+L2 cached)", gdn_ptw1, fl_gdn, i8_roof);

    const qsa_fp16 = try timeCold(t, fl_a, fl_b, reps, Pair{ .c = ctx, .op = .qsa16 }, call);
    const qsa_fp8 = try timeCold(t, fl_a, fl_b, reps, Pair{ .c = ctx, .op = .qsa8 }, call);
    const qsa_old = try timeCold(t, fl_a, fl_b, reps, Pair{ .c = ctx, .op = .qsa_old }, call);
    const qsa_ptw1 = try timeCold(t, fl_a, fl_b, reps, Pair{ .c = ctx, .op = .qsa_fast }, call);
    std.debug.print("[QSA in_proj: 8192+512+512+640 x 2048]\n", .{});
    show("Exact FP16 WMMA", qsa_fp16, fl_qsa, fp16_roof);
    show("Lane J FP8 WMMA", qsa_fp8, fl_qsa, fp8_roof);
    show("Lane A W4A8 (generic k12 NT)", qsa_old, fl_qsa, i8_roof);
    show("W4A8 Fast 16x1 (k12+L2 cached)", qsa_ptw1, fl_qsa, i8_roof);

    const o_fp16 = try timeCold(t, fl_a, fl_b, reps, Pair{ .c = ctx, .op = .o16 }, call);
    const o_fp8 = try timeCold(t, fl_a, fl_b, reps, Pair{ .c = ctx, .op = .o8 }, call);
    const o_old = try timeCold(t, fl_a, fl_b, reps, Pair{ .c = ctx, .op = .o_old }, call);
    const o_ptw1 = try timeCold(t, fl_a, fl_b, reps, Pair{ .c = ctx, .op = .o_fast }, call);
    std.debug.print("[out_proj + HC: 2048 x 4096]\n", .{});
    show("Exact FP16 fused HC", o_fp16, fl_out, fp16_roof);
    show("Lane J FP8 fused HC", o_fp8, fl_out, fp8_roof);
    show("Lane A W4A8 unfused GEMM only", o_old, fl_out, i8_roof);
    show("W4A8 Fast 16x1 fused HC (cached)", o_ptw1, fl_out, i8_roof);

    const us_up0 = try timeCold(t, fl_a, fl_b, reps, Pair{ .c = ctx, .op = .up0 }, call);
    const us_up2_8 = try timeCold(t, fl_a, fl_b, reps, Pair{ .c = ctx, .op = .up2_8 }, call);
    const us_up4_8 = try timeCold(t, fl_a, fl_b, reps, Pair{ .c = ctx, .op = .up4_8 }, call);
    const us_rgdn = try timeCold(t, fl_a, fl_b, reps, Pair{ .c = ctx, .op = .rgdn }, call);
    const us_rqsa = try timeCold(t, fl_a, fl_b, reps, Pair{ .c = ctx, .op = .rqsa }, call);
    const us_rout = try timeCold(t, fl_a, fl_b, reps, Pair{ .c = ctx, .op = .rout }, call);
    const us_hcbr = try timeCold(t, fl_a, fl_b, reps, Pair{ .c = ctx, .op = .hcbr }, call);
    std.debug.print("[Overheads at M={d}] hcUp(0)={d:.1}us hcUpFp8(2/4)={d:.1}/{d:.1}us | rotI8(g/q/o)={d:.1}/{d:.1}/{d:.1}us | hcBr={d:.1}us\n", .{
        m, us_up0, us_up2_8, us_up4_8, us_rgdn, us_rqsa, us_rout, us_hcbr,
    });

    // End-to-end 40-layer dense totals (30 GDN + 10 QSA + 40 out_proj+HC) with net overhead deltas vs FP8.
    const gdn_i8_delta = (us_up0 + us_rgdn) - us_up2_8;
    const qsa_i8_delta = (us_up0 + us_rqsa) - us_up4_8;
    const tot_fp16 = (30.0 * gdn_fp16 + 10.0 * qsa_fp16 + 40.0 * o_fp16) / fm;
    const tot_fp8 = (30.0 * gdn_fp8 + 10.0 * qsa_fp8 + 40.0 * o_fp8) / fm;
    const tot_old = (30.0 * (gdn_old + gdn_i8_delta) + 10.0 * (qsa_old + qsa_i8_delta) + 40.0 * (o_old + us_rout + us_hcbr)) / fm;
    const tot_ptw1 = (30.0 * (gdn_ptw1 + gdn_i8_delta) + 10.0 * (qsa_ptw1 + qsa_i8_delta) + 40.0 * (o_ptw1 + us_rout)) / fm;
    const tot_ptw1_nofuse_rot = (30.0 * (gdn_ptw1 + gdn_i8_delta) + 10.0 * (qsa_ptw1 + qsa_i8_delta) + 40.0 * o_ptw1) / fm;
    std.debug.print("[40-layer Dense Total (us/tok at M={d})]\n", .{m});
    std.debug.print("  Exact FP16:          {d:6.2} us/tok (GDN {d:.2} + QSA {d:.2} + Out {d:.2})\n", .{
        tot_fp16, 30.0 * gdn_fp16 / fm, 10.0 * qsa_fp16 / fm, 40.0 * o_fp16 / fm,
    });
    std.debug.print("  Lane J FP8:          {d:6.2} us/tok (GDN {d:.2} + QSA {d:.2} + Out {d:.2})\n", .{
        tot_fp8, 30.0 * gdn_fp8 / fm, 10.0 * qsa_fp8 / fm, 40.0 * o_fp8 / fm,
    });
    std.debug.print("  Lane A W4A8 (old):   {d:6.2} us/tok (GDN {d:.2} + QSA {d:.2} + Out+HC+rot {d:.2})\n", .{
        tot_old, 30.0 * (gdn_old + gdn_i8_delta) / fm, 10.0 * (qsa_old + qsa_i8_delta) / fm, 40.0 * (o_old + us_rout + us_hcbr) / fm,
    });
    std.debug.print("  W4A8 Fast (fused):   {d:6.2} us/tok (GDN {d:.2} + QSA {d:.2} + OutFused+rot {d:.2}; no-rot={d:.2})\n", .{
        tot_ptw1, 30.0 * (gdn_ptw1 + gdn_i8_delta) / fm, 10.0 * (qsa_ptw1 + qsa_i8_delta) / fm, 40.0 * (o_ptw1 + us_rout) / fm, tot_ptw1_nofuse_rot,
    });
}

test "exl3 w4a8 ptw1 cold benchmark at M=4096 and M=8192" {
    const t = try Rig.open(1 << 20);
    defer t.close();
    if (!t.on.exl3_prefill_on) return;

    var fl_a = try t.alloc(flush_elems * 4);
    defer fl_a.free();
    var fl_b = try t.alloc(flush_elems * 4);
    defer fl_b.free();

    try benchM(t, fl_a, fl_b, 4096, 5);
    try benchM(t, fl_a, fl_b, 8192, 5);
}
