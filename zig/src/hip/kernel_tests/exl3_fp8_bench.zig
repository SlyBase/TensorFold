//! Cold L2 benchmark comparing exact FP16 WMMA vs opt-in FP8 WMMA (with fused producer quantization) on GDN & QSA.

const std = @import("std");
const core = @import("core");
const DeviceBuffer = @import("../memory.zig").DeviceBuffer;
const Event = @import("../stream.zig").Event;
const counting = @import("../launches/util.zig").counting;
const rig = @import("rig.zig");
const pre = @import("../launches/exl3_prefill.zig");
const fus = @import("../launches/exl3_fused.zig");
const fp8 = @import("../launches/exl3_fp8.zig");
const fmt = core.exl3_format;

const Rig = rig.Rig;
const at = rig.at;
const bf16_roof_tf: f64 = 157.9;
const fp8_roof_tf: f64 = 366.4;
const flush_elems: usize = 32 * 1024 * 1024; // 128 MiB (> 2x 64 MiB L3)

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

fn printCmp(name: []const u8, us16: f64, l16: usize, us8: f64, l8: usize, flops: f64) void {
    const tf16 = if (us16 > 0) flops / (us16 * 1e6) else 0;
    const tf8 = if (us8 > 0) flops / (us8 * 1e6) else 0;
    std.debug.print(
        "{s:<28} | FP16 {d:7.1}us ({d:2}L) {d:6.1}TF ({d:4.1}%) | FP8 {d:7.1}us ({d:2}L) {d:6.1}TF ({d:4.1}% FP8) | {d:4.2}x\n",
        .{ name, us16, l16, tf16, 100.0 * tf16 / bf16_roof_tf, us8, l8, tf8, 100.0 * tf8 / fp8_roof_tf, if (us8 > 0) us16 / us8 else 0 },
    );
}

fn benchM(t: *Rig, fl_a: DeviceBuffer, fl_b: DeviceBuffer, m: usize, reps: usize) !void {
    const halves: u32 = 12;
    const w = fmt.Width{ .halves = halves };
    const tw: i64 = @intCast(w.tileWords() / 2);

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
    // Per-128-K block scales [K / 128, M] populated by fused producers before timing GEMMs.
    var dxa0 = try t.alloc(m * 32 * 4);
    defer dxa0.free();
    var dxa1 = try t.alloc(m * 16 * 4);
    defer dxa1.free();
    var dxa2 = try t.alloc(m * 16 * 4);
    defer dxa2.free();
    var dxa3 = try t.alloc(m * 16 * 4);
    defer dxa3.free();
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
    var dy_f32 = try t.alloc(m * 4096 * 4);
    defer dy_f32.free();
    var dw_gdn = try t.alloc(128 * 4);
    defer dw_gdn.free();
    var dqg = try t.alloc(m * 8192 * 2);
    defer dqg.free();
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
    var dw_ab = try t.alloc(64 * 2048 * 2);
    defer dw_ab.free();
    var dy_ab = try t.alloc(m * 64 * 2);
    defer dy_ab.free();

    const hc_gdn16: fus.HcUpMixRotArgs = .{
        .act = at(dact),
        .w_up = at(dwup),
        .h = at(dh),
        .rinv = at(drinv),
        .scale = at(dsc_hc),
        .mixed_out = at(dmix),
        .suh = .{ at(dsuh4), at(dsuh4), 0, 0 },
        .xh = .{ at(dxh0), at(dxh1), 0, 0 },
        .rot_count = 2,
        .kind = 2,
        .m = @intCast(m),
        .streams = 4,
        .hidden = 2048,
        .low = 384,
        .m0 = 0,
        .m_count = @intCast(m),
    };
    const hc_gdn8: fus.HcUpMixRotFp8Args = .{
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
    const hc_qsa16: fus.HcUpMixRotArgs = .{
        .act = at(dact),
        .w_up = at(dwup),
        .h = at(dh),
        .rinv = at(drinv),
        .scale = at(dsc_hc),
        .mixed_out = 0,
        .suh = .{ at(dsuh4), at(dsuh4), at(dsuh4), at(dsuh4) },
        .xh = .{ at(dxh0), at(dxh1), at(dxh2), at(dxh3) },
        .rot_count = 4,
        .kind = 2,
        .m = @intCast(m),
        .streams = 4,
        .hidden = 2048,
        .low = 384,
        .m0 = 0,
        .m_count = @intCast(m),
    };
    const hc_qsa8: fus.HcUpMixRotFp8Args = .{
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
    const gn16: fus.GnormRotArgs = .{
        .y = at(dy_f32),
        .weight = at(dw_gdn),
        .z = at(dy_z),
        .suh = at(dsuh4),
        .xh = at(dxh0),
        .kind = 2,
        .m = @intCast(m),
        .heads = 32,
        .eps = 1e-6,
        .sigmoid_gate = 0,
        .m0 = 0,
    };
    const gn8: fus.GnormRotFp8Args = .{
        .y = at(dy_f32),
        .weight = at(dw_gdn),
        .z = at(dy_z),
        .suh = at(dsuh4),
        .xh_fp8 = at(dxh8_0),
        .xa_blk = at(dxa0),
        .kind = 2,
        .m = @intCast(m),
        .heads = 32,
        .eps = 1e-6,
        .sigmoid_gate = 0,
        .m0 = 0,
    };
    const ag16: fus.AttnGateRotArgs = .{
        .att = at(dy_f32),
        .qg = at(dqg),
        .suh = at(dsuh4),
        .xh = at(dxh0),
        .kind = 2,
        .m = @intCast(m),
        .heads = 16,
        .d = 256,
        .rows_major = 1,
        .m0 = 0,
    };
    const ag8: fus.AttnGateRotFp8Args = .{
        .att = at(dy_f32),
        .qg = at(dqg),
        .suh = at(dsuh4),
        .xh_fp8 = at(dxh8_0),
        .xa_blk = at(dxa0),
        .kind = 2,
        .m = @intCast(m),
        .heads = 16,
        .d = 256,
        .rows_major = 1,
        .m0 = 0,
    };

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
    const out_fus16: fus.DenseFusedArgs = .{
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
    const out_fus8: fp8.DenseFusedArgs = .{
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
    const q_gdn: fp8.QuantGroupArgs = .{
        .xh = .{ at(dxh0), at(dxh1), 0, 0 },
        .xh_fp8 = .{ at(dxh8_0), at(dxh8_1), 0, 0 },
        .xa_blk = .{ at(dxa0), at(dxa1), 0, 0 },
        .count = 2,
        .m = @intCast(m),
        .k = 2048,
        .m0 = 0,
    };
    const q_qsa: fp8.QuantGroupArgs = .{
        .xh = .{ at(dxh0), at(dxh1), at(dxh2), at(dxh3) },
        .xh_fp8 = .{ at(dxh8_0), at(dxh8_1), at(dxh8_2), at(dxh8_3) },
        .xa_blk = .{ at(dxa0), at(dxa1), at(dxa2), at(dxa3) },
        .count = 4,
        .m = @intCast(m),
        .k = 2048,
        .m0 = 0,
    };
    const q_out: fp8.QuantGroupArgs = .{
        .xh = .{ at(dxh0), 0, 0, 0 },
        .xh_fp8 = .{ at(dxh8_0), 0, 0, 0 },
        .xa_blk = .{ at(dxa0), 0, 0, 0 },
        .count = 1,
        .m = @intCast(m),
        .k = 4096,
        .m0 = 0,
    };
    const ab_wmma: fus.PlainWmmaArgs = .{
        .x = at(dmix),
        .w1 = at(dw_ab),
        .w2 = at(dw_ab) + 32 * 2048 * 2,
        .y1 = at(dy_ab),
        .y2 = at(dy_ab) + m * 32 * 2,
        .x_kind = 2,
        .y_kind = 2,
        .m = @intCast(m),
        .k = 2048,
        .n1 = 32,
        .n2 = 32,
        .m0 = 0,
        .m_count = @intCast(m),
    };

    // Populate dxa0..dxa3 with valid non-zero scales via fused producers before timing GEMMs.
    try fus.hcUpMixRotFp8(&t.on, 1, hc_qsa8, t.stream.handle);
    try fus.gnormRotInFp8(&t.on, gn8, m, t.stream.handle);
    try t.stream.synchronize();

    const Ctx = struct {
        t: *Rig,
        m: usize,
        hc_gdn16: fus.HcUpMixRotArgs,
        hc_gdn8: fus.HcUpMixRotFp8Args,
        hc_qsa16: fus.HcUpMixRotArgs,
        hc_qsa8: fus.HcUpMixRotFp8Args,
        gn16: fus.GnormRotArgs,
        gn8: fus.GnormRotFp8Args,
        ag16: fus.AttnGateRotArgs,
        ag8: fus.AttnGateRotFp8Args,
        gdn_in16: pre.DenseGroupArgs,
        gdn_in8: fp8.DenseGroupArgs,
        qsa_in16: pre.DenseGroupArgs,
        qsa_in8: fp8.DenseGroupArgs,
        out_fus16: fus.DenseFusedArgs,
        out_fus8: fp8.DenseFusedArgs,
        q_gdn: fp8.QuantGroupArgs,
        q_qsa: fp8.QuantGroupArgs,
        q_out: fp8.QuantGroupArgs,
        ab_wmma: fus.PlainWmmaArgs,
    };
    const ctx: Ctx = .{
        .t = t,
        .m = m,
        .hc_gdn16 = hc_gdn16,
        .hc_gdn8 = hc_gdn8,
        .hc_qsa16 = hc_qsa16,
        .hc_qsa8 = hc_qsa8,
        .gn16 = gn16,
        .gn8 = gn8,
        .ag16 = ag16,
        .ag8 = ag8,
        .gdn_in16 = gdn_in16,
        .gdn_in8 = gdn_in8,
        .qsa_in16 = qsa_in16,
        .qsa_in8 = qsa_in8,
        .out_fus16 = out_fus16,
        .out_fus8 = out_fus8,
        .q_gdn = q_gdn,
        .q_qsa = q_qsa,
        .q_out = q_out,
        .ab_wmma = ab_wmma,
    };

    const l_gdn16 = try pre.denseGroupSubMs(&t.on, halves, gdn_in16, counting);
    const l_gdn8 = try fp8.denseGroupSubMs(&t.on, halves, gdn_in8, counting);
    const l_qsa16 = try pre.denseGroupSubMs(&t.on, halves, qsa_in16, counting);
    const l_qsa8 = try fp8.denseGroupSubMs(&t.on, halves, qsa_in8, counting);
    const l_out16 = try fus.denseFusedSubMs(&t.on, halves, out_fus16, counting);
    const l_out8 = try fp8.denseFusedSubMs(&t.on, halves, out_fus8, counting);

    const us_gdn16 = try timeCold(t, fl_a, fl_b, reps, ctx, struct {
        fn run(c: Ctx) !void {
            _ = try pre.denseGroupSubMs(&c.t.on, 12, c.gdn_in16, c.t.stream.handle);
        }
    }.run);
    const us_gdn8 = try timeCold(t, fl_a, fl_b, reps, ctx, struct {
        fn run(c: Ctx) !void {
            _ = try fp8.denseGroupSubMs(&c.t.on, 12, c.gdn_in8, c.t.stream.handle);
        }
    }.run);
    const us_qsa16 = try timeCold(t, fl_a, fl_b, reps, ctx, struct {
        fn run(c: Ctx) !void {
            _ = try pre.denseGroupSubMs(&c.t.on, 12, c.qsa_in16, c.t.stream.handle);
        }
    }.run);
    const us_qsa8 = try timeCold(t, fl_a, fl_b, reps, ctx, struct {
        fn run(c: Ctx) !void {
            _ = try fp8.denseGroupSubMs(&c.t.on, 12, c.qsa_in8, c.t.stream.handle);
        }
    }.run);
    const us_out16 = try timeCold(t, fl_a, fl_b, reps, ctx, struct {
        fn run(c: Ctx) !void {
            _ = try fus.denseFusedSubMs(&c.t.on, 12, c.out_fus16, c.t.stream.handle);
        }
    }.run);
    const us_out8 = try timeCold(t, fl_a, fl_b, reps, ctx, struct {
        fn run(c: Ctx) !void {
            _ = try fp8.denseFusedSubMs(&c.t.on, 12, c.out_fus8, c.t.stream.handle);
        }
    }.run);

    // Producer epilogue A/B: FP16 vs fused FP8 (direct xh_fp8 + xa_blk, zero quant_xh launch)
    const us_hcg16 = try timeCold(t, fl_a, fl_b, reps, ctx, struct {
        fn run(c: Ctx) !void {
            try fus.hcUpMixRot(&c.t.on, 1, c.hc_gdn16, c.t.stream.handle);
        }
    }.run);
    const us_hcg8 = try timeCold(t, fl_a, fl_b, reps, ctx, struct {
        fn run(c: Ctx) !void {
            try fus.hcUpMixRotFp8(&c.t.on, 1, c.hc_gdn8, c.t.stream.handle);
        }
    }.run);
    const us_hcq16 = try timeCold(t, fl_a, fl_b, reps, ctx, struct {
        fn run(c: Ctx) !void {
            try fus.hcUpMixRot(&c.t.on, 1, c.hc_qsa16, c.t.stream.handle);
        }
    }.run);
    const us_hcq8 = try timeCold(t, fl_a, fl_b, reps, ctx, struct {
        fn run(c: Ctx) !void {
            try fus.hcUpMixRotFp8(&c.t.on, 1, c.hc_qsa8, c.t.stream.handle);
        }
    }.run);
    const us_gn16 = try timeCold(t, fl_a, fl_b, reps, ctx, struct {
        fn run(c: Ctx) !void {
            try fus.gnormRotIn(&c.t.on, c.gn16, c.m, c.t.stream.handle);
        }
    }.run);
    const us_gn8 = try timeCold(t, fl_a, fl_b, reps, ctx, struct {
        fn run(c: Ctx) !void {
            try fus.gnormRotInFp8(&c.t.on, c.gn8, c.m, c.t.stream.handle);
        }
    }.run);
    const us_ag16 = try timeCold(t, fl_a, fl_b, reps, ctx, struct {
        fn run(c: Ctx) !void {
            try fus.attnGateRotIn(&c.t.on, c.ag16, c.m, c.t.stream.handle);
        }
    }.run);
    const us_ag8 = try timeCold(t, fl_a, fl_b, reps, ctx, struct {
        fn run(c: Ctx) !void {
            try fus.attnGateRotInFp8(&c.t.on, c.ag8, c.m, c.t.stream.handle);
        }
    }.run);
    const us_qgdn = try timeCold(t, fl_a, fl_b, reps, ctx, struct {
        fn run(c: Ctx) !void {
            try fp8.quantXhGroup(&c.t.on, c.q_gdn, c.m, c.t.stream.handle);
        }
    }.run);
    const us_qqsa = try timeCold(t, fl_a, fl_b, reps, ctx, struct {
        fn run(c: Ctx) !void {
            try fp8.quantXhGroup(&c.t.on, c.q_qsa, c.m, c.t.stream.handle);
        }
    }.run);
    const us_qout = try timeCold(t, fl_a, fl_b, reps, ctx, struct {
        fn run(c: Ctx) !void {
            try fp8.quantXhGroup(&c.t.on, c.q_out, c.m, c.t.stream.handle);
        }
    }.run);
    const us_ab = try timeCold(t, fl_a, fl_b, reps, ctx, struct {
        fn run(c: Ctx) !void {
            try fus.plainWmma(&c.t.on, c.ab_wmma, c.t.stream.handle);
        }
    }.run);

    const fm: f64 = @floatFromInt(m);
    std.debug.print("\n================ COLD L2 EXACT FP16 vs FUSED-QUANT FP8: M = {d} ================\n", .{m});
    printCmp("GDN in_proj (qkv+z 12288)", us_gdn16, l_gdn16, us_gdn8, l_gdn8, 2.0 * fm * 12288.0 * 2048.0);
    printCmp("QSA in_proj (qkvi 9856)", us_qsa16, l_qsa16, us_qsa8, l_qsa8, 2.0 * fm * 9856.0 * 2048.0);
    printCmp("out_proj+HC (2048x4096)", us_out16, l_out16, us_out8, l_out8, 2.0 * fm * 2048.0 * 4096.0);
    std.debug.print(
        "producers (FP16 -> FP8): hc_up_gdn={d:.1}->{d:.1}us | hc_up_qsa={d:.1}->{d:.1}us | gnorm={d:.1}->{d:.1}us | attngate={d:.1}->{d:.1}us\n",
        .{ us_hcg16, us_hcg8, us_hcq16, us_hcq8, us_gn16, us_gn8, us_ag16, us_ag8 },
    );
    std.debug.print("eliminated quant_xh_fp8: gdn={d:.1}us | qsa={d:.1}us | out={d:.1}us | plain_wmma(a+b)={d:.1}us\n", .{ us_qgdn, us_qqsa, us_qout, us_ab });
    const dgdn_prod = (us_hcg8 - us_hcg16) + (us_gn8 - us_gn16);
    const dqsa_prod = (us_hcq8 - us_hcq16) + (us_ag8 - us_ag16);
    const gdn16_tok = 30.0 * (us_gdn16 + us_out16 + us_ab) / fm;
    const gdn8_tok = 30.0 * (us_gdn8 + us_out8 + us_ab + dgdn_prod) / fm;
    const qsa16_tok = 10.0 * (us_qsa16 + us_out16) / fm;
    const qsa8_tok = 10.0 * (us_qsa8 + us_out8 + dqsa_prod) / fm;
    std.debug.print("--> FUSED TOTALS @ M={d}: GDN 30L FP16={d:.2} us/tok | FP8(fused prod)={d:.2} us/tok (tgt 12) | QSA 10L FP16={d:.2} us/tok | FP8(fused prod)={d:.2} us/tok (tgt 4)\n", .{
        m, gdn16_tok, gdn8_tok, qsa16_tok, qsa8_tok,
    });
}

test "Lane J cold exact FP16 vs opt-in FP8 fused GDN/QSA projection benchmark" {
    const t = try Rig.open(1 << 20);
    defer t.close();
    if (!t.on.exl3_prefill_on) return;
    var fl_a = try t.alloc(flush_elems * 4);
    defer fl_a.free();
    var fl_b = try t.alloc(flush_elems * 4);
    defer fl_b.free();
    try benchM(t, fl_a, fl_b, 2048, 7);
    try benchM(t, fl_a, fl_b, 4096, 7);
    try benchM(t, fl_a, fl_b, 8192, 7);
    try benchM(t, fl_a, fl_b, 32768, 3);
}
