//! Qwen4-35B-A3B EXL3 W4A8 INT8 WMMA microbenchmark (M=2K/4K/8K, cold, BM=128, BK=32, TM=8, TN=1, 257th shared).

const std = @import("std");
const core = @import("core");
const Event = @import("../stream.zig").Event;
const DeviceBuffer = @import("../memory.zig").DeviceBuffer;
const counting = @import("../launches/util.zig").counting;
const rig = @import("rig.zig");
const pre = @import("../launches/exl3_prefill.zig");
const w4a8 = @import("../launches/exl3_w4a8.zig");
const fmt = core.exl3_format;

const Rig = rig.Rig;
const gpa = rig.gpa;
const at = rig.at;
const int8_roof_tops: f64 = 315.8;
const dram_roof_gbs: f64 = 629.9;
const q4_layers: f64 = 40.0;

fn median(vals: []f64) f64 {
    std.mem.sort(f64, vals, {}, std.sort.asc(f64));
    return vals[vals.len / 2];
}

fn timeKernelCold(t: *Rig, flush: DeviceBuffer, warmup: usize, reps: usize, ctx: anytype, comptime body: fn (@TypeOf(ctx)) anyerror!void) !f64 {
    var start = try Event.init(&t.r, true);
    defer start.deinit();
    var stop = try Event.init(&t.r, true);
    defer stop.deinit();
    for (0..warmup) |_| try body(ctx);
    try t.stream.synchronize();
    var samples: [16]f64 = undefined;
    const n = @min(reps, samples.len);
    for (0..n) |i| {
        try flush.fill8Async(@truncate(i + 1), t.stream);
        try start.record(t.stream);
        try body(ctx);
        try stop.record(t.stream);
        try stop.synchronize();
        samples[i] = @as(f64, @floatCast(try start.elapsedMs(stop))) * 1000.0;
    }
    return median(samples[0..n]);
}

fn printW8(name: []const u8, m: usize, us: f64, launches: usize, ops: f64, bytes: f64) void {
    const tops = if (us > 0) (ops / (us * 1e6)) else 0;
    const gbs = if (us > 0) (bytes / (us * 1e3)) else 0;
    const us_lnch = us / @as(f64, @floatFromInt(@max(launches, 1)));
    const us_tok_40 = (us * q4_layers) / @as(f64, @floatFromInt(m));
    std.debug.print(
        "{s:<30} {d:7.1} us ({d:5.2} us/t*40) | {d:2} lnch ({d:5.1} us/l) | {d:6.2} TOP/s ({d:4.1}% I8) | {d:5.1} GB/s ({d:4.1}%)\n",
        .{ name, us, us_tok_40, launches, us_lnch, tops, 100.0 * tops / int8_roof_tops, gbs, 100.0 * gbs / dram_roof_gbs },
    );
}

pub fn benchW4A8Moe(t: *Rig, flush: DeviceBuffer, m: usize, with_shared_257: bool) !void {
    const routed_e: usize = 256;
    const experts: usize = if (with_shared_257) 257 else 256;
    const top_k: usize = if (with_shared_257) 9 else 8;
    const pairs: usize = m * top_k;
    const k: usize = 2048;
    const n: usize = 512;
    const d: usize = 2048;
    const halves: u32 = 8;
    const w = fmt.Width{ .halves = halves };
    const tw: i64 = @intCast(w.tileWords() / 2);

    var rng: rig.Rng = .{ .state = 0x9708 + m + experts };
    const pick = try gpa.alloc(i32, pairs);
    defer gpa.free(pick);
    const wts = try gpa.alloc(f32, pairs);
    defer gpa.free(wts);
    for (0..m) |r| {
        for (0..8) |s| {
            pick[r * top_k + s] = @intCast((rng.next() + s * 31) % routed_e);
            wts[r * top_k + s] = 0.125;
        }
        if (with_shared_257) {
            pick[r * top_k + 8] = 256;
            wts[r * top_k + 8] = 0.25;
        }
    }

    const e_gu_bytes = (k / 16) * (n / 16) * w.tileWords() * 2;
    const e_dn_bytes = (n / 16) * (d / 16) * w.tileWords() * 2;
    var dx = try t.alloc(m * k * 2);
    defer dx.free();
    var dpick = try t.upload(pick);
    defer dpick.free();
    var dwts = try t.upload(wts);
    defer dwts.free();
    var dsuhg = try t.alloc(experts * k * 2);
    defer dsuhg.free();
    var dsuhu = try t.alloc(experts * k * 2);
    defer dsuhu.free();
    var dsvhg = try t.alloc(experts * n * 2);
    defer dsvhg.free();
    var dsvhu = try t.alloc(experts * n * 2);
    defer dsvhu.free();
    var dsuhd = try t.alloc(experts * n * 2);
    defer dsuhd.free();
    var dsvhd = try t.alloc(experts * d * 2);
    defer dsvhd.free();
    var dtg = try t.alloc(experts * e_gu_bytes);
    defer dtg.free();
    var dtu = try t.alloc(experts * e_gu_bytes);
    defer dtu.free();
    var dtd = try t.alloc(experts * e_dn_bytes);
    defer dtd.free();

    const cap = pre.moeCapacity(pairs, experts, w4a8.moe_tile);
    var dscratch = try t.alloc(w4a8.routeScratchBytes(experts));
    defer dscratch.free();
    var dmem = try t.alloc(pairs * 4);
    defer dmem.free();
    var ditems = try t.alloc(cap * 3 * 4);
    defer ditems.free();
    var dicnt = try t.alloc(4);
    defer dicnt.free();
    var dxg_q = try t.alloc(pairs * k);
    defer dxg_q.free();
    var dxg_sc = try t.alloc(pairs * (k / 128) * 4);
    defer dxg_sc.free();
    var dxg_sm = try t.alloc(pairs * (k / 128) * 4);
    defer dxg_sm.free();
    var dxu_q = try t.alloc(pairs * k);
    defer dxu_q.free();
    var dxu_sc = try t.alloc(pairs * (k / 128) * 4);
    defer dxu_sc.free();
    var dxu_sm = try t.alloc(pairs * (k / 128) * 4);
    defer dxu_sm.free();
    var dxd_bf16 = try t.alloc(pairs * n * 2);
    defer dxd_bf16.free();
    var dxd_q = try t.alloc(pairs * n);
    defer dxd_q.free();
    var dxd_sc = try t.alloc(pairs * 4);
    defer dxd_sc.free();
    var dxd_sm = try t.alloc(pairs * 4);
    defer dxd_sm.free();
    var dy_bf16 = try t.alloc(pairs * d * 2);
    defer dy_bf16.free();
    var dout = try t.alloc(m * d * 2);
    defer dout.free();

    const rot: w4a8.MoeRotInArgs = .{
        .x = at(dx),
        .x_kind = 2,
        .items = at(ditems),
        .item_count = at(dicnt),
        .members = at(dmem),
        .suh_g = at(dsuhg),
        .suh_u = at(dsuhu),
        .xg_q = at(dxg_q),
        .xg_scale = at(dxg_sc),
        .xg_sum = at(dxg_sm),
        .xu_q = at(dxu_q),
        .xu_scale = at(dxu_sc),
        .xu_sum = at(dxu_sm),
        .k = k,
        .x_div = @intCast(top_k),
        .item_start = 0,
    };
    const gu: w4a8.MoeGateUpArgs = .{
        .xg_q = at(dxg_q),
        .xg_scale = at(dxg_sc),
        .xg_sum = at(dxg_sm),
        .xu_q = at(dxu_q),
        .xu_scale = at(dxu_sc),
        .xu_sum = at(dxu_sm),
        .tg_base = at(dtg),
        .tu_base = at(dtu),
        .tg_ptrs = 0,
        .tu_ptrs = 0,
        .stride_e = @intCast(e_gu_bytes / 4),
        .stride_k = @as(i64, @intCast(n / 16)) * tw,
        .stride_nb = 8 * tw,
        .items = at(ditems),
        .item_count = at(dicnt),
        .svh_g = at(dsvhg),
        .svh_u = at(dsvhu),
        .suh_d = at(dsuhd),
        .xd = at(dxd_bf16),
        .k = k,
        .n = n,
        .limit = 0,
        .act_mode = 3,
        .item_start = 0,
    };
    const dn: w4a8.MoeDownArgs = .{
        .xd_q = at(dxd_q),
        .xd_scale = at(dxd_sc),
        .xd_sum = at(dxd_sm),
        .td_base = at(dtd),
        .td_ptrs = 0,
        .stride_e = @intCast(e_dn_bytes / 4),
        .stride_k = @as(i64, @intCast(d / 16)) * tw,
        .stride_nb = 8 * tw,
        .items = at(ditems),
        .item_count = at(dicnt),
        .members = at(dmem),
        .svh_d = at(dsvhd),
        .y = at(dy_bf16),
        .y_kind = 2,
        .k = n,
        .d = d,
        .item_start = 0,
    };

    const Ctx = struct {
        t: *Rig,
        dpick: u64,
        dscratch: u64,
        dmem: u64,
        ditems: u64,
        dicnt: u64,
        dy: u64,
        dxd_bf16: u64,
        dxd_q: u64,
        dxd_sc: u64,
        dxd_sm: u64,
        dwts: u64,
        dout: u64,
        rot: w4a8.MoeRotInArgs,
        gu: w4a8.MoeGateUpArgs,
        dn: w4a8.MoeDownArgs,
        experts: usize,
        top_k: usize,
        cap: usize,
        pairs: usize,
        m: usize,
    };
    const ctx: Ctx = .{
        .t = t,
        .dpick = at(dpick),
        .dscratch = at(dscratch),
        .dmem = at(dmem),
        .ditems = at(ditems),
        .dicnt = at(dicnt),
        .dy = at(dy_bf16),
        .dxd_bf16 = at(dxd_bf16),
        .dxd_q = at(dxd_q),
        .dxd_sc = at(dxd_sc),
        .dxd_sm = at(dxd_sm),
        .dwts = at(dwts),
        .dout = at(dout),
        .rot = rot,
        .gu = gu,
        .dn = dn,
        .experts = experts,
        .top_k = top_k,
        .cap = cap,
        .pairs = pairs,
        .m = m,
    };

    const warm: usize = if (m >= 16384) 1 else 2;
    const reps: usize = if (m >= 16384) 5 else 8;
    const route_us = try timeKernelCold(t, flush, warm, reps, ctx, struct {
        fn run(c: Ctx) !void {
            try w4a8.moeRouteFast(&c.t.on, c.dpick, c.pairs, c.experts, w4a8.moe_tile, c.dscratch, c.dmem, c.ditems, c.dicnt, c.cap, c.t.stream.handle);
        }
    }.run);
    const rot_lnch = try w4a8.moeRotInSubMs(&t.on, rot, cap, pairs, counting);
    const rot_us = try timeKernelCold(t, flush, warm, reps, ctx, struct {
        fn run(c: Ctx) !void {
            _ = try w4a8.moeRotInSubMs(&c.t.on, c.rot, c.cap, c.pairs, c.t.stream.handle);
        }
    }.run);
    const gu_lnch = try w4a8.moeGateUpSubMs(&t.on, 8, gu, cap, pairs, counting);
    const gu_us = try timeKernelCold(t, flush, warm, reps, ctx, struct {
        fn run(c: Ctx) !void {
            _ = try w4a8.moeGateUpSubMs(&c.t.on, 8, c.gu, c.cap, c.pairs, c.t.stream.handle);
        }
    }.run);
    const qxd_lnch = try w4a8.quantRowsSubMs(&t.on, at(dxd_bf16), 2, at(dxd_q), at(dxd_sc), at(dxd_sm), pairs, n, counting);
    const qxd_us = try timeKernelCold(t, flush, warm, reps, ctx, struct {
        fn run(c: Ctx) !void {
            _ = try w4a8.quantRowsSubMs(&c.t.on, c.dxd_bf16, 2, c.dxd_q, c.dxd_sc, c.dxd_sm, c.pairs, n, c.t.stream.handle);
        }
    }.run);
    const dn_lnch = try w4a8.moeDownSubMs(&t.on, 8, dn, cap, pairs, counting);
    const dn_us = try timeKernelCold(t, flush, warm, reps, ctx, struct {
        fn run(c: Ctx) !void {
            _ = try w4a8.moeDownSubMs(&c.t.on, 8, c.dn, c.cap, c.pairs, c.t.stream.handle);
        }
    }.run);
    const comb_lnch = try pre.moeCombineSubMs(&t.on, at(dy_bf16), 2, at(dwts), 0, at(dout), 2, m, top_k, top_k, d, counting);
    const comb_us = try timeKernelCold(t, flush, warm, reps, ctx, struct {
        fn run(c: Ctx) !void {
            _ = try pre.moeCombineSubMs(&c.t.on, c.dy, 2, c.dwts, 0, c.dout, 2, c.m, c.top_k, c.top_k, d, c.t.stream.handle);
        }
    }.run);

    const f_p: f64 = @floatFromInt(pairs);
    const f_m: f64 = @floatFromInt(m);
    const gu_ops = 4.0 * f_p * 2048.0 * 512.0;
    const dn_ops = 2.0 * f_p * 512.0 * 2048.0;
    const rot_bytes = f_m * 2048.0 * 2.0 + f_p * 2048.0 * 2.0;
    const gu_bytes = @as(f64, @floatFromInt(2 * experts * e_gu_bytes)) + f_p * (2 * 2048.0 + 512.0 * 2.0);
    const qxd_bytes = f_p * 512.0 * 3.0;
    const dn_bytes = @as(f64, @floatFromInt(experts * e_dn_bytes)) + f_p * (512.0 + 2048.0 * 2.0);
    const comb_bytes = f_p * 2048.0 * 2.0 + f_m * 2048.0 * 2.0;

    const label = if (with_shared_257) "E=257 (256 routed + shared), k=9" else "E=256 routed, k=8";
    std.debug.print("\n=== W4A8 INT8 WMMA MoE (M={d}, cold, tile=128, {s}, 4.0 bpw) ===\n", .{ m, label });
    printW8("moe_route_fast (tile=128)", m, route_us, 3, 0, @as(f64, @floatFromInt(pairs * 8)));
    printW8("w4a8_moe_rot_in (g+u int8)", m, rot_us, rot_lnch, 0, rot_bytes);
    printW8("w4a8_moe_gateup_k8 (BM=128)", m, gu_us, gu_lnch, gu_ops, gu_bytes);
    printW8("w4a8_quant_rows (xd->int8)", m, qxd_us, qxd_lnch, 0, qxd_bytes);
    printW8("w4a8_moe_down_k8 (BN=256)", m, dn_us, dn_lnch, dn_ops, dn_bytes);
    printW8("moe_combine (bf16->bf16)", m, comb_us, comb_lnch, 0, comb_bytes);
    printW8("W4A8 GEMM TOTAL (gu+q+dn)", m, gu_us + qxd_us + dn_us, qxd_lnch + gu_lnch + dn_lnch, gu_ops + dn_ops, gu_bytes + dn_bytes);
    printW8("W4A8 FULL MOE PIPELINE", m, route_us + rot_us + gu_us + qxd_us + dn_us + comb_us, 3 + rot_lnch + gu_lnch + qxd_lnch + dn_lnch + comb_lnch, gu_ops + dn_ops, gu_bytes + dn_bytes);
}

pub fn benchW4A8Dense(t: *Rig, flush: DeviceBuffer, m: usize) !void {
    const halves: u32 = 12;
    const w = fmt.Width{ .halves = halves };
    const tw: i64 = @intCast(w.tileWords() / 2);

    var dx = try t.alloc(m * 4096 * 2);
    defer dx.free();
    var dsuh = try t.alloc(4096 * 2);
    defer dsuh.free();
    var dxq0 = try t.alloc(m * 4096);
    defer dxq0.free();
    var dxq1 = try t.alloc(m * 2048);
    defer dxq1.free();
    var dxq2 = try t.alloc(m * 2048);
    defer dxq2.free();
    var dsc = try t.alloc(m * (4096 / 128) * 4);
    defer dsc.free();
    var dsm = try t.alloc(m * (4096 / 128) * 4);
    defer dsm.free();
    var dsvh = try t.alloc(8192 * 2);
    defer dsvh.free();
    var dt0 = try t.alloc((4096 / 16) * (8192 / 16) * w.tileWords() * 2);
    defer dt0.free();
    var dt1 = try t.alloc((2048 / 16) * (4096 / 16) * w.tileWords() * 2);
    defer dt1.free();
    var dy0 = try t.alloc(m * 8192 * 2);
    defer dy0.free();
    var dy1 = try t.alloc(m * 4096 * 2);
    defer dy1.free();
    var dy2 = try t.alloc(m * 512 * 2);
    defer dy2.free();

    const rot_gdn_in: w4a8.RotGroupArgs = .{
        .x = at(dx),
        .x_kind = 2,
        .suh = .{ at(dsuh), at(dsuh), 0, 0 },
        .xq = .{ at(dxq0), at(dxq1), 0, 0 },
        .x_scale = .{ at(dsc), at(dsc), 0, 0 },
        .x_sum = .{ at(dsm), at(dsm), 0, 0 },
        .count = 2,
        .m = @intCast(m),
        .k = 2048,
        .m0 = 0,
    };
    const gdn_in: w4a8.DenseGroupArgs = .{
        .mats = .{
            .{ .xq = at(dxq0), .x_scale = at(dsc), .x_sum = at(dsm), .t = at(dt0), .stride_k = (8192 / 16) * tw, .stride_nb = 8 * tw, .svh = at(dsvh), .y = at(dy0), .y_kind = 2, .n = 8192 },
            .{ .xq = at(dxq1), .x_scale = at(dsc), .x_sum = at(dsm), .t = at(dt1), .stride_k = (4096 / 16) * tw, .stride_nb = 8 * tw, .svh = at(dsvh), .y = at(dy1), .y_kind = 2, .n = 4096 },
            undefined,
            undefined,
        },
        .count = 2,
        .m = @intCast(m),
        .k = 2048,
        .m0 = 0,
        .m_count = @intCast(m),
        .nb0 = 0,
    };
    const gdn_out: w4a8.DenseArgs = .{
        .mat = .{ .xq = at(dxq0), .x_scale = at(dsc), .x_sum = at(dsm), .t = at(dt0), .stride_k = (2048 / 16) * tw, .stride_nb = 8 * tw, .svh = at(dsvh), .y = at(dy1), .y_kind = 2, .n = 2048 },
        .m = @intCast(m),
        .k = 4096,
        .m0 = 0,
        .m_count = @intCast(m),
        .nb0 = 0,
    };
    const qsa_qkv: w4a8.DenseGroupArgs = .{
        .mats = .{
            .{ .xq = at(dxq0), .x_scale = at(dsc), .x_sum = at(dsm), .t = at(dt0), .stride_k = (8192 / 16) * tw, .stride_nb = 8 * tw, .svh = at(dsvh), .y = at(dy0), .y_kind = 2, .n = 8192 },
            .{ .xq = at(dxq1), .x_scale = at(dsc), .x_sum = at(dsm), .t = at(dt1), .stride_k = (512 / 16) * tw, .stride_nb = 8 * tw, .svh = at(dsvh), .y = at(dy2), .y_kind = 2, .n = 512 },
            .{ .xq = at(dxq2), .x_scale = at(dsc), .x_sum = at(dsm), .t = at(dt1), .stride_k = (512 / 16) * tw, .stride_nb = 8 * tw, .svh = at(dsvh), .y = at(dy2), .y_kind = 2, .n = 512 },
            undefined,
        },
        .count = 3,
        .m = @intCast(m),
        .k = 2048,
        .m0 = 0,
        .m_count = @intCast(m),
        .nb0 = 0,
    };

    const Ctx = struct { t: *Rig, rot_in: w4a8.RotGroupArgs, gdn_in: w4a8.DenseGroupArgs, gdn_out: w4a8.DenseArgs, qsa_qkv: w4a8.DenseGroupArgs, m: usize };
    const ctx: Ctx = .{ .t = t, .rot_in = rot_gdn_in, .gdn_in = gdn_in, .gdn_out = gdn_out, .qsa_qkv = qsa_qkv, .m = m };

    const warm: usize = if (m >= 16384) 1 else 2;
    const reps: usize = if (m >= 16384) 5 else 8;
    const ln_rot = try w4a8.rotInGroupSubMs(&t.on, rot_gdn_in, counting);
    const us_rot = try timeKernelCold(t, flush, warm, reps, ctx, struct {
        fn run(c: Ctx) !void {
            _ = try w4a8.rotInGroupSubMs(&c.t.on, c.rot_in, c.t.stream.handle);
        }
    }.run);
    const ln_in = try w4a8.denseGroupSubMs(&t.on, 12, gdn_in, counting);
    const us_in = try timeKernelCold(t, flush, warm, reps, ctx, struct {
        fn run(c: Ctx) !void {
            _ = try w4a8.denseGroupSubMs(&c.t.on, 12, c.gdn_in, c.t.stream.handle);
        }
    }.run);
    const ln_out = try w4a8.denseSubMs(&t.on, 12, gdn_out, counting);
    const us_out = try timeKernelCold(t, flush, warm, reps, ctx, struct {
        fn run(c: Ctx) !void {
            _ = try w4a8.denseSubMs(&c.t.on, 12, c.gdn_out, c.t.stream.handle);
        }
    }.run);
    const ln_qsa = try w4a8.denseGroupSubMs(&t.on, 12, qsa_qkv, counting);
    const us_qsa = try timeKernelCold(t, flush, warm, reps, ctx, struct {
        fn run(c: Ctx) !void {
            _ = try w4a8.denseGroupSubMs(&c.t.on, 12, c.qsa_qkv, c.t.stream.handle);
        }
    }.run);

    const fm: f64 = @floatFromInt(m);
    std.debug.print("\n=== W4A8 INT8 WMMA Dense / Grouped Projections (M={d}, cold, BM=256, BK=32, 6.0 bpw) ===\n", .{m});
    printW8("w4a8_rot_in_group (2x2048)", m, us_rot, ln_rot, 0, fm * (2048 * 2 + 2048 * 2));
    printW8("W4A8 GDN in_proj (12288)", m, us_in, ln_in, 2.0 * fm * 12288.0 * 2048.0, 12288.0 * 2048.0 * 0.75 + fm * (2048 * 2 + 12288 * 2));
    printW8("W4A8 GDN out_proj (2048x4096)", m, us_out, ln_out, 2.0 * fm * 2048.0 * 4096.0, 2048.0 * 4096.0 * 0.75 + fm * (4096 + 2048 * 2));
    printW8("W4A8 QSA q+k+v (9216)", m, us_qsa, ln_qsa, 2.0 * fm * 9216.0 * 2048.0, 9216.0 * 2048.0 * 0.75 + fm * (2048 * 3 + 9216 * 2));
}
