//! Qwen4-35B-A3B EXL3 microbenchmark on HIP: per-kernel us, TFLOP/s vs 157.9 TF roof, GB/s vs 629.9 GB/s.

const std = @import("std");
const core = @import("core");
const Event = @import("../stream.zig").Event;
const DeviceBuffer = @import("../memory.zig").DeviceBuffer;
const counting = @import("../launches/util.zig").counting;
const rig = @import("rig.zig");
const pre = @import("../launches/exl3_prefill.zig");
const w8bench = @import("exl3_w4a8_bench.zig");
const fmt = core.exl3_format;

const Rig = rig.Rig;
const gpa = rig.gpa;
const at = rig.at;
const bf16_roof_tf: f64 = 157.9;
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
        samples[i] = @as(f64, @floatCast(try start.elapsedMs(stop))) * 1000.0; // us
    }
    return median(samples[0..n]);
}

fn printRow(name: []const u8, m: usize, us: f64, launches: usize, flops: f64, bytes: f64) void {
    const tf = if (us > 0) (flops / (us * 1e6)) else 0;
    const gbs = if (us > 0) (bytes / (us * 1e3)) else 0;
    const max_launch_us = us / @as(f64, @floatFromInt(@max(launches, 1)));
    const us_tok_40 = (us * q4_layers) / @as(f64, @floatFromInt(m));
    std.debug.print(
        "{s:<28} {d:7.1} us ({d:5.2} us/t*40) | {d:2} lnch ({d:5.1} us/l) | {d:6.2} TF ({d:4.1}% BF16) | {d:5.1} GB/s ({d:4.1}%)\n",
        .{ name, us, us_tok_40, launches, max_launch_us, tf, 100.0 * tf / bf16_roof_tf, gbs, 100.0 * gbs / dram_roof_gbs },
    );
}

fn benchMoe(t: *Rig, flush: DeviceBuffer, m: usize) !void {
    const experts: usize = 256;
    const top_k: usize = 8;
    const pairs: usize = m * top_k;
    const k: usize = 2048;
    const n: usize = 512;
    const d: usize = 2048;
    const halves: u32 = 8;
    const w = fmt.Width{ .halves = halves };
    const tw: i64 = @intCast(w.tileWords() / 2);

    var rng: rig.Rng = .{ .state = 0x9700 + m };
    const pick = try gpa.alloc(i32, pairs);
    defer gpa.free(pick);
    const wts = try gpa.alloc(f32, pairs);
    defer gpa.free(wts);
    for (0..m) |r| {
        for (0..top_k) |s| {
            pick[r * top_k + s] = @intCast((rng.next() + s * 31) % experts);
            wts[r * top_k + s] = 1.0 / @as(f32, @floatFromInt(top_k));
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

    const cap = pre.moeCapacity(pairs, experts, pre.moe_tile);
    var dmem = try t.alloc(pairs * 4);
    defer dmem.free();
    var ditems = try t.alloc(cap * 3 * 4);
    defer ditems.free();
    var dicnt = try t.alloc(4);
    defer dicnt.free();
    var dxg = try t.alloc(pairs * k * 2);
    defer dxg.free();
    var dxu = try t.alloc(pairs * k * 2);
    defer dxu.free();
    var dxd = try t.alloc(pairs * n * 2);
    defer dxd.free();
    var dy = try t.alloc(pairs * d * 4);
    defer dy.free();
    var dout = try t.alloc(m * d * 4);
    defer dout.free();

    const gu_args: pre.MoeGateUpArgs = .{
        .xg = at(dxg),
        .xu = at(dxu),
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
        .xd = at(dxd),
        .k = k,
        .n = n,
        .limit = 0,
        .act_mode = 2,
        .item_start = 0,
    };
    const dn_args: pre.MoeDownArgs = .{
        .xd = at(dxd),
        .td_base = at(dtd),
        .td_ptrs = 0,
        .stride_e = @intCast(e_dn_bytes / 4),
        .stride_k = @as(i64, @intCast(d / 16)) * tw,
        .stride_nb = 8 * tw,
        .items = at(ditems),
        .item_count = at(dicnt),
        .members = at(dmem),
        .svh_d = at(dsvhd),
        .y = at(dy),
        .y_kind = 0,
        .k = n,
        .d = d,
        .item_start = 0,
    };

    const Ctx = struct {
        t: *Rig,
        dx: u64,
        dpick: u64,
        dwts: u64,
        dmem: u64,
        ditems: u64,
        dicnt: u64,
        dsuhg: u64,
        dsuhu: u64,
        dxg: u64,
        dxu: u64,
        dy: u64,
        dout: u64,
        dout_buf: DeviceBuffer,
        gu: pre.MoeGateUpArgs,
        dn: pre.MoeDownArgs,
        cap: usize,
        pairs: usize,
        m: usize,
    };
    const ctx: Ctx = .{
        .t = t,
        .dx = at(dx),
        .dpick = at(dpick),
        .dwts = at(dwts),
        .dmem = at(dmem),
        .ditems = at(ditems),
        .dicnt = at(dicnt),
        .dsuhg = at(dsuhg),
        .dsuhu = at(dsuhu),
        .dxg = at(dxg),
        .dxu = at(dxu),
        .dy = at(dy),
        .dout = at(dout),
        .dout_buf = dout,
        .gu = gu_args,
        .dn = dn_args,
        .cap = cap,
        .pairs = pairs,
        .m = m,
    };

    const warm: usize = if (m >= 16384) 1 else 2;
    const reps: usize = if (m >= 16384) 5 else 8;
    const route_us = try timeKernelCold(t, flush, warm, reps, ctx, struct {
        fn run(c: Ctx) !void {
            try pre.moeRoute(&c.t.on, c.dpick, c.pairs, 256, pre.moe_tile, c.dmem, c.ditems, c.dicnt, c.cap, c.t.stream.handle);
        }
    }.run);
    const rot_lnch = try pre.moeRotInSubMs(&t.on, at(dx), 2, at(ditems), at(dicnt), at(dmem), at(dsuhg), at(dsuhu), at(dxg), at(dxu), 2048, 8, cap, pairs, counting);
    const rot_us = try timeKernelCold(t, flush, warm, reps, ctx, struct {
        fn run(c: Ctx) !void {
            _ = try pre.moeRotInSubMs(&c.t.on, c.dx, 2, c.ditems, c.dicnt, c.dmem, c.dsuhg, c.dsuhu, c.dxg, c.dxu, 2048, 8, c.cap, c.pairs, c.t.stream.handle);
        }
    }.run);
    const gu_lnch = try pre.moeGateUpSubMs(&t.on, 8, gu_args, cap, pairs, counting);
    const gu_us = try timeKernelCold(t, flush, warm, reps, ctx, struct {
        fn run(c: Ctx) !void {
            _ = try pre.moeGateUpSubMs(&c.t.on, 8, c.gu, c.cap, c.pairs, c.t.stream.handle);
        }
    }.run);
    const dn_lnch = try pre.moeDownSubMs(&t.on, 8, dn_args, cap, pairs, counting);
    const dn_us = try timeKernelCold(t, flush, warm, reps, ctx, struct {
        fn run(c: Ctx) !void {
            _ = try pre.moeDownSubMs(&c.t.on, 8, c.dn, c.cap, c.pairs, c.t.stream.handle);
        }
    }.run);
    const comb_lnch = try pre.moeCombineSubMs(&t.on, at(dy), 0, at(dwts), 0, at(dout), 2, m, 8, 8, 2048, counting);
    const comb_us = try timeKernelCold(t, flush, warm, reps, ctx, struct {
        fn run(c: Ctx) !void {
            _ = try pre.moeCombineSubMs(&c.t.on, c.dy, 0, c.dwts, 0, c.dout, 2, c.m, 8, 8, 2048, c.t.stream.handle);
        }
    }.run);

    const f_p: f64 = @floatFromInt(pairs);
    const f_m: f64 = @floatFromInt(m);
    const gu_flops = 4.0 * f_p * 2048.0 * 512.0;
    const dn_flops = 2.0 * f_p * 512.0 * 2048.0;
    const gu_bytes = @as(f64, @floatFromInt(2 * experts * e_gu_bytes)) + f_p * (2 * 2048 + 512) * 2.0;
    const dn_bytes = @as(f64, @floatFromInt(experts * e_dn_bytes)) + f_p * (512 * 2 + 2048 * 4);
    const rot_bytes = f_m * 2048.0 * 2.0 + f_p * 2048.0 * 4.0;
    const comb_bytes = f_p * 2048.0 * 4.0 + f_m * 2048.0 * 2.0;

    std.debug.print("\n=== Qwen4-35B-A3B FP16 Routed MoE (M={d}, cold, E=256, top_k=8, I=512, 4.0 bpw) ===\n", .{m});
    printRow("moe_route", m, route_us, 1, 0, @as(f64, @floatFromInt(pairs * 8)));
    printRow("moe_rot_in (g+u)", m, rot_us, rot_lnch, 0, rot_bytes);
    printRow("moe_gateup_k8 (fused)", m, gu_us, gu_lnch, gu_flops, gu_bytes);
    printRow("moe_down_k8 (fp32 y)", m, dn_us, dn_lnch, dn_flops, dn_bytes);
    printRow("moe_combine (fp32->bf16)", m, comb_us, comb_lnch, 0, comb_bytes);
    printRow("FP16 FULL MOE (scatter)", m, route_us + rot_us + gu_us + dn_us + comb_us, 1 + rot_lnch + gu_lnch + dn_lnch + comb_lnch, gu_flops + dn_flops, gu_bytes + dn_bytes);
}

fn benchDense(t: *Rig, flush: DeviceBuffer, m: usize) !void {
    const halves: u32 = 12;
    const w = fmt.Width{ .halves = halves };
    const tw: i64 = @intCast(w.tileWords() / 2);

    var dx = try t.alloc(m * 4096 * 2);
    defer dx.free();
    var dxh0 = try t.alloc(m * 4096 * 2);
    defer dxh0.free();
    var dxh1 = try t.alloc(m * 2048 * 2);
    defer dxh1.free();
    var dxh2 = try t.alloc(m * 2048 * 2);
    defer dxh2.free();
    var dsuh = try t.alloc(4096 * 2);
    defer dsuh.free();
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

    const gdn_in: pre.DenseGroupArgs = .{
        .mats = .{
            .{ .xh = at(dxh0), .t = at(dt0), .stride_k = (8192 / 16) * tw, .stride_nb = 8 * tw, .svh = at(dsvh), .y = at(dy0), .y_kind = 2, .n = 8192 },
            .{ .xh = at(dxh1), .t = at(dt1), .stride_k = (4096 / 16) * tw, .stride_nb = 8 * tw, .svh = at(dsvh), .y = at(dy1), .y_kind = 2, .n = 4096 },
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
    const gdn_out: pre.DenseArgs = .{
        .mat = .{ .xh = at(dxh0), .t = at(dt0), .stride_k = (2048 / 16) * tw, .stride_nb = 8 * tw, .svh = at(dsvh), .y = at(dy1), .y_kind = 2, .n = 2048 },
        .m = @intCast(m),
        .k = 4096,
        .m0 = 0,
        .m_count = @intCast(m),
        .nb0 = 0,
    };
    const qsa_qkv: pre.DenseGroupArgs = .{
        .mats = .{
            .{ .xh = at(dxh0), .t = at(dt0), .stride_k = (8192 / 16) * tw, .stride_nb = 8 * tw, .svh = at(dsvh), .y = at(dy0), .y_kind = 2, .n = 8192 },
            .{ .xh = at(dxh1), .t = at(dt1), .stride_k = (512 / 16) * tw, .stride_nb = 8 * tw, .svh = at(dsvh), .y = at(dy2), .y_kind = 2, .n = 512 },
            .{ .xh = at(dxh2), .t = at(dt1), .stride_k = (512 / 16) * tw, .stride_nb = 8 * tw, .svh = at(dsvh), .y = at(dy2), .y_kind = 2, .n = 512 },
            undefined,
        },
        .count = 3,
        .m = @intCast(m),
        .k = 2048,
        .m0 = 0,
        .m_count = @intCast(m),
        .nb0 = 0,
    };
    const sh_gu: pre.DenseGateUpArgs = .{
        .xg = at(dxh0),
        .xu = at(dxh1),
        .tg = at(dt1),
        .tu = at(dt1),
        .stride_k = (512 / 16) * tw,
        .stride_nb = 8 * tw,
        .svh_g = at(dsvh),
        .svh_u = at(dsvh),
        .suh_d = at(dsuh),
        .xd = at(dy2),
        .m = @intCast(m),
        .k = 2048,
        .n = 512,
        .limit = 0,
        .act_mode = 2,
        .m0 = 0,
        .m_count = @intCast(m),
        .nb0 = 0,
    };

    const Ctx = struct { t: *Rig, gdn_in: pre.DenseGroupArgs, gdn_out: pre.DenseArgs, qsa_qkv: pre.DenseGroupArgs, sh_gu: pre.DenseGateUpArgs };
    const ctx: Ctx = .{ .t = t, .gdn_in = gdn_in, .gdn_out = gdn_out, .qsa_qkv = qsa_qkv, .sh_gu = sh_gu };

    const warm: usize = if (m >= 16384) 1 else 2;
    const reps: usize = if (m >= 16384) 5 else 8;
    const ln_gdn_in = try pre.denseGroupSubMs(&t.on, 12, gdn_in, counting);
    const us_gdn_in = try timeKernelCold(t, flush, warm, reps, ctx, struct {
        fn run(c: Ctx) !void {
            _ = try pre.denseGroupSubMs(&c.t.on, 12, c.gdn_in, c.t.stream.handle);
        }
    }.run);
    const ln_gdn_out = try pre.denseSubMs(&t.on, 12, gdn_out, counting);
    const us_gdn_out = try timeKernelCold(t, flush, warm, reps, ctx, struct {
        fn run(c: Ctx) !void {
            _ = try pre.denseSubMs(&c.t.on, 12, c.gdn_out, c.t.stream.handle);
        }
    }.run);
    const ln_qsa = try pre.denseGroupSubMs(&t.on, 12, qsa_qkv, counting);
    const us_qsa = try timeKernelCold(t, flush, warm, reps, ctx, struct {
        fn run(c: Ctx) !void {
            _ = try pre.denseGroupSubMs(&c.t.on, 12, c.qsa_qkv, c.t.stream.handle);
        }
    }.run);
    const ln_sh = try pre.denseGateUpSubMs(&t.on, 12, sh_gu, counting);
    const us_sh = try timeKernelCold(t, flush, warm, reps, ctx, struct {
        fn run(c: Ctx) !void {
            _ = try pre.denseGateUpSubMs(&c.t.on, 12, c.sh_gu, c.t.stream.handle);
        }
    }.run);

    const fm: f64 = @floatFromInt(m);
    std.debug.print("\n=== Qwen4-35B-A3B FP16 Dense / Grouped Projections (M={d}, cold, 6.0 bpw) ===\n", .{m});
    printRow("GDN in_proj (qkv+z 12288)", m, us_gdn_in, ln_gdn_in, 2.0 * fm * 12288.0 * 2048.0, 12288.0 * 2048.0 * 0.75 + fm * (2048 * 4 + 12288 * 2));
    printRow("GDN out_proj (2048x4096)", m, us_gdn_out, ln_gdn_out, 2.0 * fm * 2048.0 * 4096.0, 2048.0 * 4096.0 * 0.75 + fm * (4096 + 2048) * 2.0);
    printRow("QSA q+k+v (8192+512+512)", m, us_qsa, ln_qsa, 2.0 * fm * 9216.0 * 2048.0, 9216.0 * 2048.0 * 0.75 + fm * (2048 * 6 + 9216 * 2));
    printRow("Shared gate+up (2x512x2048)", m, us_sh, ln_sh, 4.0 * fm * 512.0 * 2048.0, 2.0 * 512.0 * 2048.0 * 0.75 + fm * (2048 * 4 + 512 * 2));
}

test "Qwen4-35B-A3B EXL3 R9700 microbenchmark" {
    const t = try Rig.open(1 << 20);
    defer t.close();
    var flush = try t.alloc(128 * 1024 * 1024);
    defer flush.free();
    try benchMoe(t, flush, 2048);
    try benchDense(t, flush, 2048);
    try benchMoe(t, flush, 8192);
    try benchDense(t, flush, 8192);
    try benchMoe(t, flush, 32768);
    try benchDense(t, flush, 32768);
    try w8bench.benchW4A8Moe(t, flush, 2048, false);
    try w8bench.benchW4A8Dense(t, flush, 2048);
    try w8bench.benchW4A8Moe(t, flush, 8192, false);
    try w8bench.benchW4A8Dense(t, flush, 8192);
    try w8bench.benchW4A8Moe(t, flush, 32768, false);
    try w8bench.benchW4A8Dense(t, flush, 32768);
}

test "head screen Qwen4 bench" {
    const exl3 = @import("../launches/exl3.zig");
    const sl = exl3.mm16.screen;
    const t = try Rig.open(1 << 20);
    defer t.close();
    if (!t.on.dense.wmma12) return error.SkipZigTest;
    var flush = try t.alloc(128 * 1024 * 1024);
    defer flush.free();

    const k: usize = 2048;
    const n: usize = 248320; // 1940 * 128
    const nb = n / 128;
    const hot: usize = 16;
    const w16 = fmt.Width{ .halves = 16 };
    const st_k: u64 = @intCast((n / 16) * (w16.tileWords() / 2));
    const st_nb: u64 = @intCast(8 * (w16.tileWords() / 2));

    var dsuh = try t.alloc(k * 2);
    defer dsuh.free();
    var dsvh = try t.alloc(n * 2);
    defer dsvh.free();
    var dtr = try t.alloc((k / 16) * (n / 16) * w16.tileWords() * 2);
    defer dtr.free();
    // Fill with non-zero deterministic pattern so dequant + screen work is realistic.
    try dsuh.fill8Async(0x3c, t.stream);
    try dsvh.fill8Async(0x3c, t.stream);
    try dtr.fill8Async(0x5a, t.stream);

    var dcodes4 = try t.alloc(sl.code4Bytes(k, n));
    defer dcodes4.free();
    var dscales4 = try t.alloc(sl.scaleBytes(k, n));
    defer dscales4.free();
    var dcodes2 = try t.alloc(sl.code4Bytes(k, n));
    defer dcodes2.free();
    var dscales2 = try t.alloc(sl.scaleBytes(k, n));
    defer dscales2.free();
    var denorm4 = try t.alloc(sl.enormBytes(n));
    defer denorm4.free();
    var denorm6 = try t.alloc(sl.enormBytes(n));
    defer denorm6.free();
    var dcodes2b = try t.alloc(sl.code2Bytes(k, n));
    defer dcodes2b.free();
    var dscales2b = try t.alloc(sl.scaleBytes(k, n));
    defer dscales2b.free();
    try dcodes4.fill8Async(0x73, t.stream);
    try dscales4.fill8Async(0x38, t.stream);
    try dcodes2.fill8Async(0x55, t.stream);
    try dscales2.fill8Async(0x34, t.stream);
    try denorm4.fill8Async(0x3a, t.stream);
    try denorm6.fill8Async(0x38, t.stream);
    try dcodes2b.fill8Async(0x55, t.stream);
    try dscales2b.fill8Async(0x38, t.stream);

    const head: exl3.mm16.Member = .{
        .suh = at(dsuh),
        .t = .{ .words = at(dtr), .halves = 16, .stride_k = st_k, .stride_nb = st_nb },
        .svh = at(dsvh),
        .y = 0,
        .n = n,
    };

    std.debug.print("\n=== Qwen4-35B-A3B LM-Head Screen Cold Latency (K=2048, N=248320, K=8b) ===\n", .{});
    for ([_]usize{ 1, 4, 8 }) |rows| {
        var dxh = try t.alloc(rows * k * 2);
        defer dxh.free();
        var dy = try t.alloc(rows * n * 2);
        defer dy.free();
        var dyf = try t.alloc(rows * n * 4);
        defer dyf.free();
        var dbmax = try t.alloc(rows * nb * 4);
        defer dbmax.free();
        var dbub4 = try t.alloc(sl.bub4Bytes(rows, n));
        defer dbub4.free();
        var dxstats = try t.alloc(sl.xstatsBytes(rows, k));
        defer dxstats.free();
        var dlist = try t.alloc(rows * hot * 4);
        defer dlist.free();
        var dbest = try t.alloc(rows * 4);
        defer dbest.free();
        var dneed = try t.alloc(nb);
        defer dneed.free();
        var dsurv = try t.alloc(nb * 4);
        defer dsurv.free();
        try dxh.fill8Async(0x3b, t.stream);
        try t.stream.synchronize();

        var full = head;
        full.y = at(dy);
        const Ctx = struct {
            t: *Rig,
            full: exl3.mm16.Member,
            dxh: u64,
            dy: u64,
            dyf: u64,
            dbmax: u64,
            dbub4: u64,
            dxstats: u64,
            dlist: u64,
            dbest: u64,
            dneed: u64,
            dsurv: u64,
            dcodes4: u64,
            dscales4: u64,
            dcodes2: u64,
            dscales2: u64,
            denorm4: u64,
            denorm6: u64,
            dcodes2b: u64,
            dscales2b: u64,
            rows: usize,
        };
        const ctx: Ctx = .{
            .t = t,
            .full = full,
            .dxh = at(dxh),
            .dy = at(dy),
            .dyf = at(dyf),
            .dbmax = at(dbmax),
            .dbub4 = at(dbub4),
            .dxstats = at(dxstats),
            .dlist = at(dlist),
            .dbest = at(dbest),
            .dneed = at(dneed),
            .dsurv = at(dsurv),
            .dcodes4 = at(dcodes4),
            .dscales4 = at(dscales4),
            .dcodes2 = at(dcodes2),
            .dscales2 = at(dscales2),
            .denorm4 = at(denorm4),
            .denorm6 = at(denorm6),
            .dcodes2b = at(dcodes2b),
            .dscales2b = at(dscales2b),
            .rows = rows,
        };

        const us_full = try timeKernelCold(t, flush, 2, 7, ctx, struct {
            fn run(c: Ctx) !void {
                try exl3.mm16.project(&c.t.on, c.dxh, 1, false, &.{c.full}, 2, c.rows, k, 1, 0, c.t.on.exl3.flags, c.t.stream.handle);
            }
        }.run);
        const us_simt_s1 = try timeKernelCold(t, flush, 2, 7, ctx, struct {
            fn run(c: Ctx) !void {
                try sl.screenSimt(&c.t.on, .{ .xh = c.dxh, .codes = c.dcodes4, .scales = c.dscales4, .enorm = c.denorm4, .y = c.dy, .y_f32 = c.dyf, .bmax = c.dbmax, .bub = c.dbub4, .xstats = c.dxstats, .y_kind = 2, .m = @intCast(c.rows), .k = k, .n = n }, c.t.stream.handle);
            }
        }.run);
        const us_w12_s1 = try timeKernelCold(t, flush, 2, 7, ctx, struct {
            fn run(c: Ctx) !void {
                try sl.screenW12(&c.t.on, .{ .xh = c.dxh, .codes = c.dcodes4, .scales = c.dscales4, .enorm = c.denorm4, .y = c.dy, .y_f32 = c.dyf, .bmax = c.dbmax, .bub = c.dbub4, .xstats = c.dxstats, .y_kind = 2, .m = @intCast(c.rows), .k = k, .n = n }, c.t.stream.handle);
            }
        }.run);
        const us_2b_s1 = try timeKernelCold(t, flush, 2, 7, ctx, struct {
            fn run(c: Ctx) !void {
                try sl.screen2b(&c.t.on, .{ .xh = c.dxh, .codes = c.dcodes2b, .scales = c.dscales2b, .y = c.dy, .bmax = c.dbmax, .y_kind = 2, .m = @intCast(c.rows), .k = k, .n = n }, c.t.stream.handle);
            }
        }.run);
        std.debug.print(
            "M={d}: full_mm16={d:6.1}us | 4b_SIMT_s1={d:6.1}us | 4b_WMMA_s1={d:6.1}us ({d:.2}x vs SIMT, {d:.2}x vs full) | 2b_s1={d:6.1}us\n",
            .{ rows, us_full, us_simt_s1, us_w12_s1, us_simt_s1 / us_w12_s1, us_full / us_w12_s1, us_2b_s1 },
        );
    }
}
