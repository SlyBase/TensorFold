//! Shared-round GDN recurrence and HC site at M = 1..32: graph-replay timings and each row's bits as it alone.
const std = @import("std");
const DeviceBuffer = @import("../memory.zig").DeviceBuffer;
const Event = @import("../stream.zig").Event;
const graph = @import("../graph.zig");
const rig = @import("rig.zig");
const exl3_test = @import("exl3.zig");
const plan = @import("../launches/plan.zig");
const plan_ops = @import("../ops/plan.zig");
const hcp = @import("../launches/exl3_plain.zig");
const hcn = @import("../launches/exl3_hc_norm.zig");

const Rig = rig.Rig;
const gpa = rig.gpa;
const at = rig.at;

const kh: usize = 16;
const vh: usize = 32;
const dk: usize = 128;
const dv: usize = 128;
const conv: usize = 4;
const kw = kh * dk;
const ch = 2 * kw + vh * dv;
const hidden: usize = 2048;
const layers: usize = 30;
const state_bytes: usize = vh * dv * dk * 4;
const ms = [_]usize{ 1, 2, 3, 4, 8, 16, 32 };

fn median(v: []f64) f64 {
    std.mem.sort(f64, v, {}, std.sort.asc(f64));
    return v[v.len / 2];
}

const Gdn = struct {
    t: *Rig,
    m: usize,
    qkv: DeviceBuffer,
    xin: DeviceBuffer,
    wa: DeviceBuffer,
    wb: DeviceBuffer,
    cw: DeviceBuffer,
    qw: DeviceBuffer,
    kwb: DeviceBuffer,
    alog: DeviceBuffer,
    dtb: DeviceBuffer,
    y: DeviceBuffer,
    flags: DeviceBuffer,
    first: DeviceBuffer,
    count: DeviceBuffer,
    descs: DeviceBuffer,
    ptrs: DeviceBuffer,
    pool: DeviceBuffer,

    fn launch(g: *const Gdn, layer: usize, slots: usize, y_buf: DeviceBuffer) !void {
        std.debug.assert(slots <= g.m);
        const t = g.t;
        try plan.planGdnConvSingle(&t.on, false, .{
            .x = at(g.qkv),
            .kind = 2,
            .weight = at(g.cw),
            .qw = at(g.qw),
            .kw_w = at(g.kwb),
            .eps = 1e-6,
            .x_in = at(g.xin),
            .ga = at(g.wa),
            .gb = at(g.wb),
            .a_log = at(g.alog),
            .dt_bias = at(g.dtb),
            .y = at(y_buf),
            .flags = at(g.flags),
            .plan = .{ .first = at(g.first), .count = at(g.count), .desc = at(g.ptrs) },
            .layer = @intCast(layer),
            .channels = @intCast(ch),
            .kernel = @intCast(conv),
            .key_heads = @intCast(kh),
            .value_heads = @intCast(vh),
            .dv = @intCast(dv),
            .x_k = @intCast(hidden),
        }, slots, t.stream.handle);
    }
};

/// Per-slot descriptors for 30 layers: entry 2 + 2l = conv state, 3 + 2l = GDN state (one pool, layer-major).
fn gdnSetup(t: *Rig, m: usize, rng: *rig.Rng) !Gdn {
    const hqkv = try gpa.alloc(u16, m * ch);
    defer gpa.free(hqkv);
    for (hqkv) |*v| v.* = rig.bf16Bits(rng.unit());
    const hxin = try gpa.alloc(u16, m * hidden);
    defer gpa.free(hxin);
    for (hxin) |*v| v.* = rig.bf16Bits(rng.unit());
    const hwa = try exl3_test.randomHalves(rng, vh * hidden);
    defer gpa.free(hwa);
    const hwb = try exl3_test.randomHalves(rng, vh * hidden);
    defer gpa.free(hwb);
    const hcw = try gpa.alloc(f32, ch * conv);
    defer gpa.free(hcw);
    for (hcw) |*v| v.* = rng.unit() * 0.25;
    const hn = try gpa.alloc(f32, dk);
    defer gpa.free(hn);
    for (hn) |*v| v.* = 0.8 + rng.unit() * 0.2;
    const hh = try gpa.alloc(f32, vh);
    defer gpa.free(hh);
    for (hh) |*v| v.* = rng.unit() * 0.5;
    const conv_bytes = (conv - 1) * ch * 4;
    const per_layer = state_bytes + conv_bytes;
    var pool = try t.alloc(m * layers * per_layer);
    errdefer pool.free();
    try pool.fill8(0);
    const hd = try gpa.alloc(u64, m * (2 + 2 * layers));
    defer gpa.free(hd);
    @memset(hd, 0);
    for (0..m) |s| for (0..layers) |l| {
        const base = at(pool) + (l * m + s) * per_layer;
        hd[s * (2 + 2 * layers) + 2 + 2 * l] = base + state_bytes;
        hd[s * (2 + 2 * layers) + 3 + 2 * l] = base;
    };
    const descs = try t.upload(hd);
    const hp = try gpa.alloc(u64, m);
    defer gpa.free(hp);
    for (hp, 0..) |*p, s| p.* = at(descs) + s * (2 + 2 * layers) * 8;
    const hf = try gpa.alloc(u32, m);
    defer gpa.free(hf);
    for (hf, 0..) |*f, s| f.* = @intCast(s);
    const hc = try gpa.alloc(u32, m);
    defer gpa.free(hc);
    @memset(hc, 1);
    var flags = try t.alloc(m * kh * 4);
    try flags.fill8(0);
    return .{
        .t = t,
        .m = m,
        .qkv = try t.upload(hqkv),
        .xin = try t.upload(hxin),
        .wa = try t.upload(hwa),
        .wb = try t.upload(hwb),
        .cw = try t.upload(hcw),
        .qw = try t.upload(hn),
        .kwb = try t.upload(hn),
        .alog = try t.upload(hh),
        .dtb = try t.upload(hh),
        .y = try t.alloc(m * vh * dv * 4),
        .flags = flags,
        .first = try t.upload(hf),
        .count = try t.upload(hc),
        .descs = descs,
        .ptrs = try t.upload(hp),
        .pool = pool,
    };
}

fn gdnFree(g: *Gdn) void {
    inline for (.{ "qkv", "xin", "wa", "wb", "cw", "qw", "kwb", "alog", "dtb", "y", "flags", "first", "count", "descs", "ptrs", "pool" }) |f| @field(g, f).free();
}

/// The median of `reps` replays of one HIP graph captured from `body`, as a served round replays it.
fn timeGraph(t: *Rig, reps: usize, ctx: anytype, comptime body: fn (@TypeOf(ctx)) anyerror!void) !f64 {
    try graph.beginCapture(t.stream, .thread_local);
    try body(ctx);
    var g = try graph.endCapture(t.stream);
    defer g.deinit();
    var exec = try g.instantiate();
    defer exec.deinit();
    var start = try Event.init(&t.r, true);
    defer start.deinit();
    var stop = try Event.init(&t.r, true);
    defer stop.deinit();
    try exec.launchOn(t.stream);
    try t.stream.synchronize();
    var samples: [9]f64 = undefined;
    const n = @min(reps, samples.len);
    for (0..n) |i| {
        try start.record(t.stream);
        try exec.launchOn(t.stream);
        try stop.record(t.stream);
        try stop.synchronize();
        samples[i] = @as(f64, @floatCast(try start.elapsedMs(stop))) * 1000.0;
    }
    return median(samples[0..n]);
}

fn timeRounds(t: *Rig, reps: usize, ctx: anytype, comptime body: fn (@TypeOf(ctx)) anyerror!void) !f64 {
    var start = try Event.init(&t.r, true);
    defer start.deinit();
    var stop = try Event.init(&t.r, true);
    defer stop.deinit();
    try body(ctx);
    try t.stream.synchronize();
    var samples: [9]f64 = undefined;
    const n = @min(reps, samples.len);
    for (0..n) |i| {
        try start.record(t.stream);
        try body(ctx);
        try stop.record(t.stream);
        try stop.synchronize();
        samples[i] = @as(f64, @floatCast(try start.elapsedMs(stop))) * 1000.0;
    }
    return median(samples[0..n]);
}

fn gdnRound(g: *const Gdn) anyerror!void {
    for (0..layers) |l| try g.launch(l, g.m, g.y);
}

test "c3 bench: GDN recurrence per layer at M = 1..32 over 30 layers of fp32 state, and x1 == xM per row" {
    const t = try Rig.open(1 << 20);
    defer t.close();
    var rng: rig.Rng = .{ .state = 0xC3D1 };
    std.debug.print("\nGDN conv_plan1_128 (fp32 state, 30 layers, 4 MiB r+w per stream-layer)\n", .{});
    for (ms) |m| {
        var g = try gdnSetup(t, m, &rng);
        defer gdnFree(&g);
        const bytes: f64 = @floatFromInt(m * (2 * state_bytes + 2 * (conv - 1) * ch * 4));
        const us = try timeGraph(t, 7, &g, gdnRound) / @as(f64, layers);
        std.debug.print("  M={d:2}  graph {d:7.1} us/layer  {d:6.1} GB/s  {d:6.2} ms/round(30)\n", .{ m, us, bytes / (us * 1e3), us * 30 / 1e3 });

        // Invariance: the same random states for layers 0..1, all M rows in one launch vs each row alone.
        const prefix = 2 * m * (state_bytes + (conv - 1) * ch * 4);
        const seed = try gpa.alloc(u32, prefix / 4);
        defer gpa.free(seed);
        for (seed) |*v| v.* = @bitCast(rng.unit() * 0.25);
        try g.pool.upload(0, std.mem.sliceAsBytes(seed));
        var y_all = try t.alloc(m * vh * dv * 4);
        defer y_all.free();
        for (0..2) |l| try g.launch(l, m, y_all);
        try t.stream.synchronize();
        const st_all = try gpa.alloc(u32, prefix / 4);
        defer gpa.free(st_all);
        try g.pool.download(0, std.mem.sliceAsBytes(st_all));
        const ya = try rig.download(u32, y_all);
        defer gpa.free(ya);
        try g.pool.upload(0, std.mem.sliceAsBytes(seed));
        var y_one = try t.alloc(m * vh * dv * 4);
        defer y_one.free();
        for (0..2) |l| for (0..m) |s| {
            const hf = [_]u32{@intCast(s)};
            var df = try t.upload(&hf);
            defer df.free();
            // A one-slot plan whose first row is `s` and whose slot 0 is slot s's descriptor.
            const o = t.ops(&t.on);
            try plan_ops.gdnConvSingle(o, false, .{
                .x = at(g.qkv),
                .kind = 2,
                .weight = at(g.cw),
                .qw = at(g.qw),
                .kw_w = at(g.kwb),
                .eps = 1e-6,
                .x_in = at(g.xin),
                .ga = at(g.wa),
                .gb = at(g.wb),
                .a_log = at(g.alog),
                .dt_bias = at(g.dtb),
                .y = at(y_one),
                .flags = at(g.flags),
                .plan = .{ .first = at(df), .count = at(g.count), .desc = at(g.ptrs) + s * 8 },
                .layer = @intCast(l),
                .channels = @intCast(ch),
                .kernel = @intCast(conv),
                .key_heads = @intCast(kh),
                .value_heads = @intCast(vh),
                .dv = @intCast(dv),
                .x_k = @intCast(hidden),
            }, 1);
            try t.stream.synchronize();
        };
        const st_one = try gpa.alloc(u32, prefix / 4);
        defer gpa.free(st_one);
        try g.pool.download(0, std.mem.sliceAsBytes(st_one));
        const yo = try rig.download(u32, y_one);
        defer gpa.free(yo);
        try std.testing.expectEqualSlices(u32, st_all, st_one);
        try std.testing.expectEqualSlices(u32, ya, yo);
    }
}

const Hc = struct {
    t: *Rig,
    m: usize,
    sites: usize,
    h: DeviceBuffer,
    br: DeviceBuffer,
    inj: DeviceBuffer,
    h_out: DeviceBuffer,
    x: DeviceBuffer,
    sc: DeviceBuffer,
    dn_q: DeviceBuffer,
    dn_sc: DeviceBuffer,
    up_q: DeviceBuffer,
    up_sc: DeviceBuffer,
    act: DeviceBuffer,
    inj_out: DeviceBuffer,
    mix: DeviceBuffer,
    work: DeviceBuffer,
    fused: bool = false,
    /// 0: the whole site; 1, 2, 3: only today's norm, gates or mix launch (timing breakdown).
    only: u8 = 0,
};

const wide = 4 * hidden;
const low: usize = 256;
const n_down: usize = 260;
const dn_bytes = n_down * wide;
const up_bytes = wide * low;

fn hcSetup(t: *Rig, m: usize, sites: usize, rng: *rig.Rng) !Hc {
    const hb = try gpa.alloc(u16, m * wide);
    defer gpa.free(hb);
    for (hb) |*v| v.* = rig.bf16Bits((rng.unit() * 2 - 1) * 0.6);
    const hi = try gpa.alloc(u16, m * 4);
    defer gpa.free(hi);
    for (hi) |*v| v.* = rig.bf16Bits(rng.unit());
    const hs = try gpa.alloc(f32, wide);
    defer gpa.free(hs);
    for (hs) |*v| v.* = 0.5 + rng.unit();
    const q = try gpa.alloc(u8, sites * dn_bytes);
    defer gpa.free(q);
    for (q) |*v| v.* = @intCast(@as(u32, @intFromFloat(@abs(rng.unit()) * 250)) & 0xff);
    const qs = try gpa.alloc(f32, sites * n_down * (wide / 128));
    defer gpa.free(qs);
    for (qs) |*v| v.* = 0.001 + rng.unit() * 0.004;
    var work = try t.alloc(hcp.hc_fuse_work_bytes);
    try work.fill8(0);
    var h_out = try t.alloc(m * wide * 2);
    try h_out.fill8(0);
    var inj_out = try t.alloc(m * 4 * 2);
    try inj_out.fill8(0);
    return .{
        .t = t,
        .m = m,
        .sites = sites,
        .h = try t.upload(hb),
        .br = try t.upload(hb[0 .. m * hidden]),
        .inj = try t.upload(hi),
        .h_out = h_out,
        .x = try t.alloc(m * wide * 2),
        .sc = try t.upload(hs),
        .dn_q = try t.upload(q),
        .dn_sc = try t.upload(qs),
        .up_q = try t.upload(q[0 .. sites * up_bytes]),
        .up_sc = try t.upload(qs[0 .. sites * wide * (low / 128)]),
        .act = try t.alloc(m * low * 2),
        .inj_out = inj_out,
        .mix = try t.alloc(m * hidden * 2),
        .work = work,
    };
}

fn hcFree(c: *Hc) void {
    inline for (.{ "h", "br", "inj", "h_out", "x", "sc", "dn_q", "dn_sc", "up_q", "up_sc", "act", "inj_out", "mix", "work" }) |f| @field(c, f).free();
}

/// Today's decode path for one site: M = 1 one fused launch; M > 1 fn_hc_norm + gates_i8_wmma + mix_i8_wmma.
fn hcSite(c: *const Hc, site: usize, rows: usize, row0: usize) !void {
    const t = c.t;
    const dq = at(c.dn_q) + site * dn_bytes;
    const ds = at(c.dn_sc) + site * n_down * (wide / 128) * 4;
    const uq = at(c.up_q) + site * up_bytes;
    const us = at(c.up_sc) + site * wide * (low / 128) * 4;
    const h = at(c.h) + row0 * wide * 2;
    const br = at(c.br) + row0 * hidden * 2;
    const inj = at(c.inj) + row0 * 8;
    const h_out = at(c.h_out) + row0 * wide * 2;
    const x = at(c.x) + row0 * wide * 2;
    const act = at(c.act) + row0 * low * 2;
    const inj_out = at(c.inj_out) + row0 * 8;
    const mix = at(c.mix) + row0 * hidden * 2;
    if (rows == 1) {
        return hcp.hcNormGatesMixI8Wmma(&t.on, .{
            .h_in = h,
            .branch = br,
            .inj_in = inj,
            .h_out = h_out,
            .x_out = x,
            .scale = at(c.sc),
            .dn_q = dq,
            .dn_sc = ds,
            .up_q = uq,
            .up_sc = us,
            .act = act,
            .inj_out = inj_out,
            .mixed = mix,
            .work = at(c.work),
            .eps = 1e-6,
            .n_down = @intCast(n_down),
        }, t.stream.handle);
    }
    if (c.fused and rows <= hcn.hc_norm_gates_max_rows) {
        try hcn.hcNormGatesI8Wmma(&t.on, .{
            .gates = .{ .x = 0, .dn_q = dq, .dn_sc = ds, .act = act, .inj_out = inj_out, .work = at(c.work), .rows = @intCast(rows), .n_down = @intCast(n_down) },
            .h_in = h,
            .branch = br,
            .inj_in = inj,
            .h_out = h_out,
            .x_out = x,
            .scale = at(c.sc),
            .eps = 1e-6,
        }, t.stream.handle);
        return hcp.hcMixI8Wmma(&t.on, act, uq, us, x, mix, rows, t.stream.handle);
    }
    if (c.only == 1) return t.on.fn_hc_norm(@ptrFromInt(h), @ptrFromInt(br), @ptrFromInt(inj), @ptrFromInt(h_out), @ptrFromInt(x), @ptrFromInt(at(c.sc)), 2, @intCast(rows), 4, hidden, 1e-6, t.stream.handle);
    if (c.only == 2) return hcp.hcGatesI8Wmma(&t.on, .{ .x = x, .dn_q = dq, .dn_sc = ds, .act = act, .inj_out = inj_out, .work = at(c.work), .rows = @intCast(rows), .n_down = @intCast(n_down) }, t.stream.handle);
    if (c.only == 3) return hcp.hcMixI8Wmma(&t.on, act, uq, us, x, mix, rows, t.stream.handle);
    try t.on.fn_hc_norm(@ptrFromInt(h), @ptrFromInt(br), @ptrFromInt(inj), @ptrFromInt(h_out), @ptrFromInt(x), @ptrFromInt(at(c.sc)), 2, @intCast(rows), 4, hidden, 1e-6, t.stream.handle);
    try hcp.hcGatesI8Wmma(&t.on, .{ .x = x, .dn_q = dq, .dn_sc = ds, .act = act, .inj_out = inj_out, .work = at(c.work), .rows = @intCast(rows), .n_down = @intCast(n_down) }, t.stream.handle);
    try hcp.hcMixI8Wmma(&t.on, act, uq, us, x, mix, rows, t.stream.handle);
}

fn hcRound(c: *const Hc) anyerror!void {
    for (0..80) |i| try hcSite(c, i % c.sites, c.m, 0);
}

test "c3 bench: HC site (norm + gates + mix) at M = 1..32, 80 sites a round, and x1 == xM per row" {
    const t = try Rig.open(1 << 20);
    defer t.close();
    if (!t.on.dense.wmma12) return error.SkipZigTest;
    t.on.hc_i8 = true;
    var rng: rig.Rng = .{ .state = 0xC3E1 };
    std.debug.print("\nHC site (24 distinct sites, 4.2 MB int8 weights each)\n", .{});
    for (ms) |m| {
        var c = try hcSetup(t, m, 24, &rng);
        defer hcFree(&c);
        const names = [_][]const u8{ "today", "fused", "norm", "gates", "mix" };
        for (names, 0..) |name, v| {
            if (m == 1 and v >= 2) break;
            c.fused = v == 1;
            c.only = if (v >= 2) @intCast(v - 1) else 0;
            const us = try timeRounds(t, 7, &c, hcRound) / 80.0;
            const gus = try timeGraph(t, 7, &c, hcRound) / 80.0;
            std.debug.print("  M={d:2} {s:5} {d:7.2} us/site  {d:6.2} ms/round(80) | graph {d:7.2} us/site {d:6.2} ms/round\n", .{ m, name, us, us * 80 / 1e3, gus, gus * 80 / 1e3 });
        }
        c.fused = false;
        c.only = 0;
        if (m == 1) continue;
        // Today's M rows vs each row alone (the fused M = 1 kernel), then the norm-fused M rows vs today's.
        try hcSite(&c, 3, m, 0);
        try t.stream.synchronize();
        const outs = [_]DeviceBuffer{ c.h_out, c.x, c.act, c.inj_out, c.mix };
        var all: [5][]u16 = undefined;
        for (outs, 0..) |b, i| all[i] = try rig.download(u16, b);
        defer for (all) |a| gpa.free(a);
        for (outs) |b| try b.fill8(0);
        for (0..m) |r| try hcSite(&c, 3, 1, r);
        try t.stream.synchronize();
        for (outs, 0..) |b, i| {
            const one = try rig.download(u16, b);
            defer gpa.free(one);
            try std.testing.expectEqualSlices(u16, all[i], one);
        }
        for (outs) |b| try b.fill8(0);
        c.fused = true;
        try hcSite(&c, 3, m, 0);
        c.fused = false;
        try t.stream.synchronize();
        for (outs, 0..) |b, i| {
            const two = try rig.download(u16, b);
            defer gpa.free(two);
            try std.testing.expectEqualSlices(u16, all[i], two);
        }
    }
}
