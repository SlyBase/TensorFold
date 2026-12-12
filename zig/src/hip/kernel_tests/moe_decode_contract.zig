//! MoE decode batch invariance: each row of an M-row round (router to combine) has the bits of the row alone.
const std = @import("std");
const rig = @import("rig.zig");
const ops = @import("../ops/ops.zig");
const dec = @import("../moe_exl3_decode.zig");
const moe = @import("../moe.zig");
const Projection = ops.Projection;
const DeviceBuffer = @import("../memory.zig").DeviceBuffer;

const Rig = rig.Rig;
const gpa = rig.gpa;
const at = rig.at;

const experts: usize = 256;
const top_k: usize = 8;
const d: usize = 2048;
const inter: usize = 512;
const most_rows: usize = 128;

fn tileWords(halves: u32) usize {
    return 4 * @as(usize, halves);
}

fn trellisWords(halves: u32, k: usize, n: usize) usize {
    return (k / 16) * (n / 16) * tileWords(halves);
}

/// A routed expert's width: 4 bpw with every fifth at 5 bpw, as layers of the 4.36 bpw checkpoint mix them.
fn routedHalves(e: usize) u32 {
    return if (e % 5 == 0) 10 else 8;
}

const Fixture = struct {
    bufs: std.ArrayList(DeviceBuffer) = .empty,
    table: dec.Table = undefined,
    cfg: moe.Routed = undefined,
    router: []f32 = &.{},

    fn keep(f: *Fixture, b: DeviceBuffer) !u64 {
        try f.bufs.append(gpa, b);
        return at(b);
    }

    fn deinit(f: *Fixture) void {
        for (f.bufs.items) |*b| b.free();
        f.bufs.deinit(gpa);
        gpa.free(f.router);
    }

    fn words(f: *Fixture, t: *Rig, rng: *rig.Rng, n: usize) !u64 {
        const host = try gpa.alloc(u64, (n + 1) / 2);
        defer gpa.free(host);
        for (host) |*v| v.* = rng.next();
        return f.keep(try t.upload(std.mem.sliceAsBytes(host)[0 .. n * 4]));
    }

    fn halves(f: *Fixture, t: *Rig, rng: *rig.Rng, n: usize, lo: f32, hi: f32) !u64 {
        const host = try gpa.alloc(u16, n);
        defer gpa.free(host);
        for (host) |*v| v.* = rig.f16Bits(lo + (hi - lo) * (0.5 + 0.5 * rng.unit()));
        return f.keep(try t.upload(host));
    }

    /// Pointer table of one projection: routed experts then the shared one (8 bpw), each its own trellis.
    fn stack(f: *Fixture, t: *Rig, rng: *rig.Rng, k: usize, n: usize) !struct { tp: u64, k2: u64 } {
        var tp: [experts + 1]u64 = undefined;
        var k2: [experts + 1]i32 = undefined;
        for (0..experts + 1) |e| {
            const h: u32 = if (e == experts) 16 else routedHalves(e);
            tp[e] = try f.words(t, rng, trellisWords(h, k, n));
            k2[e] = @intCast(h);
        }
        return .{ .tp = try f.keep(try t.upload(&tp)), .k2 = try f.keep(try t.upload(&k2)) };
    }

    fn init(t: *Rig, seed: u64) !Fixture {
        var rng: rig.Rng = .{ .state = seed };
        var f: Fixture = .{};
        errdefer f.deinit();
        const g = try f.stack(t, &rng, d, inter);
        const u = try f.stack(t, &rng, d, inter);
        const dn = try f.stack(t, &rng, inter, d);
        const e_tot = experts + 1;
        f.table = .{
            .tp_g = g.tp,
            .tp_u = u.tp,
            .tp_d = dn.tp,
            .k2_g = g.k2,
            .k2_u = u.k2,
            .k2_d = dn.k2,
            .suh_g = try f.halves(t, &rng, e_tot * d, 0.5, 1.5),
            .suh_u = try f.halves(t, &rng, e_tot * d, 0.5, 1.5),
            .svh_g = try f.halves(t, &rng, e_tot * inter, 0.002, 0.01),
            .svh_u = try f.halves(t, &rng, e_tot * inter, 0.002, 0.01),
            .suh_d = try f.halves(t, &rng, e_tot * inter, 0.5, 1.5),
            .svh_d = try f.halves(t, &rng, e_tot * d, 0.002, 0.01),
        };
        // Router rows held in bf16 (fp32 with zero low halves), the shared expert's gate last.
        f.router = try gpa.alloc(f32, e_tot * d);
        for (f.router) |*v| v.* = @floatCast(rig.bf16Value(rig.bf16Bits(rng.unit() * 0.05)));
        const b16 = try gpa.alloc(u16, f.router.len);
        defer gpa.free(b16);
        for (f.router, b16) |v, *b| b.* = @intCast(@as(u32, @bitCast(v)) >> 16);
        const rows32 = try f.keep(try t.upload(f.router));
        const rows16 = try f.keep(try t.upload(b16));
        const proj: Projection = undefined;
        f.cfg = .{
            .rows32 = rows32,
            .rows16 = rows16,
            .top_k = top_k,
            .rows = e_tot,
            .exact = true,
            .bf16_exact = true,
            .experts = .{ .fused = proj, .down = proj, .count = experts, .width = inter, .dims = d },
        };
        return f;
    }

    /// The round's output rows [rows, d] (bf16) for x rows at `x`.
    fn round(f: *const Fixture, t: *Rig, x: u64, rows: usize, out: []u16) !void {
        var o = t.ops(&t.on);
        o.window = true;
        const m0 = t.arena.mark();
        defer t.arena.release(m0);
        const y = (try dec.run(o, .bf16, f.cfg, f.table, inter, .{ .ptr = x, .kind = .bf16 }, rows)) orelse return error.NoFusedDecode;
        var buf = try t.alloc(rows * d * 2);
        defer buf.free();
        try buf.copyFromAsync(0, y.ptr, rows * d * 2, t.stream);
        try t.stream.synchronize();
        const got = try rig.download(u16, buf);
        defer gpa.free(got);
        @memcpy(out, got);
    }
};

const Routing = enum { random, same, hot, pairs };

/// x rows for a routing: random; all one row; rows leaning on a direction the first experts share; rows in twos.
fn makeRows(f: *const Fixture, rng: *rig.Rng, routing: Routing, x: []u16) void {
    const rows = x.len / d;
    var base: [d]f32 = undefined;
    for (&base) |*v| v.* = rng.unit() * 0.5;
    for (0..rows) |r| {
        if (routing == .pairs and r % 2 == 1) {
            @memcpy(x[r * d ..][0..d], x[(r - 1) * d ..][0..d]);
            continue;
        }
        for (0..d) |c| {
            const v: f32 = switch (routing) {
                .random, .pairs => rng.unit() * 0.5,
                .same => base[c],
                .hot => rng.unit() * 0.5 + if (r % 3 != 2) 4.0 * (f.router[c] + f.router[d + c] + f.router[2 * d + c]) else 0.0,
            };
            x[r * d + c] = rig.bf16Bits(v);
        }
    }
}

fn checkRouting(t: *Rig, f: *const Fixture, rng: *rig.Rng, routing: Routing, row_counts: []const usize) !void {
    const x = try gpa.alloc(u16, most_rows * d);
    defer gpa.free(x);
    makeRows(f, rng, routing, x);
    var dx = try t.upload(x);
    defer dx.free();
    const alone = try gpa.alloc(u16, most_rows * d);
    defer gpa.free(alone);
    for (0..most_rows) |r| try f.round(t, at(dx) + r * d * 2, 1, alone[r * d ..][0..d]);
    const got = try gpa.alloc(u16, most_rows * d);
    defer gpa.free(got);
    for (row_counts) |rows| {
        try f.round(t, at(dx), rows, got[0 .. rows * d]);
        for (0..rows) |r| {
            if (!std.mem.eql(u16, alone[r * d ..][0..d], got[r * d ..][0..d])) {
                std.debug.print("  [moe decode contract] {s} M={d} row {d} differs from the row alone\n", .{ @tagName(routing), rows, r });
                return error.BatchVariant;
            }
        }
    }
    std.debug.print("  [moe decode contract] {s}: M={any} bit-equal to M=1\n", .{ @tagName(routing), row_counts });
}

test "moe decode contract: every row of an M-row round equals the row alone, M=2..128, random and adversarial routings" {
    const t = try Rig.open(96 << 20);
    defer t.close();
    if (!t.bf16) return error.SkipZigTest;
    var f = try Fixture.init(t, 0xC2_0001);
    defer f.deinit();
    var rng: rig.Rng = .{ .state = 0xC2_C0DE };
    const all = [_]usize{ 2, 3, 4, 8, 16, 17, 32, 64, 128 };
    try checkRouting(t, &f, &rng, .random, &all);
    try checkRouting(t, &f, &rng, .same, &all);
    try checkRouting(t, &f, &rng, .hot, &all);
    try checkRouting(t, &f, &rng, .pairs, &all);
}
