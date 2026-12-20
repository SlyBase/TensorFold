//! Muse Glimmer's HIP combine under the gates: split partials [row][32][splits][130] merged, times sigmoid(gate).
const std = @import("std");
const hip = @import("hip");
const core = @import("core");
const mg = @import("muse_glimmer_ops");
const Rig = @import("contract_rig.zig").Rig;
const Profile = @import("contract_entry.zig").Profile;
const m = @import("contract_muse_glimmer_ref.zig");

const c = core.contract.spec;
const g = core.contract.gates;
const rows = core.contract.rows;

const part = m.head + 2;

/// One fmaf a split into each of l and o, then the division and the gate's product.
fn depth(s: c.Shape) usize {
    return s.n + 2;
}

/// Shape: rows, splits (n), the head width (k); the splits are what the engine's plan gives each served span.
const smoke = [_]c.Shape{ .{ .rows = 1, .n = 16, .k = m.head }, .{ .rows = 1, .n = 8, .k = m.head }, .{ .rows = 32, .n = 8, .k = m.head } };
const full = smoke ++ [_]c.Shape{ .{ .rows = 1, .n = 128, .k = m.head }, .{ .rows = 32, .n = 128, .k = m.head }, .{ .rows = 2048, .n = 7, .k = m.head } };

pub const Combine = struct {
    const vt = g.hooks(Combine);
    rig: Rig,
    ops: *const mg.Ops,
    profile: Profile,
    /// A planted control: the kernel told one split fewer than the partials hold.
    drop: bool = false,
    arena: std.heap.ArenaAllocator,
    shape: c.Shape = undefined,
    fill: g.Fill = .random,
    parts: []f32 = &.{},
    gate: []f64 = &.{},
    /// Per output: the largest relative error of a split's weight.
    err: []f64 = &.{},
    dev: struct { part: u64 = 0, gate: u64 = 0, out: u64 = 0 } = .{},

    pub fn init(a: std.mem.Allocator, r: *const hip.Runtime, s: hip.Stream, ops: *const mg.Ops, profile: Profile) Combine {
        return .{ .rig = .{ .a = a, .r = r, .s = s }, .ops = ops, .profile = profile, .arena = .init(a) };
    }

    pub fn deinit(p: *Combine) void {
        p.rig.deinit();
        p.arena.deinit();
    }

    fn spec(p: *const Combine) c.Spec {
        return .{
            .name = if (p.drop) "hip Muse Glimmer control: combine reads a split fewer" else "hip Muse Glimmer combine gate",
            .accum = .f32,
            .depth = depth,
            .ops = 10,
            .out = .bf16,
            .served = m.pick(p.profile, &smoke, &full),
            .tiles = .{ .{}, .{ .size = 8, .min = 1 }, .{} },
        };
    }

    pub fn kernel(p: *Combine) g.Kernel {
        return .{ .spec = p.spec(), .ctx = p, .vt = &vt, .control = if (p.drop) .shapes else null };
    }

    pub fn count(p: *Combine) usize {
        return p.shape.rows * m.q_heads * m.head;
    }

    fn base(p: *const Combine, r: usize, h: usize, s: usize) usize {
        return ((r * m.q_heads + h) * p.shape.n + s) * part;
    }

    pub fn prepare(p: *Combine, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        const S = shape.n;
        if (shape.rows == 0 or shape.rows > 2048 or S == 0 or S > 512 or shape.k != m.head) return false;
        p.rig.reset();
        _ = p.arena.reset(.retain_capacity);
        p.shape = shape;
        p.fill = fill;
        const a = p.arena.allocator();
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        p.parts = try a.alloc(f32, shape.rows * m.q_heads * S * part);
        for (0..shape.rows) |r| for (0..m.q_heads) |h| for (0..S) |s| {
            const x = p.parts[p.base(r, h, s)..][0..part];
            if (fill == .stress) {
                // m 0 and integer l and o: weights exactly 1, o's split halves cancel, every fp32 sum exact
                const half = S / 2;
                for (x[0..m.head], 0..) |*o, d| {
                    const big: f32 = @floatFromInt(8192 + ((s % @max(half, 1)) * 97 + d * 13 + h) % 8192);
                    o.* = if (s < half) big else if (s < 2 * half) -big + @as(f32, if (s == half) 1 else 0) else 0;
                }
                x[m.head] = 0;
                x[m.head + 1] = @floatFromInt(1 + rng.uintLessThan(u32, 8));
                continue;
            }
            // about one split in eight is empty, never a head's first, as a split past its row's keys is
            if (s > 0 and rng.uintLessThan(u32, 8) == 0) {
                @memset(x[0..m.head], 0);
                x[m.head] = -std.math.inf(f32);
                x[m.head + 1] = 0;
                continue;
            }
            const l = 1 + rng.float(f32) * 300;
            for (x[0..m.head]) |*o| o.* = (rng.float(f32) * 2 - 1) * l * 0.5;
            x[m.head] = rng.float(f32) * 12 - 6;
            x[m.head + 1] = l;
        };
        const gb = try a.alloc(u16, p.count());
        m.randomBf16(rng, gb, 4);
        if (fill == .nonfinite) {
            p.parts[p.base(0, 0, 0) + 5] = std.math.nan(f32);
            p.parts[p.base(1, 3, 0) + m.head + 1] = std.math.inf(f32);
            p.parts[p.base(2, 7, 0) + m.head] = std.math.inf(f32);
            gb[(3 * m.q_heads + 1) * m.head] = m.bits(-std.math.inf(f64));
            gb[(3 * m.q_heads + 2) * m.head] = m.bits(std.math.inf(f64));
        }
        p.gate = try a.alloc(f64, gb.len);
        for (p.gate, gb) |*x, b| x.* = m.val(b);
        p.dev.part = try p.rig.input(std.mem.sliceAsBytes(p.parts));
        p.dev.gate = try p.rig.input(std.mem.sliceAsBytes(gb));
        p.dev.out = try p.rig.output(gb.len * 2);
        return true;
    }

    pub fn run(p: *Combine) !void {
        try p.ops.combineGate(p.rig.s, p.dev.part, p.shape.n - @intFromBool(p.drop and p.shape.n > 1), p.dev.gate, p.dev.out, p.shape.rows);
        try p.rig.s.synchronize();
    }

    pub fn reference(p: *Combine, want: []f64, mag: []f64) !void {
        p.err = try p.arena.allocator().alloc(f64, want.len);
        try p.model(null, .sequential, want, mag);
    }

    pub fn simulate(p: *Combine, acc: c.Accum, order: g.Order, out: []f64) !void {
        const mag = try p.rig.a.alloc(f64, out.len);
        defer p.rig.a.free(mag);
        try p.model(acc, order, out, mag);
    }

    fn model(p: *Combine, acc: ?c.Accum, order: g.Order, out: []f64, mag: []f64) !void {
        const S = p.shape.n;
        const buf = try p.rig.a.alloc(f64, 3 * S);
        defer p.rig.a.free(buf);
        const w = buf[0..S];
        const ls = buf[S .. 2 * S];
        const os = buf[2 * S ..];
        for (0..p.shape.rows) |r| for (0..m.q_heads) |h| {
            var best = -std.math.inf(f64);
            var bad = false;
            for (0..S) |s| {
                const ms: f64 = p.parts[p.base(r, h, s) + m.head];
                if (std.math.isNan(ms)) bad = true;
                if (ms != -std.math.inf(f64)) best = @max(best, ms);
            }
            var worst: f64 = 0;
            for (w, 0..) |*x, s| {
                const ms: f64 = p.parts[p.base(r, h, s) + m.head];
                x.* = if (ms == -std.math.inf(f64)) 0 else @exp(ms - best);
                if (x.* != 0) worst = @max(worst, 2 * m.u32_ * (@abs(ms) + @abs(best)) + 2 * m.u32_);
            }
            for (0..m.head) |d| {
                const i = (r * m.q_heads + h) * m.head + d;
                var l: f64 = 0;
                var o: f64 = 0;
                var abs: f64 = 0;
                for (w, ls, os, 0..) |x, *lt, *ot, s| {
                    const at = p.base(r, h, s);
                    lt.* = if (x == 0) 0 else p.parts[at + m.head + 1] * x;
                    ot.* = if (x == 0) 0 else p.parts[at + d] * x;
                    l += lt.*;
                    o += ot.*;
                    abs += @abs(ot.*);
                }
                if (acc) |a| {
                    l = rows.sumIn(a, order, ls);
                    o = rows.sumIn(a, order, os);
                }
                const gs = m.sigmoid(p.gate[i]);
                out[i] = if (bad) std.math.nan(f64) else o / l * gs;
                mag[i] = abs / l * gs;
                if (acc == null) p.err[i] = worst;
            }
        };
    }

    /// Each split's weight is expf of an f32 difference: its error scales the terms; the chains add gamma(splits).
    pub fn bounds(p: *Combine, want: []const f64, mag: []const f64, allow: []f64) !void {
        const s = p.spec();
        const chain = m.gamma(depth(p.shape));
        for (allow, want, mag, p.err) |*l, w, v, e| {
            const exact = p.fill == .stress;
            l.* = m.store(w, if (exact) @abs(w) * s.ops * m.u32_ else (v + @abs(w)) * (std.math.expm1(2 * e) + chain) + @abs(w) * s.ops * m.u32_);
        }
    }
};
