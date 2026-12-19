//! tf_mgv_pos_add and tf_mgv_rope under the contract: in place, each output in float64's range at its bf16 points.
const std = @import("std");
const cuda = @import("cuda");
const rig_ = @import("contract_rig.zig");
const mi = @import("contract_moss_image_ref.zig");

const c = mi.c;
const g = mi.g;
const Range = mi.Range;
const Ends = mi.Ends;
const bf = mi.bf;

pub const D = 1536;
pub const heads = 16;
pub const dim = 96;
const half = dim / 2;
const threads = 256;
/// The position table's rows: pos_emb_height x pos_emb_width, 32 x 32.
const table_rows = 1024;

/// Patch rows the tower serves: 4096 tokens' 16,384 patches, 4100 (82 x 50), one 32 x 32 window, 6 x 8 and 2 x 2.
pub const patch_rows = [_]usize{ 16384, 4100, 1024, 48, 4 };

fn taps(s: c.Shape) usize {
    return s.k;
}

// --- tf_mgv_pos_add: o = bf16(x + bf16(sum_t w[r, t] table[idx[r, t]])), x is o -----------------------------------

pub const PosAdd = struct {
    rig: rig_.Rig,
    f: cuda.Function,
    shape: c.Shape = undefined,
    x: []u16 = &.{},
    table: []u16 = &.{},
    idx: []i32 = &.{},
    w: []f32 = &.{},
    ins: [4]u64 = @splat(0),
    out: u64 = 0,
    ends: Ends,

    /// Rows: patches; n: the tower's width; k: the four grid_sample taps.
    pub fn spec() c.Spec {
        return .{
            .name = "cuda muse_glimmer_vision tf_mgv_pos_add (four position taps, in place)",
            .accum = .f32,
            .depth = taps,
            .mids = 1,
            .out = .bf16,
            .in_place = true,
            .tiles = .{ .{}, .{ .size = threads }, .{} },
            .served = comptime blk: {
                var s: [patch_rows.len]c.Shape = undefined;
                for (&s, patch_rows) |*x, r| x.* = .{ .rows = r, .n = D, .k = 4 };
                const out = s;
                break :blk &out;
            },
        };
    }

    pub fn deinit(t: *PosAdd) void {
        t.free();
        t.ends.deinit();
        t.rig.deinit();
    }
    fn free(t: *PosAdd) void {
        const a = t.rig.gpu.gpa;
        a.free(t.x);
        a.free(t.table);
        a.free(t.idx);
        a.free(t.w);
        t.x = &.{};
        t.table = &.{};
        t.idx = &.{};
        t.w = &.{};
    }
    pub fn kernel(t: *PosAdd) g.Kernel {
        return .{ .spec = spec(), .ctx = t, .vt = &vt };
    }
    const vt = g.hooks(PosAdd);

    pub fn prepare(t: *PosAdd, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.n == 0 or shape.k != 4) return false;
        t.rig.reset();
        t.free();
        t.shape = shape;
        const a = t.rig.gpu.gpa;
        const n = shape.n;
        t.x = try a.alloc(u16, shape.rows * n);
        t.table = try a.alloc(u16, table_rows * n);
        t.idx = try a.alloc(i32, shape.rows * 4);
        t.w = try a.alloc(f32, shape.rows * 4);
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        if (fill == .stress) {
            t.stress(rng);
        } else {
            mi.randomBf16(rng, t.x, -4, 4);
            mi.randomBf16(rng, t.table, -1, 1);
            for (t.idx) |*v| v.* = rng.intRangeLessThan(i32, 0, table_rows);
            for (t.w) |*v| v.* = rng.float(f32);
        }
        if (fill == .nonfinite) {
            // row 0 reads a NaN tap, row 1 both infinities in one column, row 2 a +inf and row 3 a NaN x
            t.idx[0] = 5;
            t.idx[4 + 1] = 9;
            t.idx[4 + 3] = 11;
            t.table[5 * n + 3] = mi.nan16;
            t.table[9 * n + 7] = mi.inf16;
            t.table[11 * n + 7] = mi.ninf16;
            t.x[2 * n + n - 1] = mi.inf16;
            t.x[3 * n + 1] = mi.nan16;
        }
        t.ins[0] = try mi.input(&t.rig, t.x);
        t.ins[1] = try mi.input(&t.rig, t.table);
        t.ins[2] = try mi.input(&t.rig, t.idx);
        t.ins[3] = try mi.input(&t.rig, t.w);
        t.out = try t.rig.output(t.x.len * 2);
        return true;
    }

    /// Gate 4: taps P + b - P + d, P = +-2^16 (1 + 2^-10): exact in fp32, bf16 loses P's 64, fp16 overflows.
    fn stress(t: *PosAdd, rng: std.Random) void {
        const n = t.shape.n;
        for (0..256) |j| for (0..n) |col| {
            const big: f32 = if ((j + col) % 2 == 0) 65536 else -65536;
            t.table[j * n + col] = c.toBf16(big);
            t.table[(256 + j) * n + col] = c.toBf16(-big);
        };
        for (t.table[512 * n ..]) |*v| v.* = c.toBf16(@floatFromInt(rng.intRangeAtMost(i32, 1, 63)));
        mi.integers(rng, t.x, 8);
        for (0..t.shape.rows) |r| {
            const j: i32 = @intCast(r % 256);
            t.idx[r * 4 ..][0..4].* = .{ j, 512 + @as(i32, @intCast((r * 7) % 512)), 256 + j, 512 + @as(i32, @intCast((r * 13 + 5) % 512)) };
            t.w[r * 4 ..][0..4].* = .{ 1 + 0x1p-10, 1, 1 + 0x1p-10, 1 };
        }
    }

    pub fn run(t: *PosAdd) !void {
        // in place, as the tower calls it: x's rows go into o before each independent run
        const bytes = t.count() * 2;
        try (cuda.DeviceBuffer{ .d = t.rig.gpu.d, .ptr = t.out, .len = bytes }).copyFrom(0, t.ins[0], bytes, t.rig.s.handle);
        var a: cuda.Args = .{};
        for ([_]u64{ t.out, t.ins[1], t.ins[2], t.ins[3], t.out }) |p| a.add(p);
        a.add(@as(i32, @intCast(t.shape.n)));
        const cols = (t.shape.n + threads - 1) / threads;
        try cuda.launch.launch(t.f, .{ .grid = .{ .x = @intCast(t.shape.rows), .y = @intCast(cols) }, .block = .{ .x = threads } }, t.rig.s, &a);
        try t.rig.s.synchronize();
    }

    pub fn count(t: *PosAdd) usize {
        return t.shape.rows * t.shape.n;
    }

    fn product(t: *const PosAdd, r: usize, tap: usize, col: usize) f64 {
        const i: usize = @intCast(t.idx[r * 4 + tap]);
        return @as(f64, c.fromBf16(t.table[i * t.shape.n + col])) * t.w[r * 4 + tap];
    }

    pub fn reference(t: *PosAdd, want: []f64, mag: []f64) !void {
        try t.ends.size(t.count());
        const n = t.shape.n;
        for (0..t.shape.rows) |r| for (0..n) |col| {
            const i = r * n + col;
            var sum: f64 = 0;
            var rp = Range.of(0);
            for (0..4) |tap| {
                const p = t.product(r, tap, col);
                sum += p;
                rp = rp.add(Range.of(p).fp32(0.5)).fp32(0.5);
            }
            const x: f64 = c.fromBf16(t.x[i]);
            t.ends.put(want, mag, i, bf(x + bf(sum)), rp.bf16().add(Range.of(x)).fp32(0.5).bf16());
        };
    }

    /// The taps summed in `acc`, then the kernel's bf16 points.
    pub fn simulate(t: *PosAdd, acc: c.Accum, order: g.Order, out: []f64) !void {
        const n = t.shape.n;
        for (0..t.shape.rows) |r| for (0..n) |col| {
            var terms: [4]f64 = undefined;
            for (&terms, 0..) |*p, tap| p.* = t.product(r, tap, col);
            out[r * n + col] = bf(@as(f64, c.fromBf16(t.x[r * n + col])) + bf(mi.rows.sumIn(acc, order, &terms)));
        };
    }

    pub fn bounds(t: *PosAdd, want: []const f64, _: []const f64, allow: []f64) !void {
        t.ends.bounds(want, allow);
    }
    pub fn intervals(t: *PosAdd, low: []f64, high: []f64) !void {
        t.ends.intervals(low, high);
    }
};

// --- tf_mgv_rope: q and k heads of packed qkv rotated in place (rotate_half, fp32), v untouched ---------------------

pub const Rope = struct {
    rig: rig_.Rig,
    f: cuda.Function,
    shape: c.Shape = undefined,
    qkv: []u16 = &.{},
    cs: []u16 = &.{},
    sn: []u16 = &.{},
    ins: [3]u64 = @splat(0),
    out: u64 = 0,
    ends: Ends,

    /// Rows: patches; n: heads; k: head dim. Each output is two fp32 products and their sum or difference.
    pub fn spec() c.Spec {
        return .{
            .name = "cuda muse_glimmer_vision tf_mgv_rope (q and k rotate_half, in place)",
            .accum = .none,
            .depth = mi.noSums,
            .ops = 3,
            .out = .bf16,
            .in_place = true,
            .served = comptime blk: {
                var s: [patch_rows.len]c.Shape = undefined;
                for (&s, patch_rows) |*x, r| x.* = .{ .rows = r, .n = heads, .k = dim };
                const out = s;
                break :blk &out;
            },
        };
    }

    pub fn deinit(t: *Rope) void {
        t.free();
        t.ends.deinit();
        t.rig.deinit();
    }
    fn free(t: *Rope) void {
        const a = t.rig.gpu.gpa;
        a.free(t.qkv);
        a.free(t.cs);
        a.free(t.sn);
        t.qkv = &.{};
        t.cs = &.{};
        t.sn = &.{};
    }
    pub fn kernel(t: *Rope) g.Kernel {
        return .{ .spec = spec(), .ctx = t, .vt = &vt };
    }
    const vt = g.hooks(Rope);

    fn width(t: *const Rope) usize {
        return 3 * t.shape.n * t.shape.k;
    }

    pub fn prepare(t: *Rope, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.n == 0 or shape.k == 0 or shape.k % 2 != 0) return false;
        t.rig.reset();
        t.free();
        t.shape = shape;
        const a = t.rig.gpu.gpa;
        const hk = shape.k / 2;
        t.qkv = try a.alloc(u16, shape.rows * t.width());
        t.cs = try a.alloc(u16, shape.rows * hk);
        t.sn = try a.alloc(u16, shape.rows * hk);
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        mi.randomBf16(rng, t.qkv, -8, 8);
        for (t.cs, t.sn) |*cv, *sv| {
            const angle = rng.float(f32) * 200;
            cv.* = c.toBf16(@cos(angle));
            sv.* = c.toBf16(@sin(angle));
        }
        if (fill == .nonfinite) {
            const w = t.width();
            t.qkv[3] = mi.nan16; // row 0, q head 0
            t.qkv[w + shape.n * shape.k + 5] = mi.inf16; // row 1, k head 0
            t.qkv[w + shape.n * shape.k + 5 + hk] = mi.ninf16;
            t.qkv[2 * w + 2 * shape.n * shape.k + 1] = mi.nan16; // row 2, v head 0: copied as it is
            t.cs[3 * hk + 2] = mi.nan16; // row 3's cos
            t.sn[4 * hk + hk - 1] = mi.inf16; // row 4's sin
        }
        t.ins[0] = try mi.input(&t.rig, t.qkv);
        t.ins[1] = try mi.input(&t.rig, t.cs);
        t.ins[2] = try mi.input(&t.rig, t.sn);
        t.out = try t.rig.output(t.qkv.len * 2);
        return true;
    }

    pub fn run(t: *Rope) !void {
        // in place, as the tower calls it: qkv's rows go into the output before each independent run
        const bytes = t.count() * 2;
        try (cuda.DeviceBuffer{ .d = t.rig.gpu.d, .ptr = t.out, .len = bytes }).copyFrom(0, t.ins[0], bytes, t.rig.s.handle);
        var a: cuda.Args = .{};
        for ([_]u64{ t.out, t.ins[1], t.ins[2] }) |p| a.add(p);
        a.add(@as(i32, @intCast(t.shape.n)));
        a.add(@as(i32, @intCast(t.shape.k)));
        try cuda.launch.launch(t.f, .{ .grid = .{ .x = @intCast(t.shape.rows) }, .block = .{ .x = threads } }, t.rig.s, &a);
        try t.rig.s.synchronize();
    }

    pub fn count(t: *Rope) usize {
        return t.shape.rows * t.width();
    }

    /// bf16(l r - m s) through fp32 products and difference.
    fn turn(l: f64, r: f64, m: f64, s: f64) struct { f64, Range } {
        return .{ bf(l * r - m * s), Range.of(l * r).fp32(0.5).add(Range.of(-(m * s)).fp32(0.5)).fp32(0.5).bf16() };
    }

    pub fn reference(t: *Rope, want: []f64, mag: []f64) !void {
        try t.ends.size(t.count());
        const w = t.width();
        const hd = t.shape.k;
        const hk = hd / 2;
        for (0..t.shape.rows) |r| {
            const row = t.qkv[r * w ..][0..w];
            for (row[2 * t.shape.n * hd ..], 2 * t.shape.n * hd..) |v, e| {
                const x: f64 = c.fromBf16(v);
                t.ends.put(want, mag, r * w + e, x, Range.of(x));
            }
            for (0..2 * t.shape.n) |h| for (0..hk) |i| {
                const co: f64 = c.fromBf16(t.cs[r * hk + i]);
                const si: f64 = c.fromBf16(t.sn[r * hk + i]);
                const a: f64 = c.fromBf16(row[h * hd + i]);
                const b: f64 = c.fromBf16(row[h * hd + i + hk]);
                const lo = turn(a, co, b, si);
                const hi = turn(b, co, -a, si);
                t.ends.put(want, mag, r * w + h * hd + i, lo[0], lo[1]);
                t.ends.put(want, mag, r * w + h * hd + i + hk, hi[0], hi[1]);
            };
        }
    }

    pub fn bounds(t: *Rope, want: []const f64, _: []const f64, allow: []f64) !void {
        t.ends.bounds(want, allow);
    }
    pub fn intervals(t: *Rope, low: []f64, high: []f64) !void {
        t.ends.intervals(low, high);
    }
};

// --- tf_mgv_residual: h = h + (acc + b), fp32, in place on h ---------------------------------------------------------

pub const Residual = struct {
    rig: rig_.Rig,
    f: cuda.Function,
    shape: c.Shape = undefined,
    h: []f32 = &.{},
    acc: []f32 = &.{},
    b: []u16 = &.{},
    ins: [3]u64 = @splat(0),
    out: u64 = 0,
    ends: Ends,

    /// Rows: patches; n: the tower's width (k unused). Two fp32 adds, nothing rounded to bf16.
    pub fn spec() c.Spec {
        return .{
            .name = "cuda muse_glimmer_vision tf_mgv_residual (fp32 h += acc + bias, in place)",
            .accum = .none,
            .depth = mi.noSums,
            .ops = 2,
            .out = .f32,
            .in_place = true,
            .tiles = .{ .{}, .{ .size = threads }, .{} },
            .served = comptime blk: {
                var s: [patch_rows.len]c.Shape = undefined;
                for (&s, patch_rows) |*x, r| x.* = .{ .rows = r, .n = D, .k = 1 };
                const out = s;
                break :blk &out;
            },
        };
    }

    pub fn deinit(t: *Residual) void {
        t.free();
        t.ends.deinit();
        t.rig.deinit();
    }
    fn free(t: *Residual) void {
        const a = t.rig.gpu.gpa;
        a.free(t.h);
        a.free(t.acc);
        a.free(t.b);
        t.h = &.{};
        t.acc = &.{};
        t.b = &.{};
    }
    pub fn kernel(t: *Residual) g.Kernel {
        return .{ .spec = spec(), .ctx = t, .vt = &vt };
    }
    const vt = g.hooks(Residual);

    pub fn prepare(t: *Residual, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.n == 0) return false;
        t.rig.reset();
        t.free();
        t.shape = shape;
        const a = t.rig.gpu.gpa;
        const n = shape.rows * shape.n;
        t.h = try a.alloc(f32, n);
        t.acc = try a.alloc(f32, n);
        t.b = try a.alloc(u16, shape.n);
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        // the residual grows over the layers; acc and bias cancel it in part
        for (t.h) |*v| v.* = (rng.float(f32) * 2 - 1) * 64;
        for (t.acc) |*v| v.* = (rng.float(f32) * 2 - 1) * 8;
        mi.randomBf16(rng, t.b, -2, 2);
        if (fill == .nonfinite) {
            for ([_]f32{ std.math.nan(f32), std.math.inf(f32), -std.math.inf(f32) }, 0..) |v, p| {
                t.h[(p * 7) % n] = v;
                t.acc[(p * 11 + 3) % n] = v;
            }
            if (shape.n > 6) t.b[5] = mi.nan16;
        }
        t.ins[0] = try mi.input(&t.rig, t.h);
        t.ins[1] = try mi.input(&t.rig, t.acc);
        t.ins[2] = try mi.input(&t.rig, t.b);
        t.out = try t.rig.output(n * 4);
        return true;
    }

    pub fn run(t: *Residual) !void {
        // in place, as the tower calls it: h's rows go into the output before each independent run
        const bytes = t.count() * 4;
        try (cuda.DeviceBuffer{ .d = t.rig.gpu.d, .ptr = t.out, .len = bytes }).copyFrom(0, t.ins[0], bytes, t.rig.s.handle);
        var a: cuda.Args = .{};
        for ([_]u64{ t.out, t.ins[1], t.ins[2] }) |p| a.add(p);
        a.add(@as(i32, @intCast(t.shape.n)));
        const cols = (t.shape.n + threads - 1) / threads;
        try cuda.launch.launch(t.f, .{ .grid = .{ .x = @intCast(t.shape.rows), .y = @intCast(cols) }, .block = .{ .x = threads } }, t.rig.s, &a);
        try t.rig.s.synchronize();
    }

    pub fn count(t: *Residual) usize {
        return t.shape.rows * t.shape.n;
    }

    pub fn reference(t: *Residual, want: []f64, mag: []f64) !void {
        try t.ends.size(t.count());
        for (t.h, t.acc, 0..) |hv, av, i| {
            const h: f64 = hv;
            const ab: f64 = @as(f64, av) + c.fromBf16(t.b[i % t.shape.n]);
            t.ends.put(want, mag, i, h + ab, Range.of(ab).fp32(0.5).add(Range.of(h)).fp32(0.5));
        }
    }
    pub fn bounds(t: *Residual, want: []const f64, _: []const f64, allow: []f64) !void {
        t.ends.bounds(want, allow);
    }
    pub fn intervals(t: *Residual, low: []f64, high: []f64) !void {
        t.ends.intervals(low, high);
    }
};
