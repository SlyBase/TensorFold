//! Muse Glimmer 1.5's W4A4 NVFP4 row quantizers under the contract: tf_mg4_quant (static g) and tf_mg4_quant_row.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const rig_ = @import("contract_rig.zig");

const c = core.contract.spec;
const g = core.contract.gates;

/// A GEMM row tile: quantized rows are laid out in blocks of 128.
pub const bm = 128;

fn noSums(_: c.Shape) usize {
    return 0;
}

fn rne(x: f64) f64 {
    const f = @floor(x);
    const d = x - f;
    return if (d > 0.5 or (d == 0.5 and @mod(f, 2) == 1)) f + 1 else f;
}

/// __nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3): nearest (ties even), magnitudes past 448 clamp to it, NaN 0x7f.
pub fn toE4m3(x: f32) u8 {
    if (std.math.isNan(x)) return 0x7f;
    const sign: u8 = if (std.math.signbit(x)) 0x80 else 0;
    const a: f64 = @abs(x);
    if (a >= 448) return sign | 0x7e;
    const e: i32 = if (a == 0) -6 else @max(std.math.frexp(a).exponent - 1, -6);
    const q: i32 = @intFromFloat(rne(std.math.ldexp(a, 3 - e)));
    return sign | @as(u8, @intCast(8 * e + 48 + q));
}

const Scale = struct { sf8: u8, mul: f32 };

/// nvfp4q::block_scale in fp32: g (amax / 6) to e4m3, then g over that scale's value (0 for a zero scale).
fn blockScale(amax: f32, gs: f32) Scale {
    const sf8 = toE4m3(gs * (amax * @as(f32, 1.0 / 6.0)));
    const sf: f32 = @floatCast(core.quant.fp8.e4m3(sf8));
    return .{ .sf8 = sf8, .mul = if (sf != 0) gs / sf else 0 };
}

/// nvfp4q::e2m1: |v| to the nearest e2m1 code (ties to the even code), saturating at 6, with v's sign; NaN gives 7.
fn e2m1(v: f32) u8 {
    const a = @abs(v);
    const m: u8 = if (a <= 0.25) 0 else if (a < 0.75) 1 else if (a <= 1.25) 2 else if (a < 1.75) 3 else if (a <= 2.5) 4 else if (a < 3.5) 5 else if (a <= 5.0) 6 else 7;
    return if (v < 0 and m != 0) m | 8 else m;
}

/// tf_mg4::max_nan: the larger, or a NaN when either is.
fn maxNan(a: f32, b: f32) f32 {
    return if (a > b or a != a) a else b;
}

const mags = [8]f32{ 0, 0.5, 1, 1.5, 2, 3, 4, 6 };

/// tf_mg4::block4f on 16 floats: its e4m3 scale byte and 8 code bytes; `res`: f becomes f minus the decoded codes.
fn block4f(f: *[16]f32, gs: f32, res: bool, codes: *[8]u8) u8 {
    var amax: f32 = 0;
    for (f) |v| amax = maxNan(amax, @abs(v));
    const sc = blockScale(amax, gs);
    for (codes, 0..) |*b, i| b.* = e2m1(f[2 * i] * sc.mul) | e2m1(f[2 * i + 1] * sc.mul) << 4;
    if (res) {
        const deq: f32 = if (sc.mul != 0) 1 / sc.mul else 0;
        for (f, 0..) |*v, j| {
            const q = codes[j / 2] >> @intCast(4 * (j % 2)) & 15;
            const m = mags[q & 7] * deq;
            v.* -= if (q & 8 != 0) -m else m;
        }
    }
    return sc.sf8;
}

/// tf_mg4::put's byte offset of row `row`'s 16-input block `blk` codes: 128-row blocks of 32 B rows, chunks swizzled.
pub fn codeAt(row: usize, blk: usize, k: usize) usize {
    const r = row % bm;
    const q = blk % 4;
    const chunk = (q >> 1) ^ ((r >> 2) & 1);
    return ((row / bm * (k / 64) + blk / 4) * bm + r) * 32 + chunk * 16 + (q & 1) * 8;
}

/// tf_mg4::put's offset of that block's scale byte: four a row in each 128-row block.
pub fn scaleAt(row: usize, blk: usize, k: usize) usize {
    return ((row / bm * (k / 64) + blk / 4) * bm + row % bm) * 4 + blk % 4;
}

pub fn padRows(rows: usize) usize {
    return (rows + bm - 1) / bm * bm;
}

const rule = "codes, scales and inv bit-equal to nvfp4q's block_scale and e2m1 in fp32 on the host: a block holding a NaN " ++
    "gets scale 0x7f and code 7s, an infinity saturates; token rows take 2688 / fmaxf(amax, 1e-12), which drops a NaN";

/// tf_mg4_quant (static g), tf_mg4_quant_row (per-token g) and tf_mg4_quant_row2 (per-token hi + lo terms for gemm2).
pub const Mode = enum { static, token, two };

pub fn symbol(mode: Mode) [:0]const u8 {
    return switch (mode) {
        .static => "tf_mg4_quant",
        .token => "tf_mg4_quant_row",
        .two => "tf_mg4_quant_row2",
    };
}

/// Shape: rows, n the inputs a row (K), k unused; gate|up's input (6,656) and down's (19,968) at prompt rows.
pub fn spec(mode: Mode, control: bool) c.Spec {
    const both = &[_]c.Shape{ .{ .rows = 512, .n = 6656, .k = 1 }, .{ .rows = 512, .n = 19968, .k = 1 }, .{ .rows = 129, .n = 6656, .k = 1 }, .{ .rows = 300, .n = 19968, .k = 1 } };
    const down = &[_]c.Shape{ .{ .rows = 512, .n = 19968, .k = 1 }, .{ .rows = 129, .n = 19968, .k = 1 }, .{ .rows = 300, .n = 19968, .k = 1 } };
    const names = [3][2][]const u8{
        .{ "cuda muse_glimmer tf_mg4_quant (static scale NVFP4 rows)", "control: muse_glimmer tf_mg4_quant told one row fewer" },
        .{ "cuda muse_glimmer tf_mg4_quant_row (per-token NVFP4 rows)", "control: muse_glimmer tf_mg4_quant_row told one row fewer" },
        .{ "cuda muse_glimmer tf_mg4_quant_row2 (per-token two-term NVFP4 rows)", "control: muse_glimmer tf_mg4_quant_row2 told one row fewer" },
    };
    return .{
        .name = names[@backingInt(mode)][@intFromBool(control)],
        .accum = .none,
        .depth = noSums,
        .out = .raw,
        .nan = .{ .stated = rule },
        .tiles = .{ .{ .size = bm }, .{ .size = 128, .step = 64, .min = 64 }, .{} },
        .served = if (mode == .two) down else both,
    };
}

pub const Quant = struct {
    rig: rig_.Rig,
    f: cuda.Function,
    mode: Mode,
    control: bool = false,
    shape: c.Shape = undefined,
    x: []u16 = &.{},
    gs: f32 = 1,
    dev: [4]u64 = @splat(0), // x, codes, scales, inv
    msg: [240]u8 = undefined,

    const vt = g.hooks(Quant);

    pub fn kernel(self: *Quant) g.Kernel {
        return .{ .spec = spec(self.mode, self.control), .ctx = self, .vt = &vt, .control = if (self.control) .shapes else null };
    }

    pub fn deinit(self: *Quant) void {
        self.rig.gpu.gpa.free(self.x);
        self.rig.deinit();
    }

    /// Output bytes: codes and scales over rows padded to 128 (2K inputs a row for two terms), then fp32 inv a row.
    fn sizes(self: *const Quant) [3]usize {
        const p = padRows(self.shape.rows);
        const k = self.width();
        return .{ p * k / 2, p * k / 16, if (self.mode != .static) self.shape.rows * 4 else 0 };
    }

    /// The tile layout's inputs a row: K, or 2K for hi and lo terms.
    fn width(self: *const Quant) usize {
        return if (self.mode == .two) 2 * self.shape.n else self.shape.n;
    }

    /// bf16 rows over 2^-12 to 2^10, an all-zero block; non-finite: a NaN row, a +Inf row, a row with both infinities.
    pub fn prepare(self: *Quant, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.n == 0 or shape.n % 64 != 0) return false;
        self.rig.reset();
        self.shape = shape;
        const a = self.rig.gpu.gpa;
        const k = shape.n;
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        a.free(self.x);
        self.x = &.{};
        self.x = try a.alloc(u16, shape.rows * k);
        for (self.x) |*v| {
            const spread = std.math.pow(f32, 2, @floatFromInt(rng.intRangeAtMost(i32, -12, 10)));
            v.* = c.toBf16(rng.floatNorm(f32) * spread);
        }
        @memset(self.x[32..48], 0);
        self.gs = 1 / (0.02 + rng.float(f32) * 0.05);
        if (fill == .nonfinite and shape.rows >= 3) {
            self.x[3] = c.toBf16(std.math.nan(f32));
            self.x[2 * k - 1] = c.toBf16(std.math.inf(f32));
            self.x[2 * k + 17] = c.toBf16(-std.math.inf(f32));
            self.x[2 * k + 40] = c.toBf16(std.math.inf(f32));
        }
        self.dev[0] = try self.rig.input(std.mem.sliceAsBytes(self.x));
        const sz = self.sizes();
        self.dev[1] = try self.rig.output(sz[0]);
        self.dev[2] = try self.rig.output(sz[1]);
        if (self.mode != .static) self.dev[3] = try self.rig.output(sz[2]);
        return true;
    }

    /// One launch as W4a4.quantize makes it (ldx = K); the control is told one row fewer.
    pub fn run(self: *Quant) !void {
        const k = self.shape.n;
        const rows = if (self.control) self.shape.rows - 1 else self.shape.rows;
        if (rows > 0) {
            var a: cuda.Args = .{};
            a.add(self.dev[0]);
            a.add(@as(c_int, @intCast(k)));
            if (self.mode != .static) {
                a.add(@as(c_int, @intCast(k)));
                for (self.dev[1..4]) |p| a.add(p);
                try cuda.launch.launch(self.f, .{ .grid = .{ .x = @intCast(rows) }, .block = .{ .x = 256 } }, self.rig.s, &a);
            } else {
                a.add(@as(c_int, @intCast(rows)));
                a.add(@as(c_int, @intCast(k)));
                a.add(self.gs);
                a.add(self.dev[1]);
                a.add(self.dev[2]);
                try cuda.launch.launch(self.f, .{ .grid = .{ .x = @intCast((rows * (k / 16) + 127) / 128) }, .block = .{ .x = 128 } }, self.rig.s, &a);
            }
        }
        try self.rig.s.synchronize();
    }

    pub fn count(self: *Quant) usize {
        const sz = self.sizes();
        return sz[0] + sz[1] + sz[2];
    }

    pub fn reference(_: *Quant, want: []f64, mag: []f64) !void {
        @memset(want, 0);
        @memset(mag, 0);
    }

    fn isNan(bits: u32) bool {
        return bits & 0x7f800000 == 0x7f800000 and bits & 0x7fffff != 0;
    }

    /// Every written row against the host model; the non-finite gate also needs a NaN block from the planted NaN.
    pub fn check(self: *Quant, at: g.Gate) !?[]const u8 {
        const k = self.shape.n;
        const sz = self.sizes();
        const a = self.rig.gpu.gpa;
        const out = try a.dupe(u8, try self.rig.outputBytes());
        defer a.free(out);
        const codes = out[0..sz[0]];
        const scales = out[sz[0]..][0..sz[1]];
        const invs = out[sz[0] + sz[1] ..];
        var nans: usize = 0;
        for (0..self.shape.rows) |r| {
            const row = self.x[r * k ..][0..k];
            var gs = self.gs;
            if (self.mode != .static) {
                var amax: f32 = 0;
                for (row) |h| amax = maxNan(amax, @abs(c.fromBf16(h)));
                gs = @as(f32, 2688) / (if (std.math.isNan(amax)) @as(f32, 1e-12) else @max(amax, @as(f32, 1e-12)));
                const want: u32 = @bitCast(1 / gs);
                const got = std.mem.readInt(u32, invs[r * 4 ..][0..4], .little);
                if (got != want and !(isNan(got) and isNan(want))) return try std.fmt.bufPrint(&self.msg, "row {d}: inv {x}, the host model gives {x}", .{ r, got, want });
            }
            for (0..k / 16) |b| {
                var f: [16]f32 = undefined;
                for (&f, row[b * 16 ..][0..16]) |*v, h| v.* = c.fromBf16(h);
                // two terms in a 2K row: hi at block (b / 4) 8 + b % 4, the residual's lo one 64-input step later
                const blks = [2]usize{ if (self.mode == .two) b / 4 * 8 + b % 4 else b, b / 4 * 8 + b % 4 + 4 };
                for (blks[0..if (self.mode == .two) 2 else 1], 0..) |blk, t| {
                    var w: [8]u8 = undefined;
                    const sf = block4f(&f, gs, self.mode == .two and t == 0, &w);
                    nans += @intFromBool(sf == 0x7f);
                    const got = codes[codeAt(r, blk, self.width())..][0..8];
                    const s = scales[scaleAt(r, blk, self.width())];
                    if (s != sf or !std.mem.eql(u8, got, &w)) return try std.fmt.bufPrint(&self.msg, "row {d} block {d} term {d}: scale {x} codes {x}, the host model gives {x} and {x}", .{ r, b, t, s, got, sf, &w });
                }
            }
        }
        if (at == .nonfinite and nans == 0) return try std.fmt.bufPrint(&self.msg, "no block came out NaN from the planted NaN: no proof", .{});
        return null;
    }
};
