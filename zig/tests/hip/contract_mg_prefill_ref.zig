//! Host side of the Muse Glimmer NVFP4 prompt GEMMs' contract: inputs, records, the float64 formula and bounds.
const std = @import("std");
const core = @import("core");

const c = core.contract.spec;
const g = core.contract.gates;
const quant = core.quant;

pub const Arm = enum { exact, fp8 };

/// One projection: codes (n, k/2), e4m3 group scales (n, k/16), its global scale and the FP8 arm's column folds.
pub const Weight = struct { n: usize, codes: []u8, scales: []u8, s2: f32, fold: []f32, value: []f64 };

/// A prepared call's host side; `x` bf16 (rows, k).
pub const Host = struct {
    arm: Arm,
    pair: bool,
    fill: g.Fill,
    shape: c.Shape,
    x: []u16,
    /// The activations as the products read them: bf16 values, or e4m3 values with each row's scale.
    xv: []f64,
    sc: []f64,
    w: []Weight,
    /// SwiGLU: each output's scaled gate and up products and their sums' magnitudes, for `bounds`.
    gate: []f64 = &.{},
    up: []f64 = &.{},
    gate_mag: []f64 = &.{},
    up_mag: []f64 = &.{},

    /// Outputs of the call: rows by the launch's columns, or by its features for SwiGLU.
    pub fn count(h: *const Host) usize {
        return h.shape.rows * if (h.pair) h.shape.n / 2 else h.shape.n;
    }
};

/// A launch's projection widths: SwiGLU's gate and up, else 1 to 4 tiles of 128 (q|k|v|gate's 16:1:1:16 shape).
pub fn plan(n: usize, pair: bool, out: *[4]usize) []const usize {
    if (pair) {
        out[0], out[1] = .{ n / 2, n / 2 };
        return out[0..2];
    }
    if (n >= 1280 and n % 256 == 0) {
        out.* = .{ (n - 256) / 2, 128, 128, (n - 256) / 2 };
        return out[0..4];
    }
    if (n >= 384 and n % 256 != 0) {
        out[0], out[1], out[2] = .{ 128, 128, n - 256 };
        return out[0..3];
    }
    if (n >= 256) {
        out[0], out[1] = .{ n / 2, n / 2 };
        return out[0..2];
    }
    out[0] = n;
    return out[0..1];
}

const random_s2 = [4]f32{ 0.3, 0.7, 1.1, 0.05 };

/// e4m3 rounding as the GPU converts (nearest, ties to even), NaN kept; values stay within 448 by construction.
fn toE4m3(v: f64) f64 {
    return if (std.math.isNan(v)) v else quant.fp8.toE4m3(v);
}

/// The FP8 arm's power-of-two fold of a column: its largest |e2m1 x e4m3| lands at most 448.
fn foldOf(codes: []const u8, scales: []const u8) f32 {
    var most: f64 = 0;
    for (codes, 0..) |b, i| for ([2]u8{ b & 0xf, b >> 4 }) |code| {
        most = @max(most, @abs(quant.nvfp4.e2m1(code) * quant.fp8.e4m3(scales[i / 8])));
    };
    if (most == 0) return 1;
    return @floatCast(std.math.pow(f64, 2, @ceil(std.math.log2(most / 448))));
}

/// Every column's FP8 fold of a weight built for the exact arm: the opt-in path's on the same inputs.
pub fn folds(a: std.mem.Allocator, w: Weight, k: usize) ![]f32 {
    const out = try a.alloc(f32, w.n);
    for (out, 0..) |*f, col| f.* = foldOf(w.codes[col * k / 2 ..][0 .. k / 2], w.scales[col * k / 16 ..][0 .. k / 16]);
    return out;
}

/// Inputs for a gate's fill; stress: integer terms below 2^24, k's second half the first negated in reverse.
pub fn build(a: std.mem.Allocator, shape: c.Shape, arm: Arm, pair: bool, fill: g.Fill, seed: u64) !Host {
    var prng = std.Random.DefaultPrng.init(seed);
    const rng = prng.random();
    const rows, const n, const k = .{ shape.rows, shape.n, shape.k };
    var widths: [4]usize = undefined;
    const segs = plan(n, pair, &widths);
    var h: Host = .{ .arm = arm, .pair = pair, .fill = fill, .shape = shape, .x = try a.alloc(u16, rows * k), .xv = try a.alloc(f64, rows * k), .sc = try a.alloc(f64, rows), .w = try a.alloc(Weight, segs.len) };
    const stress = fill == .stress;
    for (0..rows) |r| for (0..k) |j| {
        const v: f32 = if (!stress) rng.float(f32) * 2 - 1 else if (arm == .exact)
            @floatFromInt(1 + rng.uintLessThan(u8, 15))
        else
            @floatFromInt(1 + rng.uintLessThan(u8, 3));
        h.x[r * k + j] = c.toBf16(v);
    };
    if (stress) for (0..rows) |r| {
        const row = h.x[r * k ..][0..k];
        if (arm == .fp8) row[0] = c.toBf16(7); // the row's maximum: its scale is 7 / 448 = 2^-6
        for (row[k / 2 ..], 0..) |*v, i| v.* = row[k / 2 - 1 - i];
        row[k / 2] = c.toBf16(c.fromBf16(row[k / 2]) + 1);
    };
    if (fill == .nonfinite) {
        h.x[1 * k + 3] = c.toBf16(std.math.nan(f32));
        h.x[3 * k + 5] = c.toBf16(std.math.inf(f32));
        h.x[4 * k + k / 2] = c.toBf16(std.math.inf(f32));
        h.x[4 * k + k / 2 + 1] = c.toBf16(-std.math.inf(f32));
    }
    for (h.w, segs, 0..) |*w, cols, si| {
        w.* = .{ .n = cols, .codes = try a.alloc(u8, cols * k / 2), .scales = try a.alloc(u8, cols * k / 16), .s2 = random_s2[si], .fold = try a.alloc(f32, cols), .value = try a.alloc(f64, cols * k) };
        for (w.codes, 0..) |*b, i| {
            const lo: u8 = @intCast(1 + rng.uintLessThan(u8, if (arm == .exact) 7 else 3));
            const hi: u8 = @intCast(1 + rng.uintLessThan(u8, if (arm == .exact) 7 else 3));
            b.* = if (stress) lo | hi << 4 else rng.int(u8);
            // the reversed second half: element k/2 + i is element k/2 - 1 - i, so each byte's nibbles swap
            const at = i % (k / 2);
            if (stress and at >= k / 4) b.* = std.math.rotl(u8, w.codes[i - at + k / 2 - 1 - at], 4) | 0x88;
        }
        // SwiGLU's gate falls first: a stalled bf16 sum then overshoots positive, where silu does not hide it
        if (stress and pair and si == 0) for (w.codes) |*b| {
            b.* ^= 0x88;
        };
        for (w.scales) |*b| b.* = if (!stress) rng.uintLessThan(u8, 0x7f) else if (arm == .exact) 0x58 else 0x38;
        if (stress) w.s2 = if (pair) 0x1p-14 else 0.5;
        for (w.fold, 0..) |*f, col| f.* = if (arm == .exact or stress) 1 else foldOf(w.codes[col * k / 2 ..][0 .. k / 2], w.scales[col * k / 16 ..][0 .. k / 16]);
        for (0..cols) |col| for (0..k) |j| {
            const byte = w.codes[col * k / 2 + j / 2];
            const code = quant.nvfp4.e2m1(if (j % 2 == 0) byte & 0xf else byte >> 4);
            const scale: f32 = @floatCast(quant.fp8.e4m3(w.scales[col * k / 16 + j / 16]));
            w.value[col * k + j] = switch (arm) {
                .exact => code * scale,
                .fp8 => toE4m3(code * @as(f64, scale * (1 / w.fold[col]))),
            };
        };
    }
    for (0..rows) |r| {
        const row = h.x[r * k ..][0..k];
        if (arm == .exact) {
            for (row, h.xv[r * k ..][0..k]) |b, *v| v.* = c.fromBf16(b);
            h.sc[r] = 1;
            continue;
        }
        var most: f32 = 0;
        for (row) |b| {
            const v: f32 = @abs(@as(f32, @floatCast(c.fromBf16(b))));
            if (v > most) most = v; // fmaxf: a NaN drops out of the maximum
        }
        const s: f32 = if (most > 0) most / 448 else 1;
        const inv: f32 = 1 / s;
        for (row, h.xv[r * k ..][0..k]) |b, *v| v.* = toE4m3(@as(f32, @floatCast(c.fromBf16(b))) * inv);
        h.sc[r] = s;
    }
    return h;
}

/// Decode-lane records: (t, b) at (t * k/256 + b) * 2304, four 512-byte code pieces then 256 bytes of scales.
pub fn records(a: std.mem.Allocator, w: Weight, k: usize) ![]u8 {
    const out = try a.alloc(u8, w.n / 16 * k / 256 * 2304);
    for (0..w.n / 16) |t| for (0..k / 256) |b| {
        const rec = out[(t * (k / 256) + b) * 2304 ..][0..2304];
        for (0..32) |l| {
            const col = 16 * t + l % 16;
            for (0..4) |q| {
                const k0 = 256 * b + 128 * (l / 16) + 32 * q;
                @memcpy(rec[512 * q + 16 * l ..][0..16], w.codes[col * k / 2 + k0 / 2 ..][0..16]);
            }
            const g0 = 16 * b + 8 * (l / 16);
            @memcpy(rec[2048 + 8 * l ..][0..8], w.scales[col * k / 16 + g0 ..][0..8]);
        }
    };
    return out;
}

/// x . W^T of one projection's column `col` for row `r`, in float64, and its terms' magnitude.
fn dot(h: *const Host, w: Weight, r: usize, col: usize) [2]f64 {
    const k = h.shape.k;
    var acc: f64 = 0;
    var abs: f64 = 0;
    for (h.xv[r * k ..][0..k], w.value[col * k ..][0..k]) |x, v| {
        acc += x * v;
        abs += @abs(x * v);
    }
    return .{ acc, abs };
}

/// The same sums in an accumulator (gate 4): the kernel's k-long chain in k order.
fn chain(h: *const Host, w: Weight, r: usize, col: usize, acc: c.Accum) f64 {
    const k = h.shape.k;
    var exact: f64 = 0;
    var s: f32 = 0;
    for (h.xv[r * k ..][0..k], w.value[col * k ..][0..k]) |x, v| switch (acc) {
        .f32 => exact += x * v,
        .bf16 => s = @floatCast(core.bf16_round.bf16(@as(f64, s) + x * v)),
        .f16 => s = @floatCast(@as(f16, @floatCast(@as(f64, s) + x * v))),
        .none => unreachable,
    };
    return if (acc == .f32) exact else s;
}

/// What multiplies a sum before the store: the global scale, and on the FP8 arm the fold and the row's scale.
fn factor(h: *const Host, w: Weight, r: usize, col: usize) f64 {
    return @as(f64, w.s2) * w.fold[col] * h.sc[r];
}

/// silu(g) as the kernel and tf_silu_mul write it, g / (1 + e^-g).
pub fn silu(v: f64) f64 {
    return v / (1 + @exp(-v));
}

/// Float64 outputs: each projection's scaled sums, or SwiGLU of the gate and up sums; with `acc`, gate 4's replay.
pub fn outputs(h: *Host, a: std.mem.Allocator, want: []f64, mag: ?[]f64, acc: ?c.Accum) !void {
    const rows = h.shape.rows;
    if (h.pair) {
        const f = h.w[0].n;
        if (h.gate.len != rows * f) {
            h.gate = try a.alloc(f64, rows * f);
            h.up = try a.alloc(f64, rows * f);
            h.gate_mag = try a.alloc(f64, rows * f);
            h.up_mag = try a.alloc(f64, rows * f);
        }
        for (0..rows) |r| for (0..f) |col| {
            const o = r * f + col;
            const fg = factor(h, h.w[0], r, col);
            const fu = factor(h, h.w[1], r, col);
            const gs = if (acc) |x| [2]f64{ chain(h, h.w[0], r, col, x), 0 } else dot(h, h.w[0], r, col);
            const us = if (acc) |x| [2]f64{ chain(h, h.w[1], r, col, x), 0 } else dot(h, h.w[1], r, col);
            const gv = gs[0] * fg;
            const uv = us[0] * fu;
            want[o] = silu(gv) * uv;
            const m = mag orelse continue;
            h.gate[o], h.up[o] = .{ gv, uv };
            h.gate_mag[o], h.up_mag[o] = .{ gs[1] * @abs(fg), us[1] * @abs(fu) };
            const sig = 1 / (1 + @exp(-gv));
            m[o] = @abs(sig * (1 + gv * (1 - sig)) * uv) * h.gate_mag[o] + @abs(silu(gv)) * h.up_mag[o];
        };
        return;
    }
    var at: usize = 0;
    for (h.w) |w| {
        for (0..rows) |r| for (0..w.n) |col| {
            const o = at + r * w.n + col;
            const fc = factor(h, w, r, col);
            if (acc) |x| {
                want[o] = chain(h, w, r, col, x) * fc;
                continue;
            }
            const s = dot(h, w, r, col);
            want[o] = s[0] * fc;
            if (mag) |m| m[o] = s[1] * @abs(fc);
        };
        at += rows * w.n;
    }
}

/// [lo, hi] widened by a relative error `rel` and an absolute floor.
fn widen(x: [2]f64, rel: f64, floor: f64) [2]f64 {
    return .{ x[0] - rel * @abs(x[0]) - floor, x[1] + rel * @abs(x[1]) + floor };
}

/// silu over [lo, hi]: falling to its minimum at -1.2784645..., rising after, so the ends hold its maximum.
fn siluRange(x: [2]f64) [2]f64 {
    const turn = -1.2784645427610738;
    const ends = [2]f64{ silu(x[0]), silu(x[1]) };
    const low = if (x[0] <= turn and turn <= x[1]) silu(turn) else @min(ends[0], ends[1]);
    return .{ low, @max(ends[0], ends[1]) };
}

/// SwiGLU's allowance from its rounding points: fp32 sums and scales, bf16 g and u, silu, bf16 silu, product, out.
pub fn pairAllow(h: *const Host, o: usize, want: f64) f64 {
    const half = 0x1p-8;
    const ulp = 0x1p-24;
    const tiny = 0x1p-126;
    const sums = if (h.fill == .stress) 0 else c.gamma(@floatFromInt(h.shape.k + 2), ulp);
    const scale_ops: f64 = if (h.arm == .fp8) 3 else 2;
    var gi = widen(.{ h.gate[o], h.gate[o] }, scale_ops * ulp, sums * h.gate_mag[o]);
    var ui = widen(.{ h.up[o], h.up[o] }, scale_ops * ulp, sums * h.up_mag[o]);
    gi = widen(gi, half, tiny);
    ui = widen(ui, half, tiny);
    // fp32 silu is -0 once e^-g overflows (g < -88.7), where |silu| < 2^-120
    const s = widen(widen(siluRange(gi), 8 * ulp, 0x1p-118), half, tiny);
    const ends = [4]f64{ s[0] * ui[0], s[0] * ui[1], s[1] * ui[0], s[1] * ui[1] };
    var p = [2]f64{ @min(@min(ends[0], ends[1]), @min(ends[2], ends[3])), @max(@max(ends[0], ends[1]), @max(ends[2], ends[3])) };
    p = widen(widen(p, ulp, tiny), half, 0x1p-133);
    return @max(p[1] - want, want - p[0]);
}

test "records hold each lane's 16 code bytes and 8 scale bytes where the kernel reads them" {
    const a = std.testing.allocator;
    const k = 512;
    var w: Weight = .{ .n = 32, .codes = try a.alloc(u8, 32 * k / 2), .scales = try a.alloc(u8, 32 * k / 16), .s2 = 1, .fold = &.{}, .value = &.{} };
    defer a.free(w.codes);
    defer a.free(w.scales);
    for (w.codes, 0..) |*b, i| b.* = @truncate(i * 7 + i / 256);
    for (w.scales, 0..) |*b, i| b.* = @truncate(i * 13);
    const rec = try records(a, w, k);
    defer a.free(rec);
    try std.testing.expectEqual(@as(usize, 2 * 2 * 2304), rec.len);
    // column 21, k 384..415: tile 1, block 1, lane 16 + 5, piece 0
    const at = (1 * 2 + 1) * 2304 + 16 * 21;
    try std.testing.expectEqualSlices(u8, w.codes[21 * k / 2 + 384 / 2 ..][0..16], rec[at..][0..16]);
    // its scales: groups 16 + 8 on
    try std.testing.expectEqualSlices(u8, w.scales[21 * k / 16 + 24 ..][0..8], rec[(1 * 2 + 1) * 2304 + 2048 + 8 * 21 ..][0..8]);
}

test "plan splits a launch into 128-column projections, q|k|v|gate where wide enough" {
    var out: [4]usize = undefined;
    try std.testing.expectEqualSlices(usize, &.{ 512, 128, 128, 512 }, plan(1280, false, &out));
    try std.testing.expectEqualSlices(usize, &.{ 4224, 128, 128, 4224 }, plan(8704, false, &out));
    try std.testing.expectEqualSlices(usize, &.{ 128, 128, 128 }, plan(384, false, &out));
    try std.testing.expectEqualSlices(usize, &.{ 256, 256 }, plan(512, false, &out));
    try std.testing.expectEqualSlices(usize, &.{128}, plan(128, false, &out));
    try std.testing.expectEqualSlices(usize, &.{ 64, 64 }, plan(128, true, &out));
}

test "stress inputs keep every fp32 partial sum an integer below 2^24 and make bf16 sums miss" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    for ([_]Arm{ .exact, .fp8 }) |arm| {
        var h = try build(a, .{ .rows = 2, .n = 128, .k = 19968 }, arm, false, .stress, 7);
        const want = try a.alloc(f64, h.count());
        const lossy = try a.alloc(f64, h.count());
        try outputs(&h, a, want, null, .f32);
        try outputs(&h, a, lossy, null, .bf16);
        for (0..2) |r| for (0..128) |col| {
            var s: f64 = 0;
            for (0..19968) |j| {
                s += h.xv[r * 19968 + j] * h.w[0].value[col * 19968 + j];
                try std.testing.expect(@abs(s) < 0x1p24 and s == @round(s));
            }
        };
        var worst: f64 = 0;
        for (want, lossy) |x, y| worst = @max(worst, @abs(x - y));
        try std.testing.expect(worst > 1);
        for (want) |x| try std.testing.expect(x != 0);
    }
}
