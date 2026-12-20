//! gfx12 NVFP4 W4A16 WMMA (quant/nvfp4_wmma.hpp): device-packed checkpoint codes, fp32/BF16/SwiGLU, row invariance.
const std = @import("std");
const hip = @import("hip");
const core = @import("core");
const rig_ = @import("contract_rig.zig");

const contract = core.contract;
const c = contract.spec;
const g = contract.gates;
const quant = core.quant;
const nw = hip.nvfp4_wmma;

/// The registrations: three epilogues, one row a launch against all rows, and the three planted controls.
pub const Mode = enum {
    f32,
    bf16,
    swiglu,
    /// Each row its own m = 1 launch, each projection alone, replacing the grouped launch of every row.
    rows,
    /// Each 16-deep step summed in BF16: red at gate 4.
    ctl_bf16_sum,
    /// One-row launches summing each step's K halves high half first: red at gate 3 against the all-rows launch.
    ctl_halves,
    /// The 128-row wide kernel with each 16-deep step summed in BF16: red at gate 4.
    ctl_wide_bf16_sum,

    pub fn symbol(m: Mode) [:0]const u8 {
        return switch (m) {
            .ctl_bf16_sum => "tf_ctl_nv4_bf16_sum",
            .ctl_halves => "tf_ctl_nv4_halves",
            .ctl_wide_bf16_sum => "tf_ctl_nv4_wide_bf16_sum",
            else => unreachable,
        };
    }

    fn epi(m: Mode) nw.Epi {
        return switch (m) {
            .bf16 => .bf16,
            .swiglu => .swiglu,
            else => .f32,
        };
    }

    pub fn control(m: Mode) ?g.Gate {
        return switch (m) {
            .ctl_bf16_sum, .ctl_wide_bf16_sum => .sums,
            .ctl_halves => .shapes,
            else => null,
        };
    }
};

/// The WMMA chain of the dense gfx12 tile: k exact products through at most k fp32 roundings.
fn depth(s: c.Shape) usize {
    return @FieldType(hip.Launcher, "dense").depthWmma12(s.k);
}

/// Every `choose` pick: r16, r32, r64, w128, w128_pair (129+ rows or 2048+ tiles), w64 (481-2047 tiles); 1-3 groups.
const served = [_]c.Shape{
    .{ .rows = 1, .n = 64, .k = 256 },    .{ .rows = 7, .n = 128, .k = 512 },    .{ .rows = 16, .n = 96, .k = 1024 },
    .{ .rows = 17, .n = 256, .k = 256 },  .{ .rows = 32, .n = 64, .k = 1024 },   .{ .rows = 33, .n = 160, .k = 512 },
    .{ .rows = 64, .n = 256, .k = 1024 }, .{ .rows = 65, .n = 64, .k = 512 },    .{ .rows = 100, .n = 256, .k = 256 },
    .{ .rows = 128, .n = 128, .k = 256 }, .{ .rows = 129, .n = 96, .k = 1024 },  .{ .rows = 200, .n = 160, .k = 256 },
    .{ .rows = 256, .n = 64, .k = 512 },  .{ .rows = 100, .n = 7712, .k = 256 }, .{ .rows = 65, .n = 32768, .k = 256 },
    .{ .rows = 1, .n = 64, .k = 16384 },  .{ .rows = 7, .n = 64, .k = 16384 },   .{ .rows = 33, .n = 64, .k = 16384 },
};

/// SwiGLU: gate and up on two waves meeting in LDS to 64 rows, paired at 17-32 rows and on the wide kernel past 64.
const served_swiglu = [_]c.Shape{
    .{ .rows = 1, .n = 64, .k = 256 },   .{ .rows = 7, .n = 128, .k = 1024 }, .{ .rows = 16, .n = 64, .k = 512 },
    .{ .rows = 17, .n = 96, .k = 256 },  .{ .rows = 32, .n = 64, .k = 1024 }, .{ .rows = 33, .n = 128, .k = 512 },
    .{ .rows = 64, .n = 96, .k = 512 },  .{ .rows = 65, .n = 64, .k = 256 },  .{ .rows = 100, .n = 128, .k = 256 },
    .{ .rows = 128, .n = 64, .k = 512 }, .{ .rows = 129, .n = 32, .k = 256 }, .{ .rows = 200, .n = 96, .k = 256 },
    .{ .rows = 256, .n = 64, .k = 256 }, .{ .rows = 4, .n = 64, .k = 4096 },
};

/// The controls' own shapes: one launch of up to 16 rows for gate 4, each row slice's baseline for gate 3.
const served_bf16_sum = [_]c.Shape{.{ .rows = 4, .n = 64, .k = 4096 }};
const served_halves = [_]c.Shape{ .{ .rows = 7, .n = 64, .k = 1024 }, .{ .rows = 17, .n = 96, .k = 512 }, .{ .rows = 200, .n = 128, .k = 256 } };
const served_wide_bf16_sum = [_]c.Shape{.{ .rows = 200, .n = 64, .k = 4096 }};

pub fn spec(m: Mode) c.Spec {
    const tiles: [3]c.Tile = switch (m) {
        .f32, .bf16, .swiglu, .rows => .{ .{ .size = 128 }, .{ .size = 32, .step = 32, .min = 32 }, .{ .size = nw.block, .step = nw.block, .min = nw.block } },
        else => .{ .{}, .{}, .{} },
    };
    return .{
        .name = switch (m) {
            .f32 => "hip tf_nv4 NVFP4 W4A16 WMMA (fp32 out)",
            .bf16 => "hip tf_nv4 NVFP4 W4A16 WMMA (bf16 out)",
            .swiglu => "hip tf_nv4 NVFP4 W4A16 WMMA (bf16 silu(gate) * up)",
            .rows => "hip tf_nv4 NVFP4 W4A16 WMMA, one row a launch",
            .ctl_bf16_sum => "control: NVFP4 WMMA tile summed in bf16",
            .ctl_halves => "control: NVFP4 WMMA one-row launch summing K halves high first",
            .ctl_wide_bf16_sum => "control: NVFP4 WMMA wide 128-row tile summed in bf16",
        },
        .accum = .f32,
        .depth = depth,
        // x weight_scale_2 after the sums
        .ops = 1,
        .out = if (m == .bf16 or m == .swiglu) .bf16 else .f32,
        .served = switch (m) {
            .swiglu => &served_swiglu,
            .ctl_bf16_sum => &served_bf16_sum,
            .ctl_halves => &served_halves,
            .ctl_wide_bf16_sum => &served_wide_bf16_sum,
            else => &served,
        },
        .tiles = tiles,
        .replaces = if (m == .rows or m == .ctl_halves) "tf_nv4 grouped launch of every row (Launcher.nvfp4_wmma.go)" else null,
    };
}

/// Up to three projections a launch of whole 32-column tiles (q | k | v), each with its own global scale.
const Split = struct {
    n: [3]usize = .{ 0, 0, 0 },
    at: [3]usize = .{ 0, 0, 0 },
    len: usize = 0,

    fn of(n: usize) Split {
        const t = n / 32;
        var s: Split = .{};
        const widths: [3]usize = if (t >= 3) .{ 32, 32 * ((t - 1) / 2), n - 32 - 32 * ((t - 1) / 2) } else if (t == 2) .{ 32, 32, 0 } else .{ n, 0, 0 };
        var at: usize = 0;
        for (widths) |w| if (w > 0) {
            s.n[s.len] = w;
            s.at[s.len] = at;
            at += w;
            s.len += 1;
        };
        return s;
    }
};

const multipliers = [_]f32{ 1, 0.75, 1.25 };

pub const Nv4 = struct {
    rig: rig_.Rig,
    l: *const hip.Launcher,
    mode: Mode,
    arena: std.heap.ArenaAllocator,
    planted: ?hip.Function = null,
    shape: c.Shape = undefined,
    fill: g.Fill = .random,
    split: Split = .{},
    /// Projections: one (columns grouped by `split`), or gate then up for SwiGLU.
    projections: usize = 1,
    x: []u16 = &.{},
    codes: []u8 = &.{},
    scales: []u8 = &.{},
    /// weight_scale_2 of each split part, or of gate and up.
    globals: [3]f32 = .{ 1, 1, 1 },
    /// SwiGLU's gate and up values and their terms' magnitudes, kept by `reference` for `bounds`.
    gv: []f64 = &.{},
    uv: []f64 = &.{},
    gm: []f64 = &.{},
    um: []f64 = &.{},
    dx: u64 = 0,
    dc: u64 = 0,
    ds: u64 = 0,
    dp: u64 = 0,
    out: u64 = 0,

    pub fn init(a: std.mem.Allocator, r: *const hip.Runtime, s: hip.Stream, l: *const hip.Launcher, m: Mode) Nv4 {
        return .{ .rig = .{ .a = a, .r = r, .s = s }, .l = l, .mode = m, .arena = .init(a) };
    }

    pub fn deinit(t: *Nv4) void {
        t.arena.deinit();
        t.rig.deinit();
    }

    const vt = g.hooks(Nv4);

    pub fn kernel(t: *Nv4) g.Kernel {
        return .{ .spec = spec(t.mode), .ctx = t, .vt = &vt, .control = t.mode.control() };
    }

    fn width(t: *const Nv4) usize {
        return if (t.mode.epi() == .f32) 4 else 2;
    }

    /// x BF16 in [-1, 1), any code, scales over E4M3's finite range (SwiGLU: [0.5, 2)); stress: integers, see below.
    pub fn prepare(t: *Nv4, s: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (s.rows == 0 or !nw.fits(s.n, s.k)) return false;
        if (t.mode == .ctl_bf16_sum and s.rows > 16) return false;
        t.rig.reset();
        _ = t.arena.reset(.retain_capacity);
        const a = t.arena.allocator();
        t.shape = s;
        t.fill = fill;
        t.projections = if (t.mode == .swiglu) 2 else 1;
        t.split = if (t.mode == .swiglu) Split.of(32 * (s.n / 32)) else Split.of(s.n);
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const k = s.k;

        // stress: x halves in {0.5, 1, 1.5} then negated, integer levels, scale 1: exact fp32 sums near 2^14
        t.x = try a.alloc(u16, s.rows * k);
        for (0..s.rows) |r| for (0..k) |j| {
            const row = t.x[r * k ..][0..k];
            row[j] = switch (fill) {
                .stress => if (j < k / 2) c.toBf16(@as(f32, @floatFromInt(1 + rng.uintLessThan(u8, 3))) / 2) else row[j - k / 2] ^ 0x8000,
                else => c.toBf16(rng.float(f32) * 2 - 1),
            };
        };
        if (fill == .nonfinite and s.rows >= 4) {
            t.x[1 * k + 3] = c.toBf16(std.math.nan(f32));
            t.x[2 * k + 5] = c.toBf16(std.math.inf(f32));
            t.x[3 * k + 7] = c.toBf16(std.math.inf(f32));
            t.x[3 * k + k - 1] = c.toBf16(-std.math.inf(f32));
        }
        const p = t.projections;
        t.codes = try a.alloc(u8, p * s.n * k / 2);
        const levels = [_]u8{ 2, 4, 5, 6, 7 }; // e2m1 1, 2, 3, 4, 6
        for (t.codes) |*b| b.* = if (fill == .stress)
            levels[rng.uintLessThan(u8, levels.len)] | (levels[rng.uintLessThan(u8, levels.len)] << 4)
        else
            rng.int(u8);
        t.scales = try a.alloc(u8, p * s.n * (k / quant.nvfp4.group));
        for (t.scales) |*b| b.* = if (fill == .stress) 0x38 else if (t.mode == .swiglu) 0x30 + rng.uintLessThan(u8, 0x10) else rng.uintLessThan(u8, 0x7f);
        // random: about unit outputs, so SwiGLU's curve is reached; stress: 0.5, exact
        const base: f32 = if (fill == .stress) 0.5 else @floatCast(1 / @sqrt(@as(f64, @floatFromInt(k))));
        for (&t.globals, multipliers) |*gl, mul| gl.* = if (fill == .stress) base else base * mul;

        t.dx = try t.rig.input(std.mem.sliceAsBytes(t.x));
        t.dc = try t.rig.input(t.codes);
        t.ds = try t.rig.input(t.scales);
        t.dp = try t.rig.scratch(p * nw.packBytes(s.n, k));
        t.out = try t.rig.output(s.rows * s.n * t.width());
        if (t.mode == .swiglu) {
            t.gv = try a.alloc(f64, s.rows * s.n);
            t.uv = try a.alloc(f64, s.rows * s.n);
            t.gm = try a.alloc(f64, s.rows * s.n);
            t.um = try a.alloc(f64, s.rows * s.n);
        }
        return true;
    }

    /// The load-time repack of every projection and split part into its records.
    fn pack(t: *Nv4) !void {
        const s = t.shape;
        const h = t.rig.s.handle;
        for (0..t.projections) |pi| {
            const c0 = pi * s.n;
            if (t.mode == .swiglu) {
                try t.l.nvfp4_wmma.pack(t.l.r, t.dc + c0 * s.k / 2, t.ds + c0 * s.k / 16, t.dp + nw.packBytes(c0, s.k), s.n, s.k, h);
                continue;
            }
            for (t.split.n[0..t.split.len], t.split.at[0..t.split.len]) |n, at| {
                try t.l.nvfp4_wmma.pack(t.l.r, t.dc + at * s.k / 2, t.ds + at * s.k / 16, t.dp + nw.packBytes(at, s.k), n, s.k, h);
            }
        }
    }

    /// The launch's parts: gate and up, or the split parts writing their columns of the (rows, n) output.
    fn parts(t: *const Nv4, out: u64, buf: *[3]nw.Part) []nw.Part {
        const s = t.shape;
        if (t.mode == .swiglu) {
            buf[0] = .{ .pack = t.dp, .out = out, .global = t.globals[0], .n = s.n, .ldo = s.n };
            buf[1] = .{ .pack = t.dp + nw.packBytes(s.n, s.k), .out = out, .global = t.globals[1], .n = s.n, .ldo = s.n };
            return buf[0..2];
        }
        for (buf[0..t.split.len], t.split.n[0..t.split.len], t.split.at[0..t.split.len], 0..) |*part, n, at, i| {
            part.* = .{ .pack = t.dp + nw.packBytes(at, s.k), .out = out + at * t.width(), .global = t.globals[i], .n = n, .ldo = s.n };
        }
        return buf[0..t.split.len];
    }

    /// A planted kernel: a 16-column tile a wave, eight waves a workgroup; wide adds 128-row slices to the grid.
    fn launchPlanted(t: *Nv4, f: hip.Function, x: u64, m: usize, ps: []const nw.Part, wide: bool) !void {
        const s = t.shape;
        var a = try nw.args(x, s.k, m, s.k, ps, .f32);
        var total: usize = 0;
        for (a.mem[0..ps.len], ps) |*mem, p| {
            total += p.n / 16;
            mem.tiles = @intCast(total);
        }
        a.tiles = @intCast(total);
        a.m = @intCast(m);
        var la: hip.launch.Args = .{};
        try la.add(a);
        const per: usize = if (wide) 4 else 8;
        const threads: u32 = if (wide) 128 else 256;
        try hip.launch.launch(f, .{ .grid = .{ .x = @intCast((total + per - 1) / per * if (wide) (m + 127) / 128 else 1) }, .block = .{ .x = threads } }, t.rig.s, &la);
    }

    pub fn run(t: *Nv4) !void {
        const s = t.shape;
        try t.pack();
        var buf: [3]nw.Part = undefined;
        switch (t.mode) {
            .rows, .ctl_halves => for (0..s.rows) |r| {
                const all = t.parts(t.out + r * s.n * 4, &buf);
                for (all) |part| {
                    const x = t.dx + r * s.k * 2;
                    if (t.planted) |f| try t.launchPlanted(f, x, 1, &.{part}, false) else try t.l.nvfp4_wmma.go(t.l.r, x, s.k, 1, s.k, &.{part}, .f32, t.rig.s.handle);
                }
            },
            .ctl_bf16_sum, .ctl_wide_bf16_sum => try t.launchPlanted(t.planted.?, t.dx, s.rows, t.parts(t.out, &buf), t.mode == .ctl_wide_bf16_sum),
            else => try t.l.nvfp4_wmma.go(t.l.r, t.dx, s.k, s.rows, s.k, t.parts(t.out, &buf), t.mode.epi(), t.rig.s.handle),
        }
        try t.rig.s.synchronize();
    }

    /// The replaced launch's bytes: every row and every split part in one grouped call, into a buffer of its own.
    pub fn replaced(t: *Nv4) ![]const u8 {
        const s = t.shape;
        try t.pack();
        const len = s.rows * s.n * 4;
        const base = try t.rig.scratch(len);
        var buf: [3]nw.Part = undefined;
        try t.l.nvfp4_wmma.go(t.l.r, t.dx, s.k, s.rows, s.k, t.parts(base, &buf), .f32, t.rig.s.handle);
        try t.rig.s.synchronize();
        return t.rig.bytes(base, len);
    }

    pub fn count(t: *Nv4) usize {
        return t.shape.rows * t.shape.n;
    }

    /// Column `col` of projection `pi` dequantized in float64: e2m1 x E4M3 x weight_scale_2, k values.
    fn column(t: *const Nv4, pi: usize, col: usize, w: []f64) void {
        const s = t.shape;
        const row = pi * s.n + col;
        var gl: f64 = t.globals[pi];
        if (t.mode != .swiglu) {
            for (t.split.at[0..t.split.len], 0..) |at, i| if (col >= at) {
                gl = t.globals[i];
            };
        }
        for (w, 0..) |*v, j| {
            const byte = t.codes[row * (s.k / 2) + j / 2];
            const code: u8 = if (j & 1 == 0) byte & 0xf else byte >> 4;
            v.* = quant.nvfp4.e2m1(code) * quant.fp8.e4m3(t.scales[row * (s.k / 16) + j / 16]) * gl;
        }
    }

    /// One output's float64 sum and term magnitude.
    fn dot(t: *const Nv4, r: usize, w: []const f64) [2]f64 {
        const x = t.x[r * t.shape.k ..][0..t.shape.k];
        var acc: f64 = 0;
        var abs: f64 = 0;
        for (x, w) |xv, wv| {
            const term = @as(f64, c.fromBf16(xv)) * wv;
            acc += term;
            abs += @abs(term);
        }
        return .{ acc, abs };
    }

    pub fn reference(t: *Nv4, want: []f64, mag: []f64) !void {
        const s = t.shape;
        const w = try t.rig.a.alloc(f64, 2 * s.k);
        defer t.rig.a.free(w);
        for (0..s.n) |col| {
            t.column(0, col, w[0..s.k]);
            if (t.mode == .swiglu) t.column(1, col, w[s.k..]);
            for (0..s.rows) |r| {
                const i = r * s.n + col;
                const gate = t.dot(r, w[0..s.k]);
                if (t.mode != .swiglu) {
                    want[i] = gate[0];
                    mag[i] = gate[1];
                    continue;
                }
                const up = t.dot(r, w[s.k..]);
                t.gv[i], t.gm[i] = gate;
                t.uv[i], t.um[i] = up;
                want[i] = silu(gate[0]) * up[0];
                mag[i] = gate[1] + up[1];
            }
        }
    }

    /// The same sums in an accumulator: one chain in k order, as the kernel's WMMA chain runs.
    pub fn simulate(t: *Nv4, acc: c.Accum, order: g.Order, out: []f64) !void {
        _ = order;
        const s = t.shape;
        const w = try t.rig.a.alloc(f64, 2 * s.k);
        defer t.rig.a.free(w);
        for (0..s.n) |col| {
            t.column(0, col, w[0..s.k]);
            if (t.mode == .swiglu) t.column(1, col, w[s.k..]);
            for (0..s.rows) |r| {
                const gate = t.chain(r, w[0..s.k], acc);
                out[r * s.n + col] = if (t.mode == .swiglu) silu(gate) * t.chain(r, w[s.k..], acc) else gate;
            }
        }
    }

    fn chain(t: *const Nv4, r: usize, w: []const f64, acc: c.Accum) f64 {
        const x = t.x[r * t.shape.k ..][0..t.shape.k];
        var exact: f64 = 0;
        var a: f32 = 0;
        for (x, w) |xv, wv| {
            const term = @as(f64, c.fromBf16(xv)) * wv;
            switch (acc) {
                .f32 => exact += term,
                .bf16 => a = @floatCast(core.bf16_round.bf16(@as(f64, a) + term)),
                .f16 => a = @floatCast(@as(f16, @floatCast(@as(f64, a) + term))),
                .none => unreachable,
            }
        }
        return if (acc == .f32) exact else a;
    }

    /// Products below fp32's normal range may flush, k of them; SwiGLU's allowance is propagated through its epilogue.
    pub fn bounds(t: *Nv4, want: []const f64, _: []const f64, allow: []f64) !void {
        const k: f64 = @floatFromInt(t.shape.k);
        const floor = k * 0x1p-126 * (1 + 0x1p-8);
        if (t.mode != .swiglu) {
            for (allow) |*l| l.* += floor;
            return;
        }
        const sp = spec(t.mode);
        for (allow, want, t.gv, t.uv, t.gm, t.um) |*l, v, gv, uv, gmag, umag| {
            // a sum's error: its chain (none on gate 4's inputs, exact in fp32 by construction), then x weight_scale_2
            const sum_g = if (t.fill == .stress) 0 else c.gamma(@floatFromInt(sp.depth(t.shape)), 0x1p-24) * gmag + floor;
            const sum_u = if (t.fill == .stress) 0 else c.gamma(@floatFromInt(sp.depth(t.shape)), 0x1p-24) * umag + floor;
            const eg = sum_g + 0x1p-24 * (@abs(gv) + sum_g);
            const eu = sum_u + 0x1p-24 * (@abs(uv) + sum_u);
            // |silu'| <= 1.0999 everywhere, so silu(gate) * up moves at most this far
            var e = 1.1 * eg * (@abs(uv) + eu) + @abs(silu(gv)) * eu;
            // the fp32 epilogue: __expf (2 ulp plus its argument's |gate| log2(e) ulp), the add, divide and multiply
            e += ((1.5 * @abs(gv) + 2) * 0x1p-23 + 5 * 0x1p-23) * (@abs(v) + e);
            // past -87 exp(-gate) overflows fp32, and silu stores -0 where float64 keeps a tiny value
            if (gv - eg < -87) e += @abs(v) + 0x1p-126;
            l.* = e + 0x1p-8 * (@abs(v) + e) + 0x1p-133;
        }
    }
};

/// silu as the kernel writes it, in float64: g / (1 + exp(-g)).
fn silu(v: f64) f64 {
    return v / (1 + @exp(-v));
}
