//! tf_mgv_layer_norm_f32 (fp32 rows to bf16) and tf_mgv_layer_norm_to_f32 (bf16 rows to fp32) under the contract.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const rig_ = @import("contract_rig.zig");
const steps = @import("contract_muse_glimmer_vision_steps.zig");

const c = core.contract.spec;
const g = core.contract.gates;
const rows_ = core.contract.rows;
const bfr = core.bf16_round;

const eps: f32 = 1e-6;
const threads = 256;

/// The fp32 steps after the sums (two divisions, + eps, sqrtf, 1 / it, x - mean, two products, + bias) on the term.
const term_ops = 9;

/// A thread's chain of E adds, eight warps' butterflies, then the warps in order.
fn depth(s: c.Shape) usize {
    return (s.k + threads - 1) / threads + 5 + 8;
}

/// to_f32: ln_pre's bf16 rows into the fp32 residual; else norm1, norm2 and ln_post's fp32 residual into bf16 rows.
pub fn spec(to_f32: bool) c.Spec {
    return .{
        .name = if (to_f32) "cuda muse_glimmer_vision tf_mgv_layer_norm_to_f32 (bf16 rows to fp32)" else "cuda muse_glimmer_vision tf_mgv_layer_norm_f32 (fp32 rows to bf16)",
        .accum = .f32,
        .depth = depth,
        .out = if (to_f32) .f32 else .bf16,
        .tiles = .{ .{}, .{}, .{ .size = threads, .step = 64, .min = 64 } },
        .served = comptime blk: {
            var s: [steps.patch_rows.len]c.Shape = undefined;
            for (&s, steps.patch_rows) |*x, r| x.* = .{ .rows = r, .n = steps.D, .k = steps.D };
            const out = s;
            break :blk &out;
        },
    };
}

pub const LayerNorm = struct {
    rig: rig_.Rig,
    f: cuda.Function,
    to_f32: bool,
    arena: ?std.heap.ArenaAllocator = null,
    shape: c.Shape = undefined,
    /// The input rows as the kernel reads them (fp32, or bf16's values).
    x: []const f64 = &.{},
    w: []const u16 = &.{},
    b: []const u16 = &.{},
    /// Each output's normalized term (x - mean) rstd w, before the bias.
    term: []f64 = &.{},
    dev: [4]u64 = undefined,

    pub fn deinit(self: *LayerNorm) void {
        if (self.arena) |*a| a.deinit();
        self.rig.deinit();
    }

    const vt = g.hooks(LayerNorm);

    pub fn kernel(self: *LayerNorm) g.Kernel {
        return .{ .spec = spec(self.to_f32), .ctx = self, .vt = &vt };
    }

    /// Rows offset by 0, 64 or 512 over noise in [-1, 1) (one in 64 twenty times wider); stress: zero-sum integers.
    pub fn prepare(self: *LayerNorm, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.k == 0 or shape.k > 8 * threads or shape.k % 2 != 0 or shape.rows == 0 or shape.n != shape.k) return false;
        self.rig.reset();
        if (self.arena) |*a| a.deinit();
        self.arena = std.heap.ArenaAllocator.init(self.rig.gpu.gpa);
        const a = self.arena.?.allocator();
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const d = shape.k;
        self.shape = shape;
        const x = try a.alloc(f32, shape.rows * d);
        const w = try a.alloc(u16, d);
        const b = try a.alloc(u16, d);
        for (w) |*v| v.* = bfr.bits(rng.float(f32) * 3 - 0.5);
        for (b) |*v| v.* = bfr.bits(rng.float(f32) * 6 - 3);
        for (0..shape.rows) |r| {
            const row = x[r * d ..][0..d];
            if (fill == .stress) { // integers in pairs v, -v: every sum and square exact in fp32, the mean 0
                for (0..d / 2) |j| {
                    const v: f32 = @floatFromInt(@as(i32, @intCast(rng.uintLessThan(u32, 65))) - 32);
                    row[2 * j] = v;
                    row[2 * j + 1] = -v;
                }
                continue;
            }
            const offset: f32 = switch (r % 3) {
                0 => 0,
                1 => 64,
                else => 512,
            };
            for (row, 0..) |*v, i| v.* = offset + (rng.float(f32) * 2 - 1) * (if (i % 64 == 9) @as(f32, 20) else 1);
        }
        if (fill == .nonfinite) {
            const planted = [_]struct { usize, usize, f32 }{ .{ 0, d / 3, std.math.nan(f32) }, .{ 1, d / 2, std.math.inf(f32) }, .{ 2, d - 1, -std.math.inf(f32) } };
            for (planted) |p| if (p[0] < shape.rows) {
                x[p[0] * d + p[1]] = p[2];
            };
        }
        const xs = try a.alloc(f64, x.len);
        if (self.to_f32) {
            const h = try a.alloc(u16, x.len);
            for (h, xs, x) |*o, *v, i| {
                o.* = bfr.bits(i);
                v.* = bfr.value(o.*);
            }
            self.dev[0] = try self.rig.input(std.mem.sliceAsBytes(h));
        } else {
            for (xs, x) |*v, i| v.* = i;
            self.dev[0] = try self.rig.input(std.mem.sliceAsBytes(x));
        }
        self.x = xs;
        self.w = w;
        self.b = b;
        self.term = try a.alloc(f64, x.len);
        self.dev[1] = try self.rig.input(std.mem.sliceAsBytes(w));
        self.dev[2] = try self.rig.input(std.mem.sliceAsBytes(b));
        self.dev[3] = try self.rig.output(x.len * @as(usize, if (self.to_f32) 4 else 2));
        return true;
    }

    pub fn run(self: *LayerNorm) !void {
        var args: cuda.Args = .{};
        for (self.dev) |p| args.add(p);
        args.add(@as(i32, @intCast(self.shape.k)));
        args.add(eps);
        try cuda.launch.launch(self.f, .{ .grid = .{ .x = @intCast(self.shape.rows) }, .block = .{ .x = threads } }, self.rig.s, &args);
        try self.rig.s.synchronize();
    }

    pub fn count(self: *LayerNorm) usize {
        return self.shape.rows * self.shape.k;
    }

    /// Rows in float64 with each sum as `sum` gives it: the mean, then the squares about it.
    fn outputs(self: *LayerNorm, out: []f64, mag: ?[]f64, sum: anytype) !void {
        const a = self.rig.gpu.gpa;
        const d = self.shape.k;
        const t = try a.alloc(f64, d);
        defer a.free(t);
        const fd: f64 = @floatFromInt(d);
        for (0..self.shape.rows) |r| {
            const v = self.x[r * d ..][0..d];
            var abs: f64 = 0;
            for (v) |y| abs += @abs(y);
            const mean = sum.of(v) / fd;
            for (t, v) |*y, x| y.* = (x - mean) * (x - mean);
            const rstd = 1 / @sqrt(sum.of(t) / fd + eps);
            for (0..d) |i| {
                const w = bfr.value(self.w[i]);
                const term = (v[i] - mean) * rstd * w;
                out[r * d + i] = term + bfr.value(self.b[i]);
                // the sums' error reaches an output through x - mean (the mean's) and rstd (the squares')
                if (mag) |m| {
                    m[r * d + i] = (2 * @abs(v[i] - mean) + abs / fd) * rstd * @abs(w);
                    self.term[r * d + i] = term;
                }
            }
        }
    }

    const Exact = struct {
        fn of(_: Exact, t: []const f64) f64 {
            var s: f64 = 0;
            for (t) |x| s += x;
            return s;
        }
    };

    const Sim = struct {
        acc: c.Accum,
        order: g.Order,
        fn of(s: Sim, t: []const f64) f64 {
            return rows_.sumIn(s.acc, s.order, t);
        }
    };

    pub fn reference(self: *LayerNorm, want: []f64, mag: []f64) !void {
        try self.outputs(want, mag, Exact{});
    }

    /// The spec's bound plus the fp32 steps' error on the term, which the bias may cancel to a small output.
    pub fn bounds(self: *LayerNorm, want: []const f64, mag: []const f64, allow: []f64) !void {
        const s = spec(self.to_f32);
        for (allow, want, mag, self.term) |*l, w, m, t| {
            const ops = if (std.math.isFinite(t)) term_ops * 0x1p-24 * @abs(t) else 0;
            l.* = if (std.math.isFinite(w)) c.bound(s, self.shape, w, m) + ops * (1 + 0x1p-8) else 0;
        }
    }

    pub fn simulate(self: *LayerNorm, acc: c.Accum, order: g.Order, out: []f64) !void {
        try self.outputs(out, null, Sim{ .acc = acc, .order = order });
    }
};
