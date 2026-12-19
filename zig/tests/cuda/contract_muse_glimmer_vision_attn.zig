//! vision_kernel<96, 8> under the contract: contract_vit_full's test, with gate 4's equal-key heads summed once a head.
const std = @import("std");
const core = @import("core");
const cuda = @import("cuda");
const rig_ = @import("contract_rig.zig");
const attn = @import("contract_attn.zig");

const c = core.contract.spec;
const g = core.contract.gates;
const rows_ = core.contract.rows;

pub const dim = 96;
pub const heads = 16;

/// Heads (rows), head dim (n), rows L (k): two heads at full layers' lengths and edges, 16 at windows and odd sizes.
const Inner = @import("contract_vit_full.zig").Full(dim, "cuda muse_glimmer_vision vit vision_kernel<96, 8> (full and window attention)", &.{ .{ .rows = 2, .n = dim, .k = 1024 }, .{ .rows = 2, .n = dim, .k = 16384 }, .{ .rows = 2, .n = dim, .k = 4100 }, .{ .rows = heads, .n = dim, .k = 1024 }, .{ .rows = heads, .n = dim, .k = 64 }, .{ .rows = heads, .n = dim, .k = 63 }, .{ .rows = heads, .n = dim, .k = 4 } });

/// contract_vit_full's gates; gate 4's equal keys give every row of a head the same sums, taken once a head.
pub const Full = struct {
    inner: Inner,
    rig: *rig_.Rig = undefined,
    fill: g.Fill = .random,

    pub fn init(rig: rig_.Rig, att: *const cuda.vit.Attention) Full {
        return .{ .inner = .{ .rig = rig, .att = att } };
    }

    pub fn deinit(self: *Full) void {
        self.inner.deinit();
    }

    pub fn kernel(self: *Full) g.Kernel {
        self.rig = &self.inner.rig;
        return .{ .spec = Inner.spec(), .ctx = self, .vt = &vt };
    }

    const vt = g.hooks(Full);

    pub fn prepare(self: *Full, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        self.fill = fill;
        if (!try self.inner.prepare(shape, fill, seed)) return false;
        if (fill == .stress) try self.unscaled(seed);
        return true;
    }

    /// Gate 4's values unscaled (odd integers below 256): times 64 their partial sums pass 2^24 at 16,384 keys.
    fn unscaled(self: *Full, seed: u64) !void {
        const s = self.inner.shape;
        const a = self.inner.rig.gpu.gpa;
        var prng = std.Random.DefaultPrng.init(seed ^ 0x6d67_7631);
        const col = try a.alloc(f32, s.k);
        defer a.free(col);
        for (0..s.rows) |h| for (0..dim) |e| {
            attn.mirroredScaled(prng.random(), col, 1);
            for (col, 0..) |y, j| self.inner.qkv[j * 3 * s.rows * dim + (2 * s.rows + h) * dim + e] = c.toBf16(y);
        };
        self.inner.rig.reset();
        self.inner.dev = try self.inner.rig.input(std.mem.sliceAsBytes(self.inner.qkv));
        self.inner.out = try self.inner.rig.output(self.inner.count() * 2);
    }

    pub fn run(self: *Full) !void {
        return self.inner.run();
    }

    pub fn count(self: *Full) usize {
        return self.inner.count();
    }

    pub fn check(self: *Full, gate: g.Gate) !?[]const u8 {
        return self.inner.check(gate);
    }

    fn value(self: *const Full, key: usize, head: usize, e: usize) f64 {
        const s = self.inner.shape;
        return c.fromBf16(self.inner.qkv[key * 3 * s.rows * dim + (2 * s.rows + head) * dim + e]);
    }

    /// Every row's outputs: each head's value columns summed by `sum` over its keys, over `sum` of L ones.
    fn equalKeys(self: *Full, out: []f64, mag: ?[]f64, sum: anytype) !void {
        const s = self.inner.shape;
        const a = self.inner.rig.gpu.gpa;
        const col = try a.alloc(f64, s.k);
        defer a.free(col);
        const ones = try a.alloc(f64, s.k);
        defer a.free(ones);
        @memset(ones, 1);
        const l = sum.of(ones);
        var head_out: [dim]f64 = undefined;
        var head_mag: [dim]f64 = undefined;
        for (0..s.rows) |h| {
            for (0..dim) |e| {
                var abs: f64 = 0;
                for (col, 0..) |*x, j| {
                    x.* = self.value(j, h, e);
                    abs += @abs(x.*);
                }
                head_out[e] = sum.of(col) / l;
                head_mag[e] = abs / @as(f64, @floatFromInt(s.k));
            }
            for (0..s.k) |row| {
                const at = (row * s.rows + h) * dim;
                @memcpy(out[at..][0..dim], &head_out);
                if (mag) |m| @memcpy(m[at..][0..dim], &head_mag);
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

    pub fn reference(self: *Full, want: []f64, mag: []f64) !void {
        if (self.fill == .stress) return self.equalKeys(want, mag, Exact{});
        return self.inner.reference(want, mag);
    }

    pub fn simulate(self: *Full, acc: c.Accum, order: g.Order, out: []f64) !void {
        if (self.fill != .stress) return error.EqualKeysOnly;
        return self.equalKeys(out, null, Sim{ .acc = acc, .order = order });
    }
};
