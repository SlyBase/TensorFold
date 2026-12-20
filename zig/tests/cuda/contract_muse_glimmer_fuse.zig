//! Muse Glimmer's fused (post-attention norm,) pre-FFN add, RMS norm and two-term rows, bit-equal to the launches.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const rig_ = @import("contract_rig.zig");
const quant = @import("contract_muse_glimmer_quant.zig");

const c = core.contract.spec;
const g = core.contract.gates;
const eps: f32 = 1e-5; // config.zig default_rms_eps, the model's rms_norm_eps
const eps_b: f32 = 1e-6; // the branch norm's eps (post_norm_eps)
const replaces = "tf_add_rms_rows_bf16h_f32w then tf_mg4_quant_row2";
const replaces_pre = "tf_rms_rows_bf16, tf_add_rms_rows_bf16h_f32w then tf_mg4_quant_row2";

/// stored: y written, r its own input (in place on odd rows); served: y null and r in place over h, as decode calls it.
pub const Kind = enum { stored, served };

/// The controls: the fused launch told width - 64, or one row fewer.
pub const Plant = enum { none, narrow, short };

fn noSums(_: c.Shape) usize {
    return 0;
}

const rule = "as the two launches it replaces give them: a NaN in x, a +Inf in r, and +Inf in x over -Inf in r";
const served = [_]c.Shape{
    .{ .rows = 512, .n = 6656, .k = 1 },
    .{ .rows = 4096, .n = 6656, .k = 1 },
    .{ .rows = 129, .n = 6656, .k = 1 },
    .{ .rows = 1, .n = 64, .k = 1 },
    .{ .rows = 3, .n = 64, .k = 1 },
};

/// pre: tf_mg4_rms_add_rms_quant2, the branch normed from its input first.
pub fn spec(kind: Kind, plant: Plant, pre: bool) c.Spec {
    const names = [2][3][]const u8{ .{
        if (kind == .stored) "cuda muse_glimmer tf_mg4_add_rms_quant2 (add, RMS norm, two-term rows; y stored)" else "cuda muse_glimmer tf_mg4_add_rms_quant2 (served: y null, r in place)",
        "control: muse_glimmer tf_mg4_add_rms_quant2 told width - 64",
        "control: muse_glimmer tf_mg4_add_rms_quant2 told one row fewer",
    }, .{
        if (kind == .stored) "cuda muse_glimmer tf_mg4_rms_add_rms_quant2 (branch norm, add, RMS norm, two-term rows; y stored)" else "cuda muse_glimmer tf_mg4_rms_add_rms_quant2 (served: y null, r in place)",
        "control: muse_glimmer tf_mg4_rms_add_rms_quant2 told width - 64",
        "control: muse_glimmer tf_mg4_rms_add_rms_quant2 told one row fewer",
    } };
    return .{
        .name = names[@intFromBool(pre)][@backingInt(plant)],
        .accum = .none,
        .depth = noSums,
        .out = .raw,
        .replaces = if (pre) replaces_pre else replaces,
        .nan = .{ .stated = rule },
        .tiles = .{ .{ .size = quant.bm }, .{ .size = 128, .step = 64, .min = 64 }, .{} },
        .served = &served,
    };
}

const buffers = [5][]const u8{ "h", "y", "codes", "scales", "inv" };

pub const Fuse = struct {
    rig: rig_.Rig,
    f: cuda.Function,
    quant2: cuda.Function,
    norms: *const cuda.norms.Norms,
    kind: Kind,
    plant: Plant = .none,
    pre: bool = false,
    shape: c.Shape = undefined,
    alias: bool = false,
    r: []u16 = &.{},
    dev: [10]u64 = @splat(0), // x, r, w, h, y, codes, scales, inv; pre: wb, the baseline's branch row
    base: [5]u64 = @splat(0), // h, y, codes, scales, inv
    want: std.ArrayList(u8) = .empty,
    msg: [240]u8 = undefined,

    const vt = g.hooks(Fuse);

    pub fn kernel(self: *Fuse) g.Kernel {
        return .{ .spec = spec(self.kind, self.plant, self.pre), .ctx = self, .vt = &vt, .control = if (self.plant != .none) .shapes else null };
    }

    pub fn deinit(self: *Fuse) void {
        self.rig.gpu.gpa.free(self.r);
        self.want.deinit(self.rig.gpu.gpa);
        self.rig.deinit();
    }

    /// Bytes of h, y, codes, scales and inv: codes and scales over rows padded to 128 at 2 width inputs a row.
    fn sizes(self: *const Fuse) [5]usize {
        const p = quant.padRows(self.shape.rows);
        const hy = self.shape.rows * self.shape.n * 2;
        return .{ hy, hy, p * self.shape.n, p * self.shape.n / 8, self.shape.rows * 4 };
    }

    fn stored(self: *const Fuse) bool {
        return self.kind == .stored;
    }

    /// bf16 x and r rows over 2^-5 to 2^5 (row 0 near eps), fp32 weights of both signs; non-finite as `rule`.
    pub fn prepare(self: *Fuse, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.n == 0 or shape.n % 64 != 0 or shape.n > 8192) return false;
        self.rig.reset();
        self.shape = shape;
        self.alias = self.kind == .served or shape.rows % 2 == 1;
        const a = self.rig.gpu.gpa;
        const n = shape.n;
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const x = try a.alloc(u16, shape.rows * n);
        defer a.free(x);
        a.free(self.r);
        self.r = &.{};
        self.r = try a.alloc(u16, shape.rows * n);
        for (0..shape.rows) |row| {
            const e: i32 = if (row == 0) -9 else @as(i32, @intCast(row * 7 % 11)) - 5;
            const spread = std.math.ldexp(@as(f32, 1), e);
            for (x[row * n ..][0..n], self.r[row * n ..][0..n]) |*u, *v| {
                u.* = c.toBf16(rng.floatNorm(f32) * spread);
                v.* = c.toBf16(rng.floatNorm(f32) * spread);
            }
        }
        const w = try a.alloc(f32, n);
        defer a.free(w);
        for (w) |*v| v.* = (0.5 + rng.float(f32) * 1.5) * @as(f32, if (rng.uintLessThan(u8, 8) == 0) -1 else 1);
        if (fill == .nonfinite and shape.rows >= 3) {
            x[3] = c.toBf16(std.math.nan(f32));
            self.r[n + 5] = c.toBf16(std.math.inf(f32));
            x[2 * n + 7] = c.toBf16(std.math.inf(f32));
            self.r[2 * n + 7] = c.toBf16(-std.math.inf(f32));
        }
        const rb = std.mem.sliceAsBytes(self.r);
        self.dev[0] = try self.rig.input(std.mem.sliceAsBytes(x));
        // in place, r reaches the fused launch through h; the baseline reads this copy
        if (self.alias) {
            self.dev[1] = try self.rig.scratch(rb.len);
            try self.buffer(self.dev[1], rb.len).upload(0, rb);
        } else self.dev[1] = try self.rig.input(rb);
        self.dev[2] = try self.rig.input(std.mem.sliceAsBytes(w));
        const sz = self.sizes();
        self.dev[3] = try self.rig.output(sz[0]);
        self.dev[4] = if (self.stored()) try self.rig.output(sz[1]) else 0;
        for (self.dev[5..8], sz[2..5]) |*p, len| p.* = try self.rig.output(len);
        for (&self.base, sz) |*p, len| p.* = try self.rig.scratch(len);
        if (self.pre) {
            for (w) |*v| v.* = (0.5 + rng.float(f32) * 1.5) * @as(f32, if (rng.uintLessThan(u8, 8) == 0) -1 else 1);
            self.dev[8] = try self.rig.input(std.mem.sliceAsBytes(w));
            self.dev[9] = try self.rig.scratch(sz[0]);
        }
        return true;
    }

    fn buffer(self: *const Fuse, ptr: u64, len: usize) cuda.DeviceBuffer {
        return .{ .d = self.rig.gpu.d, .ptr = ptr, .len = len };
    }

    /// One launch as W4a4.addRmsQuant2 makes it, r first copied into h when in place; the controls are told less.
    pub fn run(self: *Fuse) !void {
        const rows = if (self.plant == .short) self.shape.rows - 1 else self.shape.rows;
        const width = if (self.plant == .narrow) self.shape.n - 64 else self.shape.n;
        if (self.alias) try self.buffer(self.dev[3], self.sizes()[0]).upload(0, std.mem.sliceAsBytes(self.r));
        if (rows > 0 and width > 0) {
            var a: cuda.Args = .{};
            a.add(self.dev[0]);
            if (self.pre) {
                a.add(self.dev[8]);
                a.add(eps_b);
            }
            for ([_]u64{ if (self.alias) self.dev[3] else self.dev[1], self.dev[2], self.dev[3], self.dev[4] }) |p| a.add(p);
            a.add(@as(c_int, @intCast(width)));
            a.add(eps);
            for (self.dev[5..8]) |p| a.add(p);
            try cuda.launch.launch(self.f, .{ .grid = .{ .x = @intCast(rows) }, .block = .{ .x = 256 } }, self.rig.s, &a);
        }
        try self.rig.s.synchronize();
    }

    pub fn count(self: *Fuse) usize {
        const sz = self.sizes();
        return sz[0] + (if (self.stored()) sz[1] else 0) + sz[2] + sz[3] + sz[4];
    }

    pub fn reference(_: *Fuse, want: []f64, mag: []f64) !void {
        @memset(want, 0);
        @memset(mag, 0);
    }

    /// The stock norm (f32 weights) then tf_mg4_quant_row2 on its y, into buffers poisoned as the outputs are.
    pub fn replaced(self: *Fuse) ![]const u8 {
        const a = self.rig.gpu.gpa;
        const sz = self.sizes();
        const poison = try a.alloc(u8, @max(sz[0], sz[2]));
        defer a.free(poison);
        @memset(poison, 0xff);
        for (self.base, sz) |p, len| try self.buffer(p, len).upload(0, poison[0..len]);
        const rows = self.shape.rows;
        const n = self.shape.n;
        const branch = if (self.pre) self.dev[9] else self.dev[0];
        if (self.pre) try self.norms.rms(self.rig.s, self.dev[0], .bf16, self.dev[8], branch, .bf16, rows, n, eps_b);
        try self.norms.addRmsH(self.rig.s, branch, self.dev[1], self.dev[2], .f32, self.base[0], self.base[1], null, rows, n, eps);
        var q: cuda.Args = .{};
        q.add(self.base[1]);
        q.add(@as(c_int, @intCast(n)));
        q.add(@as(c_int, @intCast(n)));
        for (self.base[2..5]) |p| q.add(p);
        try cuda.launch.launch(self.quant2, .{ .grid = .{ .x = @intCast(rows) }, .block = .{ .x = 256 } }, self.rig.s, &q);
        self.want.clearRetainingCapacity();
        for (self.base, sz, 0..) |p, len, i| {
            if (i == 1 and !self.stored()) continue;
            try self.want.appendSlice(a, try self.rig.bytes(p, len));
        }
        return self.want.items;
    }

    /// Byte `at` of the outputs as buffer, row and column (h, y, inv) or 64-input step and block (codes, scales).
    fn locate(self: *Fuse, at: usize) ![]const u8 {
        const sz = self.sizes();
        var off = at;
        for (sz, 0..) |len, i| {
            if (i == 1 and !self.stored()) continue;
            if (off >= len) {
                off -= len;
                continue;
            }
            const k = 2 * self.shape.n;
            const steps = k / 64;
            const unit: usize = if (i == 2) 32 else 4;
            const t = off / unit;
            const row = t / (quant.bm * steps) * quant.bm + t % quant.bm;
            const blk = t / quant.bm % steps * 4 + (if (i == 2) off % 32 / 8 else off % 4);
            return switch (i) {
                0, 1 => try std.fmt.bufPrint(&self.msg, "{s} row {d} column {d}", .{ buffers[i], off / (2 * self.shape.n), off % (2 * self.shape.n) / 2 }),
                2, 3 => try std.fmt.bufPrint(&self.msg, "{s} row {d} 16-input block {d} of the 2K row (byte {d})", .{ buffers[i], row, blk, off }),
                else => try std.fmt.bufPrint(&self.msg, "inv row {d}", .{off / 4}),
            };
        }
        return "past the outputs";
    }

    /// Gate 1: the replaced pair's bytes, with h non-finite where planted to prove the plants reach the outputs.
    pub fn check(self: *Fuse, _: g.Gate) !?[]const u8 {
        const a = self.rig.gpu.gpa;
        const got = try a.dupe(u8, try self.rig.outputBytes());
        defer a.free(got);
        const want = try self.replaced();
        if (got.len != want.len) return try std.fmt.bufPrint(&self.msg, "{d} output bytes where the replaced pair gives {d}", .{ got.len, want.len });
        if (std.mem.indexOfDiff(u8, got, want)) |at| {
            const where = try a.dupe(u8, try self.locate(at));
            defer a.free(where);
            return try std.fmt.bufPrint(&self.msg, "byte {d} ({s}) differs from {s}'s", .{ at, where, if (self.pre) replaces_pre else replaces });
        }
        for (0..self.shape.rows * self.shape.n) |i| if (c.classOf(c.read(.bf16, got, i)) != .finite) return null;
        return try std.fmt.bufPrint(&self.msg, "no h is non-finite: the plants prove nothing", .{});
    }
};
