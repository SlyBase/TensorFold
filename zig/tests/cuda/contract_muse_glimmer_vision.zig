//! Muse Glimmer 1.5's image tower under the contract: muse_glimmer_vision.cu's steps and norms, vision_kernel<96, 8>.
const std = @import("std");
const cuda = @import("cuda");
const check_ = @import("check.zig");
const rig_ = @import("contract_rig.zig");
const mi = @import("contract_moss_image_ref.zig");
const steps = @import("contract_muse_glimmer_vision_steps.zig");
const norm = @import("contract_muse_glimmer_vision_norm.zig");

const c = mi.c;
const g = mi.g;

const threads = 256;

pub const Full = @import("contract_muse_glimmer_vision_attn.zig").Full;

// --- tf_mgv_merge: y[o, 4 ch + q] = x[src[4 o + q], ch] ------------------------------------------------------------

pub const Merge = struct {
    rig: rig_.Rig,
    f: cuda.Function,
    shape: c.Shape = undefined,
    x: []u16 = &.{},
    src: []u32 = &.{},
    want: []u8 = &.{},
    ins: [2]u64 = @splat(0),
    out: u64 = 0,
    msg: [160]u8 = undefined,

    /// Rows: merged tokens; n: the tower's width; k: the 2 x 2 block's four rows.
    pub fn spec() c.Spec {
        return .{
            .name = "cuda muse_glimmer_vision tf_mgv_merge (2 x 2 channel-major gather)",
            .accum = .none,
            .depth = mi.noSums,
            .out = .bf16,
            .tiles = .{ .{}, .{ .size = threads / 4 }, .{} },
            .served = &.{ .{ .rows = 4096, .n = steps.D, .k = 4 }, .{ .rows = 1025, .n = steps.D, .k = 4 }, .{ .rows = 256, .n = steps.D, .k = 4 }, .{ .rows = 12, .n = steps.D, .k = 4 }, .{ .rows = 1, .n = steps.D, .k = 4 } },
        };
    }

    pub fn deinit(t: *Merge) void {
        t.free();
        t.rig.deinit();
    }
    fn free(t: *Merge) void {
        const a = t.rig.gpu.gpa;
        a.free(t.x);
        a.free(t.src);
        a.free(t.want);
        t.x = &.{};
        t.src = &.{};
        t.want = &.{};
    }
    pub fn kernel(t: *Merge) g.Kernel {
        return .{ .spec = spec(), .ctx = t, .vt = &vt };
    }
    const vt = g.hooks(Merge);

    pub fn prepare(t: *Merge, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.n == 0 or shape.k != 4) return false;
        t.rig.reset();
        t.free();
        t.shape = shape;
        const a = t.rig.gpu.gpa;
        const rows = 4 * shape.rows;
        t.x = try a.alloc(u16, rows * shape.n);
        t.src = try a.alloc(u32, rows);
        t.want = try a.alloc(u8, t.count() * 2);
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        // finite words that differ from row to row and channel to channel, so a wrong source reads other bits
        for (t.x, 0..) |*v, i| {
            const h: u64 = @as(u64, i) *% 0x9e3779b97f4a7c15;
            const mag: u16 = @intCast(h >> 49);
            v.* = (if (mag >= 0x7f80) mag - 0x80 else mag) | @as(u16, @intCast(h >> 48 & 1)) << 15;
        }
        for (t.src, 0..) |*s, i| s.* = @intCast(i);
        rng.shuffle(u32, t.src);
        if (fill == .nonfinite) {
            t.x[3] = mi.nan16;
            t.x[shape.n + 1] = 0x7fa1; // a quiet NaN with its own payload
            t.x[(rows - 1) * shape.n] = mi.inf16;
            t.x[rows / 2 * shape.n + shape.n - 1] = mi.ninf16;
        }
        for (0..shape.rows) |o| for (0..shape.n) |ch| for (0..4) |q| {
            const v = t.x[t.src[4 * o + q] * shape.n + ch];
            std.mem.writeInt(u16, t.want[2 * (o * 4 * shape.n + ch * 4 + q) ..][0..2], v, .little);
        };
        t.ins[0] = try mi.input(&t.rig, t.x);
        t.ins[1] = try mi.input(&t.rig, t.src);
        t.out = try t.rig.output(t.count() * 2);
        return true;
    }

    pub fn run(t: *Merge) !void {
        var a: cuda.Args = .{};
        for ([_]u64{ t.ins[0], t.ins[1], t.out }) |p| a.add(p);
        a.add(@as(i32, @intCast(t.shape.n)));
        try cuda.launch.launch(t.f, .{ .grid = .{ .x = @intCast(t.shape.rows) }, .block = .{ .x = threads } }, t.rig.s, &a);
        try t.rig.s.synchronize();
    }

    pub fn count(t: *Merge) usize {
        return t.shape.rows * 4 * t.shape.n;
    }

    pub fn reference(t: *Merge, want: []f64, mag: []f64) !void {
        for (want, mag, 0..) |*w, *m, i| {
            w.* = c.read(.bf16, t.want, i);
            m.* = if (std.math.isFinite(w.*)) @abs(w.*) else 0;
        }
    }

    /// Every output word equals its source word, NaN payloads included; gate 1 needs a planted value to reach one.
    pub fn check(t: *Merge, gate: g.Gate) !?[]const u8 {
        const got = try t.rig.outputBytes();
        if (std.mem.indexOfDiff(u8, got, t.want)) |at| return try std.fmt.bufPrint(&t.msg, "byte {d} of {d} differs from the host gather", .{ at, got.len });
        if (gate != .nonfinite) return null;
        var planted: usize = 0;
        for (0..t.count()) |i| planted += @intFromBool(c.classOf(c.read(.bf16, got, i)) != .finite);
        if (planted == 0 or planted == t.count()) return "the planted values reach no output or every one: no proof";
        return null;
    }
};

/// The tower's kernels and its attention, on the heap: the gates hold pointers to them.
pub const Set = struct {
    gpa: std.mem.Allocator,
    mod: cuda.Module,
    att: cuda.vit.Attention,
    pos: steps.PosAdd = undefined,
    rope: steps.Rope = undefined,
    residual: steps.Residual = undefined,
    norms: [2]norm.LayerNorm = undefined,
    merge: Merge = undefined,
    full: Full = undefined,

    /// The set, its kernels appended to `list`.
    pub fn init(gpu: check_.Gpu, s: cuda.Stream, a: std.mem.Allocator, list: *std.ArrayList(g.Kernel)) !*Set {
        const set = try gpu.gpa.create(Set);
        errdefer gpu.gpa.destroy(set);
        var mod = try cuda.Module.load(gpu.d, cuda.kernels.muse_glimmer_vision);
        errdefer mod.unload();
        set.* = .{ .gpa = gpu.gpa, .mod = mod, .att = try cuda.vit.Attention.load(gpu.d) };
        errdefer set.att.unload();
        const rig: rig_.Rig = .{ .gpu = gpu, .s = s };
        const ends: mi.Ends = .{ .a = gpu.gpa };
        set.pos = .{ .rig = rig, .f = try mod.function("tf_mgv_pos_add"), .ends = ends };
        set.rope = .{ .rig = rig, .f = try mod.function("tf_mgv_rope"), .ends = ends };
        set.merge = .{ .rig = rig, .f = try mod.function("tf_mgv_merge") };
        set.residual = .{ .rig = rig, .f = try mod.function("tf_mgv_residual"), .ends = ends };
        set.norms[0] = .{ .rig = rig, .f = try mod.function("tf_mgv_layer_norm_f32"), .to_f32 = false };
        set.norms[1] = .{ .rig = rig, .f = try mod.function("tf_mgv_layer_norm_to_f32"), .to_f32 = true };
        set.full = Full.init(rig, &set.att);
        try list.append(a, set.pos.kernel());
        try list.append(a, set.rope.kernel());
        try list.append(a, set.merge.kernel());
        try list.append(a, set.residual.kernel());
        for (&set.norms) |*x| try list.append(a, x.kernel());
        try list.append(a, set.full.kernel());
        return set;
    }

    pub fn deinit(set: *Set) void {
        set.pos.deinit();
        set.rope.deinit();
        set.merge.deinit();
        set.residual.deinit();
        for (&set.norms) |*x| x.deinit();
        set.full.deinit();
        set.att.unload();
        set.mod.unload();
        set.gpa.destroy(set);
    }
};
