//! Muse Glimmer 1.5 global NoPE i8_wht CUDA attention kernels under the contract (Gates 1-4 + red controls).
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const check = @import("check.zig");
const rig_ = @import("contract_rig.zig");
const ref = @import("contract_muse_glimmer_kv8_ref.zig");
const fp8_set = @import("contract_muse_glimmer_kv8_fp8.zig");

const c = core.contract.spec;
const g = core.contract.gates;

const head_dim = ref.head_dim;
const q_heads = ref.q_heads;
const kv_heads = ref.kv_heads;
const q_width = ref.q_width;
const kv_width = ref.kv_width;
const page_tokens = ref.page_tokens;
const gate_ld = ref.gate_ld;
const attn_scale = ref.attn_scale;
const pattn_smem = ref.pattn_smem;
const layer_page_bytes = ref.layer_page_bytes;

/// Contract case for `tf_mg_pattn_gqa_128_i8_wht` and `tf_mg_pattn_gqa_128_i8_wht_gate` vs FP64 reference.
pub const PattnI8Wht = struct {
    rig: rig_.Rig,
    fn_k: cuda.Function,
    gated: bool,
    control: bool = false,
    arena: ?std.heap.ArenaAllocator = null,
    shape: c.Shape = undefined,
    fill: g.Fill = .random,
    q: []u16 = &.{},
    gate: []u16 = &.{},
    kc: []i8 = &.{},
    vc: []i8 = &.{},
    ks: []f32 = &.{},
    vs: []f32 = &.{},
    dev: [5]u64 = @splat(0),

    const vt = g.hooks(PattnI8Wht);
    const served = [_]c.Shape{
        .{ .rows = 16, .n = q_heads, .k = 0 },
        .{ .rows = 65, .n = q_heads, .k = 513 },
    };

    pub fn kernel(self: *PattnI8Wht) g.Kernel {
        const nm = if (self.gated)
            (if (self.control) "control: muse_glimmer_kv8 tf_mg_pattn_gqa_128_i8_wht_gate wrong scale" else "cuda muse_glimmer_kv8 tf_mg_pattn_gqa_128_i8_wht_gate")
        else
            (if (self.control) "control: muse_glimmer_kv8 tf_mg_pattn_gqa_128_i8_wht wrong scale" else "cuda muse_glimmer_kv8 tf_mg_pattn_gqa_128_i8_wht");
        return .{
            .spec = .{
                .name = nm,
                .accum = .f32,
                .depth = ref.attnDepth,
                .ops = 16,
                .out = .bf16,
                .tiles = .{ .{ .size = 16 }, .{}, .{ .size = 64 } },
                .served = &served,
            },
            .ctx = self,
            .vt = &vt,
            .control = if (self.control) .shapes else null,
        };
    }

    pub fn deinit(self: *PattnI8Wht) void {
        if (self.arena) |*a| a.deinit();
        self.rig.deinit();
    }

    pub fn count(self: *const PattnI8Wht) usize {
        return self.shape.rows * q_width;
    }

    pub fn prepare(self: *PattnI8Wht, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.rows > 129 or shape.n != q_heads or shape.k + shape.rows > 1536) return false;
        self.rig.reset();
        if (self.arena) |*a| a.deinit();
        self.arena = .init(self.rig.gpu.gpa);
        const a = self.arena.?.allocator();
        self.shape = shape;
        self.fill = fill;
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const rows = shape.rows;
        const total = shape.k + rows;
        self.q = try a.alloc(u16, rows * q_width);
        self.gate = try a.alloc(u16, rows * gate_ld);
        self.kc = try a.alloc(i8, total * kv_width);
        self.vc = try a.alloc(i8, total * kv_width);
        self.ks = try a.alloc(f32, total * kv_heads);
        self.vs = try a.alloc(f32, total * kv_heads);
        if (fill == .stress) {
            @memset(self.q, 0);
            @memset(self.gate, 0);
            ref.fillStressKv(.int8, shape.k + 1, self.kc, self.vc, self.ks, self.vs);
        } else {
            for (self.q) |*x| x.* = c.toBf16(rng.floatNorm(f32) * 0.5);
            for (self.gate) |*x| x.* = c.toBf16(rng.floatNorm(f32) * 1.2);
            for (self.kc) |*x| x.* = @intCast(rng.intRangeAtMost(i32, -127, 127));
            for (self.vc) |*x| x.* = @intCast(rng.intRangeAtMost(i32, -127, 127));
            for (self.ks) |*x| x.* = 0.005 + rng.float(f32) * 0.02;
            for (self.vs) |*x| x.* = 0.005 + rng.float(f32) * 0.02;
        }
        if (fill == .nonfinite) {
            self.q[0] = c.toBf16(std.math.nan(f32));
            if (rows >= 2) {
                self.ks[(shape.k + 1) * kv_heads + 1] = std.math.nan(f32);
                self.vs[(shape.k + 1) * kv_heads + 0] = std.math.inf(f32);
            }
        }
        const np = (total + page_tokens - 1) / page_tokens;
        const pt = try a.alloc(i32, np);
        for (pt, 0..) |*v, i| v.* = @intCast(np - 1 - i);
        const arena_bytes = try a.alloc(u8, np * layer_page_bytes);
        @memset(arena_bytes, 0);
        const cb = page_tokens * kv_width;
        const sb = page_tokens * kv_heads * 4;
        for (0..total) |pos| {
            const pg: usize = @intCast(pt[pos / page_tokens]);
            const into = pos % page_tokens;
            const pbase = pg * layer_page_bytes;
            @memcpy(arena_bytes[pbase + into * kv_width ..][0..kv_width], std.mem.sliceAsBytes(self.kc[pos * kv_width ..][0..kv_width]));
            @memcpy(arena_bytes[pbase + cb + into * kv_width ..][0..kv_width], std.mem.sliceAsBytes(self.vc[pos * kv_width ..][0..kv_width]));
            @memcpy(arena_bytes[pbase + 2 * cb + into * kv_heads * 4 ..][0 .. kv_heads * 4], std.mem.sliceAsBytes(self.ks[pos * kv_heads ..][0..kv_heads]));
            @memcpy(arena_bytes[pbase + 2 * cb + sb + into * kv_heads * 4 ..][0 .. kv_heads * 4], std.mem.sliceAsBytes(self.vs[pos * kv_heads ..][0..kv_heads]));
        }
        self.dev[0] = try self.rig.input(std.mem.sliceAsBytes(self.q));
        self.dev[1] = try self.rig.input(arena_bytes);
        self.dev[2] = try self.rig.input(std.mem.sliceAsBytes(self.gate));
        self.dev[3] = try self.rig.input(std.mem.sliceAsBytes(pt));
        self.dev[4] = try self.rig.output(rows * q_width * 2);
        return true;
    }

    pub fn run(self: *PattnI8Wht) !void {
        const cb = page_tokens * kv_width;
        const sb = page_tokens * kv_heads * 4;
        const sc: f32 = if (self.control) -attn_scale else attn_scale;
        var a: cuda.Args = .{};
        for ([_]u64{ self.dev[0], self.dev[1], self.dev[1] + cb, self.dev[1] + 2 * cb, self.dev[1] + 2 * cb + sb }) |v| a.add(v);
        if (self.gated) {
            a.add(self.dev[2]);
            a.add(@as(c_int, @intCast(gate_ld)));
        }
        a.add(self.dev[4]);
        for ([_]usize{ self.shape.k, self.shape.rows, q_heads, kv_heads, q_heads / kv_heads }) |v| a.add(@as(c_int, @intCast(v)));
        a.add(sc);
        a.add(self.dev[3]);
        a.add(@as(i64, @intCast(layer_page_bytes)));
        const cfg: cuda.launch.Config = .{
            .grid = .{ .x = @intCast((self.shape.rows + 15) / 16), .y = kv_heads * (q_heads / kv_heads / 4), .z = 1 },
            .block = .{ .x = 128 },
            .shared = pattn_smem,
        };
        try cuda.launch.launch(self.fn_k, cfg, self.rig.s, &a);
        try self.rig.s.synchronize();
    }

    pub fn reference(self: *PattnI8Wht, want: []f64, mag: []f64) !void {
        for (0..self.shape.rows) |r| {
            const gr: ?[]const u16 = if (self.gated) self.gate[r * gate_ld ..][0..q_width] else null;
            ref.refAttnRow(.int8, self.q[r * q_width ..][0..q_width], self.kc, self.vc, self.ks, self.vs, gr, self.shape.k + r + 1, want[r * q_width ..][0..q_width], mag[r * q_width ..][0..q_width]);
        }
    }

    pub fn bounds(self: *PattnI8Wht, want: []const f64, mag: []const f64, allow: []f64) !void {
        if (self.fill == .stress) return;
        for (want, mag, allow) |w, m, *l| l.* = @max(l.*, m * 0x1p-7 + @abs(w) * 0x1p-8 + 1e-6);
    }

    pub fn simulate(self: *PattnI8Wht, acc: c.Accum, order: g.Order, out: []f64) !void {
        for (0..self.shape.rows) |r| {
            const gr: ?[]const u16 = if (self.gated) self.gate[r * gate_ld ..][0..q_width] else null;
            ref.simAttnRow(.int8, self.vc, self.vs, gr, self.shape.k + r + 1, acc, order, out[r * q_width ..][0..q_width]);
        }
    }
};

/// Contract case for decode split-K `tf_mg_attn_chunk_segs_i8` + `tf_mg_attn_merge_segs_wht` vs FP64.
pub const DecodeI8Wht = struct {
    rig: rig_.Rig,
    chunk_fn: cuda.Function,
    merge_fn: cuda.Function,
    control: bool = false,
    arena: ?std.heap.ArenaAllocator = null,
    shape: c.Shape = undefined,
    fill: g.Fill = .random,
    q: []u16 = &.{},
    kc: []i8 = &.{},
    vc: []i8 = &.{},
    ks: []f32 = &.{},
    vs: []f32 = &.{},
    dev: [8]u64 = @splat(0),
    nch: usize = 0,

    const vt = g.hooks(DecodeI8Wht);
    const served = [_]c.Shape{
        .{ .rows = 1, .n = q_heads, .k = 128 },
        .{ .rows = 16, .n = q_heads, .k = 600 },
    };

    pub fn kernel(self: *DecodeI8Wht) g.Kernel {
        return .{
            .spec = .{
                .name = if (self.control) "control: muse_glimmer_kv8 decode i8_wht wrong scale" else "cuda muse_glimmer_kv8 tf_mg_attn_chunk_segs_i8 + tf_mg_attn_merge_segs_wht",
                .accum = .f32,
                .depth = ref.attnDepth,
                .ops = 16,
                .out = .bf16,
                .tiles = .{ .{ .size = 1 }, .{}, .{ .size = 512 } },
                .served = &served,
            },
            .ctx = self,
            .vt = &vt,
            .control = if (self.control) .shapes else null,
        };
    }

    pub fn deinit(self: *DecodeI8Wht) void {
        if (self.arena) |*a| a.deinit();
        self.rig.deinit();
    }

    pub fn count(self: *const DecodeI8Wht) usize {
        return self.shape.rows * q_width;
    }

    pub fn prepare(self: *DecodeI8Wht, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.rows > 16 or shape.n != q_heads or shape.k + shape.rows > 1536) return false;
        self.rig.reset();
        if (self.arena) |*a| a.deinit();
        self.arena = .init(self.rig.gpu.gpa);
        const a = self.arena.?.allocator();
        self.shape = shape;
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const rows = shape.rows;
        const total = shape.k + rows;
        self.q = try a.alloc(u16, rows * q_width);
        self.kc = try a.alloc(i8, total * kv_width);
        self.vc = try a.alloc(i8, total * kv_width);
        self.ks = try a.alloc(f32, total * kv_heads);
        self.vs = try a.alloc(f32, total * kv_heads);
        if (fill == .stress) {
            @memset(self.q, 0);
            ref.fillStressKv(.exact, shape.k + 1, self.kc, self.vc, self.ks, self.vs);
        } else {
            for (self.q) |*x| x.* = c.toBf16(rng.floatNorm(f32) * 0.5);
            for (self.kc) |*x| x.* = @intCast(rng.intRangeAtMost(i32, -127, 127));
            for (self.vc) |*x| x.* = @intCast(rng.intRangeAtMost(i32, -127, 127));
            for (self.ks) |*x| x.* = 0.005 + rng.float(f32) * 0.02;
            for (self.vs) |*x| x.* = 0.005 + rng.float(f32) * 0.02;
        }
        if (fill == .nonfinite) {
            self.ks[0] = std.math.nan(f32);
            if (total > 1) self.vs[(total - 1) * kv_heads + 1] = std.math.inf(f32);
        }
        self.nch = (total + page_tokens - 1) / page_tokens;
        const pt = try a.alloc(i32, self.nch);
        for (pt, 0..) |*v, i| v.* = @intCast(self.nch - 1 - i);
        const arena_bytes = try a.alloc(u8, self.nch * layer_page_bytes);
        @memset(arena_bytes, 0);
        const cb = page_tokens * kv_width;
        const sb = page_tokens * kv_heads * 4;
        for (0..total) |pos| {
            const pg: usize = @intCast(pt[pos / page_tokens]);
            const into = pos % page_tokens;
            const pbase = pg * layer_page_bytes;
            @memcpy(arena_bytes[pbase + into * kv_width ..][0..kv_width], std.mem.sliceAsBytes(self.kc[pos * kv_width ..][0..kv_width]));
            @memcpy(arena_bytes[pbase + cb + into * kv_width ..][0..kv_width], std.mem.sliceAsBytes(self.vc[pos * kv_width ..][0..kv_width]));
            @memcpy(arena_bytes[pbase + 2 * cb + into * kv_heads * 4 ..][0 .. kv_heads * 4], std.mem.sliceAsBytes(self.ks[pos * kv_heads ..][0..kv_heads]));
            @memcpy(arena_bytes[pbase + 2 * cb + sb + into * kv_heads * 4 ..][0 .. kv_heads * 4], std.mem.sliceAsBytes(self.vs[pos * kv_heads ..][0..kv_heads]));
        }
        const meta = [1]i32{@intCast(shape.k)};
        const parts = rows * self.nch * q_heads;
        self.dev[0] = try self.rig.input(std.mem.sliceAsBytes(self.q));
        self.dev[1] = try self.rig.input(arena_bytes);
        self.dev[2] = try self.rig.input(std.mem.sliceAsBytes(pt));
        self.dev[3] = try self.rig.input(std.mem.sliceAsBytes(&meta));
        self.dev[4] = try self.rig.scratch(parts * head_dim * 4);
        self.dev[5] = try self.rig.scratch(parts * 4);
        self.dev[6] = try self.rig.scratch(parts * 4);
        self.dev[7] = try self.rig.output(rows * q_width * 2);
        return true;
    }

    pub fn run(self: *DecodeI8Wht) !void {
        const cb = page_tokens * kv_width;
        const sb = page_tokens * kv_heads * 4;
        var sg = std.mem.zeroes(ref.AttnSegsI8);
        sg.kc[0] = self.dev[1];
        sg.vc[0] = self.dev[1] + cb;
        sg.ks[0] = self.dev[1] + 2 * cb;
        sg.vs[0] = self.dev[1] + 2 * cb + sb;
        sg.meta[0] = self.dev[3];
        sg.pt[0] = self.dev[2];
        sg.ps = @intCast(layer_page_bytes);
        sg.row0[0] = 0;
        sg.n = 1;
        const sc: f32 = if (self.control) -attn_scale else attn_scale;
        var a: cuda.Args = .{};
        a.add(sg);
        for ([_]u64{ self.dev[0], self.dev[4], self.dev[5], self.dev[6] }) |v| a.add(v);
        for ([_]usize{ q_width, q_heads, kv_heads, q_heads / kv_heads, page_tokens, self.nch }) |v| a.add(@as(c_int, @intCast(v)));
        a.add(sc);
        try cuda.launch.launch(self.chunk_fn, .{ .grid = .{ .x = @intCast(self.shape.rows), .y = kv_heads, .z = @intCast(@min(self.nch, 64)) }, .block = .{ .x = 256 } }, self.rig.s, &a);
        var b: cuda.Args = .{};
        b.add(sg);
        for ([_]u64{ self.dev[4], self.dev[5], self.dev[6], self.dev[7] }) |v| b.add(v);
        for ([_]usize{ q_heads, kv_heads, q_heads / kv_heads, page_tokens, self.nch }) |v| b.add(@as(c_int, @intCast(v)));
        try cuda.launch.launch(self.merge_fn, .{ .grid = .{ .x = @intCast(self.shape.rows), .y = kv_heads, .z = 1 }, .block = .{ .x = 256 } }, self.rig.s, &b);
        try self.rig.s.synchronize();
    }

    pub fn reference(self: *DecodeI8Wht, want: []f64, mag: []f64) !void {
        for (0..self.shape.rows) |r| {
            ref.refAttnRow(.exact, self.q[r * q_width ..][0..q_width], self.kc, self.vc, self.ks, self.vs, null, self.shape.k + r + 1, want[r * q_width ..][0..q_width], mag[r * q_width ..][0..q_width]);
        }
    }

    pub fn simulate(self: *DecodeI8Wht, acc: c.Accum, order: g.Order, out: []f64) !void {
        for (0..self.shape.rows) |r| {
            ref.simAttnRow(.exact, self.vc, self.vs, null, self.shape.k + r + 1, acc, order, out[r * q_width ..][0..q_width]);
        }
    }
};

pub const Set = struct {
    mod: ?cuda.Module = null,
    qk: [2]ref.QkKvCase = undefined,
    pattn: [4]PattnI8Wht = undefined,
    dec: [2]DecodeI8Wht = undefined,
    fp8: fp8_set.Set = .{},
    used: bool = false,

    pub fn add(self: *Set, gpu: check.Gpu, s: cuda.Stream, kernels: *std.ArrayList(g.Kernel)) !void {
        self.mod = try cuda.Module.load(gpu.d, cuda.kernels.muse_glimmer_kv8);
        const qk_fn = try self.mod.?.function("tf_mg_qk_kv_i8_wht");
        const pattn_fn = try self.mod.?.function("tf_mg_pattn_gqa_128_i8_wht");
        try pattn_fn.allowDynamicShared(pattn_smem);
        const pattn_g_fn = try self.mod.?.function("tf_mg_pattn_gqa_128_i8_wht_gate");
        try pattn_g_fn.allowDynamicShared(pattn_smem);
        const chunk_fn = try self.mod.?.function("tf_mg_attn_chunk_segs_i8");
        const merge_fn = try self.mod.?.function("tf_mg_attn_merge_segs_wht");
        for (&self.qk, 0..) |*x, i| {
            x.* = .{ .rig = .{ .gpu = gpu, .s = s }, .fn_k = qk_fn, .control = i == 1 };
            try kernels.append(gpu.gpa, x.kernel());
        }
        const pcfgs = [4]struct { cuda.Function, bool, bool }{
            .{ pattn_fn, false, false },
            .{ pattn_fn, false, true },
            .{ pattn_g_fn, true, false },
            .{ pattn_g_fn, true, true },
        };
        for (&self.pattn, pcfgs) |*x, cfg| {
            x.* = .{ .rig = .{ .gpu = gpu, .s = s }, .fn_k = cfg[0], .gated = cfg[1], .control = cfg[2] };
            try kernels.append(gpu.gpa, x.kernel());
        }
        for (&self.dec, 0..) |*x, i| {
            x.* = .{ .rig = .{ .gpu = gpu, .s = s }, .chunk_fn = chunk_fn, .merge_fn = merge_fn, .control = i == 1 };
            try kernels.append(gpu.gpa, x.kernel());
        }
        try self.fp8.add(gpu, s, self.mod.?, merge_fn, kernels);
        self.used = true;
    }

    pub fn deinit(self: *Set) void {
        if (self.used) {
            self.fp8.deinit();
            for (&self.qk) |*x| x.deinit();
            for (&self.pattn) |*x| x.deinit();
            for (&self.dec) |*x| x.deinit();
        }
        if (self.mod) |*m| m.unload();
    }
};
