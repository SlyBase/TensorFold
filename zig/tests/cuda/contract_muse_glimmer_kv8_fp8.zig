//! Muse Glimmer 1.5 global NoPE fp8_wht CUDA attention kernels under the contract (Gates 1-4 + red controls, sm_89+).
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const check = @import("check.zig");
const rig_ = @import("contract_rig.zig");
const ref = @import("contract_muse_glimmer_kv8_ref.zig");
const fp8_ref = @import("contract_muse_glimmer_kv8_fp8_ref.zig");

const c = core.contract.spec;
const g = core.contract.gates;

const head_dim = fp8_ref.head_dim;
const q_heads = fp8_ref.q_heads;
const kv_heads = fp8_ref.kv_heads;
const q_width = fp8_ref.q_width;
const kv_width = fp8_ref.kv_width;
const page_tokens = fp8_ref.page_tokens;
const gate_ld = fp8_ref.gate_ld;
const attn_scale = fp8_ref.attn_scale;
const pattn_fp8_smem = fp8_ref.pattn_fp8_smem;
const fp8_layer_page_bytes = fp8_ref.fp8_layer_page_bytes;

/// Contract case for `tf_mg_pattn_gqa_128_fp8_wht` and `tf_mg_pattn_gqa_128_fp8_wht_gate` vs FP64 reference.
pub const PattnFp8Wht = struct {
    rig: rig_.Rig,
    fn_k: cuda.Function,
    gated: bool,
    control: bool = false,
    arena: ?std.heap.ArenaAllocator = null,
    shape: c.Shape = undefined,
    fill: g.Fill = .random,
    q: []u16 = &.{},
    gate: []u16 = &.{},
    kc: []u8 = &.{},
    vc: []u8 = &.{},
    dev: [5]u64 = @splat(0),

    const vt = g.hooks(PattnFp8Wht);
    const served = [_]c.Shape{
        .{ .rows = 32, .n = q_heads, .k = 0 },
        .{ .rows = 65, .n = q_heads, .k = 513 },
    };

    pub fn kernel(self: *PattnFp8Wht) g.Kernel {
        const nm = if (self.gated)
            (if (self.control) "control: muse_glimmer_kv8 tf_mg_pattn_gqa_128_fp8_wht_gate wrong scale" else "cuda muse_glimmer_kv8 tf_mg_pattn_gqa_128_fp8_wht_gate")
        else
            (if (self.control) "control: muse_glimmer_kv8 tf_mg_pattn_gqa_128_fp8_wht wrong scale" else "cuda muse_glimmer_kv8 tf_mg_pattn_gqa_128_fp8_wht");
        return .{
            .spec = .{
                .name = nm,
                .accum = .f32,
                .depth = ref.attnDepth,
                .ops = 16,
                .out = .bf16,
                .tiles = .{ .{ .size = 32 }, .{}, .{ .size = 128 } },
                .served = &served,
            },
            .ctx = self,
            .vt = &vt,
            .control = if (self.control) .shapes else null,
        };
    }

    pub fn deinit(self: *PattnFp8Wht) void {
        if (self.arena) |*a| a.deinit();
        self.rig.deinit();
    }

    pub fn count(self: *const PattnFp8Wht) usize {
        return self.shape.rows * q_width;
    }

    pub fn prepare(self: *PattnFp8Wht, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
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
        self.kc = try a.alloc(u8, total * kv_width);
        self.vc = try a.alloc(u8, total * kv_width);
        if (fill == .stress) {
            @memset(self.q, 0);
            @memset(self.gate, 0);
            fp8_ref.fillStressFp8(shape.k + 1, self.kc, self.vc);
        } else {
            for (self.q) |*x| x.* = c.toBf16(rng.floatNorm(f32) * 0.7);
            for (self.gate) |*x| x.* = c.toBf16(rng.floatNorm(f32) * 1.2);
            for (self.kc) |*x| x.* = fp8_ref.packE4m3(rng.floatNorm(f32) * 0.7);
            for (self.vc) |*x| x.* = fp8_ref.packE4m3(rng.floatNorm(f32) * 0.7);
        }
        if (fill == .nonfinite) {
            self.q[0] = c.toBf16(std.math.nan(f32));
            if (rows >= 2) {
                self.kc[((shape.k + 1) * kv_heads + 1) * head_dim] = 0x7f;
                self.vc[((shape.k + 1) * kv_heads + 0) * head_dim] = 0x7f;
            }
        }
        const np = (total + page_tokens - 1) / page_tokens;
        const pt = try a.alloc(i32, np);
        for (pt, 0..) |*v, i| v.* = @intCast(np - 1 - i);
        const arena_bytes = try a.alloc(u8, np * fp8_layer_page_bytes);
        @memset(arena_bytes, 0);
        const cb = page_tokens * kv_width;
        for (0..total) |pos| {
            const pg: usize = @intCast(pt[pos / page_tokens]);
            const into = pos % page_tokens;
            const pbase = pg * fp8_layer_page_bytes;
            @memcpy(arena_bytes[pbase + into * kv_width ..][0..kv_width], self.kc[pos * kv_width ..][0..kv_width]);
            @memcpy(arena_bytes[pbase + cb + into * kv_width ..][0..kv_width], self.vc[pos * kv_width ..][0..kv_width]);
        }
        self.dev[0] = try self.rig.input(std.mem.sliceAsBytes(self.q));
        self.dev[1] = try self.rig.input(arena_bytes);
        self.dev[2] = try self.rig.input(std.mem.sliceAsBytes(self.gate));
        self.dev[3] = try self.rig.input(std.mem.sliceAsBytes(pt));
        self.dev[4] = try self.rig.output(rows * q_width * 2);
        return true;
    }

    pub fn run(self: *PattnFp8Wht) !void {
        const cb = page_tokens * kv_width;
        const sc: f32 = if (self.control) -attn_scale else attn_scale;
        var a: cuda.Args = .{};
        for ([_]u64{ self.dev[0], self.dev[1], self.dev[1] + cb }) |v| a.add(v);
        if (self.gated) {
            a.add(self.dev[2]);
            a.add(@as(c_int, @intCast(gate_ld)));
        }
        a.add(self.dev[4]);
        for ([_]usize{ self.shape.k, self.shape.rows, q_heads, kv_heads, q_heads / kv_heads }) |v| a.add(@as(c_int, @intCast(v)));
        a.add(sc);
        a.add(self.dev[3]);
        a.add(@as(i64, @intCast(fp8_layer_page_bytes)));
        const cfg: cuda.launch.Config = .{
            .grid = .{ .x = @intCast((self.shape.rows + 31) / 32), .y = kv_heads * (q_heads / kv_heads / 4), .z = 1 },
            .block = .{ .x = 256 },
            .shared = pattn_fp8_smem,
        };
        try cuda.launch.launch(self.fn_k, cfg, self.rig.s, &a);
        try self.rig.s.synchronize();
    }

    pub fn reference(self: *PattnFp8Wht, want: []f64, mag: []f64) !void {
        for (0..self.shape.rows) |r| {
            const gr: ?[]const u16 = if (self.gated) self.gate[r * gate_ld ..][0..q_width] else null;
            fp8_ref.refAttnRowFp8(true, self.q[r * q_width ..][0..q_width], self.kc, self.vc, gr, self.shape.k + r + 1, want[r * q_width ..][0..q_width], mag[r * q_width ..][0..q_width]);
        }
    }

    pub fn bounds(self: *PattnFp8Wht, want: []const f64, mag: []const f64, allow: []f64) !void {
        if (self.fill == .stress) return;
        for (want, mag, allow) |w, m, *l| l.* = @max(l.*, m * 0x1p-6 + @abs(w) * 0x1p-7 + 1e-5);
    }

    pub fn simulate(self: *PattnFp8Wht, acc: c.Accum, order: g.Order, out: []f64) !void {
        for (0..self.shape.rows) |r| {
            const gr: ?[]const u16 = if (self.gated) self.gate[r * gate_ld ..][0..q_width] else null;
            fp8_ref.simAttnRowFp8(self.vc, gr, self.shape.k + r + 1, acc, order, out[r * q_width ..][0..q_width]);
        }
    }
};

/// Contract case for decode split-K `tf_mg_attn_chunk_segs_fp8` + `tf_mg_attn_merge_segs_wht` vs FP64.
pub const DecodeFp8Wht = struct {
    rig: rig_.Rig,
    chunk_fn: cuda.Function,
    merge_fn: cuda.Function,
    control: bool = false,
    arena: ?std.heap.ArenaAllocator = null,
    shape: c.Shape = undefined,
    q: []u16 = &.{},
    kc: []u8 = &.{},
    vc: []u8 = &.{},
    dev: [8]u64 = @splat(0),
    nch: usize = 0,

    const vt = g.hooks(DecodeFp8Wht);
    const served = [_]c.Shape{
        .{ .rows = 1, .n = q_heads, .k = 128 },
        .{ .rows = 16, .n = q_heads, .k = 600 },
    };

    pub fn kernel(self: *DecodeFp8Wht) g.Kernel {
        return .{
            .spec = .{
                .name = if (self.control) "control: muse_glimmer_kv8 decode fp8_wht wrong scale" else "cuda muse_glimmer_kv8 tf_mg_attn_chunk_segs_fp8 + tf_mg_attn_merge_segs_wht",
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

    pub fn deinit(self: *DecodeFp8Wht) void {
        if (self.arena) |*a| a.deinit();
        self.rig.deinit();
    }

    pub fn count(self: *const DecodeFp8Wht) usize {
        return self.shape.rows * q_width;
    }

    pub fn prepare(self: *DecodeFp8Wht, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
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
        self.kc = try a.alloc(u8, total * kv_width);
        self.vc = try a.alloc(u8, total * kv_width);
        if (fill == .stress) {
            @memset(self.q, 0);
            fp8_ref.fillStressFp8(shape.k + 1, self.kc, self.vc);
        } else {
            for (self.q) |*x| x.* = c.toBf16(rng.floatNorm(f32) * 0.7);
            for (self.kc) |*x| x.* = fp8_ref.packE4m3(rng.floatNorm(f32) * 0.7);
            for (self.vc) |*x| x.* = fp8_ref.packE4m3(rng.floatNorm(f32) * 0.7);
        }
        if (fill == .nonfinite) {
            self.kc[0] = 0x7f;
            if (total > 1) self.vc[((total - 1) * kv_heads + 1) * head_dim] = 0x7f;
        }
        self.nch = (total + page_tokens - 1) / page_tokens;
        const pt = try a.alloc(i32, self.nch);
        for (pt, 0..) |*v, i| v.* = @intCast(self.nch - 1 - i);
        const arena_bytes = try a.alloc(u8, self.nch * fp8_layer_page_bytes);
        @memset(arena_bytes, 0);
        const cb = page_tokens * kv_width;
        for (0..total) |pos| {
            const pg: usize = @intCast(pt[pos / page_tokens]);
            const into = pos % page_tokens;
            const pbase = pg * fp8_layer_page_bytes;
            @memcpy(arena_bytes[pbase + into * kv_width ..][0..kv_width], self.kc[pos * kv_width ..][0..kv_width]);
            @memcpy(arena_bytes[pbase + cb + into * kv_width ..][0..kv_width], self.vc[pos * kv_width ..][0..kv_width]);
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

    pub fn run(self: *DecodeFp8Wht) !void {
        const cb = page_tokens * kv_width;
        var sg = std.mem.zeroes(ref.AttnSegsI8);
        sg.kc[0] = self.dev[1];
        sg.vc[0] = self.dev[1] + cb;
        sg.meta[0] = self.dev[3];
        sg.pt[0] = self.dev[2];
        sg.ps = @intCast(fp8_layer_page_bytes);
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

    pub fn reference(self: *DecodeFp8Wht, want: []f64, mag: []f64) !void {
        for (0..self.shape.rows) |r| {
            fp8_ref.refAttnRowFp8(false, self.q[r * q_width ..][0..q_width], self.kc, self.vc, null, self.shape.k + r + 1, want[r * q_width ..][0..q_width], mag[r * q_width ..][0..q_width]);
        }
    }

    pub fn simulate(self: *DecodeFp8Wht, acc: c.Accum, order: g.Order, out: []f64) !void {
        for (0..self.shape.rows) |r| {
            fp8_ref.simAttnRowFp8(self.vc, null, self.shape.k + r + 1, acc, order, out[r * q_width ..][0..q_width]);
        }
    }
};

pub const Set = struct {
    qk: [2]fp8_ref.QkKvFp8Case = undefined,
    pattn: [4]PattnFp8Wht = undefined,
    dec: [2]DecodeFp8Wht = undefined,
    used: bool = false,

    pub fn add(self: *Set, gpu: check.Gpu, s: cuda.Stream, mod: cuda.Module, merge_fn: cuda.Function, kernels: *std.ArrayList(g.Kernel)) !void {
        if ((try gpu.ctx.capability()) < 89) return;
        const qk_fn = try mod.function("tf_mg_qk_kv_fp8_wht");
        const pattn_fn = try mod.function("tf_mg_pattn_gqa_128_fp8_wht");
        try pattn_fn.allowDynamicShared(pattn_fp8_smem);
        const pattn_g_fn = try mod.function("tf_mg_pattn_gqa_128_fp8_wht_gate");
        try pattn_g_fn.allowDynamicShared(pattn_fp8_smem);
        const chunk_fn = try mod.function("tf_mg_attn_chunk_segs_fp8");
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
        self.used = true;
    }

    pub fn deinit(self: *Set) void {
        if (self.used) {
            for (&self.qk) |*x| x.deinit();
            for (&self.pattn) |*x| x.deinit();
            for (&self.dec) |*x| x.deinit();
        }
    }
};
