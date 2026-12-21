//! Muse Glimmer 1.5 prefill fusions: fragment-order Pair2, 1-pass SwiGLU->quant, fused gated attn + red controls.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const check = @import("check.zig");
const rig_ = @import("contract_rig.zig");
const quant = @import("contract_muse_glimmer_quant.zig");

const c = core.contract.spec;
const g = core.contract.gates;
const bm = quant.bm;
const smem2: u32 = 41520;
const threads2: u32 = 288;
const pattn_smem: u32 = 2 * 64 * 128 * 2;
const head_dim: usize = 128;
const q_heads: usize = 32;
const kv_heads: usize = 2;
const q_width: usize = q_heads * head_dim;
const kv_width: usize = kv_heads * head_dim;
const gate_ld: usize = 2 * q_width;
const page_tokens: usize = 512;
const win_size: usize = 2048;
const ring_size: usize = 6144;
const attn_scale: f32 = 1.0 / @sqrt(@as(f32, head_dim));

fn noSums(_: c.Shape) usize {
    return 0;
}

fn uploadRows(rig: *rig_.Rig, rng: std.Random, shape: c.Shape, nonfin: bool, out: *[3]u64) !void {
    const a = rig.gpu.gpa;
    const pk = 2 * shape.k;
    const p = quant.padRows(shape.rows);
    const xc = try a.alloc(u8, p * pk / 2);
    defer a.free(xc);
    const xs = try a.alloc(u8, p * pk / 16);
    defer a.free(xs);
    @memset(xc, 0);
    @memset(xs, 0);
    rng.bytes(xc[0 .. shape.rows * pk / 2]);
    for (xs[0 .. shape.rows * pk / 16]) |*v| v.* = 0x20 + rng.uintLessThan(u8, 0x28);
    const inv = try a.alloc(f32, shape.rows);
    defer a.free(inv);
    for (inv) |*v| v.* = 0.5 + rng.float(f32) * 1.5;
    if (nonfin and shape.rows >= 3) {
        inv[0] = std.math.nan(f32);
        inv[1] = std.math.inf(f32);
        inv[2] = -std.math.inf(f32);
    }
    out.* = .{ try rig.input(xc), try rig.input(xs), try rig.input(std.mem.sliceAsBytes(inv)) };
}

/// Bit-exact: fragment-order `gemm2_swiglu_amax` + 1-pass `quant_row2_amax` vs lane-packed + 2-pass.
pub const AmaxFuse = struct {
    rig: rig_.Rig,
    frag_swiglu_amax: cuda.Function,
    quant2_amax: cuda.Function,
    base_swiglu: cuda.Function,
    base_quant2: cuda.Function,
    pack: *const cuda.modelopt.Packer,
    control: bool = false,
    shape: c.Shape = undefined,
    alpha: [2]f32 = .{ 0.015, 0.02 },
    // xc, xs, inv, fw0, fs0, fw1, fs1, bw0, bs0, bw1, bs1, row_amax
    dev: [12]u64 = @splat(0),
    out_dev: [4]u64 = @splat(0), // y, codes, scales, inv
    base_dev: [4]u64 = @splat(0),
    want: std.ArrayList(u8) = .empty,
    msg: [240]u8 = undefined,

    const vt = g.hooks(AmaxFuse);
    const served = [_]c.Shape{
        .{ .rows = 129, .n = 19968, .k = 6656 },
        .{ .rows = 300, .n = 19968, .k = 6656 },
    };

    pub fn kernel(self: *AmaxFuse) g.Kernel {
        return .{
            .spec = .{
                .name = if (self.control) "control: muse_glimmer tf_mg4_gemm2_swiglu_amax told one row fewer" else "cuda muse_glimmer tf_mg4_gemm2_swiglu_amax + tf_mg4_quant_row2_amax (frag)",
                .accum = .none,
                .depth = noSums,
                .out = .raw,
                .replaces = "tf_mg4_gemm2_swiglu then tf_mg4_quant_row2",
                .nan = .{ .stated = "NaN/+Inf/-Inf inv and 0x7f e4m3 weight scale match unfused bytes identically" },
                .tiles = .{ .{ .size = bm }, .{ .size = 64, .step = 128, .min = 128 }, .{ .size = 128, .step = 128, .min = 128 } },
                .served = &served,
            },
            .ctx = self,
            .vt = &vt,
            .control = if (self.control) .shapes else null,
        };
    }

    pub fn deinit(self: *AmaxFuse) void {
        self.want.deinit(self.rig.gpu.gpa);
        self.rig.deinit();
    }

    fn sizes(self: *const AmaxFuse) [4]usize {
        const p = quant.padRows(self.shape.rows);
        return .{ self.shape.rows * self.shape.n * 2, p * self.shape.n, p * self.shape.n / 8, self.shape.rows * 4 };
    }

    pub fn count(self: *const AmaxFuse) usize {
        const sz = self.sizes();
        return sz[0] + sz[1] + sz[2] + sz[3];
    }

    pub fn reference(_: *AmaxFuse, want: []f64, mag: []f64) !void {
        @memset(want, 0);
        @memset(mag, 0);
    }

    pub fn prepare(self: *AmaxFuse, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.n == 0 or shape.n % 128 != 0 or shape.k == 0 or shape.k % 128 != 0) return false;
        self.rig.reset();
        self.shape = shape;
        const a = self.rig.gpu.gpa;
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        try uploadRows(&self.rig, rng, shape, fill == .nonfinite, self.dev[0..3]);
        self.alpha = .{ 0.005 + rng.float(f32) * 0.03, 0.005 + rng.float(f32) * 0.03 };
        const wwords = cuda.modelopt.padded(shape.n) / 64 * (shape.k / 64) * 2048;
        const wtiles = cuda.modelopt.padded(shape.n) * shape.k / 16;
        const wc = try a.alloc(u8, shape.n * shape.k / 2);
        defer a.free(wc);
        const ws = try a.alloc(u8, shape.n * shape.k / 16);
        defer a.free(ws);
        for (0..2) |s| {
            rng.bytes(wc);
            for (ws) |*v| v.* = 0x20 + rng.uintLessThan(u8, 0x28);
            if (fill == .nonfinite and s == 0 and shape.n >= 6) ws[5 * shape.k / 16 + 1] = 0x7f;
            const swc = try self.rig.scratch(wc.len);
            const sws = try self.rig.scratch(ws.len);
            try (cuda.DeviceBuffer{ .d = self.rig.gpu.d, .ptr = swc, .len = wc.len }).upload(0, wc);
            try (cuda.DeviceBuffer{ .d = self.rig.gpu.d, .ptr = sws, .len = ws.len }).upload(0, ws);
            self.dev[3 + 2 * s] = try self.rig.scratch(wwords);
            self.dev[4 + 2 * s] = try self.rig.scratch(wtiles);
            self.dev[7 + 2 * s] = try self.rig.scratch(wwords);
            self.dev[8 + 2 * s] = try self.rig.scratch(wtiles);
            try self.pack.fp4LaneIn(self.rig.s, swc, sws, self.dev[3 + 2 * s], self.dev[4 + 2 * s], shape.n, shape.k, true);
            try self.pack.fp4LaneIn(self.rig.s, swc, sws, self.dev[7 + 2 * s], self.dev[8 + 2 * s], shape.n, shape.k, false);
        }
        try self.rig.s.synchronize();
        self.dev[11] = try self.rig.scratch(shape.rows * 4);
        const sz = self.sizes();
        for (&self.out_dev, sz) |*ptr, len| ptr.* = try self.rig.output(len);
        for (&self.base_dev, sz) |*ptr, len| ptr.* = try self.rig.scratch(len);
        return true;
    }

    pub fn run(self: *AmaxFuse) !void {
        const x = self.shape;
        const rows = if (self.control) x.rows - 1 else x.rows;
        if (rows > 0) {
            try self.rig.gpu.d.check(self.rig.gpu.d.api.cuMemsetD32Async(self.dev[11], 0, rows, self.rig.s.handle), "cuMemsetD32Async");
            const rows_t = (rows + bm - 1) / bm;
            var a: cuda.Args = .{};
            for ([_]u64{ self.dev[0], self.dev[1], self.dev[2], self.dev[3], self.dev[4] }) |v| a.add(v);
            a.add(self.alpha[0]);
            for ([_]u64{ self.dev[5], self.dev[6] }) |v| a.add(v);
            a.add(self.alpha[1]);
            a.add(self.out_dev[0]);
            for ([_]usize{ rows, x.n, x.k, @min(rows_t, 8) }) |v| a.add(@as(c_int, @intCast(v)));
            a.add(self.dev[11]);
            try cuda.launch.launch(self.frag_swiglu_amax, .{ .grid = .{ .x = @intCast(rows_t * ((x.n + 63) / 64)) }, .block = .{ .x = threads2 }, .shared = smem2 }, self.rig.s, &a);
            var q: cuda.Args = .{};
            q.add(self.out_dev[0]);
            q.add(@as(c_int, @intCast(x.n)));
            q.add(@as(c_int, @intCast(x.n)));
            for ([_]u64{ self.dev[11], self.out_dev[1], self.out_dev[2], self.out_dev[3] }) |v| q.add(v);
            try cuda.launch.launch(self.quant2_amax, .{ .grid = .{ .x = @intCast(rows) }, .block = .{ .x = 256 } }, self.rig.s, &q);
        }
        try self.rig.s.synchronize();
    }

    pub fn replaced(self: *AmaxFuse) ![]const u8 {
        const a = self.rig.gpu.gpa;
        const x = self.shape;
        const sz = self.sizes();
        const poison = try a.alloc(u8, @max(sz[0], sz[1]));
        defer a.free(poison);
        @memset(poison, 0xff);
        for (self.base_dev, sz) |ptr, len| try (cuda.DeviceBuffer{ .d = self.rig.gpu.d, .ptr = ptr, .len = len }).upload(0, poison[0..len]);
        const rows_t = (x.rows + bm - 1) / bm;
        var ga: cuda.Args = .{};
        for ([_]u64{ self.dev[0], self.dev[1], self.dev[2], self.dev[7], self.dev[8] }) |v| ga.add(v);
        ga.add(self.alpha[0]);
        for ([_]u64{ self.dev[9], self.dev[10] }) |v| ga.add(v);
        ga.add(self.alpha[1]);
        ga.add(self.base_dev[0]);
        for ([_]usize{ x.rows, x.n, x.k, @min(rows_t, 8) }) |v| ga.add(@as(c_int, @intCast(v)));
        try cuda.launch.launch(self.base_swiglu, .{ .grid = .{ .x = @intCast(rows_t * ((x.n + 63) / 64)) }, .block = .{ .x = threads2 }, .shared = smem2 }, self.rig.s, &ga);
        var qa: cuda.Args = .{};
        qa.add(self.base_dev[0]);
        qa.add(@as(c_int, @intCast(x.n)));
        qa.add(@as(c_int, @intCast(x.n)));
        for (self.base_dev[1..4]) |v| qa.add(v);
        try cuda.launch.launch(self.base_quant2, .{ .grid = .{ .x = @intCast(x.rows) }, .block = .{ .x = 256 } }, self.rig.s, &qa);
        self.want.clearRetainingCapacity();
        for (self.base_dev, sz) |ptr, len| try self.want.appendSlice(a, try self.rig.bytes(ptr, len));
        return self.want.items;
    }

    pub fn check(self: *AmaxFuse, _: g.Gate) !?[]const u8 {
        const a = self.rig.gpu.gpa;
        const got = try a.dupe(u8, try self.rig.outputBytes());
        defer a.free(got);
        const want = try self.replaced();
        if (std.mem.indexOfDiff(u8, got, want)) |at| {
            return try std.fmt.bufPrint(&self.msg, "byte {d} differs from unfused gemm2_swiglu + quant_row2", .{at});
        }
        for (0..self.shape.rows * self.shape.n) |i| if (c.classOf(c.read(.bf16, got, i)) != .finite) return null;
        return try std.fmt.bufPrint(&self.msg, "no y element is non-finite: gate-4 plants did not reach output", .{});
    }
};

/// Bit-exact contract: `muse_glimmer_w4a4_frag` `tf_mg4_gemm2` (with `tf_pack_fp4_frag`) replaces `muse_glimmer_w4a4`.
pub const FragGemm2 = struct {
    rig: rig_.Rig,
    frag_fn: cuda.Function,
    base_fn: cuda.Function,
    pack: *const cuda.modelopt.Packer,
    control: bool = false,
    shape: c.Shape = undefined,
    alpha: f32 = 0.02,
    dev: [7]u64 = @splat(0), // xc, xs, inv, fw, fs, bw, bs
    out_dev: u64 = 0,
    base_dev: u64 = 0,
    msg: [240]u8 = undefined,

    const vt = g.hooks(FragGemm2);
    const served = [_]c.Shape{
        .{ .rows = 512, .n = 8192, .k = 6656 },
        .{ .rows = 129, .n = 8192, .k = 6656 },
        .{ .rows = 300, .n = 6656, .k = 19968 },
    };

    pub fn kernel(self: *FragGemm2) g.Kernel {
        return .{
            .spec = .{
                .name = if (self.control) "control: muse_glimmer_w4a4_frag tf_mg4_gemm2 told N - 128" else "cuda muse_glimmer_w4a4_frag tf_mg4_gemm2 (tf_pack_fp4_frag)",
                .accum = .none,
                .depth = noSums,
                .out = .raw,
                .replaces = "muse_glimmer_w4a4 tf_mg4_gemm2 (qmm.pack weights)",
                .nan = .{ .stated = "NaN/+Inf inv and 0x7f weight scale match lane-packed gemm2 byte for byte" },
                .tiles = .{ .{ .size = bm }, .{ .size = 128, .step = 128, .min = 128 }, .{ .size = 128, .step = 128, .min = 128 } },
                .served = &served,
            },
            .ctx = self,
            .vt = &vt,
            .control = if (self.control) .shapes else null,
        };
    }

    pub fn deinit(self: *FragGemm2) void {
        self.rig.deinit();
    }

    pub fn count(self: *const FragGemm2) usize {
        return self.shape.rows * self.shape.n * 2;
    }

    pub fn reference(_: *FragGemm2, want: []f64, mag: []f64) !void {
        @memset(want, 0);
        @memset(mag, 0);
    }

    pub fn prepare(self: *FragGemm2, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.n == 0 or shape.n % 128 != 0 or shape.k == 0 or shape.k % 128 != 0) return false;
        self.rig.reset();
        self.shape = shape;
        const a = self.rig.gpu.gpa;
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        try uploadRows(&self.rig, rng, shape, fill == .nonfinite, self.dev[0..3]);
        self.alpha = 0.005 + rng.float(f32) * 0.03;
        const wwords = cuda.modelopt.padded(shape.n) / 64 * (shape.k / 64) * 2048;
        const wtiles = cuda.modelopt.padded(shape.n) * shape.k / 16;
        const wc = try a.alloc(u8, shape.n * shape.k / 2);
        defer a.free(wc);
        const ws = try a.alloc(u8, shape.n * shape.k / 16);
        defer a.free(ws);
        rng.bytes(wc);
        for (ws) |*v| v.* = 0x20 + rng.uintLessThan(u8, 0x28);
        if (fill == .nonfinite and shape.n >= 6) ws[5 * shape.k / 16 + 1] = 0x7f;
        const swc = try self.rig.scratch(wc.len);
        const sws = try self.rig.scratch(ws.len);
        try (cuda.DeviceBuffer{ .d = self.rig.gpu.d, .ptr = swc, .len = wc.len }).upload(0, wc);
        try (cuda.DeviceBuffer{ .d = self.rig.gpu.d, .ptr = sws, .len = ws.len }).upload(0, ws);
        self.dev[3] = try self.rig.scratch(wwords);
        self.dev[4] = try self.rig.scratch(wtiles);
        self.dev[5] = try self.rig.scratch(wwords);
        self.dev[6] = try self.rig.scratch(wtiles);
        try self.pack.fp4LaneIn(self.rig.s, swc, sws, self.dev[3], self.dev[4], shape.n, shape.k, true);
        try self.pack.fp4LaneIn(self.rig.s, swc, sws, self.dev[5], self.dev[6], shape.n, shape.k, false);
        try self.rig.s.synchronize();
        self.out_dev = try self.rig.output(shape.rows * shape.n * 2);
        self.base_dev = try self.rig.scratch(shape.rows * shape.n * 2);
        return true;
    }

    fn launch(self: *FragGemm2, f: cuda.Function, w: u64, ws: u64, out: u64, n: usize) !void {
        const x = self.shape;
        if (n == 0) return;
        const rows_t = (x.rows + bm - 1) / bm;
        const b: usize = if (x.k > 8192) 4 else 8;
        var a: cuda.Args = .{};
        for ([_]u64{ self.dev[0], self.dev[1], self.dev[2], w, ws }) |v| a.add(v);
        a.add(self.alpha);
        a.add(@as(u64, 0));
        a.add(@as(u64, 0));
        a.add(@as(f32, 0));
        a.add(out);
        for ([_]usize{ x.rows, n, x.k, @min(rows_t, b) }) |v| a.add(@as(c_int, @intCast(v)));
        try cuda.launch.launch(f, .{ .grid = .{ .x = @intCast(rows_t * ((n + 127) / 128)) }, .block = .{ .x = threads2 }, .shared = smem2 }, self.rig.s, &a);
        try self.rig.s.synchronize();
    }

    pub fn run(self: *FragGemm2) !void {
        const n = if (self.control and self.shape.n > 128) self.shape.n - 128 else if (self.control) 0 else self.shape.n;
        try self.launch(self.frag_fn, self.dev[3], self.dev[4], self.out_dev, n);
    }

    pub fn replaced(self: *FragGemm2) ![]const u8 {
        try self.launch(self.base_fn, self.dev[5], self.dev[6], self.base_dev, self.shape.n);
        return self.rig.bytes(self.base_dev, self.shape.rows * self.shape.n * 2);
    }

    pub fn check(self: *FragGemm2, _: g.Gate) !?[]const u8 {
        const a = self.rig.gpu.gpa;
        const got = try a.dupe(u8, try self.rig.outputBytes());
        defer a.free(got);
        const want = try self.replaced();
        if (std.mem.indexOfDiff(u8, got, want)) |at| {
            return try std.fmt.bufPrint(&self.msg, "byte {d} differs from lane-packed tf_mg4_gemm2", .{at});
        }
        for (0..self.shape.rows * self.shape.n) |i| if (c.classOf(c.read(.bf16, got, i)) != .finite) return null;
        return try std.fmt.bufPrint(&self.msg, "no output is non-finite: gate-4 plants did not reach output", .{});
    }
};

/// Bit-exact contract: `tf_pattn_gqa_128_gate` / `tf_wattn_gqa_128_gate` replaces unfused attention + `tf_gate_rows`.
pub const GateAttn = struct {
    rig: rig_.Rig,
    paged: bool,
    control: bool = false,
    pattn: cuda.Function,
    pattn_gate: cuda.Function,
    win: *const cuda.window_attention.WindowAttention,
    act: *const cuda.act_rows.ActRows,
    shape: c.Shape = undefined,
    dev: [5]u64 = @splat(0), // q, kc, vc, gate, pt
    out_dev: u64 = 0,
    att_tmp: u64 = 0,
    base_dev: u64 = 0,
    page_elems: usize = 0,
    msg: [240]u8 = undefined,

    const vt = g.hooks(GateAttn);
    const served = [_]c.Shape{
        .{ .rows = 64, .n = q_heads, .k = 0 },
        .{ .rows = 129, .n = q_heads, .k = 513 },
    };

    pub fn kernel(self: *GateAttn) g.Kernel {
        const nm = if (self.paged)
            (if (self.control) "control: muse_glimmer tf_pattn_gqa_128_gate wrong gate_ld" else "cuda muse_glimmer tf_pattn_gqa_128_gate (paged GQA + sigmoid gate)")
        else
            (if (self.control) "control: muse_glimmer tf_wattn_gqa_128_gate wrong gate_ld" else "cuda muse_glimmer tf_wattn_gqa_128_gate (window GQA + sigmoid gate)");
        return .{
            .spec = .{
                .name = nm,
                .accum = .none,
                .depth = noSums,
                .out = .raw,
                .replaces = if (self.paged) "tf_pattn_gqa_128 then tf_gate_rows" else "tf_wattn_gqa_128 then tf_gate_rows",
                .nan = .{ .stated = "NaN q, +Inf/-Inf v (including wgqa_odd fallback), and NaN gate match unfused bytes" },
                .tiles = .{ .{ .size = 16 }, .{}, .{ .size = 64 } },
                .served = &served,
            },
            .ctx = self,
            .vt = &vt,
            .control = if (self.control) .shapes else null,
        };
    }

    pub fn deinit(self: *GateAttn) void {
        self.rig.deinit();
    }

    pub fn count(self: *const GateAttn) usize {
        return self.shape.rows * q_width * 2;
    }

    pub fn reference(_: *GateAttn, want: []f64, mag: []f64) !void {
        @memset(want, 0);
        @memset(mag, 0);
    }

    pub fn prepare(self: *GateAttn, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.n != q_heads) return false;
        self.rig.reset();
        self.shape = shape;
        const a = self.rig.gpu.gpa;
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const rows = shape.rows;
        const p0 = shape.k;
        const total = p0 + rows;
        const q = try a.alloc(u16, rows * q_width);
        defer a.free(q);
        const gate = try a.alloc(u16, rows * gate_ld);
        defer a.free(gate);
        for (q) |*v| v.* = c.toBf16(rng.floatNorm(f32) * 0.5);
        for (gate) |*v| v.* = c.toBf16(rng.floatNorm(f32) * 1.5);
        if (fill == .nonfinite) {
            q[0] = c.toBf16(std.math.nan(f32));
            if (rows >= 2) gate[1 * gate_ld + 3] = c.toBf16(std.math.nan(f32));
        }
        self.dev[0] = try self.rig.input(std.mem.sliceAsBytes(q));
        self.dev[3] = try self.rig.input(std.mem.sliceAsBytes(gate));
        if (self.paged) {
            const np = (total + page_tokens - 1) / page_tokens;
            self.page_elems = 2 * page_tokens * kv_width;
            const arena = try a.alloc(u16, np * self.page_elems);
            defer a.free(arena);
            for (arena) |*v| v.* = c.toBf16(rng.floatNorm(f32) * 0.5);
            if (fill == .nonfinite and total >= 2) {
                arena[page_tokens * kv_width + 0] = c.toBf16(std.math.inf(f32));
                arena[page_tokens * kv_width + kv_width] = c.toBf16(-std.math.inf(f32));
            }
            const pt = try a.alloc(i32, np);
            defer a.free(pt);
            for (pt, 0..) |*v, i| v.* = @intCast(np - 1 - i);
            const ptr = try self.rig.input(std.mem.sliceAsBytes(arena));
            self.dev[1] = ptr;
            self.dev[2] = ptr + page_tokens * kv_width * 2;
            self.dev[4] = try self.rig.input(std.mem.sliceAsBytes(pt));
        } else {
            const kc = try a.alloc(u16, ring_size * kv_width);
            defer a.free(kc);
            const vc = try a.alloc(u16, ring_size * kv_width);
            defer a.free(vc);
            for (kc) |*v| v.* = c.toBf16(rng.floatNorm(f32) * 0.5);
            for (vc) |*v| v.* = c.toBf16(rng.floatNorm(f32) * 0.5);
            if (fill == .nonfinite) {
                vc[(p0 % ring_size) * kv_width + 0] = c.toBf16(std.math.inf(f32));
                if (rows >= 2) vc[((p0 + 1) % ring_size) * kv_width + 0] = c.toBf16(-std.math.inf(f32));
            }
            self.dev[1] = try self.rig.input(std.mem.sliceAsBytes(kc));
            self.dev[2] = try self.rig.input(std.mem.sliceAsBytes(vc));
            self.dev[4] = 0;
        }
        self.out_dev = try self.rig.output(rows * q_width * 2);
        self.att_tmp = try self.rig.scratch(rows * q_width * 2);
        self.base_dev = try self.rig.scratch(rows * q_width * 2);
        return true;
    }

    fn window(self: *const GateAttn) cuda.window_attention.Window {
        _ = self;
        return .{ .h = q_heads, .hk = kv_heads, .d = head_dim, .win = win_size, .ring = ring_size, .scale = attn_scale, .gqa = true };
    }

    pub fn run(self: *GateAttn) !void {
        const gld: usize = if (self.control) q_width else gate_ld;
        const rows = self.shape.rows;
        const p0 = self.shape.k;
        if (self.paged) {
            var a: cuda.Args = .{};
            for ([_]u64{ self.dev[0], self.dev[1], self.dev[2], self.dev[3] }) |v| a.add(v);
            a.add(@as(c_int, @intCast(gld)));
            a.add(self.out_dev);
            for ([_]usize{ p0, rows, q_heads, kv_heads, q_heads / kv_heads }) |v| a.add(@as(c_int, @intCast(v)));
            a.add(attn_scale);
            a.add(self.dev[4]);
            a.add(@as(i64, @intCast(self.page_elems)));
            const cfg: cuda.launch.Config = .{ .grid = .{ .x = @intCast((rows + 15) / 16), .y = @intCast(kv_heads * (q_heads / kv_heads / 4)), .z = 1 }, .block = .{ .x = 128 }, .shared = pattn_smem };
            try cuda.launch.launch(self.pattn_gate, cfg, self.rig.s, &a);
        } else {
            try self.win.promptGqaGate(self.rig.s, self.dev[0], self.dev[1], self.dev[2], self.dev[3], gld, self.out_dev, p0, rows, self.window());
        }
        try self.rig.s.synchronize();
    }

    pub fn replaced(self: *GateAttn) ![]const u8 {
        const rows = self.shape.rows;
        const p0 = self.shape.k;
        if (self.paged) {
            var a: cuda.Args = .{};
            for ([_]u64{ self.dev[0], self.dev[1], self.dev[2], self.att_tmp }) |v| a.add(v);
            for ([_]usize{ p0, rows, q_heads, kv_heads, q_heads / kv_heads }) |v| a.add(@as(c_int, @intCast(v)));
            a.add(attn_scale);
            a.add(self.dev[4]);
            a.add(@as(i64, @intCast(self.page_elems)));
            const cfg: cuda.launch.Config = .{ .grid = .{ .x = @intCast((rows + 15) / 16), .y = @intCast(kv_heads * (q_heads / kv_heads / 4)), .z = 1 }, .block = .{ .x = 128 }, .shared = pattn_smem };
            try cuda.launch.launch(self.pattn, cfg, self.rig.s, &a);
        } else {
            try self.win.prompt(self.rig.s, self.dev[0], self.dev[1], self.dev[2], self.att_tmp, p0, rows, self.window());
        }
        try self.act.outputGate(self.rig.s, self.att_tmp, self.dev[3], gate_ld, head_dim, self.base_dev, null, rows, q_heads, head_dim);
        return self.rig.bytes(self.base_dev, rows * q_width * 2);
    }

    pub fn check(self: *GateAttn, _: g.Gate) !?[]const u8 {
        const a = self.rig.gpu.gpa;
        const got = try a.dupe(u8, try self.rig.outputBytes());
        defer a.free(got);
        const want = try self.replaced();
        if (std.mem.indexOfDiff(u8, got, want)) |at| {
            return try std.fmt.bufPrint(&self.msg, "byte {d} differs from unfused attention + tf_gate_rows", .{at});
        }
        for (0..self.shape.rows * q_width) |i| if (c.classOf(c.read(.bf16, got, i)) != .finite) return null;
        return try std.fmt.bufPrint(&self.msg, "no output is non-finite: gate-4 plants did not reach output", .{});
    }
};

pub const Set = struct {
    mod_base: ?cuda.Module = null,
    mod_frag: ?cuda.Module = null,
    mod_pattn: ?cuda.Module = null,
    pack: ?cuda.modelopt.Packer = null,
    win: ?cuda.window_attention.WindowAttention = null,
    act: ?cuda.act_rows.ActRows = null,
    amax: [2]AmaxFuse = undefined,
    frag: [2]FragGemm2 = undefined,
    gate: [4]GateAttn = undefined,
    has_sm12: bool = false,
    used: bool = false,

    pub fn add(self: *Set, gpu: check.Gpu, s: cuda.Stream, kernels: *std.ArrayList(g.Kernel)) !void {
        self.mod_pattn = try cuda.Module.load(gpu.d, cuda.kernels.prefill_attention);
        const pattn = try self.mod_pattn.?.function("tf_pattn_gqa_128");
        try pattn.allowDynamicShared(pattn_smem);
        const pattn_gate = try self.mod_pattn.?.function("tf_pattn_gqa_128_gate");
        try pattn_gate.allowDynamicShared(pattn_smem);
        self.win = try cuda.window_attention.WindowAttention.load(gpu.d);
        self.act = try cuda.act_rows.ActRows.load(gpu.d);
        const cfgs = [4]struct { bool, bool }{ .{ true, false }, .{ true, true }, .{ false, false }, .{ false, true } };
        for (&self.gate, cfgs) |*x, cfg| {
            x.* = .{ .rig = .{ .gpu = gpu, .s = s }, .paged = cfg[0], .control = cfg[1], .pattn = pattn, .pattn_gate = pattn_gate, .win = &self.win.?, .act = &self.act.? };
            try kernels.append(gpu.gpa, x.kernel());
        }
        self.used = true;
        if ((try gpu.ctx.capability()) / 10 != 12) return;
        self.mod_base = try cuda.Module.load(gpu.d, cuda.kernels.muse_glimmer_w4a4);
        self.mod_frag = try cuda.Module.load(gpu.d, cuda.kernels.muse_glimmer_w4a4_frag);
        self.pack = try cuda.modelopt.Packer.load(gpu.d);
        const fg_sa = try self.mod_frag.?.function("tf_mg4_gemm2_swiglu_amax");
        try fg_sa.allowDynamicShared(smem2);
        const fg_qa = try self.mod_frag.?.function("tf_mg4_quant_row2_amax");
        const bs_s = try self.mod_base.?.function("tf_mg4_gemm2_swiglu");
        try bs_s.allowDynamicShared(smem2);
        const bs_q = try self.mod_base.?.function("tf_mg4_quant_row2");
        const fg_g2 = try self.mod_frag.?.function("tf_mg4_gemm2");
        try fg_g2.allowDynamicShared(smem2);
        const bs_g2 = try self.mod_base.?.function("tf_mg4_gemm2");
        try bs_g2.allowDynamicShared(smem2);
        for (&self.amax, 0..) |*x, i| {
            x.* = .{ .rig = .{ .gpu = gpu, .s = s }, .frag_swiglu_amax = fg_sa, .quant2_amax = fg_qa, .base_swiglu = bs_s, .base_quant2 = bs_q, .pack = &self.pack.?, .control = i == 1 };
            try kernels.append(gpu.gpa, x.kernel());
        }
        for (&self.frag, 0..) |*x, i| {
            x.* = .{ .rig = .{ .gpu = gpu, .s = s }, .frag_fn = fg_g2, .base_fn = bs_g2, .pack = &self.pack.?, .control = i == 1 };
            try kernels.append(gpu.gpa, x.kernel());
        }
        self.has_sm12 = true;
    }

    pub fn deinit(self: *Set) void {
        if (self.has_sm12) {
            for (&self.amax) |*x| x.deinit();
            for (&self.frag) |*x| x.deinit();
        }
        if (self.used) {
            for (&self.gate) |*x| x.deinit();
        }
        if (self.act) |*a| a.unload();
        if (self.win) |*w| w.unload();
        if (self.pack) |*p| p.unload();
        if (self.mod_frag) |*m| m.unload();
        if (self.mod_base) |*m| m.unload();
        if (self.mod_pattn) |*m| m.unload();
    }
};
