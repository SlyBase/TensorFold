//! Muse Glimmer 1.5's W4A4 prompt GEMMs under the contract: NVFP4 rows x qmm.pack NVFP4 weights on the FP4 mma.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const tc = @import("check.zig");
const rig_ = @import("contract_rig.zig");
const quant = @import("contract_muse_glimmer_quant.zig");
const fuse = @import("contract_muse_glimmer_fuse.zig");

const contract = core.contract;
const c = contract.spec;
const g = contract.gates;
const threads = contract.reference_threads;
const bm = quant.bm;
const band = 8; // kernels.zig W4a4.band
const eps = 0x1p-24;
const fp4 = [16]f32{ 0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6 };

/// tf_mg4_gemm (Wide 128x256), _narrow (Narrow 128x192), _swiglu (Wide, 128 gate + 128 up), gemm2's two-term rows.
pub const Kind = enum { wide, narrow, swiglu, wide2, narrow2, swiglu2 };

/// The gate/up pairs: two weights, bf16(silu(gate) * up) out.
fn paired(kind: Kind) bool {
    return kind == .swiglu or kind == .swiglu2;
}

fn cols(kind: Kind) usize {
    return switch (kind) {
        .wide => 256,
        .wide2 => 128,
        .narrow, .narrow2 => 192,
        .swiglu => 128,
        .swiglu2 => 64,
    };
}

/// Row terms a weight input: gemm2's rows hold hi then lo codes at 64-input steps 2s and 2s + 1 for weight step s.
fn rowTerms(kind: Kind) usize {
    return if (kind == .wide2 or kind == .narrow2 or kind == .swiglu2) 2 else 1;
}

/// kernels.zig W4a4.smem, smem_narrow, smem2 (Wide2, its SwiGLU too) and smem2_narrow.
fn smem(kind: Kind) u32 {
    return switch (kind) {
        .wide, .swiglu => 82992,
        .narrow => 92224,
        .wide2, .swiglu2 => 41520,
        .narrow2 => 80720,
    };
}

fn blockThreads(kind: Kind) u32 {
    return if (kind == .wide2 or kind == .swiglu2) 288 else 256;
}

/// The gate-3 baselines: each kernel with frag_b1's B fragments, in the same image.
fn baseline(kind: Kind) [:0]const u8 {
    return switch (kind) {
        .wide => "tf_mg4_gemm_b1",
        .narrow => "tf_mg4_gemm_narrow_b1",
        .swiglu => "tf_mg4_gemm_swiglu_b1",
        .wide2 => "tf_mg4_gemm2_b1",
        .narrow2 => "tf_mg4_gemm2_narrow_b1",
        .swiglu2 => "tf_mg4_gemm2_swiglu_b1",
    };
}

fn symbol(kind: Kind) [:0]const u8 {
    return switch (kind) {
        .wide => "tf_mg4_gemm",
        .narrow => "tf_mg4_gemm_narrow",
        .swiglu => "tf_mg4_gemm_swiglu",
        .wide2 => "tf_mg4_gemm2",
        .narrow2 => "tf_mg4_gemm2_narrow",
        .swiglu2 => "tf_mg4_gemm2_swiglu",
    };
}

/// A 64-input mma step a link, after the products inside it.
fn stepDepth(s: c.Shape) usize {
    return s.k / 64 + 64;
}

/// gemm2: two mma a 64-input weight step.
fn stepDepth2(s: c.Shape) usize {
    return 2 * s.k / 64 + 64;
}

// A launch has one alpha (two for SwiGLU), so a non-finite alpha would make every output non-finite and prove nothing.
const rule = "FP4 codes hold no NaN: a NaN, a +Inf and a -Inf in inv (token rows) and a 0x7f e4m3 block scale in a row " ++
    "and in a weight column; every output's class equals float64's on the formula";

const down = [_]c.Shape{ .{ .rows = 512, .n = 6656, .k = 19968 }, .{ .rows = 129, .n = 6656, .k = 19968 }, .{ .rows = 300, .n = 6656, .k = 19968 } };
// Wide takes down past 8 row tiles (W4a4.narrow_rows_t), so 1,152 rows is its least served call
const wide = down ++ [_]c.Shape{.{ .rows = 1152, .n = 6656, .k = 19968 }};
const gate_up = [_]c.Shape{ .{ .rows = 512, .n = 19968, .k = 6656 }, .{ .rows = 129, .n = 19968, .k = 6656 }, .{ .rows = 300, .n = 19968, .k = 6656 } };
// TF_MG_ATTN4=two: qkvg (8,704 from 6,656) and o (6,656 from 4,096) on two-term rows, Narrow2 then Wide2 past 8 tiles
const attn = [_]c.Shape{ .{ .rows = 512, .n = 8704, .k = 6656 }, .{ .rows = 300, .n = 6656, .k = 4096 } };
const attn_wide = [_]c.Shape{ .{ .rows = 512, .n = 8192, .k = 6656 }, .{ .rows = 1152, .n = 8704, .k = 6656 }, .{ .rows = 1152, .n = 6656, .k = 4096 } };
const wide2 = wide ++ attn_wide;
const narrow2 = down ++ attn;

/// Down (hidden 6,656 from 19,968), gate|up (19,968 features each from 6,656) and attention, at served rows and edges.
pub fn spec(kind: Kind, control: bool) c.Spec {
    const n_tile: c.Tile = if (paired(kind)) .{ .size = 128, .step = 128, .min = 128 } else .{ .size = cols(kind), .step = 64, .min = 64 };
    const names = [6][2][]const u8{
        .{ "cuda muse_glimmer tf_mg4_gemm (W4A4 128x256 tiles)", "control: muse_glimmer tf_mg4_gemm told whole column tiles only" },
        .{ "cuda muse_glimmer tf_mg4_gemm_narrow (W4A4 128x192 tiles)", "control: muse_glimmer tf_mg4_gemm_narrow told whole column tiles only" },
        .{ "cuda muse_glimmer tf_mg4_gemm_swiglu (W4A4 gate and up, SwiGLU)", "control: muse_glimmer tf_mg4_gemm_swiglu told whole row tiles only" },
        .{ "cuda muse_glimmer tf_mg4_gemm2 (W4A4 two-term rows, 128x256 tiles)", "control: muse_glimmer tf_mg4_gemm2 told whole column tiles only" },
        .{ "cuda muse_glimmer tf_mg4_gemm2_narrow (W4A4 two-term rows, 128x192 tiles)", "control: muse_glimmer tf_mg4_gemm2_narrow told whole column tiles only" },
        .{ "cuda muse_glimmer tf_mg4_gemm2_swiglu (W4A4 two-term rows, gate and up, SwiGLU)", "control: muse_glimmer tf_mg4_gemm2_swiglu told whole row tiles only" },
    };
    return .{
        .name = names[@backingInt(kind)][@intFromBool(control)],
        .accum = .f32,
        .depth = if (rowTerms(kind) == 2) stepDepth2 else stepDepth,
        .ops = if (paired(kind)) 0 else 2,
        .out = .bf16,
        .nan = .{ .stated = rule },
        .replaces = if (control) null else switch (kind) {
            .wide => "tf_mg4_gemm_b1 (B fragments nibble by nibble)",
            .narrow => "tf_mg4_gemm_narrow_b1 (B fragments nibble by nibble)",
            .swiglu => "tf_mg4_gemm_swiglu_b1 (B fragments nibble by nibble)",
            .wide2 => "tf_mg4_gemm2_b1 (B fragments nibble by nibble)",
            .narrow2 => "tf_mg4_gemm2_narrow_b1 (B fragments nibble by nibble)",
            .swiglu2 => "tf_mg4_gemm2_swiglu_b1 (B fragments nibble by nibble)",
        },
        .tiles = .{ .{ .size = bm }, n_tile, .{ .size = 128, .step = 128, .min = 128 } },
        .served = switch (kind) {
            .wide => &wide,
            .narrow => &down,
            .wide2 => &wide2,
            .narrow2 => &narrow2,
            .swiglu, .swiglu2 => &gate_up,
        },
    };
}

/// f32 x and y (k a multiple of 8) in float64: the sum of products and of their magnitudes.
fn dot(x: []const f32, y: []const f32) [2]f64 {
    const V = @Vector(8, f64);
    var s: V = @splat(0);
    var m: V = @splat(0);
    var i: usize = 0;
    while (i < x.len) : (i += 8) {
        const a: @Vector(8, f32) = x[i..][0..8].*;
        const b: @Vector(8, f32) = y[i..][0..8].*;
        const p = @as(V, @floatCast(a)) * @as(V, @floatCast(b));
        s += p;
        m += @abs(p);
    }
    return .{ @reduce(.Add, s), @reduce(.Add, m) };
}

fn silu(x: f64) f64 {
    return x * (1 / (1 + @exp(-x)));
}

/// RNE to bf16 of the largest f32 at most x (lo) or the smallest at least x: the ends of what the kernel can round.
fn bf16Edge(x: f64, up: bool) f64 {
    var f: f32 = @floatCast(x);
    if (!up and f > x) f = std.math.nextAfter(f32, f, -std.math.inf(f32));
    if (up and f < x) f = std.math.nextAfter(f32, f, std.math.inf(f32));
    return c.fromBf16(c.toBf16(f));
}

/// One of a reference's or simulation's column ranges, run on its own thread with its own buffers.
const Job = struct {
    t: *const Gemm,
    j0: usize,
    j1: usize,
    sim: ?struct { acc: c.Accum, order: g.Order } = null,
    out: []f64,
    mag: []f64,
    col: []f32 = &.{}, // 8 columns a side, dequantized
    terms: []f64 = &.{},

    pub fn run(job: *Job) void {
        job.t.part(job);
    }
};

pub const Gemm = struct {
    rig: rig_.Rig,
    f: cuda.Function,
    base_f: cuda.Function, // baseline(kind)
    base: u64 = 0, // its output
    pack: *const cuda.modelopt.Packer,
    kind: Kind,
    control: bool = false,
    shape: c.Shape = undefined,
    exact: bool = false, // gate 4's stress inputs: every sum exact in fp32
    token: bool = false, // inv bound: the QAT recipe's per-token rows; else the served static rows (inv null)
    xc: []u8 = &.{}, // codes [rows][inputs/2], low nibble first, in the kernel's step order
    xs: []u8 = &.{}, // e4m3 scales [rows][inputs/16]
    wc: [2][]u8 = .{ &.{}, &.{} }, // gate (or the only weight) and up: codes [n][k/2]
    ws: [2][]u8 = .{ &.{}, &.{} }, // their scales [n][k/16]
    alpha: [2]f32 = .{ 1, 1 },
    inv: []f32 = &.{},
    deq: []f32 = &.{}, // the rows' values [rows][inputs]
    lo: []f64 = &.{}, // SwiGLU: each output's interval
    hi: []f64 = &.{},
    lut: [256]f32 = undefined, // e4m3 values
    dev: [8]u64 = @splat(0), // codes, scales, inv, w, ws, w2, ws2, out
    msg: [200]u8 = undefined,

    const vt = g.hooks(Gemm);

    pub fn kernel(self: *Gemm) g.Kernel {
        return .{ .spec = spec(self.kind, self.control), .ctx = self, .vt = &vt, .control = if (self.control) .shapes else null };
    }

    pub fn deinit(self: *Gemm) void {
        self.free();
        self.rig.deinit();
    }

    fn free(self: *Gemm) void {
        const a = self.rig.gpu.gpa;
        for ([_][]u8{ self.xc, self.xs, self.wc[0], self.wc[1], self.ws[0], self.ws[1] }) |s| a.free(s);
        a.free(self.inv);
        a.free(self.deq);
        a.free(self.lo);
        a.free(self.hi);
        self.xc = &.{};
        self.xs = &.{};
        self.wc = .{ &.{}, &.{} };
        self.ws = .{ &.{}, &.{} };
        self.inv = &.{};
        self.deq = &.{};
        self.lo = &.{};
        self.hi = &.{};
    }

    fn sides(self: *const Gemm) usize {
        return if (paired(self.kind)) 2 else 1;
    }

    /// A row's FP4 inputs: k, or 2k for gemm2's hi and lo terms.
    fn inputs(self: *const Gemm) usize {
        return rowTerms(self.kind) * self.shape.k;
    }

    /// The row input holding term h of weight input i: 64-input step s's terms sit at steps 2s and 2s + 1.
    fn slot(self: *const Gemm, i: usize, h: usize) usize {
        const t = rowTerms(self.kind);
        return (i / 64 * t + h) * 64 + i % 64;
    }

    /// Random codes, scales 2^-3 to 2^2 and alphas, inv on odd row counts; non-finite as `rule`, stress as `stress`.
    pub fn prepare(self: *Gemm, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        const step: usize = if (paired(self.kind)) 128 else 64;
        if (shape.rows == 0 or shape.n == 0 or shape.n % step != 0 or shape.k == 0 or shape.k % 128 != 0) return false;
        self.free();
        self.rig.reset();
        self.shape = shape;
        self.exact = fill == .stress;
        self.token = fill == .nonfinite or shape.rows % 2 == 1;
        const a = self.rig.gpu.gpa;
        const rows = shape.rows;
        const n = shape.n;
        const k = shape.k;
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        for (&self.lut, 0..) |*v, i| v.* = @floatCast(core.quant.fp8.e4m3(@intCast(i)));
        const pk = self.inputs();
        self.xc = try a.alloc(u8, rows * pk / 2);
        self.xs = try a.alloc(u8, rows * pk / 16);
        for (0..self.sides()) |s| {
            self.wc[s] = try a.alloc(u8, n * k / 2);
            self.ws[s] = try a.alloc(u8, n * k / 16);
        }
        self.inv = try a.alloc(f32, rows);
        if (fill == .stress) self.stress(rng) else {
            rng.bytes(self.xc);
            for (self.xs) |*v| v.* = 0x20 + rng.uintLessThan(u8, 0x28);
            for (0..self.sides()) |s| {
                rng.bytes(self.wc[s]);
                for (self.ws[s]) |*v| v.* = 0x20 + rng.uintLessThan(u8, 0x28);
            }
            for (&self.alpha) |*v| v.* = 0.005 + rng.float(f32) * 0.03;
            for (self.inv) |*v| v.* = 0.5 + rng.float(f32) * 1.5;
        }
        if (fill == .nonfinite and rows >= 4) {
            self.inv[0] = std.math.nan(f32);
            self.inv[1] = std.math.inf(f32);
            self.inv[2] = -std.math.inf(f32);
            self.xs[3 * pk / 16 + 4 * (rowTerms(self.kind) - 1)] = 0x7f; // gemm2: a lo term's scale
            self.ws[0][5 * k / 16 + 1] = 0x7f;
            if (paired(self.kind)) self.ws[1][6 * k / 16 + 2] = 0x7f;
        }
        self.deq = try a.alloc(f32, rows * pk);
        for (self.deq, 0..) |*v, i| v.* = self.value(self.xc, self.xs, i);
        try self.upload();
        return true;
    }

    /// Element i of codes and their scales, flat over rows of whole 16-input blocks.
    fn value(self: *const Gemm, codes: []const u8, scales: []const u8, i: usize) f32 {
        const b = codes[i / 2];
        return fp4[if (i % 2 == 0) b & 0xf else b >> 4] * self.lut[scales[i / 16]];
    }

    /// The rows in tf_mg4_quant's tiles, the weights through the qmm.pack packer, inv, and the poisoned output.
    fn upload(self: *Gemm) !void {
        const a = self.rig.gpu.gpa;
        const x = self.shape;
        const p = quant.padRows(x.rows);
        const pk = self.inputs();
        const words = cuda.modelopt.padded(x.n) / 64 * (x.k / 64) * 2048;
        const tiles = cuda.modelopt.padded(x.n) * x.k / 16;
        const zeros = try a.alloc(u8, @max(p * pk / 2, words));
        defer a.free(zeros);
        @memset(zeros, 0);
        const codes = try a.dupe(u8, zeros[0 .. p * pk / 2]);
        defer a.free(codes);
        const scales = try a.dupe(u8, zeros[0 .. p * pk / 16]);
        defer a.free(scales);
        for (0..x.rows) |r| for (0..pk / 16) |b| {
            @memcpy(codes[quant.codeAt(r, b, pk)..][0..8], self.xc[(r * pk / 16 + b) * 8 ..][0..8]);
            scales[quant.scaleAt(r, b, pk)] = self.xs[r * pk / 16 + b];
        };
        self.dev[0] = try self.rig.input(codes);
        self.dev[1] = try self.rig.input(scales);
        self.dev[2] = if (self.token) try self.rig.input(std.mem.sliceAsBytes(self.inv)) else 0;
        @memset(self.dev[3..7], 0);
        for (0..self.sides()) |s| {
            self.dev[3 + 2 * s] = try self.rig.input(zeros[0..words]);
            self.dev[4 + 2 * s] = try self.rig.input(zeros[0..tiles]);
            const src = [2]u64{ try self.rig.scratch(self.wc[s].len), try self.rig.scratch(self.ws[s].len) };
            for (src, [2][]const u8{ self.wc[s], self.ws[s] }) |ptr, h| try (cuda.DeviceBuffer{ .d = self.rig.gpu.d, .ptr = ptr, .len = h.len }).upload(0, h);
            try self.pack.fp4Lane(self.rig.s, src[0], src[1], self.dev[3 + 2 * s], self.dev[4 + 2 * s], x.n, x.k);
        }
        try self.rig.s.synchronize();
        self.dev[7] = try self.rig.output(x.rows * x.n * 2);
        self.base = try self.rig.scratch(x.rows * x.n * 2);
    }

    /// Gate 4: values 4 and 6 mirrored across halves (8 a row lower), alphas and inv 1, w scales 4, x scales by inputs.
    fn stress(self: *Gemm, rng: std.Random) void {
        const k = self.shape.k;
        const pk = self.inputs();
        // the largest power-of-two scale product keeping half a row of products under 2^24, so fp16 lanes overflow
        const e = std.math.clamp(@as(i32, std.math.log2_int(usize, (1 << 24) / (18 * pk))) - 2, -6, 8);
        @memset(self.xs, @intCast((e + 7) * 8));
        @memset(&self.alpha, 1);
        @memset(self.inv, 1);
        for (0..self.shape.rows) |r| for (0..rowTerms(self.kind)) |h| for (0..k / 2) |i| {
            const v: u8 = 6 + rng.uintLessThan(u8, 2);
            put(self.xc[r * pk / 2 ..], self.slot(i, h), v);
            put(self.xc[r * pk / 2 ..], self.slot(k / 2 + i, h), if (i < 8) v - 1 else v);
        };
        for (0..self.sides()) |s| {
            @memset(self.ws[s], 0x48);
            for (0..self.shape.n) |j| for (0..k / 2) |i| {
                const v: u8 = 6 + rng.uintLessThan(u8, 2);
                put(self.wc[s][j * k / 2 ..], i, v);
                put(self.wc[s][j * k / 2 ..], k / 2 + i, v | 8);
            };
        }
    }

    fn put(codes: []u8, i: usize, v: u8) void {
        const b = &codes[i / 2];
        b.* = if (i % 2 == 0) (b.* & 0xf0) | v else (b.* & 0x0f) | v << 4;
    }

    /// One launch as W4a4.product makes it; the controls are told N or M rounded down to whole tiles.
    pub fn run(self: *Gemm) !void {
        try self.launch(self.f, self.dev[7]);
    }

    /// The baseline's bytes on the same inputs and launch.
    pub fn replaced(self: *Gemm) ![]const u8 {
        try self.launch(self.base_f, self.base);
        return self.rig.bytes(self.base, self.shape.rows * self.shape.n * 2);
    }

    fn launch(self: *Gemm, f: cuda.Function, out: u64) !void {
        const x = self.shape;
        const w = cols(self.kind);
        var rows = x.rows;
        var n = x.n;
        if (self.control) {
            if (paired(self.kind)) rows -= rows % bm else n -= n % w;
        }
        if (rows > 0 and n > 0) {
            const rows_t = (rows + bm - 1) / bm;
            var a: cuda.Args = .{};
            for (self.dev[0..5]) |p| a.add(p);
            a.add(self.alpha[0]);
            a.add(self.dev[5]);
            a.add(self.dev[6]);
            a.add(self.alpha[1]);
            a.add(out);
            const b: usize = if (self.kind == .wide2 and x.k > 8192) 4 else band;
            for ([_]usize{ rows, n, x.k, @min(rows_t, b) }) |v| a.add(@as(c_int, @intCast(v)));
            const grid: u32 = @intCast(rows_t * ((n + w - 1) / w));
            try cuda.launch.launch(f, .{ .grid = .{ .x = grid }, .block = .{ .x = blockThreads(self.kind) }, .shared = smem(self.kind) }, self.rig.s, &a);
        }
        try self.rig.s.synchronize();
    }

    pub fn count(self: *Gemm) usize {
        return self.shape.rows * self.shape.n;
    }

    /// Column j of weight side s in float32 (each value exact), each weight input at every row input it meets.
    fn column(self: *const Gemm, s: usize, j: usize, out: []f32) void {
        const k = self.shape.k;
        const t = rowTerms(self.kind);
        for (out, 0..) |*v, i| v.* = self.value(self.wc[s][j * k / 2 ..], self.ws[s][j * k / 16 ..], i / (64 * t) * 64 + i % 64);
    }

    /// A job's columns, 8 at a time: float64 sums (or `sim`'s) of each row with them, through the epilogue.
    fn part(self: *const Gemm, job: *Job) void {
        const k = self.inputs();
        var j = job.j0;
        while (j < job.j1) : (j += 8) {
            for (0..self.sides()) |s| for (0..8) |q| self.column(s, j + q, job.col[(s * 8 + q) * k ..][0..k]);
            for (0..self.shape.rows) |r| for (0..8) |q| {
                const xr = self.deq[r * k ..][0..k];
                var sum: [2]f64 = .{ 0, 0 };
                var abs: [2]f64 = .{ 0, 0 };
                for (0..self.sides()) |s| {
                    const wr = job.col[(s * 8 + q) * k ..][0..k];
                    if (job.sim) |how| {
                        for (job.terms, xr, wr) |*t, u, v| t.* = @as(f64, u) * v;
                        sum[s] = contract.rows.sumIn(how.acc, how.order, job.terms);
                    } else {
                        const d = dot(xr, wr);
                        sum[s] = d[0];
                        abs[s] = d[1];
                    }
                }
                self.epilogue(r, r * self.shape.n + j + q, sum, abs, job);
            };
        }
    }

    /// alpha inv times each sum; SwiGLU: silu(gate) up in float64, and the interval the kernel may round to.
    fn epilogue(self: *const Gemm, r: usize, o: usize, sum: [2]f64, abs: [2]f64, job: *Job) void {
        const iv: f64 = if (self.token) self.inv[r] else 1;
        const al = [2]f64{ self.alpha[0], self.alpha[1] };
        const v = [2]f64{ al[0] * iv * sum[0], al[1] * iv * sum[1] };
        if (!paired(self.kind)) {
            job.out[o] = v[0];
            if (job.sim == null) job.mag[o] = @abs(al[0] * iv) * abs[0];
            return;
        }
        job.out[o] = silu(v[0]) * v[1];
        if (job.sim != null) return;
        job.mag[o] = 0;
        if (!std.math.isFinite(job.out[o])) return;
        // each sum within gamma(depth) of its terms (0 when exact), then alpha and inv in fp32, then bf16
        const depth = if (rowTerms(self.kind) == 2) stepDepth2(self.shape) else stepDepth(self.shape);
        const gam = if (self.exact) 0 else c.gamma(@floatFromInt(depth), eps);
        var ends: [2][2]f64 = undefined;
        for (&ends, v, abs, al) |*e, x, m, scale| {
            const work = @abs(scale * iv) * gam * m;
            const w = work + 3 * eps * (@abs(x) + work) + 0x1p-140;
            e.* = .{ bf16Edge(x - w, false), bf16Edge(x + w, true) };
        }
        // silu falls to its minimum at -1.27846 and rises after it
        const s0 = silu(ends[0][0]);
        const s1 = silu(ends[0][1]);
        const turn = -1.2784645427610738;
        const s_lo = if (ends[0][0] <= turn and turn <= ends[0][1]) silu(turn) else @min(s0, s1);
        const s_hi = @max(s0, s1);
        const p = [4]f64{ s_lo * ends[1][0], s_lo * ends[1][1], s_hi * ends[1][0], s_hi * ends[1][1] };
        var lo = @min(@min(p[0], p[1]), @min(p[2], p[3]));
        var hi = @max(@max(p[0], p[1]), @max(p[2], p[3]));
        // sigmoid_rn's expf (2 ulps), add and divide, then two fp32 products: 16 units; expf's range a floor
        const floor = 0x1p-100 * @max(@max(@abs(ends[1][0]), @abs(ends[1][1])), 1);
        lo -= 16 * eps * @abs(lo) + floor;
        hi += 16 * eps * @abs(hi) + floor;
        self.lo[o] = bf16Edge(lo, false);
        self.hi[o] = bf16Edge(hi, true);
    }

    /// Every output's float64 value and its sums' magnitude, over up to 8 threads of column ranges.
    pub fn reference(self: *Gemm, want: []f64, mag: []f64) !void {
        const a = self.rig.gpu.gpa;
        if (paired(self.kind)) {
            a.free(self.lo);
            a.free(self.hi);
            self.lo = &.{};
            self.hi = &.{};
            self.lo = try a.alloc(f64, want.len);
            self.hi = try a.alloc(f64, want.len);
            @memset(self.lo, 0);
            @memset(self.hi, 0);
        }
        return self.jobs(null, want, mag);
    }

    pub fn simulate(self: *Gemm, acc: c.Accum, order: g.Order, out: []f64) !void {
        return self.jobs(.{ .acc = acc, .order = order }, out, &.{});
    }

    fn jobs(self: *Gemm, sim: @FieldType(Job, "sim"), out: []f64, mag: []f64) !void {
        const a = self.rig.gpu.gpa;
        const k = self.inputs();
        const groups = self.shape.n / 8;
        const count_ = threads.count(threads.maximum, groups);
        const per = (groups + count_ - 1) / count_ * 8;
        var list: [threads.maximum]Job = undefined;
        const bufs = try a.alloc(f32, count_ * 16 * k);
        defer a.free(bufs);
        const terms = try a.alloc(f64, if (sim != null) count_ * k else 0);
        defer a.free(terms);
        var used: usize = 0;
        for (0..count_) |i| {
            const j0 = i * per;
            if (j0 >= self.shape.n) break;
            list[i] = .{ .t = self, .j0 = j0, .j1 = @min(j0 + per, self.shape.n), .sim = sim, .out = out, .mag = mag, .col = bufs[i * 16 * k ..][0 .. 16 * k], .terms = if (sim != null) terms[i * k ..][0..k] else &.{} };
            used += 1;
        }
        threads.run(Job, list[0..used], .normal);
    }

    /// SwiGLU: float64 to the interval's far bf16 end, so a far-end output reads 1.000 (GB10: holds at 0.05x error)
    pub fn bounds(self: *Gemm, want: []const f64, _: []const f64, allow: []f64) !void {
        if (!paired(self.kind)) return;
        for (allow, want, self.lo, self.hi) |*l, w, lo, hi| l.* = @max(@max(w - lo, hi - w), 0);
    }

    pub fn intervals(self: *Gemm, low: []f64, high: []f64) !void {
        if (!paired(self.kind)) {
            @memset(low, -std.math.floatMax(f64));
            @memset(high, std.math.floatMax(f64));
            return;
        }
        @memcpy(low, self.lo);
        @memcpy(high, self.hi);
    }
};

/// The ten kernels' registrations with their planted controls; on GPUs other than sm_12x the image does not load.
pub const Set = struct {
    mod: ?cuda.Module = null,
    pack: ?cuda.modelopt.Packer = null,
    quants: [6]quant.Quant = undefined,
    gemms: [12]Gemm = undefined,
    norms: ?cuda.norms.Norms = null,
    fuses: [7]fuse.Fuse = undefined,
    used: bool = false,

    pub fn add(self: *Set, gpu: tc.Gpu, s: cuda.Stream, kernels: *std.ArrayList(g.Kernel)) !void {
        if ((try gpu.ctx.capability()) / 10 != 12) return;
        self.mod = try cuda.Module.load(gpu.d, cuda.kernels.muse_glimmer_w4a4);
        self.pack = try cuda.modelopt.Packer.load(gpu.d);
        const m = &self.mod.?;
        for (&self.quants, 0..) |*q, i| {
            const mode: quant.Mode = @fromBackingInt(@intCast(i / 2));
            q.* = .{ .rig = .{ .gpu = gpu, .s = s }, .f = try m.function(quant.symbol(mode)), .mode = mode, .control = i % 2 == 1 };
        }
        for (&self.gemms, 0..) |*x, i| {
            const kind: Kind = @fromBackingInt(@intCast(i / 2));
            const f = try m.function(symbol(kind));
            try f.allowDynamicShared(smem(kind));
            const b = try m.function(baseline(kind));
            try b.allowDynamicShared(smem(kind));
            x.* = .{ .rig = .{ .gpu = gpu, .s = s }, .f = f, .base_f = b, .pack = &self.pack.?, .kind = kind, .control = i % 2 == 1 };
        }
        self.norms = try cuda.norms.Norms.load(gpu.d);
        const plants = [7]struct { fuse.Kind, fuse.Plant, bool }{ .{ .stored, .none, false }, .{ .served, .none, false }, .{ .served, .narrow, false }, .{ .stored, .short, false }, .{ .stored, .none, true }, .{ .served, .none, true }, .{ .served, .narrow, true } };
        for (&self.fuses, plants) |*x, p| {
            const f = try m.function(if (p[2]) "tf_mg4_rms_add_rms_quant2" else "tf_mg4_add_rms_quant2");
            x.* = .{ .rig = .{ .gpu = gpu, .s = s }, .f = f, .quant2 = try m.function("tf_mg4_quant_row2"), .norms = &self.norms.?, .kind = p[0], .plant = p[1], .pre = p[2] };
        }
        self.used = true;
        for (&self.quants) |*q| try kernels.append(gpu.gpa, q.kernel());
        for (&self.gemms) |*x| try kernels.append(gpu.gpa, x.kernel());
        for (&self.fuses) |*x| try kernels.append(gpu.gpa, x.kernel());
    }

    pub fn deinit(self: *Set) void {
        if (self.used) {
            for (&self.quants) |*q| q.deinit();
            for (&self.gemms) |*x| x.deinit();
            for (&self.fuses) |*x| x.deinit();
        }
        if (self.norms) |*n| n.unload();
        if (self.pack) |*p| p.unload();
        if (self.mod) |*m| m.unload();
    }
};
