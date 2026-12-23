//! FP64 reference and QK+KV-write contract case for Muse Glimmer 1.5 i8_wht CUDA kernels.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const rig_ = @import("contract_rig.zig");

const c = core.contract.spec;
const g = core.contract.gates;
const rows_ = core.contract.rows;

pub const head_dim: usize = 128;
pub const q_heads: usize = 32;
pub const kv_heads: usize = 2;
pub const q_width: usize = q_heads * head_dim;
pub const kv_width: usize = kv_heads * head_dim;
pub const page_tokens: usize = 512;
pub const gate_ld: usize = 2 * q_width;
pub const attn_scale: f32 = 1.0 / @sqrt(@as(f32, head_dim));
pub const pattn_smem: u32 = 4 * (64 * 128 + 64 * 4);
pub const layer_page_bytes: usize = page_tokens * (kv_width * 2 + kv_heads * 2 * 4);
const wht_scale_f64: f64 = 1.0 / @sqrt(@as(f64, head_dim));

pub const QkW = extern struct { q: u64, k: u64, bf16: i32 };
pub const AttnSegsI8 = extern struct {
    kc: [8]u64,
    vc: [8]u64,
    ks: [8]u64,
    vs: [8]u64,
    meta: [8]u64,
    pt: [8]u64,
    ps: i64,
    row0: [8]c_int,
    n: c_int,
};

pub fn wht128(v: *[head_dim]f64) void {
    var st: usize = 1;
    while (st < head_dim) : (st <<= 1) {
        var i: usize = 0;
        while (i < head_dim) : (i += st * 2) {
            for (0..st) |j| {
                const a = v[i + j];
                const b = v[i + j + st];
                v[i + j] = a + b;
                v[i + j + st] = a - b;
            }
        }
    }
    for (v) |*x| x.* *= wht_scale_f64;
}

fn sigmoidF64(x: f64) f64 {
    return 1.0 / (1.0 + @exp(-x));
}

pub fn attnDepth(shape: c.Shape) usize {
    return shape.k + shape.rows + head_dim;
}

fn noSums(_: c.Shape) usize {
    return 0;
}

const key_tile: usize = 64;

/// A prompt row's query as the kernel reads it: s8 codes, rounded in fp32, times the row's scale.
fn int8Query(q: []const u16, out: *[head_dim]f64) void {
    var m: f32 = 0.0;
    for (q) |x| {
        const a = @abs(@as(f32, @floatCast(c.fromBf16(x))));
        m = if (std.math.isNan(a) or std.math.isNan(m)) std.math.nan(f32) else @max(m, a);
    }
    if (!std.math.isFinite(m)) return for (out) |*o| {
        o.* = std.math.nan(f64);
    };
    const inv: f32 = if (m > 0.0) 127.0 / m else 0.0;
    for (q, out) |x, *o| {
        const magic: f32 = 12582912.0;
        const code = @mulAdd(f32, @floatCast(c.fromBf16(x)), inv, magic) - magic;
        o.* = @as(f64, code) * @as(f64, m) / 127.0;
    }
}

/// Prompt weights times value scales as the kernel's UINT8 codes: each 64-key tile rounds to 1/255 of its largest.
fn uint8Weights(w: []f64) void {
    var at: usize = 0;
    while (at < w.len) : (at += key_tile) {
        const tile = w[at..@min(w.len, at + key_tile)];
        var m: f64 = 0.0;
        for (tile) |x| m = if (std.math.isNan(x) or std.math.isNan(m)) std.math.nan(f64) else @max(m, x);
        if (!std.math.isFinite(m)) {
            @memset(tile, m);
        } else if (m > 0.0) {
            for (tile) |*x| x.* = @round(x.* * 255.0 / m) * m / 255.0;
        }
    }
}

pub const Codes = enum { exact, int8 };

/// FP64 reference for causal attention over i8_wht K/V + inverse WHT-128 (+ optional sigmoid gate).
pub fn refAttnRow(
    codes: Codes,
    q_row: []const u16,
    kc: []const i8,
    vc: []const i8,
    ks: []const f32,
    vs: []const f32,
    gate_row: ?[]const u16,
    limit: usize,
    want: []f64,
    mag: []f64,
) void {
    const group = q_heads / kv_heads;
    const sc64: f64 = attn_scale;
    for (0..q_heads) |h| {
        const hk = h / group;
        var qv: [head_dim]f64 = undefined;
        const q = q_row[h * head_dim ..][0..head_dim];
        if (codes == .int8) int8Query(q, &qv) else for (&qv, q) |*x, b| {
            x.* = c.fromBf16(b);
        }
        var max_s: f64 = -std.math.inf(f64);
        var scores_buf: [2048]f64 = undefined;
        const scores = scores_buf[0..limit];
        for (0..limit) |k| {
            const kbase = (k * kv_heads + hk) * head_dim;
            var dot: f64 = 0.0;
            for (0..head_dim) |d| dot += qv[d] * @as(f64, @floatFromInt(kc[kbase + d]));
            const s = dot * (@as(f64, ks[k * kv_heads + hk]) * sc64);
            scores[k] = s;
            if (std.math.isNan(s) or std.math.isNan(max_s)) {
                max_s = std.math.nan(f64);
            } else if (s > max_s) {
                max_s = s;
            }
        }
        var den: f64 = 0.0;
        var out: [head_dim]f64 = @splat(0.0);
        var amag: [head_dim]f64 = @splat(0.0);
        for (scores, 0..) |*s, k| {
            const p = @exp(s.* - max_s);
            den += p;
            s.* = p * @as(f64, vs[k * kv_heads + hk]);
        }
        if (codes == .int8) uint8Weights(scores);
        for (scores, 0..) |pv, k| {
            const vbase = (k * kv_heads + hk) * head_dim;
            for (0..head_dim) |d| {
                const term = pv * @as(f64, @floatFromInt(vc[vbase + d]));
                out[d] += term;
                amag[d] += @abs(term);
            }
        }
        var wht_l1: f64 = 0.0;
        var amag_sum: f64 = 0.0;
        for (0..head_dim) |d| {
            out[d] /= den;
            wht_l1 += @abs(out[d]);
            amag_sum += amag[d] / @abs(den);
        }
        wht128(&out);
        const m_val = @max(wht_l1, amag_sum) * wht_scale_f64;
        for (0..head_dim) |d| {
            var y = out[d];
            var ym = m_val;
            if (gate_row) |gr| {
                const sg = sigmoidF64(c.fromBf16(gr[h * head_dim + d]));
                y *= sg;
                ym *= @abs(sg);
            }
            want[h * head_dim + d] = y;
            mag[h * head_dim + d] = ym;
        }
    }
}

/// Gate 4 stress K/V fill: identical keys (all p=1) and mirrored V cancellation over `n_vis` keys, exact in `codes`.
pub fn fillStressKv(codes: Codes, n_vis: usize, kc: []i8, vc: []i8, ks: []f32, vs: []f32) void {
    @memset(kc, 0);
    @memset(ks, 1.0);
    @memset(vc, 0);
    @memset(vs, 0.0);
    const h = n_vis / 2;
    const top: f32 = if (codes == .int8) 63.75 else 64.0;
    for (0..h) |i| {
        for (0..kv_heads) |kh| {
            const p0 = i * kv_heads + kh;
            const p1 = (h + i) * kv_heads + kh;
            if (i < 32) {
                vs[p0] = 1.0;
                vs[p1] = 1.0;
                @memset(vc[p0 * head_dim ..][0..head_dim], 3);
                @memset(vc[p1 * head_dim ..][0..head_dim], -2);
            } else {
                const code: i8 = @intCast(65 + 2 * (i % 31));
                vs[p0] = top;
                vs[p1] = top;
                @memset(vc[p0 * head_dim ..][0..head_dim], code);
                @memset(vc[p1 * head_dim ..][0..head_dim], -code);
            }
        }
    }
}

/// Gate 4 simulator for uniform-score (p=1) stress rows in accumulator `acc` and summation `order`.
pub fn simAttnRow(
    codes: Codes,
    vc: []const i8,
    vs: []const f32,
    gate_row: ?[]const u16,
    limit: usize,
    acc: c.Accum,
    order: g.Order,
    out_row: []f64,
) void {
    const group = q_heads / kv_heads;
    var ones_buf: [2048]f64 = undefined;
    var terms_buf: [2048]f64 = undefined;
    const ones = ones_buf[0..limit];
    const terms = terms_buf[0..limit];
    @memset(ones, 1.0);
    const den = rows_.sumIn(acc, order, ones);
    for (0..kv_heads) |kh| {
        var vec: [head_dim]f64 = undefined;
        var w_buf: [2048]f64 = undefined;
        const w = w_buf[0..limit];
        for (w, 0..) |*x, k| x.* = vs[k * kv_heads + kh];
        if (codes == .int8) uint8Weights(w);
        for (0..head_dim) |d| {
            for (0..limit) |k| terms[k] = @as(f64, @floatFromInt(vc[(k * kv_heads + kh) * head_dim + d])) * w[k];
            vec[d] = rows_.sumIn(acc, order, terms) / den;
        }
        wht128(&vec);
        for (0..group) |gh| {
            const h = kh * group + gh;
            for (0..head_dim) |d| {
                const y = vec[d];
                out_row[h * head_dim + d] = if (gate_row) |gr| y * sigmoidF64(c.fromBf16(gr[h * head_dim + d])) else y;
            }
        }
    }
}

/// Contract case for fused NoPE QK-norm + WHT-128 + paged INT8 K/V cache write (`tf_mg_qk_kv_i8_wht`).
pub const QkKvCase = struct {
    rig: rig_.Rig,
    fn_k: cuda.Function,
    control: bool = false,
    arena: ?std.heap.ArenaAllocator = null,
    shape: c.Shape = undefined,
    q_in: []u16 = &.{},
    k_in: []u16 = &.{},
    v_in: []u16 = &.{},
    nw: []f32 = &.{},
    pt: []i32 = &.{},
    meta: [2]i32 = .{ 0, 0 },
    dev_q: u64 = 0,
    dev_k: u64 = 0,
    dev_v: u64 = 0,
    dev_nw: u64 = 0,
    dev_meta: u64 = 0,
    dev_pt: u64 = 0,
    out_q: u64 = 0,
    out_arena: u64 = 0,
    np: usize = 0,
    msg: [240]u8 = undefined,

    const vt = g.hooks(QkKvCase);
    const served = [_]c.Shape{
        .{ .rows = 1, .n = q_heads, .k = 0 },
        .{ .rows = 16, .n = q_heads, .k = 505 },
        .{ .rows = 65, .n = q_heads, .k = 513 },
    };

    pub fn kernel(self: *QkKvCase) g.Kernel {
        return .{
            .spec = .{
                .name = if (self.control) "control: muse_glimmer_kv8 tf_mg_qk_kv_i8_wht wrong eps" else "cuda muse_glimmer_kv8 tf_mg_qk_kv_i8_wht",
                .accum = .none,
                .depth = noSums,
                .out = .raw,
                .nan = .{ .stated = "NaN/+Inf/-Inf Q/K/V propagate into non-finite Q output and non-finite K/V scales" },
                .tiles = .{ .{ .size = 1 }, .{}, .{ .size = 512 } },
                .served = &served,
            },
            .ctx = self,
            .vt = &vt,
            .control = if (self.control) .shapes else null,
        };
    }

    pub fn deinit(self: *QkKvCase) void {
        if (self.arena) |*a| a.deinit();
        self.rig.deinit();
    }

    pub fn count(self: *const QkKvCase) usize {
        return self.shape.rows * q_width * 2 + self.np * layer_page_bytes;
    }

    pub fn reference(_: *QkKvCase, want: []f64, mag: []f64) !void {
        @memset(want, 0);
        @memset(mag, 0);
    }

    pub fn prepare(self: *QkKvCase, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.rows > 128 or shape.n != q_heads or shape.k > 1024) return false;
        self.rig.reset();
        if (self.arena) |*a| a.deinit();
        self.arena = .init(self.rig.gpu.gpa);
        const a = self.arena.?.allocator();
        self.shape = shape;
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const rows = shape.rows;
        self.q_in = try a.alloc(u16, rows * q_width);
        self.k_in = try a.alloc(u16, rows * kv_width);
        self.v_in = try a.alloc(u16, rows * kv_width);
        self.nw = try a.alloc(f32, 2 * head_dim);
        for (self.q_in) |*x| x.* = c.toBf16(rng.floatNorm(f32) * 0.7);
        for (self.k_in) |*x| x.* = c.toBf16(rng.floatNorm(f32) * 0.7);
        for (self.v_in) |*x| x.* = c.toBf16(rng.floatNorm(f32) * 0.7);
        for (self.nw[0..head_dim]) |*x| x.* = 3.87;
        for (self.nw[head_dim..]) |*x| x.* = 1.0;
        if (fill == .stress) {
            for (self.v_in) |*x| x.* = c.toBf16(rng.floatNorm(f32) * 1e10);
        } else if (fill == .nonfinite) {
            self.q_in[0] = c.toBf16(std.math.nan(f32));
            self.k_in[0] = c.toBf16(std.math.inf(f32));
            self.v_in[head_dim] = c.toBf16(-std.math.inf(f32));
        }
        const total = shape.k + rows;
        self.np = (total + page_tokens - 1) / page_tokens;
        self.pt = try a.alloc(i32, self.np);
        for (self.pt, 0..) |*v, i| v.* = @intCast(self.np - 1 - i);
        self.meta = .{ @intCast(shape.k), 0 };
        self.dev_q = try self.rig.input(std.mem.sliceAsBytes(self.q_in));
        self.dev_k = try self.rig.input(std.mem.sliceAsBytes(self.k_in));
        self.dev_v = try self.rig.input(std.mem.sliceAsBytes(self.v_in));
        self.dev_nw = try self.rig.input(std.mem.sliceAsBytes(self.nw));
        self.dev_meta = try self.rig.input(std.mem.sliceAsBytes(&self.meta));
        self.dev_pt = try self.rig.input(std.mem.sliceAsBytes(self.pt));
        self.out_q = try self.rig.output(rows * q_width * 2);
        self.out_arena = try self.rig.output(self.np * layer_page_bytes);
        return true;
    }

    pub fn run(self: *QkKvCase) !void {
        const rows = self.shape.rows;
        const cb = page_tokens * kv_width;
        const sb = page_tokens * kv_heads * 4;
        var sg = std.mem.zeroes(AttnSegsI8);
        sg.kc[0] = self.out_arena;
        sg.vc[0] = self.out_arena + cb;
        sg.ks[0] = self.out_arena + 2 * cb;
        sg.vs[0] = self.out_arena + 2 * cb + sb;
        sg.meta[0] = self.dev_meta;
        sg.pt[0] = self.dev_pt;
        sg.ps = @intCast(layer_page_bytes);
        sg.row0[0] = 0;
        sg.n = 1;
        const src: cuda.qk_rows.Src = .{
            .q = self.dev_q,
            .q_ld = @intCast(q_width),
            .q_hs = head_dim,
            .k = self.dev_k,
            .k_ld = @intCast(kv_width),
            .k_hs = head_dim,
            .v = self.dev_v,
            .v_ld = @intCast(kv_width),
            .v_hs = head_dim,
        };
        const nw: QkW = .{ .q = self.dev_nw, .k = self.dev_nw + head_dim * 4, .bf16 = 0 };
        const eps: f32 = if (self.control) 10.0 else 1e-6;
        var a: cuda.Args = .{};
        a.add(src);
        a.add(nw);
        a.add(sg);
        a.add(self.out_q);
        a.add(@as(i64, @intCast(q_width)));
        a.add(@as(c_int, q_heads));
        a.add(@as(c_int, kv_heads));
        a.add(eps);
        try cuda.launch.launch(self.fn_k, .{ .grid = .{ .x = @intCast(rows), .y = (q_heads + 2 * kv_heads + 3) / 4, .z = 1 }, .block = .{ .x = 128 } }, self.rig.s, &a);
        try self.rig.s.synchronize();
    }

    pub fn check(self: *QkKvCase, _: g.Gate) !?[]const u8 {
        const raw = try self.rig.outputBytes();
        const q_bytes = self.shape.rows * q_width * 2;
        const got_q = raw[0..q_bytes];
        const got_arena = raw[q_bytes..];
        const cb = page_tokens * kv_width;
        const sb = page_tokens * kv_heads * 4;
        for (0..self.shape.rows) |r| {
            for (0..q_heads) |h| {
                var v: [head_dim]f64 = undefined;
                var ss: f64 = 0.0;
                for (0..head_dim) |d| {
                    v[d] = c.fromBf16(self.q_in[(r * q_heads + h) * head_dim + d]);
                    ss += v[d] * v[d];
                }
                const rstd = 1.0 / @sqrt(ss / @as(f64, head_dim) + 1e-6);
                for (0..head_dim) |d| v[d] = v[d] * rstd * @as(f64, self.nw[d]);
                wht128(&v);
                for (0..head_dim) |d| {
                    const idx = (r * q_heads + h) * head_dim + d;
                    const got = c.read(.bf16, got_q, idx);
                    const want = v[d];
                    if (c.classOf(want) != .finite) {
                        if (c.classOf(got) == .finite) return try std.fmt.bufPrint(&self.msg, "q nonfinite missed at ({d},{d},{d})", .{ r, h, d });
                    } else if (@abs(got - want) > 0.03 * @max(1.0, @abs(want))) {
                        return try std.fmt.bufPrint(&self.msg, "q mismatch at ({d},{d},{d}): got {d} want {d}", .{ r, h, d, got, want });
                    }
                }
            }
            const pos = self.shape.k + r;
            const pg: usize = @intCast(self.pt[pos / page_tokens]);
            const into = pos % page_tokens;
            const pbase = pg * layer_page_bytes;
            for ([_]bool{ false, true }) |is_v| {
                for (0..kv_heads) |kh| {
                    var v: [head_dim]f64 = undefined;
                    var ss: f64 = 0.0;
                    const src = if (is_v) self.v_in else self.k_in;
                    for (0..head_dim) |d| {
                        v[d] = c.fromBf16(src[(r * kv_heads + kh) * head_dim + d]);
                        ss += v[d] * v[d];
                    }
                    if (!is_v) {
                        const rstd = 1.0 / @sqrt(ss / @as(f64, head_dim) + 1e-6);
                        for (0..head_dim) |d| v[d] = v[d] * rstd * @as(f64, self.nw[head_dim + d]);
                    }
                    wht128(&v);
                    var amax: f64 = 0.0;
                    var nonfin = false;
                    for (0..head_dim) |d| {
                        if (!std.math.isFinite(v[d])) nonfin = true else amax = @max(amax, @abs(v[d]));
                    }
                    const sc_off = pbase + 2 * cb + (if (is_v) sb else 0) + (into * kv_heads + kh) * 4;
                    const got_sc = std.mem.bytesToValue(f32, got_arena[sc_off..][0..4]);
                    const c_off = pbase + (if (is_v) cb else 0) + (into * kv_heads + kh) * head_dim;
                    if (nonfin) {
                        if (std.math.isFinite(got_sc)) return try std.fmt.bufPrint(&self.msg, "kv scale nonfinite missed at row {d}", .{r});
                        if (got_arena[c_off] == 0) return try std.fmt.bufPrint(&self.msg, "kv nonfinite code zero at row {d}", .{r});
                    } else {
                        const want_sc = amax / 127.0;
                        if (@abs(@as(f64, got_sc) - want_sc) > 1e-3 * @max(1.0, want_sc)) {
                            return try std.fmt.bufPrint(&self.msg, "kv scale mismatch at row {d}: got {d} want {d}", .{ r, got_sc, want_sc });
                        }
                        for (0..head_dim) |d| {
                            const got_c: i8 = @bitCast(got_arena[c_off + d]);
                            const deq = @as(f64, @floatFromInt(got_c)) * @as(f64, got_sc);
                            if (@abs(deq - v[d]) > 0.025 * @max(amax, 1e-4)) {
                                return try std.fmt.bufPrint(&self.msg, "kv deq mismatch at ({d},{d},{d}): got {d} want {d}", .{ r, kh, d, deq, v[d] });
                            }
                        }
                    }
                }
            }
        }
        return null;
    }
};
