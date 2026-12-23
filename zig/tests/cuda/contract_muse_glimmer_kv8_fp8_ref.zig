//! FP64 reference and QK+KV-write contract case for Muse Glimmer 1.5 fp8_wht CUDA kernels (sm_89+).
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const rig_ = @import("contract_rig.zig");
const ref = @import("contract_muse_glimmer_kv8_ref.zig");

const c = core.contract.spec;
const g = core.contract.gates;
const rows_ = core.contract.rows;
const fp8 = core.quant.fp8;

pub const head_dim = ref.head_dim;
pub const q_heads = ref.q_heads;
pub const kv_heads = ref.kv_heads;
pub const q_width = ref.q_width;
pub const kv_width = ref.kv_width;
pub const page_tokens = ref.page_tokens;
pub const gate_ld = ref.gate_ld;
pub const attn_scale = ref.attn_scale;
pub const pattn_fp8_smem: u32 = (6144 + 64 + 1) * 16;
pub const fp8_layer_page_bytes: usize = page_tokens * kv_width * 2;
const wht_scale_f64: f64 = 1.0 / @sqrt(@as(f64, head_dim));

fn sigmoidF64(x: f64) f64 {
    return 1.0 / (1.0 + @exp(-x));
}

fn noSums(_: c.Shape) usize {
    return 0;
}

/// OCP E4M3 encode for test fills (nearest even, saturating at 448; NaN -> 0x7f).
pub fn packE4m3(x: f32) u8 {
    const bits: u32 = @bitCast(x);
    const sign: u8 = @intCast((bits >> 24) & 0x80);
    const a = bits & 0x7FFFFFFF;
    if (a > 0x7F800000) return sign | 0x7F;
    if (a >= 0x43E00000) return sign | 0x7E;
    if (a >= 0x3C800000) {
        const r = (a + 0x7FFFF + ((a >> 20) & 1)) & 0xFFF00000;
        return sign | @as(u8, @intCast(((r >> 23) - 120) << 3 | ((r >> 20) & 7)));
    }
    const e = a >> 23;
    if (e == 0 or e < 141 - 40) return sign;
    const s: u6 = @intCast(141 - e);
    const m: u64 = (a & 0x7FFFFF) | 0x800000;
    const half = @as(u64, 1) << (s - 1);
    const rem = m & ((@as(u64, 1) << s) - 1);
    var n = m >> s;
    if (rem > half or (rem == half and n & 1 == 1)) n += 1;
    return sign | @as(u8, @intCast(n));
}

/// FP64 reference for causal attention over unscaled fp8_wht K/V + inverse WHT-128 (+ optional sigmoid gate).
pub fn refAttnRowFp8(
    quant_qp: bool,
    q_row: []const u16,
    kc: []const u8,
    vc: []const u8,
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
        for (&qv, q) |*x, b| {
            const qf = c.fromBf16(b);
            x.* = if (quant_qp) (if (std.math.isFinite(qf)) fp8.toE4m3(qf) else std.math.nan(f64)) else qf;
        }
        var max_s: f64 = -std.math.inf(f64);
        var scores_buf: [2048]f64 = undefined;
        const scores = scores_buf[0..limit];
        for (0..limit) |k| {
            const kbase = (k * kv_heads + hk) * head_dim;
            var dot: f64 = 0.0;
            for (0..head_dim) |d| dot += qv[d] * fp8.e4m3(kc[kbase + d]);
            const s = dot * sc64;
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
            const pw = if (quant_qp and std.math.isFinite(p)) fp8.toE4m3(p * 256.0) / 256.0 else p;
            const vbase = (k * kv_heads + hk) * head_dim;
            for (0..head_dim) |d| {
                const term = pw * fp8.e4m3(vc[vbase + d]);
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
        ref.wht128(&out);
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

/// Gate 4 stress K/V fill for E4M3: identical keys (all p=1, exact 256 in E4M3) and large mirrored V cancellation.
pub fn fillStressFp8(n_vis: usize, kc: []u8, vc: []u8) void {
    @memset(kc, 0);
    @memset(vc, 0);
    const h = n_vis / 2;
    const big = [_]u8{ 0x78, 0x7a, 0x7c, 0x7e }; // 256, 320, 384, 448 (exact in E4M3)
    for (0..h) |i| {
        for (0..kv_heads) |kh| {
            const p0 = i * kv_heads + kh;
            const p1 = (h + i) * kv_heads + kh;
            if (i < 32) {
                @memset(vc[p0 * head_dim ..][0..head_dim], 0x44); // +3.0
                @memset(vc[p1 * head_dim ..][0..head_dim], 0xc0); // -2.0
            } else {
                const code = big[i & 3];
                @memset(vc[p0 * head_dim ..][0..head_dim], code);
                @memset(vc[p1 * head_dim ..][0..head_dim], code | 0x80);
            }
        }
    }
}

pub fn simAttnRowFp8(vc: []const u8, gate_row: ?[]const u16, limit: usize, acc: c.Accum, order: g.Order, out_row: []f64) void {
    const group = q_heads / kv_heads;
    var ones_buf: [2048]f64 = undefined;
    var terms_buf: [2048]f64 = undefined;
    const ones = ones_buf[0..limit];
    const terms = terms_buf[0..limit];
    @memset(ones, 1.0);
    const den = rows_.sumIn(acc, order, ones);
    for (0..kv_heads) |kh| {
        var vec: [head_dim]f64 = undefined;
        for (0..head_dim) |d| {
            for (0..limit) |k| terms[k] = fp8.e4m3(vc[(k * kv_heads + kh) * head_dim + d]);
            vec[d] = rows_.sumIn(acc, order, terms) / den;
        }
        ref.wht128(&vec);
        for (0..group) |gh| {
            const h = kh * group + gh;
            for (0..head_dim) |d| {
                const y = vec[d];
                out_row[h * head_dim + d] = if (gate_row) |gr| y * sigmoidF64(c.fromBf16(gr[h * head_dim + d])) else y;
            }
        }
    }
}

/// Contract case for `tf_mg_qk_kv_fp8_wht`: NoPE QK-norm + WHT-128 + paged FP8 E4M3 K/V write.
pub const QkKvFp8Case = struct {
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
    dev: [6]u64 = @splat(0),
    out_q: u64 = 0,
    out_arena: u64 = 0,
    np: usize = 0,
    msg: [240]u8 = undefined,

    const vt = g.hooks(QkKvFp8Case);
    const served = [_]c.Shape{
        .{ .rows = 1, .n = q_heads, .k = 0 },
        .{ .rows = 16, .n = q_heads, .k = 505 },
        .{ .rows = 65, .n = q_heads, .k = 513 },
    };

    pub fn kernel(self: *QkKvFp8Case) g.Kernel {
        return .{
            .spec = .{
                .name = if (self.control) "control: muse_glimmer_kv8 tf_mg_qk_kv_fp8_wht wrong eps" else "cuda muse_glimmer_kv8 tf_mg_qk_kv_fp8_wht",
                .accum = .none,
                .depth = noSums,
                .out = .raw,
                .nan = .{ .stated = "NaN/+Inf/-Inf Q/K/V propagate into non-finite Q output and E4M3 NaN (0x7f) K/V codes" },
                .tiles = .{ .{ .size = 1 }, .{}, .{ .size = 512 } },
                .served = &served,
            },
            .ctx = self,
            .vt = &vt,
            .control = if (self.control) .shapes else null,
        };
    }

    pub fn deinit(self: *QkKvFp8Case) void {
        if (self.arena) |*a| a.deinit();
        self.rig.deinit();
    }

    pub fn count(self: *const QkKvFp8Case) usize {
        return self.shape.rows * q_width * 2 + self.np * fp8_layer_page_bytes;
    }

    pub fn reference(_: *QkKvFp8Case, want: []f64, mag: []f64) !void {
        @memset(want, 0);
        @memset(mag, 0);
    }

    pub fn prepare(self: *QkKvFp8Case, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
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
            for (self.v_in) |*x| x.* = c.toBf16(rng.floatNorm(f32) * 200.0);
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
        self.dev[0] = try self.rig.input(std.mem.sliceAsBytes(self.q_in));
        self.dev[1] = try self.rig.input(std.mem.sliceAsBytes(self.k_in));
        self.dev[2] = try self.rig.input(std.mem.sliceAsBytes(self.v_in));
        self.dev[3] = try self.rig.input(std.mem.sliceAsBytes(self.nw));
        self.dev[4] = try self.rig.input(std.mem.sliceAsBytes(&self.meta));
        self.dev[5] = try self.rig.input(std.mem.sliceAsBytes(self.pt));
        self.out_q = try self.rig.output(rows * q_width * 2);
        self.out_arena = try self.rig.output(self.np * fp8_layer_page_bytes);
        return true;
    }

    pub fn run(self: *QkKvFp8Case) !void {
        const cb = page_tokens * kv_width;
        var sg = std.mem.zeroes(ref.AttnSegsI8);
        sg.kc[0] = self.out_arena;
        sg.vc[0] = self.out_arena + cb;
        sg.meta[0] = self.dev[4];
        sg.pt[0] = self.dev[5];
        sg.ps = @intCast(fp8_layer_page_bytes);
        sg.row0[0] = 0;
        sg.n = 1;
        const src: cuda.qk_rows.Src = .{
            .q = self.dev[0],
            .q_ld = @intCast(q_width),
            .q_hs = head_dim,
            .k = self.dev[1],
            .k_ld = @intCast(kv_width),
            .k_hs = head_dim,
            .v = self.dev[2],
            .v_ld = @intCast(kv_width),
            .v_hs = head_dim,
        };
        const nw: ref.QkW = .{ .q = self.dev[3], .k = self.dev[3] + head_dim * 4, .bf16 = 0 };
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
        try cuda.launch.launch(self.fn_k, .{ .grid = .{ .x = @intCast(self.shape.rows), .y = (q_heads + 2 * kv_heads + 3) / 4, .z = 1 }, .block = .{ .x = 128 } }, self.rig.s, &a);
        try self.rig.s.synchronize();
    }

    pub fn check(self: *QkKvFp8Case, _: g.Gate) !?[]const u8 {
        const raw = try self.rig.outputBytes();
        const q_bytes = self.shape.rows * q_width * 2;
        const got_q = raw[0..q_bytes];
        const got_arena = raw[q_bytes..];
        const cb = page_tokens * kv_width;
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
                ref.wht128(&v);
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
            const pbase = pg * fp8_layer_page_bytes;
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
                    ref.wht128(&v);
                    const c_off = pbase + (if (is_v) cb else 0) + (into * kv_heads + kh) * head_dim;
                    for (0..head_dim) |d| {
                        const code = got_arena[c_off + d];
                        const got = fp8.e4m3(code);
                        if (!std.math.isFinite(v[d])) {
                            if (code & 0x7f != 0x7f) return try std.fmt.bufPrint(&self.msg, "kv fp8 nonfinite missed at ({d},{d},{d}): 0x{x}", .{ r, kh, d, code });
                        } else {
                            const want = fp8.toE4m3(v[d]);
                            if (!std.math.isFinite(got) or @abs(got - want) > 0.125 * @max(@abs(want), 0.125) + 0.02) {
                                return try std.fmt.bufPrint(&self.msg, "kv fp8 mismatch at ({d},{d},{d}): got {d} want {d}", .{ r, kh, d, got, want });
                            }
                        }
                    }
                }
            }
        }
        return null;
    }
};
