//! Muse Glimmer attention's contract inputs (pages, rows) and their float64 reference, apart from any device code.
const std = @import("std");
const core = @import("core");
const mg = @import("hip").mg_attention;
const fp8 = @import("contract_mg_attn_fp8.zig");

const c = core.contract.spec;
const g = core.contract.gates;

const d = mg.d;
const page = mg.page;
const kv_row = mg.kv_width;
const q_row = mg.q_width;
const nan = std.math.nan(f64);
const inf = std.math.inf(f64);

/// The products a prefill runs: BF16, FP8 over the FP8 cache (f8mm) or INT8 over the WHT INT8 cache (i8mm).
pub const Math = enum { bf16, f8mm, i8mm };

/// The softmax scale the rows run at: 1 / sqrt(128) in fp32.
pub const scale: f32 = 1.0 / @sqrt(@as(f32, d));
/// Stress inputs: q and k zero, so each visible key weighs one; every row sees all of its sequence's nonzero V.
const stress_v = 255;

/// Stress V `i` keys into the shared span: 255, 253, 251 (f8mm: 225, 195, 169; i8mm: 255), negated in turn, then 1.
fn stressV(i: usize, len: usize, math: Math) f64 {
    const n = (len - 1) / 6 * 6;
    if (i >= n) return if (i == n) 1 else 0;
    const cycle: [3]f64 = switch (math) {
        .bf16 => .{ stress_v, stress_v - 2, stress_v - 4 },
        .f8mm => .{ 225, 195, 169 },
        .i8mm => @splat(stress_v), // uint8 P is exact where a tile's V scales are equal
    };
    return if (i < n / 2) cycle[i % 3] else -cycle[(i + 1) % 3];
}

/// Rows of one or more sequences over their pages, as host values and as the device lays them out.
pub const Fixture = struct {
    window: u32,
    cache: mg.Cache,
    wrap: u32,
    table_ld: u32,
    count: u32,
    fill: g.Fill,
    meta: []mg.RowMeta,
    /// Per sequence: its first held position, its held positions (whole pages) and one past its last row.
    first: []u32,
    held: []u32,
    end: []u32,
    /// Per sequence: [held][2 KV heads][128] bf16 bits by position from `first`.
    k: [][]u16,
    v: [][]u16,
    q: []u16,
    gate: []u16,
    tables: []u32,
    kpool: []u16,
    vpool: []u16,
    /// FP8: per sequence [held][2][128] e4m3 bytes and [held][2] scales; the pools as the device lays them out.
    k8: [][]u8 = &.{},
    v8: [][]u8 = &.{},
    ks: [][]f32 = &.{},
    vs: [][]f32 = &.{},
    kbytes: []u8 = &.{},
    vbytes: []u8 = &.{},
    kscale: []f32 = &.{},
    vscale: []f32 = &.{},
    /// f8mm reads the FP8 cache with Q and P at e4m3, i8mm the INT8 one with Q at int16 (or int8) and P at uint8.
    math: Math = .bf16,

    /// Element e of key p's K (or V) for KV head h as the kernels read it: BF16, or byte x scale.
    pub fn elem(f: *const Fixture, comptime which: enum { k, v }, s: usize, p: usize, h: usize, e: usize) f64 {
        const i = f.at(s, p, h) + e;
        if (f.cache == .bf16) return val(if (which == .k) f.k[s][i] else f.v[s][i]);
        const sc = if (which == .k) f.ks[s] else f.vs[s];
        const b = if (which == .k) f.k8[s][i] else f.v8[s][i];
        const raw: f64 = if (f.cache == .i8_wht) @floatFromInt(@as(i8, @bitCast(b))) else fp8.decode(b);
        return raw * sc[(p - f.first[s]) * mg.kv_heads + h];
    }

    fn at(f: *const Fixture, s: usize, p: usize, h: usize) usize {
        return ((p - f.first[s]) * mg.kv_heads + h) * d;
    }

    /// The page holding position p of sequence s.
    pub fn pageOf(f: *const Fixture, s: usize, p: usize) u32 {
        const t = p / page;
        return f.tables[s * f.table_ld + if (f.wrap > 0) t % f.wrap else t];
    }

    pub fn seqs(f: *const Fixture) usize {
        return f.first.len;
    }

    /// f8mm's lift c of a row's tile at t0: 2^c times its visible keys' largest V scale is at most 448, |c| <= 64.
    pub fn lift(f: *const Fixture, s: usize, h: usize, lo: usize, pos: usize, t0: usize) i32 {
        var vmax: f32 = 0;
        for (@max(lo, t0)..@min(pos, t0 + page - 1) + 1) |p| {
            const v = f.vs[s][(p - f.first[s]) * mg.kv_heads + h];
            if (!std.math.isNan(v)) vmax = @max(vmax, v);
        }
        if (!(vmax > 0 and vmax < std.math.inf(f32))) return 0;
        const u: u32 = @bitCast(vmax);
        const lc = 8 - (@as(i32, @intCast(u >> 23)) - 127) - @as(i32, @intFromBool(u & 0x7fffff > 0x600000));
        return std.math.clamp(lc, -64, 64);
    }

    /// f8mm's weight-1 V term of key p, dim e: 2^c x its V scale at e4m3, over 2^c, times its byte.
    fn liftedV(f: *const Fixture, s: usize, p: usize, h: usize, e: usize, lo: usize, pos: usize) f64 {
        const lc = f.lift(s, h, lo, pos, p / page * page);
        const vs = f.vs[s][(p - f.first[s]) * mg.kv_heads + h];
        const pq = fp8.decode(fp8.encode(std.math.ldexp(vs, lc)));
        return std.math.ldexp(pq, -lc) * fp8.decode(f.v8[s][f.at(s, p, h) + e]);
    }
};

/// `rows` rows of up to `per` consecutive positions a sequence, the sequence s ending at last - 37 s.
pub fn decodeRows(a: std.mem.Allocator, rows: usize, per: usize, last: usize) ![]mg.RowMeta {
    const meta = try a.alloc(mg.RowMeta, rows);
    for (meta, 0..) |*m, i| {
        const s = i / per;
        const n = @min(per, rows - s * per);
        m.* = .{ .pos = @intCast(last - 37 * s - (n - 1) + i % per), .seq = @intCast(s) };
    }
    return meta;
}

/// One sequence's rows at positions p0 .. p0 + rows - 1.
pub fn prefillRows(a: std.mem.Allocator, rows: usize, p0: usize) ![]mg.RowMeta {
    const meta = try a.alloc(mg.RowMeta, rows);
    for (meta, 0..) |*m, i| m.* = .{ .pos = @intCast(p0 + i), .seq = 0 };
    return meta;
}

fn bits(v: f64) u16 {
    return c.toBf16(@floatCast(v));
}

fn val(b: u16) f64 {
    return c.fromBf16(b);
}

/// A non-finite value by index: NaN, +inf, -inf in turn.
fn odd(i: usize) f64 {
    return switch (i % 3) {
        0 => nan,
        1 => inf,
        else => -inf,
    };
}

/// The pages, tables and values of `meta`'s sequences: masked keys hold non-finite values when fill is nonfinite.
pub fn build(a: std.mem.Allocator, meta: []mg.RowMeta, window: u32, cache: mg.Cache, math: Math, gated: bool, fill: g.Fill, seed: u64) !Fixture {
    var prng = std.Random.DefaultPrng.init(seed);
    const rng = prng.random();
    var nseq: usize = 0;
    for (meta) |m| nseq = @max(nseq, @as(usize, @intCast(m.seq)) + 1);
    var f: Fixture = .{ .window = window, .cache = cache, .wrap = 0, .table_ld = 0, .count = 0, .fill = fill, .math = math, .meta = meta, .first = try a.alloc(u32, nseq), .held = try a.alloc(u32, nseq), .end = try a.alloc(u32, nseq), .k = try a.alloc([]u16, nseq), .v = try a.alloc([]u16, nseq), .q = &.{}, .gate = &.{}, .tables = &.{}, .kpool = &.{}, .vpool = &.{} };
    var span: u32 = 1;
    @memset(f.end, 0);
    for (meta) |m| {
        const s: usize = @intCast(m.seq);
        f.end[s] = @max(f.end[s], @as(u32, @intCast(m.pos)) + 1);
    }
    for (0..nseq) |s| {
        var lo: u32 = f.end[s];
        for (meta) |m| if (m.seq == s) {
            lo = @min(lo, @as(u32, @intCast(m.pos)));
        };
        span = @max(span, f.end[s] - lo);
    }
    if (window > 0) f.wrap = mg.ringPages(window, span) + 1;
    for (0..nseq) |s| {
        const stop = std.mem.alignForward(u32, f.end[s], page);
        f.first[s] = if (f.wrap > 0) stop -| f.wrap * page else 0;
        f.held[s] = stop - f.first[s];
        f.table_ld = @max(f.table_ld, if (f.wrap > 0) f.wrap else stop / page);
    }
    f.count = f.table_ld * @as(u32, @intCast(nseq));
    f.tables = try a.alloc(u32, f.count);
    var stride: u32 = 7919;
    while (std.math.gcd(stride, f.count) != 1) stride += 2;
    for (f.tables, 0..) |*t, i| t.* = @intCast((@as(u64, i) * stride + 13) % f.count);
    for (0..nseq) |s| {
        f.k[s] = try a.alloc(u16, f.held[s] * kv_row);
        f.v[s] = try a.alloc(u16, f.held[s] * kv_row);
        var lo: u32 = f.end[s];
        var shared_lo: u32 = 0;
        var shared_hi: u32 = f.end[s];
        for (meta) |m| if (m.seq == s) {
            lo = @min(lo, mg.rowLo(@intCast(m.pos), window));
            shared_lo = @max(shared_lo, mg.rowLo(@intCast(m.pos), window));
            shared_hi = @min(shared_hi, @as(u32, @intCast(m.pos)));
        };
        for (0..f.held[s]) |i| {
            const p = f.first[s] + i;
            for (0..kv_row) |e| {
                const j = i * kv_row + e;
                if (fill == .stress) {
                    f.k[s][j] = 0;
                    const inside = p >= shared_lo and p < shared_hi;
                    f.v[s][j] = bits(if (inside) stressV(p - shared_lo, shared_hi - shared_lo, math) else 0);
                    continue;
                }
                const masked = p >= f.end[s] or (p < lo and p >= lo / page * page);
                const bad = fill == .nonfinite and masked;
                f.k[s][j] = bits(if (bad) odd(p + e) else rng.floatNorm(f64));
                f.v[s][j] = bits(if (bad) odd(p + e + 1) else rng.floatNorm(f64));
            }
        }
    }
    if (fill == .nonfinite) f.v[0][f.at(0, f.end[0] - 1, 0) + 5] = bits(nan); // the last row's own key, one dim: seen
    f.q = try a.alloc(u16, meta.len * q_row);
    for (f.q) |*x| x.* = if (fill == .stress) 0 else bits(rng.floatNorm(f64) * 3.88);
    if (gated) {
        f.gate = try a.alloc(u16, meta.len * q_row);
        for (f.gate) |*x| x.* = if (fill == .stress) 0 else bits(rng.floatNorm(f64));
    }
    const pool = @as(usize, f.count) * mg.kv_heads * mg.page_elems;
    if (cache.is8Bit()) try quantizeAll(a, &f, fill);
    if (cache == .bf16) {
        f.kpool = try a.alloc(u16, pool);
        f.vpool = try a.alloc(u16, pool);
        @memset(f.kpool, 0);
        @memset(f.vpool, 0);
    } else {
        f.kbytes = try a.alloc(u8, pool);
        f.vbytes = try a.alloc(u8, pool);
        f.kscale = try a.alloc(f32, pool / d);
        f.vscale = try a.alloc(f32, pool / d);
        @memset(f.kbytes, 0);
        @memset(f.vbytes, 0);
        @memset(f.kscale, 0);
        @memset(f.vscale, 0);
    }
    for (0..nseq) |s| for (0..f.held[s]) |i| {
        const p = f.first[s] + i;
        const pg = f.pageOf(s, p);
        for (0..mg.kv_heads) |h| {
            const base = (h * f.count + pg) * mg.page_elems;
            for (0..d) |e| {
                const kd = base + mg.kAt(p % page, e);
                const vd = base + mg.vAt(p % page, e);
                if (cache == .bf16) {
                    f.kpool[kd] = f.k[s][f.at(s, p, h) + e];
                    f.vpool[vd] = f.v[s][f.at(s, p, h) + e];
                } else {
                    f.kbytes[kd] = f.k8[s][f.at(s, p, h) + e];
                    f.vbytes[vd] = f.v8[s][f.at(s, p, h) + e];
                }
            }
            if (cache.is8Bit()) {
                f.kscale[base / d + p % page] = f.ks[s][i * mg.kv_heads + h];
                f.vscale[base / d + p % page] = f.vs[s][i * mg.kv_heads + h];
            }
        }
    };
    return f;
}

fn quantizeI8(x: []const f32, out: []u8) f32 {
    var amax: f32 = 0;
    for (x) |v| amax = @max(amax, @abs(v));
    const inv: f32 = if (amax > 0) 127.0 / amax else 0;
    for (x, out) |v, *b| {
        const q = std.math.clamp(@round(v * inv), -127.0, 127.0);
        b.* = @bitCast(@as(i8, @intFromFloat(q)));
    }
    return amax / 127.0;
}

/// i8mm's Q row of one head: int16 at 127 * 256 / absmax, to nearest even by the kernel's own fp32 step; the step.
fn quantizeQ(x: []const f32, out: []i16) f32 {
    var amax: f32 = 0;
    for (x) |v| amax = @max(amax, @abs(v));
    const inv: f32 = if (amax > 0) 32512.0 / amax else 0;
    const lift: f32 = 1.5 * 0x1p23;
    for (x, out) |v, *b| b.* = @bitCast(@as(u16, @truncate(@as(u32, @bitCast(@mulAdd(f32, v, inv, lift))))));
    return amax / 32512.0;
}

/// The high byte of a Q code as i8mm scores a tile with it alone: to nearest, in the low byte's steps.
fn highOf(q: i16) f64 {
    return @floatFromInt(((@as(i32, q) + 128) >> 8) * 256);
}

/// Each key's K and V as the 8-bit cache stores them; stress keys +-1 at scale |v| (f8mm: e4m3 factors); masked bad.
fn quantizeAll(a: std.mem.Allocator, f: *Fixture, fill: g.Fill) !void {
    const n = f.seqs();
    f.k8 = try a.alloc([]u8, n);
    f.v8 = try a.alloc([]u8, n);
    f.ks = try a.alloc([]f32, n);
    f.vs = try a.alloc([]f32, n);
    var row: [d]f32 = undefined;
    for (0..n) |s| {
        f.k8[s] = try a.alloc(u8, f.held[s] * kv_row);
        f.v8[s] = try a.alloc(u8, f.held[s] * kv_row);
        f.ks[s] = try a.alloc(f32, f.held[s] * mg.kv_heads);
        f.vs[s] = try a.alloc(f32, f.held[s] * mg.kv_heads);
        for (0..f.held[s] * mg.kv_heads) |j| {
            for ([2][]u16{ f.k[s], f.v[s] }, [2][]u8{ f.k8[s], f.v8[s] }, [2][]f32{ f.ks[s], f.vs[s] }, 0..) |src, dst, sc, w| {
                const x = src[j * d ..][0..d];
                const out = dst[j * d ..][0..d];
                if (fill == .stress and f.math == .f8mm) {
                    const v: f32 = @floatCast(c.fromBf16(x[0]));
                    const pair: [2]f32 = switch (@as(u32, @intFromFloat(@abs(v)))) {
                        225 => .{ 15, 15 },
                        195 => .{ 13, 15 },
                        169 => .{ 13, 13 },
                        else => .{ 1, @abs(v) },
                    };
                    sc[j] = pair[0];
                    for (out) |*o| o.* = fp8.encode(std.math.copysign(pair[1], v));
                    continue;
                }
                if (fill == .stress) {
                    var m: f32 = 0;
                    for (x) |b| m = @max(m, @abs(@as(f32, @floatCast(c.fromBf16(b)))));
                    sc[j] = if (m > 0) m else 1;
                    for (x, out) |b, *o| {
                        const q = @as(f32, @floatCast(c.fromBf16(b))) / sc[j];
                        o.* = if (f.cache == .i8_wht) @bitCast(@as(i8, @intFromFloat(@round(q)))) else fp8.encode(q);
                    }
                    continue;
                }
                var bad = false;
                for (x, &row) |b, *r| {
                    r.* = c.fromBf16(b);
                    bad = bad or !std.math.isFinite(r.*);
                }
                sc[j] = if (bad) @floatCast(odd(j + w)) else if (f.cache == .i8_wht) quantizeI8(&row, out) else fp8.quantize(&row, out);
                if (bad) for (out, 0..) |*o, e| {
                    o.* = if (f.cache == .i8_wht) 1 else if (e % 2 == 0) 0x7f else 0xff;
                };
            }
        }
    }
    if (fill == .nonfinite) {
        if (f.cache == .i8_wht) {
            f.vs[0][(f.end[0] - 1 - f.first[0]) * mg.kv_heads] = @floatCast(nan);
        } else f.v8[0][f.at(0, f.end[0] - 1, 0) + 5] = 0x7f;
    }
}

fn fwht128(v: *[d]f64) void {
    var step: usize = 1;
    while (step < d) : (step <<= 1) {
        var i: usize = 0;
        while (i < d) : (i += 2 * step) {
            for (0..step) |k| {
                const a = v[i + k];
                const b = v[i + k + step];
                v[i + k] = a + b;
                v[i + k + step] = a - b;
            }
        }
    }
    const inv = 1.0 / @sqrt(@as(f64, d));
    for (v) |*x| x.* *= inv;
}

/// gamma(n) at fp32's unit roundoff.
fn gamma(n: f64) f64 {
    return c.gamma(n, 0x1p-24);
}

/// The longest fp32 chain behind a row's output over `span` keys: a tile's products, each tile's fold, the merges.
fn depth(span: usize) f64 {
    return @floatFromInt(32 + 5 * (span / page + 2) + 2 * (span / 256 + 1));
}

/// One reference worker: the rows r with r mod jobs == part, every output, its magnitude and its allowance.
const Job = struct {
    f: *const Fixture,
    part: usize,
    jobs: usize,
    want: []f64,
    mag: []f64,
    allow: []f64,
    scores: []f64,
    /// i8mm: the scores on Q's high bytes alone.
    high: []f64,
    /// i8mm: keys of tiles whose byte count the reference leaves open.
    either: []bool,

    pub fn run(j: *Job) void {
        var r = j.part;
        while (r < j.f.meta.len) : (r += j.jobs) j.row(r);
    }

    /// Each head's largest weight x V scale over the tile's visible keys from p (score index i): i8mm's P range.
    fn tilePeaks(j: *const Job, s: usize, h: usize, p: usize, pos: usize, i: usize, m: *const [16]f64, out: *[16]f64) void {
        const f = j.f;
        out.* = @splat(0);
        for (p..@min(pos, p / page * page + page - 1) + 1, i..) |key, at| {
            const vs: f64 = f.vs[s][(key - f.first[s]) * mg.kv_heads + h];
            for (out, m, 0..) |*x, top, hh| x.* = @max(x.*, @exp(j.scores[at * 16 + hh] - top) * vs);
        }
    }

    /// i8mm: a tile under a sixteenth of every head's sum takes the high bytes' scores; within 2^-9, `either` marks it.
    fn pickScores(j: *Job, lo: usize, span: usize, m: *const [16]f64) void {
        var l: [16]f64 = @splat(0);
        var i: usize = 0;
        while (i < span) {
            const end = @min(span, (lo + i) / page * page + page - lo);
            var now: [16]f64 = @splat(0);
            for (i..end) |k| for (&now, m, 0..) |*x, top, hh| {
                x.* += @exp(j.high[k * 16 + hh] - top);
            };
            var reach: f64 = 0;
            for (now, l) |x, before| reach = @max(reach, if (before > 0) 16 * x / before else inf);
            @memset(j.either[i..end], @abs(reach - 1) < 0x1p-9);
            if (reach < 1 - 0x1p-9) @memcpy(j.scores[i * 16 .. end * 16], j.high[i * 16 .. end * 16]);
            for (i..end) |k| for (&l, m, 0..) |*x, top, hh| {
                x.* += @exp(j.scores[k * 16 + hh] - top);
            };
            i = end;
        }
    }

    fn row(j: *Job, r: usize) void {
        const f = j.f;
        const s: usize = @intCast(f.meta[r].seq);
        const pos: usize = @intCast(f.meta[r].pos);
        const lo: usize = mg.rowLo(@intCast(pos), f.window);
        const span = pos - lo + 1;
        const sc: f64 = scale;
        const q = f.q[r * q_row ..][0..q_row];
        for (0..mg.kv_heads) |h| {
            var qd: [16][d]f64 = undefined;
            var qh8: [16][d]f64 = undefined; // i8mm: Q's high bytes alone
            for (0..16) |hh| {
                const qh = q[(h * 16 + hh) * d ..][0..d];
                if (f.math == .bf16) {
                    for (&qd[hh], qh) |*x, b| x.* = val(b);
                    continue;
                }
                var row32: [d]f32 = undefined;
                var qb: [d]u8 = undefined;
                for (&row32, qh) |*x, b| x.* = @floatCast(val(b));
                if (f.math == .i8mm) {
                    var qi: [d]i16 = undefined;
                    const qs: f64 = quantizeQ(&row32, &qi);
                    for (&qd[hh], &qh8[hh], qi) |*x, *y, b| {
                        x.* = @as(f64, @floatFromInt(b)) * qs;
                        y.* = highOf(b) * qs;
                    }
                    continue;
                }
                const qs: f64 = fp8.quantize(&row32, &qb);
                for (&qd[hh], qb) |*x, b| x.* = fp8.decode(b) * qs;
            }
            var m: [16]f64 = @splat(-inf);
            var most: [16]f64 = @splat(0);
            var top: [16]f64 = @splat(0);
            for (0..span) |i| {
                var k: [d]f64 = undefined;
                for (&k, 0..) |*x, e| x.* = f.elem(.k, s, lo + i, h, e);
                for (0..16) |hh| {
                    var dot: f64 = 0;
                    var abs: f64 = 0;
                    for (0..d) |e| {
                        const t = qd[hh][e] * k[e];
                        dot += t;
                        abs += @abs(t);
                    }
                    const x = dot * sc;
                    j.scores[i * 16 + hh] = x;
                    if (f.math == .i8mm) {
                        var part: f64 = 0;
                        for (qh8[hh], k) |a, b| part += a * b;
                        j.high[i * 16 + hh] = part * sc;
                    }
                    if (std.math.isNan(x) or x > m[hh]) m[hh] = x;
                    most[hh] = @max(most[hh], abs);
                    top[hh] = @max(top[hh], @abs(x));
                }
            }
            if (f.math == .i8mm) j.pickScores(lo, span, &m);
            var l: [16]f64 = @splat(0);
            var o: [16][d]f64 = @splat(@splat(0));
            var ab: [16][d]f64 = @splat(@splat(0));
            var pq: [16][d]f64 = @splat(@splat(0));
            var loose: [16]f64 = @splat(0);
            var inv_c: f64 = 1;
            var tile_p: [16]f64 = @splat(0); // i8mm: the tile's largest weight x V scale, 255 steps of P
            for (0..span) |i| {
                var v: [d]f64 = undefined;
                for (&v, 0..) |*x, e| x.* = f.elem(.v, s, lo + i, h, e);
                if (f.math == .f8mm and (i == 0 or (lo + i) % page == 0)) inv_c = std.math.ldexp(@as(f64, 1), -f.lift(s, h, lo, pos, (lo + i) / page * page));
                if (f.math == .i8mm and (i == 0 or (lo + i) % page == 0)) j.tilePeaks(s, h, lo + i, pos, i, &m, &tile_p);
                for (0..16) |hh| {
                    const w = @exp(j.scores[i * 16 + hh] - m[hh]);
                    l[hh] += w;
                    // the other choice moves this weight, and through the sum every output, by at most `swing`
                    const swing = if (f.math == .i8mm and j.either[i]) @abs(@exp(j.high[i * 16 + hh] - m[hh]) - w) else 0;
                    loose[hh] += swing;
                    for (0..d) |e| {
                        o[hh][e] += w * v[e];
                        pq[hh][e] += swing * @abs(v[e]);
                        ab[hh][e] += w * @abs(v[e]);
                        if (f.math == .f8mm) pq[hh][e] += @max(0x1p-4 * w * @abs(v[e]), 0x1p-10 * @abs(fp8.decode(f.v8[s][f.at(s, lo + i, h) + e])) * inv_c);
                        // half a step of P, and the fp32 score's error in it
                        if (f.math == .i8mm) pq[hh][e] += 0x1.02p-9 * tile_p[hh] * @abs(@as(f64, @floatFromInt(@as(i8, @bitCast(f.v8[s][f.at(s, lo + i, h) + e])))));
                    }
                }
            }
            const gm = gamma(depth(span) + if (f.cache == .i8_wht) @as(f64, 8) else 0);
            for (0..16) |hh| {
                if (f.cache == .i8_wht) {
                    fwht128(&o[hh]);
                    var ab_sum: f64 = 0;
                    for (0..d) |e| ab_sum += ab[hh][e];
                    @memset(&ab[hh], ab_sum / @sqrt(@as(f64, d)));
                    var pq_sum: f64 = 0;
                    for (pq[hh]) |x| pq_sum += x;
                    @memset(&pq[hh], pq_sum / @sqrt(@as(f64, d)));
                }
                const e_w = sc * gamma(24) * most[hh] + 0x1p-20 * (1 + top[hh]);
                for (0..d) |e| {
                    const i = r * q_row + (h * 16 + hh) * d + e;
                    const sig = if (f.gate.len > 0) 1 / (1 + @exp(-val(f.gate[i]))) else 1;
                    const want = o[hh][e] / l[hh] * sig;
                    const mag = ab[hh][e] / l[hh] * sig;
                    const p_round = if (f.math != .bf16) pq[hh][e] / l[hh] * sig else mag * 0x1p-8;
                    const work = mag * (4 * e_w + gm + loose[hh] / l[hh]) + @abs(want) * (gm + 0x1p-20) + p_round;
                    j.want[i] = want;
                    j.mag[i] = mag;
                    j.allow[i] = work + 0x1p-8 * (@abs(want) + work) + 0x1p-133;
                }
            }
        }
    }
};

/// Every output's float64 value, magnitude and allowance on random or non-finite inputs; the stress sums on stress.
pub fn reference(a: std.mem.Allocator, f: *const Fixture, want: []f64, mag: []f64, allow: []f64) !void {
    if (f.fill == .stress) {
        const wht_scale: f64 = @sqrt(@as(f64, d));
        for (f.meta, 0..) |m, r| {
            const sum = try stressSum(f, r, .f32, .sequential, a);
            const span: f64 = @floatFromInt(@as(u32, @intCast(m.pos)) + 1 - mg.rowLo(@intCast(m.pos), f.window));
            const sig: f64 = if (f.gate.len > 0) 0.5 else 1;
            if (f.cache == .i8_wht) {
                @memset(want[r * q_row ..][0..q_row], 0);
                @memset(mag[r * q_row ..][0..q_row], 0);
                for (0..mg.heads) |hh| {
                    want[r * q_row + hh * d] = sum / span * wht_scale * sig;
                    mag[r * q_row + hh * d] = stress_v * wht_scale * sig;
                }
            } else {
                @memset(want[r * q_row ..][0..q_row], sum / span * sig);
                @memset(mag[r * q_row ..][0..q_row], stress_v * sig);
            }
        }
        return;
    }
    var most: usize = 1;
    for (f.meta) |m| most = @max(most, @as(usize, @intCast(m.pos)) + 1 - mg.rowLo(@intCast(m.pos), f.window));
    const n = core.contract.reference_threads.count(core.contract.reference_threads.maximum, f.meta.len);
    var jobs: [core.contract.reference_threads.maximum]Job = undefined;
    for (jobs[0..n], 0..) |*j, i| j.* = .{ .f = f, .part = i, .jobs = n, .want = want, .mag = mag, .allow = allow, .scores = try a.alloc(f64, most * 16), .high = try a.alloc(f64, most * 16), .either = try a.alloc(bool, most) };
    defer for (jobs[0..n]) |j| {
        a.free(j.scores);
        a.free(j.high);
        a.free(j.either);
    };
    core.contract.reference_threads.run(Job, jobs[0..n], .normal);
}

/// Row r's stress sum: its visible keys' V (one value a key) in an accumulator and order.
fn stressSum(f: *const Fixture, r: usize, acc: c.Accum, order: g.Order, a: std.mem.Allocator) !f64 {
    const m = f.meta[r];
    const s: usize = @intCast(m.seq);
    const pos: usize = @intCast(m.pos);
    const lo: usize = mg.rowLo(@intCast(pos), f.window);
    const terms = try a.alloc(f64, pos - lo + 1);
    defer a.free(terms);
    for (terms, lo..) |*t, p| t.* = if (f.math == .f8mm) f.liftedV(s, p, 0, 0, lo, pos) else f.elem(.v, s, p, 0, 0);
    return core.contract.rows.sumIn(acc, order, terms);
}

/// Gate 4: every output if its row's value sum ran in `acc` in `order`.
pub fn simulate(a: std.mem.Allocator, f: *const Fixture, acc: c.Accum, order: g.Order, out: []f64) !void {
    if (f.fill != .stress) return error.Invalid;
    const wht_scale: f64 = @sqrt(@as(f64, d));
    for (f.meta, 0..) |m, r| {
        const span: f64 = @floatFromInt(@as(u32, @intCast(m.pos)) + 1 - mg.rowLo(@intCast(m.pos), f.window));
        const sig: f64 = if (f.gate.len > 0) 0.5 else 1;
        const val_out = try stressSum(f, r, acc, order, a) / span * sig;
        if (f.cache == .i8_wht) {
            @memset(out[r * q_row ..][0..q_row], 0);
            for (0..mg.heads) |hh| out[r * q_row + hh * d] = val_out * wht_scale;
        } else @memset(out[r * q_row ..][0..q_row], val_out);
    }
}
