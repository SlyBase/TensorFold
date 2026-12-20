//! Muse Glimmer's HIP attention as one operator under the gates: split attend over the cache, then the gated combine.
const std = @import("std");
const hip = @import("hip");
const core = @import("core");
const mg = @import("muse_glimmer_ops");
const Rig = @import("contract_rig.zig").Rig;
const Profile = @import("contract_entry.zig").Profile;
const m = @import("contract_muse_glimmer_ref.zig");

const c = core.contract.spec;
const g = core.contract.gates;
const rows = core.contract.rows;

const layer_bytes: usize = 5 * m.slot_bytes;
/// The engine's partial room, so the test splits as the engine does.
const part_room: usize = 256 << 20;
const scale: f32 = 1.0 / @sqrt(@as(f32, m.head));

/// Shape: rows, the longest row's key span (n) and the head width (k).
fn depthOf(_: c.Shape) usize {
    return 0;
}

const sliding_smoke = [_]c.Shape{ .{ .rows = 1, .n = m.window, .k = m.head }, .{ .rows = 5, .n = 700, .k = m.head } };
const sliding_full = sliding_smoke ++ [_]c.Shape{ .{ .rows = 32, .n = m.window, .k = m.head }, .{ .rows = 64, .n = m.window, .k = m.head } };
const global_smoke = [_]c.Shape{ .{ .rows = 1, .n = 4097, .k = m.head }, .{ .rows = 3, .n = 9000, .k = m.head } };
const global_full = global_smoke ++ [_]c.Shape{ .{ .rows = 1, .n = m.global_cap, .k = m.head }, .{ .rows = 64, .n = 3000, .k = m.head } };

pub const Attention = struct {
    const vt = g.hooks(Attention);
    rig: Rig,
    ops: *const mg.Ops,
    global: bool,
    profile: Profile,
    /// A planted control: the sliding window one key short.
    short: bool = false,
    arena: std.heap.ArenaAllocator,
    shape: c.Shape = undefined,
    fill: g.Fill = .random,
    q: []f64 = &.{},
    gate: []f64 = &.{},
    cache: []u16 = &.{},
    pos: []i32 = &.{},
    stream: []usize = &.{},
    streams: usize = 1,
    splits: usize = 1,
    keys: usize = 0,
    /// Per row and head: the worst score error; per output: sigmoid(gate) x sum p |v| (the bound's magnitude).
    err: []f64 = &.{},
    dev: struct { q: u64 = 0, pos: u64 = 0, cache: u64 = 0, base: u64 = 0, part: u64 = 0, gate: u64 = 0, out: u64 = 0 } = .{},

    pub fn init(a: std.mem.Allocator, r: *const hip.Runtime, s: hip.Stream, ops: *const mg.Ops, global: bool, profile: Profile) Attention {
        return .{ .rig = .{ .a = a, .r = r, .s = s }, .ops = ops, .global = global, .profile = profile, .arena = .init(a) };
    }

    pub fn deinit(p: *Attention) void {
        p.rig.deinit();
        p.arena.deinit();
    }

    fn spec(p: *const Attention) c.Spec {
        const name = if (p.short) "hip Muse Glimmer control: sliding window a key short" else if (p.global) "hip Muse Glimmer attention global (attend + combine)" else "hip Muse Glimmer attention sliding (attend + combine)";
        return .{
            .name = name,
            .accum = .f32,
            .depth = depthOf,
            .ops = 10,
            .out = .bf16,
            .served = if (p.global) m.pick(p.profile, &global_smoke, &global_full) else m.pick(p.profile, &sliding_smoke, &sliding_full),
            .tiles = .{ .{}, .{ .size = 64 }, .{} },
        };
    }

    pub fn kernel(p: *Attention) g.Kernel {
        return .{ .spec = p.spec(), .ctx = p, .vt = &vt, .control = if (p.short) .shapes else null };
    }

    fn cap(p: *const Attention) usize {
        return if (p.global) m.global_cap else m.ring;
    }

    fn window(p: *const Attention) usize {
        return if (p.global) 0 else m.window;
    }

    fn words(p: *const Attention) usize {
        return (layer_bytes + p.cap() * m.slot_bytes) / 2;
    }

    /// The first key row `r` attends to.
    fn low(p: *const Attention, r: usize) usize {
        const pos: usize = @intCast(p.pos[r]);
        return if (p.window() > 0 and pos + 1 > p.window()) pos + 1 - p.window() else 0;
    }

    /// Word offset of key head `kvh`'s K (or V) at position `j` of stream `st`.
    fn at(p: *const Attention, st: usize, j: usize, kvh: usize, v: bool) usize {
        return st * p.words() + (layer_bytes + j % p.cap() * m.slot_bytes) / 2 + (@as(usize, @intFromBool(v)) * m.kv_heads + kvh) * m.head;
    }

    pub fn count(p: *Attention) usize {
        return p.shape.rows * m.q_heads * m.head;
    }

    pub fn prepare(p: *Attention, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        const R = shape.rows;
        const n = shape.n;
        if (R == 0 or R > 64 or n == 0 or n > p.cap() or (!p.global and n > m.window) or shape.k != m.head) return false;
        p.streams = if (R <= 32) @min(R, 3) else 1;
        const per = (R + p.streams - 1) / p.streams;
        // a full sliding window sits past the ring's end, so its keys wrap
        const top: usize = if (!p.global and n == m.window) 7 * m.ring + 1500 else n - 1;
        const step: usize = if (top >= 100) 37 else 0;
        if (top < (p.streams - 1) * step + per - 1) return false;
        p.rig.reset();
        _ = p.arena.reset(.retain_capacity);
        p.shape = shape;
        p.fill = fill;
        const a = p.arena.allocator();
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        p.pos = try a.alloc(i32, R);
        p.stream = try a.alloc(usize, R);
        var longest: usize = 0;
        for (p.pos, p.stream, 0..) |*pos, *st, r| {
            st.* = r % p.streams;
            const v = top - st.* * step - (per - 1 - r / p.streams);
            pos.* = @intCast(v);
            longest = @max(longest, v + 1);
        }
        const span = if (p.global) longest else @min(longest, m.window);
        const plan = mg.splitPlan(span, R, part_room);
        p.splits = plan.splits;
        p.keys = plan.keys;
        try p.fillCache(a, rng);
        const qb = try a.alloc(u16, R * m.q_heads * m.head);
        if (fill == .stress) @memset(qb, 0) else m.randomBf16(rng, qb, 3);
        const gb = try a.alloc(u16, qb.len);
        m.randomBf16(rng, gb, 4);
        if (fill == .nonfinite) {
            m.plant(qb, m.head);
            const j: usize = @intCast(p.pos[0] - 1);
            p.cache[p.at(0, j, 1, false) + 5] = m.bits(std.math.nan(f64));
            const last: usize = @intCast(p.pos[p.streams - 1]);
            if (p.streams > 2) p.cache[p.at(p.streams - 1, last, 0, true) + 9] = m.bits(std.math.inf(f64));
        }
        p.q = try a.alloc(f64, qb.len);
        p.gate = try a.alloc(f64, gb.len);
        for (p.q, qb) |*x, b| x.* = m.val(b);
        for (p.gate, gb) |*x, b| x.* = m.val(b);
        p.dev.q = try p.rig.input(std.mem.sliceAsBytes(qb));
        p.dev.pos = try p.rig.input(std.mem.sliceAsBytes(p.pos));
        p.dev.cache = try p.rig.input(std.mem.sliceAsBytes(p.cache));
        const base = try a.alloc(u64, R);
        for (base, p.stream) |*b, st| b.* = p.dev.cache + st * p.words() * 2;
        p.dev.base = try p.rig.input(std.mem.sliceAsBytes(base));
        p.dev.part = try p.rig.scratch(R * m.q_heads * p.splits * (m.head + 2) * 4);
        p.dev.gate = try p.rig.input(std.mem.sliceAsBytes(gb));
        p.dev.out = try p.rig.output(qb.len * 2);
        return true;
    }

    /// K and V of magnitude 1/8 to 2; gate 4's V: integers whose two window halves cancel, the last row's window.
    fn fillCache(p: *Attention, a: std.mem.Allocator, rng: std.Random) !void {
        p.cache = try a.alloc(u16, p.streams * p.words());
        rng.bytes(std.mem.sliceAsBytes(p.cache));
        for (p.cache) |*w| w.* = (w.* & 0x807f) | (@as(u16, 124 + ((w.* >> 7) & 3)) << 7);
        if (p.fill != .stress) return;
        for (0..p.streams) |st| {
            const r = p.shape.rows - 1 - (p.shape.rows - 1 - st) % p.streams;
            const lo = p.low(r);
            const len = @as(usize, @intCast(p.pos[r])) + 1 - lo;
            const half = len / 2;
            for (0..len) |t| for (0..m.kv_heads) |kvh| for (0..m.head) |d| {
                const word = &p.cache[p.at(st, lo + t, kvh, true) + d];
                const big: f64 = @floatFromInt(64 + ((t % @max(half, 1)) * 31 + d * 7 + kvh) % 64);
                word.* = m.bits(if (t < half) big else if (t < 2 * half) -big + @as(f64, if (t - half < 8) 1 else 0) else 0);
            };
        }
    }

    pub fn run(p: *Attention) !void {
        const w = if (p.global) 0 else m.window - @intFromBool(p.short);
        const l: mg.Layer = .{ .offset = layer_bytes, .cap = p.cap(), .window = w };
        try p.ops.attend(p.rig.s, p.dev.q, p.dev.pos, p.dev.base, l, p.splits, p.keys, scale, p.dev.part, p.shape.rows);
        try p.ops.combineGate(p.rig.s, p.dev.part, p.splits, p.dev.gate, p.dev.out, p.shape.rows);
        try p.rig.s.synchronize();
    }

    pub fn reference(p: *Attention, want: []f64, mag: []f64) !void {
        p.err = try p.arena.allocator().alloc(f64, p.shape.rows * m.q_heads);
        try p.model(null, .sequential, want, mag);
    }

    pub fn simulate(p: *Attention, acc: c.Accum, order: g.Order, out: []f64) !void {
        const mag = try p.rig.a.alloc(f64, out.len);
        defer p.rig.a.free(mag);
        try p.model(acc, order, out, mag);
    }

    /// softmax(scale q . k) . v over each row's window, times sigmoid(gate); sums in float64 or replayed in `acc`.
    fn model(p: *Attention, acc: ?c.Accum, order: g.Order, out: []f64, mag: []f64) !void {
        const most = @as(usize, @intCast(std.mem.max(i32, p.pos))) + 1;
        const buf = try p.rig.a.alloc(f64, 3 * most);
        defer p.rig.a.free(buf);
        const sc = buf[0..most];
        const wt = buf[most .. 2 * most];
        const terms = buf[2 * most ..];
        const sf: f64 = scale;
        for (0..p.shape.rows) |r| {
            const lo = p.low(r);
            const n = @as(usize, @intCast(p.pos[r])) + 1 - lo;
            for (0..m.q_heads) |h| {
                const kvh = h / (m.q_heads / m.kv_heads);
                const q = p.q[(r * m.q_heads + h) * m.head ..][0..m.head];
                var best = -std.math.inf(f64);
                var worst: f64 = 0;
                for (sc[0..n], 0..) |*s, t| {
                    const k = p.cache[p.at(p.stream[r], lo + t, kvh, false)..][0..m.head];
                    var dot: f64 = 0;
                    var abs: f64 = 0;
                    for (q, k) |x, y| {
                        dot += x * m.val(y);
                        abs += @abs(x * m.val(y));
                    }
                    s.* = sf * dot;
                    best = @max(best, s.*);
                    worst = @max(worst, m.gamma(m.head + 2) * sf * abs + 2 * m.u32_ * @abs(s.*));
                }
                if (acc == null) p.err[r * m.q_heads + h] = worst + 2 * m.u32_ * @abs(best) + 4 * m.u32_;
                var total: f64 = 0;
                for (wt[0..n], sc[0..n]) |*w, s| {
                    w.* = @exp(s - best);
                    total += w.*;
                }
                if (acc) |a| total = rows.sumIn(a, order, wt[0..n]);
                for (0..m.head) |d| {
                    const i = (r * m.q_heads + h) * m.head + d;
                    var sum: f64 = 0;
                    var abs: f64 = 0;
                    for (terms[0..n], wt[0..n], 0..) |*t, w, j| {
                        t.* = w * m.val(p.cache[p.at(p.stream[r], lo + j, kvh, true) + d]);
                        sum += t.*;
                        abs += @abs(t.*);
                    }
                    if (acc) |a| sum = rows.sumIn(a, order, terms[0..n]);
                    const gs = m.sigmoid(p.gate[i]);
                    out[i] = sum / total * gs;
                    mag[i] = abs / total * gs;
                }
            }
        }
    }

    /// Score errors move each softmax weight by at most exp(2E) - 1; the chains add gamma of their length.
    pub fn bounds(p: *Attention, want: []const f64, mag: []const f64, allow: []f64) !void {
        const s = p.spec();
        if (p.fill == .stress) { // q = 0: every weight exactly 1, every sum of integers exact in fp32
            for (allow, want) |*l, w| l.* = m.store(w, @abs(w) * s.ops * m.u32_);
            return;
        }
        const chain = m.gamma(p.keys + p.keys / 64 + p.splits + 8);
        for (allow, want, mag, 0..) |*l, w, v, i| {
            const e = p.err[i / m.head];
            l.* = m.store(w, v * (std.math.expm1(2 * e) + chain) + @abs(w) * (chain + s.ops * m.u32_));
        }
    }
};
