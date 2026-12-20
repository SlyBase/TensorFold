//! Muse Glimmer's HIP QK step under the gates: per-head RMS norms, q x qk_scale, rotate-half RoPE, the K/V slot writes.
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

/// A cache slot no row writes keeps this finite bf16 value (about 3.3e6), so a stray write cannot hide.
const pattern: u16 = 0x4a4a;
/// Bytes ahead of the layer in each stream's cache.
const layer_bytes: usize = 3 * m.slot_bytes;
/// The global layers' cap in this test: positions near its top, every slot reachable.
const nope_cap: usize = 8192;
const heads = m.q_heads + m.kv_heads;
const why = "a head's 128 squares: the bf16 output hides bf16 sums; fp16 overflowing on 255-sized integers is shown";

/// One square, five shuffles and the four waves' partials.
fn depth(_: c.Shape) usize {
    return 10;
}

const smoke = [_]c.Shape{ .{ .rows = 1, .n = m.head, .k = m.head }, .{ .rows = 5, .n = m.head, .k = m.head } };
const full = smoke ++ [_]c.Shape{ .{ .rows = 32, .n = m.head, .k = m.head }, .{ .rows = 2048, .n = m.head, .k = m.head } };

pub const Qk = struct {
    const vt = g.hooks(Qk);
    rig: Rig,
    ops: *const mg.Ops,
    rope: bool,
    profile: Profile,
    arena: std.heap.ArenaAllocator,
    shape: c.Shape = undefined,
    fill: g.Fill = .random,
    q: []f64 = &.{},
    k: []f64 = &.{},
    v: []f64 = &.{},
    pos: []i32 = &.{},
    stream: []usize = &.{},
    streams: usize = 1,
    inv: [64]f32 = undefined,
    /// Each output's working scale: |y_t c| + |y_partner s| (y alone without RoPE), and |y_t| + |y_partner|.
    work: []f64 = &.{},
    span: []f64 = &.{},
    dev: struct { q: u64 = 0, k: u64 = 0, v: u64 = 0, pos: u64 = 0, base: u64 = 0, inv: u64 = 0, out: u64 = 0, cache: u64 = 0 } = .{},

    pub fn init(a: std.mem.Allocator, r: *const hip.Runtime, s: hip.Stream, ops: *const mg.Ops, rope: bool, profile: Profile) Qk {
        return .{ .rig = .{ .a = a, .r = r, .s = s }, .ops = ops, .rope = rope, .profile = profile, .arena = .init(a), .inv = m.inverse() };
    }

    pub fn deinit(p: *Qk) void {
        p.rig.deinit();
        p.arena.deinit();
    }

    fn spec(p: *const Qk) c.Spec {
        return .{
            .name = if (p.rope) "hip Muse Glimmer qk sliding (RoPE, ring)" else "hip Muse Glimmer qk global (NoPE)",
            .accum = .f32,
            .depth = depth,
            .ops = 12,
            .out = .bf16,
            .served = m.pick(p.profile, &smoke, &full),
            .sums = .{ .bf16 = 0, .why = why },
        };
    }

    pub fn kernel(p: *Qk) g.Kernel {
        return .{ .spec = p.spec(), .ctx = p, .vt = &vt };
    }

    fn cap(p: *const Qk) usize {
        return if (p.rope) m.ring else nope_cap;
    }

    fn streamBytes(p: *const Qk) usize {
        return layer_bytes + p.cap() * m.slot_bytes;
    }

    pub fn count(p: *Qk) usize {
        return p.shape.rows * m.q_heads * m.head + p.streams * p.streamBytes() / 2;
    }

    pub fn prepare(p: *Qk, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        const R = shape.rows;
        if (R == 0 or R > 2048 or shape.n != m.head) return false;
        p.rig.reset();
        _ = p.arena.reset(.retain_capacity);
        p.shape = shape;
        p.fill = fill;
        const a = p.arena.allocator();
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        // decode and verify rows spread over up to three streams; a prompt chunk is one stream
        p.streams = if (R <= 32) @min(R, 3) else 1;
        const per = (R + p.streams - 1) / p.streams;
        p.pos = try a.alloc(i32, R);
        p.stream = try a.alloc(usize, R);
        for (p.pos, p.stream, 0..) |*pos, *st, r| {
            st.* = r % p.streams;
            // the ring's positions run past its end and wrap; the global ones end near the cap
            const start = if (p.rope) 25 * m.ring + m.ring - 6 + st.* * 1000 else nope_cap - per - 3 - st.* * 7;
            pos.* = @intCast(start + r / p.streams);
        }
        const qb = try a.alloc(u16, R * m.q_heads * m.head);
        const kb = try a.alloc(u16, R * m.kv_heads * m.head);
        const vb = try a.alloc(u16, kb.len);
        for ([_][]u16{ qb, kb, vb }) |b| {
            if (fill == .stress) {
                for (b) |*x| x.* = m.bits(@as(f64, @floatFromInt(rng.uintLessThan(u32, 511))) - 255);
            } else m.randomBf16(rng, b, 2);
        }
        if (fill == .nonfinite) {
            m.plant(qb, m.head);
            m.plant(kb[m.head..], m.head);
            vb[vb.len - 1] = m.bits(std.math.inf(f64));
        }
        p.q = try a.alloc(f64, qb.len);
        p.k = try a.alloc(f64, kb.len);
        p.v = try a.alloc(f64, vb.len);
        for (p.q, qb) |*x, b| x.* = m.val(b);
        for (p.k, kb) |*x, b| x.* = m.val(b);
        for (p.v, vb) |*x, b| x.* = m.val(b);
        p.dev.q = try p.rig.input(std.mem.sliceAsBytes(qb));
        p.dev.k = try p.rig.input(std.mem.sliceAsBytes(kb));
        p.dev.v = try p.rig.input(std.mem.sliceAsBytes(vb));
        p.dev.pos = try p.rig.input(std.mem.sliceAsBytes(p.pos));
        p.dev.inv = if (p.rope) try p.rig.input(std.mem.sliceAsBytes(&p.inv)) else 0;
        p.dev.out = try p.rig.output(qb.len * 2);
        p.dev.cache = try m.patterned(&p.rig, p.streams * p.streamBytes(), pattern);
        const base = try a.alloc(u64, R);
        for (base, p.stream) |*b, st| b.* = p.dev.cache + st * p.streamBytes();
        p.dev.base = try p.rig.input(std.mem.sliceAsBytes(base));
        return true;
    }

    pub fn run(p: *Qk) !void {
        const l: mg.Layer = .{ .offset = layer_bytes, .cap = p.cap(), .window = if (p.rope) m.window else 0 };
        try p.ops.qk(p.rig.s, p.dev.q, p.dev.k, p.dev.v, p.dev.pos, p.dev.base, l, p.dev.inv, m.qk_scale, m.rms_eps, p.dev.out, p.shape.rows);
        try p.rig.s.synchronize();
    }

    pub fn reference(p: *Qk, want: []f64, mag: []f64) !void {
        p.work = try p.arena.allocator().alloc(f64, want.len);
        p.span = try p.arena.allocator().alloc(f64, want.len);
        try p.model(null, .sequential, want, p.work, p.span);
        @memcpy(mag, p.work);
    }

    pub fn simulate(p: *Qk, acc: c.Accum, order: g.Order, out: []f64) !void {
        const scratch = try p.rig.a.alloc(f64, 2 * out.len);
        defer p.rig.a.free(scratch);
        try p.model(acc, order, out, scratch[0..out.len], scratch[out.len..]);
    }

    /// One head: y = x / rms(x) (x qk_scale for q), then rotate-half at `pos` where the layer has RoPE.
    fn headOut(p: *const Qk, acc: ?c.Accum, order: g.Order, x: []const f64, scale: f64, pos: i32, out: []f64, work: []f64, span: []f64) void {
        var sq: [m.head]f64 = undefined;
        var y: [m.head]f64 = undefined;
        var sum: f64 = 0;
        for (&sq, x) |*s, v| {
            s.* = v * v;
            sum += s.*;
        }
        if (acc) |a| sum = rows.sumIn(a, order, &sq);
        const inv = 1 / @sqrt(sum / m.head + m.rms_eps);
        for (&y, x) |*o, v| o.* = v * inv * scale;
        for (out, work, span, 0..) |*o, *w, *s, t| {
            if (!p.rope) {
                o.* = y[t];
                w.* = @abs(y[t]);
                s.* = @abs(y[t]);
                continue;
            }
            // the angle is f32's product of the position and the f32 frequency, as transformers computes it
            const angle: f32 = @as(f32, @floatFromInt(pos)) * p.inv[t % 64];
            const co = @cos(@as(f64, angle));
            const si = @sin(@as(f64, angle));
            const partner = if (t < 64) -y[t + 64] else y[t - 64];
            o.* = y[t] * co + partner * si;
            w.* = @abs(y[t] * co) + @abs(partner * si);
            s.* = @abs(y[t]) + @abs(partner);
        }
    }

    fn model(p: *Qk, acc: ?c.Accum, order: g.Order, out: []f64, work: []f64, span: []f64) !void {
        const R = p.shape.rows;
        const nq = R * m.q_heads * m.head;
        const words = p.streamBytes() / 2;
        @memset(out[nq..], m.val(pattern));
        @memset(work[nq..], 0);
        @memset(span[nq..], 0);
        for (0..R) |r| {
            for (0..m.q_heads) |h| {
                const at = (r * m.q_heads + h) * m.head;
                p.headOut(acc, order, p.q[at..][0..m.head], m.qk_scale, p.pos[r], out[at..][0..m.head], work[at..][0..m.head], span[at..][0..m.head]);
            }
            const slot = nq + p.stream[r] * words + (layer_bytes + @as(usize, @intCast(p.pos[r])) % p.cap() * m.slot_bytes) / 2;
            for (0..m.kv_heads) |h| {
                const src = (r * m.kv_heads + h) * m.head;
                const ko = slot + h * m.head;
                p.headOut(acc, order, p.k[src..][0..m.head], 1, p.pos[r], out[ko..][0..m.head], work[ko..][0..m.head], span[ko..][0..m.head]);
                const vo = slot + (m.kv_heads + h) * m.head;
                @memcpy(out[vo..][0..m.head], p.v[src..][0..m.head]);
            }
        }
    }

    /// The norm's relative error scales the rotated terms; f32 trig, the angle's use and the products add their ulps.
    pub fn bounds(p: *Qk, want: []const f64, mag: []const f64, allow: []f64) !void {
        const s = p.spec();
        const rel = m.gamma(depth(p.shape)) / 2 + 6 * m.u32_;
        for (allow, want, mag, p.span) |*l, w, work, span| {
            const trig: f64 = if (p.rope) 4 * m.u32_ * span else 0;
            l.* = m.store(w, work * (rel + (s.ops - 6) * m.u32_) + trig);
        }
    }
};
