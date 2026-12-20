//! Muse Glimmer 1.5 on one HIP device: weights, per-stream caches, scratch, and the forward over row segments.
const std = @import("std");
const hip = @import("hip");
const serve = @import("hip_serve");
const c = @import("muse_glimmer_config");
const ops = @import("ops.zig");
const wts = @import("weights.zig");

const Allocator = std.mem.Allocator;
const DeviceBuffer = hip.DeviceBuffer;

/// Rows a decode or verify forward takes at most (all streams' windows together).
pub const round_rows = 32;
/// Rows at or below which a projection runs the NVFP4 product kernel; above, dequantized BF16 through rocBLAS.
pub const product_rows = round_rows;
/// Device bytes kept free past the planned buffers.
const reserve: usize = 768 << 20;
/// Partial bytes the attention splits may take.
const part_room: usize = 256 << 20;

/// A stream's cache layout: the 39 sliding layers' rings first, then the 13 global layers' `window` positions each.
pub const Layout = struct {
    ring: usize,
    window: usize,
    layers: [c.layers]ops.Layer,
    bytes: usize,

    pub fn of(window: usize, chunk: usize) Layout {
        // a chunk's rows land in the ring before its attention reads 2047 older positions: the ring holds both
        const ring = c.sliding_window + chunk;
        var l: Layout = .{ .ring = ring, .window = window, .layers = undefined, .bytes = 0 };
        var sliding: usize = 0;
        var full: usize = 0;
        const ring_bytes = ring * ops.slot_bytes;
        const sliding_total = c.slidingLayers() * ring_bytes;
        for (&l.layers, 0..) |*layer, i| {
            if (c.isFull(i)) {
                layer.* = .{ .offset = sliding_total + full * window * ops.slot_bytes, .cap = window, .window = 0 };
                full += 1;
            } else {
                layer.* = .{ .offset = sliding * ring_bytes, .cap = ring, .window = c.sliding_window };
                sliding += 1;
            }
        }
        l.bytes = sliding_total + c.fullLayers() * window * ops.slot_bytes;
        return l;
    }
};

/// Rows of one stream in a forward: its cache slot, its tokens and the position of the first.
pub const Segment = struct {
    slot: usize,
    tokens: []const u32,
    p0: usize,
    /// Image rows (bf16 [n, hidden], already normed) replacing placeholder rows after the embedding norm.
    splice: ?Splice = null,
};

/// Vision splice hook: `spans` copy rows of `rows` over the segment's rows.
pub const Splice = struct {
    rows: u64,
    spans: []const Span,
    pub const Span = struct { at: usize, from: usize, n: usize };
};

/// DFlash-2 taps: `h` is bf16 [rows, hidden], the output of layer `layer` for the forward's rows in segment order.
pub const TapSink = struct {
    ctx: *anyopaque,
    layers: []const u32,
    take: *const fn (ctx: *anyopaque, layer: u32, h: u64, segments: []const Segment, stream: hip.Stream) anyerror!void,
};

/// Scratch buffers, one allocation, sized to `chunk` rows.
const Scratch = struct {
    buffer: DeviceBuffer,
    h: u64,
    x: u64,
    o: u64,
    q: u64,
    g: u64,
    qn: u64,
    att: u64,
    k: u64,
    v: u64,
    mg: u64,
    mu: u64,
    act: u64,
    part: u64,
    deq: u64,
    logits: u64,
    ids: u64,
    pos: u64,
    base: u64,

    fn bytes(chunk: usize) usize {
        return plan(chunk, null) catch unreachable;
    }

    fn plan(chunk: usize, out: ?*Scratch) !usize {
        var at: usize = 0;
        const Take = struct {
            fn f(cursor: *usize, n: usize) usize {
                const here = std.mem.alignForward(usize, cursor.*, 256);
                cursor.* = here + n;
                return here;
            }
        };
        const r = chunk;
        const offs = [_]usize{
            Take.f(&at, r * c.hidden * 2),
            Take.f(&at, r * c.hidden * 2),
            Take.f(&at, r * c.hidden * 2),
            Take.f(&at, r * c.q_width * 2),
            Take.f(&at, r * c.q_width * 2),
            Take.f(&at, r * c.q_width * 2),
            Take.f(&at, r * c.q_width * 2),
            Take.f(&at, r * c.kv_width * 2),
            Take.f(&at, r * c.kv_width * 2),
            Take.f(&at, r * c.intermediate * 2),
            Take.f(&at, r * c.intermediate * 2),
            Take.f(&at, r * c.intermediate * 2),
            Take.f(&at, part_room),
            Take.f(&at, if (r > product_rows) c.intermediate * c.hidden * 2 else 256),
            Take.f(&at, round_rows * c.vocab * 2),
            Take.f(&at, r * 4),
            Take.f(&at, r * 4),
            Take.f(&at, r * 8),
        };
        if (out) |s| {
            const b = s.buffer.base();
            s.h = b + offs[0];
            s.x = b + offs[1];
            s.o = b + offs[2];
            s.q = b + offs[3];
            s.g = b + offs[4];
            s.qn = b + offs[5];
            s.att = b + offs[6];
            s.k = b + offs[7];
            s.v = b + offs[8];
            s.mg = b + offs[9];
            s.mu = b + offs[10];
            s.act = b + offs[11];
            s.part = b + offs[12];
            s.deq = b + offs[13];
            s.logits = b + offs[14];
            s.ids = b + offs[15];
            s.pos = b + offs[16];
            s.base = b + offs[17];
        }
        return at;
    }
};

pub const Engine = struct {
    gpa: Allocator,
    io: std.Io,
    driver: hip.Runtime,
    ctx: hip.Context,
    stream: hip.Stream,
    blas: hip.blas.Blas,
    ops: ops.Ops,
    w: wts.Weights,
    launcher: hip.Launcher,
    arena: hip.Arena,
    drawer: serve.draw.Drawer,
    scratch: Scratch,
    meta: hip.HostBuffer,
    layout: Layout,
    /// One cache per stream, `layout.bytes` each.
    caches: []DeviceBuffer,
    chunk: usize,
    window: usize,
    taps: ?TapSink = null,

    pub const Options = struct { window: usize, streams: usize, chunk: usize = 2048, fixed: bool = false };

    pub fn load(a: Allocator, io: std.Io, dev: hip.Device, dir: []const u8, o: Options) !*Engine {
        if (o.window == 0 or o.streams == 0 or o.chunk < round_rows) return error.Invalid;
        const e = try a.create(Engine);
        errdefer a.destroy(e);
        e.gpa = a;
        e.io = io;
        e.chunk = o.chunk;
        e.window = o.window;
        e.taps = null;
        e.driver = try hip.Runtime.open();
        errdefer e.driver.close();
        _ = try hip.Device.kernelCaps(&e.driver, dev.index);
        e.ctx = try hip.Context.init(&e.driver, dev.index);
        errdefer e.ctx.deinit();
        e.stream = try hip.Stream.init(&e.driver);
        errdefer e.stream.deinit();
        e.blas = try hip.blas.Blas.open(e.stream);
        errdefer e.blas.close();
        e.ops = try ops.Ops.load(&e.driver, dev.index);
        errdefer e.ops.unload();
        e.w = try wts.load(a, io, &e.driver, dir);
        errdefer e.w.deinit();
        e.launcher = try hip.Launcher.load(&e.driver, dev.policy.choices(), hip.kernels.images);
        errdefer e.launcher.unload();
        e.arena = try hip.Arena.init(&e.driver, 8 << 20);
        errdefer e.arena.deinit();
        e.drawer = try serve.draw.Drawer.init(a, &e.driver, .bf16, c.vocab, round_rows);
        errdefer e.drawer.deinit();
        e.scratch.buffer = try DeviceBuffer.alloc(&e.driver, Scratch.bytes(o.chunk));
        errdefer e.scratch.buffer.free();
        _ = try Scratch.plan(o.chunk, &e.scratch);
        e.meta = try hip.HostBuffer.alloc(&e.driver, o.chunk * 16);
        errdefer e.meta.free();
        e.layout = Layout.of(o.window, o.chunk);
        const free = (try e.ctx.memInfo()).free -| reserve;
        const fit = free / e.layout.bytes;
        const streams = @min(o.streams, fit);
        if (streams == 0 or (o.fixed and streams != o.streams)) return error.MuseGlimmerCachesDoNotFit;
        e.caches = try a.alloc(DeviceBuffer, streams);
        errdefer a.free(e.caches);
        var made: usize = 0;
        errdefer for (e.caches[0..made]) |*b| b.free();
        for (e.caches) |*b| {
            b.* = try DeviceBuffer.alloc(&e.driver, e.layout.bytes);
            made += 1;
        }
        return e;
    }

    pub fn deinit(e: *Engine) void {
        e.ctx.makeCurrent() catch {};
        e.stream.synchronize() catch {};
        for (e.caches) |*b| b.free();
        e.gpa.free(e.caches);
        e.meta.free();
        e.scratch.buffer.free();
        e.drawer.deinit();
        e.arena.deinit();
        e.launcher.unload();
        e.w.deinit();
        e.ops.unload();
        e.blas.close();
        e.stream.deinit();
        e.ctx.deinit();
        e.driver.close();
        e.gpa.destroy(e);
    }

    pub fn drawOps(e: *Engine) hip.ops.Ops {
        return .{ .l = &e.launcher, .bf16 = true, .stream = e.stream.handle, .arena = &e.arena };
    }

    fn project(e: *Engine, x: u64, p: ops.Proj, out: u64, rows: usize, ldo: usize) !void {
        if (rows <= product_rows) return e.ops.product(e.stream, x, p, out, rows, ldo);
        if (ldo != p.n) return error.Invalid;
        try e.ops.dequant(e.stream, p, e.scratch.deq);
        try e.blas.projectScaled(x, e.scratch.deq, out, rows, p.n, p.k, p.global);
    }

    fn uploadMeta(e: *Engine, segments: []const Segment, rows: usize) !void {
        const host = e.meta.slice(u8);
        const ids = std.mem.bytesAsSlice(i32, host[0 .. rows * 4]);
        const pos = std.mem.bytesAsSlice(i32, host[e.chunk * 4 ..][0 .. rows * 4]);
        const base = std.mem.bytesAsSlice(u64, host[e.chunk * 8 ..][0 .. rows * 8]);
        var at: usize = 0;
        for (segments) |s| {
            const cache = e.caches[s.slot].base();
            for (s.tokens, 0..) |t, i| {
                ids[at + i] = @intCast(t);
                pos[at + i] = @intCast(s.p0 + i);
                base[at + i] = cache;
            }
            at += s.tokens.len;
        }
        const d = e.scratch;
        try check(&e.driver, e.driver.api.hipMemcpyHtoDAsync(@ptrFromInt(d.ids), host.ptr, rows * 4, e.stream.handle));
        try check(&e.driver, e.driver.api.hipMemcpyHtoDAsync(@ptrFromInt(d.pos), host[e.chunk * 4 ..].ptr, rows * 4, e.stream.handle));
        try check(&e.driver, e.driver.api.hipMemcpyHtoDAsync(@ptrFromInt(d.base), host[e.chunk * 8 ..].ptr, rows * 8, e.stream.handle));
    }

    /// Checks the segments: distinct slots, positions inside the window, tokens in the vocabulary, rows in range.
    pub fn validate(e: *const Engine, segments: []const Segment, prompt: bool) !usize {
        if (segments.len == 0) return error.Invalid;
        var rows: usize = 0;
        for (segments, 0..) |s, i| {
            if (s.tokens.len == 0 or s.slot >= e.caches.len or s.p0 + s.tokens.len > e.window) return error.Invalid;
            for (segments[0..i]) |prev| if (prev.slot == s.slot) return error.Invalid;
            for (s.tokens) |t| if (t >= c.vocab) return error.InvalidMuseGlimmerToken;
            rows += s.tokens.len;
        }
        if (rows > (if (prompt) e.chunk else round_rows)) return error.Invalid;
        if (prompt and segments.len != 1) return error.Invalid;
        return rows;
    }

    /// The segments' rows through the decoder, K/V written; logits bf16 [heads, vocab] of the last `heads` rows.
    pub fn forward(e: *Engine, segments: []const Segment, prompt: bool, heads: usize) !?u64 {
        const rows = try e.validate(segments, prompt);
        if (heads > rows or heads > round_rows) return error.Invalid;
        try e.uploadMeta(segments, rows);
        const d = e.scratch;
        const s = e.stream;
        const cfg = &e.w.config;
        const hidden = c.hidden;
        try e.ops.embedNorm(s, d.ids, e.w.embed, d.h, rows, cfg.rms_norm_eps);
        var at: usize = 0;
        for (segments) |seg| {
            if (seg.splice) |sp| for (sp.spans) |span| {
                if (span.at + span.n > seg.tokens.len) return error.Invalid;
                try check(&e.driver, e.driver.api.hipMemcpyDtoDAsync(@ptrFromInt(d.h + (at + span.at) * hidden * 2), @ptrFromInt(sp.rows + span.from * hidden * 2), span.n * hidden * 2, s.handle));
            };
            at += seg.tokens.len;
        }
        try e.ops.rms(s, d.h, e.w.layers[0].input_norm, d.x, rows, hidden, cfg.rms_norm_eps);
        var longest: usize = 0;
        for (segments) |seg| longest = @max(longest, seg.p0 + seg.tokens.len);
        const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(ops.head_dim)));
        for (e.w.layers, 0..) |l, li| {
            const lay = e.layout.layers[li];
            try e.project(d.x, l.q, d.q, rows, c.q_width);
            try e.project(d.x, l.gate, d.g, rows, c.q_width);
            try e.project(d.x, l.k, d.k, rows, c.kv_width);
            try e.project(d.x, l.v, d.v, rows, c.kv_width);
            try e.ops.qk(s, d.q, d.k, d.v, d.pos, d.base, lay, if (l.sliding) e.w.inv else 0, cfg.qk_scale_factor, cfg.rms_norm_eps, d.qn, rows);
            const span = if (lay.window > 0) @min(longest, lay.window) else longest;
            const sp = ops.splitPlan(span, rows, part_room);
            try e.ops.attend(s, d.qn, d.pos, d.base, lay, sp.splits, sp.keys, scale, d.part, rows);
            try e.ops.combineGate(s, d.part, sp.splits, d.g, d.att, rows);
            try e.project(d.att, l.o, d.o, rows, hidden);
            try e.ops.postAddRms(s, d.o, d.h, l.post_attn_norm, cfg.post_norm_eps, l.pre_ffn_norm, cfg.rms_norm_eps, d.x, rows, hidden);
            try e.project(d.x, l.mlp_gate, d.mg, rows, c.intermediate);
            try e.project(d.x, l.mlp_up, d.mu, rows, c.intermediate);
            try e.ops.swiglu(s, d.mg, d.mu, d.act, rows * c.intermediate);
            try e.project(d.act, l.mlp_down, d.o, rows, hidden);
            const next = if (li + 1 < c.layers) e.w.layers[li + 1].input_norm else e.w.final_norm;
            try e.ops.postAddRms(s, d.o, d.h, l.post_ffn_norm, cfg.post_norm_eps, next, cfg.rms_norm_eps, d.x, rows, hidden);
            if (e.taps) |t| if (std.mem.indexOfScalar(u32, t.layers, @intCast(li)) != null) try t.take(t.ctx, @intCast(li), d.h, segments, s);
        }
        if (heads == 0) return null;
        const hx = d.x + (rows - heads) * hidden * 2;
        try e.ops.product(s, hx, e.w.head, d.logits, heads, c.vocab);
        try e.ops.softcap(s, d.logits, heads * c.vocab, cfg.final_logit_softcapping);
        return d.logits;
    }
};

fn check(r: *const hip.Runtime, res: hip.abi.Result) !void {
    if (res != 0) {
        std.log.err("muse_glimmer hip: {s}", .{r.errorName(res)});
        return error.HipFailed;
    }
}

test "muse_glimmer hip: cache layout puts the rings first and fits a chunk past the window" {
    const l = Layout.of(32768, 2048);
    try std.testing.expectEqual(@as(usize, 4096), l.ring);
    try std.testing.expectEqual(@as(usize, 0), l.layers[0].offset);
    try std.testing.expectEqual(@as(usize, 32768), l.layers[3].cap);
    try std.testing.expectEqual(@as(usize, 0), l.layers[3].window);
    try std.testing.expectEqual(@as(usize, 39 * 4096 * ops.slot_bytes), l.layers[3].offset);
    try std.testing.expectEqual(@as(usize, 39 * 4096 * ops.slot_bytes + 32768 * ops.slot_bytes), l.layers[7].offset);
    try std.testing.expectEqual(@as(usize, 4096 * ops.slot_bytes), l.layers[1].offset);
    try std.testing.expectEqual(l.layers[51].offset + 32768 * ops.slot_bytes, l.bytes);
}

test "muse_glimmer hip: scratch planning grows with the chunk" {
    try std.testing.expect(Scratch.bytes(4096) > Scratch.bytes(2048));
    try std.testing.expect(Scratch.bytes(32) < Scratch.bytes(2048));
}
