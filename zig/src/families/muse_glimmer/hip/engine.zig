//! Muse Glimmer 1.5 on one HIP device: weights, the paged KV, scratch, and the forward over row segments.
const std = @import("std");
const hip = @import("hip");
const serve = @import("hip_serve");
const c = @import("muse_glimmer_config");
const ops = @import("ops.zig");
const wts = @import("weights.zig");
pub const kv = @import("kv.zig");

const Allocator = std.mem.Allocator;
const DeviceBuffer = hip.DeviceBuffer;
const attn = hip.mg_attention;
const pre = hip.mg_prefill;

/// Rows a decode or verify forward takes at most (all streams' windows together).
pub const round_rows = 256;
/// Default prompt chunk on gfx12 (fills 64 CUs on prefill attention); narrows if VRAM is tight.
pub const default_chunk: usize = 4096;
/// Device bytes kept free past the planned buffers.
const reserve: usize = 768 << 20;

/// Rows of one stream in a forward: its page table row, its tokens and the position of the first.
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
    takePlan: ?*const fn (ctx: *anyopaque, layer: u32, h: u64, pos: u64, slot: u64, rows: usize, stream: hip.Stream) anyerror!void = null,
};

/// Scratch buffers, one allocation, sized to `chunk` rows and the attention partials of a round at `window`.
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
    act: u64,
    part_o: u64,
    part_ml: u64,
    logits: u64,
    ids: u64,
    pos: u64,
    slot: u64,
    meta: u64,
    groups: u64,

    fn bytes(chunk: usize, window: usize) usize {
        return plan(chunk, window, null) catch unreachable;
    }

    /// The chunk stride of the partials: the most chunks a row splits into on either layer kind.
    fn chunks(window: usize) usize {
        return @max(kv.mostChunks(window, .ring), kv.mostChunks(window, .full));
    }

    fn plan(chunk: usize, window: usize, out: ?*Scratch) !usize {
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
            Take.f(&at, attn.partOBytes(round_rows, chunks(window))),
            Take.f(&at, attn.partMlBytes(round_rows, chunks(window))),
            Take.f(&at, round_rows * c.vocab * 2),
            Take.f(&at, r * 4),
            Take.f(&at, r * 4),
            Take.f(&at, r * 4),
            Take.f(&at, r * @sizeOf(attn.RowMeta)),
            Take.f(&at, round_rows * @sizeOf(attn.Group)),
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
            s.act = b + offs[9];
            s.part_o = b + offs[10];
            s.part_ml = b + offs[11];
            s.logits = b + offs[12];
            s.ids = b + offs[13];
            s.pos = b + offs[14];
            s.slot = b + offs[15];
            s.meta = b + offs[16];
            s.groups = b + offs[17];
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
    pre_mod: hip.Module,
    pre: pre.Kernels,
    arena: hip.Arena,
    drawer: serve.draw.Drawer,
    scratch: Scratch,
    meta: hip.HostBuffer,
    kv: kv.Kv,
    /// The round's verify groups and, per layer kind, its partials' chunk stride and verify blocks.
    round: Round = .{},
    graphs: Graphs,
    graphs_on: bool = true,
    chunk: usize,
    window: usize,
    taps: ?TapSink = null,
    /// The prompt cache's device bytes and the states it keeps at most (0: any number).
    cache_bytes: usize = 0,
    cache_slots: usize = 0,

    /// `cache_gib`: --prompt-cache-gib (null: up to 1 GiB the streams leave); `spare`, `stream_spare`: drafter bytes.
    pub const Options = struct { window: usize, streams: usize, chunk: usize = default_chunk, fixed: bool = false, narrow: bool = false, cache_gib: ?f64 = null, cache_slots: usize = 0, spare: usize = 0, stream_spare: usize = 0 };

    pub fn load(a: Allocator, io: std.Io, dev: hip.Device, dir: []const u8, o: Options) !*Engine {
        if (o.window == 0 or o.streams == 0 or o.chunk < round_rows) return error.Invalid;
        const e = try a.create(Engine);
        errdefer a.destroy(e);
        e.gpa = a;
        e.io = io;
        e.chunk = o.chunk;
        e.window = o.window;
        e.taps = null;
        e.graphs = Graphs.init(a);
        errdefer e.graphs.deinit();
        e.graphs_on = dev.policy.graphsOn();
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
        e.launcher = try hip.Launcher.load(&e.driver, dev.policy.choices(), hip.kernels.images);
        errdefer e.launcher.unload();
        if (!e.launcher.nvfp4_wmma.wmma12) return error.MuseGlimmerHipNeedsGfx12;
        e.pre_mod = try hip.Module.load(&e.driver, hip.kernels.images[@backingInt(hip.kernels.Group.mg_prefill)]);
        errdefer e.pre_mod.unload();
        e.pre = try pre.Kernels.load(e.pre_mod, hip.kernels.arch);
        if (!e.pre.gfx12) return error.MuseGlimmerHipNeedsGfx12;
        e.w = try wts.load(a, io, &e.driver, dir, &e.launcher.nvfp4_wmma, e.stream);
        errdefer e.w.deinit();
        e.arena = try hip.Arena.init(&e.driver, 8 << 20);
        errdefer e.arena.deinit();
        e.drawer = try serve.draw.Drawer.init(a, &e.driver, .bf16, c.vocab, round_rows);
        errdefer e.drawer.deinit();
        const free = (try e.ctx.memInfo()).free -| reserve -| o.spare;
        const asked = try cacheAsked(o.cache_gib);
        if (asked) |b| if (b >= free) return error.MuseGlimmerPromptCacheDoesNotFit;
        const room = free - (asked orelse 0);
        const chunk = pickChunk(room, o.window, o.streams, o.chunk, o.narrow, o.stream_spare);
        e.chunk = chunk;
        const fit = fitStreams(room, o.window, o.streams, chunk, o.stream_spare);
        if (fit == 0 or (o.fixed and fit != o.streams)) return error.MuseGlimmerCachesDoNotFit;
        e.scratch.buffer = try DeviceBuffer.alloc(&e.driver, Scratch.bytes(chunk, o.window));
        errdefer e.scratch.buffer.free();
        _ = try Scratch.plan(chunk, o.window, &e.scratch);
        e.meta = try hip.HostBuffer.alloc(&e.driver, metaBytes(chunk));
        errdefer e.meta.free();
        const per = kv.Plan.of(o.window, chunk, 1).streamBytes() + o.stream_spare;
        e.cache_bytes = asked orelse @min(default_cache, room -| Scratch.bytes(chunk, o.window) -| fit * per);
        e.cache_slots = o.cache_slots;
        e.kv = try kv.Kv.init(a, &e.driver, kv.Plan.of(o.window, chunk, fit));
        e.round = .{};
        return e;
    }

    pub fn deinit(e: *Engine) void {
        e.ctx.makeCurrent() catch {};
        e.stream.synchronize() catch {};
        if (e.graphs.rounds > 0) {
            std.log.info("muse_glimmer HIP graphs: captured={d} replayed={d} rounds={d}", .{ e.graphs.captured, e.graphs.replayed, e.graphs.rounds });
        }
        e.graphs.deinit();
        e.kv.deinit(e.gpa);
        e.meta.free();
        e.scratch.buffer.free();
        e.drawer.deinit();
        e.arena.deinit();
        e.pre_mod.unload();
        e.launcher.unload();
        e.w.deinit();
        e.ops.unload();
        e.blas.close();
        e.stream.deinit();
        e.ctx.deinit();
        e.driver.close();
        e.gpa.destroy(e);
    }

    /// Streams the pages were planned for: one page table row each.
    pub fn streams(e: *const Engine) usize {
        return e.kv.plan.streams;
    }

    pub fn drawOps(e: *Engine) hip.ops.Ops {
        return .{ .l = &e.launcher, .bf16 = true, .stream = e.stream.handle, .arena = &e.arena };
    }

    /// out = x times the records in one launch: prompt rows by the GEMM at any count (cuts keep bits), others the GEMV.
    fn project(e: *Engine, x: u64, parts: []const hip.nvfp4_wmma.Part, k: usize, rows: usize, epi: hip.nvfp4_wmma.Epi, gemm: bool) !void {
        if (!gemm) return e.launcher.nvfp4_wmma.go(&e.driver, x, k, rows, k, parts, epi, e.stream.handle);
        const a = try gemmArgs(x, parts, k, rows, epi);
        if (epi == .swiglu) return e.pre.swiglu(&e.driver, a, e.stream.handle);
        try e.pre.gemm(&e.driver, a, e.stream.handle);
    }

    /// o = x . p then h += rms(o)*pw, x = rms(h)*nw (unfused r16/DTVB1 + postAddRms beats atomic tail on gfx12).
    fn projectAdd(e: *Engine, x: u64, p: ops.Proj, k: usize, rows: usize, pw: u64, nw: u64, gemm: bool) !void {
        const d = e.scratch;
        const cfg = &e.w.config;
        try e.project(x, &.{p.part(d.o)}, k, rows, .bf16, gemm);
        try e.ops.postAddRms(e.stream, d.o, d.h, pw, cfg.post_norm_eps, nw, cfg.rms_norm_eps, d.x, rows, c.hidden);
    }

    /// The rows' ids, positions, table rows and verify groups to the device; the round's plan per layer kind.
    fn uploadMeta(e: *Engine, segments: []const Segment, rows: usize, prompt: bool) !void {
        // the previous forward's copies read this host buffer: they finish before it is rewritten
        try e.stream.synchronize();
        const host = e.meta.slice(u8);
        const m = metaViews(host, e.chunk);
        var at: usize = 0;
        for (segments) |s| {
            for (s.tokens, 0..) |t, i| {
                m.ids[at + i] = @intCast(t);
                m.pos[at + i] = @intCast(s.p0 + i);
                m.slot[at + i] = @intCast(s.slot);
                m.rows[at + i] = .{ .pos = @intCast(s.p0 + i), .seq = @intCast(s.slot) };
            }
            at += s.tokens.len;
        }
        const d = e.scratch;
        const h = host.ptr;
        try check(&e.driver, e.driver.api.hipMemcpyHtoDAsync(@ptrFromInt(d.ids), h, rows * 4, e.stream.handle));
        try check(&e.driver, e.driver.api.hipMemcpyHtoDAsync(@ptrFromInt(d.pos), h + e.chunk * 4, rows * 4, e.stream.handle));
        try check(&e.driver, e.driver.api.hipMemcpyHtoDAsync(@ptrFromInt(d.slot), h + e.chunk * 8, rows * 4, e.stream.handle));
        try check(&e.driver, e.driver.api.hipMemcpyHtoDAsync(@ptrFromInt(d.meta), h + e.chunk * 12, rows * 8, e.stream.handle));
        if (prompt) return;
        const n = try attn.buildGroups(m.rows[0..rows], m.groups);
        try check(&e.driver, e.driver.api.hipMemcpyHtoDAsync(@ptrFromInt(d.groups), h + e.chunk * 20, n * 8, e.stream.handle));
        e.round.groups = @intCast(n);
        e.round.verify = n < rows;
        inline for (.{ kv.Kind.ring, kv.Kind.full }, 0..) |kind, i| {
            e.round.chunks[i] = attn.maxChunks(m.rows[0..rows], kv.windowOf(kind));
            e.round.supers[i] = attn.verifySupers(m.rows[0..rows], kv.windowOf(kind));
        }
    }

    /// QK norms and RoPE: q into `qn`, k and v into layer `li`'s bf16 pages in attention's fragment order.
    fn qkKv(e: *Engine, li: usize, inv: u64, rows: usize) !void {
        const d = e.scratch;
        const kind = kv.kindOf(li);
        const pool = e.kv.pool(li);
        const cfg = &e.w.config;
        try e.ops.qkKv(e.stream, .{
            .q = d.q,
            .k = d.k,
            .v = d.v,
            .meta = d.meta,
            .inv = inv,
            .q_out = d.qn,
            .tables = e.kv.table(kind),
            .kpool = pool.k,
            .vpool = pool.v,
            .qk_scale = cfg.qk_scale_factor,
            .eps = cfg.rms_norm_eps,
            .table_ld = @intCast(e.kv.plan.ld(kind)),
            .wrap = @intCast(pool.wrap),
            .count = pool.count,
        }, rows);
    }

    /// Prefill or decode/verify and merge over the pages (writing K/V first only for non-bf16 caches).
    fn attend(e: *Engine, li: usize, segments: []const Segment, rows: usize, prompt: bool) !void {
        const d = e.scratch;
        const s = e.stream.handle;
        const kind = kv.kindOf(li);
        const pool = e.kv.pool(li);
        const table = e.kv.table(kind);
        const ld = e.kv.plan.ld(kind);
        const window = kv.windowOf(kind);
        const rows32: u32 = @intCast(rows);
        if (pool.cache != .bf16) try attn.kvWrite(&e.launcher, pool, .{ .k = d.k, .v = d.v, .meta = d.meta, .tables = table, .table_ld = ld, .rows = rows32 }, s);
        if (prompt) {
            const seg = segments[0];
            const row = table + seg.slot * ld * 4;
            const chunk: attn.Chunk = .{ .q = d.qn, .gate = d.g, .out = d.att, .table = row, .rows = rows32, .p0 = @intCast(seg.p0), .window = window };
            return attn.prefill(&e.launcher, pool, chunk, softmax_scale, s);
        }
        const k = @backingInt(kind);
        const r: attn.Rows = .{ .q = d.qn, .meta = d.meta, .tables = table, .table_ld = ld, .rows = rows32, .window = window, .max_chunks = e.round.chunks[k], .part_o = d.part_o, .part_ml = d.part_ml };
        if (e.round.verify) {
            try attn.verify(&e.launcher, pool, r, d.groups, e.round.groups, e.round.supers[k], softmax_scale, s);
        } else try attn.decode(&e.launcher, pool, r, softmax_scale, s);
        try attn.merge(&e.launcher, r, .{ .gate = d.g, .out = d.att }, s);
    }

    /// Checks the segments: distinct slots, positions inside the window, tokens in the vocabulary, rows in range.
    pub fn validate(e: *const Engine, segments: []const Segment, prompt: bool) !usize {
        if (segments.len == 0) return error.Invalid;
        var rows: usize = 0;
        for (segments, 0..) |s, i| {
            if (s.tokens.len == 0 or s.slot >= e.streams() or s.p0 + s.tokens.len > e.window) return error.Invalid;
            for (segments[0..i]) |prev| if (prev.slot == s.slot) return error.Invalid;
            for (s.tokens) |t| if (t >= c.vocab) return error.InvalidMuseGlimmerToken;
            rows += s.tokens.len;
        }
        if (rows > (if (prompt) e.chunk else round_rows)) return error.Invalid;
        if (prompt and segments.len != 1) return error.Invalid;
        return rows;
    }

    fn graphKey(e: *const Engine, rows: usize, heads: usize) GraphKey {
        return .{
            .rows = @intCast(rows),
            .heads = @intCast(heads),
            .groups = @intCast(e.round.groups),
            .verify = e.round.verify,
            .chunks = .{ @intCast(e.round.chunks[0]), @intCast(e.round.chunks[1]) },
            .supers = .{ @intCast(e.round.supers[0]), @intCast(e.round.supers[1]) },
            .taps = e.taps != null,
        };
    }

    const Capture = struct {
        e: *Engine,
        rows: usize,
        heads: usize,
        fn run(x: Capture) anyerror!void {
            return x.e.forwardBody(&.{}, x.rows, false, x.heads);
        }
    };

    /// The decoder kernels after metadata upload: graph-capturable when `!prompt` and no vision splice.
    fn forwardBody(e: *Engine, segments: []const Segment, rows: usize, prompt: bool, heads: usize) !void {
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
        for (e.w.layers, 0..) |l, li| {
            try e.project(d.x, &.{ l.q.part(d.q), l.k.part(d.k), l.v.part(d.v), l.gate.part(d.g) }, hidden, rows, .bf16, prompt);
            const inv = if (l.sliding) e.w.inv else 0;
            if (e.kv.pool(li).cache == .bf16) {
                try e.qkKv(li, inv, rows);
            } else try e.ops.qk(s, d.q, d.k, d.pos, inv, cfg.qk_scale_factor, cfg.rms_norm_eps, d.qn, d.k, rows);
            try e.attend(li, segments, rows, prompt);
            try e.projectAdd(d.att, l.o, c.q_width, rows, l.post_attn_norm, l.pre_ffn_norm, prompt);
            try e.project(d.x, &.{ l.mlp_gate.part(d.act), l.mlp_up.part(d.act) }, hidden, rows, .swiglu, prompt);
            const next = if (li + 1 < c.layers) e.w.layers[li + 1].input_norm else e.w.final_norm;
            try e.projectAdd(d.act, l.mlp_down, c.intermediate, rows, l.post_ffn_norm, next, prompt);
            if (e.taps) |t| if (std.mem.indexOfScalar(u32, t.layers, @intCast(li)) != null) {
                if (!prompt and t.takePlan != null) {
                    try t.takePlan.?(t.ctx, @intCast(li), d.h, d.pos, d.slot, rows, s);
                } else {
                    try t.take(t.ctx, @intCast(li), d.h, segments, s);
                }
            };
        }
        if (heads == 0) return;
        const hx = d.x + (rows - heads) * hidden * 2;
        // vocab (202048) is not a multiple of mg_prefill's 256-col tile; exact WMMA serves every head count
        try e.project(hx, &.{e.w.head.part(d.logits)}, hidden, heads, .bf16, false);
        try e.ops.softcap(s, d.logits, heads * c.vocab, cfg.final_logit_softcapping);
    }

    /// The segments' rows through the decoder, K/V written; logits bf16 [heads, vocab] of the last `heads` rows.
    pub fn forward(e: *Engine, segments: []const Segment, prompt: bool, heads: usize) !?u64 {
        const rows = try e.validate(segments, prompt);
        if (heads > rows or heads > round_rows) return error.Invalid;
        try e.uploadMeta(segments, rows, prompt);
        const can_graph = !prompt and e.graphs_on and !hasSplice(segments) and (e.taps == null or e.taps.?.takePlan != null);
        if (can_graph) {
            const entry = try e.graphs.find(e.graphKey(rows, heads));
            e.graphs.rounds += 1;
            switch (entry.state) {
                .ready => {
                    try entry.exec.?.launchOn(e.stream);
                    e.graphs.replayed += 1;
                },
                .seen => {
                    try e.stream.synchronize();
                    if (try Graphs.record(e.stream, Capture{ .e = e, .rows = rows, .heads = heads }, Capture.run)) |rec| {
                        if (e.graphs.keep(entry, rec.graph, e.stream, {})) {
                            try entry.exec.?.launchOn(e.stream);
                        } else |_| try e.forwardBody(segments, rows, false, heads);
                    } else {
                        entry.state = .failed;
                        try e.forwardBody(segments, rows, false, heads);
                    }
                },
                .failed => try e.forwardBody(segments, rows, false, heads),
            }
        } else try e.forwardBody(segments, rows, prompt, heads);
        return if (heads == 0) null else e.scratch.logits;
    }
};

/// The prompt cache when --prompt-cache-gib is not given: at most this much of what the streams leave.
const default_cache: usize = 1 << 30;

/// The bytes --prompt-cache-gib asks for (null: not given).
pub fn cacheAsked(gib: ?f64) !?usize {
    const g = gib orelse return null;
    if (!std.math.isFinite(g) or g < 0 or g >= 1 << 32) return error.BadCacheBudget;
    return @intFromFloat(g * (1 << 30));
}

/// A verify or decode round's plan: its verify groups and, per layer kind (ring, full), the chunk stride and blocks.
const Round = struct { groups: u32 = 0, verify: bool = false, chunks: [2]u32 = .{ 1, 1 }, supers: [2]u32 = .{ 2, 2 } };
const GraphKey = struct { rows: u16, heads: u16, groups: u16, verify: bool, chunks: [2]u16, supers: [2]u16, taps: bool };
const Graphs = hip.graph_cache.Cache(GraphKey, void);

fn hasSplice(segments: []const Segment) bool {
    for (segments) |seg| if (seg.splice != null) return true;
    return false;
}

const softmax_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(ops.head_dim)));

/// Host bytes of a forward's metadata: ids, positions, slots [chunk] i32, row metas [chunk], groups [round_rows].
fn metaBytes(chunk: usize) usize {
    return chunk * 20 + round_rows * @sizeOf(attn.Group);
}

const Meta = struct { ids: []i32, pos: []i32, slot: []i32, rows: []attn.RowMeta, groups: []attn.Group };

fn metaViews(host: []u8, chunk: usize) Meta {
    return .{
        .ids = @alignCast(std.mem.bytesAsSlice(i32, host[0 .. chunk * 4])),
        .pos = @alignCast(std.mem.bytesAsSlice(i32, host[chunk * 4 ..][0 .. chunk * 4])),
        .slot = @alignCast(std.mem.bytesAsSlice(i32, host[chunk * 8 ..][0 .. chunk * 4])),
        .rows = @alignCast(std.mem.bytesAsSlice(attn.RowMeta, host[chunk * 12 ..][0 .. chunk * 8])),
        .groups = @alignCast(std.mem.bytesAsSlice(attn.Group, host[chunk * 20 ..][0 .. round_rows * 8])),
    };
}

fn check(r: *const hip.Runtime, res: hip.abi.Result) !void {
    if (res != 0) {
        std.log.err("muse_glimmer hip: {s}", .{r.errorName(res)});
        return error.HipFailed;
    }
}

test "muse_glimmer hip: the prompt cache budget is finite and nonnegative" {
    try std.testing.expectEqual(@as(?usize, null), try cacheAsked(null));
    try std.testing.expectEqual(@as(?usize, 0), try cacheAsked(0));
    try std.testing.expectEqual(@as(?usize, 3 << 29), try cacheAsked(1.5));
    for ([_]f64{ -1, std.math.nan(f64), std.math.inf(f64), 1 << 32 }) |g| try std.testing.expectError(error.BadCacheBudget, cacheAsked(g));
}

test "muse_glimmer hip: scratch planning grows with the chunk" {
    try std.testing.expect(Scratch.bytes(4096, 32768) > Scratch.bytes(2048, 32768));
    try std.testing.expect(Scratch.bytes(32, 32768) < Scratch.bytes(2048, 32768));
    try std.testing.expect(Scratch.bytes(2048, 1 << 20) > Scratch.bytes(2048, 32768));
}

/// The prompt GEMM's launch over the projections' records: contiguous segments, or SwiGLU's gate and up pair.
fn gemmArgs(x: u64, parts: []const hip.nvfp4_wmma.Part, k: usize, rows: usize, epi: hip.nvfp4_wmma.Epi) !pre.Args {
    if (epi == .f32 or parts.len == 0 or parts.len > 4) return error.Invalid;
    if (epi == .swiglu and parts.len != 2) return error.Invalid;
    const ki: c_int = @intCast(k);
    var a: pre.Args = .{ .x = x, .seg = undefined, .ldx = ki, .m = @intCast(rows), .n = 0, .k = ki, .nseg = @intCast(parts.len), .rec = 1 };
    for (&a.seg) |*g| g.* = .{ .w = 0, .y = 0, .s2 = 0, .ldy = 0, .n0 = 0, .n = 0 };
    for (parts, 0..) |p, i| {
        const n: c_int = @intCast(p.n);
        a.seg[i] = .{ .w = p.pack, .y = p.out, .s2 = p.global, .ldy = @intCast(p.ldo), .n0 = if (epi == .swiglu) 0 else a.n, .n = n };
        a.n += n;
    }
    return a;
}

test "prompt GEMM args pack projections as contiguous segments and SwiGLU as a pair" {
    const P = hip.nvfp4_wmma.Part;
    const qkvg = [_]P{
        .{ .pack = 16, .out = 32, .global = 1, .n = 4096, .ldo = 4096 },
        .{ .pack = 48, .out = 64, .global = 2, .n = 256, .ldo = 256 },
        .{ .pack = 80, .out = 96, .global = 3, .n = 256, .ldo = 256 },
        .{ .pack = 112, .out = 128, .global = 4, .n = 4096, .ldo = 4096 },
    };
    const a = try gemmArgs(256, &qkvg, 6656, 2048, .bf16);
    try pre.validate(a, .{});
    try std.testing.expectEqual(@as(c_int, 4608), a.seg[3].n0);
    try std.testing.expectEqual(@as(c_int, 1), a.rec);
    const gu = [_]P{ .{ .pack = 16, .out = 32, .global = 1, .n = 19968, .ldo = 19968 }, .{ .pack = 48, .out = 32, .global = 2, .n = 19968, .ldo = 19968 } };
    try pre.validate(try gemmArgs(256, &gu, 6656, 300, .swiglu), .{ .pair = true });
    try std.testing.expectError(error.Invalid, gemmArgs(256, &gu, 6656, 300, .f32));
}

/// Streams that fit in `free` past `chunk`'s scratch, each its ring pages plus `spare`, at most `streams`.
fn fitStreams(free: usize, window: usize, streams: usize, chunk: usize, spare: usize) usize {
    const room = free -| Scratch.bytes(chunk, window);
    return @min(streams, room / (kv.Plan.of(window, chunk, 1).streamBytes() + spare));
}

/// Largest prompt chunk (halving down to 1024 when `narrow`) that does not sacrifice admitted streams.
pub fn pickChunk(free: usize, window: usize, streams: usize, want: usize, narrow: bool, spare: usize) usize {
    var chunk = want;
    if (!narrow) return chunk;
    while (chunk > 1024 and chunk % 2 == 0) {
        const next = chunk / 2;
        if (fitStreams(free, window, streams, next, spare) > fitStreams(free, window, streams, chunk, spare)) chunk = next else break;
    }
    return chunk;
}

test "muse_glimmer hip engine: pickChunk keeps 4096 when streams fit and narrows only to admit more" {
    const window: usize = 131072;
    const s4 = Scratch.bytes(4096, window);
    const b4 = kv.Plan.of(window, 4096, 1).streamBytes();
    const s2 = Scratch.bytes(2048, window);
    const b2 = kv.Plan.of(window, 2048, 1).streamBytes();
    // plenty of VRAM for 4 streams at 4096: stays 4096
    try std.testing.expectEqual(@as(usize, 4096), pickChunk(s4 + 4 * b4, window, 4, 4096, true, 0));
    // tight VRAM where 2048 admits 2 streams and 4096 admits only 1: narrows to 2048
    const tight = s2 + 2 * b2;
    try std.testing.expect(fitStreams(tight, window, 4, 4096, 0) < fitStreams(tight, window, 4, 2048, 0));
    try std.testing.expectEqual(@as(usize, 2048), pickChunk(tight, window, 4, 4096, true, 0));
    // explicit chunk (narrow = false) is never narrowed
    try std.testing.expectEqual(@as(usize, 4096), pickChunk(tight, window, 4, 4096, false, 0));
}
