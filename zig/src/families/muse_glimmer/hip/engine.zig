//! Muse Glimmer 1.5 on one HIP device: weights, the paged KV, scratch, and the forward over row segments.
const std = @import("std");
const hip = @import("hip");
const serve = @import("hip_serve");
const c = @import("muse_glimmer_config");
const ops = @import("ops.zig");
const wts = @import("weights.zig");
pub const kv = @import("kv.zig");
const plan = @import("plan.zig");
const Scratch = plan.Scratch;
const Round = plan.Round;
const Part = plan.Part;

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
/// What `grow` leaves free past the reserve: a full load's transients (prefill, drafts, images) still leave this much.
const floor: usize = 256 << 20;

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
    /// Whether `size` has made the scratch, the metadata buffer and the pages.
    sized: bool = false,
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
    /// What the global pages were sized in, for the startup line.
    budget: Budget = .{},

    /// Device bytes the global pages could take, and the bytes held back from them.
    pub const Budget = struct { room: usize = 0, reserve: usize = 0 };

    /// `cache_gib`: --prompt-cache-gib (null: at most 1 GiB past the rings); `spare`, `stream_spare`: drafter bytes.
    pub const Options = struct { window: usize, streams: usize, chunk: usize = default_chunk, fixed: bool = false, narrow: bool = false, cache_gib: ?f64 = null, cache_slots: usize = 0, spare: usize = 0, stream_spare: usize = 0 };

    /// `open` then `size`: the weights, then the pages in what the device has left.
    pub fn load(a: Allocator, io: std.Io, dev: hip.Device, dir: []const u8, o: Options) !*Engine {
        const e = try open(a, io, dev, dir);
        errdefer e.deinit();
        try e.size(o);
        return e;
    }

    /// The device, kernels and weights; no pages until `size` (what else the device holds loads in between).
    pub fn open(a: Allocator, io: std.Io, dev: hip.Device, dir: []const u8) !*Engine {
        const e = try a.create(Engine);
        errdefer a.destroy(e);
        e.gpa = a;
        e.io = io;
        e.chunk = 0;
        e.window = 0;
        e.sized = false;
        e.cache_bytes = 0;
        e.cache_slots = 0;
        e.budget = .{};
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
        e.w = try wts.load(a, io, &e.driver, dir, &e.launcher.nvfp4_wmma, &e.launcher.nvfp4_fp8, e.stream);
        errdefer e.w.deinit();
        e.arena = try hip.Arena.init(&e.driver, 8 << 20);
        errdefer e.arena.deinit();
        e.drawer = try serve.draw.Drawer.init(a, &e.driver, .bf16, c.vocab, round_rows);
        errdefer e.drawer.deinit();
        e.round = .{};
        return e;
    }

    /// The scratch, a ring a stream, the wide ring and the prompt cache, then every byte left as shared global pages.
    pub fn size(e: *Engine, o: Options) !void {
        if (e.sized) return error.Invalid;
        if (o.window == 0 or o.streams == 0 or o.chunk < round_rows) return error.Invalid;
        try e.ctx.makeCurrent();
        kv.full_cache = try parseFullCache();
        const free = (try e.ctx.memInfo()).free -| reserve -| o.spare;
        // kept prompt states live in pinned host memory (snap.zig): the device gives them nothing
        const room = free;
        const chunk = plan.pickChunk(room, o.window, o.streams, o.chunk, o.narrow, o.stream_spare);
        const fit = plan.fitStreams(room, o.window, o.streams, chunk, o.stream_spare);
        if (fit == 0 or (o.fixed and fit != o.streams)) return error.MuseGlimmerCachesDoNotFit;
        const left = room - plan.fixedBytes(o.window, fit, chunk, o.stream_spare);
        const cache = try cacheAsked(o.cache_gib) orelse default_cache;
        const pages = @min(left / kv.fullPageBytes(), fit * kv.pagesFor(o.window), plan.max_pages);
        e.budget = .{ .room = left, .reserve = reserve };
        e.chunk = chunk;
        e.window = o.window;
        e.scratch.buffer = try DeviceBuffer.alloc(&e.driver, Scratch.bytes(chunk, o.window));
        errdefer e.scratch.buffer.free();
        _ = try Scratch.plan(chunk, o.window, &e.scratch);
        e.meta = try hip.HostBuffer.alloc(&e.driver, metaBytes(chunk));
        errdefer e.meta.free();
        e.cache_bytes = cache;
        e.cache_slots = o.cache_slots;
        e.kv = try kv.Kv.init(e.gpa, &e.driver, kv.Plan.of(o.window, chunk, round_rows, fit, pages));
        e.sized = true;
    }

    /// Once all else has loaded: the free bytes past `keep`, the reserve and the floor become more pages.
    pub fn grow(e: *Engine, keep: usize) !usize {
        const free = (try e.ctx.memInfo()).free;
        const fit = e.kv.plan.streams;
        const most = @min(fit * kv.pagesFor(e.window), plan.max_pages);
        const extra = (free -| reserve -| floor -| keep) / kv.fullPageBytes();
        const pages = @min(e.kv.plan.pages + extra, most);
        e.budget = .{ .room = e.kv.plan.poolBytes() + (free -| reserve -| floor -| keep), .reserve = reserve + floor };
        if (pages <= e.kv.plan.pages) return 0;
        const had = e.kv.plan.pages;
        try e.stream.synchronize();
        try e.kv.grow(e.gpa, &e.driver, @intCast(pages));
        // captured graphs hold the old pages' addresses
        e.graphs.deinit();
        e.graphs = Graphs.init(e.gpa);
        return pages - had;
    }

    pub fn deinit(e: *Engine) void {
        e.ctx.makeCurrent() catch {};
        e.stream.synchronize() catch {};
        if (e.graphs.rounds > 0) {
            std.log.info("muse_glimmer HIP graphs: captured={d} replayed={d} rounds={d}", .{ e.graphs.captured, e.graphs.replayed, e.graphs.rounds });
        }
        e.graphs.deinit();
        if (e.sized) {
            e.kv.deinit(e.gpa);
            e.meta.free();
            e.scratch.buffer.free();
        }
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

    /// out = x times the records: prompt rows by BF16 GEMM, decode/verify rows by batch-invariant FP8 WMMA.
    fn project(e: *Engine, x: u64, ps: []const ops.Proj, outs: []const u64, k: usize, rows: usize, epi: hip.nvfp4_wmma.Epi, gemm: bool, prequant: bool) !void {
        if (!gemm) {
            var fp: [hip.nvfp4_fp8.most_parts]hip.nvfp4_fp8.Part = undefined;
            for (ps, outs, 0..) |p, o, i| fp[i] = p.partFp8(o);
            if (!prequant) try e.launcher.nvfp4_fp8.quantX(&e.driver, x, k, rows, k, e.scratch.xq, e.scratch.xsc, e.stream.handle);
            return e.launcher.nvfp4_fp8.go(&e.driver, e.scratch.xq, e.scratch.xsc, rows, k, fp[0..ps.len], epi, e.stream.handle);
        }
        var wp: [hip.nvfp4_wmma.most_parts]hip.nvfp4_wmma.Part = undefined;
        for (ps, outs, 0..) |p, o, i| wp[i] = p.part(o);
        const a = try gemmArgs(x, wp[0..ps.len], k, rows, epi);
        if (epi == .swiglu) return e.pre.swiglu(&e.driver, a, e.stream.handle);
        try e.pre.gemm(&e.driver, a, e.stream.handle);
    }

    /// o = x . p then h += rms(o)*pw; decode/verify fuses next-sublayer E4M3 quantization into (xq, xsc).
    fn projectAdd(e: *Engine, x: u64, p: ops.Proj, k: usize, rows: usize, pw: u64, nw: u64, gemm: bool) !void {
        const d = e.scratch;
        const cfg = &e.w.config;
        try e.project(x, &.{p}, &.{d.o}, k, rows, .bf16, gemm, false);
        if (!gemm) return e.ops.postAddRmsQ8(e.stream, d.o, d.h, pw, cfg.post_norm_eps, nw, cfg.rms_norm_eps, d.xq, d.xsc, rows, c.hidden);
        try e.ops.postAddRms(e.stream, d.o, d.h, pw, cfg.post_norm_eps, nw, cfg.rms_norm_eps, d.x, rows, c.hidden);
    }

    /// Whether `seg`'s prompt rows and their sliding window fit in `seg.slot`'s own ring without aliasing.
    pub fn fitsRing(e: *const Engine, seg: Segment) bool {
        return attn.spanPages(@intCast(seg.p0), @intCast(seg.tokens.len), c.sliding_window) <= e.kv.plan.wrap;
    }

    /// The rows' ids, positions, table rows and verify groups to the device; the round's plan per layer kind.
    fn uploadMeta(e: *Engine, segments: []const Segment, rows: usize, prompt: bool, use_wide: bool) !void {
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
                m.rows[at + i] = .{ .pos = @intCast(s.p0 + i), .seq = if (use_wide) 0 else @intCast(s.slot) };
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
        e.round = .{ .groups = @intCast(n), .verify = n < rows };
        e.round.chunks, e.round.supers = plan.plans(m.rows[0..rows]);
        e.round.split = rows * @max(e.round.chunks[0], e.round.chunks[1]) > Scratch.units(e.window);
        if (e.round.split) e.round.subs = try plan.splitRound(m.rows[0..rows], m.groups[0..n], Scratch.units(e.window), &e.round.parts);
        try check(&e.driver, e.driver.api.hipMemcpyHtoDAsync(@ptrFromInt(d.groups), h + e.chunk * 20, n * 8, e.stream.handle));
    }

    /// QK norms and RoPE into `qn` and layer `li`'s pages; a prompt chunk (`at`: its stream) into the wide ring.
    fn qkKv(e: *Engine, li: usize, inv: u64, rows: usize, at: ?usize) !void {
        const d = e.scratch;
        const kind = kv.kindOf(li);
        const pool = e.kv.pool(li, at != null);
        const cfg = &e.w.config;
        const tables = if (at) |slot| e.kv.promptRow(kind, slot) else e.kv.table(kind);
        const table_ld: c_int = @intCast(if (at != null and kind == .ring) e.kv.plan.wide else e.kv.plan.ld(kind));
        switch (pool.cache) {
            .bf16 => return e.ops.qkKv(e.stream, .{
                .q = d.q,
                .k = d.k,
                .v = d.v,
                .meta = d.meta,
                .inv = inv,
                .q_out = d.qn,
                .tables = tables,
                .kpool = pool.k,
                .vpool = pool.v,
                .qk_scale = cfg.qk_scale_factor,
                .eps = cfg.rms_norm_eps,
                .table_ld = table_ld,
                .wrap = @intCast(pool.wrap),
                .count = pool.count,
            }, rows),
            .i8_wht => return e.ops.qkKvI8Wht(e.stream, .{
                .q = d.q,
                .k = d.k,
                .v = d.v,
                .meta = d.meta,
                .inv = inv,
                .q_out = d.qn,
                .tables = tables,
                .kpool = pool.k,
                .vpool = pool.v,
                .kscale = pool.kscale,
                .vscale = pool.vscale,
                .qk_scale = cfg.qk_scale_factor,
                .eps = cfg.rms_norm_eps,
                .table_ld = table_ld,
                .wrap = @intCast(pool.wrap),
                .count = pool.count,
            }, rows),
            .fp8 => {
                try e.ops.qk(e.stream, d.q, d.k, d.pos, inv, cfg.qk_scale_factor, cfg.rms_norm_eps, d.qn, d.k, rows);
                const w: attn.Write = .{ .k = d.k, .v = d.v, .meta = d.meta, .tables = tables, .table_ld = @intCast(e.kv.plan.ld(kind)), .rows = @intCast(rows) };
                return attn.kvWrite(&e.launcher, pool, w, e.stream.handle);
            },
        }
    }

    /// Prefill (wide ring or per-slot segments) or decode/verify and merge over the pages qkKv filled.
    fn attend(e: *Engine, li: usize, segments: []const Segment, rows: usize, prompt: bool, use_wide: bool, slot: usize) !void {
        const d = e.scratch;
        const s = e.stream.handle;
        const kind = kv.kindOf(li);
        const pool = e.kv.pool(li, use_wide);
        const table = e.kv.table(kind);
        const ld = e.kv.plan.ld(kind);
        const window = kv.windowOf(kind);
        const rows32: u32 = @intCast(rows);
        if (prompt) {
            if (use_wide) {
                const row = e.kv.promptRow(kind, slot);
                const chunk: attn.Chunk = .{ .q = d.qn, .gate = d.g, .out = d.att, .table = row, .rows = rows32, .p0 = 0, .p0_dev = d.pos, .window = window };
                return attn.prefill(&e.launcher, pool, chunk, softmax_scale, s);
            }
            var row_off: usize = 0;
            for (segments) |seg| {
                const q_off = @as(u64, row_off) * c.q_width * 2;
                const chunk: attn.Chunk = .{ .q = d.qn + q_off, .gate = d.g + q_off, .out = d.att + q_off, .table = e.kv.slotRow(kind, seg.slot), .rows = @intCast(seg.tokens.len), .p0 = @intCast(seg.p0), .window = window };
                try attn.prefill(&e.launcher, pool, chunk, softmax_scale, s);
                row_off += seg.tokens.len;
            }
            return;
        }
        const k = @backingInt(kind);
        const whole: Part = .{ .r0 = 0, .r1 = rows32, .g0 = 0, .g1 = e.round.groups, .chunks = e.round.chunks, .supers = e.round.supers };
        // a round past the partials' rows times chunks runs as row parts, whole verify groups each, one after another
        for (if (e.round.split) e.round.parts[0..e.round.subs] else (&whole)[0..1]) |p| {
            const q = @as(u64, p.r0) * c.q_width * 2;
            const r: attn.Rows = .{ .q = d.qn + q, .meta = d.meta + @as(u64, p.r0) * 8, .tables = table, .table_ld = ld, .rows = p.r1 - p.r0, .window = window, .max_chunks = p.chunks[k], .part_o = d.part_o, .part_ml = d.part_ml };
            if (p.g1 - p.g0 < p.r1 - p.r0) {
                try attn.verify(&e.launcher, pool, r, d.groups + @as(u64, p.g0) * 8, p.g1 - p.g0, p.supers[k], softmax_scale, s);
            } else try attn.decode(&e.launcher, pool, r, softmax_scale, s);
            try attn.mergeFor(&e.launcher, pool.cache, r, .{ .gate = d.g + q, .out = d.att + q }, s);
        }
    }

    /// Checks the segments: distinct slots, positions inside the window, tokens in the vocabulary, rows in range.
    pub fn validate(e: *const Engine, segments: []const Segment, prompt: bool) !usize {
        if (segments.len == 0) return error.Invalid;
        var rows: usize = 0;
        for (segments, 0..) |s, i| {
            if (s.tokens.len == 0 or s.slot >= e.streams() or s.p0 + s.tokens.len > e.window) return error.Invalid;
            if (s.p0 + s.tokens.len > e.kv.covered(s.slot)) return error.PastLease;
            for (segments[0..i]) |prev| if (prev.slot == s.slot) return error.Invalid;
            for (s.tokens) |t| if (t >= c.vocab) return error.InvalidMuseGlimmerToken;
            rows += s.tokens.len;
        }
        if (rows > (if (prompt) e.chunk else round_rows)) return error.Invalid;
        if (prompt and segments.len > 1) {
            for (segments) |s| if (!e.fitsRing(s)) return error.Invalid;
        }
        return rows;
    }

    fn graphKey(e: *const Engine, rows: usize, heads: usize, prompt: bool, slot: usize) GraphKey {
        if (prompt) {
            return .{
                .rows = @intCast(rows),
                .heads = @intCast(heads),
                .groups = 0,
                .verify = false,
                .chunks = .{ 0, 0 },
                .supers = .{ 0, 0 },
                .taps = e.taps != null,
                .prompt = true,
                .slot = @intCast(slot),
            };
        }
        return .{
            .rows = @intCast(rows),
            .heads = @intCast(heads),
            .groups = @intCast(e.round.groups),
            .verify = e.round.verify,
            .chunks = .{ @intCast(e.round.chunks[0]), @intCast(e.round.chunks[1]) },
            .supers = .{ @intCast(e.round.supers[0]), @intCast(e.round.supers[1]) },
            .taps = e.taps != null,
            .prompt = false,
            .slot = 0,
        };
    }

    const Capture = struct {
        e: *Engine,
        rows: usize,
        heads: usize,
        prompt: bool,
        slot: usize,
        fn run(x: Capture) anyerror!void {
            return x.e.forwardBody(&.{}, x.rows, x.prompt, x.prompt, x.heads, x.slot);
        }
    };

    /// Decoder kernels after metadata upload: graph-capturable without vision splice (wide prompt uses p0_dev and takePlan).
    fn forwardBody(e: *Engine, segments: []const Segment, rows: usize, prompt: bool, use_wide: bool, heads: usize, slot: usize) !void {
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
        if (prompt) {
            try e.ops.rms(s, d.h, e.w.layers[0].input_norm, d.x, rows, hidden, cfg.rms_norm_eps);
        } else {
            try e.ops.rmsQ8(s, d.h, e.w.layers[0].input_norm, d.xq, d.xsc, rows, hidden, cfg.rms_norm_eps);
        }
        for (e.w.layers, 0..) |l, li| {
            try e.project(d.x, &.{ l.q, l.k, l.v, l.gate }, &.{ d.q, d.k, d.v, d.g }, hidden, rows, .bf16, prompt, !prompt);
            const inv = if (l.sliding) e.w.inv else 0;
            try e.qkKv(li, inv, rows, if (use_wide) slot else null);
            try e.attend(li, segments, rows, prompt, use_wide, slot);
            try e.projectAdd(d.att, l.o, c.q_width, rows, l.post_attn_norm, l.pre_ffn_norm, prompt);
            try e.project(d.x, &.{ l.mlp_gate, l.mlp_up }, &.{ d.act, d.act }, hidden, rows, .swiglu, prompt, !prompt);
            const next = if (li + 1 < c.layers) e.w.layers[li + 1].input_norm else e.w.final_norm;
            try e.projectAdd(d.act, l.mlp_down, c.intermediate, rows, l.post_ffn_norm, next, prompt);
            if (e.taps) |t| if (std.mem.indexOfScalar(u32, t.layers, @intCast(li)) != null) {
                if (t.takePlan != null and (!prompt or segments.len <= 1)) {
                    try t.takePlan.?(t.ctx, @intCast(li), d.h, d.pos, d.slot, rows, s);
                } else {
                    try t.take(t.ctx, @intCast(li), d.h, segments, s);
                }
            };
        }
        if (heads == 0) return;
        const head_part = [_]hip.nvfp4_fp8.Part{e.w.head.partFp8(d.logits)};
        if (!prompt) {
            const off = rows - heads;
            try e.launcher.nvfp4_fp8.goSoftcap(&e.driver, d.xq + off * hidden, d.xsc + off * 4, heads, hidden, &head_part, .bf16, cfg.final_logit_softcapping, s.handle);
            return;
        }
        var hx = d.x + (rows - heads) * hidden * 2;
        if (segments.len > 1) {
            var end: usize = 0;
            for (segments, 0..) |seg, i| {
                end += seg.tokens.len;
                try check(&e.driver, e.driver.api.hipMemcpyDtoDAsync(@ptrFromInt(d.h + i * hidden * 2), @ptrFromInt(d.x + (end - 1) * hidden * 2), hidden * 2, s.handle));
            }
            hx = d.h;
        }
        try e.launcher.nvfp4_fp8.quantX(&e.driver, hx, hidden, heads, hidden, d.xq, d.xsc, s.handle);
        try e.launcher.nvfp4_fp8.goSoftcap(&e.driver, d.xq, d.xsc, heads, hidden, &head_part, .bf16, cfg.final_logit_softcapping, s.handle);
    }

    fn runGraph(e: *Engine, segments: []const Segment, rows: usize, prompt: bool, heads: usize, slot: usize) !void {
        const entry = try e.graphs.find(e.graphKey(rows, heads, prompt, slot));
        e.graphs.rounds += 1;
        switch (entry.state) {
            .ready => {
                try entry.exec.?.launchOn(e.stream);
                e.graphs.replayed += 1;
            },
            .seen => {
                try e.stream.synchronize();
                if (try Graphs.record(e.stream, Capture{ .e = e, .rows = rows, .heads = heads, .prompt = prompt, .slot = slot }, Capture.run)) |rec| {
                    if (e.graphs.keep(entry, rec.graph, e.stream, {})) {
                        try entry.exec.?.launchOn(e.stream);
                    } else |_| try e.forwardBody(segments, rows, prompt, prompt, heads, slot);
                } else {
                    entry.state = .failed;
                    try e.forwardBody(segments, rows, prompt, prompt, heads, slot);
                }
            },
            .failed => try e.forwardBody(segments, rows, prompt, prompt, heads, slot),
        }
    }

    /// Decoder forward over segments: K/V written; logits [heads, vocab] of the last rows (or one per prompt seg).
    pub fn forward(e: *Engine, segments: []const Segment, prompt: bool, heads: usize) !?u64 {
        const rows = try e.validate(segments, prompt);
        if (heads > rows or heads > round_rows) return error.Invalid;
        if (prompt and segments.len > 1 and heads != 0 and heads != segments.len) return error.Invalid;
        const use_wide = prompt and segments.len == 1 and !e.fitsRing(segments[0]);
        try e.uploadMeta(segments, rows, prompt, use_wide);
        const graph_ok = e.graphs_on and !hasSplice(segments) and (e.taps == null or e.taps.?.takePlan != null);
        if (prompt) {
            if (use_wide) {
                const seg = segments[0];
                try e.kv.stage(e.stream, seg.slot, seg.p0);
                errdefer e.kv.wide_slot = null;
                // only full-chunk prompts capture so variable-length tails do not churn the graph cache
                if (graph_ok and rows == e.chunk) {
                    try e.runGraph(segments, rows, true, heads, seg.slot);
                } else {
                    try e.forwardBody(segments, rows, true, true, heads, seg.slot);
                }
                try e.kv.unstage(e.stream, seg.slot, seg.p0 + rows);
            } else {
                for (segments) |seg| if (e.kv.wide_slot == seg.slot) {
                    e.kv.wide_slot = null;
                };
                try e.forwardBody(segments, rows, true, false, heads, 0);
            }
        } else if (graph_ok and !e.round.split) {
            try e.runGraph(segments, rows, false, heads, 0);
        } else {
            try e.forwardBody(segments, rows, false, false, heads, 0);
        }
        return if (heads == 0) null else e.scratch.logits;
    }
};

/// The global KV cache format TF_MG_HIP_KV names (i8_wht when unset).
fn parseFullCache() !attn.Cache {
    const at = try @import("sys").environment.read(u32, "TF_MG_HIP_KV", 2);
    return ([_]attn.Cache{ .bf16, .fp8, .i8_wht })[at];
}

/// The prompt cache's pinned host bytes when --prompt-cache-gib is not given: a 450K-position state and short ones.
const default_cache: usize = 8 << 30;

/// The bytes --prompt-cache-gib asks for (null: not given).
pub fn cacheAsked(gib: ?f64) !?usize {
    const g = gib orelse return null;
    if (!std.math.isFinite(g) or g < 0 or g >= 1 << 32) return error.BadCacheBudget;
    return @intFromFloat(g * (1 << 30));
}

const GraphKey = struct { rows: u16, heads: u16, groups: u16, verify: bool, chunks: [2]u16, supers: [2]u16, taps: bool, prompt: bool, slot: u16 };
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
