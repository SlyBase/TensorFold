//! Flash Next on one HIP device: the kernels, a stream, the rank's weights, the host n-gram tables and the scratch.
const std = @import("std");
const hip = @import("hip");
const core = @import("core");
const serve = @import("hip_serve");
const config = @import("../config.zig");
const model = @import("model.zig");
const loader = @import("load.zig");
const tables = @import("tables.zig");
const tables_bf16 = @import("tables_bf16.zig");
const ple_pin = @import("ple_pin.zig");
const ple_pipe = @import("ple_pipe.zig");
const cache = @import("cache.zig");
const forward = @import("forward.zig");
const head_mod = @import("head.zig");
const mixers = @import("mixers.zig");
const index = @import("../index.zig");
const gdn = @import("gdn_replay.zig");
const anchor = @import("anchor.zig");
pub const KeepItem = anchor.KeepItem;
const vision = @import("vision.zig");
const sparse_tier = @import("sparse_tier.zig");
pub const Options = struct {
    device: c_int = 0,
    rank: usize = 0,
    world: usize = 1,
    group: ?hip.collective.Group = null,
    /// The startup steps the ranks take together over the group's link (null: the engine's own).
    startup: ?*hip.Startup = null,
    policy: hip.Policy = .{},
    /// Positions a stream holds at most (its prompt, reply and a window's rows).
    capacity: usize = 4096,
    /// Prompt rows a forward takes at most: a multiple of 64, so a prompt's bits do not depend on where it is cut.
    chunk: usize = 512,
    /// A smaller chunk to take when `chunk`'s scratch would admit fewer of the `want` streams (null: keep `chunk`).
    fallback: ?usize = null,
    /// The streams the server asks for.
    want: usize = 1,
    /// Side buffers each stream keeps so a prompt chunk runs through prompt-cache marks whole (0: no prompt cache).
    mark_sides: usize = 0,
    vision: ?@import("engine_api").VisionOpen = null, // the image tower's limits under --vision
};

/// The fallback rule every HIP family shares: whether the smaller chunk admits more of the streams asked for.
pub const narrows = hip.policy.narrows;
/// Bytes of the pinned staging a forward's uploads and n-gram rows go through.
const staging_bytes = 64 << 20;

/// A round's shape: each stream's cache slot and rows; one graph serves every later round of it.
pub const Key = struct {
    count: u32 = 0,
    slots: [forward.max_segs]u32 = @splat(0),
    rows: [forward.max_segs]u8 = @splat(0),
    anchored: bool = false,
    full: bool = false,
    greedy_screen: bool = false,
};

/// What a round's launches leave: the forward's rows, the logits and where the arena stands after them.
pub const Done = struct { out: forward.Out, logits: hip.ops.Tensor, used: usize };
/// A round's replay: graphs cut at its collectives, which run between them (RCCL calls record slowly in a graph).
pub const Graphs = hip.graph_cache.CacheOf(Key, Done, hip.graph_split.Split);
/// What a round does with its shape's graph (rank 0's choice, which every rank makes too).
pub const Pick = enum(u32) { eager, replay, capture };

pub const Engine = struct {
    gpa: std.mem.Allocator,
    io: std.Io,
    driver: hip.Runtime,
    ctx: hip.Context,
    lib: hip.Launcher,
    stream: hip.Stream,
    o: Options,
    cfg: config.Config,
    ck: core.checkpoint.Checkpoint,
    /// The n-gram tables' row views and other loader leftovers that live as long as the engine.
    keep: std.heap.ArenaAllocator,
    weights: loader.Weights,
    tables: tables.Tables,
    ple_pin: ?*ple_pin.Pin = null,
    ple_pipe: ?*ple_pipe.Pipe = null,
    host: forward.Host,
    qk: [2]hip.DeviceBuffer,
    idx_work: hip.DeviceBuffer,
    arena: hip.Arena,
    drawer: serve.draw.Drawer,
    comm: ?hip.collective.Comm = null,
    act: model.Kind,
    eos: i64,
    /// Rounds replay their shape's graph unless the policy says `graphs=off`.
    graphed: bool,
    graphs: Graphs,
    chosen: ?*Graphs.Entry = null,
    /// Streams' caches at the full capacity, kept between streams so their graphs stay valid.
    pool: cache.Pool,
    prompt_tap: ?hip.DeviceBuffer = null,
    /// Every rank's vote on a captured round, in buffers made with the engine (a group only).
    votes: ?hip.Votes,
    /// A rank could not take a round: every rank stops before another collective.
    stopped: bool,
    /// The chunk the options asked for when the engine took their fallback (null: it took what they asked).
    narrowed: ?usize = null,
    /// The cache slots' DeltaNet plans (null: anchor path or per-row snapshots).
    gdn: ?*gdn.Slots = null,
    /// Deferred anchor GDN + rolling conv + PLE shift state across all active slots.
    anchor: ?*anchor.State = null,
    vision: ?*vision.Vision = null, // the Qwen4 image tower under --vision on a multimodal checkpoint
    /// True while queued HtoD uploads may still be reading `host.staging` or `gdn` host buffers on `stream`.
    host_dirty: bool = false,
    /// Monotonic stream-sync generation; per-stream `Plan.dirty_gen` compares against it to avoid B-1 syncs.
    sync_gen: u64 = 1,

    /// `load`, this rank's failure heard by the other ranks at the step they wait at.
    pub fn open(gpa: std.mem.Allocator, io: std.Io, dir: []const u8, o: Options) !*Engine {
        var own: hip.Startup = .{ .link = if (o.world > 1) (o.group orelse return error.NoGroup).link() else null };
        var with = o;
        with.startup = o.startup orelse &own;
        return load(gpa, io, dir, with) catch |err| {
            with.startup.?.failed(err);
            return err;
        };
    }

    /// Rank `o.rank`'s share of `dir` on `o.device` and scratch for `o.chunk` rows; the caller refuses a failure.
    pub fn load(gpa: std.mem.Allocator, io: std.Io, dir: []const u8, o: Options) !*Engine {
        var own: hip.Startup = .{ .link = if (o.world > 1) (o.group orelse return error.NoGroup).link() else null };
        const steps = o.startup orelse &own;
        const e = try gpa.create(Engine);
        errdefer gpa.destroy(e);
        e.gpa = gpa;
        e.io = io;
        e.o = o;
        e.stopped = false;
        e.host_dirty = false;
        e.sync_gen = 1;
        e.driver = try hip.Runtime.open();
        errdefer e.driver.close();
        e.ctx = try hip.Context.init(&e.driver, o.device);
        errdefer e.ctx.deinit();
        const caps = try hip.Device.kernelCaps(&e.driver, o.device);
        e.lib = try hip.Launcher.load(&e.driver, o.policy.choices(), hip.kernels.images);
        errdefer e.lib.unload();
        e.act = if (caps.act == .f16) .f16 else .bf16;
        e.stream = try hip.Stream.init(&e.driver);
        errdefer e.stream.deinit();
        e.comm = null;
        // RCCL's init waits for every rank: none enters it unless every rank got this far
        _ = try steps.done(.{ 0, 0 }, .first);
        if (o.world > 1) e.comm = try (o.group orelse return error.NoGroup).open();
        errdefer if (e.comm) |c| c.close();
        _ = try steps.done(.{ 0, 0 }, .first);
        e.cfg = try config.Config.read(gpa, io, dir);
        errdefer e.cfg.deinit();
        e.ck = try core.checkpoint.Checkpoint.openModel(gpa, io, dir);
        errdefer e.ck.close();
        e.keep = .init(gpa);
        errdefer e.keep.deinit();
        const rank: ?core.quant.Rank = if (o.world > 1) .{ .rank = o.rank, .world = o.world } else null;
        // the index drives both the MTP head's root (oMLX keeps it outside language_model) and the shard spelling
        const map = try weightMapOf(e.keep.allocator(), io, dir);
        // an EXL3 checkpoint: one rank, its n-gram tables unquantized in a file of their own beside the shards
        const exl3 = e.cfg.format == .exl3;
        if (exl3 and o.world > 1) return error.Exl3OneRank;
        const ple_q8 = exl3 and o.policy.ple_table == .q8;
        if (exl3) try tables_bf16.addTable(gpa, &e.ck, dir, ple_q8);
        e.weights = if (exl3)
            try @import("exl3_load.zig").load(gpa, &e.driver, &e.ck, &e.cfg, e.act, index.mtpRoot(map), if (o.policy.kernels == .reference) .off else o.policy.hc_i8, e.lib.dense.wmma12 and e.lib.fuse and e.act == .bf16)
        else
            try loader.load(gpa, &e.driver, &e.ck, &e.cfg, rank, e.act, index.mtpRoot(map));
        errdefer e.weights.deinit();
        e.weights.model.tp = e.comm;
        e.weights.model.kv_tier = o.policy.kv;
        e.weights.model.gdn_state_f16 = cache.Layout.useStateF16(e.weights.model.dims, o.policy);
        if (o.policy.kv != .device) {
            e.o.chunk = @min(e.o.chunk, std.mem.alignBackward(usize, @max(o.policy.kv_window, 64), 64));
            if (o.policy.kv == .nvme and o.policy.kv_host_mib == 0) {
                e.o.policy.kv_host_mib = @import("plan.zig").autoHostLruMib(gpa, io, &e.cfg, @intCast(o.world), e.act.size(), o.capacity, o.want);
            }
        }
        const spelling = index.ngramSpelling(map);
        const layer = e.weights.model.ple.layer;
        const io_pol = std.meta.stringToEnum(@import("ple_io.zig").IoPolicy, @tagName(o.policy.ple_io)).?;
        e.tables = if (ple_q8)
            try tables_bf16.initQ8(e.keep.allocator(), gpa, &e.ck, io, &e.cfg, layer, @import("tensors.zig").transformers, io_pol)
        else if (exl3 and tables_bf16.hasTrellis(gpa, &e.ck, layer, @import("tensors.zig").transformers))
            try tables_bf16.initTrellis(e.keep.allocator(), gpa, &e.ck, io, &e.cfg, layer, @import("tensors.zig").transformers, io_pol)
        else if (exl3)
            try tables_bf16.init(e.keep.allocator(), gpa, &e.ck, io, &e.cfg, layer, @import("tensors.zig").transformers, io_pol)
        else
            try tables.Tables.init(e.keep.allocator(), gpa, &e.ck, io, &e.cfg, layer, spelling, io_pol);
        // 1: the gather's threads must be gone before anything they read is freed (deinit runs last to first)
        errdefer e.tables.deinit(e.keep.allocator());
        const c = mixers.qkConstants(e.cfg.key_dim);
        var w: [2]hip.DeviceBuffer = undefined;
        for (&w, [_]f32{ c.q, c.k }) |*b, v| {
            const vals = try gpa.alloc(f32, e.cfg.key_dim);
            defer gpa.free(vals);
            @memset(vals, v);
            b.* = try hip.DeviceBuffer.fromHost(&e.driver, std.mem.sliceAsBytes(vals));
        }
        e.qk = w;
        errdefer for (&e.qk) |*b| b.free();
        e.weights.model.qk = .{ .q = e.qk[0].base(), .k = e.qk[1].base(), .eps = c.eps };
        const hc_work_off = std.mem.alignForward(usize, mixers.slice_rows * hip.Launcher.fn_idx_sel_work_bytes, 128);
        const work = @import("tier_stage.zig").Work.of(hc_work_off + hip.exl3.hc_plain.hc_fuse_work_bytes, e.weights.model.dims, e.act.size(), o.capacity + cache.max_window, o.policy.kv);
        e.idx_work = try hip.DeviceBuffer.alloc(&e.driver, work.total);
        errdefer e.idx_work.free();
        try e.idx_work.fill8(0);
        e.weights.model.idx_work = e.idx_work.base();
        e.weights.model.hc_work = e.idx_work.base() + hc_work_off;
        e.weights.model.tier_flat = work.bind(e.idx_work.base());
        e.host = .{ .gpa = gpa, .d = &e.driver, .staging = try hip.HostBuffer.alloc(&e.driver, staging_bytes), .tables = &e.tables };
        errdefer e.host.staging.free();
        e.eos = e.tables.hasher.ref.eos;
        e.narrowed = null;
        e.pool = .{}; // before the scratch's dry run makes caches (unpaged: no pages yet)
        // every weight is on the device now: drop model shards first so host RAM is clear for Q8_0 THP pinning
        e.ck.releaseExcept(try e.tables.spans(e.keep.allocator()));
        e.ple_pin = if (o.policy.ple_io == .auto and e.tables.rows.sym) ple_pin.Pin.tryInit(gpa, &e.driver, &e.ck, &e.tables.rows) else null;
        errdefer if (e.ple_pin) |p| p.deinit();
        if (e.ple_pin != null) e.ck.releaseExcept(&.{});
        e.host.ple_pin = e.ple_pin;
        e.vision = try vision.Vision.openOptional(gpa, io, &e.driver, e.stream, &e.lib, dir, e.cfg.hidden, e.cfg.vocab, o.vision, o.world, e.act == .bf16);
        errdefer if (e.vision) |v| v.deinit();
        if (exl3 and o.policy.head_screen == .on and o.policy.kernels != .reference) e.weights.model.head_screen = try @import("head_screen.zig").build(gpa, &e.driver, &e.lib, e.stream, e.weights.model.head, &e.weights.buffers);
        if (exl3 and hip.ops.f1.enabled()) try @import("f1_pack.zig").apply(gpa, &e.driver, &e.lib, e.stream, e.weights.layers, &e.weights.buffers, o.policy.exl3_int8 == .on and o.policy.kernels != .reference and e.lib.exl3_prefill_on);
        e.arena = try hip.Arena.init(&e.driver, try e.fittedScratch());
        errdefer e.arena.deinit();
        if (exl3) if (e.weights.model.mtp) |*h| {
            h.draft = try @import("draft_head.zig").build(gpa, &e.driver, e.ops(&e.arena), e.stream, h.draft, e.act, &e.weights.buffers);
        };
        e.ple_pipe = if (e.ple_pin == null) try ple_pipe.Pipe.init(gpa, io, &e.driver, &e.tables, e.o.chunk, e.o.policy.prefill_ramp) else null;
        errdefer if (e.ple_pipe) |p| p.deinit();
        if (e.ple_pipe) |p| if (o.policy.ple_io == .auto and e.tables.store.mode == .mmap) p.readAhead(&e.ck);
        e.host.ple_pipe = e.ple_pipe;
        e.drawer = try serve.draw.Drawer.init(gpa, &e.driver, if (e.act == .f16) .f16 else .bf16, e.cfg.vocab, cache.max_window * forward.max_segs);
        errdefer e.drawer.deinit();
        e.votes = if (o.world > 1) try hip.Votes.init(&e.driver, o.world) else null;
        errdefer if (e.votes) |*v| v.deinit();
        e.graphed = o.policy.graphs != .off;
        e.graphs = Graphs.init(gpa);
        e.chosen = null;
        e.prompt_tap = null;
        var kbuf: [config.max_layers]bool = undefined;
        const rb = try anchor.initRollback(gpa, &e.driver, &e.weights.model, try e.kinds(&kbuf), e.act.size(), @max(o.want, 1));
        e.anchor = rb.anchor;
        e.gdn = rb.gdn;
        errdefer e.deinitRollback();
        _ = try steps.done(.{ 0, 0 }, .first);
        return e;
    }

    pub fn deinit(e: *Engine) void {
        e.stream.synchronize() catch {};
        if (e.graphs.captured > 0 and e.o.rank == 0) std.log.info(
            "graphs: {d} captured ({d:.0} ms each), {d} of {d} rounds replayed",
            .{ e.graphs.captured, @as(f64, @floatFromInt(e.graphs.capture_ns)) / @as(f64, @floatFromInt(e.graphs.captured)) / 1e6, e.graphs.replayed, e.graphs.rounds },
        );
        e.graphs.deinit();
        if (hip.ops.f1.enabled()) hip.ops.f1.requireHits(true) catch std.log.warn("TF_R1_F1=1: the INT8 copies were never used (no prefill of 17..511 rows ran, or the dense_hc dispatch did not take them)", .{});
        e.deinitRollback();
        e.pool.deinit(e.gpa);
        if (e.prompt_tap) |*b| b.free();
        if (e.votes) |*v| v.deinit();
        e.drawer.deinit();
        e.arena.deinit();
        if (e.vision) |v| v.deinit();
        if (e.ple_pipe) |p| p.deinit();
        if (e.ple_pin) |p| p.deinit();
        e.host.staging.free();
        e.tables.deinit(e.keep.allocator());
        e.idx_work.free();
        for (&e.qk) |*b| b.free();
        e.weights.deinit();
        e.keep.deinit();
        e.ck.close();
        e.cfg.deinit();
        if (e.comm) |c| c.close();
        e.stream.deinit();
        e.lib.unload();
        e.ctx.deinit();
        e.driver.close();
        e.gpa.destroy(e);
    }

    fn deinitRollback(e: *Engine) void {
        anchor.deinitRollback(e.gpa, &e.weights.model, &e.anchor, &e.gdn);
    }
    pub fn model_(e: *const Engine) *const model.Model {
        return &e.weights.model;
    }
    pub fn ops(e: *Engine, arena: *hip.Arena) hip.ops.Ops {
        return .{ .l = &e.lib, .bf16 = e.act == .bf16, .stream = e.stream.handle, .arena = arena };
    }
    pub fn markHostSynced(e: *Engine) void {
        e.host_dirty = false;
        e.sync_gen +%= 1;
    }
    pub fn syncHost(e: *Engine) !void {
        if (!e.host_dirty) return;
        try e.stream.synchronize();
        e.markHostSynced();
    }
    /// The layer kinds as the caches lay them out: true for a DeltaNet layer.
    pub fn kinds(e: *const Engine, out: []bool) ![]const bool {
        for (out[0..e.cfg.layers], 0..) |*k, i| k.* = (try e.cfg.kind(i)) == .linear_attention;
        return out[0..e.cfg.layers];
    }

    /// A stream's caches for `cap` positions.
    pub fn caches(e: *Engine, cap: usize) !cache.Caches {
        var buf: [config.max_layers]bool = undefined;
        const planned = gdn.supported(e.weights.model.dims, e.cfg.layers);
        return cache.Caches.initWith(e.gpa, &e.driver, e.weights.model.dims, try e.kinds(&buf), cap, e.act, e.eos, e.o.policy, planned, e.o.mark_sides, e.pool.pages);
    }

    /// Device bytes a stream takes at `cap` positions: caches, snapshots (0 when GDN planned), head, rows.
    pub fn streamBytes(e: *const Engine, cap: usize) usize {
        return e.streamBytesFor(cap, e.weights.model.taps.n == 0);
    }
    pub fn streamBytesFor(e: *const Engine, cap: usize, with_mtp: bool) usize {
        var buf: [config.max_layers]bool = undefined;
        const ks = e.kinds(&buf) catch return std.math.maxInt(usize);
        const tiered = e.o.policy.kv != .device;
        const d = e.weights.model.dims;
        const planned = gdn.supported(d, e.cfg.layers);
        var l = cache.Layout.ofWithState(d, ks, cap, e.act, tiered, planned, cache.Layout.useStateF16(d, e.o.policy));
        l.sides = e.o.mark_sides;
        const tier_bytes = sparse_tier.deviceBytes(d, l.sparse, cap, e.act.size(), e.o.policy);
        var head: usize = 0;
        if (with_mtp) if (e.weights.model.mtp) |h| {
            const hl = cache.Layout.ofWith(h.dims, &.{false}, cap, e.act, tiered, false);
            head = hl.bytes() + sparse_tier.deviceBytes(h.dims, 1, cap, e.act.size(), e.o.policy) + hl.cinBytes() + 4;
        };
        return @import("kv_pages.zig").slotBytes(e, l) + tier_bytes + l.windowBytes() + l.cinBytes() + head + cache.max_window * d.wide() * e.act.size();
    }

    /// The scratch for `o.chunk` rows, halved toward the fallback's while the larger chunk admits fewer of the streams.
    fn fittedScratch(e: *Engine) !usize {
        const larger = try e.scratchBytes();
        e.o.policy.kv_pages = try @import("kv_pages.zig").resolve(e, larger); // before any stream's bytes are counted
        const small = e.o.fallback orelse return larger;
        if (small >= e.o.chunk) return larger;
        const pool = try hip.admission.budget(e.gpa, e.io, e.ctx);
        const room = pool.room(hip.usage(false).device);
        var kbuf: [config.max_layers]bool = undefined;
        const slots = anchor.rollbackBytes(e.weights.model.dims, e.kinds(&kbuf) catch &.{}, @max(e.o.want, 1));
        const asked = e.o.chunk;
        e.o.chunk = small;
        const least = try e.scratchBytes();
        const per = e.streamBytes(e.o.capacity);
        // halving from the asked rows: the largest chunk that admits as many of the streams as the fallback's
        var rows = asked;
        var bytes = larger;
        while (rows > small and narrows(room, slots, bytes, least, per, e.o.want)) {
            rows = hip.policy.halve(rows, small);
            e.o.chunk = rows;
            bytes = try e.scratchBytes();
        }
        e.o.chunk = rows;
        if (rows != asked) e.narrowed = asked;
        return bytes;
    }

    /// The largest forward's scratch: a dry run at the capacity's end, where the indexer's scores are longest.
    fn scratchBytes(e: *Engine) !usize {
        return e.scratchAt(e.o.capacity -| @max(e.o.chunk, forward.max_segs * cache.max_window));
    }

    /// A prompt forward at `pos` over a round's most rows (chunk or verify round), the MTP head and the round's logits.
    fn scratchAt(e: *Engine, pos: usize) !usize {
        const verify_rows = forward.max_segs * cache.max_window;
        const rows = @max(e.o.chunk, verify_rows);
        var counting = hip.Arena.counting();
        var o = e.ops(&counting);
        o.stream = hip.counting;
        const tokens = try e.gpa.alloc(u32, rows);
        defer e.gpa.free(tokens);
        @memset(tokens, 0);
        const before = e.host.used;
        defer e.host.used = before;
        const out = out: {
            // freed before the head's caches, so the dry run never holds both on the device
            var c = try e.caches(@max(e.o.capacity, rows) + cache.max_window);
            defer c.deinit(e.gpa);
            const segs = [_]forward.Seg{.{ .c = &c, .tokens = tokens, .pos = pos }};
            break :out try forward.run(o, &e.weights.model, &e.host, &segs, false, try forward.stage(&e.weights.model, &e.host, &segs, false));
        };
        if (e.weights.model.mtp) |*h| {
            var hc = try head_mod.cachesPolicy(e.gpa, &e.driver, h, @max(e.o.capacity, rows) + cache.max_window, e.act, e.eos, e.o.policy);
            defer hc.deinit(e.gpa);
            var ones = try hip.DeviceBuffer.alloc(&e.driver, rows * e.cfg.hc_count * e.act.size());
            defer ones.free();
            try head_mod.runPrompt(o, &e.weights.model, &e.host, &hc, tokens, pos, null, out, 0, ones);
        }
        _ = try e.logits(o, out.mixed, verify_rows);
        // the peak, not what is left at the end: each layer hands its scratch back when it is done
        return counting.peak + (16 << 20);
    }

    /// The output head over `rows` final rows: whole logits rows (act dtype), joined across ranks in rank order.
    pub fn logits(e: *Engine, o: hip.ops.Ops, mixed: hip.ops.Tensor, rows: usize) !hip.ops.Tensor {
        const m = &e.weights.model;
        const y = try o.project(mixed, m.head, rows, false);
        const c = m.tp orelse return y;
        const width = m.head.n;
        const size = y.kind.size();
        const parts = try o.arena.take(c.world * rows * width * size);
        try hip.reduce.gather(o, c, y, parts, rows * width);
        const out = try o.arena.take(c.world * rows * width * size);
        if (o.stream == hip.counting) return .{ .ptr = out, .kind = y.kind };
        for (0..rows) |row| for (0..c.world) |r| {
            const to = out + (row * c.world + r) * width * size;
            const from = parts + (r * rows + row) * width * size;
            try hip.runtime.check(e.driver.api.hipMemcpyDtoDAsync(@ptrFromInt(to), @ptrFromInt(from), width * size, o.stream));
        };
        return .{ .ptr = out, .kind = y.kind };
    }

    /// Commit accepted rows for a batch of streams (O(1) host-only under deferred anchor; fallback per-stream).
    pub fn keepWindows(e: *Engine, items: []const KeepItem) !void {
        if (e.anchor) |st| return st.keepWindows(items, e.cfg.index_ratio);
        for (items) |it| {
            if (it.path) |p| for (p, 0..) |r, j| if (r != j) return error.BadKeep;
            try anchor.keepFallback(&e.driver, e.ops(&e.arena), e.weights.model.gdn, it.caches, it.tokens, it.kept, e.cfg.index_ratio, &e.sync_gen, &e.host_dirty, e);
        }
    }

    /// The first `kept` rows of a window from `c.len` become the stream's: DeltaNet states, n-gram tail and history.
    pub fn keepWindow(e: *Engine, c: *cache.Caches, tokens: []const u32, kept: usize) !void {
        return e.keepWindows(&.{.{ .caches = c, .tokens = tokens, .kept = kept }});
    }

    /// Materialize one slot's deferred anchor state into live caches before snapshots or prompt resume.
    pub fn flushPending(e: *Engine, c: *cache.Caches) !void {
        const st = e.anchor orelse return;
        if (!st.hasPending(c.id)) return;
        try e.syncHost();
        try st.flushSlot(e.ops(&e.arena), c);
        e.host_dirty = true;
    }

    /// A prompt's `tokens` from `c.len` into `c`, kept: the final rows of the last of them.
    pub fn prompt(e: *Engine, c: *cache.Caches, tokens: []const u32) !forward.Out {
        return e.promptMarkedWithPrefetch(c, tokens, &.{}, null, null, .all);
    }

    /// `prompt` with `marks`' states written aside, the PLE gather overlapped and `next` prefetched after layer 1.
    pub fn promptMarkedWithPrefetch(e: *Engine, c: *cache.Caches, tokens: []const u32, marks: []const forward.Mark, next: ?forward.Prefetch, media: ?vision.MediaView, mix_mode: forward.MixMode) !forward.Out {
        if (e.stopped) return error.GroupStopped;
        try e.flushPending(c);
        // the staging is reused: wait only if queued uploads may still read it (the PLE pipe keeps appending)
        const need = tokens.len * 64 + 65536;
        if ((e.ple_pipe == null and e.ple_pin == null) or e.host.used + need > e.host.staging.bytes.len) {
            try e.syncHost();
            e.host.used = 0;
        }
        try c.prepareWrite(c.len, tokens.len, e.stream.handle);
        e.arena.reset();
        const segs = [_]forward.Seg{.{ .c = c, .tokens = tokens, .pos = c.len, .marks = marks, .media = media }};
        const staged = if (e.ple_pipe != null) try forward.stageMeta(&e.weights.model, &e.host, &segs) else try forward.stage(&e.weights.model, &e.host, &segs, false);
        e.host_dirty = true;
        const pos0 = c.len;
        const out = try forward.runWithPrefetch(e.ops(&e.arena), &e.weights.model, &e.host, &segs, false, staged, next, mix_mode);
        c.len += tokens.len;
        try @import("taps.zig").notePrompt(&e.weights.model, &e.driver, e.stream, c, pos0, tokens.len);
        return out;
    }

    /// The graph choice for a round of windows `segs`, from its shape's history; every rank makes it in the same order.
    pub fn choose(e: *Engine, segs: []const forward.Seg) !Pick {
        e.chosen = null;
        if (!e.graphed) return .eager;
        for (segs) |g| if (g.media != null) return .eager;
        const before = e.graphs.entries.items.len;
        const entry = try e.graphs.find(try keyOf(e, segs));
        e.chosen = entry;
        // a shape is recorded the second time it is met: a stream's first rounds of each width run eagerly
        if (e.graphs.entries.items.len > before) return .eager;
        return switch (entry.state) {
            .ready => .replay,
            .seen => .capture,
            .failed => .eager,
        };
    }

    /// A round of windows and its logits as `pick` says (rank 0's, after every rank's `choose`).
    pub fn round(e: *Engine, segs: []const forward.Seg, pick: Pick) !Done {
        if (e.stopped) return error.GroupStopped;
        defer for (segs) |g| {
            g.c.pooled = (g.pos + g.tokens.len) / e.cfg.index_ratio;
            if (g.c.tap != 0 and g.c.tap_from > g.pos) g.c.tap_from = g.pos;
        };
        if (e.ple_pipe) |p| p.invalidate();
        try e.syncHost();
        for (segs) |g| try g.c.prepareWrite(g.pos, g.tokens.len, e.stream.handle);
        e.host.used = 0;
        e.arena.reset();
        const staged = try forward.stage(&e.weights.model, &e.host, segs, true);
        if (e.anchor) |st| {
            if (!gdn.allSingle(segs) or st.anyPending(segs)) {
                try st.fillRound(segs);
                st.round.ready = 0;
            } else {
                st.active = false;
                try st.round.fill(segs);
            }
        } else if (e.weights.model.gdn) |s| {
            for (segs) |g| {
                const p = s.planFor(g.c.id) orelse return error.CachesNotPlanned;
                try p.fill(g.c, g.tokens.len);
                p.dirty_gen = e.sync_gen;
            }
            try s.round.fill(segs);
        }
        e.host_dirty = true;
        const began = nowNs(e.io);
        defer e.graphs.submit_ns += @intCast(nowNs(e.io) - began);
        e.graphs.rounds += 1;
        const ctx: Body = .{ .e = e, .segs = segs, .staged = staged };
        const res = res: {
            const entry = e.chosen orelse break :res try body(ctx);
            e.chosen = null;
            switch (pick) {
                .eager => break :res try body(ctx),
                .replay => {
                    if (entry.state != .ready) return error.GraphsDisagree;
                    e.arena.used = entry.out.used;
                    try entry.exec.?.launchOn(e.stream);
                    e.graphs.replayed += 1;
                    break :res entry.out;
                },
                .capture => {
                    const at = e.arena.mark();
                    const decline = e.o.policy.failsCapture(e.o.rank);
                    const got = hip.vote.record(Done, e.gpa, e.stream, &e.weights.model.tp, decline, ctx, body);
                    e.graphs.capture_ns += @intCast(nowNs(e.io) - began);
                    if (got.split) |split| e.graphs.hold(entry, split, got.out);
                    const all = if (e.votes) |*v| try v.agree(e.comm.?, got.vote, e.stream) else got.vote;
                    if (all == .kept) {
                        try entry.exec.?.launchOn(e.stream);
                        break :res entry.out;
                    }
                    e.graphs.revoke(entry);
                    e.arena.release(at);
                    if (all == .declined) break :res try body(ctx);
                    if (e.o.world == 1) return error.OutOfDeviceMemory;
                    e.stopped = true;
                    return error.GroupStopped;
                },
            }
        };
        if (e.anchor) |st| st.afterRound(segs);
        return res;
    }

    /// Slot `slot`'s caches, fresh, for a new stream (made at the capacity the first time).
    pub fn lease(e: *Engine, slot: u32) !cache.Caches {
        if (e.anchor) |st| st.resetSlot(slot);
        return e.pool.lease(e.gpa, slot, e.stream, e.eos, e.o.capacity, e);
    }
    /// The first stream's caches made now (at load) rather than by the first prompt; later slots on their first lease.
    pub fn makeFirstSlot(e: *Engine) !void {
        try e.pool.make(e.gpa, 0, e.o.capacity, e);
    }
    /// A finished stream's caches back to their slot.
    pub fn unlease(e: *Engine, c: cache.Caches) void {
        e.pool.unlease(c);
    }
};
const Body = struct { e: *Engine, segs: []const forward.Seg, staged: forward.Staged };
/// A round's launches: the staged inputs' copy, the forward and the logits.
fn body(ctx: Body) anyerror!Done {
    const e = ctx.e;
    const o = e.ops(&e.arena);
    const out = try forward.run(o, &e.weights.model, &e.host, ctx.segs, true, ctx.staged);
    var rows: usize = 0;
    for (ctx.segs) |g| rows += g.tokens.len;
    const logits = try @import("head_screen.zig").roundLogits(e, o, out.mixed, rows);
    return .{ .out = out, .logits = logits, .used = e.arena.used };
}
fn keyOf(e: *const Engine, segs: []const forward.Seg) !Key {
    if (segs.len > forward.max_segs) return error.TooManyStreams;
    var k: Key = .{ .count = @intCast(segs.len), .anchored = if (e.anchor) |st| !gdn.allSingle(segs) or st.anyPending(segs) else false, .full = e.drawer.full_round, .greedy_screen = e.drawer.greedy_round };
    for (segs, 0..) |g, i| {
        // a graph names its slot's buffers: caches made elsewhere would have it use another stream's or freed memory
        if (g.c.layout.cap != e.o.capacity or !e.pool.holds(g.c)) return error.CachesNotPooled;
        k.slots[i] = g.c.id;
        k.rows[i] = @intCast(g.tokens.len);
    }
    return k;
}

fn nowNs(io: std.Io) i96 {
    return std.Io.Timestamp.now(io, .awake).nanoseconds;
}

/// The checkpoint index's weight_map, read from `dir` (the answer and everything it points at live on `a`).
fn weightMapOf(a: std.mem.Allocator, io: std.Io, dir: []const u8) !std.json.ObjectMap {
    const path = try std.fs.path.join(a, &.{ dir, "model.safetensors.index.json" });
    const bytes = try std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(1 << 26));
    const doc = try std.json.parseFromSliceLeaky(std.json.Value, a, bytes, .{});
    return core.safetensors.index.weightMap(doc);
}
