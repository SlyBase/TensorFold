//! The DFlash2 drafter on HIP behind core/lanes/drafter.zig: a key ring a stream, a block's chain of drafts a hold.
const std = @import("std");
const hip = @import("hip");
const lanes = @import("lanes");
pub const config = @import("config.zig");
pub const weights = @import("weights.zig");
pub const context = @import("context.zig");
pub const select = @import("select.zig");
pub const frame = @import("frame.zig");
pub const absorb = @import("absorb.zig");
const graph_cache = @import("graph.zig");

const dr = lanes.drafter;
const Stream = lanes.Stream;
const Ctx = context.Ctx;

/// Rows an absorb runs a launch chunk: the most a gather takes by value.
pub const absorb_rows = hip.draft_ops.most_rows;
/// Streams one frame runs at most.
pub const max_streams = 32;

/// The target a drafter runs beside: its device, stream and launches, the embedding and head it shares, its taps.
pub const Target = struct {
    ctx: *anyopaque,
    ops_fn: *const fn (ctx: *anyopaque, arena: *hip.Arena) hip.ops.Ops,
    driver: *const hip.Runtime,
    stream: hip.Stream,
    embed: hip.ops.Projection,
    head: hip.ops.Projection,
    /// The target's screened round head over draft rows, null where it has none (the full head then).
    screened_head: ?frame.ScreenedHead = null,
    screened_topk: ?frame.ScreenedTopk = null,
    act: hip.ops.Kind,
    shape: config.Target,
    /// The layers the target taps, in its rings' slot order, and its rings' rows (read at each absorb).
    taps: []const u32,
    tap_rows: *const usize,
    /// Optional shared prompt tap ring and its row count (0: every absorb uses `tap_rows`).
    prompt_ring: u64 = 0,
    prompt_tap_rows: usize = 0,
    /// Split over tensor-parallel ranks: the drafter refuses it.
    split: bool = false,
    /// Acceptance by depth before a stream has its own.
    prior: []const f64,
    /// Whether the checkpoint's is_causal holds (else every block row sees its whole block).
    causal: bool = false,

    pub fn ops(t: *const Target, arena: *hip.Arena) hip.ops.Ops {
        var o = t.ops_fn(t.ctx, arena);
        o.draft = true;
        return o;
    }
};

/// A stream's context and the ring it owns.
const Owned = struct { buf: hip.DeviceBuffer, ctx: Ctx };

/// Wall time the drafter's calls took (each ends on the host; a hold waits for its drafts).
pub const Times = struct { absorbs: usize = 0, absorb_ns: u64 = 0, holds: usize = 0, hold_ns: u64 = 0 };

pub const Draft = struct {
    gpa: std.mem.Allocator,
    io: std.Io,
    e: Target,
    c: config.Config,
    w: weights.Weights,
    /// Streams a frame runs together.
    frame_streams: usize,
    arena: hip.Arena,
    layout: frame.Layout,
    scalars: hip.HostBuffer,
    scalars_dev: u64,
    /// An absorb's positions went up and the stream has not been waited on since.
    queued: bool = false,
    /// One zero tap row: what the warmups absorb.
    blank: hip.DeviceBuffer,
    /// A frame's downloads widened: top logits and selector rows.
    logits: []f32,
    projected: []f32,
    streams: std.AutoHashMapUnmanaged(*Stream, *Owned) = .empty,
    pool: std.ArrayList(*Owned) = .empty,
    /// One more draft's cost: the quickest block hold past the quickest one-draft hold, over the drafts between.
    step_ms: f64 = 1.0,
    /// The quickest one-draft and whole-block holds timed at load.
    hold_ms: [2]f64 = .{ 0, 0 },
    /// Timed batched hold costs across representative stream counts and depths, for shared depth pricing.
    hold_costs: [20]lanes.depth.HoldCost = undefined,
    n_hold_costs: usize = 0,
    costs: [16]lanes.config.Cost = undefined,
    n_costs: usize = 0,
    times: Times = .{},
    graphs: graph_cache.Cache = .{},

    /// The drafter of `dir` on the target `e`, whose taps must already be the drafter's; frames of `streams` at most.
    pub fn init(gpa: std.mem.Allocator, io: std.Io, e: Target, dir: []const u8, streams: usize) !*Draft {
        return initWithBits(gpa, io, e, dir, streams, 4);
    }

    pub fn initWithBits(gpa: std.mem.Allocator, io: std.Io, e: Target, dir: []const u8, streams: usize, bits: u8) !*Draft {
        if (bits != 0 and bits != 4 and bits != 8) return error.UnsupportedDraftBits;
        if (streams == 0 or streams > max_streams) return error.BadDraftFrame;
        if (e.split or e.act.size() != 2) return error.UnsupportedTarget;
        var c = try config.Config.read(gpa, io, dir, e.shape);
        c.causal = c.causal and e.causal;
        if (!std.mem.eql(u32, c.tapLayers(), e.taps)) return error.TapsMismatch;
        if (c.vocab == 0 or e.head.n < c.vocab or (e.head.n != c.vocab and e.head.n % 128 != 0) or c.block - 1 > context.most_held) return error.UnsupportedDraftConfig;
        const d = try gpa.create(Draft);
        errdefer gpa.destroy(d);
        d.* = .{
            .gpa = gpa,
            .io = io,
            .e = e,
            .c = c,
            .w = undefined,
            .frame_streams = streams,
            .arena = undefined,
            .layout = frame.Layout.of(c, streams),
            .scalars = undefined,
            .scalars_dev = 0,
            .blank = undefined,
            .logits = &.{},
            .projected = &.{},
        };
        var probe_arena = hip.Arena.counting();
        const probe_ops = e.ops(&probe_arena);
        const pack_w12 = bits == 4 and e.act == .bf16 and streams * c.block <= 64 and !probe_ops.window and !probe_ops.prefill and probe_ops.fused() and probe_ops.l.affine.wmma12 != null;
        d.w = try weights.loadWithBits(gpa, io, e.driver, dir, weights.Shape.of(c), pack_w12, bits);
        errdefer d.w.deinit();
        const drafts = streams * (c.block - 1);
        d.logits = try gpa.alloc(f32, drafts * c.topk);
        errdefer gpa.free(d.logits);
        d.projected = try gpa.alloc(f32, drafts * c.rank);
        errdefer gpa.free(d.projected);
        d.scalars = try hip.HostBuffer.allocMapped(e.driver, d.layout.total);
        errdefer d.scalars.free();
        d.scalars_dev = try d.scalars.device();
        d.blank = try hip.DeviceBuffer.alloc(e.driver, c.n_taps * c.hidden * 2);
        errdefer d.blank.free();
        try d.blank.fill8(0);
        d.arena = try hip.Arena.init(e.driver, try d.scratchBytes());
        errdefer d.arena.deinit();
        // every draft row's top-k, uploaded once
        const ks = std.mem.bytesAsSlice(i32, d.scalars.bytes[d.layout.ks..][0 .. 4 * drafts]);
        @memset(@as([]align(1) i32, ks), @intCast(c.topk));
        // the first context, and holds timed on it (the quickest of several: the first ones pay the driver's stalls)
        const owned = try d.create();
        errdefer d.drop(owned);
        var quickest = [2]f64{ std.math.inf(f64), std.math.inf(f64) };
        for (0..8) |_| for (&quickest, [2]usize{ 1, c.block - 1 }) |*q, depth| {
            const t0 = std.Io.Clock.awake.now(io);
            try d.warm(&owned.ctx, depth);
            q.* = @min(q.*, ms(io, t0));
        };
        d.step_ms = stepMs(quickest[0], quickest[1], c.block);
        d.hold_ms = quickest;
        owned.ctx.clear();
        try d.pool.append(gpa, owned);
        errdefer {
            for (d.pool.items) |o| if (o != owned) d.drop(o);
            d.pool.deinit(gpa);
        }
        try d.timeHolds();
        d.times = .{};
        return d;
    }

    /// Times batched absorb + hold passes across stream counts (up to 16) and depths (1, 2, 3, full) for pricing.
    fn timeHolds(d: *Draft) !void {
        const full = d.c.block - 1;
        var depths: [4]usize = undefined;
        var nd: usize = 0;
        for ([_]usize{ 1, 2, 3, full }) |dep| {
            if (dep == 0 or dep > full) continue;
            if (std.mem.indexOfScalar(usize, depths[0..nd], dep) != null) continue;
            depths[nd] = dep;
            nd += 1;
        }
        const max_t: usize = @min(d.frame_streams, 16);
        try d.reserve(max_t);
        var counts: [5]usize = undefined;
        var nc: usize = 0;
        for ([_]usize{ 1, 2, 4, 8, 16 }) |s| if (s <= max_t) {
            counts[nc] = s;
            nc += 1;
        };
        var items: [16]dr.Hold = undefined;
        var ctxs: [16]*Ctx = undefined;
        const max_absorb: usize = @min(absorb_rows, d.c.window);
        const pos_bytes = d.scalars.bytes[d.layout.absorb..][0 .. 4 * max_absorb];
        const pos = std.mem.bytesAsSlice(i32, pos_bytes);
        try context.absorbPositions(0, @alignCast(pos));
        try d.e.stream.synchronize();
        // the first sweep also brings the clocks up: each cost is its best over both
        for (0..2) |_| for (counts[0..nc]) |s| {
            for (0..s) |i| {
                const ctx = &d.pool.items[i].ctx;
                ctx.clear();
                try d.absorbRows(ctx, d.blank.base(), 1, 0, 1, null);
                ctxs[i] = ctx;
            }
            for (depths[0..nd]) |dep| {
                for (0..s) |i| items[i] = .{ .stream = undefined, .pending = 0, .position = 2, .depth = @intCast(dep) };
                var best: f64 = std.math.inf(f64);
                for (0..4) |_| {
                    const t0 = std.Io.Clock.awake.now(d.io);
                    try absorb.timePass(d, ctxs[0..s], @min(dep, 2));
                    try d.frameOf(items[0..s], ctxs[0..s]);
                    best = @min(best, ms(d.io, t0));
                }
                d.addHoldCost(s, dep, best);
            }
            for (0..s) |i| d.pool.items[i].ctx.clear();
        };
        monotoneHolds(d.hold_costs[0..d.n_hold_costs]);
    }

    fn addHoldCost(d: *Draft, streams: usize, depth: usize, cost_ms: f64) void {
        if (!std.math.isFinite(cost_ms)) return;
        for (d.hold_costs[0..d.n_hold_costs]) |*c| if (c.streams == streams and c.depth == depth) {
            c.ms = @min(c.ms, cost_ms);
            return;
        };
        if (d.n_hold_costs < d.hold_costs.len) {
            d.hold_costs[d.n_hold_costs] = .{ .streams = @intCast(streams), .depth = @intCast(depth), .ms = cost_ms };
            d.n_hold_costs += 1;
        }
    }

    /// A hold never costs less for more blocks or deeper ones: each cost is at least every cost it covers.
    fn monotoneHolds(costs: []lanes.depth.HoldCost) void {
        for (costs) |*c| for (costs) |o| {
            if (o.streams <= c.streams and o.depth <= c.depth) c.ms = @max(c.ms, o.ms);
        };
    }

    pub fn tapRowsFor(d: *const Draft, buffer: u64) usize {
        if (d.e.prompt_ring != 0 and d.e.prompt_tap_rows > 0) {
            const span = d.e.prompt_tap_rows * d.c.n_taps * d.c.hidden * 2;
            if (buffer >= d.e.prompt_ring and buffer < d.e.prompt_ring + span) return d.e.prompt_tap_rows;
        }
        return d.e.tap_rows.*;
    }

    pub fn deinit(d: *Draft) void {
        d.e.stream.synchronize() catch {};
        d.graphs.deinit();
        var it = d.streams.valueIterator();
        while (it.next()) |o| d.drop(o.*);
        d.streams.deinit(d.gpa);
        for (d.pool.items) |o| d.drop(o);
        d.pool.deinit(d.gpa);
        d.arena.deinit();
        d.blank.free();
        d.scalars.free();
        d.gpa.free(d.projected);
        d.gpa.free(d.logits);
        d.w.deinit();
        d.gpa.destroy(d);
    }

    pub fn net(d: *const Draft) frame.Net {
        return .{ .c = d.c, .w = &d.w, .embed = d.e.embed, .head = d.e.head, .screened = d.e.screened_head, .screened_topk = d.e.screened_topk, .ctx = d.e.ctx, .act = d.e.act, .causal = d.c.causal };
    }

    /// The arena an absorb chunk or a full frame takes at most, counted on the counting stream.
    fn scratchBytes(d: *Draft) !usize {
        var arena = hip.Arena.counting();
        var o = d.e.ops(&arena);
        o.stream = hip.counting;
        const fake = arena.base;
        try frame.absorb(o, d.net(), .{
            .taps = fake,
            .tap_rows = 1,
            .start = 0,
            .rows = null,
            .n = absorb_rows,
            .put = 0,
            .pos = fake,
            .ring = fake,
        });
        const most = arena.peak;
        arena.reset();
        _ = try frame.forward(o, d.net(), d.layout, fake, d.frame_streams, d.c.block);
        return @max(most, arena.peak);
    }

    /// Device bytes a context holds.
    pub fn streamBytes(d: *const Draft) usize {
        return d.c.ringBytes();
    }

    /// A new context, its ring zeroed and run once (an absorb, then a hold), so no request pays the first launches.
    fn create(d: *Draft) !*Owned {
        const o = try d.gpa.create(Owned);
        errdefer d.gpa.destroy(o);
        o.buf = try hip.DeviceBuffer.alloc(d.e.driver, d.c.ringBytes());
        errdefer o.buf.free();
        try o.buf.fill8(0);
        o.ctx = .{ .ring = o.buf.base() };
        try d.warm(&o.ctx, d.c.block - 1);
        o.ctx.clear();
        return o;
    }

    /// An absorb of the blank row at position 0 and a hold of `depth` drafts after it.
    fn warm(d: *Draft, ctx: *Ctx, depth: usize) !void {
        ctx.clear();
        try d.absorbRows(ctx, d.blank.base(), 1, 0, 1, null);
        const item: dr.Hold = .{ .stream = undefined, .pending = 0, .position = 2, .depth = @intCast(depth) };
        try d.frameOf(&.{item}, &.{ctx});
    }

    fn drop(d: *Draft, o: *Owned) void {
        o.buf.free();
        d.gpa.destroy(o);
    }

    /// `n` contexts ready in the pool, for the streams the server admits.
    pub fn reserve(d: *Draft, n: usize) !void {
        try d.pool.ensureTotalCapacity(d.gpa, n);
        while (d.pool.items.len < n) d.pool.appendAssumeCapacity(try d.create());
    }

    /// The target's measured window cost by rows, for the round loop's prices.
    pub fn setCost(d: *Draft, rows: u32, cost_ms: f64) void {
        if (d.n_costs < d.costs.len) {
            d.costs[d.n_costs] = .{ .width = rows, .ms = cost_ms };
            d.n_costs += 1;
        }
    }

    /// Target rows from position `start` of a tap ring of `tap_rows` rows into the context (`rows`: start + rows[i]).
    pub fn absorbRows(
        d: *Draft,
        ctx: *Ctx,
        taps: u64,
        tap_rows: usize,
        start: u64,
        n: usize,
        rows: ?[]const u32,
    ) !void {
        if (rows) |rs| if (rs.len != n or n > d.c.window) return error.BadDraftRows;
        if (n == 0) return;
        const span = context.open(ctx, start, n, d.c.window);
        const skip: usize = @intCast(span.start - start);
        const l = d.layout;
        // an earlier absorb's positions may still be going up from the pinned buffer
        if (d.queued) try d.e.stream.synchronizeSpin();
        const pos = std.mem.bytesAsSlice(i32, d.scalars.bytes[l.absorb..][0 .. 4 * span.n]);
        try context.absorbPositions(span.start, @alignCast(pos));
        d.queued = true;
        var done: usize = 0;
        while (done < span.n) {
            const k = @min(span.n - done, absorb_rows);
            d.arena.reset();
            const chunk: frame.Chunk = .{
                .taps = taps,
                .tap_rows = tap_rows,
                .start = if (rows != null) start else span.start + done,
                .rows = if (rows) |rs| rs[skip + done ..][0..k] else null,
                .n = k,
                .put = span.start + done,
                .pos = d.scalars_dev + l.absorb + 4 * done,
                .ring = ctx.ring,
            };
            try frame.absorb(d.e.ops(&d.arena), d.net(), chunk);
            done += k;
        }
        context.close(ctx, span, d.c.window);
    }

    /// Frames of the holds, `frame_streams` at a time; each context then holds its chain.
    fn frames(d: *Draft, items: []const dr.Hold, contexts: []const *Ctx) !void {
        var at: usize = 0;
        while (at < items.len) : (at += d.frame_streams) {
            const n = @min(d.frame_streams, items.len - at);
            try d.frameOf(items[at..][0..n], contexts[at..][0..n]);
        }
    }

    fn frameOf(d: *Draft, items: []const dr.Hold, contexts: []const *Ctx) !void {
        const c = d.c;
        const l = d.layout;
        const st = d.scalars.bytes;
        // a frame's rows are its deepest hold's: the round loop prices a hold by the drafts it asks
        const block = context.frameBlock(items, c.block);
        const B = items.len * block;
        for (contexts) |ctx| ctx.held_n = 0;
        // a frame's regions are its own (an absorb's positions may still be going up); it waits at its end
        const ids = std.mem.bytesAsSlice(u32, st[l.ids..][0 .. 4 * B]);
        const pos = std.mem.bytesAsSlice(i32, st[l.pos..][0 .. 4 * B]);
        const segs = std.mem.bytesAsSlice(context.Segment, st[l.segs..][0 .. @sizeOf(context.Segment) * items.len]);
        const shape: context.Shape = .{ .block = block, .vocab = c.vocab, .mask = c.mask };
        try context.stage(shape, items, contexts, @alignCast(ids), @alignCast(pos), @alignCast(segs));
        if (c.causal) frame.causalMask(block, @alignCast(std.mem.bytesAsSlice(u32, st[l.mask..][0 .. 4 * B])));
        try d.graphs.run(d, items.len, block);
        const rows = items.len * (block - 1);
        try d.e.stream.synchronizeSpin();
        d.queued = false;
        const top_ids = std.mem.bytesAsSlice(u32, st[l.top_ids..][0 .. 4 * rows * c.topk]);
        const act = d.e.act;
        widen(act, std.mem.bytesAsSlice(u16, st[l.top_vals..][0 .. 2 * rows * c.topk]), d.logits[0 .. rows * c.topk]);
        widen(act, std.mem.bytesAsSlice(u16, st[l.hp..][0 .. 2 * rows * c.rank]), d.projected[0 .. rows * c.rank]);
        const per = block - 1;
        for (items, contexts, 0..) |it, ctx, i| {
            const cand: select.Candidates = .{
                .apart = .{
                    .ids = @alignCast(top_ids[i * per * c.topk ..][0 .. per * c.topk]),
                    .logits = d.logits[i * per * c.topk ..][0 .. per * c.topk],
                    .projected = d.projected[i * per * c.rank ..][0 .. per * c.rank],
                },
                .topk = c.topk,
                .rank = c.rank,
                .predecessor = d.w.predecessor,
                .successor = d.w.successor,
                .sampling = it.sampling,
                .position = it.position,
            };
            select.chain(cand, it.pending, ctx.held[0..per]);
            ctx.held_n = @min(it.depth, per);
        }
    }

    /// `n` device bytes at `src` into the pinned scalars at `at`, queued on the stream.
    pub fn fetch(d: *Draft, at: usize, src: u64, n: usize) !void {
        const api = d.e.driver.api;
        const s = d.e.stream.handle;
        try hip.runtime.check(api.hipMemcpyDtoHAsync(d.scalars.bytes[at..].ptr, @ptrFromInt(src), n, s));
    }

    // the Drafter contract

    pub fn drafter(d: *Draft) dr.Drafter {
        return .{ .ptr = d, .vtable = &.{
            .taps = tapsFn,
            .facts = factsFn,
            .open = openFn,
            .absorb = absorbFn,
            .hold = holdFn,
            .held = heldFn,
            .release = releaseFn,
        } };
    }

    fn cast(p: *anyopaque) *Draft {
        return @ptrCast(@alignCast(p));
    }

    fn tapsFn(p: *anyopaque) []const u32 {
        return cast(p).c.tapLayers();
    }

    fn factsFn(p: *anyopaque) dr.Facts {
        const d = cast(p);
        const costs = d.costs[0..d.n_costs];
        return .{
            .depth = @intCast(d.c.block - 1),
            .step_ms = d.step_ms,
            .prior = d.e.prior,
            .plain_guard = true,
            .batched = d.frame_streams > 1,
            .draft_kv = .{ .bytes = d.c.ringBytes(), .dtype = if (d.e.act == .bf16) .bf16 else .f16 },
            .stream_bytes = d.streamBytes(),
            .window_costs = costs,
            .lane_costs = costs,
            .hold_costs = d.hold_costs[0..d.n_hold_costs],
        };
    }

    fn openFn(p: *anyopaque, s: *Stream) anyerror!void {
        const d = cast(p);
        if (d.streams.contains(s)) return error.StreamOpen;
        const o = d.pool.pop() orelse try d.create();
        errdefer d.pool.append(d.gpa, o) catch d.drop(o);
        o.ctx.clear();
        try d.streams.put(d.gpa, s, o);
    }

    fn absorbFn(p: *anyopaque, items: []const dr.Absorb) anyerror!void {
        const d = cast(p);
        const t0 = std.Io.Clock.awake.now(d.io);
        defer d.timed(&d.times.absorbs, &d.times.absorb_ns, t0);
        try absorb.run(d, items);
    }

    fn holdFn(p: *anyopaque, items: []const dr.Hold) anyerror!void {
        const d = cast(p);
        const t0 = std.Io.Clock.awake.now(d.io);
        defer d.timed(&d.times.holds, &d.times.hold_ns, t0);
        var contexts: [64]*Ctx = undefined;
        var at: usize = 0;
        while (at < items.len) : (at += contexts.len) {
            const part = items[at..][0..@min(contexts.len, items.len - at)];
            for (part, contexts[0..part.len]) |it, *ctx| {
                ctx.* = &(d.streams.get(it.stream) orelse return error.UnknownStream).ctx;
            }
            try d.frames(part, contexts[0..part.len]);
        }
    }

    fn heldFn(p: *anyopaque, streams: []const *Stream, out: []const []u32) anyerror!void {
        const d = cast(p);
        for (streams, out) |s, o| {
            const owned = d.streams.get(s) orelse return error.UnknownStream;
            if (o.len > owned.ctx.held_n) return error.TooFewDrafts;
            @memcpy(o, owned.ctx.held[0..o.len]);
        }
    }

    fn releaseFn(p: *anyopaque, s: *Stream) void {
        const d = cast(p);
        if (d.streams.fetchRemove(s)) |kv| d.pool.append(d.gpa, kv.value) catch d.drop(kv.value);
    }

    fn timed(d: *Draft, count: *usize, total: *u64, t0: std.Io.Timestamp) void {
        const ns: u64 = @intCast(t0.durationTo(std.Io.Clock.awake.now(d.io)).toNanoseconds());
        count.* += 1;
        total.* += ns;
    }
};

/// An absorb's first row's position: its `start`, which the target's features (its tap ring) name in `offset` too.
pub fn absorbStart(it: dr.Absorb, row_bytes: usize, dtype: lanes.backend.Features.Dtype) !u64 {
    const f = it.features;
    if (f.space != .device or f.dtype != dtype or f.row_bytes != row_bytes) return error.UnsupportedFeatures;
    // hip_lanes.zig's features put their first row's position in `offset`: rows of another position are refused
    if (f.offset != it.start) return error.FeaturesNotAtStart;
    // kept rows index the features' rows: one past them would read a ring row the target did not hand over
    if (it.rows) |rs| for (rs) |r| if (r >= f.rows) return error.BadDraftRows;
    return it.start;
}

/// The least a draft step costs, so the round loop never takes a draft for free.
pub const min_step_ms = 0.01;

/// A draft's cost: the block's hold past a one-draft hold a draft; a noisy margin falls back to the block's a draft.
pub fn stepMs(one_ms: f64, block_ms: f64, block: usize) f64 {
    const step = (block_ms - one_ms) / @as(f64, @floatFromInt(@max(1, block -| 2)));
    if (std.math.isFinite(step) and step >= min_step_ms) return step;
    const each = block_ms / @as(f64, @floatFromInt(@max(1, block -| 1)));
    return if (std.math.isFinite(each) and each >= min_step_ms) each else min_step_ms;
}

fn ms(io: std.Io, t0: std.Io.Timestamp) f64 {
    return @as(f64, @floatFromInt(t0.durationTo(std.Io.Clock.awake.now(io)).toNanoseconds())) / 1e6;
}

/// 16-bit patterns of `kind` as f32.
pub fn widen(kind: hip.ops.Kind, in: []align(1) const u16, out: []f32) void {
    if (kind == .f16) {
        for (in, out) |h, *o| o.* = @floatCast(@as(f16, @bitCast(h)));
        return;
    }
    var i: usize = 0;
    while (i + 8 <= in.len) : (i += 8) {
        const v: @Vector(8, u16) = in[i..][0..8].*;
        const u: @Vector(8, u32) = @as(@Vector(8, u32), v) << @splat(16);
        out[i..][0..8].* = @bitCast(u);
    }
    while (i < in.len) : (i += 1) out[i] = @bitCast(@as(u32, in[i]) << 16);
}

test {
    _ = select;
    _ = context;
    _ = frame;
}

test "an absorb starts at its own start, and refuses features whose first row is another position" {
    const f: lanes.backend.Features = .{ .buffer = 0x1000, .offset = 40, .rows = 3, .row_bytes = 64, .space = .device, .dtype = .bf16 };
    var it: dr.Absorb = .{ .stream = undefined, .features = f, .start = 40, .follow = &.{} };
    try std.testing.expectEqual(@as(u64, 40), try absorbStart(it, 64, .bf16));
    it.start = 41;
    try std.testing.expectError(error.FeaturesNotAtStart, absorbStart(it, 64, .bf16));
    it.start = 40;
    try std.testing.expectError(error.UnsupportedFeatures, absorbStart(it, 64, .f16));
    try std.testing.expectError(error.UnsupportedFeatures, absorbStart(it, 128, .bf16));
}

test "an absorb's kept rows pick from its features' rows; a row past them is refused" {
    const f: lanes.backend.Features = .{ .buffer = 0x1000, .offset = 40, .rows = 16, .row_bytes = 64, .space = .device, .dtype = .bf16 };
    var it: dr.Absorb = .{ .stream = undefined, .features = f, .start = 40, .follow = &.{}, .rows = &.{ 0, 5, 10, 15 } };
    try std.testing.expectEqual(@as(u64, 40), try absorbStart(it, 64, .bf16));
    it.rows = &.{ 0, 16 };
    try std.testing.expectError(error.BadDraftRows, absorbStart(it, 64, .bf16));
    it.features.rows = 17;
    try std.testing.expectEqual(@as(u64, 40), try absorbStart(it, 64, .bf16));
}

test "a draft step costs the block's hold past a one-draft hold; a margin at or under nothing falls back" {
    try std.testing.expectApproxEqAbs(@as(f64, 0.5), stepMs(10.0, 13.0, 8), 1e-12);
    // noise can time the block's hold under the one-draft hold: a draft is then the block's hold a draft
    try std.testing.expectApproxEqAbs(@as(f64, 9.0 / 7.0), stepMs(10.0, 9.0, 8), 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 10.0 / 7.0), stepMs(10.0, 10.0, 8), 1e-12);
    try std.testing.expectEqual(min_step_ms, stepMs(std.math.inf(f64), std.math.inf(f64), 8));
    try std.testing.expectEqual(min_step_ms, stepMs(0.0, std.math.nan(f64), 8));
    try std.testing.expectEqual(min_step_ms, stepMs(0.0, 0.0, 2));
}

test "16-bit logits widen by their kind" {
    var out: [2]f32 = undefined;
    widen(.bf16, &.{ 0x3f80, 0xc000 }, &out);
    try std.testing.expectEqualSlices(f32, &.{ 1.0, -2.0 }, &out);
    widen(.f16, &.{ 0x3c00, 0xc000 }, &out);
    try std.testing.expectEqualSlices(f32, &.{ 1.0, -2.0 }, &out);
}
