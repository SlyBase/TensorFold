//! The lane core's HIP backend for Flash Next: each stream its own caches, each window verified and kept exactly.
const std = @import("std");
const hip = @import("hip");
const lanes = @import("lanes");
const serve = @import("hip_serve");
const engine_mod = @import("engine.zig");
const Engine = engine_mod.Engine;
const cache = @import("cache.zig");
const facts_mod = @import("facts.zig");
const forward = @import("forward.zig");
const head_mod = @import("head.zig");
const draft_batch = @import("draft_batch.zig");
const timed_mod = @import("timed.zig");
const load = @import("load.zig");
const worker = @import("worker.zig");
const snapshot = @import("snapshot.zig");
const states = @import("lanes_states.zig");
const ngram = @import("ngram.zig");
const vision = @import("vision.zig");
const pc = @import("engine_api").prompt_cache;
const logrows = @import("logrows.zig");

const be = lanes.backend;
const draw = serve.draw;

/// Drawn tokens a handle names, newest last.
pub const ring = 1024;
/// The kept states' bounce buffer: one copy's chunk of a state.
const bounce_bytes = 32 << 20;
/// Drafts the head holds for a stream at most.
pub const max_depth = cache.max_window - 1;
pub const Fill = struct {
    at: usize,
    stops: [16]u32 = undefined,
    count: usize = 0,
    next: usize = 0,
    from: usize = 0,
    kept0: u64 = 0,
};

/// A kept row inside a prompt chunk (forward.Mark): its position, the n-gram history there and its side buffer.
pub const Marked = struct { at: usize, history: [2]i64, side: u64 };

pub const Lane = struct {
    caches: cache.Caches,
    head: ?cache.Caches, // head's caches (none on a rank that does not draft)
    head_stale: bool = false,
    /// The residual streams of the last forward's rows: the head's input.
    streams: hip.DeviceBuffer,
    held: [max_depth]u32 = undefined,
    held_n: usize = 0,
    /// The prompt pass: the row it reached and the cuts where the prompt cache keeps a state (null once it is in).
    fill: ?Fill = null,
    /// The last verify's tokens until its keep.
    pending: ?struct { tokens: [cache.max_window]u32, rows: usize } = null,
    first_row: ?[]u16 = null,
    /// The first token drawn after the prompt (the first logprob row's pick).
    first_token: u32 = 0,
    id: u32 = 0,
    vision: ?vision.Request = null,
    /// The first position this stream's tap ring holds: rows below a prompt-cache restore are another stream's.
    tapped_from: usize = 0,
};

/// The engine this thread's HIP calls go to.
threadlocal var bound: ?*Engine = null;

pub const Fx = struct {
    gpa: std.mem.Allocator,
    e: *Engine,
    streams: usize,
    lanes: std.AutoHashMapUnmanaged(*const lanes.Stream, *Lane) = .empty,
    drawn: [ring]u32 = undefined,
    next: u64 = 0,
    /// Tensor parallelism: the other ranks get every step first (worker.zig).
    link: ?hip.collective.Link = null,
    msg: std.ArrayList(u32) = .empty,
    next_id: u32 = 0,
    /// A one a stream for every row the head takes at once (a prompt chunk), and the draft vocabulary's token ids.
    ones: hip.DeviceBuffer,
    draft_ids: []u32,
    drafts: u32,
    /// The kept prompt states (null: no reuse), and the slot the next one takes on every rank.
    store: ?pc.Store = null,
    next_slot: u32 = 0,
    /// The kept row inside the prompt chunk being saved (forward.Mark): its position, n-gram history and side buffer.
    marked: ?Marked = null,
    /// The last prompt chunk's keeps, saved as the next step begins: its first token goes out first.
    keeps: ?states.Keeps = null,
    /// Pinned host memory the kept states' copies pass through (snapshot.Copy), made with the store.
    bounce: ?hip.HostBuffer = null,
    /// Dedicated stream, ordering event, scratch arena and staging so MTP absorb overlaps target commit (`keepWindow`).
    draft_stream: ?hip.Stream = null,
    draft_ready: ?hip.Event = null,
    draft_arena: ?hip.Arena = null,
    draft_host: ?forward.Host = null,
    /// A lone stream's window and head-step costs timed at load (null: the lane core's priors).
    timed: ?timed_mod.Costs = null,

    pub fn init(gpa: std.mem.Allocator, e: *Engine, streams: usize) !*Fx {
        const f = try gpa.create(Fx);
        errdefer gpa.destroy(f);
        const n = @max(e.o.chunk, cache.max_window * streams) * e.cfg.hc_count;
        const one: u16 = if (e.act == .f16) 0x3c00 else 0x3f80;
        const host = try gpa.alloc(u16, n);
        defer gpa.free(host);
        @memset(host, one);
        f.* = .{
            .gpa = gpa,
            .e = e,
            .streams = streams,
            .ones = try hip.DeviceBuffer.fromHost(&e.driver, std.mem.sliceAsBytes(host)),
            .draft_ids = &.{},
            .drafts = facts_mod.capDrafts(e.o.policy.mtp.drafts),
        };
        errdefer f.ones.free();
        if (e.weights.model.taps.n == 0) if (e.weights.model.mtp) |h| {
            f.draft_ids = try load.headIds(gpa, h.draft.n, h.dims.vocab);
            draft_batch.initDraftStream(f, streams);
        };
        // a tiered KV boot skips the timing pass (its rounds would run on a tiered slot): drafts price from priors
        if (e.o.world == 1 and e.o.policy.kv == .device) f.timed = timed_mod.measure(f) catch |err| blk: {
            std.log.warn("flashnext: round costs not timed ({s}); draft depth runs on priors", .{@errorName(err)});
            break :blk null;
        };
        return f;
    }

    /// Record that `lane.streams` (and any prior `lane.head` prompt keys) on `e.stream` are ready for `draft_stream`.
    pub fn signalDraftReady(f: *Fx) !void {
        if (f.draft_ready) |ev| try ev.record(f.e.stream);
    }

    pub fn deinit(f: *Fx) void {
        f.keeps = null;
        if (f.store) |*st| st.deinit();
        if (f.bounce) |*b| b.free();
        if (f.link != null) f.send(&.{@backingInt(worker.Op.stop)}) catch {};
        if (f.draft_stream) |*ds| {
            ds.synchronize() catch {};
            ds.deinit();
        }
        if (f.draft_ready) |*ev| ev.deinit();
        if (f.draft_arena) |*a| a.deinit();
        if (f.draft_host) |*h| h.staging.free();
        f.e.stream.synchronize() catch {};
        var it = f.lanes.valueIterator();
        while (it.next()) |l| f.free(l.*);
        f.lanes.deinit(f.gpa);
        f.msg.deinit(f.gpa);
        f.ones.free();
        f.gpa.free(f.draft_ids);
        f.gpa.destroy(f);
    }

    pub fn withLink(f: *Fx, link: hip.collective.Link) void {
        f.link = link;
    }

    /// Keep prompt states in `budget` host bytes on the prompt kernels' 64-row grid, each a token past its rows.
    pub fn keepPrompts(f: *Fx, budget: u64) void {
        if (budget == 0) return;
        f.bounce = hip.HostBuffer.alloc(&f.e.driver, bounce_bytes) catch null; // none: the copies pin their pages
        f.store = pc.Store.init(f.gpa, .{ .ptr = f, .vtable = &.{ .bytes = states.bytes, .save = states.save, .restore = states.restore, .drop = states.drop } }, .{ .lookahead = 1, .planned = true, .grid = 64 }, budget);
    }

    /// How the kept states are copied: through the bounce buffer when there is one.
    pub fn copy(f: *Fx) snapshot.Copy {
        return .{ .d = &f.e.driver, .bounce = if (f.bounce) |b| b.bytes else &.{} };
    }

    pub fn send(f: *Fx, words: []const u32) !void {
        if (f.e.stopped) return error.GroupStopped;
        if (f.link) |l| try l.send(words);
    }

    pub fn backend(f: *Fx) be.Backend {
        return .{ .ptr = f, .first_before_draft = true, .vtable = &.{
            .prefill = prefillFn,
            .prefill_step = prefillStepFn,
            .prefill_many = @import("prompts_many.zig").prefillMany,
            .many_rows = @import("prompts_many.zig").many_rows,
            .first = firstFn,
            .first_masked = firstMaskedFn,
            .held = heldTokensFn,
            .queue = queueFn,
            .read = readFn,
            .verify = verifyFn,
            .grow = @import("kv_pages.zig").grow,
            .keep = keepFn,
            .draft = draftFn,
            .draft_capacity = draft_batch.draftCapacity,
            .tree = heldFn,
            .release = releaseFn,
            .first_row = firstRowFn,
            .prepare_features = @import("lanes_taps.zig").prepare,
            .features = @import("lanes_taps.zig").features,
            .prompt_rows = true,
            .reports_fill = true,
        } };
    }

    pub fn facts(f: *const Fx) lanes.Model {
        const e = f.e;
        const drafting = e.weights.model.mtp != null and f.drafts > 0;
        var facts_ = facts_mod.factsFor(cache.max_window, f.streams, drafting, f.drafts, e.cfg.format == .exl3);
        if (drafting) {
            const layout = cache.Layout.of(e.weights.model.mtp.?.dims, &.{false}, e.o.capacity, e.act);
            facts_.draft_kv = .{ .bytes = 2 * layout.kv_bytes, .dtype = if (e.act == .bf16) .bf16 else .f16, .scope = .stream_limit };
        }
        if (f.timed) |*t| t.apply(&facts_);
        return facts_;
    }

    /// Kept row `i`'s side buffer (forward.Mark): its part of the window snapshots, free while a prompt fills, or null.
    fn sideBuffer(c: *const cache.Caches, i: usize) ?u64 {
        const at = i * std.mem.alignForward(usize, c.layout.restBytes(), 256);
        return if (at + c.layout.restBytes() <= c.window.len) c.window.base() + at else null;
    }

    fn free(f: *Fx, l: *Lane) void {
        if (f.draft_stream) |ds| ds.synchronize() catch {};
        if (f.e.ple_pipe) |p| p.invalidate();
        f.e.stream.synchronize() catch {};
        f.e.unlease(l.caches);
        if (l.head) |*h| h.deinit(f.gpa);
        if (l.vision) |*v| v.deinit();
        l.streams.free();
        if (l.first_row) |row| f.gpa.free(row);
        f.gpa.destroy(l);
    }

    pub fn of(ptr: *anyopaque) *Fx {
        const f: *Fx = @ptrCast(@alignCast(ptr));
        if (bound != f.e) {
            f.e.ctx.makeCurrent() catch |err| std.log.err("hipSetDevice on the lane thread: {s}", .{@errorName(err)});
            bound = f.e;
        }
        return f;
    }

    fn take(f: *Fx, token: u32) u64 {
        const at = f.next;
        f.drawn[at % ring] = token;
        f.next += 1;
        return at;
    }

    pub fn sampling(s: *const lanes.Stream) ?lanes.Sampling {
        return s.sampling;
    }

    /// The pending window's first `rows` rows kept; the other ranks keep the same.
    pub fn mark(f: *Fx, lane: *Lane, rows: usize) !void {
        const p = lane.pending orelse return;
        if (f.link != null) try f.send(&.{ @backingInt(worker.Op.keep), lane.id, @intCast(rows), @intCast(p.rows) });
        try f.e.keepWindow(&lane.caches, p.tokens[0..p.rows], rows);
        lane.pending = null;
    }

    /// Whether a stream other than `mine` is past its prompt: a prompt's chunks then hold its rounds back.
    fn decoding(f: *const Fx, mine: *const Lane) bool {
        var it = f.lanes.valueIterator();
        while (it.next()) |l| if (l.* != mine and l.*.fill == null) return true;
        return false;
    }

    fn prefillFn(ptr: *anyopaque, s: *lanes.Stream) anyerror!void {
        while (!try prefillStepFn(ptr, s, 0)) {} // whole prompts: the 512-row cap would cut where this driver never does
    }

    /// Whether a stream other than `s` holds cache slot `slot`.
    fn slotBusy(f: *const Fx, slot: u32, s: *const lanes.Stream) bool {
        var it = f.lanes.iterator();
        while (it.next()) |kv| if (kv.key_ptr.* != s and kv.value_ptr.*.caches.id == slot) return true;
        return false;
    }

    pub fn begin(f: *Fx, s: *lanes.Stream) !*Lane {
        const prompt = s.prompt();
        const total = prompt.len + s.max_new + cache.max_window + 1;
        if (prompt.len == 0 or total > f.e.o.capacity) return error.PromptTooLong;
        for (prompt) |t| if (t >= f.e.cfg.vocab) return error.InvalidToken; // before the other ranks hear the prompt
        const gop = try f.lanes.getOrPut(f.gpa, s);
        if (gop.found_existing) f.free(gop.value_ptr.*);
        errdefer f.lanes.removeByPtr(gop.key_ptr);
        const e = f.e;
        const m = &e.weights.model;
        var slot: u32 = 0;
        while (f.slotBusy(slot, gop.key_ptr.*)) slot += 1;
        // Start chunk 0's host n-gram gather before cache lease/zeroing so it overlaps lease + embed + layer 0.
        if (f.store == null and f.lanes.count() <= 1) if (e.ple_pipe) |pipe| {
            const n0 = pipe.firstRows(prompt.len, e.o.chunk);
            if (n0 > 0) pipe.prefetch(slot, 0, .{ e.eos, e.eos }, prompt[0..n0]) catch {};
        };
        const caches = try e.lease(slot);
        errdefer e.unlease(caches);
        if (caches.paged) |pg| try pg.admit(total, prompt.len); // LaneMemory: the request waits for pages
        // a stream that never drafts (or uses an external drafter) keeps no MTP head
        const drafts = s.drafts and f.drafts > 0 and m.taps.n == 0;
        var head: ?cache.Caches = if (m.mtp) |*h| (if (drafts) try head_mod.cachesPolicy(f.gpa, &e.driver, h, total, e.act, e.eos, e.o.policy) else null) else null;
        errdefer if (head) |*h| h.deinit(f.gpa);
        // TF_R1_VCACHE=1 (0023 port): image streams resume the prompt cache, and their vision request is built after
        // the resume point is known. Any other value keeps the base order: request first, prompt cache for text only.
        const prefix = vision.vcacheMode() == .prefix;
        if (prefix and s.images.len > 0 and e.vision == null) return error.VisionDisabled;
        var vreq: ?vision.Request = if (s.images.len > 0 and !prefix) try vision.Request.initCancelable(e.vision orelse return error.VisionDisabled, s.images, prompt, s.cancel_check) else null;
        errdefer if (vreq) |*v| v.deinit();
        var streams = try hip.DeviceBuffer.alloc(&e.driver, cache.max_window * m.dims.wide() * m.act.size());
        errdefer streams.free();
        const lane = try f.gpa.create(Lane);
        lane.* = .{ .caches = caches, .head = head, .streams = streams, .fill = .{ .at = 0 }, .id = f.next_id, .vision = vreq };
        f.next_id += 1;
        gop.value_ptr.* = lane;
        if (f.link != null) try f.send(&.{ @backingInt(worker.Op.begin), lane.id, slot });
        const fill = &lane.fill.?;
        if (prefix) {
            states.begin(f, s, lane, prompt, fill);
            if (s.images.len > 0) lane.vision = try vision.Request.initCancelableFrom(e.vision.?, s.images, prompt, fill.at, s.cancel_check);
        } else if (s.images.len == 0) {
            if (f.store) |*st| {
                var arena: std.heap.ArenaAllocator = .init(f.gpa);
                defer arena.deinit();
                const previous_salt = st.salt;
                st.salt = s.cache_salt;
                defer st.salt = previous_salt;
                fill.kept0 = st.counts.kept;
                const plan = st.begin(arena.allocator(), if (s.key.len != 0) s.key else prompt, s.history_len, s.shared_prefixes, &.{}, lane, &.{}) catch pc.Plan{};
                fill.at = plan.from;
                fill.from = plan.from;
                fill.count = @min(plan.marks.len, fill.stops.len);
                for (plan.marks[0..fill.count], 0..) |mk, i| fill.stops[i] = mk;
            }
        }
        // Disk/mmap fallback: when prompt cache ran, start prefetching the first uncached chunk before layer 0.
        if (f.store != null and fill.at < prompt.len) if (e.ple_pipe) |pipe| {
            const n0 = pipe.firstRows(prompt.len - fill.at, e.o.chunk);
            if (n0 > 0) pipe.prefetch(lane.caches.id, fill.at, lane.caches.history, prompt[fill.at..][0..n0]) catch {};
        };
        s.cached = @intCast(fill.at);
        lane.tapped_from = fill.at;
        return lane;
    }

    /// One prompt chunk on the 64-row grid; the head absorbs its rows; the last draws the first token. `_: u32`.
    fn prefillStepFn(ptr: *anyopaque, s: *lanes.Stream, _: u32) anyerror!bool {
        const f = of(ptr);
        states.settle(f);
        if (s.isCancelled()) return error.Cancelled;
        const lane = if (f.lanes.get(s)) |l| (if (l.fill != null) l else try f.begin(s)) else try f.begin(s);
        const e = f.e;
        const m = &e.weights.model;
        const prompt = s.prompt();
        const fill = &lane.fill.?;
        const at = fill.at;
        const stop: usize = if (fill.next < fill.count) fill.stops[fill.next] else prompt.len;
        // the idle chunk alone, the shorter one while other streams decode between chunks (both on the 64-row grid)
        const chunk: usize = if (f.decoding(lane)) @min(e.o.policy.fill_rows, e.o.chunk) else if (e.ple_pipe != null and at == fill.from) e.ple_pipe.?.firstRows(prompt.len - at, e.o.chunk) else e.o.chunk;
        var to = @min(stop, at + chunk);
        // the chunk goes on through each kept row its side buffers hold, writing the row's state aside (the same bytes)
        var marks: [cache.max_window]forward.Mark = undefined;
        var held: [cache.max_window]Marked = undefined;
        var n_marks: usize = 0;
        var taken = fill.next; // the stops the chunk's marks take, a duplicate's too
        if (to == stop and stop > at and stop < prompt.len and f.link == null and f.store != null) {
            const end = @min(prompt.len, at + chunk);
            var j = fill.next;
            while (j < fill.count and fill.stops[j] < end and n_marks < marks.len) : (j += 1) {
                const row = fill.stops[j];
                if (n_marks > 0 and row <= held[n_marks - 1].at) continue; // a duplicate: kept once
                const side = sideBuffer(&lane.caches, n_marks) orelse break;
                marks[n_marks] = .{ .row = row - at, .side = side };
                held[n_marks] = .{ .at = row, .history = ngram.after(lane.caches.history, prompt[at..row]), .side = side };
                n_marks += 1;
            }
            taken = j;
            to = if (j < fill.count and fill.stops[j] < end) fill.stops[j] else end;
        }
        defer f.marked = null; // a failed chunk's too
        const last = to == prompt.len;
        if (f.link != null) {
            f.msg.clearRetainingCapacity();
            try f.msg.appendSlice(f.gpa, &.{ @backingInt(worker.Op.fill), lane.id, @intFromBool(last), @intCast(to - at) });
            try f.msg.appendSlice(f.gpa, prompt[at..to]);
            try f.send(f.msg.items);
        }
        var next_hint: ?forward.Prefetch = null;
        if (!last) {
            const next_stop: usize = if (taken < fill.count) fill.stops[taken] else prompt.len;
            const next_to = @min(next_stop, to + chunk);
            if (next_to > to) next_hint = .{ .stream_id = lane.caches.id, .pos = to, .history = ngram.after(lane.caches.history, prompt[at..to]), .tokens = prompt[to..next_to] };
        }
        const media: ?vision.MediaView = if (lane.vision) |*v| v.view() else null;
        // prompt logprobs score every row: the head reads them all
        const mix_mode: forward.MixMode = if (s.prompt_logprobs != null) .all else if (last) .last_row else .none;
        const out = try e.promptMarkedWithPrefetch(&lane.caches, prompt[at..to], marks[0..n_marks], next_hint, media, mix_mode);
        const rows = to - at;
        // each row with a next prompt token scores it (one rank: the head's logits are gathered on every rank)
        if (s.prompt_logprobs) |k| {
            if (f.link != null) return error.PromptLogprobsOneRank;
            const n = if (last) rows - 1 else rows;
            try logrows.promptRows(e, out.mixed, prompt[at + 1 ..][0..n], k, f.gpa, &s.prompt_rows);
        }
        if (lane.head) |*hc| {
            if (draft_batch.headIdle(f)) {
                lane.head_stale = true;
            } else if (!lane.head_stale) {
                // the head's keys for every prompt row with a next token (the last waits for the first draw)
                const n = if (last) rows - 1 else rows;
                if (n > 0) {
                    try head_mod.runPrompt(e.ops(&e.arena), m, &e.host, hc, prompt[at + 1 ..][0..n], at, media, out, 0, f.ones);
                }
            }
        }
        fill.at = to;
        s.fill_at.store(@intCast(to), .monotonic);
        fill.next = taken;
        const live = fill.next < fill.count and to == fill.stops[fill.next];
        if (live) fill.next += 1;
        f.keeps = .{ .lane = lane, .s = s, .marks = held, .n = n_marks, .live = if (live) to else null, .last = last, .from = fill.from, .kept0 = fill.kept0 };
        if (!last or f.link != null) states.settle(f); // the other ranks take each keep in step order
        if (!last and s.settle_step) try e.stream.synchronize(); // the host bills this step to decoders: end it on the device
        if (!last) return false;
        if (!lane.head_stale) try out.copyRow(m.dims, lane.streams, rows - 1, e.stream.handle);
        try f.signalDraftReady();
        const whole = s.grammar != null or s.logprobs != null;
        if (whole and lane.first_row == null) lane.first_row = try f.gpa.alloc(u16, e.cfg.vocab);
        const o = e.ops(&e.arena);
        const final = if (mix_mode == .all) forward.at(out.mixed, (rows - 1) * m.dims.hidden) else out.mixed;
        const logits = try e.logits(o, final, 1);
        var token: [1]u32 = undefined;
        try e.drawer.draw(
            o,
            e.stream,
            logits,
            &.{.{
                .sampling = sampling(s),
                .position = prompt.len,
                .keep = if (s.grammar != null) lane.first_row else null,
            }},
            &token,
            false,
        );
        e.markHostSynced();
        _ = f.take(token[0]);
        lane.first_token = token[0];
        if (s.logprobs != null) try logrows.download(e, logits, 0, lane.first_row.?);
        lane.fill = null;
        return true;
    }

    /// The prompt's last row as a logprob row for its first token.
    fn firstRowFn(ptr: *anyopaque, s: *lanes.Stream) anyerror!lanes.LogprobRow {
        const f = of(ptr);
        const lane = f.lanes.get(s) orelse return error.UnknownStream;
        const row = lane.first_row orelse return error.NoFirstRow;
        return logrows.rowOf(row, logrows.dtypeOf(f.e), lane.first_token, s.logprobs orelse 0);
    }

    fn firstFn(ptr: *anyopaque, s: *lanes.Stream, position: u64) anyerror!u64 {
        const f = of(ptr);
        if (position != s.prompt_len) return error.PositionMismatch;
        return f.take((f.lanes.get(s) orelse return error.UnknownStream).first_token); // a pass's streams' each own
    }

    fn firstMaskedFn(ptr: *anyopaque, s: *lanes.Stream, position: u64, bits: []const u32) anyerror!u64 {
        const f = of(ptr);
        if (position != s.prompt_len) return error.PositionMismatch;
        const lane = f.lanes.get(s) orelse return error.UnknownStream;
        const kept = lane.first_row orelse return error.StructuresUnsupported;
        const row = try f.gpa.dupe(u16, kept);
        defer f.gpa.free(row);
        return f.take(try f.e.drawer.drawHost(row, .{ .sampling = sampling(s), .position = position, .mask = bits }));
    }

    fn heldTokensFn(ptr: *anyopaque, s: *lanes.Stream, out: []u32) anyerror!void {
        const lane = of(ptr).lanes.get(s) orelse return error.UnknownStream;
        if (out.len > lane.held_n) return error.NoHeldDrafts;
        @memcpy(out, lane.held[0..out.len]);
    }

    fn queueFn(_: *anyopaque, _: *lanes.Stream, _: be.Feed, _: u64) anyerror!u64 {
        return error.NotPipelined;
    }

    fn readFn(ptr: *anyopaque, handle: u64) anyerror!u32 {
        const f = of(ptr);
        if (handle >= f.next or f.next - handle > ring) return error.NoSuchToken;
        return f.drawn[handle % ring];
    }

    /// Every window in one forward, each from its stream's kept length; every row drawn at its position.
    fn verifyFn(ptr: *anyopaque, windows: []const be.Window, out: []be.Verified) anyerror!void {
        const f = of(ptr);
        states.settle(f);
        const e = f.e;
        const m = &e.weights.model;
        if (windows.len > forward.max_segs) return error.WindowTooWide;
        var tokens: [forward.max_segs][cache.max_window]u32 = undefined;
        var segs: [forward.max_segs]forward.Seg = undefined;
        var total: usize = 0;
        if (f.link != null) {
            f.msg.clearRetainingCapacity();
            try f.msg.appendSlice(f.gpa, &.{ @backingInt(worker.Op.verify), @intCast(windows.len), 0 });
        }
        for (windows, 0..) |w, i| {
            if (w.parents != null) return error.TreesNotBuilt;
            const lane = f.lanes.get(w.stream) orelse return error.UnknownStream;
            if (lane.pending) |p| try f.mark(lane, p.rows);
            const n = w.rows();
            if (n > cache.max_window) return error.WindowTooWide;
            if (w.held > lane.held_n or (w.held > 0 and w.tokens.len > 0)) return error.NoHeldDrafts;
            tokens[i][0] = w.pending;
            if (w.held > 0) @memcpy(tokens[i][1..n], lane.held[0..w.held]) else @memcpy(tokens[i][1..n], w.tokens);
            const len = lane.caches.len;
            for (w.positions, 0..) |p, r| if (p != len + 1 + r) return error.PositionMismatch;
            const media = if (lane.vision) |*v| v.view() else null;
            segs[i] = .{ .c = &lane.caches, .tokens = tokens[i][0..n], .pos = len, .media = media };
            total += n;
            if (f.link != null) {
                try f.msg.appendSlice(f.gpa, &.{ lane.id, @intCast(n) });
                try f.msg.appendSlice(f.gpa, tokens[i][0..n]);
            }
        }
        var reqs: [forward.max_segs * cache.max_window]draw.Request = undefined;
        var drawn: [forward.max_segs * cache.max_window]u32 = undefined;
        var off: usize = 0;
        for (windows) |w| {
            const n = w.rows();
            const words = if (w.masks.len > 0) w.masks.len / n else 0;
            for (w.positions, 0..) |p, r| reqs[off + r] = .{ .sampling = sampling(w.stream), .position = p, .mask = w.masks[r * words ..][0..words] };
            off += n;
        }
        if (total > e.drawer.rows) return error.WindowTooWide;
        @import("head_screen.zig").stageK(e, reqs[0..total]);
        const pick = try e.choose(segs[0..windows.len]);
        if (f.link != null) {
            f.msg.items[2] = @backingInt(pick);
            try f.send(f.msg.items);
        }
        const done = try e.round(segs[0..windows.len], pick);
        const fw = done.out;
        if (m.mtp != null and f.drafts > 0 and m.taps.n == 0) try draft_batch.copyStreams(f, windows, fw.streams.ptr);
        const o = e.ops(&e.arena);
        var argmax_copied = m.tp == null and total <= e.drawer.rows;
        const logits = try @import("head_screen.zig").resolveFull(e, o, fw.mixed, done.logits, reqs[0..total], out, &argmax_copied);
        try e.drawer.drawReady(o, e.stream, logits, reqs[0..total], drawn[0..total], argmax_copied);
        e.markHostSynced();
        const skip_taps = m.taps.n > 0 and !@import("taps.zig").capturePass(&m.taps, windows.len, total, true);
        off = 0;
        for (windows, out, 0..) |w, *v, i| {
            const n = w.rows();
            const lane = f.lanes.get(w.stream).?;
            if (skip_taps) lane.tapped_from = lane.caches.len + n;
            @memcpy(v.sampled[0..n], drawn[off..][0..n]);
            if (v.rows.len > 0) try logrows.windowRows(f.e, logits, off, v.sampled[0..n], w.stream.logprobs orelse 0, f.gpa, v.rows);
            @memcpy(v.drafts, if (w.held > 0) lane.held[0..w.held] else w.tokens);
            lane.held_n = 0;
            lane.pending = .{ .tokens = tokens[i], .rows = n };
            off += n;
        }
    }

    fn keepFn(ptr: *anyopaque, windows: []const be.Window, paths: []const []const u32) anyerror!void {
        const f = of(ptr);
        states.settle(f);
        if (windows.len > forward.max_segs) return error.WindowTooWide;
        var items: [forward.max_segs]engine_mod.KeepItem = undefined;
        var kept_lanes: [forward.max_segs]*Lane = undefined;
        var n: usize = 0;
        for (windows, paths) |w, path| {
            const lane = f.lanes.get(w.stream) orelse return error.UnknownStream;
            for (path, 0..) |r, j| if (r != j) return error.TreesNotBuilt;
            const p = &(lane.pending orelse continue);
            if (f.link != null) try f.send(&.{ @backingInt(worker.Op.keep), lane.id, @intCast(path.len), @intCast(p.rows) });
            items[n] = .{ .caches = &lane.caches, .tokens = p.tokens[0..p.rows], .kept = path.len };
            kept_lanes[n] = lane;
            n += 1;
        }
        if (n > 0) try f.e.keepWindows(items[0..n]);
        for (kept_lanes[0..n]) |lane| lane.pending = null;
    }

    /// The head absorbs each stream's kept rows (residual streams and the token after each), then chains its drafts.
    fn draftFn(ptr: *anyopaque, requests: []const be.DraftRequest) anyerror!void {
        const f = of(ptr);
        states.settle(f);
        try draft_batch.draft(f, requests);
    }

    fn heldFn(ptr: *anyopaque, s: *lanes.Stream, _: std.mem.Allocator) anyerror!?lanes.stream.Held {
        const lane = of(ptr).lanes.get(s) orelse return error.UnknownStream;
        return .{ .count = @intCast(lane.held_n) };
    }

    fn releaseFn(ptr: *anyopaque, s: *lanes.Stream) void {
        const f = of(ptr);
        states.settle(f);
        const kv = f.lanes.fetchRemove(s) orelse return;
        if (f.link != null) f.send(&.{ @backingInt(worker.Op.release), kv.value.id }) catch {};
        f.free(kv.value);
    }
};
