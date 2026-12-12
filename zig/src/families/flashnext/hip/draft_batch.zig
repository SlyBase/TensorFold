//! The draft head's absorb-and-chain step over a shared round's lanes: serial, or one batched head pass a step.
const std = @import("std");
const hip = @import("hip");
const cache = @import("cache.zig");
const forward = @import("forward.zig");
const head_mod = @import("head.zig");
const lanes_mod = @import("lanes.zig");

const be = @import("lanes").backend;
const Fx = lanes_mod.Fx;
const Lane = lanes_mod.Lane;

/// A stream drafting in a batched call: its lane, head caches, chain depth, packed rows and its current residual row.
const Slot = struct {
    lane: *Lane,
    hc: *cache.Caches,
    depth: usize,
    stop_under: f32,
    tok: [1]u32 = undefined,
    row_at: usize = 0,
    row_n: usize = 0,
    chained: usize = 0,
    chain: u64 = 0,
};

/// Per-stream MTP proposal capacity (0 once high-C plain fallback marked the head stale; uncapped under DFlash2 taps).
pub fn draftCapacity(ptr: *anyopaque, s: *@import("lanes").Stream) u32 {
    const f = Fx.of(ptr);
    if (f.e.weights.model.taps.n > 0) return std.math.maxInt(u32);
    const lane = f.lanes.get(s) orelse return f.drafts;
    return if (lane.head != null and !lane.head_stale) f.drafts else 0;
}

/// Copies residual rows into active MTP head lanes and signals the draft stream; skips stale plain-fallback lanes.
pub fn copyStreams(f: *Fx, windows: []const be.Window, streams_ptr: u64) !void {
    const e = f.e;
    const m = &e.weights.model;
    const row_bytes = m.dims.wide() * m.act.size();
    var off: usize = 0;
    var copied = false;
    for (windows) |w| {
        const lane = f.lanes.get(w.stream).?;
        if (lane.head != null and !lane.head_stale) {
            try hip.raw.copy(lane.streams, 0, streams_ptr + off * row_bytes, w.rows() * row_bytes, e.stream.handle);
            copied = true;
        }
        off += w.rows();
    }
    if (copied) try f.signalDraftReady();
}

/// The head absorbs each stream's kept rows (residual streams and the token after each), then chains its drafts.
pub fn draft(f: *Fx, requests: []const be.DraftRequest) anyerror!void {
    if (requests.len > 1) return batched(f, requests);
    return serial(f, requests);
}

/// Best-effort second HIP stream + compact scratch for overlapping MTP absorb with target commit.
pub fn initDraftStream(f: *Fx, streams: usize) void {
    tryInitDraftStream(f, streams) catch {};
}

fn tryInitDraftStream(f: *Fx, streams: usize) !void {
    const e = f.e;
    const d = &e.driver;
    var ds = try hip.Stream.init(d);
    errdefer ds.deinit();
    var ev = try hip.Event.init(d, false);
    errdefer ev.deinit();
    var staging = try hip.HostBuffer.alloc(d, 4 << 20);
    errdefer staging.free();
    const arena = try hip.Arena.init(d, scratchBytes(e, streams));
    f.draft_stream = ds;
    f.draft_ready = ev;
    f.draft_arena = arena;
    f.draft_host = .{ .gpa = f.gpa, .d = d, .staging = staging, .tables = &e.tables };
}

/// Execution resources for a draft call: dedicated second stream (overlapped with target `keepWindow`), or `e.stream`.
const DraftExec = struct {
    stream: hip.Stream,
    arena: *hip.Arena,
    host: *forward.Host,
    overlapped: bool,

    fn begin(f: *Fx) !DraftExec {
        if (f.draft_stream) |ds| {
            try ds.wait(f.draft_ready.?);
            const h = &f.draft_host.?;
            const a = &f.draft_arena.?;
            h.used = 0;
            a.reset();
            return .{ .stream = ds, .arena = a, .host = h, .overlapped = true };
        }
        try f.e.stream.synchronize();
        f.e.host.used = 0;
        f.e.arena.reset();
        return .{ .stream = f.e.stream, .arena = &f.e.arena, .host = &f.e.host, .overlapped = false };
    }

    fn ops(ex: DraftExec, f: *Fx) hip.ops.Ops {
        return .{ .l = &f.e.lib, .bf16 = f.e.act == .bf16, .stream = ex.stream.handle, .arena = ex.arena };
    }
};

/// Whether the MTP head idles: past the streams it drafts for, a plain round marks it stale and skips its absorb.
pub fn headIdle(f: *const Fx) bool {
    return f.lanes.count() > @import("lanes").shared_drafts.hold_streams_most;
}

/// The serial path: a stream at a time, one head forward and one draw a step.
fn serial(f: *Fx, requests: []const be.DraftRequest) anyerror!void {
    const e = f.e;
    const m = &e.weights.model;
    const row_bytes = m.dims.wide() * m.act.size();
    for (requests) |r| {
        const lane: *Lane = f.lanes.get(r.stream) orelse return error.UnknownStream;
        if (lane.pending) |p| try f.mark(lane, if (r.rows) |kept| kept.len else p.rows);
        lane.held_n = 0;
        if (r.position != lane.caches.len + 1) return error.PositionMismatch;
        if (r.depth == 0 and headIdle(f)) {
            lane.head_stale = true;
            continue;
        }
        const hc = if (lane.head != null and !lane.head_stale) &lane.head.? else continue;
        const token: u32 = if (r.rows != null)
            r.follow[r.follow.len - 1]
        else switch (r.first orelse return error.NoFirstToken) {
            .handle => |at| f.drawn[at % lanes_mod.ring],
            .value => |v| v,
        };
        var follow_buf: [cache.max_window]u32 = undefined;
        const follow: []const u32 = if (r.rows != null) r.follow else blk: {
            follow_buf[0] = token;
            break :blk follow_buf[0..1];
        };
        const start = lane.caches.len - follow.len;
        const ex = try DraftExec.begin(f);
        const o = ex.ops(f);
        const media = if (lane.vision) |*v| v.view() else null;
        const seg = [_]forward.Seg{.{ .c = hc, .tokens = follow, .pos = start, .media = media }};
        var out = try head_mod.run(o, false, m, ex.host, &seg, .{ .ptr = lane.streams.base(), .kind = m.act }, f.ones);
        var mixed = forward.at(out.mixed, (follow.len - 1) * m.dims.hidden);
        var streams = out.streams.ptr + (follow.len - 1) * row_bytes;
        const depth = @min(r.depth, lanes_mod.max_depth);
        // a chain past the first round ends after a draft the head gives under the confidence (--mtp-confidence)
        const stop_under: f32 = if (r.rows != null) @floatCast(e.o.policy.mtp.confidence) else 0.0;
        var d: usize = 0;
        var chained: usize = 0;
        while (d < depth) : (d += 1) {
            var tok: [1]u32 = undefined;
            var prob: [1]f32 = undefined;
            try head_mod.draws(o, m, ex.host, ex.stream, mixed, 1, f.draft_ids, &tok, &prob, false);
            lane.held[d] = tok[0];
            chained = d + 1;
            if (d + 1 == depth or prob[0] < stop_under) break;
            const step = [_]forward.Seg{.{ .c = hc, .tokens = &tok, .pos = lane.caches.len + d, .media = media }};
            out = try head_mod.run(o, false, m, ex.host, &step, .{ .ptr = streams, .kind = m.act }, f.ones);
            mixed = out.mixed;
            streams = out.streams.ptr;
        }
        if (depth == 0 and ex.overlapped) try ex.stream.synchronize();
        lane.held_n = chained;
    }
}

/// The batched path: a packed absorb forward and one draw over every stream, then one head pass a step.
fn batched(f: *Fx, requests: []const be.DraftRequest) anyerror!void {
    const e = f.e;
    const m = &e.weights.model;
    const d = m.dims;
    const row_bytes = d.wide() * m.act.size();
    const hidden_bytes = d.hidden * m.act.size();
    if (requests.len > forward.max_segs) return error.TooManyStreams;
    var slots: [forward.max_segs]Slot = undefined;
    var segs: [forward.max_segs]forward.Seg = undefined;
    var firsts: [forward.max_segs][1]u32 = undefined;
    var any_draft = false;
    for (requests) |r| {
        if (r.depth > 0) any_draft = true;
    }
    const skip_plain = !any_draft and headIdle(f);
    var n: usize = 0;
    var rows: usize = 0;
    for (requests) |r| {
        const lane = f.lanes.get(r.stream) orelse return error.UnknownStream;
        if (lane.pending) |p| try f.mark(lane, if (r.rows) |kept| kept.len else p.rows);
        lane.held_n = 0;
        if (r.position != lane.caches.len + 1) return error.PositionMismatch;
        if (skip_plain) {
            lane.head_stale = true;
            continue;
        }
        const hc = if (lane.head != null and !lane.head_stale) &lane.head.? else continue;
        const token: u32 = if (r.rows != null)
            r.follow[r.follow.len - 1]
        else switch (r.first orelse return error.NoFirstToken) {
            .handle => |at| f.drawn[at % lanes_mod.ring],
            .value => |v| v,
        };
        const follow: []const u32 = if (r.rows != null) r.follow else blk: {
            firsts[n][0] = token;
            break :blk firsts[n][0..1];
        };
        slots[n] = .{
            .lane = lane,
            .hc = hc,
            .depth = @min(r.depth, lanes_mod.max_depth),
            // a chain past the first round ends after a draft the head gives under the confidence (--mtp-confidence)
            .stop_under = if (r.rows != null) @floatCast(e.o.policy.mtp.confidence) else 0.0,
            .row_at = rows,
            .row_n = follow.len,
        };
        const media = if (lane.vision) |*v| v.view() else null;
        segs[n] = .{ .c = hc, .tokens = follow, .pos = lane.caches.len - follow.len, .media = media };
        rows += follow.len;
        n += 1;
    }
    if (n == 0) return;
    const ex = try DraftExec.begin(f);
    const o = ex.ops(f);
    // the kept residual rows of every stream packed one contiguous batch for the head's single forward
    const packed_rows = try ex.arena.take(rows * row_bytes);
    for (slots[0..n]) |*s| {
        try hip.runtime.check(e.driver.api.hipMemcpyDtoDAsync(
            @ptrFromInt(packed_rows + s.row_at * row_bytes),
            @ptrFromInt(s.lane.streams.base()),
            s.row_n * row_bytes,
            ex.stream.handle,
        ));
    }
    const out = try head_mod.run(o, false, m, ex.host, segs[0..n], .{ .ptr = packed_rows, .kind = m.act }, f.ones);
    var active: [forward.max_segs]usize = undefined;
    var active_n: usize = 0;
    for (slots[0..n], 0..) |*s, i| if (s.depth > 0) {
        active[active_n] = i;
        active_n += 1;
    };
    if (active_n == 0) {
        if (ex.overlapped) try ex.stream.synchronize();
        return;
    }
    // each stream chains from its last absorbed row: its mixed row gathered, its residual row's address kept
    const mixed_rows = try ex.arena.take(n * hidden_bytes);
    for (slots[0..n], 0..) |*s, i| {
        try hip.runtime.check(e.driver.api.hipMemcpyDtoDAsync(
            @ptrFromInt(mixed_rows + i * hidden_bytes),
            @ptrFromInt(out.mixed.ptr + (s.row_at + s.row_n - 1) * hidden_bytes),
            hidden_bytes,
            ex.stream.handle,
        ));
        s.chain = out.streams.ptr + (s.row_at + s.row_n - 1) * row_bytes;
    }
    var toks: [forward.max_segs]u32 = undefined;
    var probs: [forward.max_segs]f32 = undefined;
    try head_mod.draws(
        o,
        m,
        ex.host,
        ex.stream,
        .{ .ptr = mixed_rows, .kind = m.act },
        n,
        f.draft_ids,
        toks[0..n],
        probs[0..n],
        true,
    );
    var next: usize = 0;
    for (active[0..active_n]) |si| {
        const s = &slots[si];
        s.lane.held[0] = toks[si];
        s.chained = 1;
        if (1 < s.depth and !(probs[si] < s.stop_under)) {
            active[next] = si;
            next += 1;
        }
    }
    active_n = next;
    var step: usize = 1;
    while (active_n > 0) : (step += 1) {
        const step_rows = try ex.arena.take(active_n * row_bytes);
        var step_segs: [forward.max_segs]forward.Seg = undefined;
        for (active[0..active_n], 0..) |si, a| {
            const s = &slots[si];
            s.tok[0] = s.lane.held[step - 1];
            const media = if (s.lane.vision) |*v| v.view() else null;
            step_segs[a] = .{ .c = s.hc, .tokens = &s.tok, .pos = s.lane.caches.len + step - 1, .media = media };
            try hip.runtime.check(e.driver.api.hipMemcpyDtoDAsync(
                @ptrFromInt(step_rows + a * row_bytes),
                @ptrFromInt(s.chain),
                row_bytes,
                ex.stream.handle,
            ));
        }
        const step_out = try head_mod.run(
            o,
            false,
            m,
            ex.host,
            step_segs[0..active_n],
            .{ .ptr = step_rows, .kind = m.act },
            f.ones,
        );
        try head_mod.draws(
            o,
            m,
            ex.host,
            ex.stream,
            step_out.mixed,
            active_n,
            f.draft_ids,
            toks[0..active_n],
            probs[0..active_n],
            true,
        );
        for (active[0..active_n], 0..) |si, a| slots[si].chain = step_out.streams.ptr + a * row_bytes;
        next = 0;
        for (active[0..active_n], 0..) |si, a| {
            const s = &slots[si];
            s.lane.held[step] = toks[a];
            s.chained = step + 1;
            if (step + 1 < s.depth and !(probs[a] < s.stop_under)) {
                active[next] = si;
                next += 1;
            }
        }
        active_n = next;
    }
    for (slots[0..n]) |*s| s.lane.held_n = s.chained;
}

/// Conservative scratch bound for MTP absorb/draw over `streams * max_window` rows.
pub fn scratchBytes(e: *const @import("engine.zig").Engine, streams: usize) usize {
    const m = &e.weights.model;
    const w = &(m.mtp orelse return 0);
    const rows = draftRows(streams);
    const d = w.dims;
    const logits = rows * w.draft.n * m.act.size();
    const attn = rows * d.heads * 16 * d.head_dim * 4;
    const idx = rows * (e.o.capacity / d.index_ratio + 1) * 4;
    const wide = rows * d.wide() * 8;
    const moe = rows * 9 * (2 * d.hidden + d.hidden) * 4;
    const key_stride = d.index_top * d.index_ratio + d.index_ratio;
    const tier_kv = if (e.o.policy.kv != .device) rows * key_stride * (2 * d.kv_heads * d.head_dim * m.act.size() + 8) else 0;
    return logits + attn + idx + wide + moe + tier_kv + (8 << 20);
}

/// Drafter scratch rows, widened first: @min with the comptime 64 is u7, so 16 streams x 8 wrapped to 0 rows.
fn draftRows(streams: usize) usize {
    const segs: usize = @min(forward.max_segs, @max(streams, 1));
    return segs * cache.max_window;
}

test "draft scratch rows widen past u7 at 16 streams and more" {
    try std.testing.expectEqual(@as(usize, cache.max_window), draftRows(0));
    try std.testing.expectEqual(@as(usize, 15 * cache.max_window), draftRows(15));
    try std.testing.expectEqual(@as(usize, 16 * cache.max_window), draftRows(16));
    try std.testing.expectEqual(@as(usize, forward.max_segs * cache.max_window), draftRows(1000));
}
