//! Muse Glimmer 1.5 on HIP over the shared lane core: prompt chunks, shared verify rounds and the GPU drawer.
const std = @import("std");
const lanes = @import("lanes");
const serve = @import("hip_serve");
const eng = @import("engine.zig");

const Engine = eng.Engine;
const glue = serve.backend;
const be = lanes.backend;

pub const Lane = struct {
    slot: usize,
    len: usize = 0,
    id: u32 = 0,
    fill: ?glue.Fill = null,
    pending: ?glue.Pending = null,
    first_row: ?[]u16 = null,
    held: [0]u32 = .{},
    held_n: usize = 0,
};

pub const Hip = struct {
    gpa: std.mem.Allocator,
    e: *Engine,
    streams: glue.Streams(Lane),
    tp: serve.protocol.Sender,
    /// Which cache slots a stream holds.
    taken: []bool,
    max_shared: usize = 0,
    const Shared = glue.Backend(Hip);
    pub const backend = Shared.backend;

    pub fn init(a: std.mem.Allocator, e: *Engine) !*Hip {
        const h = try a.create(Hip);
        errdefer a.destroy(h);
        const taken = try a.alloc(bool, e.caches.len);
        @memset(taken, false);
        h.* = .{ .gpa = a, .e = e, .streams = .init(a), .tp = .{ .gpa = a }, .taken = taken };
        return h;
    }

    pub fn deinit(h: *Hip) void {
        var it = h.streams.map.valueIterator();
        while (it.next()) |lane| h.release(lane.*);
        h.streams.deinit();
        h.tp.deinit();
        h.gpa.free(h.taken);
        h.gpa.destroy(h);
    }

    pub fn facts(h: *const Hip) lanes.Model {
        return .{ .exact_width = eng.round_rows, .hidden_rows = true, .batch_rows = eng.round_rows, .max_streams = @intCast(h.e.caches.len), .mtp = false, .speculate = false, .drafts = 0 };
    }

    pub fn drawer(h: *Hip) *serve.draw.Drawer {
        return &h.e.drawer;
    }

    pub fn release(h: *Hip, lane: *Lane) void {
        h.taken[lane.slot] = false;
        if (lane.first_row) |row| h.gpa.free(row);
        h.gpa.destroy(lane);
    }

    pub fn begin(h: *Hip, s: *lanes.Stream) !*Lane {
        const ids = s.prompt();
        if (ids.len == 0 or ids.len > h.e.window or s.max_new > h.e.window - ids.len) return error.PromptTooLong;
        if (s.images.len > 0) return error.ImagesUnsupported;
        const slot = std.mem.indexOfScalar(bool, h.taken, false) orelse return error.NoFreeLane;
        const lane = try h.gpa.create(Lane);
        errdefer h.gpa.destroy(lane);
        s.cached = 0;
        lane.* = .{ .slot = slot, .fill = glue.Fill.init(0, &.{}) };
        lane.id = try h.streams.idOf(s);
        errdefer _ = h.streams.ids.remove(s);
        try h.streams.map.put(h.gpa, s, lane);
        h.taken[slot] = true;
        return lane;
    }

    /// A chunk reaches at most the engine's chunk rows past `at`.
    pub fn reach(h: *Hip, _: *Lane, at: usize, limit: usize) !usize {
        return @min(limit, at + h.e.chunk);
    }

    pub fn cancelOf(_: *Hip, s: *lanes.Stream) *lanes.Stream {
        return s;
    }

    /// A prompt chunk short of the end: its K/V written, no logits.
    pub fn advance(h: *Hip, lane: *Lane, prompt: []const u32, from: usize, to: usize, cancel: *lanes.Stream) !void {
        if (cancel.isCancelled()) return error.Cancelled;
        if (from != lane.len or to <= from) return error.UnplannedPromptCut;
        _ = try h.e.forward(&.{.{ .slot = lane.slot, .tokens = prompt[from..to], .p0 = from }}, true, 0);
        lane.len = to;
    }

    pub fn keepCut(_: *Hip, _: *Lane, _: []const u32, _: usize) !void {
        return error.PromptCacheUnsupported;
    }

    /// The prompt's last chunk, then the first token drawn from its last row.
    pub fn finish(h: *Hip, lane: *Lane, prompt: []const u32, from: usize, request: serve.draw.Request, cancel: *lanes.Stream) !u32 {
        if (cancel.isCancelled()) return error.Cancelled;
        if (from != lane.len or from >= prompt.len) return error.UnplannedPromptCut;
        var at = from;
        while (prompt.len - at > h.e.chunk) : (at += h.e.chunk) {
            _ = try h.e.forward(&.{.{ .slot = lane.slot, .tokens = prompt[at .. at + h.e.chunk], .p0 = at }}, true, 0);
        }
        const logits = (try h.e.forward(&.{.{ .slot = lane.slot, .tokens = prompt[at..], .p0 = at }}, true, 1)).?;
        lane.len = prompt.len;
        var token: [1]u32 = undefined;
        h.e.arena.reset();
        try h.e.drawer.draw(h.e.drawOps(), h.e.stream, .{ .ptr = logits, .kind = .bf16 }, &.{request}, &token, false);
        return token[0];
    }

    pub fn keepRows(_: *Hip, lane: *Lane, rows: usize) !void {
        const pending = lane.pending orelse return error.NoPendingRows;
        if (rows > pending.rows) return error.Invalid;
        lane.len += rows;
        lane.pending = null;
    }

    pub fn flush(_: *Hip) !void {}

    pub fn draft(h: *Hip, requests: []const be.DraftRequest) !void {
        for (requests) |r| {
            if (r.depth != 0) return error.NoDraftHead;
            try glue.keepFor(h, try h.streams.get(r.stream), r);
        }
    }

    pub fn verify(h: *Hip, windows: []const be.Window, out: []be.Verified) !void {
        const most = eng.round_rows;
        if (windows.len == 0 or windows.len > h.e.caches.len or windows.len != out.len) return error.WindowTooWide;
        var segments: [most]eng.Segment = undefined;
        var tokens: [most][most]u32 = undefined;
        var reqs: [most]serve.draw.Request = undefined;
        var drawn: [most]u32 = undefined;
        var total: usize = 0;
        for (windows, out, 0..) |w, result, i| {
            const lane = try h.streams.get(w.stream);
            try glue.settle(h, lane);
            const n = try glue.windowTokens(w, &.{}, lane.len, &tokens[i]);
            if (n > most - total or result.sampled.len != n or result.drafts.len != n - 1 or lane.len + n > h.e.window) return error.WindowTooWide;
            if (w.masks.len != 0 and w.masks.len != n * ((h.e.drawer.vocab + 31) / 32)) return error.Invalid;
            segments[i] = .{ .slot = lane.slot, .tokens = tokens[i][0..n], .p0 = lane.len };
            glue.requests(w, reqs[total..]);
            total += n;
        }
        const logits = (try h.e.forward(segments[0..windows.len], false, total)).?;
        h.e.arena.reset();
        try h.e.drawer.draw(h.e.drawOps(), h.e.stream, .{ .ptr = logits, .kind = .bf16 }, reqs[0..total], drawn[0..total], false);
        if (windows.len > 1 and windows.len > h.max_shared) {
            h.max_shared = windows.len;
            std.log.info("muse_glimmer HIP shared verify: {d} streams, {d} rows", .{ windows.len, total });
        }
        var at: usize = 0;
        for (windows, out) |w, *result| {
            @memcpy(result.sampled, drawn[at..][0..w.rows()]);
            @memcpy(result.drafts, w.tokens);
            (try h.streams.get(w.stream)).pending = .{ .rows = w.rows() };
            at += w.rows();
        }
    }
};
