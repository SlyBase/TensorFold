//! A lone stream's verify windows (1..max_window rows) and MTP head step, timed at load to price draft depth.
const std = @import("std");
const hip = @import("hip");
const lanes = @import("lanes");
const cache = @import("cache.zig");
const facts_mod = @import("facts.zig");
const forward = @import("forward.zig");
const head_mod = @import("head.zig");
const lanes_mod = @import("lanes.zig");

const Cost = lanes.config.Cost;
/// Rounds of each width timed; the fastest counts (the first rounds of a width run eagerly, later ones replay).
const reps = 5;
const shared_reps = 4;
const prompt_len = 64;
const max_shared_slots = 16;
const shared_widths = [_]usize{ 2, 4, 8, 12, 16, 24, 32, 48, 64, 96, 128 };

pub const Costs = struct {
    windows: [cache.max_window]Cost,
    shared: [shared_widths.len + 1]Cost = undefined,
    n_shared: usize = 0,
    head_ms: f64,

    /// The timed costs into the lane core's facts: lone windows, shared multi-stream table, head step, root copies.
    pub fn apply(c: *const Costs, m: *lanes.Model) void {
        m.window_costs = &c.windows;
        m.window_costs_lone = true;
        if (c.n_shared > 0) m.shared_costs = c.shared[0..c.n_shared];
        m.root_copies = true;
        if (m.mtp) m.mtp_step_ms = c.head_ms;
    }
};

/// Windows of every width, shared multi-stream row costs (when streams > 1), and a head step on pooled slots.
pub fn measure(f: *lanes_mod.Fx) !Costs {
    const e = f.e;
    if (!fits(e.o.capacity, e.o.chunk, f.streams)) return error.ContextTooShort;
    var out: Costs = .{ .windows = undefined, .head_ms = 0 };
    var toks: [prompt_len]u32 = undefined;
    for (&toks, 0..) |*t, i| t.* = @intCast(1000 + 7 * i);
    var c = try e.lease(0);
    defer e.unlease(c);
    _ = try e.prompt(&c, &toks);
    try e.stream.synchronize();
    var last: forward.Out = undefined;
    for (&out.windows, 0..) |*w, i| {
        const rows = i + 1;
        var best: f64 = std.math.inf(f64);
        for (0..reps) |_| {
            const segs = [_]forward.Seg{.{ .c = &c, .tokens = toks[0..rows], .pos = c.len }};
            const t0 = nowNs(e.io);
            const done = try e.round(&segs, try e.choose(&segs));
            try e.stream.synchronize();
            best = @min(best, msSince(e.io, t0));
            last = done.out;
            try e.keepWindow(&c, toks[0..rows], 1);
        }
        w.* = .{ .width = @intCast(rows), .ms = best };
    }
    if (f.streams > 1) try measureShared(f, &c, &out);
    if (e.weights.model.taps.n == 0) if (e.weights.model.mtp) |*h| {
        // the last window's first residual row, held outside the arena the head's forwards reuse
        const m = &e.weights.model;
        var row = try hip.DeviceBuffer.alloc(&e.driver, m.dims.wide() * m.act.size());
        defer row.free();
        // the copy and the head's reads finish before the row is freed, on an error too
        errdefer e.stream.synchronize() catch {};
        try hip.raw.copy(row, 0, last.streams.ptr, row.len, e.stream.handle);
        out.head_ms = try headStep(f, h, .{ .ptr = row.base(), .kind = m.act });
    };
    try e.stream.synchronize();
    const w = out.windows;
    std.log.info("flashnext: round ms by rows 1..8: {d:.2} {d:.2} {d:.2} {d:.2} {d:.2} {d:.2} {d:.2} {d:.2}; row 16: {d:.2}; head step {d:.2}", .{
        w[0].ms, w[1].ms, w[2].ms, w[3].ms, w[4].ms, w[5].ms, w[6].ms, w[7].ms, w[cache.max_window - 1].ms, out.head_ms,
    });
    if (out.n_shared > 0) logShared(out.shared[0..out.n_shared]);
    return out;
}

fn isMultiSlot(key: @import("engine.zig").Key) bool {
    return key.count > 1;
}

/// Times multi-stream verify rows across distinct-token slots up to `sharedRows`, freeing extra slots on exit.
fn measureShared(f: *lanes_mod.Fx, slot0: *cache.Caches, out: *Costs) !void {
    const e = f.e;
    const max_rows = facts_mod.sharedRows(cache.max_window, f.streams, e.cfg.format == .exl3);
    const n_slots: usize = @min(f.streams, max_shared_slots);
    var extra: [max_shared_slots - 1]cache.Caches = undefined;
    var leased: usize = 0;
    defer {
        for (extra[0..leased]) |c| e.unlease(c);
        e.stream.synchronize() catch {};
        if (e.anchor) |st| for (1..leased + 1) |s| st.resetSlot(@intCast(s));
        e.graphs.dropWhere(isMultiSlot);
        e.pool.trim(e.gpa, 1);
    }
    var slot_toks: [max_shared_slots][prompt_len]u32 = undefined;
    for (0..n_slots) |s| {
        for (&slot_toks[s], 0..) |*t, i| t.* = @intCast((1000 + 137 * s + 7 * i) % e.cfg.vocab);
    }
    for (1..n_slots) |s| {
        extra[s - 1] = try e.lease(@intCast(s));
        leased += 1;
        _ = try e.prompt(&extra[s - 1], &slot_toks[s]);
    }
    try e.stream.synchronize();
    var ptrs: [max_shared_slots]*cache.Caches = undefined;
    ptrs[0] = slot0;
    for (1..n_slots) |s| ptrs[s] = &extra[s - 1];
    out.shared[0] = .{ .width = 1, .ms = out.windows[0].ms };
    out.n_shared = 1;
    for (shared_widths) |total| {
        if (total > max_rows or total > n_slots * cache.max_window) break;
        // Match real plain/verify stream spreads: 2x1/4x1/8x1 plain, 4x3, 8x2/8x3, and 16x2..16x8.
        const n_segs = if (total <= 8)
            @min(total, n_slots)
        else if (total == 12)
            @min(@as(usize, 4), n_slots)
        else if (total <= 24)
            @min(@as(usize, 8), n_slots)
        else
            @min(@as(usize, 16), n_slots);
        var best: f64 = std.math.inf(f64);
        var segs: [max_shared_slots]forward.Seg = undefined;
        var keeps: [max_shared_slots]@import("engine.zig").KeepItem = undefined;
        for (0..shared_reps) |_| {
            const base = total / n_segs;
            const rem = total % n_segs;
            for (0..n_segs) |s| {
                const r = base + @intFromBool(s < rem);
                segs[s] = .{ .c = ptrs[s], .tokens = slot_toks[s][0..r], .pos = ptrs[s].len };
                keeps[s] = .{ .caches = ptrs[s], .tokens = slot_toks[s][0..r], .kept = 1 };
            }
            const t0 = nowNs(e.io);
            _ = try e.round(segs[0..n_segs], try e.choose(segs[0..n_segs]));
            try e.stream.synchronize();
            best = @min(best, msSince(e.io, t0));
            try e.keepWindows(keeps[0..n_segs]);
        }
        out.shared[out.n_shared] = .{ .width = @intCast(total), .ms = best };
        out.n_shared += 1;
    }
}

fn logShared(costs: []const Cost) void {
    var buf: [256]u8 = undefined;
    var len: usize = 0;
    for (costs) |c| {
        const piece = std.fmt.bufPrint(buf[len..], " {d}:{d:.1}", .{ c.width, c.ms }) catch break;
        len += piece.len;
    }
    std.log.info("flashnext: shared round ms:{s}", .{buf[0..len]});
}

/// One chained head step (its forward over a row and the draw) on a scratch head cache, the fastest of `reps`.
fn headStep(f: *lanes_mod.Fx, h: *const @import("model.zig").Head, streams: hip.ops.Tensor) !f64 {
    const e = f.e;
    const m = &e.weights.model;
    // the serving policy's caches: a tiered KV boot runs the head's sparse layer through its tier
    var hc = try head_mod.cachesPolicy(f.gpa, &e.driver, h, 2 * reps + 8, e.act, e.eos, e.o.policy);
    defer hc.deinit(f.gpa);
    var best: f64 = std.math.inf(f64);
    var tok = [_]u32{1000};
    var drawn: [1]u32 = undefined;
    var prob: [1]f32 = undefined;
    for (0..reps) |i| {
        e.arena.reset();
        e.host.used = 0;
        const o = e.ops(&e.arena);
        const seg = [_]forward.Seg{.{ .c = &hc, .tokens = &tok, .pos = i }};
        const t0 = nowNs(e.io);
        const step = try head_mod.run(o, false, m, &e.host, &seg, streams, f.ones);
        try head_mod.draws(o, m, &e.host, e.stream, step.mixed, 1, f.draft_ids, &drawn, &prob, false);
        best = @min(best, msSince(e.io, t0));
    }
    e.arena.reset();
    e.host.used = 0;
    return best;
}

/// Whether slot 0 holds the prompt and every timed round (lone plus shared when streams > 1).
fn fits(capacity: usize, chunk: usize, streams: usize) bool {
    const shared_keeps: usize = if (streams > 1) shared_widths.len * shared_reps else 0;
    return capacity >= prompt_len + cache.max_window * reps + shared_keeps + cache.max_window and chunk >= prompt_len;
}

fn nowNs(io: std.Io) i96 {
    return std.Io.Timestamp.now(io, .awake).nanoseconds;
}

fn msSince(io: std.Io, t0: i96) f64 {
    return @as(f64, @floatFromInt(nowNs(io) - t0)) / 1e6;
}

test "Flash Next timed costs: a context or chunk too short for the timed rounds is refused before they run" {
    const need = prompt_len + cache.max_window * (reps + 1);
    try std.testing.expect(fits(need, prompt_len, 1));
    try std.testing.expect(!fits(need - 1, prompt_len, 1));
    try std.testing.expect(!fits(4096, prompt_len - 1, 1));
    const need_shared = need + shared_widths.len * shared_reps;
    try std.testing.expect(fits(need_shared, prompt_len, 4));
    try std.testing.expect(!fits(need_shared - 1, prompt_len, 4));
}
