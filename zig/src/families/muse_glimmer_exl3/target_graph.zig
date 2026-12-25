//! Muse-Glimmer single-stream HIP graphs (mirrors flashnext/hip/tail_graph.zig) with row buckets 1,2,4,8,12,16.
const std = @import("std");
const hip = @import("hip");

pub const Phase = enum { verify, keep, head };
pub const Key = struct {
    phase: Phase,
    rows: usize,
    slot: u8 = 0,
    taps: bool = false,
    last_only: bool = false,
    splits: u8 = 1,
    sliding_stage: bool = false,
    tree: bool = false,
    argmax: bool = true,
};
const Graphs = hip.graph_cache.CacheOf(Key, u8, hip.graph_split.Split);

pub const row_buckets = [_]usize{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16 };

/// Whether `rows` hits one of Muse-Glimmer's cached target HIP graph row counts (exact 1..16).
pub fn isGraphRowBucket(rows: usize) bool {
    return rows >= 1 and rows <= 32;
}

/// Sliding-window KV wrap with rows > 1 triggers dynamic k_stage/v_stage + kvCommit: fall back eager.
pub fn hasDynamicStage(window: usize, rows: usize, pos0: usize, sliding_slots: usize) bool {
    return window > 0 and rows > 1 and pos0 + rows > sliding_slots;
}

pub const TargetGraph = struct {
    graphs: Graphs,
    fence: hip.Event,
    host_done: bool = false,
    plan_pending: bool = false,

    pub fn enabled(graphs: bool, world: usize, streams: usize, decline: bool) bool {
        return graphs and world == 1 and streams == 1 and !decline;
    }

    pub fn init(gpa: std.mem.Allocator, r: *const hip.Runtime) !TargetGraph {
        return .{ .graphs = Graphs.init(gpa), .fence = try hip.Event.init(r, false) };
    }

    pub fn deinit(t: *TargetGraph) void {
        t.graphs.deinit();
        t.fence.deinit();
    }

    /// Caller drained the stream before clearing captured executable graphs.
    pub fn clear(t: *TargetGraph) void {
        const gpa = t.graphs.gpa;
        t.graphs.deinit();
        t.graphs = Graphs.init(gpa);
        t.host_done = false;
        t.plan_pending = false;
    }

    /// Previous read downloaded results and synchronized: staging reads finished too.
    pub fn afterRead(t: *TargetGraph) void {
        t.host_done = true;
        t.plan_pending = false;
    }

    pub fn beforeRound(t: *TargetGraph, s: hip.Stream) !void {
        if (!t.host_done) {
            try s.synchronize();
        } else if (t.plan_pending) {
            try t.fence.synchronize();
        }
        t.host_done = false;
        t.plan_pending = false;
    }

    pub fn beforeDraft(t: *TargetGraph, s: hip.Stream) !void {
        if (!t.host_done) try s.synchronize();
        t.host_done = false;
    }

    pub fn kept(t: *TargetGraph, s: hip.Stream) !void {
        t.plan_pending = true;
        t.fence.record(s) catch |err| {
            t.host_done = false;
            return err;
        };
    }

    fn install(t: *TargetGraph, g: hip.graph.Graph, s: hip.Stream) !hip.graph_split.Split {
        var x = try g.instantiate();
        errdefer x.deinit();
        try x.upload(s);
        const pieces = try t.graphs.gpa.alloc(hip.graph_split.Piece, 1);
        pieces[0] = .{ .graph = x };
        return .{ .gpa = t.graphs.gpa, .pieces = pieces, .comm = null };
    }

    /// Replay cached exec graph directly for void bodies (device pos0 updated via pinned H2D node);
    /// capture once per Key, restore host mark and fall back eager on capture failure.
    pub fn submit(t: *TargetGraph, comptime Out: type, key: Key, s: hip.Stream, ctx: anytype, comptime body: fn (@TypeOf(ctx)) anyerror!Out) !Out {
        errdefer t.host_done = false;
        if (key.phase != .keep) t.host_done = false;
        const entry = try t.graphs.find(key);
        if (entry.state == .failed) return body(ctx);
        if (comptime Out == void) {
            if (entry.exec) |split| {
                split.launchOn(s) catch |err| {
                    t.graphs.revoke(entry);
                    return err;
                };
                t.graphs.replayed += 1;
                return;
            }
        }
        hip.graph.beginCapture(s, .thread_local) catch {
            t.graphs.revoke(entry);
            return body(ctx);
        };
        const mark = ctx.save();
        const result = body(ctx);
        var g = hip.graph.endCapture(s) catch {
            ctx.restore(mark);
            t.graphs.revoke(entry);
            return body(ctx);
        };
        defer g.deinit();
        const out = result catch |err| {
            ctx.restore(mark);
            t.graphs.revoke(entry);
            return err;
        };
        if (entry.exec) |split| {
            std.debug.assert(split.pieces.len == 1 and split.pieces[0] == .graph);
            const updated: ?hip.abi.ExecUpdateResult = split.pieces[0].graph.update(g) catch null;
            if (updated != null and updated.? == .success) {
                split.launchOn(s) catch |err| {
                    t.graphs.revoke(entry);
                    return err;
                };
                t.graphs.replayed += 1;
                return out;
            }
        }
        const split = t.install(g, s) catch {
            ctx.restore(mark);
            t.graphs.revoke(entry);
            return body(ctx);
        };
        if (entry.exec) |*old| old.deinit();
        t.graphs.hold(entry, split, 0);
        split.launchOn(s) catch |err| {
            t.graphs.revoke(entry);
            return err;
        };
        return out;
    }
};

const A = hip.abi;
const Mock = struct {
    var capture = false;
    var pending_n: usize = 0;
    var exec_n: usize = 0;
    var updates: usize = 0;
    var launches: usize = 0;
    var full_waits: usize = 0;
    var event_waits: usize = 0;
    var records: usize = 0;
    var begin_fail = false;
    var end_fail = false;
    var refuse_update = false;
    var launch_fail = false;
    fn reset() void {
        capture = false;
        pending_n = 0;
        exec_n = 0;
        updates = 0;
        launches = 0;
        full_waits = 0;
        event_waits = 0;
        records = 0;
        begin_fail = false;
        end_fail = false;
        refuse_update = false;
        launch_fail = false;
    }
    fn begin(_: A.Stream, _: A.CaptureMode) callconv(.c) A.Result {
        if (begin_fail) return 1;
        capture = true;
        pending_n = 0;
        return 0;
    }
    fn end(_: A.Stream, out: *A.Graph) callconv(.c) A.Result {
        capture = false;
        if (end_fail) {
            out.* = null;
            return 1;
        }
        out.* = @ptrFromInt(100 + pending_n);
        return 0;
    }
    fn instantiate(out: *A.GraphExec, _: A.Graph, _: c_ulonglong) callconv(.c) A.Result {
        exec_n += 1;
        out.* = @ptrFromInt(200 + exec_n);
        return 0;
    }
    fn graphUpload(_: A.GraphExec, _: A.Stream) callconv(.c) A.Result {
        return 0;
    }
    fn launch(_: A.GraphExec, _: A.Stream) callconv(.c) A.Result {
        if (launch_fail) return 1;
        launches += 1;
        return 0;
    }
    fn update(_: A.GraphExec, _: A.Graph, _: *A.GraphNode, result: *A.ExecUpdateResult) callconv(.c) A.Result {
        updates += 1;
        result.* = if (refuse_update) .topology_changed else .success;
        return 0;
    }
    fn dropGraph(_: A.Graph) callconv(.c) A.Result {
        return 0;
    }
    fn dropExec(_: A.GraphExec) callconv(.c) A.Result {
        return 0;
    }
    fn event(out: *A.Event, _: c_uint) callconv(.c) A.Result {
        out.* = @ptrFromInt(900);
        return 0;
    }
    fn dropEvent(_: A.Event) callconv(.c) A.Result {
        return 0;
    }
    fn eventRecord(_: A.Event, _: A.Stream) callconv(.c) A.Result {
        records += 1;
        return 0;
    }
    fn fullWait(_: A.Stream) callconv(.c) A.Result {
        full_waits += 1;
        return 0;
    }
    fn eventWait(_: A.Event) callconv(.c) A.Result {
        event_waits += 1;
        return 0;
    }
    fn runtime() hip.Runtime {
        var r: hip.Runtime = undefined;
        r.api.hipStreamBeginCapture = begin;
        r.api.hipStreamEndCapture = end;
        r.api.hipGraphInstantiateWithFlags = instantiate;
        r.api.hipGraphUpload = graphUpload;
        r.api.hipGraphLaunch = launch;
        r.api.hipGraphExecUpdate = update;
        r.api.hipGraphDestroy = dropGraph;
        r.api.hipGraphExecDestroy = dropExec;
        r.api.hipEventCreateWithFlags = event;
        r.api.hipEventDestroy = dropEvent;
        r.api.hipEventRecord = eventRecord;
        r.api.hipStreamSynchronize = fullWait;
        r.api.hipEventSynchronize = eventWait;
        return r;
    }
};

test "TargetGraph admits Muse exact rows 1..16 and checks dynamic sliding stage helper" {
    for (row_buckets) |r| try std.testing.expect(isGraphRowBucket(r));
    for ([_]usize{ 17, 24, 32 }) |r| try std.testing.expect(isGraphRowBucket(r));
    for ([_]usize{ 0, 33, 64 }) |r| try std.testing.expect(!isGraphRowBucket(r));
    try std.testing.expect(!hasDynamicStage(0, 16, 4096, 2048));
    try std.testing.expect(!hasDynamicStage(2047, 1, 4096, 2048));
    try std.testing.expect(!hasDynamicStage(2047, 16, 2032, 2048));
    try std.testing.expect(hasDynamicStage(2047, 16, 2033, 2048));
    try std.testing.expect(TargetGraph.enabled(true, 1, 1, false));
    try std.testing.expect(!TargetGraph.enabled(false, 1, 1, false));
    try std.testing.expect(!TargetGraph.enabled(true, 2, 1, false));
    try std.testing.expect(!TargetGraph.enabled(true, 1, 2, false));
    try std.testing.expect(!TargetGraph.enabled(true, 1, 1, true));
}

test "TargetGraph captures, updates, re-instantiates on topology change, and removes redundant waits" {
    Mock.reset();
    const r = Mock.runtime();
    const s: hip.Stream = .{ .r = &r, .handle = @ptrFromInt(8) };
    var tg = try TargetGraph.init(std.testing.allocator, &r);
    defer tg.deinit();
    const Ctx = struct {
        calls: *usize,
        fail: bool = false,
        pub fn save(c: @This()) usize {
            return c.calls.*;
        }
        pub fn restore(c: @This(), m: usize) void {
            c.calls.* = m;
        }
        fn body(c: @This()) anyerror!u32 {
            c.calls.* += 1;
            if (c.fail) return error.BodyFail;
            return @intCast(c.calls.*);
        }
    };
    var calls: usize = 0;
    var ctx: Ctx = .{ .calls = &calls };
    _ = try tg.submit(u32, .{ .phase = .verify, .rows = 8 }, s, ctx, Ctx.body);
    try std.testing.expectEqual(@as(usize, 1), Mock.exec_n);
    try std.testing.expectEqual(@as(usize, 1), Mock.launches);
    _ = try tg.submit(u32, .{ .phase = .verify, .rows = 8 }, s, ctx, Ctx.body);
    try std.testing.expectEqual(@as(usize, 1), Mock.updates);
    try std.testing.expectEqual(@as(usize, 1), Mock.exec_n);
    try std.testing.expectEqual(@as(usize, 1), tg.graphs.replayed);
    Mock.refuse_update = true;
    _ = try tg.submit(u32, .{ .phase = .verify, .rows = 8 }, s, ctx, Ctx.body);
    try std.testing.expectEqual(@as(usize, 2), Mock.exec_n);
    try tg.beforeRound(s);
    try std.testing.expectEqual(@as(usize, 1), Mock.full_waits);
    tg.afterRead();
    try tg.beforeRound(s);
    try std.testing.expectEqual(@as(usize, 1), Mock.full_waits);
    tg.afterRead();
    try tg.kept(s);
    try tg.beforeRound(s);
    try std.testing.expectEqual(@as(usize, 1), Mock.event_waits);
    // Failed capture restores host state and falls back eager.
    Mock.end_fail = true;
    calls = 0;
    _ = try tg.submit(u32, .{ .phase = .head, .rows = 1 }, s, ctx, Ctx.body);
    try std.testing.expectEqual(@as(usize, 1), calls);
    // Body error restores mark and propagates.
    Mock.end_fail = false;
    ctx.fail = true;
    calls = 0;
    try std.testing.expectError(error.BodyFail, tg.submit(u32, .{ .phase = .verify, .rows = 4 }, s, ctx, Ctx.body));
    try std.testing.expectEqual(@as(usize, 0), calls);
}

test "TargetGraph replays cached void exec without re-capture or update and separates keys" {
    Mock.reset();
    const r = Mock.runtime();
    const s: hip.Stream = .{ .r = &r, .handle = @ptrFromInt(8) };
    var tg = try TargetGraph.init(std.testing.allocator, &r);
    defer tg.deinit();
    const Ctx = struct {
        calls: *usize,
        pub fn save(c: @This()) usize {
            return c.calls.*;
        }
        pub fn restore(c: @This(), m: usize) void {
            c.calls.* = m;
        }
        fn body(c: @This()) anyerror!void {
            c.calls.* += 1;
        }
    };
    var calls: usize = 0;
    const ctx: Ctx = .{ .calls = &calls };
    const k8: Key = .{ .phase = .verify, .rows = 8, .slot = 0, .taps = true, .splits = 1 };
    try tg.submit(void, k8, s, ctx, Ctx.body);
    try std.testing.expectEqual(@as(usize, 1), Mock.exec_n);
    try std.testing.expectEqual(@as(usize, 1), Mock.launches);
    try std.testing.expectEqual(@as(usize, 0), Mock.updates);
    try std.testing.expectEqual(@as(usize, 1), calls);
    // Replays reuse cached exec directly without re-running capture body or exec update.
    try tg.submit(void, k8, s, ctx, Ctx.body);
    try tg.submit(void, k8, s, ctx, Ctx.body);
    try std.testing.expectEqual(@as(usize, 1), Mock.exec_n);
    try std.testing.expectEqual(@as(usize, 0), Mock.updates);
    try std.testing.expectEqual(@as(usize, 3), Mock.launches);
    try std.testing.expectEqual(@as(usize, 2), tg.graphs.replayed);
    try std.testing.expectEqual(@as(usize, 1), calls);
    // Different splits bucket, sliding_stage, or slot captures a separate graph exec.
    const k8_sp: Key = .{ .phase = .verify, .rows = 8, .slot = 0, .taps = true, .splits = 16 };
    try tg.submit(void, k8_sp, s, ctx, Ctx.body);
    try std.testing.expectEqual(@as(usize, 2), Mock.exec_n);
    try std.testing.expectEqual(@as(usize, 2), calls);
    const k8_st: Key = .{ .phase = .verify, .rows = 8, .slot = 0, .taps = true, .splits = 16, .sliding_stage = true };
    try tg.submit(void, k8_st, s, ctx, Ctx.body);
    try std.testing.expectEqual(@as(usize, 3), Mock.exec_n);
    try std.testing.expectEqual(@as(usize, 3), calls);
}
