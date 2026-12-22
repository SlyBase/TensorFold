//! A drafted resume on recorded copies: the pass starts at the cut, and the tap ring holds what the drafter reads.
const std = @import("std");
const hip = @import("hip");
const lanes = @import("lanes");
const serve = @import("hip_serve");
const c = @import("muse_glimmer_config");
const eng = @import("engine.zig");
const kv = @import("kv.zig");
const mdraft = @import("draft.zig");
const Hip = @import("lanes.zig").Hip;

const Copy = struct { dev: u64, host: u64, len: usize };

/// The runtime's copies recorded, none made: device addresses are made up, a layer or a ring to a TiB.
const Recorder = struct {
    var saved: std.ArrayList(Copy) = .empty;
    var restored: std.ArrayList(Copy) = .empty;

    fn out(host: [*]u8, dev: hip.abi.DevicePtr, len: usize, _: hip.abi.Stream) callconv(.c) hip.abi.Result {
        saved.append(std.testing.allocator, .{ .dev = @intFromPtr(dev), .host = @intFromPtr(host), .len = len }) catch return 1;
        return 0;
    }
    fn in(dev: hip.abi.DevicePtr, host: [*]const u8, len: usize, _: hip.abi.Stream) callconv(.c) hip.abi.Result {
        restored.append(std.testing.allocator, .{ .dev = @intFromPtr(dev), .host = @intFromPtr(host), .len = len }) catch return 1;
        return 0;
    }
    fn table(_: hip.abi.DevicePtr, _: [*]const u8, _: usize) callconv(.c) hip.abi.Result {
        return 0;
    }
    fn malloc(ptr: *?*anyopaque, len: usize, _: c_uint) callconv(.c) hip.abi.Result {
        ptr.* = std.c.malloc(len);
        return 0;
    }
    fn free(ptr: ?*anyopaque) callconv(.c) hip.abi.Result {
        std.c.free(ptr);
        return 0;
    }
    fn sync(_: hip.abi.Stream) callconv(.c) hip.abi.Result {
        return 0;
    }
    fn setDevice(_: hip.abi.Device) callconv(.c) hip.abi.Result {
        return 0;
    }

    /// The host byte a copy in `list` pairs with device address `dev`, when one covers `len` bytes there.
    fn hostOf(list: []const Copy, dev: u64, len: usize) ?u64 {
        for (list) |x| if (dev >= x.dev and dev + len <= x.dev + x.len) return x.host + (dev - x.dev);
        return null;
    }
};

test "muse_glimmer hip resume: a drafted resume re-runs no restored row and gets its drafter's taps back" {
    const a = std.testing.allocator;
    defer {
        Recorder.saved.clearAndFree(a);
        Recorder.restored.clearAndFree(a);
    }
    var r: hip.Runtime = undefined;
    r.api.hipMemcpyDtoHAsync = Recorder.out;
    r.api.hipMemcpyHtoDAsync = Recorder.in;
    r.api.hipMemcpyHtoD = Recorder.table;
    r.api.hipHostMalloc = Recorder.malloc;
    r.api.hipHostFree = Recorder.free;
    r.api.hipStreamSynchronize = Recorder.sync;
    r.api.hipSetDevice = Recorder.setDevice;

    const plan = kv.Plan.of(16384, 4096, eng.round_rows, 2, 512);
    const e = try a.create(eng.Engine);
    defer a.destroy(e);
    e.driver = r;
    e.ctx = .{ .r = &e.driver, .device = 0, .handle = null };
    e.stream = .{ .r = &e.driver, .handle = null };
    e.chunk = 4096;
    e.window = 16384;
    e.cache_bytes = 8 << 30;
    e.cache_slots = 0;
    e.kv = .{ .plan = plan, .pools = undefined, .tables = .{ .r = &e.driver, .ptr = @ptrFromInt(1 << 40), .len = plan.tableWords() * 4 }, .owned = try a.alloc(u32, plan.tableWords()), .book = try @import("core").kv_pool.Pool.init(a, plan.pages, kv.fullPageBytes()), .leases = try a.alloc(@import("core").kv_pool.Lease, 2) };
    defer {
        e.kv.book.deinit();
        a.free(e.kv.leases);
        a.free(e.kv.owned);
    }
    @memset(e.kv.leases, .{});
    kv.fillTables(plan, e.kv.owned);
    for (&e.kv.pools, 0..) |*b, li| b.* = .{ .r = &e.driver, .ptr = @ptrFromInt((li + 2) << 40), .len = 1 << 40 };

    var t: mdraft.Taps = undefined;
    t.e = e;
    t.spec = .{ .n = 5, .rows = mdraft.ringRows(eng.round_rows) };
    t.spec.layers[0..5].* = .{ 1, 13, 25, 37, 49 };
    var rings: [2]hip.DeviceBuffer = undefined;
    for (&rings, 0..) |*b, i| b.* = .{ .r = &e.driver, .ptr = @ptrFromInt((i + 100) << 40), .len = 1 << 40 };
    t.rings = &rings;
    e.taps = t.sink();

    const h = try Hip.init(a, e);
    defer h.deinit();
    h.taps = &t;

    const prompt = try a.alloc(u32, 9000);
    defer a.free(prompt);
    @memset(prompt, 7);
    const row = mdraft.rowBytes(5);
    // resumed just past the cut, a turn later and past a whole window; a cut below the window too
    for ([_][2]u32{ .{ 5000, 5001 }, .{ 5000, 5400 }, .{ 5000, 9000 }, .{ 900, 1000 } }) |x| {
        const at, const len = x;
        Recorder.saved.clearRetainingCapacity();
        Recorder.restored.clearRetainingCapacity();
        var first = try lanes.Stream.init(a, .{ .id = "first", .prompt = prompt[0..at], .max_new = 8 });
        defer first.deinit(a);
        const from = try h.begin(&first);
        from.len = at;
        const kept = h.kept();
        const state = try kept.save(kept.ctx, &first, at);
        defer kept.drop(kept.ctx, state);

        var again = try lanes.Stream.init(a, .{ .id = "again", .prompt = prompt[0..len], .max_new = 8, .reuse = .{ .saved = state, .at = at } });
        defer again.deinit(a);
        const into = try h.begin(&again);
        defer {
            h.release(h.streams.forget(&again).?);
            h.release(h.streams.forget(&first).?);
        }
        try std.testing.expectEqual(at, again.cached);
        // a row below the cut would read sliding pages from before the window the state keeps
        try std.testing.expectEqual(@as(usize, at), into.fill.?.at);
        const start = again.rebuilt orelse again.cached;
        const need = (len - 1) -| @as(u32, serve.draft_config.tap_window);
        try std.testing.expectEqual(@min(need, at), start);
        for (start..at) |p| {
            const place = (p % t.spec.rows) * row;
            const was = Recorder.hostOf(Recorder.saved.items, rings[from.slot].base() + place, row) orelse return error.TapNotKept;
            try std.testing.expectEqual(was, Recorder.hostOf(Recorder.restored.items, rings[into.slot].base() + place, row) orelse return error.TapNotRestored);
        }
    }
}
