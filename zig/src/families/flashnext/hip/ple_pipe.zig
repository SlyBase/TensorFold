//! Double-buffered async n-gram gather and H2D upload pipeline: overlaps NVMe reads with GPU prefill compute.
const std = @import("std");
const core = @import("core");
const hip = @import("hip");
const tables_mod = @import("tables.zig");
const ngram = @import("ngram.zig");
const ple_pin = @import("ple_pin.zig");

/// Identifies a prefetched prompt chunk so claim verifies the exact stream, position, length and boundary tokens.
pub const Key = struct {
    stream_id: u32 = 0,
    pos: usize = 0,
    rows: usize = 0,
    first: u32 = 0,
    last: u32 = 0,

    pub fn of(stream_id: u32, pos: usize, tokens: []const u32) Key {
        return .{
            .stream_id = stream_id,
            .pos = pos,
            .rows = tokens.len,
            .first = if (tokens.len > 0) tokens[0] else 0,
            .last = if (tokens.len > 0) tokens[tokens.len - 1] else 0,
        };
    }
};

/// A chunk's n-gram row slices on the device once H2D ordering is queued on the compute stream.
pub const View = struct {
    slot: usize,
    local: u64,
    words: u64,
    scales: u64,
    biases: u64,
};

/// Byte layout of `rows` tokens' packed words, scales and biases inside a slot buffer.
pub const Layout = struct {
    words: usize,
    scales: usize,
    biases: usize,
    total: usize,

    pub fn of(rows: usize, wb: usize, sb: usize, bb: usize) Layout {
        const n16 = rows * ngram.heads;
        const w_len = n16 * wb;
        const s_off = std.mem.alignForward(usize, w_len, 16);
        const s_len = n16 * sb;
        const b_off = std.mem.alignForward(usize, s_off + s_len, 16);
        const b_len = n16 * bb;
        const total = std.mem.alignForward(usize, b_off + b_len, 16);
        return .{ .words = 0, .scales = s_off, .biases = b_off, .total = total };
    }
};

const Slot = struct {
    host_buf: hip.HostBuffer = undefined,
    dev_buf: hip.DeviceBuffer = undefined,
    copied: hip.Event = undefined,
    consumed: hip.Event = undefined,
    tokens: []u32 = &.{},
    hashed: [][ngram.heads]u32 = &.{},
    history: [ngram.context]i64 = @splat(0),
    key: Key = .{},
    layout: Layout = .{ .words = 0, .scales = 0, .biases = 0, .total = 0 },
    valid: bool = false,
    uploaded: bool = false,
    consumed_recorded: bool = false,
    err: ?anyerror = null,
};

/// Two pinned host + device PLE staging slots fed by one parked coordinator thread (which fans out over Tables' pool).
pub const Pipe = struct {
    gpa: std.mem.Allocator,
    io: std.Io,
    d: *const hip.Runtime,
    tables: *tables_mod.Tables,
    copy_stream: hip.Stream,
    local_dev: hip.DeviceBuffer,
    max_rows: usize,
    /// Rows an idle fill's first chunk takes at least (0: a full first chunk); see `firstRows`.
    ramp: usize,
    slots: [2]Slot = .{ .{}, .{} },
    next_slot: usize = 0,
    /// Parked coordinator thread; wakes when `go` increments, signals `done` when finished.
    thread: ?std.Thread = null,
    active_slot: usize = 0,
    go: std.atomic.Value(u32) = .init(0),
    done: std.atomic.Value(u32) = .init(0),
    stopping: std.atomic.Value(bool) = .init(false),
    in_flight: bool = false,
    /// The mapped table's longest n-grams' shards being read into free host memory since load, and when that began.
    ahead: core.checkpoint.Ahead = .{},
    ahead_since: i96 = 0,
    ahead_all: bool = false,

    pub fn init(
        gpa: std.mem.Allocator,
        io: std.Io,
        d: *const hip.Runtime,
        t: *tables_mod.Tables,
        max_rows: usize,
        ramp: usize,
    ) !*Pipe {
        const cap = @max(max_rows, 1);
        const p = try gpa.create(Pipe);
        errdefer gpa.destroy(p);
        const slot_bytes = Layout.of(cap, t.wordBytes(), t.tableBytes(), t.biasBytes()).total;
        const copy_stream = try hip.Stream.init(d);
        errdefer {
            var s = copy_stream;
            s.deinit();
        }
        const n16 = cap * ngram.heads;
        const ids = try gpa.alloc(i32, n16);
        defer gpa.free(ids);
        for (ids, 0..) |*v, i| v.* = @intCast(i);
        var local_dev = try hip.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(ids));
        errdefer local_dev.free();
        p.* = .{
            .gpa = gpa,
            .io = io,
            .d = d,
            .tables = t,
            .copy_stream = copy_stream,
            .local_dev = local_dev,
            .max_rows = cap,
            .ramp = ramp,
        };
        var made: usize = 0;
        errdefer for (p.slots[0..made]) |*s| freeSlot(gpa, s);
        for (&p.slots) |*s| {
            s.host_buf = try hip.HostBuffer.alloc(d, slot_bytes);
            errdefer s.host_buf.free();
            s.dev_buf = try hip.DeviceBuffer.alloc(d, slot_bytes);
            errdefer s.dev_buf.free();
            s.copied = try hip.Event.init(d, false);
            errdefer s.copied.deinit();
            s.consumed = try hip.Event.init(d, false);
            errdefer s.consumed.deinit();
            s.tokens = try gpa.alloc(u32, cap);
            errdefer gpa.free(s.tokens);
            s.hashed = try gpa.alloc([ngram.heads]u32, cap);
            made += 1;
        }
        p.thread = std.Thread.spawn(.{}, workerMain, .{p}) catch null;
        return p;
    }

    /// Prefetches tail n-gram shards that fit free host RAM into the page cache off-thread before layer 0 gathers.
    pub fn readAhead(p: *Pipe, ck: *const core.checkpoint.Checkpoint) void {
        const room = ple_pin.hostFree();
        const all_slices = p.tables.rows.tail(p.gpa, 0, room) catch return;
        const all_fit = all_slices.len == p.tables.rows.shards.len * 3 and all_slices.len > 0;
        const slices = if (all_fit) all_slices else blk: {
            p.gpa.free(all_slices);
            const h = &p.tables.hasher;
            const first = (ngram.n - 2) * h.per;
            if (first >= ngram.heads) return;
            break :blk p.tables.rows.tail(p.gpa, @intCast(h.ref.offsets[first]), room) catch return;
        };
        defer p.gpa.free(slices);
        p.ahead_all = all_fit;
        p.ahead_since = std.Io.Timestamp.now(p.io, .awake).nanoseconds;
        p.ahead = ck.prefetchBytes(slices, core.checkpoint.max_readers);
    }

    /// Waits for `readAhead`'s readers, once: the first gather starts with those rows in memory, not beside the read.
    pub fn settleAhead(p: *Pipe) void {
        if (p.ahead.work == null) return;
        const n = p.ahead.join();
        if (p.ahead_all and n > 0) p.tables.workers.resident = true;
        const s = @as(f64, @floatFromInt(std.Io.Timestamp.now(p.io, .awake).nanoseconds - p.ahead_since)) / 1e9;
        std.log.info("n-gram table: {d:.1} GiB of its longest n-grams' rows read into free host memory in {d:.1} s", .{ @as(f64, @floatFromInt(n)) / (1 << 30), s });
    }

    pub fn deinit(p: *Pipe) void {
        _ = p.ahead.join();
        p.waitGather();
        if (p.thread) |th| {
            p.stopping.store(true, .release);
            _ = p.go.fetchAdd(1, .release);
            p.io.futexWake(u32, &p.go.raw, 1);
            th.join();
            p.thread = null;
        }
        p.copy_stream.synchronize() catch {};
        for (&p.slots) |*s| freeSlot(p.gpa, s);
        p.local_dev.free();
        p.copy_stream.deinit();
        p.gpa.destroy(p);
    }

    /// An idle fill's first chunk over `left` rows: its remainder on the 64-row grid, at least `ramp`, adding no chunk.
    pub fn firstRows(p: *const Pipe, left: usize, chunk: usize) usize {
        if (p.ramp == 0) return @min(left, chunk);
        const rem = if (left % chunk == 0) chunk else left % chunk;
        return @min(left, chunk, std.mem.alignForward(usize, @max(rem, p.ramp), 64));
    }

    /// Starts an async host hash+gather for `tokens` into a free slot unless a matching one is already ready/in flight.
    pub fn prefetch(p: *Pipe, stream_id: u32, pos: usize, history: [ngram.context]i64, tokens: []const u32) !void {
        if (tokens.len == 0 or tokens.len > p.max_rows) return;
        const key = Key.of(stream_id, pos, tokens);
        if (p.find(key) != null) return;
        // Pick a slot not currently holding an unconsumed prefetch if possible, else alternate.
        const slot = p.next_slot;
        p.next_slot = 1 - slot;
        try p.startSlot(slot, key, history, tokens);
    }

    /// Ensures `tokens`'s n-gram rows are gathered, uploads on `copy_stream`, and orders `compute_stream`.
    pub fn acquire(
        p: *Pipe,
        stream_id: u32,
        pos: usize,
        history: [ngram.context]i64,
        tokens: []const u32,
        compute_stream: hip.Stream,
    ) !View {
        if (tokens.len == 0 or tokens.len > p.max_rows) return error.StagingTooSmall;
        const key = Key.of(stream_id, pos, tokens);
        const slot = p.find(key) orelse blk: {
            const s = p.next_slot;
            p.next_slot = 1 - s;
            try p.startSlot(s, key, history, tokens);
            break :blk s;
        };
        if (p.in_flight and p.active_slot == slot) p.waitGather();
        const s = &p.slots[slot];
        s.valid = false; // consumed once claimed; a later chunk reuses the slot
        if (s.err) |err| return err;
        if (s.consumed_recorded) try p.copy_stream.wait(s.consumed);
        if (s.layout.total > 0) try hip.runtime.check(p.d.api.hipMemcpyHtoDAsync(
            @ptrFromInt(s.dev_buf.base()),
            s.host_buf.bytes.ptr,
            s.layout.total,
            p.copy_stream.handle,
        ));
        try s.copied.record(p.copy_stream);
        s.uploaded = true;
        try compute_stream.wait(s.copied);
        const base = s.dev_buf.base();
        return .{
            .slot = slot,
            .local = p.local_dev.base(),
            .words = base + s.layout.words,
            .scales = base + s.layout.scales,
            .biases = base + s.layout.biases,
        };
    }

    /// Marks `slot`'s device buffer safe to overwrite once queued kernels up to this point finish on `compute_stream`.
    pub fn markConsumed(p: *Pipe, slot: usize, compute_stream: hip.Stream) !void {
        const s = &p.slots[slot];
        try s.consumed.record(compute_stream);
        s.consumed_recorded = true;
    }

    /// Drops any prefetched slots after waiting for an active gather (e.g., before synchronous decode or release).
    pub fn invalidate(p: *Pipe) void {
        p.waitGather();
        for (&p.slots) |*s| s.valid = false;
    }

    fn find(p: *const Pipe, key: Key) ?usize {
        for (&p.slots, 0..) |*s, i| if (s.valid and std.meta.eql(s.key, key)) return i;
        return null;
    }

    fn startSlot(p: *Pipe, slot: usize, key: Key, history: [ngram.context]i64, tokens: []const u32) !void {
        p.settleAhead();
        p.waitGather();
        const s = &p.slots[slot];
        if (s.uploaded) {
            try s.copied.synchronize();
            s.uploaded = false;
        }
        @memcpy(s.tokens[0..tokens.len], tokens);
        s.history = history;
        s.key = key;
        s.layout = Layout.of(tokens.len, p.tables.wordBytes(), p.tables.tableBytes(), p.tables.biasBytes());
        s.err = null;
        s.valid = true;
        p.active_slot = slot;
        if (p.thread == null) {
            p.thread = std.Thread.spawn(.{}, workerMain, .{p}) catch null;
        }
        if (p.thread != null) {
            p.in_flight = true;
            _ = p.go.fetchAdd(1, .release);
            p.io.futexWake(u32, &p.go.raw, 1);
        } else {
            p.runSlot(slot);
        }
    }

    fn waitGather(p: *Pipe) void {
        if (!p.in_flight) return;
        const target = p.go.load(.acquire);
        while (true) {
            const d = p.done.load(.acquire);
            if (d == target) break;
            p.io.futexWaitUncancelable(u32, &p.done.raw, d);
        }
        p.in_flight = false;
    }

    fn workerMain(p: *Pipe) void {
        var seen: u32 = 0;
        while (true) {
            const now = p.go.load(.acquire);
            if (now == seen) {
                p.io.futexWaitUncancelable(u32, &p.go.raw, seen);
                continue;
            }
            seen = now;
            if (p.stopping.load(.acquire)) return;
            p.runSlot(p.active_slot);
            p.done.store(seen, .release);
            p.io.futexWake(u32, &p.done.raw, 1);
        }
    }

    fn runSlot(p: *Pipe, slot: usize) void {
        const s = &p.slots[slot];
        const rows = s.key.rows;
        const n16 = rows * ngram.heads;
        p.tables.hasher.ids(s.history, s.tokens[0..rows], s.hashed[0..rows]);
        const flat: []const u32 = @as([*]const u32, @ptrCast(s.hashed.ptr))[0..n16];
        const wb = p.tables.wordBytes();
        const sb = p.tables.tableBytes();
        const bb = p.tables.biasBytes();
        const bytes = s.host_buf.bytes;
        p.tables.gather(
            flat,
            bytes[s.layout.words..][0 .. n16 * wb],
            bytes[s.layout.scales..][0 .. n16 * sb],
            bytes[s.layout.biases..][0 .. n16 * bb],
        ) catch |err| {
            s.err = err;
        };
    }
};

fn freeSlot(gpa: std.mem.Allocator, s: *Slot) void {
    gpa.free(s.hashed);
    gpa.free(s.tokens);
    s.consumed.deinit();
    s.copied.deinit();
    s.dev_buf.free();
    s.host_buf.free();
}

test "PLE pipe layout aligns words, scales and biases to 16 bytes" {
    const l = Layout.of(1024, 64, 4, 4);
    try std.testing.expectEqual(@as(usize, 0), l.words);
    try std.testing.expectEqual(@as(usize, 1024 * 16 * 64), l.scales);
    try std.testing.expectEqual(@as(usize, 1024 * 16 * 68), l.biases);
    try std.testing.expectEqual(@as(usize, 1024 * 16 * 72), l.total);
    try std.testing.expectEqual(@as(usize, 0), l.scales % 16);
    try std.testing.expectEqual(@as(usize, 0), l.biases % 16);
    try std.testing.expectEqual(@as(usize, 0), l.total % 16);
    const q = Layout.of(1024, 128, 8, 0);
    try std.testing.expectEqual(@as(usize, 1024 * 16 * 128), q.scales);
    try std.testing.expectEqual(@as(usize, 1024 * 16 * 136), q.total);
    var ramped: Pipe = .{ .gpa = undefined, .io = undefined, .d = undefined, .tables = undefined, .copy_stream = undefined, .local_dev = undefined, .max_rows = 8192, .ramp = 2048 };
    try std.testing.expectEqual(@as(usize, 2048), ramped.firstRows(9174, 8192));
    try std.testing.expectEqual(@as(usize, 5376), ramped.firstRows(38135, 8192));
    try std.testing.expectEqual(@as(usize, 8192), ramped.firstRows(16384, 8192));
    try std.testing.expectEqual(@as(usize, 700), ramped.firstRows(700, 8192));
    try std.testing.expectEqual(@as(usize, 1024), ramped.firstRows(4000, 1024));
    ramped.ramp = 0;
    try std.testing.expectEqual(@as(usize, 8192), ramped.firstRows(9174, 8192));
    const k1 = Key.of(0, 0, &.{ 1, 2, 3 });
    const k2 = Key.of(0, 0, &.{ 1, 2, 4 });
    try std.testing.expect(!std.meta.eql(k1, k2));
}
