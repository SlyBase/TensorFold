//! Muse-Glimmer BF16 target tap ring for DFlash2 (5 x 6656 x bf16 = 66,560 B/row).
const std = @import("std");
const hip = @import("hip");
const lanes = @import("lanes");
const serve = @import("hip_serve");

pub const max_taps = serve.draft_config.max_layers;
pub const max_streams: usize = 16;
pub const tap_window = serve.draft_config.tap_window;
/// Ring rows >= tap_window + max block (2048 + 16 = 2064); 2304 -> 153.3 MiB/stream for 5*6656*2 B/row.
/// x16 streams therefore keep about 2.3 GiB of tap rings (only allocated when a drafter is loaded).
pub const default_ring_rows: usize = tap_window + 256;

/// Validate active stream slot against allocated stream count (1..max_streams).
pub fn checkSlot(streams: usize, slot: usize) !void {
    if (streams == 0 or streams > max_streams) return error.InvalidStreamCount;
    if (slot >= streams) return error.InvalidStreamSlot;
}

/// Byte offset of `slot` inside a multi-stream tap ring buffer.
pub fn slotByteOffset(
    streams: usize,
    slot: usize,
    ring_rows: usize,
    n_taps: usize,
    hidden: usize,
) !usize {
    try checkSlot(streams, slot);
    const row_bytes = try std.math.mul(usize, try std.math.mul(usize, n_taps, hidden), 2);
    const per_slot = try std.math.mul(usize, ring_rows, row_bytes);
    return std.math.mul(usize, slot, per_slot);
}

/// Pure bounds check for `features()`, shared with host unit tests.
pub fn checkFeatures(
    expected_taps: []const u32,
    req_taps: []const u32,
    from: usize,
    written: usize,
    ring_rows: usize,
    start: u64,
    count: u32,
) !void {
    if (!std.mem.eql(u32, req_taps, expected_taps)) return error.TapsMismatch;
    if (count == 0 or start < from) return error.RowsNotHeld;
    const end = start + count;
    if (end > written) return error.RowsNotHeld;
    if (@max(start, end -| tap_window) < written -| ring_rows) return error.RowsNotHeld;
}

pub const TapRing = struct {
    buf: hip.DeviceBuffer,
    rows: usize,
    n_taps: usize,
    hidden: usize,
    streams: usize = 1,
    layers: [max_taps]u32 = @splat(0),
    written: [max_streams]usize = @splat(0),
    from: [max_streams]usize = @splat(0),

    pub fn init(
        r: *const hip.Runtime,
        taps: []const u32,
        model_layers: usize,
        hidden: usize,
        ring_rows: usize,
        streams: usize,
    ) !TapRing {
        try checkSlot(streams, 0);
        if (taps.len == 0 or taps.len > max_taps or hidden == 0 or ring_rows < tap_window + 16)
            return error.UnsupportedTaps;
        var list_buf: [max_taps]u32 = @splat(0);
        for (taps, 0..) |l, i| {
            if (l >= model_layers) return error.UnsupportedTaps;
            if (std.mem.indexOfScalar(u32, list_buf[0..i], l) != null) return error.UnsupportedTaps;
            list_buf[i] = l;
        }
        const row_bytes = try std.math.mul(usize, try std.math.mul(usize, taps.len, hidden), 2);
        const per_slot = try std.math.mul(usize, ring_rows, row_bytes);
        const bytes = try std.math.mul(usize, per_slot, streams);
        var buf = try hip.DeviceBuffer.alloc(r, bytes);
        errdefer buf.free();
        try buf.fill8(0);
        return .{
            .buf = buf,
            .rows = ring_rows,
            .n_taps = taps.len,
            .hidden = hidden,
            .streams = streams,
            .layers = list_buf,
        };
    }

    pub fn deinit(t: *TapRing) void {
        t.buf.free();
        t.* = undefined;
    }

    pub fn base(t: *const TapRing) u64 {
        return t.buf.base();
    }

    pub fn list(t: *const TapRing) []const u32 {
        return t.layers[0..t.n_taps];
    }

    pub fn rowBytes(t: *const TapRing) usize {
        return t.n_taps * t.hidden * 2;
    }

    pub fn slotOf(t: *const TapRing, layer: usize) ?usize {
        for (t.layers[0..t.n_taps], 0..) |l, i| if (l == layer) return i;
        return null;
    }

    pub fn slotBytes(t: *const TapRing) usize {
        return t.rows * t.rowBytes();
    }

    pub fn slotOffset(t: *const TapRing, slot: usize) !usize {
        return slotByteOffset(t.streams, slot, t.rows, t.n_taps, t.hidden);
    }

    pub fn slotBase(t: *const TapRing, slot: usize) !u64 {
        return t.buf.base() + try t.slotOffset(slot);
    }

    pub fn resetSlot(t: *TapRing, slot: usize) !void {
        try checkSlot(t.streams, slot);
        t.written[slot] = 0;
        t.from[slot] = 0;
    }

    pub fn reset(t: *TapRing) void {
        @memset(&t.written, 0);
        @memset(&t.from, 0);
    }

    pub fn noteWrite(t: *TapRing, slot: usize, pos0: usize, count: usize) !void {
        try checkSlot(t.streams, slot);
        if (count == 0) return;
        if (t.written[slot] == 0 or pos0 < t.from[slot]) t.from[slot] = pos0;
        t.written[slot] = pos0 + count;
    }

    pub fn featuresFor(t: *const TapRing, slot: usize, req_taps: []const u32, start: u64, count: u32, device: i32) !lanes.backend.Features {
        const off = try t.slotOffset(slot);
        try checkFeatures(t.list(), req_taps, t.from[slot], t.written[slot], t.rows, start, count);
        return .{
            .buffer = t.buf.base() + off,
            .offset = start,
            .rows = count,
            .row_bytes = @intCast(t.rowBytes()),
            .space = .device,
            .device = device,
            .dtype = .bf16,
        };
    }

    pub fn features(t: *const TapRing, req_taps: []const u32, start: u64, count: u32, device: i32) !lanes.backend.Features {
        return t.featuresFor(0, req_taps, start, count, device);
    }
};

test "TapRing bounds match Muse 5x6656 bf16 geometry and reject overwritten or mismatched requests" {
    const muse_taps = [_]u32{ 1, 13, 25, 37, 49 };
    const row_bytes: usize = 5 * 6656 * 2;
    try std.testing.expectEqual(@as(usize, 66560), row_bytes);
    try std.testing.expectEqual(@as(usize, 153354240), default_ring_rows * row_bytes);
    try checkFeatures(&muse_taps, &muse_taps, 0, 100, default_ring_rows, 0, 99);
    try std.testing.expectError(error.TapsMismatch, checkFeatures(&muse_taps, &.{ 1, 13 }, 0, 100, default_ring_rows, 0, 10));
    try std.testing.expectError(error.RowsNotHeld, checkFeatures(&muse_taps, &muse_taps, 0, 100, default_ring_rows, 0, 0));
    try std.testing.expectError(error.RowsNotHeld, checkFeatures(&muse_taps, &muse_taps, 10, 100, default_ring_rows, 9, 5));
    try std.testing.expectError(error.RowsNotHeld, checkFeatures(&muse_taps, &muse_taps, 0, 100, default_ring_rows, 90, 11));
    try std.testing.expectError(error.RowsNotHeld, checkFeatures(&muse_taps, &muse_taps, 0, 5000, default_ring_rows, 2000, 10));
    try checkFeatures(&muse_taps, &muse_taps, 0, 5000, default_ring_rows, 5000 - default_ring_rows, 16);
}

test "TapRing per-stream slot bounds, offsets, and isolated state for c=1..16" {
    const per_slot = default_ring_rows * 5 * 6656 * 2;
    try std.testing.expectEqual(@as(usize, 16), max_streams);
    try std.testing.expectError(error.InvalidStreamCount, checkSlot(0, 0));
    try std.testing.expectError(error.InvalidStreamCount, checkSlot(max_streams + 1, 0));
    try std.testing.expectError(error.InvalidStreamSlot, checkSlot(1, 1));
    try std.testing.expectError(error.InvalidStreamSlot, checkSlot(16, 16));
    for (0..16) |s| {
        const off = try slotByteOffset(16, s, default_ring_rows, 5, 6656);
        try std.testing.expectEqual(s * per_slot, off);
    }
    try std.testing.expectEqual(@as(usize, 2453667840), 16 * per_slot);
    try std.testing.expectError(error.InvalidStreamSlot, slotByteOffset(16, 16, default_ring_rows, 5, 6656));

    var tr: TapRing = .{
        .buf = undefined,
        .rows = default_ring_rows,
        .n_taps = 5,
        .hidden = 6656,
        .streams = 16,
        .layers = .{ 1, 13, 25, 37, 49, 0, 0, 0 },
    };
    try tr.noteWrite(0, 100, 8);
    try tr.noteWrite(3, 500, 16);
    try std.testing.expectEqual(@as(usize, 100), tr.from[0]);
    try std.testing.expectEqual(@as(usize, 108), tr.written[0]);
    try std.testing.expectEqual(@as(usize, 0), tr.from[1]);
    try std.testing.expectEqual(@as(usize, 0), tr.written[1]);
    try std.testing.expectEqual(@as(usize, 500), tr.from[3]);
    try std.testing.expectEqual(@as(usize, 516), tr.written[3]);
    try tr.resetSlot(0);
    try std.testing.expectEqual(@as(usize, 0), tr.written[0]);
    try std.testing.expectEqual(@as(usize, 516), tr.written[3]);
    try std.testing.expectError(error.InvalidStreamSlot, tr.noteWrite(16, 0, 1));
    try std.testing.expectError(error.InvalidStreamSlot, tr.resetSlot(16));
    tr.reset();
    try std.testing.expectEqual(@as(usize, 0), tr.written[3]);
}
