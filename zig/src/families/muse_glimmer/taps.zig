//! Muse-Glimmer BF16 target tap ring for DFlash2 (5 x 6656 x bf16 = 66,560 B/row).
const std = @import("std");
const hip = @import("hip");
const lanes = @import("lanes");
const serve = @import("hip_serve");

pub const max_taps = serve.draft_config.max_layers;
pub const tap_window = serve.draft_config.tap_window;
/// Ring rows >= tap_window + max block (2048 + 16 = 2064); 2304 -> 153.3 MiB for 5*6656*2 B/row.
pub const default_ring_rows: usize = tap_window + 256;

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
    layers: [max_taps]u32 = @splat(0),
    written: usize = 0,
    from: usize = 0,

    pub fn init(
        r: *const hip.Runtime,
        taps: []const u32,
        model_layers: usize,
        hidden: usize,
        ring_rows: usize,
    ) !TapRing {
        if (taps.len == 0 or taps.len > max_taps or hidden == 0 or ring_rows < tap_window + 16)
            return error.UnsupportedTaps;
        var list_buf: [max_taps]u32 = @splat(0);
        for (taps, 0..) |l, i| {
            if (l >= model_layers) return error.UnsupportedTaps;
            if (std.mem.indexOfScalar(u32, list_buf[0..i], l) != null) return error.UnsupportedTaps;
            list_buf[i] = l;
        }
        const bytes = ring_rows * taps.len * hidden * 2;
        var buf = try hip.DeviceBuffer.alloc(r, bytes);
        errdefer buf.free();
        try buf.fill8(0);
        return .{
            .buf = buf,
            .rows = ring_rows,
            .n_taps = taps.len,
            .hidden = hidden,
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

    pub fn reset(t: *TapRing) void {
        t.written = 0;
        t.from = 0;
    }

    pub fn features(t: *const TapRing, req_taps: []const u32, start: u64, count: u32, device: i32) !lanes.backend.Features {
        try checkFeatures(t.list(), req_taps, t.from, t.written, t.rows, start, count);
        return .{
            .buffer = t.base(),
            .offset = start,
            .rows = count,
            .row_bytes = @intCast(t.rowBytes()),
            .space = .device,
            .device = device,
            .dtype = .bf16,
        };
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
