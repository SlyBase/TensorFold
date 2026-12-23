//! Muse-Glimmer prefill skip rules (port of PR #11120: Layer-51 post-KV break and overwritten DFlash2 tap skip).
const std = @import("std");

/// Rows of a prefill chunk to write into the DFlash2 tap ring.
pub const TapWindow = struct {
    skip_rows: usize,
    tail_rows: usize,
    start_pos: usize,
};

/// Whether a non-final single-slot prefill chunk can break right after layer `layers - 1` writes K/V cache.
/// Refuses skip whenever final output/logits are needed, or if any DFlash2 tap reads the final layer.
pub fn shouldSkipFinalLayerPostKv(
    done: bool,
    emit_count: usize,
    single_slot: bool,
    layers: usize,
    write_taps: bool,
    taps: []const u32,
    final_output_needed: bool,
) bool {
    if (done or emit_count != 0 or !single_slot or layers == 0 or final_output_needed) return false;
    if (write_taps) {
        const last_layer = layers - 1;
        for (taps) |t| if (t >= last_layer) return false;
    }
    return true;
}

/// Returns the slice of chunk `[at, at + rows)` that survives in a ring of `ring_rows` over `total` prompt rows.
/// Returns null when every row in the chunk would be overwritten by later chunks in the same prefill.
pub fn dflash2PrefillTapWindow(at: usize, rows: usize, total: usize, ring_rows: usize) ?TapWindow {
    if (rows == 0 or ring_rows == 0) return null;
    const end = at + rows;
    const tail_floor = total -| ring_rows;
    if (end <= tail_floor) return null;
    const skip_rows = if (at < tail_floor) @min(rows, tail_floor - at) else 0;
    const tail_rows = rows - skip_rows;
    if (tail_rows == 0) return null;
    return .{ .skip_rows = skip_rows, .tail_rows = tail_rows, .start_pos = at + skip_rows };
}

test "shouldSkipFinalLayerPostKv skips non-final Muse chunk and refuses taps on layer 51" {
    const muse_taps = [_]u32{ 1, 13, 25, 37, 49 };
    try std.testing.expect(shouldSkipFinalLayerPostKv(false, 0, true, 52, true, &muse_taps, false));
    try std.testing.expect(shouldSkipFinalLayerPostKv(false, 0, true, 52, false, &.{}, false));
    try std.testing.expect(!shouldSkipFinalLayerPostKv(true, 0, true, 52, true, &muse_taps, false));
    try std.testing.expect(!shouldSkipFinalLayerPostKv(false, 1, true, 52, true, &muse_taps, false));
    try std.testing.expect(!shouldSkipFinalLayerPostKv(false, 0, false, 52, true, &muse_taps, false));
    try std.testing.expect(!shouldSkipFinalLayerPostKv(false, 0, true, 0, false, &.{}, false));
    try std.testing.expect(!shouldSkipFinalLayerPostKv(false, 0, true, 52, true, &muse_taps, true));
    const bad_taps = [_]u32{ 1, 13, 25, 37, 51 };
    try std.testing.expect(!shouldSkipFinalLayerPostKv(false, 0, true, 52, true, &bad_taps, false));
    try std.testing.expect(shouldSkipFinalLayerPostKv(false, 0, true, 52, false, &bad_taps, false));
}

test "dflash2PrefillTapWindow trims overwritten rows and preserves final ring contents across 12 lengths" {
    const lengths = [_]usize{ 1, 16, 256, 2048, 2064, 2304, 2305, 4096, 4097, 16384, 32768, 131072 };
    const chunks = [_]usize{ 256, 2048, 4096 };
    const rings = [_]usize{ 2304, 4096 };
    for (rings) |ring_rows| {
        var full_ring = try std.testing.allocator.alloc(usize, ring_rows);
        defer std.testing.allocator.free(full_ring);
        var trim_ring = try std.testing.allocator.alloc(usize, ring_rows);
        defer std.testing.allocator.free(trim_ring);
        for (lengths) |total| {
            for (chunks) |chunk| {
                @memset(full_ring, std.math.maxInt(usize));
                @memset(trim_ring, std.math.maxInt(usize));
                var at: usize = 0;
                while (at < total) {
                    const rows = @min(chunk, total - at);
                    for (0..rows) |r| full_ring[(at + r) % ring_rows] = at + r;
                    if (dflash2PrefillTapWindow(at, rows, total, ring_rows)) |tw| {
                        try std.testing.expectEqual(at + tw.skip_rows, tw.start_pos);
                        try std.testing.expectEqual(rows - tw.skip_rows, tw.tail_rows);
                        for (0..tw.tail_rows) |r| trim_ring[(tw.start_pos + r) % ring_rows] = tw.start_pos + r;
                    }
                    at += rows;
                }
                try std.testing.expectEqualSlices(usize, full_ring, trim_ring);
            }
        }
    }
    try std.testing.expect(dflash2PrefillTapWindow(0, 0, 1000, 2304) == null);
    try std.testing.expect(dflash2PrefillTapWindow(0, 256, 10000, 0) == null);
    try std.testing.expect(dflash2PrefillTapWindow(0, 256, 10000, 2304) == null);
    const straddle = dflash2PrefillTapWindow(7500, 256, 10000, 2304).?;
    try std.testing.expectEqual(TapWindow{ .skip_rows = 196, .tail_rows = 60, .start_pos = 7696 }, straddle);
}
