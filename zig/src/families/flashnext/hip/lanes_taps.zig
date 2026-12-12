//! The lane core's feature calls on Flash Next's HIP lanes: a DFlash2 drafter's tapped rows out of each stream's ring.
const std = @import("std");
const lanes = @import("lanes");
const lanes_mod = @import("lanes.zig");
const taps = @import("taps.zig");

const be = lanes.backend;

fn cast(p: *anyopaque) *lanes_mod.Fx {
    return @ptrCast(@alignCast(p));
}

/// The drafter's layers: the ones the load tapped before any slot was made (each slot's ring came with it).
pub fn prepare(ptr: *anyopaque, list: []const u32) anyerror!void {
    const f = cast(ptr);
    if (!std.mem.eql(u32, list, f.e.weights.model.taps.list())) return error.TapsMismatch;
}

/// Rows [start, start + count) of the stream's ring; a verify's rows count as written until its keep drops them.
pub fn features(ptr: *anyopaque, s: *lanes.Stream, list: []const u32, start: u64, count: u32) anyerror!be.Features {
    const f = cast(ptr);
    const lane = f.lanes.get(s) orelse return error.UnknownStream;
    const written = lane.caches.len + if (lane.pending) |p| p.rows else 0;
    const view: taps.Lane = .{
        .slot = lane.caches.id,
        .ring = lane.caches.tap,
        .from = lane.tapped_from,
        .written = written,
        .decode_from = lane.caches.tap_from,
        .prompt_buf = lane.caches.prompt_tap_buf,
        .prompt_gen = lane.caches.prompt_tap_gen,
    };
    return taps.features(&f.e.weights.model, view, list, start, count, f.e.o.device);
}
