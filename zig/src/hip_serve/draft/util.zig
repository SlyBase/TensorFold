//! Pure helpers for the HIP DFlash2 drafter: absorb checks, hold-step pricing and 16-bit logit widening.
const std = @import("std");
const hip = @import("hip");
const lanes = @import("lanes");
const dr = lanes.drafter;

/// An absorb's first row's position: its `start`, which the target's features (its tap ring) name in `offset` too.
pub fn absorbStart(it: dr.Absorb, row_bytes: usize, dtype: lanes.backend.Features.Dtype) !u64 {
    const f = it.features;
    if (f.space != .device or f.dtype != dtype or f.row_bytes != row_bytes) return error.UnsupportedFeatures;
    // hip_lanes.zig's features put their first row's position in `offset`: rows of another position are refused
    if (f.offset != it.start) return error.FeaturesNotAtStart;
    // kept rows index the features' rows: one past them would read a ring row the target did not hand over
    if (it.rows) |rs| for (rs) |r| if (r >= f.rows) return error.BadDraftRows;
    return it.start;
}

/// Stream counts timeHolds times a whole-block hold at.
pub const hold_counts = [_]usize{ 1, 2, 4, 8, 16 };

/// The least a draft step costs, so the round loop never takes a draft for free.
pub const min_step_ms = 0.01;

/// A draft's cost: the block's hold past a one-draft hold a draft; a noisy margin falls back to the block's a draft.
pub fn stepMs(one_ms: f64, block_ms: f64, block: usize) f64 {
    const step = (block_ms - one_ms) / @as(f64, @floatFromInt(@max(1, block -| 2)));
    if (std.math.isFinite(step) and step >= min_step_ms) return step;
    const each = block_ms / @as(f64, @floatFromInt(@max(1, block -| 1)));
    return if (std.math.isFinite(each) and each >= min_step_ms) each else min_step_ms;
}

pub fn ms(io: std.Io, t0: std.Io.Timestamp) f64 {
    return @as(f64, @floatFromInt(t0.durationTo(std.Io.Clock.awake.now(io)).toNanoseconds())) / 1e6;
}

/// A fixed-block tree hold's per-node cost so `most_drafts * step_ms == block_ms`.
pub fn fixedStepMs(block_ms: f64, nodes: usize) f64 {
    const each = block_ms / @as(f64, @floatFromInt(@max(1, nodes)));
    return if (std.math.isFinite(each) and each >= min_step_ms) each else min_step_ms;
}

/// 16-bit patterns of `kind` as f32.
pub fn widen(kind: hip.ops.Kind, in: []align(1) const u16, out: []f32) void {
    for (in, out) |h, *o| o.* = if (kind == .f16) @floatCast(@as(f16, @bitCast(h))) else @bitCast(@as(u32, h) << 16);
}
