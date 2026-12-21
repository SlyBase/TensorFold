//! Structured output on the host: a greedy grammar row's pick among its allowed tokens.
const std = @import("std");

/// The highest allowed bf16 logit's token, the lowest id on a tie (the argmax kernel's order).
pub fn pickAllowed(row: []const u16, mask: []const u32) !u32 {
    var best: f32 = 0;
    var id: ?u32 = null;
    for (row, 0..) |bits, t| {
        const v: f32 = @bitCast(@as(u32, bits) << 16);
        if (!std.math.isFinite(v)) return error.NonFiniteLogits;
        if ((mask[t / 32] >> @intCast(t % 32)) & 1 == 0) continue;
        if (id == null or v > best) {
            best = v;
            id = @intCast(t);
        }
    }
    return id orelse error.InvalidGrammarMasks;
}

test "pickAllowed: the best allowed token, the lowest on a tie, none allowed refused" {
    const one: u16 = 0x3f80; // 1.0
    const two: u16 = 0x4000; // 2.0
    const row = [_]u16{ two, one, two, one, 0 };
    try std.testing.expectEqual(@as(u32, 0), try pickAllowed(&row, &.{0b11111}));
    try std.testing.expectEqual(@as(u32, 2), try pickAllowed(&row, &.{0b01110}));
    try std.testing.expectEqual(@as(u32, 1), try pickAllowed(&row, &.{0b01010}));
    try std.testing.expectError(error.InvalidGrammarMasks, pickAllowed(&row, &.{0}));
    const nan = [_]u16{ one, 0x7fc0 };
    try std.testing.expectError(error.NonFiniteLogits, pickAllowed(&nan, &.{0b1}));
}
