//! Row bookkeeping for the vision prompt-cache skip (0023 port). Pure: no HIP imports, host-testable.
const std = @import("std");

/// Whether `im` extends at or past the prompt-cache resume position `from`.
pub fn needsEncode(im: anytype, from: usize) bool {
    return @as(usize, im.at) + im.tokens > from;
}

/// Maps prompt rows at or past `from` to packed feature rows (-1 elsewhere) and returns total encoded rows.
pub fn fillSources(images: anytype, from: usize, dst: []i32) usize {
    @memset(dst, -1);
    var feat_idx: i32 = 0;
    for (images) |im| {
        if (!needsEncode(im, from)) continue;
        for (0..im.tokens) |k| {
            dst[im.at + k] = feat_idx;
            feat_idx += 1;
        }
    }
    return @intCast(feat_idx);
}

test "vision rows: skip images fully before `from`, keep mid-image cuts" {
    const Img = struct { at: u32, tokens: u32 };
    const imgs = [_]Img{
        .{ .at = 2, .tokens = 3 },
        .{ .at = 7, .tokens = 2 },
    };
    var src: [11]i32 = undefined;
    try std.testing.expectEqual(@as(usize, 5), fillSources(&imgs, 0, &src));
    try std.testing.expectEqualSlices(i32, &.{ -1, -1, 0, 1, 2, -1, -1, 3, 4, -1, -1 }, &src);
    // Mid-image cut (1 token remaining in image 0): still encodes image 0 and image 1.
    try std.testing.expectEqual(@as(usize, 5), fillSources(&imgs, 4, &src));
    try std.testing.expectEqual(@as(i32, 2), src[4]);
    // Exact boundary right after image 0: skips image 0, packs image 1 starting at 0.
    try std.testing.expectEqual(@as(usize, 2), fillSources(&imgs, 5, &src));
    try std.testing.expectEqualSlices(i32, &.{ -1, -1, -1, -1, -1, -1, -1, 0, 1, -1, -1 }, &src);
    // Past image 0, inside image 1: still encodes image 1.
    try std.testing.expectEqual(@as(usize, 2), fillSources(&imgs, 8, &src));
    try std.testing.expectEqual(@as(i32, 1), src[8]);
    // Past all images: skips everything.
    try std.testing.expectEqual(@as(usize, 0), fillSources(&imgs, 9, &src));
    for (src) |v| try std.testing.expectEqual(@as(i32, -1), v);
}
