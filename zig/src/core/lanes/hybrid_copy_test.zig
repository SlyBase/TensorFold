//! A lone stream's hybrid: a copy takes the round only where the head agrees; a head chain grows a copied tail.
const std = @import("std");
const lanes = @import("lanes.zig");
const win = @import("windows.zig");
const SuffixLookup = @import("proposer.zig").SuffixLookup;
const a = std.testing.allocator;

fn model(agree: u32, tail: bool) lanes.Model {
    return .{ .exact_width = 16, .batch_rows = 16, .drafts = 7, .mtp = true, .speculate = true, .copy_agree = agree, .copy_tail = tail, .copy_match = 4 };
}

test "hybrid copy: a copy whose first token is not the head's leaves the round to the head" {
    var cfg = try lanes.Config.init(a, model(1, false), 16, 15);
    defer cfg.deinit(a);
    var target: lanes.fake.Fake = .{ .gpa = a };
    defer target.deinit();
    var clock: lanes.fake.FixedClock = .{};
    var e = lanes.Engine.init(a, &cfg, target.backend(), clock.clock());
    defer e.deinit();
    e.alone = true;
    var stream = try lanes.Stream.init(a, .{ .id = "agree", .prompt = &.{ 1, 2 }, .max_new = 32 });
    defer stream.deinit(a);
    stream.proposal_depth = 3;
    stream.next = .{ .count = 3, .tokens = try a.dupe(u32, &.{ 10, 11, 12 }) };
    const head = try win.plan(&e, &stream, .{ .tokens = &.{ 20, 21, 22 } });
    try std.testing.expectEqual(win.Kind.head, head.kind);
    try std.testing.expectEqualSlices(u32, &.{ 10, 11, 12 }, head.tokens);
    stream.next = .{ .count = 3, .tokens = try a.dupe(u32, &.{ 10, 11, 12 }) };
    const copy = try win.plan(&e, &stream, .{ .tokens = &.{ 10, 30, 31, 32 } });
    try std.testing.expectEqual(win.Kind.copy, copy.kind);
    try std.testing.expectEqualSlices(u32, &.{ 10, 30, 31, 32 }, copy.tokens);
}

test "hybrid copy: drafts that continue a long match carry the copy's continuation in one chain" {
    var cfg = try lanes.Config.init(a, model(1, true), 16, 15);
    defer cfg.deinit(a);
    var target: lanes.fake.Fake = .{ .gpa = a };
    defer target.deinit();
    var clock: lanes.fake.FixedClock = .{};
    var e = lanes.Engine.init(a, &cfg, target.backend(), clock.clock());
    defer e.deinit();
    e.alone = true;
    var lookup = try SuffixLookup.init(a, .{ .ngram = 3, .min_match = 4 });
    defer lookup.deinit();
    const prompt = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 40, 1, 2 };
    var stream = try lanes.Stream.init(a, .{ .id = "tail", .prompt = &prompt, .max_new = 32, .proposer = lookup.proposer() });
    defer stream.deinit(a);
    stream.proposal_depth = 3;
    stream.next = .{ .count = 3, .tokens = try a.dupe(u32, &.{ 3, 4, 5 }) };
    const p = try win.plan(&e, &stream, .{});
    try std.testing.expectEqual(win.Kind.head, p.kind);
    try std.testing.expectEqualSlices(u32, &.{ 3, 4, 5, 6, 7, 8, 9, 40, 1, 2 }, p.tokens);
    try std.testing.expect(p.parents == null and p.context_copy and p.branch_from == 4);
    stream.next = .{ .count = 3, .tokens = try a.dupe(u32, &.{ 3, 4, 50 }) };
    const off = try win.plan(&e, &stream, .{});
    try std.testing.expectEqualSlices(u32, &.{ 3, 4, 50 }, off.tokens);
    try std.testing.expect(!off.context_copy);
}

test "hybrid copy: drafts past a renamed token pick the broken copy up again near its source" {
    var cfg = try lanes.Config.init(a, model(1, true), 16, 15);
    defer cfg.deinit(a);
    var target: lanes.fake.Fake = .{ .gpa = a };
    defer target.deinit();
    var clock: lanes.fake.FixedClock = .{};
    var e = lanes.Engine.init(a, &cfg, target.backend(), clock.clock());
    defer e.deinit();
    e.alone = true;
    var lookup = try SuffixLookup.init(a, .{ .ngram = 3, .min_match = 8 });
    defer lookup.deinit();
    // the source, then its copy broken at 5 by a rename to 99
    const ctx = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 1, 2, 3, 4, 99 };
    var stream = try lanes.Stream.init(a, .{ .id = "resume", .prompt = &ctx, .max_new = 32, .proposer = lookup.proposer() });
    defer stream.deinit(a);
    stream.proposal_depth = 3;
    stream.copy_cursor = .{ 0, 12 };
    stream.next = .{ .count = 3, .tokens = try a.dupe(u32, &.{ 6, 7, 8 }) };
    const p = try win.plan(&e, &stream, .{});
    try std.testing.expectEqualSlices(u32, &.{ 6, 7, 8, 9, 10, 11, 12, 1, 2, 3, 4, 99 }, p.tokens);
    try std.testing.expect(p.parents == null and p.context_copy and p.branch_from == 4);
    stream.copy_cursor = .{ 0, 12 };
    stream.next = .{ .count = 3, .tokens = try a.dupe(u32, &.{ 6, 7, 70 }) };
    try std.testing.expect(!(try win.plan(&e, &stream, .{})).context_copy);
}
