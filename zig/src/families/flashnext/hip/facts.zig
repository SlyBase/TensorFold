//! The lane core's facts of a loaded Flash Next model, pure so a host test drives them without a device.
const std = @import("std");
const lanes = @import("lanes");
const hip = @import("hip");
const cache = @import("cache.zig");

/// MTP drafts the HIP head chains at most; copies alone fill the rest of a 16-row window.
pub const mtp_max_drafts: u32 = 7;

/// A stream's rows in a shared round at most: its pending row and three copies or head drafts fit with room.
const shared_window = 8;

comptime {
    if (mtp_max_drafts >= cache.max_window) @compileError("the head's drafts and the pending token must fit a window");
}

/// The policy's `--mtp-drafts` capped at the head's.
pub fn capDrafts(asked: u8) u32 {
    return @min(mtp_max_drafts, @as(u32, asked));
}

/// A shared round's copy window and a lone stream's first: the pending row and three copies; lone runs grow past it.
const shared_copy_rows = 4;

/// Most head drafts a stream chains in a shared round; a lone stream chains the policy's drafts.
pub const shared_chain_drafts = 3;

/// A shared forward's rows: a lone window, else shared_window a stream; EXL3 stays on the 1..128-row decode kernels.
pub fn sharedRows(exact_width: u32, streams: usize, exl3: bool) u32 {
    const all: u32 = @max(exact_width, @as(u32, @intCast(@min(exact_width, shared_window) * streams)));
    if (!exl3) return all;
    return @intCast(@max(streams, @min(all, hip.ops.exl3.decode_max_rows)));
}

/// The lane core's facts of a loaded model: `drafting` names a head that drafts, `drafts` its capped chains.
pub fn factsFor(exact_width: u32, streams: usize, drafting: bool, drafts: u32, exl3: bool) lanes.Model {
    return .{
        .exact_width = exact_width,
        .first_copy_rows = shared_copy_rows,
        .gpu_tokens = false,
        .mtp = drafting,
        .speculate = drafting,
        .speculate_early = false,
        .drafts = drafts,
        .shared_mtp_cap = shared_chain_drafts,
        .hidden_rows = true,
        .batch_rows = sharedRows(exact_width, streams, exl3),
        .max_streams = @intCast(streams),
        .draft_streams = drafting,
        // Keep copies and priced tapering active at every concurrency; plain_guard lets EXL3 taper cleanly to 0.
        .plain_guard = exl3,
        .plain_streams = 0,
        .copy_agree = hybrid.agree,
        .whole_copies = hybrid.whole,
        .copy_hold = hybrid.hold,
        .copy_tail = hybrid.tail,
    };
}

/// A lone stream's hybrid of copies and head drafts (idea from spizzerp/qwen4-35b-a3b-r9700-radiance).
pub const Hybrid = struct { agree: u32 = 1, whole: bool = true, hold: u32 = 1, tail: bool = true };
pub const hybrid: Hybrid = .{};

test "the shared round's copy window: the lane core takes three copies, a lone stream the whole window" {
    const a = std.testing.allocator;
    const cfg_facts = factsFor(cache.max_window, 2, true, 3, false);
    var cfg = try lanes.Config.init(a, cfg_facts, cache.max_window, cache.max_window - 1);
    defer cfg.deinit(a);
    try std.testing.expectEqual(@as(u32, 3), cfg.first_copy);
    try std.testing.expectEqual(@as(u32, cache.max_window - 1), cfg.max_copy);
    try std.testing.expectEqual(@as(u32, 4), cfg.base_width);
}

test "the extracted facts retain the loaded head drafting mode" {
    for ([_]bool{ false, true }) |drafting| {
        const facts = factsFor(cache.max_window, 2, drafting, 3, false);
        try std.testing.expectEqual(drafting, facts.draft_streams);
    }
}

test "the facts cap shared chains at three, and the default policy asks the lane core for three drafts" {
    const a = std.testing.allocator;
    const asked: u32 = (hip.Policy{}).mtp.drafts;
    const cfg_facts = factsFor(cache.max_window, 1, true, asked, false);
    var cfg = try lanes.Config.init(a, cfg_facts, cache.max_window, cache.max_window - 1);
    defer cfg.deinit(a);
    try std.testing.expectEqual(@as(u32, 3), cfg.most_drafts);
    try std.testing.expectEqual(@as(u32, 3), cfg.shared_mtp_cap);
    const deep_facts = factsFor(cache.max_window, 1, true, 7, false);
    var deep = try lanes.Config.init(a, deep_facts, cache.max_window, cache.max_window - 1);
    defer deep.deinit(a);
    try std.testing.expectEqual(@as(u32, 7), deep.most_drafts);
    try std.testing.expectEqual(@as(u32, 3), deep.shared_mtp_cap);
}

test "EXL3 shared rounds stay on the decode kernels' rows; other formats take every lane's window" {
    try std.testing.expectEqual(@as(u32, 128), sharedRows(cache.max_window, 16, false));
    try std.testing.expectEqual(@as(u32, 128), sharedRows(cache.max_window, 16, true));
    try std.testing.expectEqual(@as(u32, 16), sharedRows(cache.max_window, 2, true));
    try std.testing.expectEqual(@as(u32, 16), sharedRows(cache.max_window, 1, true));
    try std.testing.expectEqual(@as(u32, 64), sharedRows(cache.max_window, 8, false));
    try std.testing.expectEqual(@as(u32, 128), sharedRows(cache.max_window, 24, true));
}

test "EXL3 keeps shared drafting and copies on with plain_guard for smooth tapering" {
    const exl3 = factsFor(cache.max_window, 16, true, 3, true);
    try std.testing.expectEqual(@as(u32, 0), exl3.plain_streams);
    try std.testing.expect(exl3.plain_guard);
    const other = factsFor(cache.max_window, 16, true, 3, false);
    try std.testing.expectEqual(@as(u32, 0), other.plain_streams);
    try std.testing.expect(!other.plain_guard);
}
