//! Muse Glimmer 1.5's kept states for the disk store (native/cuda_kept.zig): layout, a blank one, their key.
const std = @import("std");
const cuda = @import("cuda");
const lanes = @import("lanes");
const c = @import("config.zig");
const kern = @import("kernels.zig");
const mdl = @import("model.zig");
const be = @import("backend.zig");
const snap = @import("snap.zig");
const Allocator = std.mem.Allocator;

pub const Target = be.Backend;
pub const State = snap.Saved;
pub const probe_seed: u64 = 0x6d67;

/// As snap.each lays them: sliding ring tails K then V, full layers' rows from 0, then any tapped rows.
pub fn parts(t: *const Target, at: u32, out: anytype, a: Allocator) !void {
    const row: u64 = t.m.w.kv_width * 2;
    for (0..2 * mdl.sliding_layers) |_| try out.append(a, .{ .bytes = snap.tail(at) * row });
    switch (t.m.kv_fmt) {
        .bf16 => {
            for (0..2 * mdl.full_layers) |_| try out.append(a, .{ .bytes = @as(u64, at) * row, .row = @intCast(row) });
        },
        .i8_wht => {
            const cb: u64 = t.m.w.kv_width;
            const sb: u64 = t.m.w.kv_heads * 4;
            for (0..mdl.full_layers) |_| {
                try out.append(a, .{ .bytes = @as(u64, at) * cb, .row = @intCast(cb) });
                try out.append(a, .{ .bytes = @as(u64, at) * cb, .row = @intCast(cb) });
                try out.append(a, .{ .bytes = @as(u64, at) * sb, .row = @intCast(sb) });
                try out.append(a, .{ .bytes = @as(u64, at) * sb, .row = @intCast(sb) });
            }
        },
        .fp8_wht => {
            const cb: u64 = t.m.w.kv_width;
            for (0..2 * mdl.full_layers) |_| try out.append(a, .{ .bytes = @as(u64, at) * cb, .row = @intCast(cb) });
        },
    }
    const tb = t.m.tapRowBytes();
    if (tb > 0) try out.append(a, .{ .bytes = snap.taps(at) * tb });
}

pub fn buffers(st: *const State) [2]?cuda.DeviceBuffer {
    return .{ st.buf, null };
}

pub fn blank(t: *Target, at: u32) !*State {
    return snap.blank(t.gpa, t.m, at);
}

pub fn drafts(_: *const Target) bool {
    return false; // the probe hashes the target's rows; a drafter's checkpoint is in the key (promptHash)
}

pub fn context(t: *const Target) usize {
    return t.m.context;
}

pub fn save(t: *Target, s: *lanes.Stream, at: u32) !*State {
    return t.saveState(s, at);
}

pub fn drop(t: *Target, st: *State) void {
    t.dropState(st);
}

/// The KV form past what the probe shows: layer split, row width, window, page, tap row, and global KV format.
pub fn facts(t: *const Target) [7]u64 {
    return .{ mdl.sliding_layers, mdl.full_layers, t.m.w.kv_width, c.sliding_window, kern.page, t.m.tapRowBytes(), @intFromEnum(t.m.kv_fmt) };
}

const testing = std.testing;

const Piece = struct { bytes: u64, row: u32 = 0 };

const Ends = struct {
    list: *std.ArrayList(u64),
    fn add(e: Ends, _: u64, off: usize, len: usize) anyerror!void {
        try e.list.append(testing.allocator, off + len);
    }
};

test "Muse Glimmer disk: the parts are snap.each's runs in its order and sum to the state's bytes" {
    var w: @import("weights.zig").Weights = undefined;
    w.kv_width = mdl.kv_width;
    w.kv_heads = c.kv_heads;
    var ids: [8]u32 = .{ 3, 1, 4, 0, 5, 2, 7, 6 };
    var caps = [_]usize{8 * kern.page};
    var m: mdl.Model = undefined;
    m.w = &w;
    m.context = 8 * kern.page;
    m.slots = 1;
    m.arena = 1 << 32;
    m.rings = 1 << 40;
    m.ids = &ids;
    m.caps = &caps;
    m.n_taps = 0;
    m.tap_buf = null;
    var t: Target = undefined;
    t.m = &m;
    for ([_]kern.KvFmt{ .bf16, .i8_wht, .fp8_wht }) |fmt| {
        m.kv_fmt = fmt;
        for ([_]u32{ 1, 511, 512, 2047, 2048, 3000, 4000 }) |at| {
            var list: std.ArrayList(Piece) = .empty;
            defer list.deinit(testing.allocator);
            try parts(&t, at, &list, testing.allocator);
            var ends: std.ArrayList(u64) = .empty;
            defer ends.deinit(testing.allocator);
            try snap.each(&m, 0, at, Ends{ .list = &ends }, Ends.add);
            var off: u64 = 0;
            for (list.items) |p| {
                off += p.bytes;
                try testing.expect(std.mem.indexOfScalar(u64, ends.items, off) != null); // a part ends where a run does
            }
            try testing.expectEqual(snap.bytesOf(&m, at), off);
        }
    }
    m.kv_fmt = .bf16;
    const f_bf16 = facts(&t);
    m.kv_fmt = .i8_wht;
    const f_i8 = facts(&t);
    m.kv_fmt = .fp8_wht;
    const f_fp8 = facts(&t);
    try testing.expect(!std.mem.eql(u64, &f_bf16, &f_i8));
    try testing.expect(!std.mem.eql(u64, &f_i8, &f_fp8));
}
