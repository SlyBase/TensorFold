//! A lone stream's hybrid of context copies and head drafts in one chain window (idea: spizzerp's radiance patch 6).
const std = @import("std");
const Engine = @import("engine.zig").Engine;
const Stream = @import("stream.zig").Stream;
const Held = @import("stream.zig").Held;
const Plan = @import("windows.zig").Plan;

/// Tokens a copy's tail must match where its source broke off (a rename, an insertion), not anywhere in the context.
pub const resume_match = 3;
/// Source tokens past the break a resumed copy may skip (a deleted span).
pub const resume_reach = 48;

/// Whether `copy` may take the round: its first cfg.copy_agree tokens (as many as both hold) are the held drafts'.
pub fn agrees(e: *Engine, s: *Stream, queued: ?Held, copy: []const u32) !bool {
    const q = queued orelse return true;
    const n = @min(@as(usize, e.cfg.copy_agree), @min(@as(usize, q.count), copy.len));
    if (n == 0 or !e.alone or q.parents != null) return true;
    if (q.tokens) |t| return std.mem.eql(u32, t[0..@min(n, t.len)], copy[0..@min(n, t.len)]);
    const read = e.backend.vtable.held orelse return true;
    var buf: [16]u32 = undefined;
    const m = @min(n, buf.len);
    try read(e.backend.ptr, s, buf[0..m]);
    return std.mem.eql(u32, buf[0..m], copy[0..m]);
}

/// A lone copy window copies the context from `source` into the window's first draft row.
pub fn mark(s: *Stream, source: usize) void {
    s.copy_cursor = .{ source, s.context.items.len };
}

/// A head chain whose context and drafts continue a long match, or the copy that broke off: the rest follows them.
pub fn tail(e: *Engine, s: *Stream, p: *Plan) !void {
    if (!e.cfg.copy_tail or !e.alone or p.parents != null or p.count() == 0 or s.force.items.len > 0) return;
    const pr = s.proposer orelse return;
    const limit: usize = @intCast(@max(1, @min(e.cfg.family_width, e.cfg.batch_rows, s.draftRoom())));
    const first = p.count();
    if (limit <= first + 1) return;
    const a = e.arena.allocator();
    var drafts = p.tokens;
    if (p.held > 0) {
        const read = e.backend.vtable.held orelse return;
        const held = try a.alloc(u32, p.held);
        try read(e.backend.ptr, s, held);
        drafts = held;
    }
    const room = limit - first - 1;
    var copy = pr.proposeAfter(s.context.items, drafts, @intCast(room)) catch &.{};
    var source: usize = pr.lastEnd() orelse 0;
    if (copy.len == 0 or pr.lastMatch() < e.cfg.enter_match) {
        const at = resumed(s, drafts) orelse return;
        source = at;
        copy = s.context.items[at..@min(s.context.items.len, at + room)];
        if (copy.len == 0) return;
    }
    s.copy_cursor = if (source >= first) .{ source - first, s.context.items.len } else null;
    p.tokens = try std.mem.concat(a, u32, &.{ drafts, copy });
    p.held = 0;
    p.lanes = null;
    p.branch_from = @intCast(first + 1);
    p.context_copy = true;
}

/// Where the broken copy's source continues: the joined tail's last resume_match tokens, near where it broke off.
pub fn resumed(s: *const Stream, drafts: []const u32) ?usize {
    const cursor = s.copy_cursor orelse return null;
    const ctx = s.context.items;
    const n = ctx.len + drafts.len;
    var i: usize = 0;
    while (cursor[1] + i < ctx.len and cursor[0] + i < cursor[1] and ctx[cursor[0] + i] == ctx[cursor[1] + i]) i += 1;
    const broke = cursor[0] + i;
    if (n < resume_match + 1 or ctx.len - (cursor[1] + i) > resume_reach) return null;
    var end = @max(broke, resume_match + 1) - 1;
    const last = @min(broke + resume_reach, cursor[1] -| 1);
    while (end <= last) : (end += 1) {
        var k: usize = 0;
        while (k < resume_match and ctx[end - 1 - k] == joined(ctx, drafts, n - 1 - k)) k += 1;
        if (k == resume_match) return end;
    }
    return null;
}

fn joined(ctx: []const u32, drafts: []const u32, i: usize) u32 {
    return if (i < ctx.len) ctx[i] else drafts[i - ctx.len];
}
