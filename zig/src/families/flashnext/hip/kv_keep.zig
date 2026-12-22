//! TF_R1_PREMAP (default off): a stream's grown KV pages stay mapped, and zeroed, in their slot when it ends.
//! The next stream on that slot then finds them ready: no vmm.map, no clear, no device-wide wait on the way
//! to its first prefill kernel, and the unmap + TLB flush a release cost are gone too. Pure bookkeeping here;
//! kv_pages.zig does the mapping and holds the pool ids (kept pages stay leased, so no one else can map them).
const std = @import("std");

/// `on` is TF_R1_PREMAP's text; anything but "1" leaves the switch off.
/// `pages` is TF_R1_PREMAP_PAGES (kept pages a slot holds at most), `total` TF_R1_PREMAP_TOTAL (all slots).
pub const Config = struct {
    on: bool = false,
    per_slot: usize = 64,
    total: usize = 128,
};

pub fn parse(on: ?[]const u8, pages: ?[]const u8, total: ?[]const u8) Config {
    var c: Config = .{};
    c.on = if (on) |t| std.mem.eql(u8, t, "1") else false;
    if (pages) |t| c.per_slot = std.fmt.parseInt(usize, t, 10) catch c.per_slot;
    if (total) |t| c.total = std.fmt.parseInt(usize, t, 10) catch c.total;
    if (c.per_slot == 0 or c.total == 0) c.on = false;
    return c;
}

fn env(name: [*:0]const u8) ?[]const u8 {
    const v = std.c.getenv(name) orelse return null;
    return std.mem.span(v);
}

/// The switch and its caps, read from the environment.
pub fn fromEnv() Config {
    return parse(env("TF_R1_PREMAP"), env("TF_R1_PREMAP_PAGES"), env("TF_R1_PREMAP_TOTAL"));
}

/// How many pages all slots keep at once: the caps' arithmetic.
pub const Ledger = struct {
    cfg: Config = .{},
    held: usize = 0,

    /// Pages of `want` a slot already keeping `slot_held` may keep now (they count as held from here).
    pub fn grant(l: *Ledger, want: usize, slot_held: usize) usize {
        if (!l.cfg.on) return 0;
        const slot_room = l.cfg.per_slot -| slot_held;
        const total_room = l.cfg.total -| l.held;
        const n = @min(want, slot_room, total_room);
        l.held += n;
        return n;
    }

    /// `n` kept pages left (adopted by a stream, or unmapped).
    pub fn give(l: *Ledger, n: usize) void {
        std.debug.assert(n <= l.held);
        l.held -= n;
    }
};

/// Adjacent pages: `count` pages from page index `first`.
pub const Run = struct { first: u32, count: u32 };

/// `pages` (any order, each once) as runs of adjacent page indices, ascending: one clear covers one run.
pub fn coalesce(gpa: std.mem.Allocator, pages: []const u32) ![]Run {
    const sorted = try gpa.dupe(u32, pages);
    defer gpa.free(sorted);
    std.mem.sort(u32, sorted, {}, std.sort.asc(u32));
    var out: std.ArrayList(Run) = .empty;
    errdefer out.deinit(gpa);
    for (sorted) |p| {
        if (out.items.len > 0) {
            const last = &out.items[out.items.len - 1];
            if (last.first + last.count == p) {
                last.count += 1;
                continue;
            }
        }
        try out.append(gpa, .{ .first = p, .count = 1 });
    }
    return out.toOwnedSlice(gpa);
}

/// One slot's kept pages: page index in the slot's range and the pool id behind it.
pub const Keep = struct {
    pages: std.ArrayList(u32) = .empty,
    ids: std.ArrayList(u32) = .empty,

    pub fn deinit(k: *Keep, gpa: std.mem.Allocator) void {
        k.pages.deinit(gpa);
        k.ids.deinit(gpa);
    }

    pub fn len(k: *const Keep) usize {
        return k.pages.items.len;
    }

    pub fn has(k: *const Keep, page: u32) bool {
        return std.mem.indexOfScalar(u32, k.pages.items, page) != null;
    }

    pub fn add(k: *Keep, gpa: std.mem.Allocator, page: u32, id: u32) !void {
        std.debug.assert(!k.has(page));
        try k.pages.ensureUnusedCapacity(gpa, 1);
        try k.ids.ensureUnusedCapacity(gpa, 1);
        k.pages.appendAssumeCapacity(page);
        k.ids.appendAssumeCapacity(id);
    }

    /// The pool id behind kept page `page`, which leaves the keep (null: not kept).
    pub fn take(k: *Keep, page: u32) ?u32 {
        const i = std.mem.indexOfScalar(u32, k.pages.items, page) orelse return null;
        _ = k.pages.swapRemove(i);
        return k.ids.swapRemove(i);
    }

    pub fn clear(k: *Keep) void {
        k.pages.clearRetainingCapacity();
        k.ids.clearRetainingCapacity();
    }
};

test "switch: only \"1\" turns it on, caps parse, nonsense keeps the defaults, a zero cap is off" {
    const t = std.testing;
    try t.expect(!parse(null, null, null).on);
    try t.expect(!parse("", null, null).on);
    try t.expect(!parse("0", null, null).on);
    try t.expect(!parse("true", null, null).on);
    try t.expect(!parse("11", null, null).on);
    try t.expect(parse("1", null, null).on);
    const d = parse("1", null, null);
    try t.expectEqual(@as(usize, 64), d.per_slot);
    try t.expectEqual(@as(usize, 128), d.total);
    const c = parse("1", "8", "20");
    try t.expectEqual(@as(usize, 8), c.per_slot);
    try t.expectEqual(@as(usize, 20), c.total);
    const bad = parse("1", "x", "-3");
    try t.expectEqual(@as(usize, 64), bad.per_slot);
    try t.expectEqual(@as(usize, 128), bad.total);
    try t.expect(!parse("1", "0", null).on);
    try t.expect(!parse("1", null, "0").on);
    try t.expect(!parse(null, "8", "20").on); // caps alone do not switch it on
}

test "ledger: grants stop at the per-slot and the total cap, give returns, off grants nothing" {
    const t = std.testing;
    var off: Ledger = .{};
    try t.expectEqual(@as(usize, 0), off.grant(10, 0));
    var l: Ledger = .{ .cfg = .{ .on = true, .per_slot = 5, .total = 8 } };
    try t.expectEqual(@as(usize, 5), l.grant(40, 0));
    try t.expectEqual(@as(usize, 0), l.grant(40, 5)); // the slot is full
    try t.expectEqual(@as(usize, 3), l.grant(40, 0)); // total 8 reached
    try t.expectEqual(@as(usize, 0), l.grant(1, 0));
    try t.expectEqual(@as(usize, 8), l.held);
    l.give(5);
    try t.expectEqual(@as(usize, 2), l.grant(2, 3));
    try t.expectEqual(@as(usize, 5), l.held);
    try t.expectEqual(@as(usize, 0), l.grant(0, 0));
}

test "coalesce: adjacent page indices share a run, order does not matter" {
    const t = std.testing;
    const a = t.allocator;
    const r = try coalesce(a, &.{ 7, 3, 4, 5, 9, 8, 20 });
    defer a.free(r);
    try t.expectEqual(@as(usize, 3), r.len);
    try t.expectEqual(Run{ .first = 3, .count = 3 }, r[0]);
    try t.expectEqual(Run{ .first = 7, .count = 3 }, r[1]);
    try t.expectEqual(Run{ .first = 20, .count = 1 }, r[2]);
    const none = try coalesce(a, &.{});
    defer a.free(none);
    try t.expectEqual(@as(usize, 0), none.len);
    const one = try coalesce(a, &.{0});
    defer a.free(one);
    try t.expectEqual(Run{ .first = 0, .count = 1 }, one[0]);
}

test "keep: add, has, take returns the id once, clear" {
    const t = std.testing;
    var k: Keep = .{};
    defer k.deinit(t.allocator);
    try k.add(t.allocator, 4, 40);
    try k.add(t.allocator, 9, 90);
    try k.add(t.allocator, 6, 60);
    try t.expectEqual(@as(usize, 3), k.len());
    try t.expect(k.has(9) and !k.has(5));
    try t.expectEqual(@as(?u32, 90), k.take(9));
    try t.expectEqual(@as(?u32, null), k.take(9));
    try t.expectEqual(@as(?u32, 40), k.take(4));
    try t.expectEqual(@as(?u32, 60), k.take(6));
    try t.expectEqual(@as(usize, 0), k.len());
    try k.add(t.allocator, 1, 10);
    k.clear();
    try t.expectEqual(@as(usize, 0), k.len());
}

test "fromEnv reads the process environment (compiles; unset means off)" {
    const c = fromEnv();
    if (std.c.getenv("TF_R1_PREMAP") == null) try std.testing.expect(!c.on);
}
