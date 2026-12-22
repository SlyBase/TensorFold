//! TF_R1_HEADREF=1 (default off): rounds of >= `min_rows` rows skip the exact head screen and take the full head
//! (`Engine.logits` -> Ops.project -> mm_rows, sk = 1). The screen's survivors are mm16_list sk = 1 bits and mm_rows
//! runs mm16_body's chains at sk = 1, so every column the screen guarantees (argmax, top-k threshold and values) is the
//! same bits; the pruned columns become real logits too. At <= 16 rows the full head is mm16 with sk = 2 (another
//! fp32 sum order than the screen's sk = 1), so the floor stays 17.
//! TF_R1_HEADREF_ROWS=<n> raises the threshold (never below 17).
const std = @import("std");

pub const floor_rows: usize = 17;

pub const Cfg = struct {
    on: bool = false,
    min_rows: usize = floor_rows,
};

/// `on` is TF_R1_HEADREF's text, `rows` TF_R1_HEADREF_ROWS's; anything but "1" leaves the switch off.
pub fn parse(on: ?[]const u8, rows: ?[]const u8) Cfg {
    var c: Cfg = .{};
    const t = on orelse return c;
    if (!std.mem.eql(u8, t, "1")) return c;
    c.on = true;
    if (rows) |r| if (std.fmt.parseInt(usize, r, 10)) |n| {
        c.min_rows = @max(floor_rows, n);
    } else |_| {};
    return c;
}

pub fn useFullHead(c: Cfg, rows: usize) bool {
    return c.on and rows >= c.min_rows;
}

fn env(name: [*:0]const u8) ?[]const u8 {
    const v = std.c.getenv(name) orelse return null;
    return std.mem.span(v);
}

var cached: ?Cfg = null;

/// The switch, read once from the environment.
pub fn get() Cfg {
    if (cached) |c| return c;
    const c = parse(env("TF_R1_HEADREF"), env("TF_R1_HEADREF_ROWS"));
    cached = c;
    return c;
}

test "headref: off by default, only \"1\" turns it on" {
    try std.testing.expect(!useFullHead(parse(null, null), 64));
    try std.testing.expect(!useFullHead(parse("0", null), 64));
    try std.testing.expect(!useFullHead(parse("", null), 64));
    try std.testing.expect(!useFullHead(parse("true", null), 64));
    try std.testing.expect(useFullHead(parse("1", null), 64));
}

test "headref: rows 1..16 keep the screen, 17.. take the full head" {
    const c = parse("1", null);
    for (1..17) |r| try std.testing.expect(!useFullHead(c, r));
    for (17..65) |r| try std.testing.expect(useFullHead(c, r));
}

test "headref: threshold override never drops below 17 and ignores garbage" {
    try std.testing.expectEqual(@as(usize, 17), parse("1", "4").min_rows);
    try std.testing.expectEqual(@as(usize, 33), parse("1", "33").min_rows);
    try std.testing.expectEqual(@as(usize, 17), parse("1", "x").min_rows);
    try std.testing.expect(!useFullHead(parse("1", "33"), 32));
    try std.testing.expect(useFullHead(parse("1", "33"), 33));
    try std.testing.expectEqual(@as(usize, 17), parse(null, "40").min_rows);
}
