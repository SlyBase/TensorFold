//! gfx12 WMMA tile for 4-bit affine products of 16..64 rows outside lane rounds (drafter frame/absorb).

const std = @import("std");
const abi = @import("../abi.zig");
const runtime = @import("../runtime.zig");
const hl = @import("../launch.zig");
const Module = @import("../module.zig").Module;
const Function = @import("../module.zig").Function;
const util = @import("util.zig");
const affine = @import("affine.zig");

const Error = runtime.Error;

pub const min_rows = 16;
pub const most_rows = 64;
/// kAw12Waves: the waves a block splits K over.
const waves = 8;
/// Columns a wave carries in 16-column tiles, and the code groups the tile has code for.
const col_tiles = [_]usize{ 1, 2, 4 };
const groups = [_]u16{ 32, 64, 128 };

/// Whether the tile takes a product of `m` rows (a drafter's from one): 4-bit codes in groups of 32, 64 or 128.
pub fn takes(m: usize, k: usize, bits: u8, group: u16, draft: bool) bool {
    return m >= @as(usize, if (draft) 1 else min_rows) and m <= most_rows and bits == 4 and std.mem.indexOfScalar(u16, &groups, group) != null and
        k % group == 0 and k / group >= waves;
}

/// 16-column tiles a wave carries: four on wide outputs, two on long K or mid widths, one past 32 rows or to 16.
pub fn colTiles(m: usize, n: usize, k: usize) usize {
    if (m > 32 or m <= 16) return 1;
    if (n >= 8192) return 4;
    if (n >= 4096 or k >= 4096) return 2;
    return 1;
}

/// Rows a gate and up pair takes in one launch with silu(gate) * up as its epilogue.
pub const pair_rows = 32;

pub const Functions = struct {
    f: [4][col_tiles.len][groups.len]?Function,
    pair: [2][groups.len]Function,

    pub fn load(m: Module) Error!Functions {
        var fs: Functions = .{ .f = @splat(@splat(@splat(null))), .pair = undefined };
        inline for (1..3) |mt| inline for (groups, 0..) |g, gi| {
            fs.pair[mt - 1][gi] = try m.function(std.fmt.comptimePrint("tf_affine_wmma12_m{d}_pair_g{d}", .{ mt, g }));
        };
        inline for (1..5) |mt| inline for (col_tiles, 0..) |nt, ni| inline for (groups, 0..) |g, gi| {
            if (mt <= 2 or nt == 1) fs.f[mt - 1][ni][gi] = try m.function(std.fmt.comptimePrint("tf_affine_wmma12_m{d}_n{d}_g{d}", .{ mt, nt, g }));
        };
        return fs;
    }

    /// `a` (or the sides of a group, `sides.count` > 0, `a.n` their widest) over `a.m` rows in one launch.
    pub fn go(fs: *const Functions, r: *const runtime.Runtime, a: affine.Arg, sides_in: affine.StreamSides, s: abi.Stream) Error!void {
        const m: usize = @intCast(a.m);
        const mt = (m + 15) / 16;
        const nt = colTiles(m, @intCast(a.n), @intCast(a.k));
        const ni = std.mem.indexOfScalar(usize, &col_tiles, nt).?;
        const gi = std.mem.indexOfScalar(u16, &groups, @intCast(a.group)) orelse return error.Invalid;
        const f = fs.f[mt - 1][ni][gi] orelse return error.Invalid;
        const per: c_int = @intCast(16 * nt);
        var sides = sides_in;
        var blocks: c_int = 0;
        if (sides.count == 0) {
            blocks = @divTrunc(a.n + per - 1, per);
        } else for (0..@intCast(sides.count)) |i| {
            sides.first[i] = blocks;
            blocks += @divTrunc(sides.n[i] + per - 1, per);
            sides.first[i + 1] = blocks;
        }
        if (s == util.counting) return;
        var args: hl.Args = .{};
        try args.add(a);
        try args.add(sides);
        try hl.launch(f, .{ .grid = .{ .x = @intCast(blocks) }, .block = .{ .x = 32 * waves } }, .{ .r = r, .handle = s }, &args);
    }

    /// silu(x gate) * up over `a.m` rows (`pair_rows` at most) in one launch: sides 0 and 1 gate and up, out side 0's.
    pub fn goPair(fs: *const Functions, r: *const runtime.Runtime, a: affine.Arg, sides: affine.StreamSides, s: abi.Stream) Error!void {
        const m: usize = @intCast(a.m);
        if (m == 0 or m > pair_rows or sides.count != 2 or sides.n[0] != sides.n[1]) return error.Invalid;
        const gi = std.mem.indexOfScalar(u16, &groups, @intCast(a.group)) orelse return error.Invalid;
        const f = fs.pair[(m - 1) / 16][gi];
        if (s == util.counting) return;
        var args: hl.Args = .{};
        try args.add(a);
        try args.add(sides);
        const blocks: u32 = @intCast(@divTrunc(sides.n[0] + 15, 16));
        try hl.launch(f, .{ .grid = .{ .x = blocks }, .block = .{ .x = 32 * waves } }, .{ .r = r, .handle = s }, &args);
    }
};

test "the WMMA tile takes 16 to 64 rows (a drafter's from one) of 4-bit codes in whole groups, a group a wave at least" {
    try std.testing.expect(takes(16, 2048, 4, 64, false) and takes(64, 10240, 4, 32, false) and takes(33, 6144, 4, 128, false));
    try std.testing.expect(!takes(15, 2048, 4, 64, false) and !takes(65, 2048, 4, 64, true) and !takes(16, 2048, 8, 64, true));
    try std.testing.expect(!takes(16, 2048, 4, 48, false) and !takes(16, 448, 4, 64, false));
    try std.testing.expect(takes(1, 2048, 4, 64, true) and takes(7, 10240, 4, 64, true) and !takes(0, 2048, 4, 64, true));
}

test "a wave carries one column tile past 32 rows or to 16, more on wide or long products between" {
    try std.testing.expectEqual(@as(usize, 1), colTiles(48, 12288, 2048));
    try std.testing.expectEqual(@as(usize, 4), colTiles(32, 12288, 2048));
    try std.testing.expectEqual(@as(usize, 2), colTiles(17, 2048, 10240));
    try std.testing.expectEqual(@as(usize, 1), colTiles(16, 12288, 10240));
    try std.testing.expectEqual(@as(usize, 1), colTiles(17, 2048, 2048));
}
