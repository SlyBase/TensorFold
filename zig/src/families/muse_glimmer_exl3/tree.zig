//! DFlash2 15-node tree verification helpers for Muse-Glimmer EXL3 (16 verify rows max).
const std = @import("std");

pub const max_rows: usize = 32;
pub const max_depth: usize = 16;
pub const stride: usize = 19; // { parent, depth, unused, anc[0..15] }
pub const anc_off: usize = 3;

pub const PathInfo = struct { prefix: bool };

/// Build [rows][19]i32 ancestor table from parent indices (parents[0] == -1, parents[r] in 0..r-1).
pub fn buildTable(parents: []const i32, out: [][stride]i32) !void {
    if (parents.len == 0 or parents.len > max_rows or out.len < parents.len) return error.BadTree;
    if (parents[0] != -1) return error.BadTree;
    for (parents, 0..) |par, r| {
        var row: [stride]i32 = @splat(0);
        if (r == 0) {
            row[0] = -1;
            row[1] = 0;
            row[anc_off] = 0;
        } else {
            if (par < 0 or par >= @as(i32, @intCast(r))) return error.BadTree;
            const pu: usize = @intCast(par);
            const pdepth: usize = @intCast(out[pu][1]);
            if (pdepth + 1 >= max_depth) return error.BadTree;
            row[0] = par;
            row[1] = @intCast(pdepth + 1);
            for (0..pdepth + 1) |a| row[anc_off + a] = out[pu][anc_off + a];
            row[anc_off + pdepth + 1] = @intCast(r);
        }
        out[r] = row;
    }
}

/// Verify `positions[r] == p0 + 1 + depth(r)` for every row in `tab`.
pub fn checkPositions(p0: usize, tab: []const [stride]i32, positions: []const u64) !void {
    if (positions.len != tab.len) return error.BadTree;
    for (tab, positions) |row, pos| {
        const expected: u64 = @intCast(p0 + 1 + @as(usize, @intCast(row[1])));
        if (pos != expected) return error.BadTree;
    }
}

/// Validate an accepted path (root-anchored, parent-following, strictly ascending) and detect prefix-only.
pub fn validatePath(parents: []const i32, rows: usize, path: []const u32) !PathInfo {
    if (path.len == 0 or rows == 0 or parents.len != rows or path.len > rows) return error.BadTree;
    if (path[0] != 0) return error.BadTree;
    var prefix = true;
    for (path[1..], 1..) |row_id, i| {
        if (row_id >= rows or row_id <= path[i - 1]) return error.BadTree;
        if (parents[row_id] != @as(i32, @intCast(path[i - 1]))) return error.BadTree;
        if (row_id != i) prefix = false;
    }
    return .{ .prefix = prefix };
}

test "buildTable, checkPositions and validatePath contracts" {
    // Tree: 0->1->2, 0->3->4, 1->5
    const parents = [_]i32{ -1, 0, 1, 0, 3, 1 };
    var tab: [max_rows][stride]i32 = undefined;
    try buildTable(&parents, &tab);
    try std.testing.expectEqual(@as(i32, 0), tab[0][1]);
    try std.testing.expectEqual(@as(i32, 2), tab[2][1]);
    try std.testing.expectEqualSlices(i32, &.{ 0, 1, 2 }, tab[2][anc_off .. anc_off + 3]);
    try std.testing.expectEqualSlices(i32, &.{ 0, 3, 4 }, tab[4][anc_off .. anc_off + 3]);
    try std.testing.expectEqualSlices(i32, &.{ 0, 1, 5 }, tab[5][anc_off .. anc_off + 3]);
    try checkPositions(10, tab[0..6], &.{ 11, 12, 13, 12, 13, 13 });
    try std.testing.expectError(error.BadTree, checkPositions(10, tab[0..6], &.{ 11, 12, 13, 14, 15, 16 }));
    try std.testing.expect((try validatePath(&parents, 6, &.{ 0, 1, 2 })).prefix);
    try std.testing.expect(!(try validatePath(&parents, 6, &.{ 0, 3, 4 })).prefix);
    try std.testing.expectError(error.BadTree, validatePath(&parents, 6, &.{ 0, 4 }));
    try std.testing.expectError(error.BadTree, validatePath(&parents, 6, &.{1}));
    try std.testing.expectError(error.BadTree, buildTable(&.{ 0, 0 }, &tab));
    try std.testing.expectError(error.BadTree, buildTable(&.{ -1, 1 }, &tab));
}
