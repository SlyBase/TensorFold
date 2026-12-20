//! NVFP4 decode calls of 65 to 256 rows in fitted row tiles (1x BM=80/96/128 for 65..128, 2x BM=128 for 129..256).
const std = @import("std");
const q = @import("qmmf.zig");
const many = @import("qmmf_many.zig");
const launch = @import("launch.zig");
const Stream = @import("stream.zig").Stream;
const Function = @import("module.zig").Function;

/// The fitted row tiles, smallest first; a call takes the first that holds all its rows, or tiles BM=128 up to 256.
pub const row_tiles = [_]u32{ 80, 96, 128 };
const stages = 2;

/// One lane's fitted entries per row tile, unsplit then cluster: the single-weight tile and the grouped one.
pub const Rows = struct { tiles: [row_tiles.len][2]Function, many: [row_tiles.len][2]Function };

fn tileSymbol(comptime bm: u32, comptime cluster: bool) [:0]const u8 {
    return std.fmt.comptimePrint("_ZN7tf_qmmf11qmmf_kernelILi0ELi{d}ELi64ELi1ELi4ELi{d}ELb0ELb{d}ELb0" ++
        "EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii", .{ bm, stages, @intFromBool(cluster) });
}

fn manySymbol(comptime bm: u32, comptime cluster: bool) [:0]const u8 {
    return std.fmt.comptimePrint("tf_qmmf_many{d}{s}", .{ bm, if (cluster) "c" else "" });
}

/// Dynamic shared bytes of a fitted tile (qmmf.cu Tile<FP4, BM, 64, 1, 4, 2>::SMEM).
pub fn sharedBytes(bm: u32) u32 {
    const stage = (bm * q.group * 2 + 64 * q.group / 2 + 64 * 4 + 127) / 128 * 128;
    const partials = (bm / 16) * 2 * 4 * 128 * 4;
    return @max(stages * stage, partials);
}

/// FP4 decode calls on `l` of 65 to 256 rows take the fitted tiles from here on.
pub fn enable(l: *q.Lane) !void {
    var r: Rows = undefined;
    inline for (row_tiles, 0..) |bm, i| inline for (.{ false, true }, 0..) |cl, c| {
        r.tiles[i][c] = try l.mod.function(tileSymbol(bm, cl));
        try r.tiles[i][c].allowDynamicShared(sharedBytes(bm));
        r.many[i][c] = try l.mod.function(manySymbol(bm, cl));
        try r.many[i][c].allowDynamicShared(sharedBytes(bm));
    };
    l.rows = r;
}

/// The fitted row tile for `m` rows (65..256), or null when 64-row tiles (or smaller) stay.
pub fn fit(m: usize) ?usize {
    if (m <= 64 or m > 256) return null;
    for (row_tiles, 0..) |bm, i| if (m <= bm) return i;
    return row_tiles.len - 1;
}

/// Whether a plan takes a fitted tile: an FP4 call of 64-row tiles, unsplit or with its slices meeting in a cluster.
fn takes(p: q.Plan, mode: q.Mode, out: q.Out, m: usize, clusters: bool) bool {
    const ok = ((p.cluster or p.sk == 1) and !p.fused) or (p.fused and clusters and p.sk <= 8);
    return mode == .fp4 and out == .bf16 and ok and p.bm == 64 and fit(m) != null;
}

/// Launches `w`'s call through a fitted tile; false leaves it to the lane's own tiles.
pub fn tile(l: q.Lane, s: Stream, x: u64, ldx: usize, m: usize, w: q.Weight, y: u64, out: q.Out, p: q.Plan) !bool {
    const r = l.rows orelse return false;
    if (!takes(p, w.mode, out, m, l.clusters)) return false;
    const i = fit(m).?;
    const bm: usize = row_tiles[i];
    const rows_t = (m + bm - 1) / bm;
    const band = @max(1, @min(rows_t, (12 << 20) / (bm * w.k * 2)));
    const use_cluster = p.cluster or (p.fused and l.clusters and p.sk > 1);
    var args: launch.Args = .{};
    args.add(x);
    args.add(w.codes);
    args.add(w.scales);
    args.add(w.scale);
    args.add(y);
    args.add(@as(u64, 0));
    for ([_]usize{ m, w.n, w.k, p.sk, w.npad, if (m == 1) w.k else ldx, band }) |v| args.add(@as(i32, @intCast(v)));
    try launch.launch(r.tiles[i][@intFromBool(use_cluster)], .{
        .grid = .{ .x = @intCast(rows_t * ((w.n + 63) / 64)), .y = 1, .z = p.sk },
        .block = .{ .x = 128, .y = 1, .z = 1 },
        .shared = sharedBytes(row_tiles[i]),
        .cluster = if (use_cluster) .{ .x = 1, .y = 1, .z = p.sk } else null,
        .pdl = l.pdl,
    }, s, &args);
    return true;
}

/// matmulMany's grouped launch through a fitted tile; false leaves it to the 64-row form.
pub fn group(l: q.Lane, s: Stream, x: u64, ldx: usize, rows: usize, parts: []const many.Many) !bool {
    const r = l.rows orelse return false;
    const w = parts[0].w;
    const p = q.planFor(rows, w, l.clusters);
    if (!takes(p, w.mode, .bf16, rows, l.clusters)) return false;
    const i = fit(rows).?;
    const bm: usize = row_tiles[i];
    const rows_t = (rows + bm - 1) / bm;
    const band = @max(1, @min(rows_t, (12 << 20) / (bm * w.k * 2)));
    const use_cluster = p.cluster or (p.fused and l.clusters and p.sk > 1);
    var descriptors: many.Parts = std.mem.zeroes(many.Parts);
    var total: usize = 0;
    for (parts, 0..) |member, j| {
        const count = rows_t * ((member.w.n + 63) / 64);
        descriptors.p[j] = .{ .codes = member.w.codes, .scales = member.w.scales, .out = member.out, .scale = member.w.scale, .n = @intCast(member.w.n), .npad = @intCast(member.w.npad), .tiles = @intCast(count) };
        total += count;
    }
    descriptors.count = @intCast(parts.len);
    var args: launch.Args = .{};
    args.add(x);
    args.add(descriptors);
    for ([_]usize{ rows, w.k, p.sk, if (rows == 1) w.k else ldx, band }) |v| args.add(@as(i32, @intCast(v)));
    try launch.launch(r.many[i][@intFromBool(use_cluster)], .{
        .grid = .{ .x = @intCast(total), .z = p.sk },
        .block = .{ .x = 128 },
        .shared = sharedBytes(row_tiles[i]),
        .cluster = if (use_cluster) .{ .x = 1, .y = 1, .z = p.sk } else null,
        .pdl = l.pdl,
    }, s, &args);
    return true;
}

test "qmmf rows: only unsplit or cluster FP4 calls of 65 to 256 rows take a fitted tile" {
    const w: q.Weight = .{ .mode = .fp4, .codes = 0, .scales = 0, .n = 6656, .k = 4096, .npad = 6656 };
    const wide: q.Weight = .{ .mode = .fp4, .codes = 0, .scales = 0, .n = 39936, .k = 6656, .npad = 39936 };
    try std.testing.expect(takes(q.planFor(96, wide, false), .fp4, .bf16, 96, false));
    try std.testing.expect(!takes(q.planFor(64, w, true), .fp4, .bf16, 64, true));
    try std.testing.expect(takes(q.planFor(65, w, true), .fp4, .bf16, 65, true));
    try std.testing.expect(takes(q.planFor(128, w, true), .fp4, .bf16, 128, true));
    try std.testing.expect(takes(q.planFor(129, w, true), .fp4, .bf16, 129, true));
    try std.testing.expect(takes(q.planFor(256, w, true), .fp4, .bf16, 256, true));
    try std.testing.expect(!takes(q.planFor(256, w, false), .fp4, .bf16, 256, false));
    try std.testing.expect(!takes(q.planFor(257, w, true), .fp4, .bf16, 257, true));
    try std.testing.expect(!takes(q.planFor(96, w, false), .fp4, .bf16, 96, false));
    try std.testing.expect(!takes(q.planFor(96, w, true), .fp4, .f32, 96, true));
    try std.testing.expect(!takes(q.planFor(96, w, true), .fp8g, .bf16, 96, true));
    try std.testing.expectEqual(@as(?usize, 0), fit(80));
    try std.testing.expectEqual(@as(?usize, 1), fit(81));
    try std.testing.expectEqual(@as(?usize, 2), fit(97));
    try std.testing.expectEqual(@as(?usize, 2), fit(192));
    try std.testing.expectEqual(@as(?usize, 2), fit(256));
    try std.testing.expectEqual(@as(?usize, null), fit(257));
    try std.testing.expectEqual(@as(u32, 37376), sharedBytes(128));
}
