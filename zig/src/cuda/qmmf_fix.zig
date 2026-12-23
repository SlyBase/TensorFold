//! Split NVFP4 decode tiles without a cluster: slices park fp32 sums, the tile's last block adds them in order.
const std = @import("std");
const q = @import("qmmf.zig");
const many = @import("qmmf_many.zig");
const launch = @import("launch.zig");
const Stream = @import("stream.zig").Stream;
const Driver = @import("driver.zig").Driver;
const Function = @import("module.zig").Function;

/// Tiles one call may have: each owns one arrival count, zero between calls.
pub const counts: usize = 16384;
/// Bytes of fp32 slice sums one call may park ([sk][m][n] per member).
pub const part_bytes: usize = 16 << 20;
const scratch_bytes = counts * 4 + part_bytes;

/// One lane's scratch and entries; every call shares the scratch, so the lane's calls keep one stream order.
pub const Fix = struct {
    scratch: u64,
    tiles: [2][2]Function, // row tile 16 then 32; Out
    many: [2]Function, // row tile 16 then 32

    fn part(f: Fix) u64 {
        return f.scratch + counts * 4;
    }
};

const tile_symbols = [_][2][:0]const u8{ .{ "tf_qmmf_fix16", "tf_qmmf_fix16_f32" }, .{ "tf_qmmf_fix32", "tf_qmmf_fix32_f32" } };
const many_symbols = [_][:0]const u8{ "tf_qmmf_many16f", "tf_qmmf_many32f" };

/// Split FP4 decode calls on `l` take the fixup tiles from here on; release() frees the scratch.
pub fn enable(l: *q.Lane, d: *const Driver) !void {
    var f: Fix = .{ .scratch = 0, .tiles = undefined, .many = undefined };
    for (&f.tiles, tile_symbols, [_]u32{ 16, 32 }) |*set, names, bm| for (set, names) |*fun, name| {
        fun.* = try l.mod.function(name);
        try fun.allowDynamicShared(q.sharedBytes(.fp4, bm));
    };
    for (&f.many, many_symbols, [_]u32{ 16, 32 }) |*fun, name, bm| {
        fun.* = try l.mod.function(name);
        try fun.allowDynamicShared(q.sharedBytes(.fp4, bm));
    }
    try d.check(d.api.cuMemAlloc_v2(&f.scratch, scratch_bytes), "cuMemAlloc");
    errdefer _ = d.api.cuMemFree_v2(f.scratch);
    try d.check(d.api.cuMemsetD8_v2(f.scratch, 0, counts * 4), "cuMemsetD8");
    l.fix = f;
}

pub fn release(l: *q.Lane) void {
    const f = l.fix orelse return;
    _ = l.mod.d.api.cuMemFree_v2(f.scratch);
    l.fix = null;
}

fn rowTile(p: q.Plan) ?usize {
    return if (p.bm == 16) 0 else if (p.bm == 32) 1 else null;
}

/// Whether a plan's slices meet here: split FP4 decode tiles of 16 or 32 rows that would otherwise use a cluster.
fn takes(p: q.Plan, mode: q.Mode) bool {
    return mode == .fp4 and p.cluster and rowTile(p) != null;
}

/// A split weight this narrow leaves SMs idle on 64-row tiles: its calls of up to 256 rows take 32-row ones.
const narrow_columns = 512;

fn fitted(p: q.Plan, w: q.Weight, m: usize) q.Plan {
    if (w.n > narrow_columns or m > 256 or p.bm != 64 or !(p.cluster or p.fused)) return p;
    return .{ .bm = 32, .sk = p.sk, .fused = false, .cluster = true, .reduce = false };
}

/// Launches `w`'s split call through the fixup tiles; false leaves it to the lane's own tiles.
pub fn tile(l: q.Lane, s: Stream, x: u64, ldx: usize, m: usize, w: q.Weight, y: u64, out: q.Out, base: q.Plan) !bool {
    const f = l.fix orelse return false;
    const p = fitted(base, w, m);
    if (!takes(p, w.mode)) return false;
    const bm: usize = p.bm;
    const blocks = (m + bm - 1) / bm * ((w.n + 63) / 64);
    if (blocks > counts or @as(usize, p.sk) * m * w.n * 4 > part_bytes) return false;
    const band = @max(1, @min((m + bm - 1) / bm, (12 << 20) / (bm * w.k * 2)));
    var args: launch.Args = .{};
    args.add(x);
    args.add(w.codes);
    args.add(w.scales);
    args.add(w.scale);
    args.add(y);
    args.add(f.part());
    for ([_]usize{ m, w.n, w.k, p.sk, w.npad, if (m == 1) w.k else ldx, band }) |v| args.add(@as(i32, @intCast(v)));
    args.add(f.scratch);
    try launch.launch(f.tiles[rowTile(p).?][@backingInt(out)], .{
        .grid = .{ .x = @intCast(blocks), .y = 1, .z = p.sk },
        .block = .{ .x = 128, .y = 1, .z = 1 },
        .shared = q.sharedBytes(.fp4, p.bm),
        .pdl = l.pdl,
    }, s, &args);
    return true;
}

/// matmulMany's grouped launch through the fixup tiles; false leaves it to the cluster form.
pub fn group(l: q.Lane, s: Stream, x: u64, ldx: usize, rows: usize, parts: []const many.Many) !bool {
    const f = l.fix orelse return false;
    const w = parts[0].w;
    const p = q.planFor(rows, w, l.clusters);
    if (!takes(p, w.mode)) return false;
    const bm: usize = p.bm;
    var descriptors: many.Parts = std.mem.zeroes(many.Parts);
    var total: usize = 0;
    var parked: usize = 0;
    for (parts, 0..) |member, i| {
        const count = many.tiles(rows, member.w.n);
        descriptors.p[i] = .{ .codes = member.w.codes, .scales = member.w.scales, .out = member.out, .scale = member.w.scale, .n = @intCast(member.w.n), .npad = @intCast(member.w.npad), .tiles = @intCast(count) };
        total += count;
        parked += @as(usize, p.sk) * rows * member.w.n * 4;
    }
    if (total > counts or parked > part_bytes) return false;
    descriptors.count = @intCast(parts.len);
    const band = @max(1, @min((rows + bm - 1) / bm, (12 << 20) / (bm * w.k * 2)));
    var args: launch.Args = .{};
    args.add(x);
    args.add(descriptors);
    for ([_]usize{ rows, w.k, p.sk, if (rows == 1) w.k else ldx, band }) |v| args.add(@as(i32, @intCast(v)));
    args.add(f.part());
    args.add(f.scratch);
    try launch.launch(f.many[rowTile(p).?], .{
        .grid = .{ .x = @intCast(total), .z = p.sk },
        .block = .{ .x = 128 },
        .shared = q.sharedBytes(.fp4, p.bm),
        .pdl = l.pdl,
    }, s, &args);
    return true;
}

test "qmmf fix: only split FP4 decode tiles of 16 or 32 rows meet through the scratch" {
    try std.testing.expect(takes(q.planFor(16, .{ .mode = .fp4, .codes = 0, .scales = 0, .n = 6656, .k = 4096, .npad = 6656 }, true), .fp4));
    try std.testing.expect(takes(q.planFor(32, .{ .mode = .fp4, .codes = 0, .scales = 0, .n = 6656, .k = 4096, .npad = 6656 }, true), .fp4));
    try std.testing.expect(!takes(q.planFor(16, .{ .mode = .fp4, .codes = 0, .scales = 0, .n = 6656, .k = 4096, .npad = 6656 }, false), .fp4));
    try std.testing.expect(!takes(q.planFor(16, .{ .mode = .fp4, .codes = 0, .scales = 0, .n = 39936, .k = 6656, .npad = 39936 }, true), .fp4));
    try std.testing.expect(!takes(q.planFor(64, .{ .mode = .fp4, .codes = 0, .scales = 0, .n = 6656, .k = 4096, .npad = 6656 }, true), .fp4));
    const kv: q.Weight = .{ .mode = .fp4, .codes = 0, .scales = 0, .n = 512, .k = 6656, .npad = 512 };
    for ([_]usize{ 33, 128, 256 }) |m| try std.testing.expect(takes(fitted(q.planFor(m, kv, true), kv, m), .fp4));
    try std.testing.expect(!takes(fitted(q.planFor(257, kv, true), kv, 257), .fp4));
    try std.testing.expect(!takes(q.planFor(16, .{ .mode = .fp8g, .codes = 0, .scales = 0, .n = 6656, .k = 4096, .npad = 6656 }, true), .fp8g));
}
