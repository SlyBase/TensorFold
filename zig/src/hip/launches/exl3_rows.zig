//! One-pass multi-row gfx12 WMMA EXL3 projections (exl3_rows.hip): 128 rows a launch at most, mm16's sums a row.

const std = @import("std");
const Launcher = @import("../launches.zig").Launcher;
const Module = @import("../module.zig").Module;
const Function = @import("../module.zig").Function;
const util = @import("util.zig");
const mm16 = @import("exl3_mm16.zig");
const S = util.S;
const Args = util.Args;
const Error = util.Error;
const dim = util.dim;
const invalid = util.invalid;
const Trellis = @import("exl3.zig").Trellis;

/// 16-row tiles a launch carries, one kernel each.
pub const tiles = [_]usize{ 1, 2, 4, 8 };
/// Rows one launch takes at most.
pub const most_rows: usize = 16 * tiles[tiles.len - 1];

/// Rows the dot2 Split-K out_proj tile takes, and the most rows x K-slice columns its LDS stages.
pub const dense_rows: usize = 32;
pub const dense_most_staged: usize = 16 * 1024;

pub const Fns = struct {
    mm: [mm16.widths.len][tiles.len]Function,
    dense_sk32: Function,

    pub fn load(m: Module) Error!Fns {
        @setEvalBranchQuota(200_000);
        var f: Fns = undefined;
        inline for (mm16.widths, 0..) |k2, i| {
            inline for (tiles, 0..) |mt, j| {
                f.mm[i][j] = try m.function(std.fmt.comptimePrint("tf_exl3_mm_rows_k{d}_w4_t{d}", .{ k2, mt }));
            }
        }
        f.dense_sk32 = try m.function("tf_exl3_dense_rot_sk_k16_m32");
        return f;
    }
};

/// Whether the 32-row dot2 tile takes a projection: 8-bit, split K whose slices stage 32 rows at once.
pub fn denseTakes(halves: u32, k: usize, n: usize, sk: usize) bool {
    if (halves != 16 or n % 128 != 0 or n / 128 > @import("exl3.zig").Fns.flags_cap) return false;
    return sk > 1 and k % (sk * 128) == 0 and dense_rows * (k / sk) <= dense_most_staged;
}

/// dense_rot_sk_m16's 4x2 waves and per-row dot2 chains over 17..32 rows: rot_in fused, Last-Split finish.
pub fn denseRotSk32(l: *const Launcher, x: u64, x_kind: c_int, suh: u64, t: Trellis, svh: u64, y: u64, z: u64, flags: u64, y_kind: c_int, rows: usize, k: usize, n: usize, sk: usize, s: S) Error!void {
    if (rows <= 16 or rows > dense_rows or !denseTakes(t.halves, k, n, sk)) return invalid("exl3 dense_rot_sk_m32 shape");
    if (x_kind < 0 or x_kind > 2 or (y_kind != 0 and y_kind != 2) or z == 0 or flags == 0) return invalid("exl3 dense_rot_sk_m32 args");
    const most: u64 = std.math.maxInt(c_longlong);
    if (t.stride_k > most or t.stride_nb > most or k > std.math.maxInt(c_int) or n > std.math.maxInt(c_int)) return invalid("exl3 dense_rot_sk_m32 strides");
    var a: Args = .{};
    try a.add(x);
    try a.add(x_kind);
    try a.add(suh);
    try a.add(t.words);
    try a.add(@as(c_longlong, @intCast(t.stride_k)));
    try a.add(@as(c_longlong, @intCast(t.stride_nb)));
    try a.add(svh);
    try a.add(y);
    try a.add(z);
    try a.add(flags);
    try a.add(y_kind);
    try a.add(@as(c_int, @intCast(rows)));
    try a.add(@as(c_int, @intCast(k)));
    try a.add(@as(c_int, @intCast(n)));
    try a.add(@as(c_int, @intCast(sk)));
    try l.go(l.exl3_rows.dense_sk32, dim(n / 128, sk, 1), dim(256, 1, 1), 0, s, &a);
}

/// The kernel index whose tiles hold `rows` (null past `most_rows`).
pub fn tileIndex(rows: usize) ?usize {
    for (tiles, 0..) |mt, j| if (rows <= 16 * mt) return j;
    return null;
}

/// y_i [rows, n_i] = xh_i W_i H / sqrt(128) * svh_i for 1..4 members; xh_i is member i's rotated fp16 input.
pub fn project(
    l: *const Launcher,
    xh: []const u64,
    members: []const mm16.Member,
    y_kind: c_int,
    rows: usize,
    k: usize,
    sk: usize,
    z: u64,
    flags: u64,
    s: S,
) Error!void {
    if (!l.dense.wmma12) return invalid("exl3 mm_rows arch");
    if (members.len == 0 or members.len > 4 or members.len != xh.len or rows == 0) return invalid("exl3 mm_rows shape");
    const ti = tileIndex(rows) orelse return invalid("exl3 mm_rows rows");
    if (k == 0 or k > std.math.maxInt(c_int) or sk == 0 or sk > 65535 or !mm16.sliceFits(k, sk)) return invalid("exl3 mm_rows k");
    const halves = members[0].t.halves;
    const wi = std.mem.indexOfScalar(u32, &mm16.widths, halves) orelse return invalid("exl3 mm_rows width");
    if (y_kind != 0 and y_kind != 2) return invalid("exl3 mm_rows kind");
    const most: u64 = std.math.maxInt(c_longlong);
    var a: mm16.MmArgs = .{ .z = z, .flags = flags, .x_kind = 1, .y_kind = y_kind, .m = @intCast(rows), .k = @intCast(k), .sk = @intCast(sk), .count = @intCast(members.len) };
    var total_nb: usize = 0;
    for (members, xh, 0..) |mb, x, i| {
        if (mb.t.halves != halves or mb.n == 0 or mb.n % 128 != 0 or mb.n > std.math.maxInt(c_int)) return invalid("exl3 mm_rows member");
        if (mb.t.stride_k > most or mb.t.stride_nb > most or x % 16 != 0) return invalid("exl3 mm_rows strides");
        a.x[i] = x;
        a.suh[i] = mb.suh;
        a.t[i] = mb.t.words;
        a.stride_k[i] = @intCast(mb.t.stride_k);
        a.stride_nb[i] = @intCast(mb.t.stride_nb);
        a.svh[i] = mb.svh;
        a.y[i] = mb.y;
        a.n[i] = @intCast(mb.n);
        a.nb_prefix[i] = @intCast(total_nb);
        total_nb += mb.n / 128;
    }
    a.nb_prefix[members.len] = @intCast(total_nb);
    if (sk > 1 and (z == 0 or flags == 0 or total_nb > @import("exl3.zig").Fns.flags_cap)) return invalid("exl3 mm_rows split");
    var args: Args = .{};
    try args.add(a);
    try l.go(l.exl3_rows.mm[wi][ti], dim(total_nb, sk, 1), dim(256, 1, 1), 0, s, &args);
}

test "exl3 mm_rows: a launch's tiles hold its rows" {
    try std.testing.expectEqual(@as(?usize, 0), tileIndex(16));
    try std.testing.expectEqual(@as(?usize, 1), tileIndex(17));
    try std.testing.expectEqual(@as(?usize, 2), tileIndex(64));
    try std.testing.expectEqual(@as(?usize, 3), tileIndex(128));
    try std.testing.expectEqual(@as(?usize, null), tileIndex(129));
}
