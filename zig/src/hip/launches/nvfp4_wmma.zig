//! ModelOpt NVFP4 W4A16 decode and verify rows on gfx12 WMMA over load-time records (quant/nvfp4_wmma.hpp).

const std = @import("std");
const abi = @import("../abi.zig");
const runtime = @import("../runtime.zig");
const hl = @import("../launch.zig");
const Module = @import("../module.zig").Module;
const Function = @import("../module.zig").Function;
const util = @import("util.zig");

const Error = runtime.Error;

/// K a record covers and its bytes: 2048 of codes, 256 of E4M3 scales.
pub const block: usize = 256;
pub const record: usize = 2304;
/// Projections one launch may group.
pub const most_parts: usize = 4;
/// Rows one launch serves; `go` runs wider calls in slices of this many.
pub const most_rows: usize = 128;
/// From this depth a wave reads two adjacent tiles: measured on gfx1201 for down (k 19968), not for k 6656.
const pair_k: usize = 16384;

/// What the launch stores: f32, BF16, or BF16 silu(part 0) * part 1 into part 0's out (gate | up, equal shapes).
pub const Epi = enum(c_int) { f32 = 0, bf16 = 1, swiglu = 2 };

/// quant/nvfp4_wmma.hpp's Nv4Member.
pub const Member = extern struct { pack: u64, out: u64, global: f32, n: c_int, ldo: c_int, tiles: c_int };

/// quant/nvfp4_wmma.hpp's Nv4Wmma.
pub const Args = extern struct {
    x: u64,
    ldx: c_int,
    m: c_int,
    k: c_int,
    members: c_int,
    epi: c_int,
    tiles: c_int,
    pad: c_int = 0,
    mem: [most_parts]Member,
};

comptime {
    std.debug.assert(@sizeOf(Member) == 32);
    std.debug.assert(@sizeOf(Args) == 168);
}

/// One projection of a launch: its records, out (m, ldo) in the epi's type, global scale and columns.
pub const Part = struct { pack: u64, out: u64, global: f32, n: usize, ldo: usize };

/// The records' bytes for an (n, k) projection: n * k * 9 / 16, the checkpoint's own count.
pub fn packBytes(n: usize, k: usize) usize {
    return n / 16 * (k / block) * record;
}

/// Whether (n, k) fits the records: 16-column tiles, 256-deep blocks.
pub fn fits(n: usize, k: usize) bool {
    return n > 0 and k > 0 and n % 32 == 0 and k % block == 0 and k <= std.math.maxInt(c_int);
}

pub const Kernels = struct {
    /// Up to 16, 32, 64 and 128 rows; pairs (two tiles a wave) up to 16 and 32.
    rows: [4]Function,
    pairs: [2]Function,
    pack_fn: Function,
    /// Only gfx12 builds carry the WMMA bodies; elsewhere the symbols trap and `go` refuses.
    wmma12: bool,

    /// `tiles` is dot2_tiles.hip's module.
    pub fn load(tiles: Module, wmma12: bool) Error!Kernels {
        return .{
            .rows = .{ try tiles.function("tf_nv4_r16"), try tiles.function("tf_nv4_r32"), try tiles.function("tf_nv4_r64"), try tiles.function("tf_nv4_r128") },
            .pairs = .{ try tiles.function("tf_nv4_r16_pair"), try tiles.function("tf_nv4_r32_pair") },
            .pack_fn = try tiles.function("tf_nv4_pack"),
            .wmma12 = wmma12,
        };
    }

    /// The load-time repack of one projection's checkpoint codes and scales into `dst` (packBytes(n, k) bytes).
    pub fn pack(k: *const Kernels, r: *const runtime.Runtime, codes: u64, scales: u64, dst: u64, n: usize, kdim: usize, s: abi.Stream) Error!void {
        if (!fits(n, kdim) or n > std.math.maxInt(c_int)) return error.Invalid;
        if (codes % 16 != 0 or scales % 8 != 0 or dst % 16 != 0) return error.Invalid;
        const lanes: u64 = @as(u64, n / 16) * (kdim / block) * 32;
        var la: hl.Args = .{};
        try la.add(codes);
        try la.add(scales);
        try la.add(dst);
        try la.add(@as(c_int, @intCast(n)));
        try la.add(@as(c_int, @intCast(kdim)));
        try go_(r, k.pack_fn, .{ .x = @intCast((lanes + 255) / 256) }, .{ .x = 256 }, s, &la);
    }

    /// out = x . W^T * global for every part, x BF16 (m, ldx); a row's bits never depend on m or the grouping.
    pub fn go(k: *const Kernels, r: *const runtime.Runtime, x: u64, ldx: usize, m: usize, kdim: usize, parts: []const Part, epi: Epi, s: abi.Stream) Error!void {
        if (!k.wmma12) return error.Invalid;
        const base = try args(x, ldx, m, kdim, parts, epi);
        const width: usize = if (epi == .f32) 4 else 2;
        var done: usize = 0;
        while (done < m) : (done += most_rows) {
            const rows = @min(most_rows, m - done);
            // pairs (gate and up, or adjacent tiles of a deep k) stop at 32 rows; past it gate and up meet in LDS
            const pair = rows <= 32 and (epi == .swiglu or kdim >= pair_k);
            var a = retile(base, parts, epi, pair);
            a.x = x + done * ldx * 2;
            a.m = @intCast(rows);
            for (a.mem[0..parts.len], parts) |*mem, p| mem.out = p.out + done * p.ldo * width;
            const which: usize = if (rows <= 16) 0 else if (rows <= 32) 1 else if (rows <= 64) 2 else 3;
            const waves: u32 = if (which == 0) 4 else 8;
            const per: u32 = if (which >= 2 and epi == .swiglu) waves / 2 else waves;
            var la: hl.Args = .{};
            try la.add(a);
            const grid: u32 = (@as(u32, @intCast(a.tiles)) + per - 1) / per;
            try go_(r, if (pair) k.pairs[which] else k.rows[which], .{ .x = grid }, .{ .x = waves * 32 }, s, &la);
        }
    }

    fn go_(r: *const runtime.Runtime, f: Function, grid: hl.Dim3, blk: hl.Dim3, s: abi.Stream, a: *hl.Args) Error!void {
        if (s == util.counting) return;
        try hl.launch(f, .{ .grid = grid, .block = blk }, .{ .r = r, .handle = s }, a);
    }
};

/// The launch's arguments before tiling, every refusal checked here.
pub fn args(x: u64, ldx: usize, m: usize, kdim: usize, parts: []const Part, epi: Epi) Error!Args {
    if (m == 0 or parts.len == 0 or parts.len > most_parts or ldx < kdim or x % 16 != 0 or ldx % 8 != 0) return error.Invalid;
    if (epi == .swiglu and (parts.len != 2 or parts[0].n != parts[1].n)) return error.Invalid;
    var a: Args = .{ .x = x, .ldx = @intCast(ldx), .m = 0, .k = @intCast(kdim), .members = @intCast(parts.len), .epi = @backingInt(epi), .tiles = 0, .mem = undefined };
    for (&a.mem) |*mem| mem.* = .{ .pack = 0, .out = 0, .global = 0, .n = 0, .ldo = 0, .tiles = 0 };
    for (parts, 0..) |p, i| {
        if (!fits(p.n, kdim) or p.ldo < p.n or p.pack % 16 != 0) return error.Invalid;
        a.mem[i] = .{ .pack = p.pack, .out = p.out, .global = p.global, .n = @intCast(p.n), .ldo = @intCast(p.ldo), .tiles = 0 };
    }
    return a;
}

/// Each member's cumulative tiles for the chosen width: 16 columns a tile, 32 for adjacent pairs.
fn retile(a: Args, parts: []const Part, epi: Epi, pair: bool) Args {
    var b = a;
    const cols: usize = if (pair and epi != .swiglu) 32 else 16;
    var total: usize = 0;
    for (parts, 0..) |p, i| {
        if (epi == .swiglu and i == 1) {
            b.mem[i].tiles = @intCast(total);
            continue;
        }
        total += p.n / cols;
        b.mem[i].tiles = @intCast(total);
    }
    b.tiles = @intCast(total);
    return b;
}

test "the arguments are quant/nvfp4_wmma.hpp's" {
    try std.testing.expectEqual(@as(usize, 168), @sizeOf(Args));
    try std.testing.expectEqual(@as(usize, 16), @offsetOf(Args, "k"));
    try std.testing.expectEqual(@as(usize, 40), @offsetOf(Args, "mem"));
}

test "records keep the checkpoint's byte count" {
    try std.testing.expectEqual(@as(usize, 6656 * 4096 / 2 + 6656 * 4096 / 16), packBytes(6656, 4096));
    try std.testing.expect(!fits(6656, 4000));
    try std.testing.expect(!fits(6640, 4096));
}

test "refusals" {
    const p: Part = .{ .pack = 0, .out = 0, .global = 1, .n = 256, .ldo = 256 };
    try std.testing.expectError(error.Invalid, args(0, 6656, 0, 6656, &.{p}, .f32));
    try std.testing.expectError(error.Invalid, args(0, 6600, 1, 6656, &.{p}, .f32));
    try std.testing.expectError(error.Invalid, args(0, 6656, 1, 6656, &.{p}, .swiglu));
    const q: Part = .{ .pack = 0, .out = 0, .global = 1, .n = 512, .ldo = 512 };
    try std.testing.expectError(error.Invalid, args(0, 6656, 1, 6656, &.{ p, q }, .swiglu));
}
