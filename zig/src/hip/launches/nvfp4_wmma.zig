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
/// Waves a workgroup (quant/nvfp4_wmma.hpp's kNv4LdsWaves), and r16's (kNv4R16Waves).
const waves: u32 = 8;
const r16_waves: u32 = 4;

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

/// The kernel a launch takes: r16/r32/r48/r64 LDS A-in-LDS to 64 rows, then DTVB1 128-row slices past 64.
pub const Kind = enum { r16, r32, r32_pair, r48, r64, d64, d64_pair, d128, d128_pair };

pub fn choose(m: usize, epi: Epi, _: usize) Kind {
    if (m <= 16) return .r16;
    if (m <= 32) return if (epi == .swiglu) .r32_pair else .r32;
    if (m <= 48) return .r48;
    if (m <= 64) return .r64;
    return if (epi == .swiglu) .d128_pair else .d128;
}

pub const Kernels = struct {
    fns: std.EnumArray(Kind, Function),
    pack_fn: Function,
    /// Only gfx12 builds carry the WMMA bodies; elsewhere the symbols trap and `go` refuses.
    wmma12: bool,

    /// `tiles` is dot2_tiles.hip's module.
    pub fn load(tiles: Module, wmma12: bool) Error!Kernels {
        return .{
            .fns = .init(.{
                .r16 = try tiles.function("tf_nv4_r16"),
                .r32 = try tiles.function("tf_nv4_r32"),
                .r32_pair = try tiles.function("tf_nv4_r32_pair"),
                .r48 = try tiles.function("tf_nv4_r48"),
                .r64 = try tiles.function("tf_nv4_r64"),
                .d64 = try tiles.function("tf_nv4_d64"),
                .d64_pair = try tiles.function("tf_nv4_d64_pair"),
                .d128 = try tiles.function("tf_nv4_d128"),
                .d128_pair = try tiles.function("tf_nv4_d128_pair"),
            }),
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
        const a = retile(base, parts, epi, 16);
        const tiles: u32 = @intCast(a.tiles);
        const kind = choose(m, epi, tiles);
        var la: hl.Args = .{};
        try la.add(a);
        // r16 runs 4 waves (128 threads); r32, r32_pair and DTVB1 wide kernels run 8 waves (256 threads)
        const w: u32 = if (kind == .r16) r16_waves else waves;
        const grid: u32 = switch (kind) {
            .r16, .r32, .r48, .r64 => ceilDiv(tiles, if (epi == .swiglu) w / 2 else w),
            .r32_pair => ceilDiv(tiles, waves),
            .d64 => ceilDiv(tiles, waves) * ceilDiv(@intCast(m), 64),
            .d64_pair => ceilDiv(tiles, r16_waves) * ceilDiv(@intCast(m), 64),
            .d128 => ceilDiv(tiles, waves) * ceilDiv(@intCast(m), 128),
            .d128_pair => ceilDiv(tiles, r16_waves) * ceilDiv(@intCast(m), 128),
        };
        try go_(r, k.fns.get(kind), .{ .x = grid }, .{ .x = w * 32 }, s, &la);
    }

    fn go_(r: *const runtime.Runtime, f: Function, grid: hl.Dim3, blk: hl.Dim3, s: abi.Stream, a: *hl.Args) Error!void {
        if (s == util.counting) return;
        try hl.launch(f, .{ .grid = grid, .block = blk }, .{ .r = r, .handle = s }, a);
    }
};

/// The launch's arguments before tiling, every refusal checked here.
pub fn args(x: u64, ldx: usize, m: usize, kdim: usize, parts: []const Part, epi: Epi) Error!Args {
    if (m == 0 or m > std.math.maxInt(c_int) or parts.len == 0 or parts.len > most_parts or ldx < kdim or x % 16 != 0 or ldx % 8 != 0) return error.Invalid;
    if (epi == .swiglu and (parts.len != 2 or parts[0].n != parts[1].n)) return error.Invalid;
    var a: Args = .{ .x = x, .ldx = @intCast(ldx), .m = 0, .k = @intCast(kdim), .members = @intCast(parts.len), .epi = @backingInt(epi), .tiles = 0, .mem = undefined };
    for (&a.mem) |*mem| mem.* = .{ .pack = 0, .out = 0, .global = 0, .n = 0, .ldo = 0, .tiles = 0 };
    for (parts, 0..) |p, i| {
        if (!fits(p.n, kdim) or p.ldo < p.n or p.pack % 16 != 0) return error.Invalid;
        a.mem[i] = .{ .pack = p.pack, .out = p.out, .global = p.global, .n = @intCast(p.n), .ldo = @intCast(p.ldo), .tiles = 0 };
    }
    a.m = @intCast(m);
    return a;
}

fn ceilDiv(a: u32, b: u32) u32 {
    return (a + b - 1) / b;
}

/// Each member's cumulative tile units of `cols` columns; SwiGLU counts gate's 16-column tiles only.
fn retile(a: Args, parts: []const Part, epi: Epi, cols: usize) Args {
    var b = a;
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

test "the pick follows the measured table" {
    try std.testing.expectEqual(Kind.r16, choose(16, .swiglu, 1248));
    try std.testing.expectEqual(Kind.r32_pair, choose(17, .swiglu, 1248));
    try std.testing.expectEqual(Kind.r48, choose(48, .f32, 416));
    try std.testing.expectEqual(Kind.r48, choose(48, .swiglu, 1248));
    try std.testing.expectEqual(Kind.r64, choose(64, .f32, 416));
    try std.testing.expectEqual(Kind.r64, choose(64, .swiglu, 1248));
    try std.testing.expectEqual(Kind.d128_pair, choose(65, .swiglu, 1248));
    try std.testing.expectEqual(Kind.d128, choose(128, .bf16, 544));
    try std.testing.expectEqual(Kind.d128, choose(129, .f32, 416));
    try std.testing.expectEqual(Kind.d128, choose(128, .f32, 12628));
}

test "refusals" {
    const p: Part = .{ .pack = 0, .out = 0, .global = 1, .n = 256, .ldo = 256 };
    try std.testing.expectError(error.Invalid, args(0, 6656, 0, 6656, &.{p}, .f32));
    try std.testing.expectError(error.Invalid, args(0, 6600, 1, 6656, &.{p}, .f32));
    try std.testing.expectError(error.Invalid, args(0, 6656, 1, 6656, &.{p}, .swiglu));
    const q: Part = .{ .pack = 0, .out = 0, .global = 1, .n = 512, .ldo = 512 };
    try std.testing.expectError(error.Invalid, args(0, 6656, 1, 6656, &.{ p, q }, .swiglu));
}
