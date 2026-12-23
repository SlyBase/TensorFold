//! ModelOpt NVFP4 W4A8 FP8 WMMA on gfx12 over load-time records (quant/nvfp4_fp8.hpp).

const std = @import("std");
const abi = @import("../abi.zig");
const runtime = @import("../runtime.zig");
const hl = @import("../launch.zig");
const Module = @import("../module.zig").Module;
const Function = @import("../module.zig").Function;
const util = @import("util.zig");
const wmma = @import("nvfp4_wmma.zig");

const Error = runtime.Error;

pub const block = wmma.block;
pub const most_parts = wmma.most_parts;
pub const Epi = wmma.Epi;
pub const fits = wmma.fits;

/// quant/nvfp4_fp8.hpp's Nv4Fp8Member.
pub const Member = extern struct {
    pack: u64,
    cfold: u64,
    out: u64,
    global: f32,
    n: c_int,
    ldo: c_int,
    tiles: c_int,
};

/// quant/nvfp4_fp8.hpp's Nv4Fp8Args.
pub const Args = extern struct {
    x: u64,
    xsc: u64,
    m: c_int,
    k: c_int,
    members: c_int,
    epi: c_int,
    tiles: c_int,
    softcap: f32 = 0,
    mem: [most_parts]Member,
};

comptime {
    std.debug.assert(@sizeOf(Member) == 40);
    std.debug.assert(@sizeOf(Args) == 200);
}

/// One projection of an FP8 launch: its records, column folds, out (m, ldo), global scale and columns.
pub const Part = struct {
    pack: u64,
    cfold: u64,
    out: u64,
    global: f32,
    n: usize,
    ldo: usize,
};

pub const Kind = enum { f16, f16_pair, f32, f32_pair, f64, f64_pair, f96, f96_pair, f128, f128_pair, f256, f256_pair };

/// Picks pipelined 128-K A-in-LDS for M<=32 and 65..96, and 128-K/sync BN=64 DTVB for 33..64, 97..128, and >128.
pub fn choose(m: usize, epi: Epi) Kind {
    const pair = epi == .swiglu;
    if (m <= 16) return if (pair) .f16_pair else .f16;
    if (m <= 32) return if (pair) .f32_pair else .f32;
    if (m <= 64) return if (pair) .f64_pair else .f64;
    if (m <= 96) return if (pair) .f96_pair else .f96;
    if (m <= 128 or m > 192) return if (pair) .f128_pair else .f128;
    return if (pair) .f256_pair else .f256;
}

pub const Kernels = struct {
    fns: std.EnumArray(Kind, Function),
    col_fold_fn: Function,
    quant_x_fn: Function,
    /// Only gfx12 builds carry the FP8 WMMA bodies; elsewhere every launch is refused.
    wmma12: bool,

    /// `mod` is quant/nvfp4_fp8.hip's module.
    pub fn load(mod: Module, wmma12: bool) Error!Kernels {
        return .{
            .fns = .init(.{
                .f16 = try mod.function("tf_nv4_f16"),
                .f16_pair = try mod.function("tf_nv4_f16_pair"),
                .f32 = try mod.function("tf_nv4_f32"),
                .f32_pair = try mod.function("tf_nv4_f32_pair"),
                .f64 = try mod.function("tf_nv4_f64"),
                .f64_pair = try mod.function("tf_nv4_f64_pair"),
                .f96 = try mod.function("tf_nv4_f96"),
                .f96_pair = try mod.function("tf_nv4_f96_pair"),
                .f128 = try mod.function("tf_nv4_f128"),
                .f128_pair = try mod.function("tf_nv4_f128_pair"),
                .f256 = try mod.function("tf_nv4_f256"),
                .f256_pair = try mod.function("tf_nv4_f256_pair"),
            }),
            .col_fold_fn = try mod.function("tf_nv4_col_fold"),
            .quant_x_fn = try mod.function("tf_nv4_quant_x"),
            .wmma12 = wmma12,
        };
    }

    /// Computes per-column power-of-two scale folds into `cfold` (`n * 4` bytes) from packed 2304-byte records.
    pub fn colFold(k: *const Kernels, r: *const runtime.Runtime, pack: u64, n: usize, kdim: usize, cfold: u64, s: abi.Stream) Error!void {
        if (!k.wmma12 or !fits(n, kdim) or n > std.math.maxInt(c_int)) return error.Invalid;
        if (pack % 16 != 0 or cfold % 4 != 0) return error.Invalid;
        var la: hl.Args = .{};
        try la.add(pack);
        try la.add(@as(c_int, @intCast(n)));
        try la.add(@as(c_int, @intCast(kdim)));
        try la.add(cfold);
        try go_(r, k.col_fold_fn, .{ .x = ceilDiv(@intCast(n), 256) }, .{ .x = 256 }, s, &la);
    }

    /// Quantizes BF16 `x` (m, ldx) into tightly packed E4M3 `q` (m, kdim) and f32 row scales `sc` (m).
    pub fn quantX(k: *const Kernels, r: *const runtime.Runtime, x: u64, ldx: usize, m: usize, kdim: usize, q: u64, sc: u64, s: abi.Stream) Error!void {
        if (!k.wmma12 or m == 0 or m > std.math.maxInt(c_int) or kdim == 0 or kdim % 2 != 0 or ldx < kdim or ldx % 2 != 0) return error.Invalid;
        if (x % 4 != 0 or q % 16 != 0 or sc % 4 != 0) return error.Invalid;
        var la: hl.Args = .{};
        try la.add(x);
        try la.add(@as(c_int, @intCast(ldx)));
        try la.add(@as(c_int, @intCast(kdim)));
        try la.add(q);
        try la.add(sc);
        try go_(r, k.quant_x_fn, .{ .x = @intCast(m) }, .{ .x = 256 }, s, &la);
    }

    /// FP8 WMMA product over quantized E4M3 `x` (m, kdim) and packed NVFP4 records with column folds.
    pub fn go(k: *const Kernels, r: *const runtime.Runtime, x: u64, xsc: u64, m: usize, kdim: usize, parts: []const Part, epi: Epi, s: abi.Stream) Error!void {
        return k.goSoftcap(r, x, xsc, m, kdim, parts, epi, 0, s);
    }

    /// FP8 WMMA product with optional BF16 tanh softcap (`softcap > 0`) fused into the epilogue.
    pub fn goSoftcap(k: *const Kernels, r: *const runtime.Runtime, x: u64, xsc: u64, m: usize, kdim: usize, parts: []const Part, epi: Epi, softcap: f32, s: abi.Stream) Error!void {
        if (!k.wmma12) return error.Invalid;
        var a = try args(x, xsc, m, kdim, parts, epi);
        a.softcap = softcap;
        const tiles: u32 = @intCast(a.tiles);
        const kind = choose(m, epi);
        var la: hl.Args = .{};
        try la.add(a);
        const g: hl.Dim3 = switch (kind) {
            .f16 => .{ .x = ceilDiv(tiles, 8) * ceilDiv(@intCast(m), 16) },
            .f16_pair => .{ .x = ceilDiv(tiles, 4) * ceilDiv(@intCast(m), 16) },
            .f32 => .{ .x = ceilDiv(tiles, 8) * ceilDiv(@intCast(m), 32) },
            .f32_pair => .{ .x = ceilDiv(tiles, 4) * ceilDiv(@intCast(m), 32) },
            .f64 => .{ .x = ceilDiv(tiles, 4), .y = ceilDiv(@intCast(m), 64) },
            .f64_pair => .{ .x = ceilDiv(tiles, 2), .y = ceilDiv(@intCast(m), 64) },
            .f96 => .{ .x = ceilDiv(tiles, 8) * ceilDiv(@intCast(m), 96) },
            .f96_pair => .{ .x = ceilDiv(tiles, 4) * ceilDiv(@intCast(m), 96) },
            .f128 => .{ .x = ceilDiv(tiles, 4), .y = ceilDiv(@intCast(m), 128) },
            .f128_pair => .{ .x = ceilDiv(tiles, 2), .y = ceilDiv(@intCast(m), 128) },
            .f256 => .{ .x = ceilDiv(tiles, 4), .y = ceilDiv(@intCast(m), 256) },
            .f256_pair => .{ .x = ceilDiv(tiles, 2), .y = ceilDiv(@intCast(m), 256) },
        };
        try go_(r, k.fns.get(kind), g, .{ .x = 256 }, s, &la);
    }

    fn go_(r: *const runtime.Runtime, f: Function, grid: hl.Dim3, blk: hl.Dim3, s: abi.Stream, a: *hl.Args) Error!void {
        if (s == util.counting) return;
        try hl.launch(f, .{ .grid = grid, .block = blk }, .{ .r = r, .handle = s }, a);
    }
};

pub fn args(x: u64, xsc: u64, m: usize, kdim: usize, parts: []const Part, epi: Epi) Error!Args {
    if (m == 0 or m > std.math.maxInt(c_int) or parts.len == 0 or parts.len > most_parts or x % 16 != 0 or xsc % 4 != 0) return error.Invalid;
    if (epi == .swiglu and (parts.len != 2 or parts[0].n != parts[1].n)) return error.Invalid;
    var a: Args = .{
        .x = x,
        .xsc = xsc,
        .m = @intCast(m),
        .k = @intCast(kdim),
        .members = @intCast(parts.len),
        .epi = @backingInt(epi),
        .tiles = 0,
        .mem = undefined,
    };
    for (&a.mem) |*mem| mem.* = .{ .pack = 0, .cfold = 0, .out = 0, .global = 0, .n = 0, .ldo = 0, .tiles = 0 };
    var total: usize = 0;
    for (parts, 0..) |p, i| {
        if (!fits(p.n, kdim) or p.ldo < p.n or p.pack % 16 != 0 or p.cfold == 0 or p.cfold % 4 != 0) return error.Invalid;
        if (!(epi == .swiglu and i == 1)) total += p.n / 16;
        a.mem[i] = .{
            .pack = p.pack,
            .cfold = p.cfold,
            .out = p.out,
            .global = p.global,
            .n = @intCast(p.n),
            .ldo = @intCast(p.ldo),
            .tiles = @intCast(total),
        };
    }
    a.tiles = @intCast(total);
    return a;
}

fn ceilDiv(a: u32, b: u32) u32 {
    return (a + b - 1) / b;
}

test "nvfp4_fp8 ABI matches quant/nvfp4_fp8.hpp" {
    try std.testing.expectEqual(@as(usize, 40), @sizeOf(Member));
    try std.testing.expectEqual(@as(usize, 200), @sizeOf(Args));
    try std.testing.expectEqual(@as(usize, 16), @offsetOf(Args, "m"));
    try std.testing.expectEqual(@as(usize, 40), @offsetOf(Args, "mem"));
}

test "nvfp4_fp8 chooses pipelined A-in-LDS and BN=64 DTVB across all row counts" {
    try std.testing.expectEqual(Kind.f16, choose(1, .bf16));
    try std.testing.expectEqual(Kind.f16_pair, choose(16, .swiglu));
    try std.testing.expectEqual(Kind.f32, choose(17, .f32));
    try std.testing.expectEqual(Kind.f32_pair, choose(32, .swiglu));
    try std.testing.expectEqual(Kind.f64, choose(48, .bf16));
    try std.testing.expectEqual(Kind.f64_pair, choose(64, .swiglu));
    try std.testing.expectEqual(Kind.f96, choose(96, .f32));
    try std.testing.expectEqual(Kind.f96_pair, choose(80, .swiglu));
    try std.testing.expectEqual(Kind.f128, choose(128, .bf16));
    try std.testing.expectEqual(Kind.f128_pair, choose(112, .swiglu));
    try std.testing.expectEqual(Kind.f256, choose(160, .bf16));
    try std.testing.expectEqual(Kind.f256_pair, choose(192, .swiglu));
    try std.testing.expectEqual(Kind.f128, choose(240, .bf16));
    try std.testing.expectEqual(Kind.f128_pair, choose(256, .swiglu));
}

test "nvfp4_fp8 refuses missing column folds and invalid shapes" {
    const p: Part = .{ .pack = 64, .cfold = 64, .out = 64, .global = 1, .n = 202048, .ldo = 202048 };
    const ok = try args(64, 64, 240, 6656, &.{p}, .bf16);
    try std.testing.expectEqual(@as(c_int, 202048 / 16), ok.tiles);
    var no_cf = p;
    no_cf.cfold = 0;
    try std.testing.expectError(error.Invalid, args(64, 64, 64, 6656, &.{no_cf}, .bf16));
    try std.testing.expectError(error.Invalid, args(64, 64, 0, 6656, &.{p}, .bf16));
    try std.testing.expectError(error.Invalid, args(64, 64, 64, 6656, &.{p}, .swiglu));
}
