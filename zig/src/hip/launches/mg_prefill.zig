//! Muse Glimmer's NVFP4 prompt GEMMs on gfx12 (muse_glimmer/nvfp4_prefill.hip); FP8 arm opt-in, lossy, needs KL.

const std = @import("std");
const abi = @import("../abi.zig");
const runtime = @import("../runtime.zig");
const hl = @import("../launch.zig");
const caps = @import("../caps.zig");
const Module = @import("../module.zig").Module;
const Function = @import("../module.zig").Function;
const util = @import("util.zig");

pub const Error = runtime.Error;

/// nvfp4_prefill.hpp's Seg: one projection, columns [n0, n0 + n) of the launch's.
pub const Seg = extern struct {
    /// Codes (n, k/2), or the projection's records.
    w: u64,
    /// Group scales (n, k/16) e4m3; unused with records.
    s: u64 = 0,
    /// FP8 arm: (n) fp32 power-of-two column folds; unused by the exact arm.
    c: u64 = 0,
    /// (m, ldy) bf16, or fp32 when `Args.y_f32`.
    y: u64,
    s2: f32,
    ldy: c_int,
    n0: c_int,
    n: c_int,
};

/// nvfp4_prefill.hpp's Args.
pub const Args = extern struct {
    /// (m, ldx) bf16; FP8 arm: (m, k) e4m3 from `quantRows`.
    x: u64,
    /// FP8 arm: (m) row scales from `quantRows`.
    xsc: u64 = 0,
    seg: [4]Seg,
    ldx: c_int,
    m: c_int,
    n: c_int,
    k: c_int,
    nseg: c_int,
    y_f32: c_int = 0,
    rec: c_int = 0,
    pad: c_int = 0,
};

comptime {
    std.debug.assert(@sizeOf(Seg) == 48);
    std.debug.assert(@sizeOf(Args) == 240);
}

/// Output columns and rows a block, and its threads.
pub const block_n: c_int = 128;
pub const block_m: c_int = 256;
pub const threads: c_int = 512;
/// Threads a row of `quantRows`.
pub const quant_threads: c_int = 256;
/// K a staged step: 32 BF16 (exact) or 64 FP8; the decode lane's records hold 256 K a column tile.
pub const k_step: c_int = 32;
pub const k_step_fp8: c_int = 64;
pub const k_record: c_int = 256;

/// Which arm and epilogue a launch runs.
pub const Mode = struct { pair: bool = false, fp8: bool = false };

/// Why a launch is refused, by name.
pub const Refusal = error{
    NotGfx12,
    RowsBelowOne,
    ColumnsNotTiles,
    KNotSteps,
    RecordsKNot256,
    SegmentCount,
    SegmentNotTiles,
    SegmentsNotContiguous,
    SegmentOutput,
    PairNotGateAndUp,
    PairOutputNotBf16,
    ActivationStride,
    Fp8Scales,
    Fp8RowsOdd,
};

/// Every rule of the kernel's shapes, before a launch.
pub fn validate(a: Args, mode: Mode) Refusal!void {
    if (a.m < 1) return error.RowsBelowOne;
    if (a.n < block_n or @rem(a.n, block_n) != 0) return error.ColumnsNotTiles;
    const step = if (mode.fp8) k_step_fp8 else k_step;
    if (a.k < step or @rem(a.k, step) != 0) return error.KNotSteps;
    if (a.rec != 0 and @rem(a.k, k_record) != 0) return error.RecordsKNot256;
    if (a.nseg < 1 or a.nseg > 4) return error.SegmentCount;
    const unit: c_int = if (mode.fp8) 16 else 8; // 16-byte activation loads
    if (a.ldx < a.k or @rem(a.ldx, unit) != 0) return error.ActivationStride;
    if (mode.fp8 and a.xsc == 0) return error.Fp8Scales;
    if (mode.pair) {
        const half = @divTrunc(a.n, 2);
        const gate = a.seg[0];
        const up = a.seg[1];
        if (a.nseg != 2 or gate.n != half or up.n != half or gate.n0 != 0 or up.n0 != 0) return error.PairNotGateAndUp;
        if (gate.y == 0 or gate.ldy < half) return error.SegmentOutput;
        if (a.y_f32 != 0) return error.PairOutputNotBf16;
        if (mode.fp8 and (gate.c == 0 or up.c == 0)) return error.Fp8Scales;
        return;
    }
    var n0: c_int = 0;
    for (a.seg[0..@intCast(a.nseg)]) |s| {
        if (s.n < block_n or @rem(s.n, block_n) != 0) return error.SegmentNotTiles;
        if (s.n0 != n0) return error.SegmentsNotContiguous;
        if (s.y == 0 or s.ldy < s.n) return error.SegmentOutput;
        if (mode.fp8 and s.c == 0) return error.Fp8Scales;
        n0 += s.n;
    }
    if (n0 != a.n) return error.SegmentsNotContiguous;
}

/// The launch's grid: a block a 128 columns (64 features of SwiGLU) by 256 rows.
pub fn grid(a: Args) hl.Dim3 {
    return .{ .x = @intCast(@divTrunc(a.n, block_n)), .y = @intCast(@divTrunc(a.m + block_m - 1, block_m)) };
}

pub const Kernels = struct {
    gemm_bf16: Function,
    swiglu_bf16: Function,
    gemm_fp8: Function,
    swiglu_fp8: Function,
    quant_rows: Function,
    /// Built for a gfx12 chip; elsewhere every symbol has an empty body and each launch is refused.
    gfx12: bool,

    /// `mod` is the mg_prefill group's module, built for `arch`.
    pub fn load(mod: Module, arch: []const u8) Error!Kernels {
        const chip = caps.Caps.of(arch) orelse return error.Invalid;
        return .{
            .gemm_bf16 = try mod.function("tf_mg_pre_gemm_bf16"),
            .swiglu_bf16 = try mod.function("tf_mg_pre_swiglu_bf16"),
            .gemm_fp8 = try mod.function("tf_mg_pre_gemm_fp8"),
            .swiglu_fp8 = try mod.function("tf_mg_pre_swiglu_fp8"),
            .quant_rows = try mod.function("tf_mg_pre_quant_rows"),
            .gfx12 = chip.matrix == .wmma12,
        };
    }

    /// Exact arm: up to four projections of the rows, each into its own `Seg.y`.
    pub fn gemm(k: *const Kernels, r: *const runtime.Runtime, a: Args, s: abi.Stream) (Refusal || Error)!void {
        return k.with(r, k.gemm_bf16, a, .{}, s);
    }

    /// Exact arm: SwiGLU of seg[0] (gate) and seg[1] (up), `n` their columns together, bf16 out into seg[0].y.
    pub fn swiglu(k: *const Kernels, r: *const runtime.Runtime, a: Args, s: abi.Stream) (Refusal || Error)!void {
        return k.with(r, k.swiglu_bf16, a, .{ .pair = true }, s);
    }

    /// Opt-in, lossy: `gemm` on `quantRows`' e4m3 rows (`x`, `xsc`, ldx = k) and e4m3-folded weights (`Seg.c`).
    pub fn gemmFp8(k: *const Kernels, r: *const runtime.Runtime, a: Args, s: abi.Stream) (Refusal || Error)!void {
        return k.with(r, k.gemm_fp8, a, .{ .fp8 = true }, s);
    }

    /// Opt-in, lossy: `swiglu` on the FP8 arm's operands.
    pub fn swigluFp8(k: *const Kernels, r: *const runtime.Runtime, a: Args, s: abi.Stream) (Refusal || Error)!void {
        return k.with(r, k.swiglu_fp8, a, .{ .pair = true, .fp8 = true }, s);
    }

    /// Opt-in, lossy: rows of bf16 `x` (m, ldx) to e4m3 `q` (m, kdim) and fp32 `sc` (m), sc = amax / 448.
    pub fn quantRows(k: *const Kernels, r: *const runtime.Runtime, x: u64, ldx: c_int, m: c_int, kdim: c_int, q: u64, sc: u64, s: abi.Stream) (Refusal || Error)!void {
        if (!k.gfx12) return error.NotGfx12;
        if (m < 1) return error.RowsBelowOne;
        if (kdim < 2 or @rem(kdim, 2) != 0) return error.Fp8RowsOdd;
        if (ldx < kdim) return error.ActivationStride;
        var args: hl.Args = .{};
        try args.add(x);
        try args.add(ldx);
        try args.add(kdim);
        try args.add(q);
        try args.add(sc);
        try go(r, k.quant_rows, .{ .x = @intCast(m) }, .{ .x = @intCast(quant_threads) }, s, &args);
    }

    /// `f` (a served symbol, or a contract control built on the same tile) at the launch's geometry, after its rules.
    pub fn with(k: *const Kernels, r: *const runtime.Runtime, f: Function, a: Args, mode: Mode, s: abi.Stream) (Refusal || Error)!void {
        if (!k.gfx12) return error.NotGfx12;
        try validate(a, mode);
        var args: hl.Args = .{};
        try args.add(a);
        try go(r, f, grid(a), .{ .x = @intCast(threads) }, s, &args);
    }

    /// Launches on `s`; the counting stream runs nothing.
    fn go(r: *const runtime.Runtime, f: Function, g: hl.Dim3, b: hl.Dim3, s: abi.Stream, args: *hl.Args) Error!void {
        if (s == util.counting) return;
        try hl.launch(f, .{ .grid = g, .block = b }, .{ .r = r, .handle = s }, args);
    }
};

fn testArgs(n: []const c_int, m: c_int, k: c_int) Args {
    var a: Args = .{ .x = 1, .seg = undefined, .ldx = k, .m = m, .n = 0, .k = k, .nseg = @intCast(n.len) };
    for (&a.seg, 0..) |*s, i| {
        const w = if (i < n.len) n[i] else 0;
        s.* = .{ .w = 1, .y = 1, .s2 = 1, .ldy = w, .n0 = if (i < n.len) a.n else 0, .n = w };
        a.n += w;
    }
    return a;
}

test "mg_prefill refuses each invalid shape by name" {
    const v = validate;
    try v(testArgs(&.{ 4096, 256, 256, 4096 }, 8192, 6656), .{});
    try v(testArgs(&.{19968}, 1, 19968), .{});
    var a = testArgs(&.{ 128, 256 }, 300, 480);
    a.rec = 1;
    try std.testing.expectError(error.RecordsKNot256, v(a, .{}));
    a.k = 768;
    a.ldx = 768;
    try v(a, .{});
    try std.testing.expectError(error.RowsBelowOne, v(testArgs(&.{128}, 0, 256), .{}));
    try std.testing.expectError(error.KNotSteps, v(testArgs(&.{128}, 1, 48), .{}));
    try std.testing.expectError(error.KNotSteps, v(testArgs(&.{128}, 1, 96), .{ .fp8 = true }));
    try std.testing.expectError(error.SegmentNotTiles, v(testArgs(&.{ 64, 192 }, 1, 256), .{}));
    var bad = testArgs(&.{128}, 1, 256);
    bad.nseg = 5;
    try std.testing.expectError(error.SegmentCount, v(bad, .{}));
    bad = testArgs(&.{ 128, 128 }, 1, 256);
    bad.seg[1].n0 = 0;
    try std.testing.expectError(error.SegmentsNotContiguous, v(bad, .{}));
    bad = testArgs(&.{ 128, 128 }, 1, 256);
    bad.n = 384;
    try std.testing.expectError(error.ColumnsNotTiles, v(testArgs(&.{}, 1, 256), .{}));
    try std.testing.expectError(error.SegmentsNotContiguous, v(bad, .{}));
    bad = testArgs(&.{128}, 1, 256);
    bad.ldx = 260;
    try std.testing.expectError(error.ActivationStride, v(bad, .{}));
    try std.testing.expectError(error.Fp8Scales, v(testArgs(&.{128}, 1, 256), .{ .fp8 = true }));
}

test "mg_prefill's SwiGLU takes gate and up of equal width, bf16 out" {
    var a = testArgs(&.{ 19968, 19968 }, 8192, 6656);
    for (&a.seg) |*s| s.n0 = 0;
    try validate(a, .{ .pair = true });
    try std.testing.expectEqual(hl.Dim3{ .x = 312, .y = 32 }, grid(a));
    a.y_f32 = 1;
    try std.testing.expectError(error.PairOutputNotBf16, validate(a, .{ .pair = true }));
    a.y_f32 = 0;
    a.seg[1].n = 128;
    try std.testing.expectError(error.PairNotGateAndUp, validate(a, .{ .pair = true }));
}

test "mg_prefill's grid is a block a 128 columns by 256 rows" {
    const a = testArgs(&.{ 4096, 256, 256, 4096 }, 8191, 6656);
    try std.testing.expectEqual(hl.Dim3{ .x = 68, .y = 32 }, grid(a));
}
