//! EXL3 fp16 plain linears: the gfx12 WMMA tile for prompt rows, lane B's low-M kernels at 1..16, and INT8/Q6 HC.

const std = @import("std");
const Launcher = @import("../launches.zig").Launcher;
const Module = @import("../module.zig").Module;
const Function = @import("../module.zig").Function;
const util = @import("util.zig");
const moe = @import("exl3_moe.zig");
pub const norm = @import("exl3_hc_norm.zig");
const S = util.S;
const Args = util.Args;
const Error = util.Error;
const dim = util.dim;
const cdiv = util.cdiv;
const invalid = util.invalid;

/// Loaded INT8 and 6-bit affine HC decode functions from exl3.hip.
pub const HcFns = struct {
    gates_i8: [2]Function,
    norm_gates_i8: [2]Function,
    norm_gates_mix_i8_m1: [2]Function,
    norm_gates_mix_i8_wmma_m1: Function,
    mix_i8: [2]Function,
    plain_col_i8: [2]Function,
    plain_col_i8_m8: Function,
    plain_wmma_i8: Function,
    gates_q6: [2]Function,
    norm_gates_q6: [2]Function,
    mix_q6: [2]Function,
    gates_i8_wmma: Function,
    norm_gates_i8_wmma: Function,
    mix_i8_wmma: Function,
    gates_mix_i8_wmma: Function,
    norm_gates_mix_i8_wmma: Function,
    norm_gates_mix_i8_wmma_m64: Function,
    norm_gates_mix_router_i8_wmma: Function,
    norm_gates_mix_router_i8_wmma_m64: Function,

    pub fn load(m: Module) Error!HcFns {
        const buckets = [_]u32{ 1, 16 };
        var f: HcFns = undefined;
        inline for (buckets, 0..) |rm, j| {
            f.gates_i8[j] = try m.function(std.fmt.comptimePrint("tf_exl3_hc_gates_i8_m{d}", .{rm}));
            f.norm_gates_i8[j] = try m.function(std.fmt.comptimePrint("tf_exl3_hc_norm_gates_i8_m{d}", .{rm}));
            f.mix_i8[j] = try m.function(std.fmt.comptimePrint("tf_exl3_hc_mix_i8_m{d}", .{rm}));
            f.plain_col_i8[j] = try m.function(std.fmt.comptimePrint("tf_exl3_plain_col_i8_m{d}", .{rm}));
            f.gates_q6[j] = try m.function(std.fmt.comptimePrint("tf_exl3_hc_gates_q6_m{d}", .{rm}));
            f.norm_gates_q6[j] = try m.function(std.fmt.comptimePrint("tf_exl3_hc_norm_gates_q6_m{d}", .{rm}));
            f.mix_q6[j] = try m.function(std.fmt.comptimePrint("tf_exl3_hc_mix_q6_m{d}", .{rm}));
        }
        f.norm_gates_mix_i8_m1 = .{
            try m.function("tf_exl3_hc_norm_gates_mix_i8_m1_h"),
            try m.function("tf_exl3_hc_norm_gates_mix_i8_m1_b"),
        };
        f.norm_gates_mix_i8_wmma_m1 = try m.function("tf_exl3_hc_norm_gates_mix_i8_wmma_m1_b");
        f.gates_i8_wmma = try m.function("tf_exl3_hc_gates_i8_wmma_b");
        f.norm_gates_i8_wmma = try m.function("tf_exl3_hc_norm_gates_i8_wmma_b");
        f.mix_i8_wmma = try m.function("tf_exl3_hc_mix_i8_wmma_b");
        f.gates_mix_i8_wmma = try m.function("tf_exl3_hc_gates_mix_i8_wmma_b");
        f.norm_gates_mix_i8_wmma = try m.function("tf_exl3_hc_norm_gates_mix_i8_wmma_b");
        f.norm_gates_mix_i8_wmma_m64 = try m.function("tf_exl3_hc_norm_gates_mix_i8_wmma_m64_b");
        f.norm_gates_mix_router_i8_wmma = try m.function("tf_exl3_hc_norm_gates_mix_router_i8_wmma_b");
        f.norm_gates_mix_router_i8_wmma_m64 = try m.function("tf_exl3_hc_norm_gates_mix_router_i8_wmma_m64_b");
        f.plain_col_i8_m8 = try m.function("tf_exl3_plain_col_i8_m8");
        f.plain_wmma_i8 = try m.function("tf_exl3_plain_wmma_i8_b");
        return f;
    }
};

/// True when a plain FP16 linear takes the gfx12 128x128x64 FP16 WMMA tile (prefill rows, wide output, 64-aligned K).
pub fn usePlainW12(wmma12: bool, x: u64, w: u64, rows: usize, n: usize, k: usize) bool {
    return wmma12 and rows >= 16 and n >= 128 and k % 64 == 0 and x % 16 == 0 and w % 16 == 0;
}

/// Scalar wave-per-output fp16 linear: the reference the WMMA and vectorized plain kernels are checked against.
pub fn plainScalar(l: *const Launcher, x: u64, x_kind: c_int, w: u64, y: u64, y_kind: c_int, rows: usize, n: usize, k: usize, s: S) Error!void {
    const most: usize = std.math.maxInt(c_int);
    if (rows == 0 or n == 0 or k == 0 or rows > most or n > most or k > most) return invalid("exl3 plain");
    if (x_kind < 0 or x_kind > 2 or y_kind < 0 or y_kind > 2) return invalid("exl3 plain kinds");
    var a: Args = .{};
    try a.add(x);
    try a.add(x_kind);
    try a.add(w);
    try a.add(y);
    try a.add(y_kind);
    try a.add(@as(c_int, @intCast(rows)));
    try a.add(@as(c_int, @intCast(n)));
    try a.add(@as(c_int, @intCast(k)));
    try l.go(l.exl3.plain, dim(cdiv(n, 8), rows, 1), dim(256, 1, 1), 0, s, &a);
}

/// y [rows, n] = x [rows, k] . w [n, k] (fp16 as stored): the WMMA tile past 16 rows, else the low-M decode kernels.
pub fn plain(l: *const Launcher, x: u64, x_kind: c_int, w: u64, y: u64, y_kind: c_int, rows: usize, n: usize, k: usize, s: S) Error!void {
    if (rows <= 16 or !usePlainW12(l.dense.wmma12, x, w, rows, n, k)) return moe.plain(l, x, x_kind, w, y, y_kind, rows, n, k, s);
    const most: usize = std.math.maxInt(c_int);
    if (n > most or k > most or rows > most) return invalid("exl3 plain");
    if (x_kind < 0 or x_kind > 2 or y_kind < 0 or y_kind > 2) return invalid("exl3 plain kinds");
    var a: Args = .{};
    try a.add(x);
    try a.add(x_kind);
    try a.add(w);
    try a.add(y);
    try a.add(y_kind);
    try a.add(@as(c_int, @intCast(rows)));
    try a.add(@as(c_int, @intCast(n)));
    try a.add(@as(c_int, @intCast(k)));
    try l.go(l.exl3.plain_w12, dim(cdiv(n, 128), cdiv(rows, 128), 1), dim(256, 1, 1), 0, s, &a);
}

/// Per-128 sym INT8 plain linear (128T, K >= 1024, K % 128 == 0): bit-exact M=1 vs M>1 (e.g. ple.kv).
pub fn plainColI8(
    l: *const Launcher,
    x: u64,
    x_kind: c_int,
    w_q: u64,
    w_sc: u64,
    y: u64,
    y_kind: c_int,
    rows: usize,
    n: usize,
    k: usize,
    s: S,
) Error!void {
    const most: usize = std.math.maxInt(c_int);
    if (rows == 0 or n == 0 or k < 1024 or k % 128 != 0 or rows > most or n > most or k > most) return invalid("exl3 plain_col_i8");
    if (x % 16 != 0 or w_q % 16 != 0 or w_sc % 4 != 0 or x_kind < 0 or x_kind > 2 or y_kind < 0 or y_kind > 2) return invalid("exl3 plain_col_i8");
    var a: Args = .{};
    try a.add(x);
    try a.add(x_kind);
    try a.add(w_q);
    try a.add(w_sc);
    try a.add(y);
    try a.add(y_kind);
    try a.add(@as(c_int, @intCast(rows)));
    try a.add(@as(c_int, @intCast(n)));
    try a.add(@as(c_int, @intCast(k)));
    if (rows >= 2 and rows <= 8) {
        try l.go(l.exl3.hc.plain_col_i8_m8, dim(cdiv(n, 2), 1, 1), dim(128, 1, 1), 0, s, &a);
        return;
    }
    const rb: usize = @intFromBool(rows > 1);
    const gx: usize = if (rb == 0) n else cdiv(n, 4);
    const ry: usize = if (rb == 0) 1 else cdiv(rows, 16);
    try l.go(l.exl3.hc.plain_col_i8[rb], dim(gx, ry, 1), dim(128, 1, 1), 0, s, &a);
}

/// Fused INT8 hc.down + tf_fn_hc_gates (128T): per-128-block int8 weights + fp32 scales, bit-exact M=1 vs M=16.
pub fn hcGatesI8(
    l: *const Launcher,
    x: u64,
    x_kind: c_int,
    w_q: u64,
    w_sc: u64,
    act: u64,
    inject: u64,
    y_kind: c_int,
    rows: usize,
    n: usize,
    k: usize,
    low: usize,
    streams: usize,
    s: S,
) Error!void {
    const most: usize = std.math.maxInt(c_int);
    if (rows == 0 or n == 0 or k < 1024 or k % 128 != 0 or rows > most or n > most or k > most) return invalid("exl3 hc_gates_i8");
    if (x % 16 != 0 or w_q % 16 != 0 or w_sc % 4 != 0 or x_kind < 0 or x_kind > 2 or y_kind < 0 or y_kind > 2) return invalid("exl3 hc_gates_i8");
    var a: Args = .{};
    try a.add(x);
    try a.add(x_kind);
    try a.add(w_q);
    try a.add(w_sc);
    try a.add(act);
    try a.add(inject);
    try a.add(y_kind);
    try a.add(@as(c_int, @intCast(rows)));
    try a.add(@as(c_int, @intCast(n)));
    try a.add(@as(c_int, @intCast(k)));
    try a.add(@as(c_int, @intCast(low)));
    try a.add(@as(c_int, @intCast(streams)));
    const rb: usize = @intFromBool(rows > 1);
    const gx: usize = n;
    const ry: usize = if (rb == 0) 1 else cdiv(rows, 16);
    try l.go(l.exl3.hc.gates_i8[rb], dim(gx, ry, 1), dim(128, 1, 1), 0, s, &a);
}

/// Rows up to this run hc_norm_gates_i8's M=1 kernel a grid row each (same bytes; beats the M=16 tile at 2..16).
pub const hc_norm_m1_rows_most: usize = 16;

/// Fused hc_norm + INT8 hc.down + silu/2*sigmoid (128T, dims=2048, streams=4): NC=2 at M=1, bit-exact M=1 vs M=16.
pub fn hcNormGatesI8(
    l: *const Launcher,
    h_in: u64,
    branch: u64,
    inj_in: u64,
    h_out: u64,
    x_out: u64,
    scale: u64,
    eps: f32,
    w_q: u64,
    w_sc: u64,
    act: u64,
    inj_out: u64,
    kind: c_int,
    rows: usize,
    n: usize,
    low: usize,
    s: S,
) Error!void {
    const tile16 = rows > hc_norm_m1_rows_most;
    return hcNormGatesI8On(l, h_in, branch, inj_in, h_out, x_out, scale, eps, w_q, w_sc, act, inj_out, kind, rows, n, low, tile16, s);
}

/// hcNormGatesI8 on a chosen kernel: the M=16 tile, or the M=1 kernel with one grid row a row (the same bytes).
pub fn hcNormGatesI8On(
    l: *const Launcher,
    h_in: u64,
    branch: u64,
    inj_in: u64,
    h_out: u64,
    x_out: u64,
    scale: u64,
    eps: f32,
    w_q: u64,
    w_sc: u64,
    act: u64,
    inj_out: u64,
    kind: c_int,
    rows: usize,
    n: usize,
    low: usize,
    tile16: bool,
    s: S,
) Error!void {
    const most: usize = std.math.maxInt(c_int);
    if (rows == 0 or n == 0 or rows > most or n > most or low > most) return invalid("exl3 hc_norm_gates_i8");
    if (h_in % 16 != 0 or x_out % 16 != 0 or w_q % 16 != 0 or w_sc % 4 != 0 or scale % 16 != 0) return invalid("exl3 hc_norm_gates_i8");
    if ((branch != 0 and (branch % 16 != 0 or inj_in == 0)) or (h_out != 0 and h_out % 16 != 0) or kind < 1 or kind > 2) return invalid("exl3 hc_norm_gates_i8");
    var a: Args = .{};
    try a.add(h_in);
    try a.add(branch);
    try a.add(inj_in);
    try a.add(h_out);
    try a.add(x_out);
    try a.add(scale);
    try a.add(eps);
    try a.add(w_q);
    try a.add(w_sc);
    try a.add(act);
    try a.add(inj_out);
    try a.add(kind);
    try a.add(@as(c_int, @intCast(rows)));
    try a.add(@as(c_int, @intCast(n)));
    try a.add(@as(c_int, @intCast(low)));
    const rb: usize = @intFromBool(tile16);
    const gx: usize = if (rb == 0) (if (low == 256 and n == 260) 128 else cdiv(n, 2)) else cdiv(n, 4);
    const ry: usize = if (rb == 0) rows else cdiv(rows, 16);
    try l.go(l.exl3.hc.norm_gates_i8[rb], dim(gx, ry, 1), dim(128, 1, 1), 0, s, &a);
}

/// Fused INT8 hc.up + tf_fn_hc_mix (256T, 16 dims/WG, 16 lanes/dim, streams <= 4): bit-exact M=1 vs M=16.
pub fn hcMixI8(
    l: *const Launcher,
    act: u64,
    x_kind: c_int,
    w_q: u64,
    w_sc: u64,
    x_streams: u64,
    mixed: u64,
    y_kind: c_int,
    rows: usize,
    streams: usize,
    dims: usize,
    k: usize,
    s: S,
) Error!void {
    const most: usize = std.math.maxInt(c_int);
    if (rows == 0 or dims == 0 or streams == 0 or streams > 4 or k == 0 or k % 128 != 0) return invalid("exl3 hc_mix_i8");
    if (rows > most or dims > most or k > most or act % 16 != 0 or w_q % 16 != 0 or w_sc % 4 != 0) return invalid("exl3 hc_mix_i8");
    if (x_kind < 0 or x_kind > 2 or y_kind < 0 or y_kind > 2) return invalid("exl3 hc_mix_i8");
    var a: Args = .{};
    try a.add(act);
    try a.add(x_kind);
    try a.add(w_q);
    try a.add(w_sc);
    try a.add(x_streams);
    try a.add(mixed);
    try a.add(y_kind);
    try a.add(@as(c_int, @intCast(rows)));
    try a.add(@as(c_int, @intCast(streams)));
    try a.add(@as(c_int, @intCast(dims)));
    try a.add(@as(c_int, @intCast(k)));
    const rb: usize = @intFromBool(rows > 1);
    const ry: usize = if (rb == 0) 1 else cdiv(rows, 16);
    try l.go(l.exl3.hc.mix_i8[rb], dim(cdiv(dims, 16), ry, 1), dim(256, 1, 1), 0, s, &a);
}

/// Fused 6-bit affine hc.down + tf_fn_hc_gates (128T): per-32 lo4+hi2 + half2(sc,mn), bit-exact M=1 vs M=16.
pub fn hcGatesQ6(
    l: *const Launcher,
    x: u64,
    x_kind: c_int,
    w_lo: u64,
    w_hi: u64,
    w_sc: u64,
    act: u64,
    inject: u64,
    y_kind: c_int,
    rows: usize,
    n: usize,
    k: usize,
    low: usize,
    streams: usize,
    s: S,
) Error!void {
    const most: usize = std.math.maxInt(c_int);
    if (rows == 0 or n == 0 or k < 1024 or k % 128 != 0 or rows > most or n > most or k > most) return invalid("exl3 hc_gates_q6");
    if (x % 16 != 0 or w_lo % 8 != 0 or w_hi % 4 != 0 or w_sc % 4 != 0 or x_kind < 0 or x_kind > 2 or y_kind < 0 or y_kind > 2) return invalid("exl3 hc_gates_q6");
    var a: Args = .{};
    try a.add(x);
    try a.add(x_kind);
    try a.add(w_lo);
    try a.add(w_hi);
    try a.add(w_sc);
    try a.add(act);
    try a.add(inject);
    try a.add(y_kind);
    try a.add(@as(c_int, @intCast(rows)));
    try a.add(@as(c_int, @intCast(n)));
    try a.add(@as(c_int, @intCast(k)));
    try a.add(@as(c_int, @intCast(low)));
    try a.add(@as(c_int, @intCast(streams)));
    const rb: usize = @intFromBool(rows > 1);
    const gx: usize = if (rb == 0) cdiv(n, 2) else cdiv(n, 4);
    const ry: usize = if (rb == 0) 1 else cdiv(rows, 16);
    try l.go(l.exl3.hc.gates_q6[rb], dim(gx, ry, 1), dim(128, 1, 1), 0, s, &a);
}

/// Fused hc_norm + 6-bit affine hc.down + silu/2*sigmoid (128T, dims=2048, streams=4): bit-exact M=1 vs M=16.
pub fn hcNormGatesQ6(
    l: *const Launcher,
    h_in: u64,
    branch: u64,
    inj_in: u64,
    h_out: u64,
    x_out: u64,
    scale: u64,
    eps: f32,
    w_lo: u64,
    w_hi: u64,
    w_sc: u64,
    act: u64,
    inj_out: u64,
    kind: c_int,
    rows: usize,
    n: usize,
    low: usize,
    s: S,
) Error!void {
    const most: usize = std.math.maxInt(c_int);
    if (rows == 0 or n == 0 or rows > most or n > most or low > most) return invalid("exl3 hc_norm_gates_q6");
    if (h_in % 16 != 0 or x_out % 16 != 0 or w_lo % 8 != 0 or w_hi % 4 != 0 or w_sc % 4 != 0 or scale % 16 != 0) return invalid("exl3 hc_norm_gates_q6");
    if ((branch != 0 and (branch % 16 != 0 or inj_in == 0)) or (h_out != 0 and h_out % 16 != 0) or kind < 1 or kind > 2) return invalid("exl3 hc_norm_gates_q6");
    var a: Args = .{};
    try a.add(h_in);
    try a.add(branch);
    try a.add(inj_in);
    try a.add(h_out);
    try a.add(x_out);
    try a.add(scale);
    try a.add(eps);
    try a.add(w_lo);
    try a.add(w_hi);
    try a.add(w_sc);
    try a.add(act);
    try a.add(inj_out);
    try a.add(kind);
    try a.add(@as(c_int, @intCast(rows)));
    try a.add(@as(c_int, @intCast(n)));
    try a.add(@as(c_int, @intCast(low)));
    const rb: usize = @intFromBool(rows > 1);
    const gx: usize = if (rb == 0) (if (low == 256 and n == 260) 128 else cdiv(n, 2)) else cdiv(n, 4);
    const ry: usize = if (rb == 0) 1 else cdiv(rows, 16);
    try l.go(l.exl3.hc.norm_gates_q6[rb], dim(gx, ry, 1), dim(128, 1, 1), 0, s, &a);
}

/// Fused 6-bit affine hc.up + tf_fn_hc_mix (256T, 16 dims/WG, 16 lanes/dim, streams <= 4): bit-exact M=1 vs M=16.
pub fn hcMixQ6(
    l: *const Launcher,
    act: u64,
    x_kind: c_int,
    w_lo: u64,
    w_hi: u64,
    w_sc: u64,
    x_streams: u64,
    mixed: u64,
    y_kind: c_int,
    rows: usize,
    streams: usize,
    dims: usize,
    k: usize,
    s: S,
) Error!void {
    const most: usize = std.math.maxInt(c_int);
    if (rows == 0 or dims == 0 or streams == 0 or streams > 4 or k == 0 or k % 128 != 0) return invalid("exl3 hc_mix_q6");
    if (rows > most or dims > most or k > most or act % 16 != 0 or w_lo % 8 != 0 or w_hi % 4 != 0 or w_sc % 4 != 0) return invalid("exl3 hc_mix_q6");
    if (x_kind < 0 or x_kind > 2 or y_kind < 0 or y_kind > 2) return invalid("exl3 hc_mix_q6");
    var a: Args = .{};
    try a.add(act);
    try a.add(x_kind);
    try a.add(w_lo);
    try a.add(w_hi);
    try a.add(w_sc);
    try a.add(x_streams);
    try a.add(mixed);
    try a.add(y_kind);
    try a.add(@as(c_int, @intCast(rows)));
    try a.add(@as(c_int, @intCast(streams)));
    try a.add(@as(c_int, @intCast(dims)));
    try a.add(@as(c_int, @intCast(k)));
    const rb: usize = @intFromBool(rows > 1);
    const ry: usize = if (rb == 0) 1 else cdiv(rows, 16);
    try l.go(l.exl3.hc.mix_q6[rb], dim(cdiv(dims, 16), ry, 1), dim(256, 1, 1), 0, s, &a);
}

/// Zeroed device workspace bytes for zero-spin-wait HC fusion (512B self-clearing flags + 2*16*4128 fp32 partials).
pub const hc_fuse_work_bytes: usize = 512 + (68 * 1024 + 68 * 1024) * @sizeOf(f32);

/// Maximum rows tiled in one hcGatesI8Wmma call (7 tiles * 17 flags = 119 <= 128 flags, 488 KB <= hc_fuse_work_bytes).
pub const hc_wmma_max_rows: usize = 7 * 16;

/// Matches HcGatesWmmaArgs in plain_hc_wmma_i8.hpp.
pub const HcGatesWmmaArgs = extern struct {
    x: u64,
    dn_q: u64,
    dn_sc: u64,
    act: u64,
    inj_out: u64,
    work: u64,
    rows: c_int,
    n_down: c_int,
};

/// GFX12 BF16 WMMA INT8 W_down + gates tiled by 16 rows for M=1..112 (dims=2048, streams=4, low=256, zero spin-waits).
pub fn hcGatesI8Wmma(l: *const Launcher, arg: HcGatesWmmaArgs, s: S) Error!void {
    if (!l.dense.wmma12 or !l.hc_i8) return invalid("exl3 hc_gates_i8_wmma arch");
    if (arg.rows <= 0 or @as(usize, @intCast(arg.rows)) > hc_wmma_max_rows or
        (arg.n_down != 256 and arg.n_down != 260)) return invalid("exl3 hc_gates_wmma");
    if (arg.x % 16 != 0 or arg.dn_q % 16 != 0 or arg.dn_sc % 4 != 0 or arg.act == 0 or arg.act % 16 != 0 or
        arg.work == 0 or arg.work % 128 != 0 or (arg.inj_out != 0 and arg.n_down != 260))
        return invalid("exl3 hc_gates_wmma align");
    var a: Args = .{};
    try a.add(arg);
    const gx: usize = cdiv(@as(usize, @intCast(arg.n_down)), 16);
    const gz: usize = cdiv(@as(usize, @intCast(arg.rows)), 16);
    try l.go(l.exl3.hc.gates_i8_wmma, dim(gx, 4, gz), dim(256, 1, 1), 0, s, &a);
}

/// Most rows hcGatesMixI8Wmma takes: one row tile, so the 64 mix WGs wait on one tile's gates.
pub const hc_gates_mix_max_rows: usize = 16;

/// Matches HcGatesMixWmmaArgs<HcGatesWmmaArgs> in plain_hc_wmma_i8.hpp.
pub const HcGatesMixWmmaArgs = extern struct {
    gates: HcGatesWmmaArgs,
    up_q: u64,
    up_sc: u64,
    mixed: u64,
    tap_rings: u64 = 0,
    tap_pos: u64 = 0,
    tap_slot: c_int = 0,
    tap_n: c_int = 0,
    tap_rows: c_int = 0,
    tap_pad: c_int = 0,
};

/// hcGatesI8Wmma then hcMixI8Wmma (mixing `gates.x`) in one launch for M=1..16: the same bytes, one launch fewer.
pub fn hcGatesMixI8Wmma(l: *const Launcher, arg: HcGatesMixWmmaArgs, s: S) Error!void {
    const g = arg.gates;
    if (!l.dense.wmma12 or !l.hc_i8) return invalid("exl3 hc_gates_mix_i8_wmma arch");
    if (g.rows <= 0 or @as(usize, @intCast(g.rows)) > hc_gates_mix_max_rows or (g.n_down != 256 and g.n_down != 260))
        return invalid("exl3 hc_gates_mix_wmma");
    if (g.x % 16 != 0 or g.dn_q % 16 != 0 or g.dn_sc % 4 != 0 or g.act == 0 or g.act % 16 != 0 or
        g.work == 0 or g.work % 128 != 0 or (g.inj_out != 0 and g.n_down != 260) or
        arg.up_q % 16 != 0 or arg.up_sc % 4 != 0 or arg.mixed % 16 != 0)
        return invalid("exl3 hc_gates_mix_wmma align");
    var a: Args = .{};
    try a.add(arg);
    try l.go(l.exl3.hc.gates_mix_i8_wmma, dim(gatesMixBlocks(g.n_down), 1, 1), dim(256, 1, 1), 0, s, &a);
}

/// The gates+mix launch's blocks: 4 streams of cdiv(n_down, 16) gates tiles, then 64 mix blocks of 32 dims.
pub fn gatesMixBlocks(n_down: c_int) usize {
    return 4 * cdiv(@as(usize, @intCast(n_down)), 16);
}

/// GFX12 BF16 WMMA INT8 W_up + sigmoid mix tiled by 16 rows (dims=2048, streams=4, low=256, 44 VGPRs).
pub fn hcMixI8Wmma(l: *const Launcher, act: u64, up_q: u64, up_sc: u64, x_streams: u64, mixed: u64, rows: usize, s: S) Error!void {
    const most: usize = std.math.maxInt(c_int);
    if (!l.dense.wmma12 or !l.hc_i8) return invalid("exl3 hc_mix_i8_wmma arch");
    if (rows == 0 or rows > most or act % 16 != 0 or up_q % 16 != 0 or up_sc % 4 != 0 or
        x_streams % 16 != 0 or mixed % 16 != 0) return invalid("exl3 hc_mix_wmma");
    var a: Args = .{};
    try a.add(act);
    try a.add(up_q);
    try a.add(up_sc);
    try a.add(x_streams);
    try a.add(mixed);
    try a.add(@as(c_int, @intCast(rows)));
    try l.go(l.exl3.hc.mix_i8_wmma, dim(64, cdiv(rows, 16), 1), dim(256, 1, 1), 0, s, &a);
}

/// Re-lays row-major int8 W_down [n_down, 8192] (n_down = 256|260) into GFX12 WMMA 512B coalesced wave bursts.
pub fn packDownW12(src: []const u8, dst: []u8, n_down: usize) void {
    const k: usize = 8192;
    std.debug.assert(src.len == n_down * k and dst.len == n_down * k);
    for (0..16) |p| {
        for (0..(k / 32)) |k32| {
            for (0..32) |lane| {
                const wm_c = lane & 15;
                const wm_h = lane >> 4;
                const row = p * 16 + wm_c;
                const out = p * k * 16 + (k32 * 32 + lane) * 16;
                const in0 = row * k + k32 * 32 + 8 * wm_h;
                @memcpy(dst[out..][0..8], src[in0..][0..8]);
                @memcpy(dst[out + 8 ..][0..8], src[in0 + 16 ..][0..8]);
            }
        }
    }
    if (n_down > 256) @memcpy(dst[256 * k ..], src[256 * k ..]);
}

/// Re-lays row-major int8 W_up [8192, 256] into GFX12 WMMA 512B coalesced wave bursts [q][p][s][d_pair][lane].
pub fn packUpW12(src: []const u8, dst: []u8) void {
    const dims: usize = 2048;
    const low: usize = 256;
    std.debug.assert(src.len == 4 * dims * low and dst.len == 4 * dims * low);
    for (0..2) |q| {
        for (0..16) |p| {
            for (0..4) |s| {
                for (0..32) |dp| {
                    for (0..32) |lane| {
                        const wm_c = lane & 15;
                        const wm_h = lane >> 4;
                        const dl_a = q * 1024 + dp * 32 + wm_c;
                        const out = (q * 16 + p) * 65536 + (s * 32 + dp) * 512 + lane * 16;
                        const in_a = (s * dims + dl_a) * low + p * 16 + 8 * wm_h;
                        const in_b = (s * dims + dl_a + 16) * low + p * 16 + 8 * wm_h;
                        @memcpy(dst[out..][0..8], src[in_a..][0..8]);
                        @memcpy(dst[out + 8 ..][0..8], src[in_b..][0..8]);
                    }
                }
            }
        }
    }
}

const hc_mix = @import("exl3_hc_mix.zig");
pub const HcNormGatesMixArgs = hc_mix.HcNormGatesMixArgs;
pub const hcNormGatesMixI8 = hc_mix.hcNormGatesMixI8;
pub const hcNormGatesMixI8Wmma = hc_mix.hcNormGatesMixI8Wmma;

test "exl3 plain: the WMMA tile takes wide prompt products only" {
    try std.testing.expect(usePlainW12(true, 0x1000, 0x2000, 1024, 10240, 2048));
    try std.testing.expect(usePlainW12(true, 0x1000, 0x2000, 16, 128, 64));
    try std.testing.expect(!usePlainW12(false, 0x1000, 0x2000, 1024, 10240, 2048));
    try std.testing.expect(!usePlainW12(true, 0x1000, 0x2000, 8, 10240, 2048));
    try std.testing.expect(!usePlainW12(true, 0x1000, 0x2000, 1024, 40, 8192));
    try std.testing.expect(!usePlainW12(true, 0x1000, 0x2000, 1024, 10240, 96));
    try std.testing.expect(!usePlainW12(true, 0x1008, 0x2000, 1024, 10240, 2048));
}

pub fn plainColWmmaI8(l: *const Launcher, x: u64, w_q: u64, w_sc: u64, y: u64, rows: usize, n: usize, k: usize, s: S) Error!void {
    if (!l.dense.wmma12 or !l.hc_i8 or rows == 0 or rows > 128 or n == 0 or n % 16 != 0 or k == 0 or k % 256 != 0)
        return invalid("exl3 plain_wmma_i8");
    var a: Args = .{};
    try a.add(x);
    try a.add(w_q);
    try a.add(w_sc);
    try a.add(y);
    try a.add(@as(c_int, @intCast(rows)));
    try a.add(@as(c_int, @intCast(n)));
    try a.add(@as(c_int, @intCast(k)));
    try l.go(l.exl3.hc.plain_wmma_i8, dim(n / 16, cdiv(rows, 16), 1), dim(256, 1, 1), 0, s, &a);
}

pub fn packColW12(src: []const u8, dst: []u8, rows: usize, k: usize) void {
    std.debug.assert(rows % 16 == 0 and k % 32 == 0 and src.len == rows * k and dst.len == rows * k);
    for (0..(rows / 16)) |p| for (0..(k / 32)) |k32| for (0..32) |lane| {
        const row = p * 16 + (lane & 15);
        const out = p * k * 16 + (k32 * 32 + lane) * 16;
        const in0 = row * k + k32 * 32 + 8 * (lane >> 4);
        @memcpy(dst[out..][0..8], src[in0..][0..8]);
        @memcpy(dst[out + 8 ..][0..8], src[in0 + 16 ..][0..8]);
    };
}
