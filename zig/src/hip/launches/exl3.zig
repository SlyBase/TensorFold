//! EXL3 low-M decode (M = 1..16+): rotations, zero-LDS dense/grouped linear, Split-K, routed, and MoE (mul1).

const std = @import("std");
const runtime = @import("../runtime.zig");
const Launcher = @import("../launches.zig").Launcher;
const Module = @import("../module.zig").Module;
const Function = @import("../module.zig").Function;
const util = @import("util.zig");
const moe = @import("exl3_moe.zig");
const fp16 = @import("exl3_plain.zig");
pub const mm16 = @import("exl3_mm16.zig");
pub const m5 = @import("exl3_m5.zig");
const S = util.S;
const Args = util.Args;
const Error = util.Error;
const dim = util.dim;
const cdiv = util.cdiv;
const invalid = util.invalid;

pub const ExpertsArgs = moe.ExpertsArgs;
pub const FusedGateUpM1Args = moe.FusedGateUpM1Args;
pub const FusedDownM1Args = moe.FusedDownM1Args;
pub const DownSk2M1Args = moe.DownSk2M1Args;
pub const FusedGateUpVerifyArgs = moe.FusedGateUpVerifyArgs;
pub const FusedDownVerifyArgs = moe.FusedDownVerifyArgs;
pub const Route = moe.Route;
pub const stored = moe.stored;
pub const expertWords = moe.expertWords;
pub const rotInRouted = moe.rotInRouted;
pub const linearRouted = moe.linearRouted;
pub const plain = fp16.plain;
pub const plainScalar = fp16.plainScalar;
pub const usePlainW12 = fp16.usePlainW12;
pub const plainHcGates = moe.plainHcGates;
pub const plainHcMix = moe.plainHcMix;
pub const hcGatesI8 = fp16.hcGatesI8;
pub const hc_plain = fp16;
pub const hcNormGatesI8 = fp16.hcNormGatesI8;
pub const hcMixI8 = fp16.hcMixI8;
pub const plainColI8 = fp16.plainColI8;
pub const plainColWmmaI8 = fp16.plainColWmmaI8;
pub const hcGatesQ6 = fp16.hcGatesQ6;
pub const hcNormGatesQ6 = fp16.hcNormGatesQ6;
pub const hcMixQ6 = fp16.hcMixQ6;
pub const plainPair = moe.plainPair;
/// The low-M fp16 linear at any row count (a row sums alike in every batch).
pub const plainRows = moe.plain;
pub const moeSelectGroup = moe.moeSelectGroup;
pub const expertsRotIn = moe.expertsRotIn;
pub const expertsGateUp = moe.expertsGateUp;
pub const expertsGateUpEpilogue = moe.expertsGateUpEpilogue;
pub const expertsDown = moe.expertsDown;
pub const moeGateUpFusedM1 = moe.moeGateUpFusedM1;
pub const moeDownFusedM1 = moe.moeDownFusedM1;
pub const moeDownSk2M1 = moe.moeDownSk2M1;
pub const moeFinishCombineM1 = moe.moeFinishCombineM1;
pub const moeCombineM1 = moe.moeCombineM1;
pub const moeGateUpFusedM4 = moe.moeGateUpFusedM4;
pub const moeDownFusedM4 = moe.moeDownFusedM4;
pub const moeGateUpFusedM16 = moe.moeGateUpFusedM16;
pub const verify_most_rows = moe.verify_most_rows;

/// The trellis widths with a linear (half-bits a weight, 2 to 8 bits), and the waves a block splits N over.
pub const widths = [_]u32{ 4, 6, 8, 10, 12, 16 };
pub const wave_counts = [_]u32{ 4, 8 };
/// Widths with low-M grouped multi-matrix kernels (4, 6 and 8 bpw).
pub const group_widths = [_]u32{ 8, 10, 12, 16 };
/// Row buckets for low-M grouped dense, 512T dense, and MoE kernels.
pub const row_buckets = [_]u32{ 1, 4, 16 };
/// Row buckets for vectorized FP16 plain linear kernels (1 row vs 2..16-row chunks).
pub const plain_row_buckets = [_]u32{ 1, 16 };

/// Grouped input rotation arguments (up to 4 matrices sharing input x); matches Exl3RotGroupArgs in dense.hpp.
pub const RotGroupArgs = extern struct {
    x: u64,
    suh: [4]u64 = @splat(0),
    xh: [4]u64 = @splat(0),
    x_kind: c_int,
    k: c_int,
};

/// Grouped multi-matrix linear arguments (up to 4 matrices); matches Exl3GroupArgs in dense.hpp.
pub const GroupArgs = extern struct {
    xh: [4]u64 = @splat(0),
    t: [4]u64 = @splat(0),
    stride_k: [4]c_longlong = @splat(0),
    stride_nb: [4]c_longlong = @splat(0),
    svh: [4]u64 = @splat(0),
    y: [4]u64 = @splat(0),
    z: [4]u64 = @splat(0),
    n: [4]c_int = @splat(0),
    nb_prefix: [5]c_int = @splat(0),
    y_kind: c_int = 0,
    m: c_int = 0,
    k: c_int = 0,
    sk: c_int = 1,
    count: c_int = 0,
};

pub const Fns = struct {
    rot_in: Function,
    rot_routed: Function,
    rot_group: Function,
    finish_sk: Function,
    plain: Function,
    plain_w12: Function,
    plain_col: [plain_row_buckets.len]Function,
    plain_col4: [2]Function,
    plain_row: [plain_row_buckets.len]Function,
    plain_hc_gates: [plain_row_buckets.len]Function,
    plain_hc_mix: [plain_row_buckets.len]Function,
    hc: fp16.HcFns,
    plain_pair: [plain_row_buckets.len]Function,
    linear: [widths.len][wave_counts.len]Function,
    linear_routed: [widths.len]Function,
    group: [group_widths.len][row_buckets.len]Function,
    group_sk: [group_widths.len][row_buckets.len]Function,
    dense_sk: [group_widths.len][row_buckets.len]Function,
    dense_rot_sk: [group_widths.len][row_buckets.len]Function,
    dense_wide: [group_widths.len][row_buckets.len]Function,
    moe_select_group: Function,
    moe_select_group_m128: Function,
    experts_rot_in: Function,
    experts_gateup: [row_buckets.len]Function,
    experts_gateup_epilogue: Function,
    experts_down: [row_buckets.len]Function,
    moe_gateup_fused_m1: Function,
    moe_down_fused_m1: Function,
    moe_down_sk2_m1: Function,
    moe_finish_combine_m1: Function,
    moe_combine_m1: Function,
    moe_gateup_fused_m4: Function,
    moe_down_fused_m4: Function,
    moe_gateup_fused_m16: Function,
    mm16: mm16.Fns,
    m5: m5.Fns,
    /// Zero-initialized arrival counters: [0..2048) main, [2048] router, [2560..4096) aux_stream.
    flags: u64 = 0,
    pub const flags_cap: usize = 2048;
    pub const router_flag: usize = flags_cap;
    pub const aux_flags: usize = 2560;
    const flags_total: usize = 4096;
    pub fn initFlags(f: *Fns, r: *const runtime.Runtime) Error!void {
        var ptr: ?*anyopaque = null;
        if (r.api.hipMalloc(&ptr, flags_total * @sizeOf(u32)) != 0) return error.HipFailed;
        errdefer _ = r.api.hipFree(ptr);
        if (r.api.hipMemset(ptr, 0, flags_total * @sizeOf(u32)) != 0) return error.HipFailed;
        try f.m5.initAux(r);
        f.flags = @intFromPtr(ptr);
    }
    pub fn deinitFlags(f: *Fns, r: *const runtime.Runtime) void {
        f.m5.deinitAux(r);
        if (f.flags != 0) {
            _ = r.api.hipFree(@ptrFromInt(f.flags));
            f.flags = 0;
        }
    }
    pub fn load(m: Module) Error!Fns {
        @setEvalBranchQuota(200_000);
        var f: Fns = .{
            .rot_in = try m.function("tf_exl3_rot_in"),
            .rot_routed = try m.function("tf_exl3_rot_in_routed"),
            .rot_group = try m.function("tf_exl3_rot_group"),
            .finish_sk = try m.optionalFunction("tf_exl3_finish_sk"),
            .plain = try m.function("tf_exl3_plain"),
            .plain_w12 = try m.optionalFunction("tf_exl3_plain_w12"),
            .plain_col = undefined,
            .plain_col4 = .{ try m.optionalFunction("tf_exl3_plain_col4_m8"), try m.optionalFunction("tf_exl3_plain_col4_m16") },
            .plain_row = undefined,
            .plain_hc_gates = undefined,
            .plain_hc_mix = undefined,
            .hc = try fp16.HcFns.load(m),
            .plain_pair = undefined,
            .linear = undefined,
            .linear_routed = undefined,
            .group = undefined,
            .group_sk = undefined,
            .dense_sk = undefined,
            .dense_rot_sk = undefined,
            .dense_wide = undefined,
            .moe_select_group = try m.optionalFunction("tf_exl3_moe_select_group"),
            .moe_select_group_m128 = try m.optionalFunction("tf_exl3_moe_select_group_m128"),
            .experts_rot_in = try m.optionalFunction("tf_exl3_experts_rot_in"),
            .experts_gateup = undefined,
            .experts_gateup_epilogue = try m.optionalFunction("tf_exl3_experts_gateup_epilogue"),
            .experts_down = undefined,
            .moe_gateup_fused_m1 = try m.optionalFunction("tf_exl3_moe_gateup_fused_m1"),
            .moe_down_fused_m1 = try m.optionalFunction("tf_exl3_moe_down_fused_m1"),
            .moe_down_sk2_m1 = try m.optionalFunction("tf_exl3_moe_down_sk2_m1"),
            .moe_finish_combine_m1 = try m.optionalFunction("tf_exl3_moe_finish_combine_m1"),
            .moe_combine_m1 = try m.optionalFunction("tf_exl3_moe_combine_m1"),
            .moe_gateup_fused_m4 = try m.optionalFunction("tf_exl3_moe_gateup_fused_m4"),
            .moe_down_fused_m4 = try m.optionalFunction("tf_exl3_moe_down_fused_m4"),
            .moe_gateup_fused_m16 = try m.optionalFunction("tf_exl3_moe_gateup_fused_m16"),
            .mm16 = try mm16.Fns.load(m),
            .m5 = try m5.Fns.load(m),
        };
        inline for (widths, 0..) |k2, i| {
            inline for (wave_counts, 0..) |wk, j| {
                f.linear[i][j] = try m.function(std.fmt.comptimePrint("tf_exl3_linear_k{d}_w{d}", .{ k2, wk }));
            }
            f.linear_routed[i] = try m.function(std.fmt.comptimePrint("tf_exl3_linear_routed_k{d}", .{k2}));
        }
        inline for (group_widths, 0..) |k2, i| inline for (row_buckets, 0..) |rm, j| {
            f.group[i][j] = try m.function(std.fmt.comptimePrint("tf_exl3_group_k{d}_m{d}", .{ k2, rm }));
            f.group_sk[i][j] = try m.function(std.fmt.comptimePrint("tf_exl3_group_sk_k{d}_m{d}", .{ k2, rm }));
        };
        inline for (plain_row_buckets, 0..) |rm, j| {
            f.plain_col[j] = try m.function(std.fmt.comptimePrint("tf_exl3_plain_col_m{d}", .{rm}));
            f.plain_row[j] = try m.function(std.fmt.comptimePrint("tf_exl3_plain_row_m{d}", .{rm}));
            f.plain_hc_gates[j] = try m.function(std.fmt.comptimePrint("tf_exl3_plain_col_hc_gates_m{d}", .{rm}));
            f.plain_hc_mix[j] = try m.function(std.fmt.comptimePrint("tf_exl3_plain_row_hc_mix_m{d}", .{rm}));
            f.plain_pair[j] = try m.function(std.fmt.comptimePrint("tf_exl3_plain_col_pair_m{d}", .{rm}));
        }
        inline for (group_widths, 0..) |k2, i| inline for (row_buckets, 0..) |rm, j| {
            f.dense_sk[i][j] = try m.function(std.fmt.comptimePrint("tf_exl3_dense_sk_k{d}_m{d}", .{ k2, rm }));
            f.dense_rot_sk[i][j] = try m.function(std.fmt.comptimePrint("tf_exl3_dense_rot_sk_k{d}_m{d}", .{ k2, rm }));
            f.dense_wide[i][j] = try m.function(std.fmt.comptimePrint("tf_exl3_dense_wide_k{d}_m{d}", .{ k2, rm }));
        };
        inline for (row_buckets, 0..) |rm, j| {
            f.experts_gateup[j] = try m.function(std.fmt.comptimePrint("tf_exl3_experts_gateup_m{d}", .{rm}));
            f.experts_down[j] = try m.function(std.fmt.comptimePrint("tf_exl3_experts_down_m{d}", .{rm}));
        }
        return f;
    }
};

/// The index of a trellis width in `widths`, null for one without a linear.
pub fn widthIndex(halves: u32) ?usize {
    return std.mem.indexOfScalar(u32, &widths, halves);
}

/// The index of a trellis width in `group_widths`, null for one without a grouped low-M kernel.
pub fn groupWidthIndex(halves: u32) ?usize {
    return std.mem.indexOfScalar(u32, &group_widths, halves);
}

/// The row-bucket index (0: 1 row, 1: 2..4 rows, 2: 5..16 rows), null past 16 rows.
pub fn rowBucketIndex(rows: usize) ?usize {
    if (rows == 0 or rows > 16) return null;
    if (rows == 1) return 0;
    if (rows <= 4) return 1;
    return 2;
}

/// Whole 128-wide blocks of K and N and at least one row, each within the kernels' int arguments.
pub fn fits(rows: usize, k: usize, n: usize) bool {
    const most: usize = std.math.maxInt(c_int);
    if (rows == 0 or k == 0 or n == 0 or rows > most or k > most or n > most) return false;
    return k % 128 == 0 and n % 128 == 0;
}

/// Wave count for `linear`: 8 waves (1 BN=16 tile/wave) from 64 column blocks when K has 8+ tiles/wave, else 4.
pub fn waves(k: usize, n: usize) u32 {
    return if (n / 128 >= 64 and k / 16 / 8 >= 8) 8 else 4;
}

/// Dynamic LDS bytes for `linear`: wk waves x min(rows, 8) rows x 128 floats (matches exl3.hip RH=min(M,8): max 16 KiB for w4, 32 KiB for w8).
pub fn sharedBytes(wk: u32, rows: usize) u32 {
    return wk * @as(u32, @intCast(@min(rows, 8))) * 128 * 4;
}

/// Split-K factor for narrow low-M dense projections: target 128 WGs (2/CU) with >=32 K-tiles/split, else 64 WGs.
pub fn splitK(total_nb: usize, k: usize) usize {
    if (total_nb >= 64) return 1;
    const kt = k / 16;
    for ([_]usize{ 2, 4, 8 }) |cand| {
        if (total_nb * cand >= 128 and kt % cand == 0 and kt / cand >= 32) return cand;
    }
    var sk: usize = 1;
    for ([_]usize{ 2, 4, 8 }) |cand| {
        if (total_nb * cand >= 64 and kt % cand == 0 and kt / cand >= 8) {
            sk = cand;
            break;
        }
    }
    if (sk == 1) {
        for ([_]usize{ 8, 4, 2 }) |cand| {
            if (kt % cand == 0 and kt / cand >= 8) {
                sk = cand;
                break;
            }
        }
    }
    return sk;
}

/// xh [rows, k] fp16 = (x * suh) H / sqrt(128) by 128-wide blocks, of x [rows, k] (kind 0 fp32, 1 fp16, 2 bf16).
pub fn rotIn(l: *const Launcher, x: u64, x_kind: c_int, suh: u64, xh: u64, rows: usize, k: usize, s: S) Error!void {
    if (!fits(rows, k, 128) or x_kind < 0 or x_kind > 2) return invalid("exl3 rot_in");
    var a: Args = .{};
    try a.add(x);
    try a.add(x_kind);
    try a.add(suh);
    try a.add(xh);
    try a.add(@as(c_int, @intCast(k)));
    try l.go(l.exl3.rot_in, dim(cdiv(k / 128, 4), rows, 1), dim(128, 1, 1), 0, s, &a);
}

/// Grouped input rotation for 1..4 projections sharing x [rows, k]: 1 launch for the whole group.
pub fn rotGroup(
    l: *const Launcher,
    x: u64,
    x_kind: c_int,
    suhs: []const u64,
    xhs: []const u64,
    rows: usize,
    k: usize,
    s: S,
) Error!void {
    if (suhs.len == 0 or suhs.len > 4 or suhs.len != xhs.len) return invalid("exl3 rot_group count");
    if (!fits(rows, k, 128) or x_kind < 0 or x_kind > 2) return invalid("exl3 rot_group");
    var arg: RotGroupArgs = .{ .x = x, .x_kind = x_kind, .k = @intCast(k) };
    for (suhs, xhs, 0..) |suh, xh, i| {
        arg.suh[i] = suh;
        arg.xh[i] = xh;
    }
    var a: Args = .{};
    try a.add(arg);
    try l.go(l.exl3.rot_group, dim(cdiv(k / 128, 4), rows, suhs.len), dim(128, 1, 1), 0, s, &a);
}

/// A matrix's trellis words: `halves` a weight, tile (kt, nt) at kt stride_k + nt / 8 stride_nb + nt % 8 tile words.
pub const Trellis = struct { words: u64, halves: u32, stride_k: u64, stride_nb: u64 };

/// One member of a grouped low-M dense projection.
pub const GroupMember = struct {
    xh: u64,
    t: Trellis,
    svh: u64,
    y: u64,
    z: u64 = 0,
    n: usize,
};

/// y [rows, n] (kind 0 fp32, 2 bf16) = (xh @ W) H / sqrt(128) * svh by 128-column blocks, W decoded from `t`.
pub fn linear(
    l: *const Launcher,
    xh: u64,
    t: Trellis,
    svh: u64,
    y: u64,
    y_kind: c_int,
    rows: usize,
    k: usize,
    n: usize,
    s: S,
) Error!void {
    const wi = widthIndex(t.halves) orelse return invalid("exl3 linear width");
    if (!fits(rows, k, n) or (y_kind != 0 and y_kind != 2)) return invalid("exl3 linear");
    const most: u64 = std.math.maxInt(c_longlong);
    if (t.stride_k > most or t.stride_nb > most) return invalid("exl3 linear strides");
    const wk = waves(k, n);
    var a: Args = .{};
    try a.add(xh);
    try a.add(t.words);
    try a.add(@as(c_longlong, @intCast(t.stride_k)));
    try a.add(@as(c_longlong, @intCast(t.stride_nb)));
    try a.add(svh);
    try a.add(y);
    try a.add(y_kind);
    try a.add(@as(c_int, @intCast(rows)));
    try a.add(@as(c_int, @intCast(k)));
    try a.add(@as(c_int, @intCast(n)));
    const f = l.exl3.linear[wi][@intFromBool(wk == 8)];
    try l.go(f, dim(n / 128, 1, 1), dim(wk * 32, 1, 1), sharedBytes(wk, rows), s, &a);
}

/// Grouped multi-matrix low-M (1..16 rows) dense EXL3 GEMV with optional Split-K (sk == 1 fused, sk > 1 finish_sk).
pub fn groupLinear(
    l: *const Launcher,
    members: []const GroupMember,
    y_kind: c_int,
    rows: usize,
    k: usize,
    sk: usize,
    s: S,
) Error!void {
    if (members.len == 0 or members.len > 4) return invalid("exl3 group count");
    const rb = rowBucketIndex(rows) orelse return invalid("exl3 group rows");
    const halves = members[0].t.halves;
    const wi = groupWidthIndex(halves) orelse return invalid("exl3 group width");
    if (y_kind != 0 and y_kind != 2) return invalid("exl3 group y_kind");
    if (sk == 0 or (k / 16) % sk != 0) return invalid("exl3 group sk");
    const most: u64 = std.math.maxInt(c_longlong);
    var arg: GroupArgs = .{
        .y_kind = y_kind,
        .m = @intCast(rows),
        .k = @intCast(k),
        .sk = @intCast(sk),
        .count = @intCast(members.len),
    };
    var total_nb: usize = 0;
    for (members, 0..) |mb, i| {
        if (!fits(rows, k, mb.n) or mb.t.halves != halves) return invalid("exl3 group member");
        if (mb.t.stride_k > most or mb.t.stride_nb > most) return invalid("exl3 group strides");
        if (sk > 1 and mb.z == 0) return invalid("exl3 group partials");
        arg.xh[i] = mb.xh;
        arg.t[i] = mb.t.words;
        arg.stride_k[i] = @intCast(mb.t.stride_k);
        arg.stride_nb[i] = @intCast(mb.t.stride_nb);
        arg.svh[i] = mb.svh;
        arg.y[i] = mb.y;
        arg.z[i] = mb.z;
        arg.n[i] = @intCast(mb.n);
        arg.nb_prefix[i] = @intCast(total_nb);
        total_nb += mb.n / 128;
    }
    arg.nb_prefix[members.len] = @intCast(total_nb);
    var a: Args = .{};
    try a.add(arg);
    const f = if (sk == 1) l.exl3.group[wi][rb] else l.exl3.group_sk[wi][rb];
    const threads: usize = if (rb == 2) 512 else 256;
    try l.go(f, dim(total_nb, sk, 1), dim(threads, 1, 1), 0, s, &a);
    if (sk > 1) {
        for (members) |mb| try finishSplitK(l, mb.z, mb.svh, mb.y, y_kind, rows, mb.n, sk, s);
    }
}

/// Split-K epilogue: sums `sk` fp32 partials in order, runs fwht128 + * svh, stores fp32 or bf16.
pub fn finishSplitK(
    l: *const Launcher,
    z: u64,
    svh: u64,
    y: u64,
    y_kind: c_int,
    rows: usize,
    n: usize,
    sk: usize,
    s: S,
) Error!void {
    if (!fits(rows, 128, n) or sk == 0 or (y_kind != 0 and y_kind != 2)) return invalid("exl3 finish_sk");
    var a: Args = .{};
    try a.add(z);
    try a.add(svh);
    try a.add(y);
    try a.add(y_kind);
    try a.add(@as(c_int, @intCast(rows)));
    try a.add(@as(c_int, @intCast(n)));
    try a.add(@as(c_int, @intCast(sk)));
    try l.go(l.exl3.finish_sk, dim(cdiv(n / 128, 4), rows, 1), dim(128, 1, 1), 0, s, &a);
}

/// Single-launch Split-K dense GEMV (256T 2x4 for M=1, 512T 4x4 for M=2..16) with zero-fence acq_rel Last-Split Finish.
pub fn denseSplitK(
    l: *const Launcher,
    xh: u64,
    t: Trellis,
    svh: u64,
    y: u64,
    z: u64,
    flags: u64,
    y_kind: c_int,
    rows: usize,
    k: usize,
    n: usize,
    sk: usize,
    s: S,
) Error!void {
    const wi = groupWidthIndex(t.halves) orelse return invalid("exl3 dense_sk width");
    const rb = rowBucketIndex(rows) orelse return invalid("exl3 dense_sk rows");
    if (!fits(rows, k, n) or (y_kind != 0 and y_kind != 2)) return invalid("exl3 dense_sk");
    if (sk == 0 or (k / 16) % sk != 0 or (sk > 1 and (z == 0 or flags == 0))) return invalid("exl3 dense_sk sk");
    const most: u64 = std.math.maxInt(c_longlong);
    if (t.stride_k > most or t.stride_nb > most) return invalid("exl3 dense_sk strides");
    var a: Args = .{};
    try a.add(xh);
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
    try l.go(l.exl3.dense_sk[wi][rb], dim(n / 128, sk, 1), dim(256, 1, 1), 0, s, &a);
}

/// Single-launch fused rot_in + Split-K dense GEMV (256T 4x2, M=1..16) with zero-fence Last-Split Finish.
pub fn denseRotSplitK(
    l: *const Launcher,
    x: u64,
    x_kind: c_int,
    suh: u64,
    t: Trellis,
    svh: u64,
    y: u64,
    z: u64,
    flags: u64,
    y_kind: c_int,
    rows: usize,
    k: usize,
    n: usize,
    sk: usize,
    s: S,
) Error!void {
    const wi = groupWidthIndex(t.halves) orelse return invalid("exl3 dense_rot_sk width");
    const rb = rowBucketIndex(rows) orelse return invalid("exl3 dense_rot_sk rows");
    if (x_kind < 0 or x_kind > 2 or !fits(rows, k, n) or (y_kind != 0 and y_kind != 2)) {
        return invalid("exl3 dense_rot_sk");
    }
    const max_slice: usize = if (rows <= 4) 2048 else 1024;
    if (sk == 0 or k % (sk * 128) != 0 or k / sk > max_slice or (sk > 1 and (z == 0 or flags == 0))) {
        return invalid("exl3 dense_rot_sk sk");
    }
    const most: u64 = std.math.maxInt(c_longlong);
    if (t.stride_k > most or t.stride_nb > most) return invalid("exl3 dense_rot_sk strides");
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
    try l.go(l.exl3.dense_rot_sk[wi][rb], dim(n / 128, sk, 1), dim(256, 1, 1), 0, s, &a);
}

/// 512T wide SK=1 dense GEMV (2x8, M=1..16) for wide projections like gdn_qkv, gdn_qkvz, and lm_head.
pub fn denseWide(
    l: *const Launcher,
    xh: u64,
    t: Trellis,
    svh: u64,
    y: u64,
    y_kind: c_int,
    rows: usize,
    k: usize,
    n: usize,
    s: S,
) Error!void {
    const wi = widthIndex(t.halves) orelse return invalid("exl3 dense_wide width");
    if (!fits(rows, k, n) or (y_kind != 0 and y_kind != 2)) return invalid("exl3 dense_wide");
    const most: u64 = std.math.maxInt(c_longlong);
    if (t.stride_k > most or t.stride_nb > most) return invalid("exl3 dense_wide strides");
    var a: Args = .{};
    try a.add(xh);
    try a.add(t.words);
    try a.add(@as(c_longlong, @intCast(t.stride_k)));
    try a.add(@as(c_longlong, @intCast(t.stride_nb)));
    try a.add(svh);
    try a.add(y);
    try a.add(y_kind);
    try a.add(@as(c_int, @intCast(rows)));
    try a.add(@as(c_int, @intCast(k)));
    try a.add(@as(c_int, @intCast(n)));
    // The dense_wide_k{d}_m{d} symbols are not in the HIP build; the WK=8 linear
    // kernel carries the same 2x8 wide math with the identical argument layout.
    try l.go(l.exl3.linear[wi][1], dim(n / 128, 1, 1), dim(256, 1, 1), sharedBytes(8, rows), s, &a);
}

test {
    _ = mm16;
    _ = m5;
}

test "exl3 launches: the stored layout's strides and an expert's words" {
    _ = fp16;
    const t = stored(0, 8, 512);
    try std.testing.expectEqual(@as(u64, 32 * 32), t.stride_k);
    try std.testing.expectEqual(@as(u64, 8 * 32), t.stride_nb);
    try std.testing.expectEqual(@as(u64, 128 * 32 * 32), expertWords(8, 2048, 512));
}

test "exl3 launches: shapes, wave counts, zero-LDS sharedBytes, splitK and row buckets" {
    try std.testing.expect(fits(1, 5120, 129280) and fits(128, 512, 128));
    try std.testing.expect(!fits(0, 512, 128) and !fits(1, 640 - 64, 128) and !fits(1, 512, 192) and !fits(1, 0, 128));
    try std.testing.expect(!fits(@as(usize, std.math.maxInt(c_int)) + 1, 512, 128));
    try std.testing.expectEqual(@as(u32, 8), waves(5120, 129280));
    try std.testing.expectEqual(@as(u32, 8), waves(6144, 25600));
    try std.testing.expectEqual(@as(u32, 4), waves(512, 128));
    try std.testing.expectEqual(@as(u32, 4), waves(512, 129280));
    try std.testing.expectEqual(@as(u32, 4), waves(5120, 63 * 128));
    try std.testing.expectEqual(@as(u32, 8), waves(1024, 64 * 128));
    try std.testing.expectEqual(@as(u32, 4), waves(1024 - 128, 64 * 128));
    try std.testing.expectEqual(@as(u32, 4 * 128 * 4), sharedBytes(4, 1));
    try std.testing.expectEqual(@as(u32, 8 * 5 * 128 * 4), sharedBytes(8, 5));
    try std.testing.expectEqual(@as(u32, 4 * 8 * 128 * 4), sharedBytes(4, 64));
    try std.testing.expectEqual(@as(u32, 8 * 8 * 128 * 4), sharedBytes(8, 64));
    try std.testing.expectEqual(@as(?usize, 5), widthIndex(16));
    try std.testing.expectEqual(@as(?usize, null), widthIndex(14));
    try std.testing.expectEqual(@as(?usize, 0), groupWidthIndex(8));
    try std.testing.expectEqual(@as(?usize, 1), groupWidthIndex(10));
    try std.testing.expectEqual(@as(?usize, 2), groupWidthIndex(12));
    try std.testing.expectEqual(@as(?usize, 3), groupWidthIndex(16));
    try std.testing.expectEqual(@as(?usize, null), groupWidthIndex(4));
    try std.testing.expect(rowBucketIndex(1) == 0 and rowBucketIndex(4) == 1 and rowBucketIndex(16) == 2 and rowBucketIndex(17) == null);
    try std.testing.expect(splitK(96, 2048) == 1 and splitK(16, 4096) == 8 and splitK(8, 2048) == 8);
}
