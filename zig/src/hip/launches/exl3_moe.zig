//! EXL3 MoE launch helpers (M = 1..16): 512T select+group, grouped gate/up/down, and fused M=1 / M=2..16 verify.

const std = @import("std");
const Launcher = @import("../launches.zig").Launcher;
const util = @import("util.zig");
const exl3 = @import("exl3.zig");
const select = @import("exl3_moe_select.zig");
const S = util.S;
const Args = util.Args;
const Error = util.Error;
const dim = util.dim;
const cdiv = util.cdiv;
const invalid = util.invalid;

/// Grouped-by-expert MoE arguments; matches Exl3ExpertsArgs in experts.hpp.
pub const ExpertsArgs = extern struct {
    x0: u64,
    x1: u64 = 0,
    tp0: u64,
    tp1: u64 = 0,
    k2_0: u64,
    k2_1: u64 = 0,
    svh0: u64 = 0,
    uids: u64,
    ucount: u64,
    members: u64,
    z: u64,
    k: c_int,
    n: c_int,
    p: c_int,
    sk: c_int,
    maxm: c_int,
    strips: c_int = 0,
};

/// Fused M=1 gate/up MoE arguments; matches Exl3FusedGateUpM1Args in experts_m1.hpp.
pub const FusedGateUpM1Args = extern struct {
    logits: u64,
    x: u64,
    suh_g: u64,
    suh_u: u64,
    tp_g: u64,
    tp_u: u64,
    k2_g: u64,
    k2_u: u64,
    pick: u64,
    wts: u64,
    z_gu: u64,
    svh_g: u64 = 0,
    svh_u: u64 = 0,
    suh_d: u64 = 0,
    xd: u64 = 0,
    flags: u64 = 0,
    x_kind: c_int,
    e: c_int,
    top_k: c_int,
    include_shared: c_int,
    k: c_int,
    n: c_int,
    sk: c_int,
    strips: c_int = 0,
    limit: f32 = 0.0,
};

/// Fused M=1 down MoE arguments; matches Exl3FusedDownM1Args in experts_m1.hpp.
pub const FusedDownM1Args = extern struct {
    z_gu: u64,
    svh_g: u64,
    svh_u: u64,
    suh_d: u64,
    tp_d: u64,
    k2_d: u64,
    svh_d: u64,
    pick: u64,
    wts: u64 = 0,
    y_out: u64,
    z_down: u64 = 0,
    flags: u64 = 0,
    i: c_int,
    d: c_int,
    slots: c_int,
    sk_gu: c_int,
    sk_down: c_int = 1,
    strips: c_int = 0,
    limit: f32 = 0.0,
};

/// M=1 Split-K=2 down EXL3 args (precomputed xd, zero epilogue/fence); matches Exl3DownSk2M1Args.
pub const DownSk2M1Args = extern struct {
    xd: u64,
    tp_d: u64,
    k2_d: u64,
    pick: u64,
    z_down: u64,
    i: c_int,
    d: c_int,
    slots: c_int,
    strips: c_int = 0,
};

/// Fused verify (M=2..16) gate/up MoE arguments; matches Exl3FusedGateUpVerifyArgs in experts_verify.hpp.
pub const FusedGateUpVerifyArgs = extern struct {
    x: u64,
    suh_g: u64,
    suh_u: u64,
    tp_g: u64,
    tp_u: u64,
    k2_g: u64,
    k2_u: u64,
    uids: u64,
    ucount: u64,
    members: u64,
    z_gu: u64,
    x_kind: c_int,
    k: c_int,
    n: c_int,
    p: c_int,
    sk: c_int,
    maxm: c_int,
    slots: c_int,
    strips: c_int = 0,
    svh_g: u64 = 0,
    svh_u: u64 = 0,
    suh_d: u64 = 0,
    xd: u64 = 0,
    flags: u64 = 0,
    limit: f32 = 0.0,
    xitems: u64 = 0,
    xcap: c_int = 0,
    chunk: c_int = 0,
};

/// Fused verify (M=2..4) down MoE arguments; matches Exl3FusedDownVerifyArgs in experts_verify.hpp.
pub const FusedDownVerifyArgs = extern struct {
    z_gu: u64,
    svh_g: u64,
    svh_u: u64,
    suh_d: u64,
    tp_d: u64,
    k2_d: u64,
    svh_d: u64,
    wts: u64 = 0,
    uids: u64,
    ucount: u64,
    members: u64,
    y_out: u64,
    i: c_int,
    d: c_int,
    p: c_int,
    sk_gu: c_int,
    maxm: c_int,
    strips: c_int = 0,
    limit: f32 = 0.0,
    xd: u64 = 0,
    out: u64 = 0,
    flags: u64 = 0,
    comb_wts: u64 = 0,
    out_kind: c_int = 0,
    slots: c_int = 0,
    xitems: u64 = 0,
    xcap: c_int = 0,
    chunk: c_int = 0,
};

/// Grid rows for the extra member chunks select lists past each expert's first `chunk`: every chunk `pairs` makes.
pub fn chunkCap(pairs: usize, chunk: usize) usize {
    return pairs / chunk + 1;
}

/// Grid rows of a verify launch: `max_u` experts' first chunks plus the extra chunks' rows.
pub fn verifyRows(max_u: usize, xcap: c_int) usize {
    return max_u + @as(usize, @intCast(xcap));
}

/// Rows the verify MoE pipeline takes (16 streams of up to 7 drafts plus the verified token).
pub const verify_most_rows: usize = 128;

pub const moeSelectGroup = select.moeSelectGroup;
pub const moeSelectGroupItems = select.moeSelectGroupItems;

/// Per-expert input rotation for routed + shared pairs: 1 launch for gate (mats=1) or gate+up (mats=2).
pub fn expertsRotIn(
    l: *const Launcher,
    x: u64,
    x_kind: c_int,
    pick: u64,
    suh0: u64,
    suh1: u64,
    out0: u64,
    out1: u64,
    pairs: usize,
    k: usize,
    slots: usize,
    e_tot: usize,
    s: S,
) Error!void {
    if (!exl3.fits(pairs, k, 128) or x_kind < 0 or x_kind > 2 or slots == 0 or e_tot == 0) return invalid("exl3 experts_rot_in");
    const mats: usize = if (suh1 != 0 and out1 != 0) 2 else 1;
    var a: Args = .{};
    try a.add(x);
    try a.add(x_kind);
    try a.add(pick);
    try a.add(suh0);
    try a.add(suh1);
    try a.add(out0);
    try a.add(out1);
    try a.add(@as(c_int, @intCast(k)));
    try a.add(@as(c_int, @intCast(slots)));
    try a.add(@as(c_int, @intCast(e_tot)));
    try l.go(l.exl3.experts_rot_in, dim(cdiv(k / 128, 4), pairs, mats), dim(128, 1, 1), 0, s, &a);
}

/// Grouped-by-expert EXL3 gate+up projection (mixed widths per expert, e.g. 4bpw routed + 6bpw shared).
pub fn expertsGateUp(l: *const Launcher, arg: ExpertsArgs, max_u: usize, s: S) Error!void {
    const rb = exl3.rowBucketIndex(@intCast(arg.maxm)) orelse return invalid("exl3 experts_gateup maxm");
    if (max_u == 0 or arg.sk <= 0 or !exl3.fits(@intCast(arg.p), @intCast(arg.k), @intCast(arg.n))) return invalid("exl3 experts_gateup");
    if (@rem(@divExact(arg.k, 16), arg.sk) != 0) return invalid("exl3 experts_gateup sk");
    var a: Args = .{};
    try a.add(arg);
    const n_blocks: usize = @intCast(@divExact(arg.n, 128));
    try l.go(l.exl3.experts_gateup[rb], dim(n_blocks, max_u, @as(usize, @intCast(arg.sk)) * 2), dim(128, 1, 1), 0, s, &a);
}

/// Fused gate/up split-reduce + fwht128 + svh + SwiGLU + suh_d + fwht128 -> fp16 xd[P, N].
pub fn expertsGateUpEpilogue(
    l: *const Launcher,
    z: u64,
    pick: u64,
    svh_g: u64,
    svh_u: u64,
    suh_d: u64,
    xd: u64,
    pairs: usize,
    n: usize,
    sk: usize,
    e_tot: usize,
    limit: f32,
    s: S,
) Error!void {
    if (!exl3.fits(pairs, 128, n) or sk == 0 or e_tot == 0) return invalid("exl3 experts_gateup_epilogue");
    var a: Args = .{};
    try a.add(z);
    try a.add(pick);
    try a.add(svh_g);
    try a.add(svh_u);
    try a.add(suh_d);
    try a.add(xd);
    try a.add(@as(c_int, @intCast(pairs)));
    try a.add(@as(c_int, @intCast(n)));
    try a.add(@as(c_int, @intCast(sk)));
    try a.add(@as(c_int, @intCast(e_tot)));
    try a.add(limit);
    try l.go(l.exl3.experts_gateup_epilogue, dim(cdiv(n / 128, 4), pairs, 1), dim(128, 1, 1), 0, s, &a);
}

/// Grouped-by-expert EXL3 down projection with fused fwht128 + svh_d -> fp32 Y[P, D] (128T WK=4).
pub fn expertsDown(l: *const Launcher, arg: ExpertsArgs, max_u: usize, s: S) Error!void {
    if (arg.maxm <= 0 or arg.maxm > verify_most_rows) return invalid("exl3 experts_down maxm");
    // the 16-row kernel walks members four at a time, so it takes any member count in the same order
    const rb = exl3.rowBucketIndex(@min(@as(usize, @intCast(arg.maxm)), 16)) orelse unreachable;
    if (max_u == 0 or arg.svh0 == 0 or !exl3.fits(@intCast(arg.p), @intCast(arg.k), @intCast(arg.n))) return invalid("exl3 experts_down");
    var a: Args = .{};
    try a.add(arg);
    const n_blocks: usize = @intCast(@divExact(arg.n, 128));
    try l.go(l.exl3.experts_down[rb], dim(n_blocks, max_u, 1), dim(128, 1, 1), 0, s, &a);
}

/// Fused M=1 MoE Launch 1: 256T WN=2 WK=4 NT=4 shared-first rot_in(LDS) + mixed-width gate/up EXL3 (optional top-k).
pub fn moeGateUpFusedM1(l: *const Launcher, arg: FusedGateUpM1Args, s: S) Error!void {
    if (arg.e <= 0 or arg.e > 256 or arg.top_k <= 0 or arg.top_k > 8 or arg.sk <= 0) return invalid("exl3 moe_gateup_fused_m1");
    if (arg.x_kind < 0 or arg.x_kind > 2 or !exl3.fits(1, @intCast(arg.k), @intCast(arg.n))) return invalid("exl3 moe_gateup_fused_m1");
    if (@rem(arg.k, arg.sk * 128) != 0 or @divExact(arg.k, arg.sk) > 2048) return invalid("exl3 moe_gateup_fused_m1 slice");
    const slots: usize = @intCast(arg.top_k + @intFromBool(arg.include_shared != 0));
    var a: Args = .{};
    try a.add(arg);
    const n_blocks: usize = @intCast(@divExact(arg.n, 128));
    try l.go(l.exl3.moe_gateup_fused_m1, dim(n_blocks, slots, @as(usize, @intCast(arg.sk)) * 2), dim(256, 1, 1), 0, s, &a);
}

/// Legacy fused M=1 MoE down (128T, SK=1): shared-first SwiGLU + rot_d(LDS) + down EXL3 + fwht128 + svh_d * wts.
pub fn moeDownFusedM1(l: *const Launcher, arg: FusedDownM1Args, s: S) Error!void {
    if (arg.slots <= 0 or arg.sk_gu <= 0 or arg.i <= 0 or arg.i > 1024) return invalid("exl3 moe_down_fused_m1");
    if (!exl3.fits(@intCast(arg.slots), @intCast(arg.i), @intCast(arg.d))) return invalid("exl3 moe_down_fused_m1");
    var a: Args = .{};
    try a.add(arg);
    const n_blocks: usize = @intCast(@divExact(arg.d, 128));
    try l.go(l.exl3.moe_down_fused_m1, dim(n_blocks, @as(usize, @intCast(arg.slots)), 1), dim(128, 1, 1), 0, s, &a);
}

/// Fast M=1 SK=2 down EXL3 (128T, WN=2 WK=2 NT=4, shared-first, 1 KiB LDS, zero epilogue/fence).
pub fn moeDownSk2M1(l: *const Launcher, arg: DownSk2M1Args, s: S) Error!void {
    if (arg.slots <= 0 or arg.i <= 0 or @rem(arg.i, 256) != 0) return invalid("exl3 moe_down_sk2_m1");
    if (!exl3.fits(@intCast(arg.slots), @intCast(arg.i), @intCast(arg.d))) return invalid("exl3 moe_down_sk2_m1");
    var a: Args = .{};
    try a.add(arg);
    const n_blocks: usize = @intCast(@divExact(arg.d, 128));
    try l.go(l.exl3.moe_down_sk2_m1, dim(n_blocks, @as(usize, @intCast(arg.slots)), 2), dim(128, 1, 1), 0, s, &a);
}

/// Parallel-slot M=1 down finish + ascending slot combine (512T, 16 WGs, bit-exact to M=16 expertsDown + moeCombine).
pub fn moeFinishCombineM1(
    l: *const Launcher,
    z_down: u64,
    svh_d: u64,
    pick: u64,
    wts: u64,
    out: u64,
    y_kind: c_int,
    d: usize,
    slots: usize,
    sk_down: usize,
    s: S,
) Error!void {
    if (!exl3.fits(1, 128, d) or slots == 0 or slots > 16 or sk_down == 0 or y_kind < 0 or y_kind > 2) {
        return invalid("exl3 moe_finish_combine_m1");
    }
    var a: Args = .{};
    try a.add(z_down);
    try a.add(svh_d);
    try a.add(pick);
    try a.add(wts);
    try a.add(out);
    try a.add(y_kind);
    try a.add(@as(c_int, @intCast(d)));
    try a.add(@as(c_int, @intCast(slots)));
    try a.add(@as(c_int, @intCast(sk_down)));
    try l.go(l.exl3.moe_finish_combine_m1, dim(d / 128, 1, 1), dim(512, 1, 1), 0, s, &a);
}

/// Deterministic ascending slot-ordered M=1 combine of Y[slots, D] -> out[D] (y_kind 0 fp32, 1 fp16, 2 bf16).
pub fn moeCombineM1(l: *const Launcher, y_in: u64, out: u64, y_kind: c_int, d: usize, slots: usize, s: S) Error!void {
    if (d == 0 or d % 4 != 0 or slots == 0 or y_kind < 0 or y_kind > 2) return invalid("exl3 moe_combine_m1");
    var a: Args = .{};
    try a.add(y_in);
    try a.add(out);
    try a.add(y_kind);
    try a.add(@as(c_int, @intCast(d)));
    try a.add(@as(c_int, @intCast(slots)));
    try l.go(l.exl3.moe_combine_m1, dim(cdiv(d / 4, 128), 1, 1), dim(128, 1, 1), 0, s, &a);
}

fn verifyLds(slice: usize, maxm: usize, max_grp: usize, max_red: usize) u32 {
    const grp = @min(max_grp, @min(maxm, 8192 / slice));
    return @intCast(@max(@max(grp, 1) * slice * 2, 4 * @min(max_red, maxm) * 128 * 4));
}

/// The 256T verify kernels' most rows: 8 a block, any verify row count once members come in chunks of 1..8.
fn m4Rows(chunk: c_int, xitems: u64) c_int {
    return if (chunk >= 1 and chunk <= 8 and xitems != 0) @intCast(verify_most_rows) else 8;
}

/// Fused M=2..8 MoE Launch 2: 256T single-stream rot_in(LDS) + gate/up EXL3 (K/SK <= 2048).
pub fn moeGateUpFusedM4(l: *const Launcher, arg: FusedGateUpVerifyArgs, max_u: usize, s: S) Error!void {
    if (max_u == 0 or arg.sk <= 0 or arg.maxm <= 0 or arg.maxm > m4Rows(arg.chunk, arg.xitems) or arg.slots <= 0) return invalid("exl3 moe_gateup_fused_m4");
    if (arg.x_kind < 0 or arg.x_kind > 2 or !exl3.fits(@intCast(arg.p), @intCast(arg.k), @intCast(arg.n))) return invalid("exl3 moe_gateup_fused_m4");
    if (@rem(arg.k, arg.sk * 128) != 0 or @divExact(arg.k, arg.sk) > 2048) return invalid("exl3 moe_gateup_fused_m4 slice");
    var a: Args = .{};
    try a.add(arg);
    const lds = verifyLds(@intCast(@divExact(arg.k, arg.sk)), @intCast(arg.maxm), 8, 4);
    try l.go(l.exl3.moe_gateup_fused_m4, dim(@as(usize, @intCast(@divExact(arg.n, 128))), verifyRows(max_u, arg.xcap), @as(usize, @intCast(arg.sk)) * 2), dim(256, 1, 1), lds, s, &a);
}

/// Fused M=2..8 MoE Launch 3: 256T single-stream SwiGLU + rot_d(LDS) + down EXL3 (I <= 1024).
pub fn moeDownFusedM4(l: *const Launcher, arg: FusedDownVerifyArgs, max_u: usize, s: S) Error!void {
    if (max_u == 0 or arg.sk_gu <= 0 or arg.maxm <= 0 or arg.maxm > m4Rows(arg.chunk, arg.xitems) or arg.i <= 0 or arg.i > 1024) return invalid("exl3 moe_down_fused_m4");
    if (!exl3.fits(@intCast(arg.p), @intCast(arg.i), @intCast(arg.d))) return invalid("exl3 moe_down_fused_m4");
    var a: Args = .{};
    try a.add(arg);
    const lds = verifyLds(@intCast(arg.i), @intCast(arg.maxm), 8, 4);
    try l.go(l.exl3.moe_down_fused_m4, dim(@as(usize, @intCast(@divExact(arg.d, 128))), verifyRows(max_u, arg.xcap), 1), dim(256, 1, 1), lds, s, &a);
}

/// Fused M=9..128 MoE Launch 2: 512T single-stream (up to 16 rows) rot_in(LDS) + gate/up EXL3 (K/SK <= 1024).
pub fn moeGateUpFusedM16(l: *const Launcher, arg: FusedGateUpVerifyArgs, max_u: usize, s: S) Error!void {
    if (max_u == 0 or arg.sk <= 0 or arg.maxm <= 0 or arg.maxm > verify_most_rows or arg.slots <= 0) return invalid("exl3 moe_gateup_fused_m16");
    if (arg.x_kind < 0 or arg.x_kind > 2 or !exl3.fits(@intCast(arg.p), @intCast(arg.k), @intCast(arg.n))) return invalid("exl3 moe_gateup_fused_m16");
    if (@rem(arg.k, arg.sk * 128) != 0 or @divExact(arg.k, arg.sk) > 1024) return invalid("exl3 moe_gateup_fused_m16 slice");
    var a: Args = .{};
    try a.add(arg);
    const lds = verifyLds(@intCast(@divExact(arg.k, arg.sk)), @intCast(arg.maxm), 16, 8);
    try l.go(l.exl3.moe_gateup_fused_m16, dim(@as(usize, @intCast(@divExact(arg.n, 128))), verifyRows(max_u, arg.xcap), @as(usize, @intCast(arg.sk)) * 2), dim(512, 1, 1), lds, s, &a);
}

/// Fused M=9..128 MoE Launch 3: 512T single-stream (up to 16 rows/pass) SwiGLU + rot_d(LDS) + down EXL3 (I <= 1024).
pub fn moeDownFusedM16(l: *const Launcher, arg: FusedDownVerifyArgs, max_u: usize, s: S) Error!void {
    if (max_u == 0 or arg.sk_gu <= 0 or arg.maxm <= 0 or arg.maxm > verify_most_rows or arg.i <= 0 or arg.i > 1024) return invalid("exl3 moe_down_fused_m16");
    if (!exl3.fits(@intCast(arg.p), @intCast(arg.i), @intCast(arg.d))) return invalid("exl3 moe_down_fused_m16");
    var a: Args = .{};
    try a.add(arg);
    const lds = verifyLds(@intCast(arg.i), @intCast(arg.maxm), 16, 8);
    try l.go(l.exl3.m5.moe_down_fused_m16, dim(@as(usize, @intCast(@divExact(arg.d, 128))), verifyRows(max_u, arg.xcap), 1), dim(512, 1, 1), lds, s, &a);
}

/// A checkpoint's trellis as stored, [K/16, N/16, tile words]: its strides in 32-bit words.
pub fn stored(words: u64, halves: u32, n: usize) exl3.Trellis {
    const tw: u64 = 4 * @as(u64, halves);
    return .{ .words = words, .halves = halves, .stride_k = (n / 16) * tw, .stride_nb = 8 * tw };
}

/// 32-bit words of one expert's stored trellis: the stride between experts of a stack.
pub fn expertWords(halves: u32, k: usize, n: usize) u64 {
    return (k / 16) * (n / 16) * 4 * @as(u64, halves);
}

/// A pair's rows a grid row: ids (int32, a pair each; 0 for expert 0 alone) and the stack's expert count.
pub const Route = struct { ids: u64, experts: usize, pairs: usize };

/// rot_in for each pair: input row p / x_div, expert ids[p]'s suh row of [experts, k]; an id past the stack zeros.
pub fn rotInRouted(l: *const Launcher, x: u64, x_kind: c_int, x_div: usize, suh: u64, r: Route, xh: u64, k: usize, s: S) Error!void {
    if (!exl3.fits(r.pairs, k, 128) or x_kind < 0 or x_kind > 2 or x_div == 0 or r.experts == 0) return invalid("exl3 rot_in routed");
    var a: Args = .{};
    try a.add(x);
    try a.add(x_kind);
    try a.add(@as(c_int, @intCast(x_div)));
    try a.add(suh);
    try a.add(r.ids);
    try a.add(@as(c_int, @intCast(r.experts)));
    try a.add(xh);
    try a.add(@as(c_int, @intCast(k)));
    try l.go(l.exl3.rot_routed, dim(cdiv(k / 128, 4), r.pairs, 1), dim(128, 1, 1), 0, s, &a);
}

/// y row p (at p y_stride, kind 0 fp32 or 2 bf16) = linear of xh row p by expert ids[p]; past it zeros.
pub fn linearRouted(l: *const Launcher, xh: u64, words: u64, halves: u32, svh: u64, r: Route, y: u64, y_kind: c_int, y_stride: usize, k: usize, n: usize, s: S) Error!void {
    const wi = exl3.widthIndex(halves) orelse return invalid("exl3 linear routed width");
    if (!exl3.fits(r.pairs, k, n) or (y_kind != 0 and y_kind != 2) or y_stride < n or r.experts == 0) return invalid("exl3 linear routed");
    const t = stored(words, halves, n);
    var a: Args = .{};
    try a.add(xh);
    try a.add(words);
    try a.add(@as(c_longlong, @intCast(expertWords(halves, k, n))));
    try a.add(@as(c_longlong, @intCast(t.stride_k)));
    try a.add(@as(c_longlong, @intCast(t.stride_nb)));
    try a.add(svh);
    try a.add(r.ids);
    try a.add(@as(c_int, @intCast(r.experts)));
    try a.add(y);
    try a.add(y_kind);
    try a.add(@as(c_longlong, @intCast(y_stride)));
    try a.add(@as(c_int, @intCast(k)));
    try a.add(@as(c_int, @intCast(n)));
    try l.go(l.exl3.linear_routed[wi], dim(n / 128, r.pairs, 1), dim(128, 1, 1), exl3.sharedBytes(4, 1), s, &a);
}

/// y [rows, n] (kind 0 fp32, 1 fp16, 2 bf16) = x [rows, k] . w [n, k], w a checkpoint's fp16 matrix as stored.
pub fn plain(l: *const Launcher, x: u64, x_kind: c_int, w: u64, y: u64, y_kind: c_int, rows: usize, n: usize, k: usize, s: S) Error!void {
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
    if (k % 8 == 0 and x % 16 == 0 and w % 16 == 0) {
        const rb: usize = @intFromBool(rows > 1);
        const ry: usize = if (rows == 1) 1 else cdiv(rows, 16);
        if (k >= 1024) {
            if (rows > 1 and n >= 64) {
                const f = l.exl3.plain_col4[@intFromBool(rows > 8)];
                try l.go(f, dim(cdiv(n, 2), ry, 1), dim(128, 1, 1), 0, s, &a);
            } else {
                try l.go(l.exl3.plain_col[rb], dim(n, ry, 1), dim(128, 1, 1), 0, s, &a);
            }
        } else {
            try l.go(l.exl3.plain_row[rb], dim(cdiv(n, 16), ry, 1), dim(256, 1, 1), 0, s, &a);
        }
        return;
    }
    try l.go(l.exl3.plain, dim(cdiv(n, 8), rows, 1), dim(256, 1, 1), 0, s, &a);
}

/// Fused hc.down + tf_fn_hc_gates (128T): exact plain_col + silu(z/streams) to act and 2*sigmoid(z/streams) to inject.
pub fn plainHcGates(
    l: *const Launcher,
    x: u64,
    x_kind: c_int,
    w: u64,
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
    if (rows == 0 or n == 0 or k < 1024 or k % 8 != 0 or rows > most or n > most or k > most) return invalid("exl3 hc_gates");
    if (x % 16 != 0 or w % 16 != 0 or x_kind < 0 or x_kind > 2 or y_kind < 0 or y_kind > 2) return invalid("exl3 hc_gates");
    var a: Args = .{};
    try a.add(x);
    try a.add(x_kind);
    try a.add(w);
    try a.add(act);
    try a.add(inject);
    try a.add(y_kind);
    try a.add(@as(c_int, @intCast(rows)));
    try a.add(@as(c_int, @intCast(n)));
    try a.add(@as(c_int, @intCast(k)));
    try a.add(@as(c_int, @intCast(low)));
    try a.add(@as(c_int, @intCast(streams)));
    const rb: usize = @intFromBool(rows > 1);
    const gx: usize = if (rb == 0) n else cdiv(n, 4);
    const ry: usize = if (rb == 0) 1 else cdiv(rows, 16);
    try l.go(l.exl3.plain_hc_gates[rb], dim(gx, ry, 1), dim(128, 1, 1), 0, s, &a);
}

/// Fused hc.up + tf_fn_hc_mix (256T, 8 dims/WG, streams <= 4): bit-exact to plain_row + tf_fn_hc_mix.
pub fn plainHcMix(
    l: *const Launcher,
    act: u64,
    x_kind: c_int,
    w: u64,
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
    if (rows == 0 or dims == 0 or streams == 0 or streams > 4 or k == 0 or k % 8 != 0) return invalid("exl3 hc_mix");
    if (rows > most or dims > most or k > most or act % 16 != 0 or w % 16 != 0) return invalid("exl3 hc_mix");
    if (x_kind < 0 or x_kind > 2 or y_kind < 0 or y_kind > 2) return invalid("exl3 hc_mix");
    var a: Args = .{};
    try a.add(act);
    try a.add(x_kind);
    try a.add(w);
    try a.add(x_streams);
    try a.add(mixed);
    try a.add(y_kind);
    try a.add(@as(c_int, @intCast(rows)));
    try a.add(@as(c_int, @intCast(streams)));
    try a.add(@as(c_int, @intCast(dims)));
    try a.add(@as(c_int, @intCast(k)));
    const rb: usize = @intFromBool(rows > 1);
    const ry: usize = if (rb == 0) 1 else cdiv(rows, 16);
    try l.go(l.exl3.plain_hc_mix[rb], dim(cdiv(dims, 8), ry, 1), dim(256, 1, 1), 0, s, &a);
}

/// Paired 128T plain_col for two FP16 plain projections sharing x (e.g. gdn.a + gdn.b).
pub fn plainPair(
    l: *const Launcher,
    x: u64,
    x_kind: c_int,
    w0: u64,
    y0: u64,
    n0: usize,
    w1: u64,
    y1: u64,
    n1: usize,
    y_kind: c_int,
    rows: usize,
    k: usize,
    s: S,
) Error!void {
    const most: usize = std.math.maxInt(c_int);
    if (rows == 0 or n0 == 0 or n1 == 0 or k < 1024 or k % 8 != 0) return invalid("exl3 plain_pair");
    if (rows > most or n0 > most or n1 > most or k > most) return invalid("exl3 plain_pair");
    if (x % 16 != 0 or w0 % 16 != 0 or w1 % 16 != 0 or x_kind < 0 or x_kind > 2 or y_kind < 0 or y_kind > 2) {
        return invalid("exl3 plain_pair");
    }
    var a: Args = .{};
    try a.add(x);
    try a.add(x_kind);
    try a.add(w0);
    try a.add(y0);
    try a.add(@as(c_int, @intCast(n0)));
    try a.add(w1);
    try a.add(y1);
    try a.add(@as(c_int, @intCast(n1)));
    try a.add(y_kind);
    try a.add(@as(c_int, @intCast(rows)));
    try a.add(@as(c_int, @intCast(k)));
    const rb: usize = @intFromBool(rows > 1);
    const ry: usize = if (rb == 0) 1 else cdiv(rows, 16);
    try l.go(l.exl3.plain_pair[rb], dim(n0 + n1, ry, 1), dim(128, 1, 1), 0, s, &a);
}
