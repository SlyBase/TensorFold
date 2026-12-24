//! Exact lossless head screen launches: 4b+2b pack, Stage 1 screen+bounds, pick, mark, Stage 2 refine, mm16 list.

const std = @import("std");
const Launcher = @import("../launches.zig").Launcher;
const Module = @import("../module.zig").Module;
const Function = @import("../module.zig").Function;
const util = @import("util.zig");
const mm16 = @import("exl3_mm16.zig");
const m24 = @import("exl3_mul24.zig");
const S = util.S;
const Args = util.Args;
const Error = util.Error;
const dim = util.dim;
const invalid = util.invalid;

/// Widest K, most rows a screen launch takes, most blocks a row's pick holds, and most blocks a pick ranks.
pub const most_k: usize = 6656;
pub const most_rows: usize = 64;
/// Most rows the drafter's 2-bit screen and its pick take in one launch (gfx12 WMMA past 4 rows).
pub const most_rows_2b: usize = 32;
pub const most_hot: usize = 64;
pub const most_blocks: usize = 2048;

/// Matches HeadScreenPackArgs in head_screen_exact.hpp.
pub const PackArgs = extern struct {
    w: u64,
    codes4: u64,
    scales4: u64,
    codes2: u64,
    scales2: u64,
    enorm4: u64,
    enorm6: u64,
    wsq: u64,
    g: c_int,
    n_groups: c_int,
    n: c_int,
};

/// Matches HeadScreenArgs in head_screen_exact.hpp.
pub const ScreenArgs = extern struct {
    xh: u64,
    codes: u64,
    scales: u64,
    enorm: u64,
    y: u64,
    y_f32: u64,
    bmax: u64,
    bub: u64,
    xstats: u64 = 0,
    y_kind: c_int,
    m: c_int,
    k: c_int,
    n: c_int,
};

/// Matches HeadScreenMarkArgs in head_screen_exact.hpp.
pub const MarkArgs = extern struct {
    y: u64,
    list0: u64,
    bub4: u64,
    best_val: u64,
    need_s2: u64,
    k_req: u64 = 0,
    flags: u64 = 0,
    y_kind: c_int,
    m: c_int,
    n: c_int,
    hot: c_int,
};

/// Matches HeadScreenRefineArgs in head_screen_exact.hpp.
pub const RefineArgs = extern struct {
    xh: u64,
    codes2: u64,
    scales2: u64,
    enorm6: u64,
    enorm4: u64,
    xstats: u64,
    y_f32: u64,
    need_s2: u64,
    best_val: u64,
    y: u64,
    surv_list: u64,
    y_kind: c_int,
    m: c_int,
    k: c_int,
    n: c_int,
};

/// Matches HeadScreen2bArgs in head_screen_draft2b.hpp (fast 2-bit drafter-only screen).
pub const Screen2bArgs = extern struct {
    xh: u64,
    codes: u64,
    scales: u64,
    y: u64,
    bmax: u64,
    y_kind: c_int,
    m: c_int,
    k: c_int,
    n: c_int,
};

/// Device pointers of a built exact screen's persistent planes and error norms.
pub const Planes = struct {
    codes4: u64,
    scales4: u64,
    codes2: u64,
    scales2: u64,
    enorm4: u64,
    enorm6: u64,
};

pub const Fns = struct {
    pack: Function,
    /// Stage 1 4-bit screen: [1 row, up to 4 rows, up to 8 rows] (SIMT) + gfx12 FP16 WMMA (1..8 rows)
    screen: [3]Function,
    screen_w12: Function,
    screen_w12_m32: Function,
    screen_w12_m64: Function,
    pick: Function,
    mark: Function,
    /// Stage 2 +2-bit refinement: [1, 4, 8, 16, 32, 64 rows]
    refine: [6]Function,
    pack2b: Function,
    /// Fast 2-bit drafter-only screen: [1 row, up to 4 rows, up to 8 rows]
    screen2b: [3]Function,
    /// The same on the matrix cores: [up to 16 rows, up to 32 rows]
    screen2b_w12: [2]Function,
    draft_topk: Function,
    argmax: Function,
    list: [mm16.widths.len]Function,
    list8: [mm16.widths.len]Function,

    pub fn load(m: Module) Error!Fns {
        var f: Fns = .{
            .pack = try m.function("tf_exl3_head_screen_pack"),
            .screen = .{ try m.function("tf_exl3_head_screen_m1"), try m.function("tf_exl3_head_screen_m4"), try m.function("tf_exl3_head_screen_m8") },
            .screen_w12 = try m.function("tf_exl3_head_screen_w12"),
            .screen_w12_m32 = try m.function("tf_exl3_head_screen_w12_m32"),
            .screen_w12_m64 = try m.function("tf_exl3_head_screen_w12_m64"),
            .pick = try m.function("tf_exl3_head_screen_pick"),
            .mark = try m.function("tf_exl3_head_screen_mark"),
            .refine = .{ try m.function("tf_exl3_head_screen_refine_m1"), try m.function("tf_exl3_head_screen_refine_m4"), try m.function("tf_exl3_head_screen_refine_m8"), try m.function("tf_exl3_head_screen_refine_m16"), try m.function("tf_exl3_head_screen_refine_m32"), try m.function("tf_exl3_head_screen_refine_m64") },
            .pack2b = try m.function("tf_exl3_head_screen_2b_pack"),
            .screen2b = .{ try m.function("tf_exl3_head_screen_2b_m1"), try m.function("tf_exl3_head_screen_2b_m4"), try m.function("tf_exl3_head_screen_2b_m8") },
            .screen2b_w12 = .{ try m.function("tf_exl3_head_screen_2b_w12_m16"), try m.function("tf_exl3_head_screen_2b_w12_m32") },
            .draft_topk = try m.function("tf_exl3_head_screen_draft_topk"),
            .argmax = try m.function("tf_exl3_head_screen_argmax"),
            .list = undefined,
            .list8 = undefined,
        };
        inline for (mm16.widths, 0..) |k2, i| {
            f.list[i] = try m.function(std.fmt.comptimePrint("tf_exl3_mm16_list_k{d}_w4", .{k2}));
            f.list8[i] = try m.function(std.fmt.comptimePrint("tf_exl3_mm8_list_k{d}_w4", .{k2}));
        }
        return f;
    }
};

/// Bytes of Plane 1 (4-bit) codes, Plane 2 (2-bit residual) codes, steps, and per-column error norms for [k, n].
pub fn code4Bytes(k: usize, n: usize) usize {
    return (k / 32) * n * 16;
}
pub fn code2Bytes(k: usize, n: usize) usize {
    return (k / 64) * n * 16;
}
pub fn scaleBytes(k: usize, n: usize) usize {
    return (k / 128) * n * 2;
}
pub fn enormBytes(n: usize) usize {
    return n * 4;
}
pub fn bub4Bytes(rows: usize, n: usize) usize {
    return rows * (n / 128) * 4 * 4;
}
pub fn xstatsBytes(rows: usize, k: usize) usize {
    return rows * (1 + k / 32) * 4;
}

/// Whether a [k, n] head takes a screen.
pub fn fits(k: usize, n: usize) bool {
    return k > 0 and k % 128 == 0 and k <= most_k and n > 0 and n % 128 == 0 and n / 128 <= most_blocks and n <= std.math.maxInt(c_int);
}

/// Whether a screen launch takes `rows` rows of a [k, n] head.
pub fn takes(rows: usize, k: usize, n: usize) bool {
    return rows > 0 and rows <= most_rows and fits(k, n) and (rows <= 4 or (k / 128) % 2 == 0);
}

/// Whether the drafter's 2-bit screen takes `rows` rows of a [k, n] head in one launch.
pub fn takes2b(rows: usize, k: usize, n: usize) bool {
    return rows > 0 and rows <= most_rows_2b and fits(k, n);
}

/// Pack K-group `g` of w [128, n] fp32 into Plane 1 (4-bit) + Plane 2 (2-bit residual) and update error norms.
pub fn pack(l: *const Launcher, a: PackArgs, s: S) Error!void {
    if (!l.dense.wmma12) return invalid("exl3 head screen arch");
    if (a.n <= 0 or @mod(a.n, 128) != 0) return invalid("exl3 head screen pack");
    var args: Args = .{};
    try args.add(a);
    try l.go(l.exl3.mm16.screen.pack, dim(@as(usize, @intCast(a.n)) / 128, 1, 1), dim(128, 1, 1), 0, s, &args);
}

/// Build a trellis head's 4b+2b planes and exact L2 residual norms from identity rows `eye` [k, k] through mm16.
pub fn build(l: *const Launcher, eye: u64, w: u64, wsq: u64, head: mm16.Member, p: Planes, k: usize, s: S) Error!void {
    return buildEx(l, eye, w, wsq, head, p, k, false, s);
}

pub fn buildEx(l: *const Launcher, eye: u64, w: u64, wsq: u64, head: mm16.Member, p: Planes, k: usize, mul24: bool, s: S) Error!void {
    const n = head.n;
    if (!fits(k, n)) return invalid("exl3 head screen build");
    const ng = k / 128;
    for (0..ng) |g| {
        for (0..128 / 16) |c| {
            var one = head;
            one.y = w + c * 16 * n * 4;
            const x_at = eye + (g * 128 + c * 16) * k * 2;
            if (mul24) {
                try m24.mm16F16(l, one.t.halves, .{
                    .x = x_at,
                    .suh = one.suh,
                    .t = one.t.words,
                    .stride_k = @intCast(one.t.stride_k),
                    .stride_nb = @intCast(one.t.stride_nb),
                    .svh = one.svh,
                    .y = one.y,
                    .n = @intCast(n),
                    .x_kind = 1,
                    .y_kind = 0,
                    .m = 16,
                    .k = @intCast(k),
                    .sk = 1,
                    .rot = 0,
                }, s);
            } else {
                try mm16.project(l, x_at, 1, false, &.{one}, 0, 16, k, 1, 0, l.exl3.flags, s);
            }
        }
        try pack(l, .{
            .w = w,
            .codes4 = p.codes4,
            .scales4 = p.scales4,
            .codes2 = p.codes2,
            .scales2 = p.scales2,
            .enorm4 = p.enorm4,
            .enorm6 = p.enorm6,
            .wsq = wsq,
            .g = @intCast(g),
            .n_groups = @intCast(ng),
            .n = @intCast(n),
        }, s);
    }
}

/// Stage 1 4-bit screen (SIMT default for M=1..8 bandwidth efficiency; `screenW12` exposes gfx12 WMMA variant).
pub fn screen(l: *const Launcher, a: ScreenArgs, s: S) Error!void {
    if (a.m > 4) return screenW12(l, a, s);
    return screenSimt(l, a, s);
}

/// Stage 1 (gfx12 FP16 WMMA variant): v_wmma_f32_16x16x16_f16 over codes4, 100% batch-invariant across M=1..8.
pub fn screenW12(l: *const Launcher, a: ScreenArgs, s: S) Error!void {
    if (!l.dense.wmma12) return invalid("exl3 head screen arch");
    const rows: usize = @intCast(a.m);
    if (!takes(rows, @as(usize, @intCast(a.k)), @as(usize, @intCast(a.n))) or a.y_kind < 0 or a.y_kind > 2 or a.xh % 16 != 0) {
        return invalid("exl3 head screen shape");
    }
    var args: Args = .{};
    try args.add(a);
    const f = if (rows > 32) l.exl3.mm16.screen.screen_w12_m64 else if (rows > 16) l.exl3.mm16.screen.screen_w12_m32 else l.exl3.mm16.screen.screen_w12;
    const thr: usize = if (rows > 32) 256 else 128;
    try l.go(f, dim(@as(usize, @intCast(a.n)) / 128, 1, 1), dim(thr, 1, 1), 0, s, &args);
}

/// Stage 1 SIMT 4-bit screen.
pub fn screenSimt(l: *const Launcher, a: ScreenArgs, s: S) Error!void {
    if (!l.dense.wmma12) return invalid("exl3 head screen arch");
    const rows: usize = @intCast(a.m);
    if (!takes(rows, @as(usize, @intCast(a.k)), @as(usize, @intCast(a.n))) or a.y_kind < 0 or a.y_kind > 2 or a.xh % 16 != 0) {
        return invalid("exl3 head screen shape");
    }
    var args: Args = .{};
    try args.add(a);
    const f = l.exl3.mm16.screen.screen[if (rows == 1) 0 else if (rows <= 4) 1 else 2];
    try l.go(f, dim(@as(usize, @intCast(a.n)) / 128, 1, 1), dim(128, 1, 1), 0, s, &args);
}

/// Each row's `hot` best blocks of bmax [rows, nb] into list [rows, hot].
pub fn pick(l: *const Launcher, bmax: u64, list: u64, rows: usize, nb: usize, hot: usize, s: S) Error!void {
    if (!l.dense.wmma12) return invalid("exl3 head screen arch");
    if (rows == 0 or rows > @max(most_rows, most_rows_2b) or nb == 0 or nb > most_blocks or hot == 0 or hot > most_hot) return invalid("exl3 head screen pick");
    var a: Args = .{};
    try a.add(bmax);
    try a.add(list);
    try a.add(@as(c_int, @intCast(nb)));
    try a.add(@as(c_int, @intCast(hot)));
    try l.go(l.exl3.mm16.screen.pick, dim(rows, 1, 1), dim(512, 1, 1), 0, s, &a);
}

/// Find exact best_val per row over mm16-rescored list0 and mark non-done blocks needing Stage 2 refinement.
pub fn mark(l: *const Launcher, a: MarkArgs, s: S) Error!void {
    if (!l.dense.wmma12) return invalid("exl3 head screen arch");
    if (a.m <= 0 or a.m > most_rows or a.n <= 0 or @mod(a.n, 128) != 0 or @divExact(a.n, 128) > most_blocks or a.hot <= 0 or a.hot > most_hot) {
        return invalid("exl3 head screen mark");
    }
    var args: Args = .{};
    try args.add(a);
    const grid_x: usize = if (a.flags != 0) @max(@as(usize, @intCast(a.m)), 32) else 1;
    try l.go(l.exl3.mm16.screen.mark, dim(grid_x, 1, 1), dim(512, 1, 1), 0, s, &args);
}

/// Stage 2: refine only blocks with need_s2[b] == 1 using Plane 2 (+2-bit residual), writing surv_list[b] = b or -1.
pub fn refine(l: *const Launcher, a: RefineArgs, s: S) Error!void {
    if (!l.dense.wmma12) return invalid("exl3 head screen arch");
    const rows: usize = @intCast(a.m);
    if (!takes(rows, @as(usize, @intCast(a.k)), @as(usize, @intCast(a.n))) or a.y_kind < 0 or a.y_kind > 2 or a.xh % 16 != 0) {
        return invalid("exl3 head screen refine");
    }
    var args: Args = .{};
    try args.add(a);
    const f = l.exl3.mm16.screen.refine[if (rows == 1) 0 else if (rows <= 4) 1 else if (rows <= 8) 2 else if (rows <= 16) 3 else if (rows <= 32) 4 else 5];
    try l.go(f, dim(@as(usize, @intCast(a.n)) / 128, 1, 1), dim(128, 1, 1), 0, s, &args);
}

/// Pack K-group `g` of w [128, n] fp32 into symmetric 2-bit drafter codes and fp16 steps.
pub fn pack2b(l: *const Launcher, w: u64, codes: u64, scales: u64, g: usize, n: usize, s: S) Error!void {
    if (!l.dense.wmma12) return invalid("exl3 head screen 2b arch");
    if (n == 0 or n % 128 != 0 or n > std.math.maxInt(c_int)) return invalid("exl3 head screen 2b pack");
    var a: Args = .{};
    try a.add(w);
    try a.add(codes);
    try a.add(scales);
    try a.add(@as(c_int, @intCast(g)));
    try a.add(@as(c_int, @intCast(n)));
    try l.go(l.exl3.mm16.screen.pack2b, dim(n / 128, 1, 1), dim(128, 1, 1), 0, s, &a);
}

/// Build a trellis head's fast 2-bit drafter plane from identity rows `eye` [k, k] through mm16.
pub fn build2b(l: *const Launcher, eye: u64, w: u64, head: mm16.Member, codes: u64, scales: u64, k: usize, s: S) Error!void {
    return build2bEx(l, eye, w, head, codes, scales, k, false, s);
}

pub fn build2bEx(l: *const Launcher, eye: u64, w: u64, head: mm16.Member, codes: u64, scales: u64, k: usize, mul24: bool, s: S) Error!void {
    const n = head.n;
    if (!fits(k, n)) return invalid("exl3 head screen 2b build");
    for (0..k / 128) |g| {
        for (0..128 / 16) |c| {
            var one = head;
            one.y = w + c * 16 * n * 4;
            const x_at = eye + (g * 128 + c * 16) * k * 2;
            if (mul24) {
                try m24.mm16F16(l, one.t.halves, .{
                    .x = x_at,
                    .suh = one.suh,
                    .t = one.t.words,
                    .stride_k = @intCast(one.t.stride_k),
                    .stride_nb = @intCast(one.t.stride_nb),
                    .svh = one.svh,
                    .y = one.y,
                    .n = @intCast(n),
                    .x_kind = 1,
                    .y_kind = 0,
                    .m = 16,
                    .k = @intCast(k),
                    .sk = 1,
                    .rot = 0,
                }, s);
            } else {
                try mm16.project(l, x_at, 1, false, &.{one}, 0, 16, k, 1, 0, l.exl3.flags, s);
            }
        }
        try pack2b(l, w, codes, scales, g, n, s);
    }
}

/// Fast 2-bit drafter screen scores y [rows, n] and block maxima bmax [rows, n / 128].
pub fn screen2b(l: *const Launcher, a: Screen2bArgs, s: S) Error!void {
    if (!l.dense.wmma12) return invalid("exl3 head screen 2b arch");
    const rows: usize = @intCast(a.m);
    if (!takes2b(rows, @as(usize, @intCast(a.k)), @as(usize, @intCast(a.n))) or a.y_kind < 0 or a.y_kind > 2 or a.xh % 16 != 0) {
        return invalid("exl3 head screen 2b shape");
    }
    var args: Args = .{};
    try args.add(a);
    const fs = &l.exl3.mm16.screen;
    const f = if (rows == 1) fs.screen2b[0] else if (rows <= 4) fs.screen2b[1] else fs.screen2b_w12[if (rows <= 16) 0 else 1];
    try l.go(f, dim(@as(usize, @intCast(a.n)) / 128, 1, 1), dim(128, 1, 1), 0, s, &args);
}

/// mm16's unsplit product from rotated xh on the `blocks` 128-column blocks named at `list` (entries < 0 skipped).
pub fn project(l: *const Launcher, xh: u64, member: mm16.Member, y_kind: c_int, rows: usize, k: usize, list: u64, blocks: usize, s: S) Error!void {
    return projectEx(l, xh, member, y_kind, rows, k, list, blocks, false, s);
}

pub fn projectEx(l: *const Launcher, xh: u64, member: mm16.Member, y_kind: c_int, rows: usize, k: usize, list: u64, blocks: usize, mul24: bool, s: S) Error!void {
    if (!l.dense.wmma12) return invalid("exl3 mm16 list arch");
    if (rows == 0 or rows > 16 or blocks == 0 or k == 0 or k > std.math.maxInt(c_int) or xh % 8 != 0 or !mm16.sliceFits(k, 1)) return invalid("exl3 mm16 list shape");
    if ((y_kind != 0 and y_kind != 2) or member.n == 0 or member.n % 128 != 0 or member.n > std.math.maxInt(c_int)) return invalid("exl3 mm16 list member");
    if (mul24) {
        try m24.mm16List(l, member.t.halves, .{
            .x = xh,
            .suh = member.suh,
            .t = member.t.words,
            .stride_k = @intCast(member.t.stride_k),
            .stride_nb = @intCast(member.t.stride_nb),
            .svh = member.svh,
            .y = member.y,
            .n = @intCast(member.n),
            .x_kind = 1,
            .y_kind = y_kind,
            .m = @intCast(rows),
            .k = @intCast(k),
            .sk = 1,
            .rot = 0,
        }, list, blocks, s);
        return;
    }
    const wi = std.mem.indexOfScalar(u32, &mm16.widths, member.t.halves) orelse return invalid("exl3 mm16 list width");
    var a: mm16.MmArgs = .{ .x_kind = 1, .y_kind = y_kind, .m = @intCast(rows), .k = @intCast(k), .sk = 1, .count = 1 };
    a.x[0] = xh;
    a.suh[0] = member.suh;
    a.t[0] = member.t.words;
    a.stride_k[0] = @intCast(member.t.stride_k);
    a.stride_nb[0] = @intCast(member.t.stride_nb);
    a.svh[0] = member.svh;
    a.y[0] = member.y;
    a.n[0] = @intCast(member.n);
    a.nb_prefix[1] = @intCast(member.n / 128);
    var args: Args = .{};
    try args.add(a);
    try args.add(list);
    const fn_h = if (rows <= 8) l.exl3.mm16.screen.list8[wi] else l.exl3.mm16.screen.list[wi];
    try l.go(fn_h, dim(blocks, 1, 1), dim(256, 1, 1), 0, s, &args);
}

test "exl3 head screen: argument structs match the kernel layouts and Qwen4's head fits" {
    try std.testing.expectEqual(@as(usize, 8 * 8 + 4 * 4), @sizeOf(PackArgs));
    try std.testing.expectEqual(@as(usize, 9 * 8 + 4 * 4), @sizeOf(ScreenArgs));
    try std.testing.expectEqual(@as(usize, 7 * 8 + 4 * 4), @sizeOf(MarkArgs));
    try std.testing.expectEqual(@as(usize, 11 * 8 + 4 * 4), @sizeOf(RefineArgs));
    try std.testing.expectEqual(@as(usize, 5 * 8 + 4 * 4), @sizeOf(Screen2bArgs));
    try std.testing.expect(fits(2048, 248320) and takes(8, 2048, 248320) and !takes(8, 1152, 1024) and takes(4, 1152, 1024));
    try std.testing.expect(takes2b(32, 2048, 248320) and !takes2b(33, 2048, 248320) and takes2b(8, 1152, 1024));
    try std.testing.expect(fits(6656, 202112) and takes2b(16, 6656, 202112) and !fits(6656 + 128, 1024));
    try std.testing.expect(!fits(2048, 248320 + 64) and !fits(8192, 1024) and !fits(2048, 128 * 2049));
    try std.testing.expectEqual(@as(usize, 2048 / 32 * 248320 * 16), code4Bytes(2048, 248320));
    try std.testing.expectEqual(@as(usize, 2048 / 64 * 248320 * 16), code2Bytes(2048, 248320));
}

/// Fast 1-launch top-k over the `hot` exact-rescored BF16 blocks from `list` (rows <= 32, hot <= 32, topk <= 32).
pub fn draftTopk(l: *const Launcher, y: u64, list: u64, rows: usize, stride: usize, active_vocab: usize, hot: usize, topk: usize, out_ids: u64, out_vals: u64, s: S) Error!void {
    if (!l.dense.wmma12 or rows == 0 or hot == 0 or hot > 32 or topk == 0 or topk > 32 or stride == 0 or active_vocab == 0 or active_vocab > stride) return invalid("exl3 draft_topk");
    var args: Args = .{};
    try args.add(y);
    try args.add(list);
    try args.add(@as(c_int, @intCast(stride)));
    try args.add(@as(c_int, @intCast(active_vocab)));
    try args.add(@as(c_int, @intCast(hot)));
    try args.add(@as(c_int, @intCast(topk)));
    try args.add(out_ids);
    try args.add(out_vals);
    try l.go(l.exl3.mm16.screen.draft_topk, dim(rows, 1, 1), dim(256, 1, 1), 0, s, &args);
}

/// Fast 1-launch exact argmax over the rescored blocks (`list0` + non-negative `surv_list`).
pub fn argmax(l: *const Launcher, y: u64, list0: u64, surv_list: u64, y_kind: c_int, rows: usize, vocab: usize, hot: usize, out: u64, s: S) Error!void {
    if (!l.dense.wmma12 or rows == 0 or vocab == 0 or vocab % 128 != 0 or vocab / 128 > most_blocks or hot == 0) return invalid("exl3 head_screen_argmax");
    var args: Args = .{};
    try args.add(y);
    try args.add(list0);
    try args.add(surv_list);
    try args.add(y_kind);
    try args.add(@as(c_int, @intCast(vocab)));
    try args.add(@as(c_int, @intCast(vocab / 128)));
    try args.add(@as(c_int, @intCast(hot)));
    try args.add(out);
    try l.go(l.exl3.mm16.screen.argmax, dim(rows, 1, 1), dim(256, 1, 1), 0, s, &args);
}
