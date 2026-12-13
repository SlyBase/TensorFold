//! Small-M (1..32 rows) gfx12 WMMA EXL3 projections and the 1..16-row router with its pick fused (exl3.hip).

const std = @import("std");
const Launcher = @import("../launches.zig").Launcher;
const Module = @import("../module.zig").Module;
const Function = @import("../module.zig").Function;
const util = @import("util.zig");
const Trellis = @import("exl3.zig").Trellis;
const PlanArgs = @import("plan.zig").PlanArgs;
const GdnConvAnchorArgs = @import("anchor.zig").GdnConvAnchorArgs;
const DenseGnormM16Args = @import("exl3_m5.zig").DenseGnormM16Args;
pub const screen = @import("exl3_head_screen.zig");
const S = util.S;
const Args = util.Args;
const Error = util.Error;
const dim = util.dim;
const cdiv = util.cdiv;
const invalid = util.invalid;

/// Trellis widths (half-bits a weight) with a small-M WMMA projection.
pub const widths = [_]u32{ 10, 12, 16 };
/// Widest K slice a split launch takes (the R9700 sweep's best at every row count: SK 2 for K 2048, 4 for 4096).
pub const most_slice: usize = 1024;
/// Rows a projection launch takes: past 16, two 16-row tiles of x share each decoded weight tile.
pub const most_rows: usize = 32;
/// Router shapes the fused router takes: hidden width and experts plus the shared gate's row.
pub const router_most_d: usize = 2048;
pub const router_most_e: usize = 257;

/// Matches Exl3MmArgs in mm16.hpp.
pub const MmArgs = extern struct {
    x: [4]u64 = @splat(0),
    suh: [4]u64 = @splat(0),
    t: [4]u64 = @splat(0),
    stride_k: [4]c_longlong = @splat(0),
    stride_nb: [4]c_longlong = @splat(0),
    svh: [4]u64 = @splat(0),
    y: [4]u64 = @splat(0),
    z: u64 = 0,
    flags: u64 = 0,
    n: [4]c_int = @splat(0),
    nb_prefix: [5]c_int = @splat(0),
    x_kind: c_int = 0,
    y_kind: c_int = 0,
    m: c_int = 0,
    k: c_int = 0,
    sk: c_int = 1,
    count: c_int = 0,
};

/// Matches Exl3MmGdnArgs in mm16_gdn.hpp.
pub const MmGdnArgs = extern struct {
    x: u64 = 0,
    suh: [2]u64 = @splat(0),
    t: [2]u64 = @splat(0),
    stride_k: [2]c_longlong = @splat(0),
    stride_nb: [2]c_longlong = @splat(0),
    svh: [2]u64 = @splat(0),
    y_z: u64 = 0,
    z_sk: u64 = 0,
    flags: u64 = 0,
    conv_weight: u64 = 0,
    qw: u64 = 0,
    kw_w: u64 = 0,
    wa: u64 = 0,
    wb: u64 = 0,
    a_log: u64 = 0,
    dt_bias: u64 = 0,
    qkv_norm: u64 = 0,
    gb_buf: u64 = 0,
    y_gdn: u64 = 0,
    plan: PlanArgs = .{},
    n: [2]c_int = @splat(0),
    nb0: c_int = 0,
    nb_total: c_int = 0,
    x_kind: c_int = 0,
    y_kind: c_int = 0,
    m: c_int = 0,
    k: c_int = 0,
    sk: c_int = 1,
    layer: c_int = 0,
    kernel: c_int = 4,
    key_heads: c_int = 0,
    value_heads: c_int = 0,
    qk_eps: f32 = 1e-6,
};

/// Matches Exl3RouterArgs in router16.hpp.
pub const RouterArgs = extern struct {
    x: u64,
    rows: u64,
    logits: u64,
    pick: u64 = 0,
    wts: u64 = 0,
    uids: u64 = 0,
    ucount: u64 = 0,
    members: u64 = 0,
    flag: u64 = 0,
    m: c_int,
    d: c_int,
    e: c_int,
    top_k: c_int = 0,
    maxm: c_int = 0,
    xitems: u64 = 0,
    chunk: c_int = 0,
};

pub const Fns = struct {
    mm: [widths.len]Function,
    mm_rot: [widths.len]Function,
    mm8: [widths.len]Function,
    mm8_rot: [widths.len]Function,
    /// The 17..32-row kernels: [fused rot_in]
    mm32: [widths.len][2]Function,
    mm_rot_gdn: [widths.len]Function,
    mm8_rot_gdn_anchor: [widths.len]Function,
    mm16_rot_gdn_anchor: [widths.len]Function,
    mm_rot_gdn_f16: [widths.len]Function,
    /// [row_kind: 0=f32, 1=f16, 2=bf16][bf16 x]
    router: [3][2]Function,
    router4: [3][2]Function,
    /// Zero-LDS 64T M=1 decode router [bf16 x]
    router1: [2]Function,
    router1_sel: [3][2]Function,
    screen: screen.Fns,

    pub fn load(m: Module) Error!Fns {
        @setEvalBranchQuota(200_000);
        var f: Fns = undefined;
        inline for (widths, 0..) |k2, i| {
            f.mm[i] = try m.function(std.fmt.comptimePrint("tf_exl3_mm16_k{d}_w4", .{k2}));
            f.mm_rot[i] = try m.function(std.fmt.comptimePrint("tf_exl3_mm16_rot_k{d}_w4", .{k2}));
            f.mm8[i] = try m.function(std.fmt.comptimePrint("tf_exl3_mm8_k{d}_w4", .{k2}));
            f.mm8_rot[i] = try m.function(std.fmt.comptimePrint("tf_exl3_mm8_rot_k{d}_w4", .{k2}));
            f.mm32[i] = .{
                try m.function(std.fmt.comptimePrint("tf_exl3_mm32_k{d}_w4", .{k2})),
                try m.function(std.fmt.comptimePrint("tf_exl3_mm32_rot_k{d}_w4", .{k2})),
            };
            f.mm_rot_gdn[i] = try m.function(std.fmt.comptimePrint("tf_exl3_mm16_rot_gdn_k{d}_w4", .{k2}));
            f.mm_rot_gdn_f16[i] = try m.function(std.fmt.comptimePrint("tf_exl3_mm16_rot_gdn_k{d}_w4_f16", .{k2}));
            f.mm8_rot_gdn_anchor[i] = try m.function(std.fmt.comptimePrint("tf_exl3_mm8_rot_gdn_anchor_k{d}_w4", .{k2}));
            f.mm16_rot_gdn_anchor[i] = try m.function(std.fmt.comptimePrint("tf_exl3_mm16_rot_gdn_anchor_k{d}_w4", .{k2}));
        }
        f.router = .{
            .{ try m.function("tf_exl3_router16_f32_h"), try m.function("tf_exl3_router16_f32_b") },
            .{ try m.function("tf_exl3_router16_f16_h"), try m.function("tf_exl3_router16_f16_b") },
            .{ try m.function("tf_exl3_router16_b16_h"), try m.function("tf_exl3_router16_b16_b") },
        };
        f.router4 = .{
            .{ try m.function("tf_exl3_router4_f32_h"), try m.function("tf_exl3_router4_f32_b") },
            .{ try m.function("tf_exl3_router4_f16_h"), try m.function("tf_exl3_router4_f16_b") },
            .{ try m.function("tf_exl3_router4_b16_h"), try m.function("tf_exl3_router4_b16_b") },
        };
        f.router1 = .{ try m.function("tf_exl3_router1_h"), try m.function("tf_exl3_router1_b") };
        f.router1_sel = .{
            .{ try m.function("tf_exl3_router1_sel_f32_h"), try m.function("tf_exl3_router1_sel_f32_b") },
            .{ try m.function("tf_exl3_router1_sel_f16_h"), try m.function("tf_exl3_router1_sel_f16_b") },
            .{ try m.function("tf_exl3_router1_sel_b16_h"), try m.function("tf_exl3_router1_sel_b16_b") },
        };
        f.screen = try screen.Fns.load(m);
        return f;
    }
};

/// One projection of a small-M group: its trellis, scales and output rows [rows, n].
pub const Member = struct { suh: u64, t: Trellis, svh: u64, y: u64, n: usize };

/// Whether K splits into `sk` slices the kernel stages whole: 128-wide blocks, chunks of at most 512 columns.
pub fn sliceFits(k: usize, sk: usize) bool {
    if (sk == 0 or k % (sk * 128) != 0) return false;
    const slice = k / sk;
    return slice <= 512 or slice % 512 == 0;
}

/// K slices of a rotating launch, one choice at every row count: the fewest within `most_slice` (0: none fit).
pub fn splitK(k: usize) usize {
    for ([_]usize{ 1, 2, 4, 8, 16 }) |sk| {
        if (sliceFits(k, sk) and k / sk <= most_slice) return sk;
    }
    return 0;
}

/// K slices by output block count: narrow K>=4096 (`total_nb <= 16`) uses SK=8 (128 WGs = 2/CU, 1 chunk); wide uses splitK(k).
pub fn splitKFor(k: usize, total_nb: usize) usize {
    _ = total_nb;
    return splitK(k);
}

/// Bytes of fp32 partials a split launch needs: [sk, rows, total_nb * 128].
pub fn partialBytes(sk: usize, rows: usize, total_nb: usize) usize {
    return if (sk > 1) sk * rows * total_nb * 128 * 4 else 0;
}

/// y_i [rows, n_i] = rot(x) W_i H / sqrt(128) * svh_i for 1..4 members; without `rot`, x is fp16 xh already rotated.
pub fn project(
    l: *const Launcher,
    x: u64,
    x_kind: c_int,
    rot: bool,
    members: []const Member,
    y_kind: c_int,
    rows: usize,
    k: usize,
    sk: usize,
    z: u64,
    flags: u64,
    s: S,
) Error!void {
    if (!l.dense.wmma12) return invalid("exl3 mm16 arch");
    if (members.len == 0 or members.len > 4 or rows == 0 or rows > most_rows) return invalid("exl3 mm16 shape");
    if (k == 0 or k > std.math.maxInt(c_int) or sk == 0 or sk > 65535 or (!rot and x % 8 != 0)) return invalid("exl3 mm16 k");
    const halves = members[0].t.halves;
    const wi = std.mem.indexOfScalar(u32, &widths, halves) orelse return invalid("exl3 mm16 width");
    if ((y_kind != 0 and y_kind != 2) or (rot and (x_kind < 0 or x_kind > 2)) or !sliceFits(k, sk)) {
        return invalid("exl3 mm16 kinds");
    }
    const most: u64 = std.math.maxInt(c_longlong);
    var a: MmArgs = .{ .z = z, .flags = flags, .x_kind = x_kind, .y_kind = y_kind, .m = @intCast(rows), .k = @intCast(k), .sk = @intCast(sk), .count = @intCast(members.len) };
    var total_nb: usize = 0;
    for (members, 0..) |mb, i| {
        if (mb.t.halves != halves or mb.n == 0 or mb.n % 128 != 0 or mb.n > std.math.maxInt(c_int)) return invalid("exl3 mm16 member");
        if (mb.t.stride_k > most or mb.t.stride_nb > most) return invalid("exl3 mm16 strides");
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
    if (sk > 1 and (z == 0 or flags == 0 or total_nb > @import("exl3.zig").Fns.flags_cap)) return invalid("exl3 mm16 split");
    var args: Args = .{};
    try args.add(a);
    const fns = &l.exl3.mm16;
    const f = if (rows > 16) fns.mm32[wi][@intFromBool(rot)] else if (rows <= 8) (if (rot) fns.mm8_rot[wi] else fns.mm8[wi]) else if (rot) fns.mm_rot[wi] else fns.mm[wi];
    try l.go(f, dim(total_nb, sk, 1), dim(256, 1, 1), 0, s, &args);
}

/// The pick's outputs the router's last block writes (select_group_body's).
pub const Pick = struct { pick: u64, wts: u64, uids: u64, ucount: u64, members: u64, top_k: usize, xitems: u64 = 0, chunk: usize = 0 };

/// Router logits [r, e] in window-router order (`row_kind`: 0=f32, 1=f16, 2=bf16), with `pick` grouped too.
pub fn router(l: *const Launcher, x: u64, x_kind: c_int, rows: u64, row_kind: u8, logits: u64, pick: ?Pick, flag: u64, r: usize, d: usize, e: usize, s: S) Error!bool {
    if (!l.dense.wmma12 or r == 0 or r > 16 or d == 0 or d % 128 != 0 or d > router_most_d or e == 0 or e > router_most_e or row_kind > 2) return false;
    if ((x_kind != 1 and x_kind != 2) or x % 8 != 0 or rows % (if (row_kind != 0) @as(u64, 8) else 16) != 0) return false;
    if (pick) |p| if (p.top_k == 0 or p.top_k > 8 or flag == 0 or e < 2) return false;
    if (r == 1 and pick == null) {
        var args: Args = .{};
        try args.add(x);
        try args.add(rows);
        try args.add(logits);
        try args.add(@as(c_int, @intCast(d)));
        try args.add(@as(c_int, @intCast(e)));
        try args.add(@as(c_int, @intCast(row_kind)));
        try l.go(l.exl3.mm16.router1[@intFromBool(x_kind == 2)], dim(cdiv(e, 2), 1, 1), dim(64, 1, 1), 0, s, &args);
        return true;
    }
    var a: RouterArgs = .{ .x = x, .rows = rows, .logits = logits, .flag = flag, .m = @intCast(r), .d = @intCast(d), .e = @intCast(e), .maxm = @intCast(r) };
    if (pick) |p| {
        a.pick = p.pick;
        a.wts = p.wts;
        a.uids = p.uids;
        a.ucount = p.ucount;
        a.members = p.members;
        a.top_k = @intCast(p.top_k);
        a.xitems = p.xitems;
        a.chunk = @intCast(p.chunk);
    }
    var args: Args = .{};
    try args.add(a);
    if (r == 1) {
        try l.go(l.exl3.mm16.router1_sel[row_kind][@intFromBool(x_kind == 2)], dim(cdiv(e, 2), 1, 1), dim(64, 1, 1), 0, s, &args);
        return true;
    }
    const use4 = r <= 4;
    const fn_r = if (use4) l.exl3.mm16.router4[row_kind][@intFromBool(x_kind == 2)] else l.exl3.mm16.router[row_kind][@intFromBool(x_kind == 2)];
    const grid_x = cdiv(e, 4);
    const tpb: usize = if (use4) 256 else 512;
    try l.go(fn_r, dim(grid_x, 1, 1), dim(tpb, 1, 1), 0, s, &args);
    return true;
}

/// Fused small-M (1..16) gfx12 WMMA qkv+z projection + conv + SiLU + Q/K RMSNorm + a/b dot + GDN plan1 recurrence.
pub fn projectGdn(l: *const Launcher, halves: u32, f16_state: bool, arg: MmGdnArgs, s: S) Error!void {
    if (!l.dense.wmma12) return invalid("exl3 mm16_gdn arch");
    const wi = std.mem.indexOfScalar(u32, &widths, halves) orelse return invalid("exl3 mm16_gdn width");
    if (arg.m <= 0 or arg.m > 16 or arg.k <= 0 or arg.sk <= 0 or arg.sk > 65535) return invalid("exl3 mm16_gdn shape");
    const k: usize = @intCast(arg.k);
    const sk: usize = @intCast(arg.sk);
    if (!sliceFits(k, sk) or k % 8 != 0 or arg.x % 16 != 0) return invalid("exl3 mm16_gdn k");
    if ((arg.x_kind != 1 and arg.x_kind != 2) or (arg.y_kind != 1 and arg.y_kind != 2)) return invalid("exl3 mm16_gdn kind");
    if (arg.nb0 <= 0 or arg.nb_total <= arg.nb0 or arg.key_heads <= 0 or arg.value_heads <= 0) return invalid("exl3 mm16_gdn heads");
    if (arg.value_heads > 128 or @rem(arg.value_heads, arg.key_heads) != 0) return invalid("exl3 mm16_gdn ratio");
    if (@divExact(arg.value_heads, arg.key_heads) > 8) return invalid("exl3 mm16_gdn ratio");
    if (arg.kernel < 1 or arg.kernel > 8 or arg.flags == 0 or (sk > 1 and arg.z_sk == 0)) return invalid("exl3 mm16_gdn buf");
    if (arg.n[0] != (2 * arg.key_heads + arg.value_heads) * 128 or arg.n[1] != arg.value_heads * 128) return invalid("exl3 mm16_gdn n");
    if (arg.nb0 * 128 != arg.n[0] or (arg.nb_total - arg.nb0) * 128 != arg.n[1]) return invalid("exl3 mm16_gdn nb");
    var a: Args = .{};
    try a.add(arg);
    const fn_h = if (f16_state) l.exl3.mm16.mm_rot_gdn_f16[wi] else l.exl3.mm16.mm_rot_gdn[wi];
    const nb_total: usize = @intCast(arg.nb_total);
    try l.go(fn_h, dim(nb_total, sk, 1), dim(256, 1, 1), 0, s, &a);
}

test "exl3 mm16: K slices stay within 1024 columns and stage whole chunks" {
    try std.testing.expectEqual(@as(usize, 2), splitK(2048));
    try std.testing.expectEqual(@as(usize, 4), splitK(4096));
    try std.testing.expectEqual(@as(usize, 1), splitK(512));
    try std.testing.expectEqual(@as(usize, 0), splitK(1280));
    try std.testing.expect(!sliceFits(1280, 2) and sliceFits(1280, 10) and sliceFits(2048, 1) and !sliceFits(2048, 32));
    try std.testing.expectEqual(@as(usize, 0), partialBytes(1, 16, 96));
    try std.testing.expectEqual(@as(usize, 4 * 16 * 96 * 128 * 4), partialBytes(4, 16, 96));
}

test "exl3 mm16: argument structs match the kernels' layouts" {
    try std.testing.expectEqual(@as(usize, 4 * 7 * 8 + 16 + 16 + 20 + 24 + 4), @sizeOf(MmArgs));
    try std.testing.expectEqual(@as(usize, 9 * 8 + 5 * 4 + 4), @sizeOf(RouterArgs));
    try std.testing.expectEqual(@as(usize, 24 * 8 + @sizeOf(PlanArgs) + 14 * 4), @sizeOf(MmGdnArgs));
}

/// Matches Exl3Mm8GdnAnchorArgs in mm8_gdn_anchor.hpp.
pub const MmGdnAnchorArgs = extern struct {
    mm: MmArgs,
    gdn: GdnConvAnchorArgs,
    out: DenseGnormM16Args,
};

/// Fused 1-launch qkv + z + deferred-anchor GDN conv + a/b + replay + verify (`DK=128`, `slots=1`).
pub fn mmGdnAnchor(l: *const Launcher, halves: u32, m8: bool, a: MmGdnAnchorArgs, s: S) Error!void {
    if (!l.dense.wmma12) return invalid("exl3 mm gdn_anchor arch");
    const wi = std.mem.indexOfScalar(u32, &widths, halves) orelse return invalid("exl3 mm gdn_anchor width");
    const total_wgs: usize = @intCast(a.mm.nb_prefix[2] * a.mm.sk);
    var args: Args = .{};
    try args.add(a);
    const f = if (m8) l.exl3.mm16.mm8_rot_gdn_anchor[wi] else l.exl3.mm16.mm16_rot_gdn_anchor[wi];
    try l.go(f, dim(total_wgs, 1, 1), dim(256, 1, 1), 0, s, &args);
}
