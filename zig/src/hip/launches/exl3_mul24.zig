//! EXL3-INT8 (mul24 0x00DCD12D) gfx1201 HIP launches (exl3_mul24.hip); credit kusuriya-labs & powderluv/plasm.

const std = @import("std");
const Launcher = @import("../launches.zig").Launcher;
const Module = @import("../module.zig").Module;
const Function = @import("../module.zig").Function;
const exl3 = @import("exl3.zig");
const w4a8 = @import("exl3_w4a8.zig");
const util = @import("util.zig");

const S = util.S;
const Args = util.Args;
const Error = util.Error;
const dim = util.dim;
const cdiv = util.cdiv;
const invalid = util.invalid;

pub const widths = [_]u32{ 8, 12 };
pub const dense_bm: usize = 256;
pub const moe_bm_f16: usize = 128;
pub const moe_bm_i8: usize = 256;
pub const max_group: usize = 4;

pub fn widthIdx(halves: u32) ?usize {
    return switch (halves) {
        8 => 0,
        12 => 1,
        else => null,
    };
}

pub const DenseF16Args = extern struct {
    xh: u64,
    t: u64,
    stride_k: c_longlong,
    stride_nb: c_longlong,
    svh: u64,
    y: u64,
    y_kind: c_int,
    m: c_int,
    k: c_int,
    n: c_int,
    m0: c_int,
    m_count: c_int,
    nb0: c_int,
};

pub const MoeGuF16Args = extern struct {
    xg: u64,
    xu: u64,
    tg_base: u64,
    tu_base: u64,
    tg_ptrs: u64,
    tu_ptrs: u64,
    stride_e: c_longlong,
    stride_k: c_longlong,
    stride_nb: c_longlong,
    items: u64,
    item_count: u64,
    svh_g: u64,
    svh_u: u64,
    suh_d: u64,
    xd: u64,
    k: c_int,
    n: c_int,
    limit: f32,
    act_mode: c_int,
    item_start: c_int,
};

pub const MoeDnF16Args = extern struct {
    xd: u64,
    td_base: u64,
    td_ptrs: u64,
    stride_e: c_longlong,
    stride_k: c_longlong,
    stride_nb: c_longlong,
    items: u64,
    item_count: u64,
    members: u64,
    svh_d: u64,
    y: u64,
    y_kind: c_int,
    k: c_int,
    d: c_int,
    item_start: c_int,
};

pub const MmArgs = extern struct {
    x: u64,
    suh: u64,
    t: u64,
    stride_k: c_longlong,
    stride_nb: c_longlong,
    svh: u64,
    y: u64,
    z: u64 = 0,
    flags: u64 = 0,
    n: c_int,
    x_kind: c_int,
    y_kind: c_int,
    m: c_int,
    k: c_int,
    sk: c_int = 1,
    rot: c_int = 1,
};

pub const GroupMat = extern struct {
    suh: u64 = 0,
    t: u64 = 0,
    stride_k: c_longlong = 0,
    stride_nb: c_longlong = 0,
    svh: u64 = 0,
    y: u64 = 0,
    n: c_int = 0,
    nb_off: c_int = 0,
    k2: c_int = 8,
    _pad: c_int = 0,
};

pub const GroupArgs = extern struct {
    x: u64,
    mats: [max_group]GroupMat,
    z: u64 = 0,
    flags: u64 = 0,
    count: c_int,
    x_kind: c_int,
    y_kind: c_int,
    m: c_int,
    k: c_int,
    sk: c_int = 1,
};

pub const GnormArgs = extern struct {
    gnorm_y: u64,
    gnorm_w: u64,
    gnorm_z: u64,
    suh: u64,
    t: u64,
    stride_k: c_longlong,
    stride_nb: c_longlong,
    svh: u64,
    y: u64,
    z: u64 = 0,
    flags: u64 = 0,
    x_kind: c_int,
    y_kind: c_int,
    gnorm_sig: c_int,
    gnorm_eps: f32,
    m: c_int,
    k: c_int,
    n: c_int,
    sk: c_int = 1,
};

pub const MoeDecGuArgs = extern struct {
    x: u64,
    suh_g: u64,
    suh_u: u64,
    tp_g: u64,
    tp_u: u64,
    svh_g: u64,
    svh_u: u64,
    suh_d: u64,
    uids: u64,
    ucount: u64,
    members: u64,
    xd_q: u64,
    xd_sc: u64,
    z: u64 = 0,
    flags: u64 = 0,
    k2_g: u64 = 0,
    x_kind: c_int,
    k: c_int,
    n: c_int,
    maxm: c_int,
    slots: c_int,
    sk: c_int = 1,
    limit: f32,
};

pub const MoeDecDnArgs = extern struct {
    xd_q: u64,
    xd_sc: u64,
    tp_d: u64,
    svh_d: u64,
    uids: u64,
    ucount: u64,
    members: u64,
    y: u64,
    k2_d: u64 = 0,
    y_kind: c_int,
    i: c_int,
    d: c_int,
    maxm: c_int,
};

pub const Fns = struct {
    dense_f16: [2]Function,
    moe_gu_f16: [2]Function,
    moe_dn_f16: [2]Function,
    dense_i8: [2]Function,
    moe_gu_i8: [2]Function,
    moe_dn_i8: [2]Function,
    mm16_f16: [2]Function,
    mm16_f16_group: Function,
    mm16_list: [2]Function,
    dec_i8: [2]Function,
    dec_i8_group: [2]Function,
    dec_i8_gnorm: [2]Function,
    dec_i8_gdn: [2][2]Function,
    moe_dec_gu: [3]Function,
    moe_dec_dn: [3]Function,

    pub fn load(mod: Module) Error!Fns {
        return .{
            .dense_f16 = .{ try mod.function("tf_exl3_m24_dense_f16_k8"), try mod.function("tf_exl3_m24_dense_f16_k12") },
            .moe_gu_f16 = .{ try mod.function("tf_exl3_m24_moe_gu_f16_k8"), try mod.function("tf_exl3_m24_moe_gu_f16_k12") },
            .moe_dn_f16 = .{ try mod.function("tf_exl3_m24_moe_dn_f16_k8"), try mod.function("tf_exl3_m24_moe_dn_f16_k12") },
            .dense_i8 = .{ try mod.function("tf_exl3_m24_dense_i8_k8"), try mod.function("tf_exl3_m24_dense_i8_k12") },
            .moe_gu_i8 = .{ try mod.function("tf_exl3_m24_moe_gu_i8_k8"), try mod.function("tf_exl3_m24_moe_gu_i8_k12") },
            .moe_dn_i8 = .{ try mod.function("tf_exl3_m24_moe_dn_i8_k8"), try mod.function("tf_exl3_m24_moe_dn_i8_k12") },
            .mm16_f16 = .{ try mod.function("tf_exl3_m24_mm16_f16_k8"), try mod.function("tf_exl3_m24_mm16_f16_k12") },
            .mm16_f16_group = try mod.function("tf_exl3_m24_mm16_f16_group"),
            .mm16_list = .{ try mod.function("tf_exl3_m24_mm16_list_k8"), try mod.function("tf_exl3_m24_mm16_list_k12") },
            .dec_i8 = .{ try mod.function("tf_exl3_m24_dec_i8_k8"), try mod.function("tf_exl3_m24_dec_i8_k12") },
            .dec_i8_group = .{ try mod.function("tf_exl3_m24_dec_i8_group_k8"), try mod.function("tf_exl3_m24_dec_i8_group_k12") },
            .dec_i8_gnorm = .{ try mod.function("tf_exl3_m24_dec_i8_gnorm_k8"), try mod.function("tf_exl3_m24_dec_i8_gnorm_k12") },
            .dec_i8_gdn = .{
                .{ try mod.function("tf_exl3_m24_dec_i8_gdn_k8"), try mod.function("tf_exl3_m24_dec_i8_gdn_k8_f16") },
                .{ try mod.function("tf_exl3_m24_dec_i8_gdn_k12"), try mod.function("tf_exl3_m24_dec_i8_gdn_k12_f16") },
            },
            .moe_dec_gu = .{ try mod.function("tf_exl3_m24_moe_dec_gu_i8_k8"), try mod.function("tf_exl3_m24_moe_dec_gu_i8_k12"), try mod.function("tf_exl3_m24_moe_dec_gu_i8_mix") },
            .moe_dec_dn = .{ try mod.function("tf_exl3_m24_moe_dec_dn_i8_k8"), try mod.function("tf_exl3_m24_moe_dec_dn_i8_k12"), try mod.function("tf_exl3_m24_moe_dec_dn_i8_mix") },
        };
    }
};

pub fn splitK(k: usize, nb: usize) usize {
    if (nb == 0 or nb > exl3.Fns.flags_cap) return 1;
    // Saturate all 64 R9700 CUs (>= 128 WGs) independent of M (keeps M=1 == M=8 batch-invariant).
    var sk: usize = if (nb <= 8) 16 else if (nb <= 16) 8 else if (nb <= 32) 4 else 2;
    while (sk > 1 and (k % (sk * 128) != 0 or k < sk * 128)) sk /= 2;
    return sk;
}

pub fn moeGuSplitK(k: usize, nb: usize, max_u: usize) usize {
    if (nb == 0 or max_u * nb > exl3.Fns.flags_cap) return 1;
    var sk: usize = 4;
    while (sk > 1 and (k % (sk * 128) != 0 or k < sk * 128)) sk /= 2;
    return sk;
}

pub fn denseF16SubMs(l: *const Launcher, halves: u32, a: DenseF16Args, s: S) Error!void {
    if (!l.dense.wmma12) return invalid("exl3_mul24 arch");
    const wi = widthIdx(halves) orelse return invalid("exl3_mul24 width");
    const m: usize = @intCast(a.m);
    const k: usize = @intCast(a.k);
    const n: usize = @intCast(a.n);
    const nb_tot = n / 128;
    const row_step = w4a8.subMsRowSlice(m, n, k, halves, 2, w4a8.sub_ms_target);
    const nb_step = w4a8.subMsNBlockSlice(@min(m, row_step), nb_tot, k, halves, 2, w4a8.sub_ms_target);
    var r0: usize = 0;
    while (r0 < m) : (r0 += row_step) {
        const mc = @min(row_step, m - r0);
        var nb0: usize = 0;
        while (nb0 < nb_tot) : (nb0 += nb_step) {
            const nbc = @min(nb_step, nb_tot - nb0);
            var cur = a;
            cur.m0 = @intCast(r0);
            cur.m_count = @intCast(mc);
            cur.nb0 = @intCast(nb0);
            var args: Args = .{};
            try args.add(cur);
            try l.go(l.exl3_mul24.dense_f16[wi], dim(nbc, cdiv(mc, dense_bm), 1), dim(256, 1, 1), 0, s, &args);
        }
    }
}

pub fn denseI8SubMs(l: *const Launcher, halves: u32, a: w4a8.DenseArgs, s: S) Error!void {
    if (!l.dense.wmma12) return invalid("exl3_mul24 arch");
    const wi = widthIdx(halves) orelse return invalid("exl3_mul24 width");
    const m: usize = @intCast(a.m);
    const k: usize = @intCast(a.k);
    const n: usize = @intCast(a.mat.n);
    const nb_tot = n / 128;
    const row_step = w4a8.subMsRowSlice(m, n, k, halves, 2, w4a8.sub_ms_target);
    const nb_step = w4a8.subMsNBlockSlice(@min(m, row_step), nb_tot, k, halves, 2, w4a8.sub_ms_target);
    var r0: usize = 0;
    while (r0 < m) : (r0 += row_step) {
        const mc = @min(row_step, m - r0);
        var nb0: usize = 0;
        while (nb0 < nb_tot) : (nb0 += nb_step) {
            const nbc = @min(nb_step, nb_tot - nb0);
            var cur = a;
            cur.m0 = @intCast(r0);
            cur.m_count = @intCast(mc);
            cur.nb0 = @intCast(nb0);
            var args: Args = .{};
            try args.add(cur);
            try l.go(l.exl3_mul24.dense_i8[wi], dim(nbc, cdiv(mc, dense_bm), 1), dim(256, 1, 1), 0, s, &args);
        }
    }
}

pub fn moeGuF16SubMs(l: *const Launcher, halves: u32, a: MoeGuF16Args, cap: usize, pairs: usize, s: S) Error!void {
    if (!l.dense.wmma12) return invalid("exl3_mul24 arch");
    const wi = widthIdx(halves) orelse return invalid("exl3_mul24 width");
    const n: usize = @intCast(a.n);
    const k: usize = @intCast(a.k);
    const step = w4a8.subMsItemSlice(cap, pairs, n, k, halves, 2, 2, w4a8.sub_ms_target);
    var item0: usize = 0;
    while (item0 < cap) : (item0 += step) {
        const ic = @min(step, cap - item0);
        var cur = a;
        cur.item_start = @intCast(item0);
        var args: Args = .{};
        try args.add(cur);
        try l.go(l.exl3_mul24.moe_gu_f16[wi], dim(n / 128, ic, 1), dim(256, 1, 1), 0, s, &args);
    }
}

pub fn moeDnF16SubMs(l: *const Launcher, halves: u32, a: MoeDnF16Args, cap: usize, pairs: usize, s: S) Error!void {
    if (!l.dense.wmma12) return invalid("exl3_mul24 arch");
    const wi = widthIdx(halves) orelse return invalid("exl3_mul24 width");
    const d: usize = @intCast(a.d);
    const k: usize = @intCast(a.k);
    const step = w4a8.subMsItemSlice(cap, pairs, d, k, halves, 1, 4, w4a8.sub_ms_target);
    var item0: usize = 0;
    while (item0 < cap) : (item0 += step) {
        const ic = @min(step, cap - item0);
        var cur = a;
        cur.item_start = @intCast(item0);
        var args: Args = .{};
        try args.add(cur);
        try l.go(l.exl3_mul24.moe_dn_f16[wi], dim(d / 128, ic, 1), dim(256, 1, 1), 0, s, &args);
    }
}

pub fn moeGuI8SubMs(l: *const Launcher, halves: u32, a: w4a8.MoeGateUpArgs, cap: usize, pairs: usize, s: S) Error!void {
    if (!l.dense.wmma12) return invalid("exl3_mul24 arch");
    const wi = widthIdx(halves) orelse return invalid("exl3_mul24 width");
    const n: usize = @intCast(a.n);
    const k: usize = @intCast(a.k);
    const step = w4a8.subMsItemSlice(cap, pairs, n, k, halves, 2, 2, w4a8.sub_ms_target);
    var item0: usize = 0;
    while (item0 < cap) : (item0 += step) {
        const ic = @min(step, cap - item0);
        var cur = a;
        cur.item_start = @intCast(item0);
        var args: Args = .{};
        try args.add(cur);
        try l.go(l.exl3_mul24.moe_gu_i8[wi], dim(n / 128, ic, 1), dim(512, 1, 1), 0, s, &args);
    }
}

pub fn moeDnI8SubMs(l: *const Launcher, halves: u32, a: w4a8.MoeDownArgs, cap: usize, pairs: usize, s: S) Error!void {
    if (!l.dense.wmma12) return invalid("exl3_mul24 arch");
    const wi = widthIdx(halves) orelse return invalid("exl3_mul24 width");
    const d: usize = @intCast(a.d);
    const k: usize = @intCast(a.k);
    const step = w4a8.subMsItemSlice(cap, pairs, d, k, halves, 1, 4, w4a8.sub_ms_target);
    var item0: usize = 0;
    while (item0 < cap) : (item0 += step) {
        const ic = @min(step, cap - item0);
        var cur = a;
        cur.item_start = @intCast(item0);
        var args: Args = .{};
        try args.add(cur);
        try l.go(l.exl3_mul24.moe_dn_i8[wi], dim(d / 128, ic, 1), dim(256, 1, 1), 0, s, &args);
    }
}

pub fn mm16F16(l: *const Launcher, halves: u32, a: MmArgs, s: S) Error!void {
    if (!l.dense.wmma12) return invalid("exl3_mul24 arch");
    const wi = widthIdx(halves) orelse return invalid("exl3_mul24 width");
    var args: Args = .{};
    try args.add(a);
    try l.go(l.exl3_mul24.mm16_f16[wi], dim(@as(usize, @intCast(a.n)) / 128, @as(usize, @intCast(a.sk)), 1), dim(256, 1, 1), 0, s, &args);
}

pub fn mm16F16Group(l: *const Launcher, a: GroupArgs, total_nb: usize, s: S) Error!void {
    if (!l.dense.wmma12) return invalid("exl3_mul24 arch");
    var args: Args = .{};
    try args.add(a);
    try l.go(l.exl3_mul24.mm16_f16_group, dim(total_nb, @as(usize, @intCast(a.sk)), 1), dim(256, 1, 1), 0, s, &args);
}

pub fn mm16List(l: *const Launcher, halves: u32, a: MmArgs, list: u64, blocks: usize, s: S) Error!void {
    if (!l.dense.wmma12) return invalid("exl3_mul24 arch");
    const wi = widthIdx(halves) orelse return invalid("exl3_mul24 width");
    var args: Args = .{};
    try args.add(a);
    try args.add(list);
    try l.go(l.exl3_mul24.mm16_list[wi], dim(blocks, 1, 1), dim(256, 1, 1), 0, s, &args);
}

pub fn decI8(l: *const Launcher, halves: u32, a: MmArgs, s: S) Error!void {
    if (!l.dense.wmma12) return invalid("exl3_mul24 arch");
    const wi = widthIdx(halves) orelse return invalid("exl3_mul24 width");
    var args: Args = .{};
    try args.add(a);
    try l.go(l.exl3_mul24.dec_i8[wi], dim(@as(usize, @intCast(a.n)) / 128, @as(usize, @intCast(a.sk)), 1), dim(256, 1, 1), 0, s, &args);
}

pub fn decI8Group(l: *const Launcher, halves: u32, a: GroupArgs, total_nb: usize, s: S) Error!void {
    if (!l.dense.wmma12) return invalid("exl3_mul24 arch");
    const wi = widthIdx(halves) orelse return invalid("exl3_mul24 width");
    var args: Args = .{};
    try args.add(a);
    try l.go(l.exl3_mul24.dec_i8_group[wi], dim(total_nb, @as(usize, @intCast(a.sk)), 1), dim(256, 1, 1), 0, s, &args);
}

pub fn decI8Gnorm(l: *const Launcher, halves: u32, a: GnormArgs, s: S) Error!void {
    if (!l.dense.wmma12) return invalid("exl3_mul24 arch");
    const wi = widthIdx(halves) orelse return invalid("exl3_mul24 width");
    var args: Args = .{};
    try args.add(a);
    try l.go(l.exl3_mul24.dec_i8_gnorm[wi], dim(@as(usize, @intCast(a.n)) / 128, @as(usize, @intCast(a.sk)), 1), dim(256, 1, 1), 0, s, &args);
}

pub fn decI8Gdn(l: *const Launcher, halves: u32, f16_state: bool, a: exl3.mm16.MmGdnArgs, s: S) Error!void {
    if (!l.dense.wmma12) return invalid("exl3_mul24 arch");
    const wi = widthIdx(halves) orelse return invalid("exl3_mul24 width");
    var args: Args = .{};
    try args.add(a);
    try l.go(l.exl3_mul24.dec_i8_gdn[wi][@intFromBool(f16_state)], dim(@as(usize, @intCast(a.nb_total)), @as(usize, @intCast(a.sk)), 1), dim(256, 1, 1), 0, s, &args);
}

pub fn moeDecGu(l: *const Launcher, mode: usize, a: MoeDecGuArgs, max_u: usize, s: S) Error!void {
    if (!l.dense.wmma12) return invalid("exl3_mul24 arch");
    if (mode >= 3) return invalid("exl3_mul24 moe mode");
    var args: Args = .{};
    try args.add(a);
    const gx = max_u * (@as(usize, @intCast(a.n)) / 128);
    try l.go(l.exl3_mul24.moe_dec_gu[mode], dim(gx, @as(usize, @intCast(a.sk)), 1), dim(256, 1, 1), 0, s, &args);
}

pub fn moeDecDn(l: *const Launcher, mode: usize, a: MoeDecDnArgs, max_u: usize, s: S) Error!void {
    if (!l.dense.wmma12) return invalid("exl3_mul24 arch");
    if (mode >= 3) return invalid("exl3_mul24 moe mode");
    var args: Args = .{};
    try args.add(a);
    const gx = max_u * (@as(usize, @intCast(a.d)) / 128);
    try l.go(l.exl3_mul24.moe_dec_dn[mode], dim(gx, 1, 1), dim(256, 1, 1), 0, s, &args);
}
