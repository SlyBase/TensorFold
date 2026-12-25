//! EXL3-INT8 (mul24 0x00DCD12D) gfx1201 HIP launches (exl3_mul24.hip); credit kusuriya-labs & powderluv/plasm.

const std = @import("std");
const GdnConvAnchorArgs = @import("anchor.zig").GdnConvAnchorArgs;
const Launcher = @import("../launches.zig").Launcher;
const Module = @import("../module.zig").Module;
const Function = @import("../module.zig").Function;
const launch = @import("../launch.zig");
const exl3 = @import("exl3.zig");
const w4a8 = @import("exl3_w4a8.zig");
const util = @import("util.zig");

const S = util.S;
const Args = util.Args;
const Error = util.Error;
const dim = util.dim;
const invalid = util.invalid;
const most_yz: usize = launch.most_yz;

pub const widths = [_]u32{ 6, 8, 12 };
pub const dense_bm: usize = 256;
pub const moe_bm_f16: usize = 128;
pub const moe_bm_i8: usize = 256;
pub const moe_bm_q: usize = 256;
pub const max_group: usize = 4;

pub fn widthIdx(halves: u32) ?usize {
    return switch (halves) {
        6 => 0,
        8 => 1,
        12 => 2,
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

pub const MoeGuQArgs = extern struct {
    xg_q: u64,
    xg_scale: u64,
    xu_q: u64,
    xu_scale: u64,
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
    xd_q: u64,
    xd_sc: u64,
    k: c_int,
    n: c_int,
    limit: f32,
    act_mode: c_int,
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

pub const RotQ128Args = extern struct {
    x: u64,
    suh: [max_group]u64 = @splat(0),
    xq: [max_group]u64 = @splat(0),
    xsc: [max_group]u64 = @splat(0),
    count: c_int,
    x_kind: c_int,
    m: c_int,
    k: c_int,
};

pub const MulSigRotQ128Args = extern struct {
    att: u64,
    gate: u64,
    suh: u64,
    xq: u64,
    xsc: u64,
    gate_kind: c_int,
    m: c_int,
    k: c_int,
};

pub const SwigluRotQ128Args = extern struct {
    gate: u64,
    up: u64,
    suh: u64,
    xq: u64,
    xsc: u64,
    gate_kind: c_int,
    up_kind: c_int,
    m: c_int,
    k: c_int,
};

pub const GnormRotQ128Args = extern struct {
    gnorm_y: u64,
    gnorm_w: u64,
    gnorm_z: u64,
    suh: u64,
    xq: u64,
    xsc: u64,
    x_kind: c_int,
    gnorm_sig: c_int,
    gnorm_eps: f32,
    m: c_int,
    k: c_int,
};

pub const PrMat = extern struct {
    xq: u64 = 0,
    xsc: u64 = 0,
    t: u64 = 0,
    stride_k: c_longlong = 0,
    stride_nb: c_longlong = 0,
    svh: u64 = 0,
    y: u64 = 0,
    n: c_int = 0,
    nb_off: c_int = 0,
};

pub const PrArgs = extern struct {
    mat: PrMat,
    z: u64 = 0,
    flags: u64 = 0,
    y_kind: c_int,
    m: c_int,
    k: c_int,
    sk: c_int = 1,
};

pub const PrGroupArgs = extern struct {
    mats: [max_group]PrMat = @splat(.{}),
    z: u64 = 0,
    flags: u64 = 0,
    count: c_int,
    y_kind: c_int,
    m: c_int,
    k: c_int,
    sk: c_int = 1,
};

pub const RotF16Args = extern struct {
    x: u64,
    suh: [max_group]u64 = @splat(0),
    xh: [max_group]u64 = @splat(0),
    count: c_int,
    x_kind: c_int,
    m: c_int,
    k: c_int,
};

pub const PrF16Mat = extern struct {
    xh: u64 = 0,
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

pub const PrF16Args = extern struct {
    mat: PrF16Mat,
    z: u64 = 0,
    flags: u64 = 0,
    y_kind: c_int,
    m: c_int,
    k: c_int,
    sk: c_int = 1,
};

pub const PrF16GroupArgs = extern struct {
    mats: [max_group]PrF16Mat = @splat(.{}),
    z: u64 = 0,
    flags: u64 = 0,
    count: c_int,
    y_kind: c_int,
    m: c_int,
    k: c_int,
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
    z: u64,
    flags: u64,
    k2_g: u64,
    x_kind: c_int,
    k: c_int,
    n: c_int,
    maxm: c_int,
    slots: c_int,
    sk: c_int,
    limit: f32,
    packed_nb: c_int = 0,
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
    k2_d: u64,
    wts: u64 = 0,
    out: u64 = 0,
    flags: u64 = 0,
    y_kind: c_int,
    i: c_int,
    d: c_int,
    maxm: c_int,
    packed_nb: c_int = 0,
    out_kind: c_int = 0,
    slots: c_int = 0,
};

pub const Fns = struct {
    dense_f16: [3]Function,
    moe_gu_f16: [3]Function,
    moe_dn_f16: [3]Function,
    dense_i8: [3]Function,
    moe_gu_i8: [3]Function,
    moe_dn_i8: [3]Function,
    mm16_f16: [3]Function,
    mm16_f16_m32: [3]Function,
    mm16_f16_group: Function,
    mm16_f16_group_m32: Function,
    mm16_list: [3]Function,
    dec_i8: [3]Function,
    dec_i8_m32: [3]Function,
    dec_i8_group: [3]Function,
    dec_i8_group_m32: [3]Function,
    dec_i8_gnorm: [3]Function,
    dec_i8_gnorm_m32: [3]Function,
    rot_q128_group: Function,
    gnorm_rot_q128: Function,
    mulsig_rot_q128: Function,
    swiglu_rot_q128: Function,
    dec_i8_pr_m16: [3]Function,
    dec_i8_pr_m32: [3]Function,
    dec_i8_pr_m64: [3]Function,
    dec_i8_pr_group_m16: [3]Function,
    dec_i8_pr_group_m32: [3]Function,
    dec_i8_pr_group_m64: [3]Function,
    rot_f16_group: Function,
    mm16_f16_pr_m32: [3]Function,
    mm16_f16_pr_m64: [3]Function,
    mm16_f16_pr_group_m32: Function,
    mm16_f16_pr_group_m64: Function,
    dec_i8_gdn: [3][2]Function,
    dec_i8_gdn_anchor_m8: [3]Function,
    dec_i8_gdn_anchor: [3]Function,
    moe_dec_gu: [3]Function,
    moe_dec_dn: [3]Function,
    moe_dec_gudn: [3]Function,
    prepack_nb_group: [3]Function,
    prepack_f16_nb_group: [3]Function,
    dense_i8_wide: Function,
    dense_i8_group_wide: Function,
    dense_hc_i8_wide: Function,
    dense_i8_nb128: Function,
    dense_i8_group_nb128: Function,
    moe_gu_split_i8: [3]Function,
    moe_dn_i8_q: [3]Function,
    moe_dn_acc_i8: [3]Function,
    moe_silu_rot_in_bf16: Function,
    moe_gu_fused_i8_k8: Function,
    moe_rot_in_tok: Function,

    pub fn load(mod: Module) Error!Fns {
        return .{
            .dense_f16 = .{ try mod.function("tf_exl3_m24_dense_f16_k6"), try mod.function("tf_exl3_m24_dense_f16_k8"), try mod.function("tf_exl3_m24_dense_f16_k12") },
            .moe_gu_f16 = .{ try mod.function("tf_exl3_m24_moe_gu_f16_k6"), try mod.function("tf_exl3_m24_moe_gu_f16_k8"), try mod.function("tf_exl3_m24_moe_gu_f16_k12") },
            .moe_dn_f16 = .{ try mod.function("tf_exl3_m24_moe_dn_f16_k6"), try mod.function("tf_exl3_m24_moe_dn_f16_k8"), try mod.function("tf_exl3_m24_moe_dn_f16_k12") },
            .dense_i8 = .{ try mod.function("tf_exl3_m24_dense_i8_k6"), try mod.function("tf_exl3_m24_dense_i8_k8"), try mod.function("tf_exl3_m24_dense_i8_k12") },
            .moe_gu_i8 = .{ try mod.function("tf_exl3_m24_moe_gu_i8_k6"), try mod.function("tf_exl3_m24_moe_gu_i8_k8"), try mod.function("tf_exl3_m24_moe_gu_i8_k12") },
            .moe_dn_i8 = .{ try mod.function("tf_exl3_m24_moe_dn_i8_k6"), try mod.function("tf_exl3_m24_moe_dn_i8_k8"), try mod.function("tf_exl3_m24_moe_dn_i8_k12") },
            .mm16_f16 = .{ try mod.function("tf_exl3_m24_mm16_f16_k6"), try mod.function("tf_exl3_m24_mm16_f16_k8"), try mod.function("tf_exl3_m24_mm16_f16_k12") },
            .mm16_f16_m32 = .{ try mod.function("tf_exl3_m24_mm16_f16_m32_k6"), try mod.function("tf_exl3_m24_mm16_f16_m32_k8"), try mod.function("tf_exl3_m24_mm16_f16_m32_k12") },
            .mm16_f16_group = try mod.function("tf_exl3_m24_mm16_f16_group"),
            .mm16_f16_group_m32 = try mod.function("tf_exl3_m24_mm16_f16_group_m32"),
            .mm16_list = .{ try mod.function("tf_exl3_m24_mm16_list_k6"), try mod.function("tf_exl3_m24_mm16_list_k8"), try mod.function("tf_exl3_m24_mm16_list_k12") },
            .dec_i8 = .{ try mod.function("tf_exl3_m24_dec_i8_k6"), try mod.function("tf_exl3_m24_dec_i8_k8"), try mod.function("tf_exl3_m24_dec_i8_k12") },
            .dec_i8_m32 = .{ try mod.function("tf_exl3_m24_dec_i8_m32_k6"), try mod.function("tf_exl3_m24_dec_i8_m32_k8"), try mod.function("tf_exl3_m24_dec_i8_m32_k12") },
            .dec_i8_group = .{ try mod.function("tf_exl3_m24_dec_i8_group_k6"), try mod.function("tf_exl3_m24_dec_i8_group_k8"), try mod.function("tf_exl3_m24_dec_i8_group_k12") },
            .dec_i8_group_m32 = .{ try mod.function("tf_exl3_m24_dec_i8_group_m32_k6"), try mod.function("tf_exl3_m24_dec_i8_group_m32_k8"), try mod.function("tf_exl3_m24_dec_i8_group_m32_k12") },
            .dec_i8_gnorm = .{ try mod.function("tf_exl3_m24_dec_i8_gnorm_k6"), try mod.function("tf_exl3_m24_dec_i8_gnorm_k8"), try mod.function("tf_exl3_m24_dec_i8_gnorm_k12") },
            .dec_i8_gnorm_m32 = .{ try mod.function("tf_exl3_m24_dec_i8_gnorm_m32_k6"), try mod.function("tf_exl3_m24_dec_i8_gnorm_m32_k8"), try mod.function("tf_exl3_m24_dec_i8_gnorm_m32_k12") },
            .rot_q128_group = try mod.function("tf_exl3_m24_rot_q128_group"),
            .gnorm_rot_q128 = try mod.function("tf_exl3_m24_gnorm_rot_q128"),
            .mulsig_rot_q128 = try mod.function("tf_exl3_m24_mulsig_rot_q128"),
            .swiglu_rot_q128 = try mod.function("tf_exl3_m24_swiglu_rot_q128"),
            .dec_i8_pr_m16 = .{ try mod.function("tf_exl3_m24_dec_i8_pr_m16_k6"), try mod.function("tf_exl3_m24_dec_i8_pr_m16_k8"), try mod.function("tf_exl3_m24_dec_i8_pr_m16_k12") },
            .dec_i8_pr_m32 = .{ try mod.function("tf_exl3_m24_dec_i8_pr_m32_k6"), try mod.function("tf_exl3_m24_dec_i8_pr_m32_k8"), try mod.function("tf_exl3_m24_dec_i8_pr_m32_k12") },
            .dec_i8_pr_m64 = .{ try mod.function("tf_exl3_m24_dec_i8_pr_m64_k6"), try mod.function("tf_exl3_m24_dec_i8_pr_m64_k8"), try mod.function("tf_exl3_m24_dec_i8_pr_m64_k12") },
            .dec_i8_pr_group_m16 = .{ try mod.function("tf_exl3_m24_dec_i8_pr_group_m16_k6"), try mod.function("tf_exl3_m24_dec_i8_pr_group_m16_k8"), try mod.function("tf_exl3_m24_dec_i8_pr_group_m16_k12") },
            .dec_i8_pr_group_m32 = .{ try mod.function("tf_exl3_m24_dec_i8_pr_group_m32_k6"), try mod.function("tf_exl3_m24_dec_i8_pr_group_m32_k8"), try mod.function("tf_exl3_m24_dec_i8_pr_group_m32_k12") },
            .dec_i8_pr_group_m64 = .{ try mod.function("tf_exl3_m24_dec_i8_pr_group_m64_k6"), try mod.function("tf_exl3_m24_dec_i8_pr_group_m64_k8"), try mod.function("tf_exl3_m24_dec_i8_pr_group_m64_k12") },
            .rot_f16_group = try mod.function("tf_exl3_m24_rot_f16_group"),
            .mm16_f16_pr_m32 = .{ try mod.function("tf_exl3_m24_mm16_f16_pr_m32_k6"), try mod.function("tf_exl3_m24_mm16_f16_pr_m32_k8"), try mod.function("tf_exl3_m24_mm16_f16_pr_m32_k12") },
            .mm16_f16_pr_m64 = .{ try mod.function("tf_exl3_m24_mm16_f16_pr_m64_k6"), try mod.function("tf_exl3_m24_mm16_f16_pr_m64_k8"), try mod.function("tf_exl3_m24_mm16_f16_pr_m64_k12") },
            .mm16_f16_pr_group_m32 = try mod.function("tf_exl3_m24_mm16_f16_pr_group_m32"),
            .mm16_f16_pr_group_m64 = try mod.function("tf_exl3_m24_mm16_f16_pr_group_m64"),
            .dec_i8_gdn = .{
                .{ try mod.function("tf_exl3_m24_dec_i8_gdn_k6"), try mod.function("tf_exl3_m24_dec_i8_gdn_k6_f16") },
                .{ try mod.function("tf_exl3_m24_dec_i8_gdn_k8"), try mod.function("tf_exl3_m24_dec_i8_gdn_k8_f16") },
                .{ try mod.function("tf_exl3_m24_dec_i8_gdn_k12"), try mod.function("tf_exl3_m24_dec_i8_gdn_k12_f16") },
            },
            .dec_i8_gdn_anchor_m8 = .{ try mod.function("tf_exl3_m24_dec_i8_gdn_anchor_m8_k6"), try mod.function("tf_exl3_m24_dec_i8_gdn_anchor_m8_k8"), try mod.function("tf_exl3_m24_dec_i8_gdn_anchor_m8_k12") },
            .dec_i8_gdn_anchor = .{ try mod.function("tf_exl3_m24_dec_i8_gdn_anchor_k6"), try mod.function("tf_exl3_m24_dec_i8_gdn_anchor_k8"), try mod.function("tf_exl3_m24_dec_i8_gdn_anchor_k12") },
            .moe_dec_gu = .{ try mod.function("tf_exl3_m24_moe_dec_gu_i8_k8"), try mod.function("tf_exl3_m24_moe_dec_gu_i8_k12"), try mod.function("tf_exl3_m24_moe_dec_gu_i8_mix") },
            .moe_dec_dn = .{ try mod.function("tf_exl3_m24_moe_dec_dn_i8_k8"), try mod.function("tf_exl3_m24_moe_dec_dn_i8_k12"), try mod.function("tf_exl3_m24_moe_dec_dn_i8_mix") },
            .moe_dec_gudn = .{ try mod.function("tf_exl3_m24_moe_dec_gudn_i8_k8"), try mod.function("tf_exl3_m24_moe_dec_gudn_i8_k12"), try mod.function("tf_exl3_m24_moe_dec_gudn_i8_mix") },
            .prepack_nb_group = .{ try mod.function("tf_exl3_m24_prepack_nb_group_k6"), try mod.function("tf_exl3_m24_prepack_nb_group_k8"), try mod.function("tf_exl3_m24_prepack_nb_group_k12") },
            .prepack_f16_nb_group = .{ try mod.function("tf_exl3_m24_prepack_f16_nb_group_k6"), try mod.function("tf_exl3_m24_prepack_f16_nb_group_k8"), try mod.function("tf_exl3_m24_prepack_f16_nb_group_k12") },
            .dense_i8_wide = try mod.function("tf_exl3_m24_dense_i8_wide"),
            .dense_i8_group_wide = try mod.function("tf_exl3_m24_dense_i8_group_wide"),
            .dense_hc_i8_wide = try mod.function("tf_exl3_m24_dense_hc_i8_wide"),
            .dense_i8_nb128 = try mod.function("tf_exl3_m24_dense_i8_nb128"),
            .dense_i8_group_nb128 = try mod.function("tf_exl3_m24_dense_i8_group_nb128"),
            .moe_gu_split_i8 = .{ try mod.function("tf_exl3_m24_moe_gu_split_i8_k6"), try mod.function("tf_exl3_m24_moe_gu_split_i8_k8"), try mod.function("tf_exl3_m24_moe_gu_split_i8_k12") },
            .moe_dn_i8_q = .{ try mod.function("tf_exl3_m24_moe_dn_i8_q_k6"), try mod.function("tf_exl3_m24_moe_dn_i8_q_k8"), try mod.function("tf_exl3_m24_moe_dn_i8_q_k12") },
            .moe_dn_acc_i8 = .{ try mod.function("tf_exl3_m24_moe_dn_acc_i8_k6"), try mod.function("tf_exl3_m24_moe_dn_acc_i8_k8"), try mod.function("tf_exl3_m24_moe_dn_acc_i8_k12") },
            .moe_silu_rot_in_bf16 = try mod.function("tf_exl3_m24_moe_silu_rot_in_bf16"),
            .moe_gu_fused_i8_k8 = try mod.function("tf_exl3_m24_moe_gu_fused_i8_k8"),
            .moe_rot_in_tok = try mod.function("tf_exl3_m24_moe_rot_in_tok"),
        };
    }
};

var sk_nb52_cached: ?usize = null;

var nb68_cached_sk: ?usize = null;
pub fn parseSk1to4(raw: ?[]const u8) ?usize {
    const s = raw orelse return null;
    const x = std.fmt.parseInt(usize, s, 10) catch return null;
    return switch (x) { 1, 2, 3, 4 => x, else => null };
}
pub fn parseSkNb52(raw: ?[]const u8) ?usize { return parseSk1to4(raw); }
pub fn parseSkNb68(raw: ?[]const u8) ?usize { return parseSk1to4(raw); }
fn skNb68Override() ?usize {
    if (nb68_cached_sk) |x| return if (x == 0) null else x;
    const raw: ?[]const u8 = if (std.c.getenv("TF_EXL3_SK_NB68")) |ptr| std.mem.span(ptr) else null;
    const r = parseSkNb68(raw);
    nb68_cached_sk = r orelse 0;
    return r;
}

fn skNb52Override() ?usize {
    if (sk_nb52_cached) |v| return if (v == 0) null else v;
    const raw: ?[]const u8 = if (std.c.getenv("TF_EXL3_SK_NB52")) |p| std.mem.span(p) else null;
    const parsed = parseSkNb52(raw);
    sk_nb52_cached = parsed orelse 0;
    return parsed;
}

pub const pr_min_m_default: usize = 0;
var pr_min_cached: ?usize = null;
pub fn parsePrMinM(raw: ?[]const u8) ?usize {
    const s = raw orelse return null;
    const x = std.fmt.parseInt(usize, s, 10) catch return null;
    return switch (x) { 0...16 => x, else => null };
}
pub fn prMinM() usize {
    if (pr_min_cached) |v| return v;
    const raw: ?[]const u8 = if (std.c.getenv("TF_EXL3_M24_PR_MIN_M")) |ptr| std.mem.span(ptr) else null;
    const v = parsePrMinM(raw) orelse pr_min_m_default;
    pr_min_cached = v;
    return v;
}
pub fn prPathM16For(m: usize, min_m: usize) bool {
    return min_m != 0 and m <= 16 and m >= min_m;
}
pub fn prPathM16(m: usize) bool {
    return prPathM16For(m, prMinM());
}
pub const PrBucket = enum { m16, m32, m64 };
pub fn prBucket(m: usize) PrBucket {
    return if (m > 32) .m64 else if (m > 16) .m32 else .m16;
}
var nb312_cached_sk: ?usize = null;
pub fn parseSk1to8(raw: ?[]const u8) ?usize {
    const s = raw orelse return null;
    const x = std.fmt.parseInt(usize, s, 10) catch return null;
    return if (x >= 1 and x <= 8) x else null;
}
fn skNb312Override() ?usize {
    if (nb312_cached_sk) |x| return if (x == 0) null else x;
    const raw: ?[]const u8 = if (std.c.getenv("TF_EXL3_SK_NB312")) |ptr| std.mem.span(ptr) else null;
    const r = parseSk1to8(raw);
    nb312_cached_sk = r orelse 0;
    return r;
}

/// Split-K selector for dec_i8_pr kernels that support arbitrary uneven k-block splits (128-element k-blocks).
pub fn splitKPr(k: usize, nb: usize, m: usize) usize {
    const total_kb = k / 128;
    if (nb == 0 or total_kb == 0 or nb > exl3.Fns.flags_cap) return 1;
    if (nb == 312) {
        const def: usize = if (m <= 4) 4 else if (m <= 32) 2 else 1;
        const sk = skNb312Override() orelse def;
        return @min(sk, total_kb);
    }
    if (nb == 52) {
        const def: usize = if (m <= 32) 4 else 2;
        const sk = skNb52Override() orelse def;
        return @min(sk, total_kb);
    }
    if (nb == 68) {
        const def: usize = if (m <= 32) 3 else 2;
        const sk = skNb68Override() orelse def;
        return @min(sk, total_kb);
    }
    return splitK(k, nb);
}

pub fn splitK(k: usize, nb: usize) usize {
    if (nb == 0 or nb >= 128 or nb > exl3.Fns.flags_cap) return 1;
    var sk: usize = if (nb <= 8) 16 else if (nb <= 16) 8 else if (nb <= 32) 4 else 2;
    if (nb == 52) {
    sk = skNb52Override() orelse 3;
    while (sk > 1 and (k % (sk * 128) != 0 or k < sk * 128)) sk -= 1;
    return sk;
}
if (nb == 68) {
    if (skNb68Override()) |ov| {
        sk = ov;
        while (sk > 1 and (k % (sk * 128) != 0 or k < sk * 128)) sk -= 1;
        return sk;
    }
}
    while (sk > 1 and (k % (sk * 128) != 0 or k < sk * 128)) sk /= 2;
    return sk;
}

test "parseSkNb52 accepts 1..4 and ignores invalid values" {
    try std.testing.expectEqual(@as(?usize, null), parseSkNb52(null));
    try std.testing.expectEqual(@as(?usize, 1), parseSkNb52("1"));
    try std.testing.expectEqual(@as(?usize, 2), parseSkNb52("2"));
    try std.testing.expectEqual(@as(?usize, 3), parseSkNb52("3"));
    try std.testing.expectEqual(@as(?usize, 4), parseSkNb52("4"));
    try std.testing.expectEqual(@as(?usize, null), parseSkNb52("0"));
    try std.testing.expectEqual(@as(?usize, null), parseSkNb52("5"));
    try std.testing.expectEqual(@as(?usize, null), parseSkNb52("x"));
}


test "splitK defaults nb=52 to 3 when divisible and nb=68 stays 2" {
    try std.testing.expectEqual(@as(usize, 3), splitK(19968, 52));
    try std.testing.expectEqual(@as(usize, 2), splitK(4096, 52));
    try std.testing.expectEqual(@as(usize, 2), splitK(6656, 68));
    try std.testing.expectEqual(@as(usize, 1), splitK(6656, 312));
    try std.testing.expectEqual(@as(usize, 1), splitK(6656, 1579));
    try std.testing.expectEqual(@as(?usize, 1), parseSkNb68("1"));
    try std.testing.expectEqual(@as(?usize, 4), parseSkNb68("4"));
    try std.testing.expectEqual(@as(?usize, null), parseSkNb68("5"));
}

pub fn moeGuSplitK(k: usize, nb: usize, max_u: usize) usize {
    if (nb == 0 or max_u * nb >= 64 or max_u * nb > exl3.Fns.flags_cap) return 1;
    var sk: usize = 4;
    while (sk > 1 and (k % (sk * 128) != 0 or k < sk * 128)) sk /= 2;
    return sk;
}

const pf = @import("exl3_mul24_pf.zig");
pub const prepackNbGroup = pf.prepackNbGroup;
pub const prepackF16NbGroup = pf.prepackF16NbGroup;
pub const denseWideSubMs = pf.denseWideSubMs;
pub const denseGroupWideSubMs = pf.denseGroupWideSubMs;
pub const denseHcWideSubMs = pf.denseHcWideSubMs;
pub const denseF16SubMs = pf.denseF16SubMs;
pub const denseI8SubMs = pf.denseI8SubMs;
pub const moeGuF16SubMs = pf.moeGuF16SubMs;
pub const moeDnF16SubMs = pf.moeDnF16SubMs;
pub const moeGuI8SubMs = pf.moeGuI8SubMs;
pub const moeGuFusedI8SubMs = pf.moeGuFusedI8SubMs;
pub const moeRotInTokSubMs = pf.moeRotInTokSubMs;
pub const moeDnI8SubMs = pf.moeDnI8SubMs;
pub const moeGuSplitI8SubMs = pf.moeGuSplitI8SubMs;
pub const moeSiluRotInBf16SubMs = pf.moeSiluRotInBf16SubMs;
pub const moeDnI8QSubMs = pf.moeDnI8QSubMs;
pub const moeDnCombineI32SubMs = pf.moeDnCombineI32SubMs;

pub fn mm16F16(l: *const Launcher, halves: u32, a: MmArgs, s: S) Error!void {
    if (!l.dense.wmma12) return invalid("exl3_mul24 arch");
    const wi = widthIdx(halves) orelse return invalid("exl3_mul24 width");
    const func = if (a.m > 16) l.exl3_mul24.mm16_f16_m32[wi] else l.exl3_mul24.mm16_f16[wi];
    var args: Args = .{};
    try args.add(a);
    try l.go(func, dim(@as(usize, @intCast(a.n)) / 128, @as(usize, @intCast(a.sk)), 1), dim(256, 1, 1), 0, s, &args);
}

pub fn mm16F16Group(l: *const Launcher, a: GroupArgs, total_nb: usize, s: S) Error!void {
    if (!l.dense.wmma12) return invalid("exl3_mul24 arch");
    const func = if (a.m > 16) l.exl3_mul24.mm16_f16_group_m32 else l.exl3_mul24.mm16_f16_group;
    var args: Args = .{};
    try args.add(a);
    try l.go(func, dim(total_nb, @as(usize, @intCast(a.sk)), 1), dim(256, 1, 1), 0, s, &args);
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
    const func = if (a.m > 16) l.exl3_mul24.dec_i8_m32[wi] else l.exl3_mul24.dec_i8[wi];
    var args: Args = .{};
    try args.add(a);
    try l.go(func, dim(@as(usize, @intCast(a.n)) / 128, @as(usize, @intCast(a.sk)), 1), dim(256, 1, 1), 0, s, &args);
}

pub fn decI8Group(l: *const Launcher, halves: u32, a: GroupArgs, total_nb: usize, s: S) Error!void {
    if (!l.dense.wmma12) return invalid("exl3_mul24 arch");
    const wi = widthIdx(halves) orelse return invalid("exl3_mul24 width");
    const func = if (a.m > 16) l.exl3_mul24.dec_i8_group_m32[wi] else l.exl3_mul24.dec_i8_group[wi];
    var args: Args = .{};
    try args.add(a);
    try l.go(func, dim(total_nb, @as(usize, @intCast(a.sk)), 1), dim(256, 1, 1), 0, s, &args);
}

pub fn decI8Gnorm(l: *const Launcher, halves: u32, a: GnormArgs, s: S) Error!void {
    if (!l.dense.wmma12) return invalid("exl3_mul24 arch");
    const wi = widthIdx(halves) orelse return invalid("exl3_mul24 width");
    const func = if (a.m > 16) l.exl3_mul24.dec_i8_gnorm_m32[wi] else l.exl3_mul24.dec_i8_gnorm[wi];
    var args: Args = .{};
    try args.add(a);
    try l.go(func, dim(@as(usize, @intCast(a.n)) / 128, @as(usize, @intCast(a.sk)), 1), dim(256, 1, 1), 0, s, &args);
}

pub fn rotQ128Group(l: *const Launcher, a: RotQ128Args, s: S) Error!void {
    if (!l.dense.wmma12) return invalid("exl3_mul24 arch");
    var args: Args = .{};
    try args.add(a);
    const gx: usize = @as(usize, @intCast(a.k)) / 128;
    const gy: usize = (@as(usize, @intCast(a.m)) + 7) / 8;
    const gz: usize = @intCast(a.count);
    try l.go(l.exl3_mul24.rot_q128_group, dim(gx, gy, gz), dim(256, 1, 1), 0, s, &args);
}

pub fn gnormRotQ128(l: *const Launcher, a: GnormRotQ128Args, s: S) Error!void {
    if (!l.dense.wmma12) return invalid("exl3_mul24 arch");
    var args: Args = .{};
    try args.add(a);
    const gx: usize = @as(usize, @intCast(a.k)) / 128;
    const gy: usize = (@as(usize, @intCast(a.m)) + 7) / 8;
    try l.go(l.exl3_mul24.gnorm_rot_q128, dim(gx, gy, 1), dim(256, 1, 1), 0, s, &args);
}

pub fn mulSigRotQ128(l: *const Launcher, a: MulSigRotQ128Args, s: S) Error!void {
    if (!l.dense.wmma12) return invalid("exl3_mul24 arch");
    var args: Args = .{};
    try args.add(a);
    const gx: usize = @as(usize, @intCast(a.k)) / 128;
    const gy: usize = (@as(usize, @intCast(a.m)) + 7) / 8;
    try l.go(l.exl3_mul24.mulsig_rot_q128, dim(gx, gy, 1), dim(256, 1, 1), 0, s, &args);
}

pub fn swigluRotQ128(l: *const Launcher, a: SwigluRotQ128Args, s: S) Error!void {
    if (!l.dense.wmma12) return invalid("exl3_mul24 arch");
    var args: Args = .{};
    try args.add(a);
    const gx: usize = @as(usize, @intCast(a.k)) / 128;
    const gy: usize = (@as(usize, @intCast(a.m)) + 7) / 8;
    try l.go(l.exl3_mul24.swiglu_rot_q128, dim(gx, gy, 1), dim(256, 1, 1), 0, s, &args);
}

pub fn decI8Pr(l: *const Launcher, halves: u32, a: PrArgs, s: S) Error!void {
    if (!l.dense.wmma12) return invalid("exl3_mul24 arch");
    const wi = widthIdx(halves) orelse return invalid("exl3_mul24 width");
    const func = switch (prBucket(@intCast(a.m))) { .m64 => l.exl3_mul24.dec_i8_pr_m64[wi], .m32 => l.exl3_mul24.dec_i8_pr_m32[wi], .m16 => l.exl3_mul24.dec_i8_pr_m16[wi] };
    var args: Args = .{};
    try args.add(a);
    try l.go(func, dim(@as(usize, @intCast(a.mat.n)) / 128, @as(usize, @intCast(a.sk)), 1), dim(256, 1, 1), 0, s, &args);
}

pub fn decI8PrGroup(l: *const Launcher, halves: u32, a: PrGroupArgs, total_nb: usize, s: S) Error!void {
    if (!l.dense.wmma12) return invalid("exl3_mul24 arch");
    const wi = widthIdx(halves) orelse return invalid("exl3_mul24 width");
    const func = switch (prBucket(@intCast(a.m))) { .m64 => l.exl3_mul24.dec_i8_pr_group_m64[wi], .m32 => l.exl3_mul24.dec_i8_pr_group_m32[wi], .m16 => l.exl3_mul24.dec_i8_pr_group_m16[wi] };
    var args: Args = .{};
    try args.add(a);
    try l.go(func, dim(total_nb, @as(usize, @intCast(a.sk)), 1), dim(256, 1, 1), 0, s, &args);
}

pub fn rotF16Group(l: *const Launcher, a: RotF16Args, s: S) Error!void {
    if (!l.dense.wmma12) return invalid("exl3_mul24 arch");
    var args: Args = .{};
    try args.add(a);
    const gx: usize = @as(usize, @intCast(a.k)) / 128;
    const gy: usize = (@as(usize, @intCast(a.m)) + 7) / 8;
    const gz: usize = @intCast(a.count);
    try l.go(l.exl3_mul24.rot_f16_group, dim(gx, gy, gz), dim(256, 1, 1), 0, s, &args);
}

pub fn mm16F16Pr(l: *const Launcher, halves: u32, a: PrF16Args, s: S) Error!void {
    if (!l.dense.wmma12) return invalid("exl3_mul24 arch");
    const wi = widthIdx(halves) orelse return invalid("exl3_mul24 width");
    const func = if (a.m > 32) l.exl3_mul24.mm16_f16_pr_m64[wi] else l.exl3_mul24.mm16_f16_pr_m32[wi];
    var args: Args = .{};
    try args.add(a);
    try l.go(func, dim(@as(usize, @intCast(a.mat.n)) / 128, @as(usize, @intCast(a.sk)), 1), dim(256, 1, 1), 0, s, &args);
}

pub fn mm16F16PrGroup(l: *const Launcher, a: PrF16GroupArgs, total_nb: usize, s: S) Error!void {
    if (!l.dense.wmma12) return invalid("exl3_mul24 arch");
    const func = if (a.m > 32) l.exl3_mul24.mm16_f16_pr_group_m64 else l.exl3_mul24.mm16_f16_pr_group_m32;
    var args: Args = .{};
    try args.add(a);
    try l.go(func, dim(total_nb, @as(usize, @intCast(a.sk)), 1), dim(256, 1, 1), 0, s, &args);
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
    const fn_h = l.exl3_mul24.moe_dec_gu[mode];
    try l.go(fn_h, dim(gx, @as(usize, @intCast(a.sk)), 1), dim(256, 1, 1), 0, s, &args);
}

pub fn moeDecDn(l: *const Launcher, mode: usize, a: MoeDecDnArgs, max_u: usize, s: S) Error!void {
    if (!l.dense.wmma12) return invalid("exl3_mul24 arch");
    if (mode >= 3) return invalid("exl3_mul24 moe mode");
    var args: Args = .{};
    try args.add(a);
    const gx = max_u * (@as(usize, @intCast(a.d)) / 128);
    const fn_h = l.exl3_mul24.moe_dec_dn[mode];
    try l.go(fn_h, dim(gx, 1, 1), dim(256, 1, 1), 0, s, &args);
}

/// Matches Exl3M24GdnOutArgs in exl3_mul24_gdn_anchor.hpp.
pub const M24GdnOutArgs = extern struct {
    gnorm_w: u64 = 0,
    suh: u64 = 0,
    t: u64 = 0,
    stride_k: i64 = 0,
    stride_nb: i64 = 0,
    svh: u64 = 0,
    y: u64 = 0,
    z: u64 = 0,
    gnorm_eps: f32 = 0,
    gnorm_sig: c_int = 0,
    k: c_int = 0,
    n: c_int = 0,
    sk: c_int = 0,
};

/// Matches Exl3M24GdnAnchorArgs in exl3_mul24_gdn_anchor.hpp.
pub const M24GdnAnchorArgs = extern struct {
    qkv: MmArgs,
    z: MmArgs,
    gdn: GdnConvAnchorArgs,
    out: M24GdnOutArgs = .{},
};

/// Fused 1-launch EXL3-INT8 qkv + z + deferred-anchor GDN conv + a/b + replay + verify (`DK=128`, `slots=1`).
pub fn decI8GdnAnchor(l: *const Launcher, halves: u32, m8: bool, a: M24GdnAnchorArgs, s: S) Error!void {
    if (!l.dense.wmma12) return invalid("exl3_mul24 gdn_anchor arch");
    const wi = widthIdx(halves) orelse return invalid("exl3_mul24 gdn_anchor width");
    const nb_tot: usize = @intCast(@divExact(a.qkv.n + a.z.n, 128));
    const total_wgs: usize = nb_tot * @as(usize, @intCast(a.qkv.sk));
    var args: Args = .{};
    try args.add(a);
    const f = if (m8) l.exl3_mul24.dec_i8_gdn_anchor_m8[wi] else l.exl3_mul24.dec_i8_gdn_anchor[wi];
    try l.go(f, dim(total_wgs, 1, 1), dim(256, 1, 1), 0, s, &args);
}

/// Matches Exl3M24MoeDecGuDnArgs in exl3_mul24_moe_gudn.hpp.
pub const MoeDecGuDnArgs = extern struct {
    x: u64,
    suh_g: u64,
    suh_u: u64,
    tp_g: u64,
    tp_u: u64,
    svh_g: u64,
    svh_u: u64,
    suh_d: u64,
    tp_d: u64,
    svh_d: u64,
    uids: u64,
    ucount: u64,
    members: u64,
    k2_g: u64,
    k2_d: u64,
    xd_q: u64,
    xd_sc: u64,
    z_gu: u64,
    y_dn: u64,
    wts: u64,
    out: u64,
    flags: u64,
    x_kind: c_int,
    y_kind: c_int,
    out_kind: c_int,
    k: c_int,
    n: c_int,
    maxm: c_int,
    slots: c_int,
    n_slots: c_int,
    packed_nb: c_int,
    limit: f32,
};

pub fn moeDecGuDn(l: *const Launcher, mode: usize, a: MoeDecGuDnArgs, n_slots: usize, s: S) Error!void {
    if (!l.dense.wmma12) return invalid("exl3_mul24 arch");
    if (mode >= 3 or n_slots == 0 or n_slots > 16) return invalid("exl3_mul24 moe gudn mode");
    var args: Args = .{};
    try args.add(a);
    try l.go(l.exl3_mul24.moe_dec_gudn[mode], dim(n_slots * 16, 1, 1), dim(256, 1, 1), 0, s, &args);
}

test "prMinM / prPathM16 / prBucket contracts" {
    try std.testing.expectEqual(@as(?usize, null), parsePrMinM(null));
    try std.testing.expectEqual(@as(?usize, 0), parsePrMinM("0"));
    try std.testing.expectEqual(@as(?usize, 4), parsePrMinM("4"));
    try std.testing.expectEqual(@as(?usize, 16), parsePrMinM("16"));
    try std.testing.expectEqual(@as(?usize, null), parsePrMinM("17"));
    try std.testing.expectEqual(@as(?usize, null), parsePrMinM("abc"));
    try std.testing.expect(!prPathM16For(8, 0));
    try std.testing.expect(!prPathM16For(3, 4));
    try std.testing.expect(prPathM16For(4, 4));
    try std.testing.expect(prPathM16For(16, 4));
    try std.testing.expect(!prPathM16For(17, 4));
    try std.testing.expectEqual(PrBucket.m16, prBucket(1));
    try std.testing.expectEqual(PrBucket.m16, prBucket(16));
    try std.testing.expectEqual(PrBucket.m32, prBucket(17));
    try std.testing.expectEqual(PrBucket.m32, prBucket(32));
    try std.testing.expectEqual(PrBucket.m64, prBucket(33));
    try std.testing.expect(@sizeOf(PrArgs) <= Args.max_bytes);
    try std.testing.expect(@sizeOf(PrGroupArgs) <= Args.max_bytes);
}

test "splitKPr adapts split-K by m bucket for nb=312/52/68" {
    try std.testing.expectEqual(@as(usize, 4), splitKPr(6656, 312, 1));
    try std.testing.expectEqual(@as(usize, 4), splitKPr(6656, 312, 4));
    try std.testing.expectEqual(@as(usize, 2), splitKPr(6656, 312, 8));
    try std.testing.expectEqual(@as(usize, 2), splitKPr(6656, 312, 16));
    try std.testing.expectEqual(@as(usize, 2), splitKPr(6656, 312, 32));
    try std.testing.expectEqual(@as(usize, 1), splitKPr(6656, 312, 64));
    try std.testing.expectEqual(@as(usize, 4), splitKPr(19968, 52, 16));
    try std.testing.expectEqual(@as(usize, 2), splitKPr(19968, 52, 64));
    try std.testing.expectEqual(@as(usize, 3), splitKPr(6656, 68, 16));
    try std.testing.expectEqual(@as(usize, 2), splitKPr(6656, 68, 64));
    try std.testing.expectEqual(@as(usize, 1), splitKPr(6656, 1579, 16));
}
