//! EXL3 INT8 HC decode: tf_fn_hc_norm_bf16 fused in front of the gfx12 WMMA gates launch for up to 4 rows.

const Launcher = @import("../launches.zig").Launcher;
const util = @import("util.zig");
const plain = @import("exl3_plain.zig");
const S = util.S;
const Args = util.Args;
const Error = util.Error;
const dim = util.dim;
const cdiv = util.cdiv;
const invalid = util.invalid;

/// Matches HcNormGatesWmmaArgs in plain_hc_wmma_i8.hpp: HcGatesWmmaArgs (x unused), then the norm's inputs.
pub const HcNormGatesWmmaArgs = extern struct {
    gates: plain.HcGatesWmmaArgs,
    h_in: u64,
    branch: u64 = 0,
    inj_in: u64 = 0,
    h_out: u64 = 0,
    x_out: u64,
    scale: u64,
    eps: f32,
};

/// Most rows hcNormGatesI8Wmma takes (HC_NORM_ROWS in plain_hc_wmma_i8.hpp).
pub const hc_norm_gates_max_rows: usize = 4;
pub const hc_norm_gates_mix_max_rows: usize = 64;

/// hcGatesI8Wmma over the norm of h_in (+ branch * inj_in): bit-equal to fn_hc_norm, then hcGatesI8Wmma.
pub fn hcNormGatesI8Wmma(l: *const Launcher, arg: HcNormGatesWmmaArgs, s: S) Error!void {
    const g = arg.gates;
    if (!l.dense.wmma12 or !l.hc_i8) return invalid("exl3 hc_norm_gates_i8_wmma arch");
    if (g.rows <= 0 or @as(usize, @intCast(g.rows)) > hc_norm_gates_max_rows or (g.n_down != 256 and g.n_down != 260))
        return invalid("exl3 hc_norm_gates_wmma");
    if (g.dn_q % 16 != 0 or g.dn_sc % 4 != 0 or g.act == 0 or g.act % 16 != 0 or g.work == 0 or g.work % 128 != 0 or
        (g.inj_out != 0 and g.n_down != 260) or arg.h_in % 16 != 0 or arg.x_out == 0 or arg.x_out % 16 != 0 or
        arg.scale % 16 != 0 or arg.branch % 16 != 0 or arg.h_out % 16 != 0 or (arg.branch != 0 and arg.inj_in == 0))
        return invalid("exl3 hc_norm_gates_wmma align");
    var a: Args = .{};
    try a.add(arg);
    const gx: usize = cdiv(@as(usize, @intCast(g.n_down)), 16);
    try l.go(l.exl3.hc.norm_gates_i8_wmma, dim(gx, 4, 1), dim(256, 1, 1), 0, s, &a);
}

/// Matches HcGatesMixWmmaArgs<HcNormGatesWmmaArgs> in plain_hc_wmma_i8.hpp.
pub const HcNormGatesMixWmmaArgs = extern struct {
    gates: HcNormGatesWmmaArgs,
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

/// hcNormGatesI8Wmma then hcMixI8Wmma (mixing `gates.x_out`) in one launch for up to 4 rows: the same bytes.
pub fn hcNormGatesMixRowsI8Wmma(l: *const Launcher, arg: HcNormGatesMixWmmaArgs, s: S) Error!void {
    const n = arg.gates;
    const g = n.gates;
    if (!l.dense.wmma12 or !l.hc_i8) return invalid("exl3 hc_norm_gates_mix_i8_wmma arch");
    if (g.rows <= 0 or @as(usize, @intCast(g.rows)) > hc_norm_gates_mix_max_rows or (g.n_down != 256 and g.n_down != 260))
        return invalid("exl3 hc_norm_gates_mix_wmma");
    if (g.dn_q % 16 != 0 or g.dn_sc % 4 != 0 or g.act == 0 or g.act % 16 != 0 or g.work == 0 or g.work % 128 != 0 or
        (g.inj_out != 0 and g.n_down != 260) or n.h_in % 16 != 0 or n.x_out == 0 or n.x_out % 16 != 0 or
        n.scale % 16 != 0 or n.branch % 16 != 0 or n.h_out % 16 != 0 or (n.branch != 0 and n.inj_in == 0) or
        arg.up_q % 16 != 0 or arg.up_sc % 4 != 0 or arg.mixed % 16 != 0)
        return invalid("exl3 hc_norm_gates_mix_wmma align");
    const use_m64 = g.rows > 16;
    const func = if (use_m64) l.exl3.hc.norm_gates_mix_i8_wmma_m64 else l.exl3.hc.norm_gates_mix_i8_wmma;
    const n_par: usize = if (use_m64) 2 else 1;
    var a: Args = .{};
    try a.add(arg);
    try l.go(func, dim(plain.gatesMixBlocks(g.n_down) * n_par, 1, 1), dim(256, 1, 1), 0, s, &a);
}

/// Matches HcNormGatesMixRouterWmmaArgs in plain_hc_router_i8.hpp.
pub const HcNormGatesMixRouterWmmaArgs = extern struct {
    hc: HcNormGatesMixWmmaArgs,
    router_rows: u64,
    router_logits: u64,
    router_pick: u64 = 0,
    router_wts: u64 = 0,
    router_uids: u64 = 0,
    router_ucount: u64 = 0,
    router_members: u64 = 0,
    router_flag: u64 = 0,
    router_xitems: u64 = 0,
    router_e: c_int,
    router_top_k: c_int = 0,
    router_chunk: c_int = 0,
    router_row_kind: c_int = 2,
};

/// Fused HC norm+gates+mix + 64-WG MoE router16 + select_group_fast in one launch (M=1..16, E<=257).
pub fn hcNormGatesMixRouterRowsI8Wmma(l: *const Launcher, arg: HcNormGatesMixRouterWmmaArgs, s: S) Error!void {
    const n = arg.hc.gates;
    const g = n.gates;
    if (!l.dense.wmma12 or !l.hc_i8) return invalid("exl3 hc_norm_gates_mix_router arch");
    if (g.rows <= 0 or @as(usize, @intCast(g.rows)) > hc_norm_gates_mix_max_rows or (g.n_down != 256 and g.n_down != 260))
        return invalid("exl3 hc_norm_gates_mix_router");
    if (arg.router_e <= 1 or arg.router_e > 257 or arg.router_row_kind < 0 or arg.router_row_kind > 2)
        return invalid("exl3 hc_norm_gates_mix_router e");
    if (arg.router_pick != 0 and (arg.router_top_k <= 0 or arg.router_top_k > 8 or arg.router_flag == 0))
        return invalid("exl3 hc_norm_gates_mix_router pick");
    const use_m64 = g.rows > 16;
    const func = if (use_m64) l.exl3.hc.norm_gates_mix_router_i8_wmma_m64 else l.exl3.hc.norm_gates_mix_router_i8_wmma;
    const n_par: usize = if (use_m64) 2 else 1;
    var a: Args = .{};
    try a.add(arg);
    try l.go(func, dim(plain.gatesMixBlocks(g.n_down) * n_par, 1, 1), dim(256, 1, 1), 0, s, &a);
}
