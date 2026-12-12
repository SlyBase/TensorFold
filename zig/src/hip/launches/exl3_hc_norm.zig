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
};

/// hcNormGatesI8Wmma then hcMixI8Wmma (mixing `gates.x_out`) in one launch for up to 4 rows: the same bytes.
pub fn hcNormGatesMixRowsI8Wmma(l: *const Launcher, arg: HcNormGatesMixWmmaArgs, s: S) Error!void {
    const n = arg.gates;
    const g = n.gates;
    if (!l.dense.wmma12 or !l.hc_i8) return invalid("exl3 hc_norm_gates_mix_i8_wmma arch");
    if (g.rows <= 0 or @as(usize, @intCast(g.rows)) > hc_norm_gates_max_rows or (g.n_down != 256 and g.n_down != 260))
        return invalid("exl3 hc_norm_gates_mix_wmma");
    if (g.dn_q % 16 != 0 or g.dn_sc % 4 != 0 or g.act == 0 or g.act % 16 != 0 or g.work == 0 or g.work % 128 != 0 or
        (g.inj_out != 0 and g.n_down != 260) or n.h_in % 16 != 0 or n.x_out == 0 or n.x_out % 16 != 0 or
        n.scale % 16 != 0 or n.branch % 16 != 0 or n.h_out % 16 != 0 or (n.branch != 0 and n.inj_in == 0) or
        arg.up_q % 16 != 0 or arg.up_sc % 4 != 0 or arg.mixed % 16 != 0)
        return invalid("exl3 hc_norm_gates_mix_wmma align");
    var a: Args = .{};
    try a.add(arg);
    try l.go(l.exl3.hc.norm_gates_mix_i8_wmma, dim(plain.gatesMixBlocks(g.n_down), 1, 1), dim(256, 1, 1), 0, s, &a);
}
