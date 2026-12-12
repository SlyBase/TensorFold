//! Zero-spin-wait one-launch M=1 fused HC norm+gates+mix launches (plain_hc_fuse_i8.hpp).

const Launcher = @import("../launches.zig").Launcher;
const util = @import("util.zig");
const S = util.S;
const Args = util.Args;
const Error = util.Error;
const dim = util.dim;
const invalid = util.invalid;

/// Matches HcNormGatesMixArgs in plain_hc_fuse_i8.hpp.
pub const HcNormGatesMixArgs = extern struct {
    h_in: u64,
    branch: u64,
    inj_in: u64,
    h_out: u64,
    x_out: u64,
    scale: u64,
    dn_q: u64,
    dn_sc: u64,
    up_q: u64,
    up_sc: u64,
    act: u64,
    inj_out: u64,
    mixed: u64,
    work: u64,
    eps: f32,
    n_down: c_int,
};

/// Zero-spin-wait one-launch M=1 fused hc_norm_gates_i8 + hc_mix_i8 (dims=2048, streams=4, low=256, 0-ULP bit-exact).
pub fn hcNormGatesMixI8(
    l: *const Launcher,
    h_in: u64,
    branch: u64,
    inj_in: u64,
    h_out: u64,
    x_out: u64,
    scale: u64,
    eps: f32,
    dn_q: u64,
    dn_sc: u64,
    up_q: u64,
    up_sc: u64,
    act: u64,
    inj_out: u64,
    mixed: u64,
    work: u64,
    kind: c_int,
    n_down: usize,
    s: S,
) Error!void {
    if (!l.hc_i8) return invalid("exl3 hc_norm_gates_mix_i8 arch");
    if ((kind != 1 and kind != 2) or (n_down != 256 and n_down != 260)) return invalid("exl3 hc_norm_gates_mix_i8");
    if (h_in % 16 != 0 or x_out % 16 != 0 or scale % 16 != 0 or dn_q % 16 != 0 or dn_sc % 4 != 0 or
        up_q % 16 != 0 or up_sc % 4 != 0 or mixed % 16 != 0 or work == 0 or work % 128 != 0)
        return invalid("exl3 hc_norm_gates_mix_i8 align");
    if ((branch != 0 and (branch % 16 != 0 or inj_in == 0)) or (h_out != 0 and h_out % 16 != 0) or
        (act != 0 and act % 16 != 0) or (inj_out != 0 and n_down != 260))
        return invalid("exl3 hc_norm_gates_mix_i8 opt");
    const arg: HcNormGatesMixArgs = .{
        .h_in = h_in,
        .branch = branch,
        .inj_in = inj_in,
        .h_out = h_out,
        .x_out = x_out,
        .scale = scale,
        .dn_q = dn_q,
        .dn_sc = dn_sc,
        .up_q = up_q,
        .up_sc = up_sc,
        .act = act,
        .inj_out = inj_out,
        .mixed = mixed,
        .work = work,
        .eps = eps,
        .n_down = @intCast(n_down),
    };
    var a: Args = .{};
    try a.add(arg);
    const ki: usize = @intCast(kind - 1);
    try l.go(l.exl3.hc.norm_gates_mix_i8_m1[ki], dim(16, 2, 1), dim(1024, 1, 1), 0, s, &a);
}

/// Zero-spin-wait one-launch M=1 fused HC on GFX12 BF16 WMMA (0-ULP bit-exact with M=2..112 WMMA kernels).
pub fn hcNormGatesMixI8Wmma(l: *const Launcher, arg: HcNormGatesMixArgs, s: S) Error!void {
    if (!l.dense.wmma12 or !l.hc_i8) return invalid("exl3 hc_norm_gates_mix_i8_wmma arch");
    if (arg.n_down != 256 and arg.n_down != 260) return invalid("exl3 hc_norm_gates_mix_i8_wmma");
    if (arg.h_in % 16 != 0 or arg.x_out % 16 != 0 or arg.scale % 16 != 0 or arg.dn_q % 16 != 0 or arg.dn_sc % 4 != 0 or
        arg.up_q % 16 != 0 or arg.up_sc % 4 != 0 or arg.mixed % 16 != 0 or arg.work == 0 or arg.work % 128 != 0)
        return invalid("exl3 hc_norm_gates_mix_i8_wmma align");
    if ((arg.branch != 0 and (arg.branch % 16 != 0 or arg.inj_in == 0)) or (arg.h_out != 0 and arg.h_out % 16 != 0) or
        (arg.act != 0 and arg.act % 16 != 0) or (arg.inj_out != 0 and arg.n_down != 260))
        return invalid("exl3 hc_norm_gates_mix_i8_wmma opt");
    var a: Args = .{};
    try a.add(arg);
    try l.go(l.exl3.hc.norm_gates_mix_i8_wmma_m1, dim(16, 2, 1), dim(1024, 1, 1), 0, s, &a);
}
