//! Fused EXL3 prefill prologues/epilogues: HC down+gates, HC up+mix+rot, gnorm/attn-gate/rms+rot, dense HC/res, MoE HC.

const std = @import("std");
const Launcher = @import("../launches.zig").Launcher;
const Module = @import("../module.zig").Module;
const Function = @import("../module.zig").Function;
const exl3 = @import("exl3.zig");
const pre = @import("exl3_prefill.zig");
const hc_i8 = @import("exl3_hc_i8.zig");
const hc_frag = @import("exl3_hc_frag.zig");
pub const hc_pre = @import("exl3_hc_prefill.zig");
const util = @import("util.zig");

const S = util.S;
const Args = util.Args;
const Error = util.Error;
const dim = util.dim;
const cdiv = util.cdiv;
const invalid = util.invalid;

pub const widths = exl3.widths;
pub const max_group: usize = 4;
pub const hc_down_bm: usize = 64;
pub const hc_down_bn: usize = 256;
pub const hc_down_n128_bn: usize = 128;
/// Row threshold where 64x256 (grid.x=1, 1x h DRAM) fills all 64 CUs; below this 64x128 doubles grid to fill CUs.
pub const hc_down_wide_min_rows: usize = 4096;
pub const hc_up_bm: usize = 64;
pub const hc_up_bn: usize = 128;
pub const plain_wmma_bm: usize = 64;
pub const plain_wmma_bn: usize = 64;
pub const plain_w12_wide_bm: usize = 128;
pub const plain_w12_wide_bn: usize = 128;
pub const dense_bm: usize = 256;
/// Row stripe size keeping 4-stream h [stripe, 8192] bf16 (32 MiB) hot in R9700's 64 MiB L2 between HC kernels.
pub const l2_hc_stripe: usize = 2048;

pub const Fns = struct {
    hc_down_gates_f16: Function,
    hc_down_gates_bf16: Function,
    hc_down_gates_n128_f16: Function,
    hc_down_gates_n128_bf16: Function,
    hc_up_mix_rot_f16: Function,
    hc_up_mix_rot_bf16: Function,
    hc_down_gates_w12_f16: Function,
    hc_down_gates_w12_bf16: Function,
    hc_up_mix_rot_w12_f16: Function,
    hc_up_mix_rot_w12_bf16: Function,
    hc_up_mix_rot_fp8_f16: Function,
    hc_up_mix_rot_fp8_bf16: Function,
    hc_up_mix_rot_w12_fp8_f16: Function,
    hc_up_mix_rot_w12_fp8_bf16: Function,
    i8_hc: hc_i8.Fns,
    down_frag: hc_frag.Fns,
    prefill: hc_pre.Fns,
    plain_wmma: Function,
    router_select: Function,
    router_select_bf16: Function,
    router_logits_bf16: Function,
    router_select_from_logits: Function,
    plain_w12_128: Function,
    plain_w12_64: Function,
    gnorm_rot_in: Function,
    gnorm_rot_in_fp8: Function,
    attn_gate_rot_in: Function,
    attn_gate_rot_in_fp8: Function,
    rms_rot_in_group: Function,
    moe_combine_hc: Function,
    hc_branch_sq: Function,
    dense_fused: [widths.len]Function,
    dense_fused_wide: Function,

    pub fn load(hc_mod: Module, dense_fused_mod: Module) Error!Fns {
        var f: Fns = .{
            .hc_down_gates_f16 = try hc_mod.function("tf_exl3_hc_down_gates_f16"),
            .hc_down_gates_bf16 = try hc_mod.function("tf_exl3_hc_down_gates_bf16"),
            .hc_down_gates_n128_f16 = try hc_mod.function("tf_exl3_hc_down_gates_n128_f16"),
            .hc_down_gates_n128_bf16 = try hc_mod.function("tf_exl3_hc_down_gates_n128_bf16"),
            .hc_up_mix_rot_f16 = try hc_mod.function("tf_exl3_hc_up_mix_rot_f16"),
            .hc_up_mix_rot_bf16 = try hc_mod.function("tf_exl3_hc_up_mix_rot_bf16"),
            .hc_down_gates_w12_f16 = try hc_mod.function("tf_exl3_hc_down_gates_w12_f16"),
            .hc_down_gates_w12_bf16 = try hc_mod.function("tf_exl3_hc_down_gates_w12_bf16"),
            .hc_up_mix_rot_w12_f16 = try hc_mod.function("tf_exl3_hc_up_mix_rot_w12_f16"),
            .hc_up_mix_rot_w12_bf16 = try hc_mod.function("tf_exl3_hc_up_mix_rot_w12_bf16"),
            .hc_up_mix_rot_fp8_f16 = try hc_mod.function("tf_exl3_hc_up_mix_rot_fp8_f16"),
            .hc_up_mix_rot_fp8_bf16 = try hc_mod.function("tf_exl3_hc_up_mix_rot_fp8_bf16"),
            .hc_up_mix_rot_w12_fp8_f16 = try hc_mod.function("tf_exl3_hc_up_mix_rot_w12_fp8_f16"),
            .hc_up_mix_rot_w12_fp8_bf16 = try hc_mod.function("tf_exl3_hc_up_mix_rot_w12_fp8_bf16"),
            .i8_hc = try hc_i8.Fns.load(hc_mod),
            .down_frag = try hc_frag.Fns.load(hc_mod),
            .prefill = try hc_pre.Fns.load(hc_mod),
            .plain_wmma = try hc_mod.function("tf_exl3_plain_wmma"),
            .router_select = try hc_mod.function("tf_exl3_router_select"),
            .router_select_bf16 = try hc_mod.function("tf_exl3_router_select_bf16"),
            .router_logits_bf16 = try hc_mod.function("tf_exl3_router_logits_bf16"),
            .router_select_from_logits = try hc_mod.function("tf_exl3_router_select_from_logits"),
            .plain_w12_128 = try hc_mod.function("tf_exl3_plain_w12_128"),
            .plain_w12_64 = try hc_mod.function("tf_exl3_plain_w12_64"),
            .gnorm_rot_in = try hc_mod.function("tf_exl3_gnorm_rot_in"),
            .gnorm_rot_in_fp8 = try hc_mod.function("tf_exl3_gnorm_rot_in_fp8"),
            .attn_gate_rot_in = try hc_mod.function("tf_exl3_attn_gate_rot_in"),
            .attn_gate_rot_in_fp8 = try hc_mod.function("tf_exl3_attn_gate_rot_in_fp8"),
            .rms_rot_in_group = try hc_mod.function("tf_exl3_rms_rot_in_group"),
            .moe_combine_hc = try hc_mod.function("tf_exl3_moe_combine_hc"),
            .hc_branch_sq = try hc_mod.function("tf_exl3_hc_branch_sq"),
            .dense_fused = undefined,
            .dense_fused_wide = try dense_fused_mod.function("tf_exl3_dense_fused_wide"),
        };
        inline for (widths, 0..) |k2, i| {
            f.dense_fused[i] = try dense_fused_mod.function(std.fmt.comptimePrint("tf_exl3_dense_fused_k{d}", .{k2}));
        }
        return f;
    }
};

pub const HcDownArgs = extern struct {
    h: u64,
    part_sq: u64,
    scale: u64,
    rinv_out: u64,
    w: u64,
    act: u64,
    inject: u64,
    kind: c_int,
    m: c_int,
    streams: c_int,
    hidden: c_int,
    low: c_int,
    nb_h: c_int,
    eps: f32,
    m0: c_int,
    m_count: c_int,
    h_row_stride: c_int = 0,
    h_stream_stride: c_int = 0,
};

pub const HcUpMixRotArgs = extern struct {
    act: u64,
    w_up: u64,
    h: u64,
    rinv: u64,
    scale: u64,
    mixed_out: u64,
    suh: [max_group]u64,
    xh: [max_group]u64,
    rot_count: c_int,
    kind: c_int,
    m: c_int,
    streams: c_int,
    hidden: c_int,
    low: c_int,
    m0: c_int,
    m_count: c_int,
    h_row_stride: c_int = 0,
    h_stream_stride: c_int = 0,
};

pub const HcUpMixRotFp8Args = extern struct {
    act: u64,
    w_up: u64,
    h: u64,
    rinv: u64,
    scale: u64,
    mixed_out: u64,
    suh: [max_group]u64,
    xh_fp8: [max_group]u64,
    xa_blk: [max_group]u64,
    rot_count: c_int,
    kind: c_int,
    m: c_int,
    streams: c_int,
    hidden: c_int,
    low: c_int,
    m0: c_int,
    m_count: c_int,
    h_row_stride: c_int = 0,
    h_stream_stride: c_int = 0,
};

pub const RmsRotGroupArgs = extern struct {
    x: u64,
    residual: u64,
    weight: u64,
    suh: [max_group]u64,
    xh: [max_group]u64,
    count: c_int,
    kind: c_int,
    m: c_int,
    k: c_int,
    eps: f32,
    m0: c_int,
};

pub const GnormRotArgs = extern struct {
    y: u64,
    weight: u64,
    z: u64,
    suh: u64,
    xh: u64,
    kind: c_int,
    m: c_int,
    heads: c_int,
    eps: f32,
    sigmoid_gate: c_int,
    m0: c_int,
};

pub const GnormRotFp8Args = extern struct {
    y: u64,
    weight: u64,
    z: u64,
    suh: u64,
    xh_fp8: u64,
    xa_blk: u64,
    kind: c_int,
    m: c_int,
    heads: c_int,
    eps: f32,
    sigmoid_gate: c_int,
    m0: c_int,
};

pub const AttnGateRotArgs = extern struct {
    att: u64,
    qg: u64,
    suh: u64,
    xh: u64,
    kind: c_int,
    m: c_int,
    heads: c_int,
    d: c_int,
    rows_major: c_int,
    m0: c_int,
};

pub const AttnGateRotFp8Args = extern struct {
    att: u64,
    qg: u64,
    suh: u64,
    xh_fp8: u64,
    xa_blk: u64,
    kind: c_int,
    m: c_int,
    heads: c_int,
    d: c_int,
    rows_major: c_int,
    m0: c_int,
};

pub const MoeCombineHcArgs = @import("exl3_w4a8_rot.zig").MoeCombineHcArgs;

pub const HcBranchSqArgs = extern struct {
    h: u64,
    branch: u64,
    inject: u64,
    part_sq: u64,
    kind: c_int,
    m: c_int,
    d: c_int,
    streams: c_int,
    m0: c_int,
    h_row_stride: c_int = 0,
    h_stream_stride: c_int = 0,
};

pub const PlainWmmaArgs = extern struct {
    x: u64,
    w1: u64,
    w2: u64,
    y1: u64,
    y2: u64,
    x_kind: c_int,
    y_kind: c_int,
    m: c_int,
    k: c_int,
    n1: c_int,
    n2: c_int,
    m0: c_int,
    m_count: c_int,
};

pub const EpiMode = enum(c_int) {
    residual_add = 0,
    hc_write = 1,
    gated_add = 2,
};

pub const DenseFusedArgs = extern struct {
    xh: u64,
    t: u64,
    stride_k: i64,
    stride_nb: i64,
    svh: u64,
    rinv: u64,
    out: u64,
    aux: u64,
    row_gate: u64,
    part_sq: u64,
    kind: c_int,
    epi_mode: c_int,
    streams: c_int,
    gate_stride: c_int,
    gate_off: c_int,
    m: c_int,
    k: c_int,
    n: c_int,
    m0: c_int,
    m_count: c_int,
    nb0: c_int,
    h_row_stride: c_int = 0,
    h_stream_stride: c_int = 0,
};

/// Legacy BK=32 HC down launcher (kept for hidden % 64 != 0 fallback and M1 vs M2 benchmark comparison).
pub fn hcDownGatesK32(l: *const Launcher, w_kind: c_int, args: HcDownArgs, s: S) Error!void {
    if (args.m <= 0 or args.m_count <= 0 or args.streams <= 0 or args.streams > 8) return invalid("exl3 hc_down_gates");
    if (args.hidden <= 0 or @rem(args.hidden, 32) != 0 or args.low <= 0) return invalid("exl3 hc_down_gates shape");
    if ((args.kind != 1 and args.kind != 2) or (w_kind != 1 and w_kind != 2)) return invalid("exl3 hc_down_gates kind");
    var a: Args = .{};
    try a.add(args);
    const m_cnt: usize = @intCast(args.m_count);
    const low_u: usize = @intCast(args.low);
    const use_wide = m_cnt >= hc_down_wide_min_rows and low_u > hc_down_n128_bn;
    const bn = if (use_wide) hc_down_bn else hc_down_n128_bn;
    const nx = cdiv(low_u, bn);
    const ny = cdiv(m_cnt, hc_down_bm);
    const f = if (use_wide)
        (if (w_kind == 1) l.exl3_fused.hc_down_gates_f16 else l.exl3_fused.hc_down_gates_bf16)
    else
        (if (w_kind == 1) l.exl3_fused.hc_down_gates_n128_f16 else l.exl3_fused.hc_down_gates_n128_bf16);
    try l.go(f, dim(nx, ny, 1), dim(256, 1, 1), 0, s, &a);
}

/// Legacy BK=32 HC up+mix+rot launcher (kept for low % 64 != 0 fallback and M1 vs M2 benchmark comparison).
pub fn hcUpMixRotK32(l: *const Launcher, w_kind: c_int, args: HcUpMixRotArgs, s: S) Error!void {
    if (args.m <= 0 or args.m_count <= 0 or args.streams <= 0 or args.streams > 8) return invalid("exl3 hc_up_mix_rot");
    if (args.hidden <= 0 or @rem(args.hidden, 128) != 0 or args.low <= 0 or @rem(args.low, 32) != 0)
        return invalid("exl3 hc_up_mix_rot shape");
    if (args.rot_count < 0 or args.rot_count > max_group or (args.kind != 1 and args.kind != 2) or (w_kind != 1 and w_kind != 2))
        return invalid("exl3 hc_up_mix_rot kind");
    var a: Args = .{};
    try a.add(args);
    const nx: usize = @divExact(@as(usize, @intCast(args.hidden)), hc_up_bn);
    const ny = cdiv(@as(usize, @intCast(args.m_count)), hc_up_bm);
    const f = if (w_kind == 1) l.exl3_fused.hc_up_mix_rot_f16 else l.exl3_fused.hc_up_mix_rot_bf16;
    try l.go(f, dim(nx, ny, 1), dim(256, 1, 1), 0, s, &a);
}

/// Fused HC down projection + optional on-the-fly RMSNorm A-load + hc_gates (w_kind: 1 = f16, 2 = bf16).
pub fn hcDownGates(l: *const Launcher, w_kind: c_int, args: HcDownArgs, s: S) Error!void {
    if (args.m <= 0 or args.m_count <= 0 or args.streams <= 0 or args.streams > 8) return invalid("exl3 hc_down_gates");
    if (args.hidden <= 0 or @rem(args.hidden, 32) != 0 or args.low <= 0) return invalid("exl3 hc_down_gates shape");
    if ((args.kind != 1 and args.kind != 2) or (w_kind != 1 and w_kind != 2)) return invalid("exl3 hc_down_gates kind");
    if (@rem(args.hidden, 64) != 0) return hcDownGatesK32(l, w_kind, args, s);
    if (hc_frag.use(args)) return hc_frag.launch(l, w_kind, args, s);
    if (hc_pre.useDown(w_kind, args)) return hc_pre.launchDown(l, args, s);
    var a: Args = .{};
    try a.add(args);
    const m_cnt: usize = @intCast(args.m_count);
    const low_u: usize = @intCast(args.low);
    // 2-WG/CU 64x128x64 XOR-swizzled tile with balanced 4-wave inject & bit-exact v_rcp_f32 epilogue.
    const nx = cdiv(low_u, hc_down_n128_bn);
    const ny = cdiv(m_cnt, hc_down_bm);
    const f = if (w_kind == 1) l.exl3_fused.hc_down_gates_w12_f16 else l.exl3_fused.hc_down_gates_w12_bf16;
    try l.go(f, dim(nx, ny, 1), dim(256, 1, 1), 0, s, &a);
}

/// Fused HC up projection + on-the-fly stream norm + hc_mix + optional multi-output EXL3 rot_in_group (w_kind: 1/2).
pub fn hcUpMixRot(l: *const Launcher, w_kind: c_int, args: HcUpMixRotArgs, s: S) Error!void {
    if (args.m <= 0 or args.m_count <= 0 or args.streams <= 0 or args.streams > 8) return invalid("exl3 hc_up_mix_rot");
    if (args.hidden <= 0 or @rem(args.hidden, 128) != 0 or args.low <= 0 or @rem(args.low, 32) != 0)
        return invalid("exl3 hc_up_mix_rot shape");
    if (args.rot_count < 0 or args.rot_count > max_group or (args.kind != 1 and args.kind != 2) or (w_kind != 1 and w_kind != 2))
        return invalid("exl3 hc_up_mix_rot kind");
    if (@rem(args.low, 64) != 0) return hcUpMixRotK32(l, w_kind, args, s);
    var a: Args = .{};
    try a.add(args);
    const nx: usize = @divExact(@as(usize, @intCast(args.hidden)), hc_up_bn);
    const ny = cdiv(@as(usize, @intCast(args.m_count)), hc_up_bm);
    const f = if (w_kind == 1) l.exl3_fused.hc_up_mix_rot_w12_f16 else l.exl3_fused.hc_up_mix_rot_w12_bf16;
    try l.go(f, dim(nx, ny, 1), dim(256, 1, 1), 0, s, &a);
}

/// Opt-in gfx12 fused HC up+mix+rot emitting per-128-K FP8 activations + scales directly (eliminates quant_xh pass).
pub fn hcUpMixRotFp8(l: *const Launcher, w_kind: c_int, args: HcUpMixRotFp8Args, s: S) Error!void {
    if (args.m <= 0 or args.m_count <= 0 or args.streams <= 0 or args.streams > 8) return invalid("exl3 hc_up_mix_rot_fp8");
    if (args.hidden <= 0 or @rem(args.hidden, 128) != 0 or args.low <= 0 or @rem(args.low, 32) != 0)
        return invalid("exl3 hc_up_mix_rot_fp8 shape");
    if (args.rot_count < 0 or args.rot_count > max_group or (args.kind != 1 and args.kind != 2) or (w_kind != 1 and w_kind != 2))
        return invalid("exl3 hc_up_mix_rot_fp8 kind");
    var a: Args = .{};
    try a.add(args);
    const nx: usize = @divExact(@as(usize, @intCast(args.hidden)), hc_up_bn);
    const ny = cdiv(@as(usize, @intCast(args.m_count)), hc_up_bm);
    const f = if (@rem(args.low, 64) == 0)
        (if (w_kind == 1) l.exl3_fused.hc_up_mix_rot_w12_fp8_f16 else l.exl3_fused.hc_up_mix_rot_w12_fp8_bf16)
    else
        (if (w_kind == 1) l.exl3_fused.hc_up_mix_rot_fp8_f16 else l.exl3_fused.hc_up_mix_rot_fp8_bf16);
    try l.go(f, dim(nx, ny, 1), dim(256, 1, 1), 0, s, &a);
}

pub const hcPreStriped = hc_pre.hcPreStriped;

/// Fused GDN per-head (128-wide) RMSNorm + silu/sigmoid gate + EXL3 rot_in.
pub fn gnormRotIn(l: *const Launcher, args: GnormRotArgs, row_count: usize, s: S) Error!void {
    if (args.m <= 0 or row_count == 0 or args.heads <= 0 or (args.kind != 1 and args.kind != 2))
        return invalid("exl3 gnorm_rot_in");
    var a: Args = .{};
    try a.add(args);
    try l.go(l.exl3_fused.gnorm_rot_in, dim(cdiv(@as(usize, @intCast(args.heads)), 4), row_count, 1), dim(128, 1, 1), 0, s, &a);
}

/// Opt-in gfx12 fused GDN per-head RMSNorm + gate + EXL3 rot_in + per-128-K FP8 quant.
pub fn gnormRotInFp8(l: *const Launcher, args: GnormRotFp8Args, row_count: usize, s: S) Error!void {
    if (args.m <= 0 or row_count == 0 or args.heads <= 0 or (args.kind != 1 and args.kind != 2))
        return invalid("exl3 gnorm_rot_in_fp8");
    var a: Args = .{};
    try a.add(args);
    try l.go(l.exl3_fused.gnorm_rot_in_fp8, dim(cdiv(@as(usize, @intCast(args.heads)), 4), row_count, 1), dim(128, 1, 1), 0, s, &a);
}

/// Fused QSA attention gate (att * sigmoid(qg_gate)) + EXL3 rot_in (d multiple of 128).
pub fn attnGateRotIn(l: *const Launcher, args: AttnGateRotArgs, row_count: usize, s: S) Error!void {
    if (args.m <= 0 or row_count == 0 or args.heads <= 0 or args.d <= 0 or @rem(args.d, 128) != 0)
        return invalid("exl3 attn_gate_rot_in");
    if (args.kind != 1 and args.kind != 2) return invalid("exl3 attn_gate_rot_in kind");
    const width: usize = @as(usize, @intCast(args.heads)) * @as(usize, @intCast(args.d));
    var a: Args = .{};
    try a.add(args);
    try l.go(l.exl3_fused.attn_gate_rot_in, dim(cdiv(width / 128, 4), row_count, 1), dim(128, 1, 1), 0, s, &a);
}

/// Opt-in gfx12 fused QSA attention gate + EXL3 rot_in + per-128-K FP8 quant.
pub fn attnGateRotInFp8(l: *const Launcher, args: AttnGateRotFp8Args, row_count: usize, s: S) Error!void {
    if (args.m <= 0 or row_count == 0 or args.heads <= 0 or args.d <= 0 or @rem(args.d, 128) != 0)
        return invalid("exl3 attn_gate_rot_in_fp8");
    if (args.kind != 1 and args.kind != 2) return invalid("exl3 attn_gate_rot_in_fp8 kind");
    const width: usize = @as(usize, @intCast(args.heads)) * @as(usize, @intCast(args.d));
    var a: Args = .{};
    try a.add(args);
    try l.go(l.exl3_fused.attn_gate_rot_in_fp8, dim(cdiv(width / 128, 4), row_count, 1), dim(128, 1, 1), 0, s, &a);
}

/// General fused [residual add +] RMSNorm + multi-output EXL3 rot_in_group (K <= 8192, K % 128 == 0).
pub fn rmsRotInGroup(l: *const Launcher, args: RmsRotGroupArgs, row_count: usize, s: S) Error!void {
    if (args.m <= 0 or row_count == 0 or args.k <= 0 or args.k > 8192 or @rem(args.k, 128) != 0)
        return invalid("exl3 rms_rot_in_group");
    if (args.count < 1 or args.count > max_group or (args.kind != 1 and args.kind != 2))
        return invalid("exl3 rms_rot_in_group kind");
    var a: Args = .{};
    try a.add(args);
    try l.go(l.exl3_fused.rms_rot_in_group, dim(row_count, 1, 1), dim(256, 1, 1), 0, s, &a);
}

/// Post-MoE fused combine (routed + shared) + 4-stream HC write + deterministic per-128-block part_sq.
pub fn moeCombineHc(l: *const Launcher, args: MoeCombineHcArgs, row_count: usize, s: S) Error!void {
    if (args.m <= 0 or row_count == 0 or args.top_k <= 0 or args.wts_stride < args.top_k)
        return invalid("exl3 moe_combine_hc");
    if (args.d <= 0 or @rem(args.d, 128) != 0 or args.streams <= 0 or args.streams > 8)
        return invalid("exl3 moe_combine_hc shape");
    if ((args.y_kind != 0 and args.y_kind != 2) or (args.shared_kind != 0 and args.shared_kind != 2) or (args.kind != 1 and args.kind != 2))
        return invalid("exl3 moe_combine_hc kind");
    var a: Args = .{};
    try a.add(args);
    const nb_d: usize = @divExact(@as(usize, @intCast(args.d)), 128);
    try l.go(l.exl3_fused.moe_combine_hc, dim(cdiv(nb_d, 4), row_count, 1), dim(128, 1, 1), 0, s, &a);
}

/// Row-sliced `moeCombineHc` keeping `grid.y <= 65,535` and each launch sub-ms.
pub fn moeCombineHcSubMs(l: *const Launcher, args: MoeCombineHcArgs, rows: usize, s: S) Error!usize {
    if (args.m <= 0 or args.m0 < 0 or args.d <= 0 or args.top_k <= 0 or args.streams <= 0)
        return invalid("exl3 moe_combine_hc");
    const y_b: usize = if (args.y_kind == 0) 4 else 2;
    const sh_b: f64 = if (args.shared == 0) 0.0 else if (args.shared_kind == 2) 2.0 else 4.0;
    const d: usize = @intCast(args.d);
    const tk: usize = @intCast(args.top_k);
    const st: usize = @intCast(args.streams);
    const bytes = @as(f64, @floatFromInt(rows * d)) * (@as(f64, @floatFromInt(tk * y_b + st * 4)) + sh_b);
    const est = bytes / (500.0 * 1e6);
    const slices: usize = if (est <= pre.sub_ms_target or rows <= 1) 1 else @intFromFloat(@ceil(est / pre.sub_ms_target));
    const slice = @min(65535, @max(1, cdiv(rows, slices)));
    var launches: usize = 0;
    var r: usize = @intCast(args.m0);
    const stop = r + rows;
    while (r < stop) : (r += slice) {
        var cur = args;
        cur.m0 = @intCast(r);
        try moeCombineHc(l, cur, @min(slice, stop - r), s);
        launches += 1;
    }
    return launches;
}

/// Coalesced HC branch add (optional) + deterministic per-128-block part_sq (replaces fn_hc_norm).
pub fn hcBranchSq(l: *const Launcher, args: HcBranchSqArgs, row_count: usize, s: S) Error!void {
    if (args.m <= 0 or row_count == 0 or args.d <= 0 or @rem(args.d, 128) != 0) return invalid("exl3 hc_branch_sq");
    if (args.streams <= 0 or args.streams > 8 or (args.kind != 1 and args.kind != 2)) return invalid("exl3 hc_branch_sq kind");
    var a: Args = .{};
    try a.add(args);
    const nb_d: usize = @divExact(@as(usize, @intCast(args.d)), 128);
    try l.go(l.exl3_fused.hc_branch_sq, dim(cdiv(nb_d, 4), row_count, 1), dim(128, 1, 1), 0, s, &a);
}

/// 64x64x32 FP16-weight WMMA GEMM for unquantized F16 linears (and paired a+b sharing x when w2 != 0).
pub fn plainWmma(l: *const Launcher, args: PlainWmmaArgs, s: S) Error!void {
    if (args.m <= 0 or args.m_count <= 0 or args.k <= 0 or @rem(args.k, 32) != 0 or args.n1 <= 0)
        return invalid("exl3 plain_wmma");
    if ((args.x_kind != 1 and args.x_kind != 2) or args.y_kind < 0 or args.y_kind > 2) return invalid("exl3 plain_wmma kind");
    if (args.w2 != 0 and (args.n2 <= 0 or args.y2 == 0)) return invalid("exl3 plain_wmma pair");
    const n_total: usize = @intCast(args.n1 + (if (args.w2 != 0) args.n2 else 0));
    var a: Args = .{};
    try a.add(args);
    const m_cnt: usize = @intCast(args.m_count);
    const w12 = l.gdn_wy.wmma12 and @rem(args.k, 64) == 0;
    if (w12 and n_total > plain_wmma_bn) {
        const grid = dim(cdiv(n_total, plain_w12_wide_bn), cdiv(m_cnt, plain_w12_wide_bm), 1);
        return l.go(l.exl3_fused.plain_w12_128, grid, dim(256, 1, 1), 0, s, &a);
    }
    const f = if (w12) l.exl3_fused.plain_w12_64 else l.exl3_fused.plain_wmma;
    try l.go(f, dim(cdiv(n_total, plain_wmma_bn), cdiv(m_cnt, plain_wmma_bm), 1), dim(128, 1, 1), 0, s, &a);
}

/// The shape, mode and HC stream checks every dense_fused launch shares.
pub fn validateDenseFused(args: DenseFusedArgs) Error!void {
    if (!exl3.fits(@intCast(args.m), @intCast(args.k), @intCast(args.n)) or args.m_count <= 0)
        return invalid("exl3 dense_fused shape");
    if (args.epi_mode < 0 or args.epi_mode > 2 or args.kind < 0 or args.kind > 2)
        return invalid("exl3 dense_fused mode");
    if (args.epi_mode == @backingInt(EpiMode.hc_write) and (args.streams <= 0 or args.streams > 8 or args.kind == 0))
        return invalid("exl3 dense_fused hc");
}

/// Fused EXL3 dense prefill GEMM with HC write, residual add, or row-gated add epilogue and optional rinv scaling.
pub fn denseFused(l: *const Launcher, halves: u32, args: DenseFusedArgs, nb_count: usize, s: S) Error!void {
    const wi = exl3.widthIndex(halves) orelse return invalid("exl3 dense_fused width");
    if (nb_count == 0) return invalid("exl3 dense_fused shape");
    try validateDenseFused(args);
    var a: Args = .{};
    try a.add(args);
    const m_blocks = cdiv(@as(usize, @intCast(args.m_count)), dense_bm);
    try l.go(l.exl3_fused.dense_fused[wi], dim(nb_count, m_blocks, 1), dim(256, 1, 1), 0, s, &a);
}

/// `denseFused` sliced along M first (preserving full N grid to avoid MES cliff on K=4096 out_proj).
pub fn denseFusedSubMs(l: *const Launcher, halves: u32, args: DenseFusedArgs, s: S) Error!usize {
    const m_total: usize = @intCast(args.m_count);
    const n: usize = @intCast(args.n);
    const n_blocks: usize = n / 128;
    const k: usize = @intCast(args.k);
    const out_b: usize = if (args.epi_mode == @backingInt(EpiMode.hc_write))
        @as(usize, @intCast(args.streams)) * 4
    else if (args.kind == 0) 4 else 2;
    const m_slice = pre.subMsRowSlice(m_total, n, k, halves, out_b, dense_bm, pre.sub_ms_target);
    var launches: usize = 0;
    var r: usize = @intCast(args.m0);
    const r_end = r + m_total;
    while (r < r_end) : (r += m_slice) {
        var cur = args;
        cur.m0 = @intCast(r);
        cur.m_count = @intCast(@min(m_slice, r_end - r));
        try denseFused(l, halves, cur, n_blocks, s);
        launches += 1;
    }
    return launches;
}

pub const HcQuantArgs = hc_i8.HcQuantArgs;
pub const HcDownI8Args = hc_i8.HcDownI8Args;
pub const HcUpI8Args = hc_i8.HcUpI8Args;
pub const HcDownI8Mode = hc_i8.HcDownI8Mode;
pub const hcDownI8Pick = hc_i8.hcDownI8Pick;
pub const hcQuantRowsI8 = hc_i8.hcQuantRowsI8;
pub const hcDownGatesI8 = hc_i8.hcDownGatesI8;
pub const hcUpMixRotI8 = hc_i8.hcUpMixRotI8;

test "exl3 fused: ABI sizes fit launch args and sub-ms row slicing avoids narrow-N splits" {
    try std.testing.expect(@sizeOf(HcDownArgs) <= Args.max_bytes);
    try std.testing.expect(@sizeOf(HcUpMixRotArgs) <= Args.max_bytes);
    try std.testing.expect(@sizeOf(HcUpMixRotFp8Args) <= Args.max_bytes);
    try std.testing.expect(@sizeOf(HcQuantArgs) <= Args.max_bytes);
    try std.testing.expect(@sizeOf(HcDownI8Args) <= Args.max_bytes);
    try std.testing.expect(@sizeOf(HcUpI8Args) <= Args.max_bytes);
    try std.testing.expectEqual(HcDownI8Mode.n128, hcDownI8Pick(.auto, 128, 8192));
    try std.testing.expectEqual(HcDownI8Mode.m64, hcDownI8Pick(.auto, 256, 2048));
    try std.testing.expectEqual(HcDownI8Mode.n256, hcDownI8Pick(.auto, 256, 8192));
    try std.testing.expect(@sizeOf(RmsRotGroupArgs) <= Args.max_bytes);
    try std.testing.expect(@sizeOf(GnormRotArgs) <= Args.max_bytes);
    try std.testing.expect(@sizeOf(GnormRotFp8Args) <= Args.max_bytes);
    try std.testing.expect(@sizeOf(AttnGateRotArgs) <= Args.max_bytes);
    try std.testing.expect(@sizeOf(AttnGateRotFp8Args) <= Args.max_bytes);
    try std.testing.expect(@sizeOf(MoeCombineHcArgs) <= Args.max_bytes);
    try std.testing.expect(@sizeOf(HcBranchSqArgs) <= Args.max_bytes);
    try std.testing.expect(@sizeOf(PlainWmmaArgs) <= Args.max_bytes);
    try std.testing.expect(@sizeOf(DenseFusedArgs) <= Args.max_bytes);
    const slice = pre.subMsRowSlice(8192, 2048, 4096, 12, 16, dense_bm, pre.sub_ms_target);
    try std.testing.expect(slice >= dense_bm and slice < 8192 and slice % dense_bm == 0);
}
