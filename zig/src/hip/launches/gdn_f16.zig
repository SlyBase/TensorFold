//! FP16-state Gated DeltaNet launches (DK = 128, [Hv, dv, 128] fp16 state in recurrence/gdn_state_f16.hpp).

const Launcher = @import("../launches.zig").Launcher;
const Module = @import("../module.zig").Module;
const Function = @import("../module.zig").Function;
const plan = @import("plan.zig");
const anchor = @import("anchor.zig");
const util = @import("util.zig");

const S = util.S;
const Args = util.Args;
const Error = util.Error;
const dim = util.dim;
const invalid = util.invalid;

pub const Fns = struct {
    plan: Function,
    plan1: Function,
    conv_plan1: Function,
    conv_plan1_b1: Function,
    replay: Function,
    tile: Function,
    anchor: Function,
    anchor_flush: Function,
    decode_step: Function,
    decode_step_f16: Function,
    decode_step_vh2: Function,
    decode_step_vh2_f16: Function,

    pub fn load(gd: Module) Error!Fns {
        return .{
            .plan = try gd.function("tf_gdn_plan_128_f16"),
            .plan1 = try gd.function("tf_gdn_plan1_128_f16"),
            .conv_plan1 = try gd.function("tf_gdn_conv_plan1_128_f16"),
            .conv_plan1_b1 = try gd.function("tf_gdn_conv_plan1_128_f16_b1"),
            .replay = try gd.function("tf_gdn_replay_128_f16"),
            .tile = try gd.function("tf_gdn_tile_128_f16"),
            .anchor = try gd.function("tf_gdn_anchor_128_f16"),
            .anchor_flush = try gd.function("tf_gdn_anchor_flush_128_f16"),
            .decode_step = try gd.function("tf_gdn_decode_step_128"),
            .decode_step_f16 = try gd.function("tf_gdn_decode_step_128_f16"),
            .decode_step_vh2 = try gd.function("tf_gdn_decode_step_128_vh2"),
            .decode_step_vh2_f16 = try gd.function("tf_gdn_decode_step_128_vh2_f16"),
        };
    }
};

/// Single-launch fused decode GDN step (dk=dv=128, conv=4, vh=3*kh): conv+SiLU+norm+GDN+gnorm (fp32 or fp16 state).
pub fn planGatedDeltaDecodeStep(
    l: *const Launcher,
    f16_state: bool,
    qkv: u64,
    cweight: u64,
    qw: u64,
    kw_w: u64,
    qk_eps: f32,
    ga: u64,
    gb: u64,
    a_log: u64,
    dt_bias: u64,
    norm_w: u64,
    z: u64,
    out: u64,
    kind: c_int,
    norm_eps: f32,
    sigmoid_gate: bool,
    p: plan.PlanRef,
    layer: usize,
    key_heads: usize,
    value_heads: usize,
    s: S,
) Error!void {
    const is_vh2 = value_heads == 2 * key_heads;
    const is_vh3 = value_heads == 3 * key_heads;
    if (key_heads < 1 or (!is_vh2 and !is_vh3) or p.slots == 0 or p.slots > 65535 or (kind != 1 and kind != 2) or (cweight & 15) != 0)
        return invalid("planned gated delta decode step");
    var a: Args = .{};
    inline for (.{
        qkv,  cweight,  qw,                                     kw_w,                            qk_eps, ga,                          gb, a_log, dt_bias, norm_w, z, out,
        kind, norm_eps, @as(c_int, if (sigmoid_gate) 1 else 0), @as(c_int, @intCast(key_heads)), p.args, @as(c_int, @intCast(layer)),
    }) |v| try a.add(v);
    const fn_h = if (is_vh2)
        (if (f16_state) l.gdn_f16.decode_step_vh2_f16 else l.gdn_f16.decode_step_vh2)
    else
        (if (f16_state) l.gdn_f16.decode_step_f16 else l.gdn_f16.decode_step);
    const wy: usize = if (is_vh2) 16 else 24;
    try l.go(fn_h, dim(key_heads, p.slots, 1), dim(32, wy, 1), 0, s, &a);
}

pub fn planGatedDelta(l: *const Launcher, q: u64, k: u64, v: u64, gate: u64, beta: u64, y: u64, p: plan.PlanRef, layer: usize, key_heads: usize, value_heads: usize, dv: usize, s: S) Error!void {
    if (@rem(dv, 8) != 0 or key_heads < 1 or @rem(value_heads, key_heads) != 0) return invalid("planned gated delta f16");
    var a: Args = .{};
    try a.add(q);
    try a.add(k);
    try a.add(v);
    try a.add(gate);
    try a.add(beta);
    try a.add(y);
    try a.add(@as(c_int, @intCast(key_heads)));
    try a.add(@as(c_int, @intCast(value_heads)));
    try a.add(@as(c_int, @intCast(dv)));
    try a.add(p.args);
    try a.add(@as(c_int, @intCast(layer)));
    try l.go(l.gdn_f16.plan, dim(@divExact(dv, 8), value_heads, p.slots), dim(32, 4, 1), 0, s, &a);
}

pub fn planGatedDeltaSingle(l: *const Launcher, q: u64, k: u64, v: u64, gate: u64, beta: u64, y: u64, p: plan.PlanRef, layer: usize, key_heads: usize, value_heads: usize, dv: usize, s: S) Error!void {
    if (@rem(dv, 8) != 0 or key_heads < 1 or @rem(value_heads, key_heads) != 0 or p.slots == 0) return invalid("planned gated delta single f16");
    var a: Args = .{};
    try a.add(q);
    try a.add(k);
    try a.add(v);
    try a.add(gate);
    try a.add(beta);
    try a.add(y);
    try a.add(@as(c_int, @intCast(key_heads)));
    try a.add(@as(c_int, @intCast(value_heads)));
    try a.add(@as(c_int, @intCast(dv)));
    try a.add(p.args);
    try a.add(@as(c_int, @intCast(layer)));
    try l.go(l.gdn_f16.plan1, dim((dv + 31) / 32, value_heads, p.slots), dim(32, 4, 1), 0, s, &a);
}

pub fn planGdnReplay(l: *const Launcher, keep: u64, p: plan.PlanRef, key_heads: usize, value_heads: usize, dv: usize, layers: usize, s: S) Error!void {
    if (@rem(dv, 8) != 0 or key_heads < 1 or @rem(value_heads, key_heads) != 0) return invalid("planned replay f16");
    var a: Args = .{};
    try a.add(keep);
    try a.add(@as(c_int, @intCast(p.rows)));
    try a.add(@as(c_int, @intCast(key_heads)));
    try a.add(@as(c_int, @intCast(value_heads)));
    try a.add(@as(c_int, @intCast(dv)));
    try a.add(p.args);
    try a.add(@as(c_int, @intCast(p.slots)));
    try l.go(l.gdn_f16.replay, dim(@divExact(dv, 8), value_heads, p.slots * layers), dim(32, 4, 1), 0, s, &a);
}

pub fn planGdnAnchor(l: *const Launcher, q: u64, y: u64, round: anchor.AnchorRound, li: usize, slots: usize, key_heads: usize, value_heads: usize, dv: usize, max_window: usize, s: S) Error!void {
    if (!anchor.validPlanGdnAnchor(key_heads, value_heads, dv, slots, max_window)) return invalid("planned gdn anchor f16");
    var a: Args = .{};
    try a.add(q);
    try a.add(y);
    try a.add(round);
    try a.add(@as(c_int, @intCast(li)));
    try a.add(@as(c_int, @intCast(slots)));
    try a.add(@as(c_int, @intCast(key_heads)));
    try a.add(@as(c_int, @intCast(value_heads)));
    try a.add(@as(c_int, @intCast(dv)));
    try a.add(@as(c_int, @intCast(max_window)));
    try l.go(l.gdn_f16.anchor, dim(@divExact(dv, 8), value_heads, slots), dim(32, 4, 1), 0, s, &a);
}

pub fn planGdnAnchorFlush(l: *const Launcher, round: anchor.AnchorRound, slots: usize, linear_layers: usize, key_heads: usize, value_heads: usize, dv: usize, max_window: usize, s: S) Error!void {
    if (!anchor.validPlanGdnAnchorFlush(key_heads, value_heads, dv, slots, linear_layers, max_window)) return invalid("planned gdn anchor flush f16");
    var a: Args = .{};
    try a.add(round);
    try a.add(@as(c_int, @intCast(slots)));
    try a.add(@as(c_int, @intCast(key_heads)));
    try a.add(@as(c_int, @intCast(value_heads)));
    try a.add(@as(c_int, @intCast(dv)));
    try a.add(@as(c_int, @intCast(max_window)));
    try l.go(l.gdn_f16.anchor_flush, dim(@divExact(dv, 8), value_heads, slots * linear_layers), dim(32, 4, 1), 0, s, &a);
}

pub fn gatedDeltaTile(l: *const Launcher, q: u64, k: u64, v: u64, gate: u64, beta: u64, state: u64, y: u64, batch: usize, length: usize, key_heads: usize, value_heads: usize, dv: usize, states: u64, s: S) Error!void {
    if (dv < 8 or @rem(dv, 8) != 0 or key_heads < 1 or @rem(value_heads, key_heads) != 0 or batch < 1 or length < 1) return invalid("gated delta f16");
    var a: Args = .{};
    try a.add(q);
    try a.add(k);
    try a.add(v);
    try a.add(gate);
    try a.add(beta);
    try a.add(state);
    try a.add(y);
    try a.add(@as(c_int, @intCast(length)));
    try a.add(@as(c_int, @intCast(key_heads)));
    try a.add(@as(c_int, @intCast(value_heads)));
    try a.add(@as(c_int, @intCast(dv)));
    try a.add(states);
    try l.go(l.gdn_f16.tile, dim(@divExact(dv, 8), value_heads, batch), dim(32, 4, 1), 0, s, &a);
}
