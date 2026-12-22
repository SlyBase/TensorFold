//! Muse-Glimmer text-only MVP kernel launches.

const std = @import("std");
const Launcher = @import("../launches.zig").Launcher;
const Module = @import("../module.zig").Module;
const Function = @import("../module.zig").Function;
const util = @import("util.zig");
const S = util.S;
const Args = util.Args;
const Error = util.Error;
const dim = util.dim;
const cdiv = util.cdiv;
const invalid = util.invalid;

pub const Fns = struct {
    embed_norm: Function,
    rms_bias1: Function,
    rms_plain: Function,
    post_norm_add: Function,
    qk_norm_rope: Function,
    causal_attn: Function,
    mul_sigmoid: Function,
    swiglu: Function,
    softcap_slice: Function,
    argmax: Function,

    pub fn load(m: Module) Error!Fns {
        return .{
            .embed_norm = try m.function("mg_embed_norm"),
            .rms_bias1 = try m.function("mg_rms_bias1"),
            .rms_plain = try m.function("mg_rms_plain"),
            .post_norm_add = try m.function("mg_post_norm_add"),
            .qk_norm_rope = try m.function("mg_qk_norm_rope"),
            .causal_attn = try m.function("mg_causal_attn"),
            .mul_sigmoid = try m.function("mg_mul_sigmoid"),
            .swiglu = try m.function("mg_swiglu"),
            .softcap_slice = try m.function("mg_softcap_slice"),
            .argmax = try m.function("mg_argmax"),
        };
    }
};

pub fn embedNorm(l: *const Launcher, table: u64, ids: u64, out: u64, rows: usize, hidden: usize, vocab: usize, eps: f32, s: S) Error!void {
    if (rows == 0 or hidden == 0 or vocab == 0) return invalid("mg_embed_norm");
    var a: Args = .{};
    try a.add(table); try a.add(ids); try a.add(out);
    try a.add(@as(c_int, @intCast(rows))); try a.add(@as(c_int, @intCast(hidden))); try a.add(@as(c_int, @intCast(vocab))); try a.add(eps);
    try l.go(l.muse_glimmer.embed_norm, dim(rows, 1, 1), dim(256, 1, 1), 0, s, &a);
}

pub fn rmsBias1(l: *const Launcher, x: u64, w: u64, y: u64, rows: usize, hidden: usize, eps: f32, s: S) Error!void {
    if (rows == 0 or hidden == 0) return invalid("mg_rms_bias1");
    var a: Args = .{};
    try a.add(x); try a.add(w); try a.add(y);
    try a.add(@as(c_int, @intCast(rows))); try a.add(@as(c_int, @intCast(hidden))); try a.add(eps);
    try l.go(l.muse_glimmer.rms_bias1, dim(rows, 1, 1), dim(256, 1, 1), 0, s, &a);
}

pub fn rmsPlain(l: *const Launcher, x: u64, w: u64, y: u64, rows: usize, hidden: usize, eps: f32, s: S) Error!void {
    if (rows == 0 or hidden == 0) return invalid("mg_rms_plain");
    var a: Args = .{};
    try a.add(x); try a.add(w); try a.add(y);
    try a.add(@as(c_int, @intCast(rows))); try a.add(@as(c_int, @intCast(hidden))); try a.add(eps);
    try l.go(l.muse_glimmer.rms_plain, dim(rows, 1, 1), dim(256, 1, 1), 0, s, &a);
}

pub fn postNormAdd(l: *const Launcher, res: u64, sub: u64, w: u64, rows: usize, hidden: usize, eps: f32, s: S) Error!void {
    if (rows == 0 or hidden == 0) return invalid("mg_post_norm_add");
    var a: Args = .{};
    try a.add(res); try a.add(sub); try a.add(w);
    try a.add(@as(c_int, @intCast(rows))); try a.add(@as(c_int, @intCast(hidden))); try a.add(eps);
    try l.go(l.muse_glimmer.post_norm_add, dim(rows, 1, 1), dim(256, 1, 1), 0, s, &a);
}

pub fn qkNormRope(l: *const Launcher, q_in: u64, k_in: u64, v_in: u64, q_out: u64, k_cache: u64, v_cache: u64, rows: usize, n_q: usize, n_kv: usize, d: usize, pos0: usize, total_slots: usize, eps: f32, theta: f32, s: S) Error!void {
    if (rows == 0 or n_q == 0 or n_kv == 0 or d == 0 or d > 256 or (d & 1) != 0) return invalid("mg_qk_norm_rope");
    if (pos0 + rows > total_slots) return invalid("mg_qk_norm_rope slots");
    var a: Args = .{};
    try a.add(q_in); try a.add(k_in); try a.add(v_in);
    try a.add(q_out); try a.add(k_cache); try a.add(v_cache);
    try a.add(@as(c_int, @intCast(rows))); try a.add(@as(c_int, @intCast(n_q))); try a.add(@as(c_int, @intCast(n_kv)));
    try a.add(@as(c_int, @intCast(d))); try a.add(@as(c_int, @intCast(pos0))); try a.add(@as(c_int, @intCast(total_slots)));
    try a.add(eps); try a.add(theta);
    try l.go(l.muse_glimmer.qk_norm_rope, dim(n_q + n_kv, rows, 1), dim(d, 1, 1), 0, s, &a);
}

pub fn causalAttn(l: *const Launcher, q_in: u64, k_cache: u64, v_cache: u64, out: u64, rows: usize, n_q: usize, n_kv: usize, d: usize, pos0: usize, total_slots: usize, sm_scale: f32, window: usize, s: S) Error!void {
    if (rows == 0 or n_q == 0 or n_kv == 0 or n_q % n_kv != 0 or d == 0 or d > 256) return invalid("mg_causal_attn");
    if (pos0 + rows > total_slots) return invalid("mg_causal_attn slots");
    var a: Args = .{};
    try a.add(q_in); try a.add(k_cache); try a.add(v_cache); try a.add(out);
    try a.add(@as(c_int, @intCast(rows))); try a.add(@as(c_int, @intCast(n_q))); try a.add(@as(c_int, @intCast(n_kv)));
    try a.add(@as(c_int, @intCast(d))); try a.add(@as(c_int, @intCast(pos0))); try a.add(@as(c_int, @intCast(total_slots)));
    try a.add(sm_scale); try a.add(@as(c_int, @intCast(window)));
    try l.go(l.muse_glimmer.causal_attn, dim(n_q, rows, 1), dim(d, 1, 1), 0, s, &a);
}

pub fn mulSigmoid(l: *const Launcher, att: u64, gate: u64, out: u64, count: usize, s: S) Error!void {
    if (count == 0) return invalid("mg_mul_sigmoid");
    var a: Args = .{};
    try a.add(att); try a.add(gate); try a.add(out); try a.add(@as(c_longlong, @intCast(count)));
    try l.go(l.muse_glimmer.mul_sigmoid, dim(cdiv(count, 256), 1, 1), dim(256, 1, 1), 0, s, &a);
}

pub fn swiglu(l: *const Launcher, gate: u64, up: u64, out: u64, count: usize, s: S) Error!void {
    if (count == 0) return invalid("mg_swiglu");
    var a: Args = .{};
    try a.add(gate); try a.add(up); try a.add(out); try a.add(@as(c_longlong, @intCast(count)));
    try l.go(l.muse_glimmer.swiglu, dim(cdiv(count, 256), 1, 1), dim(256, 1, 1), 0, s, &a);
}

pub fn softcapSlice(l: *const Launcher, in_ptr: u64, out_ptr: u64, rows: usize, in_stride: usize, vocab: usize, out_mult: f32, softcap: f32, s: S) Error!void {
    if (rows == 0 or vocab == 0 or in_stride < vocab) return invalid("mg_softcap_slice");
    const total = rows * vocab;
    var a: Args = .{};
    try a.add(in_ptr); try a.add(out_ptr);
    try a.add(@as(c_int, @intCast(rows))); try a.add(@as(c_int, @intCast(in_stride))); try a.add(@as(c_int, @intCast(vocab)));
    try a.add(out_mult); try a.add(softcap);
    try l.go(l.muse_glimmer.softcap_slice, dim(cdiv(total, 256), 1, 1), dim(256, 1, 1), 0, s, &a);
}

pub fn argmax(l: *const Launcher, logits: u64, out: u64, rows: usize, vocab: usize, s: S) Error!void {
    if (rows == 0 or vocab == 0) return invalid("mg_argmax");
    var a: Args = .{};
    try a.add(logits); try a.add(out);
    try a.add(@as(c_int, @intCast(rows))); try a.add(@as(c_int, @intCast(vocab)));
    try l.go(l.muse_glimmer.argmax, dim(rows, 1, 1), dim(256, 1, 1), 0, s, &a);
}
