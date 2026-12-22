//! Muse-Glimmer-1.5-30B text-only MVP forward pass (EXL3 mul1/mul24 on HIP).

const std = @import("std");
const hip = @import("hip");
const load = @import("load.zig");
const config = @import("config.zig");
const mgl = hip.launches.muse_glimmer;

const Weights = load.Weights;
const Config = config.Config;
const Ops = hip.ops.Ops;
const Tensor = hip.ops.Tensor;
const Runtime = hip.Runtime;

pub const KvCache = struct {
    k: hip.DeviceBuffer,
    v: hip.DeviceBuffer,
    slots: usize,
    layers: usize,
    kv_heads: usize,
    head_dim: usize,

    pub fn init(r: *const Runtime, cfg: Config, slots: usize) !KvCache {
        const bytes = cfg.layers * cfg.kv_heads * slots * cfg.head_dim * 2;
        var k = try hip.DeviceBuffer.alloc(r, bytes);
        errdefer k.free();
        const v = try hip.DeviceBuffer.alloc(r, bytes);
        return .{ .k = k, .v = v, .slots = slots, .layers = cfg.layers, .kv_heads = cfg.kv_heads, .head_dim = cfg.head_dim };
    }

    pub fn deinit(c: *KvCache) void {
        c.v.free();
        c.k.free();
        c.* = undefined;
    }

    pub fn layerPtr(c: *const KvCache, base: hip.DeviceBuffer, layer: usize) u64 {
        const stride = c.kv_heads * c.slots * c.head_dim * 2;
        return base.base() + layer * stride;
    }
};

pub fn kvBytes(cfg: Config, slots: usize) usize {
    return cfg.layers * cfg.kv_heads * slots * cfg.head_dim * 2 * 2;
}

/// Run one text-only forward pass for `rows` tokens at positions `[pos0, pos0 + rows)`.
pub fn forward(
    o: Ops,
    w: *const Weights,
    kv: *const KvCache,
    ids_dev: u64,
    pos0: usize,
    rows: usize,
    logits_out: u64,
    last_only: bool,
) !void {
    const cfg = w.cfg;
    const h = cfg.hidden;
    const inter = cfg.intermediate;
    const q_dim = cfg.heads * cfg.head_dim;
    const eps: f32 = @floatCast(cfg.eps);
    const post_eps: f32 = @floatCast(cfg.post_eps);
    const sm_scale = cfg.smScale();

    const res = try o.arena.of(f32, rows * h);
    const norm_bf16 = try o.arena.take(rows * h * 2);
    const att_f32 = try o.arena.of(f32, rows * q_dim);
    const gate_bf16 = try o.arena.take(rows * q_dim * 2);
    const q_rot = try o.arena.of(f32, rows * q_dim);
    const mlp_bf16 = try o.arena.take(rows * inter * 2);

    try mgl.embedNorm(o.l, w.embed_tokens, ids_dev, res, rows, h, cfg.vocab, eps, o.stream);

    for (w.layers, 0..) |L, i| {
        const mark = o.arena.mark();
        defer o.arena.release(mark);

        try mgl.rmsBias1(o.l, res, L.input_norm, norm_bf16, rows, h, eps, o.stream);
        const x_norm: Tensor = .{ .ptr = norm_bf16, .kind = .bf16 };
        const q = try hip.ops.exl3.project(o, x_norm, L.q, L.q.exl3.?, rows, true);
        const k = try hip.ops.exl3.project(o, x_norm, L.k, L.k.exl3.?, rows, true);
        const v = try hip.ops.exl3.project(o, x_norm, L.v, L.v.exl3.?, rows, true);
        const g = try hip.ops.exl3.project(o, x_norm, L.g, L.g.exl3.?, rows, true);

        const kc = kv.layerPtr(kv.k, i);
        const vc = kv.layerPtr(kv.v, i);
        try mgl.qkNormRope(o.l, q.ptr, k.ptr, v.ptr, q_rot, kc, vc, rows, cfg.heads, cfg.kv_heads, cfg.head_dim, pos0, kv.slots, eps, cfg.ropeTheta(i), o.stream);
        try mgl.causalAttn(o.l, q_rot, kc, vc, att_f32, rows, cfg.heads, cfg.kv_heads, cfg.head_dim, pos0, kv.slots, sm_scale, cfg.windowPast(i), o.stream);
        try mgl.mulSigmoid(o.l, att_f32, g.ptr, gate_bf16, rows * q_dim, o.stream);

        const o_in: Tensor = .{ .ptr = gate_bf16, .kind = .bf16 };
        const attn_out = try hip.ops.exl3.project(o, o_in, L.o, L.o.exl3.?, rows, true);
        try mgl.postNormAdd(o.l, res, attn_out.ptr, L.post_attn_norm, rows, h, post_eps, o.stream);

        try mgl.rmsBias1(o.l, res, L.pre_ffn_norm, norm_bf16, rows, h, eps, o.stream);
        const ffn_in: Tensor = .{ .ptr = norm_bf16, .kind = .bf16 };
        const mg = try hip.ops.exl3.project(o, ffn_in, L.mlp_gate, L.mlp_gate.exl3.?, rows, true);
        const mu = try hip.ops.exl3.project(o, ffn_in, L.mlp_up, L.mlp_up.exl3.?, rows, true);
        try mgl.swiglu(o.l, mg.ptr, mu.ptr, mlp_bf16, rows * inter, o.stream);
        const md = try hip.ops.exl3.project(o, .{ .ptr = mlp_bf16, .kind = .bf16 }, L.mlp_down, L.mlp_down.exl3.?, rows, true);
        try mgl.postNormAdd(o.l, res, md.ptr, L.post_ffn_norm, rows, h, post_eps, o.stream);
    }

    const head_rows: usize = if (last_only) 1 else rows;
    const res_head = if (last_only) res + (rows - 1) * h * 4 else res;
    try mgl.rmsPlain(o.l, res_head, w.final_norm, norm_bf16, head_rows, h, eps, o.stream);
    const raw_logits = try hip.ops.exl3.project(o, .{ .ptr = norm_head_ptr(norm_bf16), .kind = .bf16 }, w.lm_head, w.lm_head.exl3.?, head_rows, true);
    try mgl.softcapSlice(o.l, raw_logits.ptr, logits_out, head_rows, w.lm_head.n, cfg.vocab, @floatCast(cfg.out_mult), @floatCast(cfg.softcap), o.stream);
}

fn norm_head_ptr(p: u64) u64 {
    return p;
}

test "kvBytes matches Muse-Glimmer-1.5-30B 32K math" {
    var c: Config = .{
        .layers = 52,
        .hidden = 6656,
        .intermediate = 19968,
        .heads = 32,
        .kv_heads = 2,
        .head_dim = 128,
        .window = 2047,
        .vocab = 202048,
        .eps = 1e-5,
        .post_eps = 1e-8,
        .qk_scale = 3.87,
        .out_mult = 0.19611613513818404,
        .softcap = 20.0,
    };
    try std.testing.expectEqual(@as(usize, 1744830464), kvBytes(c, 32768));
    c.full[3] = true;
    try std.testing.expectEqual(@as(usize, 0), c.windowPast(3));
}
