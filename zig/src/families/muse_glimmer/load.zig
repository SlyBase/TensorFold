//! Muse-Glimmer-1.5-30B EXL3 text-only HIP loader (supports mul1 and mul24 with kb128 packing).

const std = @import("std");
const hip = @import("hip");
const core = @import("core");
const config = @import("config.zig");

const quant = core.quant;
const Checkpoint = core.checkpoint.Checkpoint;
const Tensor = core.checkpoint.Tensor;
const Projection = quant.Projection;
const Config = config.Config;
const Allocator = std.mem.Allocator;

pub const Layer = struct {
    input_norm: u64,
    post_attn_norm: u64,
    pre_ffn_norm: u64,
    post_ffn_norm: u64,
    q: Projection,
    k: Projection,
    v: Projection,
    o: Projection,
    g: Projection,
    mlp_gate: Projection,
    mlp_up: Projection,
    mlp_down: Projection,
};

pub const Weights = struct {
    cfg: Config,
    embed_tokens: u64,
    final_norm: u64,
    lm_head: Projection,
    layers: []Layer,
    gpa: Allocator,
    buffers: std.ArrayList(hip.DeviceBuffer),

    pub fn deinit(w: *Weights) void {
        for (w.buffers.items) |*buf| buf.free();
        w.buffers.deinit(w.gpa);
        w.gpa.free(w.layers);
        w.* = undefined;
    }
};

fn flat(bytes: []const u8) Tensor {
    var shape: [core.safetensors.max_rank]usize = @splat(1);
    shape[0] = bytes.len;
    return .{ .dtype = .u8, .rank = 1, .shape = shape, .bytes = bytes };
}

fn f16ToF32(bits: u16) f32 {
    return @floatCast(@as(f16, @bitCast(bits)));
}

fn bf16ToF32(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

pub fn toF32Slice(a: Allocator, t: Tensor) ![]f32 {
    const n = t.numel();
    const out = try a.alloc(f32, n);
    errdefer a.free(out);
    switch (t.dtype) {
        .f32 => {
            for (0..n) |i| out[i] = @bitCast(std.mem.readInt(u32, t.bytes[i * 4 ..][0..4], .little));
        },
        .f16 => {
            for (0..n) |i| out[i] = f16ToF32(std.mem.readInt(u16, t.bytes[i * 2 ..][0..2], .little));
        },
        .bf16 => {
            for (0..n) |i| out[i] = bf16ToF32(std.mem.readInt(u16, t.bytes[i * 2 ..][0..2], .little));
        },
        else => return error.UnsupportedNormDtype,
    }
    return out;
}

fn toBf16Bytes(a: Allocator, t: Tensor) ![]u8 {
    if (t.dtype == .bf16) {
        const out = try a.alloc(u8, t.bytes.len);
        @memcpy(out, t.bytes);
        return out;
    }
    if (t.dtype != .f16) return error.UnsupportedEmbedDtype;
    const n = t.numel();
    const out = try a.alloc(u8, n * 2);
    for (0..n) |i| {
        const v = f16ToF32(std.mem.readInt(u16, t.bytes[i * 2 ..][0..2], .little));
        const u: u32 = @bitCast(v);
        const bf: u16 = if (v != v) 0x7fc0 else @intCast((u +% (((u >> 16) & 1) + 0x7fff)) >> 16);
        std.mem.writeInt(u16, out[i * 2 ..][0..2], bf, .little);
    }
    return out;
}

fn loadNorm(a: Allocator, up: *hip.Upload, ck: *Checkpoint, name: []const u8, expect: usize) !u64 {
    const t = try ck.get(name);
    if (t.numel() != expect) return error.UnexpectedNormShape;
    const f = try toF32Slice(a, t);
    defer a.free(f);
    return (try up.uploader().tensor(flat(std.mem.sliceAsBytes(f)))).ptr;
}

fn loadExl3(a: Allocator, up: *hip.Upload, ck: *Checkpoint, stem: []const u8, expect_k: usize, min_n: usize) !Projection {
    var buf: [256]u8 = undefined;
    const mul1_name = try std.fmt.bufPrint(&buf, "{s}.mul1", .{stem});
    if (!ck.has(mul1_name)) return error.UnsupportedExl3Codebook;
    const m_t = try ck.get(mul1_name);
    if (m_t.bytes.len != 4) return error.UnsupportedExl3Codebook;
    const m_val = std.mem.readInt(u32, m_t.bytes[0..4], .little);
    const mul24 = switch (m_val) {
        core.exl3_format.Mul1Mul => false,
        core.exl3_format.Mul24Mul => true,
        else => return error.UnsupportedExl3Codebook,
    };
    const bias_name = try std.fmt.bufPrint(&buf, "{s}.bias", .{stem});
    if (ck.has(bias_name)) return error.UnsupportedExl3Bias;
    const tr_name = try std.fmt.bufPrint(&buf, "{s}.trellis", .{stem});
    const tr = try ck.get(tr_name);
    if (tr.dtype != .i16 or tr.rank != 3) return error.UnexpectedExl3Tensor;
    const halves = quant.exl3.halvesOf(tr.shape[2]) orelse return error.UnsupportedExl3Width;
    if (hip.launches.exl3.widthIndex(halves) == null) return error.UnsupportedExl3Width;
    if (mul24 and halves != 6 and halves != 8 and halves != 12) return error.UnsupportedExl3Width;
    const k = tr.shape[0] * 16;
    const n = tr.shape[1] * 16;
    if (k != expect_k or n < min_n) return error.UnexpectedExl3Tensor;
    if (!hip.launches.exl3.fits(1, k, n)) return error.UnexpectedExl3Tensor;
    const suh_name = try std.fmt.bufPrint(&buf, "{s}.suh", .{stem});
    const suh = try ck.get(suh_name);
    const svh_name = try std.fmt.bufPrint(&buf, "{s}.svh", .{stem});
    const svh = try ck.get(svh_name);
    if (suh.dtype != .f16 or suh.numel() != k or svh.dtype != .f16 or svh.numel() != n) return error.UnexpectedExl3Tensor;

    const do_pack = (mul24 and quant.exl3.canPackMul24Nb(k, n, halves)) or (!mul24 and quant.exl3.canPackNb(k, n, halves) and (halves == 12 or halves == 16));
    var pk_buf: ?[]align(4) u8 = null;
    defer if (pk_buf) |b| a.free(b);
    const tr_bytes: []const u8 = if (do_pack) blk: {
        const dst = try a.alignedAlloc(u8, .@"4", tr.bytes.len);
        pk_buf = dst;
        quant.exl3.packNb(tr.bytes, dst, k, n, halves);
        break :blk dst;
    } else tr.bytes;

    return .{
        .n = @intCast(n),
        .k = @intCast(k),
        .exl3 = .{
            .trellis = (try up.uploader().tensor(flat(tr_bytes))).ptr,
            .suh = (try up.uploader().tensor(suh)).ptr,
            .svh = (try up.uploader().tensor(svh)).ptr,
            .halves = halves,
            .mul24 = mul24,
            .packed_nb = do_pack,
        },
    };
}

pub fn loadWeights(a: Allocator, gpa: Allocator, r: *const hip.Runtime, ck: *Checkpoint, cfg: Config) !Weights {
    var buffers: std.ArrayList(hip.DeviceBuffer) = .empty;
    errdefer {
        for (buffers.items) |*buf| buf.free();
        buffers.deinit(gpa);
    }
    var up: hip.Upload = .{ .r = r, .buffers = &buffers, .gpa = gpa };

    const emb_t = try ck.get(config.prefix ++ "embed_tokens.weight");
    if (emb_t.rank != 2 or emb_t.shape[0] != cfg.vocab or emb_t.shape[1] != cfg.hidden) return error.UnexpectedEmbedShape;
    const emb_bf16 = try toBf16Bytes(a, emb_t);
    defer a.free(emb_bf16);
    const embed_tokens = (try up.uploader().tensor(flat(emb_bf16))).ptr;

    const final_norm = try loadNorm(a, &up, ck, config.prefix ++ "norm.weight", cfg.hidden);
    const lm_head = try loadExl3(a, &up, ck, "lm_head", cfg.hidden, cfg.vocab);

    const layers = try gpa.alloc(Layer, cfg.layers);
    errdefer gpa.free(layers);
    const q_dim = cfg.heads * cfg.head_dim;
    const kv_dim = cfg.kv_heads * cfg.head_dim;
    var b: [256]u8 = undefined;
    for (0..cfg.layers) |i| {
        const lp = try std.fmt.bufPrint(&b, "{s}layers.{d}", .{ config.prefix, i });
        var s: [256]u8 = undefined;
        layers[i] = .{
            .input_norm = try loadNorm(a, &up, ck, try std.fmt.bufPrint(&s, "{s}.input_layernorm.weight", .{lp}), cfg.hidden),
            .post_attn_norm = try loadNorm(a, &up, ck, try std.fmt.bufPrint(&s, "{s}.post_attention_layernorm.weight", .{lp}), cfg.hidden),
            .pre_ffn_norm = try loadNorm(a, &up, ck, try std.fmt.bufPrint(&s, "{s}.pre_feedforward_layernorm.weight", .{lp}), cfg.hidden),
            .post_ffn_norm = try loadNorm(a, &up, ck, try std.fmt.bufPrint(&s, "{s}.post_feedforward_layernorm.weight", .{lp}), cfg.hidden),
            .q = try loadExl3(a, &up, ck, try std.fmt.bufPrint(&s, "{s}.self_attn.q_proj", .{lp}), cfg.hidden, q_dim),
            .k = try loadExl3(a, &up, ck, try std.fmt.bufPrint(&s, "{s}.self_attn.k_proj", .{lp}), cfg.hidden, kv_dim),
            .v = try loadExl3(a, &up, ck, try std.fmt.bufPrint(&s, "{s}.self_attn.v_proj", .{lp}), cfg.hidden, kv_dim),
            .o = try loadExl3(a, &up, ck, try std.fmt.bufPrint(&s, "{s}.self_attn.o_proj", .{lp}), q_dim, cfg.hidden),
            .g = try loadExl3(a, &up, ck, try std.fmt.bufPrint(&s, "{s}.self_attn.gate_proj", .{lp}), cfg.hidden, q_dim),
            .mlp_gate = try loadExl3(a, &up, ck, try std.fmt.bufPrint(&s, "{s}.mlp.gate_proj", .{lp}), cfg.hidden, cfg.intermediate),
            .mlp_up = try loadExl3(a, &up, ck, try std.fmt.bufPrint(&s, "{s}.mlp.up_proj", .{lp}), cfg.hidden, cfg.intermediate),
            .mlp_down = try loadExl3(a, &up, ck, try std.fmt.bufPrint(&s, "{s}.mlp.down_proj", .{lp}), cfg.intermediate, cfg.hidden),
        };
    }
    return .{
        .cfg = cfg,
        .embed_tokens = embed_tokens,
        .final_norm = final_norm,
        .lm_head = lm_head,
        .layers = layers,
        .gpa = gpa,
        .buffers = buffers,
    };
}

test "toF32Slice converts f16 and bf16 and f32 norms accurately" {
    var sh: [core.safetensors.max_rank]usize = @splat(1);
    sh[0] = 2;
    const f32_b = [_]u8{ 0, 0, 0x80, 0x3f, 0, 0, 0, 0x40 };
    const t32: Tensor = .{ .dtype = .f32, .rank = 1, .shape = sh, .bytes = &f32_b };
    const o32 = try toF32Slice(std.testing.allocator, t32);
    defer std.testing.allocator.free(o32);
    try std.testing.expectEqual(@as(f32, 1.0), o32[0]);
    try std.testing.expectEqual(@as(f32, 2.0), o32[1]);

    const f16_b = [_]u8{ 0, 0x3c, 0, 0x40 };
    const t16: Tensor = .{ .dtype = .f16, .rank = 1, .shape = sh, .bytes = &f16_b };
    const o16 = try toF32Slice(std.testing.allocator, t16);
    defer std.testing.allocator.free(o16);
    try std.testing.expectEqual(@as(f32, 1.0), o16[0]);
    try std.testing.expectEqual(@as(f32, 2.0), o16[1]);

    const bf16_b = [_]u8{ 0x80, 0x3f, 0, 0x40 };
    const tbf: Tensor = .{ .dtype = .bf16, .rank = 1, .shape = sh, .bytes = &bf16_b };
    const obf = try toF32Slice(std.testing.allocator, tbf);
    defer std.testing.allocator.free(obf);
    try std.testing.expectEqual(@as(f32, 1.0), obf[0]);
    try std.testing.expectEqual(@as(f32, 2.0), obf[1]);
}
