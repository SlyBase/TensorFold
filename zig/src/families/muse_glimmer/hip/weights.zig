//! Muse Glimmer 1.5's ModelOpt NVFP4 text checkpoint on one HIP device: projections as WMMA records, f32 norms.
const std = @import("std");
const hip = @import("hip");
const core = @import("core");
const c = @import("muse_glimmer_config");
const ops = @import("ops.zig");

const Proj = ops.Proj;
const wmma = hip.nvfp4_wmma;
const bfr = core.bf16_round;

pub const Layer = struct {
    sliding: bool,
    input_norm: u64, // f32 [hidden] = 1 + w
    post_attn_norm: u64,
    pre_ffn_norm: u64,
    post_ffn_norm: u64,
    q: Proj,
    k: Proj,
    v: Proj,
    gate: Proj,
    o: Proj,
    mlp_gate: Proj,
    mlp_up: Proj,
    mlp_down: Proj,
};

pub const Weights = struct {
    gpa: std.mem.Allocator,
    config: c.Config,
    buffers: std.ArrayList(hip.DeviceBuffer) = .empty,
    bytes: usize = 0,
    /// The embedding stays as stored: the gather reads one row's codes and scales.
    embed: ops.Table = undefined,
    head: Proj = undefined,
    /// f32 [hidden] = norm.weight * output_multiplier: the final RMSNorm with the head's multiplier folded in.
    final_norm: u64 = 0,
    /// f32 [64]: RoPE inverse frequencies of the sliding layers, as transformers computes them.
    inv: u64 = 0,
    layers: []Layer = &.{},

    pub fn deinit(w: *Weights) void {
        for (w.buffers.items) |*b| b.free();
        w.buffers.deinit(w.gpa);
        if (w.layers.len > 0) w.gpa.free(w.layers);
        w.* = undefined;
    }

    fn upload(w: *Weights, r: *const hip.Runtime, bytes: []const u8) !u64 {
        var b = try hip.DeviceBuffer.fromHost(r, bytes);
        errdefer b.free();
        try w.buffers.append(w.gpa, b);
        w.bytes += bytes.len;
        return b.base();
    }

    fn keep(w: *Weights, b: hip.DeviceBuffer) !u64 {
        try w.buffers.append(w.gpa, b);
        w.bytes += b.len;
        return b.base();
    }
};

fn scalar(ck: *core.checkpoint.Checkpoint, name: []const u8) !f32 {
    const t = try ck.get(name);
    if (t.dtype != .f32 or t.bytes.len != 4) return error.UnexpectedMuseGlimmerTensor;
    return @bitCast(std.mem.readInt(u32, t.bytes[0..4], .little));
}

/// RoPE inverse frequencies 1 / theta^(2i / 128) in f32, as transformers' default rope computes them.
pub fn inverseFrequencies(theta: f64) [ops.head_dim / 2]f32 {
    var out: [ops.head_dim / 2]f32 = undefined;
    const base: f32 = @floatCast(theta);
    for (&out, 0..) |*v, i| {
        const e: f32 = @as(f32, @floatFromInt(2 * i)) / @as(f32, @floatFromInt(ops.head_dim));
        v.* = 1.0 / std.math.pow(f32, base, e);
    }
    return out;
}

const Loader = struct {
    w: *Weights,
    r: *const hip.Runtime,
    ck: *core.checkpoint.Checkpoint,
    kernels: *const wmma.Kernels,
    fp8: *const hip.nvfp4_fp8.Kernels,
    stream: hip.Stream,

    const Stored = struct { codes: []const u8, scales: []const u8, global: f32 };

    fn stored(x: Loader, name: []const u8, n: usize, k: usize) !Stored {
        var buf: [192]u8 = undefined;
        const codes = try x.ck.expect(try std.fmt.bufPrint(&buf, "{s}.weight", .{name}), .u8, &.{ n, k / 2 });
        const scales = try x.ck.expect(try std.fmt.bufPrint(&buf, "{s}.weight_scale", .{name}), .f8_e4m3, &.{ n, k / 16 });
        const global = try scalar(x.ck, try std.fmt.bufPrint(&buf, "{s}.weight_scale_2", .{name}));
        if (!std.math.isFinite(global) or global <= 0) return error.UnexpectedMuseGlimmerTensor;
        return .{ .codes = codes.bytes, .scales = scales.bytes, .global = global };
    }

    /// The projection repacked into records on the device; the stored copy lives only while one projection packs.
    fn proj(x: Loader, name: []const u8, n: usize, k: usize) !Proj {
        if (!wmma.fits(n, k)) return error.UnexpectedMuseGlimmerShape;
        const t = try x.stored(name, n, k);
        var codes = try hip.DeviceBuffer.fromHost(x.r, t.codes);
        defer codes.free();
        var scales = try hip.DeviceBuffer.fromHost(x.r, t.scales);
        defer scales.free();
        var pack = try hip.DeviceBuffer.alloc(x.r, wmma.packBytes(n, k));
        errdefer pack.free();
        try x.kernels.pack(x.r, codes.base(), scales.base(), pack.base(), n, k, x.stream.handle);
        var cf = try hip.DeviceBuffer.alloc(x.r, n * @sizeOf(f32));
        errdefer cf.free();
        try x.fp8.colFold(x.r, pack.base(), n, k, cf.base(), x.stream.handle);
        try x.stream.synchronize();
        return .{ .pack = try x.w.keep(pack), .cfold = try x.w.keep(cf), .global = t.global, .n = n, .k = k };
    }

    fn table(x: Loader, name: []const u8, n: usize, k: usize) !ops.Table {
        const t = try x.stored(name, n, k);
        return .{ .codes = try x.w.upload(x.r, t.codes), .scales = try x.w.upload(x.r, t.scales), .global = t.global, .k = k };
    }

    fn norm(x: Loader, name: []const u8, add_one: bool, mult: f32) !u64 {
        const t = try x.ck.expect(name, .bf16, &.{c.hidden});
        var out: [c.hidden]f32 = undefined;
        for (&out, 0..) |*o, i| {
            const v = bfr.value(std.mem.readInt(u16, t.bytes[2 * i ..][0..2], .little));
            o.* = (if (add_one) 1.0 + v else v) * mult;
        }
        return x.w.upload(x.r, std.mem.sliceAsBytes(&out));
    }
};

/// The NVFP4 text decoder and head; a BF16 checkpoint is refused (this family serves the ModelOpt one on HIP).
pub fn load(gpa: std.mem.Allocator, io: std.Io, r: *const hip.Runtime, dir: []const u8, kernels: *const wmma.Kernels, fp8: *const hip.nvfp4_fp8.Kernels, stream: hip.Stream) !Weights {
    const cfg = try c.Config.read(gpa, io, dir);
    if (cfg.scheme != .nvfp4) return error.MuseGlimmerHipNeedsNvfp4;
    var w: Weights = .{ .gpa = gpa, .config = cfg };
    errdefer w.deinit();
    var ck = try core.checkpoint.Checkpoint.openModel(gpa, io, dir);
    defer ck.close();
    const x: Loader = .{ .w = &w, .r = r, .ck = &ck, .kernels = kernels, .fp8 = fp8, .stream = stream };
    const pre = if (cfg.text_prefix) "model.language_model." else "model.";
    var b1: [192]u8 = undefined;
    var b2: [192]u8 = undefined;
    w.embed = try x.table(try std.fmt.bufPrint(&b1, "{s}embed_tokens", .{pre}), c.vocab, c.hidden);
    w.head = try x.proj("lm_head", c.vocab, c.hidden);
    w.final_norm = try x.norm(try std.fmt.bufPrint(&b1, "{s}norm.weight", .{pre}), false, cfg.output_multiplier);
    const inv = inverseFrequencies(cfg.rope_theta);
    w.inv = try w.upload(r, std.mem.sliceAsBytes(&inv));
    w.layers = try gpa.alloc(Layer, c.layers);
    for (w.layers, 0..) |*l, i| {
        const lp = try std.fmt.bufPrint(&b1, "{s}layers.{d}.", .{ pre, i });
        const n = struct {
            fn at(buf: []u8, p: []const u8, s: []const u8) ![]const u8 {
                return std.fmt.bufPrint(buf, "{s}{s}", .{ p, s });
            }
        }.at;
        l.* = .{
            .sliding = !c.isFull(i),
            .input_norm = try x.norm(try n(&b2, lp, "input_layernorm.weight"), true, 1),
            .post_attn_norm = try x.norm(try n(&b2, lp, "post_attention_layernorm.weight"), true, 1),
            .pre_ffn_norm = try x.norm(try n(&b2, lp, "pre_feedforward_layernorm.weight"), true, 1),
            .post_ffn_norm = try x.norm(try n(&b2, lp, "post_feedforward_layernorm.weight"), true, 1),
            .q = try x.proj(try n(&b2, lp, "self_attn.q_proj"), c.q_width, c.hidden),
            .k = try x.proj(try n(&b2, lp, "self_attn.k_proj"), c.kv_width, c.hidden),
            .v = try x.proj(try n(&b2, lp, "self_attn.v_proj"), c.kv_width, c.hidden),
            .gate = try x.proj(try n(&b2, lp, "self_attn.gate_proj"), c.q_width, c.hidden),
            .o = try x.proj(try n(&b2, lp, "self_attn.o_proj"), c.hidden, c.q_width),
            .mlp_gate = try x.proj(try n(&b2, lp, "mlp.gate_proj"), c.intermediate, c.hidden),
            .mlp_up = try x.proj(try n(&b2, lp, "mlp.up_proj"), c.intermediate, c.hidden),
            .mlp_down = try x.proj(try n(&b2, lp, "mlp.down_proj"), c.hidden, c.intermediate),
        };
        ck.release();
    }
    return w;
}

test "muse_glimmer hip: rope inverse frequencies start at one and fall to theta^(-126/128)" {
    const inv = inverseFrequencies(500000.0);
    try std.testing.expectEqual(@as(f32, 1), inv[0]);
    try std.testing.expectApproxEqRel(@as(f32, @floatCast(std.math.pow(f64, 500000.0, -126.0 / 128.0))), inv[63], 1e-5);
}
