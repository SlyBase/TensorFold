//! Muse Glimmer 1.5 weights on CUDA: BF16 and ModelOpt NVFP4 (W4A16) text decoder + lm_head, skipping vision tower.
const std = @import("std");
const core = @import("core");
const cuda = @import("cuda");
const c = @import("config.zig");
const kern = @import("kernels.zig");

const DeviceBuffer = cuda.DeviceBuffer;
const bfr = core.bf16_round;
pub const Proj = cuda.qlinear.Weight;

pub const Nvfp4Embed = struct {
    codes: u64, // u8 [vocab, hidden / 2]
    scales: u64, // fp8_e4m3 [vocab, hidden / 16]
    scale2: f32,
};

pub const Layer = struct {
    sliding: bool,
    input_norm: u64, // f32 [hidden] = 1.0 + w
    post_attn_norm: u64, // f32 [hidden] = 1.0 + w
    pre_ffn_norm: u64, // f32 [hidden] = 1.0 + w
    post_ffn_norm: u64, // f32 [hidden] = 1.0 + w
    q: Proj,
    k: Proj,
    v: Proj,
    gate: Proj,
    o: Proj,
    mlp_gate: Proj,
    mlp_up: Proj,
    mlp_down: Proj,
    qkvg: ?Proj = null, // NVFP4 [q | gate | k | v] rows in one buffer (shared weight_scale_2): one prompt GEMM
    qg: ?Proj = null, // NVFP4 [q | gate] slice of the same buffer (two-term W4A4 prompt GEMM)
    kv: ?Proj = null, // NVFP4 [k | v] slice of the same buffer (W4A16 prompt GEMM)
};

pub const Weights = struct {
    gpa: std.mem.Allocator,
    config: c.Config,
    q_heads: usize = c.query_heads,
    kv_heads: usize = c.kv_heads,
    q_width: usize = c.q_width,
    kv_width: usize = c.kv_width,
    inter: usize = c.intermediate,
    embed_bf16: u64 = 0,
    embed_nvfp4: ?Nvfp4Embed = null,
    head: Proj = undefined,
    final_norm_scaled: u64 = 0, // f32 [hidden] = norm.weight * output_multiplier
    qk_norms: u64 = 0, // f32 [2 * head_dim]: [0..128] = qk_scale_factor, [128..256] = 1.0
    layers: []Layer = &.{},
    buffers: std.ArrayList(DeviceBuffer) = .empty,
    bytes: usize = 0,

    pub fn deinit(w: *Weights) void {
        for (w.buffers.items) |*b| b.free();
        w.buffers.deinit(w.gpa);
        w.gpa.free(w.layers);
        w.* = undefined;
    }

    fn alloc(w: *Weights, d: *const cuda.Driver, bytes: usize) !u64 {
        const b = try DeviceBuffer.alloc(d, @max(bytes, 256));
        errdefer {
            var x = b;
            x.free();
        }
        try w.buffers.append(w.gpa, b);
        w.bytes += @max(bytes, 256);
        return b.ptr;
    }

    fn upload(w: *Weights, d: *const cuda.Driver, bytes: []const u8) !u64 {
        const b = try DeviceBuffer.fromHost(d, bytes);
        errdefer {
            var x = b;
            x.free();
        }
        try w.buffers.append(w.gpa, b);
        w.bytes += bytes.len;
        return b.ptr;
    }
};

/// Largest non-lm_head projection staged during load: BF16 mlp_gate [19968, 6656] (~266 MB).
const stage_bytes: usize = c.intermediate * c.hidden * 2 + 4096;

fn scalar(ck: *core.checkpoint.Checkpoint, name: []const u8) !f32 {
    const t = try ck.get(name);
    if (t.dtype != .f32 or t.bytes.len != 4) return error.UnexpectedTensor;
    return @bitCast(std.mem.readInt(u32, t.bytes[0..4], .little));
}

const Ctx = struct {
    w: *Weights,
    d: *const cuda.Driver,
    s: cuda.Stream,
    k: *const kern.Kernels,
    ck: *core.checkpoint.Checkpoint,
    stage: DeviceBuffer,
    nvfp4: bool,

    fn bf16NormF32(x: *Ctx, name: []const u8, add_one: bool, mult: f32) !u64 {
        const t = try x.ck.expect(name, .bf16, &.{c.hidden});
        const out = try x.w.gpa.alloc(f32, c.hidden);
        defer x.w.gpa.free(out);
        for (out, 0..) |*o, i| {
            const v = bfr.value(std.mem.readInt(u16, t.bytes[2 * i ..][0..2], .little));
            o.* = (if (add_one) 1.0 + v else v) * mult;
        }
        return x.w.upload(x.d, std.mem.sliceAsBytes(out));
    }

    fn proj(x: *Ctx, name: []const u8, n: usize, k_in: usize, stg: *DeviceBuffer) !Proj {
        if (x.nvfp4) return x.projNvfp4Slice(name, n, k_in, 0, n, 0, k_in, stg, null);
        return x.projBf16Slice(name, n, k_in, 0, n, 0, k_in, stg);
    }

    fn projBf16Slice(x: *Ctx, name: []const u8, full_n: usize, full_k: usize, row0: usize, n_loc: usize, col0: usize, k_loc: usize, stg: *DeviceBuffer) !Proj {
        var buf: [256]u8 = undefined;
        const t = try x.ck.expect(try std.fmt.bufPrint(&buf, "{s}.weight", .{name}), .bf16, &.{ full_n, full_k });
        const bytes_len = n_loc * k_loc * 2;
        if (bytes_len > stg.len) return error.StageTooSmall;
        if (col0 == 0 and k_loc == full_k) {
            try stg.upload(0, t.bytes[row0 * full_k * 2 ..][0..bytes_len]);
        } else {
            const tmp = try x.w.gpa.alloc(u8, bytes_len);
            defer x.w.gpa.free(tmp);
            for (0..n_loc) |r| {
                const src = t.bytes[((row0 + r) * full_k + col0) * 2 ..][0 .. k_loc * 2];
                @memcpy(tmp[r * k_loc * 2 ..][0 .. k_loc * 2], src);
            }
            try stg.upload(0, tmp);
        }
        const out = try x.w.alloc(x.d, cuda.modelopt.padded(n_loc) * k_loc * 2);
        try x.k.pack.bf16Lane(x.s, stg.ptr, out, n_loc, k_loc);
        try x.s.synchronize();
        return .{ .bf16 = cuda.modelopt.bf16Weight(out, n_loc, k_loc) };
    }

    /// `into`: packed words and scale tiles written there (a group's shared buffer), else into fresh buffers.
    fn projNvfp4Slice(x: *Ctx, name: []const u8, full_n: usize, full_k: usize, row0: usize, n_loc: usize, col0: usize, k_loc: usize, stg: *DeviceBuffer, into: ?[2]u64) !Proj {
        var buf: [256]u8 = undefined;
        const codes = try x.ck.expect(try std.fmt.bufPrint(&buf, "{s}.weight", .{name}), .u8, &.{ full_n, full_k / 2 });
        const scales = try x.ck.expect(try std.fmt.bufPrint(&buf, "{s}.weight_scale", .{name}), .f8_e4m3, &.{ full_n, full_k / 16 });
        const g = try scalar(x.ck, try std.fmt.bufPrint(&buf, "{s}.weight_scale_2", .{name}));
        const codes_bytes = n_loc * (k_loc / 2);
        const scales_bytes = n_loc * (k_loc / 16);
        if (codes_bytes + scales_bytes > stg.len) return error.StageTooSmall;
        if (col0 == 0 and k_loc == full_k) {
            try stg.upload(0, codes.bytes[row0 * (full_k / 2) ..][0..codes_bytes]);
            try stg.upload(codes_bytes, scales.bytes[row0 * (full_k / 16) ..][0..scales_bytes]);
        } else {
            const c_tmp = try x.w.gpa.alloc(u8, codes_bytes);
            defer x.w.gpa.free(c_tmp);
            const s_tmp = try x.w.gpa.alloc(u8, scales_bytes);
            defer x.w.gpa.free(s_tmp);
            const full_cb = full_k / 2;
            const loc_cb = k_loc / 2;
            const c_off = col0 / 2;
            const full_sb = full_k / 16;
            const loc_sb = k_loc / 16;
            const s_off = col0 / 16;
            for (0..n_loc) |r| {
                @memcpy(c_tmp[r * loc_cb ..][0..loc_cb], codes.bytes[(row0 + r) * full_cb + c_off ..][0..loc_cb]);
                @memcpy(s_tmp[r * loc_sb ..][0..loc_sb], scales.bytes[(row0 + r) * full_sb + s_off ..][0..loc_sb]);
            }
            try stg.upload(0, c_tmp);
            try stg.upload(codes_bytes, s_tmp);
        }
        const words = if (into) |d| d[0] else try x.w.alloc(x.d, cuda.modelopt.padded(n_loc) * (k_loc / 2));
        const tiles = if (into) |d| d[1] else try x.w.alloc(x.d, cuda.modelopt.padded(n_loc) * (k_loc / 16));
        try x.k.pack.fp4LaneIn(x.s, stg.ptr, stg.ptr + codes_bytes, words, tiles, n_loc, k_loc, x.k.frag);
        try x.s.synchronize();
        var q = cuda.nvfp4.weight(words, tiles, g, n_loc, k_loc);
        // W4A4 projections (the MLP) carry their activation scale; W4A16 ones have none and keep act 0.
        const act_name = try std.fmt.bufPrint(&buf, "{s}.input_scale", .{name});
        if (x.ck.has(act_name)) q.act = try scalar(x.ck, act_name);
        return .{ .nvfp4 = q };
    }
};

/// Attention [q | gate | k | v] packed contiguously so [q | gate], [k | v], and full views share one buffer.
const AttnGroup = struct { q: Proj, k: Proj, v: Proj, gate: Proj, qkvg: ?Proj, qg: ?Proj, kv: ?Proj };

fn attnGroup(x: *Ctx, lp: []const u8) !AttnGroup {
    const widths = [4]usize{ c.q_width, c.q_width, c.kv_width, c.kv_width };
    const names = [4][]const u8{ "q_proj", "gate_proj", "k_proj", "v_proj" };
    var n: usize = 0;
    for (widths) |wd| {
        if (wd % 128 != 0) return error.UnexpectedTensor;
        n += wd;
    }
    const words = try x.w.alloc(x.d, n * (c.hidden / 2));
    const tiles = try x.w.alloc(x.d, n * (c.hidden / 16));
    var parts: [4]Proj = undefined;
    var row: usize = 0;
    var b: [256]u8 = undefined;
    for (widths, names, 0..) |wd, nm, i| {
        const name = try std.fmt.bufPrint(&b, "{s}self_attn.{s}", .{ lp, nm });
        parts[i] = try x.projNvfp4Slice(name, wd, c.hidden, 0, wd, 0, c.hidden, &x.stage, .{ words + row * (c.hidden / 2), tiles + row * (c.hidden / 16) });
        row += wd;
    }
    const g_qg = parts[0].nvfp4.scale;
    const qg_ok = parts[1].nvfp4.scale == g_qg;
    const g_kv = parts[2].nvfp4.scale;
    const kv_ok = parts[3].nvfp4.scale == g_kv;
    const shared = qg_ok and kv_ok and g_qg == g_kv;
    const qg_rows = 2 * c.q_width;
    const kv_rows = 2 * c.kv_width;
    return .{
        .q = parts[0],
        .gate = parts[1],
        .k = parts[2],
        .v = parts[3],
        .qkvg = if (shared) .{ .nvfp4 = cuda.nvfp4.weight(words, tiles, g_qg, n, c.hidden) } else null,
        .qg = if (qg_ok) .{ .nvfp4 = cuda.nvfp4.weight(words, tiles, g_qg, qg_rows, c.hidden) } else null,
        .kv = if (kv_ok) .{ .nvfp4 = cuda.nvfp4.weight(words + qg_rows * (c.hidden / 2), tiles + qg_rows * (c.hidden / 16), g_kv, kv_rows, c.hidden) } else null,
    };
}

/// Load one unsharded linear weight (ModelOpt NVFP4 if `<name>.weight_scale` exists, else BF16).
pub fn loadProj(
    gpa: std.mem.Allocator,
    d: *const cuda.Driver,
    s: cuda.Stream,
    k: *const kern.Kernels,
    ck: *core.checkpoint.Checkpoint,
    stage: *DeviceBuffer,
    name: []const u8,
    n: usize,
    k_in: usize,
    buffers: *std.ArrayList(DeviceBuffer),
    total_bytes: *usize,
) !Proj {
    return loadProjInto(gpa, d, s, k, ck, stage, name, n, k_in, buffers, total_bytes, null);
}

/// Like `loadProj`, optionally packing NVFP4 weights into caller-allocated `(words, tiles)` buffers.
pub fn loadProjInto(
    gpa: std.mem.Allocator,
    d: *const cuda.Driver,
    s: cuda.Stream,
    k: *const kern.Kernels,
    ck: *core.checkpoint.Checkpoint,
    stage: *DeviceBuffer,
    name: []const u8,
    n: usize,
    k_in: usize,
    buffers: *std.ArrayList(DeviceBuffer),
    total_bytes: *usize,
    into: ?[2]u64,
) !Proj {
    var w: Weights = .{ .gpa = gpa, .config = undefined, .buffers = buffers.*, .bytes = total_bytes.* };
    errdefer {
        buffers.* = w.buffers;
        total_bytes.* = w.bytes;
    }
    var sb: [160]u8 = undefined;
    const is_nvfp4 = ck.has(try std.fmt.bufPrint(&sb, "{s}.weight_scale", .{name}));
    var ctx: Ctx = .{ .w = &w, .d = d, .s = s, .k = k, .ck = ck, .stage = stage.*, .nvfp4 = is_nvfp4 };
    const out = if (is_nvfp4) try ctx.projNvfp4Slice(name, n, k_in, 0, n, 0, k_in, stage, into) else try ctx.projBf16Slice(name, n, k_in, 0, n, 0, k_in, stage);
    buffers.* = w.buffers;
    total_bytes.* = w.bytes;
    return out;
}

pub fn load(gpa: std.mem.Allocator, io: std.Io, d: *const cuda.Driver, s: cuda.Stream, k: *const kern.Kernels, dir: []const u8, max_layers: ?usize) !Weights {
    const cfg = try c.Config.read(gpa, io, dir);
    var w: Weights = .{
        .gpa = gpa,
        .config = cfg,
        .q_heads = c.query_heads,
        .kv_heads = c.kv_heads,
        .q_width = c.q_width,
        .kv_width = c.kv_width,
        .inter = c.intermediate,
    };
    errdefer w.deinit();
    var ck = try core.checkpoint.Checkpoint.openModel(gpa, io, dir);
    defer ck.close();

    const pre = if (cfg.text_prefix) "model.language_model." else "model.";
    const nvfp4 = cfg.scheme == .nvfp4;
    if (!@import("builtin").is_test) {
        if (nvfp4) {
            std.log.info("Muse Glimmer 1.5 NVFP4 on CUDA: W4A16 decode and attention, W4A4 prompt MLP gate|up on sm_12x (vision tower skipped)", .{});
        } else {
            std.log.info("Muse Glimmer 1.5 BF16 on CUDA (vision tower skipped)", .{});
        }
    }

    var stage = try DeviceBuffer.alloc(d, stage_bytes);
    defer stage.free();
    var x: Ctx = .{ .w = &w, .d = d, .s = s, .k = k, .ck = &ck, .stage = stage, .nvfp4 = nvfp4 };
    var b1: [256]u8 = undefined;

    // 1. Embeddings
    if (nvfp4) {
        const ec = try ck.expect(try std.fmt.bufPrint(&b1, "{s}embed_tokens.weight", .{pre}), .u8, &.{ c.vocab, c.hidden / 2 });
        const es = try ck.expect(try std.fmt.bufPrint(&b1, "{s}embed_tokens.weight_scale", .{pre}), .f8_e4m3, &.{ c.vocab, c.hidden / 16 });
        const s2 = try scalar(&ck, try std.fmt.bufPrint(&b1, "{s}embed_tokens.weight_scale_2", .{pre}));
        w.embed_nvfp4 = .{
            .codes = try w.upload(d, ec.bytes),
            .scales = try w.upload(d, es.bytes),
            .scale2 = s2,
        };
    } else {
        const eb = try ck.expect(try std.fmt.bufPrint(&b1, "{s}embed_tokens.weight", .{pre}), .bf16, &.{ c.vocab, c.hidden });
        w.embed_bf16 = try w.upload(d, eb.bytes);
    }

    // 2. lm_head (temporary staging buffer freed immediately after packing)
    {
        const head_stage_bytes: usize = if (nvfp4) c.vocab * (c.hidden / 2 + c.hidden / 16) + 4096 else c.vocab * c.hidden * 2 + 4096;
        var head_stage = try DeviceBuffer.alloc(d, head_stage_bytes);
        defer head_stage.free();
        w.head = try x.proj("lm_head", c.vocab, c.hidden, &head_stage);
    }

    // 3. Final norm (standard RMSNorm * output_multiplier) and QK norm scales [qk_scale_factor x 128, 1.0 x 128]
    w.final_norm_scaled = try x.bf16NormF32(try std.fmt.bufPrint(&b1, "{s}norm.weight", .{pre}), false, cfg.output_multiplier);
    var qkn: [2 * c.head_dim]f32 = undefined;
    @memset(qkn[0..c.head_dim], cfg.qk_scale_factor);
    @memset(qkn[c.head_dim..], 1.0);
    w.qk_norms = try w.upload(d, std.mem.sliceAsBytes(&qkn));

    // 4. Decoder layers
    const n = @min(max_layers orelse c.layers, c.layers);
    w.layers = try gpa.alloc(Layer, n);
    for (0..n) |i| {
        const lp = try std.fmt.bufPrint(&b1, "{s}layers.{d}.", .{ pre, i });
        var b2: [256]u8 = undefined;
        const att: ?AttnGroup = if (nvfp4) try attnGroup(&x, lp) else null;
        w.layers[i] = .{
            .sliding = !c.isFull(i),
            .input_norm = try x.bf16NormF32(try std.fmt.bufPrint(&b2, "{s}input_layernorm.weight", .{lp}), true, 1.0),
            .post_attn_norm = try x.bf16NormF32(try std.fmt.bufPrint(&b2, "{s}post_attention_layernorm.weight", .{lp}), true, 1.0),
            .pre_ffn_norm = try x.bf16NormF32(try std.fmt.bufPrint(&b2, "{s}pre_feedforward_layernorm.weight", .{lp}), true, 1.0),
            .post_ffn_norm = try x.bf16NormF32(try std.fmt.bufPrint(&b2, "{s}post_feedforward_layernorm.weight", .{lp}), true, 1.0),
            .q = if (att) |a| a.q else try x.proj(try std.fmt.bufPrint(&b2, "{s}self_attn.q_proj", .{lp}), c.q_width, c.hidden, &x.stage),
            .k = if (att) |a| a.k else try x.proj(try std.fmt.bufPrint(&b2, "{s}self_attn.k_proj", .{lp}), c.kv_width, c.hidden, &x.stage),
            .v = if (att) |a| a.v else try x.proj(try std.fmt.bufPrint(&b2, "{s}self_attn.v_proj", .{lp}), c.kv_width, c.hidden, &x.stage),
            .gate = if (att) |a| a.gate else try x.proj(try std.fmt.bufPrint(&b2, "{s}self_attn.gate_proj", .{lp}), c.q_width, c.hidden, &x.stage),
            .o = try x.proj(try std.fmt.bufPrint(&b2, "{s}self_attn.o_proj", .{lp}), c.hidden, c.q_width, &x.stage),
            .mlp_gate = try x.proj(try std.fmt.bufPrint(&b2, "{s}mlp.gate_proj", .{lp}), c.intermediate, c.hidden, &x.stage),
            .mlp_up = try x.proj(try std.fmt.bufPrint(&b2, "{s}mlp.up_proj", .{lp}), c.intermediate, c.hidden, &x.stage),
            .mlp_down = try x.proj(try std.fmt.bufPrint(&b2, "{s}mlp.down_proj", .{lp}), c.hidden, c.intermediate, &x.stage),
            .qkvg = if (att) |a| a.qkvg else null,
            .qg = if (att) |a| a.qg else null,
            .kv = if (att) |a| a.kv else null,
        };
    }
    return w;
}
