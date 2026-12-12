//! Qwen vision's native HIP launchers: BF16 rows and losslessly widened FP32 checkpoint weights.
const std = @import("std");
const hip = @import("hip");

pub const Error = hip.Error || error{VisionShape};
pub const max_rows = 16384;

pub const LinearTile = enum { small, mid, big };

/// Picks the gfx12 WMMA tile geometry to balance CU occupancy against arithmetic intensity.
pub fn linearTile(rows: usize, outputs: usize) LinearTile {
    if (rows <= 64) return .small;
    const big_blocks = ((rows + 127) / 128) * ((outputs + 127) / 128);
    return if (big_blocks < 192) .mid else .big;
}

pub const Kernels = struct {
    mod: hip.Module,
    linear_fn: hip.Function,
    linear_w12_small_fn: hip.Function,
    linear_w12_mid_fn: hip.Function,
    linear_w12_big_fn: hip.Function,
    embed_fn: hip.Function,
    layernorm_fn: hip.Function,
    qkv_fn: hip.Function,
    qkv72_fn: hip.Function,
    attention_fn: hip.Function,
    attention72_fn: hip.Function,
    attention72_w12_fn: hip.Function,
    gelu_fn: hip.Function,
    residual_fn: hip.Function,
    cast_fn: hip.Function,
    splice_fn: hip.Function,
    text_rope_fn: hip.Function,

    pub fn load(r: *const hip.Runtime, image: []const u8) !Kernels {
        var mod = try hip.Module.load(r, image);
        errdefer mod.unload();
        return .{
            .mod = mod,
            .linear_fn = try mod.function("tf_qvh_linear"),
            .linear_w12_small_fn = try mod.function("tf_qvh_linear_w12_small"),
            .linear_w12_mid_fn = try mod.function("tf_qvh_linear_w12_mid"),
            .linear_w12_big_fn = try mod.function("tf_qvh_linear_w12_big"),
            .embed_fn = try mod.function("tf_qvh_embed"),
            .layernorm_fn = try mod.function("tf_qvh_layernorm"),
            .qkv_fn = try mod.function("tf_qvh_qkv_rope"),
            .qkv72_fn = try mod.function("tf_qvh_qkv_rope72"),
            .attention_fn = try mod.function("tf_qvh_attention64"),
            .attention72_fn = try mod.function("tf_qvh_attention72"),
            .attention72_w12_fn = try mod.function("tf_qvh_attention72_w12"),
            .gelu_fn = try mod.function("tf_qvh_bias_gelu"),
            .residual_fn = try mod.function("tf_qvh_bias_residual"),
            .cast_fn = try mod.function("tf_qvh_bias_cast"),
            .splice_fn = try mod.function("tf_qvh_splice"),
            .text_rope_fn = try mod.function("tf_qvh_text_rope"),
        };
    }

    pub fn deinit(k: *Kernels) void {
        k.mod.unload();
    }

    /// FP32 out = BF16 x [rows, inputs] times FP32 w [outputs, inputs] transposed.
    pub fn linear(k: *const Kernels, s: hip.Stream, x: u64, w: u64, out: u64, rows: usize, outputs: usize, inputs: usize) Error!void {
        try shape(rows, outputs);
        if (inputs == 0 or inputs > 8192 or x == 0 or w == 0 or out == 0) return error.VisionShape;
        const is_wmma12 = if (hip.caps.Caps.of(hip.kernels.arch)) |c| c.matrix == .wmma12 else false;
        if (is_wmma12) {
            return switch (linearTile(rows, outputs)) {
                .small => go(k.linear_w12_small_fn, s, (outputs + 63) / 64, (rows + 15) / 16, 128, .{ x, w, out, int(rows), int(outputs), int(inputs) }),
                .mid => go(k.linear_w12_mid_fn, s, (outputs + 63) / 64, (rows + 63) / 64, 128, .{ x, w, out, int(rows), int(outputs), int(inputs) }),
                .big => go(k.linear_w12_big_fn, s, (outputs + 127) / 128, (rows + 127) / 128, 256, .{ x, w, out, int(rows), int(outputs), int(inputs) }),
            };
        }
        try go(k.linear_fn, s, outputs, rows, 32, .{ x, w, out, int(rows), int(outputs), int(inputs) });
    }

    pub fn embed(k: *const Kernels, s: hip.Stream, acc: u64, bias: u64, pos: u64, idx: u64, wts: u64, out: u64, rows: usize, width: usize) Error!void {
        try shape(rows, width);
        try go(k.embed_fn, s, rows, 1, 256, .{ acc, bias, pos, idx, wts, out, int(width) });
    }

    pub fn layernorm(k: *const Kernels, s: hip.Stream, x: u64, w: u64, b: u64, out: u64, rows: usize, width: usize, eps: f32) Error!void {
        try shape(rows, width);
        if (!std.math.isFinite(eps) or eps <= 0) return error.VisionShape;
        try go(k.layernorm_fn, s, rows, 1, 256, .{ x, w, b, out, int(width), eps });
    }

    /// Split biased projection rows and apply FP32 vision RoPE; outputs are [heads, rows, 64].
    pub fn qkv(k: *const Kernels, s: hip.Stream, acc: u64, bias: u64, hw: u64, inv: u64, q: u64, key: u64, v: u64, rows: usize, heads: usize) Error!void {
        if (heads == 0 or heads > 32) return error.VisionShape;
        try shape(rows, heads * 64);
        try go(k.qkv_fn, s, rows, heads, 64, .{ acc, bias, hw, inv, q, key, v, int(rows), int(heads) });
    }

    /// Split biased projection rows and apply FP32 vision RoPE for 72-wide heads; outputs are [heads, rows, 72].
    pub fn qkv72(k: *const Kernels, s: hip.Stream, acc: u64, bias: u64, hw: u64, inv: u64, q: u64, key: u64, v: u64, rows: usize, heads: usize) Error!void {
        if (heads == 0 or heads > 32) return error.VisionShape;
        try shape(rows, heads * 72);
        try go(k.qkv72_fn, s, rows, heads, 128, .{ acc, bias, hw, inv, q, key, v, int(rows), int(heads) });
    }

    /// One image's independent full attention; score and probability BF16 boundaries match the eager reference.
    pub fn attention(k: *const Kernels, s: hip.Stream, q: u64, key: u64, v: u64, out: u64, rows: usize, heads: usize, start: usize, count: usize) Error!void {
        if (heads == 0 or heads > 32 or count == 0 or start > rows or count > rows - start) return error.VisionShape;
        try shape(rows, heads * 64);
        try go(k.attention_fn, s, (count + 63) / 64, heads, 64, .{ q, key, v, out, int(rows), int(heads), int(start), int(count), @as(f32, 0.125) });
    }

    /// One image's independent full attention for 72-wide heads (scale = 1 / sqrt(72)).
    pub fn attention72(k: *const Kernels, s: hip.Stream, q: u64, key: u64, v: u64, out: u64, rows: usize, heads: usize, start: usize, count: usize) Error!void {
        if (heads == 0 or heads > 32 or count == 0 or start > rows or count > rows - start) return error.VisionShape;
        try shape(rows, heads * 72);
        const scale: f32 = 1.0 / @sqrt(@as(f32, 72.0));
        const is_wmma12 = if (hip.caps.Caps.of(hip.kernels.arch)) |c| c.matrix == .wmma12 else false;
        if (is_wmma12) {
            return go(k.attention72_w12_fn, s, (count + 63) / 64, heads, 128, .{ q, key, v, out, int(rows), int(heads), int(start), int(count), scale });
        }
        try go(k.attention72_fn, s, (count + 63) / 64, heads, 64, .{ q, key, v, out, int(rows), int(heads), int(start), int(count), scale });
    }

    /// Splices BF16 image features into `out` (repeated `copies` times per row) at placeholder positions.
    pub fn splice(k: *const Kernels, s: hip.Stream, features: u64, src: u64, out: u64, at: usize, n: usize, width: usize, rows: usize, copies: usize) Error!void {
        if (rows == 0 or at >= n or width == 0 or copies == 0) return;
        if (features == 0 or src == 0 or out == 0) return error.VisionShape;
        const gy = (width * copies + 255) / 256;
        try go(k.splice_fn, s, rows, gy, 256, .{ features, src, out, int(at), int(n), int(width), int(copies) });
    }

    pub fn gelu(k: *const Kernels, s: hip.Stream, acc: u64, bias: u64, out: u64, rows: usize, width: usize, tanh_form: bool) Error!void {
        try shape(rows, width);
        try go(k.gelu_fn, s, rows, 1, 256, .{ acc, bias, out, int(width), @as(c_int, @intFromBool(tanh_form)) });
    }

    pub fn residual(k: *const Kernels, s: hip.Stream, acc: u64, bias: u64, x: u64, rows: usize, width: usize) Error!void {
        try shape(rows, width);
        try go(k.residual_fn, s, rows, 1, 256, .{ acc, bias, x, int(width) });
    }

    pub fn cast(k: *const Kernels, s: hip.Stream, acc: u64, bias: u64, out: u64, rows: usize, width: usize) Error!void {
        try shape(rows, width);
        try go(k.cast_fn, s, rows, 1, 256, .{ acc, bias, out, int(width) });
    }

    /// Qwen's 64 rotated text channels use interleaved 11/11/10 axes and Torch's BF16 branch rounding.
    pub fn textRope(k: *const Kernels, s: hip.Stream, x: hip.ops.Tensor, out: hip.ops.Tensor, s_head: usize, s_row: usize, rows: usize, heads: usize, dim: usize, rotary: usize, positions3: u64, theta: f32) Error!void {
        if (x.ptr == 0 or out.ptr == 0 or heads == 0 or heads > 32 or
            x.kind != .bf16 or (out.kind != .bf16 and out.kind != .f32) or dim != 256 or rotary != 64 or
            s_row < dim or s_head < dim or positions3 == 0 or !std.math.isFinite(theta) or theta <= 0)
            return error.VisionShape;
        try shape(rows, heads * dim);
        try go(k.text_rope_fn, s, (rows * heads * dim + 255) / 256, 1, 256, .{
            x.ptr,                      @as(c_int, @backingInt(x.kind)), out.ptr,    @as(c_int, @backingInt(out.kind)),
            @as(i64, @intCast(s_head)), @as(i64, @intCast(s_row)),       int(rows),  int(heads),
            int(dim),                   int(rotary),                     positions3, theta,
        });
    }
};

fn shape(rows: usize, width: usize) Error!void {
    if (rows == 0 or rows > max_rows or width == 0 or width > 8192) return error.VisionShape;
}

fn int(v: usize) c_int {
    return @intCast(v);
}

fn go(f: hip.Function, s: hip.Stream, gx: usize, gy: usize, threads: u32, values: anytype) hip.Error!void {
    var args: hip.launch.Args = .{};
    inline for (values) |v| try args.add(v);
    try hip.launch.launch(f, .{ .grid = .{ .x = @intCast(gx), .y = @intCast(gy) }, .block = .{ .x = threads } }, s, &args);
}

test "Qwen HIP vision shape refusals happen before device use" {
    const k: Kernels = undefined;
    const s: hip.Stream = undefined;
    try std.testing.expectError(error.VisionShape, k.linear(s, 1, 2, 3, 0, 768, 1536));
    try std.testing.expectError(error.VisionShape, k.linear(s, 1, 2, 3, 1, 0, 1536));
    try std.testing.expectError(error.VisionShape, k.linear(s, 0, 2, 3, 1, 768, 1536));
    try std.testing.expectError(error.VisionShape, k.qkv(s, 1, 2, 3, 4, 5, 6, 7, 1, 0));
    try std.testing.expectError(error.VisionShape, k.qkv(s, 1, 2, 3, 4, 5, 6, 7, 1, std.math.maxInt(usize)));
    try std.testing.expectError(error.VisionShape, k.attention(s, 1, 2, 3, 4, 8, 12, 7, 2));
    try std.testing.expectError(error.VisionShape, k.textRope(s, .{ .ptr = 1, .kind = .bf16 }, .{ .ptr = 2, .kind = .bf16 }, 256, 256, 1, 1, 256, 64, 0, 10000));
    try std.testing.expectEqual(LinearTile.small, linearTile(4, 768));
    try std.testing.expectEqual(LinearTile.small, linearTile(64, 4608));
    try std.testing.expectEqual(LinearTile.mid, linearTile(256, 4304));
    try std.testing.expectEqual(LinearTile.mid, linearTile(1024, 1152));
    try std.testing.expectEqual(LinearTile.big, linearTile(1024, 3456));
    try std.testing.expectEqual(LinearTile.big, linearTile(1024, 4304));
    try std.testing.expectEqual(LinearTile.big, linearTile(4096, 1152));
}
