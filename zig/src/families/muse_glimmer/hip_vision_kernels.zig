//! muse_glimmer/vision.hip's launchers for the HIP image tower, shapes refused before device use.
const std = @import("std");
const hip = @import("hip");
const Linear = @import("hip_vision.zig").Linear;

/// muse_glimmer/vision.hip's launches.
pub const Kernels = struct {
    mod: hip.Module,
    cast_fn: hip.Function,
    pos_add_fn: hip.Function,
    norm_from_f32_fn: hip.Function,
    norm_to_f32_fn: hip.Function,
    qkv_rope_fn: hip.Function,
    residual_fn: hip.Function,
    bias_gelu_fn: hip.Function,
    gelu_fn: hip.Function,
    merge_fn: hip.Function,
    rms_fn: hip.Function,
    mxfp8_fn: hip.Function,
    nvfp4_fn: hip.Function,
    attention_fn: hip.Function,

    const threads = 256;
    /// The LayerNorm rows' widest: 256 threads of 8.
    pub const norm_most = 8 * threads;
    /// The attention's head width and query rows a block.
    pub const head_dim = 96;
    pub const attention_rows = 128;
    const stride_blocks = 4096;

    pub fn load(r: *const hip.Runtime) !Kernels {
        const image = hip.kernels.images[@backingInt(hip.kernels.Group.muse_glimmer_vision)];
        if (image.len == 0) return error.BuiltWithoutKernels;
        var mod = try hip.Module.load(r, image);
        errdefer mod.unload();
        return .{
            .mod = mod,
            .cast_fn = try mod.function("tf_mgv_cast"),
            .pos_add_fn = try mod.function("tf_mgv_pos_add"),
            .norm_from_f32_fn = try mod.function("tf_mgv_layer_norm_f32"),
            .norm_to_f32_fn = try mod.function("tf_mgv_layer_norm_to_f32"),
            .qkv_rope_fn = try mod.function("tf_mgv_qkv_rope"),
            .residual_fn = try mod.function("tf_mgv_residual"),
            .bias_gelu_fn = try mod.function("tf_mgv_bias_gelu"),
            .gelu_fn = try mod.function("tf_mgv_gelu"),
            .merge_fn = try mod.function("tf_mgv_merge"),
            .rms_fn = try mod.function("tf_mgv_rms"),
            .mxfp8_fn = try mod.function("tf_mgv_mxfp8"),
            .nvfp4_fn = try mod.function("tf_mgv_nvfp4"),
            .attention_fn = try mod.function("tf_mgv_attention96"),
        };
    }

    pub fn unload(k: *Kernels) void {
        k.mod.unload();
    }

    fn strided(n: usize) usize {
        return @max(1, @min(stride_blocks, (n + threads - 1) / threads));
    }

    /// y [n] bf16 = x [n] f32.
    pub fn cast(k: *const Kernels, s: hip.Stream, x: u64, y: u64, n: usize) !void {
        if (n == 0) return;
        try go(k.cast_fn, s, .{ .x = @intCast(strided(n)) }, .{ x, y, @as(i64, @intCast(n)) });
    }

    /// o [rows, d] = bf16(x + bf16(sum of the four taps idx/w [rows, 4] into table [*, d])); x may be o.
    pub fn posAdd(k: *const Kernels, s: hip.Stream, x: u64, table: u64, idx: u64, w: u64, o: u64, rows: usize, d: usize) !void {
        if (rows == 0) return;
        try go(k.pos_add_fn, s, .{ .x = @intCast(rows), .y = @intCast(cdiv(d, threads)) }, .{ x, table, idx, w, o, int(d) });
    }

    /// y [rows, d] = LayerNorm(x) w + b: x fp32 and y bf16 (`to_f32` false), or x bf16 and y fp32 (true).
    pub fn layerNorm(k: *const Kernels, s: hip.Stream, x: u64, w: u64, b: u64, y: u64, rows: usize, d: usize, eps: f32, to_f32: bool) !void {
        if (rows == 0) return;
        if (d == 0 or d > norm_most) return error.VisionShape;
        try go(if (to_f32) k.norm_to_f32_fn else k.norm_from_f32_fn, s, .{ .x = @intCast(rows) }, .{ x, w, b, y, int(d), eps });
    }

    /// qkv [rows, 3 heads dim] = bf16(acc + b), q and k heads rotated by bf16 cos and sin [rows, dim / 2].
    pub fn qkvRope(k: *const Kernels, s: hip.Stream, acc: u64, b: u64, cs: u64, sn: u64, qkv: u64, rows: usize, heads: usize, dim: usize) !void {
        if (rows == 0) return;
        if (dim % 2 != 0) return error.VisionShape;
        try go(k.qkv_rope_fn, s, .{ .x = @intCast(rows) }, .{ acc, b, cs, sn, qkv, int(heads), int(dim) });
    }

    /// h [rows, n] fp32 += acc [rows, n] fp32 + b [n] bf16.
    pub fn residual(k: *const Kernels, s: hip.Stream, h: u64, acc: u64, b: u64, rows: usize, n: usize) !void {
        if (rows == 0) return;
        try go(k.residual_fn, s, .{ .x = @intCast(rows), .y = @intCast(cdiv(n, threads)) }, .{ h, acc, b, int(n) });
    }

    /// y [rows, n] = bf16(gelu(bf16(acc + b))).
    pub fn biasGelu(k: *const Kernels, s: hip.Stream, acc: u64, b: u64, y: u64, rows: usize, n: usize) !void {
        if (rows == 0) return;
        try go(k.bias_gelu_fn, s, .{ .x = @intCast(rows), .y = @intCast(cdiv(n, threads)) }, .{ acc, b, y, int(n) });
    }

    /// y [n] = bf16(gelu(y)) in place.
    pub fn gelu(k: *const Kernels, s: hip.Stream, y: u64, n: usize) !void {
        if (n == 0) return;
        try go(k.gelu_fn, s, .{ .x = @intCast(strided(n)) }, .{ y, @as(i64, @intCast(n)) });
    }

    /// y [rows, 4 c] = the 2 x 2 merge's channel-major fold of x's rows src [4 rows].
    pub fn merge(k: *const Kernels, s: hip.Stream, x: u64, src: u64, y: u64, rows: usize, c: usize) !void {
        if (rows == 0) return;
        try go(k.merge_fn, s, .{ .x = @intCast(rows) }, .{ x, src, y, int(c) });
    }

    /// y [rows, d] = weightless RMSNorm of x.
    pub fn rms(k: *const Kernels, s: hip.Stream, x: u64, y: u64, rows: usize, d: usize, eps: f32) !void {
        if (rows == 0) return;
        try go(k.rms_fn, s, .{ .x = @intCast(rows) }, .{ x, y, int(d), eps });
    }

    /// `l` decoded to bf16 [rows, cols] at `out`; a bf16 projection is refused (it needs no decode).
    pub fn decode(k: *const Kernels, s: hip.Stream, l: Linear, out: u64) !void {
        const n = l.rows * l.cols;
        switch (l.kind) {
            .bf16 => return error.VisionShape,
            .mxfp8 => {
                if (l.cols % 32 != 0) return error.VisionShape;
                try go(k.mxfp8_fn, s, .{ .x = @intCast(strided(n)) }, .{ l.data, l.scales, out, @as(i64, @intCast(l.rows)), int(l.cols) });
            },
            .nvfp4 => {
                if (l.cols % 16 != 0) return error.VisionShape;
                try go(k.nvfp4_fn, s, .{ .x = @intCast(strided(n / 2)) }, .{ l.data, l.scales, l.scale2, out, @as(i64, @intCast(l.rows)), int(l.cols) });
            },
        }
    }

    /// out [rows, heads 96] = softmax(q k^T scale) v within each (start, len) span of qkv [rows, 3 heads 96].
    pub fn attention(k: *const Kernels, s: hip.Stream, qkv: u64, spans: u64, count: usize, longest: usize, out: u64, heads: usize, scale: f32) !void {
        if (count == 0 or longest == 0) return;
        if (heads == 0 or heads > 65535 or count > 65535) return error.VisionShape;
        try go(k.attention_fn, s, .{ .x = @intCast(cdiv(longest, attention_rows)), .y = @intCast(heads), .z = @intCast(count) }, .{ qkv, spans, out, int(heads), scale });
    }
};

fn cdiv(a: usize, b: usize) usize {
    return (a + b - 1) / b;
}

fn int(v: usize) c_int {
    return @intCast(v);
}

fn go(f: hip.Function, s: hip.Stream, grid: hip.launch.Dim3, values: anytype) !void {
    var args: hip.launch.Args = .{};
    inline for (values) |v| try args.add(v);
    try hip.launch.launch(f, .{ .grid = grid, .block = .{ .x = Kernels.threads } }, s, &args);
}

test "Kernels: shapes refused before device use" {
    const k: Kernels = undefined;
    const s: hip.Stream = undefined;
    try std.testing.expectError(error.VisionShape, k.layerNorm(s, 1, 2, 3, 4, 1, 2049, 1e-5, false));
    try std.testing.expectError(error.VisionShape, k.qkvRope(s, 1, 2, 3, 4, 5, 1, 16, 95));
    try std.testing.expectError(error.VisionShape, k.decode(s, .{ .kind = .bf16, .data = 1, .rows = 1, .cols = 32 }, 2));
    try std.testing.expectError(error.VisionShape, k.decode(s, .{ .kind = .mxfp8, .data = 1, .rows = 1, .cols = 48 }, 2));
    try std.testing.expectError(error.VisionShape, k.attention(s, 1, 2, 70000, 16, 3, 16, 0.1));
}
