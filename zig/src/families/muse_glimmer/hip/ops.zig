//! Muse Glimmer 1.5's HIP text kernels (kernels/hip/muse_glimmer/text.hip) and their launches.
const std = @import("std");
const hip = @import("hip");
const kernels = @import("muse_glimmer_kernels");

const Function = hip.Function;
const Stream = hip.Stream;

pub const threads: u32 = 256;
pub const head_dim: usize = 128;
pub const q_heads: usize = 32;
pub const kv_heads: usize = 2;
/// One cache position: K then V, both key heads, bf16.
pub const slot_bytes: usize = 2 * kv_heads * head_dim * 2;
/// A split's partial: o[128], m, l (f32).
pub const part_floats: usize = head_dim + 2;
/// Rows a product kernel takes in one launch.
pub const most_rows: usize = 8;

/// One NVFP4 projection on the device: codes (n, k / 2), E4M3 scales (n, k / 16), the global scale.
pub const Proj = struct {
    codes: u64,
    scales: u64,
    global: f32,
    n: usize,
    k: usize,

    pub fn groups(p: Proj) usize {
        return p.n * (p.k / 16);
    }
};

/// One attention layer's cache: `cap` positions a stream (a ring when `window` > 0) at `layer` bytes into its buffer.
pub const Layer = struct { offset: usize, cap: usize, window: usize };

pub const Ops = struct {
    module: hip.Module,
    embed_norm: Function,
    rms_fn: Function,
    post_add: Function,
    rows: [most_rows]Function,
    dequant_fn: Function,
    qk_fn: Function,
    attend_fn: Function,
    combine: Function,
    swiglu_fn: Function,
    softcap_fn: Function,

    pub fn load(r: *hip.Runtime, device: c_int) !Ops {
        var buf: [64]u8 = undefined;
        const full = try hip.Device.archName(r, device, &buf);
        const arch = full[0 .. std.mem.indexOfScalar(u8, full, ':') orelse full.len];
        var module = try hip.Module.loadForArchitecture(r, &.{.{ .arch = kernels.arch, .bytes = kernels.bytes[0..] }}, arch);
        errdefer module.unload();
        var rows: [most_rows]Function = undefined;
        inline for (0..most_rows) |i| rows[i] = try module.function(std.fmt.comptimePrint("tf_mg_nvfp4_rows{d}", .{i + 1}));
        return .{
            .module = module,
            .embed_norm = try module.function("tf_mg_embed_norm"),
            .rms_fn = try module.function("tf_mg_rms"),
            .post_add = try module.function("tf_mg_post_add_rms"),
            .rows = rows,
            .dequant_fn = try module.function("tf_mg_nvfp4_dequant"),
            .qk_fn = try module.function("tf_mg_qk"),
            .attend_fn = try module.function("tf_mg_attend"),
            .combine = try module.function("tf_mg_combine_gate"),
            .swiglu_fn = try module.function("tf_mg_swiglu"),
            .softcap_fn = try module.function("tf_mg_softcap"),
        };
    }

    pub fn unload(o: *Ops) void {
        o.module.unload();
        o.* = undefined;
    }

    fn go(f: Function, s: Stream, grid: hip.launch.Dim3, block: u32, args: anytype) !void {
        var a: hip.launch.Args = .{};
        inline for (args) |v| try a.add(v);
        try hip.launch.launch(f, .{ .grid = grid, .block = .{ .x = block } }, s, &a);
    }

    fn count(n: usize) !u32 {
        const blocks = (n + threads - 1) / threads;
        if (blocks == 0 or blocks > std.math.maxInt(u32)) return error.Invalid;
        return @intCast(blocks);
    }

    /// h = rmsnorm(embed(ids)) without a weight; the embedding is NVFP4 like the projections.
    pub fn embedNorm(o: *const Ops, s: Stream, ids: u64, table: Proj, h: u64, rows: usize, eps: f32) !void {
        try go(o.embed_norm, s, .{ .x = @intCast(rows) }, threads, .{ ids, table.codes, table.scales, table.global, h, @as(c_int, @intCast(table.k)), eps });
    }

    /// out = rmsnorm(x) * w (w 0: weight-less), each of `rows` rows of `n`.
    pub fn rms(o: *const Ops, s: Stream, x: u64, w: u64, out: u64, rows: usize, n: usize, eps: f32) !void {
        try go(o.rms_fn, s, .{ .x = @intCast(rows) }, threads, .{ x, w, out, @as(c_int, @intCast(n)), eps });
    }

    /// h += rmsnorm(o) * pw; x = rmsnorm(h) * nw.
    pub fn postAddRms(o: *const Ops, s: Stream, out: u64, h: u64, pw: u64, peps: f32, nw: u64, neps: f32, x: u64, rows: usize, n: usize) !void {
        try go(o.post_add, s, .{ .x = @intCast(rows) }, threads, .{ out, h, pw, peps, nw, neps, x, @as(c_int, @intCast(n)) });
    }

    /// out (rows, ldo) bf16 = x (rows, k) times the NVFP4 weight, `most_rows` rows a launch.
    pub fn product(o: *const Ops, s: Stream, x: u64, w: Proj, out: u64, rows: usize, ldo: usize) !void {
        if (w.k % 16 != 0 or rows == 0) return error.Invalid;
        const blocks: u32 = @intCast((w.n + 7) / 8);
        var at: usize = 0;
        while (at < rows) {
            const n = @min(most_rows, rows - at);
            try go(o.rows[n - 1], s, .{ .x = blocks }, threads, .{ x + at * w.k * 2, w.codes, w.scales, w.global, out + at * ldo * 2, @as(c_int, @intCast(w.n)), @as(c_int, @intCast(w.k)), @as(c_int, @intCast(ldo)) });
            at += n;
        }
    }

    /// The weight as BF16 level x scale (n, k) into `out`; the global scale is the product's alpha.
    pub fn dequant(o: *const Ops, s: Stream, w: Proj, out: u64) !void {
        const g = w.groups();
        try go(o.dequant_fn, s, .{ .x = try count(g) }, threads, .{ w.codes, w.scales, out, @as(i64, @intCast(g)) });
    }

    /// Per-head QK norms, RoPE where `inv` is set, the K/V slot writes and the normed q into `q_out`.
    pub fn qk(o: *const Ops, s: Stream, q: u64, k: u64, v: u64, pos: u64, base: u64, l: Layer, inv: u64, qk_scale: f32, eps: f32, q_out: u64, rows: usize) !void {
        try go(o.qk_fn, s, .{ .x = @intCast(rows), .y = q_heads + kv_heads }, head_dim, .{ q, k, v, pos, base, @as(i64, @intCast(l.offset)), @as(c_int, @intCast(l.cap)), inv, qk_scale, eps, q_out });
    }

    /// Split attention of every row over its stream's cache, `span` keys a split, into the partials.
    pub fn attend(o: *const Ops, s: Stream, q: u64, pos: u64, base: u64, l: Layer, splits: usize, span: usize, scale: f32, part: u64, rows: usize) !void {
        try go(o.attend_fn, s, .{ .x = @intCast(splits), .y = kv_heads, .z = @intCast(rows) }, threads, .{ q, pos, base, @as(i64, @intCast(l.offset)), @as(c_int, @intCast(l.cap)), @as(c_int, @intCast(l.window)), @as(c_int, @intCast(span)), scale, part });
    }

    /// The partials merged, times sigmoid(gate): o_proj's bf16 input.
    pub fn combineGate(o: *const Ops, s: Stream, part: u64, splits: usize, gate: u64, out: u64, rows: usize) !void {
        try go(o.combine, s, .{ .x = @intCast(rows), .y = q_heads }, head_dim, .{ part, @as(c_int, @intCast(splits)), gate, out });
    }

    pub fn swiglu(o: *const Ops, s: Stream, gate: u64, up: u64, out: u64, n: usize) !void {
        try go(o.swiglu_fn, s, .{ .x = try count(n) }, threads, .{ gate, up, out, @as(i64, @intCast(n)) });
    }

    pub fn softcap(o: *const Ops, s: Stream, x: u64, n: usize, cap: f32) !void {
        try go(o.softcap_fn, s, .{ .x = try count(n) }, threads, .{ x, @as(i64, @intCast(n)), cap });
    }
};

/// Splits and keys a split for rows whose longest span is `span`, with at most `room` partial bytes.
pub fn splitPlan(span: usize, rows: usize, room: usize) struct { splits: usize, keys: usize } {
    const least: usize = 256;
    const most_splits = @max(1, room / (rows * q_heads * part_floats * 4));
    var keys = @max(least, (span + most_splits - 1) / most_splits);
    keys = (keys + 63) / 64 * 64;
    return .{ .splits = @max(1, (span + keys - 1) / keys), .keys = keys };
}

test "muse_glimmer hip: split plans cover the span within the partial room" {
    const a = splitPlan(2048, 1, 64 << 20);
    try std.testing.expectEqual(@as(usize, 8), a.splits);
    try std.testing.expectEqual(@as(usize, 256), a.keys);
    const b = splitPlan(131072, 2048, 256 << 20);
    try std.testing.expect(b.splits * b.keys >= 131072);
    try std.testing.expect(2048 * q_heads * part_floats * 4 * b.splits <= 256 << 20);
    const c = splitPlan(1, 32, 1 << 20);
    try std.testing.expectEqual(@as(usize, 1), c.splits);
}
