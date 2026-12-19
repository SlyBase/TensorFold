//! Muse Glimmer 1.5's per-image tower plan (window order, position taps, 2-D rotary, merge gather) and the
//! checkpoint's vision weight decoders (MXFP8, W4A16 NVFP4) to bf16, backend-neutral and host-only.
const std = @import("std");
const VisionConfig = @import("vision_config.zig").VisionConfig;

const Allocator = std.mem.Allocator;

pub const Span = struct { start: u32, len: u32 };

/// One image's host tables, every row in window order (transformers' get_vision_window_index).
pub const Plan = struct {
    gh: u32,
    gw: u32,
    /// Window-ordered row -> raster patch.
    perm: []u32,
    /// Each window's rows, in order; together they cover every row once.
    windows: []Span,
    /// grid_sample's four taps a row (h0 w0, h0 w1, h1 w0, h1 w1) into the position table, and their weights.
    tap_idx: []i32,
    tap_w: []f32,
    /// The rotary's bf16 cos and sin [rows, head_dim / 2]: the column's angles, then the row's.
    cos: []u16,
    sin: []u16,
    /// Merged row o's four window-ordered sources, src[4 o + q], q = 2 dy + dx.
    merge_src: []u32,

    pub fn rows(p: *const Plan) u32 {
        return p.gh * p.gw;
    }

    pub fn tokens(p: *const Plan) u32 {
        return p.rows() / 4;
    }

    pub fn init(a: Allocator, c: *const VisionConfig, gh: u32, gw: u32) !Plan {
        if (gh == 0 or gw == 0 or gh % c.merge_size != 0 or gw % c.merge_size != 0 or c.merge_size != 2) return error.InvalidVisionGrid;
        if (c.pos_emb_height != c.pos_emb_width) return error.InvalidVisionGrid;
        const n: usize = @as(usize, gh) * gw;
        const half: usize = c.headDim() / 2;
        if (half % 2 != 0) return error.InvalidVisionGrid;
        var p: Plan = .{ .gh = gh, .gw = gw, .perm = &.{}, .windows = &.{}, .tap_idx = &.{}, .tap_w = &.{}, .cos = &.{}, .sin = &.{}, .merge_src = &.{} };
        errdefer p.deinit(a);
        p.perm = try a.alloc(u32, n);
        const inv = try a.alloc(u32, n);
        defer a.free(inv);
        const win = c.pos_emb_height; // window_size / patch_size: 448 / 14
        const n_win = ((gh + win - 1) / win) * ((gw + win - 1) / win);
        p.windows = try a.alloc(Span, n_win);
        var at: u32 = 0;
        var wi: usize = 0;
        var wr: u32 = 0;
        while (wr < gh) : (wr += win) {
            var wc: u32 = 0;
            while (wc < gw) : (wc += win) {
                const start = at;
                for (wr..@min(wr + win, gh)) |r| for (wc..@min(wc + win, gw)) |col| {
                    const orig: u32 = @intCast(r * gw + col);
                    p.perm[at] = orig;
                    inv[orig] = at;
                    at += 1;
                };
                p.windows[wi] = .{ .start = start, .len = at - start };
                wi += 1;
            }
        }

        p.tap_idx = try a.alloc(i32, n * 4);
        p.tap_w = try a.alloc(f32, n * 4);
        p.cos = try a.alloc(u16, n * half);
        p.sin = try a.alloc(u16, n * half);
        const side = c.pos_emb_height;
        const quarter = half / 2;
        var inv_freq: [64]f32 = undefined;
        if (quarter > inv_freq.len) return error.InvalidVisionGrid;
        for (0..quarter) |j| {
            const e: f32 = @as(f32, @floatFromInt(2 * j)) / @as(f32, @floatFromInt(half));
            inv_freq[j] = 1.0 / std.math.pow(f32, c.rope_theta, e);
        }
        for (p.perm, 0..) |orig, r| {
            const row = orig / gw;
            const col = orig % gw;
            const h = axisTaps(row, gh, side);
            const w = axisTaps(col, gw, side);
            for (0..2) |i| for (0..2) |j| {
                p.tap_idx[r * 4 + i * 2 + j] = @intCast(h.tap[i] * side + w.tap[j]);
                p.tap_w[r * 4 + i * 2 + j] = h.w[i] * w.w[j];
            };
            // transformers: positions (h, w) flipped to (w, h), plus one; cos = [f(w), f(h)] twice over the head
            const pos = [2]f32{ @floatFromInt(col + 1), @floatFromInt(row + 1) };
            for (0..2) |axis| for (0..quarter) |j| {
                const angle = pos[axis] * inv_freq[j];
                p.cos[r * half + axis * quarter + j] = bf16Bits(@cos(angle));
                p.sin[r * half + axis * quarter + j] = bf16Bits(@sin(angle));
            };
        }

        p.merge_src = try a.alloc(u32, n);
        const ow = gw / 2;
        for (0..n / 4) |o| {
            const by = o / ow;
            const bx = o % ow;
            for (0..4) |q| {
                const raster = (2 * by + q / 2) * gw + 2 * bx + q % 2;
                p.merge_src[o * 4 + q] = inv[raster];
            }
        }
        return p;
    }

    pub fn deinit(p: *Plan, a: Allocator) void {
        a.free(p.perm);
        a.free(p.windows);
        a.free(p.tap_idx);
        a.free(p.tap_w);
        a.free(p.cos);
        a.free(p.sin);
        a.free(p.merge_src);
        p.* = undefined;
    }
};

const Taps = struct { tap: [2]u32, w: [2]f32 };

/// transformers' _interpolation_axis_taps_weights: bilinear, align_corners=False, zero padding, all in fp32.
fn axisTaps(index: u32, size: u32, side: u32) Taps {
    const src = (@as(f32, @floatFromInt(index)) + 0.5) * @as(f32, @floatFromInt(side)) / @as(f32, @floatFromInt(size)) - 0.5;
    const fl = @floor(src);
    var out: Taps = undefined;
    for (0..2) |o| {
        const raw: i64 = @as(i64, @intFromFloat(fl)) + @as(i64, @intCast(o));
        const dist = @abs(src - fl - @as(f32, @floatFromInt(o)));
        const inside = raw >= 0 and raw <= side - 1;
        out.tap[o] = @intCast(std.math.clamp(raw, 0, @as(i64, side) - 1));
        out.w[o] = if (inside) @max(1.0 - dist, 0.0) else 0.0;
    }
    return out;
}

/// fp32 to bf16 bits, nearest with ties to even (NaN kept).
pub fn bf16Bits(v: f32) u16 {
    const u: u32 = @bitCast(v);
    if (std.math.isNan(v)) return @truncate((u >> 16) | 0x40);
    return @truncate((u +% 0x7fff +% ((u >> 16) & 1)) >> 16);
}

/// OCP e4m3fn (no infinities, S.1111.111 NaN).
pub fn e4m3(b: u8) f32 {
    const e: u32 = (b >> 3) & 0xf;
    const m: f32 = @floatFromInt(b & 7);
    const mag: f32 = if (e == 0xf and (b & 7) == 7)
        std.math.nan(f32)
    else if (e == 0)
        m * 0x1p-9
    else
        std.math.ldexp(1.0 + m / 8.0, @as(i32, @intCast(e)) - 7);
    return if (b & 0x80 != 0) -mag else mag;
}

/// OCP e8m0 scale: 2^(s - 127), 0xff NaN.
pub fn e8m0(s: u8) f32 {
    if (s == 0xff) return std.math.nan(f32);
    return std.math.ldexp(@as(f32, 1.0), @as(i32, s) - 127);
}

const e2m1_lut = [16]f32{ 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0 };

/// MXFP8 [out, in]: e4m3 codes times one e8m0 scale per 32 inputs, to bf16 (exact: 3 mantissa bits in 8).
pub fn mxfp8(out: []u16, codes: []const u8, scales: []const u8, rows: usize, cols: usize) !void {
    if (cols % 32 != 0 or codes.len != rows * cols or scales.len != rows * cols / 32 or out.len != rows * cols) return error.InvalidShape;
    for (0..rows) |r| for (0..cols) |c| {
        const i = r * cols + c;
        out[i] = bf16Bits(e4m3(codes[i]) * e8m0(scales[r * (cols / 32) + c / 32]));
    };
}

/// W4A16 NVFP4 [out, in]: e2m1 pairs (low nibble first), one e4m3 scale per 16 inputs times the fp32 scale_2.
pub fn nvfp4(out: []u16, packed_codes: []const u8, scales: []const u8, scale2: f32, rows: usize, cols: usize) !void {
    if (cols % 16 != 0 or packed_codes.len != rows * cols / 2 or scales.len != rows * cols / 16 or out.len != rows * cols) return error.InvalidShape;
    for (0..rows) |r| for (0..cols / 16) |g| {
        const sc = e4m3(scales[r * (cols / 16) + g]) * scale2;
        for (0..8) |j| {
            const b = packed_codes[(r * cols + g * 16) / 2 + j];
            const i = r * cols + g * 16 + 2 * j;
            out[i] = bf16Bits(e2m1_lut[b & 0xf] * sc);
            out[i + 1] = bf16Bits(e2m1_lut[b >> 4] * sc);
        }
    };
}

test "window order covers each patch once, 32 x 32 windows in raster order, merge blocks stay in a window" {
    const a = std.testing.allocator;
    const c: VisionConfig = .{};
    var p = try Plan.init(a, &c, 66, 34);
    defer p.deinit(a);
    try std.testing.expectEqual(@as(usize, 3 * 2), p.windows.len);
    try std.testing.expectEqual(Span{ .start = 0, .len = 32 * 32 }, p.windows[0]);
    try std.testing.expectEqual(Span{ .start = 32 * 32, .len = 32 * 2 }, p.windows[1]);
    try std.testing.expectEqual(@as(u32, 66 * 34), p.windows[5].start + p.windows[5].len);
    try std.testing.expectEqual(@as(u32, 34), p.perm[32]); // window 0's second row: raster (1, 0)
    var seen = try a.alloc(bool, p.rows());
    defer a.free(seen);
    @memset(seen, false);
    for (p.perm) |o| {
        try std.testing.expect(!seen[o]);
        seen[o] = true;
    }
    for (0..p.tokens()) |o| {
        const want_raster = (2 * (o / 17)) * 34 + 2 * (o % 17);
        try std.testing.expectEqual(@as(u32, @intCast(want_raster)), p.perm[p.merge_src[o * 4]]);
        try std.testing.expectEqual(@as(u32, @intCast(want_raster + 34 + 1)), p.perm[p.merge_src[o * 4 + 3]]);
    }
}

test "position taps: a 32 x 32 grid takes the table's own rows, weight one" {
    const a = std.testing.allocator;
    const c: VisionConfig = .{};
    var p = try Plan.init(a, &c, 32, 32);
    defer p.deinit(a);
    for (p.perm, 0..) |orig, r| {
        var sum: f32 = 0;
        for (0..4) |t| {
            sum += p.tap_w[r * 4 + t];
            if (p.tap_w[r * 4 + t] == 1.0) try std.testing.expectEqual(@as(i32, @intCast(orig)), p.tap_idx[r * 4 + t]);
        }
        try std.testing.expectEqual(@as(f32, 1.0), sum);
    }
}

test "rotary angles: row (0, 0) is position (1, 1), the column's quarter first" {
    const a = std.testing.allocator;
    const c: VisionConfig = .{};
    var p = try Plan.init(a, &c, 2, 4);
    defer p.deinit(a);
    // window order of a 2 x 4 grid is raster; row 1 is (h 0, w 1): column position 2, row position 1
    try std.testing.expectEqual(bf16Bits(@cos(@as(f32, 2.0))), p.cos[48]);
    try std.testing.expectEqual(bf16Bits(@cos(@as(f32, 1.0))), p.cos[48 + 24]);
}

test "decoders: e4m3, e8m0, e2m1 values and the nibble order" {
    try std.testing.expectEqual(@as(f32, 448.0), e4m3(0x7e));
    try std.testing.expect(std.math.isNan(e4m3(0x7f)));
    try std.testing.expectEqual(@as(f32, 0x1p-9), e4m3(0x01));
    try std.testing.expectEqual(@as(f32, -1.0), e4m3(0xb8));
    try std.testing.expectEqual(@as(f32, 1.0), e8m0(127));
    var out: [32]u16 = undefined;
    var codes: [16]u8 = @splat(0);
    codes[0] = 0x72; // element 0: 1.0, element 1: 6.0
    const scales = [2]u8{ 0x38, 0x38 }; // 1.0
    try nvfp4(&out, &codes, &scales, 2.0, 1, 32);
    try std.testing.expectEqual(bf16Bits(2.0), out[0]);
    try std.testing.expectEqual(bf16Bits(12.0), out[1]);
    var m: [32]u16 = undefined;
    var mc: [32]u8 = @splat(0x38);
    const ms = [1]u8{128};
    try mxfp8(&m, &mc, &ms, 1, 32);
    try std.testing.expectEqual(bf16Bits(2.0), m[31]);
    try std.testing.expectError(error.InvalidShape, mxfp8(&m, &mc, &ms, 1, 16));
}
