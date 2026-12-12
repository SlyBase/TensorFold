//! DFlash2's taps on Flash Next's HIP forward: after tapped layer L, layer L+1's attention input into a stream's ring.
const std = @import("std");
const hip = @import("hip");
const lanes = @import("lanes");
const model = @import("model.zig");
const cache = @import("cache.zig");
const forward = @import("forward.zig");
const hc = @import("hc.zig");

const Ops = hip.ops.Ops;
const Tensor = hip.ops.Tensor;
const be = lanes.backend;

/// Layers a drafter reads at most (a ring row's slots).
pub const max_taps = 8;
/// Rows behind a forward's newest the rings keep: the drafter's window (its config refuses a wider one).
pub const tap_window = @import("qwen3_5").draft_config.tap_window;
/// Rows each slot's decode tap ring holds: a full verify window plus margin, decoupled from prompt chunks.
pub const decode_rows = 2 * cache.max_window;
/// Rows the single shared prompt tap ring holds: the drafter's window plus a verify window's margin.
pub const prompt_rows_min = tap_window + cache.max_window;
/// Rows a capture mixes at once: its scratch stays small beside the layer's.
const part_rows = 256;

/// The layers a drafter reads, in its rings' slot order, and the rows of every stream's ring (plus shared prompt ring).
pub const Taps = struct {
    layers: [max_taps]u32 = @splat(0),
    n: usize = 0,
    /// A slot's decode ring rows: the row at position p sits in ring row p % rows (0: no taps).
    rows: usize = 0,
    /// Single shared prompt tap ring (0: prompt chunks write into each slot's ring).
    prompt_ring: u64 = 0,
    prompt_rows: usize = 0,
    prompt_gen: u64 = 0,
    prompt_written: usize = 0,

    pub fn list(t: *const Taps) []const u32 {
        return t.layers[0..t.n];
    }

    /// The slot layer `i`'s start fills: layer i - 1's, when it is tapped.
    pub fn at(t: *const Taps, i: usize) ?usize {
        if (i == 0) return null;
        return std.mem.indexOfScalar(u32, t.list(), @intCast(i - 1));
    }

    /// A ring row: every tap's `hidden` 16-bit values.
    pub fn rowBytes(t: *const Taps, hidden: usize) usize {
        return t.n * hidden * 2;
    }

    pub fn ringBytes(t: *const Taps, hidden: usize) usize {
        return t.rows * t.rowBytes(hidden);
    }

    pub fn promptRingBytes(t: *const Taps, hidden: usize) usize {
        return t.prompt_rows * t.rowBytes(hidden);
    }

    /// `layers` tapped (each below the last: a tap reads the next layer's input), rings `tap_window` past `rows`.
    pub fn set(t: *Taps, layers: []const u32, model_layers: usize, rows: usize) !void {
        try t.setSplit(layers, model_layers, if (layers.len > 0) tap_window + rows else 0, 0, 0);
    }

    /// `layers` tapped with compact per-slot decode rings (`decode`) and one shared prompt ring (`prompt_ring`).
    pub fn setSplit(t: *Taps, layers: []const u32, model_layers: usize, decode: usize, prompt_ring: u64, prompt_rows: usize) !void {
        if (layers.len > max_taps) return error.BadTaps;
        for (layers, 0..) |l, i| {
            if (l + 1 >= model_layers or std.mem.indexOfScalar(u32, layers[0..i], l) != null) return error.BadTaps;
        }
        t.* = .{
            .n = layers.len,
            .rows = if (layers.len > 0) decode else 0,
            .prompt_ring = if (layers.len > 0) prompt_ring else 0,
            .prompt_rows = if (layers.len > 0 and prompt_ring != 0) prompt_rows else 0,
        };
        @memcpy(t.layers[0..layers.len], layers);
    }
};

/// Whether a prompt pass over `segs` streams and `rows` rows captures into the shared prompt tap ring.
pub fn capturePrompt(t: *const Taps, segs: usize, rows: usize) bool {
    if (t.n == 0) return false;
    if (segs >= 8 or (segs >= 3 and rows > 1024)) return false;
    if (segs > 1 and t.prompt_ring != 0 and rows > t.prompt_rows) return false;
    return true;
}

/// Whether a forward pass over `segs` streams and `rows` rows captures taps (skips plain decode past hold streams).
pub fn capturePass(t: *const Taps, segs: usize, rows: usize, window: bool) bool {
    if (t.n == 0) return false;
    if (!window) return capturePrompt(t, segs, rows);
    return !(segs > lanes.shared_drafts.hold_streams_most and rows == segs);
}

/// `layer`'s attention input from streams `h`, as tap `slot`, into each row's ring (`in.rings`) at `in.pos`.
pub fn capture(o: Ops, m: *const model.Model, layer: model.Layer, h: Tensor, in: forward.Inputs, rows: usize, slot: usize, window: bool, hl: hip.ops.exl3.HcLayout) !void {
    const d = m.dims;
    const t = &m.taps;
    const use_prompt = !window and t.prompt_ring != 0 and t.prompt_rows > 0;
    const ring_rows = if (use_prompt) t.prompt_rows else t.rows;
    const rstride = hl.rowStride(d.streams, d.hidden);
    var r0: usize = if (use_prompt) rows -| ring_rows else 0;
    while (r0 < rows) : (r0 += part_rows) {
        const n = @min(part_rows, rows - r0);
        const mark = o.arena.mark();
        defer o.arena.release(mark);
        const x = try forward.take(o, m.act, n * d.wide());
        try hc.hcNormStrided(o, m, forward.at(h, r0 * rstride), null, null, x, layer.ahc.scale, n, hl);
        const mixed = try hc.hcPre(o, m, layer.ahc, x, n, null);
        try hip.plan_ops.tapRingRows(o, mixed, in.rings + 8 * r0, in.pos + 4 * r0, n, d.hidden, slot, t.n, ring_rows);
    }
}

/// Each row's ring (its stream's, or the shared prompt ring during prefill, 0 untapped) into staging as u64s.
pub fn stageRings(out: []u64, segs: []const forward.Seg, prompt_ring: u64, row_bytes: usize) void {
    var row: usize = 0;
    for (segs) |g| {
        const ring = if (prompt_ring != 0)
            (if (segs.len > 1) prompt_ring + row * row_bytes else prompt_ring)
        else
            g.c.tap;
        @memset(out[row..][0..g.tokens.len], ring);
        row += g.tokens.len;
    }
}

/// Starts a new shared prompt tap batch generation (for single- or multi-stream prefill passes).
pub fn beginPromptBatch(m: *model.Model) u64 {
    m.taps.prompt_gen +%= 1;
    if (m.taps.prompt_gen == 0) m.taps.prompt_gen = 1;
    return m.taps.prompt_gen;
}

/// Records that `c` filled the shared prompt ring through `pos0 + n` and copies its final row into `c.tap`.
pub fn notePrompt(m: *model.Model, d: *const hip.Runtime, s: hip.Stream, c: *cache.Caches, pos0: usize, n: usize) !void {
    const t = &m.taps;
    if (t.prompt_ring == 0 or t.prompt_rows == 0 or n == 0) return;
    const gen = beginPromptBatch(m);
    const end = pos0 + n;
    t.prompt_written = end;
    c.prompt_tap_buf = t.prompt_ring;
    c.prompt_tap_gen = gen;
    if (c.tap == 0 or t.rows == 0) return;
    const rb = t.rowBytes(m.dims.hidden);
    const last = end - 1;
    const src = t.prompt_ring + (last % t.prompt_rows) * rb;
    const dst = c.tap + (last % t.rows) * rb;
    try hip.runtime.check(d.api.hipMemcpyDtoDAsync(@ptrFromInt(dst), @ptrFromInt(src), rb, s.handle));
    c.tap_from = last;
}

/// Records stream `c` inside a packed multi-stream prompt pass at offset `off` (length `n`) and copies its final row.
pub fn notePromptAt(m: *model.Model, d: *const hip.Runtime, s: hip.Stream, c: *cache.Caches, gen: u64, off: usize, n: usize) !void {
    const t = &m.taps;
    if (t.prompt_ring == 0 or t.prompt_rows == 0 or n == 0) return;
    const rb = t.rowBytes(m.dims.hidden);
    const buf = t.prompt_ring + off * rb;
    t.prompt_written = @max(t.prompt_written, n);
    c.prompt_tap_buf = buf;
    c.prompt_tap_gen = gen;
    if (c.tap == 0 or t.rows == 0) return;
    const last = n - 1;
    const src = buf + (last % t.prompt_rows) * rb;
    const dst = c.tap + (last % t.rows) * rb;
    try hip.runtime.check(d.api.hipMemcpyDtoDAsync(@ptrFromInt(dst), @ptrFromInt(src), rb, s.handle));
    c.tap_from = last;
}

/// The lane core's view of a stream's rows: what a drafter's taps need of the target.
pub const Lane = struct {
    slot: u32 = 0,
    ring: u64,
    from: usize,
    written: usize,
    decode_from: usize = 0,
    prompt_buf: u64 = 0,
    prompt_gen: u64 = 0,
};

/// Rows [start, start + count) of a stream's ring (or the shared prompt ring while it holds them).
pub fn features(m: *const model.Model, lane: Lane, taps: []const u32, start: u64, count: u32, device: i32) !be.Features {
    const t = &m.taps;
    if (!std.mem.eql(u32, taps, t.list())) return error.TapsMismatch;
    const end = start + count;
    // a restored stream's ring holds nothing of its own below the restore point
    if (count == 0 or start < lane.from or end > lane.written) return error.RowsNotHeld;
    const buf: u64 = if (t.prompt_ring == 0) blk: {
        if (lane.ring == 0) return error.NoTaps;
        if (@max(start, end -| tap_window) < lane.written -| t.rows) return error.RowsNotHeld;
        break :blk lane.ring;
    } else blk: {
        if (lane.ring != 0 and t.rows > 0 and start >= lane.decode_from and start >= lane.written -| t.rows)
            break :blk lane.ring;
        if (lane.prompt_buf != 0 and lane.prompt_gen != 0 and lane.prompt_gen == t.prompt_gen and
            @max(start, end -| tap_window) >= lane.written -| t.prompt_rows)
            break :blk lane.prompt_buf;
        return error.RowsNotHeld;
    };
    const dtype: be.Features.Dtype = if (m.act == .bf16) .bf16 else .f16;
    return .{
        .buffer = buf,
        .offset = start,
        .rows = count,
        .row_bytes = @intCast(t.rowBytes(m.dims.hidden)),
        .space = .device,
        .device = device,
        .dtype = dtype,
    };
}

test "Flash Next taps: a tapped layer fills the next one's slot; the last layer and repeats are refused" {
    var t: Taps = .{};
    try t.set(&.{ 19, 23, 27, 31, 35 }, 40, 8192);
    try std.testing.expectEqual(@as(usize, tap_window + 8192), t.rows);
    try std.testing.expectEqual(@as(?usize, 0), t.at(20));
    try std.testing.expectEqual(@as(?usize, 4), t.at(36));
    try std.testing.expectEqual(@as(?usize, null), t.at(19));
    try std.testing.expectEqual(@as(?usize, null), t.at(0));
    try std.testing.expectEqual(@as(usize, 5 * 2048 * 2), t.rowBytes(2048));
    try std.testing.expectError(error.BadTaps, t.set(&.{39}, 40, 64));
    try std.testing.expectError(error.BadTaps, t.set(&.{ 3, 3 }, 40, 64));
    try t.set(&.{}, 40, 64);
    try std.testing.expectEqual(@as(usize, 0), t.rows);
}

test "Flash Next taps: a restored stream's rows below its restore point and rows not yet written are refused" {
    var m: model.Model = undefined;
    m.taps = .{};
    try m.taps.set(&.{ 19, 23 }, 40, 64);
    m.dims.hidden = 128;
    m.act = .bf16;
    const lane: Lane = .{ .ring = 0x1000, .from = 100, .written = 140 };
    const f = try features(&m, lane, &.{ 19, 23 }, 100, 40, 0);
    try std.testing.expectEqual(@as(u64, 100), f.offset);
    try std.testing.expectEqual(@as(u32, 2 * 128 * 2), f.row_bytes);
    try std.testing.expectError(error.RowsNotHeld, features(&m, lane, &.{ 19, 23 }, 99, 2, 0));
    try std.testing.expectError(error.RowsNotHeld, features(&m, lane, &.{ 19, 23 }, 130, 11, 0));
    try std.testing.expectError(error.TapsMismatch, features(&m, lane, &.{19}, 100, 4, 0));
    try std.testing.expectError(error.NoTaps, features(&m, .{ .ring = 0, .from = 0, .written = 140 }, &.{ 19, 23 }, 100, 4, 0));
}

test "Flash Next split taps: prompt chunk uses shared ring; final row and decode windows use compact per-slot ring" {
    var m: model.Model = undefined;
    m.taps = .{};
    try m.taps.setSplit(&.{ 19, 23 }, 40, decode_rows, 0x9000, prompt_rows_min);
    m.dims.hidden = 128;
    m.act = .bf16;
    m.taps.prompt_gen = 1;
    m.taps.prompt_written = 8192;
    const after_prompt: Lane = .{ .slot = 0, .ring = 0x1000, .from = 0, .written = 8192, .decode_from = 8191, .prompt_buf = 0x9000, .prompt_gen = 1 };
    const chunk = try features(&m, after_prompt, &.{ 19, 23 }, 0, 8191, 0);
    try std.testing.expectEqual(@as(u64, 0x9000), chunk.buffer);
    // Another stream takes over the shared prompt ring; slot 0's final prompt row still resolves from its decode ring.
    m.taps.prompt_gen = 2;
    m.taps.prompt_written = 4096;
    const last = try features(&m, after_prompt, &.{ 19, 23 }, 8191, 1, 0);
    try std.testing.expectEqual(@as(u64, 0x1000), last.buffer);
    try std.testing.expectError(error.RowsNotHeld, features(&m, after_prompt, &.{ 19, 23 }, 8180, 12, 0));
    // Subsequent decode window writes directly to the slot's decode ring.
    const after_verify: Lane = .{ .slot = 0, .ring = 0x1000, .from = 0, .written = 8200, .decode_from = 8191 };
    const dec = try features(&m, after_verify, &.{ 19, 23 }, 8192, 8, 0);
    try std.testing.expectEqual(@as(u64, 0x1000), dec.buffer);
}
