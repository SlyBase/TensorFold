//! Muse Glimmer 1.5 forward on CUDA: 39 sliding-window RoPE layers (ring) + 13 global NoPE layers (512-token pages).
const std = @import("std");
const vision = @import("muse_glimmer_vision");
const cuda = @import("cuda");
const kv = @import("core").kv_pool;
const c = @import("config.zig");
const wts = @import("weights.zig");
const kern = @import("kernels.zig");

const DeviceBuffer = cuda.DeviceBuffer;
const Stream = cuda.Stream;

/// Prompt rows per prefill chunk.
pub const prompt_rows: usize = 4096;
/// Maximum decode rows across all streams in one forward round (16 streams x 16 verify rows).
pub const round_rows: usize = 256;
/// Max rows per full-attention segment group (max_segs=8 x 16 = 128); bounds decode po/pm/pl at 1M context.
pub const attn_po_rows: usize = 128;
pub const full_layers: usize = c.layers / 4; // 13
pub const sliding_layers: usize = c.layers - full_layers; // 39
pub const kv_width: usize = c.kv_width; // 256
pub const page_elems: usize = full_layers * 2 * kern.page * kv_width;
/// Sliding ring length: prompt chunk + sliding window, rounded to 64.
pub const ring: usize = (prompt_rows + c.sliding_window + 63) / 64 * 64; // 6144
pub const ring_elems: usize = sliding_layers * 2 * ring * kv_width;
/// Tapped residual ring rows per slot for DFlash-2 (holds full 2048 sliding window + 16 block + margin).
pub const tap_rows: usize = 2080;
pub const max_taps: usize = 8;
const chunk_blocks: usize = 64;

pub const Chain = struct {
    slot: usize,
    p0: usize,
    tokens: []const u32,
    /// A prompt chunk's image rows: the tower's bf16 rows [*, hidden] at `rows`, copied over the embeddings.
    images: ?Images = null,
};

pub const Images = struct { rows: u64, copies: []const vision.splice.Copy };

pub const Scratch = struct {
    ids: u64, // i32 [prompt_rows]
    pos: u64, // i32 [prompt_rows]
    slot: u64, // i32 [prompt_rows]
    meta: u64, // i32 [round_rows]
    h: u64, // bf16 [prompt_rows, hidden]
    x: u64, // bf16 [prompt_rows, hidden]
    r: u64, // bf16 [prompt_rows, hidden]
    o: u64, // bf16 [prompt_rows, hidden]
    wide: u64, // bf16 [prompt_rows, 2 * intermediate] (reused for q|k|v|gate and mlp gate|up)
    y: u64, // bf16 [prompt_rows, intermediate] (reused for gated attn out and SwiGLU out)
    q: u64, // bf16 [prompt_rows, q_width]
    att: u64, // bf16 [prompt_rows, q_width]
    kv: u64, // bf16 [prompt_rows, 2 * kv_width]
    xs: u64, // fp32 [prompt_rows, q_width / 64]
    po: u64, // fp32 decode attention partials
    pm: u64,
    pl: u64,
    part: u64, // lane slice partials
    logits: u64, // bf16 [round_rows, vocab]
    cur_pt: u64, // i32 [perSlot] staged page table for graphed single-chain decode
    tap_out: u64, // bf16 [16, max_taps * hidden] staged tap outputs for graphed decode
    q4_codes: u64, // u8 [prompt_rows to 128, intermediate] NVFP4 rows (two-term down: hi + lo), in 128-row tiles
    q4_scales: u64, // fp8_e4m3 [prompt_rows to 128, intermediate / 8]
    q4_inv: u64, // fp32 [prompt_rows] per-token 1 / global scale
};

pub const Model = struct {
    gpa: std.mem.Allocator,
    d: *const cuda.Driver,
    w: *const wts.Weights,
    context: usize,
    slots: usize,
    kv_fmt: kern.KvFmt = .i8_wht,
    paged: bool = false,
    pages: usize = 0,
    arena: u64 = 0, // [pages][full_layer] global KV pages (bf16 or i8_wht)
    table: u64 = 0, // i32 [slots][perSlot]
    rings: u64 = 0, // [sliding_layer][K, V][slots][ring][kv_width] bf16
    ids: []u32 = &.{},
    caps: []usize = &.{},
    inv: u64 = 0, // fp32 [head_dim / 2] RoPE inverse frequencies (theta=500000)
    s: Scratch = undefined,
    buffers: std.ArrayList(DeviceBuffer) = .empty,
    planned: ?usize = null,
    taps: [max_taps]u32 = @splat(0),
    n_taps: usize = 0,
    tap_buf: ?DeviceBuffer = null,
    graphs: [17]?cuda.graph.Exec = @splat(null),
    graph_taps: usize = 0, // tap count the cached graphs were captured with

    pub fn pageElems(m: *const Model) usize {
        return full_layers * 2 * kern.page * m.w.kv_width;
    }

    pub fn rowBytesFor(kv_w: usize, kv_h: usize, fmt: kern.KvFmt) usize {
        return switch (fmt) {
            .bf16 => kv_w * 2 * 2,
            .i8_wht => kv_w * 2 + kv_h * 2 * 4,
            .fp8_wht => kv_w * 2,
        };
    }

    pub fn layerPageBytesFor(kv_w: usize, kv_h: usize, fmt: kern.KvFmt) usize {
        return kern.page * rowBytesFor(kv_w, kv_h, fmt);
    }

    pub fn pageBytesFor(kv_w: usize, kv_h: usize, fmt: kern.KvFmt) usize {
        return full_layers * layerPageBytesFor(kv_w, kv_h, fmt);
    }

    pub fn pageBytes(m: *const Model) usize {
        return pageBytesFor(m.w.kv_width, m.w.kv_heads, m.kv_fmt);
    }

    pub fn layerPageBytes(m: *const Model) usize {
        return layerPageBytesFor(m.w.kv_width, m.w.kv_heads, m.kv_fmt);
    }

    pub fn ringElems(m: *const Model) usize {
        return sliding_layers * 2 * ring * m.w.kv_width;
    }

    pub fn fixedBytes(m: *const Model) usize {
        return m.ringElems() * 2;
    }

    pub fn streamBytesFor(context: usize, kv_w: usize, kv_h: usize, fmt: kern.KvFmt) usize {
        const pb = pageBytesFor(kv_w, kv_h, fmt);
        const re = sliding_layers * 2 * ring * kv_w;
        return positions(context) / kern.page * pb + re * 2;
    }

    pub fn perSlot(m: *const Model) usize {
        return m.context / kern.page;
    }

    pub fn positions(context: usize) usize {
        return (context + kern.page - 1) / kern.page * kern.page;
    }

    pub const fixed_bytes: usize = ring_elems * 2;

    pub fn streamBytes(context: usize) usize {
        return streamBytesFor(context, kv_width, c.kv_heads, .i8_wht);
    }

    pub fn layout(m: *const Model) kv.Layout {
        return kv.Layout.ofRows(
            .{ .kind = .full, .row = rowBytesFor(m.w.kv_width, m.w.kv_heads, m.kv_fmt), .layers = full_layers },
            kern.page,
            m.fixedBytes() + m.perSlot() * 4,
            0,
        );
    }

    pub fn slotCap(m: *const Model) usize {
        return if (m.paged) round_rows else m.slots;
    }

    pub fn chunks(m: *const Model) usize {
        return m.perSlot();
    }

    pub fn chunkBlocks(m: *const Model) usize {
        return @min(m.chunks(), chunk_blocks);
    }

    fn alloc(m: *Model, bytes: usize) !u64 {
        if (m.planned) |*p| {
            p.* += (@max(bytes, 256) + 255) / 256 * 256;
            return 0;
        }
        const b = try DeviceBuffer.alloc(m.d, @max(bytes, 256));
        errdefer {
            var x = b;
            x.free();
        }
        try m.buffers.append(m.gpa, b);
        return b.ptr;
    }

    pub fn init(gpa: std.mem.Allocator, d: *const cuda.Driver, s: Stream, w: *const wts.Weights, k: *const kern.Kernels, context: usize, slots: usize, paged: bool) !Model {
        var m: Model = .{
            .gpa = gpa,
            .d = d,
            .w = w,
            .context = positions(context),
            .slots = if (paged) 1 else slots,
            .kv_fmt = k.kv_fmt,
            .paged = paged,
        };
        errdefer m.deinit();
        try m.build(s, k);
        return m;
    }

    pub fn openBytes(gpa: std.mem.Allocator, d: *const cuda.Driver, s: Stream, w: *const wts.Weights, k: *const kern.Kernels, context: usize, slots: usize, paged: bool) !usize {
        var m: Model = .{
            .gpa = gpa,
            .d = d,
            .w = w,
            .context = positions(context),
            .slots = if (paged) 1 else slots,
            .kv_fmt = k.kv_fmt,
            .paged = paged,
            .planned = 0,
        };
        defer m.deinit();
        try m.build(s, k);
        return m.planned.?;
    }

    pub fn attach(m: *Model, s: Stream, extra: usize, pool: usize) !void {
        if (!m.paged or m.pages != 0 or extra >= round_rows) return error.BadAttach;
        m.forget(m.table);
        m.forget(m.rings);
        m.gpa.free(m.ids);
        m.gpa.free(m.caps);
        m.ids = &.{};
        m.caps = &.{};
        m.slots = extra + 1;
        m.pages = pool;
        const pb = m.pageBytes();
        m.arena = try m.alloc(pool * pb);
        try m.d.check(m.d.api.cuMemsetD8Async(m.arena, 0, pool * pb, s.handle), "cuMemsetD8Async");
        try m.makeSlots(s);
        m.clearGraphs();
        if (m.n_taps > 0) try m.allocTapBuf();
        try s.synchronize();
    }

    pub fn tapRowBytes(m: *const Model) usize {
        return m.n_taps * c.hidden * 2;
    }

    pub fn tapRing(m: *const Model, slot: usize) ?u64 {
        const tb = m.tap_buf orelse return null;
        if (slot >= m.slots) return null;
        return tb.ptr + slot * tap_rows * m.tapRowBytes();
    }

    fn allocTapBuf(m: *Model) !void {
        if (m.tap_buf) |*tb| tb.free();
        m.tap_buf = null;
        if (m.n_taps == 0) return;
        const total = m.slots * tap_rows * m.tapRowBytes();
        m.tap_buf = try DeviceBuffer.alloc(m.d, total);
    }

    pub fn setTaps(m: *Model, s: Stream, taps: []const u32) !void {
        _ = s;
        if (taps.len > max_taps) return error.TooManyTaps;
        for (taps) |t| if (t + 1 >= c.layers) return error.BadTapLayer;
        @memcpy(m.taps[0..taps.len], taps);
        m.n_taps = taps.len;
        m.clearGraphs();
        try m.allocTapBuf();
    }

    pub fn mapPages(m: *Model, s: Stream, slot: usize, ids: []const u32, from: usize) !void {
        const per = m.perSlot();
        if (slot >= m.slots or from + ids.len > per) return error.BadChain;
        for (ids) |id| if (id >= m.pages) return error.BadChain;
        const at = slot * per + from;
        @memcpy(m.ids[at..][0..ids.len], ids);
        m.caps[slot] = (from + ids.len) * kern.page;
        try cuda.copy_source.enqueue(m.d, m.table + at * 4, std.mem.sliceAsBytes(ids), s);
    }

    pub fn unmapPages(m: *Model, s: Stream, slot: usize) void {
        _ = s;
        m.caps[slot] = 0;
    }

    fn forget(m: *Model, ptr: u64) void {
        for (m.buffers.items, 0..) |*b, i| if (b.ptr == ptr) {
            b.free();
            _ = m.buffers.swapRemove(i);
            return;
        };
    }

    fn makeSlots(m: *Model, s: Stream) !void {
        const per = m.perSlot();
        const re = m.ringElems();
        m.table = try m.alloc(m.slots * per * 4);
        m.rings = try m.alloc(m.slots * re * 2);
        if (m.planned != null) return;
        m.ids = try m.gpa.alloc(u32, m.slots * per);
        m.caps = try m.gpa.alloc(usize, m.slots);
        for (m.ids, 0..) |*v, i| v.* = if (m.paged) 0 else @intCast(i);
        @memset(m.caps, if (m.paged) 0 else m.context);
        try m.d.check(m.d.api.cuMemcpyHtoDAsync_v2(m.table, m.ids.ptr, m.ids.len * 4, s.handle), "cuMemcpyHtoDAsync");
        try (DeviceBuffer{ .d = m.d, .ptr = m.rings, .len = m.slots * re * 2, .borrowed = true }).fill8(0, s.handle);
        try s.synchronize();
    }

    fn partBytes(m: *const Model, k: *const kern.Kernels) usize {
        var most: usize = 0;
        const w = m.w;
        for (1..round_rows + 1) |rows| {
            most = @max(most, partOf(k, rows, w.head));
            for (w.layers) |l| {
                for ([_]wts.Proj{ l.q, l.k, l.v, l.gate, l.o, l.mlp_gate, l.mlp_up, l.mlp_down }) |p| {
                    most = @max(most, partOf(k, rows, p));
                }
            }
        }
        return most;
    }

    fn build(m: *Model, s: Stream, k: *const kern.Kernels) !void {
        if (!m.paged) m.pages = m.slots * m.perSlot();
        if (m.pages > 0) m.arena = try m.alloc(m.pages * m.pageBytes());
        try m.makeSlots(s);
        m.inv = try m.alloc(c.head_dim / 2 * 4);
        const r = prompt_rows;
        const h = c.hidden;
        const qw = m.w.q_width;
        const kvw = m.w.kv_width;
        const inter = m.w.inter;
        const parts = attn_po_rows * m.chunks() * m.w.q_heads;
        m.s = .{
            .ids = try m.alloc(r * 4),
            .pos = try m.alloc(r * 4),
            .slot = try m.alloc(r * 4),
            .meta = try m.alloc(round_rows * 4),
            .h = try m.alloc(r * h * 2),
            .x = try m.alloc(r * h * 2),
            .r = try m.alloc(r * h * 2),
            .o = try m.alloc(r * h * 2),
            .wide = try m.alloc(r * @max(2 * inter, 2 * qw + 2 * kvw) * 2),
            .y = try m.alloc(r * @max(inter, qw) * 2),
            .q = try m.alloc(r * qw * 2),
            .att = try m.alloc(r * qw * 2),
            .kv = try m.alloc(r * 2 * kvw * 2),
            .xs = try m.alloc(r * (qw / 64) * 4),
            .po = try m.alloc(parts * c.head_dim * 4),
            .pm = try m.alloc(parts * 4),
            .pl = try m.alloc(parts * 4),
            .part = try m.alloc(m.partBytes(k)),
            .logits = try m.alloc(round_rows * c.vocab * 2),
            .cur_pt = try m.alloc(m.perSlot() * 4),
            .tap_out = try m.alloc(16 * max_taps * h * 2),
            .q4_codes = try m.alloc((r + 127) / 128 * 128 * inter),
            .q4_scales = try m.alloc((r + 127) / 128 * 128 * inter / 8),
            .q4_inv = try m.alloc(r * 4),
        };
        if (m.planned != null) return;
        const inv = inverseFrequencies(m.w.config.rope_theta);
        try (DeviceBuffer{ .d = m.d, .ptr = m.inv, .len = inv.len * 4, .borrowed = true }).upload(0, std.mem.sliceAsBytes(&inv));
    }

    pub fn clearGraphs(m: *Model) void {
        for (&m.graphs) |*g| {
            if (g.*) |*ex| ex.deinit();
            g.* = null;
        }
        m.graph_taps = 0;
    }

    pub fn deinit(m: *Model) void {
        m.clearGraphs();
        if (m.tap_buf) |*tb| tb.free();
        for (m.buffers.items) |*b| b.free();
        m.buffers.deinit(m.gpa);
        m.gpa.free(m.ids);
        m.gpa.free(m.caps);
    }

    pub fn cache(m: *const Model, a: usize, value: bool) u64 {
        return m.arena + ((2 * a + @intFromBool(value)) * kern.page * m.w.kv_width) * 2;
    }

    pub const I8Planes = struct { kc: u64, vc: u64, ks: u64, vs: u64 };

    pub fn cacheI8(m: *const Model, a: usize) I8Planes {
        const base = m.arena + a * m.layerPageBytes();
        const cb = kern.page * m.w.kv_width;
        if (m.kv_fmt == .fp8_wht) return .{ .kc = base, .vc = base + cb, .ks = 0, .vs = 0 };
        const sb = kern.page * m.w.kv_heads * 4;
        return .{ .kc = base, .vc = base + cb, .ks = base + 2 * cb, .vs = base + 2 * cb + sb };
    }

    pub fn ringOf(m: *const Model, l: usize, value: bool) u64 {
        return m.rings + (2 * l + @intFromBool(value)) * m.slots * ring * m.w.kv_width * 2;
    }

    pub fn tableOf(m: *const Model, slot: usize) u64 {
        return m.table + slot * m.perSlot() * 4;
    }
};

fn partOf(k: *const kern.Kernels, rows: usize, p: wts.Proj) usize {
    return switch (p) {
        .nvfp4, .bf16, .fp8g, .fp8, .mxfp8 => |q| k.lane.partBytes(rows, q),
        else => 0,
    };
}

pub fn inverseFrequencies(theta: f64) [c.head_dim / 2]f32 {
    var out: [c.head_dim / 2]f32 = undefined;
    for (&out, 0..) |*v, i| {
        const e: f32 = @as(f32, @floatFromInt(2 * i)) / @as(f32, c.head_dim);
        const pw: f32 = @floatCast(std.math.pow(f64, theta, e));
        v.* = 1.0 / pw;
    }
    return out;
}

pub const forward = @import("forward.zig").forward;
pub const forwardEx = @import("forward.zig").forwardEx;

test "model sizes: 13 full layers (6.5 MiB bf16 / 3.35 MiB i8_wht page), 39 sliding layers (245.4 MB rings)" {
    try std.testing.expectEqual(@as(usize, 13), full_layers);
    try std.testing.expectEqual(@as(usize, 39), sliding_layers);
    try std.testing.expectEqual(@as(usize, 6144), ring);
    try std.testing.expectEqual(@as(usize, 13 * 2 * 512 * 256 * 2), Model.pageBytesFor(kv_width, c.kv_heads, .bf16));
    try std.testing.expectEqual(@as(usize, 13 * 512 * 528), Model.pageBytesFor(kv_width, c.kv_heads, .i8_wht));
    try std.testing.expectEqual(@as(usize, 13 * 512 * 512), Model.pageBytesFor(kv_width, c.kv_heads, .fp8_wht));
    try std.testing.expectEqual(@as(usize, 39 * 2 * 6144 * 256 * 2), Model.fixed_bytes);
    const inv = inverseFrequencies(c.rope_theta);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), inv[0], 1e-6);
    try std.testing.expect(inv[63] > 0 and inv[63] < 1e-5);
}
