//! DFlash-2 on Muse Glimmer's HIP engine: per-slot tap rings, their features, and the embedding and head it shares.
const std = @import("std");
const hip = @import("hip");
const core = @import("core");
const lanes = @import("lanes");
const serve = @import("hip_serve");
const c = @import("muse_glimmer_config");
const eng = @import("engine.zig");
const snap = @import("snap.zig");

const quant = core.quant;
const dcfg = serve.draft_config;

/// A tap ring's rows: the drafter's window and the rows of one forward past it (a prompt chunk keeps its last ones).
pub fn ringRows(chunk: usize) usize {
    return dcfg.tap_window + chunk;
}

/// One ring row: every tapped layer's residual, bf16.
pub fn rowBytes(taps: usize) usize {
    return taps * c.hidden * 2;
}

/// Device bytes a stream's tap ring takes.
pub fn streamBytes(taps: usize, chunk: usize) usize {
    return ringRows(chunk) * rowBytes(taps);
}

/// The drafter's geometry against this target.
pub fn spec() dcfg.Target {
    return .{ .hidden = c.hidden, .layers = c.layers, .vocab = c.vocab };
}

/// Device bytes the drafter in `dir` takes before any stream: its checkpoint, the widened embedding table, scratch.
pub fn spareBytes(io: std.Io, gpa: std.mem.Allocator, dir: []const u8) !usize {
    const path = try std.fs.path.join(gpa, &.{ dir, "model.safetensors" });
    defer gpa.free(path);
    const stat = try std.Io.Dir.cwd().statFile(io, path, .{});
    const file: usize = @intCast(stat.size);
    const tables = c.vocab * (c.hidden / quant.nvfp4.group) * 2;
    return file + file / 8 + tables + (512 << 20);
}

/// Acceptance by depth before a stream has its own: the assistant's chains accept about 0.78 a step at every depth.
pub const prior: [15]f64 = @splat(0.78);

pub const Taps = struct {
    gpa: std.mem.Allocator,
    e: *eng.Engine,
    spec: dcfg.Taps,
    rings: []hip.DeviceBuffer,
    plan_desc: u64 = 0,
    buffers: std.ArrayList(hip.DeviceBuffer) = .empty,
    embed: hip.quant.Projection,
    head: hip.quant.Projection,

    /// Rings for `e`'s slots at `layers`; the engine's embedding codes (table widened from `dir`) and head records.
    pub fn init(gpa: std.mem.Allocator, io: std.Io, e: *eng.Engine, dir: []const u8, layers: []const u32) !*Taps {
        if (layers.len == 0 or layers.len > dcfg.max_layers) return error.BadTaps;
        const t = try gpa.create(Taps);
        errdefer gpa.destroy(t);
        t.* = .{ .gpa = gpa, .e = e, .spec = .{ .n = layers.len, .rows = ringRows(eng.round_rows) }, .rings = &.{}, .embed = undefined, .head = undefined };
        errdefer t.freeBuffers();
        for (layers, 0..) |l, i| {
            if (l >= c.layers) return error.BadTaps;
            t.spec.layers[i] = l;
        }
        const up: hip.Upload = .{ .r = &e.driver, .buffers = &t.buffers, .gpa = gpa };
        const pre = if (e.w.config.text_prefix) "model.language_model." else "model.";
        var buf: [96]u8 = undefined;
        const embed_key = try std.fmt.bufPrint(&buf, "{s}embed_tokens", .{pre});
        var ck = try core.Checkpoint.openModelPrefixes(gpa, io, dir, &.{embed_key});
        defer ck.close();
        t.embed = try widened(&up, &ck, embed_key, e.w.embed.codes);
        // the head is the engine's own WMMA records, read in place (with FP8 column folds for drafter-only W4A8)
        const h = e.w.head;
        var head_fold: u64 = 0;
        if (e.launcher.nvfp4_fp8.wmma12 and hip.nvfp4_fp8.fits(h.n, h.k)) {
            var cf = try hip.DeviceBuffer.alloc(&e.driver, h.n * @sizeOf(f32));
            errdefer cf.free();
            try e.launcher.nvfp4_fp8.colFold(&e.driver, h.pack, h.n, h.k, cf.base(), e.stream.handle);
            try e.stream.synchronize();
            try t.buffers.append(gpa, cf);
            head_fold = cf.base();
        }
        t.head = .{ .n = @intCast(h.n), .k = @intCast(h.k), .nvfp4 = .{ .codes = 0, .scale = 0, .tables = .bf16, .global = h.global, .records = h.pack, .col_fold = head_fold } };
        t.rings = try gpa.alloc(hip.DeviceBuffer, e.streams());
        var made: usize = 0;
        errdefer {
            for (t.rings[0..made]) |*r| r.free();
            gpa.free(t.rings);
        }
        for (t.rings) |*r| {
            r.* = try hip.DeviceBuffer.alloc(&e.driver, t.spec.ringBytes(c.hidden));
            made += 1;
        }
        const n = t.rings.len;
        var pb = try hip.DeviceBuffer.alloc(&e.driver, n * 2 * @sizeOf(u64));
        errdefer pb.free();
        const host = try gpa.alloc(u64, n * 2);
        defer gpa.free(host);
        for (0..n) |i| {
            host[i] = pb.base() + (n + i) * @sizeOf(u64);
            host[n + i] = t.rings[i].base();
        }
        try pb.upload(0, std.mem.sliceAsBytes(host));
        try t.buffers.append(gpa, pb);
        t.plan_desc = pb.base();
        return t;
    }

    fn freeBuffers(t: *Taps) void {
        for (t.buffers.items) |*b| b.free();
        t.buffers.deinit(t.gpa);
    }

    pub fn deinit(t: *Taps) void {
        if (t.e.taps) |s| if (s.ctx == @as(*anyopaque, @ptrCast(t))) {
            t.e.taps = null;
        };
        t.e.stream.synchronize() catch {};
        for (t.rings) |*r| r.free();
        t.gpa.free(t.rings);
        t.freeBuffers();
        t.gpa.destroy(t);
    }

    /// The engine's hook: every forward then writes its tapped layers' rows into their slots' rings.
    pub fn sink(t: *Taps) eng.TapSink {
        return .{ .ctx = t, .layers = t.spec.layers[0..t.spec.n], .take = take, .takePlan = takePlan };
    }

    /// Slot `slot`'s ring as a kept state reads and writes it.
    pub fn ring(t: *const Taps, slot: usize) snap.TapRing {
        return .{ .base = t.rings[slot].base(), .rows = t.spec.rows, .row = rowBytes(t.spec.n) };
    }

    fn takePlan(ctx: *anyopaque, layer: u32, h: u64, pos: u64, slot: u64, rows: usize, _: hip.Stream) anyerror!void {
        const t: *Taps = @ptrCast(@alignCast(ctx));
        const index = t.spec.of(layer) orelse return error.BadTaps;
        const o = t.e.drawOps();
        // a prompt chunk wider than the ring writes only the rows the ring keeps, so no two rows share one
        const skip = rows -| t.spec.rows;
        const x: hip.ops.Tensor = .{ .ptr = h + skip * c.hidden * 2, .kind = .bf16 };
        const p: hip.plan_ops.Plan = .{
            .args = .{ .pos = pos + skip * 4, .slot = slot + skip * 4, .desc = t.plan_desc, .pages = 1 },
            .rows = rows - skip,
            .slots = t.rings.len,
        };
        try hip.plan_ops.tap(o, x, p, c.hidden, index, t.spec.n, t.spec.rows);
    }

    fn take(ctx: *anyopaque, layer: u32, h: u64, segments: []const eng.Segment, _: hip.Stream) anyerror!void {
        const t: *Taps = @ptrCast(@alignCast(ctx));
        const index = t.spec.of(layer) orelse return error.BadTaps;
        const o = t.e.drawOps();
        var at: usize = 0;
        for (segments) |s| {
            // a prompt chunk wider than the ring writes only the rows the ring keeps, so no two rows share one
            const skip = s.tokens.len -| t.spec.rows;
            const x: hip.ops.Tensor = .{ .ptr = h + (at + skip) * c.hidden * 2, .kind = .bf16 };
            try hip.plan_ops.tapRows(o, x, t.rings[s.slot].base(), s.tokens.len - skip, c.hidden, index, t.spec.n, t.spec.rows, s.p0 + skip);
            at += s.tokens.len;
        }
    }

    /// The handles the drafter shares with the target.
    pub fn target(t: *Taps) serve.draft.Target {
        return .{
            .driver = &t.e.driver,
            .lib = &t.e.launcher,
            .stream = t.e.stream,
            .blas = &t.e.blas,
            .act = .bf16,
            .spec = spec(),
            .embed = t.embed,
            .head = t.head,
            .taps = &t.spec,
            .graphs = t.e.graphs_on,
            .prior = &prior,
            // the assistant's noise block is always 16 rows: a shorter one changes even its first drafts
            .full_block = true,
        };
    }

    /// Rows [start, start + count) of slot `slot`'s ring, `written` the positions it holds (every row a forward wrote).
    pub fn features(t: *const Taps, slot: usize, layers: []const u32, start: u64, count: u32, written: usize) !lanes.backend.Features {
        if (!std.mem.eql(u32, layers, t.spec.layers[0..t.spec.n])) return error.TapsMismatch;
        const end = start + count;
        if (count == 0 or end > written or @max(start, end -| serve.draft_config.tap_window) + t.spec.rows < written) return error.RowsNotHeld;
        return .{
            .buffer = t.rings[slot].base(),
            .offset = start,
            .rows = count,
            .row_bytes = @intCast(rowBytes(t.spec.n)),
            .space = .device,
            .dtype = .bf16,
        };
    }
};

/// Verify forwards timed on the engine's first cache slots before any stream opens: what drafts are priced against.
const Rig = struct {
    e: *eng.Engine,
    tokens: [eng.round_rows]u32 = @splat(1),

    const Run = struct { e: *eng.Engine, segments: []const eng.Segment, rows: usize };

    fn once(x: Run) anyerror!void {
        _ = try x.e.forward(x.segments, false, x.rows);
        try x.e.stream.synchronize();
    }

    pub fn time(r: *Rig, widths: []const usize) !f64 {
        var segments: [eng.round_rows]eng.Segment = undefined;
        if (widths.len > segments.len or widths.len > r.e.streams()) return error.WindowTooWide;
        var rows: usize = 0;
        for (widths, 0..) |w, i| {
            segments[i] = .{ .slot = i, .tokens = r.tokens[0..w], .p0 = 0 };
            rows += w;
        }
        const n = serve.costs.runs(rows);
        var spent: u64 = 0;
        for (0..n.warm + n.reps) |i| {
            const t0 = std.Io.Clock.awake.now(r.e.io).toNanoseconds();
            try once(.{ .e = r.e, .segments = segments[0..widths.len], .rows = rows });
            if (i >= n.warm) spent += @intCast(std.Io.Clock.awake.now(r.e.io).toNanoseconds() - t0);
        }
        return @as(f64, @floatFromInt(spent)) / @as(f64, @floatFromInt(n.reps)) / 1e6;
    }
};

/// Milliseconds of verify rounds run before the first timing.
const warm_ms = 1500;
/// Shared-round totals timed across up to `streams` lanes so the DTVB1 cost curve is measured through 256 rows.
const shared_anchors = [_]u32{ 2, 4, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256 };

/// Time lone verify windows to `widest` and shared anchor totals up to `eng.round_rows` over `streams` lanes.
pub fn measureShared(r: anytype, widest: usize, streams: usize, out: *serve.costs.Costs) !void {
    try serve.costs.windows(r, widest, out);
    out.shareds = 0;
    const lanes_n = @min(streams, serve.draft.max_streams);
    if (lanes_n == 0) return;
    for (shared_anchors) |total| {
        if (total > eng.round_rows or total > lanes_n * widest) break;
        const n = @min(lanes_n, total);
        var widths: [serve.draft.max_streams]usize = undefined;
        for (widths[0..n], 0..) |*w, i| w.* = total / n + @intFromBool(i < total % n);
        out.shared[out.shareds] = .{ .width = total, .ms = try r.time(widths[0..n]) };
        out.shareds += 1;
    }
}

/// Lone verify windows to `widest` rows and shared rounds over the engine's slots, timed into `out`.
pub fn measure(e: *eng.Engine, widest: usize, out: *serve.costs.Costs) !void {
    const slots = @min(e.streams(), serve.draft.max_streams);
    var opened: usize = 0;
    defer for (0..opened) |i| e.kv.close(i);
    while (opened < slots) : (opened += 1) try e.kv.open(opened, eng.round_rows);
    var r: Rig = .{ .e = e };
    // the card idles at low clocks after the load: widest-row rounds first, so the first window timed reads steady
    const t0 = std.Io.Clock.awake.now(e.io).toNanoseconds();
    while (std.Io.Clock.awake.now(e.io).toNanoseconds() - t0 < warm_ms * std.time.ns_per_ms) _ = try r.time(&.{widest});
    try measureShared(&r, widest, slots, out);
}

/// The timed costs as the lane core reads them: lone windows guard plain decode, shared rounds price shared drafts.
pub fn applyCosts(m: *lanes.Model, costs: *const serve.costs.Costs) void {
    if (costs.windows > 0) {
        m.window_costs = costs.window[0..costs.windows];
        m.plain_guard = true;
    }
    if (costs.shareds > 0) {
        m.shared_costs = costs.shared[0..costs.shareds];
        m.window_costs_lone = true;
    }
}

/// The engine's NVFP4 projection `key` (codes already on the device at `codes`) with its group table widened to bf16.
fn widened(up: *const hip.Upload, ck: *core.Checkpoint, key: []const u8, codes: u64) !hip.quant.Projection {
    var arena: std.heap.ArenaAllocator = .init(up.gpa);
    defer arena.deinit();
    const h = try quant.nvfp4.read(arena.allocator(), ck, key);
    if (h.weight.rank != 2 or h.weight.shape[0] != c.vocab or h.weight.shape[1] * 2 != c.hidden) return error.UnexpectedMuseGlimmerTensor;
    const scale = try up.uploader().tensor(h.scale);
    return .{ .n = c.vocab, .k = c.hidden, .nvfp4 = .{ .codes = codes, .scale = scale.ptr, .tables = .bf16, .global = h.global[0] } };
}

test "muse_glimmer hip draft: a ring holds the drafter's window and a chunk; features hold only written rows" {
    try std.testing.expectEqual(@as(usize, 2048 + 1024), ringRows(1024));
    try std.testing.expectEqual(@as(usize, 5 * 6656 * 2), rowBytes(5));
    var t: Taps = undefined;
    t.spec = .{ .n = 2, .rows = ringRows(1024) };
    t.spec.layers[0..2].* = .{ 1, 13 };
    var ring: [1]hip.DeviceBuffer = undefined;
    ring[0] = .{ .r = undefined, .ptr = @ptrFromInt(0x4000), .len = 1 };
    t.rings = &ring;
    try std.testing.expectError(error.TapsMismatch, t.features(0, &.{1}, 0, 4, 10));
    try std.testing.expectError(error.RowsNotHeld, t.features(0, &.{ 1, 13 }, 8, 4, 10));
    try std.testing.expectError(error.RowsNotHeld, t.features(0, &.{ 1, 13 }, 0, 4, 4000));
    const long = try t.features(0, &.{ 1, 13 }, 0, 4000, 4000);
    try std.testing.expectEqual(@as(u32, 4000), long.rows);
    const f = try t.features(0, &.{ 1, 13 }, 6, 4, 10);
    try std.testing.expectEqual(@as(u64, 6), f.offset);
    try std.testing.expectEqual(@as(u32, 2 * 6656 * 2), f.row_bytes);
}

test "muse_glimmer hip draft: shared cost anchors span 2..256 rows across 16 streams" {
    const Fake = struct {
        pub fn time(_: @This(), widths: []const usize) !f64 {
            var rows: usize = 0;
            for (widths) |w| rows += w;
            return @floatFromInt(rows);
        }
    };
    var out: serve.costs.Costs = .{};
    try measureShared(Fake{}, 16, 16, &out);
    try std.testing.expectEqual(@as(usize, 16), out.windows);
    try std.testing.expectEqual(shared_anchors.len, out.shareds);
    try std.testing.expectEqual(@as(u32, 256), out.shared[out.shareds - 1].width);
    try std.testing.expectApproxEqAbs(@as(f64, 256), out.shared[out.shareds - 1].ms, 1e-12);
    var narrow: serve.costs.Costs = .{};
    try measureShared(Fake{}, 16, 4, &narrow);
    try std.testing.expectEqual(@as(u32, 64), narrow.shared[narrow.shareds - 1].width);
}

test "muse_glimmer hip draft: a long prompt's absorb asks only the drafter's reach, which the ring holds" {
    var t: Taps = undefined;
    t.spec = .{ .n = 2, .rows = ringRows(eng.round_rows) };
    t.spec.layers[0..2].* = .{ 1, 13 };
    var ring: [1]hip.DeviceBuffer = undefined;
    ring[0] = .{ .r = undefined, .ptr = @ptrFromInt(0x4000), .len = 1 };
    t.rings = &ring;
    var cfg: dcfg.Config = undefined;
    cfg.window = dcfg.tap_window; // the assistant's sliding_window, the most a config takes
    const reach = cfg.promptReach();
    // lanes' absorbPrompt asks rows [len - 1 - reach, len - 1): lane E's 5,744-token repro, OpenCode's 10K, 128K
    for ([_]u64{ 3073, 5744, 10240, 131072 }) |len| {
        const from = (len - 1) - reach;
        const f = try t.features(0, &.{ 1, 13 }, from, reach, len);
        try std.testing.expectEqual(from, f.offset);
        try std.testing.expectEqual(reach, f.rows);
    }
}
