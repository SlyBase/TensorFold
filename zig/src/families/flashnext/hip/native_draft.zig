//! --drafter on Flash Next's HIP engine: qwen3_5's HIP DFlash2 drafter over the engine's taps and shared head.
const std = @import("std");
const hip = @import("hip");
const qwen = @import("qwen3_5");
const Engine = @import("engine.zig").Engine;
const cache = @import("cache.zig");
const taps_mod = @import("taps.zig");
const timed = @import("timed.zig");

pub const Draft = qwen.draft.Draft;

/// Each draft's chance once those before it held, until a stream has its own: 7 drafts keep 4.64, the AL published.
pub const prior = [_]f64{ 0.86, 0.84, 0.83, 0.82, 0.81, 0.80, 0.79 };

/// The drafter in `dir` on `e`: the taps set and each slot's ring sized before any slot is made; frames of `streams`.
pub fn open(gpa: std.mem.Allocator, io: std.Io, e: *Engine, dir: []const u8, streams: usize) !*Draft {
    const m = &e.weights.model;
    if (m.tp != null) return error.TapsUnderTensorParallel;
    if (e.pool.slots.items.len != 0) return error.TapsAfterStreams;
    const shape: qwen.draft_config.Target = .{ .hidden = m.dims.hidden, .layers = m.layers.len, .vocab = m.dims.vocab };
    const c = try qwen.draft_config.Config.read(gpa, io, dir, shape);
    // One shared prompt tap ring holds prompt chunks; each slot keeps a compact decode ring.
    const prompt_bytes = taps_mod.prompt_rows_min * c.tapLayers().len * m.dims.hidden * 2;
    var prompt_tap = try hip.DeviceBuffer.alloc(&e.driver, prompt_bytes);
    errdefer prompt_tap.free();
    try prompt_tap.fill8(0);
    try m.taps.setSplit(c.tapLayers(), m.layers.len, taps_mod.decode_rows, prompt_tap.base(), taps_mod.prompt_rows_min);
    errdefer m.taps = .{};
    e.prompt_tap = prompt_tap;
    errdefer e.prompt_tap = null;
    e.pool.tap_bytes = m.taps.ringBytes(m.dims.hidden);
    e.pool.driver = &e.driver;
    errdefer e.pool.tap_bytes = 0;
    try @import("head_screen.zig").attachDraft2b(gpa, &e.driver, &e.lib, e.stream, m, &e.weights.buffers);
    const d = try Draft.init(gpa, io, target(e), dir, @min(@max(streams, 1), qwen.draft.max_streams));
    std.log.info("flashnext: DFlash2 holds {d:.2} ms at 1 draft, {d:.2} at {d} (tap ring {d:.1} MiB shared + {d:.2} MiB/slot)", .{
        d.hold_ms[0],
        d.hold_ms[1],
        d.c.block - 1,
        @as(f64, @floatFromInt(prompt_bytes)) / (1 << 20),
        @as(f64, @floatFromInt(e.pool.tap_bytes)) / (1 << 20),
    });
    if (d.n_hold_costs > 2) {
        var hbuf: [512]u8 = undefined;
        var pos: usize = 0;
        for (d.hold_costs[0..d.n_hold_costs]) |hc| {
            const s = std.fmt.bufPrint(hbuf[pos..], " {d}x{d}:{d:.2}", .{ hc.streams, hc.depth, hc.ms }) catch break;
            pos += s.len;
        }
        std.log.info("flashnext: DFlash2 hold_costs ms:{s}", .{hbuf[0..pos]});
    }
    return d;
}

/// Device bytes a stream holds with `d` attached: target caches (no MTP head), decode tap ring, and drafter KV ring.
pub fn streamBytes(e: *const Engine, cap: usize, d: *const Draft) usize {
    return e.streamBytes(cap) + e.pool.tap_bytes + d.streamBytes();
}

/// Room left on the device for streams, crediting contexts already pre-allocated in `d.pool`.
pub fn fitStreams(room: u64, e: *const Engine, cap: usize, d: *const Draft) usize {
    const per = streamBytes(e, cap, d);
    const pooled: u64 = @as(u64, d.pool.items.len) * @as(u64, d.streamBytes());
    return @intCast((room +| pooled) / per);
}

/// The drafter prices its holds against the target's windows, timed at load with the taps on.
pub fn price(d: *Draft, costs: ?timed.Costs) void {
    const t = costs orelse return;
    for (t.windows) |w| d.setCost(w.width, w.ms);
}

fn target(e: *Engine) qwen.draft.Target {
    const m = &e.weights.model;
    return .{
        .ctx = e,
        .ops_fn = ops,
        .driver = &e.driver,
        .stream = e.stream,
        .embed = m.embed,
        // the full head: the 32K draft rows hold their drafts less often than they save (k6); the screen when on
        .head = m.head,
        .screened_head = if (m.head_screen != null) screenedHead else null,
        .screened_topk = if (m.head_screen != null) screenedTopk else null,
        .act = m.act,
        .shape = .{ .hidden = m.dims.hidden, .layers = m.layers.len, .vocab = m.dims.vocab },
        .taps = m.taps.list(),
        .tap_rows = &m.taps.rows,
        .prompt_ring = m.taps.prompt_ring,
        .prompt_tap_rows = m.taps.prompt_rows,
        .split = m.tp != null,
        .prior = &prior,
        .causal = true,
    };
}

fn screenedHead(ctx: *anyopaque, o: hip.ops.Ops, x: hip.ops.Tensor, rows: usize) anyerror!?hip.ops.Tensor {
    const e: *Engine = @ptrCast(@alignCast(ctx));
    return @import("head_screen.zig").screenedDraft(o, &e.weights.model, x, rows);
}

fn screenedTopk(ctx: *anyopaque, o: hip.ops.Ops, x: hip.ops.Tensor, rows: usize, topk: usize, oid: u64, ovl: u64) anyerror!bool {
    const e: *Engine = @ptrCast(@alignCast(ctx));
    return @import("head_screen.zig").screenedDraftTopk(o, &e.weights.model, x, rows, topk, oid, ovl);
}

fn ops(ctx: *anyopaque, arena: *hip.Arena) hip.ops.Ops {
    const e: *Engine = @ptrCast(@alignCast(ctx));
    return e.ops(arena);
}

test "Flash Next DFlash2: the prior's chain keeps the published 4.64 tokens a round" {
    var held: f64 = 1;
    var al: f64 = 1;
    for (prior) |p| {
        held *= p;
        al += held;
    }
    try std.testing.expectApproxEqAbs(@as(f64, 4.64), al, 0.01);
}
