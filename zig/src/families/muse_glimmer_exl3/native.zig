//! Muse-Glimmer-1.5-30B EXL3 text-only engine for the native HIP server (single rank, 1..4 streams, DFlash2 ready).

const std = @import("std");
const hip = @import("hip");
const lanes = @import("lanes");
const core = @import("core");
const api = @import("engine_api");
const serve = @import("hip_serve");
const config = @import("config.zig");
const load = @import("load.zig");
const fwd = @import("forward.zig");
const prefill_plan = @import("prefill_plan.zig");
const taps_mod = @import("taps.zig");
const head_screen_mod = @import("head_screen.zig");
const target_graph_mod = @import("target_graph.zig");
const tree_mod = @import("tree.zig");
const sys = @import("sys");

const Allocator = std.mem.Allocator;
const Config = config.Config;
const Stream = lanes.Stream;
const Backend = lanes.backend.Backend;
const Feed = lanes.backend.Feed;
const Features = lanes.backend.Features;
const FeatureSink = lanes.backend.FeatureSink;
const Window = lanes.backend.Window;
const Verified = lanes.backend.Verified;
const DraftRequest = lanes.backend.DraftRequest;

pub const model_type = config.model_type;
pub const formats: []const []const u8 = &.{"exl3"};
pub const default_context: i64 = 16384;
pub const prefill_step: u32 = 0;
pub const takes_drafter = true;
pub const mtp_max_drafts: u32 = 15;
pub const max_streams: usize = fwd.max_streams;
pub const slide_refusal = "--slide: Muse-Glimmer does not learn on HIP";
pub const confidence_refusal = "--mtp-confidence: Muse-Glimmer has no draft head";
pub const tp_refusal = "--tp: Muse-Glimmer text-only MVP runs on one HIP GPU; serve with --tp 1";
// >= 512 unlocks EXL3 mul24 prepacked wide prefill GEMMs (prepack_min_rows=512).
const max_chunk_default: usize = 2048;
const max_chunk_cap: usize = 8192;
var max_chunk_cached: ?usize = null;
extern "c" fn fopen(path: [*:0]const u8, mode: [*:0]const u8) ?*anyopaque;
extern "c" fn fwrite(ptr: *const anyopaque, size: usize, nmemb: usize, stream: *anyopaque) usize;
extern "c" fn fclose(stream: *anyopaque) c_int;

pub fn parseLogitsDumpStep(raw: ?[]const u8) usize {
    const s = raw orelse return 0;
    if (std.mem.eql(u8, s, "prefill") or std.mem.eql(u8, s, "0")) return 0;
    if (std.mem.eql(u8, s, "decode1")) return 1;
    if (std.mem.eql(u8, s, "verify16")) return 16;
    const x = std.fmt.parseInt(usize, s, 10) catch return 0;
    return if (x >= 1 and x <= 32) x else 0;
}

pub fn formatVerifyPrices(widths: []const usize, ms_all: []const f64, cap: usize, buf: []u8) ![]const u8 {
    const targets: []const usize = if (cap <= 16)
        &.{ 1, 2, 4, 8, 12, 16 }
    else if (cap <= 32)
        &.{ 1, 2, 4, 8, 12, 16, 24, 32 }
    else
        &.{ 1, 4, 8, 16, 24, 32, 48, 64 };
    var pos: usize = 0;
    for (targets) |tw| {
        var found: ?usize = null;
        for (widths, 0..) |w, wi| {
            if (w == tw) {
                found = wi;
                break;
            }
        }
        if (found) |wi| {
            const sep: []const u8 = if (pos == 0) "" else " ";
            const part = try std.fmt.bufPrint(buf[pos..], "{s}{d}:{d:.2}", .{ sep, tw, ms_all[wi] });
            pos += part.len;
        }
    }
    if (cap > 16) {
        const tail = try std.fmt.bufPrint(buf[pos..], " (cap={d})", .{cap});
        pos += tail.len;
    }
    return buf[0..pos];
}

pub fn parseMaxChunk(raw: ?[]const u8) ?usize {
    const s = raw orelse return null;
    const x = std.fmt.parseInt(usize, s, 10) catch return null;
    return switch (x) {
        2048, 4096, 8192 => x,
        else => null,
    };
}

pub fn maxChunk() usize {
    if (max_chunk_cached) |v| return v;
    const v = parseMaxChunk(sys.getenv("TF_EXL3_MAX_CHUNK")) orelse max_chunk_default;
    max_chunk_cached = v;
    return v;
}

pub fn parseTreeOn(raw: ?[]const u8) bool {
    const s = raw orelse return false;
    return std.mem.eql(u8, s, "1") or std.mem.eql(u8, s, "on") or std.mem.eql(u8, s, "true");
}

pub fn parseSampleOn(raw: ?[]const u8) bool {
    const s = raw orelse return false;
    return std.mem.eql(u8, s, "1") or std.mem.eql(u8, s, "on") or std.mem.eql(u8, s, "true");
}

pub fn sampleRequested(sample_on: bool, sampling: ?lanes.Sampling) bool {
    if (!sample_on) return false;
    const x = sampling orelse return false;
    return x.temperature > 0;
}
const verify_tile_rows: usize = 32;
const batch_tile_rows: usize = 16;
const default_taps = [_]u32{ 1, 13, 25, 37, 49 };
const draft_prior = [_]f64{ 0.85, 0.80, 0.75, 0.70, 0.65, 0.60, 0.55, 0.50, 0.45, 0.41, 0.37, 0.33, 0.30, 0.27, 0.24 };

pub fn refusal(o: api.Open) ?[]const u8 {
    return if (o.tp != 1) tp_refusal else null;
}

pub const Loaded = struct {
    backend: Backend,
    facts: lanes.Model,
    rows: u32,
    drafter: ?lanes.drafter.Drafter = null,
    ctx: *anyopaque,
    deinit: *const fn (*anyopaque) void,
    streams: usize,
    startup: []const u8,
    offer: serve.Offer,
};

const Refused = error{Refused};

fn refuse(a: Allocator, problem: *[]const u8, comptime fmt: []const u8, args: anytype) Refused {
    problem.* = std.fmt.allocPrint(a, fmt, args) catch fmt;
    return error.Refused;
}

fn readText(a: Allocator, io: std.Io, dir: []const u8, name: []const u8, limit: usize) ![]u8 {
    const path = try std.fs.path.join(a, &.{ dir, name });
    return std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(limit));
}

const SlotState = struct {
    stream: ?*Stream = null,
    active_pos: usize = 0,
    last_tok: u32 = 0,
};

pub const StreamSlots = struct {
    cap: usize = 1,
    items: [max_streams]SlotState = @splat(.{}),

    pub fn init(cap: usize) !StreamSlots {
        try taps_mod.checkSlot(cap, 0);
        return .{ .cap = cap };
    }

    pub fn acquire(st: *StreamSlots, s: *Stream) !usize {
        for (st.items[0..st.cap], 0..) |entry, i| {
            if (entry.stream == s) return i;
        }
        for (st.items[0..st.cap], 0..) |*entry, i| {
            if (entry.stream == null) {
                entry.* = .{ .stream = s };
                return i;
            }
        }
        return error.TooManyStreams;
    }

    pub fn find(st: *const StreamSlots, s: *Stream) ?usize {
        for (st.items[0..st.cap], 0..) |entry, i| {
            if (entry.stream == s) return i;
        }
        return null;
    }

    pub fn release(st: *StreamSlots, s: *Stream) ?usize {
        const idx = st.find(s) orelse return null;
        st.items[idx] = .{};
        return idx;
    }

    pub fn activeCount(st: *const StreamSlots) usize {
        var n: usize = 0;
        for (st.items[0..st.cap]) |entry| if (entry.stream != null) {
            n += 1;
        };
        return n;
    }
};

pub fn backendFacts(logits_rows_cap: usize, n_streams: usize) lanes.Model {
    return .{
        .exact_width = @intCast(logits_rows_cap),
        .drafts = 0,
        .max_streams = @intCast(n_streams),
        .hidden_rows = n_streams > 1,
        .plain_share = n_streams > 1 and logits_rows_cap == 1,
        .batch_rows = if (n_streams > 1) @intCast(n_streams * logits_rows_cap) else 0,
        .streams_exact = true,
    };
}

pub fn drafterBitsMode(bits: u8) []const u8 {
    return if (bits == 0) "bf16" else if (bits == 4) "4" else if (bits == 8) "8" else "unknown";
}

pub fn drafterBitsFromOpen(o: anytype) u8 {
    return if (@hasField(@TypeOf(o), "drafter_bits")) o.drafter_bits else 4;
}

fn positionsContiguous(positions: []const u64) bool {
    if (positions.len <= 1) return true;
    const p0 = positions[0];
    for (positions[1..], 1..) |p, i| if (p != p0 + i) return false;
    return true;
}

const Engine = struct {
    gpa: Allocator,
    driver: hip.Runtime,
    ctx: hip.Context,
    lib: hip.Launcher,
    stream: hip.Stream,
    weights: load.Weights,
    kv: fwd.KvCache,
    arena: hip.Arena,
    ids_buf: hip.DeviceBuffer,
    logits_buf: hip.DeviceBuffer,
    logits_bf16: ?hip.DeviceBuffer = null,
    drawer: ?serve.draw.Drawer = null,
    sample_on: bool = false,
    tok_buf: hip.DeviceBuffer,
    logits_rows_cap: usize = 1,
    max_batch_rows: usize = 1,
    logits_host: []f32 = &.{},
    logits_dump_path: ?[]u8 = null,
    logits_dump_step: usize = 0,
    context: usize,
    device_index: i32 = 0,
    tap_ring: ?taps_mod.TapRing = null,
    tap_rows: usize = 0,
    draft_taps: serve.draft_config.Taps = .{},
    draft2b: ?head_screen_mod.Draft2b = null,
    draft: ?*serve.draft.Draft = null,
    target_graph: ?target_graph_mod.TargetGraph = null,
    ids_host: ?hip.HostBuffer = null,
    tok_host: ?hip.HostBuffer = null,
    pos_host: ?hip.HostBuffer = null,
    pos_buf: ?hip.DeviceBuffer = null,
    tree_on: bool = false,
    tree_host: ?hip.HostBuffer = null,
    tree_buf: ?hip.DeviceBuffer = null,
    draft_active: bool = false,
    logits_owner: ?usize = null,
    slots: StreamSlots = .{},
    next_handle: u64 = 1,
    tokens_by_handle: std.AutoHashMapUnmanaged(u64, u32) = .empty,
    startup: []u8,

    fn deinit(e: *Engine) void {
        if (e.target_graph) |*tg| {
            e.stream.synchronize() catch {};
            tg.deinit();
        }
        if (e.draft) |d| d.deinit();
        if (e.draft2b) |*sc| sc.deinit();
        if (e.tap_ring) |*tr| tr.deinit();
        e.tokens_by_handle.deinit(e.gpa);
        if (e.tree_buf) |*db| db.free();
        if (e.tree_host) |*hb| hb.free();
        if (e.pos_buf) |*db| db.free();
        if (e.pos_host) |*hb| hb.free();
        if (e.tok_host) |*hb| hb.free();
        if (e.ids_host) |*hb| hb.free();
        e.tok_buf.free();
        if (e.logits_dump_path) |p| e.gpa.free(p);
        if (e.logits_host.len > 0) e.gpa.free(e.logits_host);
        if (e.drawer) |*dr| dr.deinit();
        if (e.logits_bf16) |*db| db.free();
        e.logits_buf.free();
        e.ids_buf.free();
        e.arena.deinit();
        e.kv.deinit();
        e.weights.deinit();
        e.stream.deinit();
        e.lib.unload();
        e.ctx.deinit();
        e.driver.close();
        e.gpa.free(e.startup);
        e.gpa.destroy(e);
    }

    fn makeOps(e: *Engine, prefill_mode: bool) hip.ops.Ops {
        return .{
            .l = &e.lib,
            .bf16 = true,
            .stream = e.stream.handle,
            .arena = &e.arena,
            .prefill = prefill_mode,
            .window = !prefill_mode,
        };
    }

    fn samplingOn(e: *const Engine, s: *const Stream) bool {
        return sampleRequested(e.sample_on, s.sampling);
    }

    fn drawSampledRows(e: *Engine, reqs: []const serve.draw.Request, out: []u32) !void {
        const rows = reqs.len;
        const vocab = e.weights.cfg.vocab;
        const bf16_buf = e.logits_bf16 orelse return error.InvalidLogits;
        const dr = if (e.drawer) |*d| d else return error.InvalidLogits;
        e.arena.reset();
        const ops = e.makeOps(false);
        try ops.cast(.{ .ptr = e.logits_buf.base(), .kind = .f32 }, .{ .ptr = bf16_buf.base(), .kind = .bf16 }, rows * vocab);
        try dr.draw(ops, e.stream, .{ .ptr = bf16_buf.base(), .kind = .bf16 }, reqs, out, false);
    }

    fn opsForDraft(ctx: *anyopaque, arena: *hip.Arena) hip.ops.Ops {
        const e = of(ctx);
        return .{
            .l = &e.lib,
            .bf16 = true,
            .stream = e.stream.handle,
            .arena = arena,
            .prefill = false,
            .window = false,
            .draft = true,
        };
    }

    fn screenedHeadForDraft(ctx: *anyopaque, o: hip.ops.Ops, x: hip.ops.Tensor, rows: usize) anyerror!?hip.ops.Tensor {
        const e = of(ctx);
        const sc = if (e.draft2b) |*s| s else return null;
        return sc.screenedDraft(o, e.weights.lm_head, x, rows);
    }

    fn screenedTopkForDraft(ctx: *anyopaque, o: hip.ops.Ops, x: hip.ops.Tensor, rows: usize, topk: usize, oid: u64, ovl: u64) anyerror!bool {
        const e = of(ctx);
        const sc = if (e.draft2b) |*s| s else return false;
        return sc.screenedDraftTopk(o, e.weights.lm_head, x, rows, topk, oid, ovl);
    }

    fn needsSlidingStage(e: *const Engine, rows: usize, pos0: usize) bool {
        if (rows <= 1 or e.weights.cfg.window == 0) return false;
        return fwd.needsSlidingStage(e.weights.cfg.window, rows, pos0, @min(e.context, e.weights.cfg.window + 1));
    }

    fn canCapture(e: *const Engine, rows: usize, pos0: usize) bool {
        _ = pos0;
        if (e.target_graph == null or e.ids_host == null or e.tok_host == null or e.pos_host == null or e.pos_buf == null) return false;
        if (!target_graph_mod.isGraphRowBucket(rows)) return false;
        return true;
    }

    fn runIdsOpts(
        e: *Engine,
        slot: usize,
        ids: []const u32,
        pos0: usize,
        prefill_mode: bool,
        last_only: bool,
        opts: fwd.Options,
    ) !u32 {
        try taps_mod.checkSlot(e.slots.cap, slot);
        if (ids.len == 0 or pos0 + ids.len > e.context) return error.ContextOverflow;
        if (ids.len > maxChunk()) return error.ChunkTooWide;
        const head_rows: usize = if (last_only) 1 else ids.len;
        if (opts.emit_logits and head_rows > e.logits_rows_cap) return error.LogitsOverflow;
        var fwd_opts = opts;
        fwd_opts.stream_slot = slot;
        if (!prefill_mode and fwd_opts.emit_logits and fwd_opts.tap_skip_rows == 0 and !fwd_opts.kv_only_final_layer and e.canCapture(ids.len, pos0)) {
            const tg = &e.target_graph.?;
            try tg.beforeRound(e.stream);
            const ih = e.ids_host.?;
            const th = e.tok_host.?;
            const ph = e.pos_host.?;
            const splits = if (hip.launches.muse_glimmer.wmmaAttnOn()) hip.launches.muse_glimmer.wmmaVerifySplits(pos0 + ids.len) else hip.launches.muse_glimmer.graphSplitsBucket(pos0 + ids.len);
            const sliding_stage = e.needsSlidingStage(ids.len, pos0);
            const ids_dst = ih.slice(i32);
            for (ids, 0..) |tok, i| ids_dst[i] = @intCast(tok);
            ph.slice(i32)[0] = @intCast(pos0);
            const Ctx = struct {
                eng: *Engine,
                pos0: usize,
                rows: usize,
                head_rows: usize,
                last_only: bool,
                splits: usize,
                sliding_stage: bool,
                opts: fwd.Options,
                ih_view: hip.HostBuffer,
                th_view: hip.HostBuffer,
                ph_view: hip.HostBuffer,
                pub fn save(c: @This()) usize {
                    return c.eng.arena.used;
                }
                pub fn restore(c: @This(), mark: usize) void {
                    c.eng.arena.used = mark;
                }
                fn body(c: @This()) anyerror!void {
                    const eng = c.eng;
                    eng.arena.reset();
                    try eng.ids_buf.uploadAsync(0, c.ih_view, eng.stream);
                    try eng.pos_buf.?.uploadAsync(0, c.ph_view, eng.stream);
                    var opts_g = c.opts;
                    opts_g.pos0_dev = eng.pos_buf.?.base();
                    opts_g.attn_splits = c.splits;
                    opts_g.sliding_stage = c.sliding_stage;
                    try fwd.forwardOpts(eng.makeOps(false), &eng.weights, &eng.kv, eng.ids_buf.base(), c.pos0, c.rows, eng.logits_buf.base(), c.last_only, opts_g);
                    const parts = hip.launches.muse_glimmer.argmaxPartCount(eng.weights.cfg.vocab);
                    const part_v: u64 = if (parts > 1) try eng.arena.of(f32, c.head_rows * parts) else 0;
                    const part_i: u64 = if (parts > 1) try eng.arena.of(i32, c.head_rows * parts) else 0;
                    try hip.launches.muse_glimmer.argmaxParts(&eng.lib, eng.logits_buf.base(), part_v, part_i, eng.tok_buf.base(), c.head_rows, eng.weights.cfg.vocab, parts, eng.stream.handle);
                    try eng.tok_buf.downloadAsync(0, c.th_view, eng.stream);
                }
            };
            try tg.submit(void, .{ .phase = .head, .rows = ids.len, .slot = @intCast(slot), .taps = fwd_opts.taps != null, .last_only = last_only, .splits = @intCast(splits), .sliding_stage = sliding_stage }, e.stream, Ctx{
                .eng = e,
                .pos0 = pos0,
                .rows = ids.len,
                .head_rows = head_rows,
                .last_only = last_only,
                .splits = splits,
                .sliding_stage = sliding_stage,
                .opts = fwd_opts,
                .ih_view = ih.view(0, ids.len * 4),
                .th_view = th.view(0, head_rows * 4),
                .ph_view = ph.view(0, 4),
            }, Ctx.body);
            try e.stream.synchronizeSpin();
            tg.afterRead();
            e.logits_owner = slot;
            return @intCast(th.slice(i32)[head_rows - 1]);
        }
        if (e.target_graph) |*tg| try tg.beforeRound(e.stream);
        var i32_buf: [max_chunk_cap]i32 = undefined;
        for (ids, 0..) |tok, i| i32_buf[i] = @intCast(tok);
        try e.ids_buf.upload(0, std.mem.sliceAsBytes(i32_buf[0..ids.len]));
        e.arena.reset();
        try fwd.forwardOpts(e.makeOps(prefill_mode), &e.weights, &e.kv, e.ids_buf.base(), pos0, ids.len, e.logits_buf.base(), last_only, fwd_opts);
        if (!fwd_opts.emit_logits) return 0;
        e.logits_owner = slot;
        const parts = hip.launches.muse_glimmer.argmaxPartCount(e.weights.cfg.vocab);
        const part_v: u64 = if (parts > 1) try e.arena.of(f32, head_rows * parts) else 0;
        const part_i: u64 = if (parts > 1) try e.arena.of(i32, head_rows * parts) else 0;
        try hip.launches.muse_glimmer.argmaxParts(&e.lib, e.logits_buf.base(), part_v, part_i, e.tok_buf.base(), head_rows, e.weights.cfg.vocab, parts, e.stream.handle);
        try e.stream.synchronizeSpin();
        var out_id: [1]i32 = undefined;
        try e.tok_buf.download((head_rows - 1) * 4, std.mem.sliceAsBytes(&out_id));
        if (e.target_graph) |*tg| tg.afterRead();
        return @intCast(out_id[0]);
    }

    fn ensureLogitsHost(e: *Engine, count: usize) ![]f32 {
        if (e.logits_host.len < count) {
            const cap = @max(count, e.logits_rows_cap * e.weights.cfg.vocab);
            const buf = try e.gpa.alloc(f32, cap);
            if (e.logits_host.len > 0) e.gpa.free(e.logits_host);
            e.logits_host = buf;
        }
        return e.logits_host[0..count];
    }

    fn runVerifyTileMasked(e: *Engine, slot: usize, ids: []const u32, pos0: usize, masks: []const u32, sampled: []u32) !void {
        try taps_mod.checkSlot(e.slots.cap, slot);
        if (ids.len == 0 or pos0 + ids.len > e.context) return error.ContextOverflow;
        if (ids.len > e.logits_rows_cap or ids.len > maxChunk()) return error.ChunkTooWide;
        const vocab = e.weights.cfg.vocab;
        const words = (vocab + 31) / 32;
        if (masks.len != ids.len * words) return error.InvalidGrammarMasks;
        if (e.target_graph) |*tg| try tg.beforeRound(e.stream);
        var i32_buf: [verify_tile_rows]i32 = undefined;
        for (ids, 0..) |tok, i| i32_buf[i] = @intCast(tok);
        try e.ids_buf.upload(0, std.mem.sliceAsBytes(i32_buf[0..ids.len]));
        e.arena.reset();
        const tap_ptr: ?*const taps_mod.TapRing = if (e.draft_active) (if (e.tap_ring) |*tr| tr else null) else null;
        try fwd.forwardOpts(e.makeOps(false), &e.weights, &e.kv, e.ids_buf.base(), pos0, ids.len, e.logits_buf.base(), false, .{
            .taps = tap_ptr,
            .tap_skip_rows = 0,
            .kv_only_final_layer = false,
            .emit_logits = true,
            .stream_slot = slot,
        });
        e.logits_owner = null;
        if (e.draft_active) if (e.tap_ring) |*tr| try tr.noteWrite(slot, pos0, ids.len);
        try e.stream.synchronize();
        const rows_buf = try e.ensureLogitsHost(ids.len * vocab);
        try e.logits_buf.download(0, std.mem.sliceAsBytes(rows_buf));
        if (e.target_graph) |*tg| tg.afterRead();
        for (0..ids.len) |r| {
            const row = rows_buf[r * vocab .. (r + 1) * vocab];
            const mask = masks[r * words .. (r + 1) * words];
            sampled[r] = try pickAllowedF32(row, mask);
        }
    }

    fn runVerifyRowMasked(e: *Engine, slot: usize, tok: u32, pos: usize, mask: []const u32, tap_ptr: ?*const taps_mod.TapRing) !u32 {
        try taps_mod.checkSlot(e.slots.cap, slot);
        const vocab = e.weights.cfg.vocab;
        const words = (vocab + 31) / 32;
        if (mask.len != words) return error.InvalidGrammarMasks;
        if (pos + 1 > e.context) return error.ContextOverflow;
        if (e.target_graph) |*tg| try tg.beforeRound(e.stream);
        var i32_buf: [1]i32 = .{@intCast(tok)};
        try e.ids_buf.upload(0, std.mem.sliceAsBytes(&i32_buf));
        e.arena.reset();
        try fwd.forwardOpts(e.makeOps(false), &e.weights, &e.kv, e.ids_buf.base(), pos, 1, e.logits_buf.base(), true, .{ .taps = tap_ptr, .stream_slot = slot });
        e.logits_owner = slot;
        try e.stream.synchronize();
        const row = try e.ensureLogitsHost(vocab);
        try e.logits_buf.download(0, std.mem.sliceAsBytes(row));
        if (e.target_graph) |*tg| tg.afterRead();
        return pickAllowedF32(row, mask);
    }

    fn runVerifyTile(e: *Engine, slot: usize, ids: []const u32, pos0: usize, sampled: []u32, need_argmax: bool) !void {
        try taps_mod.checkSlot(e.slots.cap, slot);
        if (ids.len == 0 or pos0 + ids.len > e.context) return error.ContextOverflow;
        if (ids.len > e.logits_rows_cap or ids.len > maxChunk()) return error.ChunkTooWide;
        const tap_ptr: ?*const taps_mod.TapRing = if (e.draft_active) (if (e.tap_ring) |*tr| tr else null) else null;
        if (e.canCapture(ids.len, pos0)) {
            const tg = &e.target_graph.?;
            try tg.beforeRound(e.stream);
            const ih = e.ids_host.?;
            const th = e.tok_host.?;
            const ph = e.pos_host.?;
            const splits = if (hip.launches.muse_glimmer.wmmaAttnOn()) hip.launches.muse_glimmer.wmmaVerifySplits(pos0 + ids.len) else hip.launches.muse_glimmer.graphSplitsBucket(pos0 + ids.len);
            const sliding_stage = e.needsSlidingStage(ids.len, pos0);
            const ids_dst = ih.slice(i32);
            for (ids, 0..) |tok, i| ids_dst[i] = @intCast(tok);
            ph.slice(i32)[0] = @intCast(pos0);
            const Ctx = struct {
                eng: *Engine,
                slot: usize,
                pos0: usize,
                rows: usize,
                splits: usize,
                sliding_stage: bool,
                tap_ptr: ?*const taps_mod.TapRing,
                need_argmax: bool,
                ih_view: hip.HostBuffer,
                th_view: hip.HostBuffer,
                ph_view: hip.HostBuffer,
                pub fn save(c: @This()) usize {
                    return c.eng.arena.used;
                }
                pub fn restore(c: @This(), mark: usize) void {
                    c.eng.arena.used = mark;
                }
                fn body(c: @This()) anyerror!void {
                    const eng = c.eng;
                    eng.arena.reset();
                    try eng.ids_buf.uploadAsync(0, c.ih_view, eng.stream);
                    try eng.pos_buf.?.uploadAsync(0, c.ph_view, eng.stream);
                    try fwd.forwardOpts(eng.makeOps(false), &eng.weights, &eng.kv, eng.ids_buf.base(), c.pos0, c.rows, eng.logits_buf.base(), false, .{
                        .taps = c.tap_ptr,
                        .tap_skip_rows = 0,
                        .kv_only_final_layer = false,
                        .emit_logits = true,
                        .stream_slot = c.slot,
                        .pos0_dev = eng.pos_buf.?.base(),
                        .attn_splits = c.splits,
                        .sliding_stage = c.sliding_stage,
                    });
                    if (c.need_argmax) {
                        const parts = hip.launches.muse_glimmer.argmaxPartCount(eng.weights.cfg.vocab);
                        const part_v: u64 = if (parts > 1) try eng.arena.of(f32, c.rows * parts) else 0;
                        const part_i: u64 = if (parts > 1) try eng.arena.of(i32, c.rows * parts) else 0;
                        try hip.launches.muse_glimmer.argmaxParts(&eng.lib, eng.logits_buf.base(), part_v, part_i, eng.tok_buf.base(), c.rows, eng.weights.cfg.vocab, parts, eng.stream.handle);
                        try eng.tok_buf.downloadAsync(0, c.th_view, eng.stream);
                    }
                }
            };
            try tg.submit(void, .{ .phase = .verify, .rows = ids.len, .slot = @intCast(slot), .taps = tap_ptr != null, .last_only = false, .splits = @intCast(splits), .sliding_stage = sliding_stage, .argmax = need_argmax }, e.stream, Ctx{
                .eng = e,
                .slot = slot,
                .pos0 = pos0,
                .rows = ids.len,
                .splits = splits,
                .sliding_stage = sliding_stage,
                .tap_ptr = tap_ptr,
                .need_argmax = need_argmax,
                .ih_view = ih.view(0, ids.len * 4),
                .th_view = th.view(0, ids.len * 4),
                .ph_view = ph.view(0, 4),
            }, Ctx.body);
            e.logits_owner = null;
            if (e.draft_active) if (e.tap_ring) |*tr| try tr.noteWrite(slot, pos0, ids.len);
            if (need_argmax) {
                try e.stream.synchronizeSpin();
                tg.afterRead();
                const out_ids = th.slice(i32);
                for (out_ids[0..ids.len], sampled[0..ids.len]) |id, *dst| dst.* = @intCast(id);
            }
            return;
        }
        if (e.target_graph) |*tg| try tg.beforeRound(e.stream);
        var i32_buf: [verify_tile_rows]i32 = undefined;
        for (ids, 0..) |tok, i| i32_buf[i] = @intCast(tok);
        try e.ids_buf.upload(0, std.mem.sliceAsBytes(i32_buf[0..ids.len]));
        e.arena.reset();
        try fwd.forwardOpts(e.makeOps(false), &e.weights, &e.kv, e.ids_buf.base(), pos0, ids.len, e.logits_buf.base(), false, .{
            .taps = tap_ptr,
            .tap_skip_rows = 0,
            .kv_only_final_layer = false,
            .emit_logits = true,
            .stream_slot = slot,
        });
        e.logits_owner = null;
        if (e.draft_active) if (e.tap_ring) |*tr| try tr.noteWrite(slot, pos0, ids.len);
        if (need_argmax) {
            const parts = hip.launches.muse_glimmer.argmaxPartCount(e.weights.cfg.vocab);
            const part_v: u64 = if (parts > 1) try e.arena.of(f32, ids.len * parts) else 0;
            const part_i: u64 = if (parts > 1) try e.arena.of(i32, ids.len * parts) else 0;
            try hip.launches.muse_glimmer.argmaxParts(&e.lib, e.logits_buf.base(), part_v, part_i, e.tok_buf.base(), ids.len, e.weights.cfg.vocab, parts, e.stream.handle);
            try e.stream.synchronizeSpin();
            var out_ids: [verify_tile_rows]i32 = undefined;
            try e.tok_buf.download(0, std.mem.sliceAsBytes(out_ids[0..ids.len]));
            if (e.target_graph) |*tg| tg.afterRead();
            for (out_ids[0..ids.len], sampled[0..ids.len]) |id, *dst| dst.* = @intCast(id);
        }
    }

    fn runVerifyTreeTile(e: *Engine, slot: usize, ids: []const u32, tab: []const [tree_mod.stride]i32, pos0: usize, sampled: []u32, need_argmax: bool) !void {
        try taps_mod.checkSlot(e.slots.cap, slot);
        if (e.kv.fmt != .bf16) return error.TreeNeedsBf16Kv;
        if (ids.len == 0 or ids.len > tree_mod.max_rows or tab.len != ids.len) return error.BadTree;
        if (pos0 + ids.len > e.context) return error.ContextOverflow;
        if (ids.len > e.logits_rows_cap or ids.len > maxChunk()) return error.ChunkTooWide;
        const tap_ptr: ?*const taps_mod.TapRing = if (e.draft_active) (if (e.tap_ring) |*tr| tr else null) else null;
        const th_tree = e.tree_host orelse return error.TreeNotAllocated;
        const tb_tree = e.tree_buf orelse return error.TreeNotAllocated;
        const tree_bytes = ids.len * tree_mod.stride * 4;
        @memcpy(th_tree.bytes[0..tree_bytes], std.mem.sliceAsBytes(tab));
        if (e.canCapture(ids.len, pos0)) {
            const tg = &e.target_graph.?;
            try tg.beforeRound(e.stream);
            const ih = e.ids_host.?;
            const th = e.tok_host.?;
            const ph = e.pos_host.?;
            const splits = hip.launches.muse_glimmer.wmmaVerifySplits(pos0 + ids.len);
            const sliding_stage = e.needsSlidingStage(ids.len, pos0);
            const ids_dst = ih.slice(i32);
            for (ids, 0..) |tok, i| ids_dst[i] = @intCast(tok);
            ph.slice(i32)[0] = @intCast(pos0);
            const Ctx = struct {
                eng: *Engine,
                slot: usize,
                pos0: usize,
                rows: usize,
                splits: usize,
                sliding_stage: bool,
                tap_ptr: ?*const taps_mod.TapRing,
                need_argmax: bool,
                ih_view: hip.HostBuffer,
                th_view: hip.HostBuffer,
                ph_view: hip.HostBuffer,
                tree_view: hip.HostBuffer,
                pub fn save(c: @This()) usize {
                    return c.eng.arena.used;
                }
                pub fn restore(c: @This(), mark: usize) void {
                    c.eng.arena.used = mark;
                }
                fn body(c: @This()) anyerror!void {
                    const eng = c.eng;
                    eng.arena.reset();
                    try eng.ids_buf.uploadAsync(0, c.ih_view, eng.stream);
                    try eng.pos_buf.?.uploadAsync(0, c.ph_view, eng.stream);
                    try eng.tree_buf.?.uploadAsync(0, c.tree_view, eng.stream);
                    try fwd.forwardOpts(eng.makeOps(false), &eng.weights, &eng.kv, eng.ids_buf.base(), c.pos0, c.rows, eng.logits_buf.base(), false, .{
                        .taps = c.tap_ptr,
                        .tap_skip_rows = 0,
                        .kv_only_final_layer = false,
                        .emit_logits = true,
                        .stream_slot = c.slot,
                        .pos0_dev = eng.pos_buf.?.base(),
                        .attn_splits = c.splits,
                        .sliding_stage = c.sliding_stage,
                        .tree = eng.tree_buf.?.base(),
                    });
                    if (c.need_argmax) {
                        const parts = hip.launches.muse_glimmer.argmaxPartCount(eng.weights.cfg.vocab);
                        const part_v: u64 = if (parts > 1) try eng.arena.of(f32, c.rows * parts) else 0;
                        const part_i: u64 = if (parts > 1) try eng.arena.of(i32, c.rows * parts) else 0;
                        try hip.launches.muse_glimmer.argmaxParts(&eng.lib, eng.logits_buf.base(), part_v, part_i, eng.tok_buf.base(), c.rows, eng.weights.cfg.vocab, parts, eng.stream.handle);
                        try eng.tok_buf.downloadAsync(0, c.th_view, eng.stream);
                    }
                }
            };
            try tg.submit(void, .{ .phase = .verify, .rows = ids.len, .slot = @intCast(slot), .taps = tap_ptr != null, .last_only = false, .splits = @intCast(splits), .sliding_stage = sliding_stage, .tree = true, .argmax = need_argmax }, e.stream, Ctx{
                .eng = e,
                .slot = slot,
                .pos0 = pos0,
                .rows = ids.len,
                .splits = splits,
                .sliding_stage = sliding_stage,
                .tap_ptr = tap_ptr,
                .need_argmax = need_argmax,
                .ih_view = ih.view(0, ids.len * 4),
                .th_view = th.view(0, ids.len * 4),
                .ph_view = ph.view(0, 4),
                .tree_view = th_tree.view(0, tree_bytes),
            }, Ctx.body);
            e.logits_owner = null;
            if (e.draft_active) if (e.tap_ring) |*tr| try tr.noteWrite(slot, pos0, ids.len);
            if (need_argmax) {
                try e.stream.synchronizeSpin();
                tg.afterRead();
                const out_ids = th.slice(i32);
                for (out_ids[0..ids.len], sampled[0..ids.len]) |id, *dst| dst.* = @intCast(id);
            }
            return;
        }
        if (e.target_graph) |*tg| try tg.beforeRound(e.stream);
        var i32_buf: [verify_tile_rows]i32 = undefined;
        for (ids, 0..) |tok, i| i32_buf[i] = @intCast(tok);
        try e.ids_buf.upload(0, std.mem.sliceAsBytes(i32_buf[0..ids.len]));
        try tb_tree.upload(0, std.mem.sliceAsBytes(tab));
        e.arena.reset();
        try fwd.forwardOpts(e.makeOps(false), &e.weights, &e.kv, e.ids_buf.base(), pos0, ids.len, e.logits_buf.base(), false, .{
            .taps = tap_ptr,
            .tap_skip_rows = 0,
            .kv_only_final_layer = false,
            .emit_logits = true,
            .stream_slot = slot,
            .tree = tb_tree.base(),
        });
        e.logits_owner = null;
        if (e.draft_active) if (e.tap_ring) |*tr| try tr.noteWrite(slot, pos0, ids.len);
        if (need_argmax) {
            const parts = hip.launches.muse_glimmer.argmaxPartCount(e.weights.cfg.vocab);
            const part_v: u64 = if (parts > 1) try e.arena.of(f32, ids.len * parts) else 0;
            const part_i: u64 = if (parts > 1) try e.arena.of(i32, ids.len * parts) else 0;
            try hip.launches.muse_glimmer.argmaxParts(&e.lib, e.logits_buf.base(), part_v, part_i, e.tok_buf.base(), ids.len, e.weights.cfg.vocab, parts, e.stream.handle);
            try e.stream.synchronizeSpin();
            var out_ids: [verify_tile_rows]i32 = undefined;
            try e.tok_buf.download(0, std.mem.sliceAsBytes(out_ids[0..ids.len]));
            if (e.target_graph) |*tg| tg.afterRead();
            for (out_ids[0..ids.len], sampled[0..ids.len]) |id, *dst| dst.* = @intCast(id);
        }
    }

    fn runVerifyTreeTileMasked(e: *Engine, slot: usize, ids: []const u32, tab: []const [tree_mod.stride]i32, pos0: usize, masks: []const u32, sampled: []u32) !void {
        try taps_mod.checkSlot(e.slots.cap, slot);
        if (e.kv.fmt != .bf16) return error.TreeNeedsBf16Kv;
        if (ids.len == 0 or ids.len > tree_mod.max_rows or tab.len != ids.len) return error.BadTree;
        if (pos0 + ids.len > e.context) return error.ContextOverflow;
        if (ids.len > e.logits_rows_cap or ids.len > maxChunk()) return error.ChunkTooWide;
        const vocab = e.weights.cfg.vocab;
        const words = (vocab + 31) / 32;
        if (masks.len != ids.len * words) return error.InvalidGrammarMasks;
        const tb_tree = e.tree_buf orelse return error.TreeNotAllocated;
        if (e.target_graph) |*tg| try tg.beforeRound(e.stream);
        var i32_buf: [verify_tile_rows]i32 = undefined;
        for (ids, 0..) |tok, i| i32_buf[i] = @intCast(tok);
        try e.ids_buf.upload(0, std.mem.sliceAsBytes(i32_buf[0..ids.len]));
        try tb_tree.upload(0, std.mem.sliceAsBytes(tab));
        e.arena.reset();
        const tap_ptr: ?*const taps_mod.TapRing = if (e.draft_active) (if (e.tap_ring) |*tr| tr else null) else null;
        try fwd.forwardOpts(e.makeOps(false), &e.weights, &e.kv, e.ids_buf.base(), pos0, ids.len, e.logits_buf.base(), false, .{
            .taps = tap_ptr,
            .tap_skip_rows = 0,
            .kv_only_final_layer = false,
            .emit_logits = true,
            .stream_slot = slot,
            .tree = tb_tree.base(),
        });
        e.logits_owner = null;
        if (e.draft_active) if (e.tap_ring) |*tr| try tr.noteWrite(slot, pos0, ids.len);
        try e.stream.synchronize();
        const rows_buf = try e.ensureLogitsHost(ids.len * vocab);
        try e.logits_buf.download(0, std.mem.sliceAsBytes(rows_buf));
        if (e.target_graph) |*tg| tg.afterRead();
        for (0..ids.len) |r| {
            const row = rows_buf[r * vocab .. (r + 1) * vocab];
            const mask = masks[r * words .. (r + 1) * words];
            sampled[r] = try pickAllowedF32(row, mask);
        }
    }

    fn priceBatchRows(e: *Engine, ids: []const u32, pos0: usize) !void {
        var segs: [max_streams]fwd.BatchSeg = undefined;
        const ns = try packEvenSegs(e.slots.cap, ids.len, pos0, e.logits_rows_cap, &segs);
        var ib: [max_streams * batch_tile_rows]i32 = undefined;
        for (ids, 0..) |tok, i| ib[i] = @intCast(tok);
        try e.ids_buf.upload(0, std.mem.sliceAsBytes(ib[0..ids.len]));
        e.arena.reset();
        const tp: ?*const taps_mod.TapRing = if (e.draft_active) (if (e.tap_ring) |*tr| tr else null) else null;
        try fwd.forwardBatch(e.makeOps(false), &e.weights, &e.kv, e.ids_buf.base(), segs[0..ns], ids.len, e.logits_buf.base(), .{ .taps = tp, .emit_logits = true });
        const vocab = e.weights.cfg.vocab;
        const parts = hip.launches.muse_glimmer.argmaxPartCount(vocab);
        const pv: u64 = if (parts > 1) try e.arena.of(f32, ids.len * parts) else 0;
        const pi: u64 = if (parts > 1) try e.arena.of(i32, ids.len * parts) else 0;
        try hip.launches.muse_glimmer.argmaxParts(&e.lib, e.logits_buf.base(), pv, pi, e.tok_buf.base(), ids.len, vocab, parts, e.stream.handle);
        try e.stream.synchronizeSpin();
        try e.tok_buf.download(0, std.mem.sliceAsBytes(ib[0..ids.len]));
        e.logits_owner = null;
    }

    fn priceVerifyWindows(e: *Engine, io: std.Io, d: *serve.draft.Draft) !void {
        var dummy: [256]u32 = undefined;
        for (&dummy, 0..) |*x, i| x.* = @intCast((i + 10) % e.weights.cfg.vocab);
        for (0..e.slots.cap) |sl| _ = try e.runIdsOpts(sl, &dummy, 0, true, true, .{ .emit_logits = false });
        var widths: [16]usize = undefined;
        const nw = priceWidths(e.logits_rows_cap, e.max_batch_rows, &widths);
        var sampled: [verify_tile_rows]u32 = undefined;
        var ms_all: [16]f64 = @splat(0);
        for (widths[0..nw], 0..) |rows, wi| {
            if (rows <= e.logits_rows_cap) try e.runVerifyTile(0, dummy[0..rows], 256, sampled[0..rows], true) else try e.priceBatchRows(dummy[0..rows], 256);
            var best: f64 = std.math.inf(f64);
            for (0..3) |_| {
                const t0 = std.Io.Clock.awake.now(io);
                if (rows <= e.logits_rows_cap) try e.runVerifyTile(0, dummy[0..rows], 256, sampled[0..rows], true) else try e.priceBatchRows(dummy[0..rows], 256);
                best = @min(best, @as(f64, @floatFromInt(t0.durationTo(std.Io.Clock.awake.now(io)).toNanoseconds())) / 1e6);
            }
            ms_all[wi] = best;
            d.setCost(@intCast(rows), best);
        }
        if (e.tap_ring) |*tr| tr.reset();
        for (0..e.slots.cap) |sl| e.slots.items[sl].active_pos = 0;
        e.logits_owner = null;
        var line_buf: [256]u8 = undefined;
        const line = try formatVerifyPrices(widths[0..nw], ms_all[0..nw], e.max_batch_rows, &line_buf);
        std.log.info("muse_glimmer: verify window ms {s}", .{line});
    }

    fn stash(e: *Engine, tok: u32) !u64 {
        const h = e.next_handle;
        e.next_handle += 1;
        try e.tokens_by_handle.put(e.gpa, h, tok);
        return h;
    }

    fn backend(e: *Engine) Backend {
        return .{ .ptr = e, .vtable = &vtable, .keep_full_lone = true };
    }

    const vtable: Backend.VTable = .{
        .prefill = bPrefill,
        .prefill_features = bPrefillFeatures,
        .prepare_features = bPrepareFeatures,
        .features = bFeatures,
        .first = bFirst,
        .first_masked = bFirstMasked,
        .queue = bQueue,
        .read = bRead,
        .verify = bVerify,
        .keep = bKeep,
        .draft = bDraft,
        .release = bRelease,
    };

    fn of(ptr: *anyopaque) *Engine {
        return @ptrCast(@alignCast(ptr));
    }

    fn bPrepareFeatures(ptr: *anyopaque, taps: []const u32) anyerror!void {
        const e = of(ptr);
        const tr = if (e.tap_ring) |*t| t else return error.NoTaps;
        if (!std.mem.eql(u32, taps, tr.list())) return error.TapsMismatch;
        e.draft_active = true;
        tr.reset();
    }

    fn bFeatures(ptr: *anyopaque, s: *Stream, taps: []const u32, start: u64, count: u32) anyerror!Features {
        const e = of(ptr);
        const tr = if (e.tap_ring) |*t| t else return error.NoTaps;
        const slot = e.slots.find(s) orelse return error.UnknownStream;
        return tr.featuresFor(slot, taps, start, count, e.device_index);
    }

    fn dumpPrefillLogits(e: *Engine, slot: usize, prompt: []const u32) !u32 {
        const path = e.logits_dump_path orelse return error.InvalidLogits;
        const fp = fopen(@ptrCast(path.ptr), "wb") orelse return error.OpenFailed;
        defer _ = fclose(fp);
        const vocab = e.weights.cfg.vocab;
        const step = e.logits_dump_step;
        var last_tok: u32 = 0;
        if (e.target_graph) |*tg| try tg.beforeRound(e.stream);
        if (step == 0) {
            const SinkCtx = struct {
                eng: *Engine,
                fp: *anyopaque,
                vocab: usize,
                last_tok: *u32,
                fn write(raw_ctx: *anyopaque, take: usize) anyerror!void {
                    const sc: *@This() = @ptrCast(@alignCast(raw_ctx));
                    try sc.eng.stream.synchronize();
                    const host = try sc.eng.ensureLogitsHost(take * sc.vocab);
                    const bytes = std.mem.sliceAsBytes(host[0 .. take * sc.vocab]);
                    try sc.eng.logits_buf.download(0, bytes);
                    if (fwrite(bytes.ptr, 1, bytes.len, sc.fp) != bytes.len) return error.WriteFailed;
                    sc.last_tok.* = try pickArgmaxF32(host[(take - 1) * sc.vocab .. take * sc.vocab]);
                }
            };
            var sctx: SinkCtx = .{ .eng = e, .fp = fp, .vocab = vocab, .last_tok = &last_tok };
            var i: usize = 0;
            while (i < prompt.len) {
                const end = @min(i + maxChunk(), prompt.len);
                const n = end - i;
                var i32_buf: [max_chunk_cap]i32 = undefined;
                for (prompt[i..end], 0..) |tok, k| i32_buf[k] = @intCast(tok);
                try e.ids_buf.upload(0, std.mem.sliceAsBytes(i32_buf[0..n]));
                e.arena.reset();
                try fwd.forwardOpts(e.makeOps(true), &e.weights, &e.kv, e.ids_buf.base(), i, n, e.logits_buf.base(), false, .{
                    .emit_logits = false,
                    .stream_slot = slot,
                    .logits_dump = .{ .ctx = &sctx, .cap_rows = e.logits_rows_cap, .write = SinkCtx.write },
                });
                i = end;
            }
        } else {
            const tile_cap = @min(step, e.logits_rows_cap);
            var pos: usize = 0;
            while (pos < prompt.len) {
                const take = @min(tile_cap, prompt.len - pos);
                var i32_buf: [verify_tile_rows]i32 = undefined;
                for (prompt[pos .. pos + take], 0..) |tok, k| i32_buf[k] = @intCast(tok);
                try e.ids_buf.upload(0, std.mem.sliceAsBytes(i32_buf[0..take]));
                e.arena.reset();
                try fwd.forwardOpts(e.makeOps(false), &e.weights, &e.kv, e.ids_buf.base(), pos, take, e.logits_buf.base(), false, .{
                    .emit_logits = true,
                    .stream_slot = slot,
                });
                try e.stream.synchronize();
                const host = try e.ensureLogitsHost(take * vocab);
                const bytes = std.mem.sliceAsBytes(host[0 .. take * vocab]);
                try e.logits_buf.download(0, bytes);
                if (fwrite(bytes.ptr, 1, bytes.len, fp) != bytes.len) return error.WriteFailed;
                last_tok = try pickArgmaxF32(host[(take - 1) * vocab .. take * vocab]);
                pos += take;
            }
        }
        e.logits_owner = null;
        return last_tok;
    }

    fn bPrefill(ptr: *anyopaque, s: *Stream) anyerror!void {
        const e = of(ptr);
        const prompt = s.prompt();
        if (prompt.len == 0 or prompt.len >= e.context) return error.ContextOverflow;
        const slot = try e.slots.acquire(s);
        e.slots.items[slot].active_pos = 0;
        if (e.tap_ring) |*tr| try tr.resetSlot(slot);
        if (e.logits_dump_path != null) {
            e.slots.items[slot].last_tok = try e.dumpPrefillLogits(slot, prompt);
            e.slots.items[slot].active_pos = prompt.len;
            return;
        }
        var i: usize = 0;
        while (i < prompt.len) {
            const end = @min(i + maxChunk(), prompt.len);
            const done = end == prompt.len;
            const skip_l51 = prefill_plan.shouldSkipFinalLayerPostKv(done, if (done) 1 else 0, true, e.weights.cfg.layers, false, &.{}, false);
            var tok = try e.runIdsOpts(slot, prompt[i..end], i, true, true, .{
                .kv_only_final_layer = skip_l51,
                .emit_logits = done,
            });
            if (done) {
                if (e.samplingOn(s)) {
                    var out_tok: [1]u32 = undefined;
                    try e.drawSampledRows(&.{.{ .sampling = s.sampling, .position = prompt.len }}, &out_tok);
                    tok = out_tok[0];
                }
                e.slots.items[slot].last_tok = tok;
            }
            i = end;
        }
        e.slots.items[slot].active_pos = prompt.len;
    }

    fn bPrefillFeatures(ptr: *anyopaque, s: *Stream, taps: []const u32, sink: FeatureSink) anyerror!void {
        const e = of(ptr);
        const tr = if (e.tap_ring) |*t| t else return error.NoTaps;
        if (!std.mem.eql(u32, taps, tr.list())) return error.TapsMismatch;
        const prompt = s.prompt();
        if (prompt.len == 0 or prompt.len >= e.context) return error.ContextOverflow;
        const slot = try e.slots.acquire(s);
        e.slots.items[slot].active_pos = 0;
        try tr.resetSlot(slot);
        if (e.logits_dump_path != null) {
            e.slots.items[slot].last_tok = try e.dumpPrefillLogits(slot, prompt);
            e.slots.items[slot].active_pos = prompt.len;
            return;
        }
        var i: usize = 0;
        while (i < prompt.len) {
            const end = @min(i + maxChunk(), prompt.len);
            const done = end == prompt.len;
            const tw = prefill_plan.dflash2PrefillTapWindow(i, end - i, prompt.len, tr.rows);
            const skip_l51 = prefill_plan.shouldSkipFinalLayerPostKv(done, if (done) 1 else 0, true, e.weights.cfg.layers, tw != null, tr.list(), false);
            var tok = try e.runIdsOpts(slot, prompt[i..end], i, true, true, .{
                .taps = if (tw != null) tr else null,
                .tap_skip_rows = if (tw) |w| w.skip_rows else 0,
                .kv_only_final_layer = skip_l51,
                .emit_logits = done,
            });
            if (done) {
                if (e.samplingOn(s)) {
                    var out_tok: [1]u32 = undefined;
                    try e.drawSampledRows(&.{.{ .sampling = s.sampling, .position = prompt.len }}, &out_tok);
                    tok = out_tok[0];
                }
                e.slots.items[slot].last_tok = tok;
            }
            if (tw) |w| {
                try tr.noteWrite(slot, w.start_pos, w.tail_rows);
                const f: Features = .{
                    .buffer = try tr.slotBase(slot),
                    .offset = w.start_pos,
                    .rows = @intCast(w.tail_rows),
                    .row_bytes = @intCast(tr.rowBytes()),
                    .space = .device,
                    .device = e.device_index,
                    .dtype = .bf16,
                };
                try sink.take(sink.ptr, s, f, w.start_pos);
            }
            i = end;
        }
        e.slots.items[slot].active_pos = prompt.len;
    }

    fn bFirst(ptr: *anyopaque, s: *Stream, _: u64) anyerror!u64 {
        const e = of(ptr);
        const slot = e.slots.find(s) orelse return error.UnknownStream;
        return e.stash(e.slots.items[slot].last_tok);
    }

    fn bFirstMasked(ptr: *anyopaque, s: *Stream, position: u64, mask: []const u32) anyerror!u64 {
        const e = of(ptr);
        const slot = e.slots.find(s) orelse return error.UnknownStream;
        if (position != s.prompt_len) return error.PositionMismatch;
        if (e.logits_owner != slot) return error.StaleLogits;
        const vocab = e.weights.cfg.vocab;
        const words = (vocab + 31) / 32;
        if (mask.len != words) return error.InvalidGrammarMasks;
        if (e.target_graph) |*tg| try tg.beforeRound(e.stream);
        const tok = if (e.samplingOn(s)) blk: {
            var out_tok: [1]u32 = undefined;
            try e.drawSampledRows(&.{.{ .sampling = s.sampling, .position = position, .mask = mask }}, &out_tok);
            break :blk out_tok[0];
        } else blk: {
            try e.stream.synchronize();
            const row = try e.ensureLogitsHost(vocab);
            try e.logits_buf.download(0, std.mem.sliceAsBytes(row));
            break :blk try pickAllowedF32(row, mask);
        };
        e.slots.items[slot].last_tok = tok;
        return e.stash(tok);
    }

    fn bQueue(ptr: *anyopaque, s: *Stream, feed: Feed, position: u64) anyerror!u64 {
        const e = of(ptr);
        const slot = e.slots.find(s) orelse return error.UnknownStream;
        const tok: u32 = switch (feed) {
            .value => |v| v,
            .handle => |h| e.tokens_by_handle.get(h) orelse return error.InvalidHandle,
        };
        if (position == 0) return error.InvalidPosition;
        const p: usize = @intCast(position - 1);
        const tap_ptr: ?*const taps_mod.TapRing = if (e.draft_active) (if (e.tap_ring) |*tr| tr else null) else null;
        var next_tok = try e.runIdsOpts(slot, &.{tok}, p, false, true, .{ .taps = tap_ptr, .stream_slot = slot });
        if (e.samplingOn(s)) {
            var out_tok: [1]u32 = undefined;
            try e.drawSampledRows(&.{.{ .sampling = s.sampling, .position = position }}, &out_tok);
            next_tok = out_tok[0];
        }
        e.slots.items[slot].last_tok = next_tok;
        if (e.draft_active) if (e.tap_ring) |*tr| try tr.noteWrite(slot, p, 1);
        e.slots.items[slot].active_pos = p + 1;
        return e.stash(next_tok);
    }

    fn bRead(ptr: *anyopaque, handle: u64) anyerror!u32 {
        const e = of(ptr);
        return e.tokens_by_handle.get(handle) orelse error.InvalidHandle;
    }

    fn runVerifyBatch(e: *Engine, windows: []const Window, out: []Verified) !bool {
        const vocab = e.weights.cfg.vocab;
        const words = (vocab + 31) / 32;
        var slots: [max_streams]usize = undefined;
        var pos0s: [max_streams]usize = undefined;
        var row_counts: [max_streams]usize = undefined;
        var any_masked = false;
        var any_sampled = false;
        var total_rows: usize = 0;
        for (windows, 0..) |w, wi| {
            const slot = e.slots.find(w.stream) orelse return error.UnknownStream;
            const n = w.rows();
            if (n == 0 or w.positions.len != n or out[wi].sampled.len < n or out[wi].drafts.len < w.tokens.len) return error.BadWindow;
            if (w.held > 0) return error.HeldDraftsOnTarget;
            if (w.positions[0] == 0) return error.InvalidPosition;
            if (w.masks.len != 0 and w.masks.len != n * words) return error.InvalidGrammarMasks;
            if (w.parents != null or !positionsContiguous(w.positions)) return false;
            if (n > e.logits_rows_cap) return false;
            const p0: usize = @intCast(w.positions[0] - 1);
            if (p0 + n > e.context) return error.ContextOverflow;
            if (w.masks.len > 0) any_masked = true;
            if (e.samplingOn(w.stream)) any_sampled = true;
            slots[wi] = slot;
            pos0s[wi] = p0;
            row_counts[wi] = n;
            total_rows += n;
        }
        if (total_rows == 0 or total_rows > e.max_batch_rows or total_rows > maxChunk()) return false;
        var segs: [max_streams]fwd.BatchSeg = undefined;
        const packed_rows = try fwd.packBatchSegs(e.slots.cap, e.context, slots[0..windows.len], pos0s[0..windows.len], row_counts[0..windows.len], segs[0..windows.len]);
        std.debug.assert(packed_rows == total_rows);
        var i32_buf: [max_streams * batch_tile_rows]i32 = undefined;
        for (windows, segs[0..windows.len]) |w, seg| {
            for (0..seg.rows) |r| {
                i32_buf[seg.row_off + r] = @intCast(if (r == 0) w.pending else w.tokens[r - 1]);
            }
        }
        if (e.target_graph) |*tg| try tg.beforeRound(e.stream);
        try e.ids_buf.upload(0, std.mem.sliceAsBytes(i32_buf[0..total_rows]));
        e.arena.reset();
        const tap_ptr: ?*const taps_mod.TapRing = if (e.draft_active) (if (e.tap_ring) |*tr| tr else null) else null;
        try fwd.forwardBatch(e.makeOps(false), &e.weights, &e.kv, e.ids_buf.base(), segs[0..windows.len], total_rows, e.logits_buf.base(), .{ .taps = tap_ptr, .emit_logits = true });
        e.logits_owner = null;
        if (e.draft_active) {
            if (e.tap_ring) |*tr| {
                for (segs[0..windows.len]) |seg| try tr.noteWrite(seg.slot, seg.pos0, seg.rows);
            }
        }
        if (any_sampled) {
            var reqs: [max_streams * batch_tile_rows]serve.draw.Request = undefined;
            var flat_out: [max_streams * batch_tile_rows]u32 = undefined;
            for (windows, segs[0..windows.len]) |w, seg| {
                const w_sample = e.samplingOn(w.stream);
                for (0..seg.rows) |r| {
                    reqs[seg.row_off + r] = .{
                        .sampling = if (w_sample) w.stream.sampling else null,
                        .position = w.positions[r],
                        .mask = if (w.masks.len > 0) w.masks[r * words .. (r + 1) * words] else &.{},
                    };
                }
            }
            try e.drawSampledRows(reqs[0..total_rows], flat_out[0..total_rows]);
            if (e.target_graph) |*tg| tg.afterRead();
            for (segs[0..windows.len], 0..) |seg, wi| {
                for (0..seg.rows) |r| out[wi].sampled[r] = flat_out[seg.row_off + r];
            }
        } else if (any_masked) {
            try e.stream.synchronize();
            const rows_buf = try e.ensureLogitsHost(total_rows * vocab);
            try e.logits_buf.download(0, std.mem.sliceAsBytes(rows_buf));
            if (e.target_graph) |*tg| tg.afterRead();
            for (windows, segs[0..windows.len], 0..) |w, seg, wi| {
                for (0..seg.rows) |r| {
                    const row = rows_buf[(seg.row_off + r) * vocab .. (seg.row_off + r + 1) * vocab];
                    out[wi].sampled[r] = if (w.masks.len > 0)
                        try pickAllowedF32(row, w.masks[r * words .. (r + 1) * words])
                    else
                        try pickArgmaxF32(row);
                }
            }
        } else {
            const parts = hip.launches.muse_glimmer.argmaxPartCount(vocab);
            const part_v: u64 = if (parts > 1) try e.arena.of(f32, total_rows * parts) else 0;
            const part_i: u64 = if (parts > 1) try e.arena.of(i32, total_rows * parts) else 0;
            try hip.launches.muse_glimmer.argmaxParts(&e.lib, e.logits_buf.base(), part_v, part_i, e.tok_buf.base(), total_rows, vocab, parts, e.stream.handle);
            try e.stream.synchronizeSpin();
            var out_ids: [max_streams * batch_tile_rows]i32 = undefined;
            try e.tok_buf.download(0, std.mem.sliceAsBytes(out_ids[0..total_rows]));
            if (e.target_graph) |*tg| tg.afterRead();
            for (segs[0..windows.len], 0..) |seg, wi| {
                for (0..seg.rows) |r| out[wi].sampled[r] = @intCast(out_ids[seg.row_off + r]);
            }
        }
        for (windows, segs[0..windows.len], 0..) |w, seg, wi| {
            if (w.tokens.len > 0) @memcpy(out[wi].drafts[0..w.tokens.len], w.tokens);
            e.slots.items[seg.slot].active_pos = seg.pos0 + seg.rows;
        }
        return true;
    }

    fn bVerify(ptr: *anyopaque, windows: []const Window, out: []Verified) anyerror!void {
        const e = of(ptr);
        if (windows.len > e.slots.cap or out.len < windows.len) return error.BadWindow;
        if (windows.len > 1 and try e.runVerifyBatch(windows, out)) return;
        for (windows, 0..) |w, wi| {
            const slot = e.slots.find(w.stream) orelse return error.UnknownStream;
            const n = w.rows();
            if (n == 0 or w.positions.len != n or out[wi].sampled.len < n or out[wi].drafts.len < w.tokens.len) return error.BadWindow;
            if (w.held > 0) return error.HeldDraftsOnTarget;
            if (w.positions[0] == 0) return error.InvalidPosition;
            const words = (e.weights.cfg.vocab + 31) / 32;
            if (w.masks.len != 0 and w.masks.len != n * words) return error.InvalidGrammarMasks;
            const masked = w.masks.len > 0;
            const p0: usize = @intCast(w.positions[0] - 1);
            if (w.parents) |parents| {
                if (e.logits_rows_cap < n or n > tree_mod.max_rows) return error.BadTree;
                var tab: [tree_mod.max_rows][tree_mod.stride]i32 = undefined;
                try tree_mod.buildTable(parents, tab[0..n]);
                try tree_mod.checkPositions(p0, tab[0..n], w.positions);
                var tile_ids: [verify_tile_rows]u32 = undefined;
                for (0..n) |r| tile_ids[r] = if (r == 0) w.pending else w.tokens[r - 1];
                if (e.samplingOn(w.stream)) {
                    try e.runVerifyTreeTile(slot, tile_ids[0..n], tab[0..n], p0, out[wi].sampled[0..n], false);
                    var reqs: [verify_tile_rows]serve.draw.Request = undefined;
                    for (0..n) |r| {
                        reqs[r] = .{
                            .sampling = w.stream.sampling,
                            .position = w.positions[r],
                            .mask = if (masked) w.masks[r * words .. (r + 1) * words] else &.{},
                        };
                    }
                    try e.drawSampledRows(reqs[0..n], out[wi].sampled[0..n]);
                    if (e.target_graph) |*tg| tg.afterRead();
                } else if (masked) {
                    try e.runVerifyTreeTileMasked(slot, tile_ids[0..n], tab[0..n], p0, w.masks, out[wi].sampled[0..n]);
                } else {
                    try e.runVerifyTreeTile(slot, tile_ids[0..n], tab[0..n], p0, out[wi].sampled[0..n], true);
                }
                if (w.tokens.len > 0) @memcpy(out[wi].drafts[0..w.tokens.len], w.tokens);
                e.slots.items[slot].active_pos = p0 + n;
                continue;
            }
            if (e.logits_rows_cap > 1 and positionsContiguous(w.positions)) {
                var tile_ids: [verify_tile_rows]u32 = undefined;
                var done: usize = 0;
                while (done < n) {
                    const take = @min(e.logits_rows_cap, n - done);
                    for (0..take) |r| {
                        const idx = done + r;
                        tile_ids[r] = if (idx == 0) w.pending else w.tokens[idx - 1];
                    }
                    if (e.samplingOn(w.stream)) {
                        try e.runVerifyTile(slot, tile_ids[0..take], p0 + done, out[wi].sampled[done .. done + take], false);
                        var reqs: [verify_tile_rows]serve.draw.Request = undefined;
                        for (0..take) |r| {
                            reqs[r] = .{
                                .sampling = w.stream.sampling,
                                .position = w.positions[done + r],
                                .mask = if (masked) w.masks[(done + r) * words .. (done + r + 1) * words] else &.{},
                            };
                        }
                        try e.drawSampledRows(reqs[0..take], out[wi].sampled[done .. done + take]);
                        if (e.target_graph) |*tg| tg.afterRead();
                    } else if (masked) {
                        try e.runVerifyTileMasked(slot, tile_ids[0..take], p0 + done, w.masks[done * words .. (done + take) * words], out[wi].sampled[done .. done + take]);
                    } else {
                        try e.runVerifyTile(slot, tile_ids[0..take], p0 + done, out[wi].sampled[done .. done + take], true);
                    }
                    done += take;
                }
                if (w.tokens.len > 0) @memcpy(out[wi].drafts[0..w.tokens.len], w.tokens);
                e.slots.items[slot].active_pos = p0 + n;
                continue;
            }
            const tap_ptr: ?*const taps_mod.TapRing = if (e.draft_active) (if (e.tap_ring) |*tr| tr else null) else null;
            var cur_p: usize = p0;
            const w_sample = e.samplingOn(w.stream);
            out[wi].sampled[0] = if (w_sample) blk: {
                _ = try e.runIdsOpts(slot, &.{w.pending}, cur_p, false, true, .{ .taps = tap_ptr, .stream_slot = slot });
                var out_tok: [1]u32 = undefined;
                try e.drawSampledRows(&.{.{ .sampling = w.stream.sampling, .position = w.positions[0], .mask = if (masked) w.masks[0..words] else &.{} }}, &out_tok);
                break :blk out_tok[0];
            } else if (masked)
                try e.runVerifyRowMasked(slot, w.pending, cur_p, w.masks[0..words], tap_ptr)
            else
                try e.runIdsOpts(slot, &.{w.pending}, cur_p, false, true, .{ .taps = tap_ptr, .stream_slot = slot });
            if (e.draft_active) if (e.tap_ring) |*tr| try tr.noteWrite(slot, cur_p, 1);
            for (w.tokens, 0..) |t, ti| {
                if (w.positions[ti + 1] == 0) return error.InvalidPosition;
                cur_p = @intCast(w.positions[ti + 1] - 1);
                out[wi].sampled[ti + 1] = if (w_sample) blk: {
                    _ = try e.runIdsOpts(slot, &.{t}, cur_p, false, true, .{ .taps = tap_ptr, .stream_slot = slot });
                    var out_tok: [1]u32 = undefined;
                    try e.drawSampledRows(&.{.{ .sampling = w.stream.sampling, .position = w.positions[ti + 1], .mask = if (masked) w.masks[(ti + 1) * words .. (ti + 2) * words] else &.{} }}, &out_tok);
                    break :blk out_tok[0];
                } else if (masked)
                    try e.runVerifyRowMasked(slot, t, cur_p, w.masks[(ti + 1) * words .. (ti + 2) * words], tap_ptr)
                else
                    try e.runIdsOpts(slot, &.{t}, cur_p, false, true, .{ .taps = tap_ptr, .stream_slot = slot });
                if (e.draft_active) if (e.tap_ring) |*tr| try tr.noteWrite(slot, cur_p, 1);
            }
            if (w.tokens.len > 0) @memcpy(out[wi].drafts[0..w.tokens.len], w.tokens);
            e.slots.items[slot].active_pos = cur_p + 1;
        }
    }

    fn bKeep(ptr: *anyopaque, windows: []const Window, paths: []const []const u32) anyerror!void {
        const e = of(ptr);
        if (windows.len != paths.len) return error.BadWindow;
        for (windows, paths) |w, path| {
            if (path.len == 0) continue;
            const slot = e.slots.find(w.stream) orelse return error.UnknownStream;
            if (w.parents) |parents| {
                const info = try tree_mod.validatePath(parents, w.rows(), path);
                if (!info.prefix) {
                    if (e.kv.fmt != .bf16) return error.TreeNeedsBf16Kv;
                    const p0: usize = @intCast(w.positions[0] - 1);
                    if (e.target_graph) |*tg| try tg.beforeRound(e.stream);
                    var tp: hip.launches.muse_glimmer.TreePath = .{ .len = @intCast(path.len), .rows = @splat(0) };
                    for (path, 0..) |row_id, i| tp.rows[i] = @intCast(row_id);
                    const cfg = e.weights.cfg;
                    for (0..cfg.layers) |l| {
                        const lslots = e.kv.layerSlotCount(l);
                        const win = cfg.windowPast(l);
                        const kc = try e.kv.layerPtrSlot(e.kv.k, slot, l);
                        const vc = try e.kv.layerPtrSlot(e.kv.v, slot, l);
                        try hip.launches.muse_glimmer.treeKvKeep(&e.lib, kc, vc, cfg.kv_heads, cfg.head_dim, lslots, win, p0, tp, e.stream.handle);
                    }
                }
            }
            const last_row = path[path.len - 1];
            if (last_row < w.positions.len) {
                e.slots.items[slot].active_pos = @intCast(w.positions[last_row]);
            }
        }
        if (e.target_graph) |*tg| try tg.kept(e.stream);
    }
    fn bDraft(_: *anyopaque, _: []const DraftRequest) anyerror!void {}

    fn bRelease(ptr: *anyopaque, s: *Stream) void {
        const e = of(ptr);
        const slot = e.slots.release(s) orelse return;
        if (e.logits_owner == slot) e.logits_owner = null;
        if (e.target_graph) |*tg| {
            e.stream.synchronize() catch {};
            tg.clear();
        }
        if (e.slots.activeCount() == 0) e.tokens_by_handle.clearRetainingCapacity();
        if (e.tap_ring) |*tr| tr.resetSlot(slot) catch {};
    }
};

fn releaseLoaded(ptr: *anyopaque) void {
    const e: *Engine = @ptrCast(@alignCast(ptr));
    e.deinit();
}

pub fn open(
    a: Allocator,
    gpa: Allocator,
    io: std.Io,
    dev: hip.Device,
    dir: []const u8,
    o: anytype,
    problem: *[]const u8,
) anyerror!Loaded {
    const cfg_text = readText(a, io, dir, "config.json", 1 << 20) catch
        return refuse(a, problem, "cannot read config.json in {s}", .{dir});
    const gen_text = readText(a, io, dir, "generation_config.json", 1 << 18) catch null;
    const cfg = Config.parse(a, cfg_text, gen_text) catch |err|
        return refuse(a, problem, "invalid muse_glimmer config.json ({t})", .{err});
    const ctx_len: usize = if (o.window > 0) o.window else @intCast(default_context);
    const asked_streams: usize = @max(if (@hasField(@TypeOf(o), "streams")) @as(usize, o.streams) else 1, 1);
    if (asked_streams > max_streams and @hasField(@TypeOf(o), "fixed") and o.fixed)
        return refuse(a, problem, "--parallel {d}: Muse-Glimmer supports 1..{d} streams", .{ asked_streams, max_streams });
    const n_streams: usize = @min(asked_streams, max_streams);
    const drafter_dir: ?[]const u8 = if (@hasField(@TypeOf(o), "drafter")) o.drafter else null;
    const drafter_bits: u8 = drafterBitsFromOpen(o);

    var draft_cfg: ?serve.draft_config.Config = null;
    if (drafter_dir) |ddir| {
        const shape: serve.draft_config.Target = .{ .hidden = cfg.hidden, .layers = cfg.layers, .vocab = cfg.vocab };
        const dc = serve.draft_config.Config.read(a, io, ddir, shape) catch |err|
            return refuse(a, problem, "invalid DFlash2 drafter config in {s} ({t})", .{ ddir, err });
        if (!std.mem.eql(u32, dc.tapLayers(), &default_taps))
            return refuse(a, problem, "unsupported DFlash2 target_layer_ids in {s}", .{ddir});
        draft_cfg = dc;
    }

    const e = try gpa.create(Engine);
    var owned_by_e = false;
    defer if (!owned_by_e) gpa.destroy(e);
    var driver = try hip.Runtime.open();
    errdefer if (!owned_by_e) driver.close();
    var ctx = try hip.Context.init(&driver, dev.index);
    errdefer if (!owned_by_e) ctx.deinit();
    // hip.Launcher.load initializes exl3.flags (zig/src/hip/launches.zig) for Split-K mul24 projections.
    var lib = try hip.Launcher.load(&driver, dev.policy.choices(), hip.kernels.images);
    errdefer if (!owned_by_e) lib.unload();
    var stream = try hip.Stream.init(&driver);
    errdefer if (!owned_by_e) stream.deinit();

    const kv_fmt: fwd.CacheFmt = if (std.mem.eql(u8, sys.getenv("TF_EXL3_KV") orelse "", "i8_wht"))
        .i8_wht
    else
        .bf16;
    if (kv_fmt == .i8_wht) std.log.info("muse_glimmer EXL3: full-attention KV in i8_wht (sliding layers stay bf16)", .{});

    var ck = try core.checkpoint.Checkpoint.openModel(a, io, dir);
    defer ck.close();
    var weights = try load.loadWeights(a, gpa, &driver, &ck, cfg);
    errdefer if (!owned_by_e) weights.deinit();
    var kv = try fwd.KvCache.init(&driver, cfg, ctx_len, n_streams, kv_fmt);
    errdefer if (!owned_by_e) kv.deinit();

    var tap_ring: ?taps_mod.TapRing = null;
    errdefer if (!owned_by_e) if (tap_ring) |*tr| tr.deinit();
    if (draft_cfg != null) {
        tap_ring = try taps_mod.TapRing.init(&driver, &default_taps, cfg.layers, cfg.hidden, taps_mod.default_ring_rows, n_streams);
    }

    const tree_req = parseTreeOn(sys.getenv("TF_EXL3_TREE"));
    const tree_on = tree_req and kv_fmt == .bf16 and draft_cfg != null and n_streams == 1;
    const tree_cap: usize = if (tree_on) blk: {
        const raw = sys.getenv("TF_DRAFT_NODES") orelse break :blk 15;
        const parsed = std.fmt.parseInt(usize, raw, 10) catch break :blk 15;
        break :blk if (parsed == 0) 0 else @min(parsed, tree_mod.max_rows - 1);
    } else 0;
    const logits_rows_cap: usize = if (draft_cfg != null) (if (tree_on and tree_cap >= 16) tree_cap + 1 else batch_tile_rows) else 1;
    const max_batch_rows: usize = n_streams * logits_rows_cap;
    var counter = hip.Arena.counting();
    const count_ops: hip.ops.Ops = .{ .l = &lib, .bf16 = true, .stream = @ptrFromInt(0x1), .arena = &counter, .prefill = true, .window = false };
    const chunk = maxChunk();
    if (chunk != max_chunk_default) std.log.info("muse_glimmer EXL3: max_chunk={d}", .{chunk});
    try fwd.forward(count_ops, &weights, &kv, 1 << 40, 0, chunk, 1 << 40, true);
    const arena_bytes = counter.peak + (64 << 20);
    var arena = try hip.Arena.init(&driver, arena_bytes);
    errdefer if (!owned_by_e) arena.deinit();
    var ids_buf = try hip.DeviceBuffer.alloc(&driver, chunk * 4);
    errdefer if (!owned_by_e) ids_buf.free();
    var logits_buf = try hip.DeviceBuffer.alloc(&driver, max_batch_rows * cfg.vocab * 4);
    errdefer if (!owned_by_e) logits_buf.free();
    const sample_on = parseSampleOn(sys.getenv("TF_EXL3_SAMPLE"));
    if (sample_on) std.log.info("muse_glimmer EXL3: coupled target sampling enabled (bf16 GPU drawer)", .{});
    var logits_bf16: ?hip.DeviceBuffer = if (sample_on) try hip.DeviceBuffer.alloc(&driver, max_batch_rows * cfg.vocab * 2) else null;
    errdefer if (!owned_by_e) if (logits_bf16) |*db| db.free();
    var drawer: ?serve.draw.Drawer = if (sample_on) try serve.draw.Drawer.init(gpa, &driver, .bf16, cfg.vocab, max_batch_rows) else null;
    errdefer if (!owned_by_e) if (drawer) |*dr| dr.deinit();
    var tok_buf = try hip.DeviceBuffer.alloc(&driver, max_batch_rows * 4);
    errdefer if (!owned_by_e) tok_buf.free();
    const use_graphs = target_graph_mod.TargetGraph.enabled(dev.policy.graphsOn(), o.world, n_streams, false);
    var ids_host: ?hip.HostBuffer = if (use_graphs) try hip.HostBuffer.alloc(&driver, max_batch_rows * 4) else null;
    errdefer if (!owned_by_e) if (ids_host) |*hb| hb.free();
    var tok_host: ?hip.HostBuffer = if (use_graphs) try hip.HostBuffer.alloc(&driver, max_batch_rows * 4) else null;
    errdefer if (!owned_by_e) if (tok_host) |*hb| hb.free();
    var pos_host: ?hip.HostBuffer = if (use_graphs) try hip.HostBuffer.alloc(&driver, 4) else null;
    errdefer if (!owned_by_e) if (pos_host) |*hb| hb.free();
    var pos_buf: ?hip.DeviceBuffer = if (use_graphs) try hip.DeviceBuffer.alloc(&driver, 4) else null;
    errdefer if (!owned_by_e) if (pos_buf) |*db| db.free();
    if (tree_req and kv_fmt != .bf16) std.log.warn("muse_glimmer EXL3: TF_EXL3_TREE=1 ignored with i8_wht KV (bf16 KV required)", .{});
    if (tree_req and n_streams > 1) std.log.info("muse_glimmer EXL3: TF_EXL3_TREE=1 disabled for parallel={d} (using batched multi-stream verify)", .{n_streams});
    if (tree_on and tree_cap > 0) std.log.info("muse_glimmer EXL3: {d}-node DFlash2 tree verify enabled (logits_rows_cap={d})", .{ tree_cap, logits_rows_cap });
    const tree_buf_bytes = tree_mod.max_rows * tree_mod.stride * 4;
    var tree_host: ?hip.HostBuffer = if (tree_on) try hip.HostBuffer.alloc(&driver, tree_buf_bytes) else null;
    errdefer if (!owned_by_e) if (tree_host) |*hb| hb.free();
    var tree_buf: ?hip.DeviceBuffer = if (tree_on) try hip.DeviceBuffer.alloc(&driver, tree_buf_bytes) else null;
    errdefer if (!owned_by_e) if (tree_buf) |*db| db.free();
    const dump_path_raw = sys.getenv("TF_MG_LOGITS_DUMP");
    const dump_path: ?[]u8 = if (dump_path_raw) |p| blk: {
        if (p.len == 0) break :blk null;
        const b = try gpa.alloc(u8, p.len + 1);
        @memcpy(b[0..p.len], p);
        b[p.len] = 0;
        break :blk b;
    } else null;
    errdefer if (!owned_by_e) if (dump_path) |p| gpa.free(p);
    const dump_step: usize = parseLogitsDumpStep(sys.getenv("TF_MG_LOGITS_STEP"));
    if (dump_path) |p| std.log.info("muse_glimmer EXL3: logits dump enabled path={s} step={d}", .{ p[0 .. p.len - 1], dump_step });
    var target_graph: ?target_graph_mod.TargetGraph = if (use_graphs) try target_graph_mod.TargetGraph.init(gpa, &driver) else null;
    errdefer if (!owned_by_e) if (target_graph) |*tg| tg.deinit();

    e.* = .{
        .gpa = gpa,
        .driver = driver,
        .ctx = ctx,
        .lib = lib,
        .stream = stream,
        .weights = weights,
        .kv = kv,
        .arena = arena,
        .ids_buf = ids_buf,
        .logits_buf = logits_buf,
        .logits_bf16 = logits_bf16,
        .drawer = drawer,
        .sample_on = sample_on,
        .tok_buf = tok_buf,
        .target_graph = target_graph,
        .ids_host = ids_host,
        .tok_host = tok_host,
        .pos_host = pos_host,
        .pos_buf = pos_buf,
        .tree_on = tree_on,
        .tree_host = tree_host,
        .tree_buf = tree_buf,
        .logits_rows_cap = logits_rows_cap,
        .max_batch_rows = max_batch_rows,
        .logits_dump_path = dump_path,
        .logits_dump_step = dump_step,
        .context = ctx_len,
        .device_index = dev.index,
        .tap_ring = tap_ring,
        .tap_rows = if (tap_ring) |tr| tr.rows else 0,
        .slots = try StreamSlots.init(n_streams),
        .startup = &.{},
    };
    owned_by_e = true;
    errdefer e.deinit();

    if (drafter_dir) |ddir| {
        if (dev.policy.head_screen == .on and dev.policy.kernels != .reference) {
            e.draft2b = try head_screen_mod.Draft2b.attach(gpa, &e.driver, &e.lib, e.stream, e.weights.lm_head, cfg.vocab);
            if (e.draft2b) |sc| {
                std.log.info("muse_glimmer: draft2b head screen attached ({d:.1} MiB, stride={d}, active_vocab={d})", .{
                    @as(f64, @floatFromInt(sc.bytes())) / (1 << 20),
                    sc.n,
                    sc.active_vocab,
                });
            }
        }
        const embed_proj: hip.ops.Projection = .{
            .n = @intCast(cfg.vocab),
            .k = @intCast(cfg.hidden),
            .handle = .{ .bf16 = .{ .weight = e.weights.embed_tokens } },
        };
        @memcpy(e.draft_taps.layers[0..default_taps.len], &default_taps);
        e.draft_taps.n = default_taps.len;
        e.draft_taps.rows = e.tap_rows;
        const target: serve.draft.Target = .{
            .driver = &e.driver,
            .lib = &e.lib,
            .stream = e.stream,
            .blas = null,
            .act = .bf16,
            .spec = .{ .hidden = cfg.hidden, .layers = cfg.layers, .vocab = cfg.vocab },
            .embed = embed_proj,
            .head = e.weights.lm_head,
            .screened_head = if (e.draft2b != null) Engine.screenedHeadForDraft else null,
            .screened_topk = if (e.draft2b != null) Engine.screenedTopkForDraft else null,
            .ctx = e,
            .taps = &e.draft_taps,
            .graphs = dev.policy.graphsOn(),
            .prior = &draft_prior,
            .tree_nodes = if (tree_on) tree_cap else 0,
            .full_block = true,
        };
        const d = try serve.draft.Draft.init(gpa, io, target, ddir, n_streams);
        e.draft = d;
        try d.reserve(n_streams);
        try d.timeHolds();
        e.draft_active = true;
        try e.priceVerifyWindows(io, d);
        e.draft_active = false;
        std.log.info("muse_glimmer: DFlash2 bits={s} holds {d:.2} ms at 1 draft, {d:.2} at {d} (streams={d}, tap ring {d:.1} MiB, draft kv {d:.1} MiB)", .{
            drafterBitsMode(drafter_bits),
            d.hold_ms[0],
            d.hold_ms[1],
            d.c.block - 1,
            n_streams,
            @as(f64, @floatFromInt(n_streams * e.tap_rows * default_taps.len * cfg.hidden * 2)) / (1 << 20),
            @as(f64, @floatFromInt(n_streams * d.c.ringBytes())) / (1 << 20),
        });
    }

    const kv_total = fwd.kvBytesFor(cfg, ctx_len, n_streams, kv_fmt);
    const taps_total = n_streams * e.tap_rows * default_taps.len * cfg.hidden * 2;
    const startup = if (e.draft) |d|
        try std.fmt.allocPrint(gpa, "muse_glimmer EXL3+DFlash2 ready: {d}L hidden={d} ctx={d} streams={d} drafter={s} arena={d}MiB kv={d}MiB taps={d}MiB block={d} flags=0x{x}", .{ cfg.layers, cfg.hidden, ctx_len, n_streams, drafterBitsMode(drafter_bits), arena_bytes >> 20, kv_total >> 20, taps_total >> 20, d.c.block, e.lib.exl3.flags })
    else
        try std.fmt.allocPrint(gpa, "muse_glimmer EXL3 text-only MVP ready: {d}L hidden={d} ctx={d} streams={d} arena={d}MiB kv={d}MiB flags=0x{x}", .{ cfg.layers, cfg.hidden, ctx_len, n_streams, arena_bytes >> 20, kv_total >> 20, e.lib.exl3.flags });
    e.startup = startup;
    return .{
        .backend = e.backend(),
        .facts = backendFacts(logits_rows_cap, n_streams),
        .rows = @intCast(logits_rows_cap),
        .drafter = if (e.draft) |d| d.drafter() else null,
        .ctx = e,
        .deinit = releaseLoaded,
        .streams = n_streams,
        .startup = startup,
        .offer = .{ .window = ctx_len },
    };
}

/// Greedy argmax over a finite f32 logit row (first largest; non-finite is an error).
pub fn priceWidths(logits_rows_cap: usize, max_batch_rows: usize, out: *[16]usize) usize {
    if (max_batch_rows <= logits_rows_cap and logits_rows_cap <= out.len) {
        const n = @min(logits_rows_cap, out.len);
        for (0..n) |i| out[i] = i + 1;
        return n;
    }
    const preset = [_]usize{ 1, 2, 4, 6, 8, 10, 12, 16, 20, 24, 28, 32, 40, 48, 56, 64 };
    var n: usize = 0;
    for (preset) |w| if (w <= max_batch_rows and n < out.len) { out[n] = w; n += 1; };
    if (n > 0 and out[n - 1] < max_batch_rows and n < out.len) { out[n] = max_batch_rows; n += 1; }
    return n;
}
pub fn packEvenSegs(streams: usize, rows: usize, pos0: usize, per_cap: usize, out: []fwd.BatchSeg) !usize {
    if (streams == 0 or rows == 0 or per_cap == 0 or out.len < streams or rows > streams * per_cap) return error.BadWindow;
    const active = @min(streams, (rows + per_cap - 1) / per_cap);
    const use_n = @min(streams, @max(active, @min(rows, streams)));
    const base = rows / use_n; const rem = rows % use_n; var off: usize = 0;
    for (0..use_n) |s| {
        const r = base + @as(usize, @intFromBool(s < rem));
        if (r > per_cap) return error.BadWindow;
        out[s] = .{ .slot = s, .pos0 = pos0, .rows = r, .row_off = off }; off += r;
    }
    return use_n;
}

pub fn pickArgmaxF32(row: []const f32) !u32 {
    if (row.len == 0) return error.InvalidLogits;
    var best: f32 = row[0];
    if (!std.math.isFinite(best)) return error.NonFiniteLogits;
    var id: u32 = 0;
    for (row[1..], 1..) |v, t| {
        if (!std.math.isFinite(v)) return error.NonFiniteLogits;
        if (v > best) {
            best = v;
            id = @intCast(t);
        }
    }
    return id;
}

/// Greedy pick among `mask`'s allowed f32 logits (first largest; non-finite is an error).
pub fn pickAllowedF32(row: []const f32, mask: []const u32) !u32 {
    var best: f32 = 0;
    var id: ?u32 = null;
    for (row, 0..) |v, t| {
        if (!std.math.isFinite(v)) return error.NonFiniteLogits;
        if ((mask[t / 32] >> @intCast(t % 32)) & 1 == 0) continue;
        if (id == null or v > best) {
            best = v;
            id = @intCast(t);
        }
    }
    return id orelse error.InvalidGrammarMasks;
}

pub fn follow(a: Allocator, _: Allocator, _: std.Io, _: hip.Device, _: []const u8, _: anytype, problem: *[]const u8) anyerror!void {
    return refuse(a, problem, "{s}", .{tp_refusal});
}

test "muse_glimmer vtable exposes first_masked and pickAllowedF32 honors bitset and errors" {
    try std.testing.expect(Engine.vtable.first_masked != null);
    const logits = [_]f32{ 10.0, 2.0, 5.0, 5.0, -1.0 };
    try std.testing.expectEqual(@as(u32, 2), try pickAllowedF32(&logits, &.{0b11110}));
    try std.testing.expectEqual(@as(u32, 4), try pickAllowedF32(&logits, &.{0b10000}));
    try std.testing.expectError(error.InvalidGrammarMasks, pickAllowedF32(&logits, &.{0}));
    const bad = [_]f32{ 1.0, std.math.nan(f32) };
    try std.testing.expectError(error.NonFiniteLogits, pickAllowedF32(&bad, &.{0b01}));
    const inf = [_]f32{ 1.0, std.math.inf(f32) };
    try std.testing.expectError(error.NonFiniteLogits, pickAllowedF32(&inf, &.{0b01}));
}

test "positionsContiguous detects contiguous and gapped verify positions" {
    try std.testing.expect(positionsContiguous(&.{ 10, 11, 12, 13 }));
    try std.testing.expect(positionsContiguous(&.{42}));
    try std.testing.expect(positionsContiguous(&.{}));
    try std.testing.expect(!positionsContiguous(&.{ 10, 11, 13 }));
    try std.testing.expect(!positionsContiguous(&.{ 10, 9 }));
}

test "StreamSlots enforces capacity, isolates per-stream state, and preserves c=1 backendFacts" {
    const step: usize = @max(@alignOf(Stream), 64);
    const s0: *Stream = @ptrFromInt(0x10000 + step * 0);
    const s1: *Stream = @ptrFromInt(0x10000 + step * 1);
    const s2: *Stream = @ptrFromInt(0x10000 + step * 2);
    const s3: *Stream = @ptrFromInt(0x10000 + step * 3);
    const s4: *Stream = @ptrFromInt(0x10000 + step * 4);

    try std.testing.expectError(error.InvalidStreamCount, StreamSlots.init(0));
    try std.testing.expectError(error.InvalidStreamCount, StreamSlots.init(max_streams + 1));

    var one = try StreamSlots.init(1);
    try std.testing.expectEqual(@as(usize, 0), try one.acquire(s0));
    try std.testing.expectEqual(@as(usize, 0), try one.acquire(s0));
    try std.testing.expectError(error.TooManyStreams, one.acquire(s1));
    try std.testing.expectEqual(@as(?usize, 0), one.find(s0));
    try std.testing.expectEqual(@as(?usize, null), one.find(s1));
    try std.testing.expectEqual(@as(?usize, 0), one.release(s0));
    try std.testing.expectEqual(@as(usize, 0), one.activeCount());

    var four = try StreamSlots.init(4);
    try std.testing.expectEqual(@as(usize, 0), try four.acquire(s0));
    try std.testing.expectEqual(@as(usize, 1), try four.acquire(s1));
    try std.testing.expectEqual(@as(usize, 2), try four.acquire(s2));
    try std.testing.expectEqual(@as(usize, 3), try four.acquire(s3));
    try std.testing.expectError(error.TooManyStreams, four.acquire(s4));
    four.items[1].active_pos = 123;
    four.items[1].last_tok = 999;
    try std.testing.expectEqual(@as(?usize, 1), four.release(s1));
    try std.testing.expectEqual(@as(usize, 0), four.items[1].active_pos);
    try std.testing.expectEqual(@as(usize, 3), four.activeCount());
    try std.testing.expectEqual(@as(usize, 1), try four.acquire(s4));
    try std.testing.expectEqual(@as(?usize, 1), four.find(s4));
    try std.testing.expectEqual(@as(?usize, null), four.find(s1));

    const f1 = backendFacts(16, 1);
    try std.testing.expectEqual(@as(u32, 1), f1.max_streams);
    try std.testing.expect(!f1.hidden_rows and !f1.plain_share);
    try std.testing.expectEqual(@as(u32, 0), f1.batch_rows);

    const f16_df = backendFacts(16, 16);
    try std.testing.expectEqual(@as(u32, 16), f16_df.max_streams);
    try std.testing.expect(f16_df.hidden_rows and !f16_df.plain_share);
    try std.testing.expectEqual(@as(u32, 256), f16_df.batch_rows);

    const f16_plain = backendFacts(1, 16);
    try std.testing.expectEqual(@as(u32, 16), f16_plain.max_streams);
    try std.testing.expect(f16_plain.hidden_rows and f16_plain.plain_share);
    try std.testing.expectEqual(@as(u32, 16), f16_plain.batch_rows);
}

test "drafterBitsFromOpen preserves serve.Options.drafter_bits=0 and logs bf16 mode" {
    const bf16_opts = .{ .window = @as(usize, 8192), .streams = @as(usize, 1), .drafter = "d", .drafter_bits = @as(u8, 0) };
    const q4_opts: serve.Options = .{ .window = 8192, .streams = 1, .drafter = "d" };
    try std.testing.expectEqual(@as(u8, 0), drafterBitsFromOpen(bf16_opts));
    try std.testing.expectEqual(@as(u8, 4), drafterBitsFromOpen(q4_opts));
    try std.testing.expectEqualStrings("bf16", drafterBitsMode(0));
    try std.testing.expectEqualStrings("4", drafterBitsMode(4));
    try std.testing.expectEqualStrings("8", drafterBitsMode(8));
}

test "pickArgmaxF32 returns first largest finite index and rejects non-finite" {
    try std.testing.expectEqual(@as(u32, 2), try pickArgmaxF32(&.{ 1.0, 2.0, 5.0, 5.0, -1.0 }));
    try std.testing.expectError(error.NonFiniteLogits, pickArgmaxF32(&.{ 1.0, std.math.nan(f32) }));
    try std.testing.expectError(error.InvalidLogits, pickArgmaxF32(&.{}));
}

test "priceWidths spans 1..64 and packEvenSegs balances rows" {
    var w: [16]usize = undefined;
    try std.testing.expectEqual(@as(usize, 16), priceWidths(16, 16, &w));
    try std.testing.expectEqual(@as(usize, 16), priceWidths(16, 64, &w));
    try std.testing.expectEqual(@as(usize, 16), w[7]);
    try std.testing.expectEqual(@as(usize, 64), w[15]);
    var segs: [4]fwd.BatchSeg = undefined;
    try std.testing.expectEqual(@as(usize, 4), try packEvenSegs(4, 25, 256, 16, &segs));
    try std.testing.expectEqual(@as(usize, 7), segs[0].rows);
    try std.testing.expectEqual(@as(usize, 6), segs[3].rows);
    try std.testing.expectError(error.BadWindow, packEvenSegs(4, 65, 256, 16, &segs));
}

test "parseMaxChunk accepts 2048/4096/8192 and rejects others" {
    try std.testing.expectEqual(@as(?usize, null), parseMaxChunk(null));
    try std.testing.expectEqual(@as(?usize, 2048), parseMaxChunk("2048"));
    try std.testing.expectEqual(@as(?usize, 4096), parseMaxChunk("4096"));
    try std.testing.expectEqual(@as(?usize, 8192), parseMaxChunk("8192"));
    try std.testing.expectEqual(@as(?usize, null), parseMaxChunk("1024"));
    try std.testing.expectEqual(@as(?usize, null), parseMaxChunk("16384"));
    try std.testing.expectEqual(@as(?usize, null), parseMaxChunk("abc"));
}

test "parseSampleOn and sampleRequested gate greedy vs sampled cleanly" {
    try std.testing.expect(!parseSampleOn(null));
    try std.testing.expect(!parseSampleOn("0"));
    try std.testing.expect(parseSampleOn("1"));
    try std.testing.expect(parseSampleOn("on"));
    try std.testing.expect(!sampleRequested(false, .{ .seed = 1, .temperature = 0.7 }));
    try std.testing.expect(!sampleRequested(true, null));
    try std.testing.expect(!sampleRequested(true, .{ .seed = 1, .temperature = 0.0 }));
    try std.testing.expect(sampleRequested(true, .{ .seed = 1, .temperature = 0.7 }));
}

test "tree_mod and parseTreeOn contracts" {
    _ = tree_mod;
    try std.testing.expect(!parseTreeOn(null));
    try std.testing.expect(!parseTreeOn("0"));
    try std.testing.expect(parseTreeOn("1"));
    try std.testing.expect(parseTreeOn("on"));
}

test "formatVerifyPrices maps actual widths without uninitialized 16:0.00" {
    var buf: [256]u8 = undefined;
    var w16: [16]usize = undefined;
    const n16 = priceWidths(16, 16, &w16);
    var m16: [16]f64 = @splat(0);
    for (0..n16) |i| m16[i] = 29.0 + @as(f64, @floatFromInt(i));
    const out16 = try formatVerifyPrices(w16[0..n16], m16[0..n16], 16, &buf);
    try std.testing.expectEqualStrings("1:29.00 2:30.00 4:32.00 8:36.00 12:40.00 16:44.00", out16);

    var w32: [16]usize = undefined;
    const n32 = priceWidths(32, 32, &w32);
    try std.testing.expectEqual(@as(usize, 12), n32);
    var m32: [16]f64 = @splat(0);
    for (0..n32) |i| m32[i] = 20.0 + @as(f64, @floatFromInt(w32[i]));
    const out32 = try formatVerifyPrices(w32[0..n32], m32[0..n32], 32, &buf);
    try std.testing.expect(std.mem.indexOf(u8, out32, "16:0.00") == null);
    try std.testing.expectEqualStrings("1:21.00 2:22.00 4:24.00 8:28.00 12:32.00 16:36.00 24:44.00 32:52.00 (cap=32)", out32);

    var w64: [16]usize = undefined;
    const n64 = priceWidths(16, 64, &w64);
    var m64: [16]f64 = @splat(0);
    for (0..n64) |i| m64[i] = 10.0 + @as(f64, @floatFromInt(w64[i]));
    const out64 = try formatVerifyPrices(w64[0..n64], m64[0..n64], 64, &buf);
    try std.testing.expectEqualStrings("1:11.00 4:14.00 8:18.00 16:26.00 24:34.00 32:42.00 48:58.00 64:74.00 (cap=64)", out64);
}

test "parseLogitsDumpStep parses prefill/verify16/decode1 and numeric steps" {
    try std.testing.expectEqual(@as(usize, 0), parseLogitsDumpStep(null));
    try std.testing.expectEqual(@as(usize, 0), parseLogitsDumpStep("0"));
    try std.testing.expectEqual(@as(usize, 0), parseLogitsDumpStep("prefill"));
    try std.testing.expectEqual(@as(usize, 1), parseLogitsDumpStep("1"));
    try std.testing.expectEqual(@as(usize, 1), parseLogitsDumpStep("decode1"));
    try std.testing.expectEqual(@as(usize, 16), parseLogitsDumpStep("16"));
    try std.testing.expectEqual(@as(usize, 16), parseLogitsDumpStep("verify16"));
    try std.testing.expectEqual(@as(usize, 32), parseLogitsDumpStep("32"));
    try std.testing.expectEqual(@as(usize, 0), parseLogitsDumpStep("99"));
    try std.testing.expectEqual(@as(usize, 0), parseLogitsDumpStep("bogus"));
}
