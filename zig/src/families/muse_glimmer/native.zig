//! Muse-Glimmer-1.5-30B EXL3 text-only MVP for the native HIP server (single rank, single stream).

const std = @import("std");
const hip = @import("hip");
const lanes = @import("lanes");
const core = @import("core");
const api = @import("engine_api");
const serve = @import("hip_serve");
const config = @import("config.zig");
const load = @import("load.zig");
const fwd = @import("forward.zig");

const Allocator = std.mem.Allocator;
const Config = config.Config;
const Stream = lanes.Stream;
const Backend = lanes.backend.Backend;
const Feed = lanes.backend.Feed;
const Window = lanes.backend.Window;
const Verified = lanes.backend.Verified;
const DraftRequest = lanes.backend.DraftRequest;

pub const model_type = config.model_type;
pub const formats: []const []const u8 = &.{"exl3"};
pub const default_context: i64 = 16384;
pub const prefill_step: u32 = 0;
pub const slide_refusal = "--slide: Muse-Glimmer does not learn on HIP";
pub const confidence_refusal = "--mtp-confidence: Muse-Glimmer has no draft head";
pub const tp_refusal = "--tp: Muse-Glimmer text-only MVP runs on one HIP GPU; serve with --tp 1";
const max_chunk: usize = 256;

pub fn refusal(o: api.Open) ?[]const u8 {
    return if (o.tp != 1) tp_refusal else null;
}

pub const Loaded = struct {
    backend: Backend,
    facts: lanes.Model,
    rows: u32,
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
    tok_buf: hip.DeviceBuffer,
    context: usize,
    active_pos: usize = 0,
    last_tok: u32 = 0,
    next_handle: u64 = 1,
    tokens_by_handle: std.AutoHashMapUnmanaged(u64, u32) = .empty,
    startup: []u8,

    fn deinit(e: *Engine) void {
        e.tokens_by_handle.deinit(e.gpa);
        e.tok_buf.free();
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

    fn runIds(e: *Engine, ids: []const u32, pos0: usize, prefill_mode: bool, last_only: bool) !u32 {
        if (ids.len == 0 or pos0 + ids.len > e.context) return error.ContextOverflow;
        if (ids.len > max_chunk) return error.ChunkTooWide;
        var i32_buf: [max_chunk]i32 = undefined;
        for (ids, 0..) |tok, i| i32_buf[i] = @intCast(tok);
        try e.ids_buf.upload(0, std.mem.sliceAsBytes(i32_buf[0..ids.len]));
        e.arena.reset();
        try fwd.forward(e.makeOps(prefill_mode), &e.weights, &e.kv, e.ids_buf.base(), pos0, ids.len, e.logits_buf.base(), last_only);
        const head_rows: usize = if (last_only) 1 else ids.len;
        const parts = hip.launches.muse_glimmer.argmaxPartCount(e.weights.cfg.vocab);
        const part_v: u64 = if (parts > 1) try e.arena.of(f32, head_rows * parts) else 0;
        const part_i: u64 = if (parts > 1) try e.arena.of(i32, head_rows * parts) else 0;
        try hip.launches.muse_glimmer.argmaxParts(&e.lib, e.logits_buf.base(), part_v, part_i, e.tok_buf.base(), head_rows, e.weights.cfg.vocab, parts, e.stream.handle);
        try e.stream.synchronize();
        var out_id: [1]i32 = undefined;
        try e.tok_buf.download((head_rows - 1) * 4, std.mem.sliceAsBytes(&out_id));
        return @intCast(out_id[0]);
    }

    fn stash(e: *Engine, tok: u32) !u64 {
        const h = e.next_handle;
        e.next_handle += 1;
        try e.tokens_by_handle.put(e.gpa, h, tok);
        return h;
    }

    fn backend(e: *Engine) Backend {
        return .{ .ptr = e, .vtable = &vtable };
    }

    const vtable: Backend.VTable = .{
        .prefill = bPrefill,
        .first = bFirst,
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

    fn bPrefill(ptr: *anyopaque, s: *Stream) anyerror!void {
        const e = of(ptr);
        const prompt = s.prompt();
        if (prompt.len == 0 or prompt.len >= e.context) return error.ContextOverflow;
        e.active_pos = 0;
        var i: usize = 0;
        while (i < prompt.len) {
            const end = @min(i + max_chunk, prompt.len);
            e.last_tok = try e.runIds(prompt[i..end], i, true, true);
            i = end;
        }
        e.active_pos = prompt.len;
    }

    fn bFirst(ptr: *anyopaque, _: *Stream, _: u64) anyerror!u64 {
        const e = of(ptr);
        return e.stash(e.last_tok);
    }

    fn bQueue(ptr: *anyopaque, _: *Stream, feed: Feed, position: u64) anyerror!u64 {
        const e = of(ptr);
        const tok: u32 = switch (feed) {
            .value => |v| v,
            .handle => |h| e.tokens_by_handle.get(h) orelse return error.InvalidHandle,
        };
        const p: usize = @intCast(position);
        e.last_tok = try e.runIds(&.{tok}, p, false, true);
        e.active_pos = p + 1;
        return e.stash(e.last_tok);
    }

    fn bRead(ptr: *anyopaque, handle: u64) anyerror!u32 {
        const e = of(ptr);
        return e.tokens_by_handle.get(handle) orelse error.InvalidHandle;
    }

    fn bVerify(ptr: *anyopaque, windows: []const Window, out: []Verified) anyerror!void {
        const e = of(ptr);
        for (windows, 0..) |w, wi| {
            const n = w.rows();
            if (n == 0 or w.positions.len != n) return error.BadWindow;
            var cur = w.pending;
            var p0: usize = @intCast(w.positions[0]);
            out[wi].sampled[0] = try e.runIds(&.{cur}, p0, false, true);
            p0 += 1;
            for (w.tokens, 0..) |t, ti| {
                cur = t;
                out[wi].sampled[ti + 1] = try e.runIds(&.{cur}, p0, false, true);
                p0 += 1;
            }
            e.active_pos = p0;
        }
    }

    fn bKeep(_: *anyopaque, _: []const Window, _: []const []const u32) anyerror!void {}
    fn bDraft(_: *anyopaque, _: []const DraftRequest) anyerror!void {}

    fn bRelease(ptr: *anyopaque, _: *Stream) void {
        const e = of(ptr);
        e.tokens_by_handle.clearRetainingCapacity();
        e.active_pos = 0;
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

    const e = try gpa.create(Engine);
    errdefer gpa.destroy(e);
    var driver = try hip.Runtime.open();
    errdefer driver.close();
    var ctx = try hip.Context.init(&driver, dev.index);
    errdefer ctx.deinit();
    var lib = try hip.Launcher.load(&driver, dev.policy.choices(), hip.kernels.images);
    errdefer lib.unload();
    var stream = try hip.Stream.init(&driver);
    errdefer stream.deinit();

    var ck = try core.checkpoint.Checkpoint.openModel(a, io, dir);
    defer ck.close();
    var weights = try load.loadWeights(a, gpa, &driver, &ck, cfg);
    errdefer weights.deinit();
    var kv = try fwd.KvCache.init(&driver, cfg, ctx_len);
    errdefer kv.deinit();

    var counter = hip.Arena.counting();
    const count_ops: hip.ops.Ops = .{ .l = &lib, .bf16 = true, .stream = @ptrFromInt(0x1), .arena = &counter, .prefill = true, .window = false };
    try fwd.forward(count_ops, &weights, &kv, 1 << 40, 0, max_chunk, 1 << 40, true);
    const arena_bytes = counter.peak + (64 << 20);
    var arena = try hip.Arena.init(&driver, arena_bytes);
    errdefer arena.deinit();
    var ids_buf = try hip.DeviceBuffer.alloc(&driver, max_chunk * 4);
    errdefer ids_buf.free();
    var logits_buf = try hip.DeviceBuffer.alloc(&driver, cfg.vocab * 4);
    errdefer logits_buf.free();
    var tok_buf = try hip.DeviceBuffer.alloc(&driver, 4);
    errdefer tok_buf.free();

    const startup = try std.fmt.allocPrint(gpa, "muse_glimmer EXL3 text-only MVP ready: {d}L hidden={d} ctx={d} arena={d}MiB kv={d}MiB", .{ cfg.layers, cfg.hidden, ctx_len, arena_bytes >> 20, fwd.kvBytes(cfg, ctx_len) >> 20 });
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
        .tok_buf = tok_buf,
        .context = ctx_len,
        .startup = startup,
    };
    return .{
        .backend = e.backend(),
        .facts = .{ .exact_width = 1, .drafts = 0, .max_streams = 1 },
        .rows = 1,
        .ctx = e,
        .deinit = releaseLoaded,
        .streams = 1,
        .startup = startup,
        .offer = .{ .window = ctx_len },
    };
}

pub fn follow(a: Allocator, _: Allocator, _: std.Io, _: hip.Device, _: []const u8, _: anytype, problem: *[]const u8) anyerror!void {
    return refuse(a, problem, "{s}", .{tp_refusal});
}
