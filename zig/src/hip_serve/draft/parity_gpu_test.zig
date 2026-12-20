//! The HIP drafter's first round against a reference's: its taps absorbed, one block held, candidates and walk compared.
//! TF_DRAFT_PARITY_TARGET (the target checkpoint: embedding and head), TF_DRAFT_PARITY_DRAFTER (the drafter) and
//! TF_DRAFT_PARITY_CASES (a directory of `<name>.taps`, the reference's BF16 tap rows, and `<name>.json`: prompt_len,
//! anchor, draft, cand, unary of its first round) name the inputs; without them the check skips.
const std = @import("std");
const hip = @import("hip");
const core = @import("core");
const lanes = @import("lanes");
const serve = @import("hip_serve");

/// No per-thread alternate signal stack: its thread-local leaves HIP's threads too little stack to start.
pub const std_options: std.Options = .{ .signal_stack_size = null };

const t = std.testing;
const gpa = t.allocator;
const draft = serve.draft;
const dr = lanes.drafter;

/// Tap ring rows the check uploads: every case's prompt fits.
const ring_rows = 1024;

fn env(a: std.mem.Allocator, key: []const u8) !?[]u8 {
    return t.environ.getAlloc(a, key) catch |err| switch (err) {
        error.EnvironmentVariableMissing => null,
        else => err,
    };
}

const Case = struct {
    prompt_len: usize,
    anchor: u32,
    draft: []const u32,
    cand: []const []const u32,
    unary: []const []const f64,
};

/// The target's embedding or head as stored (ModelOpt NVFP4).
fn projection(up: *const hip.Upload, ck: *core.Checkpoint, key: []const u8) !hip.quant.Projection {
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const h = try hip.quant.nvfp4.read(arena.allocator(), ck, key);
    const v = try hip.quant.nvfp4.view(try hip.quant.nvfp4.upload(up.uploader(), h), false);
    return .{ .n = v.n, .k = v.k, .nvfp4 = v.matrix };
}

test "the drafter's first round matches the reference's candidates and walk" {
    var arena_state: std.heap.ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const a = arena_state.allocator();
    const target_dir = (try env(a, "TF_DRAFT_PARITY_TARGET")) orelse return error.SkipZigTest;
    const drafter_dir = (try env(a, "TF_DRAFT_PARITY_DRAFTER")) orelse return error.SkipZigTest;
    const cases_dir = (try env(a, "TF_DRAFT_PARITY_CASES")) orelse return error.SkipZigTest;

    var r = try hip.Runtime.open();
    defer r.close();
    var ctx = try hip.Context.init(&r, 0);
    defer ctx.deinit();
    var stream = try hip.Stream.init(&r);
    defer stream.deinit();
    var lib = try hip.Launcher.load(&r, .{ .products = .{ .gfx12 = true } }, hip.kernels.images);
    defer lib.unload();
    if (hip.caps.Caps.of(hip.kernels.arch).?.act != .bf16) return error.SkipZigTest;

    var buffers: std.ArrayList(hip.DeviceBuffer) = .empty;
    defer {
        for (buffers.items) |*b| b.free();
        buffers.deinit(gpa);
    }
    const up: hip.Upload = .{ .r = &r, .buffers = &buffers, .gpa = gpa };
    var ck = try core.Checkpoint.openModelPrefixes(gpa, t.io, target_dir, &.{ "lm_head", "model.language_model.embed_tokens" });
    defer ck.close();
    const embed = try projection(&up, &ck, "model.language_model.embed_tokens");
    const head = try projection(&up, &ck, "lm_head");

    const c0 = try serve.draft_config.Config.read(gpa, t.io, drafter_dir, .{ .hidden = embed.k, .layers = 52, .vocab = embed.n });
    var taps: serve.draft_config.Taps = .{ .rows = ring_rows };
    for (c0.tapLayers(), 0..) |l, i| taps.layers[i] = l;
    taps.n = c0.n_taps;
    const target: draft.Target = .{
        .driver = &r,
        .lib = &lib,
        .stream = stream,
        .act = .bf16,
        .spec = .{ .hidden = embed.k, .layers = 52, .vocab = embed.n },
        .embed = embed,
        .head = head,
        .taps = &taps,
    };
    const d = try draft.Draft.init(gpa, t.io, target, drafter_dir, 1);
    defer d.deinit();
    const drafter = d.drafter();
    const c = d.c;
    const row_bytes = c.n_taps * c.hidden * 2;
    var ring = try hip.DeviceBuffer.alloc(&r, ring_rows * row_bytes);
    defer ring.free();

    var dir = try std.Io.Dir.cwd().openDir(t.io, cases_dir, .{ .iterate = true });
    defer dir.close(t.io);
    var names: std.ArrayList([]const u8) = .empty;
    var it = dir.iterate();
    while (try it.next(t.io)) |e| if (std.mem.endsWith(u8, e.name, ".json")) try names.append(a, try a.dupe(u8, e.name[0 .. e.name.len - 5]));
    std.mem.sort([]const u8, names.items, {}, struct {
        fn lt(_: void, x: []const u8, y: []const u8) bool {
            return std.mem.lessThan(u8, x, y);
        }
    }.lt);
    if (names.items.len == 0) return error.NoCases;

    var failed = false;
    for (names.items) |name| {
        const json = try dir.readFileAlloc(t.io, try std.fmt.allocPrint(a, "{s}.json", .{name}), a, .limited(1 << 22));
        const case = try std.json.parseFromSliceLeaky(Case, a, json, .{ .ignore_unknown_fields = true });
        const n = case.prompt_len;
        const tap_bytes = try dir.readFileAlloc(t.io, try std.fmt.allocPrint(a, "{s}.taps", .{name}), a, .limited(ring_rows * row_bytes));
        if (tap_bytes.len != n * row_bytes or n > ring_rows) return error.BadCase;
        try ring.upload(0, tap_bytes);

        var s: lanes.Stream = undefined;
        try drafter.vtable.open(drafter.ptr, &s);
        defer drafter.vtable.release(drafter.ptr, &s);
        const features: lanes.backend.Features = .{ .buffer = ring.base(), .rows = @intCast(n), .row_bytes = @intCast(row_bytes), .space = .device, .dtype = .bf16 };
        try drafter.vtable.absorb(drafter.ptr, &.{.{ .stream = &s, .features = features, .start = 0, .follow = &.{} }});
        const per = c.block - 1;
        // the anchor sits at position n, the context's end; a hold names the position after it
        try drafter.vtable.hold(drafter.ptr, &.{.{ .stream = &s, .pending = case.anchor, .position = n + 1, .depth = @intCast(per) }});
        const held = try a.alloc(u32, per);
        try drafter.vtable.held(drafter.ptr, &.{&s}, &.{held});

        const top_ids = std.mem.bytesAsSlice(u32, d.scalars.bytes[d.layout.top_ids..][0 .. 4 * per * c.topk]);
        var top1: usize = 0;
        var overlap: usize = 0;
        var worst: f64 = 0;
        for (0..per) |step| {
            const ids = top_ids[step * c.topk ..][0..c.topk];
            const vals = d.logits[step * c.topk ..][0..c.topk];
            // the device's top-k comes unsorted: compare each side's best logit
            if (ids[std.mem.indexOfMax(f32, vals)] == case.cand[step][std.mem.indexOfMax(f64, case.unary[step])]) top1 += 1;
            for (ids, vals) |id, v| for (case.cand[step], case.unary[step]) |rid, rv| if (id == rid) {
                overlap += 1;
                worst = @max(worst, @abs(@as(f64, v) - rv));
            };
        }
        var walk: usize = 0;
        while (walk < per and held[walk] == case.draft[walk]) walk += 1;
        std.debug.print("parity {s}: n={d} anchor={d} top1={d}/{d} overlap={d}/{d} unary_maxabs={d:.4} walk_prefix={d}/{d} held={any}\n", .{ name, n, case.anchor, top1, per, overlap, per * c.topk, worst, walk, per, held });
        // the walk is what verify sees; bf16 drift flips near-tied unary top-1s deep in the block, which the selector settles
        if (walk < per or overlap * 16 < per * c.topk * 14) failed = true;
    }
    if (failed) return error.ParityMismatch;
}
