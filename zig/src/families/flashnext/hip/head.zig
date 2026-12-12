//! The MTP head on the drafting rank: its forward over (residual streams, next token) rows, and greedy draft chains.
const std = @import("std");
const hip = @import("hip");
const model = @import("model.zig");
const cache = @import("cache.zig");
const forward = @import("forward.zig");
const mixers = @import("mixers.zig");

const Ops = hip.ops.Ops;
const Tensor = hip.ops.Tensor;
const take = forward.take;

pub const Out = forward.Out;
/// Prompt-chunk slice size for MTP head prefill (multiple of 64/128 to keep head scratch bounded).
pub const prompt_chunk: usize = 1024;

/// Populates the MTP head's KV/index caches over `tokens` from `pos` in bounded arena slices.
pub fn runPrompt(
    o: Ops,
    m: *const model.Model,
    host: *forward.Host,
    hc: *cache.Caches,
    tokens: []const u32,
    pos: usize,
    media: ?@import("vision.zig").MediaView,
    out: forward.Out,
    off: usize,
    ones: hip.DeviceBuffer,
) !void {
    var r0: usize = 0;
    while (r0 < tokens.len) : (r0 += prompt_chunk) {
        const n = @min(prompt_chunk, tokens.len - r0);
        const mark = o.arena.mark();
        defer o.arena.release(mark);
        const seg = [_]forward.Seg{.{ .c = hc, .tokens = tokens[r0..][0..n], .pos = pos + r0, .media = media }};
        const stride = out.layout.rowStride(m.dims.streams, m.dims.hidden);
        const streams = forward.at(out.streams, (off + r0) * stride);
        _ = try runWithLayout(o, true, m, host, &seg, streams, out.layout, ones);
    }
}

/// The head's caches: one sparse layer at the whole model's heads.
pub fn caches(
    gpa: std.mem.Allocator,
    d: *const hip.Runtime,
    h: *const model.Head,
    cap: usize,
    act: model.Kind,
    eos: i64,
) !cache.Caches {
    return cachesPolicy(gpa, d, h, cap, act, eos, .{});
}

pub fn cachesPolicy(
    gpa: std.mem.Allocator,
    d: *const hip.Runtime,
    h: *const model.Head,
    cap: usize,
    act: model.Kind,
    eos: i64,
    policy: hip.Policy,
) !cache.Caches {
    return cache.Caches.initPolicy(gpa, d, h.dims, &.{false}, cap, act, eos, policy);
}

/// `segs`' tokens over `streams` (a row each) from each segment's `pos`; `prompt`: rows on prompt tiles.
pub fn run(
    ops: Ops,
    prompt: bool,
    m: *const model.Model,
    host: *forward.Host,
    segs: []const forward.Seg,
    streams: Tensor,
    ones: hip.DeviceBuffer,
) !Out {
    return runWithLayout(ops, prompt, m, host, segs, streams, .{}, ones);
}

fn runWithLayout(
    ops: Ops,
    prompt: bool,
    m: *const model.Model,
    host: *forward.Host,
    segs: []const forward.Seg,
    streams: Tensor,
    layout: hip.ops.exl3.HcLayout,
    ones: hip.DeviceBuffer,
) !Out {
    var o = ops;
    o.window = !prompt;
    o.prefill = prompt;
    const w = &m.mtp.?;
    const d = w.dims;
    var rows: usize = 0;
    for (segs) |g| rows += g.tokens.len;
    if (rows * d.streams * m.act.size() > ones.len) return error.HeadRowsPastOnes;
    const ids = try host.gpa.alloc(i32, rows);
    defer host.gpa.free(ids);
    const at_pos = try host.gpa.alloc(i32, rows);
    defer host.gpa.free(at_pos);
    const ends: []i32 = if (prompt) try host.gpa.alloc(i32, rows) else &.{};
    defer if (prompt) host.gpa.free(ends);
    const complete: []i32 = if (prompt) try host.gpa.alloc(i32, rows) else &.{};
    defer if (prompt) host.gpa.free(complete);
    var at: usize = 0;
    for (segs) |g| {
        for (g.tokens, 0..) |t, r| {
            if (t >= d.vocab) return error.InvalidToken; // embed reads the table at id unchecked
            ids[at + r] = @intCast(t);
            at_pos[at + r] = @intCast(g.pos + r);
            if (prompt) {
                ends[at + r] = @intCast(g.pos + r + 1);
                complete[at + r] = @intCast((g.pos + r + 1) / d.index_ratio);
            }
        }
        g.c.pooled = @min(g.c.pooled, g.pos / d.index_ratio);
        at += g.tokens.len;
    }
    const dev_ids = try host.put(o, std.mem.sliceAsBytes(ids));
    const dev_pos = try host.put(o, std.mem.sliceAsBytes(at_pos));
    const staged: ?mixers.Rows = if (prompt) .{
        .ends = try host.put(o, std.mem.sliceAsBytes(ends)),
        .complete = try host.put(o, std.mem.sliceAsBytes(complete)),
        .bound = 0,
    } else null;
    const emb = try take(o, m.act, rows * d.hidden);
    try o.embedRows(m.embed, dev_ids, rows, emb);
    if (o.stream != hip.counting) {
        const cs: hip.Stream = .{ .r = host.d, .handle = o.stream };
        var off: usize = 0;
        for (segs) |g| {
            if (g.media) |mv| try mv.inject(cs, forward.at(emb, off * d.hidden).ptr, g.pos + 1, g.tokens.len, 1);
            off += g.tokens.len;
        }
    }
    const en = try take(o, m.act, rows * d.hidden);
    try o.rms(emb, w.e_norm, en, rows, d.hidden, d.eps);
    const e = try o.project(en, w.fc_e, rows, false);
    const hn = try take(o, m.act, rows * d.wide());
    if (layout.isPlanar()) {
        try hip.launches.flashnext.rmsWidePlanar(o.l, streams.ptr, w.h_norm, hn.ptr, rows, d.streams, d.hidden, layout, d.eps, o.stream);
    } else {
        const waves = try take(o, .f32, rows * hip.Launcher.fn_wide_waves);
        try o.l.fn_rms_wide(
            @ptrFromInt(streams.ptr),
            @ptrFromInt(w.h_norm),
            @ptrFromInt(hn.ptr),
            @ptrFromInt(waves.ptr),
            @backingInt(m.act),
            @intCast(rows),
            @intCast(d.wide()),
            d.eps,
            o.stream,
        );
    }
    const h = try o.project(hn, w.fc_h, rows * d.streams, false);
    const x = try take(o, m.act, rows * d.wide());
    const l = w.layer;
    // the embedding broadcast over the streams: h += round(e * 1) per stream, then the layer's first norm
    try forward.hcNorm(o, m, h, e, .{ .ptr = ones.base(), .kind = m.act }, x, l.ahc.scale, rows);
    const inject = try take(o, m.act, rows * d.streams);
    const mixed = try forward.hcPre(o, m, l.ahc, x, rows, inject);
    if (o.stream != hip.counting) for (segs) |g| if (g.c.tier) |t| try t.prepareWrite(g.pos, g.tokens.len, o.stream);
    const branch = try mixers.sparse(o, m, d, l.mixer.sparse, segs, 0, mixed, rows, dev_pos, host, staged);
    if (prompt) {
        // Prompt prefill only populates the MTP KV/index caches; callers discard its return value.
        for (segs) |g| g.c.pooled = (g.pos + g.tokens.len) / d.index_ratio;
        return .{ .mixed = .{ .ptr = 0, .kind = m.act }, .streams = h };
    }
    try forward.hcNorm(o, m, h, branch, inject, x, l.mhc.scale, rows);
    const mixed2 = try forward.hcPre(o, m, l.mhc, x, rows, inject);
    const y = try hip.moe.run(o, m.act, l.moe, mixed2, rows, prompt);
    for (segs) |g| g.c.pooled = (g.pos + g.tokens.len) / d.index_ratio;
    if (prompt) return .{ .mixed = .{ .ptr = 0, .kind = m.act }, .streams = h };
    try forward.hcNorm(o, m, h, y, inject, x, w.mix.scale, rows);
    return .{ .mixed = try forward.hcPre(o, m, w.mix, x, rows, null), .streams = h };
}

/// Each mixed row's greedy draft token and probability; `window` for a shared round's rows, else a prompt's.
pub fn draws(
    ops: Ops,
    m: *const model.Model,
    host: *forward.Host,
    s: hip.Stream,
    mixed: Tensor,
    rows: usize,
    ids: []const u32,
    out: []u32,
    probs: []f32,
    window: bool,
) !void {
    var o = ops;
    o.window = window;
    const w = &m.mtp.?;
    const logits = try o.project(mixed, w.draft, rows, false);
    const arg = try o.arena.of(i32, 2 * rows);
    try o.argmaxRows(logits, rows, w.draft.n, arg);
    try o.tokenProb(logits, rows, w.draft.n, arg, arg + rows * 4);
    const at = std.mem.alignForward(usize, host.used, 16);
    const bytes = host.staging.bytes[at..][0 .. 2 * rows * 4];
    try hip.runtime.check(host.d.api.hipMemcpyDtoHAsync(bytes.ptr, @ptrFromInt(arg), 2 * rows * 4, s.handle));
    try s.synchronize();
    const words = std.mem.bytesAsSlice(u32, @as([]align(4) u8, @alignCast(bytes)));
    for (out[0..rows], probs[0..rows], words[0..rows], words[rows..]) |*t, *p, i, f| {
        t.* = ids[i];
        p.* = @bitCast(f);
    }
}
