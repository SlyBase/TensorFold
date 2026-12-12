//! Logprob rows from the head's logits on the host: a row downloaded whole, an fp64 normalizer, the best ids.
const std = @import("std");
const hip = @import("hip");
const lanes = @import("lanes");
const serve = @import("hip_serve");
const Engine = @import("engine.zig").Engine;
const forward = @import("forward.zig");

const Row = lanes.LogprobRow;
const max_top = lanes.logprob.max_top;
const sample = serve.sample;

/// Prompt rows whose logits one head launch makes: within the verify rows the scratch plan sized the head for.
const slice_rows = 64;

/// Row `l`'s logprobs for `pick` and its `count` best ids (logit descending, ties to the lower id), as logprob.bf16Row.
pub fn rowOf(l: []const u16, dtype: sample.Dtype, pick: u32, count: u8) Row {
    var most: f64 = -std.math.inf(f64);
    for (0..l.len) |i| most = @max(most, sample.widen(l, dtype, i));
    var sum: f64 = 0;
    for (0..l.len) |i| sum += @exp(@as(f64, sample.widen(l, dtype, i)) - most);
    const lse: f32 = @floatCast(most + @log(sum));
    var r: Row = .{ .token = pick, .logprob = sample.widen(l, dtype, pick) - lse, .count = max_top };
    var filled: usize = 0;
    for (0..l.len) |id| {
        const x = sample.widen(l, dtype, id);
        if (filled == max_top and x <= r.logprobs[max_top - 1] + lse) continue;
        var at = @min(filled, max_top - 1);
        while (at > 0 and x > r.logprobs[at - 1] + lse) : (at -= 1) {
            r.ids[at] = r.ids[at - 1];
            r.logprobs[at] = r.logprobs[at - 1];
        }
        r.ids[at] = @intCast(id);
        r.logprobs[at] = x - lse;
        filled = @min(filled + 1, max_top);
    }
    r.count = @min(count, max_top);
    return r;
}

pub fn dtypeOf(e: *const Engine) sample.Dtype {
    return if (e.act == .f16) .f16 else .bf16;
}

/// Rows [first, first + out.len / vocab) of a logits tensor (act dtype) into `out`, after the stream's work.
pub fn download(e: *Engine, logits: hip.ops.Tensor, first: usize, out: []u16) !void {
    try e.stream.synchronize();
    const bytes = e.cfg.vocab * 2;
    try hip.runtime.check(e.driver.api.hipMemcpyDtoH(std.mem.sliceAsBytes(out).ptr, @ptrFromInt(logits.ptr + first * bytes), out.len * 2));
}

/// Window rows [off, off + picks.len) of a round's logits as logprob rows for their drawn tokens.
pub fn windowRows(e: *Engine, logits: hip.ops.Tensor, off: usize, picks: []const u32, count: u8, gpa: std.mem.Allocator, rows: []Row) !void {
    const row = try gpa.alloc(u16, e.cfg.vocab);
    defer gpa.free(row);
    for (picks, rows[0..picks.len], 0..) |pick, *r, i| {
        try download(e, logits, off + i, row);
        r.* = rowOf(row, dtypeOf(e), pick, count);
    }
}

/// A prompt chunk's rows with a next prompt token: row r of `mixed` scores `next[r]`, appended to `rows` in order.
pub fn promptRows(e: *Engine, mixed: hip.ops.Tensor, next: []const u32, count: u8, gpa: std.mem.Allocator, rows: *std.ArrayList(Row)) !void {
    const hidden = e.weights.model.dims.hidden;
    const vocab = e.cfg.vocab;
    const host = try gpa.alloc(u16, slice_rows * vocab);
    defer gpa.free(host);
    var at: usize = 0;
    while (at < next.len) : (at += slice_rows) {
        const n = @min(slice_rows, next.len - at);
        const mark = e.arena.mark();
        defer e.arena.release(mark);
        const logits = try e.logits(e.ops(&e.arena), forward.at(mixed, at * hidden), n);
        try download(e, logits, 0, host[0 .. n * vocab]);
        for (0..n) |r| try rows.append(gpa, rowOf(host[r * vocab ..][0..vocab], dtypeOf(e), next[at + r], count));
    }
}

test "a row's normalizer, pick and best ids match logprob.bf16Row's on a bf16 row" {
    var l: [40]u16 = undefined;
    for (&l, 0..) |*w, i| w.* = @truncate(@as(u32, @bitCast(@as(f32, @floatFromInt((i * 7) % 13)) / 3.0)) >> 16);
    const want = lanes.logprob.bf16Row(&l, 5, 8);
    const got = rowOf(&l, .bf16, 5, 8);
    try std.testing.expectEqual(want.logprob, got.logprob);
    try std.testing.expectEqual(want.count, got.count);
    try std.testing.expectEqualSlices(u32, want.ids[0..8], got.ids[0..8]);
    try std.testing.expectEqualSlices(f32, want.logprobs[0..8], got.logprobs[0..8]);
}
