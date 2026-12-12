//! Tokens from logits rows on the device: argmax per greedy row, top_k + MARGIN candidates per sampled row.

const std = @import("std");
const hip = @import("hip");
const lanes = @import("lanes");
const sample = @import("sample.zig");

/// Most candidates a row downloads; wider requests (top_k 0, or past this) download the row and draw on the host.
pub const max_candidates = 512;
/// Most rows a screened decode round uploads per-row exact top-k thresholds for.
pub const max_screen_rows: usize = 8;

/// One row's draw: its sampling (null is greedy), the position that keys it, the grammar's allowed bits, a host copy.
pub const Request = struct {
    sampling: ?lanes.Sampling,
    position: u64,
    /// Structured output: only tokens whose bit is set (empty: every token).
    mask: []const u32 = &.{},
    /// The row's logits copied here (the prompt's last row, kept for a masked first draw).
    keep: ?[]u16 = null,
    /// The checkpoint's multiplicative penalty over prompt and reply tokens, applied once per seen token in FP32.
    repetition: f32 = 1,
    /// A checkpoint-forced final EOS, after its ordinary score processors.
    forced: ?u32 = null,
    history: []const u32 = &.{},
    /// OpenAI penalties count reply tokens only; history may also contain prompt tokens.
    reply: []const u32 = &.{},
    penalties: lanes.sampling.Penalties = .{},

    /// Per-row top-k count exact `head_screen` certifies (1 greedy, `top_k` sampled), else null for full head.
    pub fn screenK(r: Request) ?u32 {
        if (whole(r)) return null;
        if (greedy(r.sampling)) return 1;
        const s = r.sampling.?;
        if (s.top_k == 0 or @as(usize, s.top_k) + sample.MARGIN > max_candidates) return null;
        return s.top_k;
    }

    /// Whether this draw needs exact full-vocabulary logits beyond what exact `head_screen` certifies.
    pub fn needsFullLogits(r: Request) bool {
        return r.screenK() == null;
    }
};

/// Whether a row is drawn on the host from the whole row.
fn whole(r: Request) bool {
    return r.mask.len > 0 or r.keep != null or r.repetition != 1 or r.penalties.active() or r.forced != null;
}

/// A greedy row whose only host step is the grammar's mask: its argmax runs on the device with the bits applied.
fn deviceMasked(r: Request) bool {
    return r.mask.len > 0 and greedy(r.sampling) and r.keep == null and r.repetition == 1 and !r.penalties.active() and r.forced == null;
}

fn greedy(s: ?lanes.Sampling) bool {
    return if (s) |x| x.temperature <= 0.0 else true;
}

/// Candidates a sampled row asks for, or 0 when it takes the whole row.
fn candidates(s: lanes.Sampling, vocab: usize) usize {
    if (s.top_k == 0) return 0;
    const n = @min(vocab, @as(usize, s.top_k) + sample.MARGIN);
    return if (n > max_candidates) 0 else n;
}

fn view(comptime T: type, bytes: []u8) []T {
    return std.mem.bytesAsSlice(T, @as([]align(@alignOf(T)) u8, @alignCast(bytes)));
}

/// The same rows draw() submits to argmax; whole-row processors retain their host path.
pub fn needsArgmax(reqs: []const Request) bool {
    for (reqs) |r| if (!whole(r) and greedy(r.sampling)) return true;
    return false;
}

pub const Drawer = struct {
    gpa: std.mem.Allocator,
    d: *const hip.Runtime,
    dtype: sample.Dtype,
    vocab: usize,
    rows: usize,
    /// Per row: the candidate count, the argmax, then (rows, stride) candidate ids and value patterns.
    host: hip.HostBuffer,
    dev: hip.DeviceBuffer,
    row: hip.HostBuffer,
    /// Grammar bits of a round's greedy masked rows, pinned and on the device (made at the first such round).
    bits: ?struct { host: hip.HostBuffer, dev: hip.DeviceBuffer } = null,
    /// The next round needs full logits (head_screen.stageK); its screen is skipped.
    full_round: bool = false,

    /// Device bytes a drawer of `rows` rows holds: each row's argmax and its sampling candidates.
    pub fn deviceBytes(rows: usize) usize {
        return rows * (8 + max_candidates * 6);
    }

    pub fn init(gpa: std.mem.Allocator, d: *const hip.Runtime, dtype: sample.Dtype, vocab: usize, rows: usize) !Drawer {
        const bytes = deviceBytes(rows);
        const screen_off = std.mem.alignForward(usize, bytes, 4);
        var host = try hip.HostBuffer.alloc(d, screen_off + max_screen_rows * 4);
        errdefer host.free();
        @memset(host.bytes[screen_off..][0 .. max_screen_rows * 4], 0);
        var dev = try hip.DeviceBuffer.alloc(d, bytes);
        errdefer dev.free();
        return .{ .gpa = gpa, .d = d, .dtype = dtype, .vocab = vocab, .rows = rows, .host = host, .dev = dev, .row = try hip.HostBuffer.alloc(d, vocab * 2) };
    }

    /// Pinned host slice of per-row exact top-k thresholds for `head_screen` (untouched by `drawImpl`).
    pub fn screenK(w: *Drawer, rows: usize) []i32 {
        const base = std.mem.alignForward(usize, deviceBytes(w.rows), 4) / 4;
        const n: usize = @min(rows, max_screen_rows);
        return w.host.slice(i32)[base .. base + n];
    }

    pub fn deinit(w: *Drawer) void {
        if (w.bits) |*b| {
            b.dev.free();
            b.host.free();
        }
        w.row.free();
        w.dev.free();
        w.host.free();
    }

    /// Row r's offsets into the scratch of `stride` candidates over `n_rows` active rows: ks, argmax, ids, values.
    fn layout(w: *const Drawer, n_rows: usize, stride: usize) struct { arg: usize, ids: usize, vals: usize, total: usize } {
        const arg = w.rows * 4;
        const ids = arg + w.rows * 4;
        const vals = ids + n_rows * stride * 4;
        return .{ .arg = arg, .ids = ids, .vals = vals, .total = vals + n_rows * stride * 2 };
    }

    /// Where the argmax of a logits block's first rows goes on the device (a graph can hold the launch).
    pub fn argmaxAt(w: *const Drawer) u64 {
        return w.dev.base() + w.layout(0, 0).arg;
    }

    /// Queue the pinned DtoH copy of `rows` argmax ids (capturable inside a HIP graph after `argmaxRows`).
    pub fn downloadArgmax(w: *const Drawer, rows: usize, s: hip.abi.Stream) !void {
        if (rows > w.rows) return error.WindowTooWide;
        const at = w.layout(0, 0);
        try hip.raw.download(w.dev, at.arg, w.host.bytes[at.arg..][0 .. rows * 4], s);
    }

    /// `out[r]` the token of row r of `logits` per `reqs[r]`, stream synchronized; `argmaxed`: argmax is at `argmaxAt`.
    pub fn draw(w: *Drawer, o: hip.ops.Ops, stream: hip.Stream, logits: hip.ops.Tensor, reqs: []const Request, out: []u32, argmaxed: bool) !void {
        return w.drawImpl(o, stream, logits, reqs, out, argmaxed, false);
    }

    /// Like `draw`, when `argmax_copied` says `argmaxRows` and `downloadArgmax` ran in the round graph.
    pub fn drawReady(w: *Drawer, o: hip.ops.Ops, stream: hip.Stream, logits: hip.ops.Tensor, reqs: []const Request, out: []u32, argmax_copied: bool) !void {
        return w.drawImpl(o, stream, logits, reqs, out, argmax_copied, argmax_copied);
    }

    fn drawImpl(w: *Drawer, o: hip.ops.Ops, stream: hip.Stream, logits: hip.ops.Tensor, reqs: []const Request, out: []u32, argmaxed: bool, argmax_copied: bool) !void {
        const rows = reqs.len;
        if (rows > w.rows) return error.WindowTooWide;
        const ks = w.host.slice(i32)[0..rows];
        var stride: usize = 0;
        var any_greedy = false;
        var any_masked = false;
        for (reqs, ks) |r, *k| {
            k.* = 0;
            if (deviceMasked(r)) any_masked = true;
            if (whole(r)) continue;
            if (greedy(r.sampling)) {
                any_greedy = true;
            } else {
                const n = candidates(r.sampling.?, w.vocab);
                k.* = @intCast(n);
                stride = @max(stride, n);
            }
        }
        const at = w.layout(rows, stride);
        const base = w.dev.base();
        if (any_masked) {
            try w.argmaxMasked(o, stream, logits, reqs, base + at.arg);
        } else if (any_greedy and !argmaxed) try o.argmaxRows(logits, rows, w.vocab, base + at.arg);
        if (stride > 0) {
            try hip.raw.upload(w.dev, 0, std.mem.sliceAsBytes(ks), stream.handle);
            try o.topkRows(logits, rows, w.vocab, base, stride, base + at.ids, base + at.vals);
        }
        const host = w.host.bytes;
        if ((any_greedy and !argmax_copied) or any_masked) try hip.raw.download(w.dev, at.arg, host[at.arg..][0 .. rows * 4], stream.handle);
        if (stride > 0) try hip.raw.download(w.dev, at.ids, host[at.ids..at.total], stream.handle);
        try stream.synchronize();
        const arg = view(i32, host[at.arg..][0 .. rows * 4]);
        for (reqs, 0..) |r, i| {
            if (deviceMasked(r)) {
                out[i] = @intCast(arg[i]);
                continue;
            }
            if (whole(r)) {
                out[i] = try w.drawWhole(stream, logits, i, r);
                continue;
            }
            if (greedy(r.sampling)) {
                out[i] = @intCast(arg[i]);
                continue;
            }
            const s = r.sampling.?;
            const n: usize = @intCast(ks[i]);
            if (n == 0) {
                const bytes = w.vocab * 2;
                try hip.runtime.check(w.d.api.hipMemcpyDtoHAsync(w.row.bytes.ptr, @ptrFromInt(logits.ptr + i * bytes), bytes, stream.handle));
                try stream.synchronize();
                out[i] = try sample.draw(w.gpa, w.row.slice(u16)[0..w.vocab], w.dtype, s, r.position);
                continue;
            }
            const ids = view(i32, host[at.ids + i * stride * 4 ..][0 .. n * 4]);
            const vals = view(u16, host[at.vals + i * stride * 2 ..][0 .. n * 2]);
            var values: [max_candidates]f64 = undefined;
            var wide: [max_candidates]u64 = undefined;
            for (0..n) |j| {
                values[j] = sample.widen(vals, w.dtype, j);
                wide[j] = @intCast(ids[j]);
            }
            out[i] = @intCast(try lanes.sampling.choose(w.gpa, values[0..n], wide[0..n], r.position, s));
        }
    }

    /// Every row's argmax into `out` with each greedy masked row's bits applied (a row without a mask allows all).
    fn argmaxMasked(w: *Drawer, o: hip.ops.Ops, stream: hip.Stream, logits: hip.ops.Tensor, reqs: []const Request, out: u64) !void {
        const words = (w.vocab + 31) / 32;
        if (w.bits == null) {
            var host = try hip.HostBuffer.alloc(w.d, w.rows * words * 4);
            errdefer host.free();
            w.bits = .{ .host = host, .dev = try hip.DeviceBuffer.alloc(w.d, w.rows * words * 4) };
        }
        const b = &w.bits.?;
        const all = b.host.slice(u32)[0 .. reqs.len * words];
        for (reqs, 0..) |r, i| {
            const row = all[i * words ..][0..words];
            if (!deviceMasked(r)) {
                @memset(row, 0xFFFF_FFFF);
                continue;
            }
            // the host's mask: a token past the grammar's words is not allowed
            const n = @min(words, r.mask.len);
            @memcpy(row[0..n], r.mask[0..n]);
            @memset(row[n..], 0);
        }
        try hip.raw.upload(b.dev, 0, std.mem.sliceAsBytes(all), stream.handle);
        try o.argmaxRowsMasked(logits, reqs.len, w.vocab, b.dev.base(), words, out);
    }

    /// Row `i` downloaded whole: kept if asked, masked if asked, then drawn as an unmasked whole row is.
    fn drawWhole(w: *Drawer, stream: hip.Stream, logits: hip.ops.Tensor, i: usize, r: Request) !u32 {
        const bytes = w.vocab * 2;
        try hip.runtime.check(w.d.api.hipMemcpyDtoHAsync(w.row.bytes.ptr, @ptrFromInt(logits.ptr + i * bytes), bytes, stream.handle));
        try stream.synchronize();
        const row = w.row.slice(u16)[0..w.vocab];
        if (r.keep) |k| @memcpy(k, row);
        return w.drawHost(row, r);
    }

    /// A host row's token per `r`: its mask applied in place, then greedy or the keyed draw.
    pub fn drawHost(w: *const Drawer, row: []u16, r: Request) !u32 {
        if (r.forced) |id| {
            if (id >= row.len) return error.BadForcedToken;
            if (r.mask.len > 0 and (id / 32 >= r.mask.len or (r.mask[id / 32] >> @intCast(id % 32)) & 1 == 0)) return error.NoAllowedToken;
            return id;
        }
        if (r.mask.len > 0) sample.mask(row, w.dtype, r.mask);
        if (r.repetition == 1 and !r.penalties.active()) return sample.draw(w.gpa, row, w.dtype, r.sampling, r.position);
        const values = try w.gpa.alloc(f32, row.len);
        defer w.gpa.free(values);
        for (values, 0..) |*v, i| v.* = sample.widen(row, w.dtype, i);
        try process(w.gpa, values, r);
        return sample.drawWide(w.gpa, values, r.sampling, r.position);
    }
};

/// HF repetition processing widens raw scores before FP32 multiply/divide; it must not round back to BF16.
pub fn process(a: std.mem.Allocator, values: []f32, r: Request) !void {
    try lanes.repetition.apply(a, values, r.repetition, r.history);
    if (r.penalties.active()) {
        const counts = try a.alloc(u32, values.len);
        defer a.free(counts);
        @memset(counts, 0);
        for (r.reply) |id| {
            if (id >= values.len) return error.BadHistoryToken;
            counts[id] += 1;
        }
        for (values, counts) |*v, count| if (count != 0) {
            v.* -= r.penalties.of(count);
        };
    }
}

test "repetition keeps FP32 ranking and counts prompt tokens once, OpenAI penalties count only reply tokens" {
    var values = [_]f32{ 1.5, 1.3671875, -2, 4 };
    try process(std.testing.allocator, &values, .{ .sampling = null, .position = 0, .repetition = 1.1, .history = &.{ 0, 0, 2 }, .reply = &.{ 3, 3 }, .penalties = .{ .presence = 1, .frequency = 0.5 } });
    try std.testing.expectEqual(@as(f32, 1.5) / @as(f32, 1.1), values[0]);
    try std.testing.expectEqual(@as(f32, -2) * @as(f32, 1.1), values[2]);
    try std.testing.expectEqual(@as(f32, 2), values[3]);
    try std.testing.expectEqual(@as(u32, 1), try sample.drawWide(std.testing.allocator, values[0..2], null, 0));
    try std.testing.expectError(error.BadHistoryToken, process(std.testing.allocator, &values, .{ .sampling = null, .position = 0, .repetition = 1.1, .history = &.{4} }));
}

test "Request.screenK certifies greedy and bounded top_k without masks, penalties, keep, or forced" {
    const greedy_req: Request = .{ .sampling = null, .position = 0 };
    try std.testing.expectEqual(@as(?u32, 1), greedy_req.screenK());
    try std.testing.expect(!greedy_req.needsFullLogits());
    const t0_req: Request = .{ .sampling = .{ .temperature = 0, .top_k = 0, .top_p = 1 }, .position = 0 };
    try std.testing.expectEqual(@as(?u32, 1), t0_req.screenK());
    const topk_req: Request = .{ .sampling = .{ .temperature = 1, .top_k = 20, .top_p = 0.95 }, .position = 0 };
    try std.testing.expectEqual(@as(?u32, 20), topk_req.screenK());
    try std.testing.expect(!topk_req.needsFullLogits());
    const max_k: u32 = max_candidates - sample.MARGIN;
    const edge_ok: Request = .{ .sampling = .{ .temperature = 1, .top_k = max_k, .top_p = 1 }, .position = 0 };
    try std.testing.expectEqual(@as(?u32, max_k), edge_ok.screenK());
    const edge_wide: Request = .{ .sampling = .{ .temperature = 1, .top_k = max_k + 1, .top_p = 1 }, .position = 0 };
    try std.testing.expectEqual(@as(?u32, null), edge_wide.screenK());
    const full_vocab: Request = .{ .sampling = .{ .temperature = 1, .top_k = 0, .top_p = 0.95 }, .position = 0 };
    try std.testing.expect(full_vocab.needsFullLogits());
    const masked: Request = .{ .sampling = .{ .temperature = 1, .top_k = 20, .top_p = 0.95 }, .position = 0, .mask = &.{1} };
    try std.testing.expect(masked.needsFullLogits());
    const penalized: Request = .{ .sampling = .{ .temperature = 1, .top_k = 20, .top_p = 0.95 }, .position = 0, .repetition = 1.1 };
    try std.testing.expect(penalized.needsFullLogits());
    var buf: [Drawer.deviceBytes(8) + max_screen_rows * 4]u8 align(8) = undefined;
    @memset(&buf, 0);
    var fake: Drawer = .{ .gpa = std.testing.allocator, .d = undefined, .dtype = .bf16, .vocab = 128, .rows = 8, .host = .{ .r = undefined, .bytes = &buf }, .dev = undefined, .row = undefined };
    for (1..max_screen_rows + 1) |r| {
        const ks = fake.screenK(r);
        try std.testing.expectEqual(r, ks.len);
        for (ks, 0..) |*k, i| k.* = @intCast(i + 10);
        try std.testing.expectEqual(@as(i32, @intCast(r + 9)), ks[r - 1]);
    }
}
