//! Flash Next's forward on a HIP rank: a stream's rows through every layer, a window's each with a serial step's bits.
const std = @import("std");
const hip = @import("hip");
const model = @import("model.zig");
const cache = @import("cache.zig");
const tables = @import("tables.zig");
const ple_pin = @import("ple_pin.zig");
const ple_pipe = @import("ple_pipe.zig");
const ple_late = @import("ple_late.zig");
const ple_layer = @import("ple_layer.zig");
const ple = ple_layer.ple;
const pleKv = ple_layer.pleKv;
const mixers = @import("mixers.zig");
const decode_m5 = @import("decode_m5.zig");
const exl3_path = @import("exl3_fused_path.zig");
const taps_mod = @import("taps.zig");
const ngram = @import("ngram.zig");
const media_mod = @import("media.zig");

const Ops = hip.ops.Ops;
const Tensor = hip.ops.Tensor;
const Kind = hip.ops.Kind;

/// What a forward reads from the host: the pinned staging its uploads go through, and the n-gram tables.
pub const Host = struct {
    gpa: std.mem.Allocator,
    d: *const hip.Runtime,
    staging: hip.HostBuffer,
    /// Bytes of `staging` this forward used: the stream is synchronized before a forward starts again.
    used: usize = 0,
    tables: *tables.Tables,
    /// Zero-copy host-pinned Q8_0 n-gram table (when active, GPU hashes + gathers over PCIe with no PlePipe).
    ple_pin: ?*ple_pin.Pin = null,
    /// Double-buffered async PLE gather + copy pipeline for prompt prefill (null when `ple_pin` is active or dry-run).
    ple_pipe: ?*ple_pipe.Pipe = null,
    /// A window's n-gram rows staged for the gather that follows its first layers' launches (`ple_late.zig`).
    late: ple_late.Round = .{},

    /// `bytes` copied through the staging into fresh arena memory, queued on the stream.
    pub fn put(h: *Host, o: Ops, bytes: []const u8) !u64 {
        const from = std.mem.alignForward(usize, h.used, 16);
        if (from + bytes.len > h.staging.bytes.len) return error.StagingTooSmall;
        const dst = try o.arena.take(bytes.len);
        @memcpy(h.staging.bytes[from..][0..bytes.len], bytes);
        h.used = from + bytes.len;
        if (o.stream != hip.counting and bytes.len > 0) try hip.runtime.check(h.d.api.hipMemcpyHtoDAsync(
            @ptrFromInt(dst),
            h.staging.bytes[from..].ptr,
            bytes.len,
            o.stream,
        ));
        return dst;
    }
};

/// A device buffer of `n` values of `kind` from the arena.
pub fn take(o: Ops, kind: Kind, n: usize) !Tensor {
    return .{ .ptr = try o.arena.take(n * kind.size()), .kind = kind };
}

/// `t` advanced by `n` values.
pub fn at(t: Tensor, n: usize) Tensor {
    return .{ .ptr = t.ptr + n * t.kind.size(), .kind = t.kind };
}

/// One call's rows: their tokens, the position of the first, and whether they are a window (else a prompt's).
pub const Call = struct { tokens: []const u32, pos: usize, window: bool, marks: []const Mark = &.{} };

/// One stream's rows in a forward: its caches, tokens, first row position, prompt-cache marks, and optional image view.
pub const Seg = struct {
    c: *cache.Caches,
    tokens: []const u32,
    pos: usize,
    marks: []const Mark = &.{},
    media: ?media_mod.MediaView = null,
};

/// A kept row inside a prompt chunk (a multiple of 64): its linear and n-gram state to `side`, as a chunk ending there.
pub const Mark = struct { row: usize, side: u64 };

/// The next prompt chunk's metadata so PlePipe starts gathering it right after layer 1 of the current chunk.
pub const Prefetch = struct { stream_id: u32, pos: usize, history: [ngram.context]i64, tokens: []const u32 };

/// The final mixer's rows (rows, hidden) for the head, and the residual streams (planar or [rows, wide]) before it.
pub const Out = struct {
    mixed: Tensor,
    streams: Tensor,
    layout: hip.ops.exl3.HcLayout = .{},

    /// Copies one row's streams into contiguous `[S, H]` device buffer `dst`.
    pub fn copyRow(self: Out, dims: model.Dims, dst: hip.DeviceBuffer, row: usize, s: hip.abi.Stream) !void {
        const es = self.streams.kind.size();
        const hb = dims.hidden * es;
        if (!self.layout.isPlanar()) {
            return hip.raw.copy(dst, 0, self.streams.ptr + row * dims.wide() * es, dims.wide() * es, s);
        }
        for (0..dims.streams) |st| {
            const src = self.streams.ptr + (st * self.layout.stream_stride + row * self.layout.row_stride) * es;
            try hip.raw.copy(dst, st * hb, src, hb, s);
        }
    }
};

const hc = @import("hc.zig");
pub const hcPre = hc.hcPre;
pub const hcBranch = hc.hcBranch;
pub const hcNorm = hc.hcNorm;

/// A forward's host inputs, laid out in one span of the staging (byte offsets into it) and sent up in one copy.
pub const Staged = struct {
    from: usize = 0,
    len: usize = 0,
    ids: usize = 0,
    pos: usize = 0,
    ends: usize = 0,
    complete: usize = 0,
    local: usize = 0,
    words: usize = 0,
    scales: usize = 0,
    biases: usize = 0,
    tokens: usize = 0,
    ngram_meta: usize = 0,
    /// Blocks a window's scores walk: all its caches can hold, so the launch is the same at any position.
    bound: usize = 0,
    /// Each row's tap ring (u64s; none staged without taps).
    rings: usize = 0,
    /// Per-QSA-layer batched FnSparseSlot descriptors, one a row, for multi-stream windows.
    sparse_slots: usize = 0,
    sparse_slot_stride: usize = 0,
    /// Per-stream PLE tail pointers for single-token multi-stream windows.
    ple_tails: usize = 0,
    ple_tail_count: usize = 0,
    /// Where the n-gram part (local ids to biases) starts when a late gather sends it; 0: the one copy sends all.
    late: usize = 0,
};

/// The staged inputs on the device: token ids (one a stream), positions, ends, complete blocks, n-gram rows.
pub const Inputs = struct {
    ids: u64,
    pos: u64,
    ends: u64,
    complete: u64,
    local: u64,
    words: u64,
    scales: u64,
    biases: u64,
    tokens: u64 = 0,
    ngram_meta: u64 = 0,
    bound: usize,
    rings: u64,
    sparse_slots: u64 = 0,
    sparse_slot_stride: usize = 0,
    ple_tails: u64 = 0,
};

/// Whether `g`'s window rows can join other streams' in a batched QSA launch: flat device KV, raw ring clear of them.
pub fn qsaBatchSeg(d: model.Dims, g: Seg) bool {
    const raw_cap = g.c.layout.raw_cap;
    return g.tokens.len > 0 and g.c.tier == null and !g.c.layout.tiered and
        raw_cap % d.index_ratio == 0 and g.tokens.len + d.index_ratio - 1 <= raw_cap;
}

/// Every host input of a forward of `segs` staged, n-gram rows hashed and gathered (a late gather's hashed): no launch.
pub fn stage(m: *const model.Model, host: *Host, segs: []const Seg, window: bool) !Staged {
    const d = m.dims;
    const t = host.tables;
    if (d.ple_dim / t.rows.dims != ngram.heads) return error.UnsupportedNgramHeads;
    var rows: usize = 0;
    for (segs) |g| rows += g.tokens.len;
    const pinned = host.ple_pin != null;
    if (window and !pinned) if (host.ple_pipe) |pp| pp.settleAhead();
    const n16 = if (pinned) 0 else rows * ngram.heads;
    host.late.on = window and !pinned and !t.workers.resident and rows <= host.late.ids.len and ple_late.fits(m);
    var n_qsa: usize = 0;
    var batch_qsa = window and segs.len > 1 and m.kv_tier == .device;
    if (batch_qsa) {
        for (segs) |g| if (!qsaBatchSeg(d, g)) {
            batch_qsa = false;
            break;
        };
        if (batch_qsa) for (m.layers) |l| if (l.mixer == .sparse) {
            n_qsa += 1;
        };
        if (n_qsa == 0) batch_qsa = false;
    }
    var batch_ple = window and segs.len > 1 and rows == segs.len and m.act == .bf16 and (d.wide() & 7) == 0 and d.ple_taps > 0 and d.ngram > 0;
    if (batch_ple) for (segs) |g| if (g.tokens.len != 1 or (g.c.tail() & 15) != 0) {
        batch_ple = false;
        break;
    };
    const Slot = hip.launches.flashnext.FnSparseSlot;
    var s: Staged = .{
        .from = std.mem.alignForward(usize, host.used, 16),
        .sparse_slot_stride = if (batch_qsa) rows else 0,
        .ple_tail_count = if (batch_ple) segs.len else 0,
    };
    var used: usize = 0;
    inline for (.{
        .{ "ids", rows * d.streams * 4 },
        .{ "pos", rows * 4 },
        .{ "ends", rows * 4 },
        .{ "complete", rows * 4 },
        .{ "rings", if (m.taps.n > 0) rows * 8 else 0 },
        .{ "tokens", if (pinned) rows * 4 else 0 },
        .{ "ngram_meta", if (pinned) segs.len * ple_pin.meta_bytes else 0 },
        .{ "sparse_slots", if (batch_qsa) n_qsa * rows * @sizeOf(Slot) else 0 },
        .{ "ple_tails", if (batch_ple) segs.len * 8 else 0 },
        .{ "local", n16 * 4 },
        .{ "words", n16 * t.wordBytes() },
        .{ "scales", n16 * t.tableBytes() },
        .{ "biases", n16 * t.biasBytes() },
    }) |f| {
        @field(s, f[0]) = used;
        used = std.mem.alignForward(usize, used + f[1], 16);
    }
    s.len = used;
    if (host.late.on) s.late = s.local;
    if (s.from + used > host.staging.bytes.len) return error.StagingTooSmall;
    const span = host.staging.bytes[s.from..][0..used];
    const ints = struct {
        fn of(b: []u8, off: usize, n: usize) []i32 {
            return @as([*]i32, @ptrCast(@alignCast(b[off..].ptr)))[0..n];
        }
    }.of;
    const ids = ints(span, s.ids, rows * d.streams);
    const pos = ints(span, s.pos, rows);
    const ends = ints(span, s.ends, rows);
    const complete = ints(span, s.complete, rows);
    if (taps_mod.capturePass(&m.taps, segs.len, rows, window)) taps_mod.stageRings(@as([*]u64, @ptrCast(@alignCast(span[s.rings..].ptr)))[0..rows], segs, if (!window) m.taps.prompt_ring else 0, m.taps.rowBytes(d.hidden));
    if (!pinned) for (ints(span, s.local, n16), 0..) |*x, i| {
        x.* = @intCast(i);
    };
    var hashed_stack: [max_segs * cache.max_window][ngram.heads]u32 = undefined;
    const hashed_heap = if (!pinned and rows > hashed_stack.len) try host.gpa.alloc([ngram.heads]u32, rows) else null;
    defer if (hashed_heap) |h| host.gpa.free(h);
    const hashed: [][ngram.heads]u32 = if (pinned) &.{} else if (host.late.on) host.late.ids[0..rows] else if (hashed_heap) |h| h else hashed_stack[0..rows];
    const tok_flat: []i32 = if (pinned) ints(span, s.tokens, rows) else &.{};
    const meta_all: []i64 = if (pinned)
        @as([*]i64, @ptrCast(@alignCast(span[s.ngram_meta..].ptr)))[0 .. segs.len * ple_pin.meta_words]
    else
        &.{};
    var row: usize = 0;
    for (segs, 0..) |g, si| {
        const n = g.tokens.len;
        for (g.tokens, 0..) |tok, r| {
            if (tok >= d.vocab) return error.InvalidToken; // embed reads the table at id unchecked
            for (0..d.streams) |k| ids[(row + r) * d.streams + k] = @intCast(tok);
            if (pinned) tok_flat[row + r] = @intCast(tok);
            pos[row + r] = @intCast(g.pos + r);
            ends[row + r] = @intCast(g.pos + r + 1);
            complete[row + r] = @intCast((g.pos + r + 1) / d.index_ratio);
        }
        if (pinned)
            ple_pin.Pin.writeMeta(meta_all[si * ple_pin.meta_words ..][0..ple_pin.meta_words], &t.hasher, g.c.history)
        else
            t.hasher.ids(g.c.history, g.tokens, hashed[row..][0..n]);
        row += n;
    }
    if (host.late.on) host.late.arm(rows, span, s.local, s.words, s.scales, s.biases) else if (!pinned) {
        const flat: []const u32 = @as([*]const u32, @ptrCast(hashed.ptr))[0..n16];
        try t.gather(
            flat,
            span[s.words..][0 .. n16 * t.wordBytes()],
            span[s.scales..][0 .. n16 * t.tableBytes()],
            span[s.biases..][0 .. n16 * t.biasBytes()],
        );
    }
    if (batch_qsa) {
        const dst_slots = @as([*]Slot, @ptrCast(@alignCast(span[s.sparse_slots..].ptr)))[0 .. n_qsa * rows];
        var qi: usize = 0;
        for (m.layers, 0..) |l, li| {
            if (l.mixer != .sparse) continue;
            var at_row: usize = 0;
            for (segs) |g| {
                const kv = g.c.sparse(li);
                const slot: Slot = .{ .kv_k = kv.k, .kv_v = kv.v, .raw = kv.raw, .pooled = kv.pooled, .cap = @intCast(g.c.layout.cap), .raw_cap = @intCast(g.c.layout.raw_cap) };
                @memset(dst_slots[qi * rows + at_row ..][0..g.tokens.len], slot);
                at_row += g.tokens.len;
            }
            qi += 1;
        }
    }
    if (batch_ple) {
        const dst_tails = @as([*]u64, @ptrCast(@alignCast(span[s.ple_tails..].ptr)))[0..segs.len];
        for (segs, 0..) |g, si| dst_tails[si] = g.c.tail();
    }
    // a window's scores walk every block its caches hold: the launch is the same at any position
    if (window) for (segs) |g| {
        s.bound = @max(s.bound, g.c.layout.cap / d.index_ratio);
    };
    host.used = s.from + used;
    return s;
}

/// Lightweight host inputs (`ids`, `pos`, `ends`, `complete`) for async PLE prefill; n-gram rows go through PlePipe.
pub fn stageMeta(m: *const model.Model, host: *Host, segs: []const Seg) !Staged {
    const d = m.dims;
    var rows: usize = 0;
    for (segs) |g| rows += g.tokens.len;
    var s: Staged = .{ .from = std.mem.alignForward(usize, host.used, 16) };
    var used: usize = 0;
    inline for (.{
        .{ "ids", rows * d.streams * 4 },
        .{ "pos", rows * 4 },
        .{ "ends", rows * 4 },
        .{ "complete", rows * 4 },
        .{ "rings", if (m.taps.n > 0) rows * 8 else 0 },
    }) |f| {
        @field(s, f[0]) = used;
        used = std.mem.alignForward(usize, used + f[1], 16);
    }
    s.len = used;
    if (s.from + used > host.staging.bytes.len) return error.StagingTooSmall;
    const span = host.staging.bytes[s.from..][0..used];
    const ints = struct {
        fn of(b: []u8, off: usize, n: usize) []i32 {
            return @as([*]i32, @ptrCast(@alignCast(b[off..].ptr)))[0..n];
        }
    }.of;
    const ids = ints(span, s.ids, rows * d.streams);
    const pos = ints(span, s.pos, rows);
    const ends = ints(span, s.ends, rows);
    const complete = ints(span, s.complete, rows);
    if (m.taps.n > 0 and taps_mod.capturePrompt(&m.taps, segs.len, rows)) taps_mod.stageRings(@as([*]u64, @ptrCast(@alignCast(span[s.rings..].ptr)))[0..rows], segs, m.taps.prompt_ring, m.taps.rowBytes(d.hidden));
    var row: usize = 0;
    for (segs) |g| {
        for (g.tokens, 0..) |tok, r| {
            if (tok >= d.vocab) return error.InvalidToken;
            for (0..d.streams) |k| ids[(row + r) * d.streams + k] = @intCast(tok);
            pos[row + r] = @intCast(g.pos + r);
            ends[row + r] = @intCast(g.pos + r + 1);
            complete[row + r] = @intCast((g.pos + r + 1) / d.index_ratio);
        }
        row += g.tokens.len;
    }
    host.used = s.from + used;
    return s;
}

/// The staged span up to fresh arena memory in one copy, queued on the stream (inside a graph when one records).
pub fn send(o: Ops, host: *Host, s: Staged) !Inputs {
    const dst = try o.arena.take(s.len);
    if (o.stream != hip.counting) try hip.runtime.check(host.d.api.hipMemcpyHtoDAsync(
        @ptrFromInt(dst),
        host.staging.bytes[s.from..].ptr,
        if (s.late != 0) s.late else s.len,
        o.stream,
    ));
    return .{
        .ids = dst + s.ids,
        .pos = dst + s.pos,
        .ends = dst + s.ends,
        .complete = dst + s.complete,
        .local = dst + s.local,
        .words = dst + s.words,
        .scales = dst + s.scales,
        .biases = dst + s.biases,
        .tokens = dst + s.tokens,
        .ngram_meta = dst + s.ngram_meta,
        .bound = s.bound,
        .rings = dst + s.rings,
        .sparse_slots = if (s.sparse_slot_stride > 0) dst + s.sparse_slots else 0,
        .sparse_slot_stride = s.sparse_slot_stride,
        .ple_tails = if (s.ple_tail_count > 0) dst + s.ple_tails else 0,
    };
}

/// Which final mixer rows `runWithPrefetch` computes: all rows, only the last row (final prefill chunk), or none.
pub const MixMode = enum { all, last_row, none };

/// Every segment's rows through every layer: one stream's prompt chunk, or several streams' windows together.
pub fn run(ops: Ops, m: *const model.Model, host: *Host, segs: []const Seg, window: bool, staged: Staged) !Out {
    return runWithPrefetch(ops, m, host, segs, window, staged, null, .all);
}

/// `run`, overlapping host n-gram gather + H2D upload with embed/layer 0 and prefetching `next` right after layer 1.
pub fn runWithPrefetch(
    ops: Ops,
    m: *const model.Model,
    host: *Host,
    segs: []const Seg,
    window: bool,
    staged: Staged,
    next_chunk: ?Prefetch,
    mix_mode: MixMode,
) !Out {
    var o = ops;
    o.prefill = !window;
    o.window = window;
    const d = m.dims;
    var rows: usize = 0;
    for (segs) |g| rows += g.tokens.len;
    const async_ple = !window and o.stream != hip.counting and host.ple_pin == null and host.ple_pipe != null and segs.len == 1;
    if (async_ple) {
        const g = segs[0];
        try host.ple_pipe.?.prefetch(g.c.id, g.pos, g.c.history, g.tokens);
    }
    const in = try send(o, host, staged);
    const dev_ids = in.ids;
    const dev_pos = in.pos;
    var has_media = false;
    for (segs) |g| if (g.media != null) {
        has_media = true;
    };
    const use_exl3_fused = exl3_path.eligible(o, m, rows);
    const hl = if (use_exl3_fused) exl3_path.planarLayout(m, rows, has_media) else hip.ops.exl3.HcLayout{};
    const h = try take(o, m.act, if (hl.isPlanar()) d.streams * hl.stream_stride else rows * d.wide());
    const x: Tensor = if (use_exl3_fused) .{ .ptr = 0, .kind = m.act } else try take(o, m.act, rows * d.wide());
    var hf = try hc.FuseState.init(o, m, h, x, rows, !use_exl3_fused and hc.canFuseNorm(o, m, rows));
    const part_sq: u64 = if (use_exl3_fused) try o.arena.of(f32, rows * d.streams * (d.hidden / 128)) else 0;
    if (hl.isPlanar()) {
        try hip.launches.exl3_fused.hc_pre.embedSq(o.l, exl3_path.planarEmbed(m).?, dev_ids, h.ptr, part_sq, rows, d.streams, d.hidden, hl, o.stream);
    } else {
        try o.embedRowsCopies(m.embed, dev_ids, rows, d.streams, d.streams, h);
    }
    if (o.stream != hip.counting) {
        const cs: hip.Stream = .{ .r = host.d, .handle = o.stream };
        var off: usize = 0;
        for (segs) |g| {
            if (g.media) |mv| try mv.inject(cs, at(h, off * d.wide()).ptr, g.pos, g.tokens.len, d.streams);
            off += g.tokens.len;
        }
    }
    if (segs.len > max_segs) return error.TooManyStreams;
    // a window's words go up inside the round: a graph holds the copy, so every replay sends this round's own
    if (window) {
        const gdn_mod = @import("gdn_replay.zig");
        if (m.anchor) |st| {
            if (st.active) {
                try st.send(o.stream);
            } else if (gdn_mod.allSingle(segs) and st.round.ready == segs.len) {
                try st.round.send(o.stream);
            }
        } else if (m.gdn) |s| {
            if (gdn_mod.allSingle(segs) and s.round.ready == segs.len) {
                try s.round.send(o.stream);
            } else {
                for (segs) |g| {
                    const p = s.planFor(g.c.id) orelse return error.CachesNotPlanned;
                    try p.send(o.stream);
                }
            }
        }
    }
    for (segs) |g| if (g.c.tier) |t| {
        t.in_window = window;
    };
    var ple_pf = try decode_m5.PlePrefetch.start(o, m, host, in, segs, rows, window, async_ple);
    const cap_taps = taps_mod.capturePass(&m.taps, segs.len, rows, window);
    var qsa_idx: usize = 0;
    for (m.layers, 0..) |layer, i| {
        const qsa_slots: u64 = if (layer.mixer == .sparse and in.sparse_slots != 0) blk: {
            const p = in.sparse_slots + qsa_idx * in.sparse_slot_stride * @sizeOf(hip.launches.flashnext.FnSparseSlot);
            qsa_idx += 1;
            break :blk p;
        } else 0;
        const mark = if (hf.on) @as(usize, 0) else o.arena.mark();
        defer if (!hf.on) o.arena.release(mark);
        // Hide QSA 0's NVMe reads behind layers 0..2; later QSA layers chain prefetch inside `fillMisses(sl - 1)`.
        if (i == 0 and m.kv_tier == .nvme and window and o.stream != hip.counting and layer.mixer == .linear) {
            for (1..m.layers.len) |j| {
                if (m.layers[j].mixer != .sparse) continue;
                for (segs) |g| if (g.c.tier) |t| {
                    const sl = g.c.slot[j];
                    if (hip.vote.active_recorder) |rec| {
                        try rec.cutHost(.{ .call = @import("../kv_tier_store.zig").StreamTier.prefetchCutFn, .ctx = &t.cuts[sl] });
                    } else {
                        try t.startPrefetch(sl);
                    }
                };
                break;
            }
        }
        if (i == m.ple.layer) {
            const ple_mark = o.arena.mark();
            defer o.arena.release(ple_mark);
            if (async_ple) {
                const g = segs[0];
                const cs: hip.Stream = .{ .r = host.d, .handle = o.stream };
                const view = try host.ple_pipe.?.acquire(g.c.id, g.pos, g.c.history, g.tokens, cs);
                var ple_in = in;
                ple_in.local = view.local;
                ple_in.words = view.words;
                ple_in.scales = view.scales;
                ple_in.biases = view.biases;
                const kv = try pleKv(o, m, host, ple_in, segs[0..1], 0, g.tokens.len);
                const cin = try o.arena.take((g.c.layout.tail_rows + g.tokens.len) * d.wide() * m.act.size());
                try ple(o, m, host, g.c, hf.h_cur, kv, .{ .tokens = g.tokens, .pos = g.pos, .window = false, .marks = g.marks }, cin, 0, hl);
                try host.ple_pipe.?.markConsumed(view.slot, cs);
                if (next_chunk) |nx| try host.ple_pipe.?.prefetch(nx.stream_id, nx.pos, nx.history, nx.tokens);
            } else {
                const kv_all = (try ple_pf.finish(o)) orelse try pleKv(o, m, host, in, segs, 0, rows);
                const use_ple_batch = window and in.ple_tails != 0 and segs.len > 1 and rows == segs.len and
                    m.act == .bf16 and m.anchor != null and !m.anchor.?.active and
                    ((hf.h_cur.ptr | kv_all.ptr) & 15) == 0;
                if (use_ple_batch) {
                    try ple_layer.pleBatch(o, m, hf.h_cur, kv_all, in.ple_tails, rows);
                } else {
                    var off: usize = 0;
                    const rstride = hl.rowStride(d.streams, d.hidden);
                    for (segs, 0..) |g, si| {
                        const seg_mark = o.arena.mark();
                        defer o.arena.release(seg_mark);
                        const cin = if (window) g.c.cin.base() else try o.arena.take((g.c.layout.tail_rows + g.tokens.len) * d.wide() * m.act.size());
                        try ple(
                            o,
                            m,
                            host,
                            g.c,
                            at(hf.h_cur, off * rstride),
                            at(kv_all, off * m.ple.kv.n),
                            .{ .tokens = g.tokens, .pos = g.pos, .window = window, .marks = g.marks },
                            cin,
                            si,
                            hl,
                        );
                        off += g.tokens.len;
                    }
                }
            }
        }
        if (hf.on) {
            const tap_slot = if (cap_taps) m.taps.at(i) else null;
            const use_p = !window and m.taps.prompt_ring != 0 and m.taps.prompt_rows > 0;
            const ring_r = if (use_p) m.taps.prompt_rows else m.taps.rows;
            const r0: usize = if (use_p) rows -| ring_r else 0;
            const tap: hc.FuseState.TapOut = if (tap_slot != null and r0 == 0) .{ .rings = in.rings, .pos = in.pos, .slot = @intCast(tap_slot.?), .n = @intCast(m.taps.n), .rows = @intCast(ring_r) } else .{};
            const tapped = try hf.preAttn(o, m, layer.ahc, rows, tap);
            if (tap_slot) |slot| if (!tapped) try hip.plan_ops.tapRingRows(o, at(hf.mix, r0 * d.hidden), in.rings + 8 * r0, in.pos + 4 * r0, rows - r0, d.hidden, slot, m.taps.n, ring_r);
            const mix_mark = o.arena.mark();
            const branch = switch (layer.mixer) {
                .linear => |l| try mixers.linear(o, m, l, segs, i, hf.mix, rows, window),
                .sparse => |s| try mixers.sparse(o, m, d, s, segs, i, hf.mix, rows, dev_pos, host, .{ .ends = in.ends, .complete = in.complete, .bound = in.bound, .sparse_slots = qsa_slots }),
            };
            const pre_r = try hf.preMoe(o, m, layer.mhc, layer.moe, branch, rows);
            o.arena.release(mix_mark);
            const moe_mark = o.arena.mark();
            hf.pending_y = try hip.moe.runPreRouted(o, m.act, layer.moe, hf.mix, rows, !window, pre_r);
            hf.pending_mark = moe_mark;
            if (i + 1 == m.ple.layer) try hf.flushPending(o, m, m.layers[i + 1].ahc.scale, rows);
            continue;
        }
        if (cap_taps) if (m.taps.at(i)) |slot| try taps_mod.capture(o, m, layer, hf.h_cur, in, rows, slot, window, hl);
        if (use_exl3_fused) {
            if ((i == 0 and !hl.isPlanar()) or i == m.ple.layer) try exl3_path.hcBranchSq(o, m, h, null, null, part_sq, rows, hl);
            try exl3_path.runLayer(o, m, layer, i, segs, h, part_sq, rows, dev_pos, host, in, hl);
            continue;
        }
        if (i == 0 or i == m.ple.layer) try hcNorm(o, m, h, null, null, x, layer.ahc.scale, rows);
        const inject = try take(o, m.act, rows * d.streams);
        const mixed = try hcPre(o, m, layer.ahc, x, rows, inject);
        const branch = switch (layer.mixer) {
            .linear => |l| try mixers.linear(o, m, l, segs, i, mixed, rows, window),
            .sparse => |s| try mixers.sparse(o, m, d, s, segs, i, mixed, rows, dev_pos, host, .{ .ends = in.ends, .complete = in.complete, .bound = in.bound, .sparse_slots = qsa_slots }),
        };
        try hcBranch(o, m, h, branch, inject, x, layer.mhc.scale, rows);
        const mixed2 = try hcPre(o, m, layer.mhc, x, rows, inject);
        const y = try hip.moe.run(o, m.act, layer.moe, mixed2, rows, !window);
        const next = if (i + 1 < m.layers.len) m.layers[i + 1].ahc.scale else m.mix.scale;
        try hcBranch(o, m, h, y, inject, x, next, rows);
    }
    // a window's count moves in `Engine.round`, which a replay runs too: the launches change nothing on the host
    if (!window) for (segs) |g| {
        g.c.pooled = (g.pos + g.tokens.len) / d.index_ratio;
    };
    const mixed: Tensor = switch (mix_mode) {
        .all => if (use_exl3_fused)
            (try exl3_path.hcPreFused(o, m, m.mix, h, part_sq, rows, null, &.{}, true, hl)).mixed
        else if (hf.on)
            try hf.finishAll(o, m, rows)
        else
            try hcPre(o, m, m.mix, x, rows, null),
        // the fused prefill keeps no x: the last row's mixer input is its streams' HC norm
        .last_row => blk: {
            if (hf.on) try hf.flushPending(o, m, m.mix.scale, rows);
            break :blk try hcPre(o, m, m.mix, if (use_exl3_fused) last_x: {
                const tmp = try take(o, m.act, d.wide());
                try hc.hcNormStrided(o, m, at(h, (rows - 1) * hl.rowStride(d.streams, d.hidden)), null, null, tmp, m.mix.scale, 1, hl);
                break :last_x tmp;
            } else at(x, (rows - 1) * d.wide()), 1, null);
        },
        .none => blk: {
            if (hf.on) try hf.flushPending(o, m, m.mix.scale, rows);
            break :blk .{ .ptr = 0, .kind = m.act };
        },
    };
    return .{ .mixed = mixed, .streams = hf.h_cur, .layout = hl };
}

/// Streams a forward takes at once at most.
pub const max_segs = 64;
