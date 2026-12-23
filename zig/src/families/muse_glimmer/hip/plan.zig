//! Muse Glimmer HIP's device plan: the scratch, the bytes streams and the shared pages take, and rounds split by rows.
const std = @import("std");
const hip = @import("hip");
const c = @import("muse_glimmer_config");
const kv = @import("kv.zig");
const round_rows = @import("engine.zig").round_rows;

const DeviceBuffer = hip.DeviceBuffer;
const attn = hip.mg_attention;

/// Scratch buffers, one allocation, sized to `chunk` rows and the attention partials of a round at `window`.
pub const Scratch = struct {
    buffer: DeviceBuffer,
    h: u64,
    x: u64,
    o: u64,
    q: u64,
    g: u64,
    qn: u64,
    att: u64,
    k: u64,
    v: u64,
    act: u64,
    xq: u64,
    xsc: u64,
    part_o: u64,
    part_ml: u64,
    logits: u64,
    ids: u64,
    pos: u64,
    slot: u64,
    meta: u64,
    groups: u64,

    pub fn bytes(chunk: usize, window: usize) usize {
        return plan(chunk, window, null) catch unreachable;
    }

    /// The chunk stride of the partials: the most chunks a row splits into on either layer kind.
    pub fn chunks(window: usize) usize {
        return @max(kv.mostChunks(window, .ring), kv.mostChunks(window, .full));
    }

    /// Rows times chunk stride the partials hold: a whole round to 128 chunks a row; past that, rounds split by rows.
    pub fn units(window: usize) usize {
        return @min(round_rows * chunks(window), @max(group_units * chunks(window), round_rows * 128));
    }

    pub fn plan(chunk: usize, window: usize, out: ?*Scratch) !usize {
        var at: usize = 0;
        const Take = struct {
            fn f(cursor: *usize, n: usize) usize {
                const here = std.mem.alignForward(usize, cursor.*, 256);
                cursor.* = here + n;
                return here;
            }
        };
        const r = chunk;
        const offs = [_]usize{
            Take.f(&at, r * c.hidden * 2),
            Take.f(&at, r * c.hidden * 2),
            Take.f(&at, r * c.hidden * 2),
            Take.f(&at, r * c.q_width * 2),
            Take.f(&at, r * c.q_width * 2),
            Take.f(&at, r * c.q_width * 2),
            Take.f(&at, r * c.q_width * 2),
            Take.f(&at, r * c.kv_width * 2),
            Take.f(&at, r * c.kv_width * 2),
            Take.f(&at, r * c.intermediate * 2),
            Take.f(&at, round_rows * c.intermediate),
            Take.f(&at, round_rows * @sizeOf(f32)),
            Take.f(&at, attn.partOBytes(units(window), 1)),
            Take.f(&at, attn.partMlBytes(units(window), 1)),
            Take.f(&at, round_rows * c.vocab * 2),
            Take.f(&at, r * 4),
            Take.f(&at, r * 4),
            Take.f(&at, r * 4),
            Take.f(&at, r * @sizeOf(attn.RowMeta)),
            Take.f(&at, round_rows * @sizeOf(attn.Group)),
        };
        if (out) |s| {
            const b = s.buffer.base();
            s.h = b + offs[0];
            s.x = b + offs[1];
            s.o = b + offs[2];
            s.q = b + offs[3];
            s.g = b + offs[4];
            s.qn = b + offs[5];
            s.att = b + offs[6];
            s.k = b + offs[7];
            s.v = b + offs[8];
            s.act = b + offs[9];
            s.xq = b + offs[10];
            s.xsc = b + offs[11];
            s.part_o = b + offs[12];
            s.part_ml = b + offs[13];
            s.logits = b + offs[14];
            s.ids = b + offs[15];
            s.pos = b + offs[16];
            s.slot = b + offs[17];
            s.meta = b + offs[18];
            s.groups = b + offs[19];
        }
        return at;
    }
};

/// A verify or decode round's plan: its verify groups and, per layer kind (ring, full), the chunk stride and blocks.
pub const Round = struct {
    groups: u32 = 0,
    verify: bool = false,
    chunks: [2]u32 = .{ 1, 1 },
    supers: [2]u32 = .{ 2, 2 },
    /// Past the partials: the rows run as `parts[0..subs]` (not graphed); each part's groups' first rows are its own.
    split: bool = false,
    subs: usize = 0,
    parts: [round_rows]Part = undefined,
};

/// Rows [r0, r1) and verify groups [g0, g1) of a round, with their chunk strides and verify blocks per layer kind.
pub const Part = struct { r0: u32, r1: u32, g0: u32, g1: u32, chunks: [2]u32, supers: [2]u32 };

/// Rows a verify group holds at most: a part keeps whole groups, so the partials hold at least one at any window.
const group_units = 32;

/// The chunk strides and verify blocks of `meta` per layer kind (ring, full).
pub fn plans(meta: []const attn.RowMeta) struct { [2]u32, [2]u32 } {
    var chunks: [2]u32 = undefined;
    var supers: [2]u32 = undefined;
    inline for (.{ kv.Kind.ring, kv.Kind.full }, 0..) |kind, i| {
        chunks[i] = attn.maxChunks(meta, kv.windowOf(kind));
        supers[i] = attn.verifySupers(meta, kv.windowOf(kind));
    }
    return .{ chunks, supers };
}

/// Whole groups into parts whose rows times chunk stride fit `units`; each group's first row made its part's own.
pub fn splitRound(meta: []const attn.RowMeta, groups: []attn.Group, units: usize, out: []Part) !usize {
    var n: usize = 0;
    var g0: usize = 0;
    while (g0 < groups.len) {
        var g1 = g0 + 1;
        const r0: usize = @intCast(groups[g0].first);
        while (g1 < groups.len) : (g1 += 1) {
            const r1: usize = @intCast(groups[g1].first + groups[g1].rows);
            const ch, _ = plans(meta[r0..r1]);
            if ((r1 - r0) * @max(ch[0], ch[1]) > units) break;
        }
        const r1: usize = @intCast(groups[g1 - 1].first + groups[g1 - 1].rows);
        const ch, const sup = plans(meta[r0..r1]);
        if ((r1 - r0) * @max(ch[0], ch[1]) > units) return error.Invalid;
        for (groups[g0..g1]) |*g| g.first -= @intCast(r0);
        if (n == out.len) return error.Invalid;
        out[n] = .{ .r0 = @intCast(r0), .r1 = @intCast(r1), .g0 = @intCast(g0), .g1 = @intCast(g1), .chunks = ch, .supers = sup };
        n += 1;
        g0 = g1;
    }
    return n;
}

test "muse_glimmer hip plan: a long round splits into parts of whole groups inside the partials" {
    var meta: [48]attn.RowMeta = undefined;
    // stream 0: 16 rows at 900K; streams 1 and 2: 16 rows each at 1K
    for (&meta, 0..) |*m, i| m.* = .{ .pos = @intCast(if (i < 16) 900_000 + i else 1000 + i % 16), .seq = @intCast(i / 16) };
    var groups: [48]attn.Group = undefined;
    const n = try attn.buildGroups(&meta, &groups);
    try std.testing.expectEqual(@as(usize, 3), n);
    var parts: [8]Part = undefined;
    const units = 32 * 1024;
    const got = try splitRound(&meta, groups[0..n], units, &parts);
    try std.testing.expect(got >= 2);
    var rows: u32 = 0;
    for (parts[0..got]) |p| {
        try std.testing.expectEqual(rows, p.r0);
        try std.testing.expect((p.r1 - p.r0) * @max(p.chunks[0], p.chunks[1]) <= units);
        for (groups[p.g0..p.g1]) |g| try std.testing.expect(g.first >= 0 and @as(u32, @intCast(g.first + g.rows)) <= p.r1 - p.r0);
        rows = p.r1;
    }
    try std.testing.expectEqual(@as(u32, 48), rows);
    try std.testing.expect(Scratch.units(1 << 20) >= 16 * Scratch.chunks(1 << 20));
    try std.testing.expectEqual(round_rows * Scratch.chunks(32768), Scratch.units(32768));
}

test "muse_glimmer hip plan: scratch planning grows with the chunk" {
    try std.testing.expect(Scratch.bytes(4096, 32768) > Scratch.bytes(2048, 32768));
    try std.testing.expect(Scratch.bytes(32, 32768) < Scratch.bytes(2048, 32768));
    // the partials stop at a long window's rows times chunks: a round past them runs in row parts
    try std.testing.expect(Scratch.bytes(2048, 1 << 20) >= Scratch.bytes(2048, 32768));
    try std.testing.expectEqual(@as(usize, 512 << 20), attn.partOBytes(Scratch.units(1 << 20), 1));
}

/// Most shared global pages: page ids stay well inside the kernels' 32-bit page arithmetic.
pub const max_pages: usize = 1 << 20;

/// Global pages the pool holds at least: one prompt chunk and a round past it.
pub fn minPages(chunk: usize) usize {
    return kv.pagesFor(chunk + round_rows);
}

/// Device bytes past the shared pages: `chunk`'s scratch, the wide ring, the tables, and `streams` rings and spares.
pub fn fixedBytes(window: usize, streams: usize, chunk: usize, spare: usize) usize {
    const p = kv.Plan.of(window, chunk, round_rows, streams, 0);
    return Scratch.bytes(chunk, window) + p.fixedBytes() + streams * (p.streamBytes() + spare);
}

/// Streams whose rings and spares fit in `free` beside `chunk`'s fixed bytes and the least pool, at most `streams`.
pub fn fitStreams(free: usize, window: usize, streams: usize, chunk: usize, spare: usize) usize {
    var n = streams;
    while (n > 0 and fixedBytes(window, n, chunk, spare) + minPages(chunk) * kv.fullPageBytes() > free) n -= 1;
    return n;
}

/// Largest prompt chunk (halving down to 1024 when `narrow`) that does not sacrifice admitted streams.
pub fn pickChunk(free: usize, window: usize, streams: usize, want: usize, narrow: bool, spare: usize) usize {
    var chunk = want;
    if (!narrow) return chunk;
    while (chunk > 1024 and chunk % 2 == 0) {
        const next = chunk / 2;
        if (fitStreams(free, window, streams, next, spare) > fitStreams(free, window, streams, chunk, spare)) chunk = next else break;
    }
    return chunk;
}

test "muse_glimmer hip plan: pickChunk keeps 4096 when streams fit and narrows only to admit more" {
    const window: usize = 131072;
    const least4 = minPages(4096) * kv.fullPageBytes();
    const least2 = minPages(2048) * kv.fullPageBytes();
    // plenty of VRAM for 4 streams at 4096: stays 4096
    try std.testing.expectEqual(@as(usize, 4096), pickChunk(fixedBytes(window, 4, 4096, 0) + least4, window, 4, 4096, true, 0));
    // tight VRAM where 2048 admits 2 streams and 4096 only 1: narrows while a narrower chunk admits more
    const tight = fixedBytes(window, 2, 2048, 0) + least2;
    try std.testing.expect(fitStreams(tight, window, 4, 4096, 0) < fitStreams(tight, window, 4, 2048, 0));
    const picked = pickChunk(tight, window, 4, 4096, true, 0);
    try std.testing.expect(picked < 4096 and fitStreams(tight, window, 4, picked, 0) >= 2);
    try std.testing.expect(picked == 1024 or fitStreams(tight, window, 4, picked / 2, 0) <= fitStreams(tight, window, 4, picked, 0));
    // explicit chunk (narrow = false) is never narrowed
    try std.testing.expectEqual(@as(usize, 4096), pickChunk(tight, window, 4, 4096, false, 0));
}

test "muse_glimmer hip plan: a stream's fixed bytes are its ring, not its window's global pages" {
    const one = fixedBytes(1 << 20, 1, 4096, 0);
    const sixteen = fixedBytes(1 << 20, 16, 4096, 0);
    const p = kv.Plan.of(1 << 20, 4096, round_rows, 1, 0);
    const ring = p.streamBytes();
    try std.testing.expectEqual(15 * (ring + (p.wrap + p.full) * 4), sixteen - one);
    try std.testing.expect(ring < 100 << 20);
    try std.testing.expectEqual(@as(usize, 16), fitStreams(sixteen + minPages(4096) * kv.fullPageBytes(), 1 << 20, 16, 4096, 0));
    try std.testing.expectEqual(@as(usize, 15), fitStreams(sixteen + minPages(4096) * kv.fullPageBytes() - 1, 1 << 20, 16, 4096, 0));
}
