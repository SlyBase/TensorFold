//! Muse Glimmer's paged KV on HIP: a pool of 64-position pages a layer and a page table row a stream and layer kind.
const std = @import("std");
const hip = @import("hip");
const c = @import("muse_glimmer_config");

const attn = hip.mg_attention;
const DeviceBuffer = hip.DeviceBuffer;

/// Bytes of one K or V page of one layer, both KV heads.
pub const half_page: usize = attn.kv_heads * attn.page_elems * 2;
/// Bytes of one page of one layer: its K and V.
pub const page_bytes: usize = 2 * half_page;

/// The sliding layers' tables are rings of `wrap` pages; the global layers' are plain, one page a 64 positions.
pub const Kind = enum { ring, full };

pub fn kindOf(layer: usize) Kind {
    return if (c.isFull(layer)) .full else .ring;
}

/// The attention window a kind's rows see (0: every earlier position).
pub fn windowOf(kind: Kind) u32 {
    return if (kind == .ring) c.sliding_window else 0;
}

/// Pages a stream holds: `wrap` in each sliding layer, `full` in each global layer.
pub const Plan = struct {
    wrap: u32,
    full: u32,
    streams: usize,

    /// A chunk's rows land in the ring before its attention reads 2047 older positions: the ring holds both.
    pub fn of(window: usize, chunk: usize, streams: usize) Plan {
        return .{ .wrap = attn.ringPages(c.sliding_window, @intCast(chunk)), .full = @intCast((window + attn.page - 1) / attn.page), .streams = streams };
    }

    /// A stream's table row length in `kind`.
    pub fn ld(p: Plan, kind: Kind) u32 {
        return if (kind == .ring) p.wrap else p.full;
    }

    /// Pages a layer's pool of `kind` holds: every stream's row.
    pub fn count(p: Plan, kind: Kind) u32 {
        return @intCast(p.ld(kind) * p.streams);
    }

    /// Device bytes one stream's pages take over every layer.
    pub fn streamBytes(p: Plan) usize {
        return (c.slidingLayers() * p.wrap + c.fullLayers() * p.full) * page_bytes;
    }

    /// Table words: the ring rows [streams][wrap], then the full rows [streams][full].
    pub fn tableWords(p: Plan) usize {
        return (p.wrap + p.full) * p.streams;
    }

    /// Word offset of `slot`'s row of `kind` in the tables.
    pub fn rowAt(p: Plan, kind: Kind, slot: usize) usize {
        return if (kind == .ring) slot * p.wrap else p.streams * p.wrap + slot * p.full;
    }
};

/// Each stream owns the pages of its own rows, the same page ids in every layer of a kind.
pub fn fillTables(p: Plan, out: []u32) void {
    for (0..p.streams) |s| {
        inline for (.{ Kind.ring, Kind.full }) |kind| {
            const n = p.ld(kind);
            for (out[p.rowAt(kind, s)..][0..n], 0..) |*w, t| w.* = @intCast(s * n + t);
        }
    }
}

/// The most chunks any row splits into on a layer of `kind`, for positions below `window`: the workspace stride.
pub fn mostChunks(window: usize, kind: Kind) u32 {
    const last: u32 = @intCast(window - 1);
    if (kind == .full) return @max(attn.rowChunks(@min(last, 65535), 0), attn.rowChunks(last, 0));
    var most: u32 = 0;
    for (0..256) |i| most = @max(most, attn.rowChunks(@as(u32, c.sliding_window) + @as(u32, @intCast(i)), c.sliding_window));
    return most;
}

pub const Kv = struct {
    plan: Plan,
    /// One buffer a layer: its K pool [2][count][page] then its V pool, pages in WMMA fragment order.
    pools: [c.layers]DeviceBuffer,
    /// The tables on the device, laid out as `Plan.rowAt`.
    tables: DeviceBuffer,
    /// The same tables on the host: the pages each stream owns, for copies of whole pages.
    owned: []u32,

    pub fn init(a: std.mem.Allocator, r: *const hip.Runtime, p: Plan) !Kv {
        var kv: Kv = .{ .plan = p, .pools = undefined, .tables = undefined, .owned = try a.alloc(u32, p.tableWords()) };
        errdefer a.free(kv.owned);
        fillTables(p, kv.owned);
        kv.tables = try DeviceBuffer.alloc(r, kv.owned.len * 4);
        errdefer kv.tables.free();
        try kv.tables.upload(0, std.mem.sliceAsBytes(kv.owned));
        var made: usize = 0;
        errdefer for (kv.pools[0..made]) |*b| b.free();
        for (&kv.pools, 0..) |*b, li| {
            b.* = try DeviceBuffer.alloc(r, @as(usize, p.count(kindOf(li))) * page_bytes);
            made += 1;
        }
        return kv;
    }

    pub fn deinit(kv: *Kv, a: std.mem.Allocator) void {
        for (&kv.pools) |*b| b.free();
        kv.tables.free();
        a.free(kv.owned);
    }

    /// Layer `layer`'s pool as the kernels take it.
    pub fn pool(kv: *const Kv, layer: usize) attn.Pool {
        const kind = kindOf(layer);
        const n = kv.plan.count(kind);
        const k = kv.pools[layer].base();
        return .{ .k = k, .v = k + @as(u64, n) * half_page, .count = n, .wrap = if (kind == .ring) kv.plan.wrap else 0 };
    }

    /// Device address of the first table row of `kind` (rows are `plan.ld(kind)` words apart).
    pub fn table(kv: *const Kv, kind: Kind) u64 {
        return kv.tables.base() + kv.plan.rowAt(kind, 0) * 4;
    }

    /// The pages `slot` owns in every layer of `kind`, in position order (a ring row wraps).
    pub fn pages(kv: *const Kv, kind: Kind, slot: usize) []const u32 {
        return kv.owned[kv.plan.rowAt(kind, slot)..][0..kv.plan.ld(kind)];
    }
};

test "muse_glimmer hip kv: a ring holds a chunk past the window and the full rows cover the context" {
    const p = Plan.of(32768, 2048, 3);
    try std.testing.expectEqual(@as(u32, 65), p.wrap);
    try std.testing.expectEqual(@as(u32, 512), p.full);
    try std.testing.expectEqual(@as(u32, 195), p.count(.ring));
    try std.testing.expectEqual((39 * 65 + 13 * 512) * page_bytes, p.streamBytes());
    try std.testing.expectEqual(@as(usize, 64 << 10), page_bytes);
    try std.testing.expectEqual(@as(u32, 513), Plan.of(32769, 2048, 1).full);
}

test "muse_glimmer hip kv: each stream owns its own pages in every table" {
    const p = Plan.of(4096, 256, 3);
    var words: [3 * (37 + 64)]u32 = undefined;
    try std.testing.expectEqual(words.len, p.tableWords());
    fillTables(p, &words);
    inline for (.{ Kind.ring, Kind.full }) |kind| {
        var seen: [256]bool = @splat(false);
        for (0..3) |s| for (words[p.rowAt(kind, s)..][0..p.ld(kind)]) |w| {
            try std.testing.expect(w < p.count(kind) and !seen[w]);
            seen[w] = true;
        };
    }
    try std.testing.expectEqual(@as(u32, 37), words[p.rowAt(.ring, 1)]);
    try std.testing.expectEqual(@as(u32, 64), words[p.rowAt(.full, 1)]);
}

test "muse_glimmer hip kv: the workspace stride covers every row's chunks" {
    try std.testing.expectEqual(@as(u32, 9), mostChunks(32768, .ring));
    try std.testing.expectEqual(@as(u32, 128), mostChunks(32768, .full));
    try std.testing.expectEqual(@as(u32, 256), mostChunks(65537, .full));
    try std.testing.expectEqual(@as(u32, 256), mostChunks(262144, .full));
    try std.testing.expectEqual(@as(u32, 1024), mostChunks(1 << 20, .full));
}
