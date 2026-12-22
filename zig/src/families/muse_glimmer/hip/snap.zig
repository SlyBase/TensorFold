//! Muse Glimmer prompt-cache states on HIP: the pages and tapped rows a cut at `at` reads, in pinned host memory.
const std = @import("std");
const hip = @import("hip");
const c = @import("muse_glimmer_config");
const kv = @import("kv.zig");

const attn = hip.mg_attention;
const tap_window = @import("hip_serve").draft_config.tap_window;

pub const plane_page = kv.plane_page;
pub const planes = kv.planes;

/// The page indices (position / 64) a cut at `at` keeps in a layer of `kind`: [first, first + n).
pub const Span = struct { first: usize, n: usize };

/// Global layers keep every page below `at`; sliding layers the pages of the 2047 positions the next row reads.
pub fn span(kind: kv.Kind, at: usize) Span {
    if (at == 0) return .{ .first = 0, .n = 0 };
    const last = (at - 1) / attn.page;
    const first = if (kind == .full) 0 else (at - @min(at, c.sliding_window - 1)) / attn.page;
    return .{ .first = first, .n = last - first + 1 };
}

/// Tapped rows a state keeps: those below `at` the drafter's window reads.
pub fn taps(at: usize) usize {
    return @min(at, tap_window);
}

/// A slot's tap ring: its device address, its rows and a row's bytes (0: no drafter, no rows kept).
pub const TapRing = struct { base: u64 = 0, rows: usize = 0, row: usize = 0 };

/// Bytes of a state at `at`: every layer's pages, then its tapped rows of `tap_row` bytes.
pub fn bytes(at: usize, tap_row: usize) u64 {
    return @as(u64, taps(at)) * tap_row + @as(u64, c.slidingLayers() * span(.ring, at).n) * kv.layerPageBytes(.ring) + @as(u64, c.fullLayers() * span(.full, at).n) * kv.layerPageBytes(.full);
}

/// Consecutive pages of a span: `count` state pages from `index` (within the span) lie in pool pages from `page`.
pub const Run = struct { index: usize, page: u32, count: usize };

/// The span's pages in `row` (a stream's table row of `kind`) as runs of consecutive pool pages, into `out`.
pub fn runs(kind: kv.Kind, row: []const u32, at: usize, out: []Run) ![]Run {
    const s = span(kind, at);
    if (kind == .full and s.n > row.len) return error.PastPages;
    if (kind == .ring and s.n > row.len) return error.RingTooShort;
    var n: usize = 0;
    for (0..s.n) |i| {
        const q = s.first + i;
        const page = row[if (kind == .ring) q % row.len else q];
        if (n > 0 and out[n - 1].page + out[n - 1].count == page) {
            out[n - 1].count += 1;
            continue;
        }
        if (n == out.len) return error.TooManyRuns;
        out[n] = .{ .index = i, .page = page, .count = 1 };
        n += 1;
    }
    return out[0..n];
}

/// Most runs any span can split into: one a page.
pub const most_runs = @max(attn.ringPages(c.sliding_window, attn.page), 1) + 1;

/// A kept state in pinned host memory (none of the device's): every layer's pages plane by plane, then tapped rows.
pub const Saved = struct {
    at: u32,
    len: usize,
    buf: hip.HostBuffer,
};

/// Where a copy goes: out of the pools into a state (`save`), or back (`restore`).
pub const Way = enum { save, restore };

/// The device side of a copy: a byte of a layer's pool, or a device address in the slot's tap ring.
pub const Device = union(enum) { pool: struct { layer: usize, at: u64 }, tap: u64 };

/// One copy of `len` bytes between the device and the state's byte `off`.
pub const Copy = struct { dev: Device, off: usize, len: usize };

/// Every copy between `k`'s slot `slot`, its tap `ring` and a state at `at`, in byte order, through `f(ctx, copy)`.
pub fn each(k: *const kv.Kv, slot: usize, ring: TapRing, at: usize, ctx: anytype, comptime f: fn (@TypeOf(ctx), Copy) anyerror!void) !void {
    var off: usize = 0;
    for (0..c.layers) |li| {
        const kind = kv.kindOf(li);
        const row = k.pages(kind, slot);
        const s = span(kind, at);
        if (s.n == 0) continue;
        if (s.n > row.len) return if (kind == .full) error.PastPages else error.RingTooShort;
        const count: u64 = k.plan.count(kind);
        var plane: u64 = 0;
        for (0..kv.planeCount(kind)) |p| {
            const pb = kv.planeBytes(kind, p);
            var i: usize = 0;
            while (i < s.n) {
                const r = runAt(kind, row, s, i);
                try f(ctx, .{ .dev = .{ .pool = .{ .layer = li, .at = plane + @as(u64, r.page) * pb } }, .off = off + r.index * pb, .len = r.count * pb });
                i += r.count;
            }
            off += s.n * pb;
            plane += count * pb;
        }
    }
    if (ring.row == 0) return;
    var p = at - taps(at);
    while (p < at) {
        const from = p % ring.rows;
        const n = @min(at - p, ring.rows - from);
        try f(ctx, .{ .dev = .{ .tap = ring.base + from * ring.row }, .off = off, .len = n * ring.row });
        off += n * ring.row;
        p += n;
    }
}

/// The run of consecutive pool pages that starts at the span's page `i`.
fn runAt(kind: kv.Kind, row: []const u32, s: Span, i: usize) Run {
    const at = struct {
        fn f(k: kv.Kind, r: []const u32, sp: Span, j: usize) u32 {
            const q = sp.first + j;
            return r[if (k == .ring) q % r.len else q];
        }
    }.f;
    const page = at(kind, row, s, i);
    var n: usize = 1;
    while (i + n < s.n and at(kind, row, s, i + n) == page + n) n += 1;
    return .{ .index = i, .page = page, .count = n };
}

const Host = struct { buf: hip.HostBuffer, way: Way, stream: hip.Stream, pools: *const kv.Kv };

fn copyOne(d: Host, cp: Copy) anyerror!void {
    if (cp.off + cp.len > d.buf.bytes.len) return error.PastSaved;
    const dev: hip.abi.DevicePtr = @ptrFromInt(switch (cp.dev) {
        .pool => |x| d.pools.pools[x.layer].base() + x.at,
        .tap => |x| x,
    });
    const host = d.buf.bytes[cp.off..].ptr;
    switch (d.way) {
        .save => try hip.runtime.check(d.buf.r.api.hipMemcpyDtoHAsync(host, dev, cp.len, d.stream.handle)),
        .restore => try hip.runtime.check(d.buf.r.api.hipMemcpyHtoDAsync(dev, host, cp.len, d.stream.handle)),
    }
}

/// Slot `slot`'s pages and tapped rows at `at`; the host bytes are whole once `stream` passes the copies.
pub fn save(gpa: std.mem.Allocator, r: *const hip.Runtime, stream: hip.Stream, k: *const kv.Kv, slot: usize, ring: TapRing, at: u32) !*Saved {
    const saved = try blank(gpa, r, at, ring.row);
    errdefer drop(gpa, saved);
    try each(k, slot, ring, at, Host{ .buf = saved.buf, .way = .save, .stream = stream, .pools = k }, copyOne);
    return saved;
}

/// An empty state at `at`, for the disk tier to fill before it restores.
pub fn blank(gpa: std.mem.Allocator, r: *const hip.Runtime, at: u32, tap_row: usize) !*Saved {
    const len: usize = @intCast(bytes(at, tap_row));
    var buf = try hip.HostBuffer.alloc(r, @max(len, 256));
    errdefer buf.free();
    const saved = try gpa.create(Saved);
    saved.* = .{ .at = at, .len = len, .buf = buf };
    return saved;
}

/// The state into slot `slot` on `stream`: each page and tapped row to the slot's place of the same position.
pub fn restore(stream: hip.Stream, k: *const kv.Kv, slot: usize, ring: TapRing, saved: *const Saved) !void {
    try each(k, slot, ring, saved.at, Host{ .buf = saved.buf, .way = .restore, .stream = stream, .pools = k }, copyOne);
}

/// The state freed; copies into or out of it on any stream have finished.
pub fn drop(gpa: std.mem.Allocator, saved: *Saved) void {
    saved.buf.free();
    gpa.destroy(saved);
}

const testing = std.testing;

test "muse_glimmer hip snap: sliding layers keep the pages of the 2047 positions before the cut" {
    try testing.expectEqual(Span{ .first = 0, .n = 0 }, span(.ring, 0));
    try testing.expectEqual(Span{ .first = 0, .n = 1 }, span(.ring, 1));
    try testing.expectEqual(Span{ .first = 0, .n = 32 }, span(.ring, 2048));
    try testing.expectEqual(Span{ .first = 0, .n = 33 }, span(.ring, 2049));
    try testing.expectEqual(Span{ .first = 1, .n = 32 }, span(.ring, 2111));
    try testing.expectEqual(Span{ .first = 1, .n = 33 }, span(.ring, 2113));
    try testing.expectEqual(Span{ .first = 0, .n = 512 }, span(.full, 32768));
    try testing.expectEqual(Span{ .first = 0, .n = 513 }, span(.full, 32769));
    try testing.expectEqual(@as(u64, 39 * 33 * kv.page_bytes + 13 * 40 * kv.layerPageBytes(.full)), bytes(2500, 0));
    try testing.expectEqual(bytes(2500, 0) + 2048 * 66560, bytes(2500, 66560));
    try testing.expectEqual(bytes(100, 0) + 100 * 66560, bytes(100, 66560));
    try testing.expect(most_runs >= span(.ring, 100000).n + 1);
}

test "muse_glimmer hip snap: a restore into another stream maps each page by its position" {
    const p = kv.Plan.of(8192, 256, 256, 2, 300);
    var words: [2 * (37 + 128) + 37]u32 = undefined;
    kv.fillTables(p, &words);
    for (0..2) |s| for (words[p.rowAt(.full, s)..][0..p.full], 0..) |*w, i| {
        w.* = @intCast(s * p.full + i);
    };
    var a: [64]Run = undefined;
    var b: [64]Run = undefined;
    for ([_]usize{ 1, 63, 64, 65, 2047, 2048, 2049, 3000, 4095, 5000 }) |at| {
        const from = try runs(.ring, words[p.rowAt(.ring, 0)..][0..p.wrap], at, &a);
        const into = try runs(.ring, words[p.rowAt(.ring, 1)..][0..p.wrap], at, &b);
        const s = span(.ring, at);
        var covered: usize = 0;
        for (from) |r| covered += r.count;
        try testing.expectEqual(s.n, covered);
        for (0..s.n) |i| {
            const q = s.first + i;
            try testing.expectEqual(words[p.rowAt(.ring, 1) + q % p.wrap], pageAt(into, i));
            try testing.expectEqual(words[p.rowAt(.ring, 0) + q % p.wrap], pageAt(from, i));
        }
        const full = try runs(.full, words[p.rowAt(.full, 1)..][0..p.full], at, &b);
        try testing.expectEqual(@as(usize, 1), full.len);
        try testing.expectEqual(words[p.rowAt(.full, 1)], full[0].page);
    }
    try testing.expectError(error.PastPages, runs(.full, words[p.rowAt(.full, 0)..][0..p.full], 8193, &a));
}

fn pageAt(list: []const Run, i: usize) u32 {
    for (list) |r| if (i >= r.index and i < r.index + r.count) return r.page + @as(u32, @intCast(i - r.index));
    unreachable;
}

const Tally = struct {
    end: *usize,
    fn add(t: Tally, cp: Copy) anyerror!void {
        if (cp.off != t.end.*) return error.Gap;
        t.end.* += cp.len;
    }
};

test "muse_glimmer hip snap: the copies fill a state's bytes in order, over every layer" {
    const a = testing.allocator;
    const p = kv.Plan.of(8192, 256, 256, 2, 300);
    var words: [2 * (37 + 128) + 37]u32 = undefined;
    kv.fillTables(p, &words);
    var leases: [2]@import("core").kv_pool.Lease = .{ .{}, .{} };
    defer for (&leases) |*l| l.ids.deinit(a);
    // slot 1's global pages are scattered: every other id, so each page is its own run
    for (0..p.full) |i| {
        try leases[0].ids.append(a, @intCast(i));
        try leases[1].ids.append(a, @intCast(2 * i + 1));
    }
    const k: kv.Kv = .{ .plan = p, .pools = undefined, .tables = undefined, .owned = &words, .book = undefined, .leases = &leases };
    for ([_]usize{ 1, 64, 2047, 2049, 5000, 8192 }) |at| for (0..2) |slot| {
        var end: usize = 0;
        try each(&k, slot, .{}, at, Tally{ .end = &end }, Tally.add);
        try testing.expectEqual(bytes(at, 0), end);
        end = 0;
        try each(&k, slot, .{ .base = 4096, .rows = 2304, .row = 66560 }, at, Tally{ .end = &end }, Tally.add);
        try testing.expectEqual(bytes(at, 66560), end);
    };
}

test "muse_glimmer hip snap: a wrapped ring splits into two runs" {
    const row = [_]u32{ 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46 };
    var out: [8]Run = undefined;
    const got = try runs(.ring, &row, 2500, &out);
    try testing.expectEqual(@as(usize, 2), got.len);
    try testing.expectEqual(Run{ .index = 0, .page = 17, .count = 30 }, got[0]);
    try testing.expectEqual(Run{ .index = 30, .page = 10, .count = 3 }, got[1]);
}

test "muse_glimmer hip snap: host copies compile for the device" {
    _ = &save;
    _ = &restore;
    _ = &blank;
}
