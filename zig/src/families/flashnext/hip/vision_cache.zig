//! Host-side cache of vision-tower outputs (encoder results only: never KV, prefill or decode state).
//! Key: SHA-256 over the encoder parameter digest, the image's grid, token count, content size and the
//! exact f32 pixel bytes. Bounded by bytes and entries, LRU eviction, mutex-guarded. Pure Zig: host-testable.
const std = @import("std");
const Sha256 = std.crypto.hash.sha2.Sha256;

pub const Key = [32]u8;

/// Identity of one encoder call. `params` must digest everything constant for the tower in this process.
pub fn key(params: Key, pixels: []const f32, gh: u32, gw: u32, tokens: u32, content: ?[2]u32) Key {
    var h = Sha256.init(.{});
    h.update(&params);
    var meta: [1 + 4 * 6 + 8]u8 = undefined;
    meta[0] = if (content != null) 1 else 0;
    const c = content orelse [2]u32{ 0, 0 };
    const fields = [_]u32{ gh, gw, tokens, c[0], c[1], @truncate(pixels.len) };
    for (fields, 0..) |f, i| std.mem.writeInt(u32, meta[1 + 4 * i ..][0..4], f, .little);
    std.mem.writeInt(u64, meta[1 + 4 * 6 ..][0..8], pixels.len, .little);
    h.update(&meta);
    h.update(std.mem.sliceAsBytes(pixels));
    var out: Key = undefined;
    h.final(&out);
    return out;
}

/// Digest of the per-tower constants (directory, widths, budgets) a cache is only valid under.
pub fn paramsDigest(parts: []const []const u8) Key {
    var h = Sha256.init(.{});
    for (parts) |p| {
        var len: [8]u8 = undefined;
        std.mem.writeInt(u64, &len, p.len, .little);
        h.update(&len);
        h.update(p);
    }
    var out: Key = undefined;
    h.final(&out);
    return out;
}

pub const Cache = struct {
    gpa: std.mem.Allocator,
    io: std.Io,
    mutex: std.Io.Mutex = .init,
    budget: usize,
    max_entries: usize,
    used: usize = 0,
    tick: u64 = 0,
    entries: std.ArrayList(Entry) = .empty,
    hits: u64 = 0,
    misses: u64 = 0,
    evictions: u64 = 0,

    const Entry = struct { key: Key, bytes: []u8, last: u64 };

    pub fn init(gpa: std.mem.Allocator, io: std.Io, budget: usize, max_entries: usize) Cache {
        return .{ .gpa = gpa, .io = io, .budget = budget, .max_entries = max_entries };
    }

    pub fn deinit(c: *Cache) void {
        for (c.entries.items) |e| c.gpa.free(e.bytes);
        c.entries.deinit(c.gpa);
        c.* = undefined;
    }

    /// Copies the cached bytes for `k` into `dst` when present and of the same length.
    pub fn get(c: *Cache, k: Key, dst: []u8) bool {
        c.mutex.lockUncancelable(c.io);
        defer c.mutex.unlock(c.io);
        c.tick += 1;
        for (c.entries.items) |*e| {
            if (!std.mem.eql(u8, &e.key, &k)) continue;
            if (e.bytes.len != dst.len) break;
            @memcpy(dst, e.bytes);
            e.last = c.tick;
            c.hits += 1;
            return true;
        }
        c.misses += 1;
        return false;
    }

    /// Stores a copy of `bytes`. Oversized entries are skipped; a full cache evicts least recently used first.
    pub fn put(c: *Cache, k: Key, bytes: []const u8) !void {
        c.mutex.lockUncancelable(c.io);
        defer c.mutex.unlock(c.io);
        c.tick += 1;
        if (c.max_entries == 0 or bytes.len > c.budget) return;
        for (c.entries.items) |*e| {
            if (std.mem.eql(u8, &e.key, &k)) {
                e.last = c.tick;
                return;
            }
        }
        while (c.entries.items.len > 0 and (c.used + bytes.len > c.budget or c.entries.items.len >= c.max_entries))
            c.evictLru();
        const copy = try c.gpa.dupe(u8, bytes);
        errdefer c.gpa.free(copy);
        try c.entries.append(c.gpa, .{ .key = k, .bytes = copy, .last = c.tick });
        c.used += bytes.len;
    }

    fn evictLru(c: *Cache) void {
        var at: usize = 0;
        for (c.entries.items, 0..) |e, i| {
            if (e.last < c.entries.items[at].last) at = i;
        }
        const e = c.entries.swapRemove(at);
        c.used -= e.bytes.len;
        c.gpa.free(e.bytes);
        c.evictions += 1;
    }

    pub fn count(c: *Cache) usize {
        c.mutex.lockUncancelable(c.io);
        defer c.mutex.unlock(c.io);
        return c.entries.items.len;
    }

    pub fn usedBytes(c: *Cache) usize {
        c.mutex.lockUncancelable(c.io);
        defer c.mutex.unlock(c.io);
        return c.used;
    }
};

const testing = std.testing;

fn testParams() Key {
    return paramsDigest(&.{ "tower-dir", "2048" });
}

test "vision cache key: identical inputs agree, every encoder-relevant field changes it" {
    const p = testParams();
    const px = [_]f32{ 0.5, -1.0, 2.0, 3.0 };
    const base = key(p, &px, 4, 6, 6, null);
    try testing.expectEqualSlices(u8, &base, &key(p, &px, 4, 6, 6, null));
    // one flipped mantissa bit in one pixel
    var px2 = px;
    px2[2] = @bitCast(@as(u32, @bitCast(px[2])) ^ 1);
    try testing.expect(!std.mem.eql(u8, &base, &key(p, &px2, 4, 6, 6, null)));
    // -0.0 and +0.0 are different bytes, so different keys (no silent merge)
    var pz = px;
    pz[0] = -0.0;
    var pn = px;
    pn[0] = 0.0;
    try testing.expect(!std.mem.eql(u8, &key(p, &pz, 4, 6, 6, null), &key(p, &pn, 4, 6, 6, null)));
    // grid, tokens, content size, pixel count and params each matter
    try testing.expect(!std.mem.eql(u8, &base, &key(p, &px, 6, 4, 6, null)));
    try testing.expect(!std.mem.eql(u8, &base, &key(p, &px, 4, 6, 5, null)));
    try testing.expect(!std.mem.eql(u8, &base, &key(p, &px, 4, 6, 6, .{ 3, 3 })));
    try testing.expect(!std.mem.eql(u8, &base, &key(p, px[0..2], 4, 6, 6, null)));
    try testing.expect(!std.mem.eql(u8, &base, &key(paramsDigest(&.{ "tower-dir", "4096" }), &px, 4, 6, 6, null)));
    // params are length-prefixed: ("ab","c") and ("a","bc") differ
    try testing.expect(!std.mem.eql(u8, &paramsDigest(&.{ "ab", "c" }), &paramsDigest(&.{ "a", "bc" })));
}

test "vision cache: round trip returns exact bytes; length mismatch is a miss" {
    var c = Cache.init(testing.allocator, testing.io, 1024, 8);
    defer c.deinit();
    const k = key(testParams(), &.{1.0}, 1, 1, 1, null);
    var dst: [4]u8 = undefined;
    try testing.expect(!c.get(k, &dst));
    try c.put(k, &.{ 9, 8, 7, 6 });
    try testing.expect(c.get(k, &dst));
    try testing.expectEqualSlices(u8, &.{ 9, 8, 7, 6 }, &dst);
    var small: [3]u8 = undefined;
    try testing.expect(!c.get(k, &small));
    try testing.expectEqual(@as(u64, 1), c.hits);
    try testing.expectEqual(@as(u64, 2), c.misses); // the first lookup and the length mismatch
}

test "vision cache: byte budget evicts least recently used, touch protects" {
    var c = Cache.init(testing.allocator, testing.io, 32, 8);
    defer c.deinit();
    const ka: Key = @splat(1);
    const kb: Key = @splat(2);
    const kc: Key = @splat(3);
    const blob: [16]u8 = @splat(0xAB);
    try c.put(ka, &blob);
    try c.put(kb, &blob);
    try testing.expectEqual(@as(usize, 32), c.usedBytes());
    var dst: [16]u8 = undefined;
    try testing.expect(c.get(ka, &dst)); // A is now more recent than B
    try c.put(kc, &blob); // 48 > 32: evicts B
    try testing.expectEqual(@as(u64, 1), c.evictions);
    try testing.expect(!c.get(kb, &dst));
    try testing.expect(c.get(ka, &dst));
    try testing.expect(c.get(kc, &dst));
    try testing.expectEqual(@as(usize, 32), c.usedBytes());
}

test "vision cache: entry cap, oversized skip, duplicate put does not double-count" {
    var c = Cache.init(testing.allocator, testing.io, 1000, 2);
    defer c.deinit();
    const k1: Key = @splat(1);
    const k2: Key = @splat(2);
    const k3: Key = @splat(3);
    try c.put(k1, &.{ 1, 2 });
    try c.put(k1, &.{ 1, 2 });
    try testing.expectEqual(@as(usize, 2), c.usedBytes());
    try c.put(k2, &.{ 3, 4 });
    try c.put(k3, &.{ 5, 6 }); // entry cap 2: evicts k1 (oldest)
    try testing.expectEqual(@as(usize, 2), c.count());
    var dst: [2]u8 = undefined;
    try testing.expect(!c.get(k1, &dst));
    try testing.expect(c.get(k3, &dst));

    var tiny = Cache.init(testing.allocator, testing.io, 4, 8);
    defer tiny.deinit();
    try tiny.put(k1, &.{ 1, 2, 3, 4, 5 }); // larger than the whole budget: not stored
    try testing.expectEqual(@as(usize, 0), tiny.count());
    var none = Cache.init(testing.allocator, testing.io, 100, 0);
    defer none.deinit();
    try none.put(k1, &.{1});
    try testing.expectEqual(@as(usize, 0), none.count());
}

test "vision cache: concurrent put/get keeps accounting consistent" {
    var c = Cache.init(testing.allocator, testing.io, 64, 4);
    defer c.deinit();
    const Worker = struct {
        fn run(cache: *Cache, id: u8) void {
            var dst: [8]u8 = undefined;
            var i: u8 = 0;
            while (i < 200) : (i += 1) {
                var k: Key = @splat(0);
                k[0] = i % 7;
                k[1] = id;
                _ = cache.get(k, &dst);
                const val: [8]u8 = @splat(i);
                cache.put(k, &val) catch {};
            }
        }
    };
    var threads: [4]std.Thread = undefined;
    for (&threads, 0..) |*t, i| t.* = try std.Thread.spawn(.{}, Worker.run, .{ &c, @as(u8, @intCast(i)) });
    for (threads) |t| t.join();
    try testing.expect(c.usedBytes() <= 64);
    try testing.expect(c.count() <= 4);
    var sum: usize = 0;
    for (c.entries.items) |e| sum += e.bytes.len;
    try testing.expectEqual(c.usedBytes(), sum);
}
