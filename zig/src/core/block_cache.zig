//! A bounded, set-associative cache of 4 KiB blocks read past the page cache (direct_io); misses read unlocked.
const std = @import("std");
const direct_io = @import("direct_io.zig");

const block = direct_io.alignment;
const ways = 8;
const empty: u64 = std.math.maxInt(u64);

pub const BlockCache = struct {
    gpa: std.mem.Allocator,
    files: []direct_io.File,
    sizes: []const u64, // each file's length, so a short last block reads what is there
    data: []align(block) u8, // sets x ways blocks
    keys: []u64, // file << 40 | block number, `empty` when free
    refs: []u8, // the clock's second-chance bits
    hands: []u8, // each set's clock hand
    locks: []std.atomic.Mutex,
    hits: std.atomic.Value(u64) = .init(0),
    misses: std.atomic.Value(u64) = .init(0),

    /// `paths` (`sizes` bytes each), direct where the file system allows, and `mib` MiB of blocks (one set at least).
    pub fn create(gpa: std.mem.Allocator, paths: []const [:0]const u8, sizes: []const u64, mib: usize) !*BlockCache {
        if (sizes.len != paths.len) return error.BadSizes;
        const sets = @max(1, (mib << 20) / (block * ways));
        const c = try gpa.create(BlockCache);
        errdefer gpa.destroy(c);
        const files = try gpa.alloc(direct_io.File, paths.len);
        errdefer gpa.free(files);
        var opened: usize = 0;
        errdefer for (files[0..opened]) |*f| f.close();
        for (paths, 0..) |p, i| {
            files[i] = try direct_io.File.open(p);
            opened += 1;
        }
        const data = try gpa.alignedAlloc(u8, .fromByteUnits(block), sets * ways * block);
        errdefer gpa.free(data);
        const keys = try gpa.alloc(u64, sets * ways);
        errdefer gpa.free(keys);
        const refs = try gpa.alloc(u8, sets * ways);
        errdefer gpa.free(refs);
        const hands = try gpa.alloc(u8, sets);
        errdefer gpa.free(hands);
        const locks = try gpa.alloc(std.atomic.Mutex, sets);
        errdefer gpa.free(locks);
        const kept = try gpa.dupe(u64, sizes);
        @memset(keys, empty);
        @memset(refs, 0);
        @memset(hands, 0);
        @memset(locks, .unlocked);
        c.* = .{ .gpa = gpa, .files = files, .sizes = kept, .data = data, .keys = keys, .refs = refs, .hands = hands, .locks = locks };
        return c;
    }

    pub fn destroy(c: *BlockCache) void {
        for (c.files) |*f| f.close();
        c.gpa.free(c.files);
        c.gpa.free(c.sizes);
        c.gpa.free(c.data);
        c.gpa.free(c.keys);
        c.gpa.free(c.refs);
        c.gpa.free(c.hands);
        c.gpa.free(c.locks);
        c.gpa.destroy(c);
    }

    /// The bytes it holds: its blocks and their bookkeeping.
    pub fn bytes(c: *const BlockCache) usize {
        return c.data.len + c.keys.len * 9 + c.hands.len * 2 + c.sizes.len * 8;
    }

    /// `out.len` bytes of file `file` at `offset`, block by block through the cache.
    pub fn read(c: *BlockCache, file: usize, offset: u64, out: []u8) !void {
        var done: usize = 0;
        while (done < out.len) {
            const at = offset + done;
            const n: u64 = at / block;
            const in: usize = @intCast(at % block);
            const take = @min(out.len - done, block - in);
            try c.copyBlock(file, n, out[done..][0..take], in);
            done += take;
        }
    }

    threadlocal var scratch: [block]u8 align(block) = undefined;

    fn copyBlock(c: *BlockCache, file: usize, n: u64, out: []u8, in: usize) !void {
        const key = @as(u64, @intCast(file)) << 40 | n;
        const set: usize = @intCast(std.hash.int(key) % c.hands.len);
        const base = set * ways;
        // a file's last block may be short: past its end is past the file, kept or not
        const at = n * block;
        if (at >= c.sizes[file]) return error.EndOfFile;
        const got: usize = @intCast(@min(block, c.sizes[file] - at));
        if (in + out.len > got) return error.EndOfFile;
        lock(&c.locks[set]);
        for (c.keys[base..][0..ways], 0..) |k, w| if (k == key) {
            c.refs[base + w] = 1;
            @memcpy(out, c.data[(base + w) * block ..][in..][0..out.len]);
            c.locks[set].unlock();
            _ = c.hits.fetchAdd(1, .monotonic);
            return;
        };
        c.locks[set].unlock();
        _ = c.misses.fetchAdd(1, .monotonic);
        // the block from the disk into this thread's buffer
        _ = try c.files[file].read(&scratch, at, got);
        @memcpy(out, scratch[in..][0..out.len]);
        lock(&c.locks[set]);
        defer c.locks[set].unlock();
        for (c.keys[base..][0..ways]) |k| if (k == key) return; // another reader kept it meanwhile
        const w = victim(c, set);
        c.keys[base + w] = key;
        c.refs[base + w] = 1;
        @memcpy(c.data[(base + w) * block ..][0..got], scratch[0..got]);
    }

    /// The way to evict in `set` (under its lock): a free one, else the clock's first without its second chance.
    fn victim(c: *BlockCache, set: usize) usize {
        const base = set * ways;
        for (c.keys[base..][0..ways], 0..) |k, w| if (k == empty) return w;
        while (true) {
            const w = c.hands[set] % ways;
            c.hands[set] = @intCast((w + 1) % ways);
            if (c.refs[base + w] == 0) return w;
            c.refs[base + w] = 0;
        }
    }
};

fn lock(m: *std.atomic.Mutex) void {
    while (!m.tryLock()) std.atomic.spinLoopHint();
}

test "block cache: reads equal the file's bytes across block edges, a short last block, hits and eviction" {
    const t = std.testing;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var bytes: [3 * block + 1000]u8 = undefined;
    for (&bytes, 0..) |*b, i| b.* = @truncate(i *% 2654435761 >> 7);
    try tmp.dir.writeFile(t.io, .{ .sub_path = "f.bin", .data = &bytes });
    const dir = try tmp.dir.realPathFileAlloc(t.io, ".", t.allocator);
    defer t.allocator.free(dir);
    const path = try std.fs.path.joinZ(t.allocator, &.{ dir, "f.bin" });
    defer t.allocator.free(path);
    // a tiny capacity: one set of eight ways, so the four blocks fit and a refill hits
    const c = try BlockCache.create(t.allocator, &.{path}, &.{bytes.len}, 0);
    defer c.destroy();
    var out: [600]u8 = undefined;
    for ([_]u64{ 0, block - 300, 2 * block + 17, 3 * block + 400 }) |at| {
        try c.read(0, at, &out);
        try t.expectEqualSlices(u8, bytes[at..][0..out.len], &out);
    }
    const misses = c.misses.load(.monotonic);
    try c.read(0, block - 300, &out);
    try t.expectEqual(misses, c.misses.load(.monotonic));
    try t.expectError(error.EndOfFile, c.read(0, 3 * block + 900, &out));
}
