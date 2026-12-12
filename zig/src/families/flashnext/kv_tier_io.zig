//! Backend-neutral tiered KV primitives: O(1) doubly-linked LRU and O_DIRECT block file with buffered fallback.
const std = @import("std");
const builtin = @import("builtin");

pub const align_io = 4096;
pub const none_slot = std.math.maxInt(u32);

pub fn monoNs() u64 {
    if (comptime builtin.os.tag != .linux) return 0;
    var ts: std.os.linux.timespec = undefined;
    _ = std.os.linux.clock_gettime(.MONOTONIC, &ts);
    return @intCast(@as(i128, ts.sec) * 1_000_000_000 + ts.nsec);
}

/// Fixed-capacity O(1) doubly-linked LRU over KV block slots (shared across layers or per-layer hot cache).
pub const Lru = struct {
    cap: u32,
    used: u32 = 0,
    head: u32 = none_slot,
    tail: u32 = none_slot,
    prev: []u32,
    next: []u32,
    owner_layer: []u16,
    owner_block: []i32,

    pub const Alloc = struct { slot: u32, evicted_layer: u16 = 0, evicted_block: i32 = -1 };

    pub fn init(gpa: std.mem.Allocator, cap: usize) !Lru {
        if (cap == 0 or cap >= none_slot) return error.InvalidLruCap;
        const prev = try gpa.alloc(u32, cap);
        errdefer gpa.free(prev);
        const next = try gpa.alloc(u32, cap);
        errdefer gpa.free(next);
        const owner_layer = try gpa.alloc(u16, cap);
        errdefer gpa.free(owner_layer);
        const owner_block = try gpa.alloc(i32, cap);
        errdefer gpa.free(owner_block);
        @memset(prev, none_slot);
        @memset(next, none_slot);
        @memset(owner_layer, 0);
        @memset(owner_block, -1);
        return .{
            .cap = @intCast(cap),
            .prev = prev,
            .next = next,
            .owner_layer = owner_layer,
            .owner_block = owner_block,
        };
    }

    pub fn deinit(l: *Lru, gpa: std.mem.Allocator) void {
        gpa.free(l.owner_block);
        gpa.free(l.owner_layer);
        gpa.free(l.next);
        gpa.free(l.prev);
        l.* = undefined;
    }

    pub fn reset(l: *Lru) void {
        l.used = 0;
        l.head = none_slot;
        l.tail = none_slot;
        @memset(l.prev, none_slot);
        @memset(l.next, none_slot);
        @memset(l.owner_block, -1);
    }

    pub fn touch(l: *Lru, slot: u32) void {
        if (slot == l.head) return;
        l.unlink(slot);
        l.pushHead(slot);
    }

    pub fn allocSlot(l: *Lru, layer: u16, block: i32) Alloc {
        if (l.used < l.cap) {
            const slot = l.used;
            l.used += 1;
            l.owner_layer[slot] = layer;
            l.owner_block[slot] = block;
            l.pushHead(slot);
            return .{ .slot = slot };
        }
        const slot = l.tail;
        const ev_layer = l.owner_layer[slot];
        const ev_block = l.owner_block[slot];
        l.unlink(slot);
        l.owner_layer[slot] = layer;
        l.owner_block[slot] = block;
        l.pushHead(slot);
        return .{ .slot = slot, .evicted_layer = ev_layer, .evicted_block = ev_block };
    }

    fn unlink(l: *Lru, slot: u32) void {
        const p = l.prev[slot];
        const n = l.next[slot];
        if (p != none_slot) l.next[p] = n else l.head = n;
        if (n != none_slot) l.prev[n] = p else l.tail = p;
        l.prev[slot] = none_slot;
        l.next[slot] = none_slot;
    }

    fn pushHead(l: *Lru, slot: u32) void {
        l.prev[slot] = none_slot;
        l.next[slot] = l.head;
        if (l.head != none_slot) l.prev[l.head] = slot else l.tail = slot;
        l.head = slot;
    }
};

var file_seq: std.atomic.Value(u64) = .init(0);
pub const batch_depth: usize = 128;
pub const max_batch_reqs: usize = 513;
pub const merge_gap_blocks: usize = 1;
pub const max_extent_blocks: usize = 32;

const CoalescedReq = struct { blk: usize, dst: []u8 };
const Extent = struct { first_blk: usize, len_blks: usize, req_start: usize, req_count: usize, buf_off: usize };

/// Per-stream O_DIRECT NVMe block file indexed by `(layer * max_blocks + b) * block_bytes` with io_uring batching.
pub const BlockFile = struct {
    fd: std.posix.fd_t = -1,
    direct: bool = false,
    block_bytes: usize,
    max_blocks: usize,
    dir: [160]u8 = @splat(0),
    dir_len: usize = 0,
    path_buf: [256]u8 = @splat(0),
    has_file: bool = false,
    io_buf: []align(align_io) u8,
    extent_buf: []align(align_io) u8,
    reqs: []CoalescedReq,
    extents: []Extent,
    inflight_extents: usize = 0,
    inflight_layer: usize = 0,
    ring: if (builtin.os.tag == .linux) ?std.os.linux.IoUring else void = if (builtin.os.tag == .linux) null else {},
    reads: u64 = 0,
    writes: u64 = 0,
    uring_batches: u64 = 0,
    coalesced_ops: u64 = 0,
    coalesced_bytes: u64 = 0,

    pub fn init(gpa: std.mem.Allocator, dir: []const u8, block_bytes: usize, max_blocks: usize) !BlockFile {
        if (dir.len >= 160) return error.PathTooLong;
        const aligned_len = std.mem.alignForward(usize, block_bytes, align_io);
        const io_buf = try gpa.alignedAlloc(u8, .fromByteUnits(align_io), aligned_len);
        errdefer gpa.free(io_buf);
        @memset(io_buf, 0);
        const ext_slots = @min(@max(max_blocks, 16), max_batch_reqs * (1 + merge_gap_blocks));
        const extent_buf = try gpa.alignedAlloc(u8, .fromByteUnits(align_io), ext_slots * aligned_len);
        errdefer gpa.free(extent_buf);
        @memset(extent_buf, 0);
        const reqs = try gpa.alloc(CoalescedReq, max_batch_reqs);
        errdefer gpa.free(reqs);
        const extents = try gpa.alloc(Extent, max_batch_reqs);
        errdefer gpa.free(extents);
        var bf: BlockFile = .{
            .block_bytes = block_bytes,
            .max_blocks = max_blocks,
            .dir_len = dir.len,
            .io_buf = io_buf,
            .extent_buf = extent_buf,
            .reqs = reqs,
            .extents = extents,
        };
        if (comptime builtin.os.tag == .linux) {
            bf.ring = std.os.linux.IoUring.init(256, 0) catch null;
        }
        @memcpy(bf.dir[0..dir.len], dir);
        return bf;
    }

    pub fn deinit(bf: *BlockFile, gpa: std.mem.Allocator) void {
        if (bf.inflight_extents > 0) bf.finishBatch() catch {};
        if (comptime builtin.os.tag == .linux) {
            if (bf.ring) |*r| r.deinit();
        }
        bf.closeFile();
        gpa.free(bf.extents);
        gpa.free(bf.reqs);
        gpa.free(bf.extent_buf);
        gpa.free(bf.io_buf);
        bf.* = undefined;
    }

    pub fn reset(bf: *BlockFile) void {
        if (bf.inflight_extents > 0) bf.finishBatch() catch {};
        bf.reads = 0;
        bf.writes = 0;
        bf.uring_batches = 0;
        bf.coalesced_ops = 0;
        bf.coalesced_bytes = 0;
    }

    fn closeFile(bf: *BlockFile) void {
        if (bf.fd >= 0) {
            _ = std.c.close(bf.fd);
            bf.fd = -1;
        }
        if (bf.has_file) {
            _ = std.c.unlink(@ptrCast(&bf.path_buf));
            bf.has_file = false;
        }
    }

    fn ensureOpen(bf: *BlockFile) !void {
        if (bf.fd >= 0) return;
        const seq = file_seq.fetchAdd(1, .monotonic);
        const pid: i32 = if (comptime builtin.os.tag == .linux) std.os.linux.getpid() else 0;
        const base = if (bf.dir_len > 0) bf.dir[0..bf.dir_len] else "/tmp";
        const s = try std.fmt.bufPrint(bf.path_buf[0 .. bf.path_buf.len - 1], "{s}/tf_kv_{d}_{d}.bin", .{ base, pid, seq });
        bf.path_buf[s.len] = 0;
        const path: [:0]const u8 = bf.path_buf[0..s.len :0];
        const want_direct = comptime builtin.os.tag == .linux;
        if (want_direct and bf.block_bytes % align_io == 0) {
            const fd = std.c.open(
                path.ptr,
                .{ .ACCMODE = .RDWR, .CREAT = true, .EXCL = true, .CLOEXEC = true, .DIRECT = true },
                @as(std.c.mode_t, 0o600),
            );
            if (fd >= 0) {
                bf.fd = fd;
                bf.direct = true;
                bf.has_file = true;
                return;
            }
        }
        const fd = std.c.open(
            path.ptr,
            .{ .ACCMODE = .RDWR, .CREAT = true, .EXCL = true, .CLOEXEC = true },
            @as(std.c.mode_t, 0o600),
        );
        if (fd < 0) return error.KvFileOpenFailed;
        bf.fd = fd;
        bf.direct = false;
        bf.has_file = true;
    }

    fn clearDirect(bf: *BlockFile) !void {
        if (comptime builtin.os.tag != .linux) return error.IoFailed;
        const direct_flag: c_int = @bitCast(@as(u32, @bitCast(std.c.O{ .DIRECT = true })));
        const flags = std.c.fcntl(bf.fd, std.c.F.GETFL);
        if (flags < 0 or std.c.fcntl(bf.fd, std.c.F.SETFL, flags & ~direct_flag) < 0) return error.IoFailed;
        bf.direct = false;
    }

    fn offsetOf(bf: *const BlockFile, layer: usize, block: usize) u64 {
        return (@as(u64, layer) * @as(u64, bf.max_blocks) + @as(u64, block)) * @as(u64, bf.block_bytes);
    }

    pub fn writeBlock(bf: *BlockFile, layer: usize, block: usize, src: []const u8) !void {
        if (src.len != bf.block_bytes) return error.BadBlockSize;
        try bf.ensureOpen();
        @memcpy(bf.io_buf[0..bf.block_bytes], src);
        const off = bf.offsetOf(layer, block);
        var done: usize = 0;
        while (done < bf.block_bytes) {
            const at: usize = if (bf.direct) std.mem.alignBackward(usize, done, align_io) else done;
            const n = std.c.pwrite(bf.fd, bf.io_buf.ptr + at, bf.block_bytes - at, @intCast(off + at));
            if (n < 0) {
                const e = std.posix.errno(n);
                if (e == .INTR) continue;
                if (comptime builtin.os.tag == .linux) {
                    if (e == .INVAL and bf.direct) {
                        try bf.clearDirect();
                        continue;
                    }
                }
                return error.KvWriteFailed;
            }
            if (n == 0) return error.KvWriteFailed;
            done = at + @as(usize, @intCast(n));
        }
        bf.writes += 1;
    }

    /// Writes a contiguous run of blocks `[first_blk .. first_blk + srcs.len)` via large O_DIRECT pwrite chunks.
    pub fn writeRun(bf: *BlockFile, layer: usize, first_blk: usize, srcs: []const []const u8) !void {
        if (srcs.len == 0) return;
        if (srcs.len == 1) return bf.writeBlock(layer, first_blk, srcs[0]);
        try bf.ensureOpen();
        const max_chunk = @max(@as(usize, 1), bf.extent_buf.len / bf.block_bytes);
        var at: usize = 0;
        while (at < srcs.len) {
            const cnt = @min(max_chunk, srcs.len - at);
            const total = cnt * bf.block_bytes;
            for (0..cnt) |i| {
                if (srcs[at + i].len != bf.block_bytes) return error.BadBlockSize;
                @memcpy(bf.extent_buf[i * bf.block_bytes ..][0..bf.block_bytes], srcs[at + i]);
            }
            const off = bf.offsetOf(layer, first_blk + at);
            var done: usize = 0;
            while (done < total) {
                const p: usize = if (bf.direct) std.mem.alignBackward(usize, done, align_io) else done;
                const n = std.c.pwrite(bf.fd, bf.extent_buf.ptr + p, total - p, @intCast(off + p));
                if (n < 0) {
                    const e = std.posix.errno(n);
                    if (e == .INTR) continue;
                    if (comptime builtin.os.tag == .linux) {
                        if (e == .INVAL and bf.direct) {
                            try bf.clearDirect();
                            continue;
                        }
                    }
                    return error.KvWriteFailed;
                }
                if (n == 0) return error.KvWriteFailed;
                done = p + @as(usize, @intCast(n));
            }
            bf.writes += cnt;
            at += cnt;
        }
    }

    pub fn readBlock(bf: *BlockFile, layer: usize, block: usize, dst: []u8) !void {
        if (dst.len != bf.block_bytes) return error.BadBlockSize;
        if (bf.fd < 0) return error.KvReadFailed;
        const off = bf.offsetOf(layer, block);
        var done: usize = 0;
        while (done < bf.block_bytes) {
            const at: usize = if (bf.direct) std.mem.alignBackward(usize, done, align_io) else done;
            const n = std.c.pread(bf.fd, bf.io_buf.ptr + at, bf.block_bytes - at, @intCast(off + at));
            if (n < 0) {
                const e = std.posix.errno(n);
                if (e == .INTR) continue;
                if (comptime builtin.os.tag == .linux) {
                    if (e == .INVAL and bf.direct) {
                        try bf.clearDirect();
                        continue;
                    }
                }
                return error.KvReadFailed;
            }
            if (n == 0) return error.KvReadFailed;
            done = at + @as(usize, @intCast(n));
        }
        @memcpy(dst, bf.io_buf[0..bf.block_bytes]);
        bf.reads += 1;
    }

    /// Sorts and coalesces `blocks` into contiguous extents (merging <=1 gap block) and submits async io_uring reads.
    pub fn startBatch(bf: *BlockFile, layer: usize, blocks: []const usize, dsts: []const []u8) !void {
        if (blocks.len != dsts.len) return error.BadBlockSize;
        if (bf.inflight_extents > 0) try bf.finishBatch();
        if (blocks.len == 0) return;
        if (blocks.len > max_batch_reqs) return error.BadBlockSize;
        if (bf.fd < 0) return error.KvReadFailed;
        const n = blocks.len;
        for (0..n) |i| {
            if (dsts[i].len != bf.block_bytes) return error.BadBlockSize;
            bf.reqs[i] = .{ .blk = blocks[i], .dst = dsts[i] };
        }
        std.mem.sort(CoalescedReq, bf.reqs[0..n], {}, struct {
            fn lt(_: void, a: CoalescedReq, b: CoalescedReq) bool {
                return a.blk < b.blk;
            }
        }.lt);
        var ne: usize = 0;
        var buf_off: usize = 0;
        var i: usize = 0;
        while (i < n) {
            const first = bf.reqs[i].blk;
            var last = first;
            const req_start = i;
            i += 1;
            while (i < n) {
                const nb = bf.reqs[i].blk;
                const cand_len = nb - first + 1;
                if (nb <= last + 1 + merge_gap_blocks and cand_len <= max_extent_blocks and
                    buf_off + cand_len * bf.block_bytes <= bf.extent_buf.len)
                {
                    last = nb;
                    i += 1;
                } else break;
            }
            const len_blks = last - first + 1;
            const ext_bytes = len_blks * bf.block_bytes;
            if (buf_off + ext_bytes > bf.extent_buf.len) {
                // Buffer full for coalesced batch: complete what we queued and finish rest synchronously.
                break;
            }
            bf.extents[ne] = .{
                .first_blk = first,
                .len_blks = len_blks,
                .req_start = req_start,
                .req_count = i - req_start,
                .buf_off = buf_off,
            };
            ne += 1;
            buf_off = std.mem.alignForward(usize, buf_off + ext_bytes, align_io);
        }
        bf.inflight_layer = layer;
        if (comptime builtin.os.tag == .linux) {
            if (bf.ring) |*ring| {
                for (0..ne) |ei| {
                    const e = bf.extents[ei];
                    const ext_bytes = e.len_blks * bf.block_bytes;
                    const slice = bf.extent_buf[e.buf_off..][0..ext_bytes];
                    _ = ring.read(@intCast(ei), bf.fd, .{ .buffer = slice }, bf.offsetOf(layer, e.first_blk)) catch blk: {
                        _ = try ring.submit();
                        break :blk try ring.read(@intCast(ei), bf.fd, .{ .buffer = slice }, bf.offsetOf(layer, e.first_blk));
                    };
                    bf.coalesced_bytes += ext_bytes;
                }
                _ = try ring.submit();
                bf.inflight_extents = ne;
                bf.coalesced_ops += ne;
                bf.uring_batches += 1;
                if (i < n) {
                    try bf.finishBatch();
                    for (bf.reqs[i..n]) |r| try bf.readBlock(layer, r.blk, r.dst);
                }
                return;
            }
        }
        for (bf.reqs[0..n]) |r| try bf.readBlock(layer, r.blk, r.dst);
    }

    /// Reaps async io_uring extent reads started by `startBatch` and scatters blocks into caller destinations.
    pub fn finishBatch(bf: *BlockFile) !void {
        if (bf.inflight_extents == 0) return;
        const ne = bf.inflight_extents;
        const layer = bf.inflight_layer;
        bf.inflight_extents = 0;
        if (comptime builtin.os.tag == .linux) {
            if (bf.ring) |*ring| {
                var cqes: [batch_depth]std.os.linux.io_uring_cqe = undefined;
                var got: usize = 0;
                var retry_mask: [max_batch_reqs]bool = @splat(false);
                var any_retry = false;
                while (got < ne) {
                    const want: u32 = @intCast(@min(batch_depth, ne - got));
                    const k = try ring.copy_cqes(cqes[0..want], want);
                    for (cqes[0..k]) |c| {
                        const ei: usize = @intCast(c.user_data);
                        const e = bf.extents[ei];
                        const want_bytes: i32 = @intCast(e.len_blks * bf.block_bytes);
                        if (c.res == want_bytes) {
                            for (bf.reqs[e.req_start .. e.req_start + e.req_count]) |r| {
                                const rel = (r.blk - e.first_blk) * bf.block_bytes;
                                @memcpy(r.dst, bf.extent_buf[e.buf_off + rel ..][0..bf.block_bytes]);
                                bf.reads += 1;
                            }
                        } else {
                            retry_mask[ei] = true;
                            any_retry = true;
                        }
                    }
                    got += k;
                }
                if (any_retry) {
                    for (0..ne) |ei| {
                        if (!retry_mask[ei]) continue;
                        const e = bf.extents[ei];
                        for (bf.reqs[e.req_start .. e.req_start + e.req_count]) |r| {
                            try bf.readBlock(layer, r.blk, r.dst);
                        }
                    }
                }
            }
        }
    }

    /// Reads `blocks.len` blocks of `layer` into `dsts` via coalesced io_uring extents (chunked to `max_batch_reqs`).
    pub fn readBlocksBatch(bf: *BlockFile, layer: usize, blocks: []const usize, dsts: []const []u8) !void {
        if (blocks.len != dsts.len) return error.BadBlockSize;
        var at: usize = 0;
        while (at < blocks.len) {
            const n = @min(max_batch_reqs, blocks.len - at);
            try bf.startBatch(layer, blocks[at..][0..n], dsts[at..][0..n]);
            try bf.finishBatch();
            at += n;
        }
    }
};

test "Lru evicts least recently used slot in O(1) and respects touch" {
    var lru = try Lru.init(std.testing.allocator, 3);
    defer lru.deinit(std.testing.allocator);
    const a0 = lru.allocSlot(0, 10);
    const a1 = lru.allocSlot(0, 11);
    const a2 = lru.allocSlot(1, 12);
    try std.testing.expectEqual(@as(u32, 0), a0.slot);
    try std.testing.expectEqual(@as(i32, -1), a0.evicted_block);
    try std.testing.expectEqual(@as(u32, 1), a1.slot);
    try std.testing.expectEqual(@as(u32, 2), a2.slot);
    lru.touch(a0.slot); // order MRU..LRU: 0(10), 2(12), 1(11)
    const a3 = lru.allocSlot(1, 13);
    try std.testing.expectEqual(a1.slot, a3.slot);
    try std.testing.expectEqual(@as(u16, 0), a3.evicted_layer);
    try std.testing.expectEqual(@as(i32, 11), a3.evicted_block);
}

test "BlockFile writes and reads 8 KiB O_DIRECT blocks cleanly and unlinks on deinit" {
    var bf = try BlockFile.init(std.testing.allocator, "/tmp", 8192, 16);
    var saved_path: [256]u8 = undefined;
    var has_path = false;
    {
        defer bf.deinit(std.testing.allocator);
        var w0: [8192]u8 = undefined;
        var w1: [8192]u8 = undefined;
        for (&w0, 0..) |*b, i| b.* = @truncate(i *% 13 +% 7);
        for (&w1, 0..) |*b, i| b.* = @truncate(i *% 29 +% 3);
        try bf.writeBlock(0, 2, &w0);
        try bf.writeBlock(1, 5, &w1);
        saved_path = bf.path_buf;
        has_path = bf.has_file;
        var r0: [8192]u8 = undefined;
        var r1: [8192]u8 = undefined;
        try bf.readBlock(0, 2, &r0);
        try bf.readBlock(1, 5, &r1);
        try std.testing.expectEqualSlices(u8, &w0, &r0);
        try std.testing.expectEqualSlices(u8, &w1, &r1);
        try std.testing.expectEqual(@as(u64, 2), bf.writes);
        try std.testing.expectEqual(@as(u64, 2), bf.reads);
    }
    try std.testing.expect(has_path);
    try std.testing.expect(std.c.open(@ptrCast(&saved_path), .{ .ACCMODE = .RDONLY }) < 0);
}

test "BlockFile readBlocksBatch reads 130 random 8 KiB blocks bit for bit via io_uring or fallback" {
    const gpa = std.testing.allocator;
    const total = 140;
    const batch_n = 130;
    var bf = try BlockFile.init(gpa, "/tmp", 8192, total);
    defer bf.deinit(gpa);
    var blk: [8192]u8 = undefined;
    for (0..total) |b| {
        for (&blk, 0..) |*byte, i| byte.* = @truncate((b *% 31 +% i *% 17) ^ 0xA5);
        try bf.writeBlock(0, b, &blk);
    }
    var blocks: [batch_n]usize = undefined;
    const storage = try gpa.alloc(u8, batch_n * 8192);
    defer gpa.free(storage);
    var dsts: [batch_n][]u8 = undefined;
    for (0..batch_n) |i| {
        blocks[i] = (i * 19 + 3) % total;
        dsts[i] = storage[i * 8192 ..][0..8192];
    }
    try bf.readBlocksBatch(0, &blocks, &dsts);
    for (0..batch_n) |i| {
        const b = blocks[i];
        for (dsts[i], 0..) |byte, j| {
            try std.testing.expectEqual(@as(u8, @truncate((b *% 31 +% j *% 17) ^ 0xA5)), byte);
        }
    }
    try std.testing.expect(bf.reads >= batch_n);
    // Coalescing adjacent + gap-1 blocks into larger extents reduces NVMe IOPS vs individual reads.
    const adj = [_]usize{ 10, 11, 12, 14, 15, 40, 41, 42, 44 };
    try bf.startBatch(0, &adj, dsts[0..adj.len]);
    try bf.finishBatch();
    for (adj, 0..) |b, i| {
        for (dsts[i], 0..) |byte, j| {
            try std.testing.expectEqual(@as(u8, @truncate((b *% 31 +% j *% 17) ^ 0xA5)), byte);
        }
    }
    if (comptime builtin.os.tag == .linux) {
        if (bf.ring != null) try std.testing.expect(bf.coalesced_ops < bf.reads);
    }
}
