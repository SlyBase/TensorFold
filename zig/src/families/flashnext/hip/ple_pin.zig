//! Zero-copy host-pinned Q8_0 n-gram table: 2 MiB THP anonymous copy via `hipHostRegister`, 0 table bytes in VRAM.
const std = @import("std");
const builtin = @import("builtin");
const core = @import("core");
const hip = @import("hip");
const tables = @import("tables.zig");
const ngram = @import("ngram.zig");

/// 256 MiB piece cap (128x 2 MiB THP): well below IOMMU limits and 4x smaller restore unit if reclaimed.
const max_piece_bytes: usize = 256 << 20;
/// 2 MiB hugepage alignment: private anonymous RAM gets THP under Linux `madvise`, cutting IOMMU entries 512x.
const huge_align: usize = 2 << 20;
/// Chunk size when streaming the table from disk into the anonymous hugepage buffer while dropping file cache.
const read_chunk_bytes: usize = 64 << 20;
/// Minimum host headroom (1.5 GiB) required to start pinning, and 1.0 GiB floor kept during streaming/registration.
const headroom_bytes: usize = 1536 << 20;
const min_headroom_bytes: usize = 1024 << 20;

/// int64 words in `tf_fn_ngram_ids` `meta`: history[2], eos, multipliers[3], sizes[16], offsets[16].
pub const meta_words: usize = 2 + 1 + 3 + ngram.heads + ngram.heads;
pub const meta_bytes: usize = meta_words * @sizeOf(i64);

/// Device-mapped anonymous host spans and tiny VRAM descriptor arrays (~2.5 KiB) for zero-copy Q8_0 PLE gather.
pub const Pin = struct {
    gpa: std.mem.Allocator,
    pins: []hip.HostPin,
    /// Backing anonymous `mmap` allocations; unmapped on `deinit`.
    owned_maps: [][]align(std.heap.page_size_min) u8,
    shard_words: hip.DeviceBuffer,
    shard_scales: hip.DeviceBuffer,
    starts: hip.DeviceBuffer,
    num_shards: u32,
    wide: u32,
    narrow: u32,
    extra: u32,
    pinned_bytes: usize,

    /// Attempts to load and pin `r`'s Q8_0 shards in 2 MiB-THP anonymous host RAM; returns null cleanly on any limit.
    pub fn tryInit(
        gpa: std.mem.Allocator,
        d: *const hip.Runtime,
        ck: *const core.checkpoint.Checkpoint,
        r: *const tables.Rows,
    ) ?*Pin {
        if (builtin.os.tag != .linux) return null;
        if (!validRows(r)) return null;
        return initChecked(gpa, d, ck, r, defaultHooks) catch |err| {
            std.log.info("n-gram table: zero-copy host pin unavailable ({s}), using host PlePipe fallback", .{@errorName(err)});
            return null;
        };
    }

    pub fn deinit(self: *Pin) void {
        self.starts.free();
        self.shard_scales.free();
        self.shard_words.free();
        for (self.pins) |*p| p.unregister();
        self.gpa.free(self.pins);
        for (self.owned_maps) |m| std.posix.munmap(m);
        self.gpa.free(self.owned_maps);
        self.gpa.destroy(self);
    }

    /// Writes `tf_fn_ngram_ids`'s 38-i64 `meta` record for one segment's `history` into `dst`.
    pub fn writeMeta(dst: []i64, h: *const ngram.Hasher, history: [ngram.context]i64) void {
        dst[0] = history[0];
        dst[1] = history[1];
        dst[2] = h.ref.eos;
        @memcpy(dst[3..6], &h.ref.multipliers);
        @memcpy(dst[6 .. 6 + ngram.heads], &h.ref.sizes);
        @memcpy(dst[6 + ngram.heads .. 6 + 2 * ngram.heads], &h.ref.offsets);
    }

    /// Computes n-gram row ids on GPU and gathers Q8_0 rows directly from host-pinned shards over PCIe into `dst`.
    pub fn gather(
        pin: *const Pin,
        o: hip.ops.Ops,
        t: *const tables.Tables,
        tokens_dev: u64,
        meta_dev: u64,
        rows: usize,
        row0: usize,
        seg_i: usize,
        dst_ptr: u64,
        act_kind: c_int,
    ) !void {
        const dev_ids = try o.arena.take(rows * ngram.heads * 4);
        try o.l.fn_ngram_ids(
            @ptrFromInt(tokens_dev + row0 * 4),
            @ptrFromInt(meta_dev + seg_i * meta_bytes),
            @ptrFromInt(dev_ids),
            @intCast(rows),
            ngram.heads,
            @intCast(t.hasher.per),
            ngram.n,
            o.stream,
        );
        try o.l.tf_embed_rows_q8_sharded(
            @ptrFromInt(pin.shard_words.base()),
            @ptrFromInt(pin.shard_scales.base()),
            @ptrFromInt(pin.starts.base()),
            pin.num_shards,
            pin.wide,
            pin.narrow,
            pin.extra,
            @ptrFromInt(dev_ids),
            @intCast(rows * ngram.heads),
            @intCast(t.rows.group),
            @intCast(t.rows.dims),
            @ptrFromInt(dst_ptr),
            act_kind,
            o.stream,
        );
    }
};

/// Validates Q8_0 shard geometry, alignment, and split invariants before pinning or launching `q8_sharded`.
pub fn validRows(r: *const tables.Rows) bool {
    if (!r.sym or r.bits != 8 or r.shards.len == 0 or r.shards.len > std.math.maxInt(u32)) return false;
    if (r.dims == 0 or (r.dims & 31) != 0) return false;
    if (r.group != 32 and r.group != 64 and r.group != 128) return false;
    if (r.starts.len != r.shards.len + 1 or r.starts[0] != 0) return false;
    const total = r.starts[r.shards.len];
    if (total == 0 or total > std.math.maxInt(u32)) return false;
    if (r.wide != 0) {
        if (r.narrow == 0 or r.extra > r.shards.len) return false;
        const first = std.math.mul(usize, r.wide, r.extra) catch return false;
        const rest = std.math.mul(usize, r.narrow, r.shards.len - r.extra) catch return false;
        if ((std.math.add(usize, first, rest) catch return false) != total) return false;
    }
    const groups = r.dims / r.group;
    for (r.shards, 0..) |s, i| {
        if (r.starts[i + 1] <= r.starts[i]) return false;
        const n = r.starts[i + 1] - r.starts[i];
        if (s.words.len != n * r.dims or s.scales.len != n * groups * 2) return false;
        if ((@intFromPtr(s.words.ptr) & 3) != 0 or (@intFromPtr(s.scales.ptr) & 1) != 0) return false;
    }
    return true;
}

const Hooks = struct {
    avail_fn: *const fn () ?usize,
    piece_bytes: usize,
    chunk_bytes: usize,
    unmap_fn: *const fn ([]align(std.heap.page_size_min) u8) void,
};

const defaultHooks: Hooks = .{
    .avail_fn = linuxMemAvailable,
    .piece_bytes = max_piece_bytes,
    .chunk_bytes = read_chunk_bytes,
    .unmap_fn = std.posix.munmap,
};

const Span = struct { file: usize, lo: usize, hi: usize };
const BufView = struct { file: usize, lo: usize, buf: []u8 };

fn initChecked(
    gpa: std.mem.Allocator,
    d: *const hip.Runtime,
    ck: *const core.checkpoint.Checkpoint,
    r: *const tables.Rows,
    hooks: Hooks,
) !*Pin {
    if (ck.files.items.len == 0) return error.NoMappedFile;
    const page = std.heap.page_size_min;
    const file_spans = try gpa.alloc(?Span, ck.files.items.len);
    defer gpa.free(file_spans);
    @memset(file_spans, null);

    // Find the page-aligned byte span covering all shards inside each backing checkpoint file.
    for (r.shards) |sh| {
        for ([_][]const u8{ sh.words, sh.scales }) |sl| {
            const loc = locateInFiles(ck.files.items, sl) orelse return error.UnmappedShard;
            const lo = std.mem.alignBackward(usize, loc.off, page);
            const hi = @min(ck.files.items[loc.file].map.memory.len, std.mem.alignForward(usize, loc.off + sl.len, page));
            if (file_spans[loc.file]) |*sp| {
                sp.lo = @min(sp.lo, lo);
                sp.hi = @max(sp.hi, hi);
            } else {
                file_spans[loc.file] = .{ .file = loc.file, .lo = lo, .hi = hi };
            }
        }
    }

    var total_bytes: usize = 0;
    var span_count: usize = 0;
    var piece_count: usize = 0;
    for (file_spans) |opt| if (opt) |sp| {
        const len = std.mem.alignForward(usize, sp.hi - sp.lo, page);
        total_bytes += len;
        span_count += 1;
        piece_count += std.math.divCeil(usize, len, hooks.piece_bytes) catch return error.Overflow;
    };
    if (total_bytes == 0 or piece_count == 0) return error.EmptyTable;
    if (!hasRoomFrom(hooks.avail_fn(), total_bytes)) return error.InsufficientHostMemory;

    const owned_maps = try gpa.alloc([]align(std.heap.page_size_min) u8, span_count);
    var mapped: usize = 0;
    errdefer {
        for (owned_maps[0..mapped]) |m| hooks.unmap_fn(m);
        gpa.free(owned_maps);
    }
    const views = try gpa.alloc(BufView, span_count);
    defer gpa.free(views);

    // Stream each file span into private anonymous 2 MiB THP RAM (never clean file cache -> no kswapd SVM evictions).
    var remaining = total_bytes;
    for (file_spans) |opt| if (opt) |sp| {
        const raw_len = sp.hi - sp.lo;
        const aligned_len = std.mem.alignForward(usize, raw_len, page);
        const alloc_len = aligned_len + huge_align;
        const raw = try std.posix.mmap(
            null,
            alloc_len,
            .{ .READ = true, .WRITE = true },
            .{ .TYPE = .PRIVATE, .ANONYMOUS = true },
            -1,
            0,
        );
        const raw_lo = @intFromPtr(raw.ptr);
        const base_addr = std.mem.alignForward(usize, raw_lo, huge_align);
        const head = base_addr - raw_lo;
        const tail_addr = base_addr + aligned_len;
        const tail = (raw_lo + alloc_len) - tail_addr;
        if (head > 0) std.posix.munmap(raw[0..head]);
        if (tail > 0) std.posix.munmap(@as([*]align(std.heap.page_size_min) u8, @ptrFromInt(tail_addr))[0..tail]);
        const owned: []align(std.heap.page_size_min) u8 = @as([*]align(std.heap.page_size_min) u8, @ptrFromInt(base_addr))[0..aligned_len];
        const idx = mapped;
        owned_maps[idx] = owned;
        mapped += 1;
        adviseAnon(base_addr, aligned_len);
        const f = &ck.files.items[sp.file];
        const fd = f.file.handle;
        // Drop any pre-existing page cache on this file before streaming so source pages do not double-buffer.
        dropFileCache(fd, sp.lo, raw_len);
        try streamReadFile(fd, sp.lo, owned[0..raw_len], &remaining, hooks);
        if (aligned_len > raw_len) @memset(owned[raw_len..aligned_len], 0);
        // Freeze VMA against khugepaged: existing 2 MiB THPs stay intact without later mmu_notifier stalls.
        freezeHugepages(base_addr, aligned_len);
        views[idx] = .{ .file = sp.file, .lo = sp.lo, .buf = owned };
    };

    const pins = try gpa.alloc(hip.HostPin, piece_count);
    var pinned: usize = 0;
    errdefer {
        for (pins[0..pinned]) |*p| p.unregister();
        gpa.free(pins);
    }

    for (views) |v| {
        var off: usize = 0;
        while (off < v.buf.len) {
            // Keep checking host safety floor through registration (anonymous table pages are already resident).
            if (!hasRoomFloor(hooks.avail_fn(), 0, min_headroom_bytes)) return error.InsufficientHostMemory;
            const len = @min(hooks.piece_bytes, v.buf.len - off);
            pins[pinned] = try hip.HostPin.register(d, v.buf[off .. off + len], hip.abi.host_register_mapped);
            pinned += 1;
            off += len;
        }
    }

    const sw = try gpa.alloc(u64, r.shards.len);
    defer gpa.free(sw);
    const ss = try gpa.alloc(u64, r.shards.len);
    defer gpa.free(ss);
    const st = try gpa.alloc(u32, r.starts.len);
    defer gpa.free(st);
    for (r.starts, st) |v, *dst| dst.* = @intCast(v);
    for (r.shards, 0..) |sh, i| {
        const w_loc = locateInFiles(ck.files.items, sh.words) orelse return error.UnmappedShard;
        const s_loc = locateInFiles(ck.files.items, sh.scales) orelse return error.UnmappedShard;
        const w_slice = sliceInViews(views, w_loc.file, w_loc.off, sh.words.len) orelse return error.UnmappedShard;
        const s_slice = sliceInViews(views, s_loc.file, s_loc.off, sh.scales.len) orelse return error.UnmappedShard;
        sw[i] = deviceAddrOf(pins[0..pinned], w_slice) orelse return error.NonContiguousDeviceMap;
        ss[i] = deviceAddrOf(pins[0..pinned], s_slice) orelse return error.NonContiguousDeviceMap;
    }

    var d_sw = try hip.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(sw));
    errdefer d_sw.free();
    var d_ss = try hip.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(ss));
    errdefer d_ss.free();
    var d_st = try hip.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(st));
    errdefer d_st.free();

    const out = try gpa.create(Pin);
    out.* = .{
        .gpa = gpa,
        .pins = pins,
        .owned_maps = owned_maps,
        .shard_words = d_sw,
        .shard_scales = d_ss,
        .starts = d_st,
        .num_shards = @intCast(r.shards.len),
        .wide = @intCast(r.wide),
        .narrow = @intCast(r.narrow),
        .extra = @intCast(r.extra),
        .pinned_bytes = total_bytes,
    };
    std.log.info(
        "n-gram table: zero-copy GPU gather over {d:.2} GiB host-pinned Q8_0 ({d} shards, {d} pieces, 2 MiB THP)",
        .{ @as(f64, @floatFromInt(total_bytes)) / (1024.0 * 1024.0 * 1024.0), r.shards.len, pinned },
    );
    return out;
}

fn sliceInViews(views: []const BufView, file: usize, off: usize, len: usize) ?[]const u8 {
    for (views) |v| {
        if (v.file != file or off < v.lo) continue;
        const rel = off - v.lo;
        if (rel + len <= v.buf.len) return v.buf[rel .. rel + len];
    }
    return null;
}

fn streamReadFile(fd: std.posix.fd_t, file_off: usize, dst: []u8, remaining: *usize, hooks: Hooks) !void {
    var done: usize = 0;
    var next_check: usize = 0;
    while (done < dst.len) {
        // Re-check host headroom every piece as anonymous pages fault in (MemAvailable tracks anonymous RAM).
        if (done >= next_check) {
            if (!hasRoomFloor(hooks.avail_fn(), remaining.*, min_headroom_bytes)) return error.InsufficientHostMemory;
            next_check = done + hooks.piece_bytes;
        }
        const chunk = @min(hooks.chunk_bytes, dst.len - done);
        var got: usize = 0;
        while (got < chunk) {
            const rc = std.os.linux.pread(fd, dst[done + got ..].ptr, chunk - got, @intCast(file_off + done + got));
            switch (std.posix.errno(rc)) {
                .SUCCESS => {
                    if (rc == 0) return error.UnexpectedEof;
                    got += rc;
                },
                .INTR => continue,
                else => return error.ReadFailed,
            }
        }
        dropFileCache(fd, file_off + done, chunk);
        done += chunk;
        remaining.* -|= chunk;
    }
}

fn dropFileCache(fd: std.posix.fd_t, off: usize, len: usize) void {
    if (builtin.os.tag != .linux or len == 0) return;
    _ = std.os.linux.fadvise(fd, @intCast(off), @intCast(len), std.os.linux.POSIX_FADV.DONTNEED);
}

fn adviseAnon(base_addr: usize, len: usize) void {
    if (builtin.os.tag != .linux or len == 0) return;
    const p: [*]align(std.heap.page_size_min) u8 = @ptrFromInt(base_addr);
    std.posix.madvise(p, len, std.posix.MADV.HUGEPAGE) catch {};
    std.posix.madvise(p, len, std.posix.MADV.DONTFORK) catch {};
    // Best-effort MLOCK_ONFAULT (flag 0x01) to keep pages unswappable if RLIMIT_MEMLOCK permits.
    if (builtin.cpu.arch == .x86_64) {
        _ = std.os.linux.syscall3(.mlock2, base_addr, len, 1);
    }
}

fn freezeHugepages(base_addr: usize, len: usize) void {
    if (builtin.os.tag != .linux or len == 0) return;
    const p: [*]align(std.heap.page_size_min) u8 = @ptrFromInt(base_addr);
    std.posix.madvise(p, len, std.posix.MADV.NOHUGEPAGE) catch {};
}

fn locateInFiles(files: []const core.safetensors.File, slice: []const u8) ?struct { file: usize, off: usize } {
    const p = @intFromPtr(slice.ptr);
    for (files, 0..) |f, i| {
        const base = @intFromPtr(f.map.memory.ptr);
        if (p >= base and p + slice.len <= base + f.map.memory.len) return .{ .file = i, .off = p - base };
    }
    return null;
}

/// Resolves `slice`'s GPU address across `pins`, verifying contiguous GPU VA if a shard crosses a 1 GiB piece cut.
pub fn deviceAddrOf(pins: []const hip.HostPin, slice: []const u8) ?u64 {
    if (slice.len == 0) return null;
    const start = @intFromPtr(slice.ptr);
    const end = start + slice.len;
    var cur = start;
    var expected_dev: ?u64 = null;
    var first_dev: u64 = 0;
    while (cur < end) {
        var matched = false;
        for (pins) |pin| {
            const p0 = @intFromPtr(pin.ptr);
            const p1 = p0 + pin.len;
            if (cur >= p0 and cur < p1) {
                const dev = pin.dev + (cur - p0);
                if (expected_dev) |want| {
                    if (dev != want) return null;
                } else {
                    first_dev = dev;
                }
                const step = @min(end, p1) - cur;
                cur += step;
                expected_dev = dev + step;
                matched = true;
                break;
            }
        }
        if (!matched) return null;
    }
    return first_dev;
}

/// Host memory above headroom excluding page cache; 0 when `/proc/meminfo` is unreadable.
pub fn hostFree() usize {
    return (linuxMeminfo("MemFree:") orelse return 0) -| headroom_bytes;
}

/// Fails closed when `avail` is unknown, so an unreadable `/proc/meminfo` falls back to PlePipe.
pub fn hasRoomFrom(avail: ?usize, need_bytes: usize) bool {
    return hasRoomFloor(avail, need_bytes, headroom_bytes);
}
fn hasRoomFloor(avail: ?usize, need_bytes: usize, floor_bytes: usize) bool {
    return (avail orelse return false) >= need_bytes +| floor_bytes;
}

fn linuxMemAvailable() ?usize {
    return linuxMeminfo("MemAvailable:");
}

fn linuxMeminfo(key: []const u8) ?usize {
    if (builtin.os.tag != .linux) return null;
    const fd = std.posix.openat(std.posix.AT.FDCWD, "/proc/meminfo", .{ .ACCMODE = .RDONLY }, 0) catch return null;
    defer _ = std.c.close(fd);
    var buf: [4096]u8 = undefined;
    const n = std.posix.read(fd, &buf) catch return null;
    return parseMeminfo(buf[0..n], key);
}

pub fn parseMemAvailable(text: []const u8) ?usize {
    return parseMeminfo(text, "MemAvailable:");
}

/// The bytes of `/proc/meminfo`'s `key` line (its name with the colon).
pub fn parseMeminfo(text: []const u8, key: []const u8) ?usize {
    var it = std.mem.splitScalar(u8, text, '\n');
    while (it.next()) |line| {
        if (!std.mem.startsWith(u8, line, key)) continue;
        var fields = std.mem.tokenizeAny(u8, line[key.len..], " \t");
        const num = fields.next() orelse return null;
        const kib = std.fmt.parseInt(usize, num, 10) catch return null;
        return std.math.mul(usize, kib, 1024) catch null;
    }
    return null;
}

test "parseMemAvailable and hasRoomFrom fail closed when meminfo is missing or tight" {
    const sample =
        \\MemTotal:       31432620 kB
        \\MemFree:         7732508 kB
        \\MemAvailable:   26867168 kB
        \\Cached:         18280076 kB
    ;
    try std.testing.expectEqual(@as(?usize, 26867168 * 1024), parseMemAvailable(sample));
    try std.testing.expectEqual(@as(?usize, null), parseMemAvailable("MemTotal: 100 kB\n"));
    try std.testing.expectEqual(@as(?usize, 7732508 * 1024), parseMeminfo(sample, "MemFree:"));
    try std.testing.expect(!hasRoomFrom(null, 0));
    try std.testing.expect(!hasRoomFrom(headroom_bytes - 1, 0));
    try std.testing.expect(hasRoomFrom(headroom_bytes, 0));
    try std.testing.expect(hasRoomFrom(headroom_bytes + 4096, 4096));
    try std.testing.expect(!hasRoomFrom(headroom_bytes + 4095, 4096));
}

test "validRows rejects zero dims, zero narrow with wide, bad extra, and mismatched shard sizes" {
    var w: [256]u8 align(4) = @splat(0);
    var sc: [16]u8 align(2) = @splat(0);
    const shards = [_]tables.Shard{.{ .words = &w, .scales = &sc, .biases = &.{} }};
    const starts = [_]usize{ 0, 2 };
    const good: tables.Rows = .{ .shards = &shards, .starts = &starts, .wide = 2, .narrow = 2, .extra = 1, .dims = 128, .bits = 8, .group = 32, .sym = true };
    try std.testing.expect(validRows(&good));
    var bad = good;
    bad.narrow = 0;
    try std.testing.expect(!validRows(&bad));
    bad = good;
    bad.extra = 2;
    try std.testing.expect(!validRows(&bad));
    bad = good;
    bad.dims = 0;
    try std.testing.expect(!validRows(&bad));
    bad = good;
    bad.wide = 0;
    bad.narrow = 0;
    bad.extra = 0;
    try std.testing.expect(validRows(&bad));
}

test "deviceAddrOf resolves single-piece and VA-contiguous multi-piece slices and rejects gaps" {
    var backing: [128]u8 = undefined;
    const base = @intFromPtr(&backing);
    const contig = [_]hip.HostPin{
        .{ .r = undefined, .ptr = &backing[0], .len = 64, .dev = base },
        .{ .r = undefined, .ptr = &backing[64], .len = 64, .dev = base + 64 },
    };
    try std.testing.expectEqual(@as(?u64, base + 48), deviceAddrOf(&contig, backing[48..96]));
    const broken = [_]hip.HostPin{
        .{ .r = undefined, .ptr = &backing[0], .len = 64, .dev = base },
        .{ .r = undefined, .ptr = &backing[64], .len = 64, .dev = base + 4096 },
    };
    try std.testing.expectEqual(@as(?u64, base + 8), deviceAddrOf(&broken, backing[8..64]));
    try std.testing.expectEqual(@as(?u64, null), deviceAddrOf(&broken, backing[48..96]));
}

test "initChecked unmaps anonymous THP mapping on mid-stream and mid-registration failure" {
    if (builtin.os.tag != .linux) return error.SkipZigTest;
    const t = std.testing;
    const a = t.allocator;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    // Synthetic safetensors: 256 rows * 128 B words + 256 * 8 B scales (header padded to 8 B).
    const hdr = "{\"w\":{\"dtype\":\"I8\",\"shape\":[256,128],\"data_offsets\":[0,32768]},\"s\":{\"dtype\":\"F16\",\"shape\":[256,4],\"data_offsets\":[32768,34816]}}        ";
    comptime std.debug.assert((8 + hdr.len) % 8 == 0);
    const file_bytes = try a.alloc(u8, 8 + hdr.len + 34816);
    defer a.free(file_bytes);
    std.mem.writeInt(u64, file_bytes[0..8], hdr.len, .little);
    @memcpy(file_bytes[8..][0..hdr.len], hdr);
    @memset(file_bytes[8 + hdr.len ..], 1);
    try tmp.dir.writeFile(t.io, .{ .sub_path = "q8.safetensors", .data = file_bytes });
    const dir = try tmp.dir.realPathFileAlloc(t.io, ".", a);
    defer a.free(dir);
    var ck: core.checkpoint.Checkpoint = .{ .gpa = a, .io = t.io };
    defer ck.close();
    try ck.add(dir, "q8.safetensors");
    const wt = try ck.get("w");
    const sc = try ck.get("s");
    const shards = [_]tables.Shard{.{ .words = wt.bytes, .scales = sc.bytes, .biases = &.{} }};
    const starts = [_]usize{ 0, 256 };
    const rows: tables.Rows = .{ .shards = &shards, .starts = &starts, .wide = 256, .narrow = 256, .extra = 1, .dims = 128, .bits = 8, .group = 32, .sym = true };
    try t.expect(validRows(&rows));

    const State = struct {
        var avail_calls: usize = 0;
        var fail_on_call: usize = 0;
        var unmaps: usize = 0;
        var reg_calls: usize = 0;
        var unreg_calls: usize = 0;
        fn reset(fail: usize) void {
            avail_calls = 0;
            fail_on_call = fail;
            unmaps = 0;
            reg_calls = 0;
            unreg_calls = 0;
        }
        fn avail() ?usize {
            avail_calls += 1;
            return if (avail_calls == fail_on_call) min_headroom_bytes - 1 else headroom_bytes + (64 << 20);
        }
        fn unmap(m: []align(std.heap.page_size_min) u8) void {
            unmaps += 1;
            std.posix.munmap(m);
        }
        fn reg(_: ?*anyopaque, _: usize, _: c_uint) callconv(.c) hip.abi.Result {
            reg_calls += 1;
            return if (reg_calls >= 2) 2 else 0;
        }
        fn unreg(_: ?*anyopaque) callconv(.c) hip.abi.Result {
            unreg_calls += 1;
            return 0;
        }
        fn devPtr(out: *hip.abi.DevicePtr, host: ?*anyopaque, _: c_uint) callconv(.c) hip.abi.Result {
            out.* = host;
            return 0;
        }
    };
    var rt: hip.Runtime = undefined;
    rt.api.hipHostRegister = State.reg;
    rt.api.hipHostUnregister = State.unreg;
    rt.api.hipHostGetDevicePointer = State.devPtr;
    const h1: Hooks = .{ .avail_fn = State.avail, .piece_bytes = 16384, .chunk_bytes = 8192, .unmap_fn = State.unmap };

    State.reset(3);
    try t.expectError(error.InsufficientHostMemory, initChecked(a, &rt, &ck, &rows, h1));
    try t.expectEqual(@as(usize, 1), State.unmaps);

    State.reset(6);
    try t.expectError(error.InsufficientHostMemory, initChecked(a, &rt, &ck, &rows, h1));
    try t.expectEqual(@as(usize, 1), State.reg_calls);
    try t.expectEqual(@as(usize, 1), State.unreg_calls);
    try t.expectEqual(@as(usize, 1), State.unmaps);

    State.reset(999);
    try t.expectError(error.HipFailed, initChecked(a, &rt, &ck, &rows, h1));
    try t.expectEqual(@as(usize, 2), State.reg_calls);
    try t.expectEqual(@as(usize, 1), State.unreg_calls);
    try t.expectEqual(@as(usize, 1), State.unmaps);
}
