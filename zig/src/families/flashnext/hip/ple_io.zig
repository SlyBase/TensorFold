//! HIP n-gram row I/O: mmap, pread or O_DIRECT through core.block_cache, with table-order dedup over the parked pool.
const std = @import("std");
const builtin = @import("builtin");
const core = @import("core");
const pool = @import("../host_pool.zig");

/// mmap reads the mapping, pread the file through the page cache, direct past it into the shared block cache.
pub const Mode = enum { mmap, pread, direct };
/// Load-time I/O policy from `--policy ple_io=auto|mmap|pread|direct` (resolved once at engine open).
pub const IoPolicy = enum { auto, mmap, pread, direct };

/// One shard's file indices and byte offsets, for pread and direct reads (planes may span safetensors shards).
pub const FileShard = struct {
    w_file: usize,
    s_file: usize,
    b_file: usize,
    words_at: u64,
    scales_at: u64,
    biases_at: u64,
};

/// File-backed n-gram reader state (empty for mmap); borrows checkpoint handles for pread, owns BlockCache for direct.
pub const Store = struct {
    mode: Mode = .mmap,
    io: std.Io = undefined,
    files: []std.Io.File = &.{},
    shards: []FileShard = &.{},
    cache: ?*core.block_cache.BlockCache = null,

    /// Resolves `io_policy` at load (`auto` uses `mmap` and prefetches tail n-gram shards into free host RAM).
    pub fn init(
        a: std.mem.Allocator,
        gpa: std.mem.Allocator,
        ck: *const core.checkpoint.Checkpoint,
        io: std.Io,
        shards: anytype,
        io_policy: IoPolicy,
    ) !Store {
        const mode: Mode = switch (io_policy) {
            .auto, .mmap => .mmap,
            .pread => .pread,
            .direct => .direct,
        };
        if (mode == .mmap or ck.files.items.len == 0) return .{ .mode = .mmap, .io = io };
        const mib = try @import("sys").environment.read(usize, "TF_FLASHNEXT_PLE_CACHE_MIB", 1024);
        return initFiles(a, gpa, ck.files.items, io, shards, mode, mib);
    }

    pub fn initFiles(
        a: std.mem.Allocator,
        gpa: std.mem.Allocator,
        ck_files: []const core.safetensors.File,
        io: std.Io,
        shards: anytype,
        mode: Mode,
        cache_mib: usize,
    ) !Store {
        if (mode == .mmap) return .{ .mode = .mmap, .io = io };
        const used_idx = try gpa.alloc(?usize, ck_files.len);
        defer gpa.free(used_idx);
        @memset(used_idx, null);
        var handles: std.ArrayList(std.Io.File) = .empty;
        defer handles.deinit(gpa);
        var paths: std.ArrayList([:0]const u8) = .empty;
        defer {
            for (paths.items) |p| gpa.free(p);
            paths.deinit(gpa);
        }
        var sizes: std.ArrayList(u64) = .empty;
        defer sizes.deinit(gpa);
        const locs = try a.alloc(FileShard, shards.len);
        const Map = struct {
            fn fileIdx(
                alloc: std.mem.Allocator,
                files: []const core.safetensors.File,
                used: []?usize,
                h: *std.ArrayList(std.Io.File),
                p: *std.ArrayList([:0]const u8),
                sz: *std.ArrayList(u64),
                m: Mode,
                fi: usize,
            ) !usize {
                if (used[fi]) |idx| return idx;
                const idx = h.items.len;
                used[fi] = idx;
                try h.append(alloc, files[fi].file);
                if (m == .direct) {
                    try p.append(alloc, try alloc.dupeSentinel(u8, files[fi].path, 0));
                    try sz.append(alloc, files[fi].map.memory.len);
                }
                return idx;
            }
        };
        for (shards, locs) |s, *loc| {
            const wi = locate(ck_files, s.words) orelse return error.UnexpectedNgramTable;
            const wf = try Map.fileIdx(gpa, ck_files, used_idx, &handles, &paths, &sizes, mode, wi.file);
            var sf: usize = wf;
            var bf: usize = wf;
            var scales_at: u64 = 0;
            var biases_at: u64 = 0;
            if (s.scales.len > 0) {
                const si = locate(ck_files, s.scales) orelse return error.UnexpectedNgramTable;
                sf = try Map.fileIdx(gpa, ck_files, used_idx, &handles, &paths, &sizes, mode, si.file);
                scales_at = si.off;
            }
            if (s.biases.len > 0) {
                const bi = locate(ck_files, s.biases) orelse return error.UnexpectedNgramTable;
                bf = try Map.fileIdx(gpa, ck_files, used_idx, &handles, &paths, &sizes, mode, bi.file);
                biases_at = bi.off;
            }
            loc.* = .{
                .w_file = wf,
                .s_file = sf,
                .b_file = bf,
                .words_at = wi.off,
                .scales_at = scales_at,
                .biases_at = biases_at,
            };
        }
        const kept_files = try a.dupe(std.Io.File, handles.items);
        var cache: ?*core.block_cache.BlockCache = null;
        if (mode == .direct) {
            cache = try core.block_cache.BlockCache.create(gpa, paths.items, sizes.items, cache_mib);
            std.debug.print("n-gram table: HIP direct reads through a {d} MiB block cache\n", .{cache_mib});
        } else {
            std.debug.print("n-gram table: HIP pread reads\n", .{});
        }
        return .{ .mode = mode, .io = io, .files = kept_files, .shards = locs, .cache = cache };
    }

    pub fn deinit(s: *Store) void {
        if (s.cache) |c| c.destroy();
        s.* = .{};
    }

    pub fn read(s: *const Store, shard: usize, row: usize, wb: usize, sb: usize, bb: usize, w_out: []u8, s_out: []u8, b_out: []u8) !void {
        const loc = s.shards[shard];
        const w_at = loc.words_at + @as(u64, row) * wb;
        if (s.cache) |c| {
            try c.read(loc.w_file, w_at, w_out);
            if (sb > 0) try c.read(loc.s_file, loc.scales_at + @as(u64, row) * sb, s_out);
            if (bb > 0) try c.read(loc.b_file, loc.biases_at + @as(u64, row) * bb, b_out);
            return;
        }
        if (try s.files[loc.w_file].readPositionalAll(s.io, w_out, w_at) != w_out.len) return error.PleShortRead;
        if (sb > 0) {
            if (try s.files[loc.s_file].readPositionalAll(s.io, s_out, loc.scales_at + @as(u64, row) * sb) != s_out.len)
                return error.PleShortRead;
        }
        if (bb > 0) {
            if (try s.files[loc.b_file].readPositionalAll(s.io, b_out, loc.biases_at + @as(u64, row) * bb) != b_out.len)
                return error.PleShortRead;
        }
    }
};

fn locate(files: []const core.safetensors.File, slice: []const u8) ?struct { file: usize, off: u64 } {
    if (slice.len == 0) return null;
    const p = @intFromPtr(slice.ptr);
    for (files, 0..) |f, i| {
        const base = @intFromPtr(f.map.memory.ptr);
        if (p >= base and p + slice.len <= base + f.map.memory.len) return .{ .file = i, .off = p - base };
    }
    return null;
}

/// Deduplicated, table-order parallel gather for file-backed modes (pread / direct): each distinct row read once.
pub fn gatherDistinct(
    rows: anytype,
    store: *const Store,
    p_opt: ?*pool.Pool,
    scratch_a: std.mem.Allocator,
    ids: []const u32,
    words: []u8,
    scales: []u8,
    biases: []u8,
) !void {
    const wb = rows.wordBytes();
    const sb = rows.tableBytes();
    const bb = rows.biasBytes();
    if (words.len < ids.len * wb or scales.len < ids.len * sb or biases.len < ids.len * bb)
        return error.StagingTooSmall;
    if (ids.len == 0) return;
    // small decode gathers (e.g. 16..64 rows) avoid heap allocation on the stack
    var stack_order: [256]u32 = undefined;
    var stack_heads: [256]u32 = undefined;
    const order = if (ids.len <= stack_order.len) stack_order[0..ids.len] else try scratch_a.alloc(u32, ids.len);
    defer if (ids.len > stack_order.len) scratch_a.free(order);
    const heads = if (ids.len <= stack_heads.len) stack_heads[0..ids.len] else try scratch_a.alloc(u32, ids.len);
    defer if (ids.len > stack_heads.len) scratch_a.free(heads);
    for (order, 0..) |*v, i| v.* = @intCast(i);
    const Sort = struct {
        fn less(keys: []const u32, a: u32, b: u32) bool {
            return keys[a] < keys[b] or (keys[a] == keys[b] and a < b);
        }
    };
    std.sort.pdq(u32, order, ids, Sort.less);
    var count: usize = 0;
    for (order, 0..) |idx, i| {
        if (i == 0 or ids[idx] != ids[order[i - 1]]) {
            heads[count] = idx;
            count += 1;
        }
    }
    const Context = struct {
        r: @TypeOf(rows),
        s: *const Store,
        ids: []const u32,
        heads: []const u32,
        words: []u8,
        scales: []u8,
        biases: []u8,
        per: usize,

        fn part(ctx: *const anyopaque, i: usize) anyerror!void {
            const self: *const @This() = @ptrCast(@alignCast(ctx));
            const lo = @min(self.heads.len, i * self.per);
            const hi = @min(self.heads.len, lo + self.per);
            const wb_ = self.r.wordBytes();
            const sb_ = self.r.tableBytes();
            const bb_ = self.r.biasBytes();
            for (self.heads[lo..hi]) |idx| {
                const at = try self.r.locate(self.ids[idx]);
                try self.s.read(
                    at.shard,
                    at.row,
                    wb_,
                    sb_,
                    bb_,
                    self.words[@as(usize, idx) * wb_ ..][0..wb_],
                    self.scales[@as(usize, idx) * sb_ ..][0..sb_],
                    self.biases[@as(usize, idx) * bb_ ..][0..bb_],
                );
            }
        }
    };
    const parts = if (p_opt == null) 1 else @max(1, @min(pool.max_parts, (count + 3) / 4));
    const ctx: Context = .{
        .r = rows,
        .s = store,
        .ids = ids,
        .heads = heads[0..count],
        .words = words,
        .scales = scales,
        .biases = biases,
        .per = (count + parts - 1) / parts,
    };
    if (p_opt) |p| {
        if (parts > 1) try p.run(parts, .{ .ctx = &ctx, .run = Context.part }) else try Context.part(&ctx, 0);
    } else try Context.part(&ctx, 0);
    var first: usize = 0;
    for (order, 0..) |idx, i| {
        if (i == 0 or ids[idx] != ids[order[i - 1]]) {
            first = idx;
        } else {
            @memcpy(words[@as(usize, idx) * wb ..][0..wb], words[first * wb ..][0..wb]);
            if (sb > 0) @memcpy(scales[@as(usize, idx) * sb ..][0..sb], scales[first * sb ..][0..sb]);
            if (bb > 0) @memcpy(biases[@as(usize, idx) * bb ..][0..bb], biases[first * bb ..][0..bb]);
        }
    }
}

test "HIP PLE I/O: direct and pread deduplicated gathers match mapped bytes across shards and duplicates" {
    const t = std.testing;
    const a = t.allocator;
    const tables = @import("tables.zig");
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    // Build a synthetic safetensors file with 2 shards of 128 rows (dims=128, 4-bit, group=32 -> wb=64, tb=8)
    const n_rows = 128;
    const wb = 64;
    const tb = 8;
    const shard_bytes = n_rows * (wb + tb + tb);
    const total_data = 2 * shard_bytes;
    const hdr =
        \\{"s0.weight":{"dtype":"U32","shape":[128,16],"data_offsets":[0,8192]},
        \\"s0.scales":{"dtype":"BF16","shape":[128,4],"data_offsets":[8192,9216]},
        \\"s0.biases":{"dtype":"BF16","shape":[128,4],"data_offsets":[9216,10240]},
        \\"s1.weight":{"dtype":"U32","shape":[128,16],"data_offsets":[10240,18432]},
        \\"s1.scales":{"dtype":"BF16","shape":[128,4],"data_offsets":[18432,19456]},
        \\"s1.biases":{"dtype":"BF16","shape":[128,4],"data_offsets":[19456,20480]}}
    ;
    const file_bytes = try a.alloc(u8, 8 + hdr.len + total_data);
    defer a.free(file_bytes);
    std.mem.writeInt(u64, file_bytes[0..8], hdr.len, .little);
    @memcpy(file_bytes[8..][0..hdr.len], hdr);
    for (file_bytes[8 + hdr.len ..], 0..) |*b, i| b.* = @truncate(i *% 131 +% 7);
    try tmp.dir.writeFile(t.io, .{ .sub_path = "ple.safetensors", .data = file_bytes });
    const dir = try tmp.dir.realPathFileAlloc(t.io, ".", a);
    defer a.free(dir);
    const path = try std.fs.path.join(a, &.{ dir, "ple.safetensors" });
    defer a.free(path);
    var st_file = try core.safetensors.File.open(a, t.io, path);
    defer st_file.close(t.io);
    const shards = [_]tables.Shard{
        .{ .words = st_file.get("s0.weight").?.bytes, .scales = st_file.get("s0.scales").?.bytes, .biases = st_file.get("s0.biases").?.bytes },
        .{ .words = st_file.get("s1.weight").?.bytes, .scales = st_file.get("s1.scales").?.bytes, .biases = st_file.get("s1.biases").?.bytes },
    };
    const starts = [_]usize{ 0, n_rows, 2 * n_rows };
    const split = tables.Rows.split(&starts);
    const rows: tables.Rows = .{ .shards = &shards, .starts = &starts, .wide = split.wide, .narrow = split.narrow, .extra = split.extra, .dims = 128, .bits = 4, .group = 32 };
    var ids: [512]u32 = undefined;
    for (&ids, 0..) |*id, i| id.* = @intCast((i * 17) % (2 * n_rows)); // lots of duplicates across both shards
    const want_w = try a.alloc(u8, ids.len * wb);
    defer a.free(want_w);
    const want_s = try a.alloc(u8, ids.len * tb);
    defer a.free(want_s);
    const want_b = try a.alloc(u8, ids.len * tb);
    defer a.free(want_b);
    var w_mmap: tables.Workers = .{};
    try rows.gather(&w_mmap, &ids, want_w, want_s, want_b);

    const p = try pool.Pool.create(a, t.io);
    defer p.destroy();
    const got_w = try a.alloc(u8, ids.len * wb);
    defer a.free(got_w);
    const got_s = try a.alloc(u8, ids.len * tb);
    defer a.free(got_s);
    const got_b = try a.alloc(u8, ids.len * tb);
    defer a.free(got_b);
    for ([_]Mode{ .pread, .direct }) |mode| {
        var arena: std.heap.ArenaAllocator = .init(a);
        defer arena.deinit();
        var store = try Store.initFiles(arena.allocator(), a, &.{st_file}, t.io, &shards, mode, 1);
        defer store.deinit();
        @memset(got_w, 0);
        @memset(got_s, 0);
        @memset(got_b, 0);
        try gatherDistinct(&rows, &store, p, a, &ids, got_w, got_s, got_b);
        try t.expectEqualSlices(u8, want_w, got_w);
        try t.expectEqualSlices(u8, want_s, got_s);
        try t.expectEqualSlices(u8, want_b, got_b);
        if (mode == .direct) {
            try t.expect(store.cache != null);
            try t.expect(store.cache.?.misses.load(.monotonic) > 0);
            try t.expect(store.cache.?.hits.load(.monotonic) > 0);
        }
    }
}
