//! Tiered sparse KV storage: device recent ring + hot cache, mapped host LRU, and coalesced/prefetched io_uring NVMe.
const std = @import("std");
const hip = @import("hip");
const io_mod = @import("kv_tier_io.zig");

pub const Lru = io_mod.Lru;
pub const BlockFile = io_mod.BlockFile;
const none_slot = io_mod.none_slot;

/// Minimum host LRU slots needed per single row's sparse pick (512 blocks + 1 tail + 1 slack).
pub const min_host_slots_per_row: usize = 514;
/// Maximum rows per prefill sub-slice in tiered mode (caps compact_k/v scratch to ~67 MiB).
pub const max_tier_slice_rows: usize = 16;
/// Maximum misses a single `tf_fn_kv_resolve` launch can emit (`max_tier_slice_rows * 513`).
pub const max_misses_per_launch: usize = max_tier_slice_rows * 513;
pub const max_picked_per_row: usize = io_mod.max_batch_reqs;

/// Per-layer host callback context kept at a stable address for HIP split-graph replay.
pub const LayerCut = struct {
    tier: *StreamTier,
    layer: usize,
};

pub const Options = struct {
    tier: hip.Policy.KvTier,
    sparse_layers: usize,
    kv_heads: usize,
    head_dim: usize,
    ratio: usize,
    act_bytes: usize,
    cap: usize,
    window_tokens: usize,
    hot_blocks: usize,
    host_mib: usize,
    dir: []const u8,
    corrupt_block: i32 = -1,
};

/// One stream's tiered sparse KV state across all sparse layers, with predictive async NVMe prefetching.
pub const StreamTier = struct {
    gpa: std.mem.Allocator,
    d: *const hip.Runtime,
    tier: hip.Policy.KvTier,
    sparse_layers: usize,
    ratio: usize,
    block_bytes: usize,
    max_blocks: usize,
    recent_slots: usize,
    hot_blocks: usize,
    dev_slots: usize,
    host_slots: usize,
    corrupt_block: i32,
    dev_blocks: hip.DeviceBuffer,
    host_blocks: hip.HostBuffer,
    host_blocks_dev: u64,
    table_buf: hip.HostBuffer,
    table_dev: u64,
    dev_miss_list: hip.DeviceBuffer,
    dev_miss_count: hip.DeviceBuffer,
    dev_picked: hip.DeviceBuffer,
    dev_picked_cnt: hip.DeviceBuffer,
    miss_host: []i32,
    picked_host: []i32,
    prev_picked: []i32,
    prev_picked_cnt: []usize,
    batch_blocks: []usize,
    batch_slots: []u32,
    batch_dsts: [][]u8,
    prefetch_blocks: []usize,
    prefetch_slots: []u32,
    prefetch_dsts: [][]u8,
    prefetch_layer: ?usize = null,
    prefetch_n: usize = 0,
    evicted_hi: usize = 0,
    in_window: bool = true,
    recent_owner: []i32,
    host_lru: Lru,
    file: ?BlockFile = null,
    cuts: []LayerCut,
    evictions: u64 = 0,
    nvme_fills: u64 = 0,
    stat_hits: u64 = 0,
    stat_predicted: u64 = 0,
    stat_misses: u64 = 0,
    stat_decode_calls: u64 = 0,
    stat_stall_ns: u64 = 0,
    stat_pwait_ns: u64 = 0,
    stat_miss_io_ns: u64 = 0,
    stat_prefill_misses: u64 = 0,
    lru_evicted: u64 = 0,

    pub fn blockBytesOf(kv_heads: usize, ratio: usize, head_dim: usize, act_bytes: usize) usize {
        return 2 * kv_heads * ratio * head_dim * act_bytes;
    }

    pub fn recentSlotsOf(window_tokens: usize, ratio: usize) usize {
        return @max(window_tokens / ratio, 4) + 4;
    }

    pub fn hostSlotsOf(tier: hip.Policy.KvTier, sparse_layers: usize, max_blocks: usize, block_bytes: usize, host_mib: usize) usize {
        const all = @max(sparse_layers * max_blocks, min_host_slots_per_row);
        if (tier == .host) return all;
        const auto_bytes: usize = 256 << 20;
        const want_bytes: usize = if (host_mib > 0) host_mib << 20 else auto_bytes;
        const from_budget = want_bytes / block_bytes;
        return @min(all, @max(from_budget, min_host_slots_per_row));
    }

    pub fn deviceBytesOf(o: Options) usize {
        const bb = blockBytesOf(o.kv_heads, o.ratio, o.head_dim, o.act_bytes);
        const ds = recentSlotsOf(o.window_tokens, o.ratio) + o.hot_blocks;
        return o.sparse_layers * ds * bb + 2 * (max_misses_per_launch * 4 + 4);
    }

    pub fn init(gpa: std.mem.Allocator, d: *const hip.Runtime, o: Options) !*StreamTier {
        const bb = blockBytesOf(o.kv_heads, o.ratio, o.head_dim, o.act_bytes);
        const max_blocks = o.cap / o.ratio + 2;
        const recent_slots = recentSlotsOf(o.window_tokens, o.ratio);
        const dev_slots = recent_slots + o.hot_blocks;
        const host_slots = hostSlotsOf(o.tier, o.sparse_layers, max_blocks, bb, o.host_mib);

        const t = try gpa.create(StreamTier);
        errdefer gpa.destroy(t);

        var dev_blocks = try hip.DeviceBuffer.alloc(d, @max(o.sparse_layers * dev_slots * bb, 4));
        errdefer dev_blocks.free();
        try dev_blocks.fill8(0);

        var host_blocks = try hip.HostBuffer.allocMapped(d, host_slots * bb);
        errdefer host_blocks.free();
        @memset(host_blocks.bytes, 0);
        const host_blocks_dev = try host_blocks.device();

        var table_buf = try hip.HostBuffer.allocMapped(d, @max(o.sparse_layers * max_blocks * 4, 4));
        errdefer table_buf.free();
        const table_dev = try table_buf.device();

        var dev_miss_list = try hip.DeviceBuffer.alloc(d, max_misses_per_launch * 4);
        errdefer dev_miss_list.free();
        var dev_miss_count = try hip.DeviceBuffer.alloc(d, 4);
        errdefer dev_miss_count.free();
        var dev_picked = try hip.DeviceBuffer.alloc(d, max_misses_per_launch * 4);
        errdefer dev_picked.free();
        var dev_picked_cnt = try hip.DeviceBuffer.alloc(d, 4);
        errdefer dev_picked_cnt.free();
        try dev_miss_count.fill8(0);
        try dev_picked_cnt.fill8(0);

        const miss_host = try gpa.alloc(i32, max_misses_per_launch);
        errdefer gpa.free(miss_host);
        const picked_host = try gpa.alloc(i32, max_misses_per_launch);
        errdefer gpa.free(picked_host);
        const prev_picked = try gpa.alloc(i32, @max(o.sparse_layers * max_picked_per_row, 1));
        errdefer gpa.free(prev_picked);
        const prev_picked_cnt = try gpa.alloc(usize, @max(o.sparse_layers, 1));
        errdefer gpa.free(prev_picked_cnt);
        const batch_blocks = try gpa.alloc(usize, max_misses_per_launch);
        errdefer gpa.free(batch_blocks);
        const batch_slots = try gpa.alloc(u32, max_misses_per_launch);
        errdefer gpa.free(batch_slots);
        const batch_dsts = try gpa.alloc([]u8, max_misses_per_launch);
        errdefer gpa.free(batch_dsts);
        const prefetch_blocks = try gpa.alloc(usize, max_picked_per_row);
        errdefer gpa.free(prefetch_blocks);
        const prefetch_slots = try gpa.alloc(u32, max_picked_per_row);
        errdefer gpa.free(prefetch_slots);
        const prefetch_dsts = try gpa.alloc([]u8, max_picked_per_row);
        errdefer gpa.free(prefetch_dsts);
        const recent_owner = try gpa.alloc(i32, recent_slots);
        errdefer gpa.free(recent_owner);
        var host_lru = try Lru.init(gpa, host_slots);
        errdefer host_lru.deinit(gpa);
        var file: ?BlockFile = if (o.tier == .nvme) try BlockFile.init(gpa, o.dir, bb, max_blocks) else null;
        errdefer if (file) |*f| f.deinit(gpa);
        const cuts = try gpa.alloc(LayerCut, o.sparse_layers);
        errdefer gpa.free(cuts);

        t.* = .{
            .gpa = gpa,
            .d = d,
            .tier = o.tier,
            .sparse_layers = o.sparse_layers,
            .ratio = o.ratio,
            .block_bytes = bb,
            .max_blocks = max_blocks,
            .recent_slots = recent_slots,
            .hot_blocks = o.hot_blocks,
            .dev_slots = dev_slots,
            .host_slots = host_slots,
            .corrupt_block = o.corrupt_block,
            .dev_blocks = dev_blocks,
            .host_blocks = host_blocks,
            .host_blocks_dev = host_blocks_dev,
            .table_buf = table_buf,
            .table_dev = table_dev,
            .dev_miss_list = dev_miss_list,
            .dev_miss_count = dev_miss_count,
            .dev_picked = dev_picked,
            .dev_picked_cnt = dev_picked_cnt,
            .miss_host = miss_host,
            .picked_host = picked_host,
            .prev_picked = prev_picked,
            .prev_picked_cnt = prev_picked_cnt,
            .batch_blocks = batch_blocks,
            .batch_slots = batch_slots,
            .batch_dsts = batch_dsts,
            .prefetch_blocks = prefetch_blocks,
            .prefetch_slots = prefetch_slots,
            .prefetch_dsts = prefetch_dsts,
            .recent_owner = recent_owner,
            .host_lru = host_lru,
            .file = file,
            .cuts = cuts,
        };
        for (cuts, 0..) |*c, i| c.* = .{ .tier = t, .layer = i };
        try t.reset();
        return t;
    }

    pub fn deinit(t: *StreamTier) void {
        if (t.prefetch_layer != null) t.finishPrefetch() catch {};
        if (t.tier == .nvme and (t.nvme_fills > 0 or t.evictions > 0 or t.stat_decode_calls > 0)) {
            const reads = if (t.file) |f| f.reads else 0;
            const writes = if (t.file) |f| f.writes else 0;
            const ops = if (t.file) |f| f.coalesced_ops else 0;
            const cbytes = if (t.file) |f| f.coalesced_bytes else 0;
            const steps: f64 = @max(1.0, @as(f64, @floatFromInt(t.stat_decode_calls)) / @as(f64, @floatFromInt(@max(t.sparse_layers, 1))));
            std.log.info(
                "tiered kv (nvme): steps={d:.0} hits={d} pred={d} miss={d} pmiss={d} r={d} w={d} ops={d} cbytes={d} stall_us={d:.1} pwait_us={d:.1} mio_us={d:.1}",
                .{ steps, t.stat_hits, t.stat_predicted, t.stat_misses, t.stat_prefill_misses, reads, writes, ops, cbytes, @as(f64, @floatFromInt(t.stat_stall_ns)) / steps / 1000.0, @as(f64, @floatFromInt(t.stat_pwait_ns)) / steps / 1000.0, @as(f64, @floatFromInt(t.stat_miss_io_ns)) / steps / 1000.0 },
            );
        }
        const gpa = t.gpa;
        gpa.free(t.cuts);
        if (t.file) |*f| f.deinit(gpa);
        t.host_lru.deinit(gpa);
        gpa.free(t.recent_owner);
        gpa.free(t.prefetch_dsts);
        gpa.free(t.prefetch_slots);
        gpa.free(t.prefetch_blocks);
        gpa.free(t.batch_dsts);
        gpa.free(t.batch_slots);
        gpa.free(t.batch_blocks);
        gpa.free(t.prev_picked_cnt);
        gpa.free(t.prev_picked);
        gpa.free(t.picked_host);
        gpa.free(t.miss_host);
        t.dev_picked_cnt.free();
        t.dev_picked.free();
        t.dev_miss_count.free();
        t.dev_miss_list.free();
        t.table_buf.free();
        t.host_blocks.free();
        t.dev_blocks.free();
        gpa.destroy(t);
    }

    pub fn reset(t: *StreamTier) !void {
        if (t.prefetch_layer != null) t.finishPrefetch() catch {};
        @memset(t.table_buf.slice(i32), -1);
        @memset(t.recent_owner, -1);
        @memset(t.prev_picked_cnt, 0);
        t.host_lru.reset();
        if (t.file) |*f| f.reset();
        try t.dev_miss_count.fill8(0);
        try t.dev_picked_cnt.fill8(0);
        t.evicted_hi = 0;
        t.stat_hits = 0;
        t.stat_predicted = 0;
        t.stat_misses = 0;
        t.stat_decode_calls = 0;
        t.stat_stall_ns = 0;
        t.stat_pwait_ns = 0;
        t.stat_miss_io_ns = 0;
        t.stat_prefill_misses = 0;
        t.lru_evicted = 0;
    }

    /// Maximum rows per `resolve + fill + gather` sub-slice so host LRU never self-evicts within a launch.
    pub fn maxSliceRows(t: *const StreamTier) usize {
        if (t.tier == .host) return max_tier_slice_rows;
        return @min(max_tier_slice_rows, @max(1, t.host_slots / min_host_slots_per_row));
    }

    pub fn devLayer(t: *const StreamTier, sparse_layer: usize) u64 {
        return t.dev_blocks.base() + sparse_layer * t.dev_slots * t.block_bytes;
    }

    pub fn tableLayerDev(t: *const StreamTier, sparse_layer: usize) u64 {
        return t.table_dev + sparse_layer * t.max_blocks * 4;
    }

    pub fn tableLayerHost(t: *StreamTier, sparse_layer: usize) []i32 {
        return t.table_buf.slice(i32)[sparse_layer * t.max_blocks ..][0..t.max_blocks];
    }

    pub fn allocHostSlot(t: *StreamTier, sparse_layer: usize, bi: i32) u32 {
        const alloc = t.host_lru.allocSlot(@intCast(sparse_layer), bi);
        if (alloc.evicted_block >= 0) {
            t.lru_evicted += 1;
            const ev_tbl = t.tableLayerHost(alloc.evicted_layer);
            const ev_code: i32 = -@as(i32, @intCast(alloc.slot)) - 2;
            if (ev_tbl[@intCast(alloc.evicted_block)] == ev_code) ev_tbl[@intCast(alloc.evicted_block)] = -1;
        }
        return alloc.slot;
    }

    pub const prepareWrite = @import("kv_tier_evict.zig").prepareWrite;

    /// Submits non-blocking coalesced io_uring reads using step t-1 + preceding layers' step-t selections + read-ahead.
    pub fn startPrefetch(t: *StreamTier, sparse_layer: usize) !void {
        if (t.tier != .nvme) return;
        if (t.prefetch_layer != null) try t.finishPrefetch();
        const file = &(t.file orelse return);
        if (file.fd < 0) return;
        const tbl = t.tableLayerHost(sparse_layer);
        // Cap prefetch to 128 blocks (1 MiB) so NVMe DMA finishes inside the ~450 us inter-QSA compute window.
        const cap_pref = @min(@as(usize, 128), @max(1, t.host_slots / 2));
        const ra: usize = if (t.host_slots >= 65_536) 16 else 1;
        const n_src: usize = 1 + @min(@as(usize, 2), sparse_layer);
        var k: usize = 0;
        for (0..n_src) |src_i| {
            const src_sl = if (src_i == 0) sparse_layer else sparse_layer - src_i;
            const cnt = t.prev_picked_cnt[src_sl];
            if (cnt == 0) continue;
            const prev = t.prev_picked[src_sl * max_picked_per_row ..][0..cnt];
            for (prev) |bi| {
                if (bi < 0 or @as(usize, @intCast(bi)) >= t.max_blocks) continue;
                const b: usize = @intCast(bi);
                const entry = tbl[b];
                if (entry <= -2) {
                    t.host_lru.touch(@intCast(-entry - 2));
                    continue;
                }
                if (entry != -1 or k >= cap_pref) continue;
                const base = (b / ra) * ra;
                const hi = if (ra > 1) @min(base + ra, t.evicted_hi) else b + 1;
                var bb = if (ra > 1) base else b;
                while (bb < hi and k < cap_pref) : (bb += 1) {
                    if (tbl[bb] != -1) continue;
                    var dup = false;
                    for (t.prefetch_blocks[0..k]) |pb| if (pb == bb) {
                        dup = true;
                        break;
                    };
                    if (dup) continue;
                    const hs = t.allocHostSlot(sparse_layer, @intCast(bb));
                    t.prefetch_blocks[k] = bb;
                    t.prefetch_slots[k] = hs;
                    t.prefetch_dsts[k] = t.host_blocks.bytes[hs * t.block_bytes ..][0..t.block_bytes];
                    k += 1;
                }
            }
        }
        if (k == 0) return;
        try file.startBatch(sparse_layer, t.prefetch_blocks[0..k], t.prefetch_dsts[0..k]);
        t.prefetch_layer = sparse_layer;
        t.prefetch_n = k;
    }

    /// Completes any in-flight async prefetch and publishes loaded blocks into `table`.
    pub fn finishPrefetch(t: *StreamTier) !void {
        const sl = t.prefetch_layer orelse return;
        const n = t.prefetch_n;
        t.prefetch_layer = null;
        t.prefetch_n = 0;
        const file = &(t.file orelse return);
        try file.finishBatch();
        const tbl = t.tableLayerHost(sl);
        for (0..n) |i| {
            const b = t.prefetch_blocks[i];
            if (t.corrupt_block >= 0 and @as(i32, @intCast(b)) == t.corrupt_block) {
                corruptBytes(t.prefetch_dsts[i]);
            }
            if (tbl[b] == -1) {
                tbl[b] = -@as(i32, @intCast(t.prefetch_slots[i])) - 2;
                t.nvme_fills += 1;
            }
        }
    }

    pub fn prefetchCutFn(ctx: *anyopaque, _: hip.abi.Stream) anyerror!void {
        const cut: *LayerCut = @ptrCast(@alignCast(ctx));
        return cut.tier.startPrefetch(cut.layer);
    }

    /// Reaps async prefetch, records step t's picks, fetches unpredicted misses, and chains next layer's prefetch.
    pub fn fillMisses(t: *StreamTier, sparse_layer: usize, stream: hip.abi.Stream) !void {
        const pref_here = t.prefetch_layer != null and t.prefetch_layer.? == sparse_layer;
        const pref_n: usize = if (pref_here) t.prefetch_n else 0;
        const t_pw0 = monoNs();
        if (t.prefetch_layer != null) try t.finishPrefetch();
        const pw_ns = monoNs() -| t_pw0;
        try hip.runtime.check(t.d.api.hipStreamSynchronize(stream));
        const t_st0 = monoNs();
        var pcnt: i32 = 0;
        try hip.runtime.check(t.d.api.hipMemcpyDtoH(std.mem.asBytes(&pcnt).ptr, t.dev_picked_cnt.ptr, 4));
        const tbl = t.tableLayerHost(sparse_layer);
        const is_decode = t.in_window and pcnt > 0 and @as(usize, @intCast(pcnt)) <= max_picked_per_row;
        if (pcnt > 0) {
            const pn: usize = @min(@as(usize, @intCast(pcnt)), max_misses_per_launch);
            try hip.runtime.check(t.d.api.hipMemcpyDtoH(std.mem.sliceAsBytes(t.picked_host[0..pn]).ptr, t.dev_picked.ptr, pn * 4));
            try hip.runtime.check(t.d.api.hipMemset(t.dev_picked_cnt.ptr, 0, 4));
            if (is_decode) {
                t.stat_decode_calls += 1;
                t.stat_pwait_ns += pw_ns;
                @memcpy(t.prev_picked[sparse_layer * max_picked_per_row ..][0..pn], t.picked_host[0..pn]);
                t.prev_picked_cnt[sparse_layer] = pn;
            }
            // Touch EVERY host-resident block picked by this slice BEFORE allocating misses (prevents self-eviction).
            for (t.picked_host[0..pn]) |bi| {
                if (bi < 0 or @as(usize, @intCast(bi)) >= t.max_blocks) continue;
                const b: usize = @intCast(bi);
                const entry = tbl[b];
                if (entry <= -2) {
                    t.host_lru.touch(@intCast(-entry - 2));
                    if (is_decode) {
                        var was_pref = false;
                        for (t.prefetch_blocks[0..pref_n]) |pb| if (pb == b) {
                            was_pref = true;
                            break;
                        };
                        if (was_pref) t.stat_predicted += 1 else t.stat_hits += 1;
                    }
                } else if (entry >= 0 and is_decode) {
                    t.stat_hits += 1;
                }
            }
        }
        var count: i32 = 0;
        try hip.runtime.check(t.d.api.hipMemcpyDtoH(std.mem.asBytes(&count).ptr, t.dev_miss_count.ptr, 4));
        if (count > 0) {
            const n: usize = @min(@as(usize, @intCast(count)), max_misses_per_launch);
            try hip.runtime.check(t.d.api.hipMemcpyDtoH(std.mem.sliceAsBytes(t.miss_host[0..n]).ptr, t.dev_miss_list.ptr, n * 4));
            try hip.runtime.check(t.d.api.hipMemset(t.dev_miss_count.ptr, 0, 4));
            try hip.runtime.check(t.d.api.hipStreamSynchronize(null));
            const file = &(t.file orelse return error.MissingBlockFile);
            var raw_misses: usize = 0;
            for (t.miss_host[0..n]) |bi| {
                if (bi < 0 or @as(usize, @intCast(bi)) >= t.max_blocks) return error.KvBlockOutOfRange;
                if (tbl[@intCast(bi)] == -1) raw_misses += 1;
            }
            const ra_miss: usize = if (is_decode and raw_misses <= 16 and t.host_slots >= 65_536) 8 else 1;
            var batch_n: usize = 0;
            var uniq_miss: usize = 0;
            for (t.miss_host[0..n]) |bi| {
                const b: usize = @intCast(bi);
                if (tbl[b] != -1) continue;
                uniq_miss += 1;
                const base = (b / ra_miss) * ra_miss;
                const hi = if (ra_miss > 1) @min(base + ra_miss, t.evicted_hi) else b + 1;
                var bb = if (ra_miss > 1) base else b;
                while (bb < hi and batch_n < max_misses_per_launch) : (bb += 1) {
                    if (tbl[bb] != -1) continue;
                    const hs = t.allocHostSlot(sparse_layer, @intCast(bb));
                    tbl[bb] = -@as(i32, @intCast(hs)) - 2;
                    t.batch_blocks[batch_n] = bb;
                    t.batch_slots[batch_n] = hs;
                    t.batch_dsts[batch_n] = t.host_blocks.bytes[hs * t.block_bytes ..][0..t.block_bytes];
                    batch_n += 1;
                }
            }
            if (batch_n > 0) {
                const t_io0 = monoNs();
                try file.readBlocksBatch(sparse_layer, t.batch_blocks[0..batch_n], t.batch_dsts[0..batch_n]);
                if (is_decode) t.stat_miss_io_ns += monoNs() -| t_io0;
                if (t.corrupt_block >= 0) {
                    for (0..batch_n) |i| {
                        if (@as(i32, @intCast(t.batch_blocks[i])) == t.corrupt_block) corruptBytes(t.batch_dsts[i]);
                    }
                }
                t.nvme_fills += batch_n;
                if (is_decode) t.stat_misses += uniq_miss;
            }
        }
        if (is_decode) t.stat_stall_ns += pw_ns + (monoNs() -| t_st0);
        // Chain next QSA layer's async prefetch now so it overlaps QSA(sl) attn+MoE + 3 GDN+MoE + QSA(sl+1) indexer.
        if (t.tier == .nvme and is_decode and sparse_layer + 1 < t.sparse_layers and t.host_slots >= 2048) {
            try t.startPrefetch(sparse_layer + 1);
        }
    }

    pub fn fillCutFn(ctx: *anyopaque, stream: hip.abi.Stream) anyerror!void {
        const cut: *LayerCut = @ptrCast(@alignCast(ctx));
        return cut.tier.fillMisses(cut.layer, stream);
    }

    /// Reads block `b` of `sparse_layer` into host `dst` (for prompt-cache snapshots), from device, host LRU, or NVMe.
    pub fn readBlockHost(t: *StreamTier, sparse_layer: usize, b: usize, dst: []u8) !void {
        if (t.prefetch_layer != null) try t.finishPrefetch();
        if (dst.len != t.block_bytes or b >= t.max_blocks) return error.BadBlockSize;
        const entry = t.tableLayerHost(sparse_layer)[b];
        if (entry >= 0) {
            const src_dev = t.devLayer(sparse_layer) + @as(usize, @intCast(entry)) * t.block_bytes;
            return hip.runtime.check(t.d.api.hipMemcpyDtoH(dst.ptr, @ptrFromInt(src_dev), t.block_bytes));
        }
        if (entry <= -2) {
            const slot: usize = @intCast(-entry - 2);
            @memcpy(dst, t.host_blocks.bytes[slot * t.block_bytes ..][0..t.block_bytes]);
            return;
        }
        const file = &(t.file orelse return error.MissingBlockFile);
        return file.readBlock(sparse_layer, b, dst);
    }

    /// Writes block `b` of `sparse_layer` from host `src` (for prompt-cache restore) into recent window or cold tiers.
    pub fn writeBlockHost(t: *StreamTier, sparse_layer: usize, b: usize, src: []const u8, total_blocks: usize) !void {
        if (t.prefetch_layer != null) try t.finishPrefetch();
        if (src.len != t.block_bytes or b >= t.max_blocks) return error.BadBlockSize;
        const recent_start = total_blocks -| t.recent_slots;
        if (b >= recent_start) {
            const slot = b % t.recent_slots;
            const dst_dev = t.devLayer(sparse_layer) + slot * t.block_bytes;
            try hip.runtime.check(t.d.api.hipMemcpyHtoD(@ptrFromInt(dst_dev), src.ptr, t.block_bytes));
            t.recent_owner[slot] = @intCast(b);
            t.tableLayerHost(sparse_layer)[b] = @intCast(slot);
            return;
        }
        const hs = t.allocHostSlot(sparse_layer, @intCast(b));
        const dst = t.host_blocks.bytes[hs * t.block_bytes ..][0..t.block_bytes];
        @memcpy(dst, src);
        if (t.file) |*f| try f.writeBlock(sparse_layer, b, src);
        t.tableLayerHost(sparse_layer)[b] = -@as(i32, @intCast(hs)) - 2;
        t.evicted_hi = @max(t.evicted_hi, b + 1);
    }
};

const monoNs = io_mod.monoNs;

pub fn corruptBytes(dst: []u8) void {
    const n = @min(dst.len, 128);
    for (dst[0..n]) |*b| b.* ^= 0x5A;
}

test {
    _ = io_mod;
}
