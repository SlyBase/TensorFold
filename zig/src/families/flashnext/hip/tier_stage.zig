//! Tiered KV prompt staging: a chunk's picked blocks copied once into flat device K/V for the WMMA prefill kernels.
const std = @import("std");
const hip = @import("hip");
const model = @import("model.zig");
const kv_tier = @import("../kv_tier_store.zig");
const config = @import("../config.zig");

const Ops = hip.ops.Ops;

/// Engine-wide flat K/V `[kv_heads, cap, head_dim]`, the per-block marks, and the NVMe miss list with its count.
pub const Flat = struct {
    k: u64 = 0,
    v: u64 = 0,
    cap: usize = 0,
    mark: u64 = 0,
    miss: u64 = 0,
    miss_count: u64 = 0,
    blocks: usize = 0,
};

/// One stream's tier and the sparse layer a prompt step stages.
pub const Slot = struct { t: *kv_tier.StreamTier, sl: usize };

fn halfBytes(d: model.Dims, act: usize, cap: usize) usize {
    return d.kv_heads * cap * d.head_dim * act;
}

/// Device bytes of the flat staging buffers for `cap` positions (0 for flat device KV).
pub fn bytes(d: model.Dims, act: usize, cap: usize, kv: hip.Policy.KvTier) usize {
    if (kv == .device) return 0;
    const blocks = cap / d.index_ratio + 2;
    return 2 * halfBytes(d, act, cap) + std.mem.alignForward(usize, blocks, 256) + blocks * 4 + 256;
}

/// The flat staging views over `bytes(...)` zeroed device bytes at `base`.
pub fn bindAt(base: u64, d: model.Dims, act: usize, cap: usize, kv: hip.Policy.KvTier) Flat {
    if (kv == .device) return .{};
    const half = halfBytes(d, act, cap);
    const blocks = cap / d.index_ratio + 2;
    const mark = base + 2 * half;
    const miss = mark + std.mem.alignForward(usize, blocks, 256);
    return .{ .k = base, .v = base + half, .cap = cap, .mark = mark, .miss = miss, .miss_count = miss + blocks * 4, .blocks = blocks };
}

/// The engine work buffer's flat staging region after `head` bytes of other scratch.
pub const Work = struct {
    off: usize,
    total: usize,
    d: model.Dims,
    act: usize,
    cap: usize,
    kv: hip.Policy.KvTier,

    pub fn of(head: usize, d: model.Dims, act: usize, cap: usize, kv: hip.Policy.KvTier) Work {
        const off = std.mem.alignForward(usize, head, 256);
        return .{ .off = off, .total = off + bytes(d, act, cap, kv), .d = d, .act = act, .cap = cap, .kv = kv };
    }

    pub fn bind(w: Work, base: u64) Flat {
        return bindAt(base + w.off, w.d, w.act, w.cap, w.kv);
    }
};

/// Marks the blocks `dense_n` dense rows and `sp_n` listed rows read, then copies them into `m.tier_flat`.
pub fn stage(
    o: Ops,
    m: *const model.Model,
    d: model.Dims,
    slot: Slot,
    dense_n: usize,
    dense_ends: u64,
    sp_n: usize,
    ids: u64,
    key_stride: usize,
    compact: hip.launches.IdCompact,
    counts: u64,
    flags: u64,
    end: usize,
) !void {
    const f = m.tier_flat;
    const t = slot.t;
    const ratio: c_int = @intCast(d.index_ratio);
    const sp_ratio: c_int = switch (compact) {
        .expanded => ratio,
        .i32 => -ratio,
        .u16 => -(ratio + 64),
    };
    const max_blocks: c_int = @intCast(@min(t.max_blocks, f.blocks));
    if (dense_n > 0) {
        try o.l.fn_kv_mark(null, 0, @ptrFromInt(dense_ends), null, @ptrFromInt(f.mark), @intCast(dense_n), ratio, max_blocks, o.stream);
    }
    if (sp_n > 0) {
        try o.l.fn_kv_mark(@ptrFromInt(ids), @intCast(key_stride), @ptrFromInt(counts), @ptrFromInt(flags), @ptrFromInt(f.mark), @intCast(sp_n), sp_ratio, max_blocks, o.stream);
    }
    const n_blocks = @min((end + d.index_ratio - 1) / d.index_ratio, @as(usize, @intCast(max_blocks)));
    // until the host LRU first evicts, every written block is on the device or in host RAM: no misses, no sync
    const nvme = t.tier == .nvme and o.stream != hip.counting and t.lru_evicted > 0;
    try copy(o, d, f, slot, n_blocks, nvme);
    if (nvme) try fill(o, d, f, slot, n_blocks);
}

fn copy(o: Ops, d: model.Dims, f: Flat, slot: Slot, n_blocks: usize, list: bool) !void {
    const t = slot.t;
    try o.l.fn_kv_stage(
        @ptrFromInt(t.devLayer(slot.sl)),
        @ptrFromInt(t.host_blocks_dev),
        @ptrFromInt(t.tableLayerDev(slot.sl)),
        @ptrFromInt(f.mark),
        @ptrFromInt(f.k),
        @ptrFromInt(f.v),
        @intCast(f.cap),
        if (list) @ptrFromInt(f.miss) else null,
        if (list) @ptrFromInt(f.miss_count) else null,
        @intCast(f.blocks),
        @intCast(n_blocks),
        @intCast(d.kv_heads),
        @intCast(d.head_dim),
        @intCast(d.index_ratio),
        @intCast(t.dev_slots),
        @intCast(t.host_slots),
        o.stream,
    );
}

/// Reads the staged NVMe misses into the host LRU in batches it holds, copying each batch to flat K/V.
fn fill(o: Ops, d: model.Dims, f: Flat, slot: Slot, n_blocks: usize) !void {
    const t = slot.t;
    const api = t.d.api;
    try hip.runtime.check(api.hipStreamSynchronize(o.stream));
    var count: i32 = 0;
    try hip.runtime.check(api.hipMemcpyDtoH(std.mem.asBytes(&count).ptr, @ptrFromInt(f.miss_count), 4));
    if (count <= 0) return;
    const n: usize = @min(@as(usize, @intCast(count)), f.blocks);
    const misses = try t.gpa.alloc(i32, n);
    defer t.gpa.free(misses);
    try hip.runtime.check(api.hipMemcpyDtoH(std.mem.sliceAsBytes(misses).ptr, @ptrFromInt(f.miss), n * 4));
    try hip.runtime.check(api.hipMemset(@ptrFromInt(f.miss_count), 0, 4));
    std.mem.sort(i32, misses, {}, std.sort.asc(i32));
    const file = &(t.file orelse return error.MissingBlockFile);
    const batch = @min(n, @max(t.host_slots - 1, 1));
    const blocks = try t.gpa.alloc(usize, batch);
    defer t.gpa.free(blocks);
    const dsts = try t.gpa.alloc([]u8, batch);
    defer t.gpa.free(dsts);
    const tbl = t.tableLayerHost(slot.sl);
    var at: usize = 0;
    while (at < n) {
        var k: usize = 0;
        while (at < n and k < batch) : (at += 1) {
            const bi = misses[at];
            if (bi < 0 or @as(usize, @intCast(bi)) >= t.max_blocks) return error.KvBlockOutOfRange;
            const b: usize = @intCast(bi);
            if (tbl[b] != -1) continue;
            const hs = t.allocHostSlot(slot.sl, bi);
            tbl[b] = -@as(i32, @intCast(hs)) - 2;
            blocks[k] = b;
            dsts[k] = t.host_blocks.bytes[hs * t.block_bytes ..][0..t.block_bytes];
            k += 1;
        }
        if (k == 0) continue;
        try file.readBlocksBatch(slot.sl, blocks[0..k], dsts[0..k]);
        for (blocks[0..k], dsts[0..k]) |b, dst| {
            if (t.corrupt_block >= 0 and @as(i32, @intCast(b)) == t.corrupt_block) kv_tier.corruptBytes(dst);
        }
        t.nvme_fills += k;
        t.stat_prefill_misses += k;
        try copy(o, d, f, slot, n_blocks, false);
        // the next batch may evict this batch's slots, so its copies finish first
        if (at < n) try hip.runtime.check(api.hipStreamSynchronize(o.stream));
    }
}

test "the flat staging views tile their bytes: K, V, marks, misses and the count stay in bounds and apart" {
    var c = try config.parse(std.testing.allocator, @embedFile("../fixtures/config.json"));
    defer c.deinit();
    const d = try model.Dims.of(&c, 1);
    const cap: usize = 409_664;
    const half = d.kv_heads * cap * d.head_dim * 2;
    const f = bindAt(0x1000, d, 2, cap, .nvme);
    try std.testing.expectEqual(@as(u64, 0x1000 + half), f.v);
    try std.testing.expect(f.mark >= f.v + half and f.miss >= f.mark + f.blocks);
    try std.testing.expect(f.miss_count + 4 <= 0x1000 + bytes(d, 2, cap, .nvme));
    try std.testing.expectEqual(@as(usize, 0), bytes(d, 2, cap, .device));
    try std.testing.expectEqual(@as(u64, 0), bindAt(0x1000, d, 2, cap, .device).k);
}
