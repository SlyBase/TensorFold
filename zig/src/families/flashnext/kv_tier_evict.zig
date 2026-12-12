//! Tiered KV writes: device recent-ring slots for new blocks, and the evicted blocks' copies to host RAM and NVMe.
const hip = @import("hip");
const store = @import("kv_tier_store.zig");

const StreamTier = store.StreamTier;

/// Ensures every block in `[pos .. pos + n)` has an assigned device recent slot, batching contiguous evictions.
pub fn prepareWrite(t: *StreamTier, pos: usize, n: usize, stream: hip.abi.Stream) !void {
    if (n == 0) return;
    if (t.prefetch_layer != null) try t.finishPrefetch();
    const b0 = pos / t.ratio;
    const b1 = (pos + n - 1) / t.ratio;
    if (b1 >= t.max_blocks) return error.KvBlockOutOfRange;
    var ev_cnt: usize = 0;
    var b = b0;
    while (b <= b1) : (b += 1) {
        const old_b = t.recent_owner[b % t.recent_slots];
        if (old_b >= 0 and old_b < @as(i32, @intCast(b))) ev_cnt += 1;
    }
    if (ev_cnt > 0) {
        try hip.runtime.check(t.d.api.hipStreamSynchronize(stream));
        var run_b: [256]usize = undefined;
        var run_s: [256]usize = undefined;
        var rn: usize = 0;
        b = b0;
        while (b <= b1) : (b += 1) {
            const slot = b % t.recent_slots;
            const old_b = t.recent_owner[slot];
            if (old_b >= 0 and old_b < @as(i32, @intCast(b))) {
                const ob: usize = @intCast(old_b);
                if (rn > 0 and (rn == run_b.len or ob != run_b[rn - 1] + 1)) {
                    try evictRun(t, run_s[0..rn], run_b[0..rn]);
                    rn = 0;
                }
                run_s[rn] = slot;
                run_b[rn] = ob;
                rn += 1;
            }
        }
        if (rn > 0) try evictRun(t, run_s[0..rn], run_b[0..rn]);
    }
    b = b0;
    while (b <= b1) : (b += 1) {
        const slot = b % t.recent_slots;
        const bi: i32 = @intCast(b);
        if (t.recent_owner[slot] == bi) continue;
        t.recent_owner[slot] = bi;
        for (0..t.sparse_layers) |sl| t.tableLayerHost(sl)[b] = @intCast(slot);
    }
}

/// Copies a run of ring blocks to host LRU slots (one copy per span contiguous on both sides), then to the block file.
fn evictRun(t: *StreamTier, slots: []const usize, old_bs: []const usize) !void {
    var srcs: [256][]const u8 = undefined;
    var hs: [256]u32 = undefined;
    const bb = t.block_bytes;
    for (0..t.sparse_layers) |sl| {
        for (old_bs, 0..) |old_b, i| {
            hs[i] = t.allocHostSlot(sl, @intCast(old_b));
            srcs[i] = t.host_blocks.bytes[hs[i] * bb ..][0..bb];
            t.tableLayerHost(sl)[old_b] = -@as(i32, @intCast(hs[i])) - 2;
            t.evictions += 1;
        }
        var i: usize = 0;
        while (i < slots.len) {
            var j = i + 1;
            while (j < slots.len and slots[j] == slots[j - 1] + 1 and hs[j] == hs[j - 1] + 1) j += 1;
            const dst = t.host_blocks.bytes[hs[i] * bb ..][0 .. (j - i) * bb];
            try hip.runtime.check(t.d.api.hipMemcpyDtoH(dst.ptr, @ptrFromInt(t.devLayer(sl) + slots[i] * bb), dst.len));
            i = j;
        }
        for (old_bs, 0..) |old_b, k| {
            if (t.file != null or t.corrupt_block < 0 or @as(i32, @intCast(old_b)) != t.corrupt_block) continue;
            store.corruptBytes(t.host_blocks.bytes[hs[k] * bb ..][0..bb]);
        }
        if (t.file) |*f| try f.writeRun(sl, old_bs[0], srcs[0..old_bs.len]);
    }
    t.evicted_hi = @max(t.evicted_hi, old_bs[old_bs.len - 1] + 1);
}
