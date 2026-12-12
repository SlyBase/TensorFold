//! Model-free GPU verification of StreamTier: kv=device vs kv=host vs kv=nvme (O_DIRECT + split-graph + corrupt block).
const std = @import("std");
const hip = @import("../kernel_tests.zig");
const rig = @import("rig.zig");
const fx = @import("flashnext.zig");

const Rig = rig.Rig;
const gpa = rig.gpa;
const ptr = fx.ptr;
const StreamTier = hip.kv_tier_store.StreamTier;

fn runTieredStep(
    t: *const Rig,
    tier: *StreamTier,
    dq: hip.DeviceBuffer,
    dids: hip.DeviceBuffer,
    dcnt: hip.DeviceBuffer,
    dsp: hip.DeviceBuffer,
    dcmp: hip.DeviceBuffer,
    dend: hip.DeviceBuffer,
    ck: hip.DeviceBuffer,
    cv: hip.DeviceBuffer,
    po: hip.DeviceBuffer,
    pm: hip.DeviceBuffer,
    out: hip.DeviceBuffer,
    sl: usize,
    heads: c_int,
    kv_heads: c_int,
    dims: c_int,
    top: c_int,
    ratio: c_int,
    stride: i64,
) !void {
    if (tier.tier == .nvme) {
        try t.on.fn_kv_resolve(
            ptr(?[*]const i32, dids),
            stride,
            ptr(?[*]const i32, dcnt),
            ptr(?[*]const i32, dsp),
            ptr(?[*]const i32, dcmp),
            ptr(?[*]const i32, dend),
            @ptrFromInt(tier.tableLayerDev(sl)),
            @ptrFromInt(tier.dev_miss_list.base()),
            @ptrFromInt(tier.dev_miss_count.base()),
            @intCast(hip.kv_tier_store.max_misses_per_launch),
            @ptrFromInt(tier.dev_picked.base()),
            @ptrFromInt(tier.dev_picked_cnt.base()),
            1,
            top,
            ratio,
            @intCast(tier.max_blocks),
            t.stream.handle,
        );
        if (hip.vote.active_recorder) |rec| {
            try rec.cutHost(.{ .call = StreamTier.fillCutFn, .ctx = &tier.cuts[sl] });
        } else {
            try tier.fillMisses(sl, t.stream.handle);
        }
    }
    try t.on.fn_kv_gather(
        @ptrFromInt(tier.devLayer(sl)),
        @ptrFromInt(tier.host_blocks_dev),
        @ptrFromInt(tier.tableLayerDev(sl)),
        ptr(?[*]const i32, dids),
        stride,
        ptr(?[*]const i32, dcnt),
        ptr(?[*]const i32, dsp),
        ptr(?*anyopaque, ck),
        ptr(?*anyopaque, cv),
        null,
        stride,
        null,
        1,
        kv_heads,
        dims,
        ratio,
        @intCast(stride),
        @intCast(tier.max_blocks),
        @intCast(tier.dev_slots),
        @intCast(tier.host_slots),
        t.stream.handle,
    );
    try t.on.fn_sparse_attention(
        ptr(?[*]const f32, dq),
        ptr(?*const anyopaque, ck),
        ptr(?*const anyopaque, cv),
        t.kind(),
        null,
        stride,
        ptr(?[*]const i32, dcnt),
        null,
        ptr(?[*]f32, po),
        ptr(?[*]f32, pm),
        ptr(?[*]f32, out),
        1,
        heads,
        kv_heads,
        dims,
        stride,
        1.0 / 16.0,
        16,
        t.stream.handle,
    );
}

test "StreamTier kv=host and kv=nvme (O_DIRECT + split graph) match flat device bit for bit; planted corrupt block differs" {
    const t = try Rig.open(1 << 24);
    defer t.close();
    var rng: rig.Rng = .{ .state = 0x450A };
    const heads = 16;
    const kv_heads = 2;
    const dims = 256;
    const ratio = 4;
    const top = 512;
    const sparse_layers = 2;
    const total_blocks = 608; // 2432 tokens (38 x 64) across 2 sparse layers = 1216 blocks > 514 host slots
    const cap = total_blocks * ratio;
    const stride = top * ratio + ratio;
    const chunk_toks = 64;

    const hq = try gpa.alloc(f32, heads * dims);
    defer gpa.free(hq);
    for (hq) |*x| x.* = rng.unit() * 0.25;
    const hk_f32 = try gpa.alloc(f32, cap * kv_heads * dims);
    defer gpa.free(hk_f32);
    for (hk_f32) |*x| x.* = rng.unit() * 0.25;
    const hv = try fx.acts(t, &rng, cap * kv_heads * dims, 0.25);
    defer gpa.free(hv);

    const flat_k = try gpa.alloc(u16, kv_heads * cap * dims);
    defer gpa.free(flat_k);
    const flat_v = try gpa.alloc(u16, kv_heads * cap * dims);
    defer gpa.free(flat_v);
    for (0..cap) |p| for (0..kv_heads) |h| for (0..dims) |d| {
        const idx_in = (p * kv_heads + h) * dims + d;
        const idx_flat = (h * cap + p) * dims + d;
        flat_k[idx_flat] = if (t.bf16) rig.bf16Bits(@import("bf16_round").round32(hk_f32[idx_in])) else rig.f16Bits(hk_f32[idx_in]);
        flat_v[idx_flat] = hv[idx_in];
    };

    // Build selected 512 blocks spanning cold block 0 (evicted to NVMe), mid blocks, and recent blocks.
    const ids_host = try gpa.alloc(i32, stride);
    defer gpa.free(ids_host);
    for (0..top) |j| {
        const b = if (j < 256) j else (total_blocks - 256 + (j - 256));
        for (0..ratio) |k| ids_host[j * ratio + k] = @intCast(b * ratio + k);
    }
    const counts = [1]i32{top * ratio};
    const sparse = [1]i32{1};
    const complete = [1]i32{total_blocks};
    const ends = [1]i32{cap};

    var dq = try t.upload(hq);
    defer dq.free();
    var dfk = try t.upload(flat_k);
    defer dfk.free();
    var dfv = try t.upload(flat_v);
    defer dfv.free();
    var dids = try t.upload(ids_host);
    defer dids.free();
    var dcnt = try t.upload(&counts);
    defer dcnt.free();
    var dsp = try t.upload(&sparse);
    defer dsp.free();
    var dcmp = try t.upload(&complete);
    defer dcmp.free();
    var dend = try t.upload(&ends);
    defer dend.free();
    var ck = try t.alloc(kv_heads * stride * dims * 2);
    defer ck.free();
    var cv = try t.alloc(kv_heads * stride * dims * 2);
    defer cv.free();
    var po = try t.alloc(heads * 16 * dims * 4);
    defer po.free();
    var pm = try t.alloc(heads * 16 * 2 * 4);
    defer pm.free();
    var out_flat = try t.alloc(heads * dims * 4);
    defer out_flat.free();
    var out_tier = try t.alloc(heads * dims * 4);
    defer out_tier.free();
    var dk_in = try t.upload(hk_f32);
    defer dk_in.free();
    var dv_in = try t.upload(hv);
    defer dv_in.free();

    try t.on.fn_sparse_attention(
        ptr(?[*]const f32, dq),
        ptr(?*const anyopaque, dfk),
        ptr(?*const anyopaque, dfv),
        t.kind(),
        ptr(?[*]const i32, dids),
        stride,
        ptr(?[*]const i32, dcnt),
        ptr(?[*]const i32, dsp),
        ptr(?[*]f32, po),
        ptr(?[*]f32, pm),
        ptr(?[*]f32, out_flat),
        1,
        heads,
        kv_heads,
        dims,
        cap,
        1.0 / 16.0,
        16,
        t.stream.handle,
    );
    try t.stream.synchronize();
    const want = try rig.download(u32, out_flat);
    defer gpa.free(want);

    const modes = [_]struct { kv: hip.Policy.KvTier, host_mib: usize, corrupt: i32, graph: bool }{
        .{ .kv = .host, .host_mib = 0, .corrupt = -1, .graph = false },
        .{ .kv = .nvme, .host_mib = 4, .corrupt = -1, .graph = false },
        .{ .kv = .nvme, .host_mib = 4, .corrupt = -1, .graph = true },
        .{ .kv = .nvme, .host_mib = 4, .corrupt = 0, .graph = false },
        .{ .kv = .host, .host_mib = 0, .corrupt = 0, .graph = false },
    };

    var pos_chunk: [chunk_toks]i32 = undefined;
    var dpos = try t.alloc(chunk_toks * 4);
    defer dpos.free();

    for (modes) |m| {
        const tier = try StreamTier.init(gpa, &t.r, .{
            .tier = m.kv,
            .sparse_layers = sparse_layers,
            .kv_heads = kv_heads,
            .head_dim = dims,
            .ratio = ratio,
            .act_bytes = 2,
            .cap = cap,
            .window_tokens = 64,
            .hot_blocks = 0,
            .host_mib = m.host_mib,
            .dir = "/tmp",
            .corrupt_block = m.corrupt,
        });
        defer tier.deinit();

        var at: usize = 0;
        while (at < cap) : (at += chunk_toks) {
            try tier.prepareWrite(at, chunk_toks, t.stream.handle);
            for (0..chunk_toks) |i| pos_chunk[i] = @intCast(at + i);
            try dpos.upload(0, std.mem.sliceAsBytes(&pos_chunk));
            for (0..sparse_layers) |sl| {
                try t.on.fn_kv_write_blk(
                    @ptrFromInt(dk_in.base() + at * kv_heads * dims * 4),
                    @ptrFromInt(dv_in.base() + at * kv_heads * dims * 2),
                    @ptrFromInt(tier.devLayer(sl)),
                    @ptrFromInt(tier.tableLayerDev(sl)),
                    ptr(?[*]const i32, dpos),
                    t.kind(),
                    chunk_toks,
                    kv_heads,
                    dims,
                    ratio,
                    @intCast(tier.max_blocks),
                    @intCast(tier.dev_slots),
                    t.stream.handle,
                );
            }
        }
        try t.stream.synchronize();
        try out_tier.fill8(0);

        if (m.graph) {
            const Ctx = struct {
                t: *const Rig,
                tier: *StreamTier,
                dq: hip.DeviceBuffer,
                dids: hip.DeviceBuffer,
                dcnt: hip.DeviceBuffer,
                dsp: hip.DeviceBuffer,
                dcmp: hip.DeviceBuffer,
                dend: hip.DeviceBuffer,
                ck: hip.DeviceBuffer,
                cv: hip.DeviceBuffer,
                po: hip.DeviceBuffer,
                pm: hip.DeviceBuffer,
                out: hip.DeviceBuffer,
            };
            const ctx: Ctx = .{
                .t = t,
                .tier = tier,
                .dq = dq,
                .dids = dids,
                .dcnt = dcnt,
                .dsp = dsp,
                .dcmp = dcmp,
                .dend = dend,
                .ck = ck,
                .cv = cv,
                .po = po,
                .pm = pm,
                .out = out_tier,
            };
            var tp: ?hip.collective.Comm = null;
            var rec = hip.vote.record(void, gpa, t.stream, &tp, false, ctx, struct {
                fn body(c: Ctx) anyerror!void {
                    try runTieredStep(
                        c.t,
                        c.tier,
                        c.dq,
                        c.dids,
                        c.dcnt,
                        c.dsp,
                        c.dcmp,
                        c.dend,
                        c.ck,
                        c.cv,
                        c.po,
                        c.pm,
                        c.out,
                        0,
                        heads,
                        kv_heads,
                        dims,
                        top,
                        ratio,
                        stride,
                    );
                }
            }.body);
            try std.testing.expectEqual(hip.collective.Vote.kept, rec.vote);
            defer rec.split.?.deinit();
            try std.testing.expectEqual(@as(usize, 3), rec.split.?.pieces.len);
            try rec.split.?.launchOn(t.stream);
        } else {
            try runTieredStep(
                t,
                tier,
                dq,
                dids,
                dcnt,
                dsp,
                dcmp,
                dend,
                ck,
                cv,
                po,
                pm,
                out_tier,
                0,
                heads,
                kv_heads,
                dims,
                top,
                ratio,
                stride,
            );
        }
        try t.stream.synchronize();
        const got = try rig.download(u32, out_tier);
        defer gpa.free(got);

        if (m.kv == .nvme) {
            try std.testing.expect(tier.file.?.reads > 0);
            try std.testing.expect(tier.file.?.writes > 0);
        }
        if (m.corrupt < 0) {
            try std.testing.expectEqualSlices(u32, want, got);
        } else {
            try std.testing.expect(!std.mem.eql(u32, want, got));
        }
        // On clean nvme eager run, also verify predictive startPrefetch + coalesced io_uring across a second step!
        if (m.kv == .nvme and m.corrupt < 0 and !m.graph) {
            try std.testing.expect(tier.prev_picked_cnt[0] == top);
            // Force layer 0's blocks cold again (simulating other layers evicting host LRU), then prefetch ahead!
            const tbl0 = tier.tableLayerHost(0);
            for (0..256) |b| tbl0[b] = -1;
            try tier.startPrefetch(0);
            try out_tier.fill8(0);
            try runTieredStep(
                t,
                tier,
                dq,
                dids,
                dcnt,
                dsp,
                dcmp,
                dend,
                ck,
                cv,
                po,
                pm,
                out_tier,
                0,
                heads,
                kv_heads,
                dims,
                top,
                ratio,
                stride,
            );
            try t.stream.synchronize();
            const got2 = try rig.download(u32, out_tier);
            defer gpa.free(got2);
            try std.testing.expectEqualSlices(u32, want, got2);
            try std.testing.expect(tier.stat_predicted > 0);
            try std.testing.expect(tier.stat_hits > 0);
            try std.testing.expect(tier.file.?.coalesced_ops < tier.file.?.reads);
        }
    }
}
