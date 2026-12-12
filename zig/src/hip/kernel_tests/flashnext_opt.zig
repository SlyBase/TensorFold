//! GPU bit-exactness checks for Milestone 3 Flash Next kernels: fast bf16 scores, 1-WG/multi-WG top-512 select, lanes8.
const std = @import("std");
const hip = @import("../kernel_tests.zig");
const rig = @import("rig.zig");
const fx = @import("flashnext.zig");
const Rig = rig.Rig;
const gpa = rig.gpa;
const ptr = fx.ptr;

fn selectRef(scores: []const f32, nb: usize, end: usize, top: usize, ratio: usize, out: *std.ArrayList(i32)) !void {
    const order = try gpa.alloc(usize, nb);
    defer gpa.free(order);
    for (order, 0..) |*o, i| o.* = i;
    std.mem.sort(usize, order, scores, struct {
        fn lt(s: []const f32, a: usize, b: usize) bool {
            return s[a] > s[b] or (s[a] == s[b] and a < b);
        }
    }.lt);
    const keep = try gpa.alloc(bool, nb);
    defer gpa.free(keep);
    @memset(keep, false);
    for (order[0..top]) |b| keep[b] = true;
    for (0..nb) |b| if (keep[b]) for (0..ratio) |j| try out.append(gpa, @intCast(b * ratio + j));
    for (nb * ratio..end) |k| try out.append(gpa, @intCast(k));
}

test "fast top-512 indexer select (1-WG and multi-WG with heavy ties) matches reference bit for bit" {
    const t = try Rig.open(1 << 23);
    defer t.close();
    var rng: rig.Rng = .{ .state = 0x5E12 };
    const top = 512;
    const ratio = 4;
    const key_stride = top * ratio + ratio;
    const rows: usize = 4;
    // Row 0: dense (<=512), Row 1: normal sparse, Row 2: heavy ties (>4096 equal scores), Row 3: full bound
    const cases = [_]struct { bound: usize, use_work: bool }{
        .{ .bound = 4096, .use_work = false },
        .{ .bound = 16384, .use_work = true },
    };
    var work = try t.alloc(rows * hip.Launcher.fn_idx_sel_work_bytes);
    defer work.free();
    try work.fill8(0);

    for (cases) |cs| {
        const nb = cs.bound;
        const ends = [rows]i32{
            4 * 300 + 2,
            @intCast(4 * (nb - 17) + 3),
            @intCast(4 * (nb - 5) + 1),
            @intCast(4 * nb + 2),
        };
        var complete: [rows]i32 = undefined;
        for (&complete, ends) |*c, e| c.* = @divFloor(e, ratio);

        const hsc = try gpa.alloc(f32, rows * nb);
        defer gpa.free(hsc);
        for (0..rows) |r| {
            for (0..nb) |b| {
                const v = @abs(rng.unit()) * 4.0;
                hsc[r * nb + b] = if (r == 2 and b < 5000) 2.5 else v;
            }
        }
        var dsc = try t.upload(hsc);
        defer dsc.free();
        var dc = try t.upload(&complete);
        defer dc.free();
        var de = try t.upload(&ends);
        defer de.free();
        var keys = try t.alloc(rows * key_stride * 4);
        defer keys.free();
        var cnt = try t.alloc(rows * 4);
        defer cnt.free();
        var sp = try t.alloc(rows * 4);
        defer sp.free();

        // Run twice on the same work buffer to verify k3 self-clears work.hist/gt_cnt/eq_cnt cleanly
        for (0..2) |_| {
            try keys.fill8(0xff);
            try t.on.fn_idx_select_work(
                ptr(?[*]const f32, dsc),
                @intCast(nb),
                ptr(?[*]const i32, dc),
                ptr(?[*]const i32, de),
                ptr(?[*]i32, keys),
                @intCast(key_stride),
                ptr(?[*]i32, cnt),
                ptr(?[*]i32, sp),
                rows,
                top,
                ratio,
                if (cs.use_work) ptr(?*anyopaque, work) else null,
                @intCast(nb),
                t.stream.handle,
            );
            try t.stream.synchronize();
            const gk = try rig.download(i32, keys);
            defer gpa.free(gk);
            const gc = try rig.download(i32, cnt);
            defer gpa.free(gc);
            const gsp = try rig.download(i32, sp);
            defer gpa.free(gsp);
            for (0..rows) |r| {
                const cnb: usize = @intCast(complete[r]);
                const end: usize = @intCast(ends[r]);
                if (cnb <= top) {
                    try std.testing.expectEqual(@as(i32, 0), gsp[r]);
                    try std.testing.expectEqual(ends[r], gc[r]);
                    continue;
                }
                try std.testing.expectEqual(@as(i32, 1), gsp[r]);
                var want: std.ArrayList(i32) = .empty;
                defer want.deinit(gpa);
                try selectRef(hsc[r * nb ..][0..cnb], cnb, end, top, ratio, &want);
                try std.testing.expectEqual(@as(i32, @intCast(want.items.len)), gc[r]);
                try std.testing.expectEqualSlices(i32, want.items, gk[r * key_stride ..][0..want.items.len]);
            }
        }
    }
}

test "sparse attention group=8 (tf_fn_sparse_lanes8) matches scalar reference bit for bit" {
    const t = try Rig.open(1 << 22);
    defer t.close();
    var rng: rig.Rng = .{ .state = 0x5A88 };
    const rows = 3;
    const heads = 16;
    const kv_heads = 2;
    const dims = 256;
    const cap = 512;
    const parts = 16;
    const stride = 260;
    const count = [rows]i32{ 259, 64, 256 };
    const sparse = [rows]i32{ 1, 0, 1 };

    const hq = try gpa.alloc(f32, rows * heads * dims);
    defer gpa.free(hq);
    for (hq) |*x| x.* = rng.unit() * 0.25;
    const hk = try fx.acts(t, &rng, kv_heads * cap * dims, 0.25);
    defer gpa.free(hk);
    const hv = try fx.acts(t, &rng, kv_heads * cap * dims, 0.25);
    defer gpa.free(hv);
    const ids = try gpa.alloc(i32, rows * stride);
    defer gpa.free(ids);
    for (0..rows) |r| for (0..stride) |j| {
        ids[r * stride + j] = @intCast((j * 2 + r) % cap);
    };

    var dq = try t.upload(hq);
    defer dq.free();
    var dk = try t.upload(hk);
    defer dk.free();
    var dv = try t.upload(hv);
    defer dv.free();
    var di = try t.upload(ids);
    defer di.free();
    var dc = try t.upload(&count);
    defer dc.free();
    var ds = try t.upload(&sparse);
    defer ds.free();
    var po = try t.alloc(rows * heads * parts * dims * 4);
    defer po.free();
    var pm = try t.alloc(rows * heads * parts * 2 * 4);
    defer pm.free();
    var out_fast = try t.alloc(rows * heads * dims * 4);
    defer out_fast.free();
    var out_ref = try t.alloc(rows * heads * dims * 4);
    defer out_ref.free();

    const scale: f32 = 1.0 / 16.0;
    const ck = t.kind();
    // `t.off` (`fuse=false`) forces `tf_fn_sparse_lanes8` even on gfx12 where `t.on` dispatches VREG1.
    try t.off.fn_sparse_attention(
        ptr(?[*]const f32, dq),
        ptr(?*const anyopaque, dk),
        ptr(?*const anyopaque, dv),
        ck,
        ptr(?[*]const i32, di),
        stride,
        ptr(?[*]const i32, dc),
        ptr(?[*]const i32, ds),
        ptr(?[*]f32, po),
        ptr(?[*]f32, pm),
        ptr(?[*]f32, out_fast),
        rows,
        heads,
        kv_heads,
        dims,
        cap,
        scale,
        parts,
        t.stream.handle,
    );
    try t.on.fn_sparse_attention_scalar(
        ptr(?[*]const f32, dq),
        ptr(?*const anyopaque, dk),
        ptr(?*const anyopaque, dv),
        ck,
        ptr(?[*]const i32, di),
        stride,
        ptr(?[*]const i32, dc),
        ptr(?[*]const i32, ds),
        ptr(?[*]f32, po),
        ptr(?[*]f32, pm),
        ptr(?[*]f32, out_ref),
        rows,
        heads,
        kv_heads,
        dims,
        cap,
        scale,
        parts,
        t.stream.handle,
    );
    try t.stream.synchronize();
    const gfast = try rig.download(u32, out_fast);
    defer gpa.free(gfast);
    const gref = try rig.download(u32, out_ref);
    defer gpa.free(gref);
    try std.testing.expectEqualSlices(u32, gref, gfast);
}

test "1-WG top-512 select 64-row stress at nb=5776 never emits out-of-range or unsorted token indices" {
    const t = try Rig.open(1 << 24);
    defer t.close();
    var rng: rig.Rng = .{ .state = 0x5776 };
    const top = 512;
    const ratio = 4;
    const key_stride = top * ratio + ratio;
    const rows: usize = 64;
    const nb: usize = 5776;
    var ends: [rows]i32 = undefined;
    var complete: [rows]i32 = undefined;
    for (0..rows) |r| {
        ends[r] = @intCast((nb - rows + r) * ratio + (r % ratio));
        complete[r] = @divFloor(ends[r], ratio);
    }
    const hsc = try gpa.alloc(f32, rows * nb);
    defer gpa.free(hsc);
    for (0..rows) |r| {
        for (0..nb) |b| {
            // Mix unique scores with heavy ties across waves to stress s_eq_total/s_eq_cnt synchronization.
            hsc[r * nb + b] = if (r % 4 == 0 and b % 5 == 0) 1.75 else @abs(rng.unit()) * 4.0;
        }
    }
    var dsc = try t.upload(hsc);
    defer dsc.free();
    var dc = try t.upload(&complete);
    defer dc.free();
    var de = try t.upload(&ends);
    defer de.free();
    var keys = try t.alloc(rows * key_stride * 4);
    defer keys.free();
    var cnt = try t.alloc(rows * 4);
    defer cnt.free();
    var sp = try t.alloc(rows * 4);
    defer sp.free();

    for (0..8) |_| {
        try keys.fill8(0xff);
        try t.on.fn_idx_select_work(
            ptr(?[*]const f32, dsc),
            @intCast(nb),
            ptr(?[*]const i32, dc),
            ptr(?[*]const i32, de),
            ptr(?[*]i32, keys),
            @intCast(key_stride),
            ptr(?[*]i32, cnt),
            ptr(?[*]i32, sp),
            rows,
            top,
            ratio,
            null,
            @intCast(nb),
            t.stream.handle,
        );
        try t.stream.synchronize();
        const gk = try rig.download(i32, keys);
        defer gpa.free(gk);
        const gc = try rig.download(i32, cnt);
        defer gpa.free(gc);
        const gsp = try rig.download(i32, sp);
        defer gpa.free(gsp);
        for (0..rows) |r| {
            try std.testing.expectEqual(@as(i32, 1), gsp[r]);
            const end = ends[r];
            const rem = end - complete[r] * ratio;
            const want_n = top * ratio + rem;
            try std.testing.expectEqual(want_n, gc[r]);
            var prev: i32 = -1;
            for (0..@intCast(want_n)) |j| {
                const tok = gk[r * key_stride + j];
                try std.testing.expect(tok > prev and tok < end);
                prev = tok;
            }
        }
    }
}

test "tiered KV write/resolve/gather matches flat sparse attention bit for bit across device and mapped host slots" {
    const t = try Rig.open(1 << 23);
    defer t.close();
    var rng: rig.Rng = .{ .state = 0x71E2 };
    const heads = 16;
    const kv_heads = 2;
    const dims = 256;
    const ratio = 4;
    const top = 16;
    const blocks = 32;
    const cap = blocks * ratio;
    const stride = top * ratio + ratio;
    const blk_bytes = 2 * kv_heads * ratio * dims * 2;
    const dev_slots = 16;
    const host_slots = 16;

    const hq = try gpa.alloc(f32, 3 * heads * dims);
    defer gpa.free(hq);
    for (hq) |*x| x.* = rng.unit() * 0.25;
    const hk_f32 = try gpa.alloc(f32, cap * kv_heads * dims);
    defer gpa.free(hk_f32);
    for (hk_f32) |*x| x.* = rng.unit() * 0.25;
    const hv = try fx.acts(t, &rng, cap * kv_heads * dims, 0.25);
    defer gpa.free(hv);

    // Build flat reference K/V in [h][pos][d] layout matching kvWriteBlk's rounding.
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

    var dev_kv = try t.alloc(dev_slots * blk_bytes);
    defer dev_kv.free();
    try dev_kv.fill8(0);
    var host_kv = try hip.HostBuffer.allocMapped(&t.r, host_slots * blk_bytes);
    defer host_kv.free();
    @memset(host_kv.bytes, 0);
    var table = try hip.HostBuffer.allocMapped(&t.r, blocks * 4);
    defer table.free();
    const tbl = table.slice(i32);

    // Write first 16 blocks into device slots, copy to host LRU slots 0..15, then write blocks 16..31 to device.
    var dk_in = try t.upload(hk_f32);
    defer dk_in.free();
    var dv_in = try t.upload(hv);
    defer dv_in.free();
    var pos0: [64]i32 = undefined;
    var pos1: [64]i32 = undefined;
    for (0..64) |i| {
        pos0[i] = @intCast(i);
        pos1[i] = @intCast(64 + i);
    }
    var dp0 = try t.upload(&pos0);
    defer dp0.free();
    var dp1 = try t.upload(&pos1);
    defer dp1.free();
    for (0..16) |b| tbl[b] = @intCast(b);
    for (16..32) |b| tbl[b] = -1;
    const tbl_dev = try table.device();
    try t.on.fn_kv_write_blk(
        ptr(?[*]const f32, dk_in),
        ptr(?*const anyopaque, dv_in),
        ptr(?*anyopaque, dev_kv),
        @ptrFromInt(tbl_dev),
        ptr(?[*]const i32, dp0),
        t.kind(),
        64,
        kv_heads,
        dims,
        ratio,
        blocks,
        dev_slots,
        t.stream.handle,
    );
    try t.stream.synchronize();
    try dev_kv.download(0, host_kv.bytes[0 .. 16 * blk_bytes]);
    for (0..16) |b| tbl[b] = -@as(i32, @intCast(b)) - 2;
    for (16..32) |b| tbl[b] = @intCast(b - 16);
    try t.on.fn_kv_write_blk(
        @ptrFromInt(dk_in.base() + 64 * kv_heads * dims * 4),
        @ptrFromInt(dv_in.base() + 64 * kv_heads * dims * 2),
        ptr(?*anyopaque, dev_kv),
        @ptrFromInt(tbl_dev),
        ptr(?[*]const i32, dp1),
        t.kind(),
        64,
        kv_heads,
        dims,
        ratio,
        blocks,
        dev_slots,
        t.stream.handle,
    );

    // Check resolve catches a cold -1 block cleanly in device miss_list.
    tbl[2] = -1;
    const ids_host = try gpa.alloc(i32, 3 * stride);
    defer gpa.free(ids_host);
    for (0..3) |r| {
        for (0..top) |j| {
            const b = (j * 2 + r) % blocks;
            for (0..ratio) |k| ids_host[r * stride + j * ratio + k] = @intCast(b * ratio + k);
        }
        for (0..2) |k| ids_host[r * stride + top * ratio + k] = @intCast(31 * ratio + k);
    }
    const counts = [3]i32{ top * ratio + 2, 24, top * ratio + 2 };
    const sparse = [3]i32{ 1, 0, 1 };
    const complete = [3]i32{ 31, 6, 31 };
    const ends = [3]i32{ 31 * ratio + 2, 24, 31 * ratio + 2 };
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
    var dmiss = try t.alloc(64 * 4);
    defer dmiss.free();
    var dmcnt = try t.alloc(4);
    defer dmcnt.free();
    try dmcnt.fill8(0);
    try t.on.fn_kv_resolve(
        ptr(?[*]const i32, dids),
        stride,
        ptr(?[*]const i32, dcnt),
        ptr(?[*]const i32, dsp),
        ptr(?[*]const i32, dcmp),
        ptr(?[*]const i32, dend),
        @ptrFromInt(tbl_dev),
        ptr(?[*]i32, dmiss),
        ptr(?[*]i32, dmcnt),
        64,
        null,
        null,
        3,
        top,
        ratio,
        blocks,
        t.stream.handle,
    );
    try t.stream.synchronize();
    const mc = try rig.download(i32, dmcnt);
    defer gpa.free(mc);
    try std.testing.expect(mc[0] >= 2);
    const ml = try rig.download(i32, dmiss);
    defer gpa.free(ml);
    for (ml[0..@intCast(mc[0])]) |b| try std.testing.expectEqual(@as(i32, 2), b);

    // Restore block 2 to host slot 2, gather, and compare attention bit-for-bit against flat KV for rows=1 and rows=3.
    tbl[2] = -4;
    var dq = try t.upload(hq);
    defer dq.free();
    var dfk = try t.upload(flat_k);
    defer dfk.free();
    var dfv = try t.upload(flat_v);
    defer dfv.free();
    var ck = try t.alloc(kv_heads * 3 * stride * dims * 2);
    defer ck.free();
    var cv = try t.alloc(kv_heads * 3 * stride * dims * 2);
    defer cv.free();
    var cids = try t.alloc(3 * stride * 4);
    defer cids.free();
    var csp = try t.alloc(3 * 4);
    defer csp.free();
    var po = try t.alloc(3 * heads * 16 * dims * 4);
    defer po.free();
    var pm = try t.alloc(3 * heads * 16 * 2 * 4);
    defer pm.free();
    var out_tier = try t.alloc(3 * heads * dims * 4);
    defer out_tier.free();
    var out_flat = try t.alloc(3 * heads * dims * 4);
    defer out_flat.free();

    const host_dev = try host_kv.device();
    for ([_]usize{ 1, 3 }) |rows| {
        try t.on.fn_kv_gather(
            ptr(?*const anyopaque, dev_kv),
            @ptrFromInt(host_dev),
            @ptrFromInt(tbl_dev),
            ptr(?[*]const i32, dids),
            stride,
            ptr(?[*]const i32, dcnt),
            ptr(?[*]const i32, dsp),
            ptr(?*anyopaque, ck),
            ptr(?*anyopaque, cv),
            if (rows > 1) ptr(?[*]i32, cids) else null,
            stride,
            if (rows > 1) ptr(?[*]i32, csp) else null,
            @intCast(rows),
            kv_heads,
            dims,
            ratio,
            stride,
            blocks,
            dev_slots,
            host_slots,
            t.stream.handle,
        );
        try t.on.fn_sparse_attention(
            ptr(?[*]const f32, dq),
            ptr(?*const anyopaque, ck),
            ptr(?*const anyopaque, cv),
            t.kind(),
            if (rows > 1) ptr(?[*]const i32, cids) else null,
            stride,
            ptr(?[*]const i32, dcnt),
            if (rows > 1) ptr(?[*]const i32, csp) else null,
            ptr(?[*]f32, po),
            ptr(?[*]f32, pm),
            ptr(?[*]f32, out_tier),
            @intCast(rows),
            heads,
            kv_heads,
            dims,
            @intCast(rows * stride),
            1.0 / 16.0,
            16,
            t.stream.handle,
        );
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
            @intCast(rows),
            heads,
            kv_heads,
            dims,
            cap,
            1.0 / 16.0,
            16,
            t.stream.handle,
        );
        try t.stream.synchronize();
        const got = try rig.download(u32, out_tier);
        defer gpa.free(got);
        const want = try rig.download(u32, out_flat);
        defer gpa.free(want);
        try std.testing.expectEqualSlices(u32, want[0 .. rows * heads * dims], got[0 .. rows * heads * dims]);
    }
}
