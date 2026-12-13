const std = @import("std");
const rig = @import("rig.zig");
const exl3 = @import("../launches/exl3.zig");
const pre = @import("../launches/exl3_prefill.zig");
const w4a8 = @import("../launches/exl3_w4a8.zig");
const m24 = @import("../launches/exl3_mul24.zig");

const gpa = std.testing.allocator;
const Rig = rig.Rig;
const at = rig.at;

test "exl3 mul24: prefill audit (moeRotInTok, denseWide, prepackF16+groupWide, denseHcWide, moeDnAccI8) match ref" {
    const t = try Rig.open(1 << 20);
    defer t.close();
    if (!t.on.dense.wmma12) return error.SkipZigTest;
    const ptw1 = @import("../launches/exl3_w4a8_ptw1.zig");
    const fus = @import("../launches/exl3_fused.zig");
    var rng: rig.Rng = .{ .state = 0x7799 };

    // 1. moeRotInTokSubMs vs w4a8.moeRotInSubMs (M=32, K=2048, experts=16, top_k=8)
    {
        const m: usize = 32;
        const k: usize = 2048;
        const experts: usize = 16;
        const top_k: usize = 8;
        const pairs = m * top_k;
        const x_bf = try gpa.alloc(u16, m * k);
        defer gpa.free(x_bf);
        for (x_bf) |*v| v.* = @intCast(@as(u32, @bitCast(@as(f32, @floatCast(rng.normal() * 0.5)))) >> 16);
        const suh_g = try gpa.alloc(u16, experts * k);
        defer gpa.free(suh_g);
        const suh_u = try gpa.alloc(u16, experts * k);
        defer gpa.free(suh_u);
        for (suh_g) |*v| v.* = @bitCast(@as(f16, if (rng.next() & 1 == 0) 1.0 else -1.0));
        for (suh_u) |*v| v.* = @bitCast(@as(f16, if (rng.next() & 1 == 0) 1.0 else -1.0));
        const pick_h = try gpa.alloc(i32, pairs);
        defer gpa.free(pick_h);
        for (0..m) |tok| {
            for (0..top_k) |s_i| pick_h[tok * top_k + s_i] = @intCast((tok * 3 + s_i * 2) % experts);
        }
        const cap = pre.moeCapacity(pairs, experts, m24.moe_bm_q);
        var dx = try t.upload(x_bf);
        defer dx.free();
        var dsg = try t.upload(suh_g);
        defer dsg.free();
        var dsu = try t.upload(suh_u);
        defer dsu.free();
        var dpick = try t.upload(pick_h);
        defer dpick.free();
        var dscr = try t.alloc(w4a8.routeScratchBytes(experts));
        defer dscr.free();
        var dmem = try t.alloc(pairs * 4);
        defer dmem.free();
        var dinv = try t.alloc(pairs * 4);
        defer dinv.free();
        var dit = try t.alloc(cap * 12);
        defer dit.free();
        var dic = try t.alloc(4);
        defer dic.free();
        try w4a8.moeRouteFastInv(&t.on, at(dpick), pairs, experts, m24.moe_bm_q, at(dscr), at(dmem), at(dinv), at(dit), at(dic), cap, t.stream.handle);

        var dqg0 = try t.alloc(pairs * k);
        defer dqg0.free();
        var dsg0 = try t.alloc(pairs * 4);
        defer dsg0.free();
        var dsm0 = try t.alloc(pairs * 4);
        defer dsm0.free();
        var dqu0 = try t.alloc(pairs * k);
        defer dqu0.free();
        var dsu0 = try t.alloc(pairs * 4);
        defer dsu0.free();
        var dsmu0 = try t.alloc(pairs * 4);
        defer dsmu0.free();
        _ = try w4a8.moeRotInSubMs(&t.on, .{
            .x = at(dx),
            .x_kind = 2,
            .items = at(dit),
            .item_count = at(dic),
            .members = at(dmem),
            .suh_g = at(dsg),
            .suh_u = at(dsu),
            .xg_q = at(dqg0),
            .xg_scale = at(dsg0),
            .xg_sum = at(dsm0),
            .xu_q = at(dqu0),
            .xu_scale = at(dsu0),
            .xu_sum = at(dsmu0),
            .k = k,
            .x_div = top_k,
            .item_start = 0,
        }, cap, pairs, t.stream.handle);

        var dqg1 = try t.alloc(pairs * k);
        defer dqg1.free();
        var dsg1 = try t.alloc(pairs * 4);
        defer dsg1.free();
        var dqu1 = try t.alloc(pairs * k);
        defer dqu1.free();
        var dsu1 = try t.alloc(pairs * 4);
        defer dsu1.free();
        _ = try m24.moeRotInTokSubMs(&t.on, .{
            .x = at(dx),
            .pick = at(dpick),
            .inv_pos = at(dinv),
            .suh_g = at(dsg),
            .suh_u = at(dsu),
            .xg_q = at(dqg1),
            .xg_scale = at(dsg1),
            .xg_sum = 0,
            .xu_q = at(dqu1),
            .xu_scale = at(dsu1),
            .xu_sum = 0,
            .m = m,
            .k = k,
            .experts = experts,
            .pick_stride = top_k,
            .top_k = top_k,
            .m0 = 0,
        }, t.stream.handle);
        try t.stream.synchronize();
        const qg0 = try rig.download(i8, dqg0);
        defer gpa.free(qg0);
        const qg1 = try rig.download(i8, dqg1);
        defer gpa.free(qg1);
        const qu0 = try rig.download(i8, dqu0);
        defer gpa.free(qu0);
        const qu1 = try rig.download(i8, dqu1);
        defer gpa.free(qu1);
        const scg0 = try rig.download(f32, dsg0);
        defer gpa.free(scg0);
        const scg1 = try rig.download(f32, dsg1);
        defer gpa.free(scg1);
        try std.testing.expectEqualSlices(i8, qg0, qg1);
        try std.testing.expectEqualSlices(i8, qu0, qu1);
        try std.testing.expectEqualSlices(f32, scg0, scg1);
    }

    // 2. prepackNbGroup + denseWideSubMs vs denseI8SubMs (M=300, K=512, N=384 odd nb!)
    {
        const m: usize = 300;
        const k: usize = 512;
        const n: usize = 384;
        const halves: u8 = 8;
        const x_bf = try gpa.alloc(u16, m * k);
        defer gpa.free(x_bf);
        for (x_bf) |*v| v.* = @intCast(@as(u32, @bitCast(@as(f32, @floatCast(rng.normal() * 0.5)))) >> 16);
        const suh = try gpa.alloc(u16, k);
        defer gpa.free(suh);
        const svh = try gpa.alloc(u16, n);
        defer gpa.free(svh);
        for (suh) |*v| v.* = @bitCast(@as(f16, if (rng.next() & 1 == 0) 1.0 else -1.0));
        for (svh) |*v| v.* = @bitCast(@as(f16, if (rng.next() & 1 == 0) 1.0 else -1.0));
        const raw_w = try gpa.alloc(u32, (k / 16) * (n / 16) * 32);
        defer gpa.free(raw_w);
        for (raw_w) |*v| v.* = @truncate(rng.next());
        const pk_w = try gpa.alloc(u32, raw_w.len);
        defer gpa.free(pk_w);
        @import("core").quant.exl3.packMul24Nb(std.mem.sliceAsBytes(raw_w), std.mem.sliceAsBytes(pk_w), k, n, halves);

        var dx = try t.upload(x_bf);
        defer dx.free();
        var dsuh = try t.upload(suh);
        defer dsuh.free();
        var dsvh = try t.upload(svh);
        defer dsvh.free();
        var dt_raw = try t.upload(raw_w);
        defer dt_raw.free();
        var dt_pk = try t.upload(pk_w);
        defer dt_pk.free();
        var dxq = try t.alloc(m * k);
        defer dxq.free();
        var dxsc = try t.alloc(m * 4);
        defer dxsc.free();
        var dxsm = try t.alloc(m * 4);
        defer dxsm.free();
        var dq = try t.alloc(k * n);
        defer dq.free();
        var dy0 = try t.alloc(m * n * 4);
        defer dy0.free();
        var dy1 = try t.alloc(m * n * 4);
        defer dy1.free();

        _ = try w4a8.rotInGroupSubMs(&t.on, .{
            .x = at(dx),
            .x_kind = 2,
            .suh = .{ at(dsuh), 0, 0, 0 },
            .xq = .{ at(dxq), 0, 0, 0 },
            .x_scale = .{ at(dxsc), 0, 0, 0 },
            .x_sum = .{ at(dxsm), 0, 0, 0 },
            .count = 1,
            .m = m,
            .k = k,
            .m0 = 0,
        }, t.stream.handle);

        const st_raw = exl3.stored(at(dt_raw), halves, n);
        try m24.denseI8SubMs(&t.on, halves, .{ .mat = .{
            .xq = at(dxq),
            .x_scale = at(dxsc),
            .x_sum = at(dxsm),
            .t = st_raw.words,
            .stride_k = @intCast(st_raw.stride_k),
            .stride_nb = @intCast(st_raw.stride_nb),
            .svh = at(dsvh),
            .y = at(dy0),
            .y_kind = 0,
            .n = n,
        }, .m = m, .k = k, .m0 = 0, .m_count = m, .nb0 = 0 }, t.stream.handle);

        const sk_pk: usize = 8 * 4 * @as(usize, halves);
        try m24.prepackNbGroup(&t.on, halves, .{
            .t = .{ at(dt_pk), 0, 0, 0 },
            .q = .{ at(dq), 0, 0, 0 },
            .stride_k = .{ @intCast(sk_pk), 0, 0, 0 },
            .n_nb = .{ @intCast(n / 128), 0, 0, 0 },
            .n_k32 = @intCast(k / 32),
            .count = 1,
        }, t.stream.handle);
        try m24.denseWideSubMs(&t.on, halves, .{ .mat = .{
            .xq = at(dxq),
            .x_scale = at(dxsc),
            .x_sum = 0,
            .t = at(dq),
            .stride_k = 0,
            .stride_nb = 0,
            .svh = at(dsvh),
            .y = at(dy1),
            .y_kind = 0,
            .n = n,
        }, .m = m, .k = k, .m0 = 0, .m_count = m, .nb0 = 0 }, t.stream.handle);
        try t.stream.synchronize();
        const y0 = try rig.download(f32, dy0);
        defer gpa.free(y0);
        const y1 = try rig.download(f32, dy1);
        defer gpa.free(y1);
        try std.testing.expectEqualSlices(f32, y0, y1);
    }

    // 3. prepackF16NbGroup (mixed K2=12 & K2=8) + ptw1.f16DenseGroupWideSubMs vs m24.denseF16SubMs (M=300, K=512, N={384, 256})
    {
        const m: usize = 300;
        const k: usize = 512;
        const n0: usize = 384;
        const n1: usize = 256;
        const xh_h = try gpa.alloc(u16, m * k);
        defer gpa.free(xh_h);
        for (xh_h) |*v| v.* = @bitCast(@as(f16, @floatCast(rng.normal() * 0.5)));
        const svh0 = try gpa.alloc(u16, n0);
        defer gpa.free(svh0);
        const svh1 = try gpa.alloc(u16, n1);
        defer gpa.free(svh1);
        for (svh0) |*v| v.* = @bitCast(@as(f16, if (rng.next() & 1 == 0) 1.0 else -1.0));
        for (svh1) |*v| v.* = @bitCast(@as(f16, if (rng.next() & 1 == 0) 1.0 else -1.0));
        const raw0 = try gpa.alloc(u32, (k / 16) * (n0 / 16) * 48);
        defer gpa.free(raw0);
        const raw1 = try gpa.alloc(u32, (k / 16) * (n1 / 16) * 32);
        defer gpa.free(raw1);
        for (raw0) |*v| v.* = @truncate(rng.next());
        for (raw1) |*v| v.* = @truncate(rng.next());
        const pk0 = try gpa.alloc(u32, raw0.len);
        defer gpa.free(pk0);
        const pk1 = try gpa.alloc(u32, raw1.len);
        defer gpa.free(pk1);
        @import("core").quant.exl3.packMul24Nb(std.mem.sliceAsBytes(raw0), std.mem.sliceAsBytes(pk0), k, n0, 12);
        @import("core").quant.exl3.packMul24Nb(std.mem.sliceAsBytes(raw1), std.mem.sliceAsBytes(pk1), k, n1, 8);

        var dxh = try t.upload(xh_h);
        defer dxh.free();
        var dsv0 = try t.upload(svh0);
        defer dsv0.free();
        var dsv1 = try t.upload(svh1);
        defer dsv1.free();
        var dr0 = try t.upload(raw0);
        defer dr0.free();
        var dr1 = try t.upload(raw1);
        defer dr1.free();
        var dp0 = try t.upload(pk0);
        defer dp0.free();
        var dp1 = try t.upload(pk1);
        defer dp1.free();
        var db0 = try t.alloc(k * n0 * 2);
        defer db0.free();
        var db1 = try t.alloc(k * n1 * 2);
        defer db1.free();
        var dy0_ref = try t.alloc(m * n0 * 2);
        defer dy0_ref.free();
        var dy1_ref = try t.alloc(m * n1 * 2);
        defer dy1_ref.free();
        var dy0_got = try t.alloc(m * n0 * 2);
        defer dy0_got.free();
        var dy1_got = try t.alloc(m * n1 * 2);
        defer dy1_got.free();

        const st0 = exl3.stored(at(dr0), 12, n0);
        const st1 = exl3.stored(at(dr1), 8, n1);
        try m24.denseF16SubMs(&t.on, 12, .{
            .xh = at(dxh),
            .t = st0.words,
            .stride_k = @intCast(st0.stride_k),
            .stride_nb = @intCast(st0.stride_nb),
            .svh = at(dsv0),
            .y = at(dy0_ref),
            .y_kind = 2,
            .m = m,
            .k = k,
            .n = n0,
            .m0 = 0,
            .m_count = m,
            .nb0 = 0,
        }, t.stream.handle);
        try m24.denseF16SubMs(&t.on, 8, .{
            .xh = at(dxh),
            .t = st1.words,
            .stride_k = @intCast(st1.stride_k),
            .stride_nb = @intCast(st1.stride_nb),
            .svh = at(dsv1),
            .y = at(dy1_ref),
            .y_kind = 2,
            .m = m,
            .k = k,
            .n = n1,
            .m0 = 0,
            .m_count = m,
            .nb0 = 0,
        }, t.stream.handle);

        try m24.prepackF16NbGroup(&t.on, 12, .{
            .t = .{ at(dp0), 0, 0, 0 },
            .b = .{ at(db0), 0, 0, 0 },
            .stride_k = .{ @intCast(8 * 4 * 12), 0, 0, 0 },
            .n_nb = .{ @intCast(n0 / 128), 0, 0, 0 },
            .n_k16 = @intCast(k / 16),
            .count = 1,
        }, t.stream.handle);
        try m24.prepackF16NbGroup(&t.on, 8, .{
            .t = .{ at(dp1), 0, 0, 0 },
            .b = .{ at(db1), 0, 0, 0 },
            .stride_k = .{ @intCast(8 * 4 * 8), 0, 0, 0 },
            .n_nb = .{ @intCast(n1 / 128), 0, 0, 0 },
            .n_k16 = @intCast(k / 16),
            .count = 1,
        }, t.stream.handle);
        var fmats: [pre.max_group]pre.DenseMat = @splat(std.mem.zeroes(pre.DenseMat));
        fmats[0] = .{ .xh = at(dxh), .t = at(db0), .stride_k = 0, .stride_nb = 0, .svh = at(dsv0), .y = at(dy0_got), .y_kind = 2, .n = n0 };
        fmats[1] = .{ .xh = at(dxh), .t = at(db1), .stride_k = 0, .stride_nb = 0, .svh = at(dsv1), .y = at(dy1_got), .y_kind = 2, .n = n1 };
        _ = try ptw1.f16DenseGroupWideSubMs(&t.on, 12, .{
            .mats = fmats,
            .count = 2,
            .m = m,
            .k = k,
            .m0 = 0,
            .m_count = m,
            .nb0 = 0,
        }, t.stream.handle);
        try t.stream.synchronize();
        const r0 = try rig.download(u16, dy0_ref);
        defer gpa.free(r0);
        const g0 = try rig.download(u16, dy0_got);
        defer gpa.free(g0);
        const r1 = try rig.download(u16, dy1_ref);
        defer gpa.free(r1);
        const g1 = try rig.download(u16, dy1_got);
        defer gpa.free(g1);
        try std.testing.expectEqualSlices(u16, r0, g0);
        try std.testing.expectEqualSlices(u16, r1, g1);
    }

    // 4. denseHcWideSubMs vs denseI8SubMs + hcBranchSq (planar h layout, M=260, K=512, N=384)
    {
        const m: usize = 260;
        const k: usize = 512;
        const n: usize = 384;
        const streams: usize = 4;
        const halves: u8 = 8;
        const row_stride = n + 128;
        const stream_stride = m * row_stride + 256;
        const xq_h = try gpa.alloc(i8, m * k);
        defer gpa.free(xq_h);
        for (xq_h) |*v| v.* = @intCast(@as(i32, @intCast(rng.next() % 255)) - 127);
        const xsc_h = try gpa.alloc(f32, m);
        defer gpa.free(xsc_h);
        for (xsc_h) |*v| v.* = 0.02;
        const svh = try gpa.alloc(u16, n);
        defer gpa.free(svh);
        for (svh) |*v| v.* = @bitCast(@as(f16, if (rng.next() & 1 == 0) 1.0 else -1.0));
        const raw_w = try gpa.alloc(u32, (k / 16) * (n / 16) * 32);
        defer gpa.free(raw_w);
        for (raw_w) |*v| v.* = @truncate(rng.next());
        const pk_w = try gpa.alloc(u32, raw_w.len);
        defer gpa.free(pk_w);
        @import("core").quant.exl3.packMul24Nb(std.mem.sliceAsBytes(raw_w), std.mem.sliceAsBytes(pk_w), k, n, halves);
        const h_init = try gpa.alloc(u16, streams * stream_stride);
        defer gpa.free(h_init);
        @memset(h_init, 0);
        for (0..streams) |st_i| for (0..m) |r_i| for (0..n) |c_i| {
            h_init[st_i * stream_stride + r_i * row_stride + c_i] = @intCast(@as(u32, @bitCast(@as(f32, @floatCast(rng.normal() * 0.5)))) >> 16);
        };
        const inj_h = try gpa.alloc(u16, m * streams);
        defer gpa.free(inj_h);
        for (inj_h) |*v| v.* = @intCast(@as(u32, @bitCast(@as(f32, @floatCast(rng.normal() * 0.3)))) >> 16);

        var dxq = try t.upload(xq_h);
        defer dxq.free();
        var dxsc = try t.upload(xsc_h);
        defer dxsc.free();
        var dsvh = try t.upload(svh);
        defer dsvh.free();
        var dtr = try t.upload(raw_w);
        defer dtr.free();
        var dtp = try t.upload(pk_w);
        defer dtp.free();
        var dq = try t.alloc(k * n);
        defer dq.free();
        var dh0 = try t.upload(h_init);
        defer dh0.free();
        var dh1 = try t.upload(h_init);
        defer dh1.free();
        var dinj = try t.upload(inj_h);
        defer dinj.free();
        var dy = try t.alloc(m * n * 2);
        defer dy.free();
        var dp0 = try t.alloc(m * streams * (n / 128) * 4);
        defer dp0.free();
        var dp1 = try t.alloc(m * streams * (n / 128) * 4);
        defer dp1.free();

        const st_raw = exl3.stored(at(dtr), halves, n);
        try m24.denseI8SubMs(&t.on, halves, .{ .mat = .{
            .xq = at(dxq),
            .x_scale = at(dxsc),
            .x_sum = 0,
            .t = st_raw.words,
            .stride_k = @intCast(st_raw.stride_k),
            .stride_nb = @intCast(st_raw.stride_nb),
            .svh = at(dsvh),
            .y = at(dy),
            .y_kind = 2,
            .n = n,
        }, .m = m, .k = k, .m0 = 0, .m_count = m, .nb0 = 0 }, t.stream.handle);
        try fus.hcBranchSq(&t.on, .{
            .h = at(dh0),
            .branch = at(dy),
            .inject = at(dinj),
            .part_sq = at(dp0),
            .kind = 2,
            .m = m,
            .d = n,
            .streams = streams,
            .m0 = 0,
            .h_row_stride = row_stride,
            .h_stream_stride = stream_stride,
        }, m, t.stream.handle);

        try m24.prepackNbGroup(&t.on, halves, .{
            .t = .{ at(dtp), 0, 0, 0 },
            .q = .{ at(dq), 0, 0, 0 },
            .stride_k = .{ @intCast(8 * 4 * @as(usize, halves)), 0, 0, 0 },
            .n_nb = .{ @intCast(n / 128), 0, 0, 0 },
            .n_k32 = @intCast(k / 32),
            .count = 1,
        }, t.stream.handle);
        try m24.denseHcWideSubMs(&t.on, halves, .{
            .xq = at(dxq),
            .x_scale = at(dxsc),
            .x_sum = 0,
            .t = at(dq),
            .stride_k = 0,
            .stride_nb = 0,
            .svh = at(dsvh),
            .h = at(dh1),
            .inject = at(dinj),
            .part_sq = at(dp1),
            .kind = 2,
            .streams = streams,
            .m = m,
            .k = k,
            .n = n,
            .m0 = 0,
            .m_count = m,
            .nb0 = 0,
            .h_row_stride = row_stride,
            .h_stream_stride = stream_stride,
        }, t.stream.handle);
        try t.stream.synchronize();
        const h0 = try rig.download(u16, dh0);
        defer gpa.free(h0);
        const h1 = try rig.download(u16, dh1);
        defer gpa.free(h1);
        const p0 = try rig.download(f32, dp0);
        defer gpa.free(p0);
        const p1 = try rig.download(f32, dp1);
        defer gpa.free(p1);
        try std.testing.expectEqualSlices(u16, h0, h1);
        try std.testing.expectEqualSlices(f32, p0, p1);
    }
}
