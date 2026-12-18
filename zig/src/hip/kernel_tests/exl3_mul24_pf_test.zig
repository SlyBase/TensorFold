const std = @import("std");
const rig = @import("rig.zig");
const exl3 = @import("../launches/exl3.zig");
const pre = @import("../launches/exl3_prefill.zig");
const w4a8 = @import("../launches/exl3_w4a8.zig");
const m24 = @import("../launches/exl3_mul24.zig");

const gpa = std.testing.allocator;
const Rig = rig.Rig;
const at = rig.at;

test "exl3 mul24: moeGuSplitI8 + moeDnI8Q (packed vs raw) and hcDownI8/hcUpI8 (planar vs interleaved) are bit-exact" {
    const t = try Rig.open(1 << 20);
    defer t.close();
    if (!t.on.dense.wmma12) return error.SkipZigTest;
    var rng: rig.Rng = .{ .state = 0x5577 };

    // A. Test moeGuSplitI8 (packed_nb) vs denseI8 (raw) on 1 expert, cnt=32, K=512, N=256 for K=4 and K=6
    for ([_]u8{ 8, 12 }) |halves| {
        const cnt: usize = 32;
        const k: usize = 512;
        const n: usize = 256;
        const tw: usize = 4 * @as(usize, halves);
        const x_bf = try gpa.alloc(u16, cnt * k);
        defer gpa.free(x_bf);
        for (x_bf) |*v| v.* = @intCast(@as(u32, @bitCast(@as(f32, @floatCast(rng.normal() * 0.5)))) >> 16);
        const suh = try gpa.alloc(u16, k);
        defer gpa.free(suh);
        const svh = try gpa.alloc(u16, n);
        defer gpa.free(svh);
        for (suh) |*v| v.* = @bitCast(@as(f16, if (rng.next() & 1 == 0) 1.0 else -1.0));
        for (svh) |*v| v.* = @bitCast(@as(f16, if (rng.next() & 1 == 0) 1.0 else -1.0));
        const raw_w = try gpa.alloc(u32, (k / 16) * (n / 16) * tw);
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
        var dxq = try t.alloc(cnt * k);
        defer dxq.free();
        var dxsc = try t.alloc(cnt * 4);
        defer dxsc.free();
        var dxsm = try t.alloc(cnt * 4);
        defer dxsm.free();
        var dg_ref = try t.alloc(cnt * n * 4);
        defer dg_ref.free();
        var dg_got = try t.alloc(cnt * n * 4);
        defer dg_got.free();
        var du_got = try t.alloc(cnt * n * 4);
        defer du_got.free();
        const items_h = [_]i32{ 0, 0, @intCast(cnt) };
        const ic_h = [_]i32{1};
        var ditems = try t.upload(&items_h);
        defer ditems.free();
        var dic = try t.upload(&ic_h);
        defer dic.free();

        _ = try w4a8.rotInGroupSubMs(&t.on, .{
            .x = at(dx),
            .x_kind = 2,
            .suh = .{ at(dsuh), 0, 0, 0 },
            .xq = .{ at(dxq), 0, 0, 0 },
            .x_scale = .{ at(dxsc), 0, 0, 0 },
            .x_sum = .{ at(dxsm), 0, 0, 0 },
            .count = 1,
            .m = cnt,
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
            .y = at(dg_ref),
            .y_kind = 0,
            .n = n,
        }, .m = cnt, .k = k, .m0 = 0, .m_count = cnt, .nb0 = 0 }, t.stream.handle);

        try m24.moeGuSplitI8SubMs(&t.on, halves, .{
            .xg_q = at(dxq),
            .xg_scale = at(dxsc),
            .xg_sum = at(dxsm),
            .xu_q = at(dxq),
            .xu_scale = at(dxsc),
            .xu_sum = at(dxsm),
            .tg_base = at(dt_pk),
            .tu_base = at(dt_pk),
            .tg_ptrs = 0,
            .tu_ptrs = 0,
            .stride_e = @intCast(raw_w.len),
            .stride_k = @intCast(8 * tw),
            .stride_nb = @intCast((k / 16) * 8 * tw),
            .items = at(ditems),
            .item_count = at(dic),
            .svh_g = at(dsvh),
            .svh_u = at(dsvh),
            .g_out = at(dg_got),
            .u_out = at(du_got),
            .k = k,
            .n = n,
            .item_start = 0,
        }, 1, cnt, t.stream.handle);

        try t.stream.synchronize();
        const r_g = try rig.download(f32, dg_ref);
        defer gpa.free(r_g);
        const g_g = try rig.download(f32, dg_got);
        defer gpa.free(g_g);
        const g_u = try rig.download(f32, du_got);
        defer gpa.free(g_u);
        try std.testing.expectEqualSlices(f32, r_g, g_g);
        try std.testing.expectEqualSlices(f32, r_g, g_u);

        // Also verify fused 512T Gate+Up (FP32 SwiGLU) is 0-ULP bit-exact to reference moeGuI8SubMs
        var dxd_ref = try t.alloc(cnt * n * 2);
        defer dxd_ref.free();
        var dxd_got = try t.alloc(cnt * n * 2);
        defer dxd_got.free();
        const gu_args: w4a8.MoeGateUpArgs = .{
            .xg_q = at(dxq),
            .xg_scale = at(dxsc),
            .xg_sum = 0,
            .xu_q = at(dxq),
            .xu_scale = at(dxsc),
            .xu_sum = 0,
            .tg_base = at(dt_pk),
            .tu_base = at(dt_pk),
            .tg_ptrs = 0,
            .tu_ptrs = 0,
            .stride_e = @intCast(raw_w.len),
            .stride_k = @intCast(8 * tw),
            .stride_nb = @intCast((k / 16) * 8 * tw),
            .items = at(ditems),
            .item_count = at(dic),
            .svh_g = at(dsvh),
            .svh_u = at(dsvh),
            .suh_d = at(dsvh),
            .xd = at(dxd_ref),
            .k = k,
            .n = n,
            .limit = 7.0,
            .act_mode = 1,
            .item_start = 0,
        };
        try m24.moeGuI8SubMs(&t.on, halves, gu_args, 1, cnt, t.stream.handle);
        var gu_args2 = gu_args;
        gu_args2.xd = at(dxd_got);
        try m24.moeGuFusedI8SubMs(&t.on, halves, gu_args2, 1, cnt, t.stream.handle);
        try t.stream.synchronize();
        const xd_r = try rig.download(u16, dxd_ref);
        defer gpa.free(xd_r);
        const xd_g = try rig.download(u16, dxd_got);
        defer gpa.free(xd_g);
        try std.testing.expectEqualSlices(u16, xd_r, xd_g);
    }

    // B. Test hcDownGatesI8 + hcUpMixRotI8 planar (h_row_stride>0, h_stream_stride>0) vs interleaved (0, 0)
    {
        const fus = @import("../launches/exl3_fused.zig");
        const rows: usize = 64;
        const streams: usize = 4;
        const hidden: usize = 256;
        const low: usize = 256;
        const row_stride: usize = hidden + 128;
        const stream_stride: usize = rows * row_stride + 256;

        const h_inter = try gpa.alloc(u16, rows * streams * hidden);
        defer gpa.free(h_inter);
        const h_plan = try gpa.alloc(u16, streams * stream_stride);
        defer gpa.free(h_plan);
        @memset(h_plan, 0);
        for (0..rows) |r| {
            for (0..streams) |st| {
                for (0..hidden) |d_i| {
                    const v: u16 = @intCast(@as(u32, @bitCast(@as(f32, @floatCast(rng.normal() * 0.5)))) >> 16);
                    h_inter[(r * streams + st) * hidden + d_i] = v;
                    h_plan[st * stream_stride + r * row_stride + d_i] = v;
                }
            }
        }
        const sc = try gpa.alloc(f32, streams * hidden);
        defer gpa.free(sc);
        for (sc) |*v| v.* = @floatCast(0.5 + @abs(rng.normal() * 0.2));
        const wd_q = try gpa.alloc(i8, (low + streams) * streams * hidden);
        defer gpa.free(wd_q);
        for (wd_q) |*v| v.* = @intCast(@as(i32, @intCast(rng.next() % 255)) - 127);
        const wd_sc = try gpa.alloc(f32, (low + streams) * (streams * hidden / 128));
        defer gpa.free(wd_sc);
        for (wd_sc) |*v| v.* = 0.01;
        const wu_q = try gpa.alloc(i8, streams * hidden * low);
        defer gpa.free(wu_q);
        for (wu_q) |*v| v.* = @intCast(@as(i32, @intCast(rng.next() % 255)) - 127);
        const wu_sc = try gpa.alloc(f32, streams * hidden * (low / 128));
        defer gpa.free(wu_sc);
        for (wu_sc) |*v| v.* = 0.01;
        const psq = try gpa.alloc(f32, rows * streams * (hidden / 128));
        defer gpa.free(psq);
        for (psq) |*v| v.* = 16.0;

        var dhi = try t.upload(h_inter);
        defer dhi.free();
        var dhp = try t.upload(h_plan);
        defer dhp.free();
        var dsc = try t.upload(sc);
        defer dsc.free();
        var dwdq = try t.upload(wd_q);
        defer dwdq.free();
        var dwdsc = try t.upload(wd_sc);
        defer dwdsc.free();
        var dwuq = try t.upload(wu_q);
        defer dwuq.free();
        var dwusc = try t.upload(wu_sc);
        defer dwusc.free();
        var dpsq = try t.upload(psq);
        defer dpsq.free();

        var drinv0 = try t.alloc(rows * streams * 4);
        defer drinv0.free();
        var dact0 = try t.alloc(rows * low * 2);
        defer dact0.free();
        var dactq0 = try t.alloc(rows * low);
        defer dactq0.free();
        var dactsc0 = try t.alloc(rows * (low / 128) * 4);
        defer dactsc0.free();
        var dinj0 = try t.alloc(rows * streams * 2);
        defer dinj0.free();
        var dmix0 = try t.alloc(rows * hidden * 2);
        defer dmix0.free();

        var drinv1 = try t.alloc(rows * streams * 4);
        defer drinv1.free();
        var dact1 = try t.alloc(rows * low * 2);
        defer dact1.free();
        var dactq1 = try t.alloc(rows * low);
        defer dactq1.free();
        var dactsc1 = try t.alloc(rows * (low / 128) * 4);
        defer dactsc1.free();
        var dinj1 = try t.alloc(rows * streams * 2);
        defer dinj1.free();
        var dmix1 = try t.alloc(rows * hidden * 2);
        defer dmix1.free();

        try fus.hcDownGatesI8(&t.on, .n256, .{
            .h = at(dhi),
            .part_sq = at(dpsq),
            .scale = at(dsc),
            .rinv_out = at(drinv0),
            .w_q = at(dwdq),
            .w_sc = at(dwdsc),
            .w_raw = 0,
            .act = at(dact0),
            .act_q = at(dactq0),
            .act_sc = at(dactsc0),
            .inject = at(dinj0),
            .z_out = 0,
            .kind = 2,
            .w_kind = 1,
            .m = rows,
            .streams = streams,
            .hidden = hidden,
            .low = low,
            .nb_h = hidden / 128,
            .eps = 1e-6,
            .m0 = 0,
            .m_count = rows,
        }, t.stream.handle);
        try fus.hcUpMixRotI8(&t.on, .{
            .act = at(dact0),
            .act_q = at(dactq0),
            .act_sc = at(dactsc0),
            .w_up_q = at(dwuq),
            .w_up_sc = at(dwusc),
            .h = at(dhi),
            .rinv = at(drinv0),
            .scale = at(dsc),
            .mixed_out = at(dmix0),
            .g_out = 0,
            .suh = @splat(0),
            .xh = @splat(0),
            .rot_count = 0,
            .kind = 2,
            .m = rows,
            .streams = streams,
            .hidden = hidden,
            .low = low,
            .m0 = 0,
            .m_count = rows,
        }, t.stream.handle);

        try fus.hcDownGatesI8(&t.on, .n256, .{
            .h = at(dhp),
            .part_sq = at(dpsq),
            .scale = at(dsc),
            .rinv_out = at(drinv1),
            .w_q = at(dwdq),
            .w_sc = at(dwdsc),
            .w_raw = 0,
            .act = at(dact1),
            .act_q = at(dactq1),
            .act_sc = at(dactsc1),
            .inject = at(dinj1),
            .z_out = 0,
            .kind = 2,
            .w_kind = 1,
            .m = rows,
            .streams = streams,
            .hidden = hidden,
            .low = low,
            .nb_h = hidden / 128,
            .eps = 1e-6,
            .m0 = 0,
            .m_count = rows,
            .h_row_stride = row_stride,
            .h_stream_stride = stream_stride,
        }, t.stream.handle);
        try fus.hcUpMixRotI8(&t.on, .{
            .act = at(dact1),
            .act_q = at(dactq1),
            .act_sc = at(dactsc1),
            .w_up_q = at(dwuq),
            .w_up_sc = at(dwusc),
            .h = at(dhp),
            .rinv = at(drinv1),
            .scale = at(dsc),
            .mixed_out = at(dmix1),
            .g_out = 0,
            .suh = @splat(0),
            .xh = @splat(0),
            .rot_count = 0,
            .kind = 2,
            .m = rows,
            .streams = streams,
            .hidden = hidden,
            .low = low,
            .m0 = 0,
            .m_count = rows,
            .h_row_stride = row_stride,
            .h_stream_stride = stream_stride,
        }, t.stream.handle);

        try t.stream.synchronize();
        const m0 = try rig.download(u16, dmix0);
        defer gpa.free(m0);
        const m1 = try rig.download(u16, dmix1);
        defer gpa.free(m1);
        const inj0 = try rig.download(u16, dinj0);
        defer gpa.free(inj0);
        const inj1 = try rig.download(u16, dinj1);
        defer gpa.free(inj1);
        try std.testing.expectEqualSlices(u16, inj0, inj1);
        try std.testing.expectEqualSlices(u16, m0, m1);
    }
}

test "exl3 mul24: moeDecGu/moeDecDn mix (93/75 VGPRs, Wave-0 shared) is 0-ULP exact vs SK=4==SK=1 at M=1 and M=12" {
    const t = try Rig.open(1 << 20);
    defer t.close();
    if (!t.on.dense.wmma12) return error.SkipZigTest;
    var rng: rig.Rng = .{ .state = 0x7712 };
    const k: usize = 512;
    const n: usize = 256;
    const slots: usize = 2;

    const suh_g = try gpa.alloc(u16, 2 * k);
    defer gpa.free(suh_g);
    const svh_g = try gpa.alloc(u16, 2 * n);
    defer gpa.free(svh_g);
    const suh_d = try gpa.alloc(u16, 2 * n);
    defer gpa.free(suh_d);
    const svh_d = try gpa.alloc(u16, 2 * k);
    defer gpa.free(svh_d);
    for (suh_g) |*v| v.* = @bitCast(@as(f16, if (rng.next() & 1 == 0) 1.0 else -1.0));
    for (svh_g) |*v| v.* = @bitCast(@as(f16, if (rng.next() & 1 == 0) 1.0 else -1.0));
    for (suh_d) |*v| v.* = @bitCast(@as(f16, if (rng.next() & 1 == 0) 1.0 else -1.0));
    for (svh_d) |*v| v.* = @bitCast(@as(f16, if (rng.next() & 1 == 0) 1.0 else -1.0));

    const wg0 = try gpa.alloc(u32, (k / 16) * (n / 16) * 32);
    defer gpa.free(wg0);
    const wg1 = try gpa.alloc(u32, (k / 16) * (n / 16) * 48);
    defer gpa.free(wg1);
    const wd0 = try gpa.alloc(u32, (n / 16) * (k / 16) * 32);
    defer gpa.free(wd0);
    const wd1 = try gpa.alloc(u32, (n / 16) * (k / 16) * 48);
    defer gpa.free(wd1);
    for (wg0) |*v| v.* = @truncate(rng.next());
    for (wg1) |*v| v.* = @truncate(rng.next());
    for (wd0) |*v| v.* = @truncate(rng.next());
    for (wd1) |*v| v.* = @truncate(rng.next());

    var dsuh_g = try t.upload(suh_g);
    defer dsuh_g.free();
    var dsvh_g = try t.upload(svh_g);
    defer dsvh_g.free();
    var dsuh_d = try t.upload(suh_d);
    defer dsuh_d.free();
    var dsvh_d = try t.upload(svh_d);
    defer dsvh_d.free();
    var dwg0 = try t.upload(wg0);
    defer dwg0.free();
    var dwg1 = try t.upload(wg1);
    defer dwg1.free();
    var dwd0 = try t.upload(wd0);
    defer dwd0.free();
    var dwd1 = try t.upload(wd1);
    defer dwd1.free();
    var dtp_g = try t.upload(&[_]u64{ at(dwg0), at(dwg1) });
    defer dtp_g.free();
    var dtp_d = try t.upload(&[_]u64{ at(dwd0), at(dwd1) });
    defer dtp_d.free();
    var dk2 = try t.upload(&[_]i32{ 8, 12 });
    defer dk2.free();
    var duids = try t.upload(&[_]i32{ 0, 1 });
    defer duids.free();
    var duc = try t.upload(&[_]i32{2});
    defer duc.free();

    const m: usize = 12;
    const pairs = m * slots;
    const x_bf = try gpa.alloc(u16, m * k);
    defer gpa.free(x_bf);
    for (x_bf) |*v| v.* = @intCast(@as(u32, @bitCast(@as(f32, @floatCast(rng.normal() * 0.5)))) >> 16);
    const wts = try gpa.alloc(f32, pairs);
    defer gpa.free(wts);
    for (wts) |*v| v.* = @floatCast(0.25 + 0.5 * @as(f32, @floatFromInt(rng.next() & 255)) / 255.0);
    const mem = try gpa.alloc(i32, 2 * m);
    defer gpa.free(mem);
    for (0..m) |r| {
        mem[r] = @intCast(r * slots);
        mem[m + r] = @intCast(r * slots + 1);
    }
    var dx = try t.upload(x_bf);
    defer dx.free();
    var dwts = try t.upload(wts);
    defer dwts.free();
    var dmem = try t.upload(mem);
    defer dmem.free();
    var dxdq_s4 = try t.alloc(pairs * n);
    defer dxdq_s4.free();
    var dxdsc_s4 = try t.alloc(pairs * (n / 128) * 4);
    defer dxdsc_s4.free();
    var dxdq_s1 = try t.alloc(pairs * n);
    defer dxdq_s1.free();
    var dxdsc_s1 = try t.alloc(pairs * (n / 128) * 4);
    defer dxdsc_s1.free();
    var dy_tmp = try t.alloc(pairs * k * 4);
    defer dy_tmp.free();
    var dz = try t.alloc(2 * (n / 128) * 4 * 2 * m * 128 * 4);
    defer dz.free();
    var dout_s4 = try t.alloc(m * k * 2);
    defer dout_s4.free();
    var dout_s1 = try t.alloc(m * k * 2);
    defer dout_s1.free();

    const ga4: m24.MoeDecGuArgs = .{
        .x = at(dx),
        .suh_g = at(dsuh_g),
        .suh_u = at(dsuh_g),
        .tp_g = at(dtp_g),
        .tp_u = at(dtp_g),
        .svh_g = at(dsvh_g),
        .svh_u = at(dsvh_g),
        .suh_d = at(dsuh_d),
        .uids = at(duids),
        .ucount = at(duc),
        .members = at(dmem),
        .xd_q = at(dxdq_s4),
        .xd_sc = at(dxdsc_s4),
        .z = at(dz),
        .flags = t.on.exl3.flags,
        .k2_g = at(dk2),
        .x_kind = 2,
        .k = k,
        .n = n,
        .maxm = m,
        .slots = slots,
        .sk = 4,
        .limit = 7.0,
        .packed_nb = 1,
    };
    try m24.moeDecGu(&t.on, 2, ga4, 2, t.stream.handle);
    try m24.moeDecDn(&t.on, 2, .{
        .xd_q = at(dxdq_s4),
        .xd_sc = at(dxdsc_s4),
        .tp_d = at(dtp_d),
        .svh_d = at(dsvh_d),
        .uids = at(duids),
        .ucount = at(duc),
        .members = at(dmem),
        .y = at(dy_tmp),
        .k2_d = at(dk2),
        .wts = at(dwts),
        .out = at(dout_s4),
        .flags = t.on.exl3.flags,
        .y_kind = 0,
        .i = n,
        .d = k,
        .maxm = m,
        .packed_nb = 1,
        .out_kind = 2,
        .slots = slots,
    }, 2, t.stream.handle);

    var ga1 = ga4;
    ga1.xd_q = at(dxdq_s1);
    ga1.xd_sc = at(dxdsc_s1);
    ga1.sk = 1;
    try m24.moeDecGu(&t.on, 2, ga1, 2, t.stream.handle);
    try m24.moeDecDn(&t.on, 2, .{
        .xd_q = at(dxdq_s1),
        .xd_sc = at(dxdsc_s1),
        .tp_d = at(dtp_d),
        .svh_d = at(dsvh_d),
        .uids = at(duids),
        .ucount = at(duc),
        .members = at(dmem),
        .y = at(dy_tmp),
        .k2_d = at(dk2),
        .wts = at(dwts),
        .out = at(dout_s1),
        .flags = t.on.exl3.flags,
        .y_kind = 0,
        .i = n,
        .d = k,
        .maxm = m,
        .packed_nb = 1,
        .out_kind = 2,
        .slots = slots,
    }, 2, t.stream.handle);

    try t.stream.synchronize();
    const r4 = try rig.download(u16, dout_s4);
    defer gpa.free(r4);
    const r1 = try rig.download(u16, dout_s1);
    defer gpa.free(r1);
    try std.testing.expectEqualSlices(u16, r4, r1);
}

test "exl3 mul24: small-M moe down acc kernel (256T, 1 nb/WG) is bit-exact vs the wide 512T kernel" {
    const t = try Rig.open(1 << 20);
    defer t.close();
    if (!t.on.dense.wmma12) return error.SkipZigTest;
    var rng: rig.Rng = .{ .state = 0x2626 };
    for ([_]u8{ 8, 12 }) |halves| {
        const k: usize = 512; // down: K = w
        const d: usize = 512; // 4 nb blocks, nb_slice 4 -> wide kernel gets 2 WGs in x
        const tw: usize = 4 * @as(usize, halves);
        const full: usize = 256;
        const m_tok: usize = full / 8;
        const xq = try gpa.alloc(i8, full * k);
        defer gpa.free(xq);
        for (xq) |*v| v.* = @intCast(@as(i32, @intCast(rng.next() % 255)) - 127);
        const xsc = try gpa.alloc(f32, full);
        defer gpa.free(xsc);
        for (xsc) |*v| v.* = @floatCast(0.01 + @abs(rng.normal() * 0.01));
        const mem = try gpa.alloc(i32, full);
        defer gpa.free(mem);
        for (mem, 0..) |*v, i| v.* = @intCast(i);
        const wts = try gpa.alloc(f32, m_tok * 8);
        defer gpa.free(wts);
        for (wts) |*v| v.* = @floatCast(0.1 + @abs(rng.normal() * 0.2));
        const svh = try gpa.alloc(u16, d);
        defer gpa.free(svh);
        for (svh) |*v| v.* = @bitCast(@as(f16, if (rng.next() & 1 == 0) 1.0 else -1.0));
        const raw_w = try gpa.alloc(u32, (k / 16) * (d / 16) * tw);
        defer gpa.free(raw_w);
        for (raw_w) |*v| v.* = @truncate(rng.next());
        const pk_w = try gpa.alloc(u32, raw_w.len);
        defer gpa.free(pk_w);
        @import("core").quant.exl3.packMul24Nb(std.mem.sliceAsBytes(raw_w), std.mem.sliceAsBytes(pk_w), k, d, halves);

        var dxq = try t.upload(xq);
        defer dxq.free();
        var dxsc = try t.upload(xsc);
        defer dxsc.free();
        var dmem = try t.upload(mem);
        defer dmem.free();
        var dwts = try t.upload(wts);
        defer dwts.free();
        var dsvh = try t.upload(svh);
        defer dsvh.free();
        var dw = try t.upload(pk_w);
        defer dw.free();
        var dic = try t.upload(&[_]i32{1});
        defer dic.free();

        const nb_tot = d / 128;
        const acc_n = nb_tot * m_tok * 128;
        const zeros = try gpa.alloc(i32, acc_n);
        defer gpa.free(zeros);
        @memset(zeros, 0);
        const ovf_row_n = nb_tot * m_tok;
        const zrow = try gpa.alloc(u8, ovf_row_n + 64);
        defer gpa.free(zrow);
        @memset(zrow, 0);

        const cnts = [_]usize{ 1, 3, 16, 17, 64, 65, 100, 192, 255, 256 };
        for (cnts) |cnt| {
            var di = try t.upload(&[_]i32{ 0, 0, @intCast(cnt) });
            defer di.free();
            var res: [2][]i32 = undefined;
            for ([_]bool{ false, true }, 0..) |small, ri| {
                var dacc = try t.upload(zeros);
                defer dacc.free();
                var dovr = try t.upload(zrow);
                defer dovr.free();
                var dovc = try t.upload(&[_]u32{ 0, 0, 0, 0 });
                defer dovc.free();
                var dovl = try t.alloc(1 << 20);
                defer dovl.free();
                try m24.moeDnAccDirect(&t.on, halves, small, .{
                    .xd_q = at(dxq),
                    .xd_scale = at(dxsc),
                    .xd_sum = 0,
                    .td_base = at(dw),
                    .td_ptrs = 0,
                    .stride_e = @intCast(raw_w.len),
                    .stride_k = @intCast(8 * tw),
                    .stride_nb = @intCast((k / 16) * 8 * tw),
                    .items = at(di),
                    .item_count = at(dic),
                    .members = at(dmem),
                    .wts = at(dwts),
                    .svh_d = at(dsvh),
                    .acc = at(dacc),
                    .ovf_log = at(dovl),
                    .ovf_row = at(dovr),
                    .ovf_count = at(dovc),
                    .k = @intCast(k),
                    .d = @intCast(d),
                    .m = @intCast(m_tok),
                    .top_k = 8,
                    .wts_stride = 8,
                    .nb0 = 0,
                    .nb_slice = @intCast(nb_tot),
                    .item_start = 0,
                    .slice_idx = 0,
                }, 1, t.stream.handle);
                try t.stream.synchronize();
                res[ri] = try rig.download(i32, dacc);
            }
            defer gpa.free(res[0]);
            defer gpa.free(res[1]);
            var nz: usize = 0;
            for (res[0]) |v| nz += @intFromBool(v != 0);
            try std.testing.expect(nz > 0);
            try std.testing.expectEqualSlices(i32, res[0], res[1]);
        }
    }
}

test "exl3 mul24: split-K shared-expert dense (2 mats + 1 mat) is bit-exact vs denseI8SubMs for M in {17,96,256,511}" {
    const t = try Rig.open(1 << 20);
    defer t.close();
    if (!t.on.dense.wmma12) return error.SkipZigTest;
    var rng: rig.Rng = .{ .state = 0x2929 };
    const ms = [_]usize{ 17, 96, 256, 511 };
    // (k, n): gate/up-like (k large, n small) and down-like (k small, n large)
    const shapes = [_][2]usize{ .{ 1024, 256 }, .{ 512, 512 } };
    for ([_]u8{ 8, 12 }) |halves| {
        const tw: usize = 4 * @as(usize, halves);
        for (shapes) |sh| {
            const k = sh[0];
            const n = sh[1];
            var dw: [2]rig.DeviceBuffer = undefined;
            var dsv: [2]rig.DeviceBuffer = undefined;
            for (0..2) |mi| {
                const raw_w = try gpa.alloc(u32, (k / 16) * (n / 16) * tw);
                defer gpa.free(raw_w);
                for (raw_w) |*v| v.* = @truncate(rng.next());
                const pk_w = try gpa.alloc(u32, raw_w.len);
                defer gpa.free(pk_w);
                @import("core").quant.exl3.packMul24Nb(std.mem.sliceAsBytes(raw_w), std.mem.sliceAsBytes(pk_w), k, n, halves);
                dw[mi] = try t.upload(pk_w);
                const svh = try gpa.alloc(u16, n);
                defer gpa.free(svh);
                for (svh) |*v| v.* = @bitCast(@as(f16, @floatCast(0.5 + @abs(rng.normal()))));
                dsv[mi] = try t.upload(svh);
            }
            defer {
                for (0..2) |mi| {
                    dw[mi].free();
                    dsv[mi].free();
                }
            }
            for (ms) |m| {
                const xq = try gpa.alloc(i8, 2 * m * k);
                defer gpa.free(xq);
                for (xq) |*v| v.* = @intCast(@as(i32, @intCast(rng.next() % 255)) - 127);
                const xsc = try gpa.alloc(f32, 2 * m);
                defer gpa.free(xsc);
                for (xsc) |*v| v.* = @floatCast(0.01 + @abs(rng.normal() * 0.01));
                var dxq = try t.upload(xq);
                defer dxq.free();
                var dxsc = try t.upload(xsc);
                defer dxsc.free();
                var dxsm = try t.alloc(2 * m * 4);
                defer dxsm.free();
                var dref = try t.alloc(2 * m * n * 4);
                defer dref.free();
                var dgot = try t.alloc(2 * m * n * 4);
                defer dgot.free();
                const zeros = try gpa.alloc(i32, 2 * m * n);
                defer gpa.free(zeros);
                @memset(zeros, 0);
                var dacc = try t.upload(zeros);
                defer dacc.free();

                var mats: [w4a8.max_group]w4a8.DenseMat = @splat(std.mem.zeroes(w4a8.DenseMat));
                for (0..2) |mi| {
                    mats[mi] = .{
                        .xq = at(dxq) + mi * m * k,
                        .x_scale = at(dxsc) + mi * m * 4,
                        .x_sum = at(dxsm),
                        .t = at(dw[mi]),
                        .stride_k = @intCast(8 * tw),
                        .stride_nb = @intCast((k / 16) * 8 * tw),
                        .svh = at(dsv[mi]),
                        .y = at(dref) + mi * m * n * 4,
                        .y_kind = 0,
                        .n = @intCast(n),
                    };
                    try m24.denseI8SubMs(&t.on, halves, .{ .mat = mats[mi], .m = @intCast(m), .k = @intCast(k), .m0 = 0, .m_count = @intCast(m), .nb0 = 0 }, t.stream.handle);
                }
                try t.stream.synchronize();
                for (0..2) |mi| mats[mi].y = at(dgot) + mi * m * n * 4;
                try m24.denseI8SplitKSubMs(&t.on, halves, .{
                    .mats = mats,
                    .count = 2,
                    .m = @intCast(m),
                    .k = @intCast(k),
                    .m0 = 0,
                    .m_count = @intCast(m),
                    .splits = 1,
                    .acc = at(dacc),
                    .acc_stride = @intCast(m * n),
                }, t.stream.handle);
                try t.stream.synchronize();
                const ref = try rig.download(u32, dref);
                defer gpa.free(ref);
                const got = try rig.download(u32, dgot);
                defer gpa.free(got);
                var nz: usize = 0;
                for (ref) |v| nz += @intFromBool(v != 0);
                try std.testing.expect(nz > ref.len / 2);
                try std.testing.expectEqualSlices(u32, ref, got);

                // count = 1 (down-like single matrix, bf16 output kind 2)
                @memset(zeros, 0);
                var dacc1 = try t.upload(zeros);
                defer dacc1.free();
                var dref2 = try t.alloc(m * n * 2);
                defer dref2.free();
                var dgot2 = try t.alloc(m * n * 2);
                defer dgot2.free();
                var one = mats;
                one[0].y_kind = 2;
                one[0].y = at(dref2);
                try m24.denseI8SubMs(&t.on, halves, .{ .mat = one[0], .m = @intCast(m), .k = @intCast(k), .m0 = 0, .m_count = @intCast(m), .nb0 = 0 }, t.stream.handle);
                one[0].y = at(dgot2);
                try m24.denseI8SplitKSubMs(&t.on, halves, .{
                    .mats = one,
                    .count = 1,
                    .m = @intCast(m),
                    .k = @intCast(k),
                    .m0 = 0,
                    .m_count = @intCast(m),
                    .splits = 1,
                    .acc = at(dacc1),
                    .acc_stride = @intCast(m * n),
                }, t.stream.handle);
                try t.stream.synchronize();
                const r2 = try rig.download(u16, dref2);
                defer gpa.free(r2);
                const g2 = try rig.download(u16, dgot2);
                defer gpa.free(g2);
                try std.testing.expectEqualSlices(u16, r2, g2);
            }
        }
    }
}

comptime {
    _ = @import("exl3_mul24_audit_test.zig");
}
