//! GPU accuracy, fused-producer & invariance tests for opt-in gfx12 FP8 EXL3 dense prefill kernels.

const std = @import("std");
const core = @import("core");
const rig = @import("rig.zig");
const h = @import("exl3_prefill.zig");
const pre = @import("../launches/exl3_prefill.zig");
const fus = @import("../launches/exl3_fused.zig");
const fp8 = @import("../launches/exl3_fp8.zig");
const fmt = core.exl3_format;

const Rig = rig.Rig;
const gpa = rig.gpa;
const at = rig.at;

pub const ErrStats = struct { rel_l2: f64, cos_sim: f64, max_abs: f64 };

pub fn errStats(ref: []const f32, got: []const f32) ErrStats {
    var d2: f64 = 0;
    var r2: f64 = 0;
    var g2: f64 = 0;
    var dot: f64 = 0;
    var ma: f64 = 0;
    for (ref, got) |a, b| {
        const fa: f64 = a;
        const fb: f64 = b;
        const diff = fb - fa;
        d2 += diff * diff;
        r2 += fa * fa;
        g2 += fb * fb;
        dot += fa * fb;
        ma = @max(ma, @abs(diff));
    }
    return .{
        .rel_l2 = if (r2 > 0) @sqrt(d2 / r2) else 0,
        .cos_sim = if (r2 > 0 and g2 > 0) dot / @sqrt(r2 * g2) else 1,
        .max_abs = ma,
    };
}

test "exl3 fp8 dense + quantXhGroup + denseFused match FP16 within FP8 error bound and --alone == --serial" {
    const t = try Rig.open(1 << 20);
    defer t.close();
    if (!t.on.exl3_prefill_on) return;

    var rng: rig.Rng = .{ .state = 0xF812 };
    const m: usize = 269;
    const k: usize = 512;
    const n: usize = 256;
    const nb_k: usize = k / 128;
    const w = fmt.Width{ .halves = 12 };
    const st = h.stridesOf(w, k, n, false);

    const x = try h.randomBf16(&rng, m * k);
    defer gpa.free(x);
    const suh = try h.randomHalves(&rng, k);
    defer gpa.free(suh);
    const svh = try h.randomHalves(&rng, n);
    defer gpa.free(svh);
    const tr = try h.randomTrellis(&rng, w, k, n);
    defer gpa.free(tr);

    var dx = try t.upload(x);
    defer dx.free();
    var dsuh = try t.upload(suh);
    defer dsuh.free();
    var dsvh = try t.upload(svh);
    defer dsvh.free();
    var dt = try t.upload(tr);
    defer dt.free();
    var dxh16 = try t.alloc(m * k * 2);
    defer dxh16.free();
    var dxh8 = try t.alloc(m * k);
    defer dxh8.free();
    var dxa = try t.alloc(m * nb_k * 4);
    defer dxa.free();
    var dxh8_a = try t.alloc(k);
    defer dxh8_a.free();
    var dxa_a = try t.alloc(nb_k * 4);
    defer dxa_a.free();
    var dy16 = try t.alloc(m * n * 4);
    defer dy16.free();
    var dy8 = try t.alloc(m * n * 4);
    defer dy8.free();
    var dy8_q = try t.alloc(m * n * 4);
    defer dy8_q.free();
    var dy8_alone = try t.alloc(n * 4);
    defer dy8_alone.free();

    try pre.rotInGroup(&t.on, .{ .x = at(dx), .x_kind = 2, .suh = .{ at(dsuh), 0, 0, 0 }, .xh = .{ at(dxh16), 0, 0, 0 }, .count = 1, .m = m, .k = k, .m0 = 0 }, m, t.stream.handle);
    try pre.dense(&t.on, 12, .{ .mat = .{ .xh = at(dxh16), .t = at(dt), .stride_k = st[0], .stride_nb = st[1], .svh = at(dsvh), .y = at(dy16), .y_kind = 0, .n = n }, .m = m, .k = k, .m0 = 0, .m_count = m, .nb0 = 0 }, n / 128, t.stream.handle);

    // 1. rotInGroup + dense FP8 (per-128-K block scales) vs exact FP16
    try fp8.rotInGroup(&t.on, .{ .x = at(dx), .x_kind = 2, .suh = .{ at(dsuh), 0, 0, 0 }, .xh_fp8 = .{ at(dxh8), 0, 0, 0 }, .xa_blk = .{ at(dxa), 0, 0, 0 }, .count = 1, .m = m, .k = k, .m0 = 0 }, m, t.stream.handle);
    try fp8.dense(&t.on, 12, .{ .mat = .{ .xh_fp8 = at(dxh8), .xa_blk = at(dxa), .t = at(dt), .stride_k = st[0], .stride_nb = st[1], .svh = at(dsvh), .y = at(dy8), .y_kind = 0, .n = n }, .m = m, .k = k, .m0 = 0, .m_count = m, .nb0 = 0 }, n / 128, t.stream.handle);

    // 2. --alone == --serial on row 173 (full rotInGroup + dense on 1 row vs batched m=269)
    const row_chk: usize = 173;
    try fp8.rotInGroup(&t.on, .{ .x = at(dx) + row_chk * k * 2, .x_kind = 2, .suh = .{ at(dsuh), 0, 0, 0 }, .xh_fp8 = .{ at(dxh8_a), 0, 0, 0 }, .xa_blk = .{ at(dxa_a), 0, 0, 0 }, .count = 1, .m = 1, .k = k, .m0 = 0 }, 1, t.stream.handle);
    try fp8.dense(&t.on, 12, .{ .mat = .{ .xh_fp8 = at(dxh8_a), .xa_blk = at(dxa_a), .t = at(dt), .stride_k = st[0], .stride_nb = st[1], .svh = at(dsvh), .y = at(dy8_alone), .y_kind = 0, .n = n }, .m = 1, .k = k, .m0 = 0, .m_count = 1, .nb0 = 0 }, n / 128, t.stream.handle);

    // 3. quantXhGroup (fallback from FP16 xh) + denseGroup FP8
    try fp8.quantXhGroup(&t.on, .{ .xh = .{ at(dxh16), 0, 0, 0 }, .xh_fp8 = .{ at(dxh8), 0, 0, 0 }, .xa_blk = .{ at(dxa), 0, 0, 0 }, .count = 1, .m = m, .k = k, .m0 = 0 }, m, t.stream.handle);
    var mats: [fp8.max_group]fp8.DenseMat = @splat(std.mem.zeroes(fp8.DenseMat));
    mats[0] = .{ .xh_fp8 = at(dxh8), .xa_blk = at(dxa), .t = at(dt), .stride_k = st[0], .stride_nb = st[1], .svh = at(dsvh), .y = at(dy8_q), .y_kind = 0, .n = n };
    try fp8.denseGroup(&t.on, 12, .{ .mats = mats, .count = 1, .m = m, .k = k, .m0 = 0, .m_count = m, .nb0 = 0 }, n / 128, t.stream.handle);

    // 4. denseFused FP8 (hc_write epilogue) vs FP16 denseFused
    const streams: usize = 4;
    const h0 = try h.randomBf16(&rng, m * streams * n);
    defer gpa.free(h0);
    const inj = try h.randomBf16(&rng, m * streams);
    defer gpa.free(inj);
    var dh16 = try t.upload(h0);
    defer dh16.free();
    var dh8 = try t.upload(h0);
    defer dh8.free();
    var dinj = try t.upload(inj);
    defer dinj.free();
    var dp16 = try t.alloc(m * streams * (n / 128) * 4);
    defer dp16.free();
    var dp8 = try t.alloc(m * streams * (n / 128) * 4);
    defer dp8.free();
    try fus.denseFused(&t.on, 12, .{
        .xh = at(dxh16),
        .t = at(dt),
        .stride_k = st[0],
        .stride_nb = st[1],
        .svh = at(dsvh),
        .rinv = 0,
        .out = at(dh16),
        .aux = at(dinj),
        .row_gate = 0,
        .part_sq = at(dp16),
        .kind = 2,
        .epi_mode = @backingInt(fus.EpiMode.hc_write),
        .streams = streams,
        .gate_stride = 1,
        .gate_off = 0,
        .m = m,
        .k = k,
        .n = n,
        .m0 = 0,
        .m_count = m,
        .nb0 = 0,
    }, n / 128, t.stream.handle);
    try fp8.denseFused(&t.on, 12, .{
        .xh_fp8 = at(dxh8),
        .xa_blk = at(dxa),
        .t = at(dt),
        .stride_k = st[0],
        .stride_nb = st[1],
        .svh = at(dsvh),
        .rinv = 0,
        .out = at(dh8),
        .aux = at(dinj),
        .row_gate = 0,
        .part_sq = at(dp8),
        .kind = 2,
        .epi_mode = @backingInt(fus.EpiMode.hc_write),
        .streams = streams,
        .gate_stride = 1,
        .gate_off = 0,
        .m = m,
        .k = k,
        .n = n,
        .m0 = 0,
        .m_count = m,
        .nb0 = 0,
    }, n / 128, t.stream.handle);
    try t.stream.synchronize();

    const y16 = try rig.download(f32, dy16);
    defer gpa.free(y16);
    const y8 = try rig.download(f32, dy8);
    defer gpa.free(y8);
    const y8q = try rig.download(f32, dy8_q);
    defer gpa.free(y8q);
    const y8a = try rig.download(f32, dy8_alone);
    defer gpa.free(y8a);

    const e1 = errStats(y16, y8);
    const e2 = errStats(y16, y8q);
    try std.testing.expect(e1.rel_l2 < 0.04 and e1.cos_sim > 0.999);
    try std.testing.expect(e2.rel_l2 < 0.04 and e2.cos_sim > 0.999);
    for (0..n) |j| {
        try std.testing.expectEqual(@as(u32, @bitCast(y8[row_chk * n + j])), @as(u32, @bitCast(y8a[j])));
    }

    const hb16 = try rig.download(u16, dh16);
    defer gpa.free(hb16);
    const hb8 = try rig.download(u16, dh8);
    defer gpa.free(hb8);
    var f16_v = try gpa.alloc(f32, hb16.len);
    defer gpa.free(f16_v);
    var f8_v = try gpa.alloc(f32, hb8.len);
    defer gpa.free(f8_v);
    for (hb16, hb8, 0..) |a, b, idx| {
        f16_v[idx] = @floatCast(rig.bf16Value(a));
        f8_v[idx] = @floatCast(rig.bf16Value(b));
    }
    const ef = errStats(f16_v, f8_v);
    try std.testing.expect(ef.rel_l2 < 0.04 and ef.cos_sim > 0.999);
}

test "exl3 fp8 fused producers (hcUpMixRotFp8, gnormRotInFp8, attnGateRotInFp8) match FP16 producers + quantXhGroup" {
    const t = try Rig.open(1 << 20);
    defer t.close();
    if (!t.on.exl3_prefill_on) return;

    var rng: rig.Rng = .{ .state = 0xF899 };
    const m: usize = 131;
    const streams: usize = 4;
    const hidden: usize = 512;
    const low: usize = 128;
    const nb_h: usize = hidden / 128;
    const w_k12 = fmt.Width{ .halves = 12 };
    const st_n = h.stridesOf(w_k12, hidden, 256, false);

    // 1. hcUpMixRotFp8 vs hcUpMixRot + quantXhGroup (exact mixed_out + FP8 GEMM accuracy)
    const act = try h.randomBf16(&rng, m * low);
    defer gpa.free(act);
    const w_up = try h.randomBf16(&rng, streams * hidden * low);
    defer gpa.free(w_up);
    const h_in = try h.randomBf16(&rng, m * streams * hidden);
    defer gpa.free(h_in);
    const suh0 = try h.randomHalves(&rng, hidden);
    defer gpa.free(suh0);
    const suh1 = try h.randomHalves(&rng, hidden);
    defer gpa.free(suh1);
    const svh = try h.randomHalves(&rng, 256);
    defer gpa.free(svh);
    const tr = try h.randomTrellis(&rng, w_k12, hidden, 256);
    defer gpa.free(tr);

    var dact = try t.upload(act);
    defer dact.free();
    var dwup = try t.upload(w_up);
    defer dwup.free();
    var dh = try t.upload(h_in);
    defer dh.free();
    var dsuh0 = try t.upload(suh0);
    defer dsuh0.free();
    var dsuh1 = try t.upload(suh1);
    defer dsuh1.free();
    var dsvh = try t.upload(svh);
    defer dsvh.free();
    var dt = try t.upload(tr);
    defer dt.free();

    var dmix16 = try t.alloc(m * hidden * 2);
    defer dmix16.free();
    var dmix8 = try t.alloc(m * hidden * 2);
    defer dmix8.free();
    var dxh16_0 = try t.alloc(m * hidden * 2);
    defer dxh16_0.free();
    var dxh16_1 = try t.alloc(m * hidden * 2);
    defer dxh16_1.free();
    var dxh8_0 = try t.alloc(m * hidden);
    defer dxh8_0.free();
    var dxh8_1 = try t.alloc(m * hidden);
    defer dxh8_1.free();
    var dxa0 = try t.alloc(m * nb_h * 4);
    defer dxa0.free();
    var dxa1 = try t.alloc(m * nb_h * 4);
    defer dxa1.free();
    var dy16 = try t.alloc(m * 256 * 4);
    defer dy16.free();
    var dy8 = try t.alloc(m * 256 * 4);
    defer dy8.free();

    try fus.hcUpMixRot(&t.on, 2, .{
        .act = at(dact),
        .w_up = at(dwup),
        .h = at(dh),
        .rinv = 0,
        .scale = 0,
        .mixed_out = at(dmix16),
        .suh = .{ at(dsuh0), at(dsuh1), 0, 0 },
        .xh = .{ at(dxh16_0), at(dxh16_1), 0, 0 },
        .rot_count = 2,
        .kind = 2,
        .m = m,
        .streams = streams,
        .hidden = hidden,
        .low = low,
        .m0 = 0,
        .m_count = m,
    }, t.stream.handle);
    try fus.hcUpMixRotFp8(&t.on, 2, .{
        .act = at(dact),
        .w_up = at(dwup),
        .h = at(dh),
        .rinv = 0,
        .scale = 0,
        .mixed_out = at(dmix8),
        .suh = .{ at(dsuh0), at(dsuh1), 0, 0 },
        .xh_fp8 = .{ at(dxh8_0), at(dxh8_1), 0, 0 },
        .xa_blk = .{ at(dxa0), at(dxa1), 0, 0 },
        .rot_count = 2,
        .kind = 2,
        .m = m,
        .streams = streams,
        .hidden = hidden,
        .low = low,
        .m0 = 0,
        .m_count = m,
    }, t.stream.handle);
    try pre.dense(&t.on, 12, .{ .mat = .{ .xh = at(dxh16_1), .t = at(dt), .stride_k = st_n[0], .stride_nb = st_n[1], .svh = at(dsvh), .y = at(dy16), .y_kind = 0, .n = 256 }, .m = m, .k = hidden, .m0 = 0, .m_count = m, .nb0 = 0 }, 2, t.stream.handle);
    try fp8.dense(&t.on, 12, .{ .mat = .{ .xh_fp8 = at(dxh8_1), .xa_blk = at(dxa1), .t = at(dt), .stride_k = st_n[0], .stride_nb = st_n[1], .svh = at(dsvh), .y = at(dy8), .y_kind = 0, .n = 256 }, .m = m, .k = hidden, .m0 = 0, .m_count = m, .nb0 = 0 }, 2, t.stream.handle);
    try t.stream.synchronize();

    const mix16 = try rig.download(u16, dmix16);
    defer gpa.free(mix16);
    const mix8 = try rig.download(u16, dmix8);
    defer gpa.free(mix8);
    try std.testing.expectEqualSlices(u16, mix16, mix8);
    const y_hc16 = try rig.download(f32, dy16);
    defer gpa.free(y_hc16);
    const y_hc8 = try rig.download(f32, dy8);
    defer gpa.free(y_hc8);
    const e_hc = errStats(y_hc16, y_hc8);
    try std.testing.expect(e_hc.rel_l2 < 0.04 and e_hc.cos_sim > 0.999);

    // 2. gnormRotInFp8 vs gnormRotIn + FP16 dense
    const y_f32 = try gpa.alloc(f32, m * hidden);
    defer gpa.free(y_f32);
    for (y_f32) |*v| v.* = (@as(f32, @floatFromInt(@as(i32, @intCast(rng.next() & 0xFFFF)) - 32768))) * 1e-4;
    const z_bf = try h.randomBf16(&rng, m * hidden);
    defer gpa.free(z_bf);
    const gw = try gpa.alloc(f32, 128);
    defer gpa.free(gw);
    for (gw) |*v| v.* = 1.0 + (@as(f32, @floatFromInt(rng.next() & 0xFF)) - 128.0) * 1e-3;
    var dy_in = try t.upload(y_f32);
    defer dy_in.free();
    var dz_in = try t.upload(z_bf);
    defer dz_in.free();
    var dgw = try t.upload(gw);
    defer dgw.free();

    try fus.gnormRotIn(&t.on, .{ .y = at(dy_in), .weight = at(dgw), .z = at(dz_in), .suh = at(dsuh0), .xh = at(dxh16_0), .kind = 2, .m = m, .heads = nb_h, .eps = 1e-6, .sigmoid_gate = 0, .m0 = 0 }, m, t.stream.handle);
    try fus.gnormRotInFp8(&t.on, .{ .y = at(dy_in), .weight = at(dgw), .z = at(dz_in), .suh = at(dsuh0), .xh_fp8 = at(dxh8_0), .xa_blk = at(dxa0), .kind = 2, .m = m, .heads = nb_h, .eps = 1e-6, .sigmoid_gate = 0, .m0 = 0 }, m, t.stream.handle);
    try pre.dense(&t.on, 12, .{ .mat = .{ .xh = at(dxh16_0), .t = at(dt), .stride_k = st_n[0], .stride_nb = st_n[1], .svh = at(dsvh), .y = at(dy16), .y_kind = 0, .n = 256 }, .m = m, .k = hidden, .m0 = 0, .m_count = m, .nb0 = 0 }, 2, t.stream.handle);
    try fp8.dense(&t.on, 12, .{ .mat = .{ .xh_fp8 = at(dxh8_0), .xa_blk = at(dxa0), .t = at(dt), .stride_k = st_n[0], .stride_nb = st_n[1], .svh = at(dsvh), .y = at(dy8), .y_kind = 0, .n = 256 }, .m = m, .k = hidden, .m0 = 0, .m_count = m, .nb0 = 0 }, 2, t.stream.handle);
    try t.stream.synchronize();
    const y_gn16 = try rig.download(f32, dy16);
    defer gpa.free(y_gn16);
    const y_gn8 = try rig.download(f32, dy8);
    defer gpa.free(y_gn8);
    const e_gn = errStats(y_gn16, y_gn8);
    try std.testing.expect(e_gn.rel_l2 < 0.04 and e_gn.cos_sim > 0.999);

    // 3. attnGateRotInFp8 vs attnGateRotIn + FP16 dense
    const qg_bf = try h.randomBf16(&rng, m * 2 * hidden);
    defer gpa.free(qg_bf);
    var dqg = try t.upload(qg_bf);
    defer dqg.free();
    try fus.attnGateRotIn(&t.on, .{ .att = at(dy_in), .qg = at(dqg), .suh = at(dsuh0), .xh = at(dxh16_0), .kind = 2, .m = m, .heads = 2, .d = 256, .rows_major = 1, .m0 = 0 }, m, t.stream.handle);
    try fus.attnGateRotInFp8(&t.on, .{ .att = at(dy_in), .qg = at(dqg), .suh = at(dsuh0), .xh_fp8 = at(dxh8_0), .xa_blk = at(dxa0), .kind = 2, .m = m, .heads = 2, .d = 256, .rows_major = 1, .m0 = 0 }, m, t.stream.handle);
    try pre.dense(&t.on, 12, .{ .mat = .{ .xh = at(dxh16_0), .t = at(dt), .stride_k = st_n[0], .stride_nb = st_n[1], .svh = at(dsvh), .y = at(dy16), .y_kind = 0, .n = 256 }, .m = m, .k = hidden, .m0 = 0, .m_count = m, .nb0 = 0 }, 2, t.stream.handle);
    try fp8.dense(&t.on, 12, .{ .mat = .{ .xh_fp8 = at(dxh8_0), .xa_blk = at(dxa0), .t = at(dt), .stride_k = st_n[0], .stride_nb = st_n[1], .svh = at(dsvh), .y = at(dy8), .y_kind = 0, .n = 256 }, .m = m, .k = hidden, .m0 = 0, .m_count = m, .nb0 = 0 }, 2, t.stream.handle);
    try t.stream.synchronize();
    const y_ag16 = try rig.download(f32, dy16);
    defer gpa.free(y_ag16);
    const y_ag8 = try rig.download(f32, dy8);
    defer gpa.free(y_ag8);
    const e_ag = errStats(y_ag16, y_ag8);
    try std.testing.expect(e_ag.rel_l2 < 0.04 and e_ag.cos_sim > 0.999);
}

fn checkRealWeightFp8(t: *Rig, ck: *core.checkpoint.Checkpoint, rng: *rig.Rng, stem: []const u8) !void {
    const tr_k = try std.fmt.allocPrint(gpa, "{s}.trellis", .{stem});
    defer gpa.free(tr_k);
    const su_k = try std.fmt.allocPrint(gpa, "{s}.suh", .{stem});
    defer gpa.free(su_k);
    const sv_k = try std.fmt.allocPrint(gpa, "{s}.svh", .{stem});
    defer gpa.free(sv_k);
    const t_tr = try ck.get(tr_k);
    const t_su = try ck.get(su_k);
    const t_sv = try ck.get(sv_k);
    const k: usize = @intCast(t_su.shape[0]);
    const n: usize = @intCast(t_sv.shape[0]);
    const halves: u16 = @intCast(@divExact(t_tr.shape[2], 16));
    const w = fmt.Width{ .halves = halves };
    const st = h.stridesOf(w, k, n, false);
    const m: usize = 256;
    const nb_k = k / 128;

    const x = try h.randomBf16(rng, m * k);
    defer gpa.free(x);
    var dx = try t.upload(x);
    defer dx.free();
    var dtr = try t.upload(t_tr.bytes);
    defer dtr.free();
    var dsu = try t.upload(t_su.bytes);
    defer dsu.free();
    var dsv = try t.upload(t_sv.bytes);
    defer dsv.free();
    var dxh16 = try t.alloc(m * k * 2);
    defer dxh16.free();
    var dxh8 = try t.alloc(m * k);
    defer dxh8.free();
    var dxa = try t.alloc(m * nb_k * 4);
    defer dxa.free();
    var dy16 = try t.alloc(m * n * 4);
    defer dy16.free();
    var dy8 = try t.alloc(m * n * 4);
    defer dy8.free();

    try pre.rotInGroup(&t.on, .{ .x = at(dx), .x_kind = 2, .suh = .{ at(dsu), 0, 0, 0 }, .xh = .{ at(dxh16), 0, 0, 0 }, .count = 1, .m = m, .k = @intCast(k), .m0 = 0 }, m, t.stream.handle);
    _ = try pre.denseSubMs(&t.on, halves, .{ .mat = .{ .xh = at(dxh16), .t = at(dtr), .stride_k = st[0], .stride_nb = st[1], .svh = at(dsv), .y = at(dy16), .y_kind = 0, .n = @intCast(n) }, .m = m, .k = @intCast(k), .m0 = 0, .m_count = m, .nb0 = 0 }, t.stream.handle);
    try fp8.rotInGroup(&t.on, .{ .x = at(dx), .x_kind = 2, .suh = .{ at(dsu), 0, 0, 0 }, .xh_fp8 = .{ at(dxh8), 0, 0, 0 }, .xa_blk = .{ at(dxa), 0, 0, 0 }, .count = 1, .m = m, .k = @intCast(k), .m0 = 0 }, m, t.stream.handle);
    _ = try fp8.denseSubMs(&t.on, halves, .{ .mat = .{ .xh_fp8 = at(dxh8), .xa_blk = at(dxa), .t = at(dtr), .stride_k = st[0], .stride_nb = st[1], .svh = at(dsv), .y = at(dy8), .y_kind = 0, .n = @intCast(n) }, .m = m, .k = @intCast(k), .m0 = 0, .m_count = m, .nb0 = 0 }, t.stream.handle);
    try t.stream.synchronize();

    const y16 = try rig.download(f32, dy16);
    defer gpa.free(y16);
    const y8 = try rig.download(f32, dy8);
    defer gpa.free(y8);
    const e = errStats(y16, y8);
    std.debug.print("  [FP8 real {s} ({d}x{d}, k2={d})] rel_l2={d:.5} cos_sim={d:.6} max_abs={d:.4}\n", .{ stem, n, k, halves, e.rel_l2, e.cos_sim, e.max_abs });
    try std.testing.expect(e.rel_l2 < 0.04 and e.cos_sim > 0.999);
}

test "exl3 fp8 real Qwen4-35B-A3B-EXL3 weights accuracy vs exact FP16" {
    const dir_ptr = std.c.getenv("TF_EXL3_MODEL_DIR") orelse return;
    const path = std.mem.span(dir_ptr);
    var ck = core.checkpoint.Checkpoint.openModelPrefixes(gpa, std.testing.io, path, &.{
        "model.language_model.layers.0.linear_attn.",
        "model.language_model.layers.3.self_attn.",
    }) catch return;
    defer ck.close();
    const t = try Rig.open(1 << 20);
    defer t.close();
    if (!t.on.exl3_prefill_on) return;
    var rng: rig.Rng = .{ .state = 0x408F8 };
    try checkRealWeightFp8(t, &ck, &rng, "model.language_model.layers.0.linear_attn.in_proj_qkv");
    try checkRealWeightFp8(t, &ck, &rng, "model.language_model.layers.0.linear_attn.out_proj");
    try checkRealWeightFp8(t, &ck, &rng, "model.language_model.layers.3.self_attn.q_proj");
    try checkRealWeightFp8(t, &ck, &rng, "model.language_model.layers.3.self_attn.o_proj");
}
