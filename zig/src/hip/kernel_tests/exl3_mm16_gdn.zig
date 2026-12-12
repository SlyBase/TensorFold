//! Bit-exact GPU tests for fused mm16_rot_gdn (k12/k16, fp32/fp16 state, bf16/f16 act) and M=1 vs M=4..16 invariance.
const std = @import("std");
const rig = @import("rig.zig");
const exl3_test = @import("exl3.zig");
const exl3 = @import("../launches/exl3.zig");
const mm16 = exl3.mm16;
const plan = @import("../launches/plan.zig");
const plan_ops = @import("../ops/plan.zig");
const Rig = rig.Rig;
const gpa = rig.gpa;
const at = rig.at;

fn randAct(rng: *rig.Rng, n: usize, kind: c_int) ![]u16 {
    const out = try gpa.alloc(u16, n);
    for (out) |*v| v.* = if (kind == 2) rig.bf16Bits(rng.unit()) else rig.f16Bits(rng.unit());
    return out;
}

fn randU32(rng: *rig.Rng, n: usize) ![]u32 {
    const out = try gpa.alloc(u32, n);
    for (out) |*v| v.* = @truncate(rng.next());
    return out;
}

fn runCase(t: *Rig, halves: u32, kind: c_int, f16_state: bool, seed: u64) !void {
    const o = t.ops(&t.on);
    var rng: rig.Rng = .{ .state = seed };
    const kh: usize = 4;
    const vh: usize = 8;
    const dk: usize = 128;
    const dv: usize = 128;
    const conv: usize = 4;
    const taps: usize = conv - 1;
    const kw = kh * dk;
    const vw = vh * dv;
    const ch = 2 * kw + vw;
    const hidden: usize = 2048;
    const max_m: usize = 16;
    const nb0 = ch / 128;
    const nb_total = nb0 + vw / 128;
    const sk = mm16.splitK(hidden);

    const hx = try randAct(&rng, max_m * hidden, kind);
    defer gpa.free(hx);
    const hsuh_q = try exl3_test.randomHalves(&rng, hidden);
    defer gpa.free(hsuh_q);
    const hsuh_z = try exl3_test.randomHalves(&rng, hidden);
    defer gpa.free(hsuh_z);
    const hsvh_q = try exl3_test.randomHalves(&rng, ch);
    defer gpa.free(hsvh_q);
    const hsvh_z = try exl3_test.randomHalves(&rng, vw);
    defer gpa.free(hsvh_z);
    const words_per_tile = 4 * halves;
    const ht_q = try randU32(&rng, (hidden / 16) * (ch / 16) * words_per_tile);
    defer gpa.free(ht_q);
    const ht_z = try randU32(&rng, (hidden / 16) * (vw / 16) * words_per_tile);
    defer gpa.free(ht_z);
    const hwa = try exl3_test.randomHalves(&rng, vh * hidden);
    defer gpa.free(hwa);
    const hwb = try exl3_test.randomHalves(&rng, vh * hidden);
    defer gpa.free(hwb);
    const hcw = try gpa.alloc(f32, ch * conv);
    defer gpa.free(hcw);
    for (hcw) |*v| v.* = rng.unit() * 0.25;
    const hqw = try gpa.alloc(f32, dk);
    defer gpa.free(hqw);
    const hkw = try gpa.alloc(f32, dk);
    defer gpa.free(hkw);
    for (hqw, hkw) |*a, *b| {
        a.* = 0.8 + rng.unit() * 0.2;
        b.* = 0.8 + rng.unit() * 0.2;
    }
    const halog = try gpa.alloc(f32, vh);
    defer gpa.free(halog);
    const hdtb = try gpa.alloc(f32, vh);
    defer gpa.free(hdtb);
    for (halog, hdtb) |*a, *b| {
        a.* = rng.unit() * 0.5;
        b.* = rng.unit() * 0.5;
    }
    const hcs = try gpa.alloc(f32, max_m * taps * ch);
    defer gpa.free(hcs);
    for (hcs) |*v| v.* = rng.unit();
    const gs_elems = vh * dv * dk;
    const hgs32 = try gpa.alloc(f32, max_m * gs_elems);
    defer gpa.free(hgs32);
    const hgs16 = try gpa.alloc(u16, max_m * gs_elems);
    defer gpa.free(hgs16);
    for (hgs32, hgs16) |*f, *h| {
        const u = rig.f16Bits(rng.unit() * 0.25);
        h.* = u;
        f.* = @floatCast(@as(f16, @bitCast(u)));
    }

    var dx = try t.upload(hx);
    defer dx.free();
    var dsuh_q = try t.upload(hsuh_q);
    defer dsuh_q.free();
    var dsuh_z = try t.upload(hsuh_z);
    defer dsuh_z.free();
    var dsvh_q = try t.upload(hsvh_q);
    defer dsvh_q.free();
    var dsvh_z = try t.upload(hsvh_z);
    defer dsvh_z.free();
    var dt_q = try t.upload(ht_q);
    defer dt_q.free();
    var dt_z = try t.upload(ht_z);
    defer dt_z.free();
    var dwa = try t.upload(hwa);
    defer dwa.free();
    var dwb = try t.upload(hwb);
    defer dwb.free();
    var dcw = try t.upload(hcw);
    defer dcw.free();
    var dqw = try t.upload(hqw);
    defer dqw.free();
    var dkw = try t.upload(hkw);
    defer dkw.free();
    var dalog = try t.upload(halog);
    defer dalog.free();
    var ddtb = try t.upload(hdtb);
    defer ddtb.free();

    var dqkv_ref = try t.alloc(max_m * ch * 2);
    defer dqkv_ref.free();
    var dz_ref = try t.alloc(max_m * vw * 2);
    defer dz_ref.free();
    var dqkv_f32 = try t.alloc(max_m * ch * 4);
    defer dqkv_f32.free();
    var dz_f32 = try t.alloc(max_m * vw * 4);
    defer dz_f32.free();
    var dz_got = try t.alloc(max_m * vw * 2);
    defer dz_got.free();
    var dy_ref = try t.alloc(max_m * vw * 4);
    defer dy_ref.free();
    var dy_got = try t.alloc(max_m * vw * 4);
    defer dy_got.free();
    var dz_sk = try t.alloc(mm16.partialBytes(sk, max_m, nb_total));
    defer dz_sk.free();
    var dqkv_norm = try t.alloc(max_m * ch * 4);
    defer dqkv_norm.free();
    var dgb_buf = try t.alloc(max_m * vh * 2 * 4);
    defer dgb_buf.free();
    const zero_flags = try gpa.alloc(u32, nb_total + 2 * max_m * vh);
    defer gpa.free(zero_flags);
    @memset(zero_flags, 0);
    var dflags = try t.upload(zero_flags);
    defer dflags.free();

    var m1_y: []u32 = &.{};
    defer if (m1_y.len > 0) gpa.free(m1_y);
    var m1_z: []u16 = &.{};
    defer if (m1_z.len > 0) gpa.free(m1_z);
    var m1_cs: []u32 = &.{};
    defer if (m1_cs.len > 0) gpa.free(m1_cs);
    var m1_gs: []u16 = &.{};
    defer if (m1_gs.len > 0) gpa.free(m1_gs);

    const tr_q = exl3.stored(at(dt_q), halves, ch);
    const tr_z = exl3.stored(at(dt_z), halves, vw);

    for ([_]usize{ 1, 4, 8, 16 }) |m| {
        var firsts: [max_m]u32 = undefined;
        var counts: [max_m]u32 = undefined;
        for (0..m) |r| {
            firsts[r] = @intCast(r);
            counts[r] = 1;
        }
        var dfirst = try t.upload(firsts[0..m]);
        defer dfirst.free();
        var dcount = try t.upload(counts[0..m]);
        defer dcount.free();

        var cs_ref = try t.upload(hcs[0 .. m * taps * ch]);
        defer cs_ref.free();
        var cs_got = try t.upload(hcs[0 .. m * taps * ch]);
        defer cs_got.free();
        var gs_ref = if (f16_state) try t.upload(hgs16[0 .. m * gs_elems]) else try t.upload(hgs32[0 .. m * gs_elems]);
        defer gs_ref.free();
        var gs_got = if (f16_state) try t.upload(hgs16[0 .. m * gs_elems]) else try t.upload(hgs32[0 .. m * gs_elems]);
        defer gs_got.free();

        const cs_bytes = taps * ch * 4;
        const gs_bytes = gs_elems * (if (f16_state) @as(usize, 2) else 4);
        var desc_ref_h: [max_m * 4]u64 = undefined;
        var desc_got_h: [max_m * 4]u64 = undefined;
        for (0..m) |r| {
            desc_ref_h[r * 4 + 0] = 0;
            desc_ref_h[r * 4 + 1] = 0;
            desc_ref_h[r * 4 + 2] = at(cs_ref) + r * cs_bytes;
            desc_ref_h[r * 4 + 3] = at(gs_ref) + r * gs_bytes;
            desc_got_h[r * 4 + 0] = 0;
            desc_got_h[r * 4 + 1] = 0;
            desc_got_h[r * 4 + 2] = at(cs_got) + r * cs_bytes;
            desc_got_h[r * 4 + 3] = at(gs_got) + r * gs_bytes;
        }
        var ddesc_ref = try t.upload(desc_ref_h[0 .. m * 4]);
        defer ddesc_ref.free();
        var ddesc_got = try t.upload(desc_got_h[0 .. m * 4]);
        defer ddesc_got.free();
        var ptr_ref_h: [max_m]u64 = undefined;
        var ptr_got_h: [max_m]u64 = undefined;
        for (0..m) |r| {
            ptr_ref_h[r] = at(ddesc_ref) + r * 4 * 8;
            ptr_got_h[r] = at(ddesc_got) + r * 4 * 8;
        }
        var dptr_ref = try t.upload(ptr_ref_h[0..m]);
        defer dptr_ref.free();
        var dptr_got = try t.upload(ptr_got_h[0..m]);
        defer dptr_got.free();
        const pa_ref: plan.PlanArgs = .{ .first = at(dfirst), .count = at(dcount), .desc = at(dptr_ref) };
        const pa_got: plan.PlanArgs = .{ .first = at(dfirst), .count = at(dcount), .desc = at(dptr_got) };

        const ref_y_kind: c_int = if (kind == 2) 2 else 0;
        const members = [_]mm16.Member{
            .{ .suh = at(dsuh_q), .t = tr_q, .svh = at(dsvh_q), .y = if (kind == 2) at(dqkv_ref) else at(dqkv_f32), .n = ch },
            .{ .suh = at(dsuh_z), .t = tr_z, .svh = at(dsvh_z), .y = if (kind == 2) at(dz_ref) else at(dz_f32), .n = vw },
        };
        try mm16.project(&t.on, at(dx), kind, true, &members, ref_y_kind, m, hidden, sk, at(dz_sk), t.on.exl3.flags, t.stream.handle);
        if (kind == 1) {
            try o.cast(.{ .ptr = at(dqkv_f32), .kind = .f32 }, .{ .ptr = at(dqkv_ref), .kind = .f16 }, m * ch);
            try o.cast(.{ .ptr = at(dz_f32), .kind = .f32 }, .{ .ptr = at(dz_ref), .kind = .f16 }, m * vw);
        }
        try plan_ops.gdnConvSingle(o, f16_state, .{
            .x = at(dqkv_ref),
            .kind = kind,
            .weight = at(dcw),
            .qw = at(dqw),
            .kw_w = at(dkw),
            .eps = 1e-6,
            .x_in = at(dx),
            .ga = at(dwa),
            .gb = at(dwb),
            .a_log = at(dalog),
            .dt_bias = at(ddtb),
            .y = at(dy_ref),
            .flags = t.on.exl3.flags,
            .plan = pa_ref,
            .layer = 0,
            .channels = @intCast(ch),
            .kernel = @intCast(conv),
            .key_heads = @intCast(kh),
            .value_heads = @intCast(vh),
            .dv = @intCast(dv),
            .x_k = @intCast(hidden),
        }, m);

        try mm16.projectGdn(&t.on, halves, f16_state, .{
            .x = at(dx),
            .suh = .{ at(dsuh_q), at(dsuh_z) },
            .t = .{ tr_q.words, tr_z.words },
            .stride_k = .{ @intCast(tr_q.stride_k), @intCast(tr_z.stride_k) },
            .stride_nb = .{ @intCast(tr_q.stride_nb), @intCast(tr_z.stride_nb) },
            .svh = .{ at(dsvh_q), at(dsvh_z) },
            .y_z = at(dz_got),
            .z_sk = at(dz_sk),
            .flags = at(dflags),
            .conv_weight = at(dcw),
            .qw = at(dqw),
            .kw_w = at(dkw),
            .wa = at(dwa),
            .wb = at(dwb),
            .a_log = at(dalog),
            .dt_bias = at(ddtb),
            .qkv_norm = at(dqkv_norm),
            .gb_buf = at(dgb_buf),
            .y_gdn = at(dy_got),
            .plan = pa_got,
            .n = .{ @intCast(ch), @intCast(vw) },
            .nb0 = @intCast(nb0),
            .nb_total = @intCast(nb_total),
            .x_kind = kind,
            .y_kind = kind,
            .m = @intCast(m),
            .k = @intCast(hidden),
            .sk = @intCast(sk),
            .layer = 0,
            .kernel = @intCast(conv),
            .key_heads = @intCast(kh),
            .value_heads = @intCast(vh),
            .qk_eps = 1e-6,
        }, t.stream.handle);
        try t.stream.synchronize();

        // 0-ULP bit-exact comparison vs 2-launch reference across all rows: y_gdn, z, conv_state, gdn_state.
        const yr = try rig.download(u32, dy_ref);
        defer gpa.free(yr);
        const yg = try rig.download(u32, dy_got);
        defer gpa.free(yg);
        try std.testing.expectEqualSlices(u32, yr[0 .. m * vw], yg[0 .. m * vw]);

        const zr = try rig.download(u16, dz_ref);
        defer gpa.free(zr);
        const zg = try rig.download(u16, dz_got);
        defer gpa.free(zg);
        try std.testing.expectEqualSlices(u16, zr[0 .. m * vw], zg[0 .. m * vw]);

        const csr = try rig.download(u32, cs_ref);
        defer gpa.free(csr);
        const csg = try rig.download(u32, cs_got);
        defer gpa.free(csg);
        try std.testing.expectEqualSlices(u32, csr, csg);

        const gsr = try rig.download(u16, gs_ref);
        defer gpa.free(gsr);
        const gsg = try rig.download(u16, gs_got);
        defer gpa.free(gsg);
        try std.testing.expectEqualSlices(u16, gsr, gsg);

        // Verify all arrival flags reset cleanly to 0.
        const flags_h = try rig.download(u32, dflags);
        defer gpa.free(flags_h);
        for (flags_h[0 .. nb_total + 2 * m * vh]) |fl| try std.testing.expectEqual(@as(u32, 0), fl);

        // Mandatory 1-row vs multi-row (M=1 == M=4,8,16 row 0) 0-ULP bit-exact invariance check.
        const gs_u16_per_row = gs_bytes / 2;
        if (m == 1) {
            m1_y = try gpa.dupe(u32, yg[0..vw]);
            m1_z = try gpa.dupe(u16, zg[0..vw]);
            m1_cs = try gpa.dupe(u32, csg[0 .. taps * ch]);
            m1_gs = try gpa.dupe(u16, gsg[0..gs_u16_per_row]);
        } else {
            try std.testing.expectEqualSlices(u32, m1_y, yg[0..vw]);
            try std.testing.expectEqualSlices(u16, m1_z, zg[0..vw]);
            try std.testing.expectEqualSlices(u32, m1_cs, csg[0 .. taps * ch]);
            try std.testing.expectEqualSlices(u16, m1_gs, gsg[0..gs_u16_per_row]);
        }
    }
}

test "exl3 mm16_rot_gdn: 0-ULP bit-exact vs 2-launch and M=1==M=4,8,16 invariant (k12/k16, fp32/fp16, bf16/f16)" {
    const t = try Rig.open(1 << 20);
    defer t.close();
    if (!t.on.dense.wmma12) return;
    try runCase(t, 12, 2, false, 0xC312_0001);
    try runCase(t, 12, 2, true, 0xC312_0002);
    try runCase(t, 12, 1, false, 0xC312_0003);
    try runCase(t, 16, 2, false, 0xC316_0001);
    try runCase(t, 16, 2, true, 0xC316_0002);
}
