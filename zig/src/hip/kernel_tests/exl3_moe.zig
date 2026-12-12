//! EXL3 grouped dense, Split-K, fused router select+group, and mixed-width grouped MoE GPU tests.
const std = @import("std");
const core = @import("core");
const rig = @import("rig.zig");
const exl3_test = @import("exl3.zig");
const exl3 = @import("../launches/exl3.zig");
const fmt = core.exl3_format;
const Rig = rig.Rig;
const DeviceBuffer = @import("../memory.zig").DeviceBuffer;
const gpa = rig.gpa;
const at = rig.at;

test "rot_group and group_linear (SK=1 and SK=4) match single-matrix rot_in and linear" {
    const t = try Rig.open(1 << 20);
    defer t.close();
    var rng: rig.Rng = .{ .state = 0xE3D4 };
    const rows: usize = 4;
    const k: usize = 512;
    const ns = [_]usize{ 256, 384 };
    const w = fmt.Width{ .halves = 8 };

    const x_bf16 = try gpa.alloc(u16, rows * k);
    defer gpa.free(x_bf16);
    for (x_bf16) |*v| v.* = rig.bf16Bits(rng.unit() * 2);
    var dx = try t.upload(x_bf16);
    defer dx.free();

    var suhs: [2]DeviceBuffer = undefined;
    var xhs_ref: [2]DeviceBuffer = undefined;
    var xhs_grp: [2]DeviceBuffer = undefined;
    var trs: [2]DeviceBuffer = undefined;
    var svhs: [2]DeviceBuffer = undefined;
    var ys_ref: [2]DeviceBuffer = undefined;
    var ys_grp: [2]DeviceBuffer = undefined;
    var zs_sk: [2]DeviceBuffer = undefined;
    var trellis_info: [2]exl3.Trellis = undefined;
    var allocated: usize = 0;
    defer for (0..allocated) |i| {
        suhs[i].free();
        xhs_ref[i].free();
        xhs_grp[i].free();
        trs[i].free();
        svhs[i].free();
        ys_ref[i].free();
        ys_grp[i].free();
        zs_sk[i].free();
    };

    for (ns, 0..) |n, i| {
        const suh = try exl3_test.randomHalves(&rng, k);
        defer gpa.free(suh);
        const svh = try exl3_test.randomHalves(&rng, n);
        defer gpa.free(svh);
        const words = try exl3_test.randomTrellis(&rng, w, k, n);
        defer gpa.free(words);
        suhs[i] = try t.upload(suh);
        xhs_ref[i] = try t.alloc(rows * k * 2);
        xhs_grp[i] = try t.alloc(rows * k * 2);
        trs[i] = try t.upload(words);
        svhs[i] = try t.upload(svh);
        ys_ref[i] = try t.alloc(rows * n * 4);
        ys_grp[i] = try t.alloc(rows * n * 4);
        zs_sk[i] = try t.alloc(4 * rows * n * 4);
        allocated = i + 1;
        const st = exl3_test.layout(w, k, n, false);
        trellis_info[i] = .{ .words = at(trs[i]), .halves = w.halves, .stride_k = st[0], .stride_nb = st[1] };
    }

    try exl3.rotGroup(&t.on, at(dx), 2, &.{ at(suhs[0]), at(suhs[1]) }, &.{ at(xhs_grp[0]), at(xhs_grp[1]) }, rows, k, t.stream.handle);
    for (0..2) |i| try exl3.rotIn(&t.on, at(dx), 2, at(suhs[i]), at(xhs_ref[i]), rows, k, t.stream.handle);
    try t.stream.synchronize();
    for (0..2) |i| {
        const ref = try rig.download(u16, xhs_ref[i]);
        defer gpa.free(ref);
        const got = try rig.download(u16, xhs_grp[i]);
        defer gpa.free(got);
        try std.testing.expectEqualSlices(u16, ref, got);
    }

    for (0..2) |i| try exl3.linear(&t.on, at(xhs_ref[i]), trellis_info[i], at(svhs[i]), at(ys_ref[i]), 0, rows, k, ns[i], t.stream.handle);
    const members = [_]exl3.GroupMember{
        .{ .xh = at(xhs_grp[0]), .t = trellis_info[0], .svh = at(svhs[0]), .y = at(ys_grp[0]), .z = at(zs_sk[0]), .n = ns[0] },
        .{ .xh = at(xhs_grp[1]), .t = trellis_info[1], .svh = at(svhs[1]), .y = at(ys_grp[1]), .z = at(zs_sk[1]), .n = ns[1] },
    };
    try exl3.groupLinear(&t.on, &members, 0, rows, k, 1, t.stream.handle);
    try t.stream.synchronize();
    for (0..2) |i| {
        const ref = try rig.download(f32, ys_ref[i]);
        defer gpa.free(ref);
        const got = try rig.download(f32, ys_grp[i]);
        defer gpa.free(got);
        for (ref, got) |a, b| try std.testing.expectApproxEqAbs(a, b, 1e-4);
    }
    try exl3.groupLinear(&t.on, &members, 0, rows, k, 4, t.stream.handle);
    try t.stream.synchronize();
    for (0..2) |i| {
        const ref = try rig.download(f32, ys_ref[i]);
        defer gpa.free(ref);
        const got = try rig.download(f32, ys_grp[i]);
        defer gpa.free(got);
        for (ref, got) |a, b| try std.testing.expectApproxEqAbs(a, b, 1e-4);
    }
}

test "moe_select_group and mixed-width grouped EXL3 experts match single-matrix reference" {
    try selectAndExperts(3, 0xE3D5);
}

test "at 7 rows the fused M=2..8 MoE runs an expert's members in two groups and matches reference" {
    try selectAndExperts(7, 0xE3D7);
}

fn selectAndExperts(rows: usize, seed: @FieldType(rig.Rng, "state")) !void {
    const t = try Rig.open(1 << 20);
    defer t.close();
    var rng: rig.Rng = .{ .state = seed };
    const e_routed: usize = 6;
    const top_k: usize = 2;
    const slots: usize = top_k + 1;
    const e_tot: usize = e_routed + 1;
    const pairs: usize = rows * slots;
    const k: usize = 256;
    const inter: usize = 128;

    const logits = try gpa.alloc(f32, rows * (e_routed + 1));
    defer gpa.free(logits);
    for (logits) |*v| v.* = rng.unit() * 4.0;
    var dlogits = try t.upload(logits);
    defer dlogits.free();
    var dpick = try t.alloc(pairs * 4);
    defer dpick.free();
    var dwts = try t.alloc(pairs * 4);
    defer dwts.free();
    var duids = try t.alloc(e_tot * 4);
    defer duids.free();
    var ducount = try t.alloc(4);
    defer ducount.free();
    var dmembers = try t.alloc(e_tot * rows * 4);
    defer dmembers.free();

    try exl3.moeSelectGroup(&t.on, at(dlogits), at(dpick), at(dwts), at(duids), at(ducount), at(dmembers), rows, e_routed, top_k, true, rows, t.stream.handle);
    try t.stream.synchronize();

    const pick = try rig.download(i32, dpick);
    defer gpa.free(pick);
    const wts = try rig.download(f32, dwts);
    defer gpa.free(wts);
    const ucount = try rig.download(i32, ducount);
    defer gpa.free(ucount);
    const uids = try rig.download(i32, duids);
    defer gpa.free(uids);
    const members = try rig.download(i32, dmembers);
    defer gpa.free(members);

    try std.testing.expect(ucount[0] >= 2 and ucount[0] <= @as(i32, @intCast(e_tot)));
    for (0..rows) |r| {
        try std.testing.expectEqual(@as(i32, @intCast(e_routed)), pick[r * slots + top_k]);
        const gate_f = @as(f32, @floatCast(rig.bf16Value(rig.bf16Bits(logits[r * (e_routed + 1) + e_routed]))));
        const want_sh = @as(f32, @floatCast(rig.bf16Value(rig.bf16Bits(1.0 / (1.0 + @exp(-gate_f))))));
        try std.testing.expectApproxEqAbs(want_sh, wts[r * slots + top_k], 4e-3);
    }
    var seen_pairs: usize = 0;
    for (0..@intCast(ucount[0])) |u| {
        if (u > 0) try std.testing.expect(uids[u] > uids[u - 1]);
        for (0..rows) |m| {
            const p = members[u * rows + m];
            if (p < 0) break;
            try std.testing.expectEqual(uids[u], pick[@intCast(p)]);
            seen_pairs += 1;
        }
    }
    try std.testing.expectEqual(pairs, seen_pairs);

    const x_bf16 = try gpa.alloc(u16, rows * k);
    defer gpa.free(x_bf16);
    for (x_bf16) |*v| v.* = rig.bf16Bits(rng.unit());
    var dx = try t.upload(x_bf16);
    defer dx.free();

    const suh_g = try exl3_test.randomHalves(&rng, e_tot * k);
    defer gpa.free(suh_g);
    const suh_u = try exl3_test.randomHalves(&rng, e_tot * k);
    defer gpa.free(suh_u);
    const svh_g = try exl3_test.randomHalves(&rng, e_tot * inter);
    defer gpa.free(svh_g);
    const svh_u = try exl3_test.randomHalves(&rng, e_tot * inter);
    defer gpa.free(svh_u);
    const suh_d = try exl3_test.randomHalves(&rng, e_tot * inter);
    defer gpa.free(suh_d);
    const svh_d = try exl3_test.randomHalves(&rng, e_tot * k);
    defer gpa.free(svh_d);
    var dsuh_g = try t.upload(suh_g);
    defer dsuh_g.free();
    var dsuh_u = try t.upload(suh_u);
    defer dsuh_u.free();
    var dsvh_g = try t.upload(svh_g);
    defer dsvh_g.free();
    var dsvh_u = try t.upload(svh_u);
    defer dsvh_u.free();
    var dsuh_d = try t.upload(suh_d);
    defer dsuh_d.free();
    var dsvh_d = try t.upload(svh_d);
    defer dsvh_d.free();

    var tg_bufs: [e_tot]DeviceBuffer = undefined;
    var tu_bufs: [e_tot]DeviceBuffer = undefined;
    var td_bufs: [e_tot]DeviceBuffer = undefined;
    var tp_g: [e_tot]u64 = undefined;
    var tp_u: [e_tot]u64 = undefined;
    var tp_d: [e_tot]u64 = undefined;
    var k2_arr: [e_tot]i32 = undefined;
    var e_alloc: usize = 0;
    defer for (0..e_alloc) |e| {
        tg_bufs[e].free();
        tu_bufs[e].free();
        td_bufs[e].free();
    };
    for (0..e_tot) |e| {
        const k2: u32 = if (e == e_routed) 12 else 8;
        const w = fmt.Width{ .halves = @intCast(k2) };
        const wg = try exl3_test.randomTrellis(&rng, w, k, inter);
        defer gpa.free(wg);
        const wu = try exl3_test.randomTrellis(&rng, w, k, inter);
        defer gpa.free(wu);
        const wd = try exl3_test.randomTrellis(&rng, w, inter, k);
        defer gpa.free(wd);
        tg_bufs[e] = try t.upload(wg);
        tu_bufs[e] = try t.upload(wu);
        td_bufs[e] = try t.upload(wd);
        tp_g[e] = at(tg_bufs[e]);
        tp_u[e] = at(tu_bufs[e]);
        tp_d[e] = at(td_bufs[e]);
        k2_arr[e] = @intCast(k2);
        e_alloc = e + 1;
    }
    var dtp_g = try t.upload(&tp_g);
    defer dtp_g.free();
    var dtp_u = try t.upload(&tp_u);
    defer dtp_u.free();
    var dtp_d = try t.upload(&tp_d);
    defer dtp_d.free();
    var dk2 = try t.upload(&k2_arr);
    defer dk2.free();

    var dxh_g = try t.alloc(pairs * k * 2);
    defer dxh_g.free();
    var dxh_u = try t.alloc(pairs * k * 2);
    defer dxh_u.free();
    var dz_gu = try t.alloc(2 * 2 * pairs * inter * 4);
    defer dz_gu.free();
    var dxd = try t.alloc(pairs * inter * 2);
    defer dxd.free();
    var dy_down = try t.alloc(pairs * k * 4);
    defer dy_down.free();

    try exl3.expertsRotIn(&t.on, at(dx), 2, at(dpick), at(dsuh_g), at(dsuh_u), at(dxh_g), at(dxh_u), pairs, k, slots, e_tot, t.stream.handle);
    try exl3.expertsGateUp(&t.on, .{
        .x0 = at(dxh_g),
        .x1 = at(dxh_u),
        .tp0 = at(dtp_g),
        .tp1 = at(dtp_u),
        .k2_0 = at(dk2),
        .k2_1 = at(dk2),
        .uids = at(duids),
        .ucount = at(ducount),
        .members = at(dmembers),
        .z = at(dz_gu),
        .k = @intCast(k),
        .n = @intCast(inter),
        .p = @intCast(pairs),
        .sk = 2,
        .maxm = @intCast(rows),
    }, e_tot, t.stream.handle);
    try exl3.expertsGateUpEpilogue(&t.on, at(dz_gu), at(dpick), at(dsvh_g), at(dsvh_u), at(dsuh_d), at(dxd), pairs, inter, 2, e_tot, 0.0, t.stream.handle);
    try exl3.expertsDown(&t.on, .{
        .x0 = at(dxd),
        .tp0 = at(dtp_d),
        .k2_0 = at(dk2),
        .svh0 = at(dsvh_d),
        .uids = at(duids),
        .ucount = at(ducount),
        .members = at(dmembers),
        .z = at(dy_down),
        .k = @intCast(inter),
        .n = @intCast(k),
        .p = @intCast(pairs),
        .sk = 1,
        .maxm = @intCast(rows),
    }, e_tot, t.stream.handle);
    try t.stream.synchronize();

    const got_down = try rig.download(f32, dy_down);
    defer gpa.free(got_down);

    var dref_g = try t.alloc(inter * 4);
    defer dref_g.free();
    var dref_u = try t.alloc(inter * 4);
    defer dref_u.free();
    var dref_act = try t.alloc(inter * 4);
    defer dref_act.free();
    var dref_xd = try t.alloc(inter * 2);
    defer dref_xd.free();
    var dref_y = try t.alloc(k * 4);
    defer dref_y.free();

    for (0..pairs) |p| {
        const e: usize = @intCast(pick[p]);
        const k2: u32 = @intCast(k2_arr[e]);
        const w = fmt.Width{ .halves = @intCast(k2) };
        const st_gu = exl3_test.layout(w, k, inter, false);
        const st_dn = exl3_test.layout(w, inter, k, false);
        const tg: exl3.Trellis = .{ .words = tp_g[e], .halves = k2, .stride_k = st_gu[0], .stride_nb = st_gu[1] };
        const tu: exl3.Trellis = .{ .words = tp_u[e], .halves = k2, .stride_k = st_gu[0], .stride_nb = st_gu[1] };
        const td: exl3.Trellis = .{ .words = tp_d[e], .halves = k2, .stride_k = st_dn[0], .stride_nb = st_dn[1] };
        try exl3.linear(&t.on, at(dxh_g) + p * k * 2, tg, at(dsvh_g) + e * inter * 2, at(dref_g), 0, 1, k, inter, t.stream.handle);
        try exl3.linear(&t.on, at(dxh_u) + p * k * 2, tu, at(dsvh_u) + e * inter * 2, at(dref_u), 0, 1, k, inter, t.stream.handle);
        try t.stream.synchronize();
        const ref_g = try rig.download(f32, dref_g);
        defer gpa.free(ref_g);
        const ref_u = try rig.download(f32, dref_u);
        defer gpa.free(ref_u);
        const act = try gpa.alloc(f32, inter);
        defer gpa.free(act);
        for (act, ref_g, ref_u) |*a, gv, uv| a.* = @as(f16, @floatCast((gv / (1.0 + @exp(-gv))) * uv));
        try dref_act.upload(0, std.mem.sliceAsBytes(act));
        try exl3.rotIn(&t.on, at(dref_act), 0, at(dsuh_d) + e * inter * 2, at(dref_xd), 1, inter, t.stream.handle);
        try exl3.linear(&t.on, at(dref_xd), td, at(dsvh_d) + e * k * 2, at(dref_y), 0, 1, inter, k, t.stream.handle);
        try t.stream.synchronize();
        const ref_y = try rig.download(f32, dref_y);
        defer gpa.free(ref_y);
        for (ref_y, got_down[p * k ..][0..k]) |a, b| try std.testing.expectApproxEqAbs(a, b, 5e-3);
    }

    // 3. Fused 2-launch M=1 MoE + ordered combine matches row 0 of the general MoE pipeline!
    var dpick1 = try t.alloc(slots * 4);
    defer dpick1.free();
    var dwts1 = try t.alloc(slots * 4);
    defer dwts1.free();
    var dz1 = try t.alloc(2 * 2 * slots * inter * 4);
    defer dz1.free();
    var dy1 = try t.alloc(slots * k * 4);
    defer dy1.free();
    var dout1 = try t.alloc(k * 4);
    defer dout1.free();

    try exl3.moeGateUpFusedM1(&t.on, .{
        .logits = at(dlogits),
        .x = at(dx),
        .suh_g = at(dsuh_g),
        .suh_u = at(dsuh_u),
        .tp_g = at(dtp_g),
        .tp_u = at(dtp_u),
        .k2_g = at(dk2),
        .k2_u = at(dk2),
        .pick = at(dpick1),
        .wts = at(dwts1),
        .z_gu = at(dz1),
        .x_kind = 2,
        .e = @intCast(e_routed),
        .top_k = @intCast(top_k),
        .include_shared = 1,
        .k = @intCast(k),
        .n = @intCast(inter),
        .sk = 2,
        .strips = 0,
    }, t.stream.handle);
    try exl3.moeDownFusedM1(&t.on, .{
        .z_gu = at(dz1),
        .svh_g = at(dsvh_g),
        .svh_u = at(dsvh_u),
        .suh_d = at(dsuh_d),
        .tp_d = at(dtp_d),
        .k2_d = at(dk2),
        .svh_d = at(dsvh_d),
        .pick = at(dpick1),
        .wts = at(dwts1),
        .y_out = at(dy1),
        .i = @intCast(inter),
        .d = @intCast(k),
        .slots = @intCast(slots),
        .sk_gu = 2,
        .strips = 0,
        .limit = 0.0,
    }, t.stream.handle);
    try exl3.moeCombineM1(&t.on, at(dy1), at(dout1), 0, k, slots, t.stream.handle);
    try t.stream.synchronize();

    const pick1 = try rig.download(i32, dpick1);
    defer gpa.free(pick1);
    const wts1 = try rig.download(f32, dwts1);
    defer gpa.free(wts1);
    const out1 = try rig.download(f32, dout1);
    defer gpa.free(out1);
    try std.testing.expectEqualSlices(i32, pick[0..slots], pick1);
    try std.testing.expectEqualSlices(f32, wts[0..slots], wts1);
    for (0..k) |j| {
        var want: f32 = 0.0;
        for (0..slots) |s_idx| want += got_down[s_idx * k + j] * wts[s_idx];
        try std.testing.expectApproxEqAbs(want, out1[j], 1e-3);
    }

    // 4. Fused 3-launch M=2..8 MoE verify matches the general 5-launch MoE pipeline * wts!
    var dz_m4 = try t.alloc(2 * 2 * pairs * inter * 4);
    defer dz_m4.free();
    var dy_m4 = try t.alloc(pairs * k * 4);
    defer dy_m4.free();
    try exl3.moeGateUpFusedM4(&t.on, .{
        .x = at(dx),
        .suh_g = at(dsuh_g),
        .suh_u = at(dsuh_u),
        .tp_g = at(dtp_g),
        .tp_u = at(dtp_u),
        .k2_g = at(dk2),
        .k2_u = at(dk2),
        .uids = at(duids),
        .ucount = at(ducount),
        .members = at(dmembers),
        .z_gu = at(dz_m4),
        .x_kind = 2,
        .k = @intCast(k),
        .n = @intCast(inter),
        .p = @intCast(pairs),
        .sk = 2,
        .maxm = @intCast(rows),
        .slots = @intCast(slots),
        .strips = 0,
    }, e_tot, t.stream.handle);
    try exl3.moeDownFusedM4(&t.on, .{
        .z_gu = at(dz_m4),
        .svh_g = at(dsvh_g),
        .svh_u = at(dsvh_u),
        .suh_d = at(dsuh_d),
        .tp_d = at(dtp_d),
        .k2_d = at(dk2),
        .svh_d = at(dsvh_d),
        .wts = at(dwts),
        .uids = at(duids),
        .ucount = at(ducount),
        .members = at(dmembers),
        .y_out = at(dy_m4),
        .i = @intCast(inter),
        .d = @intCast(k),
        .p = @intCast(pairs),
        .sk_gu = 2,
        .maxm = @intCast(rows),
        .strips = 0,
        .limit = 0.0,
    }, e_tot, t.stream.handle);
    try t.stream.synchronize();
    const got_m4 = try rig.download(f32, dy_m4);
    defer gpa.free(got_m4);
    for (0..pairs) |p| {
        for (0..k) |j| {
            try std.testing.expectApproxEqAbs(got_down[p * k + j] * wts[p], got_m4[p * k + j], 5e-3);
        }
    }
}
