//! Bit-exact GPU verification for small-M router4 (M=1..4) and router16 (M=5..16) with fused select_group_fast.
const std = @import("std");
const rig = @import("rig.zig");
const exl3 = @import("../launches/exl3.zig");
const mm16 = exl3.mm16;
const Rig = rig.Rig;
const gpa = rig.gpa;
const at = rig.at;

fn randAct(rng: *rig.Rng, n: usize, kind: c_int) ![]u16 {
    const out = try gpa.alloc(u16, n);
    for (out) |*v| v.* = if (kind == 2) rig.bf16Bits(rng.unit()) else rig.f16Bits(rng.unit());
    return out;
}

fn checkRouterCase(t: *Rig, d: usize, e: usize, top_k: usize, row_kind: u8, x_kind: c_int, seed: u64) !void {
    var rng: rig.Rng = .{ .state = seed };
    const max_m: usize = 16;
    const slots = top_k + 1;
    const hx = try randAct(&rng, max_m * d, x_kind);
    defer gpa.free(hx);

    const hrows_f32 = try gpa.alloc(f32, e * d);
    defer gpa.free(hrows_f32);
    const hrows_16 = try gpa.alloc(u16, e * d);
    defer gpa.free(hrows_16);
    for (0..e * d) |i| {
        const v = rng.unit() * 0.5;
        if (row_kind == 2) {
            const b = rig.bf16Bits(v);
            hrows_16[i] = b;
            hrows_f32[i] = @bitCast(@as(u32, b) << 16);
        } else if (row_kind == 1) {
            const h = rig.f16Bits(v);
            hrows_16[i] = h;
            hrows_f32[i] = @floatCast(@as(f16, @bitCast(h)));
        } else {
            hrows_16[i] = 0;
            hrows_f32[i] = v;
        }
    }

    var dx = try t.upload(hx);
    defer dx.free();
    var dr32 = try t.upload(hrows_f32);
    defer dr32.free();
    var dr16 = try t.upload(hrows_16);
    defer dr16.free();
    const row_ptr = if (row_kind == 0) at(dr32) else at(dr16);

    var dlog_ref = try t.alloc(max_m * e * 4);
    defer dlog_ref.free();
    var dlog_got = try t.alloc(max_m * e * 4);
    defer dlog_got.free();
    var dpick_ref = try t.alloc(max_m * slots * 4);
    defer dpick_ref.free();
    var dpick_got = try t.alloc(max_m * slots * 4);
    defer dpick_got.free();
    var dwts_ref = try t.alloc(max_m * slots * 4);
    defer dwts_ref.free();
    var dwts_got = try t.alloc(max_m * slots * 4);
    defer dwts_got.free();
    var duids_ref = try t.alloc(e * 4);
    defer duids_ref.free();
    var duids_got = try t.alloc(e * 4);
    defer duids_got.free();
    var duc_ref = try t.alloc(4);
    defer duc_ref.free();
    var duc_got = try t.alloc(4);
    defer duc_got.free();
    var dmem_ref = try t.alloc(e * max_m * 4);
    defer dmem_ref.free();
    var dmem_got = try t.alloc(e * max_m * 4);
    defer dmem_got.free();

    var dflag = try t.upload(&[_]u32{0});
    defer dflag.free();
    const flag_ptr = at(dflag);

    // Reference M=1 logits from router1 for M=1 == M=2,3,4,8,16 row-0 bit-exact invariance.
    try std.testing.expect(try mm16.router(&t.on, at(dx), x_kind, row_ptr, row_kind, at(dlog_ref), null, 0, 1, d, e, t.stream.handle));
    try t.stream.synchronize();
    const m1_logits = try rig.download(u32, dlog_ref);
    defer gpa.free(m1_logits);

    for ([_]usize{ 1, 2, 3, 4, 8, 16 }) |m| {
        // Compute reference per-row logits via M=1 router1, then standalone tf_exl3_moe_select_group!
        for (0..m) |r| {
            try std.testing.expect(try mm16.router(
                &t.on,
                at(dx) + r * d * 2,
                x_kind,
                row_ptr,
                row_kind,
                at(dlog_ref) + r * e * 4,
                null,
                0,
                1,
                d,
                e,
                t.stream.handle,
            ));
        }
        try exl3.moeSelectGroup(
            &t.on,
            at(dlog_ref),
            at(dpick_ref),
            at(dwts_ref),
            at(duids_ref),
            at(duc_ref),
            at(dmem_ref),
            m,
            e - 1,
            top_k,
            true,
            m,
            t.stream.handle,
        );

        // Candidate fused router4 (m <= 4) / router16 (m = 5..16) with pick != null.
        const sel: mm16.Pick = .{
            .pick = at(dpick_got),
            .wts = at(dwts_got),
            .uids = at(duids_got),
            .ucount = at(duc_got),
            .members = at(dmem_got),
            .top_k = top_k,
        };
        try std.testing.expect(try mm16.router(&t.on, at(dx), x_kind, row_ptr, row_kind, at(dlog_got), sel, flag_ptr, m, d, e, t.stream.handle));
        try t.stream.synchronize();

        const lr = try rig.download(u32, dlog_ref);
        defer gpa.free(lr);
        const lg = try rig.download(u32, dlog_got);
        defer gpa.free(lg);
        try std.testing.expectEqualSlices(u32, lr[0 .. m * e], lg[0 .. m * e]);
        // Mandatory M=1 == M=2,3,4,8,16 row-0 bit-exact invariance!
        try std.testing.expectEqualSlices(u32, m1_logits[0..e], lg[0..e]);

        const pr = try rig.download(i32, dpick_ref);
        defer gpa.free(pr);
        const pg = try rig.download(i32, dpick_got);
        defer gpa.free(pg);
        try std.testing.expectEqualSlices(i32, pr[0 .. m * slots], pg[0 .. m * slots]);

        const wr = try rig.download(u32, dwts_ref);
        defer gpa.free(wr);
        const wg = try rig.download(u32, dwts_got);
        defer gpa.free(wg);
        try std.testing.expectEqualSlices(u32, wr[0 .. m * slots], wg[0 .. m * slots]);

        const ucr = try rig.download(i32, duc_ref);
        defer gpa.free(ucr);
        const ucg = try rig.download(i32, duc_got);
        defer gpa.free(ucg);
        try std.testing.expectEqual(ucr[0], ucg[0]);
        const ucnt: usize = @intCast(ucr[0]);

        const ur = try rig.download(i32, duids_ref);
        defer gpa.free(ur);
        const ug = try rig.download(i32, duids_got);
        defer gpa.free(ug);
        try std.testing.expectEqualSlices(i32, ur[0..ucnt], ug[0..ucnt]);

        const mr = try rig.download(i32, dmem_ref);
        defer gpa.free(mr);
        const mg = try rig.download(i32, dmem_got);
        defer gpa.free(mg);
        try std.testing.expectEqualSlices(i32, mr[0 .. ucnt * m], mg[0 .. ucnt * m]);

        // Verify router arrival flag reset cleanly to 0.
        const fl_h = try rig.download(u32, dflag);
        defer gpa.free(fl_h);
        try std.testing.expectEqual(@as(u32, 0), fl_h[0]);
    }
}

test "exl3 router4/router16 verify: 0-ULP bit-exact vs router1+select and M=1==M=2..16 across f32/f16/bf16" {
    const t = try Rig.open(1 << 20);
    defer t.close();
    if (!t.on.dense.wmma12) return;
    // Qwen4 production shape (d=2048, e=257, top_k=8) across all row_kind x x_kind!
    try checkRouterCase(t, 2048, 257, 8, 2, 2, 0xA401);
    try checkRouterCase(t, 2048, 257, 8, 2, 1, 0xA402);
    try checkRouterCase(t, 2048, 257, 8, 1, 2, 0xA403);
    try checkRouterCase(t, 2048, 257, 8, 1, 1, 0xA404);
    try checkRouterCase(t, 2048, 257, 8, 0, 2, 0xA405);
    try checkRouterCase(t, 2048, 257, 8, 0, 1, 0xA406);
    // Non-2048 d and non-8 top_k edge case!
    try checkRouterCase(t, 1024, 129, 4, 2, 2, 0xA407);
}
