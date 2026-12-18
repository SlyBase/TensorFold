//! prefill router split (logits GEMM + select from logits) vs the 1-term bf16 router_select kernel.
//! pick must match exactly and wts must be bit-identical, for M in {17, 96, 512, 2048}.
const std = @import("std");
const rig = @import("rig.zig");
const w4a8_rot = @import("../launches/exl3_w4a8_rot.zig");
const Rig = rig.Rig;
const gpa = rig.gpa;
const at = rig.at;

fn checkSplit(t: *Rig, m: usize, d: usize, e: usize, top_k: usize, seed: u64, timing: bool) !void {
    var rng: rig.Rng = .{ .state = seed };
    const slots = top_k + 1;
    const hx = try gpa.alloc(u16, m * d);
    defer gpa.free(hx);
    for (hx) |*v| v.* = rig.bf16Bits(rng.unit());
    const hr = try gpa.alloc(f32, (e + 1) * d);
    defer gpa.free(hr);
    for (hr) |*v| {
        const b = rig.bf16Bits(rng.unit() * 0.5);
        v.* = @bitCast(@as(u32, b) << 16);
    }
    var dx = try t.upload(hx);
    defer dx.free();
    var dr = try t.upload(hr);
    defer dr.free();
    var dpick_ref = try t.alloc(m * slots * 4);
    defer dpick_ref.free();
    var dwts_ref = try t.alloc(m * slots * 4);
    defer dwts_ref.free();
    var dpick_got = try t.alloc(m * slots * 4);
    defer dpick_got.free();
    var dwts_got = try t.alloc(m * slots * 4);
    defer dwts_got.free();
    var dlog = try t.alloc(m * (e + 1) * 4);
    defer dlog.free();

    const base: w4a8_rot.RouterSelectArgs = .{
        .x = at(dx),
        .rows32 = at(dr),
        .rows16 = 0,
        .pick = at(dpick_ref),
        .wts = at(dwts_ref),
        .shared_wt = 0,
        .kind = 2,
        .m = @intCast(m),
        .k = @intCast(d),
        .experts = @intCast(e),
        .top_k = @intCast(top_k),
        .pick_stride = @intCast(slots),
        .wts_stride = @intCast(slots),
        .m0 = 0,
        .m_count = @intCast(m),
    };
    var got = base;
    got.pick = at(dpick_got);
    got.wts = at(dwts_got);

    // Reference: existing bf16-exact 1-term kernel.
    try w4a8_rot.routerSelectFast(&t.on, base, true, t.stream.handle);
    try t.stream.synchronize();
    // Candidate: new split path.
    try w4a8_rot.routerSelectSplit(&t.on, got, at(dlog), t.stream.handle);
    try t.stream.synchronize();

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
    _ = timing;
}

test "router split: bit-exact vs router_select_bf16 (pick exact, wts bitwise) for M=17,96,512,2048" {
    const t = try Rig.open(1 << 20);
    defer t.close();
    if (!t.on.dense.wmma12) return;
    for ([_]usize{ 17, 96, 512, 2048 }) |m| {
        try checkSplit(t, m, 2048, 256, 8, 0x27_0000 + m, false);
    }
}
