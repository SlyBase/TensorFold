//! Lane K2 GPU check: single-stream multi-row verify MoE (M = 2..16) matches M = 1 bit-for-bit across all widths.
const std = @import("std");
const core = @import("core");
const rig = @import("rig.zig");
const exl3_test = @import("exl3.zig");
const exl3 = @import("../launches/exl3.zig");
const moe = @import("../launches/exl3_moe.zig");

const fmt = core.exl3_format;
const Rig = rig.Rig;
const DeviceBuffer = @import("../memory.zig").DeviceBuffer;
const gpa = rig.gpa;
const at = rig.at;

const Fixture = struct {
    e_routed: usize,
    top_k: usize,
    d: usize,
    inter: usize,
    sk: usize,
    limit: f32,
    bufs: std.ArrayList(DeviceBuffer) = .empty,
    suh_g: u64 = 0,
    suh_u: u64 = 0,
    svh_g: u64 = 0,
    svh_u: u64 = 0,
    suh_d: u64 = 0,
    svh_d: u64 = 0,
    tp_g: u64 = 0,
    tp_u: u64 = 0,
    tp_d: u64 = 0,
    k2_d: u64 = 0,

    fn keep(f: *Fixture, b: DeviceBuffer) !u64 {
        try f.bufs.append(gpa, b);
        return at(b);
    }

    fn deinit(f: *Fixture) void {
        for (f.bufs.items) |*b| b.free();
        f.bufs.deinit(gpa);
    }

    fn init(t: *Rig, rng: *rig.Rng, e_routed: usize, top_k: usize, d: usize, inter: usize, sk: usize, limit: f32, widths: []const u32) !Fixture {
        var f: Fixture = .{ .e_routed = e_routed, .top_k = top_k, .d = d, .inter = inter, .sk = sk, .limit = limit };
        errdefer f.deinit();
        const e_tot = e_routed + 1;
        for ([_]struct { ptr: *u64, len: usize }{
            .{ .ptr = &f.suh_g, .len = d },
            .{ .ptr = &f.suh_u, .len = d },
            .{ .ptr = &f.svh_g, .len = inter },
            .{ .ptr = &f.svh_u, .len = inter },
            .{ .ptr = &f.suh_d, .len = inter },
            .{ .ptr = &f.svh_d, .len = d },
        }) |item| {
            const h = try exl3_test.randomHalves(rng, e_tot * item.len);
            defer gpa.free(h);
            item.ptr.* = try f.keep(try t.upload(h));
        }
        const tp_g = try gpa.alloc(u64, e_tot);
        defer gpa.free(tp_g);
        const tp_u = try gpa.alloc(u64, e_tot);
        defer gpa.free(tp_u);
        const tp_d = try gpa.alloc(u64, e_tot);
        defer gpa.free(tp_d);
        const k2s = try gpa.alloc(i32, e_tot);
        defer gpa.free(k2s);
        for (0..e_tot) |e| {
            const k2: u32 = widths[e];
            const w = fmt.Width{ .halves = @intCast(k2) };
            const wg = try exl3_test.randomTrellis(rng, w, d, inter);
            defer gpa.free(wg);
            const wu = try exl3_test.randomTrellis(rng, w, d, inter);
            defer gpa.free(wu);
            const wd = try exl3_test.randomTrellis(rng, w, inter, d);
            defer gpa.free(wd);
            tp_g[e] = try f.keep(try t.upload(wg));
            tp_u[e] = try f.keep(try t.upload(wu));
            tp_d[e] = try f.keep(try t.upload(wd));
            k2s[e] = @intCast(k2);
        }
        f.tp_g = try f.keep(try t.upload(tp_g));
        f.tp_u = try f.keep(try t.upload(tp_u));
        f.tp_d = try f.keep(try t.upload(tp_d));
        f.k2_d = try f.keep(try t.upload(k2s));
        return f;
    }

    fn runM1(f: *const Fixture, t: *Rig, dx: u64, dlogits: u64, use_wts: bool) ![]f32 {
        const slots = f.top_k + 1;
        var dpick = try t.alloc(slots * 4);
        defer dpick.free();
        var dwts = try t.alloc(slots * 4);
        defer dwts.free();
        var dz = try t.alloc(2 * f.sk * slots * f.inter * 4);
        defer dz.free();
        var dy = try t.alloc(slots * f.d * 4);
        defer dy.free();
        try exl3.moeGateUpFusedM1(&t.on, .{
            .logits = dlogits,
            .x = dx,
            .suh_g = f.suh_g,
            .suh_u = f.suh_u,
            .tp_g = f.tp_g,
            .tp_u = f.tp_u,
            .k2_g = f.k2_d,
            .k2_u = f.k2_d,
            .pick = at(dpick),
            .wts = at(dwts),
            .z_gu = at(dz),
            .x_kind = 2,
            .e = @intCast(f.e_routed),
            .top_k = @intCast(f.top_k),
            .include_shared = 1,
            .k = @intCast(f.d),
            .n = @intCast(f.inter),
            .sk = @intCast(f.sk),
            .strips = 0,
        }, t.stream.handle);
        try exl3.moeDownFusedM1(&t.on, .{
            .z_gu = at(dz),
            .svh_g = f.svh_g,
            .svh_u = f.svh_u,
            .suh_d = f.suh_d,
            .tp_d = f.tp_d,
            .k2_d = f.k2_d,
            .svh_d = f.svh_d,
            .pick = at(dpick),
            .wts = if (use_wts) at(dwts) else 0,
            .y_out = at(dy),
            .i = @intCast(f.inter),
            .d = @intCast(f.d),
            .slots = @intCast(slots),
            .sk_gu = @intCast(f.sk),
            .strips = 0,
            .limit = f.limit,
        }, t.stream.handle);
        try t.stream.synchronize();
        return rig.download(f32, dy);
    }

    fn runVerify(f: *const Fixture, t: *Rig, dx: u64, dlogits: u64, rows: usize, use_wts: bool) ![]f32 {
        const e_tot = f.e_routed + 1;
        const slots = f.top_k + 1;
        const pairs = rows * slots;
        const max_u = @min(e_tot, pairs);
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
        var dz = try t.alloc(2 * f.sk * pairs * f.inter * 4);
        defer dz.free();
        var dy = try t.alloc(pairs * f.d * 4);
        defer dy.free();
        try exl3.moeSelectGroup(&t.on, dlogits, at(dpick), at(dwts), at(duids), at(ducount), at(dmembers), rows, f.e_routed, f.top_k, true, rows, t.stream.handle);
        const gu_arg: moe.FusedGateUpVerifyArgs = .{
            .x = dx,
            .suh_g = f.suh_g,
            .suh_u = f.suh_u,
            .tp_g = f.tp_g,
            .tp_u = f.tp_u,
            .k2_g = f.k2_d,
            .k2_u = f.k2_d,
            .uids = at(duids),
            .ucount = at(ducount),
            .members = at(dmembers),
            .z_gu = at(dz),
            .x_kind = 2,
            .k = @intCast(f.d),
            .n = @intCast(f.inter),
            .p = @intCast(pairs),
            .sk = @intCast(f.sk),
            .maxm = @intCast(rows),
            .slots = @intCast(slots),
            .strips = 0,
        };
        const dn_arg: moe.FusedDownVerifyArgs = .{
            .z_gu = at(dz),
            .svh_g = f.svh_g,
            .svh_u = f.svh_u,
            .suh_d = f.suh_d,
            .tp_d = f.tp_d,
            .k2_d = f.k2_d,
            .svh_d = f.svh_d,
            .wts = if (use_wts) at(dwts) else 0,
            .uids = at(duids),
            .ucount = at(ducount),
            .members = at(dmembers),
            .y_out = at(dy),
            .i = @intCast(f.inter),
            .d = @intCast(f.d),
            .p = @intCast(pairs),
            .sk_gu = @intCast(f.sk),
            .maxm = @intCast(rows),
            .strips = 0,
            .limit = f.limit,
        };
        if (rows <= 8) {
            try exl3.moeGateUpFusedM4(&t.on, gu_arg, max_u, t.stream.handle);
            try exl3.moeDownFusedM4(&t.on, dn_arg, max_u, t.stream.handle);
        } else {
            try exl3.moeGateUpFusedM16(&t.on, gu_arg, max_u, t.stream.handle);
            try moe.moeDownFusedM16(&t.on, dn_arg, max_u, t.stream.handle);
        }
        try t.stream.synchronize();
        return rig.download(f32, dy);
    }
};

fn checkCase(t: *Rig, rng: *rig.Rng, e_routed: usize, top_k: usize, d: usize, inter: usize, sk: usize, limit: f32, widths: []const u32, row_list: []const usize, use_wts: bool) !void {
    var f = try Fixture.init(t, rng, e_routed, top_k, d, inter, sk, limit, widths);
    defer f.deinit();
    const max_r: usize = 16;
    const slots = top_k + 1;
    const logits = try gpa.alloc(f32, max_r * (e_routed + 1));
    defer gpa.free(logits);
    // Bias expert 0 hot so routed experts hit nmem = 1, 2, 4, 5..8, and 9..16 alongside shared expert.
    for (0..max_r) |r| {
        for (0..e_routed + 1) |e| {
            var v = rng.unit() * 2.0;
            if (e == 0) v += 5.0;
            if (e == 1 and r % 2 == 0) v += 4.5;
            if (e == 2 and r < 5) v += 4.5;
            logits[r * (e_routed + 1) + e] = v;
        }
    }
    const x = try gpa.alloc(u16, max_r * d);
    defer gpa.free(x);
    for (x) |*v| v.* = rig.bf16Bits(rng.unit() * 0.5);
    var dlogits = try t.upload(logits);
    defer dlogits.free();
    var dx = try t.upload(x);
    defer dx.free();

    const per_row = slots * d;
    var ref_rows: [max_r][]f32 = undefined;
    var got_ref: usize = 0;
    defer for (0..got_ref) |i| gpa.free(ref_rows[i]);
    for (0..max_r) |r| {
        ref_rows[r] = try f.runM1(t, at(dx) + r * d * 2, at(dlogits) + r * (e_routed + 1) * 4, use_wts);
        got_ref += 1;
    }

    for (row_list) |rows| {
        const y = try f.runVerify(t, at(dx), at(dlogits), rows, use_wts);
        defer gpa.free(y);
        for (0..rows) |r| {
            try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(ref_rows[r]), std.mem.sliceAsBytes(y[r * per_row ..][0..per_row]));
        }
    }
}

test "lane K2 multi-row MoE verify: 0-ULP bit-exact M=1 == M=2..16 for Qwen4 shape (k8+k12) and all widths" {
    const t = try Rig.open(128 * 1024 * 1024);
    defer t.close();
    var rng: rig.Rng = .{ .state = 0xCA20_2016 };

    // 1. Qwen4-35B-A3B exact shape: D=2048, I=512, SK=4, top_k=8, slots=9, k2=8 routed + k2=12 shared.
    var w_q4: [25]u32 = undefined;
    for (0..24) |i| w_q4[i] = 8;
    w_q4[24] = 12;
    try checkCase(t, &rng, 24, 8, 2048, 512, 4, 0.0, &w_q4, &.{ 2, 3, 4, 5, 6, 7, 8, 9, 12, 16 }, false);
    try checkCase(t, &rng, 24, 8, 2048, 512, 4, 7.0, &w_q4, &.{ 4, 8, 16 }, true);

    // 2. All 6 EXL3 widths (k2 in {4, 6, 8, 10, 12, 16}) and k_slice=1024 (I=1024) at M=2..16.
    const w_all = [_]u32{ 4, 6, 8, 10, 12, 16, 8, 10, 16 };
    try checkCase(t, &rng, 8, 4, 1024, 512, 1, 0.0, &w_all, &.{ 2, 5, 8, 9, 16 }, false);
}
