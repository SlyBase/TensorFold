//! Cold-MALL GPU microbenches for rc3h x1 verify optimizations.
const std = @import("std");
const core = @import("core");
const rig = @import("rig.zig");
const exl3_test = @import("exl3.zig");
const exl3 = @import("../launches/exl3.zig");
const moe = @import("../launches/exl3_moe.zig");
const anchor = @import("../launches/anchor.zig");

const fmt = core.exl3_format;
const Rig = rig.Rig;
const DeviceBuffer = @import("../memory.zig").DeviceBuffer;
const gpa = rig.gpa;
const at = rig.at;

test "rc3h_x1: cold-MALL microbenches (MoE verify, denseGnormM16, convRingAb)" {
    if (std.c.getenv("TF_BENCH_RC3H") == null) return;
    const t = try Rig.open(1 << 20);
    defer t.close();
    const o = t.ops(&t.on);

    // 1) denseRotSkGnormM16 cold-MALL (16 layers * 8.4 MB = 134 MB > 64 MiB MALL)
    {
        const k: usize = 4096;
        const n: usize = 2048;
        const sk: usize = exl3.splitK(n / 128, k);
        const nl: usize = 16;
        const w = fmt.Width{ .halves = 16 };
        const words_n = (k / 16) * (n / 16) * 4 * w.halves;
        var trs: [nl]DeviceBuffer = undefined;
        for (0..nl) |i| {
            trs[i] = try t.alloc(words_n * 4);
            try trs[i].fill8(@intCast(i + 1));
        }
        defer for (0..nl) |i| trs[i].free();
        var dy = try t.alloc(16 * k * 4);
        defer dy.free();
        var dw = try t.alloc(128 * 4);
        defer dw.free();
        var dz = try t.alloc(16 * k * 2);
        defer dz.free();
        var dsuh = try t.alloc(k * 2);
        defer dsuh.free();
        var dsvh = try t.alloc(n * 2);
        defer dsvh.free();
        var dgn = try t.alloc(16 * k * 2);
        defer dgn.free();
        var dpart = try t.alloc(sk * 16 * n * 4);
        defer dpart.free();
        var dout = try t.alloc(16 * n * 2);
        defer dout.free();
        const iters: usize = 6;
        for ([_]usize{ 4, 8, 16 }) |m| {
            for (0..nl) |i| {
                const tr = exl3.stored(at(trs[i]), 16, n);
                try o.gnormOut(at(dy), at(dw), .{ .ptr = at(dz), .kind = .bf16 }, .{ .ptr = at(dgn), .kind = .bf16 }, m * 32, 128, 1e-6, .sigmoid);
                try exl3.denseRotSplitK(&t.on, at(dgn), 2, at(dsuh), tr, at(dsvh), at(dout), at(dpart), t.on.exl3.flags, 2, m, k, n, sk, t.stream.handle);
            }
            try t.stream.synchronize();
            const t0 = std.Io.Clock.awake.now(std.testing.io);
            for (0..iters) |_| {
                for (0..nl) |i| {
                    const tr = exl3.stored(at(trs[i]), 16, n);
                    try o.gnormOut(at(dy), at(dw), .{ .ptr = at(dz), .kind = .bf16 }, .{ .ptr = at(dgn), .kind = .bf16 }, m * 32, 128, 1e-6, .sigmoid);
                    try exl3.denseRotSplitK(&t.on, at(dgn), 2, at(dsuh), tr, at(dsvh), at(dout), at(dpart), t.on.exl3.flags, 2, m, k, n, sk, t.stream.handle);
                }
            }
            try t.stream.synchronize();
            const t1 = std.Io.Clock.awake.now(std.testing.io);
            for (0..nl) |i| {
                const tr = exl3.stored(at(trs[i]), 16, n);
                try exl3.m5.denseRotSkGnormM16(&t.on, 16, .{
                    .gnorm_y = at(dy),
                    .gnorm_w = at(dw),
                    .gnorm_z = at(dz),
                    .suh = at(dsuh),
                    .t = tr.words,
                    .stride_k = @intCast(tr.stride_k),
                    .stride_nb = @intCast(tr.stride_nb),
                    .svh = at(dsvh),
                    .y = at(dout),
                    .z = at(dpart),
                    .flags = t.on.exl3.flags,
                    .x_kind = 2,
                    .y_kind = 2,
                    .gnorm_sig = 1,
                    .gnorm_eps = 1e-6,
                    .m = @intCast(m),
                    .k = @intCast(k),
                    .n = @intCast(n),
                    .sk = @intCast(sk),
                }, t.stream.handle);
            }
            try t.stream.synchronize();
            const t2 = std.Io.Clock.awake.now(std.testing.io);
            for (0..iters) |_| {
                for (0..nl) |i| {
                    const tr = exl3.stored(at(trs[i]), 16, n);
                    try exl3.m5.denseRotSkGnormM16(&t.on, 16, .{
                        .gnorm_y = at(dy),
                        .gnorm_w = at(dw),
                        .gnorm_z = at(dz),
                        .suh = at(dsuh),
                        .t = tr.words,
                        .stride_k = @intCast(tr.stride_k),
                        .stride_nb = @intCast(tr.stride_nb),
                        .svh = at(dsvh),
                        .y = at(dout),
                        .z = at(dpart),
                        .flags = t.on.exl3.flags,
                        .x_kind = 2,
                        .y_kind = 2,
                        .gnorm_sig = 1,
                        .gnorm_eps = 1e-6,
                        .m = @intCast(m),
                        .k = @intCast(k),
                        .n = @intCast(n),
                        .sk = @intCast(sk),
                    }, t.stream.handle);
                }
            }
            try t.stream.synchronize();
            const t3 = std.Io.Clock.awake.now(std.testing.io);
            const b_us = @as(f64, @floatFromInt(t0.durationTo(t1).nanoseconds)) / 1000.0 / @as(f64, @floatFromInt(iters * nl));
            const f_us = @as(f64, @floatFromInt(t2.durationTo(t3).nanoseconds)) / 1000.0 / @as(f64, @floatFromInt(iters * nl));
            std.debug.print("GNORM_DENSE_BENCH M={d:2}: 2-launch={d:6.2} us  fused={d:6.2} us  save={d:6.1} us/30L ({d:.2}x)\n", .{ m, b_us, f_us, (b_us - f_us) * 30.0, b_us / f_us });
        }
    }

    // 2) MoE verify cold-MALL bench (3-launch vs fused 2-launch, 128 MiB L2/MALL flush)
    {
        var rng: rig.Rng = .{ .state = 0xD001 };
        const e_routed: usize = 64;
        const e_tot: usize = e_routed + 1;
        const top_k: usize = 8;
        const slots: usize = top_k + 1;
        const d: usize = 2048;
        const inter: usize = 512;
        const sk: usize = 4;
        var flush = try t.alloc(128 << 20);
        defer flush.free();
        var bufs: std.ArrayList(DeviceBuffer) = .empty;
        defer {
            for (bufs.items) |*b| b.free();
            bufs.deinit(gpa);
        }
        const keep = struct {
            fn add(l: *std.ArrayList(DeviceBuffer), b: DeviceBuffer) !u64 {
                try l.append(gpa, b);
                return at(b);
            }
        }.add;
        const suh_g = try keep(&bufs, try t.alloc(e_tot * d * 2));
        const suh_u = try keep(&bufs, try t.alloc(e_tot * d * 2));
        const svh_g = try keep(&bufs, try t.alloc(e_tot * inter * 2));
        const svh_u = try keep(&bufs, try t.alloc(e_tot * inter * 2));
        const suh_d = try keep(&bufs, try t.alloc(e_tot * inter * 2));
        const svh_d = try keep(&bufs, try t.alloc(e_tot * d * 2));
        const tp_g_h = try gpa.alloc(u64, e_tot);
        defer gpa.free(tp_g_h);
        const tp_u_h = try gpa.alloc(u64, e_tot);
        defer gpa.free(tp_u_h);
        const tp_d_h = try gpa.alloc(u64, e_tot);
        defer gpa.free(tp_d_h);
        const k2_h = try gpa.alloc(i32, e_tot);
        defer gpa.free(k2_h);
        for (0..e_tot) |e| {
            const hv: u32 = if (e == e_routed) 16 else if (e % 5 == 0) 10 else 8;
            k2_h[e] = @intCast(hv);
            const wn = (d / 16) * (inter / 16) * 4 * hv * 4;
            tp_g_h[e] = try keep(&bufs, try t.alloc(wn));
            tp_u_h[e] = try keep(&bufs, try t.alloc(wn));
            tp_d_h[e] = try keep(&bufs, try t.alloc(wn));
        }
        const tp_g = try keep(&bufs, try t.upload(tp_g_h));
        const tp_u = try keep(&bufs, try t.upload(tp_u_h));
        const tp_d = try keep(&bufs, try t.upload(tp_d_h));
        const k2_d = try keep(&bufs, try t.upload(k2_h));
        const dx = try keep(&bufs, try t.alloc(16 * d * 2));
        const hlog = try gpa.alloc(f32, 16 * e_tot);
        defer gpa.free(hlog);
        for (hlog) |*v| v.* = (rng.unit() * 2.0 - 1.0) * 3.0;
        const dlog = try keep(&bufs, try t.upload(hlog));
        const dpick = try keep(&bufs, try t.alloc(16 * slots * 4));
        const dwts = try keep(&bufs, try t.alloc(16 * slots * 4));
        const duids = try keep(&bufs, try t.alloc(e_tot * 4));
        const duc = try keep(&bufs, try t.alloc(4));
        const dmem = try keep(&bufs, try t.alloc(e_tot * 16 * 4));
        const dz = try keep(&bufs, try t.alloc(2 * sk * 16 * slots * inter * 4));
        const dxd = try keep(&bufs, try t.alloc(16 * slots * inter * 2));
        const dy = try keep(&bufs, try t.alloc(16 * slots * d * 4));
        const dout = try keep(&bufs, try t.alloc(16 * d * 2));
        var dflags = try t.alloc(exl3.Fns.flags_cap * 4);
        defer dflags.free();
        try dflags.fill8(0);
        for ([_]usize{ 4, 8, 16 }) |m| {
            const pairs = m * slots;
            const max_u = @min(e_tot, pairs);
            try exl3.moeSelectGroup(&t.on, dlog, dpick, dwts, duids, duc, dmem, m, e_routed, top_k, true, m, t.stream.handle);
            try t.stream.synchronize();
            const gu_b: moe.FusedGateUpVerifyArgs = .{ .x = dx, .suh_g = suh_g, .suh_u = suh_u, .tp_g = tp_g, .tp_u = tp_u, .k2_g = k2_d, .k2_u = k2_d, .uids = duids, .ucount = duc, .members = dmem, .z_gu = dz, .x_kind = 2, .k = @intCast(d), .n = @intCast(inter), .p = @intCast(pairs), .sk = @intCast(sk), .maxm = @intCast(m), .slots = @intCast(slots), .strips = 0 };
            const dn_b: moe.FusedDownVerifyArgs = .{ .z_gu = dz, .svh_g = svh_g, .svh_u = svh_u, .suh_d = suh_d, .tp_d = tp_d, .k2_d = k2_d, .svh_d = svh_d, .wts = 0, .uids = duids, .ucount = duc, .members = dmem, .y_out = dy, .i = @intCast(inter), .d = @intCast(d), .p = @intCast(pairs), .sk_gu = @intCast(sk), .maxm = @intCast(m), .strips = 0, .limit = 7.0 };
            var gu_f = gu_b;
            gu_f.svh_g = svh_g;
            gu_f.svh_u = svh_u;
            gu_f.suh_d = suh_d;
            gu_f.xd = dxd;
            gu_f.flags = at(dflags);
            gu_f.limit = 7.0;
            var dn_f = dn_b;
            dn_f.xd = dxd;
            dn_f.out = dout;
            dn_f.flags = at(dflags);
            dn_f.comb_wts = dwts;
            dn_f.out_kind = 2;
            dn_f.slots = @intCast(slots);
            const iters: usize = 8;
            var b_ns: u64 = 0;
            var f_ns: u64 = 0;
            for (0..iters) |_| {
                try flush.fill8(1);
                try t.stream.synchronize();
                const t0 = std.Io.Clock.awake.now(std.testing.io);
                if (m <= 8) {
                    try exl3.moeGateUpFusedM4(&t.on, gu_b, max_u, t.stream.handle);
                    try exl3.moeDownFusedM4(&t.on, dn_b, max_u, t.stream.handle);
                } else {
                    try exl3.moeGateUpFusedM16(&t.on, gu_b, max_u, t.stream.handle);
                    try moe.moeDownFusedM16(&t.on, dn_b, max_u, t.stream.handle);
                }
                try o.moeCombine(dy, dwts, .{ .ptr = dout, .kind = .bf16 }, m, slots, d);
                try t.stream.synchronize();
                b_ns += @intCast(t0.durationTo(std.Io.Clock.awake.now(std.testing.io)).nanoseconds);
                try flush.fill8(2);
                try t.stream.synchronize();
                const t1 = std.Io.Clock.awake.now(std.testing.io);
                if (m <= 8) {
                    try exl3.moeGateUpFusedM4(&t.on, gu_f, max_u, t.stream.handle);
                    try exl3.moeDownFusedM4(&t.on, dn_f, max_u, t.stream.handle);
                } else {
                    try exl3.moeGateUpFusedM16(&t.on, gu_f, max_u, t.stream.handle);
                    try moe.moeDownFusedM16(&t.on, dn_f, max_u, t.stream.handle);
                }
                try t.stream.synchronize();
                f_ns += @intCast(t1.durationTo(std.Io.Clock.awake.now(std.testing.io)).nanoseconds);
            }
            const b_us = @as(f64, @floatFromInt(b_ns)) / 1000.0 / @as(f64, @floatFromInt(iters));
            const f_us = @as(f64, @floatFromInt(f_ns)) / 1000.0 / @as(f64, @floatFromInt(iters));
            std.debug.print("MOE_VERIFY_BENCH M={d:2}: 3-launch={d:6.2} us  fused2={d:6.2} us  save={d:6.1} us/40L ({d:.2}x)\n", .{ m, b_us, f_us, (b_us - f_us) * 40.0, b_us / f_us });
        }
    }
}
