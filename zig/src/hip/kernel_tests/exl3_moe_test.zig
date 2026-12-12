//! EXL3 grouped MoE GPU tests against core.exl3_format CPU reference, plus --alone == --serial bit equality.

const std = @import("std");
const core = @import("core");
const rig = @import("rig.zig");
const h = @import("exl3_prefill.zig");
const pre = @import("../launches/exl3_prefill.zig");
const w4a8 = @import("../launches/exl3_w4a8.zig");
const moe = @import("../moe.zig");
const moe_exl3 = @import("../moe_exl3.zig");
const ops = @import("../ops/ops.zig");
const DeviceBuffer = @import("../memory.zig").DeviceBuffer;
const fmt = core.exl3_format;

const Rig = rig.Rig;
const gpa = rig.gpa;
const at = rig.at;

test "exl3 grouped MoE pipeline matches CPU reference and --alone == --serial bit-for-bit" {
    const t = try Rig.open(1 << 20);
    defer t.close();
    var rng: rig.Rng = .{ .state = 0xE3A4 };
    const rows: usize = 95;
    const experts: usize = 16;
    const top_k: usize = 4;
    const pairs: usize = rows * top_k;
    const k: usize = 256;
    const n: usize = 256;
    const d: usize = 256;
    const halves: u32 = 8;
    const w = fmt.Width{ .halves = halves };

    const x = try h.randomBf16(&rng, rows * k);
    defer gpa.free(x);
    const pick = try gpa.alloc(i32, pairs);
    defer gpa.free(pick);
    const wts = try gpa.alloc(f32, pairs);
    defer gpa.free(wts);
    for (0..rows) |r| {
        var used: [experts]bool = @splat(false);
        var sum: f32 = 0;
        for (0..top_k) |s| {
            var e: usize = @intCast(rng.next() % experts);
            while (used[e]) e = (e + 1) % experts;
            used[e] = true;
            pick[r * top_k + s] = @intCast(e);
            const wt = @abs(rng.unit()) + 0.1;
            wts[r * top_k + s] = wt;
            sum += wt;
        }
        for (0..top_k) |s| wts[r * top_k + s] /= sum;
    }

    const suh_g = try h.randomHalves(&rng, experts * k);
    defer gpa.free(suh_g);
    const suh_u = try h.randomHalves(&rng, experts * k);
    defer gpa.free(suh_u);
    const svh_g = try h.randomHalves(&rng, experts * n);
    defer gpa.free(svh_g);
    const svh_u = try h.randomHalves(&rng, experts * n);
    defer gpa.free(svh_u);
    const suh_d = try h.randomHalves(&rng, experts * n);
    defer gpa.free(suh_d);
    const svh_d = try h.randomHalves(&rng, experts * d);
    defer gpa.free(svh_d);

    const e_gu_words = (k / 16) * (n / 16) * w.tileWords();
    const e_dn_words = (n / 16) * (d / 16) * w.tileWords();
    const tg = try gpa.alloc(i16, experts * e_gu_words);
    defer gpa.free(tg);
    const tu = try gpa.alloc(i16, experts * e_gu_words);
    defer gpa.free(tu);
    const td = try gpa.alloc(i16, experts * e_dn_words);
    defer gpa.free(td);
    for (tg) |*v| v.* = @bitCast(@as(u16, @truncate(rng.next())));
    for (tu) |*v| v.* = @bitCast(@as(u16, @truncate(rng.next())));
    for (td) |*v| v.* = @bitCast(@as(u16, @truncate(rng.next())));

    var dx = try t.upload(x);
    defer dx.free();
    var dpick = try t.upload(pick);
    defer dpick.free();
    var dwts = try t.upload(wts);
    defer dwts.free();
    var dsuhg = try t.upload(suh_g);
    defer dsuhg.free();
    var dsuhu = try t.upload(suh_u);
    defer dsuhu.free();
    var dsvhg = try t.upload(svh_g);
    defer dsvhg.free();
    var dsvhu = try t.upload(svh_u);
    defer dsvhu.free();
    var dsuhd = try t.upload(suh_d);
    defer dsuhd.free();
    var dsvhd = try t.upload(svh_d);
    defer dsvhd.free();
    var dtg = try t.upload(tg);
    defer dtg.free();
    var dtu = try t.upload(tu);
    defer dtu.free();
    var dtd = try t.upload(td);
    defer dtd.free();

    const cap = pre.moeCapacity(pairs, experts, pre.moe_tile);
    var dmem = try t.alloc(pairs * 4);
    defer dmem.free();
    var ditems = try t.alloc(cap * 3 * 4);
    defer ditems.free();
    var dicnt = try t.alloc(4);
    defer dicnt.free();
    var dxg = try t.alloc(pairs * k * 2);
    defer dxg.free();
    var dxu = try t.alloc(pairs * k * 2);
    defer dxu.free();
    var dxd = try t.alloc(pairs * n * 2);
    defer dxd.free();
    var dy = try t.alloc(pairs * d * 4);
    defer dy.free();
    var dout = try t.alloc(rows * d * 4);
    defer dout.free();

    const st_gu = h.stridesOf(w, k, n, false);
    const st_dn = h.stridesOf(w, n, d, false);
    const se_gu: i64 = @intCast(e_gu_words / 2);
    const se_dn: i64 = @intCast(e_dn_words / 2);

    try pre.moeRoute(&t.on, at(dpick), pairs, experts, pre.moe_tile, at(dmem), at(ditems), at(dicnt), cap, t.stream.handle);
    try pre.moeRotIn(&t.on, at(dx), 2, at(ditems), at(dicnt), at(dmem), at(dsuhg), at(dsuhu), at(dxg), at(dxu), k, top_k, 0, cap, t.stream.handle);
    try pre.moeGateUp(&t.on, halves, .{
        .xg = at(dxg),
        .xu = at(dxu),
        .tg_base = at(dtg),
        .tu_base = at(dtu),
        .tg_ptrs = 0,
        .tu_ptrs = 0,
        .stride_e = se_gu,
        .stride_k = st_gu[0],
        .stride_nb = st_gu[1],
        .items = at(ditems),
        .item_count = at(dicnt),
        .svh_g = at(dsvhg),
        .svh_u = at(dsvhu),
        .suh_d = at(dsuhd),
        .xd = at(dxd),
        .k = k,
        .n = n,
        .limit = 0,
        .act_mode = 1,
        .item_start = 0,
    }, cap, t.stream.handle);
    try pre.moeDown(&t.on, halves, .{
        .xd = at(dxd),
        .td_base = at(dtd),
        .td_ptrs = 0,
        .stride_e = se_dn,
        .stride_k = st_dn[0],
        .stride_nb = st_dn[1],
        .items = at(ditems),
        .item_count = at(dicnt),
        .members = at(dmem),
        .svh_d = at(dsvhd),
        .y = at(dy),
        .y_kind = 0,
        .k = n,
        .d = d,
        .item_start = 0,
    }, cap, t.stream.handle);
    try pre.moeCombine(&t.on, at(dy), 0, at(dwts), 0, at(dout), 0, rows, top_k, top_k, d, t.stream.handle);
    try t.stream.synchronize();

    const got = try rig.download(f32, dout);
    defer gpa.free(got);

    const probe: usize = 71;
    const ref_row = try gpa.alloc(f32, d);
    defer gpa.free(ref_row);
    @memset(ref_row, 0);
    const wg = try gpa.alloc(f16, k * n);
    defer gpa.free(wg);
    const wu = try gpa.alloc(f16, k * n);
    defer gpa.free(wu);
    const wd = try gpa.alloc(f16, n * d);
    defer gpa.free(wd);
    for (0..top_k) |s| {
        const e: usize = @intCast(pick[probe * top_k + s]);
        const wt = wts[probe * top_k + s];
        const x1 = x[probe * k ..][0..k];
        const xg_c = try h.rotInCpuBf16(x1, suh_g[e * k ..][0..k], 1, k);
        defer gpa.free(xg_c);
        const xu_c = try h.rotInCpuBf16(x1, suh_u[e * k ..][0..k], 1, k);
        defer gpa.free(xu_c);
        fmt.unpack(w, .mul1, tg[e * e_gu_words ..][0..e_gu_words], k / 16, n / 16, wg);
        fmt.unpack(w, .mul1, tu[e * e_gu_words ..][0..e_gu_words], k / 16, n / 16, wu);
        fmt.unpack(w, .mul1, td[e * e_dn_words ..][0..e_dn_words], n / 16, d / 16, wd);
        const g_c = try h.denseCpu(xg_c, wg, svh_g[e * n ..][0..n], 1, k, n);
        defer gpa.free(g_c);
        const u_c = try h.denseCpu(xu_c, wu, svh_u[e * n ..][0..n], 1, k, n);
        defer gpa.free(u_c);
        const xd_c = try gpa.alloc(u16, n);
        defer gpa.free(xd_c);
        for (0..n / 128) |b| {
            var v: [128]f32 = undefined;
            for (&v, 0..) |*el, q| {
                const sc: f32 = @floatCast(rig.f16Value(suh_d[e * n + b * 128 + q]));
                el.* = h.swigluCpu(g_c[b * 128 + q], u_c[b * 128 + q], 0, 1) * sc;
            }
            h.fwht128(&v);
            for (v, 0..) |el, q| xd_c[b * 128 + q] = @bitCast(@as(f16, @floatCast(el * h.had)));
        }
        const y_c = try h.denseCpu(xd_c, wd, svh_d[e * d ..][0..d], 1, n, d);
        defer gpa.free(y_c);
        for (ref_row, y_c) |*dst, src| dst.* += src * wt;
    }
    try std.testing.expect(h.maxAbsDiff(ref_row, got[probe * d ..][0..d]) < 1e-2);

    var dpick1 = try t.upload(pick[probe * top_k ..][0..top_k]);
    defer dpick1.free();
    var dwts1 = try t.upload(wts[probe * top_k ..][0..top_k]);
    defer dwts1.free();
    var dout1 = try t.alloc(d * 4);
    defer dout1.free();
    const cap1 = pre.moeCapacity(top_k, experts, pre.moe_tile);
    try pre.moeRoute(&t.on, at(dpick1), top_k, experts, pre.moe_tile, at(dmem), at(ditems), at(dicnt), cap1, t.stream.handle);
    try pre.moeRotIn(&t.on, at(dx) + probe * k * 2, 2, at(ditems), at(dicnt), at(dmem), at(dsuhg), at(dsuhu), at(dxg), at(dxu), k, top_k, 0, cap1, t.stream.handle);
    try pre.moeGateUp(&t.on, halves, .{
        .xg = at(dxg),
        .xu = at(dxu),
        .tg_base = at(dtg),
        .tu_base = at(dtu),
        .tg_ptrs = 0,
        .tu_ptrs = 0,
        .stride_e = se_gu,
        .stride_k = st_gu[0],
        .stride_nb = st_gu[1],
        .items = at(ditems),
        .item_count = at(dicnt),
        .svh_g = at(dsvhg),
        .svh_u = at(dsvhu),
        .suh_d = at(dsuhd),
        .xd = at(dxd),
        .k = k,
        .n = n,
        .limit = 0,
        .act_mode = 1,
        .item_start = 0,
    }, cap1, t.stream.handle);
    try pre.moeDown(&t.on, halves, .{
        .xd = at(dxd),
        .td_base = at(dtd),
        .td_ptrs = 0,
        .stride_e = se_dn,
        .stride_k = st_dn[0],
        .stride_nb = st_dn[1],
        .items = at(ditems),
        .item_count = at(dicnt),
        .members = at(dmem),
        .svh_d = at(dsvhd),
        .y = at(dy),
        .y_kind = 0,
        .k = n,
        .d = d,
        .item_start = 0,
    }, cap1, t.stream.handle);
    try pre.moeCombine(&t.on, at(dy), 0, at(dwts1), 0, at(dout1), 0, 1, top_k, top_k, d, t.stream.handle);
    try t.stream.synchronize();
    const got1 = try rig.download(f32, dout1);
    defer gpa.free(got1);
    try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(got[probe * d ..][0..d]), std.mem.sliceAsBytes(got1));
}

const MoeFixture = struct {
    dx: DeviceBuffer,
    dr: DeviceBuffer,
    r_tg: DeviceBuffer,
    r_tu: DeviceBuffer,
    r_td: DeviceBuffer,
    r_suhg: DeviceBuffer,
    r_suhu: DeviceBuffer,
    r_svhg: DeviceBuffer,
    r_svhu: DeviceBuffer,
    r_suhd: DeviceBuffer,
    r_svhd: DeviceBuffer,
    s_tg: DeviceBuffer,
    s_tu: DeviceBuffer,
    s_td: DeviceBuffer,
    s_suhg: DeviceBuffer,
    s_suhu: DeviceBuffer,
    s_svhg: DeviceBuffer,
    s_svhu: DeviceBuffer,
    s_suhd: DeviceBuffer,
    s_svhd: DeviceBuffer,
    stacks: moe_exl3.Stacks,
    cfg: moe.Routed,

    fn init(t: *Rig, seed: u64, rows: usize, experts: usize, top_k: usize, d: usize, width: usize) !MoeFixture {
        var rng: rig.Rng = .{ .state = seed };
        const w_r = fmt.Width{ .halves = 8 };
        const w_s = fmt.Width{ .halves = 12 };
        const x = try h.randomBf16(&rng, rows * d);
        defer gpa.free(x);
        const router = try gpa.alloc(f32, (experts + 1) * d);
        defer gpa.free(router);
        for (router) |*v| v.* = rng.unit() * 0.5;
        const r_tg = try h.randomTrellis(&rng, w_r, experts * d, width);
        defer gpa.free(r_tg);
        const r_tu = try h.randomTrellis(&rng, w_r, experts * d, width);
        defer gpa.free(r_tu);
        const r_td = try h.randomTrellis(&rng, w_r, experts * width, d);
        defer gpa.free(r_td);
        const r_suhg = try h.randomHalves(&rng, experts * d);
        defer gpa.free(r_suhg);
        const r_suhu = try h.randomHalves(&rng, experts * d);
        defer gpa.free(r_suhu);
        const r_svhg = try h.randomHalves(&rng, experts * width);
        defer gpa.free(r_svhg);
        const r_svhu = try h.randomHalves(&rng, experts * width);
        defer gpa.free(r_svhu);
        const r_suhd = try h.randomHalves(&rng, experts * width);
        defer gpa.free(r_suhd);
        const r_svhd = try h.randomHalves(&rng, experts * d);
        defer gpa.free(r_svhd);
        const s_tg = try h.randomTrellis(&rng, w_s, d, width);
        defer gpa.free(s_tg);
        const s_tu = try h.randomTrellis(&rng, w_s, d, width);
        defer gpa.free(s_tu);
        const s_td = try h.randomTrellis(&rng, w_s, width, d);
        defer gpa.free(s_td);
        const s_suhg = try h.randomHalves(&rng, d);
        defer gpa.free(s_suhg);
        const s_suhu = try h.randomHalves(&rng, d);
        defer gpa.free(s_suhu);
        const s_svhg = try h.randomHalves(&rng, width);
        defer gpa.free(s_svhg);
        const s_svhu = try h.randomHalves(&rng, width);
        defer gpa.free(s_svhu);
        const s_suhd = try h.randomHalves(&rng, width);
        defer gpa.free(s_suhd);
        const s_svhd = try h.randomHalves(&rng, d);
        defer gpa.free(s_svhd);

        var f: MoeFixture = .{
            .dx = try t.upload(x),
            .dr = try t.upload(router),
            .r_tg = try t.upload(r_tg),
            .r_tu = try t.upload(r_tu),
            .r_td = try t.upload(r_td),
            .r_suhg = try t.upload(r_suhg),
            .r_suhu = try t.upload(r_suhu),
            .r_svhg = try t.upload(r_svhg),
            .r_svhu = try t.upload(r_svhu),
            .r_suhd = try t.upload(r_suhd),
            .r_svhd = try t.upload(r_svhd),
            .s_tg = try t.upload(s_tg),
            .s_tu = try t.upload(s_tu),
            .s_td = try t.upload(s_td),
            .s_suhg = try t.upload(s_suhg),
            .s_suhu = try t.upload(s_suhu),
            .s_svhg = try t.upload(s_svhg),
            .s_svhu = try t.upload(s_svhu),
            .s_suhd = try t.upload(s_suhd),
            .s_svhd = try t.upload(s_svhd),
            .stacks = undefined,
            .cfg = undefined,
        };
        const w32: u32 = @intCast(width);
        const d32: u32 = @intCast(d);
        const e32: u32 = @intCast(experts);
        f.stacks = .{
            .routed = .{
                .gate = .{ .n = w32, .k = d32, .exl3 = .{ .trellis = at(f.r_tg), .suh = at(f.r_suhg), .svh = at(f.r_svhg), .halves = 8, .experts = e32 } },
                .up = .{ .n = w32, .k = d32, .exl3 = .{ .trellis = at(f.r_tu), .suh = at(f.r_suhu), .svh = at(f.r_svhu), .halves = 8, .experts = e32 } },
                .down = .{ .n = d32, .k = w32, .exl3 = .{ .trellis = at(f.r_td), .suh = at(f.r_suhd), .svh = at(f.r_svhd), .halves = 8, .experts = e32 } },
            },
            .shared = .{
                .gate = .{ .n = w32, .k = d32, .exl3 = .{ .trellis = at(f.s_tg), .suh = at(f.s_suhg), .svh = at(f.s_svhg), .halves = 12, .experts = 1 } },
                .up = .{ .n = w32, .k = d32, .exl3 = .{ .trellis = at(f.s_tu), .suh = at(f.s_suhu), .svh = at(f.s_svhu), .halves = 12, .experts = 1 } },
                .down = .{ .n = d32, .k = w32, .exl3 = .{ .trellis = at(f.s_td), .suh = at(f.s_suhd), .svh = at(f.s_svhd), .halves = 12, .experts = 1 } },
            },
        };
        f.cfg = .{
            .rows32 = at(f.dr),
            .top_k = top_k,
            .rows = experts + 1,
            .exact = true,
            .experts = .{ .fused = f.stacks.routed.gate, .down = f.stacks.routed.down, .count = experts, .width = width, .dims = d, .exl3 = f.stacks },
        };
        return f;
    }

    fn deinit(f: *MoeFixture) void {
        f.dx.free();
        f.dr.free();
        f.r_tg.free();
        f.r_tu.free();
        f.r_td.free();
        f.r_suhg.free();
        f.r_suhu.free();
        f.r_svhg.free();
        f.r_svhu.free();
        f.r_suhd.free();
        f.r_svhd.free();
        f.s_tg.free();
        f.s_tu.free();
        f.s_td.free();
        f.s_suhg.free();
        f.s_suhu.free();
        f.s_svhg.free();
        f.s_svhu.free();
        f.s_suhd.free();
        f.s_svhd.free();
    }
};

test "moe_exl3 grouped FP16-WMMA prefill matches loader per-expert scalar path and --alone == --serial" {
    const t = try Rig.open(32 << 20);
    defer t.close();
    const rows: usize = 64;
    const d: usize = 256;
    var f = try MoeFixture.init(t, 0xE3F0, rows, 16, 4, d, 128);
    defer f.deinit();

    var o = t.ops(&t.on);
    o.prefill = true;
    const x_t: ops.Tensor = .{ .ptr = at(f.dx), .kind = .bf16 };

    const m0 = t.arena.mark();
    const out_grp = try moe_exl3.run(o, .bf16, f.cfg, f.stacks, x_t, rows);
    var buf_grp = try t.alloc(rows * d * 2);
    defer buf_grp.free();
    try buf_grp.copyFromAsync(0, out_grp.ptr, rows * d * 2, t.stream);
    try t.stream.synchronize();
    t.arena.release(m0);

    const out_sca = try moe_exl3.runScalar(o, .bf16, f.cfg, f.stacks, x_t, rows);
    var buf_sca = try t.alloc(rows * d * 2);
    defer buf_sca.free();
    try buf_sca.copyFromAsync(0, out_sca.ptr, rows * d * 2, t.stream);
    try t.stream.synchronize();
    t.arena.release(m0);

    const got_g = try rig.download(u16, buf_grp);
    defer gpa.free(got_g);
    const got_s = try rig.download(u16, buf_sca);
    defer gpa.free(got_s);

    var num: f64 = 0;
    var den: f64 = 0;
    var max_abs: f64 = 0;
    var exact: usize = 0;
    for (got_g, got_s) |gb, sb| {
        if (gb == sb) exact += 1;
        const diff = rig.bf16Value(gb) - rig.bf16Value(sb);
        const sf = rig.bf16Value(sb);
        num += diff * diff;
        den += sf * sf;
        max_abs = @max(max_abs, @abs(diff));
    }
    const rel = @sqrt(num / @max(den, 1e-12));
    std.debug.print("  [moe_exl3 grouped vs scalar] rel_l2={d:.7} max_abs={d:.6} exact_bf16={d}/{d}\n", .{ rel, max_abs, exact, got_g.len });
    try std.testing.expect(rel < 1e-3);

    const probe: usize = 19;
    const x1: ops.Tensor = .{ .ptr = at(f.dx) + probe * d * 2, .kind = .bf16 };
    const out1 = try moe_exl3.runGrouped(o, .bf16, f.cfg, f.stacks, x1, 1);
    var buf1 = try t.alloc(d * 2);
    defer buf1.free();
    try buf1.copyFromAsync(0, out1.ptr, d * 2, t.stream);
    try t.stream.synchronize();
    t.arena.release(m0);
    const got1 = try rig.download(u16, buf1);
    defer gpa.free(got1);
    try std.testing.expectEqualSlices(u16, got_g[probe * d ..][0..d], got1);
}

test "moe_exl3 grouped FP16 and W4A8 stay within grid.y <= 65535 and match rows=1 at M=32K x 9 slots" {
    const t = try Rig.open(1024 << 20);
    defer t.close();
    const rows: usize = 32768;
    const d: usize = 256;
    var f = try MoeFixture.init(t, 0x329A, rows, 256, 8, d, 128);
    defer f.deinit();

    var o_fp16 = t.ops(&t.on);
    o_fp16.prefill = true;
    const x_t: ops.Tensor = .{ .ptr = at(f.dx), .kind = .bf16 };
    const probes = [_]usize{ 0, 8191, 8192, 32767 };
    const m0 = t.arena.mark();

    const out_fp16 = try moe_exl3.run(o_fp16, .bf16, f.cfg, f.stacks, x_t, rows);
    var buf_fp16 = try t.alloc(rows * d * 2);
    defer buf_fp16.free();
    try buf_fp16.copyFromAsync(0, out_fp16.ptr, rows * d * 2, t.stream);
    try t.stream.synchronize();
    t.arena.release(m0);
    const got_fp16 = try rig.download(u16, buf_fp16);
    defer gpa.free(got_fp16);

    var buf1 = try t.alloc(d * 2);
    defer buf1.free();
    for (probes) |pr| {
        const x1: ops.Tensor = .{ .ptr = at(f.dx) + pr * d * 2, .kind = .bf16 };
        const out1 = try moe_exl3.runGrouped(o_fp16, .bf16, f.cfg, f.stacks, x1, 1);
        try buf1.copyFromAsync(0, out1.ptr, d * 2, t.stream);
        try t.stream.synchronize();
        t.arena.release(m0);
        const got1 = try rig.download(u16, buf1);
        defer gpa.free(got1);
        try std.testing.expectEqualSlices(u16, got_fp16[pr * d ..][0..d], got1);
    }

    {
        var l_w4 = t.on;
        l_w4.exl3_adapter = w4a8.Adapter.bind(.moe, true);
        var o_w4 = t.ops(&l_w4);
        o_w4.prefill = true;
        const out_w4 = try moe_exl3.run(o_w4, .bf16, f.cfg, f.stacks, x_t, rows);
        var buf_w4 = try t.alloc(rows * d * 2);
        defer buf_w4.free();
        try buf_w4.copyFromAsync(0, out_w4.ptr, rows * d * 2, t.stream);
        try t.stream.synchronize();
        t.arena.release(m0);
        const got_w4 = try rig.download(u16, buf_w4);
        defer gpa.free(got_w4);

        var num: f64 = 0;
        var den: f64 = 0;
        for (probes) |pr| {
            const x1: ops.Tensor = .{ .ptr = at(f.dx) + pr * d * 2, .kind = .bf16 };
            const out1 = try moe_exl3.runW4A8(o_w4, .bf16, f.cfg, f.stacks, x1, 1);
            try buf1.copyFromAsync(0, out1.ptr, d * 2, t.stream);
            try t.stream.synchronize();
            t.arena.release(m0);
            const got1 = try rig.download(u16, buf1);
            defer gpa.free(got1);
            try std.testing.expectEqualSlices(u16, got_w4[pr * d ..][0..d], got1);
            for (got_w4[pr * d ..][0..d], got_fp16[pr * d ..][0..d]) |wb, fb| {
                const ff = rig.bf16Value(fb);
                const diff = rig.bf16Value(wb) - ff;
                num += diff * diff;
                den += ff * ff;
            }
        }
        const rel = @sqrt(num / @max(den, 1e-12));
        std.debug.print("  [M=32Kx9 grid<=65535] FP16 & W4A8 bit-exact vs rows=1 at probes {{0,8191,8192,32767}}, W4A8 rel_l2={d:.5}\n", .{rel});
        try std.testing.expect(den > 1e-3 and rel < 0.03);
    }
}
