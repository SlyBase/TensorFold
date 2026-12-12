//! GPU unit & bounds tests for rc3i-c5 Levers 1 & 2: 1-launch GDN conv+anchor and 5-to-1 sparse prep+idx+sel.
const std = @import("std");
const rig = @import("rig.zig");
const fx = @import("flashnext.zig");
const exl3_test = @import("exl3.zig");
const anchor = @import("../launches/anchor.zig");
const fnx = @import("../launches/flashnext.zig");
const DeviceBuffer = @import("../memory.zig").DeviceBuffer;
const Rig = rig.Rig;
const gpa = rig.gpa;
const at = rig.at;
const ptr = fx.ptr;

fn randF32(rng: *rig.Rng, n: usize, bias: f32, scale: f32) ![]f32 {
    const out = try gpa.alloc(f32, n);
    for (out) |*x| x.* = bias + rng.unit() * scale;
    return out;
}

fn rand16(rng: *rig.Rng, n: usize, kind: c_int, scale: f32) ![]u16 {
    const out = try gpa.alloc(u16, n);
    for (out) |*x| x.* = if (kind == 2) rig.bf16Bits(rng.unit() * scale) else rig.f16Bits(rng.unit() * scale);
    return out;
}

test "rc3i-c5: tf_gdn_conv_anchor_128 matches convSplitRing + planGdnAnchor bit-exact across edge M and multi-slot" {
    const t = try Rig.open(1 << 22);
    defer t.close();
    const st = t.stream.handle;
    const kh: usize = 16;
    const vh: usize = 32;
    const dk: usize = 128;
    const dv: usize = 128;
    const conv: usize = 4;
    const taps: usize = conv - 1;
    const kw = kh * dk;
    const vw = vh * dv;
    const ch = 2 * kw + vw;
    const max_w: usize = 16;
    const hidden: usize = 2048;
    const kept_elems = max_w * (kw + vw + 2 * vh);

    var rng: rig.Rng = .{ .state = 0xC501 };
    const hcw = try randF32(&rng, ch * conv, 0, 0.25);
    defer gpa.free(hcw);
    const hqw = try randF32(&rng, dk, 0.9, 0.2);
    defer gpa.free(hqw);
    const hkw = try randF32(&rng, dk, 0.9, 0.2);
    defer gpa.free(hkw);
    const halog = try randF32(&rng, vh, 0, 0.5);
    defer gpa.free(halog);
    const hdtb = try randF32(&rng, vh, 0, 0.5);
    defer gpa.free(hdtb);
    const hwa = try exl3_test.randomHalves(&rng, vh * hidden);
    defer gpa.free(hwa);
    const hwb = try exl3_test.randomHalves(&rng, vh * hidden);
    defer gpa.free(hwb);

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
    var dwa = try t.upload(hwa);
    defer dwa.free();
    var dwb = try t.upload(hwb);
    defer dwb.free();

    const cases = [_]struct { slots: usize, ms: [3]u32, prevs: [3]u32, kind: c_int, fuse_ab: bool }{
        .{ .slots = 1, .ms = .{ 1, 0, 0 }, .prevs = .{ 0, 0, 0 }, .kind = 2, .fuse_ab = true },
        .{ .slots = 1, .ms = .{ 3, 0, 0 }, .prevs = .{ 2, 0, 0 }, .kind = 2, .fuse_ab = true },
        .{ .slots = 1, .ms = .{ 7, 0, 0 }, .prevs = .{ 5, 0, 0 }, .kind = 2, .fuse_ab = true },
        .{ .slots = 1, .ms = .{ 8, 0, 0 }, .prevs = .{ 8, 0, 0 }, .kind = 2, .fuse_ab = true },
        .{ .slots = 1, .ms = .{ 13, 0, 0 }, .prevs = .{ 9, 0, 0 }, .kind = 2, .fuse_ab = false },
        .{ .slots = 1, .ms = .{ 15, 0, 0 }, .prevs = .{ 16, 0, 0 }, .kind = 1, .fuse_ab = true },
        .{ .slots = 1, .ms = .{ 16, 0, 0 }, .prevs = .{ 16, 0, 0 }, .kind = 2, .fuse_ab = true },
        .{ .slots = 3, .ms = .{ 1, 5, 9 }, .prevs = .{ 0, 3, 7 }, .kind = 2, .fuse_ab = true },
    };

    for (cases) |cs| {
        const slots = cs.slots;
        var total_rows: usize = 0;
        var first_h = [_]u32{ 0, 0, 0 };
        for (0..slots) |s| {
            first_h[s] = @intCast(total_rows);
            total_rows += cs.ms[s];
        }
        const pidx_h = try gpa.alloc(u32, slots * max_w);
        defer gpa.free(pidx_h);
        @memset(pidx_h, 0);
        for (0..slots) |s| for (0..cs.prevs[s]) |j| {
            pidx_h[s * max_w + j] = @intCast((j * 3 + s) % max_w);
        };

        const hx = try rand16(&rng, total_rows * ch, cs.kind, 1.0);
        defer gpa.free(hx);
        const hxin = try rand16(&rng, total_rows * hidden, cs.kind, 0.5);
        defer gpa.free(hxin);
        const hga = try rand16(&rng, total_rows * vh, cs.kind, 1.0);
        defer gpa.free(hga);
        const hgb = try rand16(&rng, total_rows * vh, cs.kind, 1.0);
        defer gpa.free(hgb);
        const hconv0 = try randF32(&rng, slots * taps * ch, 0, 0.5);
        defer gpa.free(hconv0);
        const hsamp0 = try randF32(&rng, slots * max_w * ch, 0, 0.5);
        defer gpa.free(hsamp0);
        const hstate0 = try randF32(&rng, slots * vh * dv * dk, 0, 0.25);
        defer gpa.free(hstate0);
        const hprev0 = try randF32(&rng, slots * kept_elems, 0, 0.4);
        defer gpa.free(hprev0);
        const hcur0 = try gpa.alloc(f32, slots * kept_elems);
        defer gpa.free(hcur0);
        @memset(hcur0, 0);

        var dx = try t.upload(hx);
        defer dx.free();
        var dxin = try t.upload(hxin);
        defer dxin.free();
        var dga = try t.upload(hga);
        defer dga.free();
        var dgb = try t.upload(hgb);
        defer dgb.free();
        var dfirst = try t.upload(first_h[0..slots]);
        defer dfirst.free();
        var dcount = try t.upload(cs.ms[0..slots]);
        defer dcount.free();
        var dprevn = try t.upload(cs.prevs[0..slots]);
        defer dprevn.free();
        var dpidx = try t.upload(pidx_h);
        defer dpidx.free();

        var conv_ref = try t.upload(hconv0);
        defer conv_ref.free();
        var conv_got = try t.upload(hconv0);
        defer conv_got.free();
        var samp_ref = try t.upload(hsamp0);
        defer samp_ref.free();
        var samp_got = try t.upload(hsamp0);
        defer samp_got.free();
        var state_ref = try t.upload(hstate0);
        defer state_ref.free();
        var state_got = try t.upload(hstate0);
        defer state_got.free();
        var prev_buf = try t.upload(hprev0);
        defer prev_buf.free();
        var cur_ref = try t.upload(hcur0);
        defer cur_ref.free();
        var cur_got = try t.upload(hcur0);
        defer cur_got.free();
        var dqn = try t.alloc(total_rows * kw * 4);
        defer dqn.free();
        var dy_ref = try t.alloc(total_rows * vw * 4);
        defer dy_ref.free();
        var dy_got = try t.alloc(total_rows * vw * 4);
        defer dy_got.free();

        var rslots: [3]anchor.AnchorSlot = undefined;
        var gslots: [3]anchor.AnchorSlot = undefined;
        for (0..slots) |s| {
            rslots[s] = .{
                .conv = at(conv_ref) + s * taps * ch * 4,
                .state = at(state_ref) + s * vh * dv * dk * 4,
                .samples = at(samp_ref) + s * max_w * ch * 4,
                .prev_kept = at(prev_buf) + s * kept_elems * 4,
                .cur_kept = at(cur_ref) + s * kept_elems * 4,
            };
            gslots[s] = .{
                .conv = at(conv_got) + s * taps * ch * 4,
                .state = at(state_got) + s * vh * dv * dk * 4,
                .samples = at(samp_got) + s * max_w * ch * 4,
                .prev_kept = at(prev_buf) + s * kept_elems * 4,
                .cur_kept = at(cur_got) + s * kept_elems * 4,
            };
        }
        var drslots = try t.upload(rslots[0..slots]);
        defer drslots.free();
        var dgslots = try t.upload(gslots[0..slots]);
        defer dgslots.free();

        const round_ref: anchor.AnchorRound = .{ .first = at(dfirst), .count = at(dcount), .prev_n = at(dprevn), .prev_idx = at(dpidx), .layer_slots = at(drslots) };
        const round_got: anchor.AnchorRound = .{ .first = at(dfirst), .count = at(dcount), .prev_n = at(dprevn), .prev_idx = at(dpidx), .layer_slots = at(dgslots) };

        try anchor.convSplitRing(&t.on, .{
            .x = at(dx),
            .kind = cs.kind,
            .weight = at(dcw),
            .qn = at(dqn),
            .channels = @intCast(ch),
            .kernel = @intCast(conv),
            .kw = @intCast(kw),
            .vw = @intCast(vw),
            .qw = at(dqw),
            .kw_w = at(dkw),
            .eps = 1e-6,
            .norm = @intCast(dk),
            .ga = if (cs.fuse_ab) at(dwa) else at(dga),
            .gb = if (cs.fuse_ab) at(dwb) else at(dgb),
            .a_log = at(dalog),
            .dt_bias = at(ddtb),
            .heads = @intCast(vh),
            .li = 0,
            .slots = @intCast(slots),
            .max_window = @intCast(max_w),
            .round = round_ref,
            .x_in = if (cs.fuse_ab) at(dxin) else 0,
            .x_k = if (cs.fuse_ab) @intCast(hidden) else 0,
        }, st);
        try anchor.planGdnAnchor(&t.on, at(dqn), at(dy_ref), round_ref, 0, slots, kh, vh, dv, max_w, st);

        try anchor.planGdnConvAnchor(&t.on, .{
            .x = at(dx),
            .kind = cs.kind,
            .weight = at(dcw),
            .qw = at(dqw),
            .kw_w = at(dkw),
            .eps = 1e-6,
            .ga = if (cs.fuse_ab) at(dwa) else at(dga),
            .gb = if (cs.fuse_ab) at(dwb) else at(dgb),
            .a_log = at(dalog),
            .dt_bias = at(ddtb),
            .x_in = if (cs.fuse_ab) at(dxin) else 0,
            .x_k = if (cs.fuse_ab) @intCast(hidden) else 0,
            .y = at(dy_got),
            .flags = t.on.exl3.flags,
            .round = round_got,
            .li = 0,
            .slots = @intCast(slots),
            .max_window = @intCast(max_w),
            .channels = @intCast(ch),
            .kernel = @intCast(conv),
            .key_heads = @intCast(kh),
            .value_heads = @intCast(vh),
            .dv = @intCast(dv),
        }, st);
        try t.stream.synchronize();

        const pairs = [_][2]DeviceBuffer{
            .{ dy_ref, dy_got },
            .{ state_ref, state_got },
            .{ conv_ref, conv_got },
            .{ samp_ref, samp_got },
            .{ cur_ref, cur_got },
        };
        for (pairs) |p| {
            const a = try rig.download(u32, p[0]);
            defer gpa.free(a);
            const b = try rig.download(u32, p[1]);
            defer gpa.free(b);
            try std.testing.expectEqualSlices(u32, a, b);
        }
    }
}

test "rc3i-c5: tf_fn_sparse_prep_idx_sel_bf16 matches 5-launch chain bit-exact (short, long, tail-pool, ties)" {
    const t = try Rig.open(1 << 24);
    defer t.close();
    const st = t.stream.handle;
    const heads: usize = 16;
    const kvh: usize = 2;
    const iheads: usize = 4;
    const hd: usize = 256;
    const di: usize = 128;
    const ratio: usize = 4;
    const top: usize = 512;
    const raw_cap: usize = 20;
    const cap: usize = 33000;
    const max_blocks = cap / ratio + 1;
    const idx_w = (iheads + 1) * di;
    const eps: f32 = 1e-6;
    const theta: f32 = 1000000.0;

    var rng: rig.Rng = .{ .state = 0xC502 };
    const hqn = try randF32(&rng, hd, 1.0, 0.25);
    defer gpa.free(hqn);
    const hkn = try randF32(&rng, hd, 1.0, 0.25);
    defer gpa.free(hkn);
    const hiqn = try randF32(&rng, di, 1.0, 0.25);
    defer gpa.free(hiqn);
    const hikn = try randF32(&rng, di, 1.0, 0.25);
    defer gpa.free(hikn);
    const hpool0 = try rand16(&rng, max_blocks * di, 2, 1.0);
    defer gpa.free(hpool0);
    const hraw0 = try rand16(&rng, raw_cap * di, 2, 1.0);
    defer gpa.free(hraw0);

    var dqn = try t.upload(hqn);
    defer dqn.free();
    var dkn = try t.upload(hkn);
    defer dkn.free();
    var diqn = try t.upload(hiqn);
    defer diqn.free();
    var dikn = try t.upload(hikn);
    defer dikn.free();
    var kv_k_ref = try t.alloc(kvh * cap * hd * 2);
    defer kv_k_ref.free();
    var kv_v_ref = try t.alloc(kvh * cap * hd * 2);
    defer kv_v_ref.free();
    var kv_k_got = try t.alloc(kvh * cap * hd * 2);
    defer kv_k_got.free();
    var kv_v_got = try t.alloc(kvh * cap * hd * 2);
    defer kv_v_got.free();
    var work_ref = try t.alloc(16 * fnx.idx_sel_work_bytes);
    defer work_ref.free();
    var work_got = try t.alloc(16 * fnx.idx_sel_work_bytes);
    defer work_got.free();
    try work_ref.fill8(0);
    try work_got.fill8(0);

    const cases = [_]struct { rows: usize, pos0: usize, do_qkv: bool, ties: bool }{
        .{ .rows = 1, .pos0 = 100, .do_qkv = false, .ties = false },
        .{ .rows = 8, .pos0 = 510, .do_qkv = true, .ties = false },
        .{ .rows = 1, .pos0 = 2403, .do_qkv = false, .ties = false },
        .{ .rows = 3, .pos0 = 2401, .do_qkv = true, .ties = false },
        .{ .rows = 7, .pos0 = 8190, .do_qkv = true, .ties = false },
        .{ .rows = 13, .pos0 = 32798, .do_qkv = true, .ties = true },
        .{ .rows = 16, .pos0 = 2402, .do_qkv = true, .ties = false },
    };

    for (cases) |cs| {
        const rows = cs.rows;
        const hqg = try rand16(&rng, rows * heads * 2 * hd, 2, 1.2);
        defer gpa.free(hqg);
        const hk = try rand16(&rng, rows * kvh * hd, 2, 1.2);
        defer gpa.free(hk);
        const hv = try rand16(&rng, rows * kvh * hd, 2, 1.2);
        defer gpa.free(hv);
        const hidx = try rand16(&rng, rows * idx_w, 2, 1.2);
        defer gpa.free(hidx);
        const hpool = try gpa.dupe(u16, hpool0);
        defer gpa.free(hpool);
        if (cs.ties) {
            for (101..4600) |b| @memcpy(hpool[b * di ..][0..di], hpool[100 * di ..][0..di]);
        }
        var hpos: [16]i32 = undefined;
        var hcomp: [16]i32 = undefined;
        var hends: [16]i32 = undefined;
        for (0..rows) |r| {
            const p = cs.pos0 + r;
            hpos[r] = @intCast(p);
            hends[r] = @intCast(p + 1);
            hcomp[r] = @intCast((p + 1) / ratio);
        }
        const max_nb: usize = @intCast(hcomp[rows - 1]);
        const key_stride: usize = top * ratio + ratio;
        const score_stride: usize = @max(max_nb, 1);

        var dqg = try t.upload(hqg);
        defer dqg.free();
        var dk = try t.upload(hk);
        defer dk.free();
        var dv = try t.upload(hv);
        defer dv.free();
        var didx = try t.upload(hidx);
        defer didx.free();
        var dpos = try t.upload(hpos[0..rows]);
        defer dpos.free();
        var dcomp = try t.upload(hcomp[0..rows]);
        defer dcomp.free();
        var dends = try t.upload(hends[0..rows]);
        defer dends.free();
        var raw_ref = try t.upload(hraw0);
        defer raw_ref.free();
        var raw_got = try t.upload(hraw0);
        defer raw_got.free();
        var pool_ref = try t.upload(hpool);
        defer pool_ref.free();
        var pool_got = try t.upload(hpool);
        defer pool_got.free();
        var q32_ref = try t.alloc(rows * heads * hd * 4);
        defer q32_ref.free();
        var q32_got = try t.alloc(rows * heads * hd * 4);
        defer q32_got.free();
        var iq32 = try t.alloc(rows * iheads * di * 4);
        defer iq32.free();
        var sc_ref = try t.alloc(rows * score_stride * 4);
        defer sc_ref.free();
        var sc_got = try t.alloc(rows * score_stride * 4);
        defer sc_got.free();
        var keys_ref = try t.alloc(rows * key_stride * 4);
        defer keys_ref.free();
        var keys_got = try t.alloc(rows * key_stride * 4);
        defer keys_got.free();
        try keys_ref.fill8(0);
        try keys_got.fill8(0);
        var cnt_ref = try t.alloc(rows * 4);
        defer cnt_ref.free();
        var cnt_got = try t.alloc(rows * 4);
        defer cnt_got.free();
        var sp_ref = try t.alloc(rows * 4);
        defer sp_ref.free();
        var sp_got = try t.alloc(rows * 4);
        defer sp_got.free();

        try fnx.sparsePrepAt(&t.on, ptr(?*const anyopaque, dqg), ptr(?*const anyopaque, dk), ptr(?*const anyopaque, dv), ptr(?*const anyopaque, didx), ptr(?[*]const f32, dqn), ptr(?[*]const f32, dkn), ptr(?[*]const f32, diqn), ptr(?[*]const f32, dikn), ptr(?[*]const i32, dpos), ptr(?[*]f32, q32_ref), ptr(?[*]f32, iq32), ptr(?*anyopaque, kv_k_ref), ptr(?*anyopaque, kv_v_ref), ptr(?*anyopaque, raw_ref), ptr(?*anyopaque, pool_ref), 2, @intCast(rows), heads, kvh, iheads, @intCast(cap), @intCast(raw_cap), ratio, theta, eps, st);
        try t.on.fn_idx_scores(ptr(?[*]const f32, iq32), ptr(?*const anyopaque, pool_ref), ptr(?[*]const i32, dcomp), ptr(?[*]f32, sc_ref), 2, @intCast(rows), iheads, di, @intCast(score_stride), @intCast(max_nb), top, st);
        try t.on.fn_idx_select_work(ptr(?[*]const f32, sc_ref), @intCast(score_stride), ptr(?[*]const i32, dcomp), ptr(?[*]const i32, dends), ptr(?[*]i32, keys_ref), @intCast(key_stride), ptr(?[*]i32, cnt_ref), ptr(?[*]i32, sp_ref), @intCast(rows), top, ratio, ptr(?*anyopaque, work_ref), @intCast(max_nb), st);

        try fnx.sparsePrepIdxSelBf16(&t.on, .{
            .qg = if (cs.do_qkv) at(dqg) else 0,
            .keys = if (cs.do_qkv) at(dk) else 0,
            .values = if (cs.do_qkv) at(dv) else 0,
            .idx = at(didx),
            .q_norm = if (cs.do_qkv) at(dqn) else 0,
            .k_norm = if (cs.do_qkv) at(dkn) else 0,
            .iq_norm = at(diqn),
            .ik_norm = at(dikn),
            .pos = at(dpos),
            .complete = at(dcomp),
            .ends = at(dends),
            .q32 = if (cs.do_qkv) at(q32_got) else 0,
            .kv_k = if (cs.do_qkv) at(kv_k_got) else 0,
            .kv_v = if (cs.do_qkv) at(kv_v_got) else 0,
            .raw = at(raw_got),
            .pooled = at(pool_got),
            .scores = at(sc_got),
            .work = at(work_got),
            .keys_out = at(keys_got),
            .count_out = at(cnt_got),
            .sparse_out = at(sp_got),
            .score_stride = @intCast(score_stride),
            .key_stride = @intCast(key_stride),
            .rows = @intCast(rows),
            .heads = heads,
            .kv_heads = kvh,
            .cap = @intCast(cap),
            .raw_cap = @intCast(raw_cap),
            .do_qkv = if (cs.do_qkv) 1 else 0,
            .theta = theta,
            .eps = eps,
        }, max_nb, st);
        try t.stream.synchronize();

        const c_r = try rig.download(i32, cnt_ref);
        defer gpa.free(c_r);
        const c_g = try rig.download(i32, cnt_got);
        defer gpa.free(c_g);
        try std.testing.expectEqualSlices(i32, c_r, c_g);
        const s_r = try rig.download(i32, sp_ref);
        defer gpa.free(s_r);
        const s_g = try rig.download(i32, sp_got);
        defer gpa.free(s_g);
        try std.testing.expectEqualSlices(i32, s_r, s_g);
        const k_r = try rig.download(i32, keys_ref);
        defer gpa.free(k_r);
        const k_g = try rig.download(i32, keys_got);
        defer gpa.free(k_g);
        for (0..rows) |r| {
            if (s_r[r] != 0) {
                const n = @as(usize, @intCast(c_r[r]));
                try std.testing.expectEqualSlices(i32, k_r[r * key_stride ..][0..n], k_g[r * key_stride ..][0..n]);
            }
        }
        const rr = try rig.download(u16, raw_ref);
        defer gpa.free(rr);
        const rg = try rig.download(u16, raw_got);
        defer gpa.free(rg);
        try std.testing.expectEqualSlices(u16, rr, rg);
        const pr = try rig.download(u16, pool_ref);
        defer gpa.free(pr);
        const pg = try rig.download(u16, pool_got);
        defer gpa.free(pg);
        try std.testing.expectEqualSlices(u16, pr, pg);
        if (cs.do_qkv) {
            const qr = try rig.download(u32, q32_ref);
            defer gpa.free(qr);
            const qg = try rig.download(u32, q32_got);
            defer gpa.free(qg);
            try std.testing.expectEqualSlices(u32, qr, qg);
        }
    }
}
