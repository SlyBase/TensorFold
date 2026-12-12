//! Lane N GPU bit-exactness checks: INT8 HC decode (M=1 == M=16 == host ref) and FP16 GDN state across all paths.
const std = @import("std");
const rig = @import("rig.zig");
const exl3 = @import("../launches/exl3_plain.zig");
const gdn_f16 = @import("../launches/gdn_f16.zig");
const gdn_wy = @import("../launches/gdn_wy.zig");
const plan = @import("../launches/plan.zig");
const anchor = @import("../launches/anchor.zig");

const Rig = rig.Rig;
const gpa = rig.gpa;
const at = rig.at;

fn rneI8(x: f32) i8 {
    const c = std.math.clamp(x, -127.0, 127.0);
    const magic: f32 = 8388608.0;
    const r = if (c >= 0.0) (c + magic) - magic else (c - magic) + magic;
    return @intFromFloat(r);
}

pub fn quantRow128(rng: *rig.Rng, rows: usize, k: usize) !struct { q: []i8, sc: []f32 } {
    const n_kb = k / 128;
    const q = try gpa.alloc(i8, rows * k);
    errdefer gpa.free(q);
    const sc = try gpa.alloc(f32, rows * n_kb);
    errdefer gpa.free(sc);
    for (0..rows) |r| {
        for (0..n_kb) |kb| {
            var vals: [128]f32 = undefined;
            var am: f32 = 0;
            for (0..128) |j| {
                vals[j] = rng.unit() * 0.5;
                am = @max(am, @abs(vals[j]));
            }
            sc[r * n_kb + kb] = if (am > 0) am / 127.0 else 0;
            const inv: f32 = if (am > 0) 127.0 / am else 0;
            for (0..128) |j| q[r * k + kb * 128 + j] = rneI8(vals[j] * inv);
        }
    }
    return .{ .q = q, .sc = sc };
}

fn f32ToF16Bits(x: f32) u16 {
    const c = std.math.clamp(x, -65504.0, 65504.0);
    return @bitCast(@as(f16, @floatCast(c)));
}

test "lane N INT8 HC decode: hcGatesI8 and hcMixI8 match host fp32 reference and are bit-exact M=1 vs M=16" {
    var t = try Rig.open(4 * 1024 * 1024);
    defer t.close();
    var rng: rig.Rng = .{ .state = 0x4e48_4338 };

    const rows16: usize = 16;
    const streams: usize = 4;
    const dims: usize = 256;
    const low: usize = 256;
    const k_wide: usize = streams * dims; // 1024
    const n_down: usize = low + streams;
    const n_up: usize = streams * dims;

    const hx = try gpa.alloc(u16, rows16 * k_wide);
    defer gpa.free(hx);
    for (hx) |*v| v.* = rig.bf16Bits(rng.unit() * 0.5);

    const dn = try quantRow128(&rng, n_down, k_wide);
    defer gpa.free(dn.q);
    defer gpa.free(dn.sc);
    const up = try quantRow128(&rng, n_up, low);
    defer gpa.free(up.q);
    defer gpa.free(up.sc);

    var dx = try t.upload(hx);
    defer dx.free();
    var ddn_q = try t.upload(dn.q);
    defer ddn_q.free();
    var ddn_sc = try t.upload(dn.sc);
    defer ddn_sc.free();
    var dup_q = try t.upload(up.q);
    defer dup_q.free();
    var dup_sc = try t.upload(up.sc);
    defer dup_sc.free();

    var dact1 = try t.alloc(rows16 * low * 2);
    defer dact1.free();
    var dinj1 = try t.alloc(rows16 * streams * 2);
    defer dinj1.free();
    var dact16 = try t.alloc(rows16 * low * 2);
    defer dact16.free();
    var dinj16 = try t.alloc(rows16 * streams * 2);
    defer dinj16.free();

    for (0..rows16) |r| {
        try exl3.hcGatesI8(
            &t.on,
            at(dx) + r * k_wide * 2,
            2,
            at(ddn_q),
            at(ddn_sc),
            at(dact1) + r * low * 2,
            at(dinj1) + r * streams * 2,
            2,
            1,
            n_down,
            k_wide,
            low,
            streams,
            t.stream.handle,
        );
    }
    try exl3.hcGatesI8(&t.on, at(dx), 2, at(ddn_q), at(ddn_sc), at(dact16), at(dinj16), 2, rows16, n_down, k_wide, low, streams, t.stream.handle);

    var dmix1 = try t.alloc(rows16 * dims * 2);
    defer dmix1.free();
    var dmix16 = try t.alloc(rows16 * dims * 2);
    defer dmix16.free();
    for (0..rows16) |r| {
        try exl3.hcMixI8(
            &t.on,
            at(dact16) + r * low * 2,
            2,
            at(dup_q),
            at(dup_sc),
            at(dx) + r * k_wide * 2,
            at(dmix1) + r * dims * 2,
            2,
            1,
            streams,
            dims,
            low,
            t.stream.handle,
        );
    }
    try exl3.hcMixI8(&t.on, at(dact16), 2, at(dup_q), at(dup_sc), at(dx), at(dmix16), 2, rows16, streams, dims, low, t.stream.handle);
    try t.stream.synchronize();

    const act1 = try rig.download(u16, dact1);
    defer gpa.free(act1);
    const act16 = try rig.download(u16, dact16);
    defer gpa.free(act16);
    const inj1 = try rig.download(u16, dinj1);
    defer gpa.free(inj1);
    const inj16 = try rig.download(u16, dinj16);
    defer gpa.free(inj16);
    const mix1 = try rig.download(u16, dmix1);
    defer gpa.free(mix1);
    const mix16 = try rig.download(u16, dmix16);
    defer gpa.free(mix16);

    try std.testing.expectEqualSlices(u16, act1, act16);
    try std.testing.expectEqualSlices(u16, inj1, inj16);
    try std.testing.expectEqualSlices(u16, mix1, mix16);

    // Check row 0 numerically against CPU FP32 reference over the quantized int8 weights.
    const n_kb_dn = k_wide / 128;
    for (0..n_down) |col| {
        var sum: f32 = 0;
        for (0..n_kb_dn) |kb| {
            var d: f32 = 0;
            for (0..128) |j| {
                const xv: f32 = @floatCast(rig.bf16Value(hx[kb * 128 + j]));
                const wv: f32 = @floatFromInt(dn.q[col * k_wide + kb * 128 + j]);
                d += xv * wv;
            }
            sum += d * dn.sc[col * n_kb_dn + kb];
        }
        const v = sum / @as(f32, @floatFromInt(streams));
        if (col < low) {
            const want = v / (1.0 + @exp(-v));
            try std.testing.expectApproxEqAbs(want, @as(f32, @floatCast(rig.bf16Value(act1[col]))), 2e-2);
        } else {
            const want = 2.0 / (1.0 + @exp(-v));
            try std.testing.expectApproxEqAbs(want, @as(f32, @floatCast(rig.bf16Value(inj1[col - low]))), 2e-2);
        }
    }
    const n_kb_up = low / 128;
    for (0..dims) |dim_i| {
        var total: f32 = 0;
        for (0..streams) |s| {
            const row = s * dims + dim_i;
            var sum: f32 = 0;
            for (0..n_kb_up) |kb| {
                var d: f32 = 0;
                for (0..128) |j| {
                    const xv: f32 = @floatCast(rig.bf16Value(act1[kb * 128 + j]));
                    const wv: f32 = @floatFromInt(up.q[row * low + kb * 128 + j]);
                    d += xv * wv;
                }
                sum += d * up.sc[row * n_kb_up + kb];
            }
            const gate = 1.0 / (1.0 + @exp(-sum));
            total += gate * @as(f32, @floatCast(rig.bf16Value(hx[s * dims + dim_i])));
        }
        const want = total / @as(f32, @floatFromInt(streams));
        try std.testing.expectApproxEqAbs(want, @as(f32, @floatCast(rig.bf16Value(mix1[dim_i]))), 2e-2);
    }
}

test "lane N FP16 GDN state: plan1 serial, anchor replay+verify, plan+replay, and tile are bit-exact" {
    var t = try Rig.open(4 * 1024 * 1024);
    defer t.close();
    var rng: rig.Rng = .{ .state = 0x4e47_4431 };

    const kh: usize = 2;
    const vh: usize = 4;
    const dk: usize = 128;
    const dv: usize = 128;
    const kw = kh * dk;
    const vw = vh * dv;
    const steps: usize = 4;
    const max_win: usize = 8;

    const init_s = try gpa.alloc(u16, vh * dv * dk);
    defer gpa.free(init_s);
    for (init_s) |*x| x.* = f32ToF16Bits(rng.unit() * 0.5);

    const hq = try gpa.alloc(f32, steps * kw);
    defer gpa.free(hq);
    const hk = try gpa.alloc(f32, steps * kw);
    defer gpa.free(hk);
    const hv = try gpa.alloc(f32, steps * vw);
    defer gpa.free(hv);
    const hg = try gpa.alloc(f32, steps * vh);
    defer gpa.free(hg);
    const hb = try gpa.alloc(f32, steps * vh);
    defer gpa.free(hb);
    for (hq) |*x| x.* = rng.unit() * 0.2;
    for (hk) |*x| x.* = rng.unit() * 0.2;
    for (hv) |*x| x.* = rng.unit() * 0.5;
    for (hg) |*x| x.* = 0.85 + 0.1 * rng.unit();
    for (hb) |*x| x.* = 0.25 + 0.2 * @abs(rng.unit());

    var dq = try t.upload(hq);
    defer dq.free();
    var dk_b = try t.upload(hk);
    defer dk_b.free();
    var dv_b = try t.upload(hv);
    defer dv_b.free();
    var dg = try t.upload(hg);
    defer dg.free();
    var db = try t.upload(hb);
    defer db.free();

    // 1. Reference: 4 serial calls to tf_gdn_plan1_128_f16 (simulating drafts OFF).
    var ds_p1 = try t.upload(init_s);
    defer ds_p1.free();
    var dy_p1 = try t.alloc(steps * vw * 4);
    defer dy_p1.free();
    var d_desc = try t.upload(&[4]u64{ 0, 0, 0, at(ds_p1) });
    defer d_desc.free();
    var d_dptr = try t.upload(&[1]u64{at(d_desc)});
    defer d_dptr.free();
    var d_cnt = try t.upload(&[1]u32{1});
    defer d_cnt.free();
    var d_steps = try t.upload(&[steps]u32{ 0, 1, 2, 3 });
    defer d_steps.free();
    for (0..steps) |step| {
        const pref: plan.PlanRef = .{
            .rows = 1,
            .slots = 1,
            .args = .{ .first = at(d_steps) + step * 4, .count = at(d_cnt), .desc = at(d_dptr) },
        };
        try gdn_f16.planGatedDeltaSingle(&t.on, at(dq), at(dk_b), at(dv_b), at(dg), at(db), at(dy_p1), pref, 0, kh, vh, dv, t.stream.handle);
    }

    // 2. Tile 4 steps in one launch (tf_gdn_tile_128_f16).
    var ds_tile = try t.upload(init_s);
    defer ds_tile.free();
    var dy_tile = try t.alloc(steps * vw * 4);
    defer dy_tile.free();
    try gdn_f16.gatedDeltaTile(&t.on, at(dq), at(dk_b), at(dv_b), at(dg), at(db), at(ds_tile), at(dy_tile), 1, steps, kh, vh, dv, 0, t.stream.handle);

    // 3. Deferred anchor: replay first 2 rows as prev_kept + verify last 2 rows + flush last 2 rows.
    var ds_anc = try t.upload(init_s);
    defer ds_anc.free();
    var dy_anc = try t.alloc(2 * vw * 4);
    defer dy_anc.free();
    const kept_words = max_win * (kw + vw + 2 * vh);
    const hprev = try gpa.alloc(f32, kept_words);
    defer gpa.free(hprev);
    const hcur = try gpa.alloc(f32, kept_words);
    defer gpa.free(hcur);
    @memset(hprev, 0);
    @memset(hcur, 0);
    for (0..2) |r| {
        @memcpy(hprev[r * kw ..][0..kw], hk[r * kw ..][0..kw]);
        @memcpy(hprev[max_win * kw + r * vw ..][0..vw], hv[r * vw ..][0..vw]);
        @memcpy(hprev[max_win * (kw + vw) + r * vh ..][0..vh], hg[r * vh ..][0..vh]);
        @memcpy(hprev[max_win * (kw + vw + vh) + r * vh ..][0..vh], hb[r * vh ..][0..vh]);
        @memcpy(hcur[r * kw ..][0..kw], hk[(2 + r) * kw ..][0..kw]);
        @memcpy(hcur[max_win * kw + r * vw ..][0..vw], hv[(2 + r) * vw ..][0..vw]);
        @memcpy(hcur[max_win * (kw + vw) + r * vh ..][0..vh], hg[(2 + r) * vh ..][0..vh]);
        @memcpy(hcur[max_win * (kw + vw + vh) + r * vh ..][0..vh], hb[(2 + r) * vh ..][0..vh]);
    }
    var dprev = try t.upload(hprev);
    defer dprev.free();
    var dcur = try t.upload(hcur);
    defer dcur.free();
    var d_afirst = try t.upload(&[1]i32{0});
    defer d_afirst.free();
    var d_acnt = try t.upload(&[1]i32{2});
    defer d_acnt.free();
    var d_aprevn = try t.upload(&[1]i32{2});
    defer d_aprevn.free();
    var d_aprevidx = try t.upload(&[max_win]i32{ 0, 1, 2, 3, 4, 5, 6, 7 });
    defer d_aprevidx.free();
    var d_aslot = try t.upload(&[1]anchor.AnchorSlot{.{ .state = at(ds_anc), .prev_kept = at(dprev), .cur_kept = at(dcur) }});
    defer d_aslot.free();
    const rr: anchor.AnchorRound = .{ .first = at(d_afirst), .count = at(d_acnt), .prev_n = at(d_aprevn), .prev_idx = at(d_aprevidx), .layer_slots = at(d_aslot) };
    try gdn_f16.planGdnAnchor(&t.on, at(dq) + 2 * kw * 4, at(dy_anc), rr, 0, 1, kh, vh, dv, max_win, t.stream.handle);
    // Flush the 2 verified rows to advance anchor state to step 4.
    var d_fslot = try t.upload(&[1]anchor.AnchorSlot{.{ .state = at(ds_anc), .prev_kept = at(dcur), .cur_kept = at(dprev) }});
    defer d_fslot.free();
    const rr_flush: anchor.AnchorRound = .{ .first = at(d_afirst), .count = at(d_acnt), .prev_n = at(d_aprevn), .prev_idx = at(d_aprevidx), .layer_slots = at(d_fslot) };
    try gdn_f16.planGdnAnchorFlush(&t.on, rr_flush, 1, 1, kh, vh, dv, max_win, t.stream.handle);
    try t.stream.synchronize();

    const y_p1 = try rig.download(u32, dy_p1);
    defer gpa.free(y_p1);
    const y_tile = try rig.download(u32, dy_tile);
    defer gpa.free(y_tile);
    const y_anc = try rig.download(u32, dy_anc);
    defer gpa.free(y_anc);
    const s_p1 = try rig.download(u16, ds_p1);
    defer gpa.free(s_p1);
    const s_tile = try rig.download(u16, ds_tile);
    defer gpa.free(s_tile);
    const s_anc = try rig.download(u16, ds_anc);
    defer gpa.free(s_anc);

    try std.testing.expectEqualSlices(u32, y_p1, y_tile);
    try std.testing.expectEqualSlices(u32, y_p1[2 * vw ..][0 .. 2 * vw], y_anc);
    try std.testing.expectEqualSlices(u16, s_p1, s_tile);
    try std.testing.expectEqualSlices(u16, s_p1, s_anc);
    _ = gdn_wy;
}

test "lane N fused hcNormGatesI8: matches hcNorm + hcGatesI8 and is bit-exact M=1 vs M=16" {
    var t = try Rig.open(8 * 1024 * 1024);
    defer t.close();
    var rng: rig.Rng = .{ .state = 0x4e4e_4f52 };

    const rows16: usize = 16;
    const streams: usize = 4;
    const dims: usize = 2048;
    const low: usize = 256;
    const k_wide: usize = streams * dims; // 8192
    const n_down: usize = low + streams; // 260
    const eps: f32 = 1e-6;

    const hh = try gpa.alloc(u16, rows16 * k_wide);
    defer gpa.free(hh);
    const hb = try gpa.alloc(u16, rows16 * dims);
    defer gpa.free(hb);
    const hinj = try gpa.alloc(u16, rows16 * streams);
    defer gpa.free(hinj);
    const hsc = try gpa.alloc(f32, k_wide);
    defer gpa.free(hsc);
    for (hh) |*v| v.* = rig.bf16Bits(rng.unit() * 0.5);
    for (hb) |*v| v.* = rig.bf16Bits(rng.unit() * 0.3);
    for (hinj) |*v| v.* = rig.bf16Bits(0.8 + 0.4 * rng.unit());
    for (hsc) |*v| v.* = 0.8 + 0.4 * rng.unit();

    const dn = try quantRow128(&rng, n_down, k_wide);
    defer gpa.free(dn.q);
    defer gpa.free(dn.sc);

    var dh = try t.upload(hh);
    defer dh.free();
    var db = try t.upload(hb);
    defer db.free();
    var dinj_in = try t.upload(hinj);
    defer dinj_in.free();
    var dsc = try t.upload(hsc);
    defer dsc.free();
    var ddn_q = try t.upload(dn.q);
    defer ddn_q.free();
    var ddn_sc = try t.upload(dn.sc);
    defer ddn_sc.free();

    var dh1 = try t.alloc(rows16 * k_wide * 2);
    defer dh1.free();
    var dx1 = try t.alloc(rows16 * k_wide * 2);
    defer dx1.free();
    var dact1 = try t.alloc(rows16 * low * 2);
    defer dact1.free();
    var dinj1 = try t.alloc(rows16 * streams * 2);
    defer dinj1.free();

    var dh16 = try t.alloc(rows16 * k_wide * 2);
    defer dh16.free();
    var dx16 = try t.alloc(rows16 * k_wide * 2);
    defer dx16.free();
    var dact16 = try t.alloc(rows16 * low * 2);
    defer dact16.free();
    var dinj16 = try t.alloc(rows16 * streams * 2);
    defer dinj16.free();

    for (0..rows16) |r| {
        try exl3.hcNormGatesI8(
            &t.on,
            at(dh) + r * k_wide * 2,
            at(db) + r * dims * 2,
            at(dinj_in) + r * streams * 2,
            at(dh1) + r * k_wide * 2,
            at(dx1) + r * k_wide * 2,
            at(dsc),
            eps,
            at(ddn_q),
            at(ddn_sc),
            at(dact1) + r * low * 2,
            at(dinj1) + r * streams * 2,
            2,
            1,
            n_down,
            low,
            t.stream.handle,
        );
    }
    try exl3.hcNormGatesI8(&t.on, at(dh), at(db), at(dinj_in), at(dh16), at(dx16), at(dsc), eps, at(ddn_q), at(ddn_sc), at(dact16), at(dinj16), 2, rows16, n_down, low, t.stream.handle);

    // Reference: standalone fn_hc_norm (tf_fn_hc_norm_bf16, M>16 path) + hcGatesI8 -> bit-exact with fused!
    var dh_ref = try t.alloc(rows16 * k_wide * 2);
    defer dh_ref.free();
    var dx_ref = try t.alloc(rows16 * k_wide * 2);
    defer dx_ref.free();
    var dact_ref = try t.alloc(rows16 * low * 2);
    defer dact_ref.free();
    var dinj_ref = try t.alloc(rows16 * streams * 2);
    defer dinj_ref.free();
    try t.on.fn_hc_norm(@ptrFromInt(at(dh)), @ptrFromInt(at(db)), @ptrFromInt(at(dinj_in)), @ptrFromInt(at(dh_ref)), @ptrFromInt(at(dx_ref)), @ptrFromInt(at(dsc)), 2, rows16, streams, dims, eps, t.stream.handle);
    try exl3.hcGatesI8(&t.on, at(dx_ref), 2, at(ddn_q), at(ddn_sc), at(dact_ref), at(dinj_ref), 2, rows16, n_down, k_wide, low, streams, t.stream.handle);
    try t.stream.synchronize();

    const Buf = @TypeOf(dh1);
    for ([_][2]Buf{ .{ dh1, dh16 }, .{ dx1, dx16 }, .{ dact1, dact16 }, .{ dinj1, dinj16 }, .{ dh1, dh_ref }, .{ dx1, dx_ref }, .{ dact1, dact_ref }, .{ dinj1, dinj_ref } }) |pair| {
        const a = try rig.download(u16, pair[0]);
        defer gpa.free(a);
        const b = try rig.download(u16, pair[1]);
        defer gpa.free(b);
        try std.testing.expectEqualSlices(u16, a, b);
    }
}

fn rneU6(x: f32) u8 {
    const c = std.math.clamp(x, 0.0, 63.0);
    const magic: f32 = 8388608.0;
    return @intFromFloat((c + magic) - magic);
}

fn quantRowQ6(rng: *rig.Rng, rows: usize, k: usize) !struct { lo: []u8, hi: []u8, sc: [][2]u16 } {
    const n_g = k / 32;
    const lo = try gpa.alloc(u8, rows * (k / 2));
    errdefer gpa.free(lo);
    const hi = try gpa.alloc(u8, rows * (k / 4));
    errdefer gpa.free(hi);
    const sc = try gpa.alloc([2]u16, rows * n_g);
    errdefer gpa.free(sc);
    for (0..rows) |r| for (0..n_g) |g| {
        var vals: [32]f32 = undefined;
        var mn: f32 = std.math.inf(f32);
        var mx: f32 = -std.math.inf(f32);
        for (0..32) |j| {
            vals[j] = rng.unit() * 0.5;
            mn = @min(mn, vals[j]);
            mx = @max(mx, vals[j]);
        }
        const span = mx - mn;
        const sc_h: f16 = @floatCast(if (span > 0) span * (1.0 / 63.0) else 0.0);
        const mn_h: f16 = @floatCast(mn);
        sc[r * n_g + g] = .{ @bitCast(sc_h), @bitCast(mn_h) };
        const sc_f: f32 = @floatCast(sc_h);
        const mn_f: f32 = @floatCast(mn_h);
        const inv: f32 = if (sc_f > 0) 1.0 / sc_f else 0.0;
        for (0..2) |half| {
            const hb = r * k + g * 32 + half * 16;
            var w0: u32 = 0;
            var w1: u32 = 0;
            var hiw: u32 = 0;
            for (0..8) |j| {
                const q0 = rneU6((vals[half * 16 + j] - mn_f) * inv);
                const q1 = rneU6((vals[half * 16 + 8 + j] - mn_f) * inv);
                w0 |= @as(u32, q0 & 0xf) << @intCast(4 * j);
                w1 |= @as(u32, q1 & 0xf) << @intCast(4 * j);
                hiw |= (@as(u32, (q0 >> 4) & 0x3) << @intCast(2 * j)) | (@as(u32, (q1 >> 4) & 0x3) << @intCast(2 * (8 + j)));
            }
            std.mem.writeInt(u32, lo[(hb / 2)..][0..4], w0, .little);
            std.mem.writeInt(u32, lo[(hb / 2) + 4 ..][0..4], w1, .little);
            std.mem.writeInt(u32, hi[(hb / 4)..][0..4], hiw, .little);
        }
    };
    return .{ .lo = lo, .hi = hi, .sc = sc };
}

test "lane N 6-bit affine HC decode: hcNormGatesQ6, hcGatesQ6, hcMixQ6 are bit-exact M=1 vs M=16" {
    var t = try Rig.open(8 * 1024 * 1024);
    defer t.close();
    var rng: rig.Rng = .{ .state = 0x4e51_3632 };
    const rows16: usize = 16;
    const streams: usize = 4;
    const dims: usize = 2048;
    const low: usize = 256;
    const k_wide: usize = streams * dims;
    const n_down: usize = low + streams;
    const hh = try gpa.alloc(u16, rows16 * k_wide);
    defer gpa.free(hh);
    const hb = try gpa.alloc(u16, rows16 * dims);
    defer gpa.free(hb);
    const hinj = try gpa.alloc(u16, rows16 * streams);
    defer gpa.free(hinj);
    const hsc = try gpa.alloc(f32, k_wide);
    defer gpa.free(hsc);
    for (hh) |*v| v.* = rig.bf16Bits(rng.unit() * 0.5);
    for (hb) |*v| v.* = rig.bf16Bits(rng.unit() * 0.3);
    for (hinj) |*v| v.* = rig.bf16Bits(0.8 + 0.4 * rng.unit());
    for (hsc) |*v| v.* = 0.8 + 0.4 * rng.unit();
    const dn = try quantRowQ6(&rng, n_down, k_wide);
    defer {
        gpa.free(dn.lo);
        gpa.free(dn.hi);
        gpa.free(dn.sc);
    }
    const up = try quantRowQ6(&rng, streams * dims, low);
    defer {
        gpa.free(up.lo);
        gpa.free(up.hi);
        gpa.free(up.sc);
    }

    var dh = try t.upload(hh);
    var db = try t.upload(hb);
    var dinj_in = try t.upload(hinj);
    var dsc = try t.upload(hsc);
    var ddn_lo = try t.upload(dn.lo);
    var ddn_hi = try t.upload(dn.hi);
    var ddn_sc = try t.upload(std.mem.sliceAsBytes(dn.sc));
    var dup_lo = try t.upload(up.lo);
    var dup_hi = try t.upload(up.hi);
    var dup_sc = try t.upload(std.mem.sliceAsBytes(up.sc));
    defer {
        dh.free();
        db.free();
        dinj_in.free();
        dsc.free();
        ddn_lo.free();
        ddn_hi.free();
        ddn_sc.free();
        dup_lo.free();
        dup_hi.free();
        dup_sc.free();
    }

    const dh1 = try t.alloc(rows16 * k_wide * 2);
    const dx1 = try t.alloc(rows16 * k_wide * 2);
    const dact1 = try t.alloc(rows16 * low * 2);
    const dinj1 = try t.alloc(rows16 * streams * 2);
    const dh16 = try t.alloc(rows16 * k_wide * 2);
    const dx16 = try t.alloc(rows16 * k_wide * 2);
    const dact16 = try t.alloc(rows16 * low * 2);
    const dinj16 = try t.alloc(rows16 * streams * 2);
    const dh_ref = try t.alloc(rows16 * k_wide * 2);
    const dx_ref = try t.alloc(rows16 * k_wide * 2);
    const dact_ref = try t.alloc(rows16 * low * 2);
    const dinj_ref = try t.alloc(rows16 * streams * 2);
    const dmix1 = try t.alloc(rows16 * dims * 2);
    const dmix16 = try t.alloc(rows16 * dims * 2);
    defer for ([_]@TypeOf(dh1){ dh1, dx1, dact1, dinj1, dh16, dx16, dact16, dinj16, dh_ref, dx_ref, dact_ref, dinj_ref, dmix1, dmix16 }) |b| {
        var x = b;
        x.free();
    };

    for (0..rows16) |r| {
        try exl3.hcNormGatesQ6(&t.on, at(dh) + r * k_wide * 2, at(db) + r * dims * 2, at(dinj_in) + r * streams * 2, at(dh1) + r * k_wide * 2, at(dx1) + r * k_wide * 2, at(dsc), 1e-6, at(ddn_lo), at(ddn_hi), at(ddn_sc), at(dact1) + r * low * 2, at(dinj1) + r * streams * 2, 2, 1, n_down, low, t.stream.handle);
        try exl3.hcMixQ6(&t.on, at(dact1) + r * low * 2, 2, at(dup_lo), at(dup_hi), at(dup_sc), at(dx1) + r * k_wide * 2, at(dmix1) + r * dims * 2, 2, 1, streams, dims, low, t.stream.handle);
    }
    try exl3.hcNormGatesQ6(&t.on, at(dh), at(db), at(dinj_in), at(dh16), at(dx16), at(dsc), 1e-6, at(ddn_lo), at(ddn_hi), at(ddn_sc), at(dact16), at(dinj16), 2, rows16, n_down, low, t.stream.handle);
    try t.on.fn_hc_norm(@ptrFromInt(at(dh)), @ptrFromInt(at(db)), @ptrFromInt(at(dinj_in)), @ptrFromInt(at(dh_ref)), @ptrFromInt(at(dx_ref)), @ptrFromInt(at(dsc)), 2, rows16, streams, dims, 1e-6, t.stream.handle);
    try exl3.hcGatesQ6(&t.on, at(dx_ref), 2, at(ddn_lo), at(ddn_hi), at(ddn_sc), at(dact_ref), at(dinj_ref), 2, rows16, n_down, k_wide, low, streams, t.stream.handle);
    try exl3.hcMixQ6(&t.on, at(dact16), 2, at(dup_lo), at(dup_hi), at(dup_sc), at(dx16), at(dmix16), 2, rows16, streams, dims, low, t.stream.handle);
    try t.stream.synchronize();

    const Buf = @TypeOf(dh1);
    for ([_][2]Buf{ .{ dh1, dh16 }, .{ dx1, dx16 }, .{ dact1, dact16 }, .{ dinj1, dinj16 }, .{ dh1, dh_ref }, .{ dx1, dx_ref }, .{ dact1, dact_ref }, .{ dinj1, dinj_ref }, .{ dmix1, dmix16 } }) |pair| {
        const a = try rig.download(u16, pair[0]);
        defer gpa.free(a);
        const b = try rig.download(u16, pair[1]);
        defer gpa.free(b);
        try std.testing.expectEqualSlices(u16, a, b);
    }
}
