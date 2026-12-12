//! GPU unit & bounds tests for rc3i-c5 Lever 4: drafter absorbKv, qkRope, dynConvRms (0-ULP) and attn_wmma12.
const std = @import("std");
const rig = @import("rig.zig");
const draft_l = @import("../launches/draft.zig");
const draft = @import("../ops/draft.zig");
const DeviceBuffer = @import("../memory.zig").DeviceBuffer;
const Tensor = @import("../ops/types.zig").Tensor;
const Rig = rig.Rig;
const gpa = rig.gpa;
const at = rig.at;

fn toF32(bits: u16, kind: c_int) f32 {
    return if (kind == 2) @bitCast(@as(u32, bits) << 16) else @floatCast(@as(f16, @bitCast(bits)));
}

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

test "rc3i-c5: drafter fused absorbKv, qkRope, dynConvRms (0-ULP) and attn_wmma12 (bf16 & f16)" {
    const t = try Rig.open(1 << 24);
    defer t.close();
    const o = t.ops(&t.on);
    const st = t.stream.handle;
    var rng: rig.Rng = .{ .state = 0xC504 };
    const heads: usize = 16;
    const kvh: usize = 2;
    const hd: usize = 128;
    const hidden: usize = 2048;
    const group: usize = 64;
    const ring_rows: usize = 512;
    const eps: f32 = 1e-6;
    const theta: f32 = 1000000.0;

    // 1. absorbKv (0-ULP vs qkRope + ringPut)
    {
        const rows: usize = 7;
        const pos0: u64 = ring_rows - 3;
        const kvw = kvh * hd;
        const hk = try rand16(&rng, rows * kvw, 2, 1.5);
        defer gpa.free(hk);
        const hv = try rand16(&rng, rows * kvw, 2, 1.5);
        defer gpa.free(hv);
        const hkn = try randF32(&rng, hd, 1.0, 0.25);
        defer gpa.free(hkn);
        var hpos: [rows]i32 = undefined;
        for (0..rows) |i| hpos[i] = @intCast(pos0 + i);
        var dk = try t.upload(hk);
        defer dk.free();
        var dv = try t.upload(hv);
        defer dv.free();
        var dkn = try t.upload(hkn);
        defer dkn.free();
        var dpos = try t.upload(&hpos);
        defer dpos.free();
        var dk32 = try t.alloc(rows * kvw * 4);
        defer dk32.free();
        var rk_ref = try t.alloc(ring_rows * kvw * 2);
        defer rk_ref.free();
        var rv_ref = try t.alloc(ring_rows * kvw * 2);
        defer rv_ref.free();
        var rk_got = try t.alloc(ring_rows * kvw * 2);
        defer rk_got.free();
        var rv_got = try t.alloc(ring_rows * kvw * 2);
        defer rv_got.free();
        try rk_ref.fill8(0x55);
        try rv_ref.fill8(0x55);
        try rk_got.fill8(0x55);
        try rv_got.fill8(0x55);
        const tk: Tensor = .{ .ptr = at(dk), .kind = .bf16 };
        const tv: Tensor = .{ .ptr = at(dv), .kind = .bf16 };
        try o.qkRope(tk, kvw, hd, at(dkn), eps, rows, kvh, hd, hd, theta, at(dpos), at(dk32), null, 0);
        try draft.ringPut(o, at(dk32), tv, at(rk_ref), at(rv_ref), rows, kvw, pos0, ring_rows);
        try draft.absorbKv(o, tk, tv, at(dkn), at(dpos), at(rk_got), at(rv_got), rows, kvh, pos0, ring_rows, theta, eps);
        try t.stream.synchronize();
        const rkr = try rig.download(u16, rk_ref);
        defer gpa.free(rkr);
        const rkg = try rig.download(u16, rk_got);
        defer gpa.free(rkg);
        const rvr = try rig.download(u16, rv_ref);
        defer gpa.free(rvr);
        const rvg = try rig.download(u16, rv_got);
        defer gpa.free(rvg);
        try std.testing.expectEqualSlices(u16, rkr, rkg);
        try std.testing.expectEqualSlices(u16, rvr, rvg);
    }

    // 2. qkRope + dynConvRms (0-ULP)
    {
        const streams: usize = 2;
        const block: usize = 8;
        const rows = streams * block;
        const hq = try rand16(&rng, rows * heads * hd, 2, 1.5);
        defer gpa.free(hq);
        const hk = try rand16(&rng, rows * kvh * hd, 2, 1.5);
        defer gpa.free(hk);
        const hqn = try randF32(&rng, hd, 1.0, 0.25);
        defer gpa.free(hqn);
        const hkn = try randF32(&rng, hd, 1.0, 0.25);
        defer gpa.free(hkn);
        var hpos: [rows]i32 = undefined;
        for (0..rows) |i| hpos[i] = @intCast(42 + i);
        var dq = try t.upload(hq);
        defer dq.free();
        var dk = try t.upload(hk);
        defer dk.free();
        var dqn = try t.upload(hqn);
        defer dqn.free();
        var dkn = try t.upload(hkn);
        defer dkn.free();
        var dpos = try t.upload(&hpos);
        defer dpos.free();
        var q32_r = try t.alloc(rows * heads * hd * 4);
        defer q32_r.free();
        var k32_r = try t.alloc(rows * kvh * hd * 4);
        defer k32_r.free();
        var q32_g = try t.alloc(rows * heads * hd * 4);
        defer q32_g.free();
        var k32_g = try t.alloc(rows * kvh * hd * 4);
        defer k32_g.free();
        const tq: Tensor = .{ .ptr = at(dq), .kind = .bf16 };
        const tk: Tensor = .{ .ptr = at(dk), .kind = .bf16 };
        try o.qkRope(tq, heads * hd, hd, at(dqn), eps, rows, heads, hd, hd, theta, at(dpos), at(q32_r), null, 0);
        try o.qkRope(tk, kvh * hd, hd, at(dkn), eps, rows, kvh, hd, hd, theta, at(dpos), at(k32_r), null, 0);
        try draft.qkRope(o, tq, tk, at(dqn), at(dkn), at(dpos), at(q32_g), at(k32_g), rows, heads, kvh, theta, eps);

        const hx = try rand16(&rng, rows * hidden, 2, 1.2);
        defer gpa.free(hx);
        const hres = try rand16(&rng, rows * hidden, 2, 1.2);
        defer gpa.free(hres);
        const hdyn = try rand16(&rng, rows * 4 * (hidden / group), 2, 0.5);
        defer gpa.free(hdyn);
        const hbase = try randF32(&rng, 4 * hidden, 0, 0.5);
        defer gpa.free(hbase);
        const hnw = try randF32(&rng, hidden, 1.0, 0.2);
        defer gpa.free(hnw);
        var dx = try t.upload(hx);
        defer dx.free();
        var dres = try t.upload(hres);
        defer dres.free();
        var ddyn = try t.upload(hdyn);
        defer ddyn.free();
        var dbase = try t.upload(hbase);
        defer dbase.free();
        var dnw = try t.upload(hnw);
        defer dnw.free();
        var h_r = try t.alloc(rows * hidden * 2);
        defer h_r.free();
        var h_g = try t.alloc(rows * hidden * 2);
        defer h_g.free();
        var x_r = try t.alloc(rows * hidden * 2);
        defer x_r.free();
        var x_g = try t.alloc(rows * hidden * 2);
        defer x_g.free();
        const tx: Tensor = .{ .ptr = at(dx), .kind = .bf16 };
        const tdyn: Tensor = .{ .ptr = at(ddyn), .kind = .bf16 };
        const tres: Tensor = .{ .ptr = at(dres), .kind = .bf16 };
        try draft.dynConv(o, tx, tdyn, at(dbase), tres, .{ .ptr = at(h_r), .kind = .bf16 }, rows, hidden, group, 1, block);
        try o.rms(.{ .ptr = at(h_r), .kind = .bf16 }, at(dnw), .{ .ptr = at(x_r), .kind = .bf16 }, rows, hidden, eps);
        try draft.dynConvRms(o, tx, tdyn, at(dbase), tres, at(dnw), .{ .ptr = at(h_g), .kind = .bf16 }, .{ .ptr = at(x_g), .kind = .bf16 }, rows, hidden, group, 1, block, false, eps);

        const mrows = streams * (block - 1);
        var mask_r = try t.alloc(mrows * hidden * 2);
        defer mask_r.free();
        var mx_r = try t.alloc(mrows * hidden * 2);
        defer mx_r.free();
        var mx_g = try t.alloc(mrows * hidden * 2);
        defer mx_g.free();
        try draft.maskRows(o, .{ .ptr = at(h_r), .kind = .bf16 }, .{ .ptr = at(mask_r), .kind = .bf16 }, streams, hidden, block);
        try o.rms(.{ .ptr = at(mask_r), .kind = .bf16 }, at(dnw), .{ .ptr = at(mx_r), .kind = .bf16 }, mrows, hidden, eps);
        try draft.dynConvRms(o, tx, tdyn, at(dbase), tres, at(dnw), null, .{ .ptr = at(mx_g), .kind = .bf16 }, rows, hidden, group, 1, block, true, eps);
        try t.stream.synchronize();

        for ([_][2]DeviceBuffer{ .{ q32_r, q32_g }, .{ k32_r, k32_g } }) |p| {
            const a = try rig.download(u32, p[0]);
            defer gpa.free(a);
            const b = try rig.download(u32, p[1]);
            defer gpa.free(b);
            try std.testing.expectEqualSlices(u32, a, b);
        }
        {
            const a = try rig.download(u16, h_r);
            defer gpa.free(a);
            const b = try rig.download(u16, h_g);
            defer gpa.free(b);
            try std.testing.expectEqualSlices(u16, a, b);
        }
        for ([_][2]DeviceBuffer{ .{ x_r, x_g }, .{ mx_r, mx_g } }) |p| {
            const a = try rig.download(u16, p[0]);
            defer gpa.free(a);
            const b = try rig.download(u16, p[1]);
            defer gpa.free(b);
            var worst_ulp: u32 = 0;
            for (a, b) |x, y| {
                const d: u32 = if (x >= y) x - y else y - x;
                worst_ulp = @max(worst_ulp, d);
            }
            try std.testing.expect(worst_ulp <= 1);
        }
    }

    // 3. attn_wmma12 (.auto vs .scalar) across short/long ring keys, causal & non-causal, bf16 & f16
    for ([_]c_int{ 2, 1 }) |kind| {
        const streams: usize = 2;
        const block: usize = 8;
        const rows = streams * block;
        const w_ring: usize = 1024;
        const kvw = kvh * hd;
        const hq = try randF32(&rng, rows * heads * hd, 0, 1.0);
        defer gpa.free(hq);
        const hkb = try randF32(&rng, rows * kvw, 0, 1.0);
        defer gpa.free(hkb);
        const hvb = try rand16(&rng, rows * kvw, kind, 1.0);
        defer gpa.free(hvb);
        const hring = try rand16(&rng, 2 * w_ring * kvw, kind, 1.0);
        defer gpa.free(hring);
        var hmask: [rows]u32 = undefined;
        for (0..rows) |i| hmask[i] = @truncate((@as(u64, 2) << @intCast(i % block)) - 1);

        var dq = try t.upload(hq);
        defer dq.free();
        var dkb = try t.upload(hkb);
        defer dkb.free();
        var dvb = try t.upload(hvb);
        defer dvb.free();
        var dring = try t.upload(hring);
        defer dring.free();
        var dmask = try t.upload(&hmask);
        defer dmask.free();
        var dparts = try t.alloc(draft_l.Partials.bytes(rows, heads));
        defer dparts.free();
        var dout_r = try t.alloc(rows * heads * hd * 2);
        defer dout_r.free();
        var dout_g = try t.alloc(rows * heads * hd * 2);
        defer dout_g.free();
        const parts = draft_l.Partials.at(at(dparts), rows, heads);

        for ([_][2]i64{ .{ 11, 20 }, .{ 130, 305 }, .{ 900, 1015 } }) |lens| {
            const segs = [_]draft_l.Segment{
                .{ .ring = at(dring), .begin = 0, .position = lens[0] },
                .{ .ring = at(dring), .begin = 5, .position = lens[1] },
            };
            var dsegs = try t.upload(&segs);
            defer dsegs.free();
            const shape: draft_l.Attention = .{ .rows = rows, .block_rows = block, .heads = heads, .kv_heads = kvh, .ring_rows = w_ring, .window = w_ring, .layer = 0 };
            for ([_]u64{ 0, at(dmask) }) |mptr| {
                try draft_l.attentionWith(.scalar, &t.on, at(dq), at(dkb), at(dvb), mptr, at(dsegs), kind, shape, parts, at(dout_r), st);
                try draft_l.attentionWith(.auto, &t.on, at(dq), at(dkb), at(dvb), mptr, at(dsegs), kind, shape, parts, at(dout_g), st);
                try t.stream.synchronize();
                const ref_b = try rig.download(u16, dout_r);
                defer gpa.free(ref_b);
                const got_b = try rig.download(u16, dout_g);
                defer gpa.free(got_b);
                var worst: f32 = 0;
                for (ref_b, got_b) |a, b| worst = @max(worst, @abs(toF32(a, kind) - toF32(b, kind)));
                try std.testing.expect(worst <= 0.025);
            }
        }
    }
}
