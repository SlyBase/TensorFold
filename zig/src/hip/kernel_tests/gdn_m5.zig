//! Bit-exact GPU tests for M5 GDN conv+a/b+plan1(_f16) and split QSA prep on `aux_stream`.
const std = @import("std");
const rig = @import("rig.zig");
const exl3_test = @import("exl3.zig");
const exl3 = @import("../launches/exl3.zig");
const plan = @import("../launches/plan.zig");
const plan_ops = @import("../ops/plan.zig");
const flashnext = @import("../launches/flashnext.zig");
const Rig = rig.Rig;
const gpa = rig.gpa;
const at = rig.at;

test "exl3 m5: planGdnConvSingle matches plainPair + convSplit + gatedDeltaSingle bit-exact (fp32 and fp16 state)" {
    const t = try Rig.open(1 << 20);
    defer t.close();
    const o = t.ops(&t.on);
    var rng: rig.Rng = .{ .state = 0x5A03 };
    const kh: usize = 16;
    const vh: usize = 32;
    const dk: usize = 128;
    const dv: usize = 128;
    const conv: usize = 4;
    const taps: usize = conv - 1;
    const kw = kh * dk;
    const vw = vh * dv;
    const ch = 2 * kw + vw;
    const hidden: usize = 2048;

    const hqkv = try gpa.alloc(u16, ch);
    defer gpa.free(hqkv);
    for (hqkv) |*v| v.* = rig.bf16Bits(rng.unit());
    const hxin = try gpa.alloc(u16, hidden);
    defer gpa.free(hxin);
    for (hxin) |*v| v.* = rig.bf16Bits(rng.unit());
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
    const hcs = try gpa.alloc(f32, taps * ch);
    defer gpa.free(hcs);
    for (hcs) |*v| v.* = rng.unit();
    const hgs32 = try gpa.alloc(f32, vh * dv * dk);
    defer gpa.free(hgs32);
    const hgs16 = try gpa.alloc(u16, vh * dv * dk);
    defer gpa.free(hgs16);
    for (hgs32, hgs16) |*f, *h| {
        const u = rig.f16Bits(rng.unit() * 0.25);
        h.* = u;
        f.* = @floatCast(@as(f16, @bitCast(u)));
    }

    var dqkv = try t.upload(hqkv);
    defer dqkv.free();
    var dxin = try t.upload(hxin);
    defer dxin.free();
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
    var da_out = try t.alloc(vh * 2);
    defer da_out.free();
    var db_out = try t.alloc(vh * 2);
    defer db_out.free();
    var dqn = try t.alloc(kw * 4);
    defer dqn.free();
    var dkn = try t.alloc(kw * 4);
    defer dkn.free();
    var dvn = try t.alloc(vw * 4);
    defer dvn.free();
    var dgn = try t.alloc(vh * 4);
    defer dgn.free();
    var dbn = try t.alloc(vh * 4);
    defer dbn.free();
    var dy_ref = try t.alloc(vw * 4);
    defer dy_ref.free();
    var dy_got = try t.alloc(vw * 4);
    defer dy_got.free();
    var dfirst = try t.upload(&[_]u32{0});
    defer dfirst.free();
    var dcount = try t.upload(&[_]u32{1});
    defer dcount.free();

    inline for ([_]bool{ false, true }) |f16_state| {
        var cs_ref = try t.upload(hcs);
        defer cs_ref.free();
        var cs_got = try t.upload(hcs);
        defer cs_got.free();
        var gs_ref = if (f16_state) try t.upload(hgs16) else try t.upload(hgs32);
        defer gs_ref.free();
        var gs_got = if (f16_state) try t.upload(hgs16) else try t.upload(hgs32);
        defer gs_got.free();
        var desc_ref = try t.upload(&[_]u64{ 0, 0, at(cs_ref), at(gs_ref) });
        defer desc_ref.free();
        var desc_got = try t.upload(&[_]u64{ 0, 0, at(cs_got), at(gs_got) });
        defer desc_got.free();
        var ptr_ref = try t.upload(&[_]u64{at(desc_ref)});
        defer ptr_ref.free();
        var ptr_got = try t.upload(&[_]u64{at(desc_got)});
        defer ptr_got.free();
        const rp_ref: plan.PlanRef = .{ .rows = 1, .slots = 1, .args = .{ .first = at(dfirst), .count = at(dcount), .desc = at(ptr_ref) } };
        const rp_got: plan.PlanRef = .{ .rows = 1, .slots = 1, .args = .{ .first = at(dfirst), .count = at(dcount), .desc = at(ptr_got) } };

        try exl3.plainPair(&t.on, at(dxin), 2, at(dwa), at(da_out), vh, at(dwb), at(db_out), vh, 2, 1, hidden, t.stream.handle);
        try plan_ops.convSplit(
            o,
            .{ .ptr = at(dqkv), .kind = .bf16 },
            at(dcw),
            at(dqn),
            at(dkn),
            at(dvn),
            rp_ref,
            0,
            ch,
            conv,
            kw,
            vw,
            .{ .q = at(dqw), .k = at(dkw), .eps = 1e-6 },
            .{
                .a = .{ .ptr = at(da_out), .kind = .bf16 },
                .b = .{ .ptr = at(db_out), .kind = .bf16 },
                .a_log = at(dalog),
                .dt_bias = at(ddtb),
                .gate = at(dgn),
                .beta = at(dbn),
                .count = vh,
                .heads = vh,
            },
        );
        if (f16_state)
            try plan_ops.gatedDeltaSingleF16(o, at(dqn), at(dkn), at(dvn), at(dgn), at(dbn), at(dy_ref), rp_ref, 0, kh, vh, dv)
        else
            try plan_ops.gatedDeltaSingle(o, at(dqn), at(dkn), at(dvn), at(dgn), at(dbn), at(dy_ref), rp_ref, 0, kh, vh, dv);

        try plan_ops.gdnConvSingle(o, f16_state, .{
            .x = at(dqkv),
            .kind = 2,
            .weight = at(dcw),
            .qw = at(dqw),
            .kw_w = at(dkw),
            .eps = 1e-6,
            .x_in = at(dxin),
            .ga = at(dwa),
            .gb = at(dwb),
            .a_log = at(dalog),
            .dt_bias = at(ddtb),
            .y = at(dy_got),
            .flags = t.on.exl3.flags,
            .plan = rp_got.args,
            .layer = 0,
            .channels = @intCast(ch),
            .kernel = @intCast(conv),
            .key_heads = @intCast(kh),
            .value_heads = @intCast(vh),
            .dv = @intCast(dv),
            .x_k = @intCast(hidden),
        }, 1);
        try t.stream.synchronize();

        const yr = try rig.download(u32, dy_ref);
        defer gpa.free(yr);
        const yg = try rig.download(u32, dy_got);
        defer gpa.free(yg);
        const csr = try rig.download(u32, cs_ref);
        defer gpa.free(csr);
        const csg = try rig.download(u32, cs_got);
        defer gpa.free(csg);
        try std.testing.expectEqualSlices(u32, yr, yg);
        try std.testing.expectEqualSlices(u32, csr, csg);
        if (f16_state) {
            const sr = try rig.download(u16, gs_ref);
            defer gpa.free(sr);
            const sg = try rig.download(u16, gs_got);
            defer gpa.free(sg);
            try std.testing.expectEqualSlices(u16, sr, sg);
        } else {
            const sr = try rig.download(u32, gs_ref);
            defer gpa.free(sr);
            const sg = try rig.download(u32, gs_got);
            defer gpa.free(sg);
            try std.testing.expectEqualSlices(u32, sr, sg);
        }
    }
}

test "exl3 m5: sparsePrepQkvAt + sparsePrepIdxAt matches sparsePrepAt bit-exact" {
    const t = try Rig.open(1 << 20);
    defer t.close();
    var rng: rig.Rng = .{ .state = 0x5A04 };
    const heads: usize = 16;
    const kv_heads: usize = 2;
    const iheads: usize = 4;
    const hd: usize = 256;
    const di: usize = 128;
    const cap: usize = 64;
    const raw_cap: usize = 64;
    const ratio: usize = 16;
    const pos_val: i32 = 15;

    const hqg = try gpa.alloc(u16, heads * 2 * hd);
    defer gpa.free(hqg);
    const hk = try gpa.alloc(u16, kv_heads * hd);
    defer gpa.free(hk);
    const hv = try gpa.alloc(u16, kv_heads * hd);
    defer gpa.free(hv);
    const hidx = try gpa.alloc(u16, (iheads + 1) * di);
    defer gpa.free(hidx);
    for ([_][]u16{ hqg, hk, hv, hidx }) |buf| for (buf) |*v| {
        v.* = rig.bf16Bits(rng.unit());
    };
    const hqn = try gpa.alloc(f32, hd);
    defer gpa.free(hqn);
    const hkn = try gpa.alloc(f32, hd);
    defer gpa.free(hkn);
    const hiqn = try gpa.alloc(f32, di);
    defer gpa.free(hiqn);
    const hikn = try gpa.alloc(f32, di);
    defer gpa.free(hikn);
    for ([_][]f32{ hqn, hkn, hiqn, hikn }) |buf| for (buf) |*v| {
        v.* = 0.8 + rng.unit() * 0.2;
    };
    const hraw = try gpa.alloc(u16, raw_cap * di);
    defer gpa.free(hraw);
    for (hraw) |*v| v.* = rig.bf16Bits(rng.unit());

    var dqg = try t.upload(hqg);
    defer dqg.free();
    var dk_in = try t.upload(hk);
    defer dk_in.free();
    var dv_in = try t.upload(hv);
    defer dv_in.free();
    var didx = try t.upload(hidx);
    defer didx.free();
    var dqn = try t.upload(hqn);
    defer dqn.free();
    var dkn = try t.upload(hkn);
    defer dkn.free();
    var diqn = try t.upload(hiqn);
    defer diqn.free();
    var dikn = try t.upload(hikn);
    defer dikn.free();
    var dpos = try t.upload(&[_]i32{pos_val});
    defer dpos.free();
    var q32_r = try t.alloc(heads * hd * 4);
    defer q32_r.free();
    var q32_g = try t.alloc(heads * hd * 4);
    defer q32_g.free();
    var iq_r = try t.alloc(iheads * di * 4);
    defer iq_r.free();
    var iq_g = try t.alloc(iheads * di * 4);
    defer iq_g.free();
    var kvk_r = try t.alloc(kv_heads * cap * hd * 2);
    defer kvk_r.free();
    var kvk_g = try t.alloc(kv_heads * cap * hd * 2);
    defer kvk_g.free();
    var kvv_r = try t.alloc(kv_heads * cap * hd * 2);
    defer kvv_r.free();
    var kvv_g = try t.alloc(kv_heads * cap * hd * 2);
    defer kvv_g.free();
    var raw_r = try t.upload(hraw);
    defer raw_r.free();
    var raw_g = try t.upload(hraw);
    defer raw_g.free();
    var pool_r = try t.alloc((cap / ratio) * di * 2);
    defer pool_r.free();
    var pool_g = try t.alloc((cap / ratio) * di * 2);
    defer pool_g.free();

    try flashnext.sparsePrepAt(
        &t.on,
        @ptrFromInt(at(dqg)),
        @ptrFromInt(at(dk_in)),
        @ptrFromInt(at(dv_in)),
        @ptrFromInt(at(didx)),
        @ptrFromInt(at(dqn)),
        @ptrFromInt(at(dkn)),
        @ptrFromInt(at(diqn)),
        @ptrFromInt(at(dikn)),
        @ptrFromInt(at(dpos)),
        @ptrFromInt(at(q32_r)),
        @ptrFromInt(at(iq_r)),
        @ptrFromInt(at(kvk_r)),
        @ptrFromInt(at(kvv_r)),
        @ptrFromInt(at(raw_r)),
        @ptrFromInt(at(pool_r)),
        2,
        1,
        heads,
        kv_heads,
        iheads,
        cap,
        raw_cap,
        ratio,
        1e6,
        1e-6,
        t.stream.handle,
    );
    const aux = try exl3.m5.forkAux(&t.on, t.stream.handle);
    try flashnext.sparsePrepIdxAt(
        &t.on,
        @ptrFromInt(at(didx)),
        @ptrFromInt(at(diqn)),
        @ptrFromInt(at(dikn)),
        @ptrFromInt(at(dpos)),
        @ptrFromInt(at(iq_g)),
        @ptrFromInt(at(raw_g)),
        @ptrFromInt(at(pool_g)),
        2,
        1,
        iheads,
        raw_cap,
        ratio,
        1e6,
        1e-6,
        aux,
    );
    try flashnext.sparsePrepQkvAt(
        &t.on,
        @ptrFromInt(at(dqg)),
        @ptrFromInt(at(dk_in)),
        @ptrFromInt(at(dv_in)),
        @ptrFromInt(at(dqn)),
        @ptrFromInt(at(dkn)),
        @ptrFromInt(at(dpos)),
        @ptrFromInt(at(q32_g)),
        @ptrFromInt(at(kvk_g)),
        @ptrFromInt(at(kvv_g)),
        2,
        1,
        heads,
        kv_heads,
        cap,
        1e6,
        1e-6,
        t.stream.handle,
    );
    try exl3.m5.joinAux(&t.on, t.stream.handle);
    try t.stream.synchronize();

    inline for (.{ .{ q32_r, q32_g }, .{ iq_r, iq_g } }) |pair| {
        const r = try rig.download(u32, pair[0]);
        defer gpa.free(r);
        const g = try rig.download(u32, pair[1]);
        defer gpa.free(g);
        try std.testing.expectEqualSlices(u32, r, g);
    }
    inline for (.{ .{ kvk_r, kvk_g }, .{ kvv_r, kvv_g }, .{ raw_r, raw_g }, .{ pool_r, pool_g } }) |pair| {
        const r = try rig.download(u16, pair[0]);
        defer gpa.free(r);
        const g = try rig.download(u16, pair[1]);
        defer gpa.free(g);
        try std.testing.expectEqualSlices(u16, r, g);
    }
}
