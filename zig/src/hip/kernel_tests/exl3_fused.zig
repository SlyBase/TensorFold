//! GPU correctness tests for Lane I fused HC, prologue/epilogue, and dense-epilogue EXL3 kernels + --alone == --serial.

const std = @import("std");
const core = @import("core");
const DeviceBuffer = @import("../memory.zig").DeviceBuffer;
const rig = @import("rig.zig");
const pre = @import("../launches/exl3_prefill.zig");
const fus = @import("../launches/exl3_fused.zig");
const ref = @import("exl3_prefill.zig");
const fmt = core.exl3_format;

const Rig = rig.Rig;
const gpa = rig.gpa;
const at = rig.at;

fn randomFloats(rng: *rig.Rng, n: usize, scale: f32) ![]f32 {
    const out = try gpa.alloc(f32, n);
    for (out) |*v| v.* = rng.unit() * scale;
    return out;
}

fn ptr(b: DeviceBuffer) ?*anyopaque {
    return @ptrFromInt(at(b));
}

fn ptrCF(b: DeviceBuffer) ?[*]const f32 {
    return @ptrFromInt(at(b));
}

test "exl3 gnormRotIn is bit-exact to tf_gnorm_out + rotInGroup for silu & sigmoid and --alone == --serial" {
    const t = try Rig.open(1 << 20);
    defer t.close();
    var rng: rig.Rng = .{ .state = 0x1A01 };
    const rows: usize = 67;
    const heads: usize = 8;
    const width = heads * 128;

    const y = try randomFloats(&rng, rows * width, 0.7);
    defer gpa.free(y);
    const weight = try randomFloats(&rng, 128, 1.0);
    defer gpa.free(weight);
    const z = try ref.randomBf16(&rng, rows * width);
    defer gpa.free(z);
    const suh = try ref.randomHalves(&rng, width);
    defer gpa.free(suh);

    var dy = try t.upload(y);
    defer dy.free();
    var dw = try t.upload(weight);
    defer dw.free();
    var dz = try t.upload(z);
    defer dz.free();
    var dsuh = try t.upload(suh);
    defer dsuh.free();
    var dmid = try t.alloc(rows * width * 2);
    defer dmid.free();
    var dxh_ref = try t.alloc(rows * width * 2);
    defer dxh_ref.free();
    var dxh_fus = try t.alloc(rows * width * 2);
    defer dxh_fus.free();
    var dxh_alone = try t.alloc(width * 2);
    defer dxh_alone.free();

    for ([_]c_int{ 0, 1 }) |sig| {
        try t.on.tf_gnorm_out(ptrCF(dy), ptrCF(dw), ptr(dz), ptr(dmid), 2, @intCast(rows * heads), 128, 1e-6, sig, t.stream.handle);
        try pre.rotInGroup(&t.on, .{
            .x = at(dmid),
            .x_kind = 2,
            .suh = .{ at(dsuh), 0, 0, 0 },
            .xh = .{ at(dxh_ref), 0, 0, 0 },
            .count = 1,
            .m = @intCast(rows),
            .k = @intCast(width),
            .m0 = 0,
        }, rows, t.stream.handle);

        const args: fus.GnormRotArgs = .{
            .y = at(dy),
            .weight = at(dw),
            .z = at(dz),
            .suh = at(dsuh),
            .xh = at(dxh_fus),
            .kind = 2,
            .m = @intCast(rows),
            .heads = @intCast(heads),
            .eps = 1e-6,
            .sigmoid_gate = sig,
            .m0 = 0,
        };
        try fus.gnormRotIn(&t.on, args, rows, t.stream.handle);

        const probe: usize = 53;
        var alone = args;
        alone.y = at(dy) + probe * width * 4;
        alone.z = at(dz) + probe * width * 2;
        alone.xh = at(dxh_alone);
        alone.m = 1;
        try fus.gnormRotIn(&t.on, alone, 1, t.stream.handle);
        try t.stream.synchronize();

        const want = try rig.download(u16, dxh_ref);
        defer gpa.free(want);
        const got = try rig.download(u16, dxh_fus);
        defer gpa.free(got);
        const got_alone = try rig.download(u16, dxh_alone);
        defer gpa.free(got_alone);
        try std.testing.expectEqualSlices(u16, want, got);
        try std.testing.expectEqualSlices(u16, got[probe * width ..][0..width], got_alone);
    }
}

test "exl3 attnGateRotIn is bit-exact to tf_attn_gate + rotInGroup for both layouts and --alone == --serial" {
    const t = try Rig.open(1 << 20);
    defer t.close();
    var rng: rig.Rng = .{ .state = 0x1A02 };
    const rows: usize = 59;
    const heads: usize = 4;
    const d: usize = 256;
    const width = heads * d;

    const att = try randomFloats(&rng, rows * width, 0.7);
    defer gpa.free(att);
    const qg = try ref.randomBf16(&rng, rows * heads * 2 * d);
    defer gpa.free(qg);
    const suh = try ref.randomHalves(&rng, width);
    defer gpa.free(suh);

    var datt = try t.upload(att);
    defer datt.free();
    var dqg = try t.upload(qg);
    defer dqg.free();
    var dsuh = try t.upload(suh);
    defer dsuh.free();
    var dmid = try t.alloc(rows * width * 2);
    defer dmid.free();
    var dxh_ref = try t.alloc(rows * width * 2);
    defer dxh_ref.free();
    var dxh_fus = try t.alloc(rows * width * 2);
    defer dxh_fus.free();
    var dxh_alone = try t.alloc(width * 2);
    defer dxh_alone.free();

    for ([_]c_int{ 0, 1 }) |rm| {
        try t.on.tf_attn_gate(ptrCF(datt), ptr(dqg), ptr(dmid), 2, @intCast(rows), @intCast(heads), @intCast(d), rm, t.stream.handle);
        try pre.rotInGroup(&t.on, .{
            .x = at(dmid),
            .x_kind = 2,
            .suh = .{ at(dsuh), 0, 0, 0 },
            .xh = .{ at(dxh_ref), 0, 0, 0 },
            .count = 1,
            .m = @intCast(rows),
            .k = @intCast(width),
            .m0 = 0,
        }, rows, t.stream.handle);

        const args: fus.AttnGateRotArgs = .{
            .att = at(datt),
            .qg = at(dqg),
            .suh = at(dsuh),
            .xh = at(dxh_fus),
            .kind = 2,
            .m = @intCast(rows),
            .heads = @intCast(heads),
            .d = @intCast(d),
            .rows_major = rm,
            .m0 = 0,
        };
        try fus.attnGateRotIn(&t.on, args, rows, t.stream.handle);
        try t.stream.synchronize();

        const want = try rig.download(u16, dxh_ref);
        defer gpa.free(want);
        const got = try rig.download(u16, dxh_fus);
        defer gpa.free(got);
        try std.testing.expectEqualSlices(u16, want, got);

        if (rm == 1) {
            const probe: usize = 41;
            var alone = args;
            alone.att = at(datt) + probe * width * 4;
            alone.qg = at(dqg) + probe * heads * 2 * d * 2;
            alone.xh = at(dxh_alone);
            alone.m = 1;
            try fus.attnGateRotIn(&t.on, alone, 1, t.stream.handle);
            try t.stream.synchronize();
            const got_alone = try rig.download(u16, dxh_alone);
            defer gpa.free(got_alone);
            try std.testing.expectEqualSlices(u16, got[probe * width ..][0..width], got_alone);
        }
    }
}

test "exl3 rmsRotInGroup matches tf_add + tf_rms + rotInGroup and --alone == --serial" {
    const t = try Rig.open(1 << 20);
    defer t.close();
    var rng: rig.Rng = .{ .state = 0x1A03 };
    const rows: usize = 37;
    const k: usize = 2048;

    const x = try ref.randomBf16(&rng, rows * k);
    defer gpa.free(x);
    const res = try ref.randomBf16(&rng, rows * k);
    defer gpa.free(res);
    const weight = try randomFloats(&rng, k, 1.0);
    defer gpa.free(weight);

    var suhs: [3][]u16 = undefined;
    var dsuh: [3]DeviceBuffer = undefined;
    var dxh_ref: [3]DeviceBuffer = undefined;
    var dxh_fus: [3]DeviceBuffer = undefined;
    var dxh_alone: [3]DeviceBuffer = undefined;
    for (0..3) |i| {
        suhs[i] = try ref.randomHalves(&rng, k);
        dsuh[i] = try t.upload(suhs[i]);
        dxh_ref[i] = try t.alloc(rows * k * 2);
        dxh_fus[i] = try t.alloc(rows * k * 2);
        dxh_alone[i] = try t.alloc(k * 2);
    }
    defer for (0..3) |i| {
        gpa.free(suhs[i]);
        dsuh[i].free();
        dxh_ref[i].free();
        dxh_fus[i].free();
        dxh_alone[i].free();
    };

    var dx_ref = try t.upload(x);
    defer dx_ref.free();
    var dx_fus = try t.upload(x);
    defer dx_fus.free();
    var dres = try t.upload(res);
    defer dres.free();
    var dw = try t.upload(weight);
    defer dw.free();
    var dnorm = try t.alloc(rows * k * 2);
    defer dnorm.free();

    try t.on.tf_add(ptr(dx_ref), ptr(dres), ptr(dx_ref), 2, @intCast(rows * k), t.stream.handle);
    try t.on.tf_rms(ptr(dx_ref), ptrCF(dw), ptr(dnorm), 2, @intCast(rows), @intCast(k), 1e-6, t.stream.handle);
    try pre.rotInGroup(&t.on, .{
        .x = at(dnorm),
        .x_kind = 2,
        .suh = .{ at(dsuh[0]), at(dsuh[1]), at(dsuh[2]), 0 },
        .xh = .{ at(dxh_ref[0]), at(dxh_ref[1]), at(dxh_ref[2]), 0 },
        .count = 3,
        .m = @intCast(rows),
        .k = @intCast(k),
        .m0 = 0,
    }, rows, t.stream.handle);

    const args: fus.RmsRotGroupArgs = .{
        .x = at(dx_fus),
        .residual = at(dres),
        .weight = at(dw),
        .suh = .{ at(dsuh[0]), at(dsuh[1]), at(dsuh[2]), 0 },
        .xh = .{ at(dxh_fus[0]), at(dxh_fus[1]), at(dxh_fus[2]), 0 },
        .count = 3,
        .kind = 2,
        .m = @intCast(rows),
        .k = @intCast(k),
        .eps = 1e-6,
        .m0 = 0,
    };
    try fus.rmsRotInGroup(&t.on, args, rows, t.stream.handle);
    try t.stream.synchronize();

    const x_ref_out = try rig.download(u16, dx_ref);
    defer gpa.free(x_ref_out);
    const x_fus_out = try rig.download(u16, dx_fus);
    defer gpa.free(x_fus_out);
    try std.testing.expectEqualSlices(u16, x_ref_out, x_fus_out);

    const probe: usize = 29;
    var dx_probe = try t.upload(x[probe * k ..][0..k]);
    defer dx_probe.free();
    var alone = args;
    alone.x = at(dx_probe);
    alone.residual = at(dres) + probe * k * 2;
    alone.xh = .{ at(dxh_alone[0]), at(dxh_alone[1]), at(dxh_alone[2]), 0 };
    alone.m = 1;
    try fus.rmsRotInGroup(&t.on, alone, 1, t.stream.handle);
    try t.stream.synchronize();

    for (0..3) |i| {
        const want = try rig.download(u16, dxh_ref[i]);
        defer gpa.free(want);
        const got = try rig.download(u16, dxh_fus[i]);
        defer gpa.free(got);
        const got_alone = try rig.download(u16, dxh_alone[i]);
        defer gpa.free(got_alone);
        try std.testing.expectEqualSlices(u16, want, got);
        try std.testing.expectEqualSlices(u16, got[probe * k ..][0..k], got_alone);
    }
}

test "exl3 moeCombineHc matches moeCombine + hcNorm bit-for-bit on h and exact part_sq" {
    const t = try Rig.open(1 << 20);
    defer t.close();
    var rng: rig.Rng = .{ .state = 0x1A04 };
    const rows: usize = 43;
    const top_k: usize = 8;
    const d: usize = 512;
    const streams: usize = 4;
    const nb_d = d / 128;

    const y = try randomFloats(&rng, rows * top_k * d, 0.4);
    defer gpa.free(y);
    const wts = try randomFloats(&rng, rows * (top_k + 1), 0.25);
    defer gpa.free(wts);
    const shared = try randomFloats(&rng, rows * d, 0.4);
    defer gpa.free(shared);
    const h0 = try ref.randomBf16(&rng, rows * streams * d);
    defer gpa.free(h0);
    const inj = try ref.randomBf16(&rng, rows * streams);
    defer gpa.free(inj);
    const scale = try randomFloats(&rng, streams * d, 1.0);
    defer gpa.free(scale);

    var dy = try t.upload(y);
    defer dy.free();
    var dwts = try t.upload(wts);
    defer dwts.free();
    var dsh = try t.upload(shared);
    defer dsh.free();
    var dh_ref = try t.upload(h0);
    defer dh_ref.free();
    var dh_fus = try t.upload(h0);
    defer dh_fus.free();
    var dinj = try t.upload(inj);
    defer dinj.free();
    var dsc = try t.upload(scale);
    defer dsc.free();
    var dbr = try t.alloc(rows * d * 2);
    defer dbr.free();
    var dx_tmp = try t.alloc(rows * streams * d * 2);
    defer dx_tmp.free();
    var dpart = try t.alloc(rows * streams * nb_d * 4);
    defer dpart.free();

    try pre.moeCombine(&t.on, at(dy), 0, at(dwts), at(dsh), at(dbr), 2, rows, top_k, top_k + 1, d, t.stream.handle);
    try t.on.fn_hc_norm(ptr(dh_ref), ptr(dbr), ptr(dinj), ptr(dh_ref), ptr(dx_tmp), ptrCF(dsc), 2, @intCast(rows), @intCast(streams), @intCast(d), 1e-6, t.stream.handle);

    try fus.moeCombineHc(&t.on, .{
        .y = at(dy),
        .y_kind = 0,
        .wts = at(dwts),
        .shared = at(dsh),
        .h = at(dh_fus),
        .inject = at(dinj),
        .part_sq = at(dpart),
        .kind = 2,
        .m = @intCast(rows),
        .top_k = @intCast(top_k),
        .wts_stride = @intCast(top_k + 1),
        .d = @intCast(d),
        .streams = @intCast(streams),
        .m0 = 0,
    }, rows, t.stream.handle);
    try t.stream.synchronize();

    const h_want = try rig.download(u16, dh_ref);
    defer gpa.free(h_want);
    const h_got = try rig.download(u16, dh_fus);
    defer gpa.free(h_got);
    try std.testing.expectEqualSlices(u16, h_want, h_got);

    const parts = try rig.download(f32, dpart);
    defer gpa.free(parts);
    for (0..rows) |r| for (0..streams) |s| for (0..nb_d) |b| {
        var sq: f32 = 0;
        for (0..128) |j| {
            const v: f32 = @floatCast(rig.bf16Value(h_got[(r * streams + s) * d + b * 128 + j]));
            sq += v * v;
        }
        try std.testing.expectApproxEqAbs(sq, parts[(r * streams + s) * nb_d + b], 1e-3);
    };
}

test "exl3 denseFused matches dense + epilogue across all 6 widths, 3 modes, rinv, and --alone == --serial" {
    const t = try Rig.open(1 << 20);
    defer t.close();
    var rng: rig.Rng = .{ .state = 0x1A05 };
    const rows: usize = 131;
    const k: usize = 256;
    const n: usize = 256;
    const streams: usize = 4;

    const xh = try ref.randomHalves(&rng, rows * k);
    defer gpa.free(xh);
    const svh = try ref.randomHalves(&rng, n);
    defer gpa.free(svh);
    const rinv = try randomFloats(&rng, rows, 0.5);
    defer gpa.free(rinv);
    for (rinv) |*v| v.* = @abs(v.*) + 0.5;
    const res = try ref.randomBf16(&rng, rows * n);
    defer gpa.free(res);
    const h0 = try ref.randomBf16(&rng, rows * streams * n);
    defer gpa.free(h0);
    const inj = try ref.randomBf16(&rng, rows * streams);
    defer gpa.free(inj);
    const gate = try randomFloats(&rng, rows * 9, 0.5);
    defer gpa.free(gate);

    var dxh = try t.upload(xh);
    defer dxh.free();
    var dsvh = try t.upload(svh);
    defer dsvh.free();
    var drinv = try t.upload(rinv);
    defer drinv.free();
    var dres = try t.upload(res);
    defer dres.free();
    var dinj = try t.upload(inj);
    defer dinj.free();
    var dgate = try t.upload(gate);
    defer dgate.free();
    var dy_base = try t.alloc(rows * n * 4);
    defer dy_base.free();
    var dout = try t.alloc(rows * n * 2);
    defer dout.free();
    var dout_alone = try t.alloc(n * 2);
    defer dout_alone.free();
    var dpart = try t.alloc(rows * streams * (n / 128) * 4);
    defer dpart.free();

    for (fus.widths) |halves| {
        const w = fmt.Width{ .halves = @intCast(halves) };
        const tr = try ref.randomTrellis(&rng, w, k, n);
        defer gpa.free(tr);
        var dt = try t.upload(tr);
        defer dt.free();
        const st = ref.stridesOf(w, k, n, false);

        try pre.dense(&t.on, halves, .{
            .mat = .{ .xh = at(dxh), .t = at(dt), .stride_k = st[0], .stride_nb = st[1], .svh = at(dsvh), .y = at(dy_base), .y_kind = 0, .n = n },
            .m = rows,
            .k = k,
            .m0 = 0,
            .m_count = rows,
            .nb0 = 0,
        }, n / 128, t.stream.handle);
        try t.stream.synchronize();
        const base = try rig.download(f32, dy_base);
        defer gpa.free(base);

        // Mode 0: residual add with rinv scaling
        const m0_args: fus.DenseFusedArgs = .{
            .xh = at(dxh),
            .t = at(dt),
            .stride_k = st[0],
            .stride_nb = st[1],
            .svh = at(dsvh),
            .rinv = at(drinv),
            .out = at(dout),
            .aux = at(dres),
            .row_gate = 0,
            .part_sq = 0,
            .kind = 2,
            .epi_mode = @backingInt(fus.EpiMode.residual_add),
            .streams = 1,
            .gate_stride = 1,
            .gate_off = 0,
            .m = rows,
            .k = k,
            .n = n,
            .m0 = 0,
            .m_count = rows,
            .nb0 = 0,
        };
        try fus.denseFused(&t.on, halves, m0_args, n / 128, t.stream.handle);
        try t.stream.synchronize();
        const got0 = try rig.download(u16, dout);
        defer gpa.free(got0);
        for (0..rows) |r| for (0..n) |c| {
            const rv: f32 = @floatCast(rig.bf16Value(res[r * n + c]));
            const want = rig.bf16Bits(ref.bf16Round(rv + ref.bf16Round(base[r * n + c] * rinv[r])));
            try std.testing.expectEqual(want, got0[r * n + c]);
        };

        // Mode 1 (hc_write + part_sq) and Mode 2 (gated_add) on k=12 + --alone == --serial
        if (halves == 12) {
            var dh = try t.upload(h0);
            defer dh.free();
            var m1 = m0_args;
            m1.rinv = 0;
            m1.out = at(dh);
            m1.aux = at(dinj);
            m1.part_sq = at(dpart);
            m1.epi_mode = @backingInt(fus.EpiMode.hc_write);
            m1.streams = streams;
            try fus.denseFused(&t.on, halves, m1, n / 128, t.stream.handle);

            var m2 = m0_args;
            m2.rinv = 0;
            m2.out = at(dout);
            m2.aux = at(dres);
            m2.row_gate = at(dgate);
            m2.epi_mode = @backingInt(fus.EpiMode.gated_add);
            m2.gate_stride = 9;
            m2.gate_off = 8;
            try fus.denseFused(&t.on, halves, m2, n / 128, t.stream.handle);

            const probe: usize = 129;
            var alone = m2;
            alone.xh = at(dxh) + probe * k * 2;
            alone.out = at(dout_alone);
            alone.aux = at(dres) + probe * n * 2;
            alone.row_gate = at(dgate) + probe * 9 * 4;
            alone.m = 1;
            alone.m_count = 1;
            try fus.denseFused(&t.on, halves, alone, n / 128, t.stream.handle);
            try t.stream.synchronize();

            const h_got = try rig.download(u16, dh);
            defer gpa.free(h_got);
            const parts = try rig.download(f32, dpart);
            defer gpa.free(parts);
            for (0..rows) |r| for (0..streams) |s| {
                const iv: f32 = @floatCast(rig.bf16Value(inj[r * streams + s]));
                for (0..n / 128) |b| {
                    var sq: f32 = 0;
                    for (0..128) |j| {
                        const c = b * 128 + j;
                        const idx = (r * streams + s) * n + c;
                        const h0v: f32 = @floatCast(rig.bf16Value(h0[idx]));
                        const want = rig.bf16Bits(ref.bf16Round(h0v + ref.bf16Round(ref.bf16Round(base[r * n + c]) * iv)));
                        try std.testing.expectEqual(want, h_got[idx]);
                        const hv: f32 = @floatCast(rig.bf16Value(h_got[idx]));
                        sq += hv * hv;
                    }
                    try std.testing.expectApproxEqAbs(sq, parts[(r * streams + s) * (n / 128) + b], 1e-3);
                }
            };

            const got2 = try rig.download(u16, dout);
            defer gpa.free(got2);
            const got2_alone = try rig.download(u16, dout_alone);
            defer gpa.free(got2_alone);
            try std.testing.expectEqualSlices(u16, got2[probe * n ..][0..n], got2_alone);
            for (0..rows) |r| for (0..n) |c| {
                const rv: f32 = @floatCast(rig.bf16Value(res[r * n + c]));
                const want = rig.bf16Bits(ref.bf16Round(rv + base[r * n + c] * gate[r * 9 + 8]));
                try std.testing.expectEqual(want, got2[r * n + c]);
            };
        }
    }
}
