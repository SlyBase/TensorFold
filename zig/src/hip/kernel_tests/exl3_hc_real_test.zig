//! Real-weights exactness gate: Lane I fused HC chain vs loader tf_exl3_plain on Qwen4-35B-A3B-EXL3 weights.

const std = @import("std");
const core = @import("core");
const DeviceBuffer = @import("../memory.zig").DeviceBuffer;
const rig = @import("rig.zig");
const exl3 = @import("../launches/exl3.zig");
const pre = @import("../launches/exl3_prefill.zig");
const fus = @import("../launches/exl3_fused.zig");
const ref = @import("exl3_prefill.zig");

const Rig = rig.Rig;
const gpa = rig.gpa;
const at = rig.at;

fn ptr(b: DeviceBuffer) ?*anyopaque {
    return @ptrFromInt(at(b));
}

fn ptrCF(b: DeviceBuffer) ?[*]const f32 {
    return @ptrFromInt(at(b));
}

const DiffStats = struct { max_abs: f64, mean_abs: f64, rel_l2: f64, max_ulp: u32, exact_pct: f64 };

fn bf16Stats(want: []const u16, got: []const u16) DiffStats {
    var ma: f64 = 0;
    var sa: f64 = 0;
    var err2: f64 = 0;
    var ref2: f64 = 0;
    var mu: u32 = 0;
    var ex: usize = 0;
    for (want, got) |w, g| {
        const wv = rig.bf16Value(w);
        const gv = rig.bf16Value(g);
        const d = @abs(wv - gv);
        ma = @max(ma, d);
        sa += d;
        err2 += d * d;
        ref2 += wv * wv;
        if (w == g or (wv == 0 and gv == 0)) {
            ex += 1;
        } else if (@abs(wv) >= 1e-3 and @abs(gv) >= 1e-3 and (w & 0x8000) == (g & 0x8000)) {
            mu = @max(mu, @abs(@as(i32, w & 0x7FFF) - @as(i32, g & 0x7FFF)));
        }
    }
    const n: f64 = @floatFromInt(want.len);
    return .{
        .max_abs = ma,
        .mean_abs = sa / n,
        .rel_l2 = @sqrt(err2 / @max(ref2, 1e-12)),
        .max_ulp = mu,
        .exact_pct = 100.0 * @as(f64, @floatFromInt(ex)) / n,
    };
}

fn f16Stats(want: []const u16, got: []const u16) DiffStats {
    var ma: f64 = 0;
    var sa: f64 = 0;
    var err2: f64 = 0;
    var ref2: f64 = 0;
    var mu: u32 = 0;
    var ex: usize = 0;
    for (want, got) |w, g| {
        const wv = rig.f16Value(w);
        const gv = rig.f16Value(g);
        const d = @abs(wv - gv);
        ma = @max(ma, d);
        sa += d;
        err2 += d * d;
        ref2 += wv * wv;
        if (w == g or (wv == 0 and gv == 0)) {
            ex += 1;
        } else if (@abs(wv) >= 1e-3 and @abs(gv) >= 1e-3 and (w & 0x8000) == (g & 0x8000)) {
            mu = @max(mu, @abs(@as(i32, w & 0x7FFF) - @as(i32, g & 0x7FFF)));
        }
    }
    const n: f64 = @floatFromInt(want.len);
    return .{
        .max_abs = ma,
        .mean_abs = sa / n,
        .rel_l2 = @sqrt(err2 / @max(ref2, 1e-12)),
        .max_ulp = mu,
        .exact_pct = 100.0 * @as(f64, @floatFromInt(ex)) / n,
    };
}

fn loadScaleF32(ck: *core.checkpoint.Checkpoint, name: []const u8) ![]f32 {
    const t = try core.quant.convert.float32(gpa, try ck.get(name));
    defer gpa.free(t.bytes);
    const out = try gpa.alloc(f32, t.bytes.len / 4);
    @memcpy(std.mem.sliceAsBytes(out), t.bytes);
    var sum: f64 = 0;
    for (out) |v| sum += v;
    const mean = sum / @as(f64, @floatFromInt(out.len));
    if (@abs(mean - 1.0) >= @abs(mean)) {
        for (out) |*v| v.* += 1.0;
    }
    return out;
}

fn verifyRealHcSite(
    t: *Rig,
    ck: *core.checkpoint.Checkpoint,
    rng: *rig.Rng,
    label: []const u8,
    hc_stem: []const u8,
    suh_names: []const []const u8,
    want_mixed: bool,
) !void {
    const rows: usize = 256;
    const streams: usize = 4;
    const hidden: usize = 2048;
    const wide = streams * hidden;
    const low: usize = 256;
    const n_down = low + streams;
    const nb_h = hidden / 128;

    const norm_k = try std.fmt.allocPrint(gpa, "{s}.hc_norm.weight", .{hc_stem});
    defer gpa.free(norm_k);
    const dn_k = try std.fmt.allocPrint(gpa, "{s}.input_mix_weight_down.weight", .{hc_stem});
    defer gpa.free(dn_k);
    const inj_k = try std.fmt.allocPrint(gpa, "{s}.block_inject_weight.weight", .{hc_stem});
    defer gpa.free(inj_k);
    const up_k = try std.fmt.allocPrint(gpa, "{s}.input_mix_weight_up.weight", .{hc_stem});
    defer gpa.free(up_k);

    const scale = try loadScaleF32(ck, norm_k);
    defer gpa.free(scale);
    const t_dn = try ck.get(dn_k);
    const t_inj = try ck.get(inj_k);
    const t_up = try ck.get(up_k);
    const w_down = try gpa.alloc(u8, t_dn.bytes.len + t_inj.bytes.len);
    defer gpa.free(w_down);
    @memcpy(w_down[0..t_dn.bytes.len], t_dn.bytes);
    @memcpy(w_down[t_dn.bytes.len..], t_inj.bytes);

    const h0 = try ref.randomBf16(rng, rows * wide);
    defer gpa.free(h0);
    const br = try ref.randomBf16(rng, rows * hidden);
    defer gpa.free(br);
    const pinj = try ref.randomBf16(rng, rows * streams);
    defer gpa.free(pinj);

    var dh_ref = try t.upload(h0);
    defer dh_ref.free();
    var dh_fus = try t.upload(h0);
    defer dh_fus.free();
    var dbr = try t.upload(br);
    defer dbr.free();
    var dpinj = try t.upload(pinj);
    defer dpinj.free();
    var dsc = try t.upload(scale);
    defer dsc.free();
    var dwd = try t.upload(w_down);
    defer dwd.free();
    var dwu = try t.upload(t_up.bytes);
    defer dwu.free();

    var dsuh: [4]DeviceBuffer = undefined;
    var dxh_ref: [4]DeviceBuffer = undefined;
    var dxh_fus: [4]DeviceBuffer = undefined;
    var dxh_alone: [4]DeviceBuffer = undefined;
    var suh_ptrs: [4]u64 = @splat(0);
    var xh_ref_ptrs: [4]u64 = @splat(0);
    var xh_fus_ptrs: [4]u64 = @splat(0);
    var xh_alone_ptrs: [4]u64 = @splat(0);
    for (suh_names, 0..) |nm, idx| {
        const ts = try ck.get(nm);
        dsuh[idx] = try t.upload(ts.bytes);
        dxh_ref[idx] = try t.alloc(rows * hidden * 2);
        dxh_fus[idx] = try t.alloc(rows * hidden * 2);
        dxh_alone[idx] = try t.alloc(hidden * 2);
        suh_ptrs[idx] = at(dsuh[idx]);
        xh_ref_ptrs[idx] = at(dxh_ref[idx]);
        xh_fus_ptrs[idx] = at(dxh_fus[idx]);
        xh_alone_ptrs[idx] = at(dxh_alone[idx]);
    }
    defer for (0..suh_names.len) |idx| {
        dsuh[idx].free();
        dxh_ref[idx].free();
        dxh_fus[idx].free();
        dxh_alone[idx].free();
    };

    var dx_ref = try t.alloc(rows * wide * 2);
    defer dx_ref.free();
    var dz_ref = try t.alloc(rows * n_down * 4);
    defer dz_ref.free();
    var dact_ref = try t.alloc(rows * low * 2);
    defer dact_ref.free();
    var dinj_ref = try t.alloc(rows * streams * 2);
    defer dinj_ref.free();
    var dg_ref = try t.alloc(rows * wide * 4);
    defer dg_ref.free();
    var dmix_ref = try t.alloc(rows * hidden * 2);
    defer dmix_ref.free();

    // Loader reference: fn_hc_norm + tf_exl3_plain(down) + fn_hc_gates + tf_exl3_plain(up) + fn_hc_mix + rotInGroup.
    try t.on.fn_hc_norm(ptr(dh_ref), ptr(dbr), ptr(dpinj), ptr(dh_ref), ptr(dx_ref), ptrCF(dsc), 2, rows, streams, hidden, 1e-6, t.stream.handle);
    try exl3.plain(&t.on, at(dx_ref), 2, at(dwd), at(dz_ref), 0, rows, n_down, wide, t.stream.handle);
    try t.on.fn_hc_gates(ptrCF(dz_ref), ptr(dact_ref), ptr(dinj_ref), 2, rows, low, streams, t.stream.handle);
    try exl3.plain(&t.on, at(dact_ref), 2, at(dwu), at(dg_ref), 0, rows, wide, low, t.stream.handle);
    try t.on.fn_hc_mix(ptrCF(dg_ref), ptr(dx_ref), ptr(dmix_ref), 2, rows, streams, hidden, t.stream.handle);
    if (suh_names.len > 0) {
        try pre.rotInGroup(&t.on, .{ .x = at(dmix_ref), .x_kind = 2, .suh = suh_ptrs, .xh = xh_ref_ptrs, .count = @intCast(suh_names.len), .m = rows, .k = hidden, .m0 = 0 }, rows, t.stream.handle);
    }

    // Lane I fused path: hcBranchSq + hcDownGates(f16) + hcUpMixRot(f16)
    var dpart = try t.alloc(rows * streams * nb_h * 4);
    defer dpart.free();
    var drinv = try t.alloc(rows * streams * 4);
    defer drinv.free();
    var dact_fus = try t.alloc(rows * low * 2);
    defer dact_fus.free();
    var dinj_fus = try t.alloc(rows * streams * 2);
    defer dinj_fus.free();
    var dmix_fus = try t.alloc(rows * hidden * 2);
    defer dmix_fus.free();
    var dmix_alone = try t.alloc(hidden * 2);
    defer dmix_alone.free();

    try fus.hcBranchSq(&t.on, .{ .h = at(dh_fus), .branch = at(dbr), .inject = at(dpinj), .part_sq = at(dpart), .kind = 2, .m = rows, .d = hidden, .streams = streams, .m0 = 0 }, rows, t.stream.handle);
    const dn: fus.HcDownArgs = .{
        .h = at(dh_fus),
        .part_sq = at(dpart),
        .scale = at(dsc),
        .rinv_out = at(drinv),
        .w = at(dwd),
        .act = at(dact_fus),
        .inject = at(dinj_fus),
        .kind = 2,
        .m = rows,
        .streams = streams,
        .hidden = hidden,
        .low = low,
        .nb_h = nb_h,
        .eps = 1e-6,
        .m0 = 0,
        .m_count = rows,
    };
    const up: fus.HcUpMixRotArgs = .{
        .act = at(dact_fus),
        .w_up = at(dwu),
        .h = at(dh_fus),
        .rinv = at(drinv),
        .scale = at(dsc),
        .mixed_out = if (want_mixed) at(dmix_fus) else 0,
        .suh = suh_ptrs,
        .xh = xh_fus_ptrs,
        .rot_count = @intCast(suh_names.len),
        .kind = 2,
        .m = rows,
        .streams = streams,
        .hidden = hidden,
        .low = low,
        .m0 = 0,
        .m_count = rows,
    };
    try fus.hcDownGates(&t.on, 1, dn, t.stream.handle);
    try fus.hcUpMixRot(&t.on, 1, up, t.stream.handle);

    // --alone == --serial check on row 197
    const probe: usize = 197;
    var dn_a = dn;
    dn_a.h = at(dh_fus) + probe * wide * 2;
    dn_a.part_sq = at(dpart) + probe * streams * nb_h * 4;
    dn_a.rinv_out = at(drinv) + probe * streams * 4;
    dn_a.act = at(dact_fus) + probe * low * 2;
    dn_a.inject = at(dinj_fus) + probe * streams * 2;
    dn_a.m = 1;
    dn_a.m_count = 1;
    var up_a = up;
    up_a.act = dn_a.act;
    up_a.h = dn_a.h;
    up_a.rinv = dn_a.rinv_out;
    up_a.mixed_out = if (want_mixed) at(dmix_alone) else 0;
    up_a.xh = xh_alone_ptrs;
    up_a.m = 1;
    up_a.m_count = 1;
    try fus.hcDownGates(&t.on, 1, dn_a, t.stream.handle);
    try fus.hcUpMixRot(&t.on, 1, up_a, t.stream.handle);
    try t.stream.synchronize();

    const h_w = try rig.download(u16, dh_ref);
    defer gpa.free(h_w);
    const h_g = try rig.download(u16, dh_fus);
    defer gpa.free(h_g);
    try std.testing.expectEqualSlices(u16, h_w, h_g);

    const inj_w = try rig.download(u16, dinj_ref);
    defer gpa.free(inj_w);
    const inj_g = try rig.download(u16, dinj_fus);
    defer gpa.free(inj_g);
    const is = bf16Stats(inj_w, inj_g);

    var ms: DiffStats = .{ .max_abs = 0, .mean_abs = 0, .rel_l2 = 0, .max_ulp = 0, .exact_pct = 100 };
    if (want_mixed) {
        const mw = try rig.download(u16, dmix_ref);
        defer gpa.free(mw);
        const mg = try rig.download(u16, dmix_fus);
        defer gpa.free(mg);
        const ma = try rig.download(u16, dmix_alone);
        defer gpa.free(ma);
        try std.testing.expectEqualSlices(u16, mg[probe * hidden ..][0..hidden], ma);
        ms = bf16Stats(mw, mg);
    }
    var xs: DiffStats = .{ .max_abs = 0, .mean_abs = 0, .rel_l2 = 0, .max_ulp = 0, .exact_pct = 100 };
    if (suh_names.len > 0) {
        const xw = try rig.download(u16, dxh_ref[0]);
        defer gpa.free(xw);
        const xg = try rig.download(u16, dxh_fus[0]);
        defer gpa.free(xg);
        const xa = try rig.download(u16, dxh_alone[0]);
        defer gpa.free(xa);
        try std.testing.expectEqualSlices(u16, xg[probe * hidden ..][0..hidden], xa);
        xs = f16Stats(xw, xg);
    }

    // Also evaluate opt-in INT8 HC path on the exact same real weights (including high-scale hc_norm).
    var sc_min: f32 = scale[0];
    var sc_max: f32 = scale[0];
    for (scale) |v| {
        sc_min = @min(sc_min, v);
        sc_max = @max(sc_max, v);
    }
    var dwd_q = try t.alloc(n_down * wide);
    defer dwd_q.free();
    var dwd_sc = try t.alloc(n_down * (wide / 128) * 4);
    defer dwd_sc.free();
    var dwu_q = try t.alloc(wide * low);
    defer dwu_q.free();
    var dwu_sc = try t.alloc(wide * (low / 128) * 4);
    defer dwu_sc.free();
    var dact_q = try t.alloc(rows * low);
    defer dact_q.free();
    var dact_sc = try t.alloc(rows * (low / 128) * 4);
    defer dact_sc.free();
    var dinj_i8 = try t.alloc(rows * streams * 2);
    defer dinj_i8.free();
    var dmix_i8 = try t.alloc(rows * hidden * 2);
    defer dmix_i8.free();
    var dxh_i8: [4]DeviceBuffer = undefined;
    var xh_i8_ptrs: [4]u64 = @splat(0);
    for (0..suh_names.len) |idx| {
        dxh_i8[idx] = try t.alloc(rows * hidden * 2);
        xh_i8_ptrs[idx] = at(dxh_i8[idx]);
    }
    defer for (0..suh_names.len) |idx| dxh_i8[idx].free();

    try fus.hcQuantRowsI8(&t.on, .{ .src = at(dwd), .dst_q = at(dwd_q), .dst_sc = at(dwd_sc), .kind = 1, .rows = n_down, .k = wide }, t.stream.handle);
    try fus.hcQuantRowsI8(&t.on, .{ .src = at(dwu), .dst_q = at(dwu_q), .dst_sc = at(dwu_sc), .kind = 1, .rows = wide, .k = low }, t.stream.handle);
    try fus.hcDownGatesI8(&t.on, .auto, .{
        .h = at(dh_fus),
        .part_sq = at(dpart),
        .scale = at(dsc),
        .rinv_out = at(drinv),
        .w_q = at(dwd_q),
        .w_sc = at(dwd_sc),
        .w_raw = 0,
        .act = 0,
        .act_q = at(dact_q),
        .act_sc = at(dact_sc),
        .inject = at(dinj_i8),
        .z_out = 0,
        .kind = 2,
        .w_kind = 1,
        .m = rows,
        .streams = streams,
        .hidden = hidden,
        .low = low,
        .nb_h = nb_h,
        .eps = 1e-6,
        .m0 = 0,
        .m_count = rows,
    }, t.stream.handle);
    try fus.hcUpMixRotI8(&t.on, .{
        .act = 0,
        .act_q = at(dact_q),
        .act_sc = at(dact_sc),
        .w_up_q = at(dwu_q),
        .w_up_sc = at(dwu_sc),
        .h = at(dh_fus),
        .rinv = at(drinv),
        .scale = at(dsc),
        .mixed_out = if (want_mixed) at(dmix_i8) else 0,
        .g_out = 0,
        .suh = suh_ptrs,
        .xh = xh_i8_ptrs,
        .rot_count = @intCast(suh_names.len),
        .kind = 2,
        .m = rows,
        .streams = streams,
        .hidden = hidden,
        .low = low,
        .m0 = 0,
        .m_count = rows,
    }, t.stream.handle);
    try t.stream.synchronize();

    const inj_i8 = try rig.download(u16, dinj_i8);
    defer gpa.free(inj_i8);
    const is8 = bf16Stats(inj_w, inj_i8);
    var ms8: DiffStats = .{ .max_abs = 0, .mean_abs = 0, .rel_l2 = 0, .max_ulp = 0, .exact_pct = 100 };
    if (want_mixed) {
        const mw = try rig.download(u16, dmix_ref);
        defer gpa.free(mw);
        const m8 = try rig.download(u16, dmix_i8);
        defer gpa.free(m8);
        ms8 = bf16Stats(mw, m8);
    }
    var xs8: DiffStats = .{ .max_abs = 0, .mean_abs = 0, .rel_l2 = 0, .max_ulp = 0, .exact_pct = 100 };
    if (suh_names.len > 0) {
        const xw = try rig.download(u16, dxh_ref[0]);
        defer gpa.free(xw);
        const x8 = try rig.download(u16, dxh_i8[0]);
        defer gpa.free(x8);
        xs8 = f16Stats(xw, x8);
    }

    std.debug.print(
        "REAL-WEIGHT HC [{s:<11}] hc_norm=[{d:.2},{d:.2}] h=EXACT | FP16 inj: max={d:.5} ulp={d} ex={d:.1}% | mix: max={d:.5} ulp={d} ex={d:.1}% | xh0: max={d:.5} ulp={d} ex={d:.1}%\n",
        .{ label, sc_min, sc_max, is.max_abs, is.max_ulp, is.exact_pct, ms.max_abs, ms.max_ulp, ms.exact_pct, xs.max_abs, xs.max_ulp, xs.exact_pct },
    );
    std.debug.print(
        "  INT8 vs FP16 [{s:<11}] inj: rel_l2={d:.5} max={d:.5} | mix: rel_l2={d:.5} max={d:.5} | xh0: rel_l2={d:.5} max={d:.5}\n",
        .{ label, is8.rel_l2, is8.max_abs, ms8.rel_l2, ms8.max_abs, xs8.rel_l2, xs8.max_abs },
    );
    try std.testing.expect(is.max_abs < 2e-2 and ms.max_abs < 2e-2 and xs.max_abs < 5e-2);
    try std.testing.expect(is8.rel_l2 < 2e-2 and ms8.rel_l2 < 2e-2 and xs8.rel_l2 < 2e-2);
}

test "exl3 fused HC matches tf_exl3_plain on real Qwen4-35B-A3B-EXL3 weights" {
    const dir_ptr = std.c.getenv("TF_EXL3_MODEL_DIR") orelse return;
    const dir = std.mem.span(dir_ptr);
    const t = try Rig.open(1 << 20);
    defer t.close();
    var ck = try core.checkpoint.Checkpoint.openModelPrefixes(gpa, std.testing.io, dir, &.{
        "model.language_model.layers.0.",
        "model.language_model.layers.3.",
        "model.language_model.layers.11.",
        "model.language_model.layers.34.",
        "model.language_model.layers.39.",
    });
    defer ck.close();
    var rng: rig.Rng = .{ .state = 0x9E41 };
    try verifyRealHcSite(t, &ck, &rng, "L0 GDN ahc", "model.language_model.layers.0.attn_hyper_connection", &.{
        "model.language_model.layers.0.linear_attn.in_proj_qkv.suh",
        "model.language_model.layers.0.linear_attn.in_proj_z.suh",
    }, true);
    try verifyRealHcSite(t, &ck, &rng, "L3 QSA ahc", "model.language_model.layers.3.attn_hyper_connection", &.{
        "model.language_model.layers.3.self_attn.q_proj.suh",
        "model.language_model.layers.3.self_attn.k_proj.suh",
        "model.language_model.layers.3.self_attn.v_proj.suh",
        "model.language_model.layers.3.self_attn.indexer.index_qk_proj.suh",
    }, false);
    try verifyRealHcSite(t, &ck, &rng, "L11 QSA ahc", "model.language_model.layers.11.attn_hyper_connection", &.{
        "model.language_model.layers.11.self_attn.q_proj.suh",
        "model.language_model.layers.11.self_attn.k_proj.suh",
        "model.language_model.layers.11.self_attn.v_proj.suh",
        "model.language_model.layers.11.self_attn.indexer.index_qk_proj.suh",
    }, false);
    try verifyRealHcSite(t, &ck, &rng, "L34 GDN ahc", "model.language_model.layers.34.attn_hyper_connection", &.{
        "model.language_model.layers.34.linear_attn.in_proj_qkv.suh",
        "model.language_model.layers.34.linear_attn.in_proj_z.suh",
    }, true);
    try verifyRealHcSite(t, &ck, &rng, "L0 MoE mhc", "model.language_model.layers.0.mlp_hyper_connection", &.{}, true);
    try verifyRealHcSite(t, &ck, &rng, "L39 MoE mhc", "model.language_model.layers.39.mlp_hyper_connection", &.{}, true);
}
