//! EXL3-INT8 (mul24 = 0x00DCD12D) dense trellis projections (prefill i8a8/FP16 WMMA and low-M decode).
const t = @import("types.zig");
const quant = @import("core").quant;
const launch = @import("../launches/exl3.zig");
const pre = @import("../launches/exl3_prefill.zig");
const w4a8 = @import("../launches/exl3_w4a8.zig");
const m24 = @import("../launches/exl3_mul24.zig");
const Ops = @import("ops.zig").Ops;
const Error = t.Error;
const Tensor = t.Tensor;
const Projection = quant.Projection;
const Matrix = quant.exl3.Matrix;

const prefill_wmma_min_rows: usize = 16;

pub fn project(o: Ops, x: Tensor, proj: Projection, h: Matrix, m: usize, f32_out: bool) Error!Tensor {
    const k: usize = proj.k;
    const n: usize = proj.n;
    const kind: t.Kind = if (f32_out or x.kind != .bf16) .f32 else .bf16;
    const out: Tensor = .{ .ptr = try o.arena.take(m * n * kind.size()), .kind = kind };
    const tr = launch.stored(h.trellis, h.halves, n);
    if (m >= prefill_wmma_min_rows and o.prefill and !o.window) {
        const mark = o.arena.mark();
        defer o.arena.release(mark);
        if (o.dense_int8 and o.l.exl3_adapter.denseInt8() and n <= 65536) {
            const xq = try o.arena.take(m * k);
            const xsc = try o.arena.of(f32, m);
            const xsm = try o.arena.of(f32, m);
            _ = try w4a8.rotInGroupSubMs(o.l, .{
                .x = x.ptr,
                .x_kind = @backingInt(x.kind),
                .suh = .{ h.suh, 0, 0, 0 },
                .xq = .{ xq, 0, 0, 0 },
                .x_scale = .{ xsc, 0, 0, 0 },
                .x_sum = .{ xsm, 0, 0, 0 },
                .count = 1,
                .m = @intCast(m),
                .k = @intCast(k),
                .m0 = 0,
            }, o.stream);
            try m24.denseI8SubMs(o.l, h.halves, .{
                .mat = .{
                    .xq = xq,
                    .x_scale = xsc,
                    .x_sum = xsm,
                    .t = tr.words,
                    .stride_k = @intCast(tr.stride_k),
                    .stride_nb = @intCast(tr.stride_nb),
                    .svh = h.svh,
                    .y = out.ptr,
                    .y_kind = @backingInt(kind),
                    .n = @intCast(n),
                },
                .m = @intCast(m),
                .k = @intCast(k),
                .m0 = 0,
                .m_count = @intCast(m),
                .nb0 = 0,
            }, o.stream);
        } else {
            const xh = try o.arena.take(m * k * 2);
            try pre.rotInGroup(o.l, .{
                .x = x.ptr,
                .x_kind = @backingInt(x.kind),
                .suh = .{ h.suh, 0, 0, 0 },
                .xh = .{ xh, 0, 0, 0 },
                .count = 1,
                .m = @intCast(m),
                .k = @intCast(k),
                .m0 = 0,
            }, m, o.stream);
            try m24.denseF16SubMs(o.l, h.halves, .{
                .xh = xh,
                .t = tr.words,
                .stride_k = @intCast(tr.stride_k),
                .stride_nb = @intCast(tr.stride_nb),
                .svh = h.svh,
                .y = out.ptr,
                .y_kind = @backingInt(kind),
                .m = @intCast(m),
                .k = @intCast(k),
                .n = @intCast(n),
                .m0 = 0,
                .m_count = @intCast(m),
                .nb0 = 0,
            }, o.stream);
        }
    } else {
        const nb = n / 128;
        const sk = if (o.l.exl3.flags != 0) m24.splitK(k, nb) else 1;
        const use_i8 = o.dense_int8 and o.l.exl3_adapter.denseInt8() and n <= 65536;
        var r0: usize = 0;
        while (r0 < m) : (r0 += 16) {
            const rows = @min(16, m - r0);
            const mark = o.arena.mark();
            defer o.arena.release(mark);
            const z: u64 = if (sk > 1) try o.arena.take(sk * rows * nb * 128 * 4) else 0;
            const args: m24.MmArgs = .{
                .x = x.ptr + r0 * k * x.kind.size(),
                .suh = h.suh,
                .t = tr.words,
                .stride_k = @intCast(tr.stride_k),
                .stride_nb = @intCast(tr.stride_nb),
                .svh = h.svh,
                .y = out.ptr + r0 * n * kind.size(),
                .z = z,
                .flags = o.l.exl3.flags,
                .n = @intCast(n),
                .x_kind = @backingInt(x.kind),
                .y_kind = @backingInt(kind),
                .m = @intCast(rows),
                .k = @intCast(k),
                .sk = @intCast(sk),
                .rot = 1,
            };
            if (use_i8) try m24.decI8(o.l, h.halves, args, o.stream) else try m24.mm16F16(o.l, h.halves, args, o.stream);
        }
    }
    if (f32_out or kind == x.kind or x.kind == .f32) return out;
    const narrow: Tensor = .{ .ptr = try o.arena.take(m * n * 2), .kind = x.kind };
    try o.cast(out, narrow, m * n);
    return narrow;
}

pub fn projectRotated(o: Ops, xh: u64, x_kind: t.Kind, proj: Projection, h: Matrix, m: usize, f32_out: bool) Error!Tensor {
    const k: usize = proj.k;
    const n: usize = proj.n;
    const kind: t.Kind = if (f32_out or x_kind != .bf16) .f32 else .bf16;
    const out: Tensor = .{ .ptr = try o.arena.take(m * n * kind.size()), .kind = kind };
    const tr = launch.stored(h.trellis, h.halves, n);
    if (m >= prefill_wmma_min_rows and o.prefill and !o.window) {
        try m24.denseF16SubMs(o.l, h.halves, .{
            .xh = xh,
            .t = tr.words,
            .stride_k = @intCast(tr.stride_k),
            .stride_nb = @intCast(tr.stride_nb),
            .svh = h.svh,
            .y = out.ptr,
            .y_kind = @backingInt(kind),
            .m = @intCast(m),
            .k = @intCast(k),
            .n = @intCast(n),
            .m0 = 0,
            .m_count = @intCast(m),
            .nb0 = 0,
        }, o.stream);
    } else {
        const nb = n / 128;
        const sk = if (o.l.exl3.flags != 0) m24.splitK(k, nb) else 1;
        var r0: usize = 0;
        while (r0 < m) : (r0 += 16) {
            const rows = @min(16, m - r0);
            const mark = o.arena.mark();
            defer o.arena.release(mark);
            const z: u64 = if (sk > 1) try o.arena.take(sk * rows * nb * 128 * 4) else 0;
            try m24.mm16F16(o.l, h.halves, .{
                .x = xh + r0 * k * 2,
                .suh = h.suh,
                .t = tr.words,
                .stride_k = @intCast(tr.stride_k),
                .stride_nb = @intCast(tr.stride_nb),
                .svh = h.svh,
                .y = out.ptr + r0 * n * kind.size(),
                .z = z,
                .flags = o.l.exl3.flags,
                .n = @intCast(n),
                .x_kind = 1,
                .y_kind = @backingInt(kind),
                .m = @intCast(rows),
                .k = @intCast(k),
                .sk = @intCast(sk),
                .rot = 0,
            }, o.stream);
        }
    }
    if (f32_out or kind == x_kind or x_kind == .f32) return out;
    const narrow: Tensor = .{ .ptr = try o.arena.take(m * n * 2), .kind = x_kind };
    try o.cast(out, narrow, m * n);
    return narrow;
}

/// Grouped small-M (1..16) mul24 dense projections sharing `x` (i8a8 for uniform GDN, exact FP16 for QSA).
pub fn projectGroup(o: Ops, x: Tensor, ps: []const Projection, m: usize, outs: []Tensor) Error!bool {
    if (!o.fused() or !o.l.dense.wmma12 or ps.len < 2 or ps.len > m24.max_group or outs.len < ps.len) return false;
    if (o.prefill and !o.window and m >= prefill_wmma_min_rows) {
        if (x.kind != .bf16) return false;
        const h0 = ps[0].exl3 orelse return false;
        if (!h0.mul24) return false;
        const k: usize = ps[0].k;
        if (k == 0 or k % 128 != 0) return false;
        for (ps) |pr| {
            const h = pr.exl3 orelse return false;
            if (!h.mul24 or h.experts != 1 or pr.partial or pr.k != k or pr.n == 0 or pr.n % 128 != 0 or pr.n > 65536) return false;
            if (m24.widthIdx(h.halves) == null) return false;
        }
        var suhs: [4]u64 = @splat(0);
        for (ps, 0..) |pr, idx| {
            suhs[idx] = pr.exl3.?.suh;
            outs[idx] = .{ .ptr = try o.arena.take(m * pr.n * 2), .kind = .bf16 };
        }
        const mark = o.arena.mark();
        defer o.arena.release(mark);
        if (o.dense_int8 and o.l.exl3_adapter.denseInt8()) {
            var xqs: [4]u64 = @splat(0);
            var xscs: [4]u64 = @splat(0);
            var xsms: [4]u64 = @splat(0);
            for (0..ps.len) |idx| {
                xqs[idx] = try o.arena.take(m * k);
                xscs[idx] = try o.arena.of(f32, m);
                xsms[idx] = try o.arena.of(f32, m);
            }
            _ = try w4a8.rotInGroupSubMs(o.l, .{
                .x = x.ptr,
                .x_kind = @backingInt(x.kind),
                .suh = suhs,
                .xq = xqs,
                .x_scale = xscs,
                .x_sum = xsms,
                .count = @intCast(ps.len),
                .m = @intCast(m),
                .k = @intCast(k),
                .m0 = 0,
            }, o.stream);
            for (ps, 0..) |pr, idx| {
                const h = pr.exl3.?;
                const tr = launch.stored(h.trellis, h.halves, pr.n);
                try m24.denseI8SubMs(o.l, h.halves, .{
                    .mat = .{ .xq = xqs[idx], .x_scale = xscs[idx], .x_sum = xsms[idx], .t = tr.words, .stride_k = @intCast(tr.stride_k), .stride_nb = @intCast(tr.stride_nb), .svh = h.svh, .y = outs[idx].ptr, .y_kind = 2, .n = @intCast(pr.n) },
                    .m = @intCast(m),
                    .k = @intCast(k),
                    .m0 = 0,
                    .m_count = @intCast(m),
                    .nb0 = 0,
                }, o.stream);
            }
        } else {
            var xhs: [4]u64 = @splat(0);
            for (0..ps.len) |idx| xhs[idx] = try o.arena.take(m * k * 2);
            try pre.rotInGroup(o.l, .{
                .x = x.ptr,
                .x_kind = @backingInt(x.kind),
                .suh = suhs,
                .xh = xhs,
                .count = @intCast(ps.len),
                .m = @intCast(m),
                .k = @intCast(k),
                .m0 = 0,
            }, m, o.stream);
            for (ps, 0..) |pr, idx| {
                const h = pr.exl3.?;
                const tr = launch.stored(h.trellis, h.halves, pr.n);
                try m24.denseF16SubMs(o.l, h.halves, .{
                    .xh = xhs[idx],
                    .t = tr.words,
                    .stride_k = @intCast(tr.stride_k),
                    .stride_nb = @intCast(tr.stride_nb),
                    .svh = h.svh,
                    .y = outs[idx].ptr,
                    .y_kind = 2,
                    .m = @intCast(m),
                    .k = @intCast(k),
                    .n = @intCast(pr.n),
                    .m0 = 0,
                    .m_count = @intCast(m),
                    .nb0 = 0,
                }, o.stream);
            }
        }
        return true;
    }
    if (m == 0 or m > 16 or x.kind != .bf16) return false;
    const h0 = ps[0].exl3 orelse return false;
    if (!h0.mul24) return false;
    const k: usize = ps[0].k;
    if (k == 0 or k % 128 != 0) return false;
    var total_nb: usize = 0;
    var uniform_k2 = true;
    for (ps) |pr| {
        const h = pr.exl3 orelse return false;
        if (!h.mul24 or h.experts != 1 or pr.partial or pr.k != k or pr.n == 0 or pr.n % 128 != 0 or pr.n > 65536)
            return false;
        if (m24.widthIdx(h.halves) == null) return false;
        if (h.halves != h0.halves) uniform_k2 = false;
        total_nb += pr.n / 128;
    }
    if (total_nb == 0 or total_nb > launch.Fns.flags_cap) return false;
    const use_i8 = o.dense_int8 and o.l.exl3_adapter.denseInt8() and uniform_k2;
    const sk = if (o.l.exl3.flags != 0) m24.splitK(k, total_nb) else 1;
    const z: u64 = if (sk > 1) try o.arena.take(sk * m * total_nb * 128 * 4) else 0;
    var mats: [m24.max_group]m24.GroupMat = @splat(.{});
    var nb_off: usize = 0;
    for (ps, 0..) |pr, idx| {
        const h = pr.exl3.?;
        const tr = launch.stored(h.trellis, h.halves, pr.n);
        const out: Tensor = .{ .ptr = try o.arena.take(m * pr.n * 2), .kind = .bf16 };
        outs[idx] = out;
        mats[idx] = .{
            .suh = h.suh,
            .t = tr.words,
            .stride_k = @intCast(tr.stride_k),
            .stride_nb = @intCast(tr.stride_nb),
            .svh = h.svh,
            .y = out.ptr,
            .n = @intCast(pr.n),
            .nb_off = @intCast(nb_off),
            .k2 = @intCast(h.halves),
        };
        nb_off += pr.n / 128;
    }
    const args: m24.GroupArgs = .{
        .x = x.ptr,
        .mats = mats,
        .z = z,
        .flags = o.l.exl3.flags,
        .count = @intCast(ps.len),
        .x_kind = @backingInt(x.kind),
        .y_kind = @backingInt(t.Kind.bf16),
        .m = @intCast(m),
        .k = @intCast(k),
        .sk = @intCast(sk),
    };
    if (use_i8) try m24.decI8Group(o.l, h0.halves, args, total_nb, o.stream) else try m24.mm16F16Group(o.l, args, total_nb, o.stream);
    return true;
}

/// Fused M=1..16 GDN gnorm_out + rot_in + i8a8 WMMA mul24 out_proj; returns null when ineligible.
pub fn denseGnormOut(
    o: Ops,
    y_gdn: u64,
    norm_w: u64,
    z_gate: Tensor,
    eps: f32,
    gate: @import("norms.zig").Gate,
    proj: Projection,
    rows: usize,
) Error!?Tensor {
    const h = proj.exl3 orelse return null;
    if (!h.mul24 or !o.fused() or !o.l.dense.wmma12 or !o.dense_int8 or !o.l.exl3_adapter.denseInt8()) return null;
    if (rows == 0 or rows > 16 or proj.partial or h.experts != 1 or z_gate.kind == .f32 or proj.n > 65536) return null;
    if (m24.widthIdx(h.halves) == null or proj.k == 0 or proj.k % 128 != 0 or proj.n == 0 or proj.n % 128 != 0) return null;
    const nb = proj.n / 128;
    const sk = if (o.l.exl3.flags != 0) m24.splitK(proj.k, nb) else 1;
    const kind: t.Kind = if (z_gate.kind != .bf16) .f32 else .bf16;
    const out: Tensor = .{ .ptr = try o.arena.take(rows * proj.n * kind.size()), .kind = kind };
    const mark = o.arena.mark();
    defer o.arena.release(mark);
    const z: u64 = if (sk > 1) try o.arena.take(sk * rows * nb * 128 * 4) else 0;
    const tr = launch.stored(h.trellis, h.halves, proj.n);
    try m24.decI8Gnorm(o.l, h.halves, .{
        .gnorm_y = y_gdn,
        .gnorm_w = norm_w,
        .gnorm_z = z_gate.ptr,
        .suh = h.suh,
        .t = tr.words,
        .stride_k = @intCast(tr.stride_k),
        .stride_nb = @intCast(tr.stride_nb),
        .svh = h.svh,
        .y = out.ptr,
        .z = z,
        .flags = o.l.exl3.flags,
        .x_kind = @backingInt(z_gate.kind),
        .y_kind = @backingInt(kind),
        .gnorm_sig = @intFromBool(gate == .sigmoid),
        .gnorm_eps = eps,
        .m = @intCast(rows),
        .k = @intCast(proj.k),
        .n = @intCast(proj.n),
        .sk = @intCast(sk),
    }, o.stream);
    if (kind == z_gate.kind) return out;
    const narrow: Tensor = .{ .ptr = try o.arena.take(rows * proj.n * 2), .kind = z_gate.kind };
    try o.cast(out, narrow, rows * proj.n);
    return narrow;
}

/// Fused small-M mul24 i8a8 GDN qkv+z + conv + Q/K norm + a/b + plan1(_f16); returns z or null if ineligible.
pub fn projectGroupGdn(
    o: Ops,
    x: Tensor,
    qkv: Projection,
    z_proj: Projection,
    spec: @import("exl3_decode.zig").GdnSpec,
) Error!?Tensor {
    if (!o.fused() or !o.l.dense.wmma12 or !o.dense_int8 or !o.l.exl3_adapter.denseInt8() or o.l.exl3.flags == 0) return null;
    if (spec.rows != 1 or spec.rows != spec.slots) return null;
    if (x.kind == .f32 or x.ptr % 16 != 0) return null;
    const hq = qkv.exl3 orelse return null;
    const hz = z_proj.exl3 orelse return null;
    if (!hq.mul24 or !hz.mul24 or qkv.partial or z_proj.partial or hq.experts != 1 or hz.experts != 1) return null;
    if (hq.halves != hz.halves or qkv.k != z_proj.k or m24.widthIdx(hq.halves) == null) return null;
    const k = qkv.k;
    if (k == 0 or k % 128 != 0) return null;
    const kh = spec.key_heads;
    const vh = spec.value_heads;
    if (kh == 0 or vh == 0 or vh > 128 or vh % kh != 0 or vh / kh > 8) return null;
    if (spec.kernel < 1 or spec.kernel > 8) return null;
    const ch = (2 * kh + vh) * 128;
    const vw = vh * 128;
    if (qkv.n != ch or z_proj.n != vw or ch > 65536 or vw > 65536) return null;
    const nb0 = ch / 128;
    const nb_total = nb0 + vw / 128;
    if (nb_total + 2 * spec.rows * vh > launch.Fns.flags_cap) return null;
    const sk = m24.splitK(k, nb_total);
    const tr_q = launch.stored(hq.trellis, hq.halves, qkv.n);
    const tr_z = launch.stored(hz.trellis, hz.halves, z_proj.n);
    const z_out: Tensor = .{ .ptr = try o.arena.take(spec.rows * vw * x.kind.size()), .kind = x.kind };
    const z_sk: u64 = if (sk > 1) try o.arena.take(sk * spec.rows * nb_total * 128 * 4) else 0;
    const qkv_norm = try o.arena.take(spec.rows * ch * 4);
    const gb_buf = try o.arena.take(spec.rows * vh * 2 * 4);
    try m24.decI8Gdn(o.l, hq.halves, spec.f16_state, .{
        .x = x.ptr,
        .suh = .{ hq.suh, hz.suh },
        .t = .{ tr_q.words, tr_z.words },
        .stride_k = .{ @intCast(tr_q.stride_k), @intCast(tr_z.stride_k) },
        .stride_nb = .{ @intCast(tr_q.stride_nb), @intCast(tr_z.stride_nb) },
        .svh = .{ hq.svh, hz.svh },
        .y_z = z_out.ptr,
        .z_sk = z_sk,
        .flags = o.l.exl3.flags,
        .conv_weight = spec.conv_weight,
        .qw = spec.qw,
        .kw_w = spec.kw_w,
        .wa = spec.wa,
        .wb = spec.wb,
        .a_log = spec.a_log,
        .dt_bias = spec.dt_bias,
        .qkv_norm = qkv_norm,
        .gb_buf = gb_buf,
        .y_gdn = spec.y_gdn,
        .plan = spec.plan,
        .n = .{ @intCast(qkv.n), @intCast(z_proj.n) },
        .nb0 = @intCast(nb0),
        .nb_total = @intCast(nb_total),
        .x_kind = @backingInt(x.kind),
        .y_kind = @backingInt(x.kind),
        .m = @intCast(spec.rows),
        .k = @intCast(k),
        .sk = @intCast(sk),
        .layer = @intCast(spec.layer),
        .kernel = @intCast(spec.kernel),
        .key_heads = @intCast(kh),
        .value_heads = @intCast(vh),
        .qk_eps = spec.qk_eps,
    }, o.stream);
    return z_out;
}
