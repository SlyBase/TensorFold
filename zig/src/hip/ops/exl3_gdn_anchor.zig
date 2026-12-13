//! Fused 1-launch EXL3 (mm8/mm16 & mul24 i8) GDN layer: qkv + z + gdn_conv_anchor + optional gnorm_out_proj.

const std = @import("std");
const t = @import("types.zig");
const quant = @import("core").quant;
const Ops = @import("ops.zig").Ops;
const launch = @import("../launches/exl3.zig");
const m24 = @import("../launches/exl3_mul24.zig");
const anchor_l = @import("../launches/anchor.zig");
const exl3 = @import("exl3.zig");
const mul24 = @import("exl3_mul24.zig");

const Tensor = t.Tensor;
const Error = t.Error;
const Projection = quant.Projection;

pub const OutSpec = struct {
    proj: Projection,
    norm_w: u64,
    eps: f32,
    sig: bool,
};

pub const Result = struct {
    z: Tensor,
    out: ?Tensor,
};

/// Launches fused `qkv + z + gdn_conv_anchor [+ gnorm_out_proj]` in one 192-WG dispatch.
pub fn projectGroupGdnAnchor(
    o: Ops,
    x: Tensor,
    qkv: Projection,
    z_proj: Projection,
    gca: anchor_l.GdnConvAnchorArgs,
    out_spec: OutSpec,
    rows: usize,
) Error!?Result {
    if (!o.fused() or !o.l.dense.wmma12 or o.l.exl3.flags == 0) return null;
    if (rows < 2 or rows > 16 or gca.slots != 1 or gca.dv != 128) return null;
    if (x.kind != .bf16 or x.ptr % 16 != 0) return null;
    const hq = qkv.exl3 orelse return null;
    const hz = z_proj.exl3 orelse return null;
    if (hq.mul24 != hz.mul24 or qkv.partial or z_proj.partial) return null;
    if (hq.experts != 1 or hz.experts != 1 or hq.halves != hz.halves or qkv.k != z_proj.k) return null;
    const k = qkv.k;
    if (k == 0 or k % 128 != 0 or qkv.n == 0 or qkv.n % 128 != 0 or z_proj.n == 0 or z_proj.n % 128 != 0) return null;
    if (qkv.n != @as(usize, @intCast(gca.channels))) return null;
    if (z_proj.n != @as(usize, @intCast(gca.value_heads * gca.dv))) return null;
    const nb0 = qkv.n / 128;
    const nb1 = z_proj.n / 128;
    const nb_tot = nb0 + nb1;
    const gdn_wgs: usize = @as(usize, @intCast(gca.value_heads)) * 4;
    const kh_u: usize = @intCast(gca.key_heads);
    const out_proj = out_spec.proj;
    const m8 = rows <= 8;

    if (hq.mul24) {
        if (!o.dense_int8 or !o.l.exl3_adapter.denseInt8() or m24.widthIdx(hq.halves) == null) return null;
        const sk = m24.splitK(k, nb_tot);
        if (sk < 2 or nb0 * sk != gdn_wgs) return null;
        const tr_q = mul24.storedM24(hq, k, qkv.n);
        const tr_z = mul24.storedM24(hz, k, z_proj.n);
        const qkv_buf = try o.arena.take(rows * qkv.n * x.kind.size());
        const z_out: Tensor = .{ .ptr = try o.arena.take(rows * z_proj.n * x.kind.size()), .kind = x.kind };
        const z_sk = try o.arena.take(sk * rows * nb_tot * 128 * 4);
        const z_sk_off = z_sk + nb0 * sk * rows * 128 * 4;
        var ga = gca;
        ga.x = qkv_buf;
        ga.kind = @backingInt(x.kind);

        var m24_out_res: ?Tensor = null;
        var m24_out_arg: m24.M24GdnOutArgs = .{};
        if (if (m8) out_proj.exl3 else null) |ho| {
            const nb_o = out_proj.n / 128;
            const sk_o = m24.splitK(out_proj.k, nb_o);
            const flags_need = nb_tot + 2 + kh_u + 2 + nb_o + 2;
            if (ho.mul24 and !out_proj.partial and ho.experts == 1 and ho.halves == hq.halves and
                out_proj.k == z_proj.n and out_proj.n % 128 == 0 and sk_o > 1 and nb_o * sk_o == gdn_wgs and
                flags_need <= launch.Fns.flags_cap)
            {
                const tr_o = mul24.storedM24(ho, out_proj.k, out_proj.n);
                const y_out: Tensor = .{ .ptr = try o.arena.take(rows * out_proj.n * x.kind.size()), .kind = x.kind };
                const z_o = try o.arena.take(sk_o * rows * out_proj.n * 4);
                m24_out_res = y_out;
                m24_out_arg = .{
                    .gnorm_w = out_spec.norm_w,
                    .suh = ho.suh,
                    .t = tr_o.words,
                    .stride_k = @intCast(tr_o.stride_k),
                    .stride_nb = @intCast(tr_o.stride_nb),
                    .svh = ho.svh,
                    .y = y_out.ptr,
                    .z = z_o,
                    .gnorm_eps = out_spec.eps,
                    .gnorm_sig = @intFromBool(out_spec.sig),
                    .k = @intCast(out_proj.k),
                    .n = @intCast(out_proj.n),
                    .sk = @intCast(sk_o),
                };
            }
        }
        if (m24_out_res == null and nb_tot + 2 + kh_u > launch.Fns.flags_cap) return null;

        try m24.decI8GdnAnchor(o.l, hq.halves, m8, .{
            .qkv = .{
                .x = x.ptr,
                .suh = hq.suh,
                .t = tr_q.words,
                .stride_k = @intCast(tr_q.stride_k),
                .stride_nb = @intCast(tr_q.stride_nb),
                .svh = hq.svh,
                .y = qkv_buf,
                .z = z_sk,
                .flags = o.l.exl3.flags,
                .x_kind = @backingInt(x.kind),
                .y_kind = @backingInt(x.kind),
                .m = @intCast(rows),
                .k = @intCast(k),
                .n = @intCast(qkv.n),
                .sk = @intCast(sk),
                .rot = 1,
            },
            .z = .{
                .x = x.ptr,
                .suh = hz.suh,
                .t = tr_z.words,
                .stride_k = @intCast(tr_z.stride_k),
                .stride_nb = @intCast(tr_z.stride_nb),
                .svh = hz.svh,
                .y = z_out.ptr,
                .z = z_sk_off,
                .flags = o.l.exl3.flags + nb0 * 4,
                .x_kind = @backingInt(x.kind),
                .y_kind = @backingInt(x.kind),
                .m = @intCast(rows),
                .k = @intCast(k),
                .n = @intCast(z_proj.n),
                .sk = @intCast(sk),
                .rot = 1,
            },
            .gdn = ga,
            .out = m24_out_arg,
        }, o.stream);
        return .{ .z = z_out, .out = m24_out_res };
    }

    const mm = launch.mm16;
    if (std.mem.indexOfScalar(u32, &mm.widths, hq.halves) == null) return null;
    const sk = mm.splitK(k);
    if (sk < 2 or nb0 * sk != gdn_wgs) return null;
    const tr_q = exl3.storedMatrix(hq, k, qkv.n);
    const tr_z = exl3.storedMatrix(hz, k, z_proj.n);
    const qkv_buf = try o.arena.take(rows * qkv.n * x.kind.size());
    const z_out: Tensor = .{ .ptr = try o.arena.take(rows * z_proj.n * x.kind.size()), .kind = x.kind };
    const z_sk = try o.arena.take(sk * rows * nb_tot * 128 * 4);
    var ga = gca;
    ga.x = qkv_buf;
    ga.kind = @backingInt(x.kind);

    var out_res: ?Tensor = null;
    var out_arg: launch.m5.DenseGnormM16Args = std.mem.zeroes(launch.m5.DenseGnormM16Args);
    if (if (m8) out_proj.exl3 else null) |ho| {
        const nb_o = out_proj.n / 128;
        const sk_o = launch.splitK(nb_o, out_proj.k);
        const flags_need = nb_tot + 2 + kh_u + 2 + nb_o + 2;
        if (!ho.mul24 and !out_proj.partial and ho.experts == 1 and ho.halves == hq.halves and
            out_proj.k == z_proj.n and out_proj.n % 128 == 0 and sk_o > 1 and nb_o * sk_o == gdn_wgs and
            mm.sliceFits(out_proj.k, sk_o) and out_proj.k / sk_o <= mm.most_slice and flags_need <= launch.Fns.flags_cap)
        {
            const tr_o = exl3.storedMatrix(ho, out_proj.k, out_proj.n);
            const y_out: Tensor = .{ .ptr = try o.arena.take(rows * out_proj.n * x.kind.size()), .kind = x.kind };
            const z_o = try o.arena.take(sk_o * rows * out_proj.n * 4);
            out_res = y_out;
            out_arg = .{
                .gnorm_y = gca.y,
                .gnorm_w = out_spec.norm_w,
                .gnorm_z = z_out.ptr,
                .suh = ho.suh,
                .t = tr_o.words,
                .stride_k = @intCast(tr_o.stride_k),
                .stride_nb = @intCast(tr_o.stride_nb),
                .svh = ho.svh,
                .y = y_out.ptr,
                .z = z_o,
                .flags = o.l.exl3.flags,
                .x_kind = @backingInt(x.kind),
                .y_kind = @backingInt(x.kind),
                .gnorm_sig = @intFromBool(out_spec.sig),
                .gnorm_eps = out_spec.eps,
                .m = @intCast(rows),
                .k = @intCast(out_proj.k),
                .n = @intCast(out_proj.n),
                .sk = @intCast(sk_o),
            };
        }
    }
    if (out_res == null and nb_tot + 2 + kh_u > launch.Fns.flags_cap) return null;

    try mm.mmGdnAnchor(o.l, hq.halves, m8, .{
        .mm = .{
            .x = .{ x.ptr, x.ptr, 0, 0 },
            .suh = .{ hq.suh, hz.suh, 0, 0 },
            .t = .{ tr_q.words, tr_z.words, 0, 0 },
            .stride_k = .{ @intCast(tr_q.stride_k), @intCast(tr_z.stride_k), 0, 0 },
            .stride_nb = .{ @intCast(tr_q.stride_nb), @intCast(tr_z.stride_nb), 0, 0 },
            .svh = .{ hq.svh, hz.svh, 0, 0 },
            .y = .{ qkv_buf, z_out.ptr, 0, 0 },
            .z = z_sk,
            .flags = o.l.exl3.flags,
            .n = .{ @intCast(qkv.n), @intCast(z_proj.n), 0, 0 },
            .nb_prefix = .{ 0, @intCast(nb0), @intCast(nb_tot), 0, 0 },
            .x_kind = @backingInt(x.kind),
            .y_kind = @backingInt(x.kind),
            .m = @intCast(rows),
            .k = @intCast(k),
            .sk = @intCast(sk),
            .count = 2,
        },
        .gdn = ga,
        .out = out_arg,
    }, o.stream);
    return .{ .z = z_out, .out = out_res };
}
