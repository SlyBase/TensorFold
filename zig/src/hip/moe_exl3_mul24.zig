//! EXL3-INT8 (mul24 = 0x00DCD12D) MoE: deduplicated i8a8 WMMA decode (rows <= 16) and 2-WG/CU fused-quant + int32-acc prefill.
const ops = @import("ops/ops.zig");
const exl3 = @import("ops/exl3.zig");
const exl3_launch = @import("launches/exl3.zig");
const fus = @import("launches/exl3_fused.zig");
const pre = @import("launches/exl3_prefill.zig");
const w4a8 = @import("launches/exl3_w4a8.zig");
const w4a8_rot = @import("launches/exl3_w4a8_rot.zig");
const m24 = @import("launches/exl3_mul24.zig");
const moe_launch = @import("launches/exl3_moe.zig");
const route = @import("moe_exl3_route.zig");
const moe_exl3 = @import("moe_exl3.zig");
const Routed = @import("moe.zig").Routed;
const HcTarget = moe_exl3.HcTarget;

const Ops = ops.Ops;
const Tensor = ops.Tensor;
const Kind = ops.Kind;
const Set = moe_exl3.Set;
const Stacks = moe_exl3.Stacks;

fn storedM24(h: anytype, k: usize, n: usize) exl3_launch.Trellis {
    if (h.packed_nb) {
        const sk: usize = 8 * 4 * @as(usize, h.halves);
        return .{ .words = h.trellis, .halves = h.halves, .stride_k = sk, .stride_nb = (k / 16) * sk };
    }
    return exl3_launch.stored(h.trellis, h.halves, n);
}

const sharedMul24 = @import("moe_exl3_mul24_shared.zig").sharedMul24;

fn routedPrefillImpl(
    o: Ops,
    x: Tensor,
    d: usize,
    w: usize,
    experts: usize,
    x_div: usize,
    pairs: usize,
    pick: u64,
    limit: f32,
    y_kind: c_int,
    hg: anytype,
    hu: anytype,
    hd: anytype,
    acc_hc: ?route.AccHcCtx,
) ops.Error!u64 {
    const y_sz: usize = if (y_kind == 2) 2 else 4;
    const y = if (acc_hc == null) try o.arena.take(pairs * d * y_sz) else 0;
    const mark = o.arena.mark();
    defer o.arena.release(mark);
    const gu_st = storedM24(hg, d, w);
    const gu_se = exl3_launch.expertWords(hg.halves, d, w);
    const dn_st = storedM24(hd, w, d);
    const dn_se = exl3_launch.expertWords(hd.halves, w, d);
    if (o.l.exl3_adapter.moeInt8()) {
        const tile = m24.moe_bm_q;
        const cap = pre.moeCapacity(pairs, experts, tile);
        const scratch = try o.arena.take(w4a8.routeScratchBytes(experts));
        const members = try o.arena.of(i32, pairs);
        const use_tok_rot = x.kind == .bf16 and d <= 2048 and d % 128 == 0;
        const inv_pos = if (use_tok_rot) try o.arena.of(i32, pairs) else 0;
        const items = try o.arena.of(i32, cap * 3);
        const item_count = try o.arena.of(i32, 1);
        try w4a8.moeRouteFastInv(o.l, pick, pairs, experts, tile, scratch, members, inv_pos, items, item_count, cap, o.stream);
        const xd_q = try o.arena.take(pairs * w);
        const xd_sc = try o.arena.of(f32, pairs);
        const xd_sm = try o.arena.of(f32, pairs);
        {
            const gu_mark = o.arena.mark();
            defer o.arena.release(gu_mark);
            const use_split_f32 = pairs * w * 8 <= 1_200_000_000;
            const g_out = if (use_split_f32) try o.arena.take(pairs * w * 4) else 0;
            const u_out = if (use_split_f32) try o.arena.take(pairs * w * 4) else 0;
            const xd_bf16 = if (!use_split_f32) try o.arena.take(pairs * w * 2) else 0;
            {
                const rot_mark = o.arena.mark();
                defer o.arena.release(rot_mark);
                const xg_q = try o.arena.take(pairs * d);
                const xg_sc = try o.arena.of(f32, pairs);
                const xu_q = try o.arena.take(pairs * d);
                const xu_sc = try o.arena.of(f32, pairs);
                if (use_tok_rot) {
                    _ = try m24.moeRotInTokSubMs(o.l, .{
                        .x = x.ptr,
                        .pick = pick,
                        .inv_pos = inv_pos,
                        .suh_g = hg.suh,
                        .suh_u = hu.suh,
                        .xg_q = xg_q,
                        .xg_scale = xg_sc,
                        .xg_sum = 0,
                        .xu_q = xu_q,
                        .xu_scale = xu_sc,
                        .xu_sum = 0,
                        .m = @intCast(pairs / x_div),
                        .k = @intCast(d),
                        .experts = @intCast(experts),
                        .pick_stride = @intCast(x_div),
                        .top_k = @intCast(x_div),
                        .m0 = 0,
                    }, o.stream);
                } else {
                    const xg_sm = try o.arena.of(f32, pairs);
                    const xu_sm = try o.arena.of(f32, pairs);
                    _ = try w4a8.moeRotInSubMs(o.l, .{
                        .x = x.ptr,
                        .x_kind = @backingInt(x.kind),
                        .items = items,
                        .item_count = item_count,
                        .members = members,
                        .suh_g = hg.suh,
                        .suh_u = hu.suh,
                        .xg_q = xg_q,
                        .xg_scale = xg_sc,
                        .xg_sum = xg_sm,
                        .xu_q = xu_q,
                        .xu_scale = xu_sc,
                        .xu_sum = xu_sm,
                        .k = @intCast(d),
                        .x_div = @intCast(x_div),
                        .item_start = 0,
                    }, cap, pairs, o.stream);
                }
                if (use_split_f32) {
                    try m24.moeGuSplitI8SubMs(o.l, hg.halves, .{
                        .xg_q = xg_q,
                        .xg_scale = xg_sc,
                        .xg_sum = 0,
                        .xu_q = xu_q,
                        .xu_scale = xu_sc,
                        .xu_sum = 0,
                        .tg_base = hg.trellis,
                        .tu_base = hu.trellis,
                        .tg_ptrs = 0,
                        .tu_ptrs = 0,
                        .stride_e = @intCast(gu_se),
                        .stride_k = @intCast(gu_st.stride_k),
                        .stride_nb = @intCast(gu_st.stride_nb),
                        .items = items,
                        .item_count = item_count,
                        .svh_g = hg.svh,
                        .svh_u = hu.svh,
                        .g_out = g_out,
                        .u_out = u_out,
                        .k = @intCast(d),
                        .n = @intCast(w),
                        .item_start = 0,
                    }, cap, pairs, o.stream);
                } else {
                    try m24.moeGuFusedI8SubMs(o.l, hg.halves, .{
                        .xg_q = xg_q,
                        .xg_scale = xg_sc,
                        .xg_sum = 0,
                        .xu_q = xu_q,
                        .xu_scale = xu_sc,
                        .xu_sum = 0,
                        .tg_base = hg.trellis,
                        .tu_base = hu.trellis,
                        .tg_ptrs = 0,
                        .tu_ptrs = 0,
                        .stride_e = @intCast(gu_se),
                        .stride_k = @intCast(gu_st.stride_k),
                        .stride_nb = @intCast(gu_st.stride_nb),
                        .items = items,
                        .item_count = item_count,
                        .svh_g = hg.svh,
                        .svh_u = hu.svh,
                        .suh_d = hd.suh,
                        .xd = xd_bf16,
                        .k = @intCast(d),
                        .n = @intCast(w),
                        .limit = limit,
                        .act_mode = 1,
                        .item_start = 0,
                    }, cap, pairs, o.stream);
                }
            }
            if (use_split_f32) {
                try m24.moeSiluRotInBf16SubMs(o.l, .{
                    .g_in = g_out,
                    .u_in = u_out,
                    .items = items,
                    .item_count = item_count,
                    .suh_d = hd.suh,
                    .dst_q = xd_q,
                    .dst_scale = xd_sc,
                    .dst_sum = xd_sm,
                    .n = @intCast(w),
                    .limit = limit,
                    .act_mode = 1,
                    .item_start = 0,
                }, cap, pairs, o.stream);
            } else {
                _ = try w4a8.quantRowsSubMs(o.l, xd_bf16, 2, xd_q, xd_sc, xd_sm, pairs, w, o.stream);
            }
        }
        if (acc_hc) |ctx| {
            const rows = pairs / x_div;
            const slab = w4a8_rot.moeAccSlabLayout(rows, d);
            const base = try o.arena.take(slab.total_bytes);
            const acc = base;
            const ovf_log = base + slab.log_off;
            const ovf_row = base + slab.row_off;
            const ovf_count = base + slab.count_off;
            try m24.moeDnCombineI32SubMs(o.l, hd.halves, .{
                .xd_q = xd_q,
                .xd_scale = xd_sc,
                .xd_sum = 0,
                .td_base = hd.trellis,
                .td_ptrs = 0,
                .stride_e = @intCast(dn_se),
                .stride_k = @intCast(dn_st.stride_k),
                .stride_nb = @intCast(dn_st.stride_nb),
                .items = items,
                .item_count = item_count,
                .members = members,
                .wts = ctx.wts,
                .svh_d = hd.svh,
                .acc = acc,
                .ovf_log = ovf_log,
                .ovf_row = ovf_row,
                .ovf_count = ovf_count,
                .k = @intCast(w),
                .d = @intCast(d),
                .m = @intCast(rows),
                .top_k = @intCast(x_div),
                .wts_stride = @intCast(ctx.wts_stride),
                .nb0 = 0,
                .nb_slice = @intCast(slab.nb_slice),
                .item_start = 0,
            }, .{
                .acc = acc,
                .ovf_log = ovf_log,
                .ovf_row = ovf_row,
                .ovf_count = ovf_count,
                .wts = ctx.wts,
                .shared = ctx.shared,
                .h = ctx.hc.h,
                .inject = ctx.hc.inject,
                .part_sq = ctx.hc.part_sq,
                .shared_kind = ctx.shared_kind,
                .kind = @backingInt(ctx.kind),
                .m = @intCast(rows),
                .top_k = @intCast(x_div),
                .wts_stride = @intCast(ctx.wts_stride),
                .d = @intCast(d),
                .streams = @intCast(ctx.hc.streams),
                .nb0 = 0,
                .nb_slice = @intCast(slab.nb_slice),
                .m0 = 0,
                .h_row_stride = @intCast(ctx.hc.h_row_stride),
                .h_stream_stride = @intCast(ctx.hc.h_stream_stride),
            }, cap, pairs, o.stream);
        } else {
            try m24.moeDnI8QSubMs(o.l, hd.halves, .{
                .xd_q = xd_q,
                .xd_scale = xd_sc,
                .xd_sum = 0,
                .td_base = hd.trellis,
                .td_ptrs = 0,
                .stride_e = @intCast(dn_se),
                .stride_k = @intCast(dn_st.stride_k),
                .stride_nb = @intCast(dn_st.stride_nb),
                .items = items,
                .item_count = item_count,
                .members = members,
                .svh_d = hd.svh,
                .y = y,
                .y_kind = y_kind,
                .k = @intCast(w),
                .d = @intCast(d),
                .item_start = 0,
            }, cap, pairs, o.stream);
        }
    } else {
        const cap = pre.moeCapacity(pairs, experts, pre.moe_tile);
        const members = try o.arena.of(i32, pairs);
        const items = try o.arena.of(i32, cap * 3);
        const item_count = try o.arena.of(i32, 1);
        try pre.moeRoute(o.l, pick, pairs, experts, pre.moe_tile, members, items, item_count, cap, o.stream);
        const xg = try o.arena.take(pairs * d * 2);
        const xu = try o.arena.take(pairs * d * 2);
        _ = try pre.moeRotInSubMs(o.l, x.ptr, @backingInt(x.kind), items, item_count, members, hg.suh, hu.suh, xg, xu, d, x_div, cap, pairs, o.stream);
        const xd = try o.arena.take(pairs * w * 2);
        try m24.moeGuF16SubMs(o.l, hg.halves, .{
            .xg = xg,
            .xu = xu,
            .tg_base = hg.trellis,
            .tu_base = hu.trellis,
            .tg_ptrs = 0,
            .tu_ptrs = 0,
            .stride_e = @intCast(gu_se),
            .stride_k = @intCast(gu_st.stride_k),
            .stride_nb = @intCast(gu_st.stride_nb),
            .items = items,
            .item_count = item_count,
            .svh_g = hg.svh,
            .svh_u = hu.svh,
            .suh_d = hd.suh,
            .xd = xd,
            .k = @intCast(d),
            .n = @intCast(w),
            .limit = limit,
            .act_mode = 1,
            .item_start = 0,
        }, cap, pairs, o.stream);
        try m24.moeDnF16SubMs(o.l, hd.halves, .{
            .xd = xd,
            .td_base = hd.trellis,
            .td_ptrs = 0,
            .stride_e = @intCast(dn_se),
            .stride_k = @intCast(dn_st.stride_k),
            .stride_nb = @intCast(dn_st.stride_nb),
            .items = items,
            .item_count = item_count,
            .members = members,
            .svh_d = hd.svh,
            .y = y,
            .y_kind = y_kind,
            .k = @intCast(w),
            .d = @intCast(d),
            .item_start = 0,
        }, cap, pairs, o.stream);
    }
    return y;
}

/// Fused mul24 EXL3-INT8 MoE prefill + deterministic int32 accumulate + 4-stream HC write + `part_sq`.
pub fn runHc(o: Ops, kind: Kind, r: Routed, s: Stacks, x: Tensor, rows: usize, hc: HcTarget) ops.Error!bool {
    const d = r.experts.dims;
    const experts = r.count();
    if (!o.prefill or o.window or r.remap != 0 or rows < 16 or kind == .f16) return false;
    if (hc.streams == 0 or hc.streams > 8 or !route.canRouterSelect(o, x, experts, d, r.top_k)) return false;
    const hg = s.routed.gate.exl3 orelse return false;
    const hu = s.routed.up.exl3 orelse return false;
    const hd = s.routed.down.exl3 orelse return false;
    if (m24.widthIdx(hg.halves) == null or m24.widthIdx(hu.halves) == null or m24.widthIdx(hd.halves) == null) return false;
    const w: usize = s.routed.gate.n;
    const slots = r.top_k + 1;
    const pairs = rows * r.top_k;
    const pick = try o.arena.of(i32, pairs);
    const wts = try o.arena.of(f32, rows * slots);
    try route.routeAndSelect(o, r, x, rows, d, pick, wts, r.top_k);
    const use_i8 = o.l.exl3_adapter.moeInt8();
    const use_acc_hc = use_i8 and kind == .bf16 and d % 128 == 0 and w % 128 == 0;
    const y_kind: c_int = if (use_i8 and kind == .bf16) 2 else 0;
    const shared_kind: c_int = 0;
    const shared = try sharedMul24(o, s.shared, x, rows, d, shared_kind, r.experts.limit);
    if (use_acc_hc) {
        _ = try routedPrefillImpl(o, x, d, w, experts, r.top_k, pairs, pick, r.experts.limit, y_kind, hg, hu, hd, .{
            .wts = wts,
            .wts_stride = slots,
            .shared = shared,
            .shared_kind = shared_kind,
            .kind = kind,
            .hc = hc,
        });
        return true;
    }
    const y = try routedPrefillImpl(o, x, d, w, experts, r.top_k, pairs, pick, r.experts.limit, y_kind, hg, hu, hd, null);
    _ = try fus.moeCombineHcSubMs(o.l, .{
        .y = y,
        .y_kind = y_kind,
        .wts = wts,
        .shared = shared,
        .h = hc.h,
        .inject = hc.inject,
        .part_sq = hc.part_sq,
        .kind = @backingInt(kind),
        .m = @intCast(rows),
        .top_k = @intCast(r.top_k),
        .wts_stride = @intCast(slots),
        .d = @intCast(d),
        .streams = @intCast(hc.streams),
        .m0 = 0,
        .shared_kind = shared_kind,
        .h_row_stride = @intCast(hc.h_row_stride),
        .h_stream_stride = @intCast(hc.h_stream_stride),
    }, rows, o.stream);
    return true;
}

/// EXL3-INT8 (mul24 = 0x00DCD12D) MoE: fast deduplicated i8a8 WMMA decode (rows <= 16) and grouped i8a8/FP16 prefill.
pub fn run(o: Ops, kind: Kind, r: Routed, s: Stacks, x: Tensor, rows: usize) ops.Error!Tensor {
    return runPreRouted(o, kind, r, s, x, rows, null);
}

pub fn runPreRouted(o: Ops, kind: Kind, r: Routed, s: Stacks, x: Tensor, rows: usize, pre_r: ?@import("moe.zig").PreRouted) ops.Error!Tensor {
    const d = r.experts.dims;
    const experts = r.count();
    const w: usize = s.routed.gate.n;
    const slots = r.top_k + 1;
    const pairs = rows * slots;

    if (!o.prefill and rows >= 1 and rows <= exl3_launch.verify_most_rows and o.l.exl3_adapter.moeInt8() and s.table != null) {
        const tbl = s.table.?;
        const e_tot = experts + 1;
        const max_u = @min(e_tot, pairs);
        const logits = if (pre_r) |pr| pr.logits else try o.arena.of(f32, rows * r.rows);
        const pick = if (pre_r) |pr| pr.pick else try o.arena.of(i32, pairs);
        const wts = if (pre_r) |pr| pr.wts else try o.arena.of(f32, pairs);
        const uids = if (pre_r) |pr| pr.uids else try o.arena.of(i32, e_tot);
        const ucount = if (pre_r) |pr| pr.ucount else try o.arena.of(i32, 1);
        const members = if (pre_r) |pr| pr.members else try o.arena.of(i32, e_tot * rows);
        if (pre_r == null) {
            const sel: exl3_launch.mm16.Pick = .{
                .pick = pick,
                .wts = wts,
                .uids = uids,
                .ucount = ucount,
                .members = members,
                .top_k = r.top_k,
            };
            const row_kind: u8 = if (r.rows16 != 0) 2 else if (r.rows_f16 != 0) 1 else 0;
            const row_ptr: u64 = if (r.rows16 != 0) r.rows16 else if (r.rows_f16 != 0) r.rows_f16 else r.rows32;
            const flag = o.l.exl3.flags + exl3_launch.Fns.router_flag * 4;
            const picked = rows <= 16 and o.l.exl3.flags != 0 and
                try exl3_launch.mm16.router(o.l, x.ptr, @backingInt(x.kind), row_ptr, row_kind, logits, sel, flag, rows, d, r.rows, o.stream);
            if (!picked) {
                var r_done = false;
                if (rows > 16 and o.window) {
                    var r0: usize = 0;
                    r_done = true;
                    while (r0 < rows) : (r0 += 16) {
                        const n = @min(16, rows - r0);
                        const xp = x.ptr + r0 * d * x.kind.size();
                        if (!try exl3_launch.mm16.router(o.l, xp, @backingInt(x.kind), row_ptr, row_kind, logits + r0 * r.rows * 4, null, 0, n, d, r.rows, o.stream)) {
                            r_done = false;
                            break;
                        }
                    }
                }
                if (!r_done) try o.moeRouterRows(x, r.rows32, r.rows16, logits, rows, d, r.rows);
                try moe_launch.moeSelectGroupItems(o.l, logits, pick, wts, uids, ucount, members, rows, experts, r.top_k, true, rows, 0, 0, o.stream);
            }
        }
        const xd_q = try o.arena.take(pairs * w);
        const xd_sc = try o.arena.of(f32, pairs * (w / 128));
        const y_out = try o.arena.of(f32, pairs * d);
        const gu_nb = w / 128;
        const gu_sk = if (o.l.exl3.flags != 0) m24.moeGuSplitK(d, gu_nb, max_u) else 1;
        const gu_z = if (gu_sk > 1) try o.arena.of(f32, max_u * gu_nb * gu_sk * 2 * rows * 128) else 0;
        const hg_r = s.routed.gate.exl3 orelse return error.BadShape;
        const hg_s = s.shared.gate.exl3 orelse return error.BadShape;
        const hd_r = s.routed.down.exl3 orelse return error.BadShape;
        const hd_s = s.shared.down.exl3 orelse return error.BadShape;
        const gu_mode: usize = if (hg_r.halves == 8 and hg_s.halves == 8) 0 else if (hg_r.halves == 12 and hg_s.halves == 12) 1 else 2;
        const dn_mode: usize = if (hd_r.halves == 8 and hd_s.halves == 8) 0 else if (hd_r.halves == 12 and hd_s.halves == 12) 1 else 2;
        const packed_all = hg_r.packed_nb and hg_s.packed_nb and hd_r.packed_nb and hd_s.packed_nb;
        if (o.l.exl3.flags != 0 and d == 2048 and w == 512 and 512 + 16 <= exl3_launch.Fns.flags_cap and gu_mode == dn_mode) {
            const slot_cap: usize = if (gu_mode == 0) 12 else 10;
            const n_slots: usize = @min(max_u, slot_cap);
            const z_gudn: u64 = try o.arena.of(f32, n_slots * 4 * 4 * 2 * @min(rows, 16) * 128);
            const out: Tensor = .{ .ptr = try o.arena.take(rows * d * kind.size()), .kind = kind };
            const args: m24.MoeDecGuDnArgs = .{
                .x = x.ptr,
                .suh_g = tbl.suh_g,
                .suh_u = tbl.suh_u,
                .tp_g = tbl.tp_g,
                .tp_u = tbl.tp_u,
                .svh_g = tbl.svh_g,
                .svh_u = tbl.svh_u,
                .suh_d = tbl.suh_d,
                .tp_d = tbl.tp_d,
                .svh_d = tbl.svh_d,
                .uids = uids,
                .ucount = ucount,
                .members = members,
                .k2_g = tbl.k2_g,
                .k2_d = tbl.k2_d,
                .xd_q = xd_q,
                .xd_sc = xd_sc,
                .z_gu = z_gudn,
                .y_dn = y_out,
                .wts = wts,
                .out = out.ptr,
                .flags = o.l.exl3.flags,
                .x_kind = @backingInt(x.kind),
                .y_kind = 0,
                .out_kind = @backingInt(kind),
                .k = @intCast(d),
                .n = @intCast(w),
                .maxm = @intCast(rows),
                .slots = @intCast(slots),
                .n_slots = @intCast(n_slots),
                .packed_nb = @intFromBool(packed_all),
                .limit = r.experts.limit,
            };
            try m24.moeDecGuDn(o.l, gu_mode, args, n_slots, o.stream);
            return out;
        }
        try m24.moeDecGu(o.l, gu_mode, .{
            .x = x.ptr,
            .suh_g = tbl.suh_g,
            .suh_u = tbl.suh_u,
            .tp_g = tbl.tp_g,
            .tp_u = tbl.tp_u,
            .svh_g = tbl.svh_g,
            .svh_u = tbl.svh_u,
            .suh_d = tbl.suh_d,
            .uids = uids,
            .ucount = ucount,
            .members = members,
            .xd_q = xd_q,
            .xd_sc = xd_sc,
            .z = gu_z,
            .flags = o.l.exl3.flags,
            .k2_g = tbl.k2_g,
            .x_kind = @backingInt(x.kind),
            .k = @intCast(d),
            .n = @intCast(w),
            .maxm = @intCast(rows),
            .slots = @intCast(slots),
            .sk = @intCast(gu_sk),
            .limit = r.experts.limit,
            .packed_nb = @intFromBool(hg_r.packed_nb and hg_s.packed_nb),
        }, max_u, o.stream);
        const out: Tensor = .{ .ptr = try o.arena.take(rows * d * kind.size()), .kind = kind };
        const fuse_combine = o.l.exl3.flags != 0 and (d / 128) <= exl3_launch.Fns.flags_cap;
        try m24.moeDecDn(o.l, dn_mode, .{
            .xd_q = xd_q,
            .xd_sc = xd_sc,
            .tp_d = tbl.tp_d,
            .svh_d = tbl.svh_d,
            .uids = uids,
            .ucount = ucount,
            .members = members,
            .y = y_out,
            .k2_d = tbl.k2_d,
            .wts = if (fuse_combine) wts else 0,
            .out = if (fuse_combine) out.ptr else 0,
            .flags = if (fuse_combine) o.l.exl3.flags else 0,
            .y_kind = 0,
            .i = @intCast(w),
            .d = @intCast(d),
            .maxm = @intCast(rows),
            .packed_nb = @intFromBool(hd_r.packed_nb and hd_s.packed_nb),
            .out_kind = @backingInt(kind),
            .slots = @intCast(slots),
        }, max_u, o.stream);
        if (!fuse_combine) try o.moeCombine(y_out, wts, out, rows, slots, d);
        return out;
    }

    const hg = s.routed.gate.exl3 orelse return error.BadShape;
    const hu = s.routed.up.exl3 orelse return error.BadShape;
    const hd = s.routed.down.exl3 orelse return error.BadShape;
    const pick = try o.arena.of(i32, pairs);
    const wts = try o.arena.of(f32, pairs);
    if (route.canRouterSelect(o, x, experts, d, r.top_k)) {
        try route.routeAndSelect(o, r, x, rows, d, pick, wts, slots);
    } else {
        const logits = try o.arena.of(f32, rows * r.rows);
        try o.moeRouterRows(x, r.rows32, r.rows16, logits, rows, d, r.rows);
        try o.moeSelect(logits, pick, wts, null, 0, rows, experts, r.top_k);
    }
    const y_kind: c_int = if (o.l.exl3_adapter.moeInt8() and kind == .bf16) 2 else 0;
    const y = try routedPrefillImpl(o, x, d, w, experts, slots, pairs, pick, r.experts.limit, y_kind, hg, hu, hd, null);
    const shared = try sharedMul24(o, s.shared, x, rows, d, 0, r.experts.limit);
    const out: Tensor = .{ .ptr = try o.arena.take(rows * d * kind.size()), .kind = kind };
    if (kind != .f16) {
        _ = try pre.moeCombineSubMs(o.l, y, y_kind, wts, shared, out.ptr, @backingInt(kind), rows, r.top_k, slots, d, o.stream);
    } else {
        try o.moeCombineGate(y, wts, shared, out, rows, slots, d, 0, 0);
    }
    return out;
}
