//! EXL3-INT8 (mul24 = 0x00DCD12D) MoE: deduplicated i8a8 WMMA decode (rows <= 16) and grouped i8a8/FP16 prefill + HC.
const ops = @import("ops/ops.zig");
const exl3 = @import("ops/exl3.zig");
const exl3_launch = @import("launches/exl3.zig");
const fus = @import("launches/exl3_fused.zig");
const pre = @import("launches/exl3_prefill.zig");
const w4a8 = @import("launches/exl3_w4a8.zig");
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

fn sharedMul24(o: Ops, e: Set, x: Tensor, rows: usize, d: usize, y_kind: c_int, limit: f32) ops.Error!u64 {
    const hg = e.gate.exl3 orelse return error.BadShape;
    const hu = e.up.exl3 orelse return error.BadShape;
    const hd = e.down.exl3 orelse return error.BadShape;
    const w: usize = e.gate.n;
    if (o.prefill and !o.window and rows >= 16 and o.dense_int8 and o.l.exl3_adapter.denseInt8() and limit == 0 and
        e.gate.k == d and e.up.k == d and e.down.k == w and e.down.n == d and
        m24.widthIdx(hg.halves) != null and m24.widthIdx(hu.halves) != null and m24.widthIdx(hd.halves) != null)
    {
        const out_sz: usize = if (y_kind == 2) 2 else 4;
        const shared = try o.arena.take(rows * d * out_sz);
        const mark = o.arena.mark();
        defer o.arena.release(mark);
        const xg_q = try o.arena.take(rows * d);
        const xg_sc = try o.arena.of(f32, rows);
        const xg_sm = try o.arena.of(f32, rows);
        const xu_q = try o.arena.take(rows * d);
        const xu_sc = try o.arena.of(f32, rows);
        const xu_sm = try o.arena.of(f32, rows);
        _ = try w4a8.rotInGroupSubMs(o.l, .{
            .x = x.ptr,
            .x_kind = @backingInt(x.kind),
            .suh = .{ hg.suh, hu.suh, 0, 0 },
            .xq = .{ xg_q, xu_q, 0, 0 },
            .x_scale = .{ xg_sc, xu_sc, 0, 0 },
            .x_sum = .{ xg_sm, xu_sm, 0, 0 },
            .count = 2,
            .m = @intCast(rows),
            .k = @intCast(d),
            .m0 = 0,
        }, o.stream);
        const g_out: Tensor = .{ .ptr = try o.arena.take(rows * w * 4), .kind = .f32 };
        const u_out: Tensor = .{ .ptr = try o.arena.take(rows * w * 4), .kind = .f32 };
        const tg = exl3_launch.stored(hg.trellis, hg.halves, w);
        const tu = exl3_launch.stored(hu.trellis, hu.halves, w);
        try m24.denseI8SubMs(o.l, hg.halves, .{
            .mat = .{ .xq = xg_q, .x_scale = xg_sc, .x_sum = xg_sm, .t = tg.words, .stride_k = @intCast(tg.stride_k), .stride_nb = @intCast(tg.stride_nb), .svh = hg.svh, .y = g_out.ptr, .y_kind = 0, .n = @intCast(w) },
            .m = @intCast(rows),
            .k = @intCast(d),
            .m0 = 0,
            .m_count = @intCast(rows),
            .nb0 = 0,
        }, o.stream);
        try m24.denseI8SubMs(o.l, hu.halves, .{
            .mat = .{ .xq = xu_q, .x_scale = xu_sc, .x_sum = xu_sm, .t = tu.words, .stride_k = @intCast(tu.stride_k), .stride_nb = @intCast(tu.stride_nb), .svh = hu.svh, .y = u_out.ptr, .y_kind = 0, .n = @intCast(w) },
            .m = @intCast(rows),
            .k = @intCast(d),
            .m0 = 0,
            .m_count = @intCast(rows),
            .nb0 = 0,
        }, o.stream);
        const act: Tensor = .{ .ptr = try o.arena.take(rows * w * 4), .kind = .f32 };
        try o.siluMul(g_out, u_out, act, rows * w);
        const xd_q = try o.arena.take(rows * w);
        const xd_sc = try o.arena.of(f32, rows);
        const xd_sm = try o.arena.of(f32, rows);
        _ = try w4a8.rotInGroupSubMs(o.l, .{
            .x = act.ptr,
            .x_kind = 0,
            .suh = .{ hd.suh, 0, 0, 0 },
            .xq = .{ xd_q, 0, 0, 0 },
            .x_scale = .{ xd_sc, 0, 0, 0 },
            .x_sum = .{ xd_sm, 0, 0, 0 },
            .count = 1,
            .m = @intCast(rows),
            .k = @intCast(w),
            .m0 = 0,
        }, o.stream);
        const td = exl3_launch.stored(hd.trellis, hd.halves, d);
        try m24.denseI8SubMs(o.l, hd.halves, .{
            .mat = .{ .xq = xd_q, .x_scale = xd_sc, .x_sum = xd_sm, .t = td.words, .stride_k = @intCast(td.stride_k), .stride_nb = @intCast(td.stride_nb), .svh = hd.svh, .y = shared, .y_kind = y_kind, .n = @intCast(d) },
            .m = @intCast(rows),
            .k = @intCast(w),
            .m0 = 0,
            .m_count = @intCast(rows),
            .nb0 = 0,
        }, o.stream);
        return shared;
    }
    const gate = try exl3.project(o, x, e.gate, hg, rows, true);
    const up = try exl3.project(o, x, e.up, hu, rows, true);
    const act: Tensor = .{ .ptr = try o.arena.take(rows * w * 4), .kind = .f32 };
    try o.siluMul(gate, up, act, rows * w);
    const down = try exl3.project(o, act, e.down, hd, rows, true);
    return down.ptr;
}

fn routedPrefill(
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
) ops.Error!u64 {
    const y_sz: usize = if (y_kind == 2) 2 else 4;
    const y = try o.arena.take(pairs * d * y_sz);
    const mark = o.arena.mark();
    defer o.arena.release(mark);
    const gu_st = exl3_launch.stored(0, hg.halves, w);
    const gu_se = exl3_launch.expertWords(hg.halves, d, w);
    const dn_st = exl3_launch.stored(0, hd.halves, d);
    const dn_se = exl3_launch.expertWords(hd.halves, w, d);
    if (o.l.exl3_adapter.moeInt8()) {
        const cap = pre.moeCapacity(pairs, experts, w4a8.moe_tile);
        const scratch = try o.arena.take(w4a8.routeScratchBytes(experts));
        const members = try o.arena.of(i32, pairs);
        const items = try o.arena.of(i32, cap * 3);
        const item_count = try o.arena.of(i32, 1);
        try w4a8.moeRouteFast(o.l, pick, pairs, experts, w4a8.moe_tile, scratch, members, items, item_count, cap, o.stream);
        const xg_q = try o.arena.take(pairs * d);
        const xg_sc = try o.arena.of(f32, pairs);
        const xg_sm = try o.arena.of(f32, pairs);
        const xu_q = try o.arena.take(pairs * d);
        const xu_sc = try o.arena.of(f32, pairs);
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
        const xd_bf16 = try o.arena.take(pairs * w * 2);
        try m24.moeGuI8SubMs(o.l, hg.halves, .{
            .xg_q = xg_q,
            .xg_scale = xg_sc,
            .xg_sum = xg_sm,
            .xu_q = xu_q,
            .xu_scale = xu_sc,
            .xu_sum = xu_sm,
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
        const xd_q = try o.arena.take(pairs * w);
        const xd_sc = try o.arena.of(f32, pairs);
        const xd_sm = try o.arena.of(f32, pairs);
        _ = try w4a8.quantRowsSubMs(o.l, xd_bf16, 2, xd_q, xd_sc, xd_sm, pairs, w, o.stream);
        try m24.moeDnI8SubMs(o.l, hd.halves, .{
            .xd_q = xd_q,
            .xd_scale = xd_sc,
            .xd_sum = xd_sm,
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

/// Fused mul24 EXL3-INT8 MoE prefill + combine + 4-stream HC write + `part_sq`.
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
    const y_kind: c_int = if (o.l.exl3_adapter.moeInt8() and kind == .bf16) 2 else 0;
    const shared_kind: c_int = 0;
    const y = try routedPrefill(o, x, d, w, experts, r.top_k, pairs, pick, r.experts.limit, y_kind, hg, hu, hd);
    const shared = try sharedMul24(o, s.shared, x, rows, d, shared_kind, r.experts.limit);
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
    const d = r.experts.dims;
    const experts = r.count();
    const w: usize = s.routed.gate.n;
    const slots = r.top_k + 1;
    const pairs = rows * slots;

    // Fast deduplicated i8a8 WMMA decode path (M = 1..16, including B=8 DFlash2 verify; routed + shared fused).
    if (!o.prefill and rows >= 1 and rows <= 16 and o.l.exl3_adapter.moeInt8() and s.table != null) {
        const tbl = s.table.?;
        const e_tot = experts + 1;
        const max_u = @min(e_tot, pairs);
        const logits = try o.arena.of(f32, rows * r.rows);
        const pick = try o.arena.of(i32, pairs);
        const wts = try o.arena.of(f32, pairs);
        const uids = try o.arena.of(i32, e_tot);
        const ucount = try o.arena.of(i32, 1);
        const members = try o.arena.of(i32, e_tot * rows);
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
        const picked = o.l.exl3.flags != 0 and
            try exl3_launch.mm16.router(o.l, x.ptr, @backingInt(x.kind), row_ptr, row_kind, logits, sel, flag, rows, d, r.rows, o.stream);
        if (!picked) {
            try o.moeRouterRows(x, r.rows32, r.rows16, logits, rows, d, r.rows);
            try moe_launch.moeSelectGroupItems(o.l, logits, pick, wts, uids, ucount, members, rows, experts, r.top_k, true, rows, 0, 0, o.stream);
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
        }, max_u, o.stream);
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
            .y_kind = 0,
            .i = @intCast(w),
            .d = @intCast(d),
            .maxm = @intCast(rows),
        }, max_u, o.stream);
        const out: Tensor = .{ .ptr = try o.arena.take(rows * d * kind.size()), .kind = kind };
        try o.moeCombine(y_out, wts, out, rows, slots, d);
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
    const y = try routedPrefill(o, x, d, w, experts, slots, pairs, pick, r.experts.limit, y_kind, hg, hu, hd);
    const shared = try sharedMul24(o, s.shared, x, rows, d, 0, r.experts.limit);
    const out: Tensor = .{ .ptr = try o.arena.take(rows * d * kind.size()), .kind = kind };
    if (kind != .f16) {
        _ = try pre.moeCombineSubMs(o.l, y, y_kind, wts, shared, out.ptr, @backingInt(kind), rows, r.top_k, slots, d, o.stream);
    } else {
        try o.moeCombineGate(y, wts, shared, out, rows, slots, d, 0, 0);
    }
    return out;
}
