//! Routed MoE of EXL3 experts: grouped FP16-WMMA or opt-in W4A8 prefill, fused low-M decode, scalar reference.
const ops = @import("ops/ops.zig");
const exl3 = @import("ops/exl3.zig");
const exl3_launch = @import("launches/exl3.zig");
const fus = @import("launches/exl3_fused.zig");
const pre = @import("launches/exl3_prefill.zig");
const w4a8 = @import("launches/exl3_w4a8.zig");
const int8 = @import("ops/exl3_int8.zig");
const storedMatrix = @import("ops/exl3.zig").storedMatrix;
const dec = @import("moe_exl3_decode.zig");
const mul24 = @import("moe_exl3_mul24.zig");
const w4a8_rot = @import("launches/exl3_w4a8_rot.zig");
const route = @import("moe_exl3_route.zig");
const canRouterSelect = route.canRouterSelect;
const routeAndSelect = route.routeAndSelect;
const Routed = @import("moe.zig").Routed;

pub const HcTarget = struct { h: u64, inject: u64, part_sq: u64, streams: usize, h_row_stride: usize = 0, h_stream_stride: usize = 0 };

const Ops = ops.Ops;
const Tensor = ops.Tensor;
const Kind = ops.Kind;
const Projection = ops.Projection;

/// Minimum prompt rows to dispatch the grouped FP16-WMMA MoE prefill path (below: per-expert decode kernel).
pub const grouped_min_rows: usize = 16;

/// One expert set's gate, up and down: stacks of the routed experts' trellis matrices, or the shared expert's one.
pub const Set = struct { gate: Projection, up: Projection, down: Projection };

/// Combined device pointer/width/scale tables for routed [0..E) + shared [E] experts (zero per-step HtoD copy).
pub const Table = dec.Table;

/// A layer's routed stack and its shared expert (a stack of one), plus optional combined tables for grouped decode.
pub const Stacks = struct { routed: Set, shared: Set, table: ?Table = null };

/// Whether `e` has matching EXL3 shapes/widths for fused grouped MoE (`experts` experts, hidden `d`).
pub fn fitsGrouped(e: Set, experts: usize, d: usize) bool {
    const hg = e.gate.exl3 orelse return false;
    const hu = e.up.exl3 orelse return false;
    const hd = e.down.exl3 orelse return false;
    if (hg.experts != experts or hu.experts != experts or hd.experts != experts) return false;
    if (experts == 0 or experts > 512 or pre.moeRouteSharedBytes(experts) > 64 * 1024) return false;
    if (hg.halves != hu.halves) return false;
    if (exl3_launch.widthIndex(hg.halves) == null or exl3_launch.widthIndex(hd.halves) == null) return false;
    const w: usize = e.gate.n;
    if (e.up.n != w or e.down.k != w or e.gate.k != d or e.up.k != d or e.down.n != d) return false;
    return exl3_launch.fits(1, d, w) and exl3_launch.fits(1, w, d);
}

pub fn run(o: Ops, kind: Kind, r: Routed, s: Stacks, x: Tensor, rows: usize) ops.Error!Tensor {
    return runPreRouted(o, kind, r, s, x, rows, null);
}
pub fn runPreRouted(o: Ops, kind: Kind, r: Routed, s: Stacks, x: Tensor, rows: usize, pre_r: ?@import("moe.zig").PreRouted) ops.Error!Tensor {
    if (r.remap != 0) return error.BadShape;
    if (s.routed.gate.exl3) |hg| if (hg.mul24) return mul24.runPreRouted(o, kind, r, s, x, rows, pre_r);
    if (o.prefill and !o.window and rows >= grouped_min_rows and fitsGrouped(s.routed, r.count(), r.experts.dims)) {
        return if (o.l.exl3_adapter.moeInt8()) runW4A8(o, kind, r, s, x, rows) else runGrouped(o, kind, r, s, x, rows);
    }
    if (try dec.runPreRouted(o, kind, r, s.table, s.routed.gate.n, x, rows, pre_r)) |out| return out;
    return runScalar(o, kind, r, s, x, rows);
}

/// Loader's per-expert scalar path (one expert per block, used for decode and as exact reference).
pub fn runScalar(o: Ops, kind: Kind, r: Routed, s: Stacks, x: Tensor, rows: usize) ops.Error!Tensor {
    if (r.remap != 0) return error.BadShape;
    const d = r.experts.dims;
    const slots = r.top_k + 1;
    const pairs = rows * slots;
    const logits = try o.arena.of(f32, rows * r.rows);
    const pick = try o.arena.of(i32, pairs);
    const wts = try o.arena.of(f32, pairs);
    try o.moeRouterRows(x, r.rows32, r.rows16, logits, rows, d, r.rows);
    // the shared slot's id is the stack's count: its pairs are past the stack and read zero rows
    try o.moeSelect(logits, pick, wts, null, 0, rows, r.count(), r.top_k);
    const y = try setScalar(o, s.routed, x, pick, pairs, slots);
    const shared = try setScalar(o, s.shared, x, 0, rows, 1);
    const out: Tensor = .{ .ptr = try o.arena.take(rows * d * kind.size()), .kind = kind };
    try o.moeCombineGate(y, wts, shared, out, rows, slots, d, 0, 0);
    return out;
}

/// Fused EXL3 MoE + combine + 4-stream HC write + `part_sq`; returns `false` to fall back to `run` + `hcBranchSq`.
pub fn runHc(o: Ops, kind: Kind, r: Routed, s: Stacks, x: Tensor, rows: usize, hc: HcTarget) ops.Error!bool {
    if (s.routed.gate.exl3) |hg| if (hg.mul24) return mul24.runHc(o, kind, r, s, x, rows, hc);
    const d = r.experts.dims;
    const experts = r.count();
    if (!o.prefill or o.window or r.remap != 0 or rows < grouped_min_rows or kind == .f16) return false;
    if (hc.streams == 0 or hc.streams > 8 or !fitsGrouped(s.routed, experts, d)) return false;
    if (!canRouterSelect(o, x, experts, d, r.top_k)) return false;
    const slots = r.top_k + 1;
    const pairs = rows * r.top_k;
    const pick = try o.arena.of(i32, pairs);
    const wts = try o.arena.of(f32, rows * slots);
    try routeAndSelect(o, r, x, rows, d, pick, wts, r.top_k);
    const use_w4a8 = o.l.exl3_adapter.moeInt8();
    const y_kind: c_int = if (use_w4a8 and kind == .bf16) 2 else 0;
    const use_shared_w4a8 = use_w4a8 and fitsGrouped(s.shared, 1, d) and r.experts.limit == 0 and kind == .bf16;
    const down_h = if (s.routed.down.exl3) |hd| hd.halves else 0;
    const use_acc_hc = use_w4a8 and kind == .bf16 and (down_h == 8 or down_h == 10);
    const shared_kind: c_int = if (use_shared_w4a8 and use_acc_hc) 2 else 0;
    const shared = if (use_shared_w4a8)
        try sharedW4A8(o, s.shared, x, rows, d, shared_kind)
    else if (fitsGrouped(s.shared, 1, d))
        try sharedGrouped(o, s.shared, x, rows, d, r.experts.limit)
    else
        try setScalar(o, s.shared, x, 0, rows, 1);
    if (use_acc_hc) {
        _ = try routedW4A8Impl(o, s.routed, x, pick, pairs, r.top_k, experts, d, r.experts.limit, y_kind, .{
            .wts = wts,
            .wts_stride = slots,
            .shared = shared,
            .shared_kind = shared_kind,
            .kind = kind,
            .hc = hc,
        });
        return true;
    }
    const y = if (use_w4a8)
        try routedW4A8(o, s.routed, x, pick, pairs, r.top_k, experts, d, r.experts.limit, y_kind)
    else
        try routedGrouped(o, s.routed, x, pick, pairs, r.top_k, experts, d, r.experts.limit);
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

/// Grouped FP16-WMMA prefill path: route, fused gate+up+SwiGLU(fp16)+down_rot, grouped down, dense shared, combine.
pub fn runGrouped(o: Ops, kind: Kind, r: Routed, s: Stacks, x: Tensor, rows: usize) ops.Error!Tensor {
    if (r.remap != 0) return error.BadShape;
    const d = r.experts.dims;
    const experts = r.count();
    if (!fitsGrouped(s.routed, experts, d)) return error.BadShape;
    const slots = r.top_k + 1;
    const pairs = rows * slots;
    const pick = try o.arena.of(i32, pairs);
    const wts = try o.arena.of(f32, pairs);
    try routeAndSelect(o, r, x, rows, d, pick, wts, slots);
    const y = try routedGrouped(o, s.routed, x, pick, pairs, slots, experts, d, r.experts.limit);
    const shared = if (fitsGrouped(s.shared, 1, d))
        try sharedGrouped(o, s.shared, x, rows, d, r.experts.limit)
    else
        try setScalar(o, s.shared, x, 0, rows, 1);
    const out: Tensor = .{ .ptr = try o.arena.take(rows * d * kind.size()), .kind = kind };
    if (kind != .f16) {
        _ = try pre.moeCombineSubMs(o.l, y, 0, wts, shared, out.ptr, @backingInt(kind), rows, r.top_k, slots, d, o.stream);
    } else {
        try o.moeCombineGate(y, wts, shared, out, rows, slots, d, 0, 0);
    }
    return out;
}

fn routedGrouped(o: Ops, e: Set, x: Tensor, pick: u64, pairs: usize, slots: usize, experts: usize, d: usize, limit: f32) ops.Error!u64 {
    const hg = e.gate.exl3 orelse return error.BadShape;
    const hu = e.up.exl3 orelse return error.BadShape;
    const hd = e.down.exl3 orelse return error.BadShape;
    const w: usize = e.gate.n;
    const y = try o.arena.of(f32, pairs * d);
    const mark = o.arena.mark();
    defer o.arena.release(mark);
    const cap = pre.moeCapacity(pairs, experts, pre.moe_tile);
    const members = try o.arena.of(i32, pairs);
    const items = try o.arena.of(i32, cap * 3);
    const item_count = try o.arena.of(i32, 1);
    try pre.moeRoute(o.l, pick, pairs, experts, pre.moe_tile, members, items, item_count, cap, o.stream);
    const xg = try o.arena.take(pairs * d * 2);
    const xu = try o.arena.take(pairs * d * 2);
    _ = try pre.moeRotInSubMs(o.l, x.ptr, @backingInt(x.kind), items, item_count, members, hg.suh, hu.suh, xg, xu, d, slots, cap, pairs, o.stream);
    const xd = try o.arena.take(pairs * w * 2);
    const gu_st = storedMatrix(hg, d, w);
    const gu_se = exl3_launch.expertWords(hg.halves, d, w);
    _ = try pre.moeGateUpSubMs(o.l, hg.halves, .{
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
        .act_mode = 3,
        .item_start = 0,
    }, cap, pairs, o.stream);
    const dn_st = storedMatrix(hd, w, d);
    const dn_se = exl3_launch.expertWords(hd.halves, w, d);
    _ = try pre.moeDownSubMs(o.l, hd.halves, .{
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
        .y_kind = 0,
        .k = @intCast(w),
        .d = @intCast(d),
        .item_start = 0,
    }, cap, pairs, o.stream);
    return y;
}

fn sharedGrouped(o: Ops, e: Set, x: Tensor, rows: usize, d: usize, limit: f32) ops.Error!u64 {
    const hg = e.gate.exl3 orelse return error.BadShape;
    const hu = e.up.exl3 orelse return error.BadShape;
    const hd = e.down.exl3 orelse return error.BadShape;
    const w: usize = e.gate.n;
    const shared = try o.arena.of(f32, rows * d);
    const mark = o.arena.mark();
    defer o.arena.release(mark);
    const xg = try o.arena.take(rows * d * 2);
    const xu = try o.arena.take(rows * d * 2);
    const xd = try o.arena.take(rows * w * 2);
    _ = try pre.rotInGroupSubMs(o.l, .{
        .x = x.ptr,
        .x_kind = @backingInt(x.kind),
        .suh = .{ hg.suh, hu.suh, 0, 0 },
        .xh = .{ xg, xu, 0, 0 },
        .count = 2,
        .m = @intCast(rows),
        .k = @intCast(d),
        .m0 = 0,
    }, o.stream);
    const gu_st = storedMatrix(hg, d, w);
    _ = try pre.denseGateUpSubMs(o.l, hg.halves, .{
        .xg = xg,
        .xu = xu,
        .tg = hg.trellis,
        .tu = hu.trellis,
        .stride_k = @intCast(gu_st.stride_k),
        .stride_nb = @intCast(gu_st.stride_nb),
        .svh_g = hg.svh,
        .svh_u = hu.svh,
        .suh_d = hd.suh,
        .xd = xd,
        .m = @intCast(rows),
        .k = @intCast(d),
        .n = @intCast(w),
        .limit = limit,
        .act_mode = 3,
        .m0 = 0,
        .m_count = @intCast(rows),
        .nb0 = 0,
    }, o.stream);
    const dn_st = storedMatrix(hd, w, d);
    _ = try pre.denseSubMs(o.l, hd.halves, .{
        .mat = .{
            .xh = xd,
            .t = hd.trellis,
            .stride_k = @intCast(dn_st.stride_k),
            .stride_nb = @intCast(dn_st.stride_nb),
            .svh = hd.svh,
            .y = shared,
            .y_kind = 0,
            .n = @intCast(d),
        },
        .m = @intCast(rows),
        .k = @intCast(w),
        .m0 = 0,
        .m_count = @intCast(rows),
        .nb0 = 0,
    }, o.stream);
    return shared;
}

/// Opt-in W4A8 INT8 WMMA prefill path (gfx1201 only, bound at load via policy `exl3_int8=moe|on`, off by default).
pub fn runW4A8(o: Ops, kind: Kind, r: Routed, s: Stacks, x: Tensor, rows: usize) ops.Error!Tensor {
    if (r.remap != 0) return error.BadShape;
    const d = r.experts.dims;
    const experts = r.count();
    if (!fitsGrouped(s.routed, experts, d)) return error.BadShape;
    const slots = r.top_k + 1;
    const pairs = rows * slots;
    const pick = try o.arena.of(i32, pairs);
    const wts = try o.arena.of(f32, pairs);
    try routeAndSelect(o, r, x, rows, d, pick, wts, slots);
    const y_kind: c_int = if (kind == .bf16) 2 else 0;
    const use_shared_w4a8 = fitsGrouped(s.shared, 1, d) and r.experts.limit == 0 and kind == .bf16;
    const y = try routedW4A8(o, s.routed, x, pick, pairs, slots, experts, d, r.experts.limit, y_kind);
    const shared = if (use_shared_w4a8)
        try sharedW4A8(o, s.shared, x, rows, d, 0)
    else if (fitsGrouped(s.shared, 1, d))
        try sharedGrouped(o, s.shared, x, rows, d, r.experts.limit)
    else
        try setScalar(o, s.shared, x, 0, rows, 1);
    const out: Tensor = .{ .ptr = try o.arena.take(rows * d * kind.size()), .kind = kind };
    if (kind != .f16) {
        _ = try pre.moeCombineSubMs(o.l, y, y_kind, wts, shared, out.ptr, @backingInt(kind), rows, r.top_k, slots, d, o.stream);
    } else {
        try o.moeCombineGate(y, wts, shared, out, rows, slots, d, 0, 0);
    }
    return out;
}

fn routedW4A8(o: Ops, e: Set, x: Tensor, pick: u64, pairs: usize, slots: usize, experts: usize, d: usize, limit: f32, y_kind: c_int) ops.Error!u64 {
    return routedW4A8Impl(o, e, x, pick, pairs, slots, experts, d, limit, y_kind, null);
}

fn routedW4A8Impl(o: Ops, e: Set, x: Tensor, pick: u64, pairs: usize, slots: usize, experts: usize, d: usize, limit: f32, y_kind: c_int, acc_hc: ?route.AccHcCtx) ops.Error!u64 {
    const hg = e.gate.exl3 orelse return error.BadShape;
    const hu = e.up.exl3 orelse return error.BadShape;
    const hd = e.down.exl3 orelse return error.BadShape;
    const w: usize = e.gate.n;
    const y_elem: usize = if (y_kind == 2) 2 else 4;
    const y = if (acc_hc == null) try o.arena.take(pairs * d * y_elem) else 0;
    const mark = o.arena.mark();
    defer o.arena.release(mark);
    const cap = pre.moeCapacity(pairs, experts, w4a8.moe_tile);
    const scratch = try o.arena.take(w4a8.routeScratchBytes(experts));
    const members = try o.arena.of(i32, pairs);
    const use_tok_rot = x.kind == .bf16 and d <= 2048 and d % 128 == 0 and (d != 2048 or pairs / slots < 512);
    const inv_pos = if (use_tok_rot) try o.arena.of(i32, pairs) else 0;
    const items = try o.arena.of(i32, cap * 3);
    const item_count = try o.arena.of(i32, 1);
    try w4a8.moeRouteFastInv(o.l, pick, pairs, experts, w4a8.moe_tile, scratch, members, inv_pos, items, item_count, cap, o.stream);
    const g_out = try o.arena.take(pairs * w * 2);
    const u_out = try o.arena.take(pairs * w * 2);
    {
        const gu_mark = o.arena.mark();
        defer o.arena.release(gu_mark);
        const xg_q = try o.arena.take(pairs * d);
        const xg_sc = try o.arena.of(f32, pairs);
        const xg_sm = try o.arena.of(f32, pairs);
        const xu_q = try o.arena.take(pairs * d);
        const xu_sc = try o.arena.of(f32, pairs);
        const xu_sm = try o.arena.of(f32, pairs);
        if (use_tok_rot) {
            _ = try w4a8_rot.moeRotInTokSubMs(o.l, .{
                .x = x.ptr,
                .pick = pick,
                .inv_pos = inv_pos,
                .suh_g = hg.suh,
                .suh_u = hu.suh,
                .xg_q = xg_q,
                .xg_scale = xg_sc,
                .xg_sum = xg_sm,
                .xu_q = xu_q,
                .xu_scale = xu_sc,
                .xu_sum = xu_sm,
                .m = @intCast(pairs / slots),
                .k = @intCast(d),
                .experts = @intCast(experts),
                .pick_stride = @intCast(slots),
                .top_k = @intCast(slots),
                .m0 = 0,
            }, o.stream);
        } else {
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
                .x_div = @intCast(slots),
                .item_start = 0,
            }, cap, pairs, o.stream);
        }
        const gu_st = storedMatrix(hg, d, w);
        const gu_se = exl3_launch.expertWords(hg.halves, d, w);
        _ = try w4a8_rot.moeGateUpSplitSubMs(o.l, hg.halves, .{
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
            .g_out = g_out,
            .u_out = u_out,
            .k = @intCast(d),
            .n = @intCast(w),
            .item_start = 0,
        }, cap, pairs, o.stream);
    }
    const xd_q = try o.arena.take(pairs * w);
    const xd_sc = try o.arena.of(f32, pairs);
    const xd_sm = try o.arena.of(f32, pairs);
    _ = try w4a8_rot.moeSiluRotInSubMs(o.l, .{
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
        .act_mode = 3,
        .item_start = 0,
    }, cap, pairs, o.stream);
    if (acc_hc) |ctx| {
        try route.downCombineAccHc(o, hd, xd_q, xd_sc, xd_sm, items, item_count, members, cap, pairs, slots, w, d, ctx);
        return 0;
    }
    const dn_st = storedMatrix(hd, w, d);
    const dn_se = exl3_launch.expertWords(hd.halves, w, d);
    _ = try w4a8.moeDownSubMs(o.l, hd.halves, .{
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
    return y;
}

fn sharedW4A8(o: Ops, e: Set, x: Tensor, rows: usize, d: usize, y_kind: c_int) ops.Error!u64 {
    const hg = e.gate.exl3 orelse return error.BadShape;
    const hu = e.up.exl3 orelse return error.BadShape;
    const hd = e.down.exl3 orelse return error.BadShape;
    const w: usize = e.gate.n;
    const shared = try o.arena.take(rows * d * (if (y_kind == 2) @as(usize, 2) else 4));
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
    const g_out: Tensor = .{ .ptr = try o.arena.take(rows * w * 2), .kind = .bf16 };
    const u_out: Tensor = .{ .ptr = try o.arena.take(rows * w * 2), .kind = .bf16 };
    const gu_st = storedMatrix(hg, d, w);
    try int8.denseGroup(o, hg.halves, .{
        .mats = .{
            .{ .xq = xg_q, .x_scale = xg_sc, .x_sum = xg_sm, .t = hg.trellis, .stride_k = @intCast(gu_st.stride_k), .stride_nb = @intCast(gu_st.stride_nb), .svh = hg.svh, .y = g_out.ptr, .y_kind = 2, .n = @intCast(w) },
            .{ .xq = xu_q, .x_scale = xu_sc, .x_sum = xu_sm, .t = hu.trellis, .stride_k = @intCast(gu_st.stride_k), .stride_nb = @intCast(gu_st.stride_nb), .svh = hu.svh, .y = u_out.ptr, .y_kind = 2, .n = @intCast(w) },
            undefined,
            undefined,
        },
        .count = 2,
        .m = @intCast(rows),
        .k = @intCast(d),
        .m0 = 0,
        .m_count = @intCast(rows),
        .nb0 = 0,
    }, &.{ hg, hu });
    const xd_q = try o.arena.take(rows * w);
    const xd_sc = try o.arena.of(f32, rows);
    const xd_sm = try o.arena.of(f32, rows);
    _ = try w4a8.siluRotInSubMs(o.l, g_out.ptr, u_out.ptr, 2, hd.suh, xd_q, xd_sc, xd_sm, rows, w, o.stream);
    const dn_st = storedMatrix(hd, w, d);
    try int8.dense(o, hd.halves, .{
        .mat = .{
            .xq = xd_q,
            .x_scale = xd_sc,
            .x_sum = xd_sm,
            .t = hd.trellis,
            .stride_k = @intCast(dn_st.stride_k),
            .stride_nb = @intCast(dn_st.stride_nb),
            .svh = hd.svh,
            .y = shared,
            .y_kind = y_kind,
            .n = @intCast(d),
        },
        .m = @intCast(rows),
        .k = @intCast(w),
        .m0 = 0,
        .m_count = @intCast(rows),
        .nb0 = 0,
    }, hd);
    return shared;
}

/// down(silu(gate) * up) for each pair (input row p / x_div, expert ids[p]): (pairs, D) fp32.
fn setScalar(o: Ops, e: Set, x: Tensor, ids: u64, pairs: usize, x_div: usize) ops.Error!u64 {
    const w: usize = e.gate.n;
    if (e.up.n != w or e.down.k != w) return error.BadShape;
    // gate and up side by side in a pair's row, as tf_moe_act reads them
    const both = try o.arena.of(f32, pairs * 2 * w);
    try exl3.routed(o, x, x_div, e.gate, ids, pairs, both, 2 * w);
    try exl3.routed(o, x, x_div, e.up, ids, pairs, both + w * 4, 2 * w);
    // the activation in fp16, the dtype EXL3's reference holds it in
    const act: Tensor = .{ .ptr = try o.arena.take(pairs * w * 2), .kind = .f16 };
    try o.moeAct(both, act, pairs, w, 0);
    const y = try o.arena.of(f32, pairs * e.down.n);
    try exl3.routed(o, act, 1, e.down, ids, pairs, y, e.down.n);
    return y;
}

test "moe_exl3 grouped prefill dispatch and counting scratch stays below scalar path" {
    const std = @import("std");
    const Arena = @import("arena.zig").Arena;
    const counting = @import("launches/util.zig").counting;
    const Launcher = @import("launches.zig").Launcher;
    const d: usize = 2048;
    const w: usize = 512;
    const experts: usize = 256;
    const stacks: Stacks = .{
        .routed = .{
            .gate = .{ .n = w, .k = d, .exl3 = .{ .trellis = 256, .suh = 256, .svh = 256, .halves = 8, .experts = experts } },
            .up = .{ .n = w, .k = d, .exl3 = .{ .trellis = 256, .suh = 256, .svh = 256, .halves = 8, .experts = experts } },
            .down = .{ .n = d, .k = w, .exl3 = .{ .trellis = 256, .suh = 256, .svh = 256, .halves = 8, .experts = experts } },
        },
        .shared = .{
            .gate = .{ .n = w, .k = d, .exl3 = .{ .trellis = 256, .suh = 256, .svh = 256, .halves = 12, .experts = 1 } },
            .up = .{ .n = w, .k = d, .exl3 = .{ .trellis = 256, .suh = 256, .svh = 256, .halves = 12, .experts = 1 } },
            .down = .{ .n = d, .k = w, .exl3 = .{ .trellis = 256, .suh = 256, .svh = 256, .halves = 12, .experts = 1 } },
        },
    };
    try std.testing.expect(fitsGrouped(stacks.routed, experts, d) and fitsGrouped(stacks.shared, 1, d) and !fitsGrouped(stacks.routed, experts + 1, d));
    const r: Routed = .{
        .rows32 = 256,
        .top_k = 8,
        .rows = experts + 1,
        .exact = true,
        .experts = .{ .fused = stacks.routed.gate, .down = stacks.routed.down, .count = experts, .width = w, .dims = d, .exl3 = stacks },
    };
    var l: Launcher = undefined;
    l.exl3_adapter = .{};
    var a_grp = Arena.counting();
    const o_grp: Ops = .{ .l = &l, .bf16 = true, .stream = counting, .arena = &a_grp, .prefill = true };
    _ = try run(o_grp, .bf16, r, stacks, .{ .ptr = 256, .kind = .bf16 }, 512);
    var a_sca = Arena.counting();
    const o_sca: Ops = .{ .l = &l, .bf16 = true, .stream = counting, .arena = &a_sca, .prefill = false };
    _ = try run(o_sca, .bf16, r, stacks, .{ .ptr = 256, .kind = .bf16 }, 512);
    l.exl3_adapter = w4a8.Adapter.bind(.moe, true);
    var a_w8 = Arena.counting();
    const o_w8: Ops = .{ .l = &l, .bf16 = true, .stream = counting, .arena = &a_w8, .prefill = true };
    _ = try run(o_w8, .bf16, r, stacks, .{ .ptr = 256, .kind = .bf16 }, 512);
    try std.testing.expect(a_grp.peak > 0 and a_grp.peak < a_sca.peak);
    try std.testing.expect(a_w8.peak > 0 and a_w8.peak < a_grp.peak);
    // Adapter binding off gfx1201 forces W4A8 off even if requested.
    try std.testing.expect(!w4a8.Adapter.bind(.on, false).moeInt8());
    try std.testing.expect(!w4a8.Adapter.bind(.on, false).denseInt8());
}
