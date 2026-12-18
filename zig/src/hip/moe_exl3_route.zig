//! The EXL3 MoE router + top-k + L3-pinned int32 atomic down-combine helper for W4A8 HC prefill.
const ops = @import("ops/ops.zig");
const exl3_launch = @import("launches/exl3.zig");
const w4a8_rot = @import("launches/exl3_w4a8_rot.zig");
const Routed = @import("moe.zig").Routed;

const Ops = ops.Ops;
const Tensor = ops.Tensor;
const Kind = ops.Kind;

/// The fused W4A8 router-select fits: int8 MoE on wmma12, bf16 rows, D % 16 == 0, at most 256 experts and top-31.
pub fn canRouterSelect(o: Ops, x: Tensor, experts: usize, d: usize, top_k: usize) bool {
    return o.l.exl3_adapter.moeInt8() and o.l.exl3_adapter.wmma12 and experts >= 1 and experts <= 256 and
        d > 0 and d % 16 == 0 and top_k >= 1 and top_k <= 31 and x.kind == .bf16;
}

/// Router logits and top-k picks/weights for `rows` rows into `pick`/`wts` (`pick_stride` picks a row).
pub fn routeAndSelect(o: Ops, r: Routed, x: Tensor, rows: usize, d: usize, pick: u64, wts: u64, pick_stride: usize) ops.Error!void {
    const experts = r.count();
    const slots = r.top_k + 1;
    if (canRouterSelect(o, x, experts, d, r.top_k)) {
        if (rows > 16 and rows <= 512 and r.bf16_exact and d % 128 == 0) {
            // prefill split (logits GEMM + select), bit-exact with the 1-term bf16 kernel. Measured faster only for M <= 512 (M=2048: 157 us vs 81 us).
            const logits = try o.arena.of(f32, rows * (experts + 1));
            try w4a8_rot.routerSelectSplit(o.l, .{
                .x = x.ptr,
                .rows32 = r.rows32,
                .rows16 = 0,
                .pick = pick,
                .wts = wts,
                .shared_wt = 0,
                .kind = @backingInt(x.kind),
                .m = @intCast(rows),
                .k = @intCast(d),
                .experts = @intCast(experts),
                .top_k = @intCast(r.top_k),
                .pick_stride = @intCast(pick_stride),
                .wts_stride = @intCast(slots),
                .m0 = 0,
                .m_count = @intCast(rows),
            }, logits, o.stream);
            return;
        }
        try w4a8_rot.routerSelectFast(o.l, .{
            .x = x.ptr,
            .rows32 = r.rows32,
            .rows16 = 0,
            .pick = pick,
            .wts = wts,
            .shared_wt = 0,
            .kind = @backingInt(x.kind),
            .m = @intCast(rows),
            .k = @intCast(d),
            .experts = @intCast(experts),
            .top_k = @intCast(r.top_k),
            .pick_stride = @intCast(pick_stride),
            .wts_stride = @intCast(slots),
            .m0 = 0,
            .m_count = @intCast(rows),
        }, r.bf16_exact, o.stream);
        return;
    }
    if (pick_stride < slots) return error.BadShape;
    const logits = try o.arena.of(f32, rows * r.rows);
    try o.moeRouterRows(x, r.rows32, r.rows16, logits, rows, d, r.rows);
    try o.moeSelect(logits, pick, wts, null, 0, rows, experts, r.top_k);
}

pub const AccHcCtx = struct {
    wts: u64,
    wts_stride: usize,
    shared: u64,
    shared_kind: c_int,
    kind: Kind,
    hc: @import("moe_exl3.zig").HcTarget,
};

/// L3-pinned nb-sliced int32 atomic moe_down interleaved with slim HC combine (zeroes acc once, reuses across slices).
pub fn downCombineAccHc(
    o: Ops,
    hd: @import("core").quant.exl3.Matrix,
    xd_q: u64,
    xd_sc: u64,
    xd_sm: u64,
    items: u64,
    item_count: u64,
    members: u64,
    cap: usize,
    pairs: usize,
    slots: usize,
    w: usize,
    d: usize,
    ctx: AccHcCtx,
) ops.Error!void {
    const rows = pairs / slots;
    const slab = w4a8_rot.moeAccSlabLayout(rows, d);
    const nb_slice = slab.nb_slice;
    const base = try o.arena.take(slab.total_bytes);
    const acc = base + slab.acc_off;
    const ovf_log = base + slab.log_off;
    const ovf_row = base + slab.row_off;
    const ovf_count = base + slab.count_off;
    const dn_st = @import("ops/exl3.zig").storedMatrix(hd, w, d);
    const dn_se = exl3_launch.expertWords(hd.halves, w, d);
    _ = try w4a8_rot.moeDownCombineI32SubMs(o.l, hd.halves, .{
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
        .wts = ctx.wts,
        .svh_d = hd.svh,
        .acc = acc,
        .ovf_log = ovf_log,
        .ovf_row = ovf_row,
        .ovf_count = ovf_count,
        .k = @intCast(w),
        .d = @intCast(d),
        .m = @intCast(rows),
        .top_k = @intCast(slots),
        .wts_stride = @intCast(ctx.wts_stride),
        .nb0 = 0,
        .nb_slice = @intCast(nb_slice),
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
        .top_k = @intCast(slots),
        .wts_stride = @intCast(ctx.wts_stride),
        .d = @intCast(d),
        .streams = @intCast(ctx.hc.streams),
        .nb0 = 0,
        .nb_slice = @intCast(nb_slice),
        .m0 = 0,
        .h_row_stride = @intCast(ctx.hc.h_row_stride),
        .h_stream_stride = @intCast(ctx.hc.h_stream_stride),
    }, cap, pairs, o.stream);
}
