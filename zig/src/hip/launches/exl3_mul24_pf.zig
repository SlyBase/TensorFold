//! Prefill and prepack HIP launches for EXL3-INT8 (mul24 = 0x00DCD12D).

const Launcher = @import("../launches.zig").Launcher;
const runtime = @import("../runtime.zig");
const util = @import("util.zig");
const w4a8 = @import("exl3_w4a8.zig");
const w4a8_rot = @import("exl3_w4a8_rot.zig");
const ptw1 = @import("exl3_w4a8_ptw1.zig");
const m24 = @import("exl3_mul24.zig");

const S = util.S;
const Args = util.Args;
const Error = util.Error;
const dim = util.dim;
const cdiv = util.cdiv;
const invalid = util.invalid;
const most_yz: usize = 65535;
const dense_bm = m24.dense_bm;
const dense_nb_slice = m24.dense_nb_slice;
const moe_bm_q = m24.moe_bm_q;
/// Prefill pair counts up to this use the small-M down kernel (<= 128 tokens at top-8).
const moe_dn_small_pairs_max: usize = 1024;
const widthIdx = m24.widthIdx;
const DenseF16Args = m24.DenseF16Args;
const MoeGuF16Args = m24.MoeGuF16Args;
const MoeDnF16Args = m24.MoeDnF16Args;

pub fn prepackNbGroup(l: *const Launcher, halves: u32, args: ptw1.PrepackGroupArgs, s: S) Error!void {
    if (!l.dense.wmma12) return invalid("exl3_mul24 arch");
    const wi = widthIdx(halves) orelse return invalid("exl3_mul24 width");
    var tot_nb: usize = 0;
    for (0..@intCast(args.count)) |i| tot_nb += @intCast(args.n_nb[i]);
    if (tot_nb == 0 or args.n_k32 <= 0) return invalid("exl3_mul24 prepack");
    var a: Args = .{};
    try a.add(args);
    try l.go(l.exl3_mul24.prepack_nb_group[wi], dim(@as(usize, @intCast(args.n_k32)), tot_nb, 1), dim(256, 1, 1), 0, s, &a);
}

pub fn prepackF16NbGroup(l: *const Launcher, halves: u32, args: ptw1.PrepackF16GroupArgs, s: S) Error!void {
    if (!l.dense.wmma12) return invalid("exl3_mul24 arch");
    const wi = widthIdx(halves) orelse return invalid("exl3_mul24 width");
    var tot_nb: usize = 0;
    for (0..@intCast(args.count)) |i| tot_nb += @intCast(args.n_nb[i]);
    if (tot_nb == 0 or args.n_k16 <= 0) return invalid("exl3_mul24 prepack_f16");
    var a: Args = .{};
    try a.add(args);
    try l.go(l.exl3_mul24.prepack_f16_nb_group[wi], dim(@as(usize, @intCast(args.n_k16)), tot_nb, 1), dim(256, 1, 1), 0, s, &a);
}

pub fn denseWideSubMs(l: *const Launcher, halves: u32, a: w4a8.DenseArgs, s: S) Error!void {
    if (!l.dense.wmma12) return invalid("exl3_mul24 arch");
    const m_total: usize = @intCast(a.m_count);
    const n: usize = @intCast(a.mat.n);
    const k: usize = @intCast(a.k);
    const nb = n / 128;
    const out_b: usize = if (a.mat.y_kind == 0) 4 else 2;
    const m_slice = ptw1.subMsRowSlice(m_total, n, k, halves, out_b, ptw1.sub_ms_target * 2.0);
    const use_wide = nb >= 2 and k % 64 == 0;
    const fn_h = if (use_wide) l.exl3_mul24.dense_i8_wide else l.exl3_mul24.dense_i8_nb128;
    const gx = if (use_wide) cdiv(nb, 2) else nb;
    const tpb: usize = if (use_wide) 512 else 256;
    var r: usize = @intCast(a.m0);
    const r_end = r + m_total;
    while (r < r_end) : (r += m_slice) {
        var cur = a;
        cur.m0 = @intCast(r);
        cur.m_count = @intCast(@min(m_slice, r_end - r));
        var args: Args = .{};
        try args.add(cur);
        try l.go(fn_h, dim(gx, cdiv(@as(usize, @intCast(cur.m_count)), dense_bm), 1), dim(tpb, 1, 1), 0, s, &args);
    }
}

pub fn denseGroupWideSubMs(l: *const Launcher, halves: u32, a: w4a8.DenseGroupArgs, s: S) Error!void {
    if (!l.dense.wmma12) return invalid("exl3_mul24 arch");
    const k: usize = @intCast(a.k);
    var n_total: usize = 0;
    var pairs_total: usize = 0;
    var nb_total: usize = 0;
    for (0..@intCast(a.count)) |i| {
        const ni: usize = @intCast(a.mats[i].n);
        n_total += ni;
        nb_total += ni / 128;
        pairs_total += cdiv(ni / 128, 2);
    }
    const m_total: usize = @intCast(a.m_count);
    const m_slice = ptw1.subMsRowSlice(m_total, n_total, k, halves, 2, ptw1.sub_ms_target * 2.0);
    const use_wide = nb_total >= 2 and k % 64 == 0;
    const fn_h = if (use_wide) l.exl3_mul24.dense_i8_group_wide else l.exl3_mul24.dense_i8_group_nb128;
    const gx = if (use_wide) pairs_total else nb_total;
    const tpb: usize = if (use_wide) 512 else 256;
    var r: usize = @intCast(a.m0);
    const r_end = r + m_total;
    while (r < r_end) : (r += m_slice) {
        var cur = a;
        cur.m0 = @intCast(r);
        cur.m_count = @intCast(@min(m_slice, r_end - r));
        var args: Args = .{};
        try args.add(cur);
        try l.go(fn_h, dim(gx, cdiv(@as(usize, @intCast(cur.m_count)), dense_bm), 1), dim(tpb, 1, 1), 0, s, &args);
    }
}

pub fn denseHcWideSubMs(l: *const Launcher, halves: u32, a: ptw1.DenseHcArgs, s: S) Error!void {
    if (!l.dense.wmma12) return invalid("exl3_mul24 arch");
    const m_total: usize = @intCast(a.m_count);
    const n: usize = @intCast(a.n);
    const k: usize = @intCast(a.k);
    const out_b: usize = @as(usize, @intCast(a.streams)) * 4;
    const m_slice = ptw1.subMsRowSlice(m_total, n, k, halves, out_b, ptw1.sub_ms_target * 2.0);
    const gx = cdiv(n / 128, 2);
    var r: usize = @intCast(a.m0);
    const r_end = r + m_total;
    while (r < r_end) : (r += m_slice) {
        var cur = a;
        cur.m0 = @intCast(r);
        cur.m_count = @intCast(@min(m_slice, r_end - r));
        var args: Args = .{};
        try args.add(cur);
        try l.go(l.exl3_mul24.dense_hc_i8_wide, dim(gx, cdiv(@as(usize, @intCast(cur.m_count)), dense_bm), 1), dim(512, 1, 1), 0, s, &args);
    }
}

pub fn denseF16SubMs(l: *const Launcher, halves: u32, a: DenseF16Args, s: S) Error!void {
    if (!l.dense.wmma12) return invalid("exl3_mul24 arch");
    const wi = widthIdx(halves) orelse return invalid("exl3_mul24 width");
    const m: usize = @intCast(a.m);
    const k: usize = @intCast(a.k);
    const n: usize = @intCast(a.n);
    const nb_tot = n / 128;
    const row_step = w4a8.subMsRowSlice(m, n, k, halves, 2, w4a8.sub_ms_target);
    const nb_step = w4a8.subMsNBlockSlice(@min(m, row_step), nb_tot, k, halves, 2, w4a8.sub_ms_target);
    var r0: usize = 0;
    while (r0 < m) : (r0 += row_step) {
        const mc = @min(row_step, m - r0);
        var nb0: usize = 0;
        while (nb0 < nb_tot) : (nb0 += nb_step) {
            const nbc = @min(nb_step, nb_tot - nb0);
            var cur = a;
            cur.m0 = @intCast(r0);
            cur.m_count = @intCast(mc);
            cur.nb0 = @intCast(nb0);
            var args: Args = .{};
            try args.add(cur);
            try l.go(l.exl3_mul24.dense_f16[wi], dim(nbc, cdiv(mc, dense_bm), 1), dim(256, 1, 1), 0, s, &args);
        }
    }
}

/// split-K shared-expert dense: int32 partial sums (atomics) + one epilog kernel. Must match Exl3M24SkArgs in exl3_mul24_i8.hpp.
pub const SkArgs = extern struct {
    mats: [w4a8.max_group]w4a8.DenseMat,
    count: c_int,
    m: c_int,
    k: c_int,
    m0: c_int,
    m_count: c_int,
    splits: c_int,
    acc: u64,
    acc_stride: i64,
};

/// Wave-fill target (WGs) for the split-K shared-expert dense kernel (64 CUs x 2).
const sk_target_wgs: usize = 128;
const sk_max_splits: usize = 16;

/// Largest power-of-two split <= sk_max_splits with k % (64 * split) == 0 that brings `base_wgs` toward sk_target_wgs.
pub fn skSplits(k: usize, base_wgs: usize) usize {
    var sk: usize = 1;
    while (sk < sk_max_splits and base_wgs * sk < sk_target_wgs and k % (64 * sk * 2) == 0) sk *= 2;
    return sk;
}

pub fn zeroAsync(l: *const Launcher, ptr: u64, bytes: usize, s: S) Error!void {
    if (s != util.counting and bytes != 0) try runtime.check(l.r.api.hipMemsetAsync(@ptrFromInt(ptr), 0, bytes, s));
}

/// Caller zeroes `acc` (count * acc_stride i32) first. All mats share n, k, m; a.splits is chosen here.
pub fn denseI8SplitKSubMs(l: *const Launcher, halves: u32, a: SkArgs, s: S) Error!void {
    if (!l.dense.wmma12) return invalid("exl3_mul24 arch");
    const wi = widthIdx(halves) orelse return invalid("exl3_mul24 width");
    const n: usize = @intCast(a.mats[0].n);
    const k: usize = @intCast(a.k);
    const cnt: usize = @intCast(a.count);
    if (cnt == 0 or cnt > w4a8.max_group or n % 128 != 0 or k % 64 != 0) return invalid("exl3_mul24 sk shape");
    const nb = n / 128;
    const mt = cdiv(@as(usize, @intCast(a.m_count)), dense_bm);
    var cur = a;
    cur.splits = @intCast(skSplits(k, nb * mt * cnt));
    var args: Args = .{};
    try args.add(cur);
    try l.go(l.exl3_mul24.dense_i8_sk[wi], dim(nb, mt, cnt * @as(usize, @intCast(cur.splits))), dim(256, 1, 1), 0, s, &args);
    try l.go(l.exl3_mul24.dense_i8_sk_epi, dim(cdiv(@as(usize, @intCast(cur.m_count)), 8), nb, cnt), dim(256, 1, 1), 0, s, &args);
}

pub fn denseI8SubMs(l: *const Launcher, halves: u32, a: w4a8.DenseArgs, s: S) Error!void {
    if (!l.dense.wmma12) return invalid("exl3_mul24 arch");
    const wi = widthIdx(halves) orelse return invalid("exl3_mul24 width");
    const m: usize = @intCast(a.m);
    const k: usize = @intCast(a.k);
    const n: usize = @intCast(a.mat.n);
    const nb_tot = n / 128;
    const row_step = w4a8.subMsRowSlice(m, n, k, halves, 2, w4a8.sub_ms_target);
    const nb_step = w4a8.subMsNBlockSlice(@min(m, row_step), nb_tot, k, halves, 2, w4a8.sub_ms_target);
    var r0: usize = 0;
    while (r0 < m) : (r0 += row_step) {
        const mc = @min(row_step, m - r0);
        var nb0: usize = 0;
        while (nb0 < nb_tot) : (nb0 += nb_step) {
            const nbc = @min(nb_step, nb_tot - nb0);
            var cur = a;
            cur.m0 = @intCast(r0);
            cur.m_count = @intCast(mc);
            cur.nb0 = @intCast(nb0);
            var args: Args = .{};
            try args.add(cur);
            try l.go(l.exl3_mul24.dense_i8[wi], dim(nbc, cdiv(mc, dense_bm), 1), dim(256, 1, 1), 0, s, &args);
        }
    }
}

pub fn moeGuF16SubMs(l: *const Launcher, halves: u32, a: MoeGuF16Args, cap: usize, pairs: usize, s: S) Error!void {
    if (!l.dense.wmma12) return invalid("exl3_mul24 arch");
    const wi = widthIdx(halves) orelse return invalid("exl3_mul24 width");
    const n: usize = @intCast(a.n);
    const k: usize = @intCast(a.k);
    const step = w4a8.subMsItemSlice(cap, pairs, n, k, halves, 2, 2, w4a8.sub_ms_target);
    var item0: usize = 0;
    while (item0 < cap) : (item0 += step) {
        const ic = @min(step, cap - item0);
        var cur = a;
        cur.item_start = @intCast(item0);
        var args: Args = .{};
        try args.add(cur);
        try l.go(l.exl3_mul24.moe_gu_f16[wi], dim(n / 128, ic, 1), dim(256, 1, 1), 0, s, &args);
    }
}

pub fn moeDnF16SubMs(l: *const Launcher, halves: u32, a: MoeDnF16Args, cap: usize, pairs: usize, s: S) Error!void {
    if (!l.dense.wmma12) return invalid("exl3_mul24 arch");
    const wi = widthIdx(halves) orelse return invalid("exl3_mul24 width");
    const d: usize = @intCast(a.d);
    const k: usize = @intCast(a.k);
    const step = w4a8.subMsItemSlice(cap, pairs, d, k, halves, 1, 4, w4a8.sub_ms_target);
    var item0: usize = 0;
    while (item0 < cap) : (item0 += step) {
        const ic = @min(step, cap - item0);
        var cur = a;
        cur.item_start = @intCast(item0);
        var args: Args = .{};
        try args.add(cur);
        try l.go(l.exl3_mul24.moe_dn_f16[wi], dim(d / 128, ic, 1), dim(256, 1, 1), 0, s, &args);
    }
}

pub fn moeGuI8SubMs(l: *const Launcher, halves: u32, a: w4a8.MoeGateUpArgs, cap: usize, pairs: usize, s: S) Error!void {
    if (!l.dense.wmma12) return invalid("exl3_mul24 arch");
    const wi = widthIdx(halves) orelse return invalid("exl3_mul24 width");
    const n: usize = @intCast(a.n);
    const k: usize = @intCast(a.k);
    const step = w4a8.subMsItemSlice(cap, pairs, n, k, halves, 2, 2, w4a8.sub_ms_target);
    var item0: usize = 0;
    while (item0 < cap) : (item0 += step) {
        const ic = @min(step, cap - item0);
        var cur = a;
        cur.item_start = @intCast(item0);
        var args: Args = .{};
        try args.add(cur);
        try l.go(l.exl3_mul24.moe_gu_i8[wi], dim(n / 128, ic, 1), dim(512, 1, 1), 0, s, &args);
    }
}

pub fn moeGuFusedI8SubMs(l: *const Launcher, halves: u32, a: w4a8.MoeGateUpArgs, cap: usize, pairs: usize, s: S) Error!void {
    if (!l.dense.wmma12) return invalid("exl3_mul24 arch");
    const wi = widthIdx(halves) orelse return invalid("exl3_mul24 width");
    const n: usize = @intCast(a.n);
    const k: usize = @intCast(a.k);
    const step = w4a8.subMsItemSlice(cap, pairs, n, k, halves, 2, 2, w4a8.sub_ms_target);
    const fn_h = if (halves == 8) l.exl3_mul24.moe_gu_fused_i8_k8 else l.exl3_mul24.moe_gu_i8[wi];
    var item0: usize = 0;
    while (item0 < cap) : (item0 += step) {
        const ic = @min(step, cap - item0);
        var cur = a;
        cur.item_start = @intCast(item0);
        var args: Args = .{};
        try args.add(cur);
        const gx = if (halves == 8) 2 * cdiv(n / 128, 2) else n / 128;
        try l.go(fn_h, dim(gx, ic, 1), dim(512, 1, 1), 0, s, &args);
    }
}

pub fn moeRotInTokSubMs(l: *const Launcher, a: w4a8_rot.MoeRotInTokArgs, s: S) Error!usize {
    if (!l.dense.wmma12) return invalid("exl3_mul24 arch");
    const m: usize = @intCast(a.m);
    const k: usize = @intCast(a.k);
    const top_k: usize = @intCast(a.top_k);
    const mats: usize = if (a.xu_q != 0) 2 else 1;
    const bytes_per_tok = @as(f64, @floatFromInt(k * (2 + mats * top_k)));
    const est_ms = w4a8.estimateMs(0, @as(f64, @floatFromInt(m)) * bytes_per_tok);
    const raw_step = if (est_ms <= w4a8.sub_ms_target or m <= 1024)
        m
    else
        @max(512, cdiv(m, @as(usize, @intFromFloat(@ceil(est_ms / w4a8.sub_ms_target)))));
    var launches: usize = 0;
    var m0: usize = 0;
    while (m0 < m) : (m0 += raw_step) {
        var cur = a;
        cur.m0 = @intCast(m0);
        var args: Args = .{};
        try args.add(cur);
        try l.go(l.exl3_mul24.moe_rot_in_tok, dim(@min(raw_step, m - m0), 1, 1), dim(128, 1, 1), 0, s, &args);
        launches += 1;
    }
    return launches;
}

pub fn moeDnI8SubMs(l: *const Launcher, halves: u32, a: w4a8.MoeDownArgs, cap: usize, pairs: usize, s: S) Error!void {
    if (!l.dense.wmma12) return invalid("exl3_mul24 arch");
    const wi = widthIdx(halves) orelse return invalid("exl3_mul24 width");
    const d: usize = @intCast(a.d);
    const k: usize = @intCast(a.k);
    const step = w4a8.subMsItemSlice(cap, pairs, d, k, halves, 1, 4, w4a8.sub_ms_target);
    var item0: usize = 0;
    while (item0 < cap) : (item0 += step) {
        const ic = @min(step, cap - item0);
        var cur = a;
        cur.item_start = @intCast(item0);
        var args: Args = .{};
        try args.add(cur);
        try l.go(l.exl3_mul24.moe_dn_i8[wi], dim(d / 128, ic, 1), dim(256, 1, 1), 0, s, &args);
    }
}

pub fn moeGuSplitI8SubMs(l: *const Launcher, halves: u32, a: w4a8_rot.MoeGateUpSplitArgs, cap: usize, pairs: usize, s: S) Error!void {
    if (!l.dense.wmma12) return invalid("exl3_mul24 arch");
    const wi = widthIdx(halves) orelse return invalid("exl3_mul24 width");
    const n: usize = @intCast(a.n);
    const k: usize = @intCast(a.k);
    const step = w4a8.subMsItemSlice(cap, pairs, n, k, halves, 2, 4, w4a8.sub_ms_target);
    var item0: usize = 0;
    while (item0 < cap) : (item0 += step) {
        const ic = @min(step, cap - item0);
        var cur = a;
        cur.item_start = @intCast(item0);
        var args: Args = .{};
        try args.add(cur);
        const gx = 2 * cdiv(n / 128, 2);
        const tpb: usize = 512;
        try l.go(l.exl3_mul24.moe_gu_split_i8[wi], dim(gx, ic, 1), dim(tpb, 1, 1), 0, s, &args);
    }
}

pub fn moeSiluRotInBf16SubMs(l: *const Launcher, a: w4a8_rot.MoeSiluRotArgs, cap: usize, pairs: usize, s: S) Error!void {
    if (!l.dense.wmma12) return invalid("exl3_mul24 arch");
    const n: usize = @intCast(a.n);
    const step = w4a8.subMsItemSlice(cap, pairs, n, 128, 8, 1, 4, w4a8.sub_ms_target);
    var item0: usize = 0;
    while (item0 < cap) : (item0 += step) {
        const ic = @min(step, cap - item0);
        var cur = a;
        cur.item_start = @intCast(item0);
        var args: Args = .{};
        try args.add(cur);
        try l.go(l.exl3_mul24.moe_silu_rot_in_bf16, dim(cdiv(moe_bm_q, 8), ic, 1), dim(256, 1, 1), 0, s, &args);
    }
}

pub fn moeDnI8QSubMs(l: *const Launcher, halves: u32, a: w4a8.MoeDownArgs, cap: usize, pairs: usize, s: S) Error!void {
    if (!l.dense.wmma12) return invalid("exl3_mul24 arch");
    const wi = widthIdx(halves) orelse return invalid("exl3_mul24 width");
    const d: usize = @intCast(a.d);
    const k: usize = @intCast(a.k);
    const step = w4a8.subMsItemSlice(cap, pairs, d, k, halves, 1, 4, w4a8.sub_ms_target);
    var item0: usize = 0;
    while (item0 < cap) : (item0 += step) {
        const ic = @min(step, cap - item0);
        var cur = a;
        cur.item_start = @intCast(item0);
        var args: Args = .{};
        try args.add(cur);
        const gx = cdiv(d / 128, 2);
        const tpb: usize = 512;
        try l.go(l.exl3_mul24.moe_dn_i8_q[wi], dim(gx, ic, 1), dim(tpb, 1, 1), 0, s, &args);
    }
}

pub fn moeDnCombineI32SubMs(
    l: *const Launcher,
    halves: u32,
    down: w4a8_rot.MoeDownAccArgs,
    comb: w4a8_rot.MoeCombineI32Args,
    max_items: usize,
    pairs: usize,
    s: S,
) Error!void {
    if (!l.dense.wmma12) return invalid("exl3_mul24 arch");
    const wi = widthIdx(halves) orelse return invalid("exl3_mul24 width");
    const rows: usize = @intCast(down.m);
    const d: usize = @intCast(down.d);
    const nb_tot = d / 128;
    const slab = w4a8_rot.moeAccSlabLayout(rows, d);
    const nb_slice = slab.nb_slice;
    if (s != util.counting and slab.zero_bytes != 0)
        try runtime.check(l.r.api.hipMemsetAsync(@ptrFromInt(down.acc), 0, slab.zero_bytes, s));
    var nb0: usize = 0;
    var slice_idx: usize = 0;
    while (nb0 < nb_tot) : ({
        nb0 += nb_slice;
        slice_idx += 1;
    }) {
        const cur = @min(nb_slice, nb_tot - nb0);
        const islice = w4a8.subMsItemSlice(max_items, pairs, cur * 128, @intCast(down.k), halves, 1, 1, w4a8.sub_ms_target);
        var start: usize = @intCast(down.item_start);
        const stop = start + max_items;
        while (start < stop) : (start += islice) {
            var da = down;
            da.nb0 = @intCast(nb0);
            da.nb_slice = @intCast(cur);
            da.item_start = @intCast(start);
            da.slice_idx = @intCast(slice_idx);
            var a: Args = .{};
            try a.add(da);
            if (pairs <= moe_dn_small_pairs_max and @as(usize, @intCast(down.k)) % 128 == 0) {
                // small-M down: 1 nb block per WG, 256 threads, ~8 KiB LDS (bit-identical integer accumulation).
                try l.go(l.exl3_mul24.moe_dn_acc_small[wi], dim(cur, @min(islice, stop - start), 1), dim(256, 1, 1), 0, s, &a);
                continue;
            }
            const gx = cdiv(cur, 2);
            const tpb: usize = 512;
            try l.go(l.exl3_mul24.moe_dn_acc_i8[wi], dim(gx, @min(islice, stop - start), 1), dim(tpb, 1, 1), 0, s, &a);
        }
        const comb_bytes = @as(f64, @floatFromInt(rows * cur * 128)) * (2.0 * @as(f64, @floatFromInt(comb.streams)) * 2.0 + 6.0);
        const comb_est = w4a8.estimateMs(0, comb_bytes);
        const raw_r = if (comb_est <= w4a8.sub_ms_target or rows <= 256)
            rows
        else
            @max(256, cdiv(rows, @as(usize, @intFromFloat(@ceil(comb_est / w4a8.sub_ms_target)))));
        const rslice = @min(most_yz, raw_r);
        var r: usize = 0;
        while (r < rows) : (r += rslice) {
            var ca = comb;
            ca.nb0 = @intCast(nb0);
            ca.nb_slice = @intCast(cur);
            ca.m0 = @intCast(r);
            ca.slice_idx = @intCast(slice_idx);
            try w4a8_rot.moeCombineHcI32(l, ca, @min(rslice, rows - r), s);
        }
    }
}

/// Test hook: one launch of the wide (512T) or small-M (256T) int32-acc MoE down kernel over `nb_slice` nb blocks and `items` items.
pub fn moeDnAccDirect(l: *const Launcher, halves: u32, small: bool, down: w4a8_rot.MoeDownAccArgs, items: usize, s: S) Error!void {
    const wi = widthIdx(halves) orelse return invalid("exl3_mul24 width");
    var a: Args = .{};
    try a.add(down);
    const nbs: usize = @intCast(down.nb_slice);
    if (small) {
        try l.go(l.exl3_mul24.moe_dn_acc_small[wi], dim(nbs, items, 1), dim(256, 1, 1), 0, s, &a);
    } else {
        try l.go(l.exl3_mul24.moe_dn_acc_i8[wi], dim(cdiv(nbs, 2), items, 1), dim(512, 1, 1), 0, s, &a);
    }
}
