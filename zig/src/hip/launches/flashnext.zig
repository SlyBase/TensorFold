//! Flash Next's launches: stream norms, gates and mixes, the n-gram gate, conv and hashes, indexer, sparse attention.

const Launcher = @import("../launches.zig").Launcher;
const Module = @import("../module.zig").Module;
const Function = @import("../module.zig").Function;
const std = @import("std");
const kernels = @import("../kernels.zig");
const util = @import("util.zig");
const idx = @import("flashnext_idx.zig");
const decode = @import("flashnext_decode.zig");
const S = util.S;
const P = util.P;
const C = util.C;
const F = util.F;
const CF = util.CF;
const I = util.I;
const CI = util.CI;
const Args = util.Args;
const Error = util.Error;
const ad = util.ad;
const dim = util.dim;
const cdiv = util.cdiv;

pub const idxPool = idx.idxPool;
pub const idxPoolAt = idx.idxPoolAt;
pub const idxPoolStrided = idx.idxPoolStrided;
pub const idxUpdateAt = idx.idxUpdateAt;
pub const idxScores = idx.idxScores;
pub const idxSelect = idx.idxSelect;
pub const idxSelectWork = idx.idxSelectWork;
pub const idx_sel_work_bytes = idx.sel_work_bytes;
pub const kvWriteBlk = idx.kvWriteBlk;
pub const kvResolve = idx.kvResolve;
pub const kvGather = idx.kvGather;
pub const kvMark = idx.kvMark;
pub const kvStage = idx.kvStage;
pub const sparseAttentionGated = decode.sparseAttentionGated;
pub const sparsePrepAt = decode.sparsePrepAt;
pub const FnSparseSlot = decode.FnSparseSlot;
pub const sparsePrepBatch = decode.sparsePrepBatch;
pub const idxScoresBatchBf16 = decode.idxScoresBatchBf16;
pub const sparseAttentionGatedBatch = decode.sparseAttentionGatedBatch;
pub const pleConvBatchBf16 = decode.pleConvBatchBf16;
pub const sparsePrepQkvAt = decode.sparsePrepQkvAt;
pub const sparsePrepIdxAt = decode.sparsePrepIdxAt;
pub const FnSparsePrepIdxArgs = decode.FnSparsePrepIdxArgs;
pub const sparsePrepIdxSelBf16 = decode.sparsePrepIdxSelBf16;

pub const Fns = struct {
    hc_norm: Function,
    hc_norm_bf16: Function,
    hc_gates: Function,
    rms_wide: Function,
    rms_wide_planar: Function,
    rms_wide_waves: Function,
    rms_wide_apply: Function,
    hc_mix: Function,
    ple_gate: Function,
    ple_conv: Function,
    ple_conv_bf16: Function,
    ple_shift: Function,
    ngram_ids: Function,
    qk_mrope: Function,
    idx_pool: Function,
    idx_pool_strided: Function,
    idx_update_at: Function,
    idx_pool_mrope: Function,
    idx_pool_strided_mrope: Function,
    idx_update_at_mrope: Function,
    idx_scores: Function,
    idx_scores_bf16_128_h4: Function,
    idx_select: Function,
    idx_select_1wg: Function,
    idx_sel_k1: Function,
    idx_sel_k2: Function,
    idx_sel_k3: Function,
    kv_write_blk: Function,
    kv_resolve: Function,
    kv_gather: Function,
    kv_mark: Function,
    kv_stage: Function,
    sparse_parts: [2]Function, // groups of up to 6 and up to 12 query heads
    sparse_lanes: [3][2]Function, // groups of up to 6, 8, and 12 query heads x fp16/bf16 caches
    sparse_vreg1: [2]Function, // gfx12 VREG1 WMMA (gqa=8, hd=256) x fp16/bf16 caches
    sparse_vreg1_gate: [2]Function, // 1-launch 8-wave cooperative VREG1 + dynamic eff_parts + Last-Split gate
    sparse_merge: Function,
    sparse_merge_vec: Function,
    sparse_prep_at: Function,
    sparse_prep_batch: Function,
    idx_scores_batch_bf16_128_h4: Function,
    sparse_vreg1_gate_batch: [2]Function,
    ple_conv_batch_bf16: Function,
    sparse_prep_idx_sel_bf16: Function,

    pub fn load(m: Module) Error!Fns {
        return .{
            .hc_norm = try m.function("tf_fn_hc_norm"),
            .hc_norm_bf16 = try m.function("tf_fn_hc_norm_bf16"),
            .hc_gates = try m.function("tf_fn_hc_gates"),
            .rms_wide = try m.function("tf_fn_rms_wide"),
            .rms_wide_planar = try m.function("tf_fn_rms_wide_planar"),
            .rms_wide_waves = try m.function("tf_fn_rms_wide_waves"),
            .rms_wide_apply = try m.function("tf_fn_rms_wide_apply"),
            .hc_mix = try m.function("tf_fn_hc_mix"),
            .ple_gate = try m.function("tf_fn_ple_gate"),
            .ple_conv = try m.function("tf_fn_ple_conv"),
            .ple_conv_bf16 = try m.function("tf_fn_ple_conv_bf16"),
            .ple_shift = try m.function("tf_fn_ple_shift"),
            .ngram_ids = try m.function("tf_fn_ngram_ids"),
            .qk_mrope = try m.function("tf_fn_qk_mrope"),
            .idx_pool = try m.function("tf_fn_idx_pool"),
            .idx_pool_strided = try m.function("tf_fn_idx_pool_strided"),
            .idx_update_at = try m.function("tf_fn_idx_update_at"),
            .idx_pool_mrope = try m.function("tf_fn_idx_pool_mrope"),
            .idx_pool_strided_mrope = try m.function("tf_fn_idx_pool_strided_mrope"),
            .idx_update_at_mrope = try m.function("tf_fn_idx_update_at_mrope"),
            .idx_scores = try m.function("tf_fn_idx_scores"),
            .idx_scores_bf16_128_h4 = try m.function("tf_fn_idx_scores_bf16_128_h4"),
            .idx_select = try m.function("tf_fn_idx_select"),
            .idx_select_1wg = try m.function("tf_fn_idx_select_1wg"),
            .idx_sel_k1 = try m.function("tf_fn_idx_sel_k1_hist"),
            .idx_sel_k2 = try m.function("tf_fn_idx_sel_k2_gather"),
            .idx_sel_k3 = try m.function("tf_fn_idx_sel_k3_finish"),
            .kv_write_blk = try m.function("tf_fn_kv_write_blk"),
            .kv_resolve = try m.function("tf_fn_kv_resolve"),
            .kv_gather = try m.function("tf_fn_kv_gather"),
            .kv_mark = try m.function("tf_fn_kv_mark"),
            .kv_stage = try m.function("tf_fn_kv_stage"),
            .sparse_parts = .{ try m.function("tf_fn_sparse_parts6"), try m.function("tf_fn_sparse_parts12") },
            .sparse_lanes = .{
                .{ try m.function("tf_fn_sparse_lanes6_f16"), try m.function("tf_fn_sparse_lanes6_bf16") },
                .{ try m.function("tf_fn_sparse_lanes8_f16"), try m.function("tf_fn_sparse_lanes8_bf16") },
                .{ try m.function("tf_fn_sparse_lanes12_f16"), try m.function("tf_fn_sparse_lanes12_bf16") },
            },
            .sparse_vreg1 = .{ try m.function("tf_fn_sparse_vreg1_f16"), try m.function("tf_fn_sparse_vreg1_bf16") },
            .sparse_vreg1_gate = .{ try m.function("tf_fn_sparse_vreg1_gate_f16"), try m.function("tf_fn_sparse_vreg1_gate_bf16") },
            .sparse_merge = try m.function("tf_fn_sparse_merge"),
            .sparse_merge_vec = try m.function("tf_fn_sparse_merge_vec"),
            .sparse_prep_at = try m.function("tf_fn_sparse_prep_at"),
            .sparse_prep_batch = try m.function("tf_fn_sparse_prep_batch"),
            .idx_scores_batch_bf16_128_h4 = try m.function("tf_fn_idx_scores_batch_bf16_128_h4"),
            .sparse_vreg1_gate_batch = .{ try m.function("tf_fn_sparse_vreg1_gate_batch_f16"), try m.function("tf_fn_sparse_vreg1_gate_batch_bf16") },
            .ple_conv_batch_bf16 = try m.function("tf_fn_ple_conv_batch_bf16"),
            .sparse_prep_idx_sel_bf16 = try m.function("tf_fn_sparse_prep_idx_sel_bf16"),
        };
    }
};

/// The widest stream the norm and gate kernels walk: 16 values a thread of 256.
pub const most_dims = 4096;
const threads = 256;

/// `rows` rows of `streams` streams: h += round(branch * inject) when a branch is given, then x = h rinv scale.
pub fn hcNorm(
    l: *const Launcher,
    h: C,
    branch: C,
    inject: C,
    h_out: P,
    x_out: P,
    scale: CF,
    kind: c_int,
    rows: c_int,
    streams: c_int,
    dims: c_int,
    eps: f32,
    s: S,
) Error!void {
    return hcNormStrided(l, h, branch, inject, h_out, x_out, scale, kind, rows, streams, dims, eps, 0, 0, 0, 0, s);
}

/// hcNorm with the branch as `world` fp32 shares `stride` values apart (a tensor-parallel gather), summed in order.
pub fn hcNormShares(
    l: *const Launcher,
    h: C,
    branch: C,
    inject: C,
    h_out: P,
    x_out: P,
    scale: CF,
    kind: c_int,
    rows: c_int,
    streams: c_int,
    dims: c_int,
    eps: f32,
    world: c_int,
    stride: i64,
    s: S,
) Error!void {
    return hcNormStrided(l, h, branch, inject, h_out, x_out, scale, kind, rows, streams, dims, eps, world, stride, 0, 0, s);
}

/// `hcNormShares` with optional planar `(h_row_stride, h_stream_stride)` on `h` and `h_out`.
pub fn hcNormStrided(
    l: *const Launcher,
    h: C,
    branch: C,
    inject: C,
    h_out: P,
    x_out: P,
    scale: CF,
    kind: c_int,
    rows: c_int,
    streams: c_int,
    dims: c_int,
    eps: f32,
    world: c_int,
    stride: i64,
    h_row_stride: c_int,
    h_stream_stride: c_int,
    s: S,
) Error!void {
    if (dims > most_dims) return util.invalid("hcNorm");
    if (l.fuse and kind == 2 and world == 0 and dims > 0 and dims <= 2048 and @rem(dims, 8) == 0 and
        (h_row_stride & 7) == 0 and (h_stream_stride & 7) == 0 and
        ((ad(h) | ad(branch) | ad(h_out) | ad(x_out) | ad(scale)) & 15) == 0)
    {
        var bf: Args = .{};
        inline for (.{ ad(h), ad(branch), ad(inject), ad(h_out), ad(x_out), ad(scale), streams, dims, eps, h_row_stride, h_stream_stride }) |v| try bf.add(v);
        return l.go(l.fnx.hc_norm_bf16, dim(streams, rows, 1), dim(threads, 1, 1), 0, s, &bf);
    }
    var a: Args = .{};
    inline for (.{ ad(h), ad(branch), ad(inject), ad(h_out), ad(x_out), ad(scale), kind, streams, dims, eps, world, stride, h_row_stride, h_stream_stride }) |v| try a.add(v);
    try l.go(l.fnx.hc_norm, dim(streams, rows, 1), dim(1024, 1, 1), 0, s, &a);
}

/// act = silu(z / streams) and inject = 2 sigmoid(z / streams) from the down projection's fp32 sums (no inject: null).
pub fn hcGates(
    l: *const Launcher,
    z: CF,
    act: P,
    inject: P,
    kind: c_int,
    rows: c_int,
    low: c_int,
    streams: c_int,
    s: S,
) Error!void {
    var a: Args = .{};
    inline for (.{ ad(z), ad(act), ad(inject), kind, rows, low, streams }) |v| try a.add(v);
    try l.flat(l.fnx.hc_gates, @as(i64, rows) * (low + if (inject != null) streams else 0), s, &a);
}

/// streams.hpp's split wide norm: bf16 width, a row's waves (scratch floats), apply group, rows it takes on gfx1201.
pub const wide_width = 10240;
pub const wide_waves = 8;
const wide_apply = 64;
pub const wide_rows = 16;
const wide_arch = std.mem.eql(u8, kernels.arch, "gfx1201");

/// The split wide norm serves this call: gfx1201, alternates on, bf16 MTP width, scratch, at most wide_rows rows.
pub fn wideSplit(l: *const Launcher, waves: F, kind: c_int, rows: c_int, width: c_int) bool {
    return wide_arch and l.fuse and kind == 2 and width == wide_width and waves != null and rows <= wide_rows;
}

/// Each row normed over its whole `width` times the fp32 `scale`; `waves` scratch lets the split take its bits.
pub fn rmsWide(
    l: *const Launcher,
    x: C,
    scale: CF,
    y: P,
    waves: F,
    kind: c_int,
    rows: c_int,
    width: c_int,
    eps: f32,
    s: S,
) Error!void {
    if (rows == 0) return;
    if (wideSplit(l, waves, kind, rows, width)) {
        var a: Args = .{};
        inline for (.{ ad(x), ad(waves) }) |v| try a.add(v);
        try l.go(l.fnx.rms_wide_waves, dim(wide_waves, rows, 1), dim(32, 1, 1), 0, s, &a);
        var b: Args = .{};
        inline for (.{ ad(x), ad(waves), ad(scale), ad(y), width, eps }) |v| try b.add(v);
        return l.go(l.fnx.rms_wide_apply, dim(rows * (wide_width / wide_apply), 1, 1), dim(wide_apply, 1, 1), 0, s, &b);
    }
    var a: Args = .{};
    inline for (.{ ad(x), ad(scale), ad(y), kind, width, eps }) |v| try a.add(v);
    try l.go(l.fnx.rms_wide, dim(rows, 1, 1), dim(threads, 1, 1), 0, s, &a);
}

pub fn rmsWidePlanar(
    l: *const Launcher,
    x: u64,
    scale: u64,
    y: u64,
    rows: usize,
    streams: usize,
    hidden: usize,
    layout: @import("../ops/exl3_int8.zig").HcLayout,
    eps: f32,
    s: S,
) Error!void {
    var a: Args = .{};
    inline for (.{ x, scale, y, @as(c_int, @intCast(streams * hidden)), eps, @as(c_int, @intCast(hidden)), @as(c_int, @intCast(layout.row_stride)), @as(c_int, @intCast(layout.stream_stride)) }) |v| {
        try a.add(v);
    }
    try l.go(l.fnx.rms_wide_planar, dim(rows, 1, 1), dim(threads, 1, 1), 0, s, &a);
}

/// The block input: the mean over the streams of sigmoid(g) times the normed stream.
pub fn hcMix(
    l: *const Launcher,
    g: CF,
    x: C,
    mixed: P,
    kind: c_int,
    rows: c_int,
    streams: c_int,
    dims: c_int,
    s: S,
) Error!void {
    var a: Args = .{};
    inline for (.{ ad(g), ad(x), ad(mixed), kind, rows, streams, dims }) |v| try a.add(v);
    try l.flat(l.fnx.hc_mix, @as(i64, rows) * dims, s, &a);
}

/// The n-gram gate of every stream; `normed` is the conv's input rows.
pub fn pleGate(
    l: *const Launcher,
    kv: C,
    h: C,
    key_scale: CF,
    query_scale: CF,
    conv_scale: CF,
    gated: P,
    normed: P,
    kind: c_int,
    rows: c_int,
    streams: c_int,
    dims: c_int,
    eps: f32,
    s: S,
) Error!void {
    return pleGateStrided(l, kv, h, key_scale, query_scale, conv_scale, gated, normed, kind, rows, streams, dims, eps, 0, 0, s);
}

/// `pleGate` with optional planar `(h_row_stride, h_stream_stride)` on `h`.
pub fn pleGateStrided(
    l: *const Launcher,
    kv: C,
    h: C,
    key_scale: CF,
    query_scale: CF,
    conv_scale: CF,
    gated: P,
    normed: P,
    kind: c_int,
    rows: c_int,
    streams: c_int,
    dims: c_int,
    eps: f32,
    h_row_stride: c_int,
    h_stream_stride: c_int,
    s: S,
) Error!void {
    if (dims > most_dims) return util.invalid("pleGate");
    var a: Args = .{};
    inline for (.{ ad(kv), ad(h), ad(key_scale), ad(query_scale), ad(conv_scale), ad(gated), ad(normed), kind, streams, dims, eps, h_row_stride, h_stream_stride }) |v| try a.add(v);
    try l.go(l.fnx.ple_gate, dim(streams, rows, 1), dim(threads, 1, 1), 0, s, &a);
}

/// out = h + (gated + silu(conv)): the dilated causal conv over `cin`, its tail rows first.
pub fn pleConv(
    l: *const Launcher,
    cin: C,
    weight: CF,
    gated: C,
    h: C,
    out: P,
    kind: c_int,
    rows: c_int,
    width: c_int,
    taps: c_int,
    dilation: c_int,
    s: S,
) Error!void {
    return pleConvStrided(l, cin, weight, gated, h, out, kind, rows, width, taps, dilation, 0, 0, 0, s);
}

/// `pleConv` with optional planar `(dims, h_row_stride, h_stream_stride)` on `h` and `out`.
pub fn pleConvStrided(
    l: *const Launcher,
    cin: C,
    weight: CF,
    gated: C,
    h: C,
    out: P,
    kind: c_int,
    rows: c_int,
    width: c_int,
    taps: c_int,
    dilation: c_int,
    dims: c_int,
    h_row_stride: c_int,
    h_stream_stride: c_int,
    s: S,
) Error!void {
    if (rows == 0 or width == 0) return;
    const align_ok = ((@intFromPtr(cin) | @intFromPtr(gated) | @intFromPtr(h) | @intFromPtr(out)) & 15) == 0;
    const strided_ok = h_row_stride == 0 or (dims > 0 and (dims & 7) == 0 and (h_row_stride & 7) == 0 and (h_stream_stride & 7) == 0);
    if (kind == 2 and (width & 7) == 0 and align_ok and strided_ok) {
        var a: Args = .{};
        inline for (.{ ad(cin), ad(weight), ad(gated), ad(h), ad(out), rows, width, taps, dilation, dims, h_row_stride, h_stream_stride }) |v| try a.add(v);
        const gx = cdiv(width >> 3, threads);
        return l.go(l.fnx.ple_conv_bf16, dim(gx, rows, 1), dim(threads, 1, 1), 0, s, &a);
    }
    var a: Args = .{};
    inline for (.{ ad(cin), ad(weight), ad(gated), ad(h), ad(out), kind, rows, width, taps, dilation, dims, h_row_stride, h_stream_stride }) |v| try a.add(v);
    try l.flat(l.fnx.ple_conv, @as(i64, rows) * width, s, &a);
}

/// Each row's n-gram table rows; `meta` holds the history, eos, multipliers, sizes and offsets (int64).
pub fn ngramIds(
    l: *const Launcher,
    tokens: CI,
    meta: ?*const anyopaque,
    ids: P,
    rows: c_int,
    heads: c_int,
    per: c_int,
    n: c_int,
    s: S,
) Error!void {
    var a: Args = .{};
    inline for (.{ ad(tokens), ad(meta), ad(ids), rows, heads, per, n }) |v| try a.add(v);
    try l.flat(l.fnx.ngram_ids, @as(i64, rows) * heads, s, &a);
}

pub const qkMrope = @import("flashnext_mrope.zig").qkMrope;
pub const idxPoolMrope = @import("flashnext_mrope.zig").idxPoolMrope;
pub const idxPoolStridedMrope = @import("flashnext_mrope.zig").idxPoolStridedMrope;
pub const idxUpdateAtMrope = @import("flashnext_mrope.zig").idxUpdateAtMrope;
/// Attention of each row's heads over its listed keys (or its first count[r] keys) in `parts` parts, then merged.
pub fn sparseAttention(
    l: *const Launcher,
    q: CF,
    k: C,
    v: C,
    cache_kind: c_int,
    ids: CI,
    id_stride: i64,
    count: CI,
    sparse: CI,
    parts_o: F,
    parts_ms: F,
    out: F,
    rows: c_int,
    heads: c_int,
    kv_heads: c_int,
    dims: c_int,
    cap: i64,
    scale: f32,
    parts: c_int,
    s: S,
) Error!void {
    return decode.sparseWith(.auto, l, q, k, v, cache_kind, ids, id_stride, count, sparse, parts_o, parts_ms, null, out, rows, heads, kv_heads, dims, cap, scale, parts, s);
}

/// `sparseAttention` on the kernel that stages keys as fp32 one tile at a time, for tests of the faster kernel's bits.
pub fn sparseAttentionScalar(
    l: *const Launcher,
    q: CF,
    k: C,
    v: C,
    cache_kind: c_int,
    ids: CI,
    id_stride: i64,
    count: CI,
    sparse: CI,
    parts_o: F,
    parts_ms: F,
    out: F,
    rows: c_int,
    heads: c_int,
    kv_heads: c_int,
    dims: c_int,
    cap: i64,
    scale: f32,
    parts: c_int,
    s: S,
) Error!void {
    return decode.sparseWith(.scalar, l, q, k, v, cache_kind, ids, id_stride, count, sparse, parts_o, parts_ms, null, out, rows, heads, kv_heads, dims, cap, scale, parts, s);
}

/// In-graph PLE tail shift: advances `cin[0..tail_rows)` by device `dev_prev_n[slot]` (or copies `tail_buf`).
pub fn pleShift(
    l: *const Launcher,
    cin: u64,
    tail_buf: u64,
    dev_prev_n: u64,
    dev_prev_idx: u64,
    slot: c_int,
    max_window: c_int,
    tail_rows: c_int,
    row_u32s: c_int,
    flush_to_tail: c_int,
    s: S,
) Error!void {
    if (tail_rows < 1 or tail_rows > 16 or row_u32s < 1) return util.invalid("ple shift");
    var a: Args = .{};
    inline for (.{ cin, tail_buf, dev_prev_n, dev_prev_idx, slot, max_window, tail_rows, row_u32s, flush_to_tail }) |v| try a.add(v);
    try l.go(l.fnx.ple_shift, dim(cdiv(@as(usize, @intCast(row_u32s)), threads), 1, 1), dim(threads, 1, 1), 0, s, &a);
}
