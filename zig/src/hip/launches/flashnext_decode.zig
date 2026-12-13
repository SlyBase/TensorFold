//! Flash Next decode/verify sparse attention (gfx12 VREG1 WMMA + fused-gate merge) and fused sparse prep launches.

const std = @import("std");
const Launcher = @import("../launches.zig").Launcher;
const kernels = @import("../kernels.zig");
const util = @import("util.zig");
const S = util.S;
const P = util.P;
const C = util.C;
const F = util.F;
const CF = util.CF;
const CI = util.CI;
const Args = util.Args;
const Error = util.Error;
const ad = util.ad;
const dim = util.dim;

const exl3 = @import("exl3.zig");
const gfx12_arch = std.mem.eql(u8, kernels.arch, "gfx1200") or std.mem.eql(u8, kernels.arch, "gfx1201");

const FnSparseVreg1GateArgs = extern struct {
    q: u64,
    k: u64,
    v: u64,
    ids: u64,
    id_stride: i64,
    count: u64,
    sparse: u64,
    parts_o: u64,
    parts_ms: u64,
    qg: u64,
    out: u64,
    flags: u64,
    heads: c_int,
    kv_heads: c_int,
    cap: i64,
    scale: f32,
    parts: c_int,
};

/// Sparse attention with fused sigmoid output gate into 16-bit `out` (`qg`: interleaved [q, gate] rows).
pub fn sparseAttentionGated(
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
    qg: C,
    out: P,
    rows: c_int,
    heads: c_int,
    kv_heads: c_int,
    dims: c_int,
    cap: i64,
    scale: f32,
    parts: c_int,
    s: S,
) Error!void {
    return sparseWith(.auto, l, q, k, v, cache_kind, ids, id_stride, count, sparse, parts_o, parts_ms, qg, out, rows, heads, kv_heads, dims, cap, scale, parts, s);
}

pub fn sparseWith(
    kernel: enum { auto, scalar },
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
    qg: C,
    out: P,
    rows: c_int,
    heads: c_int,
    kv_heads: c_int,
    dims: c_int,
    cap: i64,
    scale: f32,
    parts: c_int,
    s: S,
) Error!void {
    if (rows <= 0 or heads <= 0 or kv_heads <= 0 or dims <= 0 or parts <= 0 or rows > 65535 or parts > 65535 or
        dims > 256 or @rem(heads, kv_heads) != 0 or @divExact(heads, kv_heads) > 12)
        return util.invalid("sparseAttention");
    const group = @divExact(heads, kv_heads);
    const wide: usize = if (group <= 6) 0 else 1;
    const lane_slot: usize = if (group <= 6) 0 else if (group <= 8) 1 else 2;
    const half_cache = cache_kind == 1 or cache_kind == 2;
    var base2: c_int = 0;
    const row_kv: usize = @as(usize, @intCast(rows)) * @as(usize, @intCast(kv_heads));
    if (kernel == .auto and l.fuse and gfx12_arch and dims == 256 and group == 8 and half_cache and
        qg != null and l.exl3.flags != 0 and parts <= 32 and row_kv <= exl3.Fns.flags_cap and
        ((ad(q) | ad(parts_o) | ad(qg) | ad(out)) & 15) == 0)
    {
        var gargs: Args = .{};
        try gargs.add(FnSparseVreg1GateArgs{
            .q = ad(q),
            .k = ad(k),
            .v = ad(v),
            .ids = ad(ids),
            .id_stride = id_stride,
            .count = ad(count),
            .sparse = ad(sparse),
            .parts_o = ad(parts_o),
            .parts_ms = ad(parts_ms),
            .qg = ad(qg),
            .out = ad(out),
            .flags = l.exl3.flags,
            .heads = heads,
            .kv_heads = kv_heads,
            .cap = cap,
            .scale = scale,
            .parts = parts,
        });
        const kind: usize = @intCast(cache_kind - 1);
        try l.go(l.fnx.sparse_vreg1_gate[kind], dim(kv_heads, rows, parts), dim(256, 1, 1), 0, s, &gargs);
        return;
    }
    if (kernel == .auto and l.fuse and gfx12_arch and dims == 256 and group == 8 and half_cache) {
        var vargs: Args = .{};
        inline for (.{
            ad(q), ad(k),    ad(v), ad(ids), id_stride, ad(count), ad(sparse), ad(parts_o), ad(parts_ms),
            heads, kv_heads, cap,   scale,   parts,
        }) |x| try vargs.add(x);
        const kind: usize = @intCast(cache_kind - 1);
        try l.go(l.fnx.sparse_vreg1[kind], dim(kv_heads, rows, parts), dim(32, 1, 1), 0, s, &vargs);
        base2 = 1;
    } else if (kernel == .auto and half_cache and @rem(dims, 8) == 0) {
        var c: Args = .{};
        inline for (.{
            ad(q), ad(k),    ad(v), ad(ids), id_stride, ad(count), ad(sparse), ad(parts_o), ad(parts_ms),
            heads, kv_heads, dims,  cap,     scale,     parts,
        }) |x| try c.add(x);
        const kind: usize = @intCast(cache_kind - 1);
        try l.go(l.fnx.sparse_lanes[lane_slot][kind], dim(kv_heads, rows, parts), dim(256, 1, 1), 0, s, &c);
    } else {
        var a: Args = .{};
        inline for (.{
            ad(q), ad(k),    ad(v), cache_kind, ad(ids), id_stride, ad(count), ad(sparse), ad(parts_o), ad(parts_ms),
            heads, kv_heads, dims,  cap,        scale,   parts,
        }) |x| try a.add(x);
        try l.go(l.fnx.sparse_parts[wide], dim(kv_heads, rows, parts), dim(256, 1, 1), 0, s, &a);
    }
    if (qg != null or base2 != 0) {
        var b: Args = .{};
        inline for (.{ ad(parts_o), ad(parts_ms), ad(qg), ad(out), cache_kind, heads, dims, parts, base2 }) |x| try b.add(x);
        const gz: usize = if (dims == 256 and heads * rows <= 32) 4 else 1;
        try l.go(l.fnx.sparse_merge_vec, dim(heads, rows, gz), dim(32, 1, 1), 0, s, &b);
    } else {
        var b: Args = .{};
        inline for (.{ ad(parts_o), ad(parts_ms), ad(out), heads, dims, parts }) |x| try b.add(x);
        try l.go(l.fnx.sparse_merge, dim(heads, rows, 1), dim(256, 1, 1), 0, s, &b);
    }
}

/// Fused QSA decode prep (hd=256, di=128, rotary=64): Q/K/IQ norm+RoPE, V write, and indexer update in 1 launch.
pub fn sparsePrepAt(
    l: *const Launcher,
    qg: C,
    keys: C,
    values: C,
    idx_in: C,
    q_norm: CF,
    k_norm: CF,
    iq_norm: CF,
    ik_norm: CF,
    pos: CI,
    q32: F,
    iq: F,
    kv_k: P,
    kv_v: P,
    raw: P,
    pooled: P,
    kind: c_int,
    rows: c_int,
    heads: c_int,
    kv_heads: c_int,
    iheads: c_int,
    cap: c_int,
    raw_cap: c_int,
    ratio: c_int,
    theta: f32,
    eps: f32,
    s: S,
) Error!void {
    if (rows <= 0 or rows > 65535 or (kind != 1 and kind != 2)) return util.invalid("sparsePrepAt");
    if (heads <= 0 or kv_heads <= 0 or iheads <= 0 or cap <= 0 or raw_cap <= 0 or ratio <= 0 or @rem(raw_cap, ratio) != 0)
        return util.invalid("sparsePrepAt");
    if (((ad(values) | ad(kv_v)) & 15) != 0 or ((ad(idx_in) | ad(raw)) & 7) != 0) return util.invalid("sparsePrepAt");
    var a: Args = .{};
    inline for (.{
        ad(qg),  ad(keys), ad(values), ad(idx_in), ad(q_norm), ad(k_norm), ad(iq_norm), ad(ik_norm),
        ad(pos), ad(q32),  ad(iq),     ad(kv_k),   ad(kv_v),   ad(raw),    ad(pooled),  kind,
        rows,    heads,    kv_heads,   iheads,     cap,        raw_cap,    ratio,       theta,
        eps,
    }) |v| try a.add(v);
    try l.go(l.fnx.sparse_prep_at, dim(heads + 2 * kv_heads + iheads + 1, rows, 1), dim(32, 1, 1), 0, s, &a);
}

/// Q/K/V-only half of `sparsePrepAt` (runs on main stream in parallel with indexer on aux_stream).
pub fn sparsePrepQkvAt(
    l: *const Launcher,
    qg: C,
    keys: C,
    values: C,
    q_norm: CF,
    k_norm: CF,
    pos: CI,
    q32: F,
    kv_k: P,
    kv_v: P,
    kind: c_int,
    rows: c_int,
    heads: c_int,
    kv_heads: c_int,
    cap: c_int,
    theta: f32,
    eps: f32,
    s: S,
) Error!void {
    if (rows <= 0 or rows > 65535 or (kind != 1 and kind != 2) or heads <= 0 or kv_heads <= 0 or cap <= 0)
        return util.invalid("sparsePrepQkvAt");
    if (((ad(values) | ad(kv_v)) & 15) != 0) return util.invalid("sparsePrepQkvAt");
    var a: Args = .{};
    inline for (.{
        ad(qg),  ad(keys), ad(values),  @as(u64, 0),   ad(q_norm), ad(k_norm),    @as(u64, 0),   @as(u64, 0),
        ad(pos), ad(q32),  @as(u64, 0), ad(kv_k),      ad(kv_v),   @as(u64, 0),   @as(u64, 0),   kind,
        rows,    heads,    kv_heads,    @as(c_int, 0), cap,        @as(c_int, 1), @as(c_int, 1), theta,
        eps,
    }) |v| try a.add(v);
    try l.go(l.fnx.sparse_prep_at, dim(heads + 2 * kv_heads, rows, 1), dim(32, 1, 1), 0, s, &a);
}

/// Indexer-only half of `sparsePrepAt` (IQ norm+RoPE + IK raw/pooled update on aux_stream).
pub fn sparsePrepIdxAt(
    l: *const Launcher,
    idx_in: C,
    iq_norm: CF,
    ik_norm: CF,
    pos: CI,
    iq: F,
    raw: P,
    pooled: P,
    kind: c_int,
    rows: c_int,
    iheads: c_int,
    raw_cap: c_int,
    ratio: c_int,
    theta: f32,
    eps: f32,
    s: S,
) Error!void {
    if (rows <= 0 or rows > 65535 or (kind != 1 and kind != 2) or iheads <= 0 or raw_cap <= 0 or ratio <= 0 or @rem(raw_cap, ratio) != 0)
        return util.invalid("sparsePrepIdxAt");
    if (((ad(idx_in) | ad(raw)) & 7) != 0) return util.invalid("sparsePrepIdxAt");
    var a: Args = .{};
    inline for (.{
        @as(u64, 0), @as(u64, 0),   @as(u64, 0),   ad(idx_in),  @as(u64, 0),   @as(u64, 0), ad(iq_norm), ad(ik_norm),
        ad(pos),     @as(u64, 0),   ad(iq),        @as(u64, 0), @as(u64, 0),   ad(raw),     ad(pooled),  kind,
        rows,        @as(c_int, 0), @as(c_int, 0), iheads,      @as(c_int, 1), raw_cap,     ratio,       theta,
        eps,
    }) |v| try a.add(v);
    try l.go(l.fnx.sparse_prep_at, dim(iheads + 1, rows, 1), dim(32, 1, 1), 0, s, &a);
}

/// A row's QSA cache pointers and capacities for multi-stream batched launches (matches FnSparseSlot).
pub const FnSparseSlot = extern struct {
    kv_k: u64,
    kv_v: u64,
    raw: u64,
    pooled: u64,
    cap: c_int,
    raw_cap: c_int,
};

comptime {
    if (@sizeOf(FnSparseSlot) != 40) @compileError("FnSparseSlot size mismatch");
}

/// Batched QSA prep across the `rows` of several streams in one launch (a stream's rows consecutive).
pub fn sparsePrepBatch(
    l: *const Launcher,
    qg: C,
    keys: C,
    values: C,
    idx_in: C,
    q_norm: CF,
    k_norm: CF,
    iq_norm: CF,
    ik_norm: CF,
    pos: CI,
    q32: F,
    iq: F,
    slots: u64,
    kind: c_int,
    rows: c_int,
    heads: c_int,
    kv_heads: c_int,
    iheads: c_int,
    ratio: c_int,
    theta: f32,
    eps: f32,
    s: S,
) Error!void {
    if (rows <= 0 or rows > 65535 or (kind != 1 and kind != 2) or slots == 0) return util.invalid("sparsePrepBatch");
    if (heads <= 0 or kv_heads <= 0 or iheads <= 0 or ratio <= 0) return util.invalid("sparsePrepBatch");
    if ((ad(values) & 15) != 0 or (ad(idx_in) & 7) != 0) return util.invalid("sparsePrepBatch");
    var a: Args = .{};
    inline for (.{
        ad(qg),  ad(keys), ad(values), ad(idx_in), ad(q_norm), ad(k_norm), ad(iq_norm), ad(ik_norm),
        ad(pos), ad(q32),  ad(iq),     slots,      kind,       heads,      kv_heads,    iheads,
        ratio,   theta,    eps,
    }) |v| try a.add(v);
    try l.go(l.fnx.sparse_prep_batch, dim(heads + 2 * kv_heads + iheads + 1, rows, 1), dim(32, 1, 1), 0, s, &a);
}

/// Batched bf16 indexer scores (dims=128, heads=4) across the `rows` of several streams in one launch.
pub fn idxScoresBatchBf16(
    l: *const Launcher,
    q: CF,
    slots: u64,
    complete: CI,
    scores: F,
    rows: c_int,
    stride: i64,
    blocks: c_int,
    top: c_int,
    s: S,
) Error!void {
    if (rows <= 0 or blocks <= 0 or slots == 0) return util.invalid("idxScoresBatchBf16");
    var a: Args = .{};
    inline for (.{ ad(q), slots, ad(complete), ad(scores), rows, stride, blocks, top }) |v| try a.add(v);
    try l.go(l.fnx.idx_scores_batch_bf16_128_h4, dim(util.cdiv(@as(usize, @intCast(blocks)), 8), rows, 1), dim(64, 1, 1), 0, s, &a);
}

/// Batched gfx12 VREG1 WMMA + Last-Split gate across the `rows` of several streams in one launch.
pub fn sparseAttentionGatedBatch(
    l: *const Launcher,
    q: CF,
    slots: u64,
    cache_kind: c_int,
    ids: CI,
    id_stride: i64,
    count: CI,
    sparse: CI,
    parts_o: F,
    parts_ms: F,
    qg: C,
    out: P,
    rows: c_int,
    heads: c_int,
    kv_heads: c_int,
    scale: f32,
    parts: c_int,
    s: S,
) Error!void {
    const row_kv: usize = @as(usize, @intCast(rows)) * @as(usize, @intCast(kv_heads));
    if (!gfx12_arch or !l.fuse or (cache_kind != 1 and cache_kind != 2) or slots == 0 or
        l.exl3.flags == 0 or parts <= 0 or parts > 32 or row_kv > exl3.Fns.flags_cap or
        ((ad(q) | ad(parts_o) | ad(qg) | ad(out)) & 15) != 0)
        return util.invalid("sparseAttentionGatedBatch");
    var gargs: Args = .{};
    try gargs.add(FnSparseVreg1GateArgs{
        .q = ad(q),
        .k = 0,
        .v = 0,
        .ids = ad(ids),
        .id_stride = id_stride,
        .count = ad(count),
        .sparse = ad(sparse),
        .parts_o = ad(parts_o),
        .parts_ms = ad(parts_ms),
        .qg = ad(qg),
        .out = ad(out),
        .flags = l.exl3.flags,
        .heads = heads,
        .kv_heads = kv_heads,
        .cap = 0,
        .scale = scale,
        .parts = parts,
    });
    try gargs.add(slots);
    const kind: usize = @intCast(cache_kind - 1);
    try l.go(l.fnx.sparse_vreg1_gate_batch[kind], dim(kv_heads, rows, parts), dim(256, 1, 1), 0, s, &gargs);
}

/// Batched single-token multi-stream BF16 PLE conv + in-place 1-row tail shift.
pub fn pleConvBatchBf16(
    l: *const Launcher,
    tails: u64,
    cur: C,
    weight: CF,
    gated: C,
    h: C,
    out: P,
    rows: c_int,
    width: c_int,
    taps: c_int,
    dilation: c_int,
    s: S,
) Error!void {
    if (rows <= 0 or rows > 65535 or width <= 0 or (width & 7) != 0 or taps <= 0 or dilation <= 0 or tails == 0)
        return util.invalid("pleConvBatchBf16");
    if (((ad(cur) | ad(gated) | ad(h) | ad(out)) & 15) != 0) return util.invalid("pleConvBatchBf16 align");
    var a: Args = .{};
    inline for (.{ tails, ad(cur), ad(weight), ad(gated), ad(h), ad(out), rows, width, taps, dilation }) |v| try a.add(v);
    try l.go(l.fnx.ple_conv_batch_bf16, dim(util.cdiv(@as(usize, @intCast(width >> 3)), 256), rows, 1), dim(256, 1, 1), 0, s, &a);
}

/// Matches FnSparsePrepIdxArgs in flashnext/sparse_prep_idx.hpp.
pub const FnSparsePrepIdxArgs = extern struct {
    qg: u64 = 0,
    keys: u64 = 0,
    values: u64 = 0,
    idx: u64 = 0,
    q_norm: u64 = 0,
    k_norm: u64 = 0,
    iq_norm: u64 = 0,
    ik_norm: u64 = 0,
    pos: u64 = 0,
    complete: u64 = 0,
    ends: u64 = 0,
    q32: u64 = 0,
    kv_k: u64 = 0,
    kv_v: u64 = 0,
    raw: u64 = 0,
    pooled: u64 = 0,
    scores: u64 = 0,
    work: u64 = 0,
    keys_out: u64 = 0,
    count_out: u64 = 0,
    sparse_out: u64 = 0,
    score_stride: i64 = 0,
    key_stride: i64 = 0,
    rows: c_int = 0,
    heads: c_int = 0,
    kv_heads: c_int = 0,
    cap: c_int = 0,
    raw_cap: c_int = 0,
    nwg: c_int = 0,
    q_wgs: c_int = 0,
    do_qkv: c_int = 0,
    theta: f32 = 0,
    eps: f32 = 0,
    /// A FnSparseSlot a row for the rows of several streams (each stream's consecutive); 0: one stream's, named above.
    slots: u64 = 0,
};

comptime {
    if (@sizeOf(FnSparsePrepIdxArgs) != 232) @compileError("FnSparsePrepIdxArgs ABI mismatch");
}

/// Fused 5-to-1 BF16 QSA prep + indexer scores + 11-bit top-512 select (do_qkv=0 runs IK+IQ+scores+select only).
pub fn sparsePrepIdxSelBf16(l: *const Launcher, arg: FnSparsePrepIdxArgs, bound: usize, s: S) Error!void {
    if (arg.rows <= 0 or arg.rows > 64) return util.invalid("sparsePrepIdxSelBf16");
    if (arg.slots == 0 and (arg.raw_cap < arg.rows + 3 or @rem(arg.raw_cap, 4) != 0)) return util.invalid("sparsePrepIdxSelBf16");
    if (arg.work == 0 or arg.scores == 0 or arg.idx == 0) return util.invalid("sparsePrepIdxSelBf16");
    if (arg.do_qkv != 0) {
        if (arg.heads <= 0 or arg.kv_heads <= 0 or (arg.slots == 0 and arg.cap <= 0)) return util.invalid("sparsePrepIdxSelBf16");
        if (((arg.values | arg.kv_v) & 15) != 0) return util.invalid("sparsePrepIdxSelBf16 align");
    }
    if (((arg.idx | arg.raw) & 7) != 0) return util.invalid("sparsePrepIdxSelBf16 align");
    const nwg: c_int = if (bound <= 4096) 8 else if (bound <= 16384) 16 else 32;
    const q_wgs: c_int = if (arg.do_qkv != 0) @intCast(util.cdiv(@as(usize, @intCast(arg.heads)), 8)) else 0;
    const kv_wgs: c_int = if (arg.do_qkv != 0) @intCast(util.cdiv(@as(usize, @intCast(2 * arg.kv_heads + 1)), 8)) else 1;
    var call = arg;
    call.nwg = nwg;
    call.q_wgs = q_wgs;
    var a: Args = .{};
    try a.add(call);
    const gx: usize = @intCast(nwg + q_wgs + kv_wgs);
    const gy: usize = @intCast(arg.rows);
    try l.go(l.fnx.sparse_prep_idx_sel_bf16, dim(gx, gy, 1), dim(256, 1, 1), 0, s, &a);
}
