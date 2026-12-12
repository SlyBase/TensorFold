//! Flash Next's indexer launches: pooled block keys, open-block raw ring update, block scores, and block select.
const Launcher = @import("../launches.zig").Launcher;
const util = @import("util.zig");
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

const threads = 256;

/// Blocks first .. first + blocks of the raw indexer keys, pooled, normed and rotated into `pooled`.
pub fn idxPool(
    l: *const Launcher,
    raw: C,
    pooled: P,
    scale: CF,
    kind: c_int,
    first: c_int,
    blocks: c_int,
    dims: c_int,
    ratio: c_int,
    rotary: c_int,
    theta: f32,
    eps: f32,
    s: S,
) Error!void {
    if (blocks == 0) return;
    if (dims > threads) return util.invalid("idxPool");
    var a: Args = .{};
    inline for (.{
        ad(raw), ad(pooled), ad(scale), kind, first, @as(u64, 0), dims, ratio, rotary, theta, eps,
    }) |v| try a.add(v);
    try l.go(l.fnx.idx_pool, dim(blocks, 1, 1), dim(threads, 1, 1), 0, s, &a);
}

/// The blocks `rows` rows at device positions `pos` complete, pooled into their slots of `pooled` (all blocks').
pub fn idxPoolAt(
    l: *const Launcher,
    raw: C,
    pooled: P,
    scale: CF,
    kind: c_int,
    pos: CI,
    rows: c_int,
    dims: c_int,
    ratio: c_int,
    rotary: c_int,
    theta: f32,
    eps: f32,
    s: S,
) Error!void {
    if (rows == 0) return;
    if (dims > threads) return util.invalid("idxPoolAt");
    var a: Args = .{};
    inline for (.{
        ad(raw), ad(pooled), ad(scale), kind, @as(c_int, 0), ad(pos), dims, ratio, rotary, theta, eps,
    }) |v| try a.add(v);
    try l.go(l.fnx.idx_pool, dim(rows, 1, 1), dim(threads, 1, 1), 0, s, &a);
}

/// Pool `blocks` blocks from `first` directly out of strided rows starting at `src_row0` and column `col_off`.
pub fn idxPoolStrided(
    l: *const Launcher,
    src: C,
    row_stride: c_int,
    col_off: c_int,
    src_row0: c_int,
    pooled: P,
    scale: CF,
    kind: c_int,
    first: c_int,
    blocks: c_int,
    dims: c_int,
    ratio: c_int,
    rotary: c_int,
    theta: f32,
    eps: f32,
    s: S,
) Error!void {
    if (blocks == 0) return;
    if (dims > threads) return util.invalid("idxPoolStrided");
    var a: Args = .{};
    inline for (.{
        ad(src), row_stride, col_off, src_row0, ad(pooled), ad(scale), kind, first, dims, ratio, rotary, theta, eps,
    }) |v| try a.add(v);
    try l.go(l.fnx.idx_pool_strided, dim(blocks, 1, 1), dim(threads, 1, 1), 0, s, &a);
}

/// Write `rows` raw indexer keys from strided `idx` into the `raw_cap`-slot ring at `pos` and pool completed blocks.
pub fn idxUpdateAt(
    l: *const Launcher,
    idx: C,
    row_stride: c_int,
    col_off: c_int,
    raw: P,
    raw_cap: c_int,
    pooled: P,
    scale: CF,
    kind: c_int,
    pos: CI,
    rows: c_int,
    dims: c_int,
    ratio: c_int,
    rotary: c_int,
    theta: f32,
    eps: f32,
    s: S,
) Error!void {
    if (rows == 0) return;
    if (dims > threads or raw_cap < ratio or @rem(raw_cap, ratio) != 0) return util.invalid("idxUpdateAt");
    var a: Args = .{};
    inline for (.{
        ad(idx), row_stride, col_off, ad(raw), raw_cap, ad(pooled), ad(scale), kind, ad(pos), rows, dims, ratio, rotary,
        theta,   eps,
    }) |v| try a.add(v);
    try l.go(l.fnx.idx_update_at, dim(1, 1, 1), dim(threads, 1, 1), 0, s, &a);
}

/// Bytes per row of zero-initialized multi-WG select scratch (`FnSelWork`, 64-byte aligned, self-cleared by k3).
pub const sel_work_bytes: usize = 43072;

/// Every row's score of each of `blocks` pooled blocks it has complete, for rows past `top` complete blocks.
pub fn idxScores(
    l: *const Launcher,
    q: CF,
    pooled: C,
    complete: CI,
    scores: F,
    kind: c_int,
    rows: c_int,
    heads: c_int,
    dims: c_int,
    blocks: c_int,
    stride: i64,
    top: c_int,
    s: S,
) Error!void {
    if (blocks == 0) return;
    if (dims > threads) return util.invalid("idxScores");
    if (kind == 2 and dims == 128 and heads == 4) {
        var a: Args = .{};
        inline for (.{ ad(q), ad(pooled), ad(complete), ad(scores), rows, stride, blocks, top }) |v| try a.add(v);
        return l.go(l.fnx.idx_scores_bf16_128_h4, dim(cdiv(blocks, 8), rows, 1), dim(64, 1, 1), 0, s, &a);
    }
    var a: Args = .{};
    inline for (.{
        ad(q), ad(pooled), ad(complete), ad(scores), kind, rows, heads, dims, blocks, stride, top,
    }) |v| try a.add(v);
    try l.go(l.fnx.idx_scores, dim(cdiv(blocks, 8), cdiv(rows, 8), 1), dim(threads, 1, 1), 0, s, &a);
}

/// Each row's keys: its `top` best blocks and its tail past `top` complete blocks, else its first ends[r] keys.
pub fn idxSelect(
    l: *const Launcher,
    scores: CF,
    stride: i64,
    complete: CI,
    ends: CI,
    keys: I,
    key_stride: i64,
    count: I,
    sparse: I,
    rows: c_int,
    top: c_int,
    ratio: c_int,
    s: S,
) Error!void {
    return idxSelectWork(l, scores, stride, complete, ends, keys, key_stride, count, sparse, rows, top, ratio, null, 0, s);
}

/// `idxSelect` with optional zeroed multi-WG scratch `work` (`rows * sel_work_bytes`) for `bound > 8192`.
pub fn idxSelectWork(
    l: *const Launcher,
    scores: CF,
    stride: i64,
    complete: CI,
    ends: CI,
    keys: I,
    key_stride: i64,
    count: I,
    sparse: I,
    rows: c_int,
    top: c_int,
    ratio: c_int,
    work: P,
    bound: c_int,
    s: S,
) Error!void {
    if (top == 512 and ratio == 4 and work != null and bound > 8192) {
        const nwg: c_int = if (bound <= 16384) 16 else 32;
        var a1: Args = .{};
        inline for (.{ ad(scores), stride, ad(complete), ad(work), top }) |v| try a1.add(v);
        try l.go(l.fnx.idx_sel_k1, dim(nwg, rows, 1), dim(256, 1, 1), 0, s, &a1);
        var a2: Args = .{};
        inline for (.{ ad(scores), stride, ad(complete), ad(work), top }) |v| try a2.add(v);
        try l.go(l.fnx.idx_sel_k2, dim(nwg, rows, 1), dim(256, 1, 1), 0, s, &a2);
        var a3: Args = .{};
        inline for (.{
            ad(scores), stride, ad(complete), ad(ends), ad(work), ad(keys), key_stride, ad(count), ad(sparse), top,
            ratio,
        }) |v| try a3.add(v);
        return l.go(l.fnx.idx_sel_k3, dim(rows, 1, 1), dim(512, 1, 1), 0, s, &a3);
    }
    var a: Args = .{};
    inline for (.{
        ad(scores), stride, ad(complete), ad(ends), ad(keys), key_stride, ad(count), ad(sparse), top, ratio,
    }) |v| try a.add(v);
    if (top == 512) return l.go(l.fnx.idx_select_1wg, dim(rows, 1, 1), dim(512, 1, 1), 0, s, &a);
    try l.go(l.fnx.idx_select, dim(rows, 1, 1), dim(1024, 1, 1), 0, s, &a);
}

/// Write rotated fp32 K and act-kind V for `rows` tokens at `pos` into tiered device block slots via `table`.
pub fn kvWriteBlk(
    l: *const Launcher,
    k_in: CF,
    v_in: C,
    dev_kv: P,
    table: CI,
    pos: CI,
    kind: c_int,
    rows: c_int,
    kv_heads: c_int,
    dims: c_int,
    ratio: c_int,
    max_blocks: c_int,
    dev_slots: c_int,
    s: S,
) Error!void {
    if (rows == 0) return;
    var a: Args = .{};
    inline for (.{
        ad(k_in), ad(v_in), ad(dev_kv), ad(table), ad(pos),    kind,
        rows,     kv_heads, dims,       ratio,     max_blocks, dev_slots,
    }) |v| try a.add(v);
    try l.go(l.fnx.kv_write_blk, dim(rows, kv_heads, 1), dim(256, 1, 1), 0, s, &a);
}

/// Resolve selected blocks against `table`, appending NVMe-only (-1) misses to `miss_list` / `miss_count`.
pub fn kvResolve(
    l: *const Launcher,
    ids: CI,
    id_stride: i64,
    count: CI,
    sparse: CI,
    complete: CI,
    ends: CI,
    table: CI,
    miss_list: I,
    miss_count: I,
    max_misses: c_int,
    picked: I,
    picked_cnt: I,
    rows: c_int,
    top: c_int,
    ratio: c_int,
    max_blocks: c_int,
    s: S,
) Error!void {
    if (rows == 0) return;
    var a: Args = .{};
    inline for (.{
        ad(ids),       id_stride,      ad(count),  ad(sparse), ad(complete),   ad(ends), ad(table),
        ad(miss_list), ad(miss_count), max_misses, ad(picked), ad(picked_cnt), top,      ratio,
        max_blocks,
    }) |v| try a.add(v);
    try l.go(l.fnx.kv_resolve, dim(rows, 1, 1), dim(512, 1, 1), 0, s, &a);
}

/// Gather selected K/V in indexer list order from device slots or mapped host LRU into compact K/V buffers.
pub fn kvGather(
    l: *const Launcher,
    dev_kv: C,
    host_kv: C,
    table: CI,
    ids: CI,
    id_stride: i64,
    count: CI,
    sparse: CI,
    compact_k: P,
    compact_v: P,
    compact_ids: I,
    compact_id_stride: i64,
    compact_sparse: I,
    rows: c_int,
    kv_heads: c_int,
    dims: c_int,
    ratio: c_int,
    compact_cap: c_int,
    max_blocks: c_int,
    dev_slots: c_int,
    host_slots: c_int,
    s: S,
) Error!void {
    if (rows == 0 or compact_cap == 0) return;
    if (@rem(dims, 8) != 0) return util.invalid("kvGather");
    var a: Args = .{};
    inline for (.{
        ad(dev_kv),        ad(host_kv),        ad(table),     ad(ids),       id_stride,
        ad(count),         ad(sparse),         ad(compact_k), ad(compact_v), ad(compact_ids),
        compact_id_stride, ad(compact_sparse), rows,          kv_heads,      dims,
        ratio,             compact_cap,        max_blocks,    dev_slots,     host_slots,
    }) |v| try a.add(v);
    try l.go(l.fnx.kv_gather, dim(cdiv(compact_cap, 8), rows, kv_heads), dim(256, 1, 1), 0, s, &a);
}

/// Mark every block a prefill row reads: its listed tokens when `sparse[r]`, else blocks covering `[0, count[r])`.
pub fn kvMark(l: *const Launcher, ids: CI, id_stride: i64, count: CI, sparse: CI, mark: P, rows: c_int, ratio: c_int, max_blocks: c_int, s: S) Error!void {
    if (rows == 0) return;
    var a: Args = .{};
    inline for (.{ ad(ids), id_stride, ad(count), ad(sparse), ad(mark), ratio, max_blocks }) |v| try a.add(v);
    try l.go(l.fnx.kv_mark, dim(rows, 1, 1), dim(512, 1, 1), 0, s, &a);
}

/// Copy each marked block of `[0, n_blocks)` into flat `[kv_heads, flat_cap, dims]` K/V, listing NVMe-only blocks.
pub fn kvStage(
    l: *const Launcher,
    dev_kv: C,
    host_kv: C,
    table: CI,
    mark: P,
    flat_k: P,
    flat_v: P,
    flat_cap: c_int,
    miss_list: I,
    miss_count: I,
    max_misses: c_int,
    n_blocks: c_int,
    kv_heads: c_int,
    dims: c_int,
    ratio: c_int,
    dev_slots: c_int,
    host_slots: c_int,
    s: S,
) Error!void {
    if (n_blocks == 0) return;
    if (@rem(dims, 8) != 0) return util.invalid("kvStage");
    var a: Args = .{};
    inline for (.{
        ad(dev_kv),     ad(host_kv), ad(table), ad(mark), ad(flat_k), ad(flat_v), flat_cap,  ad(miss_list),
        ad(miss_count), max_misses,  n_blocks,  kv_heads, dims,       ratio,      dev_slots, host_slots,
    }) |v| try a.add(v);
    try l.go(l.fnx.kv_stage, dim(cdiv(n_blocks, 8), 1, 1), dim(256, 1, 1), 0, s, &a);
}

test "radix top-512 bucket select invariants: threshold, tie budget and token bounds hold for heavy ties" {
    const std = @import("std");
    const gpa = std.testing.allocator;
    const top: usize = 512;
    const ratio: usize = 4;
    // Reproduces the prefill shape (nb=5776, heavy ties) where a broken eq_total caused OOB token indices.
    for ([_]usize{ 513, 4096, 5776, 16384 }) |nb| {
        const scores = try gpa.alloc(f32, nb);
        defer gpa.free(scores);
        for (scores, 0..) |*s, b| {
            s.* = if (b % 3 == 0) 2.5 else @as(f32, @floatFromInt(b % 17)) * 0.1;
        }
        var hist: [65536]u32 = @splat(0);
        for (scores) |v| {
            const bits: u32 = @bitCast(v);
            const ord: u32 = if ((bits & 0x8000_0000) != 0) ~bits else bits ^ 0x8000_0000;
            hist[ord >> 16] += 1;
        }
        var above: usize = 0;
        var bin: usize = 65535;
        while (bin > 0 and above + hist[bin] < top) : (bin -= 1) above += hist[bin];
        const eq_total = hist[bin];
        try std.testing.expect(above < top);
        try std.testing.expect(above + eq_total >= top);
        const need_eq = top - above;
        var out_n: usize = 0;
        var eq_seen: usize = 0;
        const end = nb * ratio + 3;
        for (scores, 0..) |v, b| {
            const bits: u32 = @bitCast(v);
            const ord: u32 = if ((bits & 0x8000_0000) != 0) ~bits else bits ^ 0x8000_0000;
            const hi = ord >> 16;
            const take = hi > bin or (hi == bin and eq_seen < need_eq);
            if (hi == bin) eq_seen += 1;
            if (take) {
                for (0..ratio) |j| {
                    const tok = b * ratio + j;
                    try std.testing.expect(tok < end);
                }
                out_n += 1;
            }
        }
        try std.testing.expectEqual(top, out_n);
    }
}
