//! Element-wise launches: embedding rows, casts, sums, column copies and the draft projection.

const Launcher = @import("../launches.zig").Launcher;
const util = @import("util.zig");
const S = util.S;
const P = util.P;
const C = util.C;
const CF = util.CF;
const CI = util.CI;
const Args = util.Args;
const Error = util.Error;
const ad = util.ad;
const dim = util.dim;

pub fn tf_embed_rows(l: *const Launcher, words: C, scale: C, bias: C, scale_kind: c_int, ids: CI, n: c_int, bits: c_int, group: c_int, k: c_int, out: P, out_kind: c_int, s: S) Error!void {
    const group_shift: c_int = if (group == 32) 5 else if (group == 64) 6 else if (group == 128) 7 else 0;
    if (n > 0 and k > 0 and (k & 31) == 0 and group_shift != 0 and @rem(k, group) == 0 and scale_kind == 2 and out_kind == 2 and (bits == 4 or bits == 8)) {
        var a: Args = .{};
        try a.add(ad(words));
        try a.add(ad(scale));
        try a.add(ad(bias));
        try a.add(ad(ids));
        try a.add(n);
        try a.add(bits);
        try a.add(group_shift);
        try a.add(k);
        try a.add(ad(out));
        return l.go(l.op.embed_rows_wave32, dim(@divTrunc(n + 7, 8), k >> 5, 1), dim(256, 1, 1), 0, s, &a);
    }
    var a: Args = .{};
    try a.add(ad(words));
    try a.add(ad(scale));
    try a.add(ad(bias));
    try a.add(scale_kind);
    try a.add(ad(ids));
    try a.add(n);
    try a.add(bits);
    try a.add(group);
    try a.add(k);
    try a.add(ad(out));
    try a.add(out_kind);
    try l.flat(l.op.embed_rows, @as(i64, n) * k, s, &a);
}

/// Symmetric int8 Q8_0 gather (k % 32 == 0, group in {32, 64, 128}, fp16 scales): bit-exact against fp32(q)*fp32(s).
pub fn tf_embed_rows_q8(l: *const Launcher, words: C, scale: C, ids: CI, n: c_int, group: c_int, k: c_int, out: P, out_kind: c_int, s: S) Error!void {
    if (n == 0) return;
    const group_shift: c_int = if (group == 32) 5 else if (group == 64) 6 else if (group == 128) 7 else return util.invalid("tf_embed_rows_q8");
    if (k <= 0 or (k & 31) != 0 or @rem(k, group) != 0) return util.invalid("tf_embed_rows_q8");
    var a: Args = .{};
    try a.add(ad(words));
    try a.add(ad(scale));
    try a.add(ad(ids));
    try a.add(n);
    try a.add(group_shift);
    try a.add(k);
    try a.add(ad(out));
    try a.add(out_kind);
    try l.go(l.op.embed_rows_q8_wave32, dim(@divTrunc(n + 7, 8), k >> 5, 1), dim(256, 1, 1), 0, s, &a);
}

/// Zero-copy sharded Q8_0 gather directly from device-mapped host shards over PCIe: bit-exact to tf_embed_rows_q8.
pub fn tf_embed_rows_q8_sharded(
    l: *const Launcher,
    shard_words: C,
    shard_scales: C,
    starts: C,
    num_shards: u32,
    wide: u32,
    narrow: u32,
    extra: u32,
    ids: C,
    n: c_int,
    group: c_int,
    k: c_int,
    out: P,
    out_kind: c_int,
    s: S,
) Error!void {
    if (n < 0) return util.invalid("tf_embed_rows_q8_sharded");
    if (n == 0) return;
    const group_shift: c_int = if (group == 32) 5 else if (group == 64) 6 else if (group == 128) 7 else return util.invalid("tf_embed_rows_q8_sharded");
    if (k <= 0 or (k & 31) != 0 or @rem(k, group) != 0 or num_shards == 0) return util.invalid("tf_embed_rows_q8_sharded");
    if (wide != 0 and (narrow == 0 or extra > num_shards)) return util.invalid("tf_embed_rows_q8_sharded");
    if (out_kind < 0 or out_kind > 2) return util.invalid("tf_embed_rows_q8_sharded");
    if (out_kind == 2 and (@intFromPtr(out) & 7) != 0) return util.invalid("tf_embed_rows_q8_sharded");
    if (s != util.counting and (shard_words == null or shard_scales == null or starts == null or ids == null or out == null))
        return util.invalid("tf_embed_rows_q8_sharded");
    var a: Args = .{};
    try a.add(ad(shard_words));
    try a.add(ad(shard_scales));
    try a.add(ad(starts));
    try a.add(num_shards);
    try a.add(wide);
    try a.add(narrow);
    try a.add(extra);
    try a.add(ad(ids));
    try a.add(n);
    try a.add(group_shift);
    try a.add(k);
    try a.add(ad(out));
    try a.add(out_kind);
    try l.go(l.op.embed_rows_q8_sharded, dim(@divTrunc(n + 7, 8), 1, 1), dim(256, 1, 1), 0, s, &a);
}

pub fn tf_embed_dense(l: *const Launcher, table: C, table_kind: c_int, ids: CI, n: c_int, k: c_int, out: P, out_kind: c_int, s: S) Error!void {
    return tf_embed_dense_copies(l, table, table_kind, ids, n, 1, 1, k, out, out_kind, s);
}

/// Vectorized BF16-to-BF16 gather with optional stream broadcast (`copies` rows per token from one table read).
pub fn tf_embed_dense_copies(l: *const Launcher, table: C, table_kind: c_int, ids: CI, rows: c_int, id_stride: c_int, copies: c_int, k: c_int, out: P, out_kind: c_int, s: S) Error!void {
    return tf_embed_dense_copies_strided(l, table, table_kind, ids, rows, id_stride, copies, k, out, out_kind, 0, 0, s);
}

/// `tf_embed_dense_copies` with explicit output `(out_row_stride, out_stream_stride)` for padded planar streams.
pub fn tf_embed_dense_copies_strided(l: *const Launcher, table: C, table_kind: c_int, ids: CI, rows: c_int, id_stride: c_int, copies: c_int, k: c_int, out: P, out_kind: c_int, out_row_stride: c_int, out_stream_stride: c_int, s: S) Error!void {
    if (rows == 0 or copies == 0) return;
    const t_addr = @intFromPtr(table);
    const o_addr = @intFromPtr(out);
    if (table_kind == 2 and out_kind == 2 and (k & 7) == 0 and (out_row_stride & 7) == 0 and (out_stream_stride & 7) == 0 and ((t_addr | o_addr) & 15) == 0) {
        var a: Args = .{};
        inline for (.{ ad(table), ad(ids), rows, id_stride, copies, k, ad(out), out_row_stride, out_stream_stride }) |v| try a.add(v);
        const gy = @divTrunc((k >> 3) + 255, 256);
        return l.go(l.op.embed_dense_bf16, dim(rows, gy, 1), dim(256, 1, 1), 0, s, &a);
    }
    if (out_row_stride != 0 or out_stream_stride != 0) return util.invalid("tf_embed_dense_copies_strided");
    var a: Args = .{};
    inline for (.{ ad(table), table_kind, ad(ids), rows * copies, k, ad(out), out_kind }) |v| try a.add(v);
    try l.flat(l.op.embed_dense, @as(i64, rows) * copies * k, s, &a);
}

pub fn tf_cast(l: *const Launcher, src: C, skind: c_int, dst: P, dkind: c_int, n: c_longlong, s: S) Error!void {
    var a: Args = .{};
    try a.add(ad(src));
    try a.add(skind);
    try a.add(ad(dst));
    try a.add(dkind);
    try a.add(n);
    try l.flat(l.op.cast, n, s, &a);
}

pub fn tf_silu_mul(l: *const Launcher, gate: C, up: C, out: P, kind: c_int, n: c_longlong, s: S) Error!void {
    var a: Args = .{};
    try a.add(ad(gate));
    try a.add(ad(up));
    try a.add(ad(out));
    try a.add(kind);
    try a.add(n);
    try l.flat(l.op.silu_mul, n, s, &a);
}

pub fn tf_add(l: *const Launcher, x: C, y: C, out: P, kind: c_int, n: c_longlong, s: S) Error!void {
    var a: Args = .{};
    try a.add(ad(x));
    try a.add(ad(y));
    try a.add(ad(out));
    try a.add(kind);
    try a.add(n);
    try l.flat(l.op.add, n, s, &a);
}

pub fn tf_copy_cols(l: *const Launcher, src: C, stride: c_longlong, offset: c_int, dst: P, kind: c_int, rows: c_int, cols: c_int, s: S) Error!void {
    var a: Args = .{};
    try a.add(ad(src));
    try a.add(stride);
    try a.add(offset);
    try a.add(ad(dst));
    try a.add(kind);
    try a.add(rows);
    try a.add(cols);
    try l.flat(l.op.copy_cols, @as(i64, rows) * cols, s, &a);
}

pub fn tf_dense_rows(l: *const Launcher, x: C, kind: c_int, w: CF, out: P, rows: c_int, n: c_int, k: c_int, s: S) Error!void {
    var a: Args = .{};
    try a.add(ad(x));
    try a.add(kind);
    try a.add(ad(w));
    try a.add(ad(out));
    try a.add(rows);
    try a.add(n);
    try a.add(k);
    try l.go(l.op.dense_rows, dim(n, rows, 1), dim(32, 1, 1), 0, s, &a);
}
