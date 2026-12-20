//! Argmax and top-k of logits rows: one 1024-thread block a row.

const std = @import("std");
const Launcher = @import("../launches.zig").Launcher;
const util = @import("util.zig");
const S = util.S;
const C = util.C;
const P = util.P;
const I = util.I;
const CI = util.CI;
const Args = util.Args;
const Error = util.Error;
const ad = util.ad;
const dim = util.dim;

/// out[r] = torch.argmax of row r of (rows, n) logits of `kind` (1 fp16, 2 bf16).
pub fn tf_argmax_rows(l: *const Launcher, logits: C, kind: c_int, rows: c_int, n: c_int, out: I, s: S) Error!void {
    if (rows == 0) return;
    var a: Args = .{};
    try a.add(ad(logits));
    try a.add(kind);
    try a.add(n);
    try a.add(ad(out));
    try l.go(l.op.argmax, dim(rows, 1, 1), dim(1024, 1, 1), 0, s, &a);
}

/// tf_argmax_rows' picks in two launches: the best of each of `parts` parts of `per` values, then the best of those.
pub fn tf_argmax_parts(
    l: *const Launcher,
    logits: C,
    kind: c_int,
    rows: c_int,
    n: c_int,
    per: c_int,
    parts: c_int,
    part_v: P,
    part_i: I,
    out: I,
    s: S,
) Error!void {
    if (rows == 0) return;
    if (per < 1 or parts < 1 or @as(i64, per) * parts < n) return util.invalid("argmax parts");
    var a: Args = .{};
    try a.add(ad(logits));
    try a.add(kind);
    try a.add(n);
    try a.add(per);
    try a.add(ad(part_v));
    try a.add(ad(part_i));
    try l.go(l.op.argmax_part, dim(parts, rows, 1), dim(256, 1, 1), 0, s, &a);
    var b: Args = .{};
    try b.add(ad(part_v));
    try b.add(ad(part_i));
    try b.add(parts);
    try b.add(ad(out));
    try l.go(l.op.argmax_join, dim(rows, 1, 1), dim(256, 1, 1), 0, s, &b);
}

/// Row r's ks[r] largest by (value desc, id asc) into ids and 16-bit values, `stride` apart; ks[r] = 0 skips the row.
pub fn tf_topk_rows(l: *const Launcher, logits: C, rows: c_int, n: c_int, ks: CI, stride: c_int, ids: I, values: P, s: S) Error!void {
    if (rows == 0) return;
    var a: Args = .{};
    try a.add(ad(logits));
    try a.add(n);
    try a.add(ad(ks));
    try a.add(stride);
    try a.add(ad(ids));
    try a.add(ad(values));
    try l.go(l.op.topk, dim(rows, 1, 1), dim(1024, 1, 1), 0, s, &a);
}

/// Limits of tf_topk_part / tf_topk_join: each slice covers at most 4096 values and selects at most 64 winners.
pub const max_part_k = 64;
pub const max_part_per = 4096;

/// tf_topk_rows in two launches over `parts` slices of `per` values, then an exact join of the `parts * k` winners.
pub fn tf_topk_parts(
    l: *const Launcher,
    logits: C,
    rows: c_int,
    n: c_int,
    per: c_int,
    parts: c_int,
    ks: CI,
    stride: c_int,
    part_ids: I,
    part_vals: P,
    ids: I,
    values: P,
    s: S,
) Error!void {
    if (rows < 0 or n < 0 or per < 1 or per > max_part_per or parts < 1 or stride <= 0 or stride > max_part_k) {
        return util.invalid("topk parts");
    }
    if (@as(i64, per) * parts < n or @as(i64, parts) * stride > max_part_per) return util.invalid("topk parts");
    if (rows == 0) return;
    var a: Args = .{};
    try a.add(ad(logits));
    try a.add(n);
    try a.add(per);
    try a.add(ad(ks));
    try a.add(stride);
    try a.add(ad(part_ids));
    try a.add(ad(part_vals));
    try l.go(l.op.topk_part, dim(parts, rows, 1), dim(256, 1, 1), 0, s, &a);
    var b: Args = .{};
    try b.add(ad(part_ids));
    try b.add(ad(part_vals));
    try b.add(parts);
    try b.add(ad(ks));
    try b.add(stride);
    try b.add(ad(ids));
    try b.add(ad(values));
    try l.go(l.op.topk_join, dim(rows, 1, 1), dim(256, 1, 1), 0, s, &b);
}

/// Maximum per-row k supported by tf_topk_merge_tail.
pub const max_merge_k = 64;

/// Merges `tail_n` tail logits (global ids starting at `tail_offset`) into each row's ks[r] top-k winners in place.
pub fn tf_topk_merge_tail(
    l: *const Launcher,
    tail_logits: C,
    rows: c_int,
    tail_n: c_int,
    tail_offset: c_int,
    ks: CI,
    stride: c_int,
    ids: I,
    values: P,
    s: S,
) Error!void {
    if (rows < 0 or tail_n < 0 or tail_offset < 0 or stride <= 0 or stride > max_merge_k) return util.invalid("topk merge tail");
    if (@as(i64, tail_offset) + tail_n > std.math.maxInt(c_int)) return util.invalid("topk merge tail");
    if (rows == 0 or tail_n == 0) return;
    var a: Args = .{};
    try a.add(ad(tail_logits));
    try a.add(tail_n);
    try a.add(tail_offset);
    try a.add(ad(ks));
    try a.add(stride);
    try a.add(ad(ids));
    try a.add(ad(values));
    try l.go(l.op.topk_merge_tail, dim(rows, 1, 1), dim(32, 1, 1), 0, s, &a);
}
