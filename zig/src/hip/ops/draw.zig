//! The draw inputs read from logits rows: argmax and the top ids.

const t = @import("types.zig");
const Ops = @import("ops.zig").Ops;
const Error = t.Error;
const Tensor = t.Tensor;
const p = t.p;
const f = t.f;
const i = t.i;
const int = t.int;

/// torch.argmax of each of `rows` logits rows (width `n`, fp16 or bf16) into device i32 `out`.
pub fn argmaxRows(o: Ops, logits: Tensor, rows: usize, n: usize, out: u64) Error!void {
    if (logits.kind == .f32) return error.BadShape;
    // a wide row in parts over the card, then their best: the same pick, as the order is total
    if (o.fused() and n >= 2 * part_values) {
        const parts = (n + part_values - 1) / part_values;
        const v = try o.arena.of(f32, rows * parts);
        const ix = try o.arena.of(i32, rows * parts);
        return o.l.tf_argmax_parts(
            p(logits.ptr),
            @backingInt(logits.kind),
            int(rows),
            int(n),
            int(part_values),
            int(parts),
            p(v),
            i(ix),
            i(out),
            o.stream,
        );
    }
    try o.l.tf_argmax_rows(p(logits.ptr), @backingInt(logits.kind), int(rows), int(n), i(out), o.stream);
}

/// argmaxRows where row r keeps only the tokens whose bit is set in its `words` u32 words at device `bits` + r * words.
pub fn argmaxRowsMasked(o: Ops, logits: Tensor, rows: usize, n: usize, bits: u64, words: usize, out: u64) Error!void {
    if (logits.kind == .f32 or !o.fused()) return error.BadShape;
    const parts = (n + part_values - 1) / part_values;
    const v = try o.arena.of(f32, rows * parts);
    const ix = try o.arena.of(i32, rows * parts);
    return o.l.tf_argmax_parts_masked(p(logits.ptr), @backingInt(logits.kind), int(rows), int(n), int(part_values), int(parts), p(bits), int(words), p(v), i(ix), i(out), o.stream);
}

/// Values a part of a wide row's argmax takes.
const part_values = 1024;

/// softmax(row r)[ids[r]] of `rows` logits rows (fp16 or bf16) into fp32 `out`; of the row's largest when `ids` is 0.
pub fn tokenProb(o: Ops, logits: Tensor, rows: usize, n: usize, ids: u64, out: u64) Error!void {
    if (logits.kind == .f32) return error.BadShape;
    try o.l.tf_token_prob(p(logits.ptr), @backingInt(logits.kind), int(rows), int(n), if (ids == 0) null else @ptrFromInt(ids), f(out), o.stream);
}

/// Each row's `ks[r]` largest by (value desc, id asc): ids (i32) and the values' 16-bit patterns, `stride` apart.
pub fn topkRows(o: Ops, logits: Tensor, rows: usize, n: usize, ks: u64, stride: usize, ids: u64, values: u64) Error!void {
    return topkRowsStrided(o, logits, rows, n, n, ks, stride, ids, values);
}

/// `topkRows` where logits rows are `row_stride` elements apart (>= active vocab `n`, ignoring padded tail columns).
pub fn topkRowsStrided(o: Ops, logits: Tensor, rows: usize, n: usize, row_stride: usize, ks: u64, stride: usize, ids: u64, values: u64) Error!void {
    if (logits.kind == .f32 or row_stride < n) return error.BadShape;
    // a wide row's candidates over the card, then their best by rank: the same picks in the same order
    const parts = (n + top_part_values - 1) / top_part_values;
    if (o.fused() and n >= 2 * top_part_values and stride <= top_max and parts <= top_parts) {
        const best = try o.arena.of(u64, rows * parts);
        const counts = try o.arena.of(i32, rows);
        const cu = try o.arena.of(u64, rows * top_cap);
        const cb = try o.arena.of(u16, rows * top_cap);
        return o.l.tf_topk_parts(p(logits.ptr), int(rows), int(n), int(row_stride), int(parts), i(ks), int(stride), p(best), i(counts), p(cu), p(cb), i(ids), p(values), o.stream);
    }
    try o.l.tf_topk_rows(p(logits.ptr), int(rows), int(n), int(row_stride), i(ks), int(stride), i(ids), p(values), o.stream);
}

/// Merges `tail_n` tail logits at global ids `[tail_offset, tail_offset + tail_n)` into each row's top-k winners.
pub fn topkMergeTail(
    o: Ops,
    tail_logits: Tensor,
    rows: usize,
    tail_n: usize,
    tail_offset: usize,
    ks: u64,
    stride: usize,
    ids: u64,
    values: u64,
) Error!void {
    if (tail_logits.kind == .f32) return error.BadShape;
    try o.l.tf_topk_merge_tail(
        p(tail_logits.ptr),
        int(rows),
        int(tail_n),
        int(tail_offset),
        i(ks),
        int(stride),
        i(ids),
        p(values),
        o.stream,
    );
}

/// Values a part of a wide row's top-k takes, the most picks a row asks, the most parts, and a row's candidates.
const top_part_values = 2048;
const top_max = 32;
const top_parts = 128;
const top_cap = 2048;
