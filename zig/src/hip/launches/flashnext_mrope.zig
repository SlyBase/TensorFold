//! Flash Next M-RoPE kernel launchers: 3D interleaved M-RoPE [11, 11, 10] QK norm+rope and indexer key pooling.
const Launcher = @import("../launches.zig").Launcher;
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
const cdiv = util.cdiv;

const threads = 256;

/// tf_qk_rope with 3D interleaved M-RoPE [11, 11, 10] positions for multimodal prompts.
pub fn qkMrope(
    l: *const Launcher,
    src: C,
    kind: c_int,
    s_row: c_longlong,
    s_head: c_int,
    weight: CF,
    eps: f32,
    rows: c_int,
    heads: c_int,
    width: c_int,
    rotary: c_int,
    theta: f32,
    pos: CI,
    rope_pos: CI,
    rope_n: c_int,
    rope_delta: c_int,
    wide: F,
    cache: P,
    total: c_int,
    s: S,
) Error!void {
    if (rows == 0 or heads == 0) return;
    var a: Args = .{};
    inline for (.{
        ad(src),
        kind,
        s_row,
        s_head,
        ad(weight),
        eps,
        rows,
        heads,
        width,
        rotary,
        theta,
        ad(pos),
        ad(rope_pos),
        rope_n,
        rope_delta,
        ad(wide),
        ad(cache),
        total,
    }) |v| try a.add(v);
    try l.go(l.fnx.qk_mrope, dim(cdiv(@as(i64, rows) * heads, 8), 1, 1), dim(threads, 1, 1), 0, s, &a);
}

/// Blocks first .. first + count of the raw indexer keys, pooled, normed and M-RoPE rotated into `pooled`.
pub fn idxPoolMrope(
    l: *const Launcher,
    raw: C,
    pooled: P,
    scale: CF,
    kind: c_int,
    first: c_int,
    pos: CI,
    rope_pos: CI,
    rope_n: c_int,
    rope_delta: c_int,
    count: c_int,
    dims: c_int,
    ratio: c_int,
    rotary: c_int,
    theta: f32,
    eps: f32,
    s: S,
) Error!void {
    if (count == 0) return;
    if (dims > threads) return util.invalid("idxPoolMrope");
    var a: Args = .{};
    inline for (.{
        ad(raw),
        ad(pooled),
        ad(scale),
        kind,
        first,
        ad(pos),
        ad(rope_pos),
        rope_n,
        rope_delta,
        dims,
        ratio,
        rotary,
        theta,
        eps,
    }) |v| try a.add(v);
    try l.go(l.fnx.idx_pool_mrope, dim(count, 1, 1), dim(threads, 1, 1), 0, s, &a);
}

/// tf_fn_idx_pool_strided's blocks rotated at their M-RoPE coordinates (`rope_pos`: the image's 3D rows).
pub fn idxPoolStridedMrope(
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
    rope_pos: CI,
    rope_n: c_int,
    rope_delta: c_int,
    s: S,
) Error!void {
    if (blocks == 0) return;
    if (dims > threads) return util.invalid("idxPoolStridedMrope");
    var a: Args = .{};
    inline for (.{
        ad(src), row_stride,   col_off, src_row0,   ad(pooled), ad(scale), kind, first, dims, ratio, rotary, theta,
        eps,     ad(rope_pos), rope_n,  rope_delta,
    }) |v| try a.add(v);
    try l.go(l.fnx.idx_pool_strided_mrope, dim(blocks, 1, 1), dim(threads, 1, 1), 0, s, &a);
}

/// tf_fn_idx_update_at's completed blocks rotated at their M-RoPE coordinates.
pub fn idxUpdateAtMrope(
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
    rope_pos: CI,
    rope_n: c_int,
    rope_delta: c_int,
    s: S,
) Error!void {
    if (rows == 0) return;
    if (dims > threads or raw_cap < ratio or @rem(raw_cap, ratio) != 0) return util.invalid("idxUpdateAtMrope");
    var a: Args = .{};
    inline for (.{
        ad(idx), row_stride, col_off,      ad(raw), raw_cap,    ad(pooled), ad(scale), kind, ad(pos), rows, dims, ratio, rotary,
        theta,   eps,        ad(rope_pos), rope_n,  rope_delta,
    }) |v| try a.add(v);
    try l.go(l.fnx.idx_update_at_mrope, dim(1, 1, 1), dim(threads, 1, 1), 0, s, &a);
}
