//! M-RoPE helpers for Flash Next sparse attention: 3D interleaved [11, 11, 10] QK norm+rope and indexer pooling.
const hip = @import("hip");
const model = @import("model.zig");
const forward = @import("forward.zig");
const cache_mod = @import("cache.zig");
const media_mod = @import("media.zig");

const Ops = hip.ops.Ops;
const Tensor = hip.ops.Tensor;

pub fn hasMedia(segs: []const forward.Seg) bool {
    for (segs) |g| if (g.media != null) return true;
    return false;
}

/// Applies QK norm + RoPE or M-RoPE to `src` for one segment, writing fp32 `wide` and/or `cache`.
pub fn qk(
    o: Ops,
    src: Tensor,
    s_row: usize,
    s_head: usize,
    weight: u64,
    eps: f32,
    rows: usize,
    heads: usize,
    width: usize,
    rotary: usize,
    theta: f32,
    dev_pos: u64,
    media: ?media_mod.MediaView,
    wide: ?u64,
    cache: ?u64,
    total: usize,
) !void {
    const mv = media orelse return o.qkRope(
        src,
        s_row,
        s_head,
        weight,
        eps,
        rows,
        heads,
        width,
        rotary,
        theta,
        dev_pos,
        wide,
        cache,
        total,
    );
    try o.l.fn_qk_mrope(
        @ptrFromInt(src.ptr),
        @backingInt(src.kind),
        @intCast(s_row),
        @intCast(s_head),
        @ptrFromInt(weight),
        eps,
        @intCast(rows),
        @intCast(heads),
        @intCast(width),
        @intCast(rotary),
        theta,
        @ptrFromInt(dev_pos),
        @ptrFromInt(mv.rope),
        @intCast(mv.n),
        mv.delta,
        if (wide) |w| @ptrFromInt(w) else null,
        if (cache) |c| @ptrFromInt(c) else null,
        @intCast(total),
        o.stream,
    );
}

/// Pools completed indexer blocks using 3D M-RoPE for image-bearing segments (prompt or graphed window).
pub fn idxPool(
    o: Ops,
    raw: u64,
    pooled: u64,
    scale: u64,
    kind: c_int,
    first: usize,
    at_pos: ?u64,
    count: usize,
    d: model.Dims,
    mv: media_mod.MediaView,
) !void {
    try o.l.fn_idx_pool_mrope(
        @ptrFromInt(raw),
        @ptrFromInt(pooled),
        @ptrFromInt(scale),
        kind,
        @intCast(first),
        if (at_pos) |p| @ptrFromInt(p) else null,
        @ptrFromInt(mv.rope),
        @intCast(mv.n),
        mv.delta,
        @intCast(count),
        @intCast(d.index_dim),
        @intCast(d.index_ratio),
        @intCast(d.rotary),
        d.theta,
        d.eps,
        o.stream,
    );
}

/// Completed indexer blocks pooled from strided rows of `src`: M-RoPE coordinates when the segment carries an image.
pub fn poolStrided(o: Ops, media: ?media_mod.MediaView, src: u64, row_stride: usize, col_off: usize, src_row0: usize, pooled: u64, scale: u64, kind: c_int, first: usize, blocks: usize, d: model.Dims) !void {
    const di: c_int = @intCast(d.index_dim);
    const ratio: c_int = @intCast(d.index_ratio);
    const rotary: c_int = @intCast(d.rotary);
    if (media) |mv| return o.l.fn_idx_pool_strided_mrope(
        @ptrFromInt(src),
        @intCast(row_stride),
        @intCast(col_off),
        @intCast(src_row0),
        @ptrFromInt(pooled),
        @ptrFromInt(scale),
        kind,
        @intCast(first),
        @intCast(blocks),
        di,
        ratio,
        rotary,
        d.theta,
        d.eps,
        @ptrFromInt(mv.rope),
        @intCast(mv.n),
        mv.delta,
        o.stream,
    );
    try o.l.fn_idx_pool_strided(
        @ptrFromInt(src),
        @intCast(row_stride),
        @intCast(col_off),
        @intCast(src_row0),
        @ptrFromInt(pooled),
        @ptrFromInt(scale),
        kind,
        @intCast(first),
        @intCast(blocks),
        di,
        ratio,
        rotary,
        d.theta,
        d.eps,
        o.stream,
    );
}

/// A window's raw indexer keys into the open-block ring at `pos`, completed blocks pooled (M-RoPE with an image).
pub fn updateAt(o: Ops, media: ?media_mod.MediaView, idx: u64, row_stride: usize, col_off: usize, raw: u64, raw_cap: usize, pooled: u64, scale: u64, kind: c_int, pos: u64, rows: usize, d: model.Dims) !void {
    const di: c_int = @intCast(d.index_dim);
    const ratio: c_int = @intCast(d.index_ratio);
    const rotary: c_int = @intCast(d.rotary);
    if (media) |mv| return o.l.fn_idx_update_at_mrope(
        @ptrFromInt(idx),
        @intCast(row_stride),
        @intCast(col_off),
        @ptrFromInt(raw),
        @intCast(raw_cap),
        @ptrFromInt(pooled),
        @ptrFromInt(scale),
        kind,
        @ptrFromInt(pos),
        @intCast(rows),
        di,
        ratio,
        rotary,
        d.theta,
        d.eps,
        @ptrFromInt(mv.rope),
        @intCast(mv.n),
        mv.delta,
        o.stream,
    );
    try o.l.fn_idx_update_at(
        @ptrFromInt(idx),
        @intCast(row_stride),
        @intCast(col_off),
        @ptrFromInt(raw),
        @intCast(raw_cap),
        @ptrFromInt(pooled),
        @ptrFromInt(scale),
        kind,
        @ptrFromInt(pos),
        @intCast(rows),
        di,
        ratio,
        rotary,
        d.theta,
        d.eps,
        o.stream,
    );
}

/// Updates the open-block raw indexer key ring and pools completed blocks into `kv.pooled`.
pub fn updateIndexer(
    o: Ops,
    m: *const model.Model,
    d: model.Dims,
    s: model.Sparse,
    kv: cache_mod.SparseView,
    raw_cap: usize,
    idx: Tensor,
    off: usize,
    n: usize,
    pos: usize,
    at_pos: u64,
    graphed: bool,
    media: ?media_mod.MediaView,
) !void {
    const di = d.index_dim;
    const width = (d.index_heads + 1) * di;
    const kind = @backingInt(m.act);
    // Every verify window populates the open-block raw ring before pooling so partial rejection keeps raw keys valid.
    if (graphed or (o.window and n + d.index_ratio - 1 <= raw_cap)) {
        return updateAt(o, media, forward.at(idx, off * width).ptr, width, d.index_heads * di, kv.raw, raw_cap, kv.pooled, s.ik_norm, kind, at_pos, n, d);
    }
    const ratio = d.index_ratio;
    const tail = pos % ratio;
    const end = pos + n;
    const blocks = end / ratio;
    const first_block = pos / ratio;
    const col_off = d.index_heads * di;
    var mid_start = first_block;
    if (tail > 0) {
        const need = @min(n, ratio - tail);
        const slot0 = pos % raw_cap;
        try o.copyCols(forward.at(idx, off * width), width, col_off, kv.raw + slot0 * di * m.act.size(), need, di);
        if (tail + need == ratio) {
            const ring0 = (first_block * ratio) % raw_cap;
            try poolStrided(o, media, kv.raw, di, 0, ring0, kv.pooled + first_block * di * m.act.size(), s.ik_norm, kind, first_block, 1, d);
            mid_start = first_block + 1;
        }
    }
    if (blocks > mid_start) {
        const src_row0 = mid_start * ratio - pos;
        try poolStrided(o, media, forward.at(idx, off * width).ptr, width, col_off, src_row0, kv.pooled + mid_start * di * m.act.size(), s.ik_norm, kind, mid_start, blocks - mid_start, d);
    }
    const rem = end % ratio;
    if (rem > 0 and !(tail > 0 and tail + n < ratio)) {
        const slot_end = (blocks * ratio) % raw_cap;
        try o.copyCols(forward.at(idx, (off + n - rem) * width), width, col_off, kv.raw + slot_end * di * m.act.size(), rem, di);
    }
}
