//! The n-gram (PLE) layer: the embedding gather and `ple.kv` projection, then the gated conv into the residual.
const hip = @import("hip");
const model = @import("model.zig");
const cache = @import("cache.zig");
const ngram = @import("ngram.zig");
const fwd = @import("forward.zig");

const Ops = hip.ops.Ops;
const Tensor = hip.ops.Tensor;
const Kind = hip.ops.Kind;
const Host = fwd.Host;
const Call = fwd.Call;
const Seg = fwd.Seg;
const Inputs = fwd.Inputs;
const take = fwd.take;

/// The n-gram layer over a segment's rows given precomputed `kv` (rows, ple.kv.n): h += gated + silu(conv) over `cin`.
pub fn ple(
    o: Ops,
    m: *const model.Model,
    host: *Host,
    c: *cache.Caches,
    h: Tensor,
    kv: Tensor,
    call: Call,
    cin: u64,
    seg_idx: usize,
    hl: hip.ops.exl3.HcLayout,
) !void {
    const d = m.dims;
    const rows = call.tokens.len;
    const mark = o.arena.mark();
    defer o.arena.release(mark);
    const gated = try take(o, m.act, rows * d.wide());
    const tail = c.layout.tail_rows * d.wide() * m.act.size();
    if (call.window and m.anchor != null and m.anchor.?.active) {
        const st = m.anchor.?;
        if (c.layout.tail_rows > 0) try o.l.fn_ple_shift(
            cin,
            c.tail(),
            st.devPrevN(),
            st.devPrevIdx(),
            @intCast(seg_idx),
            cache.max_window,
            @intCast(c.layout.tail_rows),
            @intCast(st.ple_row_u32s),
            0,
            o.stream,
        );
    } else {
        try hip.raw.copy(.{ .r = host.d, .ptr = @ptrFromInt(cin), .len = tail }, 0, c.tail(), tail, o.stream);
    }
    const kind = @backingInt(m.act);
    try o.l.fn_ple_gate_strided(
        @ptrFromInt(kv.ptr),
        @ptrFromInt(h.ptr),
        @ptrFromInt(m.ple.key_scale),
        @ptrFromInt(m.ple.query_scale),
        @ptrFromInt(m.ple.conv_scale),
        @ptrFromInt(gated.ptr),
        @ptrFromInt(cin + tail),
        kind,
        @intCast(rows),
        @intCast(d.streams),
        @intCast(d.hidden),
        d.eps,
        @intCast(hl.row_stride),
        @intCast(hl.stream_stride),
        o.stream,
    );
    try o.l.fn_ple_conv_strided(
        @ptrFromInt(cin),
        @ptrFromInt(m.ple.conv),
        @ptrFromInt(gated.ptr),
        @ptrFromInt(h.ptr),
        @ptrFromInt(h.ptr),
        kind,
        @intCast(rows),
        @intCast(d.wide()),
        @intCast(d.ple_taps),
        @intCast(d.ngram),
        @intCast(d.hidden),
        @intCast(hl.row_stride),
        @intCast(hl.stream_stride),
        o.stream,
    );
    // A single-row window under deferred anchor commits its PLE tail in-graph so keepWindows does 0 GPU work.
    if (call.window and m.anchor != null and rows == 1) {
        try hip.raw.copy(
            .{ .r = host.d, .ptr = @ptrFromInt(c.tail()), .len = tail },
            0,
            cin + d.wide() * m.act.size(),
            tail,
            o.stream,
        );
    }
    // a prompt's rows are kept: the tail moves on now; a multi-row window's waits for its keep
    if (!call.window) {
        try hip.raw.copy(
            .{ .r = host.d, .ptr = @ptrFromInt(c.tail()), .len = tail },
            0,
            cin + rows * d.wide() * m.act.size(),
            tail,
            o.stream,
        );
        for (call.marks) |mk| try hip.raw.copy(
            .{ .r = host.d, .ptr = @ptrFromInt(c.sideTail(mk.side)), .len = tail },
            0,
            cin + mk.row * d.wide() * m.act.size(),
            tail,
            o.stream,
        );
        c.history = ngram.after(c.history, call.tokens);
    }
}

/// The n-gram embedding and `ple.kv` projection for `rows` rows from `row0`; a pinned table gathers per segment.
pub fn pleKv(o: Ops, m: *const model.Model, host: *Host, in: Inputs, segs: []const Seg, row0: usize, rows: usize) !Tensor {
    const d = m.dims;
    const t = host.tables;
    const first = row0 * ngram.heads;
    // BF16 rows as the source stores them (tables_bf16.zig): already contiguous [rows, ple_dim] on device when bf16.
    const emb: Tensor = if (t.rows.raw and m.act == .bf16)
        .{ .ptr = in.words + first * t.wordBytes(), .kind = .bf16 }
    else blk: {
        const dst = try take(o, m.act, rows * d.ple_dim);
        if (host.ple_pin) |pin| {
            var r0 = row0;
            for (segs, 0..) |g, si| {
                const at_row = dst.ptr + (r0 - row0) * d.ple_dim * m.act.size();
                try pin.gather(o, t, in.tokens, in.ngram_meta, g.tokens.len, r0, si, at_row, @backingInt(m.act));
                r0 += g.tokens.len;
            }
        } else if (t.rows.raw) try o.l.tf_embed_dense(
            @ptrFromInt(in.words + first * t.wordBytes()),
            @backingInt(Kind.bf16),
            @ptrFromInt(in.local),
            @intCast(rows * ngram.heads),
            @intCast(t.rows.dims),
            @ptrFromInt(dst.ptr),
            @backingInt(m.act),
            o.stream,
        ) else if (t.rows.sym) try o.l.tf_embed_rows_q8(
            @ptrFromInt(in.words + first * t.wordBytes()),
            @ptrFromInt(in.scales + first * t.tableBytes()),
            @ptrFromInt(in.local),
            @intCast(rows * ngram.heads),
            @intCast(t.rows.group),
            @intCast(t.rows.dims),
            @ptrFromInt(dst.ptr),
            @backingInt(m.act),
            o.stream,
        ) else try o.l.tf_embed_rows(
            @ptrFromInt(in.words + first * t.wordBytes()),
            @ptrFromInt(in.scales + first * t.tableBytes()),
            @ptrFromInt(in.biases + first * t.tableBytes()),
            @backingInt(Kind.bf16),
            @ptrFromInt(in.local),
            @intCast(rows * ngram.heads),
            t.rows.bits,
            @intCast(t.rows.group),
            @intCast(t.rows.dims),
            @ptrFromInt(dst.ptr),
            @backingInt(m.act),
            o.stream,
        );
        break :blk dst;
    };
    if (!o.prefill and m.ple.kv_q != 0 and m.ple.kv_sc != 0 and o.l.hc_i8 and rows <= 64 and m.ple.kv.k >= 1024 and m.ple.kv.k % 128 == 0) {
        const out = try take(o, m.act, rows * m.ple.kv.n);
        if (m.ple.kv_w12 and o.l.dense.wmma12 and emb.kind == .bf16 and out.kind == .bf16) {
            try hip.exl3.plainColWmmaI8(o.l, emb.ptr, m.ple.kv_q, m.ple.kv_sc, out.ptr, rows, m.ple.kv.n, m.ple.kv.k, o.stream);
        } else {
            try hip.exl3.plainColI8(o.l, emb.ptr, @backingInt(emb.kind), m.ple.kv_q, m.ple.kv_sc, out.ptr, @backingInt(out.kind), rows, m.ple.kv.n, m.ple.kv.k, o.stream);
        }
        return out;
    }
    return o.project(emb, m.ple.kv, rows, false);
}

/// Batched single-token multi-stream BF16 PLE layer (2 launches, 0 copies, in-place tail shift).
pub fn pleBatch(o: Ops, m: *const model.Model, h: Tensor, kv: Tensor, tails: u64, rows: usize) !void {
    const d = m.dims;
    const mark = o.arena.mark();
    defer o.arena.release(mark);
    const gated = try take(o, m.act, rows * d.wide());
    const cin_new = try take(o, m.act, rows * d.wide());
    try o.l.fn_ple_gate(
        @ptrFromInt(kv.ptr),
        @ptrFromInt(h.ptr),
        @ptrFromInt(m.ple.key_scale),
        @ptrFromInt(m.ple.query_scale),
        @ptrFromInt(m.ple.conv_scale),
        @ptrFromInt(gated.ptr),
        @ptrFromInt(cin_new.ptr),
        @backingInt(m.act),
        @intCast(rows),
        @intCast(d.streams),
        @intCast(d.hidden),
        d.eps,
        o.stream,
    );
    try hip.launches.flashnext.pleConvBatchBf16(
        o.l,
        tails,
        @ptrFromInt(cin_new.ptr),
        @ptrFromInt(m.ple.conv),
        @ptrFromInt(gated.ptr),
        @ptrFromInt(h.ptr),
        @ptrFromInt(h.ptr),
        @intCast(rows),
        @intCast(d.wide()),
        @intCast(d.ple_taps),
        @intCast(d.ngram),
        o.stream,
    );
}
