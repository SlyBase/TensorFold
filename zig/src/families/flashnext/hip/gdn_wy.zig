//! gfx12 WMMA chunked WY prompt path for Flash Next's Gated DeltaNet mixer.
const std = @import("std");
const hip = @import("hip");
const model = @import("model.zig");
const forward = @import("forward.zig");
const mixers = @import("mixers.zig");
const exl3_path = @import("exl3_fused_path.zig");

const Ops = hip.ops.Ops;
const Tensor = hip.ops.Tensor;
const wy = hip.launches.gdn_wy;

pub fn eligible(o: Ops, m: *const model.Model, rows: usize, window: bool) bool {
    const d = m.dims;
    return !window and o.fused() and o.l.gdn_wy.wmma12 and
        wy.fits(rows, d.key_heads, d.value_heads, d.key_dim, d.value_dim, d.conv, @backingInt(m.act));
}

/// Fused conv4, QK-norm, gates, WY chunk scan and gated RMSNorm over every segment (handling prompt-cache marks).
pub fn linear(
    o: Ops,
    m: *const model.Model,
    l: model.Linear,
    segs: []const forward.Seg,
    index: usize,
    qkv: Tensor,
    z: Tensor,
    a: Tensor,
    b: Tensor,
    rows: usize,
    io: ?mixers.FusedIo,
) !Tensor {
    const d = m.dims;
    const ch = d.convWidth();
    const vw = d.value_heads * d.value_dim;
    const hc = if (io) |f| f.hc_h != 0 and l.out.exl3 != null and !l.out.partial else false;
    // the rec epilogue rotates the output itself when its consumer takes pre-rotated rows (W4A8 rotates its own)
    const fuse_exl3 = if (l.out.exl3) |h|
        !l.out.partial and h.experts == 1 and hip.launches.exl3.fits(rows, l.out.k, l.out.n) and l.out.k == vw and
            !o.l.exl3_adapter.denseInt8()
    else
        false;
    const suh: u64 = if (fuse_exl3) l.out.exl3.?.suh else 0;
    const out = try forward.take(o, if (fuse_exl3) .f16 else m.act, rows * vw);
    const mark = o.arena.mark();
    var max_seg: usize = 0;
    for (segs) |g| max_seg = @max(max_seg, g.tokens.len);
    const sub = @min(wy.sub_tokens, @max(@as(usize, 1), max_seg));
    const scratch = try o.arena.take(wy.Workspace.bytesFor(max_seg, sub, d.key_heads, d.value_heads));
    const conv_bytes = (d.conv - 1) * ch * 4;
    const next = try o.arena.take(conv_bytes);
    var at_row: usize = 0;
    for (segs) |g| {
        const n = g.tokens.len;
        const st = g.c.linearAt(index);
        var from: usize = 0;
        var conv_st = st.conv;
        for (g.marks) |mk| {
            const side = g.c.sideLinear(mk.side, index);
            try span(o, m, l, qkv, z, a, b, out, suh, scratch, at_row + from, mk.row - from, conv_st, side.conv, st.state, sub);
            if (o.stream != hip.counting) try hip.runtime.check(o.l.r.api.hipMemcpyDtoDAsync(
                @ptrFromInt(side.state),
                @ptrFromInt(st.state),
                g.c.layout.state_bytes,
                o.stream,
            ));
            from = mk.row;
            conv_st = side.conv;
        }
        try span(o, m, l, qkv, z, a, b, out, suh, scratch, at_row + from, n - from, conv_st, next, st.state, sub);
        if (o.stream != hip.counting) try hip.runtime.check(o.l.r.api.hipMemcpyDtoDAsync(
            @ptrFromInt(st.conv),
            @ptrFromInt(next),
            conv_bytes,
            o.stream,
        ));
        at_row += n;
    }
    o.arena.release(mark);
    // the fused prefill writes the branch into the HC streams itself: its caller keeps nothing of the return
    if (hc) {
        const f = io.?;
        if (fuse_exl3) {
            try hip.ops.exl3.denseFusedHcWrite(o, out.ptr, l.out, rows, f.hc_h, f.hc_inject, f.hc_part_sq, m.act, d.streams, f.hc_layout);
        } else try exl3_path.gatedOutFused(o, m, l, out, rows, f);
        return .{ .ptr = 0, .kind = m.act };
    }
    if (fuse_exl3) return hip.ops.exl3.projectRotated(o, out.ptr, m.act, l.out, l.out.exl3.?, rows, false);
    return o.project(out, l.out, rows, l.out.partial);
}

fn span(
    o: Ops,
    m: *const model.Model,
    l: model.Linear,
    qkv: Tensor,
    z: Tensor,
    a: Tensor,
    b: Tensor,
    out: Tensor,
    suh: u64,
    scratch: u64,
    row: usize,
    len: usize,
    conv_st: u64,
    nst: u64,
    state: u64,
    sub: usize,
) !void {
    const d = m.dims;
    const ch = d.convWidth();
    const vw = d.value_heads * d.value_dim;
    if (len == 0) {
        if (o.stream != hip.counting and conv_st != nst) try hip.runtime.check(o.l.r.api.hipMemcpyDtoDAsync(
            @ptrFromInt(nst),
            @ptrFromInt(conv_st),
            (d.conv - 1) * ch * 4,
            o.stream,
        ));
        return;
    }
    try wy.prefill(o.l, .{
        .qkv = forward.at(qkv, row * ch).ptr,
        .cw = l.conv,
        .cst = conv_st,
        .nst = nst,
        .qw = m.qk.q,
        .kw_w = m.qk.k,
        .qk_eps = m.qk.eps,
        .a_in = forward.at(a, row * d.value_heads).ptr,
        .b_in = forward.at(b, row * d.value_heads).ptr,
        .a_log = l.a_log,
        .dt_bias = l.dt_bias,
        .state = state,
        .norm_w = l.norm,
        .z = forward.at(z, row * vw).ptr,
        .out = forward.at(out, row * vw).ptr,
        .suh = suh,
        .norm_eps = d.eps,
        .sigmoid_gate = d.gate == .sigmoid,
        .kind = @backingInt(m.act),
        .length = len,
        .key_heads = d.key_heads,
        .value_heads = d.value_heads,
        .scratch = scratch,
        .sub_len = sub,
        .state_f16 = m.gdn_state_f16,
    }, o.stream);
}
