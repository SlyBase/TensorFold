//! FlashNext hyper-connections on HIP: the block input and inject gates from the normed streams, and the branch norm.
const hip = @import("hip");
const model = @import("model.zig");
const hc_router = @import("hc_router.zig");

const Ops = hip.ops.Ops;
const Tensor = hip.ops.Tensor;
const Kind = hip.ops.Kind;

fn take(o: Ops, kind: Kind, n: usize) !Tensor {
    return .{ .ptr = try o.arena.take(n * kind.size()), .kind = kind };
}

fn plainF16Weight(proj: hip.quant.Projection) ?u64 {
    if (proj.nvfp4 != null or proj.fp8 != null or proj.exl3 != null) return null;
    return switch (proj.handle orelse return null) {
        .dense => |h| if (h.dtype == .f16) h.weight else null,
        .mlx, .bf16 => null,
    };
}

/// A hyper-connection's read of the normed streams `x`: the block input, and the inject gates when `inject` is set.
pub fn hcPre(o: Ops, m: *const model.Model, hc: model.Hc, x: Tensor, rows: usize, inject: ?Tensor) !Tensor {
    const d = m.dims;
    const act = try take(o, m.act, rows * d.low);
    const kind = @backingInt(m.act);
    const down_w = plainF16Weight(hc.down);
    const dn_align: usize = if (hc.i8.down_hi != 0) 8 else 16;
    if (o.fused() and o.l.hc_i8 and hc.i8.down_q != 0 and !hc.down.partial and hc.down.k >= 1024 and hc.down.k % 128 == 0 and
        hc.down.n == d.low + (if (inject != null) d.streams else 0) and x.ptr % 16 == 0 and hc.i8.down_q % dn_align == 0)
    {
        if (hc.i8.down_hi != 0) {
            try hip.exl3.hcGatesQ6(o.l, x.ptr, @backingInt(x.kind), hc.i8.down_q, hc.i8.down_hi, hc.i8.down_sc, act.ptr, if (inject) |i| i.ptr else 0, kind, rows, hc.down.n, hc.down.k, d.low, d.streams, o.stream);
        } else if (hc.i8.w12_packed and o.l.dense.wmma12 and m.hc_work != 0 and x.kind == .bf16 and m.act == .bf16 and
            d.hidden == 2048 and d.streams == 4 and d.low == 256 and hc.down.k == d.wide() and
            (hc.down.n == 256 or hc.down.n == 260))
        {
            var off: usize = 0;
            while (off < rows) {
                const n = @min(rows - off, hip.exl3.hc_plain.hc_wmma_max_rows);
                try hip.exl3.hc_plain.hcGatesI8Wmma(o.l, .{
                    .x = x.ptr + off * d.wide() * 2,
                    .dn_q = hc.i8.down_q,
                    .dn_sc = hc.i8.down_sc,
                    .act = act.ptr + off * d.low * 2,
                    .inj_out = if (inject) |i| i.ptr + off * d.streams * 2 else 0,
                    .work = m.hc_work,
                    .rows = @intCast(n),
                    .n_down = @intCast(hc.down.n),
                }, o.stream);
                off += n;
            }
        } else {
            try hip.exl3.hcGatesI8(o.l, x.ptr, @backingInt(x.kind), hc.i8.down_q, hc.i8.down_sc, act.ptr, if (inject) |i| i.ptr else 0, kind, rows, hc.down.n, hc.down.k, d.low, d.streams, o.stream);
        }
    } else if (o.fused() and down_w != null and !hc.down.partial and hc.down.k >= 1024 and hc.down.k % 8 == 0 and
        hc.down.n == d.low + (if (inject != null) d.streams else 0) and x.ptr % 16 == 0 and down_w.? % 16 == 0)
    {
        try hip.exl3.plainHcGates(o.l, x.ptr, @backingInt(x.kind), down_w.?, act.ptr, if (inject) |i| i.ptr else 0, kind, rows, hc.down.n, hc.down.k, d.low, d.streams, o.stream);
    } else {
        const z = try o.project(x, hc.down, rows, true);
        try o.l.fn_hc_gates(
            @ptrFromInt(z.ptr),
            @ptrFromInt(act.ptr),
            if (inject) |i| @ptrFromInt(i.ptr) else null,
            kind,
            @intCast(rows),
            @intCast(d.low),
            @intCast(d.streams),
            o.stream,
        );
    }
    const mixed = try take(o, m.act, rows * d.hidden);
    const up_w = plainF16Weight(hc.up);
    const up_align: usize = if (hc.i8.up_hi != 0) 8 else 16;
    if (o.fused() and o.l.hc_i8 and hc.i8.up_q != 0 and !hc.up.partial and hc.up.k < 1024 and hc.up.k % 128 == 0 and
        d.streams <= 4 and hc.up.n == d.streams * d.hidden and x.kind == m.act and act.ptr % 16 == 0 and hc.i8.up_q % up_align == 0)
    {
        if (hc.i8.up_hi != 0) {
            try hip.exl3.hcMixQ6(
                o.l,
                act.ptr,
                kind,
                hc.i8.up_q,
                hc.i8.up_hi,
                hc.i8.up_sc,
                x.ptr,
                mixed.ptr,
                kind,
                rows,
                d.streams,
                d.hidden,
                hc.up.k,
                o.stream,
            );
        } else if (hc.i8.w12_packed and o.l.dense.wmma12 and m.act == .bf16 and d.hidden == 2048 and d.streams == 4 and
            d.low == 256 and hc.up.k == 256 and mixed.ptr % 16 == 0 and x.ptr % 16 == 0)
        {
            try hip.exl3.hc_plain.hcMixI8Wmma(
                o.l,
                act.ptr,
                hc.i8.up_q,
                hc.i8.up_sc,
                x.ptr,
                mixed.ptr,
                rows,
                o.stream,
            );
        } else {
            try hip.exl3.hcMixI8(
                o.l,
                act.ptr,
                kind,
                hc.i8.up_q,
                hc.i8.up_sc,
                x.ptr,
                mixed.ptr,
                kind,
                rows,
                d.streams,
                d.hidden,
                hc.up.k,
                o.stream,
            );
        }
    } else if (o.fused() and up_w != null and !hc.up.partial and hc.up.k < 1024 and hc.up.k % 8 == 0 and
        d.streams <= 4 and hc.up.n == d.streams * d.hidden and x.kind == m.act and act.ptr % 16 == 0 and up_w.? % 16 == 0)
    {
        try hip.exl3.plainHcMix(
            o.l,
            act.ptr,
            kind,
            up_w.?,
            x.ptr,
            mixed.ptr,
            kind,
            rows,
            d.streams,
            d.hidden,
            hc.up.k,
            o.stream,
        );
    } else {
        const g = try o.project(act, hc.up, rows, true);
        try o.l.fn_hc_mix(
            @ptrFromInt(g.ptr),
            @ptrFromInt(x.ptr),
            @ptrFromInt(mixed.ptr),
            kind,
            @intCast(rows),
            @intCast(d.streams),
            @intCast(d.hidden),
            o.stream,
        );
    }
    return mixed;
}

/// A block's output into the streams, then their norm: a tp rank's fp32 share is gathered and summed in the kernel.
pub fn hcBranch(o: Ops, m: *const model.Model, h: Tensor, branch: Tensor, inject: Tensor, x: Tensor, scale: u64, rows: usize) !void {
    if (branch.kind != .f32) return hcNorm(o, m, h, branch, inject, x, scale, rows);
    const d = m.dims;
    const c = m.tp.?;
    const n = rows * d.hidden;
    const parts = try o.arena.of(f32, c.world * n);
    try c.allGather(branch.ptr, parts, n, .f32, o.stream);
    try o.l.fn_hc_norm_shares(@ptrFromInt(h.ptr), @ptrFromInt(parts), @ptrFromInt(inject.ptr), @ptrFromInt(h.ptr), @ptrFromInt(x.ptr), @ptrFromInt(scale), @backingInt(m.act), @intCast(rows), @intCast(d.streams), @intCast(d.hidden), d.eps, @intCast(c.world), @intCast(n), o.stream);
}

fn hcFuseReady(hc: model.Hc, d: model.Dims, with_inj: bool) bool {
    const need_n = d.low + if (with_inj) d.streams else 0;
    const dn_align: usize = if (hc.i8.down_hi != 0) 8 else 16;
    const up_align: usize = if (hc.i8.up_hi != 0) 8 else 16;
    return hc.i8.down_q != 0 and hc.i8.down_q % dn_align == 0 and !hc.down.partial and hc.down.k == d.wide() and
        hc.down.n == need_n and hc.i8.up_q != 0 and hc.i8.up_q % up_align == 0 and !hc.up.partial and
        hc.up.k == d.low and hc.up.n == d.wide();
}

/// Whether `m` and `rows` qualify for fusing hc_norm into INT8 hc_gates_i8 (dims=2048, streams=4, M <= 16).
pub fn canFuseNorm(o: Ops, m: *const model.Model, rows: usize) bool {
    const d = m.dims;
    if (!o.fused() or !o.l.hc_i8 or m.tp != null or rows == 0 or rows > hc_norm_gates_rows or m.act != .bf16) return false;
    if (d.streams != 4 or d.hidden != 2048 or d.low == 0 or d.low % 128 != 0 or m.layers.len == 0) return false;
    for (m.layers) |l| if (!hcFuseReady(l.ahc, d, true) or !hcFuseReady(l.mhc, d, true)) return false;
    return hcFuseReady(m.mix, d, false);
}

/// Ping-pong stream buffers and deferred MoE branch state for fused hc_norm + hc_gates_i8 decode.
pub const FuseState = struct {
    on: bool,
    h_cur: Tensor,
    h_alt: Tensor,
    x: Tensor,
    act: Tensor,
    mix: Tensor,
    inj_a: Tensor,
    inj_b: Tensor,
    pending_y: ?Tensor = null,
    pending_mark: ?usize = null,
    rbuf: hc_router.Buf = .{},

    pub fn init(o: Ops, m: *const model.Model, h: Tensor, x: Tensor, rows: usize, enabled: bool) !FuseState {
        const d = m.dims;
        if (!enabled) return .{ .on = false, .h_cur = h, .h_alt = h, .x = x, .act = .{ .ptr = 0, .kind = m.act }, .mix = .{ .ptr = 0, .kind = m.act }, .inj_a = .{ .ptr = 0, .kind = m.act }, .inj_b = .{ .ptr = 0, .kind = m.act } };
        return .{
            .on = true,
            .h_cur = h,
            .h_alt = try take(o, m.act, rows * d.wide()),
            .x = x,
            .act = try take(o, m.act, rows * d.low),
            .mix = try take(o, m.act, rows * d.hidden),
            .inj_a = try take(o, m.act, rows * d.streams),
            .inj_b = try take(o, m.act, rows * d.streams),
            .rbuf = try hc_router.Buf.init(o, m, rows, enabled),
        };
    }

    pub const TapOut = struct { rings: u64 = 0, pos: u64 = 0, slot: c_int = 0, n: c_int = 0, rows: c_int = 0 };
    pub fn preAttn(st: *FuseState, o: Ops, m: *const model.Model, ahc: model.Hc, rows: usize, tap: TapOut) !bool {
        const inj_in: ?Tensor = if (st.pending_y != null) st.inj_b else null;
        const ok = try hcPreNorm(o, m, ahc, st.h_cur, st.pending_y, inj_in, st.h_alt, st.x, rows, st.inj_a, st.act, st.mix, tap);
        if (st.pending_y != null) {
            const tmp = st.h_cur;
            st.h_cur = st.h_alt;
            st.h_alt = tmp;
            st.pending_y = null;
        }
        if (st.pending_mark) |pm| {
            o.arena.release(pm);
            st.pending_mark = null;
        }
        return ok;
    }

    pub fn commitPreMoe(st: *FuseState) void {
        const tmp = st.h_cur;
        st.h_cur = st.h_alt;
        st.h_alt = tmp;
    }

    pub fn preMoe(st: *FuseState, o: Ops, m: *const model.Model, mhc: model.Hc, r: hip.moe.Routed, branch: Tensor, rows: usize) !?hip.moe.PreRouted {
        const pre = try hc_router.tryPreMoeRouter(o, m, mhc, r, st.rbuf, st.h_cur, branch, st.inj_a, st.h_alt, st.x, st.inj_b, st.act, st.mix, rows);
        if (pre == null) _ = try hcPreNorm(o, m, mhc, st.h_cur, branch, st.inj_a, st.h_alt, st.x, rows, st.inj_b, st.act, st.mix, .{});
        st.commitPreMoe();
        return pre;
    }

    /// Flush deferred MoE output via standalone hcBranch (before PLE or non-.all tail) and release its arena mark.
    pub fn flushPending(st: *FuseState, o: Ops, m: *const model.Model, scale: u64, rows: usize) !void {
        if (st.pending_y) |py| {
            try hcBranch(o, m, st.h_cur, py, st.inj_b, st.x, scale, rows);
            st.pending_y = null;
        }
        if (st.pending_mark) |pm| {
            o.arena.release(pm);
            st.pending_mark = null;
        }
    }

    /// Consume deferred MoE output and run final `m.mix` norm+gates+mix into `mix`.
    pub fn finishAll(st: *FuseState, o: Ops, m: *const model.Model, rows: usize) !Tensor {
        const inj_in: ?Tensor = if (st.pending_y != null) st.inj_b else null;
        _ = try hcPreNorm(o, m, m.mix, st.h_cur, st.pending_y, inj_in, st.h_alt, st.x, rows, null, st.act, st.mix, .{});
        if (st.pending_y != null) {
            const tmp = st.h_cur;
            st.h_cur = st.h_alt;
            st.h_alt = tmp;
            st.pending_y = null;
        }
        if (st.pending_mark) |pm| {
            o.arena.release(pm);
            st.pending_mark = null;
        }
        return st.mix;
    }
};

/// Rows up to which the norm runs inside the WMMA gates launch (R9700: -2.6 us a site at 2 rows, +1.7 at 8).
const hc_norm_gates_rows = hip.exl3.hc_plain.norm.hc_norm_gates_mix_max_rows;
/// Rows up to which the gates and the mix share one launch.
const hc_gates_mix_rows = hip.exl3.hc_plain.hc_gates_mix_max_rows;

/// Fused hc_norm + INT8 hc.down + INT8 hc.up/mix: writes updated `h_out` (when `branch` is set) and `x`, then `mixed`.
pub fn hcPreNorm(
    o: Ops,
    m: *const model.Model,
    hc: model.Hc,
    h_in: Tensor,
    branch: ?Tensor,
    inj_in: ?Tensor,
    h_out: Tensor,
    x: Tensor,
    rows: usize,
    inj_out: ?Tensor,
    act: Tensor,
    mixed: Tensor,
    tap: FuseState.TapOut,
) !bool {
    const d = m.dims;
    const kind = @backingInt(m.act);
    if (rows == 1 and m.hc_work != 0 and hc.i8.down_hi == 0 and hc.i8.up_hi == 0 and
        d.hidden == 2048 and d.streams == 4 and d.low == 256 and hc.up.k == 256 and
        (hc.down.n == 256 or hc.down.n == 260) and (inj_out == null or hc.down.n == 260) and
        (kind == 1 or kind == 2))
    {
        if (hc.i8.w12_packed and o.l.dense.wmma12 and kind == 2) {
            try hip.exl3.hc_plain.hcNormGatesMixI8Wmma(o.l, .{
                .h_in = h_in.ptr,
                .branch = if (branch) |b| b.ptr else 0,
                .inj_in = if (inj_in) |i| i.ptr else 0,
                .h_out = if (branch != null) h_out.ptr else 0,
                .x_out = x.ptr,
                .scale = hc.scale,
                .dn_q = hc.i8.down_q,
                .dn_sc = hc.i8.down_sc,
                .up_q = hc.i8.up_q,
                .up_sc = hc.i8.up_sc,
                .act = act.ptr,
                .inj_out = if (inj_out) |i| i.ptr else 0,
                .mixed = mixed.ptr,
                .work = m.hc_work,
                .eps = d.eps,
                .n_down = @intCast(hc.down.n),
            }, o.stream);
            return false;
        }
        try hip.exl3.hc_plain.hcNormGatesMixI8(
            o.l,
            h_in.ptr,
            if (branch) |b| b.ptr else 0,
            if (inj_in) |i| i.ptr else 0,
            if (branch != null) h_out.ptr else 0,
            x.ptr,
            hc.scale,
            d.eps,
            hc.i8.down_q,
            hc.i8.down_sc,
            hc.i8.up_q,
            hc.i8.up_sc,
            act.ptr,
            if (inj_out) |i| i.ptr else 0,
            mixed.ptr,
            m.hc_work,
            kind,
            hc.down.n,
            o.stream,
        );
        return false;
    }
    const wmma_ok = hc.i8.w12_packed and o.l.dense.wmma12 and m.hc_work != 0 and kind == 2 and
        hc.i8.down_hi == 0 and hc.i8.up_hi == 0 and d.hidden == 2048 and d.streams == 4 and
        d.low == 256 and hc.up.k == 256 and (hc.down.n == 256 or hc.down.n == 260) and
        (inj_out == null or hc.down.n == 260);
    if (wmma_ok and rows <= hc_norm_gates_rows) {
        const gates: hip.exl3.hc_plain.HcGatesWmmaArgs = .{
            .x = x.ptr,
            .dn_q = hc.i8.down_q,
            .dn_sc = hc.i8.down_sc,
            .act = act.ptr,
            .inj_out = if (inj_out) |i| i.ptr else 0,
            .work = m.hc_work,
            .rows = @intCast(rows),
            .n_down = @intCast(hc.down.n),
        };
        if (rows <= hc_norm_gates_rows) {
            try hip.exl3.hc_plain.norm.hcNormGatesMixRowsI8Wmma(o.l, .{
                .gates = .{
                    .gates = gates,
                    .h_in = h_in.ptr,
                    .branch = if (branch) |b| b.ptr else 0,
                    .inj_in = if (inj_in) |i| i.ptr else 0,
                    .h_out = if (branch != null) h_out.ptr else 0,
                    .x_out = x.ptr,
                    .scale = hc.scale,
                    .eps = d.eps,
                },
                .up_q = hc.i8.up_q,
                .up_sc = hc.i8.up_sc,
                .mixed = mixed.ptr,
                .tap_rings = tap.rings,
                .tap_pos = tap.pos,
                .tap_slot = tap.slot,
                .tap_n = tap.n,
                .tap_rows = tap.rows,
            }, o.stream);
            return tap.rings != 0;
        }
        try o.l.fn_hc_norm(
            @ptrFromInt(h_in.ptr),
            if (branch) |b| @ptrFromInt(b.ptr) else null,
            if (inj_in) |i| @ptrFromInt(i.ptr) else null,
            if (branch != null) @ptrFromInt(h_out.ptr) else null,
            @ptrFromInt(x.ptr),
            @ptrFromInt(hc.scale),
            kind,
            @intCast(rows),
            @intCast(d.streams),
            @intCast(d.hidden),
            d.eps,
            o.stream,
        );
        try hip.exl3.hc_plain.hcGatesMixI8Wmma(o.l, .{
            .gates = gates,
            .up_q = hc.i8.up_q,
            .up_sc = hc.i8.up_sc,
            .mixed = mixed.ptr,
            .tap_rings = tap.rings,
            .tap_pos = tap.pos,
            .tap_slot = tap.slot,
            .tap_n = tap.n,
            .tap_rows = tap.rows,
        }, o.stream);
        return tap.rings != 0;
    }
    if (hc.i8.down_hi != 0) {
        try hip.exl3.hcNormGatesQ6(
            o.l,
            h_in.ptr,
            if (branch) |b| b.ptr else 0,
            if (inj_in) |i| i.ptr else 0,
            if (branch != null) h_out.ptr else 0,
            x.ptr,
            hc.scale,
            d.eps,
            hc.i8.down_q,
            hc.i8.down_hi,
            hc.i8.down_sc,
            act.ptr,
            if (inj_out) |i| i.ptr else 0,
            kind,
            rows,
            hc.down.n,
            d.low,
            o.stream,
        );
    } else if (rows >= 4 and rows <= 16 and kind == 2 and o.l.fuse and d.hidden == 2048 and d.streams == 4 and hc.down.k == d.wide()) {
        try o.l.fn_hc_norm(
            @ptrFromInt(h_in.ptr),
            if (branch) |b| @ptrFromInt(b.ptr) else null,
            if (inj_in) |i| @ptrFromInt(i.ptr) else null,
            if (branch != null) @ptrFromInt(h_out.ptr) else null,
            @ptrFromInt(x.ptr),
            @ptrFromInt(hc.scale),
            kind,
            @intCast(rows),
            @intCast(d.streams),
            @intCast(d.hidden),
            d.eps,
            o.stream,
        );
        try hip.exl3.hcGatesI8(
            o.l,
            x.ptr,
            kind,
            hc.i8.down_q,
            hc.i8.down_sc,
            act.ptr,
            if (inj_out) |i| i.ptr else 0,
            kind,
            rows,
            hc.down.n,
            hc.down.k,
            d.low,
            d.streams,
            o.stream,
        );
    } else {
        try hip.exl3.hcNormGatesI8(
            o.l,
            h_in.ptr,
            if (branch) |b| b.ptr else 0,
            if (inj_in) |i| i.ptr else 0,
            if (branch != null) h_out.ptr else 0,
            x.ptr,
            hc.scale,
            d.eps,
            hc.i8.down_q,
            hc.i8.down_sc,
            act.ptr,
            if (inj_out) |i| i.ptr else 0,
            kind,
            rows,
            hc.down.n,
            d.low,
            o.stream,
        );
    }
    if (hc.i8.up_hi != 0) {
        try hip.exl3.hcMixQ6(
            o.l,
            act.ptr,
            kind,
            hc.i8.up_q,
            hc.i8.up_hi,
            hc.i8.up_sc,
            x.ptr,
            mixed.ptr,
            kind,
            rows,
            d.streams,
            d.hidden,
            hc.up.k,
            o.stream,
        );
    } else if (wmma_ok) {
        try hip.exl3.hc_plain.hcMixI8Wmma(
            o.l,
            act.ptr,
            hc.i8.up_q,
            hc.i8.up_sc,
            x.ptr,
            mixed.ptr,
            rows,
            o.stream,
        );
    } else {
        try hip.exl3.hcMixI8(
            o.l,
            act.ptr,
            kind,
            hc.i8.up_q,
            hc.i8.up_sc,
            x.ptr,
            mixed.ptr,
            kind,
            rows,
            d.streams,
            d.hidden,
            hc.up.k,
            o.stream,
        );
    }
    return false;
}

/// h += round(branch * inject) per stream when a branch is given, then x = the streams normed with `scale`.
pub fn hcNorm(o: Ops, m: *const model.Model, h: Tensor, branch: ?Tensor, inject: ?Tensor, x: Tensor, scale: u64, rows: usize) !void {
    return hcNormStrided(o, m, h, branch, inject, x, scale, rows, .{});
}

/// `hcNorm` with optional planar `(row_stride, stream_stride)` on `h` (writes contiguous `[rows, S, H]` into `x`).
pub fn hcNormStrided(o: Ops, m: *const model.Model, h: Tensor, branch: ?Tensor, inject: ?Tensor, x: Tensor, scale: u64, rows: usize, hl: hip.ops.exl3.HcLayout) !void {
    const d = m.dims;
    try o.l.fn_hc_norm_strided(@ptrFromInt(h.ptr), if (branch) |b| @ptrFromInt(b.ptr) else null, if (inject) |i| @ptrFromInt(i.ptr) else null, if (branch != null) @ptrFromInt(h.ptr) else null, @ptrFromInt(x.ptr), @ptrFromInt(scale), @backingInt(m.act), @intCast(rows), @intCast(d.streams), @intCast(d.hidden), d.eps, 0, 0, @intCast(hl.row_stride), @intCast(hl.stream_stride), o.stream);
}
