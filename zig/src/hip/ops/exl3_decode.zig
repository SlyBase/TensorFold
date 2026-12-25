//! EXL3 low-M decode products (M = 1..128 in 16- or 32-row slices): Last-Split, denseWide, grouped, small-M WMMA.
const std = @import("std");
const t = @import("types.zig");
const quant = @import("core").quant;
const launch = @import("../launches/exl3.zig");
const mrows = @import("../launches/exl3_rows.zig");
const mul24 = @import("exl3_mul24.zig");
const PlanArgs = @import("../launches/plan.zig").PlanArgs;
const Ops = @import("ops.zig").Ops;
const Error = t.Error;
const Tensor = t.Tensor;
const Projection = quant.Projection;
const Matrix = quant.exl3.Matrix;
const storedMatrix = @import("exl3.zig").storedMatrix;

/// Rows the low-M decode kernels take at most, in 16-row slices; a pass past it takes the prompt kernels' rounding.
pub const max_rows: usize = launch.verify_most_rows;

/// Whether the low-M decode kernels take this trellis matrix at `m` rows.
pub fn takes(o: Ops, h: Matrix, m: usize) bool {
    return !h.mul24 and o.fused() and m <= max_rows and launch.groupWidthIndex(h.halves) != null;
}

/// Rows one launch takes; more rows run as slices of this many, a row's sums the same in every slice.
const slice_rows: usize = 16;

/// How the gfx12 small-M WMMA kernel takes `count` projections of `total_nb` blocks: rot_in fused or not, K slices.
const MmPlan = struct { rot: bool, sk: usize };

fn mmPlan(o: Ops, halves: u32, count: usize, k: usize, total_nb: usize) ?MmPlan {
    const mm = launch.mm16;
    if (!o.l.dense.wmma12 or o.l.exl3.flags == 0 or std.mem.indexOfScalar(u32, &mm.widths, halves) == null) return null;
    const rot = total_nb <= launch.Fns.flags_cap;
    // Wide single heads (e.g. lm_head nb=1579) stay on denseWide -> 1-pass WK=8 linear_body (~4 ms faster than mm16_w4).
    _ = count; if (!rot) return null;
    const sk: usize = if (rot) mm.splitKFor(k, total_nb) else @intFromBool(mm.sliceFits(k, 1));
    return if (sk == 0) null else .{ .rot = rot, .sk = sk };
}

/// Rows a slice of these projections holds: the small-M WMMA kernel's two 16-row tiles a launch, else one.
fn sliceRows(o: Ops, halves: u32, count: usize, k: usize, total_nb: usize) usize {
    return if (mmPlan(o, halves, count, k, total_nb) != null) launch.mm16.most_rows else slice_rows;
}

/// matmul(x, proj) at 1..128 rows on the decode kernels: fp32 when `f32_out` (or x is fp16), else x's kind.
pub fn project(o: Ops, x: Tensor, proj: Projection, h: Matrix, m: usize, f32_out: bool) Error!Tensor {
    const k: usize = proj.k;
    const n: usize = proj.n;
    const kind: t.Kind = if (f32_out or x.kind != .bf16) .f32 else .bf16;
    const out: Tensor = .{ .ptr = try o.arena.take(m * n * kind.size()), .kind = kind };
    const tr = storedMatrix(h, k, n);
    const one = [_]launch.mm16.Member{.{ .suh = h.suh, .t = tr, .svh = h.svh, .y = out.ptr, .n = n }};
    const wide = n / 128 >= 64;
    if ((wide or (m > slice_rows and n / 128 >= 16)) and try projectMany(o, x, &one, kind, m, k, n / 128)) return finishCast(o, x, out, m * n, f32_out);
    const sk = launch.splitK(n / 128, k);
    const dense32 = !wide and o.l.exl3.flags != 0 and mrows.denseTakes(h.halves, k, n, sk);
    const step: usize = if (wide) sliceRows(o, h.halves, 1, k, n / 128) else if (dense32) mrows.dense_rows else slice_rows;
    var r0: usize = 0;
    while (r0 < m) : (r0 += step) {
        const rows = @min(step, m - r0);
        const xs: Tensor = .{ .ptr = x.ptr + r0 * k * x.kind.size(), .kind = x.kind };
        const y = out.ptr + r0 * n * kind.size();
        if (rows <= slice_rows or wide) {
            try projectRows(o, xs, h, kind, y, rows, k, n);
            continue;
        }
        const z = try o.arena.take(sk * rows * n * 4);
        try mrows.denseRotSk32(o.l, xs.ptr, @backingInt(x.kind), h.suh, tr, h.svh, y, z, o.l.exl3.flags, @backingInt(kind), rows, k, n, sk, o.stream);
    }
    return finishCast(o, x, out, m * n, f32_out);
}

fn projectRows(o: Ops, x: Tensor, h: Matrix, kind: t.Kind, y: u64, m: usize, k: usize, n: usize) Error!void {
    const tr = storedMatrix(h, k, n);
    const nb = n / 128;
    const one = [_]launch.mm16.Member{.{ .suh = h.suh, .t = tr, .svh = h.svh, .y = y, .n = n }};
    // narrow single projections (out_proj) stay on Last-Split: 4 us ahead at 1..4 rows on the R9700
    if ((nb >= 64 or (nb >= 16 and k >= 4096)) and try projectMm(o, x, &one, kind, m, k, nb)) return;
    if (nb < 64) {
        const sk = launch.splitK(nb, k);
        const max_slice: usize = if (m <= 4) 2048 else 1024;
        if (sk > 1 and k % (sk * 128) == 0 and k / sk <= max_slice and nb <= launch.Fns.flags_cap and o.l.exl3.flags != 0) {
            const z = try o.arena.take(sk * m * n * 4);
            try launch.denseRotSplitK(
                o.l,
                x.ptr,
                @backingInt(x.kind),
                h.suh,
                tr,
                h.svh,
                y,
                z,
                o.l.exl3.flags,
                @backingInt(kind),
                m,
                k,
                n,
                sk,
                o.stream,
            );
            return;
        }
    }
    const xh = try o.arena.take(m * k * 2);
    try launch.rotIn(o.l, x.ptr, @backingInt(x.kind), h.suh, xh, m, k, o.stream);
    if (nb >= 64) {
        return launch.denseWide(o.l, xh, tr, h.svh, y, @backingInt(kind), m, k, n, o.stream);
    }
    const sk = launch.splitK(nb, k);
    const z: u64 = if (sk > 1) try o.arena.take(sk * m * n * 4) else 0;
    const members = [_]launch.GroupMember{.{ .xh = xh, .t = tr, .svh = h.svh, .y = y, .z = z, .n = n }};
    try launch.groupLinear(o.l, &members, @backingInt(kind), m, k, sk, o.stream);
}

/// 17..128 rows in one mm_rows launch: x rotated once a member, each tile decoded once; false if not taken.
fn projectMany(o: Ops, x: Tensor, members: []const launch.mm16.Member, kind: t.Kind, m: usize, k: usize, total_nb: usize) Error!bool {
    const mm = launch.mm16;
    if (m <= slice_rows or m > mrows.most_rows or !o.l.dense.wmma12 or o.l.exl3.flags == 0) return false;
    if (std.mem.indexOfScalar(u32, &mm.widths, members[0].t.halves) == null or total_nb > launch.Fns.flags_cap) return false;
    const sk: usize = if (total_nb >= 128) 1 else mm.splitK(k);
    if (sk == 0) return false;
    var suhs: [4]u64 = undefined;
    var xhs: [4]u64 = undefined;
    for (members, 0..) |mb, g| {
        suhs[g] = mb.suh;
        xhs[g] = try o.arena.take(m * k * 2);
    }
    const count = members.len;
    try launch.rotGroup(o.l, x.ptr, @backingInt(x.kind), suhs[0..count], xhs[0..count], m, k, o.stream);
    const z: u64 = if (sk > 1) try o.arena.take(mm.partialBytes(sk, m, total_nb)) else 0;
    try mrows.project(o.l, xhs[0..count], members, @backingInt(kind), m, k, sk, z, o.l.exl3.flags, o.stream);
    return true;
}

/// The gfx12 small-M WMMA kernel at every row count (rot_in fused, one rot_in for a wide head); false if not taken.
fn projectMm(o: Ops, x: Tensor, members: []const launch.mm16.Member, kind: t.Kind, m: usize, k: usize, total_nb: usize) Error!bool {
    const mm = launch.mm16;
    const plan = mmPlan(o, members[0].t.halves, members.len, k, total_nb) orelse return false;
    var xp = x.ptr;
    var xk: c_int = @backingInt(x.kind);
    if (!plan.rot) {
        xp = try o.arena.take(m * k * 2);
        try launch.rotIn(o.l, x.ptr, xk, members[0].suh, xp, m, k, o.stream);
        xk = 1;
    }
    const z: u64 = if (plan.sk > 1) try o.arena.take(mm.partialBytes(plan.sk, m, total_nb)) else 0;
    try mm.project(o.l, xp, xk, plan.rot, members, @backingInt(kind), m, k, plan.sk, z, o.l.exl3.flags, o.stream);
    return true;
}

fn groupRows(o: Ops, x: Tensor, members: []const launch.mm16.Member, kind: t.Kind, m: usize, k: usize, total_nb: usize) Error!void {
    if (try projectMm(o, x, members, kind, m, k, total_nb)) return;
    const sk = launch.splitK(total_nb, k);
    var suhs: [4]u64 = undefined;
    var xhs: [4]u64 = undefined;
    var group: [4]launch.GroupMember = undefined;
    for (members, 0..) |mb, g| {
        suhs[g] = mb.suh;
        xhs[g] = try o.arena.take(m * k * 2);
        const z: u64 = if (sk > 1) try o.arena.take(sk * m * mb.n * 4) else 0;
        group[g] = .{ .xh = xhs[g], .t = mb.t, .svh = mb.svh, .y = mb.y, .z = z, .n = mb.n };
    }
    const count = members.len;
    try launch.rotGroup(o.l, x.ptr, @backingInt(x.kind), suhs[0..count], xhs[0..count], m, k, o.stream);
    try launch.groupLinear(o.l, group[0..count], @backingInt(kind), m, k, sk, o.stream);
}

fn finishCast(o: Ops, x: Tensor, out: Tensor, total: usize, f32_out: bool) Error!Tensor {
    if (f32_out or out.kind == x.kind or x.kind == .f32) return out;
    const narrow: Tensor = .{ .ptr = try o.arena.take(total * 2), .kind = x.kind };
    try o.cast(out, narrow, total);
    return narrow;
}

/// Group 2..4 EXL3 projections sharing input `x` (GDN qkv+z, QSA q+k+v+index) into one launch set a row slice.
pub fn projectGroup(o: Ops, x: Tensor, ps: []const Projection, m: usize, outs: []Tensor) Error!bool {
    if (!o.fused() or m == 0 or m > launch.verify_most_rows or ps.len < 2 or ps.len > 4) return false;
    const first = ps[0].exl3 orelse return false;
    if (first.mul24 or first.experts != 1 or ps[0].partial or launch.groupWidthIndex(first.halves) == null) return false;
    const k: usize = ps[0].k;
    const halves = first.halves;
    const kind: t.Kind = if (x.kind != .bf16) .f32 else .bf16;

    var members: [4]launch.mm16.Member = undefined;
    var idxs: [4]usize = undefined;
    var grouped: usize = 0;
    var total_nb: usize = 0;
    for (ps, 0..) |pr, idx| {
        const h = pr.exl3 orelse continue;
        if (h.experts != 1 or pr.partial or pr.k != k or h.halves != halves) continue;
        const n: usize = pr.n;
        const out: Tensor = .{ .ptr = try o.arena.take(m * n * kind.size()), .kind = kind };
        outs[idx] = out;
        members[grouped] = .{ .suh = h.suh, .t = storedMatrix(h, k, n), .svh = h.svh, .y = out.ptr, .n = n };
        idxs[grouped] = idx;
        total_nb += n / 128;
        grouped += 1;
    }
    if (grouped < 2) return false;

    const step = sliceRows(o, halves, grouped, k, total_nb);
    var r0: usize = if (try projectMany(o, x, members[0..grouped], kind, m, k, total_nb)) m else 0;
    while (r0 < m) : (r0 += step) {
        const rows = @min(step, m - r0);
        var slice: [4]launch.mm16.Member = members;
        for (slice[0..grouped]) |*mb| mb.y += r0 * mb.n * kind.size();
        const xs: Tensor = .{ .ptr = x.ptr + r0 * k * x.kind.size(), .kind = x.kind };
        try groupRows(o, xs, slice[0..grouped], kind, rows, k, total_nb);
    }
    for (0..grouped) |g| {
        const idx = idxs[g];
        outs[idx] = try finishCast(o, x, outs[idx], m * members[g].n, false);
    }
    var rem_idxs: [4]usize = undefined;
    var rem_n: usize = 0;
    for (ps, 0..) |_, idx| {
        var in_group = false;
        for (idxs[0..grouped]) |gi| if (gi == idx) {
            in_group = true;
            break;
        };
        if (!in_group) {
            rem_idxs[rem_n] = idx;
            rem_n += 1;
        }
    }
    if (rem_n == 2 and k >= 1024 and k % 8 == 0 and x.ptr % 16 == 0) {
        const p0 = ps[rem_idxs[0]];
        const p1 = ps[rem_idxs[1]];
        if (!p0.partial and !p1.partial and p0.k == k and p1.k == k) {
            const h0 = p0.handle orelse null;
            const h1 = p1.handle orelse null;
            if (h0 != null and h1 != null and h0.? == .dense and h1.? == .dense and
                h0.?.dense.dtype == .f16 and h1.?.dense.dtype == .f16 and
                h0.?.dense.weight % 16 == 0 and h1.?.dense.weight % 16 == 0)
            {
                const y0: Tensor = .{ .ptr = try o.arena.take(m * p0.n * x.kind.size()), .kind = x.kind };
                const y1: Tensor = .{ .ptr = try o.arena.take(m * p1.n * x.kind.size()), .kind = x.kind };
                outs[rem_idxs[0]] = y0;
                outs[rem_idxs[1]] = y1;
                try launch.plainPair(
                    o.l,
                    x.ptr,
                    @backingInt(x.kind),
                    h0.?.dense.weight,
                    y0.ptr,
                    p0.n,
                    h1.?.dense.weight,
                    y1.ptr,
                    p1.n,
                    @backingInt(x.kind),
                    m,
                    k,
                    o.stream,
                );
                return true;
            }
        }
    }
    for (rem_idxs[0..rem_n]) |idx| outs[idx] = try o.project(x, ps[idx], m, false);
    return true;
}

/// Fused M=1 GDN gnorm_out + rot_in + Split-K EXL3 out_proj; returns null when ineligible.
pub fn denseGnormOutM1(
    o: Ops,
    y_gdn: u64,
    norm_w: u64,
    z_gate: Tensor,
    eps: f32,
    gate: @import("norms.zig").Gate,
    proj: Projection,
) Error!?Tensor {
    const h = proj.exl3 orelse return null;
    if (h.mul24) return mul24.denseGnormOut(o, y_gdn, norm_w, z_gate, eps, gate, proj, 1);
    if (!o.fused() or proj.partial or h.experts != 1 or z_gate.kind == .f32 or o.l.exl3.flags == 0) return null;
    if (launch.groupWidthIndex(h.halves) == null or !launch.fits(1, proj.k, proj.n)) return null;
    const nb = proj.n / 128;
    const sk = launch.splitK(nb, proj.k);
    if (nb >= 64 or sk <= 1 or proj.k % (sk * 128) != 0 or proj.k / sk > 2048 or nb > launch.Fns.flags_cap) return null;
    const tr = storedMatrix(h, proj.k, proj.n);
    const kind: t.Kind = if (z_gate.kind != .bf16) .f32 else .bf16;
    const out: Tensor = .{ .ptr = try o.arena.take(proj.n * kind.size()), .kind = kind };
    if (o.l.dense.wmma12 and (h.halves == 12 or h.halves == 16)) {
        const mm_sk = sk;
        if (mm_sk > 0 and launch.mm16.sliceFits(proj.k, mm_sk) and proj.k / mm_sk <= launch.mm16.most_slice) {
            const z_mm: u64 = if (mm_sk > 1) try o.arena.take(mm_sk * proj.n * 4) else 0;
            try launch.m5.denseRotSkGnormMm16(o.l, h.halves, .{
                .gnorm_y = y_gdn,
                .gnorm_w = norm_w,
                .gnorm_z = z_gate.ptr,
                .suh = h.suh,
                .t = tr.words,
                .stride_k = @intCast(tr.stride_k),
                .stride_nb = @intCast(tr.stride_nb),
                .svh = h.svh,
                .y = out.ptr,
                .z = z_mm,
                .flags = o.l.exl3.flags,
                .x_kind = @backingInt(z_gate.kind),
                .y_kind = @backingInt(kind),
                .gnorm_sig = @intFromBool(gate == .sigmoid),
                .gnorm_eps = eps,
                .m = 1,
                .k = @intCast(proj.k),
                .n = @intCast(proj.n),
                .sk = @intCast(mm_sk),
            }, o.stream);
            return out;
        }
    }
    const z_part = try o.arena.take(sk * proj.n * 4);
    try launch.m5.denseRotSkGnormM1(o.l, h.halves, .{
        .gnorm_y = y_gdn,
        .gnorm_w = norm_w,
        .gnorm_z = z_gate.ptr,
        .suh = h.suh,
        .t = tr.words,
        .stride_k = @intCast(tr.stride_k),
        .stride_nb = @intCast(tr.stride_nb),
        .svh = h.svh,
        .y = out.ptr,
        .z = z_part,
        .flags = o.l.exl3.flags,
        .x_kind = @backingInt(z_gate.kind),
        .y_kind = @backingInt(kind),
        .gnorm_sig = @intFromBool(gate == .sigmoid),
        .gnorm_eps = eps,
        .k = @intCast(proj.k),
        .n = @intCast(proj.n),
        .sk = @intCast(sk),
    }, o.stream);
    return try finishCast(o, z_gate, out, proj.n, false);
}

/// Fused M=2..16 GDN gnorm_out + rot_in + Split-K EXL3 out_proj; returns null when ineligible.
pub fn denseGnormOutM16(
    o: Ops,
    y_gdn: u64,
    norm_w: u64,
    z_gate: Tensor,
    eps: f32,
    gate: @import("norms.zig").Gate,
    proj: Projection,
    rows: usize,
) Error!?Tensor {
    const h = proj.exl3 orelse return null;
    if (h.mul24) return mul24.denseGnormOut(o, y_gdn, norm_w, z_gate, eps, gate, proj, rows);
    if (!o.fused() or rows < 2 or rows > 16 or proj.partial or h.experts != 1 or z_gate.kind == .f32 or o.l.exl3.flags == 0) return null;
    if ((h.halves != 12 and h.halves != 16) or !launch.fits(rows, proj.k, proj.n)) return null;
    const nb = proj.n / 128;
    const sk = launch.splitK(nb, proj.k);
    if (nb >= 64 or sk <= 1 or proj.k % (sk * 128) != 0 or rows * (proj.k / sk) > 8192 or nb > launch.Fns.flags_cap) return null;
    const tr = storedMatrix(h, proj.k, proj.n);
    const kind: t.Kind = if (z_gate.kind != .bf16) .f32 else .bf16;
    const out: Tensor = .{ .ptr = try o.arena.take(rows * proj.n * kind.size()), .kind = kind };
    if (o.l.dense.wmma12) {
        const mm_sk = sk;
        if (mm_sk > 0 and launch.mm16.sliceFits(proj.k, mm_sk) and proj.k / mm_sk <= launch.mm16.most_slice) {
            const z_mm: u64 = if (mm_sk > 1) try o.arena.take(mm_sk * rows * proj.n * 4) else 0;
            try launch.m5.denseRotSkGnormMm16(o.l, h.halves, .{
                .gnorm_y = y_gdn,
                .gnorm_w = norm_w,
                .gnorm_z = z_gate.ptr,
                .suh = h.suh,
                .t = tr.words,
                .stride_k = @intCast(tr.stride_k),
                .stride_nb = @intCast(tr.stride_nb),
                .svh = h.svh,
                .y = out.ptr,
                .z = z_mm,
                .flags = o.l.exl3.flags,
                .x_kind = @backingInt(z_gate.kind),
                .y_kind = @backingInt(kind),
                .gnorm_sig = @intFromBool(gate == .sigmoid),
                .gnorm_eps = eps,
                .m = @intCast(rows),
                .k = @intCast(proj.k),
                .n = @intCast(proj.n),
                .sk = @intCast(mm_sk),
            }, o.stream);
            return out;
        }
    }
    const z_part = try o.arena.take(sk * rows * proj.n * 4);
    try launch.m5.denseRotSkGnormM16(o.l, h.halves, .{
        .gnorm_y = y_gdn,
        .gnorm_w = norm_w,
        .gnorm_z = z_gate.ptr,
        .suh = h.suh,
        .t = tr.words,
        .stride_k = @intCast(tr.stride_k),
        .stride_nb = @intCast(tr.stride_nb),
        .svh = h.svh,
        .y = out.ptr,
        .z = z_part,
        .flags = o.l.exl3.flags,
        .x_kind = @backingInt(z_gate.kind),
        .y_kind = @backingInt(kind),
        .gnorm_sig = @intFromBool(gate == .sigmoid),
        .gnorm_eps = eps,
        .m = @intCast(rows),
        .k = @intCast(proj.k),
        .n = @intCast(proj.n),
        .sk = @intCast(sk),
    }, o.stream);
    return try finishCast(o, z_gate, out, rows * proj.n, false);
}

/// Single narrow EXL3 M=1 projection on an explicit `flags` slice (0-ULP identical to projectGroup via mm16_rot).
pub fn projectM1WithFlags(o: Ops, x: Tensor, proj: Projection, flags: u64) Error!?Tensor {
    const h = proj.exl3 orelse return null;
    if (h.mul24 or !o.fused() or proj.partial or h.experts != 1 or flags == 0) return null;
    if (launch.groupWidthIndex(h.halves) == null or !launch.fits(1, proj.k, proj.n)) return null;
    const nb = proj.n / 128;
    if (nb >= 64 or nb > launch.Fns.flags_cap) return null;
    const tr = storedMatrix(h, proj.k, proj.n);
    const kind: t.Kind = if (x.kind != .bf16) .f32 else .bf16;
    const out: Tensor = .{ .ptr = try o.arena.take(proj.n * kind.size()), .kind = kind };
    const mm = launch.mm16;
    if (o.l.dense.wmma12 and std.mem.indexOfScalar(u32, &mm.widths, h.halves) != null) {
        const sk = mm.splitKFor(proj.k, nb);
        if (sk > 0) {
            const z: u64 = if (sk > 1) try o.arena.take(mm.partialBytes(sk, 1, nb)) else 0;
            const one = [_]mm.Member{.{ .suh = h.suh, .t = tr, .svh = h.svh, .y = out.ptr, .n = proj.n }};
            try mm.project(o.l, x.ptr, @backingInt(x.kind), true, &one, @backingInt(kind), 1, proj.k, sk, z, flags, o.stream);
            return try finishCast(o, x, out, proj.n, false);
        }
    }
    const sk = launch.splitK(nb, proj.k);
    if (sk <= 1 or proj.k % (sk * 128) != 0 or proj.k / sk > 2048) return null;
    const z_part = try o.arena.take(sk * proj.n * 4);
    try launch.denseRotSplitK(o.l, x.ptr, @backingInt(x.kind), h.suh, tr, h.svh, out.ptr, z_part, flags, @backingInt(kind), 1, proj.k, proj.n, sk, o.stream);
    return try finishCast(o, x, out, proj.n, false);
}

/// Parameters for fusing EXL3 mm16_rot(qkv, z) with single-token GDN conv + a/b + plan1 recurrence.
pub const GdnSpec = struct {
    conv_weight: u64,
    qw: u64,
    kw_w: u64,
    qk_eps: f32,
    wa: u64,
    wb: u64,
    a_log: u64,
    dt_bias: u64,
    y_gdn: u64,
    plan: PlanArgs,
    layer: usize,
    kernel: usize,
    key_heads: usize,
    value_heads: usize,
    rows: usize,
    slots: usize,
    f16_state: bool,
};

/// Fused small-M GDN qkv+z + conv + Q/K norm + a/b + plan1; returns z or null if ineligible.
pub fn projectGroupGdn(
    o: Ops,
    x: Tensor,
    qkv: Projection,
    z_proj: Projection,
    spec: GdnSpec,
) Error!?Tensor {
    const mm = launch.mm16;
    if (!o.fused() or !o.l.dense.wmma12 or o.l.exl3.flags == 0) return null;
    // mm16_rot_gdn serializes M slots across only 16 Q/K WGs; M >= 2 uses parallel (4, 32, M) gdn_conv_plan1_128.
    if (spec.rows != 1 or spec.rows != spec.slots) return null;
    if (x.kind == .f32 or x.ptr % 16 != 0) return null;
    const hq = qkv.exl3 orelse return null;
    const hz = z_proj.exl3 orelse return null;
    if (hq.mul24 or hz.mul24) return mul24.projectGroupGdn(o, x, qkv, z_proj, spec);
    if (qkv.partial or z_proj.partial or hq.experts != 1 or hz.experts != 1) return null;
    if (hq.halves != hz.halves or qkv.k != z_proj.k) return null;
    if (std.mem.indexOfScalar(u32, &mm.widths, hq.halves) == null) return null;
    const k = qkv.k;
    const sk = mm.splitK(k);
    if (sk == 0 or k % 8 != 0) return null;
    const kh = spec.key_heads;
    const vh = spec.value_heads;
    if (kh == 0 or vh == 0 or vh > 128 or vh % kh != 0 or vh / kh > 8) return null;
    if (spec.kernel < 1 or spec.kernel > 8) return null;
    const ch = (2 * kh + vh) * 128;
    const vw = vh * 128;
    if (qkv.n != ch or z_proj.n != vw) return null;
    const nb0 = ch / 128;
    const nb_total = nb0 + vw / 128;
    if (nb_total + 2 * spec.rows * vh > launch.Fns.flags_cap) return null;

    const tr_q = storedMatrix(hq, k, qkv.n);
    const tr_z = storedMatrix(hz, k, z_proj.n);
    const z_out: Tensor = .{ .ptr = try o.arena.take(spec.rows * vw * x.kind.size()), .kind = x.kind };
    const z_sk: u64 = if (sk > 1) try o.arena.take(mm.partialBytes(sk, spec.rows, nb_total)) else 0;
    const qkv_norm = try o.arena.take(spec.rows * ch * 4);
    const gb_buf = try o.arena.take(spec.rows * vh * 2 * 4);
    try mm.projectGdn(o.l, hq.halves, spec.f16_state, .{
        .x = x.ptr,
        .suh = .{ hq.suh, hz.suh },
        .t = .{ tr_q.words, tr_z.words },
        .stride_k = .{ @intCast(tr_q.stride_k), @intCast(tr_z.stride_k) },
        .stride_nb = .{ @intCast(tr_q.stride_nb), @intCast(tr_z.stride_nb) },
        .svh = .{ hq.svh, hz.svh },
        .y_z = z_out.ptr,
        .z_sk = z_sk,
        .flags = o.l.exl3.flags,
        .conv_weight = spec.conv_weight,
        .qw = spec.qw,
        .kw_w = spec.kw_w,
        .wa = spec.wa,
        .wb = spec.wb,
        .a_log = spec.a_log,
        .dt_bias = spec.dt_bias,
        .qkv_norm = qkv_norm,
        .gb_buf = gb_buf,
        .y_gdn = spec.y_gdn,
        .plan = spec.plan,
        .n = .{ @intCast(qkv.n), @intCast(z_proj.n) },
        .nb0 = @intCast(nb0),
        .nb_total = @intCast(nb_total),
        .x_kind = @backingInt(x.kind),
        .y_kind = @backingInt(x.kind),
        .m = @intCast(spec.rows),
        .k = @intCast(k),
        .sk = @intCast(sk),
        .layer = @intCast(spec.layer),
        .kernel = @intCast(spec.kernel),
        .key_heads = @intCast(kh),
        .value_heads = @intCast(vh),
        .qk_eps = spec.qk_eps,
    }, o.stream);
    return z_out;
}
