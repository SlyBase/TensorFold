//! Routed EXL3 MoE decode at 1..128 rows (2-launch M=1, 3-launch M=2..16, 4-launch M=17..128), one order at every M.
const ops = @import("ops/ops.zig");
const launch = @import("launches/exl3.zig");
const moe_launch = @import("launches/exl3_moe.zig");
const Routed = @import("moe.zig").Routed;

const Ops = ops.Ops;
const Tensor = ops.Tensor;
const Kind = ops.Kind;

/// Combined device pointer/width/scale tables for routed [0..E) + shared [E] experts (zero per-step HtoD copy).
pub const Table = struct {
    tp_g: u64,
    tp_u: u64,
    tp_d: u64,
    k2_g: u64,
    k2_u: u64,
    k2_d: u64,
    suh_g: u64,
    suh_u: u64,
    svh_g: u64,
    svh_u: u64,
    suh_d: u64,
    svh_d: u64,
};

fn pickSplitK(k: usize, max_slice: usize) ?usize {
    for ([_]usize{ 4, 2, 1, 8 }) |sk| {
        if (k % (sk * 128) == 0 and k / sk <= max_slice) return sk;
    }
    return null;
}

/// The fused decode pipeline at 1..128 rows when the layer has its combined table, else null for the caller's path.
pub fn run(o: Ops, kind: Kind, r: Routed, table: ?Table, inter: usize, x: Tensor, rows: usize) ops.Error!?Tensor {
    const tbl = table orelse return null;
    const experts = r.count();
    if (!o.fused() or rows < 1 or rows > launch.verify_most_rows or experts > 256 or r.top_k > 8 or inter > 1024) return null;
    const d = r.experts.dims;
    const max_slice: usize = if (rows <= 8) 2048 else 1024;
    const sk_gu = pickSplitK(d, max_slice) orelse return null;
    const slots = r.top_k + 1;
    return try runFast(o, kind, r, tbl, x, rows, d, inter, experts, slots, rows * slots, sk_gu);
}

/// Logits above 16 rows as 16-row router16 tiles, each row in the order router1 sums it; false if a tile cannot run.
fn routerChunks(o: Ops, x: Tensor, row_ptr: u64, row_kind: u8, logits: u64, rows: usize, d: usize, e: usize) ops.Error!bool {
    if (rows <= 16) return false;
    var r0: usize = 0;
    while (r0 < rows) : (r0 += 16) {
        const n = @min(16, rows - r0);
        const xp = x.ptr + r0 * d * x.kind.size();
        if (!try launch.mm16.router(o.l, xp, @backingInt(x.kind), row_ptr, row_kind, logits + r0 * e * 4, null, 0, n, d, e, o.stream)) {
            if (r0 == 0) return false;
            return error.BadShape;
        }
    }
    return true;
}

fn runFast(
    o: Ops,
    kind: Kind,
    r: Routed,
    tbl: Table,
    x: Tensor,
    rows: usize,
    d: usize,
    inter: usize,
    experts: usize,
    slots: usize,
    pairs: usize,
    sk_gu: usize,
) ops.Error!Tensor {
    const logits = try o.arena.of(f32, rows * r.rows);
    const pick = try o.arena.of(i32, pairs);
    const wts = try o.arena.of(f32, pairs);
    const e_tot = experts + 1;
    const many = rows > 1;
    const uids: u64 = if (many) try o.arena.of(i32, e_tot) else 0;
    const ucount: u64 = if (many) try o.arena.of(i32, 1) else 0;
    const members: u64 = if (many) try o.arena.of(i32, e_tot * rows) else 0;
    // Above a block's 8 members, an expert's further members come in chunks of 8 on grid rows of their own.
    const chunk: usize = if (rows > 8) 8 else 0;
    const xcap: usize = if (chunk != 0) moe_launch.chunkCap(pairs, chunk) else 0;
    const xitems: u64 = if (chunk != 0) try o.arena.of(i32, 1 + xcap) else 0;
    const sel: ?launch.mm16.Pick = if (many)
        .{ .pick = pick, .wts = wts, .uids = uids, .ucount = ucount, .members = members, .top_k = r.top_k, .xitems = xitems, .chunk = chunk }
    else
        null;
    const row_kind: u8 = if (r.rows16 != 0) 2 else if (r.rows_f16 != 0) 1 else 0;
    const row_ptr: u64 = if (r.rows16 != 0) r.rows16 else if (r.rows_f16 != 0) r.rows_f16 else r.rows32;
    const flag = o.l.exl3.flags + launch.Fns.router_flag * 4;
    const picked = o.window and o.l.exl3.flags != 0 and
        try launch.mm16.router(o.l, x.ptr, @backingInt(x.kind), row_ptr, row_kind, logits, sel, flag, rows, d, r.rows, o.stream);
    if (!picked and !(o.window and try routerChunks(o, x, row_ptr, row_kind, logits, rows, d, r.rows)))
        try o.moeRouterRows(x, r.rows32, r.rows16, logits, rows, d, r.rows);

    const out: Tensor = .{ .ptr = try o.arena.take(rows * d * kind.size()), .kind = kind };
    const z_gu = try o.arena.of(f32, 2 * sk_gu * pairs * inter);
    const y_out = try o.arena.of(f32, pairs * d);

    if (rows == 1) {
        const can_ep = inter % 256 == 0 and slots <= 16 and o.l.exl3.flags != 0 and slots * (inter / 128) <= launch.Fns.flags_cap;
        const can_dn = can_ep and d / 128 <= launch.Fns.flags_cap;
        const xd: u64 = if (inter % 256 == 0 and slots <= 16) try o.arena.take(slots * inter * 2) else 0;
        try launch.moeGateUpFusedM1(o.l, .{
            .logits = logits,
            .x = x.ptr,
            .suh_g = tbl.suh_g,
            .suh_u = tbl.suh_u,
            .tp_g = tbl.tp_g,
            .tp_u = tbl.tp_u,
            .k2_g = tbl.k2_g,
            .k2_u = tbl.k2_u,
            .pick = pick,
            .wts = wts,
            .z_gu = z_gu,
            .svh_g = if (can_ep) tbl.svh_g else 0,
            .svh_u = if (can_ep) tbl.svh_u else 0,
            .suh_d = if (can_ep) tbl.suh_d else 0,
            .xd = if (can_ep) xd else 0,
            .flags = if (can_ep) o.l.exl3.flags else 0,
            .x_kind = @backingInt(x.kind),
            .e = @intCast(experts),
            .top_k = @intCast(r.top_k),
            .include_shared = 1,
            .k = @intCast(d),
            .n = @intCast(inter),
            .sk = @intCast(sk_gu),
            .strips = 0,
            .limit = r.experts.limit,
        }, o.stream);
        if (inter % 256 == 0 and slots <= 16) {
            const z_down = try o.arena.of(f32, 2 * slots * d);
            if (can_dn) {
                try launch.m5.moeDownSk2CombineM1(o.l, .{
                    .xd = xd,
                    .tp_d = tbl.tp_d,
                    .k2_d = tbl.k2_d,
                    .svh_d = tbl.svh_d,
                    .pick = pick,
                    .wts = wts,
                    .z_down = z_down,
                    .flags = o.l.exl3.flags,
                    .out = out.ptr,
                    .y_kind = @backingInt(kind),
                    .i = @intCast(inter),
                    .d = @intCast(d),
                    .slots = @intCast(slots),
                    .strips = 0,
                }, o.stream);
                return out;
            }
            if (!can_ep) {
                try launch.expertsGateUpEpilogue(
                    o.l,
                    z_gu,
                    pick,
                    tbl.svh_g,
                    tbl.svh_u,
                    tbl.suh_d,
                    xd,
                    slots,
                    inter,
                    sk_gu,
                    experts + 1,
                    r.experts.limit,
                    o.stream,
                );
            }
            try launch.moeDownSk2M1(o.l, .{
                .xd = xd,
                .tp_d = tbl.tp_d,
                .k2_d = tbl.k2_d,
                .pick = pick,
                .z_down = z_down,
                .i = @intCast(inter),
                .d = @intCast(d),
                .slots = @intCast(slots),
                .strips = 0,
            }, o.stream);
            try launch.moeFinishCombineM1(o.l, z_down, tbl.svh_d, pick, wts, out.ptr, @backingInt(kind), d, slots, 2, o.stream);
            return out;
        }
        try launch.moeDownFusedM1(o.l, .{
            .z_gu = z_gu,
            .svh_g = tbl.svh_g,
            .svh_u = tbl.svh_u,
            .suh_d = tbl.suh_d,
            .tp_d = tbl.tp_d,
            .k2_d = tbl.k2_d,
            .svh_d = tbl.svh_d,
            .pick = pick,
            .wts = 0,
            .y_out = y_out,
            .i = @intCast(inter),
            .d = @intCast(d),
            .slots = @intCast(slots),
            .sk_gu = @intCast(sk_gu),
            .sk_down = 1,
            .strips = 0,
            .limit = r.experts.limit,
        }, o.stream);
        try o.moeCombine(y_out, wts, out, 1, slots, d);
        return out;
    }

    const max_u = @min(e_tot, pairs);
    if (!picked) try moe_launch.moeSelectGroupItems(o.l, logits, pick, wts, uids, ucount, members, rows, experts, r.top_k, true, rows, xitems, chunk, o.stream);

    const can_ep = o.l.exl3.flags != 0 and (max_u + xcap) * (inter / 128) <= launch.Fns.flags_cap;
    const can_comb = o.l.exl3.flags != 0 and rows * (d / 128) <= launch.Fns.flags_cap;
    const xd: u64 = if (can_ep) try o.arena.take(pairs * inter * 2) else 0;
    const gu_arg: moe_launch.FusedGateUpVerifyArgs = .{
        .x = x.ptr,
        .suh_g = tbl.suh_g,
        .suh_u = tbl.suh_u,
        .tp_g = tbl.tp_g,
        .tp_u = tbl.tp_u,
        .k2_g = tbl.k2_g,
        .k2_u = tbl.k2_u,
        .uids = uids,
        .ucount = ucount,
        .members = members,
        .z_gu = z_gu,
        .x_kind = @backingInt(x.kind),
        .k = @intCast(d),
        .n = @intCast(inter),
        .p = @intCast(pairs),
        .sk = @intCast(sk_gu),
        .maxm = @intCast(rows),
        .slots = @intCast(slots),
        .strips = 0,
        .svh_g = if (can_ep) tbl.svh_g else 0,
        .svh_u = if (can_ep) tbl.svh_u else 0,
        .suh_d = if (can_ep) tbl.suh_d else 0,
        .xd = xd,
        .flags = if (can_ep) o.l.exl3.flags else 0,
        .limit = r.experts.limit,
        .xitems = xitems,
        .xcap = @intCast(xcap),
        .chunk = @intCast(chunk),
    };
    const dn_arg: moe_launch.FusedDownVerifyArgs = .{
        .z_gu = z_gu,
        .svh_g = tbl.svh_g,
        .svh_u = tbl.svh_u,
        .suh_d = tbl.suh_d,
        .tp_d = tbl.tp_d,
        .k2_d = tbl.k2_d,
        .svh_d = tbl.svh_d,
        .wts = 0,
        .uids = uids,
        .ucount = ucount,
        .members = members,
        .y_out = y_out,
        .i = @intCast(inter),
        .d = @intCast(d),
        .p = @intCast(pairs),
        .sk_gu = @intCast(sk_gu),
        .maxm = @intCast(rows),
        .strips = 0,
        .limit = r.experts.limit,
        .xd = xd,
        .out = if (can_comb) out.ptr else 0,
        .flags = if (can_comb) o.l.exl3.flags else 0,
        .comb_wts = if (can_comb) wts else 0,
        .out_kind = @backingInt(kind),
        .slots = @intCast(slots),
        .xitems = xitems,
        .xcap = @intCast(xcap),
        .chunk = @intCast(chunk),
    };
    if (rows <= 8 or chunk != 0) {
        try launch.moeGateUpFusedM4(o.l, gu_arg, max_u, o.stream);
        try launch.moeDownFusedM4(o.l, dn_arg, max_u, o.stream);
    } else {
        try launch.moeGateUpFusedM16(o.l, gu_arg, max_u, o.stream);
        try moe_launch.moeDownFusedM16(o.l, dn_arg, max_u, o.stream);
    }
    if (!can_comb) try o.moeCombine(y_out, wts, out, rows, slots, d);
    return out;
}
