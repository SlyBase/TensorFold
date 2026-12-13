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
const PreRouted = @import("moe.zig").PreRouted;

fn okWmmaWidth(w: u32) bool {
    return w == 8 or w == 10 or w == 12 or w == 16;
}

fn canWmma(o: Ops, r: Routed, rows: usize, d: usize, inter: usize, experts: usize) bool {
    if (!o.l.dense.wmma12 or o.l.exl3.flags == 0 or rows < 1 or rows > launch.verify_most_rows) return false;
    if (d % 128 != 0 or inter % 128 != 0 or inter > 1024 or experts > 256 or r.top_k > 8) return false;
    if (rows * (d / 128) > launch.Fns.flags_cap) return false;
    const st = r.experts.exl3 orelse return false;
    inline for (.{ st.routed.gate, st.routed.up, st.routed.down, st.shared.gate, st.shared.up, st.shared.down }) |pr| {
        const h = pr.exl3 orelse return false;
        if (!okWmmaWidth(h.halves)) return false;
    }
    return true;
}

pub fn run(o: Ops, kind: Kind, r: Routed, table: ?Table, inter: usize, x: Tensor, rows: usize) ops.Error!?Tensor {
    return runPreRouted(o, kind, r, table, inter, x, rows, null);
}

pub fn runPreRouted(o: Ops, kind: Kind, r: Routed, table: ?Table, inter: usize, x: Tensor, rows: usize, pre_r: ?PreRouted) ops.Error!?Tensor {
    const tbl = table orelse return null;
    const experts = r.count();
    if (!o.fused() or rows < 1 or rows > launch.verify_most_rows or experts > 256 or r.top_k > 8 or inter > 1024) return null;
    const d = r.experts.dims;
    const slots = r.top_k + 1;
    const max_slice: usize = if (rows <= 8) 2048 else 1024;
    const sk_gu = pickSplitK(d, max_slice) orelse return null;
    return try runFast(o, kind, r, tbl, x, rows, d, inter, experts, slots, rows * slots, sk_gu, pre_r);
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
    pre_r: ?PreRouted,
) ops.Error!Tensor {
    const use_pre = pre_r != null;
    const logits = if (use_pre) pre_r.?.logits else try o.arena.of(f32, rows * r.rows);
    const pick = if (use_pre) pre_r.?.pick else try o.arena.of(i32, pairs);
    const wts = if (use_pre) pre_r.?.wts else try o.arena.of(f32, pairs);
    const e_tot = experts + 1;
    const many = rows > 1;
    const uids: u64 = if (use_pre) pre_r.?.uids else if (many) try o.arena.of(i32, e_tot) else 0;
    const ucount: u64 = if (use_pre) pre_r.?.ucount else if (many) try o.arena.of(i32, 1) else 0;
    const members: u64 = if (use_pre) pre_r.?.members else if (many) try o.arena.of(i32, e_tot * rows) else 0;
    // Above a block's 8 members, an expert's further members come in chunks of 8 on grid rows of their own.
    const chunk: usize = if (rows > 8 and !use_pre) 8 else 0;
    const xcap: usize = if (chunk != 0) moe_launch.chunkCap(pairs, chunk) else 0;
    const xitems: u64 = if (chunk != 0) try o.arena.of(i32, 1 + xcap) else 0;
    const picked = if (use_pre) true else blk: {
        const sel: ?launch.mm16.Pick = if (many)
            .{ .pick = pick, .wts = wts, .uids = uids, .ucount = ucount, .members = members, .top_k = r.top_k, .xitems = xitems, .chunk = chunk }
        else
            null;
        const row_kind: u8 = if (r.rows16 != 0) 2 else if (r.rows_f16 != 0) 1 else 0;
        const row_ptr: u64 = if (r.rows16 != 0) r.rows16 else if (r.rows_f16 != 0) r.rows_f16 else r.rows32;
        const flag = o.l.exl3.flags + launch.Fns.router_flag * 4;
        const p_ok = o.window and o.l.exl3.flags != 0 and
            try launch.mm16.router(o.l, x.ptr, @backingInt(x.kind), row_ptr, row_kind, logits, sel, flag, rows, d, r.rows, o.stream);
        if (!p_ok and !(o.window and try routerChunks(o, x, row_ptr, row_kind, logits, rows, d, r.rows)))
            try o.moeRouterRows(x, r.rows32, r.rows16, logits, rows, d, r.rows);
        break :blk p_ok;
    };
    const wmma_dn = canWmma(o, r, rows, d, inter, experts);
    const st_opt = r.experts.exl3;
    const gu_strips: c_int = if (st_opt) |st|
        @intFromBool(st.routed.gate.exl3.?.packed_nb and st.routed.up.exl3.?.packed_nb and st.shared.gate.exl3.?.packed_nb and st.shared.up.exl3.?.packed_nb)
    else
        0;
    const dn_strips: c_int = if (st_opt) |st|
        @intFromBool(st.routed.down.exl3.?.packed_nb and st.shared.down.exl3.?.packed_nb)
    else
        0;

    const out: Tensor = .{ .ptr = try o.arena.take(rows * d * kind.size()), .kind = kind };
    const y_out = try o.arena.of(f32, pairs * d);

    const can_gudn = wmma_dn and d == 2048 and inter == 512 and (many or use_pre) and o.l.exl3.flags != 0;
    if (can_gudn) {
        const st = st_opt.?;
        const rg = st.routed.gate.exl3.?.halves;
        const ru = st.routed.up.exl3.?.halves;
        const rd = st.routed.down.exl3.?.halves;
        const sg = st.shared.gate.exl3.?.halves;
        const su = st.shared.up.exl3.?.halves;
        const sd = st.shared.down.exl3.?.halves;
        const gudn_mode: usize = if (rg == 8 and ru == 8 and rd == 8 and (sg == 8 or sg == 16) and (su == 8 or su == 16) and (sd == 8 or sd == 16))
            0
        else if (rg == 10 and ru == 10 and rd == 10 and (sg == 10 or sg == 16) and (su == 10 or su == 16) and (sd == 10 or sd == 16))
            1
        else
            2;
        const max_u_g: usize = @min(e_tot, pairs);
        const use_m32 = rows > 16;
        const slot_cap: usize = if (use_m32) 12 else if (gudn_mode < 2) 16 else 12;
        const n_slots: usize = @min(max_u_g, slot_cap);
        if (320 + 16 <= launch.Fns.flags_cap) {
            if (!picked and many) {
                try moe_launch.moeSelectGroupItems(o.l, logits, pick, wts, uids, ucount, members, rows, experts, r.top_k, true, rows, 0, 0, o.stream);
            }
            const xd_g = try o.arena.take(pairs * inter * 2);
            const z_g: u64 = try o.arena.of(f32, n_slots * 4 * 4 * 2 * @min(rows, 16) * 128);
            const garg: launch.m5.MoeWmmaGuDnArgs = .{
                .x = x.ptr,
                .suh_g = tbl.suh_g,
                .suh_u = tbl.suh_u,
                .tp_g = tbl.tp_g,
                .tp_u = tbl.tp_u,
                .k2_g = tbl.k2_g,
                .k2_u = tbl.k2_u,
                .svh_g = tbl.svh_g,
                .svh_u = tbl.svh_u,
                .suh_d = tbl.suh_d,
                .xd = xd_g,
                .z_gu = z_g,
                .tp_d = tbl.tp_d,
                .k2_d = tbl.k2_d,
                .svh_d = tbl.svh_d,
                .uids = uids,
                .ucount = ucount,
                .members = members,
                .y_out = y_out,
                .out = out.ptr,
                .comb_wts = wts,
                .flags = o.l.exl3.flags,
                .x_kind = @backingInt(x.kind),
                .out_kind = @backingInt(kind),
                .slots = @intCast(slots),
                .maxm = @intCast(rows),
                .k = @intCast(d),
                .n = @intCast(inter),
                .n_slots = @intCast(n_slots),
                .gu_strips = gu_strips,
                .dn_strips = dn_strips,
                .limit = r.experts.limit,
            };
            if (use_m32) {
                try launch.m5.moeWmmaGuDnM32(o.l, gudn_mode, garg, n_slots, o.stream);
            } else {
                try launch.m5.moeWmmaGuDn(o.l, gudn_mode, garg, n_slots, o.stream);
            }
            return out;
        }
    }

    const z_gu = try o.arena.of(f32, 2 * sk_gu * pairs * inter);

    if (rows == 1) {
        const can_ep = inter % 256 == 0 and slots <= 16 and o.l.exl3.flags != 0 and slots * (inter / 128) <= launch.Fns.flags_cap;
        const can_dn = can_ep and d / 128 <= launch.Fns.flags_cap;
        const xd: u64 = if (inter % 256 == 0 and slots <= 16) try o.arena.take(slots * inter * 2) else 0;
        try launch.moeGateUpFusedM1(o.l, .{
            .logits = if (use_pre) 0 else logits,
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
            .strips = gu_strips,
            .limit = r.experts.limit,
        }, o.stream);
        if (inter % 256 == 0 and slots <= 16) {
            if (wmma_dn and can_dn) {
                try launch.m5.moeWmmaDn(o.l, .{
                    .xd = xd,
                    .tp_d = tbl.tp_d,
                    .k2_d = tbl.k2_d,
                    .svh_d = tbl.svh_d,
                    .uids = pick,
                    .ucount = 0,
                    .members = 0,
                    .wts = 0,
                    .y_out = y_out,
                    .out = out.ptr,
                    .comb_wts = wts,
                    .flags = o.l.exl3.flags,
                    .out_kind = @backingInt(kind),
                    .slots = @intCast(slots),
                    .maxm = 1,
                    .k = @intCast(inter),
                    .d = @intCast(d),
                    .strips = dn_strips,
                }, slots, o.stream);
                return out;
            }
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
                    .strips = dn_strips,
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
                .strips = dn_strips,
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
            .strips = dn_strips,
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
        .strips = gu_strips,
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
        .strips = dn_strips,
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
    } else {
        try launch.moeGateUpFusedM16(o.l, gu_arg, max_u, o.stream);
    }
    if (wmma_dn and can_ep and can_comb) {
        try launch.m5.moeWmmaDn(o.l, .{
            .xd = xd,
            .tp_d = tbl.tp_d,
            .k2_d = tbl.k2_d,
            .svh_d = tbl.svh_d,
            .uids = uids,
            .ucount = ucount,
            .members = members,
            .wts = 0,
            .y_out = y_out,
            .out = out.ptr,
            .comb_wts = wts,
            .flags = o.l.exl3.flags,
            .out_kind = @backingInt(kind),
            .slots = @intCast(slots),
            .maxm = @intCast(rows),
            .k = @intCast(inter),
            .d = @intCast(d),
            .strips = dn_strips,
        }, max_u, o.stream);
        return out;
    }
    if (rows <= 8 or chunk != 0) {
        try launch.moeDownFusedM4(o.l, dn_arg, max_u, o.stream);
    } else {
        try moe_launch.moeDownFusedM16(o.l, dn_arg, max_u, o.stream);
    }
    if (!can_comb) try o.moeCombine(y_out, wts, out, rows, slots, d);
    return out;
}
