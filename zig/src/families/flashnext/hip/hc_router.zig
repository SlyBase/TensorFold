//! Fused MoE HC norm+gates+mix + 64-WG router16 + select_group_fast in one launch (M=2..16).
const hip = @import("hip");
const model = @import("model.zig");

const Ops = hip.ops.Ops;
const Tensor = hip.ops.Tensor;
const PreRouted = hip.moe.PreRouted;

pub const Buf = struct {
    pre: ?PreRouted = null,
    e_cap: usize = 0,
    slots_cap: usize = 0,

    pub fn init(o: Ops, m: *const model.Model, rows: usize, enabled: bool) !Buf {
        if (!enabled or rows < 1 or rows > hip.exl3.hc_plain.norm.hc_norm_gates_mix_max_rows or m.layers.len == 0) return .{};
        const r = m.layers[0].moe;
        if (r.experts.exl3 == null or r.remap != 0 or r.rows > 257 or r.top_k > 8) return .{};
        const e_tot = r.rows;
        const slots = r.top_k + 1;
        const pairs = rows * slots;
        return .{
            .pre = .{
                .logits = try o.arena.of(f32, rows * e_tot),
                .pick = try o.arena.of(i32, pairs),
                .wts = try o.arena.of(f32, pairs),
                .uids = try o.arena.of(i32, e_tot),
                .ucount = try o.arena.of(i32, 1),
                .members = try o.arena.of(i32, e_tot * rows),
            },
            .e_cap = e_tot,
            .slots_cap = slots,
        };
    }
};

pub const Built = struct { arg: hip.exl3.hc_plain.norm.HcNormGatesMixRouterWmmaArgs, pre: PreRouted };

pub fn buildArgs(
    o: Ops,
    m: *const model.Model,
    mhc: model.Hc,
    r: hip.moe.Routed,
    buf: Buf,
    h_in: Tensor,
    branch_ptr: u64,
    inj_in: Tensor,
    h_out: Tensor,
    x: Tensor,
    inj_out: Tensor,
    act: Tensor,
    mixed: Tensor,
    rows: usize,
) ?Built {
    const pre = buf.pre orelse return null;
    const d = m.dims;
    if (rows < 1 or rows > hip.exl3.hc_plain.norm.hc_norm_gates_mix_max_rows or m.act != .bf16 or !o.l.dense.wmma12 or !o.l.hc_i8) return null;
    if (m.hc_work == 0 or o.l.exl3.flags == 0 or r.experts.exl3 == null or r.remap != 0) return null;
    if (r.rows > buf.e_cap or r.top_k + 1 > buf.slots_cap or r.rows > 257 or r.top_k == 0 or r.top_k > 8) return null;
    if (!mhc.i8.w12_packed or mhc.i8.down_hi != 0 or mhc.i8.up_hi != 0) return null;
    if (d.hidden != 2048 or d.streams != 4 or d.low != 256 or mhc.up.k != 256 or mhc.down.n != 260) return null;
    if (r.rows16 == 0) return null;
    const row_kind: c_int = 2;
    const row_ptr: u64 = if (r.rows16 != 0) r.rows16 else if (r.rows_f16 != 0) r.rows_f16 else r.rows32;
    const flag = o.l.exl3.flags + hip.launches.exl3.Fns.router_flag * 4;
    return .{
        .pre = pre,
        .arg = .{
            .hc = .{
                .gates = .{
                    .gates = .{
                        .x = x.ptr,
                        .dn_q = mhc.i8.down_q,
                        .dn_sc = mhc.i8.down_sc,
                        .act = act.ptr,
                        .inj_out = inj_out.ptr,
                        .work = m.hc_work,
                        .rows = @intCast(rows),
                        .n_down = @intCast(mhc.down.n),
                    },
                    .h_in = h_in.ptr,
                    .branch = branch_ptr,
                    .inj_in = inj_in.ptr,
                    .h_out = h_out.ptr,
                    .x_out = x.ptr,
                    .scale = mhc.scale,
                    .eps = d.eps,
                },
                .up_q = mhc.i8.up_q,
                .up_sc = mhc.i8.up_sc,
                .mixed = mixed.ptr,
            },
            .router_rows = row_ptr,
            .router_logits = pre.logits,
            .router_pick = pre.pick,
            .router_wts = pre.wts,
            .router_uids = pre.uids,
            .router_ucount = pre.ucount,
            .router_members = pre.members,
            .router_flag = flag,
            .router_xitems = 0,
            .router_e = @intCast(r.rows),
            .router_top_k = @intCast(r.top_k),
            .router_chunk = 0,
            .router_row_kind = row_kind,
        },
    };
}

pub fn tryPreMoeRouter(
    o: Ops,
    m: *const model.Model,
    mhc: model.Hc,
    r: hip.moe.Routed,
    buf: Buf,
    h_in: Tensor,
    branch: Tensor,
    inj_in: Tensor,
    h_out: Tensor,
    x: Tensor,
    inj_out: Tensor,
    act: Tensor,
    mixed: Tensor,
    rows: usize,
) !?PreRouted {
    const b = buildArgs(o, m, mhc, r, buf, h_in, branch.ptr, inj_in, h_out, x, inj_out, act, mixed, rows) orelse return null;
    try hip.exl3.hc_plain.norm.hcNormGatesMixRouterRowsI8Wmma(o.l, b.arg, o.stream);
    return b.pre;
}
