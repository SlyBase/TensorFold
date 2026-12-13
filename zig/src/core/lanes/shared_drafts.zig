//! Price next-round head rows before proposing, retaining the last full node prices through zero-grant rounds.
const std = @import("std");
const win = @import("windows.zig");
const alloc = @import("allocate.zig");
const Engine = @import("engine.zig").Engine;
const depth = @import("depth.zig");
const ctx = @import("ctx_bucket.zig");
const holdMs = @import("hold_price.zig").holdMs;

pub fn budgets(e: *Engine, plans: []const win.Plan, heads: []const usize, out: []i64) !void {
    const a = e.arena.allocator();
    const fixed = try a.alloc(u32, plans.len);
    const probs = try a.alloc([]const f64, plans.len);
    const neural = try a.alloc(bool, plans.len);
    const sampled = win.anySampled(plans);
    const has_holds = !e.cfg.granted_depth and e.rule.k.hold_costs.len > 0 and !e.cfg.shared_costs.empty();
    const limits = if (has_holds) null else try costLimits(e, plans, heads, sampled, out);
    var live: usize = 0;
    var ctx_sum: u128 = 0;
    for (plans, fixed, probs, neural, 0..) |p, *fx, *pr, *head, i| {
        const s = p.stream;
        fx.* = @intFromBool(!s.finished and !s.paused);
        pr.* = &.{};
        head.* = false;
        if (s.finished or s.paused) continue;
        live += 1;
        ctx_sum += ctx.planPos(p);
        if (s.force.items.len > 0) {
            fx.* += if (s.drafts) @as(u32, @intCast(@min(e.cfg.base_width - 1, s.force.items.len))) else 0;
            continue;
        }
        const copy = try win.copyProposal(e, s);
        if (copy.tokens.len > 0) {
            const rate = if (e.cfg.own_copy_rates) win.copiedRate(e, s, copy.recalled) else e.cfg.copy_rate;
            pr.* = try alloc.chainProbabilities(a, &.{rate}, copy.tokens.len);
            continue;
        }
        if (!s.drafts or !e.cfg.shared_heads) continue; // Model.shared_heads: no head drafts in a shared round
        const cap = if (e.backend.vtable.draft_capacity) |f| f(e.backend.ptr, s) else e.cfg.most_drafts;
        const shared = if (e.cfg.shared_drafts > 0) e.cfg.shared_drafts else e.cfg.most_drafts; // Model.shared_drafts
        const chain = if (e.cfg.shared_mtp_cap > 0) e.cfg.shared_mtp_cap else e.cfg.most_drafts; // Model.shared_mtp_cap
        const most = @min(cap, shared, chain, e.cfg.most_drafts, if (limits) |l| l.depths[i] else e.cfg.most_drafts, @as(u32, @intCast(@max(0, s.draftRoom() - 1))));
        if (most == 0) continue;
        head.* = true;
        const cached = s.draft_chances.items;
        // a legacy cap prices by the rule's rates; a cut never starts the tail, so the measured prefix prices the rest
        const known = @min(s.draft_chances_cut orelse cached.len, cached.len, most);
        if (known > 0 and (limits == null or e.cfg.granted_depth)) {
            const prices = try a.alloc(f64, most);
            @memcpy(prices[0..known], cached[0..known]);
            const w = win.who(s);
            var chance = cached[known - 1];
            for (known..most) |j| {
                chance *= try tailRate(&e.rule, w, j);
                prices[j] = chance;
            }
            pr.* = prices;
        } else {
            pr.* = try alloc.chainProbabilities(a, try e.rule.rates(win.who(s)), most);
        }
    }
    if (live == 0) {
        @memset(out, 0);
        return;
    }
    const bucket = ctx.of(@intCast(ctx_sum / live));
    // upstream prices by context bucket; drafters that report hold costs draft one uniform depth on them
    const paired = e.rule.sharedPriceAt(live, bucket, sampled);
    const plain_over: f64 = if (paired) |p| p.plain else e.rule.overheadMsAt(@intCast(live), bucket, sampled);
    const row_over = if (paired) |p| p.row else e.rule.row_cost.extraMsAt(live, bucket, sampled);
    const cap_rows = e.rule.row_cost.capRowsAt(live, bucket, sampled, @max(live, e.cfg.batch_rows));
    const least_rows = e.rule.row_cost.leastRowsAt(live, bucket, sampled);
    var neural_count: usize = 0;
    for (neural) |is_head| neural_count += @intFromBool(is_head);
    const use_holds = has_holds and neural_count > 0;
    const counts = if (use_holds) blk: {
        if (live > 1 and e.cfg.draft_streams) {
            break :blk try uniformHoldCounts(a, e, plans, fixed, probs, neural, live, neural_count, plain_over, row_over, cap_rows, least_rows);
        }
        const base_hold = holdMs(e.rule.k.hold_costs, neural_count, 1);
        const deep_hold = holdMs(e.rule.k.hold_costs, neural_count, e.cfg.most_drafts);
        const hold_step = if (e.cfg.most_drafts > 1) @max(0.0, (deep_hold - base_hold) / @as(f64, @floatFromInt(e.cfg.most_drafts - 1))) else 0.0;
        const hold_block = @max(0.0, base_hold - hold_step);
        break :blk try alloc.allocateDrafts(a, fixed, probs, &e.cfg.shared_costs, plain_over, cap_rows, .{
            .plain_ms = plain_over,
            .block_ms = hold_block,
            .step_ms = hold_step,
            .batched = e.cfg.draft_streams and alloc.pricedBatched(),
            .heads = neural,
            .row_ms = row_over,
            .least_rows = least_rows,
        });
    } else if (paired) |p|
        try alloc.allocateDrafts(a, fixed, probs, &e.cfg.shared_costs, if (e.rule.k.fixed_draft_block) p.plain else p.fixed, cap_rows, .{ .plain_ms = p.plain, .block_ms = if (e.rule.k.fixed_draft_block) p.fixed + p.head - p.plain else 0, .step_ms = if (e.rule.k.fixed_draft_block) 0 else e.cfg.mtp_step_ms, .extra_step_ms = if (e.rule.k.fixed_draft_block) 0 else e.cfg.draft_step_ms, .batched = e.cfg.draft_streams and alloc.pricedBatched(), .heads = neural, .row_ms = p.row, .least_rows = least_rows })
    else
        try alloc.allocateDrafts(a, fixed, probs, &e.cfg.shared_costs, plain_over, cap_rows, .{ .row_ms = row_over, .least_rows = least_rows });
    if (!use_holds and e.cfg.measured_shared and least_rows <= live and neural_count > 1 and e.cfg.plain_guard and !e.cfg.shared_costs.empty() and !e.cfg.node_probabilities) {
        try guardAllPlain(e, plans, fixed, probs, neural, counts, live, plain_over, row_over);
    }
    for (heads, out) |i, *budget| {
        budget.* = if (neural[i]) counts[i] else 0;
    }
    if (limits) |l| {
        if (e.cfg.granted_depth) {
            try payReserved(e, l.who, probs, heads, sampled, bucket, out);
        } else if (e.rule.k.hold_costs.len > 0) try payPass(e, l.who, probs, heads, sampled, out);
    }
}

/// Extra margin required to re-enter drafting from plain (hysteresis prevents flapping near the break-even line).
const enter_hysteresis: f64 = 1.05;

/// Most streams a drafter or draft head drafts for; past it every round is plain, so plain rounds may skip its absorb.
pub const hold_streams_most = 8;

/// Whether `live` concurrent streams under measured shared costs run all-plain (preserves fused single-row decode).
pub fn forcePlain(e: *const Engine, live: usize) bool {
    if (!e.cfg.plain_guard or e.cfg.node_probabilities or e.cfg.shared_costs.empty()) return false;
    if (e.rule.k.hold_costs.len > 0 or e.cfg.measured_shared) return live > hold_streams_most;
    return false;
}

/// First draft depth for a stream joining `total_live` concurrent streams; returns 0 when all-plain wins.
pub fn initialSharedDepth(e: *Engine, s: *const @import("stream.zig").Stream, total_live: usize) !u32 {
    if (forcePlain(e, total_live)) return 0;
    const stream: *@import("stream.zig").Stream = @constCast(s);
    const cap = if (e.backend.vtable.draft_capacity) |f| f(e.backend.ptr, stream) else e.cfg.most_drafts;
    const shared = if (e.cfg.shared_drafts > 0) e.cfg.shared_drafts else e.cfg.most_drafts;
    const chain = if (e.cfg.shared_mtp_cap > 0) e.cfg.shared_mtp_cap else e.cfg.most_drafts;
    const most = @min(cap, shared, chain, e.cfg.most_drafts, @as(u32, @intCast(@max(0, stream.draftRoom() - 1))));
    if (most == 0) return 0;
    const costs = &e.cfg.shared_costs;
    const v0 = costs.get(@intCast(total_live)) orelse return 0;
    if (v0 <= 0) return 0;
    const live_f: f64 = @floatFromInt(total_live);
    const plain_rate = live_f / v0;
    const rates = try e.rule.rates(win.who(stream));
    const cap_rows: u64 = @max(total_live, e.cfg.batch_rows);
    const has_holds = e.rule.k.hold_costs.len > 0;
    const batched = e.cfg.draft_streams and alloc.pricedBatched();
    const head_scale = 1.0 + 0.28 * @as(f64, @floatFromInt(total_live -| 1));
    var expected: f64 = 1.0;
    var run: f64 = 1.0;
    var best_d: u32 = 0;
    var best_rate: f64 = -1.0;
    for (1..most + 1) |d| {
        const rows = total_live * (1 + d);
        if (rows > cap_rows) break;
        const vd = costs.get(@intCast(rows)) orelse break;
        run *= rates[@min(d - 1, rates.len - 1)];
        expected += run;
        const hd: f64 = if (has_holds)
            holdMs(e.rule.k.hold_costs, total_live, @intCast(d))
        else if (batched)
            e.cfg.mtp_step_ms * head_scale * @as(f64, @floatFromInt(d + @intFromBool(total_live >= 4)))
        else
            e.cfg.mtp_step_ms * live_f * @as(f64, @floatFromInt(d));
        const td = vd + hd;
        const rate_d = if (td > 0) (live_f * expected) / td else -1.0;
        if (rate_d > best_rate) {
            best_rate = rate_d;
            best_d = @intCast(d);
        }
    }
    const enter_margin = e.rule.k.plain_margin * enter_hysteresis;
    return if (best_d > 0 and best_rate > plain_rate * enter_margin) best_d else 0;
}

/// Whether verify-time allocation should preserve a uniform batched-drafter shape (rejects mixed/stale drafts).
pub fn keepUniform(e: *Engine, plans: []const win.Plan, fixed: []const u32, cap_rows: u64) bool {
    if (plans.len <= 1 or !e.cfg.allocate_shared_drafts or !e.cfg.draft_streams or e.rule.k.hold_costs.len == 0 or e.cfg.node_probabilities) return false;
    var total_rows: u64 = 0;
    var uniform: ?usize = null;
    for (plans, fixed) |p, fx| {
        if (p.kind != .head or p.count() == 0) return false;
        if (uniform) |u| {
            if (p.count() != u) return false;
        } else uniform = p.count();
        total_rows += fx + p.count();
    }
    return uniform != null and total_rows <= cap_rows;
}

fn leadState(e: *Engine, plans: []const win.Plan, neural: []const bool) !?*depth.State {
    for (plans, neural) |p, is_n| {
        if (!is_n) continue;
        if (p.stream.depth == null) _ = try e.rule.rates(win.who(p.stream));
        if (p.stream.depth) |*st| return st;
    }
    return null;
}

/// Whole-round all-plain vs drafted gate with hysteresis for non-hold_costs shared drafters (e.g. MTP-3).
fn guardAllPlain(
    e: *Engine,
    plans: []const win.Plan,
    fixed: []const u32,
    probs: []const []const f64,
    neural: []const bool,
    counts: []u32,
    live: usize,
    plain_over: f64,
    row_over: f64,
) !void {
    var base_rows: u64 = 0;
    var base_tok: f64 = 0;
    var draft_rows: u64 = 0;
    var draft_tok: f64 = 0;
    var max_d: u32 = 0;
    var sum_d: u64 = 0;
    for (fixed, probs, neural, counts) |fx, pr, is_n, c| {
        base_rows += fx;
        base_tok += @floatFromInt(fx);
        draft_rows += fx + c;
        draft_tok += @floatFromInt(fx);
        for (pr[0..@min(c, pr.len)]) |p| draft_tok += p;
        if (is_n) {
            max_d = @max(max_d, c);
            sum_d += c;
        } else {
            base_rows += c;
            for (pr[0..@min(c, pr.len)]) |p| base_tok += p;
        }
    }
    const lead = try leadState(e, plans, neural);
    if (sum_d == 0 or forcePlain(e, live)) {
        for (neural, counts) |is_n, *c| if (is_n) {
            c.* = 0;
        };
        if (lead) |st| st.last = 0;
        return;
    }
    const costs = &e.cfg.shared_costs;
    const head_row: alloc.HeadCost = .{ .row_ms = row_over };
    const v0 = costs.get(@intCast(base_rows)) orelse return;
    const vd = costs.get(@intCast(draft_rows)) orelse return;
    const t0 = v0 + plain_over + alloc.rowTerm(costs, true, head_row, base_rows, live);
    const batched = e.cfg.draft_streams and alloc.pricedBatched();
    const head_scale = if (batched) 1.0 + 0.28 * @as(f64, @floatFromInt(live -| 1)) else 1.0;
    const steps: f64 = if (batched) @floatFromInt(max_d + @intFromBool(live >= 4)) else @floatFromInt(sum_d);
    const td = vd + plain_over + alloc.rowTerm(costs, true, head_row, draft_rows, live) + e.cfg.mtp_step_ms * head_scale * steps;
    const plain_rate = if (t0 > 0) base_tok / t0 else -1.0;
    const draft_rate = if (td > 0) draft_tok / td else -1.0;
    const was_drafting = if (lead) |st| (st.last orelse 0) > 0 else false;
    const need_margin = if (was_drafting) e.rule.k.plain_margin else e.rule.k.plain_margin * enter_hysteresis;
    if (draft_rate > plain_rate * need_margin) {
        if (lead) |st| st.last = 1;
        return;
    }
    for (neural, counts) |is_n, *c| if (is_n) {
        c.* = 0;
    };
    if (lead) |st| st.last = 0;
}

/// Uniform neural depth for a batched drafter with measured shared_costs and hold_costs (preserves graph cache hits).
fn uniformHoldCounts(
    a: std.mem.Allocator,
    e: *Engine,
    plans: []const win.Plan,
    fixed: []const u32,
    probs: []const []const f64,
    neural: []const bool,
    live: usize,
    neural_count: usize,
    plain_over: f64,
    row_over: f64,
    cap_rows: u64,
    least_rows: u64,
) ![]u32 {
    const out = try a.alloc(u32, plans.len);
    @memset(out, 0);
    if (forcePlain(e, live)) return out;
    var base_rows: u64 = 0;
    var base_tok: f64 = 0;
    var has_copy = false;
    var max_d: usize = 0;
    for (fixed, probs, neural) |fx, pr, is_n| {
        base_rows += fx;
        base_tok += @floatFromInt(fx);
        if (is_n) {
            max_d = @max(max_d, pr.len);
        } else if (pr.len > 0) {
            has_copy = true;
        }
    }
    if (has_copy) {
        const cprobs = try a.alloc([]const f64, plans.len);
        for (probs, neural, cprobs) |pr, is_n, *cp| cp.* = if (is_n) &.{} else pr;
        const ccounts = try alloc.allocateDrafts(a, fixed, cprobs, &e.cfg.shared_costs, plain_over, cap_rows, .{
            .plain_ms = plain_over,
            .row_ms = row_over,
            .least_rows = least_rows,
        });
        for (cprobs, ccounts) |cp, cc| {
            base_rows += cc;
            for (cp[0..cc]) |p| base_tok += p;
        }
    }
    const costs = &e.cfg.shared_costs;
    const head_row: alloc.HeadCost = .{ .row_ms = row_over };
    const v0 = costs.get(@intCast(base_rows)) orelse return out;
    const t0 = v0 + plain_over + alloc.rowTerm(costs, true, head_row, base_rows, live);
    const plain_rate = if (t0 > 0) base_tok / t0 else -1.0;
    const lead = try leadState(e, plans, neural);
    var best_d: usize = 0;
    var best_rate: f64 = -1.0;
    var d1_ms: f64 = -1.0;
    for (1..max_d + 1) |d| {
        var rows = base_rows;
        var expected = base_tok;
        var active: usize = 0;
        for (probs, neural) |pr, is_n| {
            if (!is_n) continue;
            const take = @min(d, pr.len);
            if (take == 0) continue;
            active += 1;
            rows += take;
            for (pr[0..take]) |p| expected += p;
        }
        if (rows > cap_rows) break;
        if (rows < least_rows) continue;
        const vd = costs.get(@intCast(rows)) orelse break;
        const hd = if (active > 0) holdMs(e.rule.k.hold_costs, active, @intCast(d)) else 0.0;
        const td = vd + plain_over + alloc.rowTerm(costs, true, head_row, rows, live) + hd;
        if (d == 1) d1_ms = td;
        const rate_d = if (td > 0) expected / td else -1.0;
        if (rate_d > best_rate) {
            best_rate = rate_d;
            best_d = d;
        }
    }
    const exit_margin = if (e.cfg.plain_guard) e.rule.k.plain_margin else 1.0;
    const enter_margin = if (e.cfg.plain_guard) exit_margin * enter_hysteresis else 1.0;
    const was_drafting = if (lead) |st| (st.last orelse 0) > 0 else false;
    const need_margin = if (was_drafting) exit_margin else enter_margin;
    var chosen: usize = if (best_d > 0 and best_rate > plain_rate * need_margin) best_d else 0;
    // Group-synchronized probe backoff on the first neural stream; skip probes at C>4 when even p=0.85 cannot win.
    if (lead) |st| {
        st.rounds += 1;
        const can_probe = live < 4 or (d1_ms > 0 and (base_tok + 0.85 * @as(f64, @floatFromInt(neural_count))) / d1_ms > plain_rate * enter_margin);
        if (chosen > 0) {
            st.plain = 0;
            st.wait = e.rule.k.depth_probe_every;
        } else if (e.cfg.plain_guard and e.rule.k.depth_probe_every > 0 and can_probe and base_rows + neural_count <= cap_rows) {
            st.plain = (st.plain orelse 0) + 1;
            const wait = st.wait orelse e.rule.k.depth_probe_every;
            if (st.plain.? >= wait) {
                st.plain = 0;
                st.wait = @min(2 * wait, e.rule.k.plain_wait_most);
                chosen = 1;
            }
        }
        st.last = @intCast(chosen);
    }
    for (probs, neural, out) |pr, is_n, *c| {
        c.* = if (is_n) @intCast(@min(chosen, pr.len)) else 0;
    }
    return out;
}

// Copy lookups may advance a proposer's backoff; the reservation loop, not this depth cap, asks it once.
fn noCopy(_: *anyopaque, _: *const depth.Who) bool {
    return false;
}

const Limits = struct {
    depths: []const u32, // by plan: the most drafts the rule lets a head stream reserve
    who: []depth.Who, // by head: its last verified grant, repriced by payReserved to the rows reserved now
};

/// What the depth rule lets each head stream reserve; `out` is its scratch, `budgets` overwrites it.
fn costLimits(e: *Engine, plans: []const win.Plan, heads: []const usize, sampled: bool, out: []i64) !?Limits {
    if (!e.cfg.granted_depth and !e.cfg.limit_shared_drafts) return null;
    const a = e.arena.allocator();
    const who = try a.alloc(depth.Who, heads.len);
    for (heads, who) |i, *w| w.* = win.who(plans[i].stream);
    const probe: depth.Probe = .{ .ptr = e, .copy = noCopy };
    const bucket = ctx.ofPlans(plans);
    if (e.cfg.granted_depth) {
        for (who, out) |*w, *d| d.* = try e.rule.headDepth(w, null, probe); // each stream's grant plus slack, once
    } else if (e.cfg.plain_guard) {
        try e.rule.budgetsForAt(who, probe, sampled, out, plans.len, bucket);
    } else try e.rule.budgetsForAt(who, probe, sampled, out, who.len, bucket);
    const limits = try a.alloc(u32, plans.len);
    @memset(limits, e.cfg.most_drafts);
    for (heads, out) |i, d| limits[i] = @intCast(@max(0, d));
    return .{ .depths = limits, .who = who };
}

/// Freshly observed rate at `at`, else prior-scaled miss rate from the nearest fresh shallower depth.
pub fn tailRate(r: *depth.Rule, who: depth.Who, at: usize) !f64 {
    const p = try r.rates(who);
    const st = &who.state.*.?;
    const idx = @min(at, p.len - 1);
    const every = r.k.depth_probe_every;
    if (idx < st.seen.len and st.seen[idx] > 0 and (every == 0 or st.depth_rounds - st.seen[idx] < every)) return p[idx];
    var k = idx;
    while (k > 0) {
        k -= 1;
        if (k < st.seen.len and st.seen[k] > 0 and (every == 0 or st.depth_rounds - st.seen[k] < every)) {
            const prior_k = r.prior[@min(k, r.prior.len - 1)];
            const prior_i = r.prior[@min(idx, r.prior.len - 1)];
            if (prior_k >= 1.0) return p[k];
            return std.math.clamp(1.0 - (1.0 - p[k]) * (1.0 - prior_i) / (1.0 - prior_k), 0.0, 1.0);
        }
    }
    return p[idx];
}

/// Mark trimmed shared drafts `[kept, offered)` fresh at `depth_rounds` to cool down re-probing.
pub fn markTrimmed(who: depth.Who, kept: usize, offered: usize) void {
    const st = &(who.state.* orelse return);
    if (st.depth_rounds == 0) return;
    const end = @min(offered, st.seen.len);
    // a grant past the tracked depths (`seen` is shorter) marks nothing
    for (@min(kept, end)..end) |j| st.seen[j] = st.depth_rounds;
}

/// Price only reserved holds; a historical zero-grant probe survives only if it received fresh rows.
fn payReserved(e: *Engine, who: []depth.Who, probs: []const []const f64, heads: []const usize, sampled: bool, bucket: u8, out: []i64) !void {
    depth.Rule.capPass(out, e.rule.batch_rows);
    if (e.rule.k.hold_costs.len == 0) return;
    for (who, heads, out) |*w, i, d| {
        const last = w.granted orelse continue;
        if (last == 0 or d <= 0) continue;
        const kept: u32 = @intCast(@min(@as(i64, last), d)); // a grant prices no row that was not reserved
        w.granted = kept;
        var gain: f64 = 0;
        for (probs[i][0..@min(kept, probs[i].len)]) |chance| gain += chance;
        w.gain = gain;
    }
    if (e.cfg.plain_guard)
        try e.rule.payHoldsForAt(who, sampled, out, probs.len, bucket)
    else
        try e.rule.payHoldsForAt(who, sampled, out, who.len, bucket);
}

/// A drafter's timed hold pass under a legacy cap: each head's reserved depth is the hold the rule prices.
fn payPass(e: *Engine, who: []depth.Who, probs: []const []const f64, heads: []const usize, sampled: bool, out: []i64) !void {
    for (who, heads, out) |*w, i, d| {
        if (d <= 0) continue;
        const kept: usize = @intCast(@min(d, @as(i64, @intCast(probs[i].len))));
        w.granted = @intCast(kept); // its rows and expected tokens this round, not its last verified grant
        var gain: f64 = 0;
        for (probs[i][0..kept]) |chance| gain += chance;
        w.gain = gain;
    }
    if (e.cfg.plain_guard)
        try e.rule.payHoldsFor(who, sampled, out, probs.len)
    else
        try e.rule.payHolds(who, sampled, out);
}

test "shared draft prices: a short cached tree can grow when allocation returns more rows" {
    const a = std.testing.allocator;
    const Cfg = @import("config.zig");
    var costs: [32]Cfg.Cost = undefined;
    for (&costs, 1..) |*c, width| c.* = .{ .width = @intCast(width), .ms = 1 };
    var cfg = try Cfg.Config.init(a, .{ .exact_width = 32, .drafts = 15, .window_costs = &costs, .batch_rows = 32 }, 32, 15);
    defer cfg.deinit(a);
    var fake: @import("fake.zig").Fake = .{ .gpa = a };
    defer fake.deinit();
    var clock: @import("fake.zig").FixedClock = .{};
    var e = Engine.init(a, &cfg, fake.backend(), clock.clock());
    defer e.deinit();
    var s = try @import("stream.zig").Stream.init(a, .{ .id = "growth", .prompt = &.{ 7, 13, 29 }, .max_new = 64 });
    defer s.deinit(a);
    try s.draft_chances.appendSlice(a, &.{ 0.8, 0.5 });
    const p: win.Plan = .{ .stream = &s, .position = 0, .kind = .none };
    var out: [1]i64 = undefined;
    try budgets(&e, &.{p}, &.{0}, &out);
    try std.testing.expectEqual(@as(i64, 15), out[0]);
}

test "shared draft prices: shared_drafts caps each stream of a round with no shared prices" {
    const a = std.testing.allocator;
    const Cfg = @import("config.zig");
    const S = @import("stream.zig").Stream;
    var got: [2][2]i64 = undefined;
    for ([_]u32{ 0, 3 }, &got) |cap, *out| {
        var cfg = try Cfg.Config.init(a, .{ .exact_width = 32, .drafts = 15, .shared_drafts = cap, .batch_rows = 32 }, 32, 15);
        defer cfg.deinit(a);
        var fake: @import("fake.zig").Fake = .{ .gpa = a };
        defer fake.deinit();
        var clock: @import("fake.zig").FixedClock = .{};
        var e = Engine.init(a, &cfg, fake.backend(), clock.clock());
        defer e.deinit();
        var one = try S.init(a, .{ .id = "one", .prompt = &.{ 7, 13, 29 }, .max_new = 64 });
        defer one.deinit(a);
        var two = try S.init(a, .{ .id = "two", .prompt = &.{ 7, 13, 29 }, .max_new = 64 });
        defer two.deinit(a);
        const plans = [_]win.Plan{ .{ .stream = &one, .position = 0, .kind = .none }, .{ .stream = &two, .position = 0, .kind = .none } };
        try budgets(&e, &plans, &.{ 0, 1 }, out);
    }
    try std.testing.expectEqualSlices(i64, &.{ 15, 15 }, &got[0]); // unpriced rows: every row the round may hold
    try std.testing.expectEqualSlices(i64, &.{ 3, 3 }, &got[1]);
}

test "shared draft prices: plain forced streams cost one row and paused streams release their rows" {
    const a = std.testing.allocator;
    const Cfg = @import("config.zig");
    var costs: [8]Cfg.Cost = undefined;
    for (&costs, 1..) |*c, width| c.* = .{ .width = @intCast(width), .ms = 1 };
    var cfg = try Cfg.Config.init(a, .{ .exact_width = 8, .drafts = 7, .window_costs = &costs, .batch_rows = 8 }, 8, 7);
    defer cfg.deinit(a);
    var fake: @import("fake.zig").Fake = .{ .gpa = a };
    defer fake.deinit();
    var clock: @import("fake.zig").FixedClock = .{};
    var e = Engine.init(a, &cfg, fake.backend(), clock.clock());
    defer e.deinit();
    const S = @import("stream.zig").Stream;
    var head = try S.init(a, .{ .id = "head", .prompt = &.{ 7, 13, 29 }, .max_new = 64 });
    defer head.deinit(a);
    var plain = try S.init(a, .{ .id = "plain", .prompt = &.{ 7, 13, 29 }, .max_new = 64, .drafts = false });
    defer plain.deinit(a);
    try head.draft_chances.appendNTimes(a, 1, 7);
    try plain.force.appendNTimes(a, 11, 5);
    const plans = [_]win.Plan{ .{ .stream = &head, .position = 0, .kind = .none }, .{ .stream = &plain, .position = 0, .kind = .forced } };
    var out: [1]i64 = undefined;
    try budgets(&e, &plans, &.{0}, &out);
    try std.testing.expectEqual(@as(i64, 6), out[0]);
    plain.paused = true;
    try budgets(&e, &plans, &.{0}, &out);
    try std.testing.expectEqual(@as(i64, 7), out[0]);
}

test "shared draft prices: a cut chance tail prices by the rule's rates, not as a measured zero" {
    const a = std.testing.allocator;
    const Cfg = @import("config.zig");
    const S = @import("stream.zig").Stream;
    var cfg = try Cfg.Config.init(a, .{ .exact_width = 32, .drafts = 5, .batch_rows = 11 }, 32, 5);
    defer cfg.deinit(a);
    var fake: @import("fake.zig").Fake = .{ .gpa = a };
    defer fake.deinit();
    var clock: @import("fake.zig").FixedClock = .{};
    var e = Engine.init(a, &cfg, fake.backend(), clock.clock());
    defer e.deinit();
    var cut = try S.init(a, .{ .id = "cut", .prompt = &.{ 7, 13, 29 }, .max_new = 64 });
    defer cut.deinit(a);
    var zero = try S.init(a, .{ .id = "zero", .prompt = &.{ 7, 13, 29 }, .max_new = 64 });
    defer zero.deinit(a);
    var grown = try S.init(a, .{ .id = "grown", .prompt = &.{ 7, 13, 29 }, .max_new = 64 });
    defer grown.deinit(a);
    try cut.draft_chances.appendSlice(a, &.{ 0.9, 0.4, 0, 0, 0 });
    cut.draft_chances_cut = 2; // the chain cut left the last three chances unknown
    try zero.draft_chances.appendSlice(a, &.{ 0.9, 0.4, 0, 0, 0 }); // main's rule: that tail priced as measured zeros
    const rates = try e.rule.rates(win.who(&grown));
    var continuation = [_]f64{ 0.9, 0.4, 0, 0, 0 };
    for (continuation[2..], 2..) |*c, j| c.* = continuation[j - 1] * rates[@min(j, rates.len - 1)];
    try grown.draft_chances.appendSlice(a, &continuation);
    const cutp: win.Plan = .{ .stream = &cut, .position = 0, .kind = .none };
    const zerop: win.Plan = .{ .stream = &zero, .position = 0, .kind = .none };
    const grownp: win.Plan = .{ .stream = &grown, .position = 0, .kind = .none };
    var out: [3]i64 = undefined;
    try budgets(&e, &.{ cutp, grownp, zerop }, &.{ 0, 1, 2 }, &out);
    try std.testing.expect(out[0] > out[2]); // main's rule prices the cut tail as measured zeros
    try std.testing.expectEqual(out[1], out[0]); // the cut stream prices as the rate continuation
}

test "shared draft prices: high-acceptance streams escape a three-draft prior cap to a wider tile without crossing an expensive cliff" {
    const a = std.testing.allocator;
    const Cfg = @import("config.zig");
    const S = @import("stream.zig").Stream;
    var costs: [32]Cfg.Cost = undefined;
    for (&costs, 1..) |*c, row| {
        const ms: f64 = if (row <= 8) 88.0 else if (row <= 16) 157.0 else 320.0;
        c.* = .{ .width = @intCast(row), .ms = ms };
    }
    var cfg = try Cfg.Config.init(a, .{ .exact_width = 16, .drafts = 15, .allocate_shared_drafts = true, .draft_probabilities = true, .draft_streams = true, .hidden_rows = true, .window_costs = &costs, .batch_rows = 32 }, 16, 15);
    defer cfg.deinit(a);
    var fake: @import("fake.zig").Fake = .{ .gpa = a };
    defer fake.deinit();
    var clock: @import("fake.zig").FixedClock = .{};
    var e = Engine.init(a, &cfg, fake.backend(), clock.clock());
    defer e.deinit();

    var s1 = try S.init(a, .{ .id = "high1", .prompt = &.{ 7, 13, 29 }, .max_new = 64 });
    defer s1.deinit(a);
    var s2 = try S.init(a, .{ .id = "high2", .prompt = &.{ 7, 13, 29 }, .max_new = 64 });
    defer s2.deinit(a);
    try s1.draft_chances.appendSlice(a, &.{ 0.99, 0.98, 0.97 });
    try s2.draft_chances.appendSlice(a, &.{ 0.99, 0.98, 0.97 });
    const plans = [_]win.Plan{ .{ .stream = &s1, .position = 0, .kind = .none }, .{ .stream = &s2, .position = 0, .kind = .none } };
    var out: [2]i64 = undefined;

    // Prior tail alone keeps both streams at rows=8 (3+3 drafts).
    try budgets(&e, &plans, &.{ 0, 1 }, &out);
    try std.testing.expectEqual(@as(i64, 6), out[0] + out[1]);

    // Low acceptance keeps them at rows<=8.
    for (0..20) |_| {
        try e.rule.observeDepth(win.who(&s1), 3, 1);
        try e.rule.observeDepth(win.who(&s2), 3, 1);
    }
    try budgets(&e, &plans, &.{ 0, 1 }, &out);
    try std.testing.expect(out[0] + out[1] <= 6);

    // High acceptance escapes rows=8 -> rows=16 (14 drafts) without crossing the 17-row cliff.
    for (0..25) |_| {
        try e.rule.observeDepth(win.who(&s1), 3, 3);
        try e.rule.observeDepth(win.who(&s2), 3, 3);
    }
    try budgets(&e, &plans, &.{ 0, 1 }, &out);
    try std.testing.expectEqual(@as(i64, 14), out[0] + out[1]);
}

test "tailRate: unobserved tail scales from last fresh depth without mutating prior, and markTrimmed cools down" {
    const a = std.testing.allocator;
    const empty: @import("table.zig").Table = .{};
    const prior = [_]f64{ 0.85, 0.75, 0.70, 0.65, 0.60, 0.55, 0.50 };
    var r: depth.Rule = .{
        .gpa = a,
        .prior = &prior,
        .most_drafts = 7,
        .family_costs = &empty,
        .shared_costs = &empty,
        .mtp_step_ms = 0,
        .plain_guard = false,
        .node_probabilities = true,
        .batch_rows = 32,
    };
    defer r.deinit();
    var st: ?depth.State = null;
    defer if (st) |*s| s.deinit(a);
    const w: depth.Who = .{ .state = &st, .draft_room = 100, .finished = false, .forced = false };

    // Before any observation, tailRate returns the untouched prior.
    try std.testing.expectApproxEqAbs(prior[3], try tailRate(&r, w, 3), 1e-12);

    // 20 rounds accepting all 3 granted drafts move p[0..3], leave p[3..] untouched, and raise tailRate(3).
    for (0..20) |_| try r.observeDepth(w, 3, 3);
    const rates = try r.rates(w);
    try std.testing.expectEqual(prior[3], rates[3]);
    const want = 1.0 - (1.0 - rates[2]) * (1.0 - prior[3]) / (1.0 - prior[2]);
    try std.testing.expect(want > 0.90);
    try std.testing.expectApproxEqAbs(want, try tailRate(&r, w, 3), 1e-12);

    // Trimming a speculative deeper tail cools down depth 3..7 for depth_probe_every rounds.
    markTrimmed(w, 3, 7);
    for (0..r.k.depth_probe_every - 1) |_| {
        try r.observeDepth(w, 3, 3);
        try std.testing.expectApproxEqAbs(prior[3], try tailRate(&r, w, 3), 1e-12);
    }
    try r.observeDepth(w, 3, 3);
    const updated = 1.0 - (1.0 - (try r.rates(w))[2]) * (1.0 - prior[3]) / (1.0 - prior[2]);
    try std.testing.expectApproxEqAbs(updated, try tailRate(&r, w, 3), 1e-12);
}

test "shared draft prices: measured shared_costs and hold_costs taper depth monotonically across batch size" {
    const a = std.testing.allocator;
    const Cfg = @import("config.zig");
    const S = @import("stream.zig").Stream;
    const shared = [_]Cfg.Cost{
        .{ .width = 1, .ms = 6.9 },   .{ .width = 2, .ms = 9.0 },     .{ .width = 4, .ms = 12.6 },
        .{ .width = 8, .ms = 19.0 },  .{ .width = 16, .ms = 28.0 },   .{ .width = 32, .ms = 46.0 },
        .{ .width = 64, .ms = 82.0 }, .{ .width = 128, .ms = 154.0 },
    };
    const holds = [_]depth.HoldCost{
        .{ .streams = 1, .depth = 1, .ms = 1.4 }, .{ .streams = 1, .depth = 7, .ms = 2.0 },
        .{ .streams = 4, .depth = 1, .ms = 2.0 }, .{ .streams = 4, .depth = 7, .ms = 3.5 },
        .{ .streams = 8, .depth = 1, .ms = 2.8 }, .{ .streams = 8, .depth = 7, .ms = 5.5 },
    };
    const prior = [_]f64{ 0.86, 0.84, 0.83, 0.82, 0.81, 0.80, 0.79 };
    var cfg = try Cfg.Config.init(a, .{
        .exact_width = 16,
        .mtp = true,
        .speculate = true,
        .drafts = 7,
        .draft_prior = &prior,
        .draft_streams = true,
        .plain_guard = true,
        .allocate_shared_drafts = true,
        .hidden_rows = true,
        .batch_rows = 128,
        .max_streams = 32,
        .shared_costs = &shared,
        .hold_costs = &holds,
    }, 16, 15);
    defer cfg.deinit(a);
    var fake: @import("fake.zig").Fake = .{ .gpa = a };
    defer fake.deinit();
    var clock: @import("fake.zig").FixedClock = .{};
    var e = Engine.init(a, &cfg, fake.backend(), clock.clock());
    defer e.deinit();
    var streams: [16]S = undefined;
    for (&streams) |*s| s.* = try S.init(a, .{ .id = "taper", .prompt = &.{ 1, 2, 3 }, .max_new = 128 });
    defer for (&streams) |*s| s.deinit(a);
    var prev: i64 = 7;
    for ([_]usize{ 2, 4, 8, 16 }) |n| {
        var plans: [16]win.Plan = undefined;
        var heads: [16]usize = undefined;
        var out: [16]i64 = undefined;
        for (0..n) |i| {
            plans[i] = .{ .stream = &streams[i], .position = 3, .kind = .none };
            heads[i] = i;
        }
        try budgets(&e, plans[0..n], heads[0..n], out[0..n]);
        for (out[0..n]) |d| try std.testing.expectEqual(out[0], d);
        if (n <= 2) try std.testing.expect(out[0] > 0);
        if (n >= 16) try std.testing.expectEqual(@as(i64, 0), out[0]);
        try std.testing.expect(out[0] <= prev);
        prev = out[0];
    }
    // Depth strictly tapers by C=16 compared to C=2.
    try std.testing.expect(prev < 7);
    // High-C joining streams start at depth 0 when all-plain beats drafting.
    try std.testing.expect(try initialSharedDepth(&e, &streams[0], 2) > 0);
    try std.testing.expectEqual(@as(u32, 0), try initialSharedDepth(&e, &streams[0], 16));
}

test "shared draft prices: all-plain guard with hysteresis stops MTP C=16 flapping" {
    const a = std.testing.allocator;
    const Cfg = @import("config.zig");
    const S = @import("stream.zig").Stream;
    const shared = [_]Cfg.Cost{ .{ .width = 1, .ms = 7.0 }, .{ .width = 4, .ms = 11.0 }, .{ .width = 8, .ms = 15.5 }, .{ .width = 16, .ms = 24.5 }, .{ .width = 32, .ms = 48.0 }, .{ .width = 64, .ms = 76.0 } };
    const prior = [_]f64{ 0.85, 0.70, 0.55 };
    var cfg = try Cfg.Config.init(a, .{ .exact_width = 16, .mtp = true, .speculate = true, .drafts = 3, .mtp_step_ms = 0.56, .draft_prior = &prior, .draft_streams = true, .plain_guard = true, .allocate_shared_drafts = true, .hidden_rows = true, .batch_rows = 128, .max_streams = 32, .window_costs_lone = true, .shared_costs = &shared }, 16, 15);
    defer cfg.deinit(a);
    var fake: @import("fake.zig").Fake = .{ .gpa = a };
    defer fake.deinit();
    var clock: @import("fake.zig").FixedClock = .{};
    var e = Engine.init(a, &cfg, fake.backend(), clock.clock());
    defer e.deinit();
    var streams: [16]S = undefined;
    for (&streams) |*s| s.* = try S.init(a, .{ .id = "mtp", .prompt = &.{ 1, 2, 3 }, .max_new = 128 });
    defer for (&streams) |*s| s.deinit(a);
    try std.testing.expectEqual(@as(u32, 0), try initialSharedDepth(&e, &streams[0], 16));
    var plans: [16]win.Plan = undefined;
    var heads: [16]usize = undefined;
    var out: [16]i64 = undefined;
    for (0..16) |i| {
        plans[i] = .{ .stream = &streams[i], .position = 3, .kind = .none };
        heads[i] = i;
    }
    try budgets(&e, &plans, &heads, &out);
    for (out) |d| try std.testing.expectEqual(@as(i64, 0), d);
}
