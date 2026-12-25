//! Muse-Glimmer text-only kernel launches (ring KV, warp-parallel Split-KV attn, multi-WG argmax).

const std = @import("std");
const Launcher = @import("../launches.zig").Launcher;
const Module = @import("../module.zig").Module;
const Function = @import("../module.zig").Function;
const util = @import("util.zig");
const S = util.S;
const Args = util.Args;
const Error = util.Error;
const dim = util.dim;
const cdiv = util.cdiv;
const invalid = util.invalid;

pub const attn_warps: usize = 4;
pub const max_attn_splits: usize = 32;
pub const prefill_wmma_rows_per_block: usize = 8;
pub const prefill_wmma_min_rows: usize = 16;

pub const Fns = struct {
    embed_norm: Function,
    rms_bias1: Function,
    rms_plain: Function,
    post_norm_add: Function,
    post_norm_add_rms: Function,
    qk_norm_rope: Function,
    kv_commit: Function,
    causal_attn: Function,
    causal_attn_reduce: Function,
    causal_attn_i8: ?Function,
    causal_attn_reduce_i8: ?Function,
    qk_norm_rope_i8: ?Function,
    causal_attn_wmma12: Function,
    causal_attn_wmma12_split: Function,
    tree_kv_keep: Function,
    mul_sigmoid: Function,
    swiglu: Function,
    softcap_slice: Function,
    argmax: Function,
    argmax_part: Function,
    argmax_join: Function,
    tap_ring_row: Function,

    pub fn load(m: Module) Error!Fns {
        return .{
            .embed_norm = try m.function("mg_embed_norm"),
            .rms_bias1 = try m.function("mg_rms_bias1"),
            .rms_plain = try m.function("mg_rms_plain"),
            .post_norm_add = try m.function("mg_post_norm_add"),
            .post_norm_add_rms = try m.function("mg_post_norm_add_rms"),
            .qk_norm_rope = try m.function("mg_qk_norm_rope"),
            .kv_commit = try m.function("mg_kv_commit"),
            .causal_attn = try m.function("mg_causal_attn"),
            .causal_attn_reduce = try m.function("mg_causal_attn_reduce"),
            .causal_attn_i8 = try m.optionalFunction("mg_causal_attn_i8"),
            .causal_attn_reduce_i8 = try m.optionalFunction("mg_causal_attn_reduce_i8"),
            .qk_norm_rope_i8 = try m.optionalFunction("mg_qk_norm_rope_i8"),
            .causal_attn_wmma12 = try m.function("mg_causal_attn_wmma12"),
            .causal_attn_wmma12_split = try m.function("mg_causal_attn_wmma12_split"),
            .tree_kv_keep = try m.function("mg_tree_kv_keep"),
            .mul_sigmoid = try m.function("mg_mul_sigmoid"),
            .swiglu = try m.function("mg_swiglu"),
            .softcap_slice = try m.function("mg_softcap_slice"),
            .argmax = try m.function("mg_argmax"),
            .argmax_part = try m.function("mg_argmax_part"),
            .argmax_join = try m.function("mg_argmax_join"),
            .tap_ring_row = try m.function("mg_tap_ring_row"),
        };
    }
};

var wmma_attn_cached: ?bool = null;
pub fn parseWmmaAttn(raw: ?[]const u8) bool {
    const s = raw orelse return false;
    return std.mem.eql(u8, s, "1") or std.mem.eql(u8, s, "on") or std.mem.eql(u8, s, "true");
}
pub fn wmmaAttnOn() bool {
    if (wmma_attn_cached) |v| return v;
    const raw: ?[]const u8 = if (std.c.getenv("TF_EXL3_WMMA_ATTN")) |ptr| std.mem.span(ptr) else null;
    const v = parseWmmaAttn(raw);
    wmma_attn_cached = v;
    return v;
}
pub fn wmmaVerifySplits(max_klen: usize) usize {
    if (max_klen <= 4096) return 8;
    if (max_klen <= 16384) return 16;
    return 32;
}
pub fn canUseWmmaPrefillAttn(wmma12: bool, prefill: bool, window_mode: bool, rows: usize, n_q: usize, n_kv: usize, d: usize) bool {
    if (!wmma12 or !prefill or window_mode or rows < prefill_wmma_min_rows) return false;
    return d == 128 and n_kv > 0 and n_q == n_kv * 16;
}

pub fn attnSplits(rows: usize, n_q: usize, max_klen: usize) usize {
    _ = rows;
    _ = n_q;
    if (max_klen <= 2048) return 1;
    const target = cdiv(max_klen, 256);
    return @max(1, @min(max_attn_splits, target));
}

/// Coarse Split-KV bucket for cached target HIP graphs (keeps topology stable across positions).
pub fn graphSplitsBucket(max_klen: usize) usize {
    if (max_klen <= 2048) return 1;
    const sp = attnSplits(1, 1, max_klen);
    if (sp <= 8) return 8;
    if (sp <= 16) return 16;
    if (sp <= 24) return 24;
    return 32;
}

pub fn argmaxPartCount(vocab: usize) usize {
    if (vocab <= 4096) return 1;
    return @min(@as(usize, 64), cdiv(vocab, 4096));
}

pub fn embedNorm(l: *const Launcher, table: u64, ids: u64, out: u64, rows: usize, hidden: usize, vocab: usize, eps: f32, s: S) Error!void {
    if (rows == 0 or hidden == 0 or vocab == 0) return invalid("mg_embed_norm");
    var a: Args = .{};
    try a.add(table); try a.add(ids); try a.add(out);
    try a.add(@as(c_int, @intCast(rows))); try a.add(@as(c_int, @intCast(hidden))); try a.add(@as(c_int, @intCast(vocab))); try a.add(eps);
    try l.go(l.muse_glimmer.embed_norm, dim(rows, 1, 1), dim(256, 1, 1), 0, s, &a);
}

pub fn rmsBias1(l: *const Launcher, x: u64, w: u64, y: u64, rows: usize, hidden: usize, eps: f32, s: S) Error!void {
    if (rows == 0 or hidden == 0) return invalid("mg_rms_bias1");
    var a: Args = .{};
    try a.add(x); try a.add(w); try a.add(y);
    try a.add(@as(c_int, @intCast(rows))); try a.add(@as(c_int, @intCast(hidden))); try a.add(eps);
    try l.go(l.muse_glimmer.rms_bias1, dim(rows, 1, 1), dim(256, 1, 1), 0, s, &a);
}

pub fn rmsPlain(l: *const Launcher, x: u64, w: u64, y: u64, rows: usize, hidden: usize, eps: f32, s: S) Error!void {
    if (rows == 0 or hidden == 0) return invalid("mg_rms_plain");
    var a: Args = .{};
    try a.add(x); try a.add(w); try a.add(y);
    try a.add(@as(c_int, @intCast(rows))); try a.add(@as(c_int, @intCast(hidden))); try a.add(eps);
    try l.go(l.muse_glimmer.rms_plain, dim(rows, 1, 1), dim(256, 1, 1), 0, s, &a);
}

pub fn postNormAdd(l: *const Launcher, res: u64, sub: u64, sub_kind: c_int, w: u64, rows: usize, hidden: usize, eps: f32, s: S) Error!void {
    if (rows == 0 or hidden == 0) return invalid("mg_post_norm_add");
    var a: Args = .{};
    try a.add(res); try a.add(sub); try a.add(w);
    try a.add(@as(c_int, @intCast(rows))); try a.add(@as(c_int, @intCast(hidden))); try a.add(eps); try a.add(sub_kind);
    try l.go(l.muse_glimmer.post_norm_add, dim(rows, 1, 1), dim(256, 1, 1), 0, s, &a);
}

var fuse_ew_cached: ?bool = null;
pub fn parseFuseEw(raw: ?[]const u8) bool {
    const s = raw orelse return true;
    return !(std.mem.eql(u8, s, "0") or std.mem.eql(u8, s, "off") or std.mem.eql(u8, s, "false"));
}
pub fn fuseEwOn() bool {
    if (fuse_ew_cached) |v| return v;
    const raw: ?[]const u8 = if (std.c.getenv("TF_EXL3_FUSE_EW")) |ptr| std.mem.span(ptr) else null;
    const v = parseFuseEw(raw);
    fuse_ew_cached = v;
    return v;
}

pub fn postNormAddRms(l: *const Launcher, res: u64, sub: u64, sub_kind: c_int, w_post: u64, w_next: u64, y_next: u64, rows: usize, hidden: usize, post_eps: f32, next_eps: f32, s: S) Error!void {
    if (rows == 0 or hidden == 0) return invalid("mg_post_norm_add_rms");
    var a: Args = .{};
    try a.add(res); try a.add(sub); try a.add(w_post); try a.add(w_next); try a.add(y_next);
    try a.add(@as(c_int, @intCast(rows))); try a.add(@as(c_int, @intCast(hidden))); try a.add(post_eps); try a.add(next_eps); try a.add(sub_kind);
    try l.go(l.muse_glimmer.post_norm_add_rms, dim(rows, 1, 1), dim(256, 1, 1), 0, s, &a);
}

pub fn qkNormRope(
    l: *const Launcher,
    q_in: u64,
    q_kind: c_int,
    k_in: u64,
    k_kind: c_int,
    v_in: u64,
    v_kind: c_int,
    q_out: u64,
    k_cache: u64,
    v_cache: u64,
    k_stage: u64,
    v_stage: u64,
    rows: usize,
    n_q: usize,
    n_kv: usize,
    d: usize,
    pos0: usize,
    total_slots: usize,
    eps: f32,
    theta: f32,
    window: usize,
    s: S,
) Error!void {
    if (rows == 0 or n_q == 0 or n_kv == 0 or d == 0 or d > 256 or (d & 1) != 0) return invalid("mg_qk_norm_rope");
    if (total_slots == 0 or (window == 0 and pos0 + rows > total_slots)) return invalid("mg_qk_norm_rope slots");
    var a: Args = .{};
    try a.add(q_in); try a.add(k_in); try a.add(v_in);
    try a.add(q_out); try a.add(k_cache); try a.add(v_cache);
    try a.add(k_stage); try a.add(v_stage);
    try a.add(@as(c_int, @intCast(rows))); try a.add(@as(c_int, @intCast(n_q))); try a.add(@as(c_int, @intCast(n_kv)));
    try a.add(@as(c_int, @intCast(d))); try a.add(@as(c_int, @intCast(pos0))); try a.add(@as(c_int, @intCast(total_slots)));
    try a.add(eps); try a.add(theta); try a.add(@as(c_int, @intCast(window)));
    try a.add(q_kind); try a.add(k_kind); try a.add(v_kind);
    try a.add(@as(u64, 0)); try a.add(@as(u64, 0));
    try l.go(l.muse_glimmer.qk_norm_rope, dim(n_q + n_kv, rows, 1), dim(d, 1, 1), 0, s, &a);
}

pub fn qkNormRopePos(
    l: *const Launcher, q_in: u64, q_kind: c_int, k_in: u64, k_kind: c_int, v_in: u64, v_kind: c_int,
    q_out: u64, k_cache: u64, v_cache: u64, k_stage: u64, v_stage: u64,
    rows: usize, n_q: usize, n_kv: usize, d: usize, pos0: usize, total_slots: usize,
    eps: f32, theta: f32, window: usize, pos0_dev: u64, tree: u64, s: S,
) Error!void {
    if (rows == 0 or n_q == 0 or n_kv == 0 or d == 0 or d > 256 or (d & 1) != 0) return invalid("mg_qk_norm_rope");
    if (total_slots == 0 or (pos0_dev == 0 and window == 0 and pos0 + rows > total_slots)) return invalid("mg_qk_norm_rope slots");
    var a: Args = .{};
    try a.add(q_in); try a.add(k_in); try a.add(v_in);
    try a.add(q_out); try a.add(k_cache); try a.add(v_cache);
    try a.add(k_stage); try a.add(v_stage);
    try a.add(@as(c_int, @intCast(rows))); try a.add(@as(c_int, @intCast(n_q))); try a.add(@as(c_int, @intCast(n_kv)));
    try a.add(@as(c_int, @intCast(d))); try a.add(@as(c_int, @intCast(pos0))); try a.add(@as(c_int, @intCast(total_slots)));
    try a.add(eps); try a.add(theta); try a.add(@as(c_int, @intCast(window)));
    try a.add(q_kind); try a.add(k_kind); try a.add(v_kind);
    try a.add(pos0_dev); try a.add(tree);
    try l.go(l.muse_glimmer.qk_norm_rope, dim(n_q + n_kv, rows, 1), dim(d, 1, 1), 0, s, &a);
}

pub fn kvCommit(
    l: *const Launcher,
    k_stage: u64,
    v_stage: u64,
    k_cache: u64,
    v_cache: u64,
    rows: usize,
    n_kv: usize,
    d: usize,
    pos0: usize,
    total_slots: usize,
    window: usize,
    s: S,
) Error!void {
    if (rows == 0 or n_kv == 0 or d == 0 or d > 256 or total_slots == 0) return invalid("mg_kv_commit");
    var a: Args = .{};
    try a.add(k_stage); try a.add(v_stage); try a.add(k_cache); try a.add(v_cache);
    try a.add(@as(c_int, @intCast(rows))); try a.add(@as(c_int, @intCast(n_kv))); try a.add(@as(c_int, @intCast(d)));
    try a.add(@as(c_int, @intCast(pos0))); try a.add(@as(c_int, @intCast(total_slots))); try a.add(@as(c_int, @intCast(window)));
    try a.add(@as(u64, 0));
    try l.go(l.muse_glimmer.kv_commit, dim(n_kv, rows, 1), dim(d, 1, 1), 0, s, &a);
}

pub fn kvCommitPos(
    l: *const Launcher, k_stage: u64, v_stage: u64, k_cache: u64, v_cache: u64,
    rows: usize, n_kv: usize, d: usize, pos0: usize, total_slots: usize, window: usize, pos0_dev: u64, s: S,
) Error!void {
    if (rows == 0 or n_kv == 0 or d == 0 or d > 256 or total_slots == 0) return invalid("mg_kv_commit");
    var a: Args = .{};
    try a.add(k_stage); try a.add(v_stage); try a.add(k_cache); try a.add(v_cache);
    try a.add(@as(c_int, @intCast(rows))); try a.add(@as(c_int, @intCast(n_kv))); try a.add(@as(c_int, @intCast(d)));
    try a.add(@as(c_int, @intCast(pos0))); try a.add(@as(c_int, @intCast(total_slots))); try a.add(@as(c_int, @intCast(window)));
    try a.add(pos0_dev);
    try l.go(l.muse_glimmer.kv_commit, dim(n_kv, rows, 1), dim(d, 1, 1), 0, s, &a);
}

pub fn causalAttn(
    l: *const Launcher,
    q_in: u64,
    k_cache: u64,
    v_cache: u64,
    k_stage: u64,
    v_stage: u64,
    out: u64,
    part_ml: u64,
    part_acc: u64,
    rows: usize,
    n_q: usize,
    n_kv: usize,
    d: usize,
    pos0: usize,
    total_slots: usize,
    sm_scale: f32,
    window: usize,
    splits: usize,
    s: S,
) Error!void {
    if (rows == 0 or n_q == 0 or n_kv == 0 or n_q % n_kv != 0 or d == 0 or d > 256) return invalid("mg_causal_attn");
    if (total_slots == 0 or splits == 0 or (window == 0 and pos0 + rows > total_slots)) return invalid("mg_causal_attn slots");
    if (splits > 1 and (part_ml == 0 or part_acc == 0)) return invalid("mg_causal_attn splits");
    var a: Args = .{};
    try a.add(q_in); try a.add(k_cache); try a.add(v_cache);
    try a.add(k_stage); try a.add(v_stage);
    try a.add(out); try a.add(part_ml); try a.add(part_acc);
    try a.add(@as(c_int, @intCast(rows))); try a.add(@as(c_int, @intCast(n_q))); try a.add(@as(c_int, @intCast(n_kv)));
    try a.add(@as(c_int, @intCast(d))); try a.add(@as(c_int, @intCast(pos0))); try a.add(@as(c_int, @intCast(total_slots)));
    try a.add(sm_scale); try a.add(@as(c_int, @intCast(window))); try a.add(@as(c_int, @intCast(splits)));
    try a.add(@as(u64, 0));
    const q_blocks = cdiv(n_q, attn_warps);
    try l.go(l.muse_glimmer.causal_attn, dim(q_blocks, rows, splits), dim(attn_warps * 32, 1, 1), 0, s, &a);
    if (splits > 1) {
        var b: Args = .{};
        try b.add(part_ml); try b.add(part_acc); try b.add(out);
        try b.add(@as(c_int, @intCast(rows))); try b.add(@as(c_int, @intCast(n_q))); try b.add(@as(c_int, @intCast(d)));
        try b.add(@as(c_int, @intCast(splits)));
        try l.go(l.muse_glimmer.causal_attn_reduce, dim(q_blocks, rows, 1), dim(attn_warps * 32, 1, 1), 0, s, &b);
    }
}

pub fn causalAttnPos(
    l: *const Launcher, q_in: u64, k_cache: u64, v_cache: u64, k_stage: u64, v_stage: u64,
    out: u64, part_ml: u64, part_acc: u64, rows: usize, n_q: usize, n_kv: usize, d: usize,
    pos0: usize, total_slots: usize, sm_scale: f32, window: usize, splits: usize, pos0_dev: u64, s: S,
) Error!void {
    if (rows == 0 or n_q == 0 or n_kv == 0 or n_q % n_kv != 0 or d == 0 or d > 256) return invalid("mg_causal_attn");
    if (total_slots == 0 or splits == 0 or (pos0_dev == 0 and window == 0 and pos0 + rows > total_slots)) return invalid("mg_causal_attn slots");
    if (splits > 1 and (part_ml == 0 or part_acc == 0)) return invalid("mg_causal_attn splits");
    var a: Args = .{};
    try a.add(q_in); try a.add(k_cache); try a.add(v_cache);
    try a.add(k_stage); try a.add(v_stage);
    try a.add(out); try a.add(part_ml); try a.add(part_acc);
    try a.add(@as(c_int, @intCast(rows))); try a.add(@as(c_int, @intCast(n_q))); try a.add(@as(c_int, @intCast(n_kv)));
    try a.add(@as(c_int, @intCast(d))); try a.add(@as(c_int, @intCast(pos0))); try a.add(@as(c_int, @intCast(total_slots)));
    try a.add(sm_scale); try a.add(@as(c_int, @intCast(window))); try a.add(@as(c_int, @intCast(splits)));
    try a.add(pos0_dev);
    const q_blocks = cdiv(n_q, attn_warps);
    try l.go(l.muse_glimmer.causal_attn, dim(q_blocks, rows, splits), dim(attn_warps * 32, 1, 1), 0, s, &a);
    if (splits > 1) {
        var b: Args = .{};
        try b.add(part_ml); try b.add(part_acc); try b.add(out);
        try b.add(@as(c_int, @intCast(rows))); try b.add(@as(c_int, @intCast(n_q))); try b.add(@as(c_int, @intCast(d)));
        try b.add(@as(c_int, @intCast(splits)));
        try l.go(l.muse_glimmer.causal_attn_reduce, dim(q_blocks, rows, 1), dim(attn_warps * 32, 1, 1), 0, s, &b);
    }
}

/// i8_wht KV write (full-attention layers): fused QKV norm+rope, K/V WHT-128 + symmetric INT8
/// with per-position f32 scales, Q written WHT-rotated as f32. window must be 0, d must be 128.
pub fn qkNormRopePosI8(
    l: *const Launcher, q_in: u64, q_kind: c_int, k_in: u64, k_kind: c_int, v_in: u64, v_kind: c_int,
    q_out: u64, k_cache: u64, v_cache: u64, kscale: u64, vscale: u64,
    rows: usize, n_q: usize, n_kv: usize, d: usize, pos0: usize, total_slots: usize,
    eps: f32, theta: f32, pos0_dev: u64, s: S,
) Error!void {
    if (l.muse_glimmer.qk_norm_rope_i8 == null) return invalid("mg_qk_norm_rope_i8: kernel not loaded");
    if (rows == 0 or n_q == 0 or n_kv == 0 or d != 128 or total_slots == 0) return invalid("mg_qk_norm_rope_i8 args");
    if (pos0_dev == 0 and pos0 + rows > total_slots) return invalid("mg_qk_norm_rope_i8 slots");
    var a: Args = .{};
    try a.add(q_in); try a.add(k_in); try a.add(v_in);
    try a.add(q_out); try a.add(k_cache); try a.add(v_cache);
    try a.add(kscale); try a.add(vscale);
    try a.add(@as(c_int, @intCast(rows))); try a.add(@as(c_int, @intCast(n_q))); try a.add(@as(c_int, @intCast(n_kv)));
    try a.add(@as(c_int, @intCast(d))); try a.add(@as(c_int, @intCast(pos0))); try a.add(@as(c_int, @intCast(total_slots)));
    try a.add(eps); try a.add(theta);
    try a.add(@as(c_int, 0));  // window: i8_wht is full-attention layers only
    try a.add(q_kind); try a.add(k_kind); try a.add(v_kind);
    try a.add(pos0_dev);
    try l.go(l.muse_glimmer.qk_norm_rope_i8.?, dim(n_q + n_kv, rows, 1), dim(d, 1, 1), 0, s, &a);
}

/// i8_wht causal attention (full-attention layers): dequantized K/V, PV in WHT space, inverse
/// WHT on the output row; with splits > 1 the i8 reduce kernel merges and inverse-WHTs.
pub fn causalAttnPosI8(
    l: *const Launcher, q_in: u64, k_cache: u64, v_cache: u64, kscale: u64, vscale: u64,
    out: u64, part_ml: u64, part_acc: u64, rows: usize, n_q: usize, n_kv: usize, d: usize,
    pos0: usize, total_slots: usize, sm_scale: f32, splits: usize, pos0_dev: u64, s: S,
) Error!void {
    if (l.muse_glimmer.causal_attn_i8 == null or l.muse_glimmer.causal_attn_reduce_i8 == null) return invalid("mg_causal_attn_i8: kernel not loaded");
    if (rows == 0 or n_q == 0 or n_kv == 0 or n_q % n_kv != 0 or d != 128 or splits == 0) return invalid("mg_causal_attn_i8 args");
    if (total_slots == 0 or (pos0_dev == 0 and pos0 + rows > total_slots)) return invalid("mg_causal_attn_i8 slots");
    if (splits > 1 and (part_ml == 0 or part_acc == 0)) return invalid("mg_causal_attn_i8 splits");
    var a: Args = .{};
    try a.add(q_in); try a.add(k_cache); try a.add(v_cache);
    try a.add(kscale); try a.add(vscale);
    try a.add(out); try a.add(part_ml); try a.add(part_acc);
    try a.add(@as(c_int, @intCast(rows))); try a.add(@as(c_int, @intCast(n_q))); try a.add(@as(c_int, @intCast(n_kv)));
    try a.add(@as(c_int, @intCast(d))); try a.add(@as(c_int, @intCast(pos0))); try a.add(@as(c_int, @intCast(total_slots)));
    try a.add(sm_scale); try a.add(@as(c_int, @intCast(splits)));
    try a.add(pos0_dev);
    const q_blocks = cdiv(n_q, attn_warps);
    try l.go(l.muse_glimmer.causal_attn_i8.?, dim(q_blocks, rows, splits), dim(attn_warps * 32, 1, 1), 0, s, &a);
    if (splits > 1) {
        var b: Args = .{};
        try b.add(part_ml); try b.add(part_acc); try b.add(out);
        try b.add(@as(c_int, @intCast(rows))); try b.add(@as(c_int, @intCast(n_q))); try b.add(@as(c_int, @intCast(d)));
        try b.add(@as(c_int, @intCast(splits)));
        try l.go(l.muse_glimmer.causal_attn_reduce_i8.?, dim(q_blocks, rows, 1), dim(attn_warps * 32, 1, 1), 0, s, &b);
    }
}

pub fn causalAttnWmma12(
    l: *const Launcher,
    q_in: u64,
    k_cache: u64,
    v_cache: u64,
    k_stage: u64,
    v_stage: u64,
    out: u64,
    rows: usize,
    n_q: usize,
    n_kv: usize,
    d: usize,
    pos0: usize,
    total_slots: usize,
    sm_scale: f32,
    window: usize,
    s: S,
) Error!void {
    if (!l.dense.wmma12) return invalid("mg_causal_attn_wmma12 arch");
    if (rows == 0 or n_kv == 0 or n_q != n_kv * 16 or d != 128) return invalid("mg_causal_attn_wmma12 shape");
    if (total_slots == 0 or (window == 0 and pos0 + rows > total_slots)) return invalid("mg_causal_attn_wmma12 slots");
    var a: Args = .{};
    try a.add(q_in); try a.add(k_cache); try a.add(v_cache);
    try a.add(k_stage); try a.add(v_stage); try a.add(out);
    try a.add(@as(c_int, @intCast(rows))); try a.add(@as(c_int, @intCast(n_q))); try a.add(@as(c_int, @intCast(n_kv)));
    try a.add(@as(c_int, @intCast(d))); try a.add(@as(c_int, @intCast(pos0))); try a.add(@as(c_int, @intCast(total_slots)));
    try a.add(sm_scale); try a.add(@as(c_int, @intCast(window)));
    const q_blks = cdiv(rows, prefill_wmma_rows_per_block);
    try l.go(l.muse_glimmer.causal_attn_wmma12, dim(n_kv, q_blks, 1), dim(256, 1, 1), 0, s, &a);
}

pub fn causalAttnWmma12Split(
    l: *const Launcher, q_in: u64, k_cache: u64, v_cache: u64, k_stage: u64, v_stage: u64,
    out: u64, part_ml: u64, part_acc: u64, rows: usize, n_q: usize, n_kv: usize, d: usize,
    pos0: usize, total_slots: usize, sm_scale: f32, window: usize, splits: usize, pos0_dev: u64, tree: u64, s: S,
) Error!void {
    if (!l.dense.wmma12) return invalid("mg_causal_attn_wmma12_split arch");
    if (rows == 0 or n_kv == 0 or n_q != n_kv * 16 or d != 128 or splits == 0) return invalid("mg_causal_attn_wmma12_split shape");
    if (total_slots == 0 or (pos0_dev == 0 and window == 0 and pos0 + rows > total_slots)) return invalid("mg_causal_attn_wmma12_split slots");
    if (splits > 1 and (part_ml == 0 or part_acc == 0)) return invalid("mg_causal_attn_wmma12_split splits");
    var a: Args = .{};
    try a.add(q_in); try a.add(k_cache); try a.add(v_cache);
    try a.add(k_stage); try a.add(v_stage);
    try a.add(out); try a.add(part_ml); try a.add(part_acc);
    try a.add(@as(c_int, @intCast(rows))); try a.add(@as(c_int, @intCast(n_q))); try a.add(@as(c_int, @intCast(n_kv)));
    try a.add(@as(c_int, @intCast(d))); try a.add(@as(c_int, @intCast(pos0))); try a.add(@as(c_int, @intCast(total_slots)));
    try a.add(sm_scale); try a.add(@as(c_int, @intCast(window))); try a.add(@as(c_int, @intCast(splits)));
    try a.add(pos0_dev); try a.add(tree);
    const q_blks = cdiv(rows, prefill_wmma_rows_per_block);
    try l.go(l.muse_glimmer.causal_attn_wmma12_split, dim(n_kv, q_blks, splits), dim(256, 1, 1), 0, s, &a);
    if (splits > 1) {
        var b: Args = .{};
        try b.add(part_ml); try b.add(part_acc); try b.add(out);
        try b.add(@as(c_int, @intCast(rows))); try b.add(@as(c_int, @intCast(n_q))); try b.add(@as(c_int, @intCast(d)));
        try b.add(@as(c_int, @intCast(splits)));
        const q_blocks = cdiv(n_q, attn_warps);
        try l.go(l.muse_glimmer.causal_attn_reduce, dim(q_blocks, rows, 1), dim(attn_warps * 32, 1, 1), 0, s, &b);
    }
}

pub const TreePath = extern struct {
    len: c_int,
    rows: [16]c_int,
};
comptime { std.debug.assert(@sizeOf(TreePath) == 68); }

pub fn treeKvKeep(l: *const Launcher, k_cache: u64, v_cache: u64, n_kv: usize, d: usize, total_slots: usize, window: usize, pos0: usize, path: TreePath, s: S) Error!void {
    if (n_kv == 0 or d == 0 or d > 256 or total_slots == 0 or path.len <= 1) return;
    var a: Args = .{};
    try a.add(k_cache); try a.add(v_cache);
    try a.add(@as(c_int, @intCast(n_kv))); try a.add(@as(c_int, @intCast(d)));
    try a.add(@as(c_int, @intCast(total_slots))); try a.add(@as(c_int, @intCast(window)));
    try a.add(@as(c_int, @intCast(pos0))); try a.add(path);
    try l.go(l.muse_glimmer.tree_kv_keep, dim(n_kv, 1, 1), dim(d, 1, 1), 0, s, &a);
}
pub fn mulSigmoid(l: *const Launcher, att: u64, gate: u64, gate_kind: c_int, out: u64, count: usize, s: S) Error!void {
    if (count == 0) return invalid("mg_mul_sigmoid");
    var a: Args = .{};
    try a.add(att); try a.add(gate); try a.add(out); try a.add(@as(c_longlong, @intCast(count))); try a.add(gate_kind);
    const work = if (gate_kind == 2 and (count & 3) == 0) (count >> 2) else count;
    try l.go(l.muse_glimmer.mul_sigmoid, dim(cdiv(work, 256), 1, 1), dim(256, 1, 1), 0, s, &a);
}

pub fn swiglu(l: *const Launcher, gate: u64, gate_kind: c_int, up: u64, up_kind: c_int, out: u64, count: usize, s: S) Error!void {
    if (count == 0) return invalid("mg_swiglu");
    var a: Args = .{};
    try a.add(gate); try a.add(up); try a.add(out); try a.add(@as(c_longlong, @intCast(count))); try a.add(gate_kind); try a.add(up_kind);
    const work = if (gate_kind == 2 and up_kind == 2 and (count & 3) == 0) (count >> 2) else count;
    try l.go(l.muse_glimmer.swiglu, dim(cdiv(work, 256), 1, 1), dim(256, 1, 1), 0, s, &a);
}

pub fn softcapSlice(l: *const Launcher, in_ptr: u64, in_kind: c_int, out_ptr: u64, rows: usize, in_stride: usize, vocab: usize, out_mult: f32, softcap: f32, s: S) Error!void {
    if (rows == 0 or vocab == 0 or in_stride < vocab) return invalid("mg_softcap_slice");
    const total = rows * vocab;
    var a: Args = .{};
    try a.add(in_ptr); try a.add(out_ptr);
    try a.add(@as(c_int, @intCast(rows))); try a.add(@as(c_int, @intCast(in_stride))); try a.add(@as(c_int, @intCast(vocab)));
    try a.add(out_mult); try a.add(softcap); try a.add(in_kind);
    try l.go(l.muse_glimmer.softcap_slice, dim(cdiv(total, 256), 1, 1), dim(256, 1, 1), 0, s, &a);
}

pub fn argmax(l: *const Launcher, logits: u64, out: u64, rows: usize, vocab: usize, s: S) Error!void {
    if (rows == 0 or vocab == 0) return invalid("mg_argmax");
    var a: Args = .{};
    try a.add(logits); try a.add(out);
    try a.add(@as(c_int, @intCast(rows))); try a.add(@as(c_int, @intCast(vocab)));
    try l.go(l.muse_glimmer.argmax, dim(rows, 1, 1), dim(256, 1, 1), 0, s, &a);
}

pub fn argmaxParts(
    l: *const Launcher,
    logits: u64,
    part_v: u64,
    part_i: u64,
    out: u64,
    rows: usize,
    vocab: usize,
    parts: usize,
    s: S,
) Error!void {
    if (rows == 0 or vocab == 0 or parts == 0) return invalid("mg_argmax_part");
    if (parts == 1 or part_v == 0 or part_i == 0) return argmax(l, logits, out, rows, vocab, s);
    const per = cdiv(cdiv(vocab, parts), 4) * 4;
    const used_parts = cdiv(vocab, per);
    var a: Args = .{};
    try a.add(logits); try a.add(part_v); try a.add(part_i);
    try a.add(@as(c_int, @intCast(rows))); try a.add(@as(c_int, @intCast(vocab))); try a.add(@as(c_int, @intCast(per)));
    try l.go(l.muse_glimmer.argmax_part, dim(used_parts, rows, 1), dim(256, 1, 1), 0, s, &a);
    var b: Args = .{};
    try b.add(part_v); try b.add(part_i); try b.add(out);
    try b.add(@as(c_int, @intCast(rows))); try b.add(@as(c_int, @intCast(used_parts))); try b.add(@as(c_int, @intCast(vocab)));
    try l.go(l.muse_glimmer.argmax_join, dim(rows, 1, 1), dim(256, 1, 1), 0, s, &b);
}

pub fn tapRingRow(
    l: *const Launcher,
    res: u64,
    ring: u64,
    rows: usize,
    hidden: usize,
    n_taps: usize,
    slot: usize,
    pos0: usize,
    ring_rows: usize,
    s: S,
) Error!void {
    if (rows == 0) return;
    if (hidden == 0 or n_taps == 0 or slot >= n_taps or ring_rows == 0) return invalid("mg_tap_ring_row");
    var a: Args = .{};
    try a.add(res); try a.add(ring);
    try a.add(@as(c_int, @intCast(rows))); try a.add(@as(c_int, @intCast(hidden)));
    try a.add(@as(c_int, @intCast(n_taps))); try a.add(@as(c_int, @intCast(slot)));
    try a.add(@as(c_int, @intCast(pos0))); try a.add(@as(c_int, @intCast(ring_rows)));
    try a.add(@as(u64, 0));
    try l.go(l.muse_glimmer.tap_ring_row, dim(rows, 1, 1), dim(256, 1, 1), 0, s, &a);
}

pub fn tapRingRowPos(
    l: *const Launcher, res: u64, ring: u64, rows: usize, hidden: usize,
    n_taps: usize, slot: usize, pos0: usize, ring_rows: usize, pos0_dev: u64, s: S,
) Error!void {
    if (rows == 0) return;
    if (hidden == 0 or n_taps == 0 or slot >= n_taps or ring_rows == 0) return invalid("mg_tap_ring_row");
    var a: Args = .{};
    try a.add(res); try a.add(ring);
    try a.add(@as(c_int, @intCast(rows))); try a.add(@as(c_int, @intCast(hidden)));
    try a.add(@as(c_int, @intCast(n_taps))); try a.add(@as(c_int, @intCast(slot)));
    try a.add(@as(c_int, @intCast(pos0))); try a.add(@as(c_int, @intCast(ring_rows)));
    try a.add(pos0_dev);
    try l.go(l.muse_glimmer.tap_ring_row, dim(rows, 1, 1), dim(256, 1, 1), 0, s, &a);
}

test "parseWmmaAttn and wmmaVerifySplits bucket contracts" {
    try std.testing.expect(!parseWmmaAttn(null));
    try std.testing.expect(!parseWmmaAttn("0"));
    try std.testing.expect(parseWmmaAttn("1"));
    try std.testing.expect(parseWmmaAttn("on"));
    try std.testing.expectEqual(@as(usize, 8), wmmaVerifySplits(64));
    try std.testing.expectEqual(@as(usize, 8), wmmaVerifySplits(4096));
    try std.testing.expectEqual(@as(usize, 16), wmmaVerifySplits(4097));
    try std.testing.expectEqual(@as(usize, 16), wmmaVerifySplits(16384));
    try std.testing.expectEqual(@as(usize, 32), wmmaVerifySplits(16385));
}
