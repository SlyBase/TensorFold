//! The DFlash2 drafter's launches: tap gathers, its key ring, the dynamic conv and block attention (draft/draft.hip).

const std = @import("std");
const Launcher = @import("../launches.zig").Launcher;
const kernels = @import("../kernels.zig");
const exl3 = @import("exl3.zig");
const Module = @import("../module.zig").Module;
const Function = @import("../module.zig").Function;
const util = @import("util.zig");
const S = util.S;
const Args = util.Args;
const Error = util.Error;
const dim = util.dim;
const cdiv = util.cdiv;
const invalid = util.invalid;
const gfx12_arch = std.mem.eql(u8, kernels.arch, "gfx1200") or std.mem.eql(u8, kernels.arch, "gfx1201");

/// The drafter's head width, keys a partial scores, partials a row (2048 window + block), and queries a partial block.
pub const head = 128;
pub const chunk = 256;
pub const chunks = 9;
pub const q_tile = 16;
/// Max hidden width supported by `tf_draft_dyn_conv_rms` (LDS row buffer).
pub const dyn_conv_rms_max_d = 2048;
/// Query heads per KV head handled by the fused WMMA12 kernels (draft_fused.hpp kGqa=4 or 8).
pub const wmma_gqa = 8;
/// Back-compat alias for the Qwen4 fused WMMA12 GQA ratio.
pub const head_group = wmma_gqa;

pub const AttnKernel = enum { scalar, wmma12_gqa4, wmma12_gqa8 };

pub fn wmmaGqaSupported(gqa: usize) bool {
    return gqa == 4 or gqa == 8;
}

pub fn selectAttnKernel(at: Attention, kind: c_int, gfx12: bool, fuse: bool, flags_on: bool, aligned: bool, mask_ok: bool) AttnKernel {
    if (!gfx12 or !fuse or (kind != 1 and kind != 2) or !flags_on or !aligned or !mask_ok) return .scalar;
    if (at.rows * at.kv_heads > exl3.Fns.flags_cap) return .scalar;
    const gqa = at.heads / at.kv_heads;
    return switch (gqa) {
        4 => .wmma12_gqa4,
        8 => .wmma12_gqa8,
        else => .scalar,
    };
}
/// The most rows a gather takes by value, and the most block rows a mask's bits reach.
pub const most_rows = 64;
pub const mask_rows = 32;

/// draft.hip's DraftRows: rows of a window by value (n 0: in order).
pub const Rows = extern struct { n: c_int = 0, rows: [most_rows]c_int = @splat(0) };

/// draft.hip's DraftSegment: a stream's drafter ring, its context's first position and the block's first position.
pub const Segment = extern struct { ring: u64, begin: i64, position: i64 };

/// draft.hip's DraftPass: an absorb pass's streams, stream s owning rows row0[s] .. row0[s + 1].
pub const Pass = extern struct {
    count: c_int = 0,
    row0: [pass_most + 1]c_int = @splat(0),
    a: [pass_most]u64 = @splat(0),
    b: [pass_most]u64 = @splat(0),
    start: [pass_most]i64 = @splat(0),
    ring: [pass_most]c_int = @splat(0),

    /// Stream `s`'s `n` rows after those before it: `a` and `b` its rings, `start` its first row or position.
    pub fn add(p: *Pass, a: u64, b: u64, start: u64, ring: usize, n: usize) void {
        const i: usize = @intCast(p.count);
        p.a[i] = a;
        p.b[i] = b;
        p.start[i] = @intCast(start);
        p.ring[i] = @intCast(ring);
        p.row0[i + 1] = p.row0[i] + @as(c_int, @intCast(n));
        p.count += 1;
    }

    pub fn rows(p: Pass) usize {
        return @intCast(p.row0[@intCast(p.count)]);
    }
};
/// The most streams a pass launch takes.
pub const pass_most = 16;

/// The fp32 partials of `rows` rows of `heads` heads: max and sum `chunks` a head, then the unnormalized outputs.
pub const Partials = struct {
    m: u64,
    l: u64,
    o: u64,

    pub fn bytes(rows: usize, heads: usize) usize {
        return rows * heads * chunks * (2 + head) * 4;
    }

    /// The three arrays packed in one buffer of `bytes(rows, heads)`.
    pub fn at(base: u64, rows: usize, heads: usize) Partials {
        const n = rows * heads * chunks * 4;
        return .{ .m = base, .l = base + n, .o = base + 2 * n };
    }
};

pub const Fns = struct {
    gather: Function,
    ring_put: Function,
    dyn_conv: Function,
    mask_rows: Function,
    attn_partial: Function,
    attn_merge: Function,
    absorb_kv: Function,
    qk_rope: Function,
    dyn_conv_rms: Function,
    attn_wmma12: [2]Function,
    attn_wmma12_gqa4: [2]Function,
    gather_pass: Function,
    ring_put_pass: Function,
    absorb_kv_pass: Function,
    attn_wmma12_rope: Function,
    attn_wmma12_rope_gqa4: Function,

    pub fn load(m: Module) Error!Fns {
        return .{
            .gather = try m.function("tf_draft_gather"),
            .ring_put = try m.function("tf_draft_ring_put"),
            .dyn_conv = try m.function("tf_draft_dyn_conv"),
            .mask_rows = try m.function("tf_draft_mask_rows"),
            .attn_partial = try m.function("tf_draft_attn_partial"),
            .attn_merge = try m.function("tf_draft_attn_merge"),
            .absorb_kv = try m.function("tf_draft_absorb_kv"),
            .qk_rope = try m.function("tf_draft_qk_rope"),
            .dyn_conv_rms = try m.function("tf_draft_dyn_conv_rms"),
            .attn_wmma12 = .{ try m.function("tf_draft_attn_wmma12_f16"), try m.function("tf_draft_attn_wmma12_bf16") },
            .attn_wmma12_gqa4 = .{ try m.function("tf_draft_attn_wmma12_gqa4_f16"), try m.function("tf_draft_attn_wmma12_gqa4_bf16") },
            .gather_pass = try m.function("tf_draft_gather_pass"),
            .ring_put_pass = try m.function("tf_draft_ring_put_pass"),
            .absorb_kv_pass = try m.function("tf_draft_absorb_kv_pass"),
            .attn_wmma12_rope = try m.function("tf_draft_attn_wmma12_rope_bf16"),
            .attn_wmma12_rope_gqa4 = try m.function("tf_draft_attn_wmma12_rope_gqa4_bf16"),
        };
    }
};

/// out rows i = ring rows (start + i) % ring_rows, or (start + rows[i]) % ring_rows; `words` 32-bit words a row.
pub fn gather(l: *const Launcher, ring: u64, ring_rows: usize, start: u64, rows: ?[]const u32, n: usize, words: usize, out: u64, s: S) Error!void {
    if (n == 0) return;
    if (ring_rows == 0 or words == 0 or start > std.math.maxInt(i64)) return invalid("draft gather");
    var picked: Rows = .{};
    if (rows) |rs| {
        if (rs.len != n or n > most_rows) return invalid("draft gather rows");
        picked.n = @intCast(n);
        for (rs, 0..) |r, i| picked.rows[i] = @intCast(r);
    }
    var a: Args = .{};
    try a.add(ring);
    try a.add(@as(c_int, @intCast(ring_rows)));
    try a.add(@as(c_longlong, @intCast(start)));
    try a.add(picked);
    try a.add(@as(c_int, @intCast(words)));
    try a.add(out);
    try l.go(l.draft.gather, dim(n, 1, 1), dim(256, 1, 1), 0, s, &a);
}

/// gather over a pass's streams in one launch: each stream's tap ring rows in order into its rows of `out`.
pub fn gatherPass(l: *const Launcher, p: Pass, words: usize, out: u64, s: S) Error!void {
    if (p.count == 0) return;
    if (words == 0) return invalid("draft gather pass");
    for (p.ring[0..@intCast(p.count)]) |r| if (r <= 0) return invalid("draft gather pass ring");
    var a: Args = .{};
    try a.add(p);
    try a.add(@as(c_int, @intCast(words)));
    try a.add(out);
    try l.go(l.draft.gather_pass, dim(p.rows(), 1, 1), dim(256, 1, 1), 0, s, &a);
}

/// ringPut over a pass's streams in one launch: each stream's rows into its own layer rings from its position.
pub fn ringPutPass(l: *const Launcher, keys: u64, values: u64, kind: c_int, p: Pass, width: usize, ring_rows: usize, s: S) Error!void {
    if (p.count == 0) return;
    for (0..@intCast(p.count)) |i| {
        const n: usize = @intCast(p.row0[i + 1] - p.row0[i]);
        if (!ringPutFits(n, width, @intCast(p.start[i]), ring_rows)) return invalid("draft ring put pass");
    }
    var a: Args = .{};
    try a.add(keys);
    try a.add(values);
    try a.add(kind);
    try a.add(p);
    try a.add(@as(c_int, @intCast(width)));
    try a.add(@as(c_int, @intCast(ring_rows)));
    try l.go(l.draft.ring_put_pass, dim(p.rows(), 1, 1), dim(256, 1, 1), 0, s, &a);
}

/// ringPut's shapes: no more rows than ring slots, a nonzero width, and a first position within i64.
pub fn ringPutFits(rows: usize, width: usize, pos0: u64, ring_rows: usize) bool {
    return ring_rows >= rows and width != 0 and pos0 <= std.math.maxInt(i64);
}

/// keys (fp32) and values (`kind`) of `rows` rows of `width` into a layer's rings at slots (pos0 + i) % ring_rows.
pub fn ringPut(l: *const Launcher, keys: u64, values: u64, kind: c_int, k_ring: u64, v_ring: u64, rows: usize, width: usize, pos0: u64, ring_rows: usize, s: S) Error!void {
    if (rows == 0) return;
    if (!ringPutFits(rows, width, pos0, ring_rows)) return invalid("draft ring put");
    var a: Args = .{};
    try a.add(keys);
    try a.add(values);
    try a.add(kind);
    try a.add(k_ring);
    try a.add(v_ring);
    try a.add(@as(c_int, @intCast(width)));
    try a.add(@as(c_longlong, @intCast(pos0)));
    try a.add(@as(c_int, @intCast(ring_rows)));
    try l.go(l.draft.ring_put, dim(rows, 1, 1), dim(256, 1, 1), 0, s, &a);
}

/// dynConv's shapes: a width in whole groups, branch 0 or 1, and blocks of at least one row.
pub fn dynConvFits(d: usize, group: usize, branch: usize, block_rows: usize) bool {
    return group != 0 and d % group == 0 and branch <= 1 and block_rows != 0;
}

/// The dynamic conv's `branch` over `rows` rows of width `d`, rows grouped by `block_rows` a stream; `res` 0: none.
pub fn dynConv(l: *const Launcher, x: u64, dyn: u64, base: u64, res: u64, out: u64, kind: c_int, rows: usize, d: usize, group: usize, branch: usize, block_rows: usize, s: S) Error!void {
    if (rows == 0) return;
    if (!dynConvFits(d, group, branch, block_rows)) return invalid("draft dyn conv");
    var a: Args = .{};
    try a.add(x);
    try a.add(dyn);
    try a.add(base);
    try a.add(res);
    try a.add(out);
    try a.add(kind);
    try a.add(@as(c_int, @intCast(d)));
    try a.add(@as(c_int, @intCast(group)));
    try a.add(@as(c_int, @intCast(branch)));
    try a.add(@as(c_int, @intCast(block_rows)));
    try l.go(l.draft.dyn_conv, dim(rows, cdiv(d, 256), 1), dim(256, 1, 1), 0, s, &a);
}

/// maskRows' shapes: blocks of at least two rows, and a nonzero width.
pub fn maskRowsFits(d: usize, block_rows: usize) bool {
    return block_rows >= 2 and d != 0;
}

/// Each of `streams` streams' block rows but its first, packed: (streams * (block_rows - 1), d) 16-bit values.
pub fn maskRows(l: *const Launcher, x: u64, out: u64, streams: usize, d: usize, block_rows: usize, s: S) Error!void {
    if (streams == 0) return;
    if (!maskRowsFits(d, block_rows)) return invalid("draft mask rows");
    var a: Args = .{};
    try a.add(x);
    try a.add(out);
    try a.add(@as(c_int, @intCast(d)));
    try a.add(@as(c_int, @intCast(block_rows)));
    try l.go(l.draft.mask_rows, dim(streams * (block_rows - 1), 1, 1), dim(256, 1, 1), 0, s, &a);
}

/// The block attention's shape: rows grouped by `block_rows` a stream, GQA heads, a ring of `ring_rows`, `window`.
pub const Attention = struct {
    rows: usize,
    block_rows: usize,
    heads: usize,
    kv_heads: usize,
    ring_rows: usize,
    window: usize,
    layer: usize,

    /// Whether the kernels take the shape: rows in whole blocks, GQA heads, keys within the partials, mask bits.
    pub fn check(at: Attention, masked: bool) bool {
        if (at.rows == 0 or at.block_rows == 0 or at.rows % at.block_rows != 0 or at.window == 0) return false;
        if (at.heads == 0 or at.kv_heads == 0 or at.heads % at.kv_heads != 0 or at.ring_rows < at.window) return false;
        if (masked and at.block_rows > mask_rows) return false;
        return at.window - 1 + at.block_rows <= chunk * chunks;
    }
};

/// absorbKv over a pass's streams and `layers` layers in one launch: `kv` rows each layer's keys then values.
pub fn absorbKvPass(l: *const Launcher, kv: u64, k_norms: u64, pos: u64, kind: c_int, p: Pass, layers: usize, ring_layer: usize, kv_heads: usize, ring_rows: usize, theta: f32, eps: f32, s: S) Error!void {
    if (p.count == 0) return;
    if (kv_heads == 0 or layers == 0) return invalid("draft absorb kv pass");
    for (0..@intCast(p.count)) |i| {
        const n: usize = @intCast(p.row0[i + 1] - p.row0[i]);
        if (!ringPutFits(n, kv_heads * head, @intCast(p.start[i]), ring_rows)) return invalid("draft absorb kv pass");
    }
    var a: Args = .{};
    try a.add(kv);
    try a.add(k_norms);
    try a.add(pos);
    try a.add(kind);
    try a.add(p);
    try a.add(@as(c_int, @intCast(kv_heads)));
    try a.add(@as(c_int, @intCast(ring_rows)));
    try a.add(@as(c_longlong, @intCast(ring_layer)));
    try a.add(theta);
    try a.add(eps);
    try l.go(l.draft.absorb_kv_pass, dim(kv_heads, p.rows(), layers), dim(32, 1, 1), 0, s, &a);
}

/// Fused absorb K RMSNorm+RoPE + ringPut(K, V) directly into RK, RV (head=128, rotary=128).
pub fn absorbKv(l: *const Launcher, keys: u64, values: u64, k_norm: u64, pos: u64, kind: c_int, k_ring: u64, v_ring: u64, rows: usize, kv_heads: usize, pos0: u64, ring_rows: usize, theta: f32, eps: f32, s: S) Error!void {
    if (rows == 0) return;
    if (!ringPutFits(rows, kv_heads * head, pos0, ring_rows) or kv_heads == 0) return invalid("draft absorb kv");
    var a: Args = .{};
    try a.add(keys);
    try a.add(values);
    try a.add(k_norm);
    try a.add(pos);
    try a.add(kind);
    try a.add(k_ring);
    try a.add(v_ring);
    try a.add(@as(c_int, @intCast(kv_heads)));
    try a.add(@as(c_longlong, @intCast(pos0)));
    try a.add(@as(c_int, @intCast(ring_rows)));
    try a.add(theta);
    try a.add(eps);
    try l.go(l.draft.absorb_kv, dim(kv_heads, rows, 1), dim(32, 1, 1), 0, s, &a);
}

/// Fused Q + K RMSNorm+RoPE into fp32 q32/k32 in one launch (head=128, rotary=128).
pub fn qkRope(l: *const Launcher, q: u64, k: u64, q_norm: u64, k_norm: u64, pos: u64, kind: c_int, q32: u64, k32: u64, rows: usize, heads: usize, kv_heads: usize, theta: f32, eps: f32, s: S) Error!void {
    if (rows == 0) return;
    if (heads == 0 or kv_heads == 0) return invalid("draft qk rope");
    var a: Args = .{};
    try a.add(q);
    try a.add(k);
    try a.add(q_norm);
    try a.add(k_norm);
    try a.add(pos);
    try a.add(kind);
    try a.add(q32);
    try a.add(k32);
    try a.add(@as(c_int, @intCast(heads)));
    try a.add(@as(c_int, @intCast(kv_heads)));
    try a.add(theta);
    try a.add(eps);
    try l.go(l.draft.qk_rope, dim(heads + kv_heads, rows, 1), dim(32, 1, 1), 0, s, &a);
}

/// Fused dynConv(+res) -> h_out + RMSNorm -> x_out (`skip_first` packs non-first rows of each block into x_out).
pub fn dynConvRms(l: *const Launcher, x: u64, dyn: u64, base: u64, res: u64, norm_w: u64, h_out: u64, x_out: u64, kind: c_int, rows: usize, d: usize, group: usize, branch: usize, block_rows: usize, skip_first: bool, eps: f32, s: S) Error!void {
    if (rows == 0) return;
    if (!dynConvFits(d, group, branch, block_rows) or d == 0 or d > dyn_conv_rms_max_d or (skip_first and block_rows < 2))
        return invalid("draft dyn conv rms");
    var a: Args = .{};
    try a.add(x);
    try a.add(dyn);
    try a.add(base);
    try a.add(res);
    try a.add(norm_w);
    try a.add(h_out);
    try a.add(x_out);
    try a.add(kind);
    try a.add(@as(c_int, @intCast(d)));
    try a.add(@as(c_int, @intCast(group)));
    try a.add(@as(c_int, @intCast(branch)));
    try a.add(@as(c_int, @intCast(block_rows)));
    try a.add(@as(c_int, if (skip_first) 1 else 0));
    try a.add(eps);
    try l.go(l.draft.dyn_conv_rms, dim(rows, 1, 1), dim(256, 1, 1), 0, s, &a);
}

/// qkRope then attention in one gfx12 launch over bf16 q and k rows; false, nothing launched, where it does not fit.
pub fn attentionRope(l: *const Launcher, q: u64, k: u64, vb: u64, norms: [2]u64, pos: u64, theta: f32, eps: f32, mask: u64, segments: u64, at: Attention, p: Partials, out: u64, s: S) Error!bool {
    if (!at.check(mask != 0)) return invalid("draft attention");
    const pick = selectAttnKernel(at, 2, gfx12_arch, l.fuse, l.exl3.flags != 0, ((q | k | vb | p.o | out) & 15) == 0, at.block_rows <= mask_rows);
    if (pick == .scalar) return false;
    var wa: Args = .{};
    inline for (.{ q, k, vb, mask, segments }) |v| try wa.add(v);
    inline for (.{ at.block_rows, at.heads, at.kv_heads, at.ring_rows, at.window, at.layer }) |v| try wa.add(@as(c_int, @intCast(v)));
    try wa.add(@as(c_int, chunks));
    inline for (.{ p.m, p.l, p.o, l.exl3.flags, out, norms[0], norms[1], pos }) |v| try wa.add(v);
    try wa.add(theta);
    try wa.add(eps);
    const fn_h = if (pick == .wmma12_gqa4) l.draft.attn_wmma12_rope_gqa4 else l.draft.attn_wmma12_rope;
    try l.go(fn_h, dim(at.kv_heads, at.rows, chunks), dim(256, 1, 1), 0, s, &wa);
    return true;
}

/// Partials of every row's ring window and block rows, then their merge into out (rows, heads, 128) of `kind`.
pub fn attention(l: *const Launcher, q: u64, kb: u64, vb: u64, mask: u64, segments: u64, kind: c_int, at: Attention, p: Partials, out: u64, s: S) Error!void {
    return attentionWith(.auto, l, q, kb, vb, mask, segments, kind, at, p, out, s);
}

pub fn attentionWith(kernel: enum { auto, scalar }, l: *const Launcher, q: u64, kb: u64, vb: u64, mask: u64, segments: u64, kind: c_int, at: Attention, p: Partials, out: u64, s: S) Error!void {
    if (!at.check(mask != 0)) return invalid("draft attention");
    const pick = if (kernel == .auto)
        selectAttnKernel(at, kind, gfx12_arch, l.fuse, l.exl3.flags != 0, ((q | kb | vb | p.o | out) & 15) == 0, at.block_rows <= mask_rows)
    else
        .scalar;
    if (pick != .scalar) {
        var wa: Args = .{};
        try wa.add(q);
        try wa.add(kb);
        try wa.add(vb);
        try wa.add(mask);
        try wa.add(segments);
        try wa.add(@as(c_int, @intCast(at.block_rows)));
        try wa.add(@as(c_int, @intCast(at.heads)));
        try wa.add(@as(c_int, @intCast(at.kv_heads)));
        try wa.add(@as(c_int, @intCast(at.ring_rows)));
        try wa.add(@as(c_int, @intCast(at.window)));
        try wa.add(@as(c_int, @intCast(at.layer)));
        try wa.add(@as(c_int, chunks));
        try wa.add(p.m);
        try wa.add(p.l);
        try wa.add(p.o);
        try wa.add(l.exl3.flags);
        try wa.add(out);
        const kidx: usize = if (kind == 2) 1 else 0;
        const fn_h = if (pick == .wmma12_gqa4) l.draft.attn_wmma12_gqa4[kidx] else l.draft.attn_wmma12[kidx];
        try l.go(fn_h, dim(at.kv_heads, at.rows, chunks), dim(256, 1, 1), 0, s, &wa);
        return;
    }
    var a: Args = .{};
    try a.add(q);
    try a.add(kb);
    try a.add(vb);
    try a.add(mask);
    try a.add(segments);
    try a.add(kind);
    try a.add(@as(c_int, @intCast(at.block_rows)));
    try a.add(@as(c_int, @intCast(at.heads)));
    try a.add(@as(c_int, @intCast(at.kv_heads)));
    try a.add(@as(c_int, @intCast(at.ring_rows)));
    try a.add(@as(c_int, @intCast(at.window)));
    try a.add(@as(c_int, @intCast(at.layer)));
    try a.add(p.m);
    try a.add(p.l);
    try a.add(p.o);
    const streams = at.rows / at.block_rows;
    const gqa = at.heads / at.kv_heads;
    const q_tiles = cdiv(at.block_rows * gqa, q_tile);
    try l.go(l.draft.attn_partial, dim(streams * q_tiles, at.kv_heads, chunks), dim(128, 1, 1), 0, s, &a);
    var b: Args = .{};
    try b.add(p.m);
    try b.add(p.l);
    try b.add(p.o);
    try b.add(@as(c_int, @intCast(at.heads)));
    try b.add(kind);
    try b.add(out);
    try l.go(l.draft.attn_merge, dim(at.rows, at.heads, 1), dim(32, 1, 1), 0, s, &b);
}

test "the ring put refuses more rows than ring slots, a zero width and a first position past i64" {
    const top: u64 = std.math.maxInt(i64);
    try std.testing.expect(ringPutFits(16, 1024, 0, 2048));
    try std.testing.expect(ringPutFits(2048, 1024, top, 2048));
    try std.testing.expect(ringPutFits(1, 1, 0, 1));
    try std.testing.expect(!ringPutFits(2049, 1024, 0, 2048));
    try std.testing.expect(!ringPutFits(2, 1, 0, 1));
    try std.testing.expect(!ringPutFits(16, 0, 0, 2048));
    try std.testing.expect(!ringPutFits(16, 1024, top + 1, 2048));
}

test "the dyn conv refuses a width off its group, a zero group, a branch past 1 and zero block rows" {
    for ([_]usize{ 0, 1 }) |branch| try std.testing.expect(dynConvFits(512, 16, branch, 8));
    try std.testing.expect(dynConvFits(512, 512, 0, 1));
    for ([_]usize{ 511, 513, 512 + 8 }) |d| try std.testing.expect(!dynConvFits(d, 16, 0, 8));
    try std.testing.expect(!dynConvFits(512, 0, 0, 8));
    for ([_]usize{ 2, 3 }) |branch| try std.testing.expect(!dynConvFits(512, 16, branch, 8));
    try std.testing.expect(!dynConvFits(512, 16, 0, 0));
}

test "the mask rows refuse a block under 2 rows and a zero width" {
    for ([_]usize{ 2, 8, mask_rows }) |block| try std.testing.expect(maskRowsFits(256, block));
    try std.testing.expect(maskRowsFits(1, 2));
    for ([_]usize{ 0, 1 }) |block| try std.testing.expect(!maskRowsFits(256, block));
    try std.testing.expect(!maskRowsFits(0, 8));
}

test "attention dispatches Muse gqa=4 block=16 and Qwen4 gqa=8 block=8 to WMMA12" {
    const muse_at: Attention = .{
        .rows = 16,
        .block_rows = 16,
        .heads = 32,
        .kv_heads = 8,
        .ring_rows = 2064,
        .window = 2048,
        .layer = 0,
    };
    try std.testing.expect(muse_at.check(false));
    try std.testing.expect(muse_at.check(true));
    try std.testing.expectEqual(@as(usize, 4), muse_at.heads / muse_at.kv_heads);
    try std.testing.expect(wmmaGqaSupported(4));
    try std.testing.expect(wmmaGqaSupported(8));
    try std.testing.expect(!wmmaGqaSupported(2));
    try std.testing.expectEqual(AttnKernel.wmma12_gqa4, selectAttnKernel(muse_at, 2, true, true, true, true, true));
    try std.testing.expectEqual(AttnKernel.wmma12_gqa4, selectAttnKernel(muse_at, 1, true, true, true, true, true));
    try std.testing.expectEqual(AttnKernel.scalar, selectAttnKernel(muse_at, 0, true, true, true, true, true));
    try std.testing.expectEqual(AttnKernel.scalar, selectAttnKernel(muse_at, 2, false, true, true, true, true));
    try std.testing.expectEqual(AttnKernel.scalar, selectAttnKernel(muse_at, 2, true, false, true, true, true));
    try std.testing.expectEqual(AttnKernel.scalar, selectAttnKernel(muse_at, 2, true, true, true, false, true));
    try std.testing.expectEqual(AttnKernel.scalar, selectAttnKernel(muse_at, 2, true, true, true, true, false));

    const qwen_at: Attention = .{
        .rows = 8,
        .block_rows = 8,
        .heads = 32,
        .kv_heads = 4,
        .ring_rows = 2056,
        .window = 2048,
        .layer = 0,
    };
    try std.testing.expect(qwen_at.check(true));
    try std.testing.expectEqual(AttnKernel.wmma12_gqa8, selectAttnKernel(qwen_at, 2, true, true, true, true, true));

    const other_at: Attention = .{
        .rows = 16,
        .block_rows = 16,
        .heads = 32,
        .kv_heads = 2,
        .ring_rows = 2064,
        .window = 2048,
        .layer = 0,
    };
    try std.testing.expectEqual(AttnKernel.scalar, selectAttnKernel(other_at, 2, true, true, true, true, true));
}
