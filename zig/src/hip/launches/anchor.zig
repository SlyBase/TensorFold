//! Deferred anchor GDN replay and rolling conv-ring launches (gdn_anchor.hpp, conv_ring.hpp).

const Launcher = @import("../launches.zig").Launcher;
const util = @import("util.zig");
const S = util.S;
const Args = util.Args;
const Error = util.Error;
const dim = util.dim;
const cdiv = util.cdiv;
const invalid = util.invalid;

/// decode/anchor.hpp AnchorSlot: per-(linear layer, slot) device addresses.
pub const AnchorSlot = extern struct {
    conv: u64 = 0,
    state: u64 = 0,
    samples: u64 = 0,
    prev_kept: u64 = 0,
    cur_kept: u64 = 0,
};

/// decode/anchor.hpp AnchorRound: device addresses of the round plan uploaded once per round.
pub const AnchorRound = extern struct {
    first: u64 = 0,
    count: u64 = 0,
    prev_n: u64 = 0,
    prev_idx: u64 = 0,
    layer_slots: u64 = 0,
};

/// decode/conv_ring.hpp ConvRingArgs: batched rolling conv-split + gate/beta into each slot cur_kept.
pub const ConvRingArgs = extern struct {
    x: u64 = 0,
    kind: c_int = 0,
    weight: u64 = 0,
    qn: u64 = 0,
    channels: c_int = 0,
    kernel: c_int = 0,
    kw: c_int = 0,
    vw: c_int = 0,
    qw: u64 = 0,
    kw_w: u64 = 0,
    eps: f32 = 0,
    norm: c_int = 0,
    ga: u64 = 0,
    gb: u64 = 0,
    a_log: u64 = 0,
    dt_bias: u64 = 0,
    heads: c_int = 0,
    li: c_int = 0,
    slots: c_int = 0,
    max_window: c_int = 0,
    round: AnchorRound = .{},
    x_in: u64 = 0,
    x_k: c_int = 0,
};

/// recurrence/gdn_conv_anchor.hpp GdnConvAnchorArgs: 1-launch conv-split + a/b + deferred anchor GDN (DK=128).
pub const GdnConvAnchorArgs = extern struct {
    x: u64 = 0,
    kind: c_int = 0,
    weight: u64 = 0,
    qw: u64 = 0,
    kw_w: u64 = 0,
    eps: f32 = 0,
    ga: u64 = 0,
    gb: u64 = 0,
    a_log: u64 = 0,
    dt_bias: u64 = 0,
    x_in: u64 = 0,
    x_k: c_int = 0,
    y: u64 = 0,
    flags: u64 = 0,
    round: AnchorRound = .{},
    li: c_int = 0,
    slots: c_int = 0,
    max_window: c_int = 0,
    channels: c_int = 0,
    kernel: c_int = 0,
    key_heads: c_int = 0,
    value_heads: c_int = 0,
    dv: c_int = 0,
};

comptime {
    if (@sizeOf(AnchorSlot) != 40) @compileError("AnchorSlot ABI mismatch");
    if (@sizeOf(AnchorRound) != 40) @compileError("AnchorRound ABI mismatch");
    if (@sizeOf(GdnConvAnchorArgs) != 184) @compileError("GdnConvAnchorArgs ABI mismatch");
}

pub fn validConvSplitRing(c: ConvRingArgs) bool {
    return (c.kind == 1 or c.kind == 2) and c.max_window >= 1 and c.channels >= 1 and
        c.kernel >= 1 and c.kernel <= 8 and c.slots >= 1 and c.slots <= 65535;
}

pub fn validPlanGdnAnchor(key_heads: usize, value_heads: usize, dv: usize, slots: usize, max_window: usize) bool {
    return dv > 0 and @rem(dv, 8) == 0 and key_heads >= 1 and value_heads > 0 and value_heads <= 65535 and
        @rem(value_heads, key_heads) == 0 and slots > 0 and slots <= 65535 and max_window > 0 and max_window <= 16;
}

pub fn validPlanGdnAnchorFlush(key_heads: usize, value_heads: usize, dv: usize, slots: usize, linear_layers: usize, max_window: usize) bool {
    return dv > 0 and @rem(dv, 8) == 0 and key_heads >= 1 and value_heads > 0 and value_heads <= 65535 and
        @rem(value_heads, key_heads) == 0 and slots > 0 and linear_layers > 0 and
        slots * linear_layers <= 65535 and max_window > 0 and max_window <= 16;
}

/// Batched rolling conv-split + gate/beta for one linear layer across `slots` active streams.
pub fn convSplitRing(l: *const Launcher, c: ConvRingArgs, s: S) Error!void {
    if (!validConvSplitRing(c)) {
        return invalid("conv split ring");
    }
    const conv_blocks = cdiv(@as(usize, @intCast(c.channels)), 128);
    const gate_blocks = if (c.ga != 0 and c.heads > 0) (if (c.x_in != 0) @as(usize, @intCast(c.heads)) else cdiv(@as(usize, @intCast(c.max_window * c.heads)), 128)) else 0;
    var a: Args = .{};
    try a.add(c);
    try l.go(l.dec.conv_split_ring, dim(conv_blocks + gate_blocks, @as(usize, @intCast(c.slots)), 1), dim(128, 1, 1), 0, s, &a);
}

/// Flush pending rolling conv tails across all `linear_layers` and `slots` in one launch.
pub fn convFlushRing(
    l: *const Launcher,
    round: AnchorRound,
    slots: usize,
    linear_layers: usize,
    channels: usize,
    kept: usize,
    max_window: usize,
    s: S,
) Error!void {
    if (slots == 0 or linear_layers == 0 or channels == 0 or kept == 0 or kept > 7) return invalid("conv flush ring");
    if (slots > 65535 or linear_layers > 65535) return invalid("conv flush ring grid");
    var a: Args = .{};
    try a.add(round);
    try a.add(@as(c_int, @intCast(slots)));
    try a.add(@as(c_int, @intCast(channels)));
    try a.add(@as(c_int, @intCast(kept)));
    try a.add(@as(c_int, @intCast(max_window)));
    try l.go(l.dec.conv_flush_ring, dim(cdiv(channels, 128), slots, linear_layers), dim(128, 1, 1), 0, s, &a);
}

/// Batched deferred-anchor GDN step for DK = 128 across `slots` active streams in one launch per layer.
pub fn planGdnAnchor(
    l: *const Launcher,
    q: u64,
    y: u64,
    round: AnchorRound,
    li: usize,
    slots: usize,
    key_heads: usize,
    value_heads: usize,
    dv: usize,
    max_window: usize,
    s: S,
) Error!void {
    if (!validPlanGdnAnchor(key_heads, value_heads, dv, slots, max_window)) {
        return invalid("planned gdn anchor");
    }
    var a: Args = .{};
    try a.add(q);
    try a.add(y);
    try a.add(round);
    try a.add(@as(c_int, @intCast(li)));
    try a.add(@as(c_int, @intCast(slots)));
    try a.add(@as(c_int, @intCast(key_heads)));
    try a.add(@as(c_int, @intCast(value_heads)));
    try a.add(@as(c_int, @intCast(dv)));
    try a.add(@as(c_int, @intCast(max_window)));
    try l.go(l.plan.gdn_anchor, dim(@divExact(dv, 8), value_heads, slots), dim(32, 8, 1), 0, s, &a);
}

/// Flush pending deferred-anchor GDN replay across all `linear_layers` and `slots` in one launch.
pub fn planGdnAnchorFlush(
    l: *const Launcher,
    round: AnchorRound,
    slots: usize,
    linear_layers: usize,
    key_heads: usize,
    value_heads: usize,
    dv: usize,
    max_window: usize,
    s: S,
) Error!void {
    if (!validPlanGdnAnchorFlush(key_heads, value_heads, dv, slots, linear_layers, max_window)) {
        return invalid("planned gdn anchor flush");
    }
    var a: Args = .{};
    try a.add(round);
    try a.add(@as(c_int, @intCast(slots)));
    try a.add(@as(c_int, @intCast(key_heads)));
    try a.add(@as(c_int, @intCast(value_heads)));
    try a.add(@as(c_int, @intCast(dv)));
    try a.add(@as(c_int, @intCast(max_window)));
    try l.go(l.plan.gdn_anchor_flush, dim(@divExact(dv, 8), value_heads, slots * linear_layers), dim(32, 8, 1), 0, s, &a);
}

/// 1-launch fused conv-split + optional FP16 a/b dot + deferred anchor GDN verify step (DK=128, M=1..16).
pub fn planGdnConvAnchor(l: *const Launcher, arg: GdnConvAnchorArgs, s: S) Error!void {
    if ((arg.kind != 1 and arg.kind != 2) or arg.flags == 0 or arg.dv <= 0 or @rem(arg.dv, 32) != 0)
        return invalid("planned gdn conv anchor");
    if (arg.key_heads < 1 or arg.value_heads <= 0 or arg.value_heads > 65535 or @rem(arg.value_heads, arg.key_heads) != 0)
        return invalid("planned gdn conv anchor");
    if (arg.slots <= 0 or arg.slots > 65535 or arg.max_window <= 0 or arg.max_window > 16 or arg.kernel < 1 or arg.kernel > 8)
        return invalid("planned gdn conv anchor");
    var a: Args = .{};
    try a.add(arg);
    const gx = @as(usize, @intCast(@divExact(arg.dv, 32)));
    const gy = @as(usize, @intCast(arg.value_heads));
    const gz = @as(usize, @intCast(arg.slots));
    try l.go(l.plan.gdn_conv_anchor, dim(gx, gy, gz), dim(256, 1, 1), 0, s, &a);
}

/// 1-launch fused conv-split + optional FP16 a/b dot + deferred anchor GDN (DK=128, M<=8, prev_n<=16, 256 WGs).
pub fn planGdnConvAnchorM8(l: *const Launcher, arg: GdnConvAnchorArgs, s: S) Error!void {
    if ((arg.kind != 1 and arg.kind != 2) or arg.flags == 0 or arg.dv <= 0 or @rem(arg.dv, 32) != 0)
        return invalid("planned gdn conv anchor m8");
    if (arg.key_heads < 1 or arg.value_heads <= 0 or arg.value_heads > 65535 or @rem(arg.value_heads, arg.key_heads) != 0)
        return invalid("planned gdn conv anchor m8");
    if (arg.slots <= 0 or arg.slots > 65535 or arg.max_window <= 0 or arg.max_window > 16 or arg.kernel < 1 or arg.kernel > 8)
        return invalid("planned gdn conv anchor m8");
    var a: Args = .{};
    try a.add(arg);
    const gx = @as(usize, @intCast(@divExact(arg.dv, 32)));
    const gy = @as(usize, @intCast(arg.value_heads));
    const gz = @as(usize, @intCast(arg.slots));
    try l.go(l.plan.gdn_conv_anchor_m8, dim(gx, gy, gz), dim(256, 1, 1), 0, s, &a);
}
