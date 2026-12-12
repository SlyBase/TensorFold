//! A stream's state on a rank: sparse layers' keys, DeltaNet states, the n-gram tail; a window's per-row snapshots.
const std = @import("std");
const hip = @import("hip");
const model = @import("model.zig");
const kv_tier = @import("../kv_tier_store.zig");
const kv_pages = @import("kv_pages.zig");

const Dims = model.Dims;

/// Most rows a verified window holds: the pending token and up to 15 drafts (copies use the width; MTP drafts 3).
pub const max_window = 16;

/// Ring slots kept for unpooled raw indexer keys: holds any open block prefix plus a full verify window.
pub fn rawCap(ratio: usize) usize {
    return std.mem.alignForward(usize, ratio - 1 + max_window, ratio);
}

/// Where the bytes of one sparse layer's caches start, and their strides.
pub const SparseView = struct { k: u64, v: u64, raw: u64, pooled: u64 };

/// Where one DeltaNet layer's conv tail (fp32 (taps - 1, channels)) and recurrent state (fp32) live.
pub const LinearView = struct { conv: u64, state: u64 };

pub const Layout = struct {
    sparse: usize,
    linear: usize,
    act: usize,
    cap: usize,
    raw_cap: usize,
    kv_bytes: usize,
    raw_bytes: usize,
    pooled_bytes: usize,
    conv_bytes: usize,
    state_bytes: usize,
    tail_rows: usize,
    tail_bytes: usize,
    kv_heads: usize,
    head_dim: usize,
    index_dim: usize,
    ratio: usize,
    tiered: bool = false,
    planned: bool = false,
    state_f16: bool = false,
    /// Side buffers for planned prompt-cache marks inside a chunk (forward.Mark); unplanned: snapshots.
    sides: usize = 0,

    /// Whether `policy` enables FP16 DeltaNet recurrent state for `d`.
    pub fn useStateF16(d: Dims, policy: hip.Policy) bool {
        return policy.kernels != .reference and policy.gdn_state == .f16 and d.key_dim == 128 and d.value_dim == 128;
    }

    pub fn of(d: Dims, kinds: []const bool, cap: usize, act: model.Kind) Layout {
        return ofMode(d, kinds, cap, act, false, false, false);
    }

    pub fn ofTiered(d: Dims, kinds: []const bool, cap: usize, act: model.Kind) Layout {
        return ofMode(d, kinds, cap, act, true, false, false);
    }

    pub fn ofWith(d: Dims, kinds: []const bool, cap: usize, act: model.Kind, tiered: bool, planned: bool) Layout {
        return ofMode(d, kinds, cap, act, tiered, planned, false);
    }

    pub fn ofWithState(d: Dims, kinds: []const bool, cap: usize, act: model.Kind, tiered: bool, planned: bool, state_f16: bool) Layout {
        return ofMode(d, kinds, cap, act, tiered, planned, state_f16);
    }

    fn ofMode(d: Dims, kinds: []const bool, cap: usize, act: model.Kind, tiered: bool, planned: bool, state_f16: bool) Layout {
        var sparse: usize = 0;
        for (kinds) |linear| sparse += @intFromBool(!linear);
        const a = act.size();
        const blocks = cap / d.index_ratio + 1;
        const raw_cap = rawCap(d.index_ratio);
        const state_elem: usize = if (state_f16) 2 else 4;
        return .{
            .sparse = sparse,
            .linear = kinds.len - sparse,
            .act = a,
            .cap = cap,
            .raw_cap = raw_cap,
            .kv_bytes = d.kv_heads * cap * d.head_dim * a,
            .raw_bytes = raw_cap * d.index_dim * a,
            .pooled_bytes = blocks * d.index_dim * a,
            .conv_bytes = (d.conv - 1) * d.convWidth() * 4,
            .state_bytes = d.value_heads * d.key_dim * d.value_dim * state_elem,
            .tail_rows = d.ngram * (d.ple_taps - 1),
            .tail_bytes = d.ngram * (d.ple_taps - 1) * d.wide() * a,
            .kv_heads = d.kv_heads,
            .head_dim = d.head_dim,
            .index_dim = d.index_dim,
            .ratio = d.index_ratio,
            .tiered = tiered,
            .planned = planned,
            .state_f16 = state_f16,
        };
    }

    pub fn sparseBytes(l: Layout) usize {
        return (if (l.tiered) 0 else 2 * l.kv_bytes) + l.raw_bytes + l.pooled_bytes;
    }

    fn linearBytes(l: Layout) usize {
        return l.conv_bytes + l.state_bytes;
    }

    /// Device bytes of the caches past the sparse layers (linear, then the n-gram tail); also a side buffer's size.
    pub fn restBytes(l: Layout) usize {
        return l.linear * l.linearBytes() + l.tail_bytes;
    }

    /// Device bytes of a stream's caches at `cap` positions.
    pub fn bytes(l: Layout) usize {
        return l.sparse * l.sparseBytes() + l.linear * l.linearBytes() + l.tail_bytes;
    }

    /// Bytes of the state after `at` positions: the sparse layers' first `at` rows and raw ring, the rest whole.
    pub fn stateBytes(l: Layout, at: usize) usize {
        const sparse_rows = 2 * l.kv_heads * at * l.head_dim * l.act + l.raw_bytes +
            at / l.ratio * l.index_dim * l.act;
        return l.sparse * sparse_rows + l.linear * l.linearBytes() + l.tail_bytes;
    }

    /// Device bytes of a window's snapshots: every DeltaNet layer's conv tail and state (when planned: the mark sides).
    pub fn windowBytes(l: Layout) usize {
        return if (l.planned) l.sides * l.sideBytes() else max_window * l.linear * l.linearBytes();
    }

    /// Bytes one mark's side buffer takes in the window buffer: the caches past the sparse layers, 256-aligned.
    pub fn sideBytes(l: Layout) usize {
        return std.mem.alignForward(usize, l.restBytes(), 256);
    }

    /// Device bytes of the n-gram conv's input over a window: the tail, then the window's rows.
    pub fn cinBytes(l: Layout) usize {
        return l.tail_bytes + max_window * (l.tail_bytes / l.tail_rows);
    }
};

pub const Caches = struct {
    layout: Layout,
    /// Each layer's place among its kind (sparse or linear).
    slot: []usize,
    linear: []bool,
    mem: hip.DeviceBuffer,
    /// Snapshots of the last window: every linear layer's conv tails (a row each), then their states (a row each).
    window: hip.DeviceBuffer,
    /// The n-gram conv's input over the last window (the tail, then its rows): a keep takes its new tail from it.
    cin: hip.DeviceBuffer,
    /// Positions kept, and complete blocks pooled in every sparse layer.
    len: usize = 0,
    pooled: usize = 0,
    /// The n-gram history: the last tokens before the next row (eos before any).
    history: [2]i64,
    /// The slot these caches fill in the engine's pool (every rank's the same): a round's graph is keyed by it.
    id: u32 = 0,
    /// Tiered sparse KV storage when policy.kv != .device (null: flat device KV, zero overhead).
    tier: ?*kv_tier.StreamTier = null,
    /// `mem` as a reserved range on the shared pool's pages (null: one allocation of its own).
    paged: ?*kv_pages.Slot = null,
    /// The slot's DFlash2 tap ring (taps.zig), the pool's; 0: untapped.
    tap: u64 = 0,
    /// First position currently valid in `tap` (maxInt until written by prompt final-row copy or decode).
    tap_from: usize = std.math.maxInt(usize),
    /// Shared prompt tap slice pointer and generation for this stream's most recent prefill pass.
    prompt_tap_buf: u64 = 0,
    prompt_tap_gen: u64 = 0,

    pub fn init(
        gpa: std.mem.Allocator,
        d: *const hip.Runtime,
        dims: Dims,
        kinds: []const bool,
        cap: usize,
        act: model.Kind,
        eos: i64,
    ) !Caches {
        return initPolicy(gpa, d, dims, kinds, cap, act, eos, .{});
    }

    pub fn initPolicy(
        gpa: std.mem.Allocator,
        d: *const hip.Runtime,
        dims: Dims,
        kinds: []const bool,
        cap: usize,
        act: model.Kind,
        eos: i64,
        policy: hip.Policy,
    ) !Caches {
        return initWith(gpa, d, dims, kinds, cap, act, eos, policy, false, 0, null);
    }

    pub fn initWith(
        gpa: std.mem.Allocator,
        d: *const hip.Runtime,
        dims: Dims,
        kinds: []const bool,
        cap: usize,
        act: model.Kind,
        eos: i64,
        policy: hip.Policy,
        planned: bool,
        sides: usize,
        pages: ?*kv_pages.Shared,
    ) !Caches {
        const tiered = policy.kv != .device;
        var layout = Layout.ofWithState(dims, kinds, cap, act, tiered, planned, Layout.useStateF16(dims, policy));
        layout.sides = sides;
        const slot = try gpa.alloc(usize, kinds.len);
        errdefer gpa.free(slot);
        var counts: [2]usize = .{ 0, 0 };
        for (kinds, slot) |linear, *s| {
            s.* = counts[@intFromBool(linear)];
            counts[@intFromBool(linear)] += 1;
        }
        const linear = try gpa.dupe(bool, kinds);
        errdefer gpa.free(linear);
        const paged = if (pages != null and !tiered) try kv_pages.Slot.init(pages.?, layout) else null;
        errdefer if (paged) |p| p.deinit();
        var mem = if (paged) |p| hip.DeviceBuffer{ .r = d, .ptr = @ptrFromInt(p.base), .len = layout.bytes() } else try hip.DeviceBuffer.alloc(d, layout.bytes());
        errdefer if (paged == null) mem.free();
        try zeroRest(mem, layout);
        var window = try hip.DeviceBuffer.alloc(d, @max(layout.windowBytes(), 4));
        errdefer window.free();
        var cin = try hip.DeviceBuffer.alloc(d, layout.cinBytes());
        errdefer cin.free();
        var tier: ?*kv_tier.StreamTier = null;
        if (tiered and layout.sparse > 0) {
            tier = try kv_tier.StreamTier.init(gpa, d, .{
                .tier = policy.kv,
                .sparse_layers = layout.sparse,
                .kv_heads = dims.kv_heads,
                .head_dim = dims.head_dim,
                .ratio = dims.index_ratio,
                .act_bytes = act.size(),
                .cap = cap,
                .window_tokens = policy.kv_window,
                .hot_blocks = policy.kv_hot_blocks,
                .host_mib = policy.kv_host_mib,
                .dir = policy.kv_dir.slice() orelse "/tmp",
                .corrupt_block = policy.kv_corrupt_block,
            });
        }
        errdefer if (tier) |t| t.deinit();
        return .{
            .layout = layout,
            .slot = slot,
            .linear = linear,
            .mem = mem,
            .window = window,
            .cin = cin,
            .history = .{ eos, eos },
            .tier = tier,
            .paged = paged,
        };
    }

    /// Zeros only linear conv/recurrent states and the n-gram tail; sparse KV/indexer rows stay unzeroed past len.
    fn zeroRest(mem: hip.DeviceBuffer, l: Layout) !void {
        const off = l.sparse * l.sparseBytes();
        const n = l.restBytes();
        if (n == 0) return;
        const addr = mem.base() + off;
        const ptr: hip.abi.DevicePtr = @ptrFromInt(addr);
        if (addr % 4 == 0 and n % 4 == 0) {
            try hip.runtime.check(mem.r.api.hipMemsetD32(ptr, 0, n / 4));
        } else {
            try hip.runtime.check(mem.r.api.hipMemset(ptr, 0, n));
        }
        try hip.runtime.check(mem.r.api.hipStreamSynchronize(null));
    }

    /// The state of fresh caches again, the memory kept: linear + n-gram tail zeroed, no positions, eos before any row.
    pub fn reset(c: *Caches, eos: i64) !void {
        try zeroRest(c.mem, c.layout);
        if (c.tier) |t| try t.reset();
        c.len = 0;
        c.pooled = 0;
        c.history = .{ eos, eos };
        c.tap_from = std.math.maxInt(usize);
        c.prompt_tap_buf = 0;
        c.prompt_tap_gen = 0;
    }

    pub fn deinit(c: *Caches, gpa: std.mem.Allocator) void {
        if (c.tier) |t| t.deinit();
        c.cin.free();
        c.window.free();
        if (c.paged) |p| p.deinit() else c.mem.free();
        gpa.free(c.slot);
        gpa.free(c.linear);
        c.* = undefined;
    }

    /// Before a forward writes rows [pos, pos + rows): a tier's blocks made ready, a paged range's pages mapped.
    pub fn prepareWrite(c: *const Caches, pos: usize, rows: usize, stream: hip.abi.Stream) !void {
        if (c.tier) |t| try t.prepareWrite(pos, rows, stream);
        if (c.paged) |p| try p.cover(pos + rows);
    }

    pub fn sparse(c: *const Caches, layer: usize) SparseView {
        const l = c.layout;
        const at = c.mem.base() + c.slot[layer] * l.sparseBytes();
        if (l.tiered) return .{ .k = 0, .v = 0, .raw = at, .pooled = at + l.raw_bytes };
        return .{
            .k = at,
            .v = at + l.kv_bytes,
            .raw = at + 2 * l.kv_bytes,
            .pooled = at + 2 * l.kv_bytes + l.raw_bytes,
        };
    }

    pub fn linearAt(c: *const Caches, layer: usize) LinearView {
        const l = c.layout;
        const at = c.mem.base() + l.sparse * l.sparseBytes() + c.slot[layer] * l.linearBytes();
        return .{ .conv = at, .state = at + l.conv_bytes };
    }

    /// Linear layer `layer`'s conv and state in a side buffer at `side` laid out as the caches past the sparse layers.
    pub fn sideLinear(c: *const Caches, side: u64, layer: usize) LinearView {
        const l = c.layout;
        const at = side + c.slot[layer] * l.linearBytes();
        return .{ .conv = at, .state = at + l.conv_bytes };
    }

    /// The n-gram tail in such a side buffer.
    pub fn sideTail(c: *const Caches, side: u64) u64 {
        const l = c.layout;
        return side + l.linear * l.linearBytes();
    }

    /// The n-gram conv's tail rows (act dtype, (tail_rows, W)).
    pub fn tail(c: *const Caches) u64 {
        const l = c.layout;
        return c.mem.base() + l.sparse * l.sparseBytes() + l.linear * l.linearBytes();
    }

    /// Row `row` of the window's snapshots of linear layer `layer`; a layer's rows consecutive, as the kernels write.
    pub fn snapshot(c: *const Caches, layer: usize, row: usize) LinearView {
        const l = c.layout;
        const n = c.slot[layer] * max_window + row;
        const states = c.window.base() + l.linear * max_window * l.conv_bytes;
        return .{ .conv = c.window.base() + n * l.conv_bytes, .state = states + n * l.state_bytes };
    }
};

/// Streams' caches by slot, made once and kept: a slot's buffers never change, so the graphs naming them stay valid.
pub const Pool = struct {
    slots: std.ArrayList(?Caches) = .empty,
    /// Each slot's buffers as made (zeros: none yet), leased or not: caches made elsewhere never take a slot's graphs.
    made: std.ArrayList([3]u64) = .empty,
    /// Each slot's tap ring bytes (0: none) on `driver`, set before any slot is made, and the slot-indexed rings.
    tap_bytes: usize = 0,
    driver: ?*const hip.Runtime = null,
    rings: std.ArrayList(?hip.DeviceBuffer) = .empty,
    /// The pages every slot's KV maps from when the caches are paged (kv_pages.zig), made before any slot.
    pages: ?*kv_pages.Shared = null,

    /// Slot `slot`'s caches, fresh (`maker.caches(cap)` makes them the first time); a failed reset keeps them there.
    pub fn lease(
        p: *Pool,
        gpa: std.mem.Allocator,
        slot: u32,
        s: hip.Stream,
        eos: i64,
        cap: usize,
        maker: anytype,
    ) !Caches {
        try p.make(gpa, slot, cap, maker);
        const held = &p.slots.items[slot];
        try s.synchronize();
        try held.*.?.reset(eos);
        const c = held.*.?;
        held.* = null;
        return c;
    }

    /// Slot `slot`'s caches made if not yet: by its first lease, or ahead of it (at load).
    pub fn make(p: *Pool, gpa: std.mem.Allocator, slot: u32, cap: usize, maker: anytype) !void {
        while (p.slots.items.len <= slot) try p.slots.append(gpa, null);
        while (p.made.items.len <= slot) try p.made.append(gpa, .{ 0, 0, 0 });
        while (p.rings.items.len <= slot) try p.rings.append(gpa, null);
        const held = &p.slots.items[slot];
        if (held.* != null) return;
        var c = try maker.caches(cap);
        errdefer c.deinit(gpa);
        c.id = slot;
        // the slot's tap ring first: a failed one leaves the slot unmade, never made without its ring
        if (p.driver) |d| if (p.tap_bytes > 0) {
            if (p.rings.items[slot]) |r| {
                c.tap = r.base();
            } else {
                var r = try hip.DeviceBuffer.alloc(d, p.tap_bytes);
                errdefer r.free();
                try r.fill8(0);
                c.tap = r.base();
                p.rings.items[slot] = r;
            }
        };
        held.* = c;
        p.made.items[slot] = buffersOf(&held.*.?);
    }

    /// A finished stream's caches back to their slot, the pages it grew into back to the pool.
    pub fn unlease(p: *Pool, c: Caches) void {
        if (c.paged) |s| s.release();
        p.slots.items[c.id] = c;
    }

    /// Frees unleased slots `>= keep` and their tap rings so startup timing leaves only slot 0 resident.
    pub fn trim(p: *Pool, gpa: std.mem.Allocator, keep: usize) void {
        if (p.slots.items.len <= keep) return;
        for (p.slots.items[keep..], p.made.items[keep..]) |*c, *m| {
            if (c.*) |*x| {
                x.deinit(gpa);
                c.* = null;
            }
            m.* = .{ 0, 0, 0 };
        }
        if (p.rings.items.len > keep) {
            for (p.rings.items[keep..]) |*r| if (r.*) |*buf| {
                buf.free();
                r.* = null;
            };
            p.rings.shrinkRetainingCapacity(keep);
        }
        p.slots.shrinkRetainingCapacity(keep);
        p.made.shrinkRetainingCapacity(keep);
    }

    /// Whether `c` holds the buffers its slot was made with, the ones a graph keyed by that slot names.
    pub fn holds(p: *const Pool, c: *const Caches) bool {
        if (c.id >= p.made.items.len) return false;
        return std.mem.eql(u64, &p.made.items[c.id], &buffersOf(c));
    }

    fn buffersOf(c: *const Caches) [3]u64 {
        return .{ c.mem.base(), c.window.base(), c.cin.base() };
    }

    pub fn deinit(p: *Pool, gpa: std.mem.Allocator) void {
        for (p.slots.items) |*c| if (c.*) |*x| x.deinit(gpa);
        p.slots.deinit(gpa);
        p.made.deinit(gpa);
        for (p.rings.items) |*r| if (r.*) |*buf| buf.free();
        p.rings.deinit(gpa);
        if (p.pages) |s| s.deinit();
    }
};

test "a stream's bytes at tp 4: 12 sparse layers' caches, 36 DeltaNet states and the n-gram tail" {
    const config = @import("../config.zig");
    var c = try config.parse(std.testing.allocator, @embedFile("../fixtures/config.json"));
    defer c.deinit();
    const d = try Dims.of(&c, 4);
    var kinds: [48]bool = undefined;
    for (&kinds, 0..) |*k, i| k.* = (try c.kind(i)) == .linear_attention;
    const l = Layout.of(d, &kinds, 4096, .f16);
    try std.testing.expectEqual(@as(usize, 12), l.sparse);
    try std.testing.expectEqual(@as(usize, 36), l.linear);
    const per_layer = 2 * 4096 * 256 * 2 + rawCap(4) * 128 * 2 + 1025 * 128 * 2;
    const linear = 3 * 2560 * 4 + 12 * 128 * 128 * 4;
    try std.testing.expectEqual(@as(usize, 12 * per_layer + 36 * linear + 9 * 10240 * 2), l.bytes());
}

test "a window's snapshots hold max_window rows at tp 4: the pending token and its copied or drafted ones" {
    const config = @import("../config.zig");
    var c = try config.parse(std.testing.allocator, @embedFile("../fixtures/config.json"));
    defer c.deinit();
    const d = try Dims.of(&c, 4);
    var kinds: [48]bool = undefined;
    for (&kinds, 0..) |*k, i| k.* = (try c.kind(i)) == .linear_attention;
    const l = Layout.of(d, &kinds, 4096, .f16);
    const linear = 3 * 2560 * 4 + 12 * 128 * 128 * 4;
    try std.testing.expectEqual(@as(usize, max_window * 36 * linear), l.windowBytes());
    try std.testing.expectEqual(l.tail_bytes + max_window * (l.tail_bytes / l.tail_rows), l.cinBytes());
}

test "fp16 DeltaNet state halves state_bytes when policy selects gdn_state=f16" {
    const config = @import("../config.zig");
    var c = try config.parse(std.testing.allocator, @embedFile("../fixtures/config.json"));
    defer c.deinit();
    const d = try Dims.of(&c, 1);
    var kinds: [48]bool = undefined;
    for (&kinds, 0..) |*k, i| k.* = (try c.kind(i)) == .linear_attention;
    var pol: hip.Policy = .{};
    try std.testing.expect(!Layout.useStateF16(d, pol));
    try pol.apply("gdn_state=f16");
    try std.testing.expect(Layout.useStateF16(d, pol));
    const l32 = Layout.ofWithState(d, &kinds, 4096, .bf16, false, true, false);
    const l16 = Layout.ofWithState(d, &kinds, 4096, .bf16, false, true, true);
    try std.testing.expectEqual(l32.state_bytes / 2, l16.state_bytes);
    try std.testing.expect(l16.state_f16);
}
