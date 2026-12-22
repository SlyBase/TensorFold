//! Device KV on pages: each slot a reserved range in the flat layout, its growing runs mapped from one shared pool.
const std = @import("std");
const hip = @import("hip");
const kv = @import("core").kv_pool;
const cache = @import("cache.zig");
const Engine = @import("engine.zig").Engine;
const config = @import("../config.zig");
const kv_keep = @import("kv_keep.zig");

const none = std.math.maxInt(u32);

/// What places pages: the device's virtual memory, or a test's record of it.
pub const Mapper = struct {
    ctx: *anyopaque,
    reserve: *const fn (ctx: *anyopaque, bytes: usize) anyerror!u64,
    free: *const fn (ctx: *anyopaque, base: u64, bytes: usize) void,
    /// Page `id` at `at`, zeroed as a fresh allocation is: a stream never reads another's stale rows.
    map: *const fn (ctx: *anyopaque, at: u64, id: u32) anyerror!void,
    unmap: *const fn (ctx: *anyopaque, at: u64) void,
    /// Before unmapping (launches reading the pages done) and after mapping (the pages' clears done).
    quiesce: *const fn (ctx: *anyopaque) void,
    /// After unmapping: the device forgets the old translations before any page maps again.
    flush: *const fn (ctx: *anyopaque) void,
    /// Zero `bytes` of mapped pages at `at` (TF_R1_PREMAP: pages kept for the next stream); `quiesce` follows them.
    zero: *const fn (ctx: *anyopaque, at: u64, bytes: usize) anyerror!void,
};

/// A run of a slot's bytes: `row` bytes a position (a pooled block `ratio` positions); fixed runs never grow.
const Run = struct { start: usize, end: usize, row: usize = 0, ratio: usize = 1, grows: bool = false };

/// A slot's runs at `len` positions in address order: each sparse layer's K, V heads, raw ring, pooled; then the rest.
const Runs = struct {
    l: cache.Layout,
    len: usize,
    i: usize = 0,

    fn next(r: *Runs) ?Run {
        const l = r.l;
        const per = 2 * l.kv_heads + 2;
        defer r.i += 1;
        if (r.i == l.sparse * per) return .{ .start = l.sparse * l.sparseBytes(), .end = l.bytes() };
        if (r.i > l.sparse * per) return null;
        const at = r.i / per * l.sparseBytes();
        const k = r.i % per;
        const n = @min(r.len, l.cap);
        if (k < 2 * l.kv_heads) {
            const row = l.head_dim * l.act;
            const start = at + k / l.kv_heads * l.kv_bytes + k % l.kv_heads * l.cap * row;
            return .{ .start = start, .end = start + n * row, .row = row, .grows = true };
        }
        const raw = at + 2 * l.kv_bytes;
        if (k == 2 * l.kv_heads) return .{ .start = raw, .end = raw + l.raw_bytes };
        const brow = l.index_dim * l.act;
        const blocks = if (n == 0) 0 else @min(n / l.ratio + 1, l.pooled_bytes / brow);
        const pooled = raw + l.raw_bytes;
        return .{ .start = pooled, .end = pooled + blocks * brow, .row = brow, .ratio = l.ratio, .grows = true };
    }
};

/// Pages a slot laid out as `l` maps at `len` positions (0: its fixed runs alone), each counted once.
pub fn pagesFor(l: cache.Layout, len: usize, page: usize) usize {
    var it: Runs = .{ .l = l, .len = len };
    var n: usize = 0;
    var next_page: usize = 0;
    while (it.next()) |r| {
        if (r.end <= r.start) continue;
        const last = (r.end - 1) / page;
        const first = @max(r.start / page, next_page);
        if (last >= first) n += last - first + 1;
        next_page = @max(next_page, last + 1);
    }
    return n;
}

/// One pool of physical pages every slot maps from; promises keep a stream's reply in pages it is sure to get.
pub const Shared = struct {
    gpa: std.mem.Allocator,
    pool: kv.Pool,
    page: usize,
    mapper: Mapper,
    /// Pages one stream can be promised at most: the pool past every slot's fixed pages.
    most: usize,
    vmm: ?hip.vmm.Vmm = null,
    handles: []hip.vmm.Handle = &.{},
    /// The runtime whose device-wide wait comes before an unmap (null: a test's mapper).
    runtime: ?*const hip.Runtime = null,
    /// TF_R1_PREMAP: pages every slot keeps mapped and zeroed past its stream (off: `ledger.cfg.on` false).
    ledger: kv_keep.Ledger = .{},
    /// Every live slot, whose kept pages a promise may ask back (`reclaimKept`).
    slots: std.ArrayList(*Slot) = .empty,
    joined: bool = false,
    /// Pages streams took over already mapped and zeroed, and pages a promise took back (for the log).
    adopted: usize = 0,
    reclaimed: usize = 0,

    pub fn init(gpa: std.mem.Allocator, count: usize, page: usize, mapper: Mapper) !*Shared {
        const s = try gpa.create(Shared);
        errdefer gpa.destroy(s);
        s.* = .{ .gpa = gpa, .pool = try kv.Pool.init(gpa, count, page), .page = page, .mapper = mapper, .most = count };
        return s;
    }

    /// `count` physical pages on the device behind `v`.
    pub fn initDevice(gpa: std.mem.Allocator, r: *const hip.Runtime, v: hip.vmm.Vmm, count: usize) !*Shared {
        const handles = try gpa.alloc(hip.vmm.Handle, count);
        errdefer gpa.free(handles);
        try v.create(handles);
        errdefer v.release(handles);
        const s = try init(gpa, count, v.page, undefined);
        s.vmm = v;
        s.runtime = r;
        s.handles = handles;
        s.mapper = .{ .ctx = s, .reserve = devReserve, .free = devFree, .map = devMap, .unmap = devUnmap, .quiesce = devQuiesce, .flush = devFlush, .zero = devZero };
        s.enableKeep(kv_keep.fromEnv());
        if (s.joined) std.log.info("TF_R1_PREMAP: slots keep up to {d} grown KV pages mapped and zeroed ({d} in all, inside the pool)", .{ s.ledger.cfg.per_slot, s.ledger.cfg.total });
        return s;
    }

    /// Slots keep pages past their streams from now on (before any slot is made). A pool whose promises cannot
    /// ask us for them back (owner classes, a full reclaim chain) keeps the switch off: kept pages must never block.
    pub fn enableKeep(s: *Shared, cfg: kv_keep.Config) void {
        if (!cfg.on) return;
        s.pool.joinReclaim(.{ .ctx = s, .call = reclaimCall }) catch return;
        s.joined = true;
        s.ledger = .{ .cfg = cfg };
    }

    fn reclaimCall(ctx: *anyopaque, want: usize) bool {
        const s: *Shared = @ptrCast(@alignCast(ctx));
        return s.reclaimKept(want);
    }

    /// Kept pages unmapped (one wait, one flush, then back to the pool) until `want` pool pages are available.
    pub fn reclaimKept(s: *Shared, want: usize) bool {
        if (s.pool.available() >= want) return true;
        const m = s.mapper;
        var need = want - s.pool.available();
        var picked: std.ArrayList(*Slot) = .empty;
        defer picked.deinit(s.gpa);
        for (s.slots.items) |x| {
            if (need == 0) break;
            if (x.pinned or x.keep.len() == 0) continue;
            picked.append(s.gpa, x) catch break;
            need -|= x.keep.len();
        }
        if (picked.items.len == 0) return false;
        m.quiesce(m.ctx);
        for (picked.items) |x| x.unmapKept();
        m.flush(m.ctx);
        for (picked.items) |x| {
            s.reclaimed += x.keep.len();
            x.returnKept();
        }
        std.log.info("TF_R1_PREMAP: pool pressure, kept pages unmapped ({d} so far)", .{s.reclaimed});
        return s.pool.available() >= want;
    }

    pub fn deinit(s: *Shared) void {
        if (s.joined) s.pool.leaveReclaim(s);
        s.slots.deinit(s.gpa);
        if (s.vmm) |v| v.release(s.handles);
        s.gpa.free(s.handles);
        s.pool.deinit();
        s.gpa.destroy(s);
    }

    fn dev(ctx: *anyopaque) *Shared {
        return @ptrCast(@alignCast(ctx));
    }
    fn devReserve(ctx: *anyopaque, bytes: usize) anyerror!u64 {
        return dev(ctx).vmm.?.reserve(bytes);
    }
    fn devFree(ctx: *anyopaque, base: u64, bytes: usize) void {
        dev(ctx).vmm.?.free(base, bytes);
    }
    fn devMap(ctx: *anyopaque, at: u64, id: u32) anyerror!void {
        const s = dev(ctx);
        try s.vmm.?.map(at, s.handles[id]);
        try hip.runtime.check(s.runtime.?.api.hipMemsetD32Async(@ptrFromInt(at), 0, s.page / 4, null));
    }
    fn devZero(ctx: *anyopaque, at: u64, bytes: usize) anyerror!void {
        const s = dev(ctx);
        try hip.runtime.check(s.runtime.?.api.hipMemsetD32Async(@ptrFromInt(at), 0, bytes / 4, null));
    }
    fn devUnmap(ctx: *anyopaque, at: u64) void {
        dev(ctx).vmm.?.unmap(at);
    }
    fn devQuiesce(ctx: *anyopaque) void {
        if (dev(ctx).runtime) |r| _ = r.api.hipDeviceSynchronize();
    }
    /// gfx12 amdgpu skips a VMM unmap's TLB flush (fixed upstream, 566ed98e48be); a plain free flushes them all.
    fn devFlush(ctx: *anyopaque) void {
        const r = dev(ctx).runtime orelse return;
        var b = hip.DeviceBuffer.alloc(r, 2 << 20) catch return;
        b.fill32(0) catch {};
        b.free();
        _ = r.api.hipDeviceSynchronize();
    }
};

/// A cache slot's address range: its fixed runs mapped while it lives, its growing runs' pages leased per stream.
pub const Slot = struct {
    shared: *Shared,
    base: u64,
    bytes: usize,
    layout: cache.Layout,
    /// Each page's pool id (none: unmapped).
    ids: []u32,
    fixed: kv.Lease = .{},
    grow: kv.Lease = .{},
    /// The pages the stream's lease mapped, unmapped when it ends.
    grown: std.ArrayList(u32) = .empty,
    /// Positions every growing run has pages for.
    covered: usize = 0,
    /// TF_R1_PREMAP: pages of the last stream still mapped here, zeroed, their pool ids still leased (see kv_keep.zig).
    keep: kv_keep.Keep = .{},
    /// While the slot admits a stream: a promise elsewhere leaves its kept pages alone, they are what it will use.
    pinned: bool = false,

    pub fn init(shared: *Shared, l: cache.Layout) !*Slot {
        const gpa = shared.gpa;
        const page = shared.page;
        const bytes = std.mem.alignForward(usize, l.bytes(), page);
        const s = try gpa.create(Slot);
        errdefer gpa.destroy(s);
        const ids = try gpa.alloc(u32, bytes / page);
        errdefer gpa.free(ids);
        @memset(ids, none);
        const base = try shared.mapper.reserve(shared.mapper.ctx, bytes);
        s.* = .{ .shared = shared, .base = base, .bytes = bytes, .layout = l, .ids = ids };
        errdefer s.unmapAll();
        try shared.pool.promise(&s.fixed, pagesFor(l, 0, page));
        try s.mapRuns(0, &s.fixed, false);
        try shared.slots.append(gpa, s);
        return s;
    }

    pub fn deinit(s: *Slot) void {
        const gpa = s.shared.gpa;
        s.unmapAll();
        s.grown.deinit(gpa);
        s.keep.deinit(gpa);
        gpa.free(s.ids);
        gpa.destroy(s);
    }

    fn unmapAll(s: *Slot) void {
        s.releaseKeeping(false);
        const sh = s.shared;
        for (sh.slots.items, 0..) |x, i| if (x == s) {
            _ = sh.slots.swapRemove(i);
            break;
        };
        const m = s.shared.mapper;
        for (s.ids, 0..) |id, p| if (id != none) m.unmap(m.ctx, s.base + p * s.shared.page);
        m.flush(m.ctx);
        @memset(s.ids, none);
        s.returnKept(); // the kept pages were unmapped just above; their ids go back after the flush
        s.shared.pool.finish(&s.fixed);
        m.free(m.ctx, s.base, s.bytes);
    }

    /// Unmapped pages the growing runs need at `len` positions.
    pub fn need(s: *const Slot, len: usize) usize {
        var it: Runs = .{ .l = s.layout, .len = len };
        var n: usize = 0;
        var next_page: usize = 0;
        while (it.next()) |r| {
            if (!r.grows or r.end <= r.start) continue;
            const last = (r.end - 1) / s.shared.page;
            var p = @max(r.start / s.shared.page, next_page);
            while (p <= last) : (p += 1) n += @intFromBool(s.ids[p] == none);
            next_page = @max(next_page, last + 1);
        }
        return n;
    }

    /// A stream begins: the pages of its `total` positions promised (LaneMemory: not now), its `prompt`'s mapped.
    pub fn admit(s: *Slot, total: usize, prompt: usize) !void {
        s.pinned = true;
        defer s.pinned = false;
        s.promiseFor(total) catch |err| {
            // the kept pages of this slot hide pages from its own promise only if the other slots' gave nothing
            if (err != error.LaneMemory or s.keep.len() == 0) return err;
            s.dropKept();
            try s.promiseFor(total);
        };
        try s.cover(prompt);
    }

    fn promiseFor(s: *Slot, total: usize) !void {
        const want = s.need(@min(total, s.layout.cap));
        if (want > s.shared.most) return error.KvPoolTooSmall;
        if (want > s.grow.promised) try s.shared.pool.promise(&s.grow, want - s.grow.promised);
    }

    /// Pages behind every growing run's first `len` positions, past the promise only if the pool has them.
    pub fn cover(s: *Slot, len: usize) !void {
        if (len <= s.covered) return;
        try s.mapRuns(len, &s.grow, true);
    }

    fn mapRuns(s: *Slot, len: usize, lease: *kv.Lease, growing: bool) !void {
        const page = s.shared.page;
        const m = s.shared.mapper;
        var covered: usize = s.layout.cap;
        var made = false;
        defer if (made) m.quiesce(m.ctx);
        var it: Runs = .{ .l = s.layout, .len = len };
        while (it.next()) |r| {
            if (r.grows != growing) continue;
            if (r.end > r.start) {
                const last = (r.end - 1) / page;
                for (r.start / page..last + 1) |p| if (s.ids[p] == none) {
                    if (lease.promised == 0) try s.shared.pool.promise(lease, 1);
                    const id = try s.shared.pool.take(lease);
                    try m.map(m.ctx, s.base + p * page, id);
                    s.ids[p] = id;
                    made = true;
                    if (growing) try s.grown.append(s.shared.gpa, @intCast(p));
                } else if (growing and s.keep.len() > 0) try s.adopt(lease, @intCast(p));
            }
            if (growing) covered = @min(covered, coverage(r, page));
        }
        if (growing) s.covered = covered;
    }

    /// Positions run `r`'s pages hold, its last page mapped through its end.
    fn coverage(r: Run, page: usize) usize {
        if (r.end <= r.start) return 0;
        const end = ((r.end - 1) / page + 1) * page;
        const rows = (end - r.start) / r.row;
        return if (r.ratio == 1) rows else rows * r.ratio -| 1;
    }

    /// Kept page `p` becomes this stream's again: mapped, zeroed, nothing to do on the device.
    fn adopt(s: *Slot, lease: *kv.Lease, p: u32) !void {
        if (!s.keep.has(p)) return;
        const gpa = s.shared.gpa;
        try lease.ids.ensureUnusedCapacity(gpa, 1);
        try s.grown.ensureUnusedCapacity(gpa, 1);
        const id = s.keep.take(p).?;
        lease.ids.appendAssumeCapacity(id);
        s.grown.appendAssumeCapacity(p);
        s.shared.ledger.give(1);
        s.shared.adopted += 1;
        if (s.shared.adopted == 1 or s.shared.adopted % 1024 == 0) std.log.info("TF_R1_PREMAP: {d} pages taken over mapped and zeroed", .{s.shared.adopted});
    }

    /// The stream ended: the pages it grew into unmapped, them and its promise back to the pool.
    /// With TF_R1_PREMAP the first pages (up to the caps) stay mapped instead: zeroed here, off the next stream's path.
    pub fn release(s: *Slot) void {
        s.releaseKeeping(s.shared.ledger.cfg.on);
    }

    fn releaseKeeping(s: *Slot, keeping: bool) void {
        const m = s.shared.mapper;
        if (s.grown.items.len > 0) m.quiesce(m.ctx);
        const kept = if (keeping) s.keepGrown() else 0;
        for (s.grown.items[kept..]) |p| {
            m.unmap(m.ctx, s.base + p * s.shared.page);
            s.ids[p] = none;
        }
        if (s.grown.items.len > kept) m.flush(m.ctx);
        s.grown.clearRetainingCapacity();
        s.shared.pool.finish(&s.grow);
        s.covered = 0;
    }

    /// Zero the first of the stream's grown pages that the caps allow and move them, ids and all, out of its lease.
    /// Returns how many (the first `n` of `grown`); on any failure none are kept (all get unmapped as without the switch).
    fn keepGrown(s: *Slot) usize {
        const sh = s.shared;
        const m = sh.mapper;
        const n = sh.ledger.grant(s.grown.items.len, s.keep.len());
        if (n == 0) return 0;
        const pages = s.grown.items[0..n];
        const runs = kv_keep.coalesce(sh.gpa, pages) catch return s.ungrant(n);
        defer sh.gpa.free(runs);
        for (runs) |r| m.zero(m.ctx, s.base + @as(u64, r.first) * sh.page, @as(usize, r.count) * sh.page) catch return s.ungrant(n);
        m.quiesce(m.ctx); // the clears done before any stream maps these pages again
        s.keep.pages.ensureUnusedCapacity(sh.gpa, n) catch return s.ungrant(n);
        s.keep.ids.ensureUnusedCapacity(sh.gpa, n) catch return s.ungrant(n);
        for (pages) |p| {
            const id = s.ids[p];
            const at = std.mem.indexOfScalar(u32, s.grow.ids.items, id).?;
            _ = s.grow.ids.orderedRemove(at);
            s.keep.add(sh.gpa, p, id) catch unreachable; // room made above
        }
        return n;
    }

    fn ungrant(s: *Slot, n: usize) usize {
        s.shared.ledger.give(n);
        return 0;
    }

    /// Kept pages unmapped, their ids not yet back in the pool (the device's flush comes first).
    fn unmapKept(s: *Slot) void {
        const m = s.shared.mapper;
        for (s.keep.pages.items) |p| {
            m.unmap(m.ctx, s.base + p * s.shared.page);
            s.ids[p] = none;
        }
    }

    /// Kept pages' ids back to the pool; they were unmapped and flushed.
    fn returnKept(s: *Slot) void {
        const pool = &s.shared.pool;
        pool.enter();
        defer pool.leave();
        for (s.keep.ids.items) |id| pool.unlease(id);
        s.shared.ledger.give(s.keep.len());
        s.keep.clear();
    }

    /// All kept pages back to the pool now: a wait for the device, the unmaps, one flush, then the ids.
    fn dropKept(s: *Slot) void {
        if (s.keep.len() == 0) return;
        const m = s.shared.mapper;
        m.quiesce(m.ctx);
        s.unmapKept();
        m.flush(m.ctx);
        s.returnKept();
    }
};

/// kv_pages for `e`: off without VMM, one rank or device KV; `auto` on when flat KV holds too few streams.
pub fn resolve(e: *Engine, scratch: usize) !hip.Policy.KvPages {
    const asked = e.o.policy.kv_pages;
    if (asked == .off or e.o.policy.kv != .device or e.o.world > 1) return .off;
    if (hip.vmm.Vmm.open(&e.driver, e.ctx.device) == null) return if (asked == .on) error.NoVirtualMemory else .off;
    if (asked == .on) return .on;
    if (e.o.want <= 1) return .off;
    const room = (try hip.admission.budget(e.gpa, e.io, e.ctx)).room(hip.usage(false).device) -| scratch;
    return if (room / e.streamBytes(e.o.capacity) < e.o.want) .on else .off;
}

/// A stream's cache bytes as admission counts them: on pages, its fixed runs and a page a growing run; else flat.
pub fn slotBytes(e: *const Engine, l: cache.Layout) usize {
    if (e.o.policy.kv_pages != .on or l.tiered) return l.bytes();
    return pagesFor(l, 1, hip.vmm.page_bytes) * hip.vmm.page_bytes;
}

fn layoutOf(e: *const Engine) !cache.Layout {
    var buf: [config.max_layers]bool = undefined;
    const d = e.weights.model.dims;
    const planned = @import("gdn_replay.zig").supported(d, e.cfg.layers);
    return cache.Layout.ofWithState(d, try e.kinds(&buf), e.o.capacity, e.act, false, planned, cache.Layout.useStateF16(d, e.o.policy));
}

/// The pages behind every slot: the room past `streams` streams' other bytes (`per` each, `credited` already held).
pub fn open(e: *Engine, streams: usize, per: usize, credited: u64) !void {
    if (e.o.policy.kv_pages != .on) return;
    const v = hip.vmm.Vmm.open(&e.driver, e.ctx.device) orelse return error.NoVirtualMemory;
    const l = try layoutOf(e);
    const room = (try hip.admission.budget(e.gpa, e.io, e.ctx)).room(hip.usage(false).device) +| credited;
    const count = (room -| streams * (per -| slotBytes(e, l))) / v.page;
    const fixed = pagesFor(l, 0, v.page);
    if (count < streams * pagesFor(l, 1, v.page)) return error.KvPoolTooSmall;
    const s = try Shared.initDevice(e.gpa, &e.driver, v, count);
    s.most = count - streams * fixed;
    e.pool.pages = s;
    const gib = @as(f64, @floatFromInt(v.page)) / (1 << 30);
    std.log.info("paged KV: {d} pages of {d} MiB ({d:.2} GiB) shared by {d} streams of up to {d} positions " ++
        "({d:.2} GiB fixed each, {d:.2} GiB at the full window)", .{
        count,                                v.page >> 20,                                              gib * @as(f64, @floatFromInt(count)), streams, l.cap,
        gib * @as(f64, @floatFromInt(fixed)), gib * @as(f64, @floatFromInt(pagesFor(l, l.cap, v.page))),
    });
}

/// Before a verify: the window's rows on pages (false: the pool has none left; the stream ends at `length`).
pub fn grow(ptr: *anyopaque, w: @import("lanes").backend.Window) bool {
    const f = @import("lanes.zig").Fx.of(ptr);
    const lane = f.lanes.get(w.stream) orelse return true;
    const s = lane.caches.paged orelse return true;
    s.cover(@intCast(w.positions[w.rows() - 1])) catch return false;
    return true;
}

const Record = struct {
    mapped: std.AutoHashMapUnmanaged(u64, u32) = .empty,
    /// Physical page id -> where it is mapped (a page never sits at two addresses).
    placed: std.AutoHashMapUnmanaged(u32, u64) = .empty,
    /// Ids unmapped but not yet flushed: mapping one again before `flush` is the gfx12 stale-TLB hazard.
    stale: std.AutoHashMapUnmanaged(u32, void) = .empty,
    /// Addresses of mapped pages a stream wrote (`touch`); mapping or zeroing makes them clean again.
    dirty: std.AutoHashMapUnmanaged(u64, void) = .empty,
    next: u64 = 1 << 40,
    page: usize = 64,
    quiesced: usize = 0,
    flushed: usize = 0,
    maps: usize = 0,
    unmaps: usize = 0,
    zeros: usize = 0,
    fail_zero: bool = false,
    /// A clear queued and not yet waited for: a stream must never start (or a page change hands) on it.
    zero_pending: bool = false,

    fn of(ctx: *anyopaque) *Record {
        return @ptrCast(@alignCast(ctx));
    }
    fn deinit(r: *Record) void {
        r.mapped.deinit(std.testing.allocator);
        r.placed.deinit(std.testing.allocator);
        r.stale.deinit(std.testing.allocator);
        r.dirty.deinit(std.testing.allocator);
    }
    fn reserve(ctx: *anyopaque, bytes: usize) anyerror!u64 {
        const r = of(ctx);
        defer r.next += bytes;
        return r.next;
    }
    fn free(_: *anyopaque, _: u64, _: usize) void {}
    fn map(ctx: *anyopaque, at: u64, id: u32) anyerror!void {
        const r = of(ctx);
        if (r.mapped.contains(at)) return error.MappedTwice;
        if (r.placed.contains(id)) return error.AliasedPage;
        if (r.stale.contains(id)) return error.StaleTranslation;
        try r.mapped.put(std.testing.allocator, at, id);
        try r.placed.put(std.testing.allocator, id, at);
        _ = r.dirty.remove(at); // a fresh page is zeroed
        r.maps += 1;
    }
    fn unmap(ctx: *anyopaque, at: u64) void {
        const r = of(ctx);
        const id = (r.mapped.fetchRemove(at) orelse @panic("unmapped a page never mapped")).value;
        _ = r.placed.remove(id);
        _ = r.dirty.remove(at);
        r.stale.put(std.testing.allocator, id, {}) catch @panic("oom");
        r.unmaps += 1;
    }
    fn quiesce(ctx: *anyopaque) void {
        of(ctx).quiesced += 1;
        of(ctx).zero_pending = false;
    }
    fn flush(ctx: *anyopaque) void {
        const r = of(ctx);
        r.flushed += 1;
        r.stale.clearRetainingCapacity();
    }
    fn zero(ctx: *anyopaque, at: u64, bytes: usize) anyerror!void {
        const r = of(ctx);
        r.zeros += 1;
        if (r.fail_zero) return error.DeviceLost;
        r.zero_pending = true;
        var a = at;
        while (a < at + bytes) : (a += r.page) {
            if (!r.mapped.contains(a)) return error.ZeroedUnmapped;
            _ = r.dirty.remove(a);
        }
    }
    /// A stream wrote every page it grew into on `s`.
    fn touchGrown(r: *Record, s: *const Slot) !void {
        for (s.grown.items) |p| try r.dirty.put(std.testing.allocator, s.base + p * 64, {});
    }
    fn mapper(r: *Record) Mapper {
        return .{ .ctx = r, .reserve = reserve, .free = free, .map = map, .unmap = unmap, .quiesce = quiesce, .flush = flush, .zero = zero };
    }
};

/// Two sparse layers of two KV heads, 64-byte pages: a K head's 32 positions a page, a pooled page 128 positions.
fn testLayout() cache.Layout {
    return .{
        .sparse = 2,
        .linear = 1,
        .act = 2,
        .cap = 256,
        .raw_cap = 8,
        .kv_bytes = 2 * 256 * 1 * 2,
        .raw_bytes = 8 * 2 * 2,
        .pooled_bytes = (256 / 4 + 1) * 2 * 2,
        .conv_bytes = 48,
        .state_bytes = 64,
        .tail_rows = 2,
        .tail_bytes = 16,
        .kv_heads = 2,
        .head_dim = 1,
        .index_dim = 2,
        .ratio = 4,
    };
}

test "a slot maps its fixed runs at once and a growing run's pages as positions reach them" {
    const l = testLayout();
    var rec: Record = .{};
    defer rec.deinit();
    const s = try Shared.init(std.testing.allocator, 128, 64, rec.mapper());
    defer s.deinit();
    const slot = try Slot.init(s, l);
    const fixed = pagesFor(l, 0, 64);
    try std.testing.expectEqual(fixed, rec.mapped.count());
    try std.testing.expect(pagesFor(l, 1, 64) > fixed and pagesFor(l, l.cap, 64) * 64 >= l.bytes());
    for ([_]usize{ 1, 31, 32, 33, 100, 255, 256 }) |len| {
        const before = rec.mapped.count();
        const want = slot.need(len);
        try slot.cover(len);
        try std.testing.expectEqual(before + want, rec.mapped.count());
        try std.testing.expectEqual(pagesFor(l, len, 64), rec.mapped.count());
        try std.testing.expect(slot.covered >= len and slot.need(len) == 0);
    }
    const settled = rec.quiesced;
    slot.release();
    try std.testing.expectEqual(fixed, rec.mapped.count());
    try std.testing.expectEqual(settled + 1, rec.quiesced);
    try std.testing.expectEqual(@as(usize, 1), rec.flushed);
    slot.deinit();
    try std.testing.expectEqual(@as(usize, 0), rec.mapped.count());
    try std.testing.expect(s.pool.idle());
}

test "a stream waits (LaneMemory) for the pages its reply needs until another stream's go back" {
    const l = testLayout();
    var rec: Record = .{};
    defer rec.deinit();
    const fixed = pagesFor(l, 0, 64);
    const full = pagesFor(l, l.cap, 64) - fixed;
    const s = try Shared.init(std.testing.allocator, 2 * fixed + full + full / 2, 64, rec.mapper());
    defer s.deinit();
    s.most = s.pool.total() - 2 * fixed;
    const a = try Slot.init(s, l);
    defer a.deinit();
    const b = try Slot.init(s, l);
    defer b.deinit();
    try a.admit(l.cap, 40);
    try std.testing.expectEqual(pagesFor(l, 40, 64), rec.mapped.count() - fixed);
    try std.testing.expectError(error.LaneMemory, b.admit(l.cap, 40));
    try b.admit(64, 40); // a short reply still fits beside it
    b.release();
    s.most = 1;
    try std.testing.expectError(error.KvPoolTooSmall, b.admit(l.cap, 1));
    s.most = s.pool.total() - 2 * fixed;
    a.release();
    try b.admit(l.cap, 200);
    try std.testing.expectEqual(2 * fixed + growPages(l, 200), rec.mapped.count());
    b.release();
    try std.testing.expectEqual(s.pool.total() - 2 * fixed, s.pool.available());
}

fn growPages(l: cache.Layout, len: usize) usize {
    return pagesFor(l, len, 64) - pagesFor(l, 0, 64);
}

test "the served layout: 10 sparse layers' 262208 positions on 2 MiB pages" {
    const l: cache.Layout = .{
        .sparse = 10,
        .linear = 30,
        .act = 2,
        .cap = 262208,
        .raw_cap = 20,
        .kv_bytes = 2 * 262208 * 256 * 2,
        .raw_bytes = 20 * 128 * 2,
        .pooled_bytes = (262208 / 4 + 1) * 128 * 2,
        .conv_bytes = 3 * 8192 * 4,
        .state_bytes = 32 * 128 * 128 * 4,
        .tail_rows = 6,
        .tail_bytes = 6 * 4096 * 2,
        .kv_heads = 2,
        .head_dim = 256,
        .index_dim = 128,
        .ratio = 4,
    };
    const page = 2 << 20;
    const full = pagesFor(l, l.cap, page);
    try std.testing.expect(full * page >= l.bytes() and full * page < l.bytes() + page);
    // a 4K-token stream: one or two pages for each K and V head run and each pooled run, past the fixed ones
    const short = pagesFor(l, 4096, page) - pagesFor(l, 0, page);
    try std.testing.expect(short >= 10 * 5 and short <= 10 * 9);
    try std.testing.expect(pagesFor(l, 0, page) * page < 96 << 20);
}

// ---- TF_R1_PREMAP: pages kept mapped and zeroed across streams (kv_keep.zig) ----

const keep_cfg: kv_keep.Config = .{ .on = true, .per_slot = 64, .total = 128 };

fn keepShared(rec: *Record, count: usize, cfg: kv_keep.Config) !*Shared {
    const s = try Shared.init(std.testing.allocator, count, 64, rec.mapper());
    s.enableKeep(cfg);
    return s;
}

fn expectClean(rec: *const Record) !void {
    try std.testing.expectEqual(@as(usize, 0), rec.dirty.count());
}

test "off (the default): release unmaps every grown page, flushes, zeroes nothing, keeps nothing" {
    const l = testLayout();
    var rec: Record = .{};
    defer rec.deinit();
    const s = try Shared.init(std.testing.allocator, 128, 64, rec.mapper());
    defer s.deinit();
    const slot = try Slot.init(s, l);
    defer slot.deinit();
    const fixed = pagesFor(l, 0, 64);
    try slot.admit(l.cap, 100);
    try rec.touchGrown(slot);
    slot.release();
    try std.testing.expectEqual(fixed, rec.mapped.count());
    try std.testing.expectEqual(@as(usize, 1), rec.flushed);
    try std.testing.expectEqual(@as(usize, 0), rec.zeros);
    try std.testing.expectEqual(@as(usize, 0), slot.keep.len());
}

test "on: release keeps the grown pages mapped and zeroed, no unmap and no flush" {
    const l = testLayout();
    var rec: Record = .{};
    defer rec.deinit();
    const s = try keepShared(&rec, 128, keep_cfg);
    defer s.deinit();
    const slot = try Slot.init(s, l);
    defer slot.deinit();
    const fixed = pagesFor(l, 0, 64);
    try slot.admit(l.cap, 100);
    const grown = pagesFor(l, 100, 64) - fixed;
    try std.testing.expect(grown > 3);
    try rec.touchGrown(slot);
    const unmaps = rec.unmaps;
    slot.release();
    try std.testing.expect(!rec.zero_pending); // the clears were waited for before release returned
    try std.testing.expectEqual(unmaps, rec.unmaps);
    try std.testing.expectEqual(@as(usize, 0), rec.flushed);
    try std.testing.expectEqual(grown, slot.keep.len());
    try std.testing.expectEqual(grown, s.ledger.held);
    try std.testing.expectEqual(fixed + grown, rec.mapped.count());
    // every kept page was zeroed again, and in fewer calls than pages (adjacent pages go in one)
    var dirty_grown: usize = 0;
    var it = rec.dirty.iterator();
    while (it.next()) |e| dirty_grown += @intFromBool(slot.ids[(e.key_ptr.* - slot.base) / 64] != none and slot.keep.has(@intCast((e.key_ptr.* - slot.base) / 64)));
    try std.testing.expectEqual(@as(usize, 0), dirty_grown);
    try std.testing.expect(rec.zeros >= 1 and rec.zeros <= grown);
    // the stream's pages stay out of the pool's free list while kept
    try std.testing.expect(!s.pool.idle());
}

test "on: the next stream finds its pages mapped and zeroed: no map, no zeroing, no quiesce on the way in" {
    const l = testLayout();
    var rec: Record = .{};
    defer rec.deinit();
    const s = try keepShared(&rec, 128, keep_cfg);
    defer s.deinit();
    const slot = try Slot.init(s, l);
    defer slot.deinit();
    try slot.admit(l.cap, 100);
    try rec.touchGrown(slot);
    slot.release();
    const maps = rec.maps;
    const zeros = rec.zeros;
    const q = rec.quiesced;
    try slot.admit(l.cap, 100);
    try std.testing.expectEqual(maps, rec.maps);
    try std.testing.expectEqual(zeros, rec.zeros);
    try std.testing.expectEqual(q, rec.quiesced);
    try std.testing.expectEqual(@as(usize, 0), slot.keep.len());
    try std.testing.expectEqual(@as(usize, 0), s.ledger.held);
    try expectClean(&rec);
    try std.testing.expect(slot.covered >= 100 and slot.need(100) == 0);
    // and it ends like any stream: kept again, nothing leaks
    slot.release();
    try std.testing.expectEqual(pagesFor(l, 100, 64) - pagesFor(l, 0, 64), slot.keep.len());
}

test "on: a longer next stream adopts the kept pages and maps only the rest; a shorter one leaves some kept" {
    const l = testLayout();
    var rec: Record = .{};
    defer rec.deinit();
    const s = try keepShared(&rec, 128, keep_cfg);
    defer s.deinit();
    const slot = try Slot.init(s, l);
    defer slot.deinit();
    const fixed = pagesFor(l, 0, 64);
    try slot.admit(l.cap, 100);
    slot.release();
    const kept100 = slot.keep.len();
    const maps = rec.maps;
    try slot.admit(l.cap, 200);
    try std.testing.expectEqual(pagesFor(l, 200, 64) - pagesFor(l, 100, 64), rec.maps - maps);
    try std.testing.expectEqual(@as(usize, 0), slot.keep.len());
    slot.release();
    try std.testing.expectEqual(pagesFor(l, 200, 64) - fixed, slot.keep.len());
    try slot.admit(l.cap, 40); // fewer pages than kept
    try std.testing.expect(slot.keep.len() > 0 and slot.keep.len() < pagesFor(l, 200, 64) - fixed);
    try std.testing.expect(kept100 > 0);
    try std.testing.expectEqual(pagesFor(l, 200, 64) - fixed, slot.keep.len() + (pagesFor(l, 40, 64) - fixed));
    try expectClean(&rec);
}

test "on: the per-slot and the total cap bound what is kept, the rest is unmapped and flushed once" {
    const l = testLayout();
    var rec: Record = .{};
    defer rec.deinit();
    const s = try keepShared(&rec, 256, .{ .on = true, .per_slot = 3, .total = 4 });
    defer s.deinit();
    const a = try Slot.init(s, l);
    defer a.deinit();
    const b = try Slot.init(s, l);
    defer b.deinit();
    try a.admit(l.cap, 200);
    try b.admit(l.cap, 200);
    const fixed = pagesFor(l, 0, 64);
    const unmaps = rec.unmaps;
    a.release();
    try std.testing.expectEqual(@as(usize, 3), a.keep.len());
    try std.testing.expectEqual(pagesFor(l, 200, 64) - fixed - 3, rec.unmaps - unmaps);
    try std.testing.expectEqual(@as(usize, 1), rec.flushed);
    b.release();
    try std.testing.expectEqual(@as(usize, 1), b.keep.len()); // 4 in total
    try std.testing.expectEqual(@as(usize, 4), s.ledger.held);
    try std.testing.expectEqual(@as(usize, 2), rec.flushed);
    try std.testing.expectEqual(2 * fixed + 4, rec.mapped.count());
}

test "on: kept pages never block another stream: its promise takes them back, flush before any id maps again" {
    const l = testLayout();
    var rec: Record = .{};
    defer rec.deinit();
    const fixed = pagesFor(l, 0, 64);
    const full = pagesFor(l, l.cap, 64) - fixed;
    // room for two fixed parts and exactly one full-length stream
    const s = try keepShared(&rec, 2 * fixed + full, keep_cfg);
    defer s.deinit();
    s.most = s.pool.total() - 2 * fixed;
    const a = try Slot.init(s, l);
    defer a.deinit();
    const b = try Slot.init(s, l);
    defer b.deinit();
    try a.admit(l.cap, l.cap); // a holds every page there is
    try rec.touchGrown(a);
    a.release();
    try std.testing.expect(a.keep.len() > 0);
    try std.testing.expect(s.pool.available() < full);
    const flushed = rec.flushed;
    try b.admit(l.cap, 200); // needs pages only a's kept ones can give
    try std.testing.expect(rec.flushed > flushed);
    try std.testing.expect(a.keep.len() < pagesFor(l, l.cap, 64) - fixed);
    try expectClean(&rec);
    b.release();
    // every id is mapped at most once, whoever holds it now: Record would have failed the map otherwise
    var seen = std.AutoHashMapUnmanaged(u32, void).empty;
    defer seen.deinit(std.testing.allocator);
    var it = rec.mapped.iterator();
    while (it.next()) |e| try std.testing.expect((try seen.fetchPut(std.testing.allocator, e.value_ptr.*, {})) == null);
}

test "on: a stream that cannot get its pages even with every kept page back still waits (LaneMemory)" {
    const l = testLayout();
    var rec: Record = .{};
    defer rec.deinit();
    const fixed = pagesFor(l, 0, 64);
    const full = pagesFor(l, l.cap, 64) - fixed;
    const s = try keepShared(&rec, 2 * fixed + full + full / 2, keep_cfg);
    defer s.deinit();
    s.most = s.pool.total() - 2 * fixed;
    const a = try Slot.init(s, l);
    defer a.deinit();
    const b = try Slot.init(s, l);
    defer b.deinit();
    try a.admit(l.cap, 40); // promises a full reply
    try std.testing.expectError(error.LaneMemory, b.admit(l.cap, 40));
    try std.testing.expectEqual(@as(usize, 0), b.keep.len());
}

test "on: a slot's own kept pages count as its own: they are not dropped before its promise, only if it fails" {
    const l = testLayout();
    var rec: Record = .{};
    defer rec.deinit();
    const fixed = pagesFor(l, 0, 64);
    const full = pagesFor(l, l.cap, 64) - fixed;
    const s = try keepShared(&rec, 2 * fixed + full, keep_cfg);
    defer s.deinit();
    s.most = s.pool.total() - 2 * fixed;
    const a = try Slot.init(s, l);
    defer a.deinit();
    const b = try Slot.init(s, l);
    defer b.deinit();
    try a.admit(l.cap, 100);
    a.release();
    const kept = a.keep.len();
    const maps = rec.maps;
    try a.admit(l.cap, 100); // full promise, the kept pages are what it already holds
    try std.testing.expectEqual(maps, rec.maps);
    try std.testing.expectEqual(@as(usize, 0), a.keep.len());
    try std.testing.expect(kept > 0);
    a.release();
    // a long reply on the other slot needs a's kept pages back, and gets them
    try b.admit(l.cap, 100);
    try std.testing.expectEqual(@as(usize, 0), a.keep.len());
    b.release();
}

test "on: deinit of a slot with kept pages unmaps them, flushes, returns every page to the pool" {
    const l = testLayout();
    var rec: Record = .{};
    defer rec.deinit();
    const s = try keepShared(&rec, 128, keep_cfg);
    defer s.deinit();
    const slot = try Slot.init(s, l);
    try slot.admit(l.cap, 100);
    slot.release();
    try std.testing.expect(slot.keep.len() > 0);
    slot.deinit();
    try std.testing.expectEqual(@as(usize, 0), rec.mapped.count());
    try std.testing.expectEqual(@as(usize, 0), s.ledger.held);
    try std.testing.expect(rec.flushed >= 1);
    try std.testing.expect(s.pool.idle());
}

test "on: growing during a stream (verify windows) adopts or maps as before" {
    const l = testLayout();
    var rec: Record = .{};
    defer rec.deinit();
    const s = try keepShared(&rec, 128, keep_cfg);
    defer s.deinit();
    const slot = try Slot.init(s, l);
    defer slot.deinit();
    try slot.admit(l.cap, 40);
    slot.release();
    try slot.admit(l.cap, 40);
    for ([_]usize{ 41, 90, 160, 256 }) |len| {
        try slot.cover(len);
        try std.testing.expectEqual(pagesFor(l, len, 64), rec.mapped.count());
        try std.testing.expect(slot.need(len) == 0);
    }
    try expectClean(&rec);
    slot.release();
}

test "on: a failed clear keeps nothing: every grown page is unmapped and flushed as without the switch" {
    const l = testLayout();
    var rec: Record = .{ .fail_zero = true };
    defer rec.deinit();
    const s = try keepShared(&rec, 128, keep_cfg);
    defer s.deinit();
    const slot = try Slot.init(s, l);
    defer slot.deinit();
    try slot.admit(l.cap, 100);
    slot.release();
    try std.testing.expectEqual(@as(usize, 0), slot.keep.len());
    try std.testing.expectEqual(@as(usize, 0), s.ledger.held);
    try std.testing.expectEqual(pagesFor(l, 0, 64), rec.mapped.count());
    try std.testing.expectEqual(@as(usize, 1), rec.flushed);
    try slot.admit(l.cap, 100); // and the slot works again
    try std.testing.expectEqual(pagesFor(l, 100, 64), rec.mapped.count());
}

test "on: another slot's promise leaves a pinned (admitting) slot's kept pages alone and takes the others'" {
    const l = testLayout();
    var rec: Record = .{};
    defer rec.deinit();
    const fixed = pagesFor(l, 0, 64);
    const full = pagesFor(l, l.cap, 64) - fixed;
    const s = try keepShared(&rec, 2 * fixed + full, keep_cfg);
    defer s.deinit();
    s.most = s.pool.total() - 2 * fixed;
    const a = try Slot.init(s, l);
    defer a.deinit();
    const b = try Slot.init(s, l);
    defer b.deinit();
    try a.admit(l.cap, 100);
    a.release();
    try b.admit(60, 40); // a short reply: no reach into a's kept pages
    b.release();
    const kept_a = a.keep.len();
    try std.testing.expect(kept_a > 0 and b.keep.len() > 0);
    try std.testing.expect(s.pool.available() < full - kept_a); // a's full promise must reach into b's kept pages
    const maps = rec.maps;
    try a.admit(l.cap, 100);
    try std.testing.expectEqual(maps, rec.maps); // a kept its own pages
    try std.testing.expectEqual(@as(usize, 0), a.keep.len());
    try std.testing.expect(b.keep.len() < pagesFor(l, 40, 64));
    try expectClean(&rec);
}

test "on: pages left kept by an earlier stream count against the slot's cap at the next release" {
    const l = testLayout();
    var rec: Record = .{};
    defer rec.deinit();
    const s = try keepShared(&rec, 256, .{ .on = true, .per_slot = 5, .total = 100 });
    defer s.deinit();
    const slot = try Slot.init(s, l);
    defer slot.deinit();
    try slot.admit(l.cap, 200);
    slot.release();
    try std.testing.expectEqual(@as(usize, 5), slot.keep.len());
    try slot.admit(l.cap, 100); // adopts some, maps the rest, leaves some kept
    const left = slot.keep.len();
    slot.release();
    try std.testing.expect(slot.keep.len() <= 5);
    try std.testing.expectEqual(slot.keep.len(), s.ledger.held);
    try std.testing.expect(left <= 5);
}
