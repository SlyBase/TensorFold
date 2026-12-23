//! Muse Glimmer 1.5 lanes.Backend: chunked prefill, paged KV pool, exact verify, prompt snapshots.
const std = @import("std");
const cuda = @import("cuda");
const lanes = @import("lanes");
const kv = @import("core").kv_pool;
const c = @import("config.zig");
const kern = @import("kernels.zig");
const mdl = @import("model.zig");
const snap = @import("snap.zig");
const vision = @import("muse_glimmer_vision");
const prompts = @import("prompts.zig");
const pickAllowed = @import("grammar.zig").pickAllowed;

const be = lanes.backend;
const Stream = lanes.Stream;
const Pick = cuda.tree_round.Pick;

pub const prompt_rows: usize = mdl.prompt_rows;
pub const round_rows: usize = mdl.round_rows;
pub const max_window: usize = 16;
const ring: usize = 1024;

pub fn pagesFor(prompt: usize, max_new: usize) usize {
    return (prompt + max_new + max_window + kern.page - 1) / kern.page;
}

const Lane = struct {
    slot: usize,
    len: u64 = 0,
    hi: u64 = 0,
    base: u64 = 0,
    rows: std.ArrayList(u32) = .empty,
    last: u64,
    rule: u64,
    sampled: bool = false,
    fill: ?usize = null,
    lease: kv.Lease = .{},
    /// The prompt's image rows from the tower [*, hidden] bf16, and each image's span; freed once prefilled.
    vis: ?cuda.DeviceBuffer = null,
    spans: []vision.splice.Span = &.{},
};

pub const Backend = struct {
    gpa: std.mem.Allocator,
    d: *const cuda.Driver,
    m: *mdl.Model,
    k: *const kern.Kernels,
    s: cuda.Stream,
    lanes: std.AutoHashMapUnmanaged(*const Stream, Lane) = .empty,
    free: []bool,
    tok: cuda.DeviceBuffer,
    picks: cuda.DeviceBuffer,
    greedy: []bool,
    meta: cuda.DeviceBuffer,
    slot_bufs: []cuda.DeviceBuffer,
    next: u64 = 0,
    pool: ?kv.Pool = null,
    /// Structured output's allowed-token bits for a round's sampled rows, allocated on the first grammar.
    bits: ?cuda.DeviceBuffer = null,
    /// The image tower when served with --vision; a request with images is refused without it.
    tower: ?*vision.Tower = null,

    pub fn openBytes(slots: usize) usize {
        return (ring + round_rows) * (4 + @sizeOf(Pick)) + round_rows * 16 + slots * (c.vocab * 2 + @sizeOf(cuda.sample.Rule));
    }

    pub fn init(gpa: std.mem.Allocator, d: *const cuda.Driver, m: *mdl.Model, k: *const kern.Kernels, s: cuda.Stream) !Backend {
        const free = try gpa.alloc(bool, m.slotCap());
        errdefer gpa.free(free);
        @memset(free, true);
        const greedy = try gpa.alloc(bool, ring + round_rows);
        errdefer gpa.free(greedy);
        @memset(greedy, true);
        var tok = try cuda.DeviceBuffer.alloc(d, (ring + round_rows) * 4);
        errdefer tok.free();
        var picks = try cuda.DeviceBuffer.alloc(d, (ring + round_rows) * @sizeOf(Pick));
        errdefer picks.free();
        var meta = try cuda.DeviceBuffer.alloc(d, round_rows * 16);
        errdefer meta.free();
        const bufs = try gpa.alloc(cuda.DeviceBuffer, 2 * m.slotCap());
        errdefer gpa.free(bufs);
        var made: usize = 0;
        errdefer for (bufs[0..made]) |*b| b.free();
        for (bufs, 0..) |*b, i| {
            b.* = try cuda.DeviceBuffer.alloc(d, if (i % 2 == 0) c.vocab * 2 else @sizeOf(cuda.sample.Rule));
            made += 1;
        }
        return .{
            .gpa = gpa,
            .d = d,
            .m = m,
            .k = k,
            .s = s,
            .free = free,
            .tok = tok,
            .picks = picks,
            .greedy = greedy,
            .meta = meta,
            .slot_bufs = bufs,
        };
    }

    pub fn attach(x: *Backend, extra: u32, pages: usize) !void {
        if (x.pool != null) return error.BadAttach;
        var pool = try kv.Pool.init(x.gpa, @intCast(pages), x.m.pageBytes());
        errdefer pool.deinit();
        try x.m.attach(x.s, extra, pages);
        x.pool = pool;
    }

    pub fn admits(x: *const Backend, prompt: u32, max_new: u32) bool {
        if (!x.fitsContext(prompt, max_new)) return true;
        if (x.freeSlot() == null) return false;
        if (x.pool) |*p| return p.fits(pagesFor(prompt, max_new));
        return true;
    }

    pub fn deinit(x: *Backend) void {
        var it = x.lanes.valueIterator();
        while (it.next()) |l| {
            if (x.pool) |*p| p.finish(&l.lease);
            x.clearImages(l);
            l.rows.deinit(x.gpa);
        }
        x.lanes.deinit(x.gpa);
        if (x.pool) |*p| p.deinit();
        if (x.bits) |*b| b.free();
        for (x.slot_bufs) |*b| b.free();
        x.gpa.free(x.slot_bufs);
        x.meta.free();
        x.picks.free();
        x.tok.free();
        x.gpa.free(x.greedy);
        x.gpa.free(x.free);
    }

    pub fn backend(x: *Backend) be.Backend {
        return .{ .ptr = x, .vtable = &vtable, .chunk_invariant = true }; // a cut anywhere gives the same rows
    }

    const vtable: be.Backend.VTable = .{
        .prefill = prefill,
        .prefill_step = prefillStep,
        .prefill_many = prompts.prefillMany,
        .many_rows = prompts.many_rows,
        .many_streams = prompts.many_streams,
        .first = first,
        .first_masked = firstMasked,
        .queue = queue,
        .read = read,
        .verify = verify,
        .keep = keep,
        .draft = draft,
        .release = release,
        .prepare_features = prepareFeatures,
        .features = features,
        .reports_fill = true,
    };

    pub fn facts(x: *const Backend) lanes.Model {
        return .{
            .exact_width = max_window,
            .gpu_tokens = false,
            .mtp = false,
            .speculate = false,
            .hidden_rows = true,
            .batch_rows = round_rows,
            .max_streams = @intCast(@min(x.m.slotCap(), round_rows)),
        };
    }

    pub fn self(ptr: *anyopaque) *Backend {
        return @ptrCast(@alignCast(ptr));
    }

    fn upload(x: *Backend, dst: u64, bytes: []const u8) !void {
        try cuda.copy_source.enqueue(x.d, dst, bytes, x.s);
    }

    /// A row's allowed-token words (lanes/grammar.zig: token t at bit t % 32 of word t / 32).
    const words = (c.vocab + 31) / 32;

    /// A window's grammar rows at row `row` of the bits on the device, for a sampled draw.
    fn putBits(x: *Backend, row: usize, masks: []const u32) !u64 {
        if (row * words + masks.len > round_rows * words) return error.InvalidGrammarMasks;
        if (x.bits == null) x.bits = try cuda.DeviceBuffer.alloc(x.d, round_rows * words * 4);
        const dst = x.bits.?.ptr + row * words * 4;
        try x.upload(dst, std.mem.sliceAsBytes(masks));
        return dst;
    }

    /// Rows [row0, row0 + rows) into entries [at, at + rows); a grammar masks sampled rows, greedy ones go to pickRows.
    fn drawRows(x: *Backend, l: *const Lane, logits: u64, row0: usize, rows: usize, position0: u64, at: usize, meta_at: usize, masks: []const u32, bits_row: usize) !void {
        const v = c.vocab;
        const src = logits + row0 * v * 2;
        if (masks.len != 0 and masks.len != rows * words) return error.InvalidGrammarMasks;
        @memset(x.greedy[at..][0..rows], !l.sampled);
        if (!l.sampled) {
            if (masks.len != 0) return x.pickRows(src, rows, masks, at);
            return x.k.round.argmax(x.s, src, x.picks.ptr + at * @sizeOf(Pick), rows, v, v);
        }
        if (masks.len != 0) {
            var a: cuda.Args = .{};
            a.add(src);
            a.add(@as(u32, v));
            a.add(try x.putBits(bits_row, masks));
            a.add(@as(u32, words));
            try cuda.launch.launch(x.k.grammar_mask, .{ .grid = .{ .x = @intCast(rows) }, .block = .{ .x = 256 } }, x.s, &a);
        }
        const meta = [4]i32{ @intCast(position0 - 1), 0, 0, 0 };
        const mp = x.meta.ptr + meta_at * 16;
        try x.upload(mp, std.mem.asBytes(&meta));
        try x.k.draws.draw(x.s, src, v, l.rule, mp, 0, x.tok.ptr + at * 4, rows, null, null);
    }

    /// Greedy grammar rows read back and picked on the host, as the argmax kernel reports a masked -inf as non-finite.
    fn pickRows(x: *Backend, src: u64, rows: usize, masks: []const u32, at: usize) !void {
        if (rows > max_window) return error.WindowTooWide;
        const row = try x.gpa.alloc(u16, c.vocab);
        defer x.gpa.free(row);
        var picked: [max_window]u32 = undefined;
        try x.s.synchronize();
        for (0..rows) |r| {
            try cuda.memory.download(x.d, src + r * c.vocab * 2, std.mem.sliceAsBytes(row));
            picked[r] = try pickAllowed(row, masks[r * words ..][0..words]);
        }
        try x.upload(x.tok.ptr + at * 4, std.mem.sliceAsBytes(picked[0..rows]));
        @memset(x.greedy[at..][0..rows], false);
    }

    fn tokens(x: *Backend, at: usize, out: []u32) !void {
        try x.s.synchronize();
        var picks: [round_rows]Pick = undefined;
        try x.tok.download(at * 4, std.mem.sliceAsBytes(out));
        try x.picks.download(at * @sizeOf(Pick), std.mem.sliceAsBytes(picks[0..out.len]));
        for (out, picks[0..out.len], x.greedy[at..][0..out.len]) |*t, p, g| if (g) {
            if (p.nonfinite != 0) return error.NonFiniteLogits;
            t.* = p.token;
        };
    }

    pub fn saveState(x: *Backend, owner: ?*anyopaque, at: u32) !*snap.Saved {
        const s: *const Stream = @ptrCast(@alignCast(owner orelse return error.NoOwner));
        const l = x.lanes.getPtr(s) orelse return error.UnknownStream;
        if ((l.fill orelse l.len) != at) return error.NotAtMark;
        const saved = try snap.save(x.gpa, x.m, x.s, l.slot, at);
        return saved;
    }

    pub fn restoreState(x: *Backend, owner: ?*anyopaque, k: *const snap.Saved) !void {
        const s: *const Stream = @ptrCast(@alignCast(owner orelse return error.NoOwner));
        const l = x.lanes.getPtr(s) orelse return error.UnknownStream;
        try snap.restore(x.m, x.s, l.slot, k);
        l.len = k.at;
        l.hi = k.at;
    }

    pub fn dropState(x: *Backend, k: *snap.Saved) void {
        snap.drop(x.gpa, k);
    }

    fn freeSlot(x: *const Backend) ?usize {
        return std.mem.indexOfScalar(bool, x.free[0..x.m.slots], true);
    }

    fn fitsContext(x: *const Backend, prompt: usize, max_new: usize) bool {
        return prompt + max_new + max_window <= x.m.context;
    }

    const Map = struct {
        x: *Backend,
        slot: usize,
        fn write(ctx: *anyopaque, ids: []const u32, from: usize) anyerror!void {
            const m: *const Map = @ptrCast(@alignCast(ctx));
            try m.x.m.mapPages(m.x.s, m.slot, ids[from..], from);
        }
    };

    fn takeSlot(x: *Backend, lease: *kv.Lease, prompt: usize, max_new: usize) !usize {
        const slot = x.freeSlot() orelse return error.NoFreeSlot;
        const p = if (x.pool) |*p| p else return slot;
        const n = pagesFor(prompt, max_new);
        try p.promise(lease, n);
        errdefer p.finish(lease);
        var map: Map = .{ .x = x, .slot = slot };
        try p.cover(lease, n, .{ .ctx = &map, .write = Map.write });
        return slot;
    }

    pub fn dropLane(x: *Backend, s: *const Stream) void {
        if (x.lanes.fetchRemove(s)) |kv_entry| {
            var l = kv_entry.value;
            if (x.pool) |*p| {
                x.m.unmapPages(x.s, l.slot);
                p.finish(&l.lease);
            }
            x.clearImages(&l);
            l.rows.deinit(x.gpa);
            x.free[l.slot] = true;
        }
    }

    pub fn opening(x: *Backend, s: *Stream) !*Lane {
        const p = s.prompt();
        if (p.len == 0) return error.EmptyPrompt;
        if (s.images.len > 0 and x.tower == null) return error.MuseGlimmerTextOnly;
        if (!x.fitsContext(p.len, s.max_new)) return error.PastContext;
        const got = try x.lanes.getOrPut(x.gpa, s);
        if (!got.found_existing) {
            var lease: kv.Lease = .{};
            const slot = x.takeSlot(&lease, p.len, s.max_new) catch |e| {
                x.lanes.removeByPtr(got.key_ptr);
                return e;
            };
            x.free[slot] = false;
            got.value_ptr.* = .{
                .slot = slot,
                .last = x.slot_bufs[2 * slot].ptr,
                .rule = x.slot_bufs[2 * slot + 1].ptr,
                .lease = lease,
            };
        }
        const l = got.value_ptr;
        l.sampled = false;
        if (cuda.sample.ruleFor(s.sampling)) |r| {
            try x.upload(l.rule, std.mem.asBytes(&r));
            l.sampled = true;
        }
        s.cached = 0;
        l.fill = x.resumeAt(s, l, p.len);
        s.fill_at.store(@intCast(l.fill.?), .monotonic);
        try x.encodeImages(s, l);
        return l;
    }

    /// The prompt's images through the tower into the lane's rows; images inside the restored prefix are skipped.
    fn encodeImages(x: *Backend, s: *Stream, l: *Lane) !void {
        x.clearImages(l);
        if (s.images.len == 0) return;
        const t = x.tower orelse return error.MuseGlimmerTextOnly;
        const placed = try x.gpa.alloc(vision.splice.Placed, s.images.len);
        defer x.gpa.free(placed);
        for (s.images, placed) |im, *pl| pl.* = .{ .at = im.at, .tokens = im.tokens };
        const spans = try x.gpa.alloc(vision.splice.Span, s.images.len);
        errdefer x.gpa.free(spans);
        _ = try vision.splice.plan(spans, placed, s.prompt(), t.c.image_token_id, std.math.maxInt(u32));
        const last = spans[spans.len - 1];
        const row_bytes: u64 = c.hidden * 2;
        var buf = try cuda.DeviceBuffer.alloc(x.d, (@as(u64, last.src_row) + last.count) * row_bytes);
        errdefer buf.free();
        const from = l.fill orelse 0;
        for (s.images, spans) |im, sp| {
            if (sp.pos + sp.count <= from) continue;
            if (t.tokensOf(im.gh, im.gw) != sp.count) return error.ImageRowsMismatch;
            const got = try t.encode(x.s, im.pixels, im.gh, im.gw, buf.ptr + sp.src_row * row_bytes);
            if (got != sp.count) return error.ImageRowsMismatch;
        }
        l.vis = buf;
        l.spans = spans;
    }

    /// The lane's image rows go once the stream has drained the copies that read them.
    fn clearImages(x: *Backend, l: *Lane) void {
        if (l.vis) |*b| {
            cuda.completion.drain(x.d, x.s, "Muse Glimmer image rows freed before their copies drained");
            b.free();
        }
        l.vis = null;
        x.gpa.free(l.spans);
        l.spans = &.{};
    }

    fn resumeAt(x: *Backend, s: *Stream, l: *Lane, len: usize) usize {
        const saved = s.reuse.saved orelse return 0;
        const k: *const snap.Saved = @ptrCast(@alignCast(saved));
        if (k.at != s.reuse.at or k.at == 0 or k.at >= len) {
            s.reuse_failed = true;
            return 0;
        }
        snap.restore(x.m, x.s, l.slot, k) catch {
            s.reuse_failed = true;
            return 0;
        };
        s.cached = k.at;
        l.hi = k.at;
        // The state kept the tapped rows the DFlash-2 drafter reads (window plus a block); it absorbs them from there.
        if (s.drafts and x.m.n_taps > 0) {
            const from = @max((len - 1) -| (c.sliding_window + 16), k.at - snap.taps(k.at));
            if (from < k.at) s.rebuilt = @intCast(from);
        }
        return k.at;
    }

    fn chunk(x: *Backend, s: *Stream, l: *Lane, cap: u32) !bool {
        const p = s.prompt();
        const at = l.fill.?;
        if (s.isCancelled()) return error.Cancelled;
        var end = @min(p.len, (at / prompt_rows + 1) * prompt_rows);
        if (cap > 0) end = @min(end, at + cap); // the host's row cap: a long fill yields to decoders
        for (s.reuse.marks) |mk| if (mk > at and mk < end) {
            end = mk;
        };
        const done = end == p.len;
        var ch: mdl.Chain = .{ .slot = l.slot, .p0 = at, .tokens = p[at..end] };
        const copies = try x.gpa.alloc(vision.splice.Copy, l.spans.len);
        defer x.gpa.free(copies);
        if (l.vis) |b| ch.images = .{ .rows = b.ptr, .copies = vision.splice.chunkCopies(copies, l.spans, @intCast(at), @intCast(end - at)) };
        try mdl.forward(x.m, x.k, x.s, &.{ch}, true, end - at - 1, @intFromBool(done));
        if (done) try x.d.check(x.d.api.cuMemcpyDtoDAsync_v2(l.last, x.m.s.logits, c.vocab * 2, x.s.handle), "cuMemcpyDtoDAsync");
        s.fill_at.store(@intCast(end), .monotonic);
        l.fill = if (done) null else end;
        if (done) x.clearImages(l);
        l.hi = @max(l.hi, @as(u64, end));
        if (done) l.len = p.len;
        if (s.reuse.hook) |hk| {
            const end_at: u32 = @intCast(end);
            if (std.mem.indexOfScalar(u32, s.reuse.marks, end_at) != null) hk.at(hk.ptr, s, end_at);
        }
        return done;
    }

    fn prefill(ptr: *anyopaque, s: *Stream) anyerror!void {
        const x = self(ptr);
        const l = try x.opening(s);
        errdefer x.dropLane(s);
        while (!try x.chunk(s, l, 0)) {}
    }

    fn prefillStep(ptr: *anyopaque, s: *Stream, max_rows: u32) anyerror!bool {
        const x = self(ptr);
        const going = if (x.lanes.getPtr(s)) |l| l.fill != null else false;
        const l = if (going) x.lanes.getPtr(s).? else try x.opening(s);
        errdefer x.dropLane(s);
        return x.chunk(s, l, max_rows);
    }

    fn handle(x: *Backend) usize {
        const h = x.next;
        x.next += 1;
        return @intCast(h % ring);
    }

    fn first(ptr: *anyopaque, s: *Stream, position: u64) anyerror!u64 {
        const x = self(ptr);
        const l = x.lanes.getPtr(s) orelse return error.UnknownStream;
        if (position != l.len or l.fill != null) return error.PositionMismatch;
        const h = x.next;
        try x.drawRows(l, l.last, 0, 1, position, x.handle(), 0, &.{}, 0);
        return h;
    }

    /// The first draw among `mask`'s allowed tokens, from the prompt's last row.
    fn firstMasked(ptr: *anyopaque, s: *Stream, position: u64, mask: []const u32) anyerror!u64 {
        const x = self(ptr);
        const l = x.lanes.getPtr(s) orelse return error.UnknownStream;
        if (position != l.len or l.fill != null) return error.PositionMismatch;
        if (mask.len != words) return error.InvalidGrammarMasks;
        const h = x.next;
        try x.drawRows(l, l.last, 0, 1, position, x.handle(), 0, mask, 0);
        return h;
    }

    fn value(x: *Backend, feed: be.Feed) !u32 {
        return switch (feed) {
            .value => |v| v,
            .handle => |h| read(x, h),
        };
    }

    fn queue(ptr: *anyopaque, s: *Stream, feed: be.Feed, position: u64) anyerror!u64 {
        const x = self(ptr);
        const l = x.lanes.getPtr(s) orelse return error.UnknownStream;
        const t = try x.value(feed);
        if (position != l.len + 1) return error.PositionMismatch;
        try mdl.forward(x.m, x.k, x.s, &.{.{ .slot = l.slot, .p0 = l.len, .tokens = &.{t} }}, false, 0, 1);
        l.len += 1;
        l.hi = @max(l.hi, l.len);
        const h = x.next;
        try x.drawRows(l, x.m.s.logits, 0, 1, position, x.handle(), 0, &.{}, 0);
        return h;
    }

    fn read(ptr: *anyopaque, h: u64) anyerror!u32 {
        const x = self(ptr);
        if (h >= x.next or x.next - h > ring) return error.NoSuchToken;
        var out: [1]u32 = undefined;
        try x.tokens(@intCast(h % ring), &out);
        return out[0];
    }

    fn verify(ptr: *anyopaque, windows: []const be.Window, out: []be.Verified) anyerror!void {
        const x = self(ptr);
        const chains = try x.gpa.alloc(mdl.Chain, windows.len);
        defer x.gpa.free(chains);
        var total: usize = 0;
        for (windows, chains) |w, *ch| {
            if (w.held != 0) return error.NoHeldDrafts;
            if (w.parents != null) return error.ChainsOnly;
            if (w.masks.len != 0 and w.masks.len != w.rows() * words) return error.InvalidGrammarMasks;
            const l = x.lanes.getPtr(w.stream) orelse return error.UnknownStream;
            if (w.rows() > max_window) return error.WindowTooWide;
            l.base = l.len;
            l.rows.clearRetainingCapacity();
            try l.rows.append(x.gpa, w.pending);
            try l.rows.appendSlice(x.gpa, w.tokens);
            for (w.positions, 0..) |pos, r| if (pos != l.base + r + 1) return error.PositionMismatch;
            ch.* = .{ .slot = l.slot, .p0 = l.base, .tokens = l.rows.items };
            total += l.rows.items.len;
        }
        if (total > round_rows) return error.RoundTooWide;
        const fuse_sc = chains.len > 1 and blk: {
            for (windows) |w| {
                const l = x.lanes.getPtr(w.stream).?;
                if (l.sampled or w.masks.len != 0) break :blk false;
            }
            break :blk true;
        };
        try mdl.forwardEx(x.m, x.k, x.s, chains, false, 0, total, fuse_sc);
        var at: usize = 0;
        if (fuse_sc) {
            @memset(x.greedy[ring..][0..total], true);
            const v = c.vocab;
            try x.k.round.argmaxSoftcap(x.s, x.m.s.logits, x.picks.ptr + ring * @sizeOf(Pick), total, v, v, x.m.w.config.final_logit_softcapping);
        } else {
            var i: usize = 0;
            while (i < windows.len) {
                const l = x.lanes.getPtr(windows[i].stream).?;
                if (!l.sampled and windows[i].masks.len == 0) {
                    const start = at;
                    while (i < windows.len) : (i += 1) {
                        const wl = x.lanes.getPtr(windows[i].stream).?;
                        if (wl.sampled or windows[i].masks.len != 0) break;
                        at += wl.rows.items.len;
                    }
                    const run = at - start;
                    @memset(x.greedy[ring + start ..][0..run], true);
                    const v = c.vocab;
                    try x.k.round.argmax(x.s, x.m.s.logits + start * v * 2, x.picks.ptr + (ring + start) * @sizeOf(Pick), run, v, v);
                } else {
                    try x.drawRows(l, x.m.s.logits, at, l.rows.items.len, windows[i].positions[0], ring + at, i, windows[i].masks, at);
                    at += l.rows.items.len;
                    i += 1;
                }
            }
        }
        var got: [round_rows]u32 = undefined;
        try x.tokens(ring, got[0..total]);
        at = 0;
        for (windows, out) |w, o| {
            const l = x.lanes.getPtr(w.stream).?;
            const n = l.rows.items.len;
            @memcpy(o.sampled[0..n], got[at..][0..n]);
            @memcpy(o.drafts[0 .. n - 1], l.rows.items[1..]);
            l.len = l.base + n;
            l.hi = @max(l.hi, l.len);
            at += n;
        }
    }

    fn keep(ptr: *anyopaque, windows: []const be.Window, paths: []const []const u32) anyerror!void {
        const x = self(ptr);
        for (windows, paths) |w, path| {
            const l = x.lanes.getPtr(w.stream) orelse return error.UnknownStream;
            if (path.len == 0 or path.len > l.rows.items.len) return error.BadKeepPath;
            for (path, 0..) |idx, i| if (idx != i) return error.ChainsOnly;
            l.len = l.base + path.len;
        }
    }

    fn draft(_: *anyopaque, requests: []const be.DraftRequest) anyerror!void {
        for (requests) |r| if (r.depth != 0 or r.lanes != null) return error.NoDraftHead;
    }

    fn prepareFeatures(ptr: *anyopaque, taps: []const u32) anyerror!void {
        const x = self(ptr);
        if (x.lanes.count() != 0) return error.TapsAfterStreams;
        try x.m.setTaps(x.s, taps);
    }

    fn features(ptr: *anyopaque, s: *Stream, taps: []const u32, start: u64, count: u32) anyerror!be.Features {
        const x = self(ptr);
        if (taps.len != x.m.n_taps or !std.mem.eql(u32, taps, x.m.taps[0..x.m.n_taps])) return error.TapsMismatch;
        const l = x.lanes.getPtr(s) orelse return error.UnknownStream;
        const at = x.m.tapRing(l.slot) orelse return error.NoTaps;
        const held_from = l.hi -| mdl.tap_rows;
        if (count == 0 or start + count > l.hi or start + count <= held_from) return error.RowsNotHeld;
        return .{ .buffer = at, .offset = start, .rows = count, .row_bytes = @intCast(x.m.tapRowBytes()), .space = .device, .dtype = .bf16 };
    }

    fn release(ptr: *anyopaque, s: *Stream) void {
        self(ptr).dropLane(s);
    }
};
