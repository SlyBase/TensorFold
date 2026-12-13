//! The n-gram tables in host memory (the checkpoint's mapped shards): a window's rows gathered for the device.
const std = @import("std");
const builtin = @import("builtin");
const core = @import("core");
const config = @import("../config.zig");
const tensors = @import("tensors.zig");
const ngram = @import("ngram.zig");
const host_pages = @import("../host_pages.zig");
const ple_io = @import("ple_io.zig");
/// The parked workers a gather spreads over: no backend in them, so the CUDA n-gram reader shares them.
const pool = @import("../host_pool.zig");

/// One shard's packed rows and their group tables, as mapped.
pub const Shard = struct { words: []const u8, scales: []const u8, biases: []const u8 };

/// A gather copies the checkpoint's rows in id order: a staging too small, or a row past the last shard.
const Error = error{ StagingTooSmall, NgramRowOutOfRange };

/// Parts a gather spreads over at most (all the pool's: its page reads wait together), and rows a part takes first.
const max_parts = pool.max_parts;
const rows_per_part = 2;

/// exl3_ngram_trellis rows: tail-biting K-bit rings over the mul1 codebook plus an fp16 scale and a per-head fp16 bias
/// (exllamav3 modules/quant/exl3_lib/ngram_codec.py); decoded to BF16 rows on gather.
pub const Trellis = struct {
    k: usize,
    /// Bytes of one packed ring: scale word + dims * k / 16 words.
    src_bytes: usize,
    offsets: []const i64,
    /// f16 bits, [heads][dims].
    bias: []const u16,

    pub fn headOf(t: *const Trellis, id: u32) usize {
        var h: usize = 0;
        for (t.offsets, 0..) |o, i| {
            if (o <= id) h = i;
        }
        return h;
    }

    /// Row `src` (one ring) of head `head` as BF16 into `out`.
    pub fn decodeRow(t: *const Trellis, src: []const u8, head: usize, out: []u8) void {
        const dim = out.len / 2;
        const words = src.len / 2 - 1;
        const scale: f32 = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, src[0..2], .little))));
        var sym: [256]u32 = undefined;
        const mask: u32 = (@as(u32, 1) << @intCast(t.k)) - 1;
        for (0..dim) |i| {
            const bit = i * t.k;
            const w0 = std.mem.readInt(u16, src[2 + 2 * (bit >> 4) ..][0..2], .little);
            const w1 = std.mem.readInt(u16, src[2 + 2 * (((bit >> 4) + 1) % words) ..][0..2], .little);
            const window: u32 = @as(u32, w0) | (@as(u32, w1) << 16);
            sym[i] = (window >> @intCast(bit & 15)) & mask;
        }
        // element i's state: its own symbol low, the ones before it above (the ring wraps at 0)
        const span = (15 + t.k) / t.k;
        var state: u32 = 0;
        for (0..span) |j| state |= sym[(dim - j) % dim] << @intCast(j * t.k);
        const shift: u5 = @intCast(t.k);
        const bias = t.bias[head * dim ..][0..dim];
        for (0..dim) |i| {
            if (i > 0) state = ((state << shift) | sym[i]) & 0xFFFF;
            const b: f32 = @floatCast(@as(f16, @bitCast(bias[i])));
            const v: f32 = trellis_codebook[state & 0xFFFF] * scale + b;
            const bits: u32 = @bitCast(v);
            const bf: u16 = @intCast((bits +% 0x7fff +% ((bits >> 16) & 1)) >> 16);
            std.mem.writeInt(u16, out[2 * i ..][0..2], bf, .little);
        }
    }
};

/// The mul1 codebook value of every 16-bit trellis state, rounded through f16 as exllamav3 does.
const trellis_codebook: [1 << 16]f32 = blk: {
    @setEvalBranchQuota(4_000_000);
    const kinv: f32 = @floatCast(@as(f16, @bitCast(@as(u16, 0x1eee))));
    const kbias: f32 = @floatCast(@as(f16, @bitCast(@as(u16, 0xc931))));
    var table: [1 << 16]f32 = undefined;
    for (&table, 0..) |*c, state| {
        const prod: u32 = @as(u32, state) *% 0x83DCD12D;
        const bsum: u32 = (prod & 255) + ((prod >> 8) & 255) + ((prod >> 16) & 255) + (prod >> 24);
        const cb: f16 = @floatCast(@as(f32, @floatFromInt(1024 + bsum)) * kinv + kbias);
        c.* = @floatCast(cb);
    }
    break :blk table;
};

/// The shards' rows as mapped: what a gather reads, apart from the hasher that names the rows.
pub const Rows = struct {
    shards: []const Shard,
    /// The first row of each shard, and one past the last.
    starts: []const usize,
    /// The first `extra` shards hold `wide` rows and the rest `narrow`; `wide` is 0 when the sizes do not fit.
    wide: usize,
    narrow: usize,
    extra: usize,
    dims: usize,
    bits: u8,
    group: usize,
    /// BF16 rows as the source stores them (`bits` 16): no scales or biases.
    raw: bool = false,
    /// Symmetric int8 Q8_0 rows (`bits` 8, fp16 scales per `group`): scales present, no biases.
    sym: bool = false,
    /// Rows stored as trellis rings (`bits` 16, `raw`): decoded to BF16 on gather.
    trellis: ?Trellis = null,

    /// Bytes of a row as the shard stores it.
    pub fn srcBytes(r: *const Rows) usize {
        return if (r.trellis) |t| t.src_bytes else r.wordBytes();
    }

    /// Bytes of a row's packed words, of its scales, and of its biases (0 for raw BF16 or symmetric Q8_0).
    pub fn wordBytes(r: *const Rows) usize {
        return r.dims * r.bits / 8;
    }

    pub fn tableBytes(r: *const Rows) usize {
        return if (r.raw) 0 else r.dims / r.group * 2;
    }

    pub fn biasBytes(r: *const Rows) usize {
        return if (r.raw or r.sym) 0 else r.tableBytes();
    }

    /// The shard sizes the reference splits rows into: `wide` rows for the first `extra` shards, then `narrow`.
    pub const Split = struct { wide: usize, narrow: usize, extra: usize };

    /// The sizes `starts` shows, or zeros when they follow no such run and a row must be searched for.
    pub fn split(starts: []const usize) Split {
        const n = starts.len - 1;
        if (n == 0 or starts[1] - starts[0] == 0) return .{ .wide = 0, .narrow = 0, .extra = 0 };
        const wide = starts[1] - starts[0];
        var extra: usize = 1;
        while (extra < n and starts[extra + 1] - starts[extra] == wide) extra += 1;
        const narrow = if (extra < n) starts[extra + 1] - starts[extra] else wide;
        if (narrow == 0) return .{ .wide = 0, .narrow = 0, .extra = 0 };
        for (extra..n) |i| {
            if (starts[i + 1] - starts[i] != narrow) return .{ .wide = 0, .narrow = 0, .extra = 0 };
        }
        return .{ .wide = wide, .narrow = narrow, .extra = extra };
    }

    /// Row `id`'s shard and its row in it: a shard's rows are a contiguous run, so the sizes need no search.
    pub fn locate(r: *const Rows, id: u32) Error!struct { shard: usize, row: usize } {
        const at: usize = id;
        if (at >= r.starts[r.shards.len]) return error.NgramRowOutOfRange;
        if (r.wide != 0) {
            const first = r.wide * r.extra;
            if (at < first) return .{ .shard = at / r.wide, .row = at % r.wide };
            return .{ .shard = r.extra + (at - first) / r.narrow, .row = (at - first) % r.narrow };
        }
        const s = std.sort.upperBound(usize, r.starts, at, struct {
            fn order(x: usize, y: usize) std.math.Order {
                return std.math.order(x, y);
            }
        }.order) - 1;
        return .{ .shard = s, .row = at - r.starts[s] };
    }

    /// Every byte a gather reads (a shard's three arrays): the pages a checkpoint release over the weights keeps.
    pub fn spans(r: *const Rows, a: std.mem.Allocator) ![]const []const u8 {
        const out = try a.alloc([]const u8, r.shards.len * 3);
        for (r.shards, 0..) |s, i| {
            out[i * 3] = s.words;
            out[i * 3 + 1] = s.scales;
            out[i * 3 + 2] = s.biases;
        }
        return out;
    }

    /// Tail shard bytes from `from` fitting `room`, last first, for load-time page-cache prefetch.
    pub fn tail(r: *const Rows, a: std.mem.Allocator, from: usize, room: usize) ![]const []const u8 {
        var out: std.ArrayList([]const u8) = .empty;
        errdefer out.deinit(a);
        var left = room;
        var i = r.shards.len;
        while (i > 0 and r.starts[i] > from) {
            i -= 1;
            const s = r.shards[i];
            const n = s.words.len + s.scales.len + s.biases.len;
            if (n > left) break;
            left -= n;
            try out.appendSlice(a, &.{ s.words, s.scales, s.biases });
        }
        return out.toOwnedSlice(a);
    }

    /// Each id's packed words, scales and biases into the staging slices in id order; `w`'s parts warm first.
    pub fn gather(r: *const Rows, w: *Workers, ids: []const u32, words: []u8, scales: []u8, biases: []u8) !void {
        const wb = r.wordBytes();
        const sb = r.tableBytes();
        const bb = r.biasBytes();
        if (words.len < ids.len * wb or scales.len < ids.len * sb or biases.len < ids.len * bb)
            return error.StagingTooSmall;
        const parts = @min(max_parts, @max(1, ids.len / rows_per_part));
        const bulk = ids.len >= 512;
        const call: Parts = .{
            .r = r,
            .w = w,
            .ids = ids,
            .words = words,
            .scales = scales,
            .biases = biases,
            .per = (ids.len + parts - 1) / parts,
            .warm = !bulk and !w.resident,
        };
        // Large prefill gathers always fan out across parked workers; small warm/resident decode gathers stay inline.
        const p = if (w.pool != null and (bulk or (!w.resident and w.cold(r, ids)))) w.pool else null;
        const run = p orelse {
            for (0..parts) |i| try call.part(i);
            return;
        };
        try run.run(parts, .{ .ctx = &call, .run = Parts.task });
    }
};

/// The parked workers a gather spreads its page faults over (none: the caller gathers alone) and the pages it warms.
pub const Workers = struct {
    pool: ?*pool.Pool = null,
    warmer: host_pages.Warmer = .{},
    resident: bool = false,

    /// Whether a row of `ids` holds a page no gather asked for yet (a warm gather copies alone, waking no worker).
    pub fn cold(w: *Workers, r: *const Rows, ids: []const u32) bool {
        for (ids) |id| {
            const at = r.locate(id) catch continue;
            const sh = r.shards[at.shard];
            const wb = r.srcBytes();
            const sb = r.tableBytes();
            const bb = r.biasBytes();
            const region = at.shard * 3;
            if (w.warmer.cold(region, sh.words[at.row * wb ..][0..wb])) return true;
            if (sb > 0 and w.warmer.cold(region + 1, sh.scales[at.row * sb ..][0..sb])) return true;
            if (bb > 0 and w.warmer.cold(region + 2, sh.biases[at.row * bb ..][0..bb])) return true;
        }
        return false;
    }
};

/// One gather in parts of `per` ids: a part asks for its rows' pages, then copies them into its own staging rows.
const Parts = struct {
    r: *const Rows,
    w: *Workers,
    ids: []const u32,
    words: []u8,
    scales: []u8,
    biases: []u8,
    per: usize,
    warm: bool,

    fn task(ctx: *const anyopaque, i: usize) anyerror!void {
        const self: *const Parts = @ptrCast(@alignCast(ctx));
        return self.part(i);
    }

    fn part(self: *const Parts, i: usize) Error!void {
        const first = @min(self.ids.len, i * self.per);
        const last = @min(self.ids.len, first + self.per);
        const wb = self.r.wordBytes();
        const sb = self.r.tableBytes();
        const bb = self.r.biasBytes();
        // Small cold gathers advise their pages up front; large prefill gathers copy directly across the pool.
        if (self.warm) for (self.ids[first..last]) |id| self.ask(id);
        for (self.ids[first..last], first..) |id, n| {
            const at = try self.r.locate(id);
            const sh = self.r.shards[at.shard];
            if (self.r.trellis) |t| {
                t.decodeRow(sh.words[at.row * t.src_bytes ..][0..t.src_bytes], t.headOf(id), self.words[n * wb ..][0..wb]);
            } else {
                @memcpy(self.words[n * wb ..][0..wb], sh.words[at.row * wb ..][0..wb]);
            }
            if (sb > 0) @memcpy(self.scales[n * sb ..][0..sb], sh.scales[at.row * sb ..][0..sb]);
            if (bb > 0) @memcpy(self.biases[n * bb ..][0..bb], sh.biases[at.row * bb ..][0..bb]);
        }
    }

    /// Row `id`'s three pages, best effort: a row past the last shard is refused by the copy.
    fn ask(self: *const Parts, id: u32) void {
        if (self.w.warmer.regions.len == 0) return;
        const at = self.r.locate(id) catch return;
        const sh = self.r.shards[at.shard];
        const wb = self.r.srcBytes();
        const sb = self.r.tableBytes();
        const bb = self.r.biasBytes();
        // a shard's words, scales and biases are its three warmer regions, in this order
        const region = at.shard * 3;
        self.w.warmer.warm(region, sh.words[at.row * wb ..][0..wb]);
        if (sb > 0) self.w.warmer.warm(region + 1, sh.scales[at.row * sb ..][0..sb]);
        if (bb > 0) self.w.warmer.warm(region + 2, sh.biases[at.row * bb ..][0..bb]);
    }
};

pub const Tables = struct {
    gpa: std.mem.Allocator,
    rows: Rows,
    hasher: ngram.Hasher,
    /// File-backed I/O (pread or direct through core.block_cache); `.mmap` uses the mapped shards directly.
    store: ple_io.Store = .{},
    /// The gather's parked workers and its pages' advice; freed on deinit.
    workers: Workers,
    /// The spans the warmer covers, on the arena `init` was given.
    live: []const []const u8,

    pub fn wordBytes(t: Tables) usize {
        return t.rows.wordBytes();
    }

    pub fn tableBytes(t: Tables) usize {
        return t.rows.tableBytes();
    }

    pub fn biasBytes(t: Tables) usize {
        return t.rows.biasBytes();
    }

    /// The tables of PLE layer `layer` as the reference splits them, with the gather's workers and page advice.
    pub fn init(
        a: std.mem.Allocator,
        gpa: std.mem.Allocator,
        ck: *core.checkpoint.Checkpoint,
        io: std.Io,
        c: *const config.Config,
        layer: usize,
        spelling: []const u8,
        io_policy: ple_io.IoPolicy,
    ) !Tables {
        const heads = try c.ngramHeadCount();
        const ref = try config.pleRef(c);
        var total: usize = 0;
        for (ref.sizes) |s| total += @intCast(s);
        const rows = try std.math.divCeil(usize, total, c.ngram_divisor) * c.ngram_divisor;
        const base = rows / c.ngram_shards;
        const extra = rows % c.ngram_shards;
        const shards = try a.alloc(Shard, c.ngram_shards);
        const starts = try a.alloc(usize, c.ngram_shards + 1);
        starts[0] = 0;
        var spec: ?@import("../spec.zig").Spec = null;
        for (shards, 0..) |*s, i| {
            var lb: [128]u8 = undefined;
            var nb: [256]u8 = undefined;
            const stem = try a.dupe(u8, try tensors.ple.table(&nb, try tensors.layer(&lb, layer), spelling, i));
            const n = base + @intFromBool(i < extra);
            starts[i + 1] = starts[i] + n;
            const w = try ck.get(try std.fmt.allocPrint(a, "{s}.weight", .{stem}));
            const sc = try ck.get(try std.fmt.allocPrint(a, "{s}.scales", .{stem}));
            const bi = try ck.get(try std.fmt.allocPrint(a, "{s}.biases", .{stem}));
            if (spec == null)
                spec = (try c.declared(stem, core.quant.keys.canonical)) orelse return error.UnsupportedQuantization;
            if (w.shape[0] != n or sc.dtype != .bf16 or bi.dtype != .bf16) return error.UnexpectedNgramTable;
            // a gather reads these rows in no order: readahead per row would fetch a window for it
            for ([_][]const u8{ "weight", "scales", "biases" }) |part|
                try ck.adviseRandom(try std.fmt.allocPrint(a, "{s}.{s}", .{ stem, part }));
            s.* = .{ .words = w.bytes, .scales = sc.bytes, .biases = bi.bytes };
        }
        const dims = c.ple_dim / heads;
        if (shards[0].words.len != (starts[1] - starts[0]) * dims * spec.?.bits / 8) return error.UnexpectedNgramTable;
        const sizes = Rows.split(starts);
        const r: Rows = .{
            .shards = shards,
            .starts = starts,
            .wide = sizes.wide,
            .narrow = sizes.narrow,
            .extra = sizes.extra,
            .dims = dims,
            .bits = spec.?.bits,
            .group = spec.?.group,
        };
        return fromRows(a, gpa, ck, io, c, r, io_policy);
    }

    /// The tables over `r`'s shards: the hasher, the gather's parked workers and its pages' advice.
    pub fn fromRows(
        a: std.mem.Allocator,
        gpa: std.mem.Allocator,
        ck: *const core.checkpoint.Checkpoint,
        io: std.Io,
        c: *const config.Config,
        r: Rows,
        io_policy: ple_io.IoPolicy,
    ) !Tables {
        const live = try r.spans(a);
        errdefer a.free(live);
        var store = try ple_io.Store.init(a, gpa, ck, io, r.shards, io_policy);
        errdefer store.deinit();
        var t: Tables = .{
            .gpa = gpa,
            .rows = r,
            .hasher = try ngram.Hasher.init(c),
            .store = store,
            .workers = .{ .warmer = try host_pages.Warmer.init(a, live) },
            .live = live,
        };
        errdefer t.workers.warmer.deinit(a);
        t.workers.pool = try pool.Pool.create(a, io);
        errdefer if (t.workers.pool) |p| p.destroy();
        try t.workers.pool.?.prewarm(64);
        return t;
    }

    /// The parked workers freed and the advice's pages forgotten.
    pub fn deinit(t: *Tables, a: std.mem.Allocator) void {
        if (t.workers.pool) |p| p.destroy();
        t.store.deinit();
        t.workers.warmer.deinit(a);
        a.free(t.live);
        t.* = undefined;
    }

    /// Each id's packed words, scales and biases copied into the three staging slices, in id order.
    pub fn gather(t: *Tables, ids: []const u32, words: []u8, scales: []u8, biases: []u8) !void {
        if (t.store.mode != .mmap and t.rows.trellis == null)
            return ple_io.gatherDistinct(&t.rows, &t.store, t.workers.pool, t.gpa, ids, words, scales, biases);
        return t.rows.gather(&t.workers, ids, words, scales, biases);
    }

    /// Every byte a gather reads at runtime: the pages a checkpoint release must leave mapped.
    pub fn spans(t: *const Tables, a: std.mem.Allocator) ![]const []const u8 {
        if (t.store.mode == .direct) return &.{};
        return t.rows.spans(a);
    }
};

test {
    _ = @import("tables_test.zig");
}
