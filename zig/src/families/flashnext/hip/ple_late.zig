//! A window's n-gram rows gathered after its first layers are queued: the host's page faults overlap the device.
const std = @import("std");
const hip = @import("hip");
const model = @import("model.zig");
const cache = @import("cache.zig");
const ngram = @import("ngram.zig");
const fwd = @import("forward.zig");
const ple_layer = @import("ple_layer.zig");

/// Whether a window of `m` gathers late: device KV and a `ple.kv` projected before the n-gram layer needs it.
pub fn fits(m: *const model.Model) bool {
    return m.kv_tier == .device and m.ple.layer != 0 and m.ple.layer < m.layers.len and m.ple.kv.exl3 == null;
}

/// What `stage` leaves a late gather: the rows' hashed ids and the part of the staging their bytes go to.
pub const Round = struct {
    on: bool = false,
    ids: [fwd.max_segs * cache.max_window][ngram.heads]u32 = undefined,
    rows: usize = 0,
    /// The staged local ids, words, scales and biases, sent together; the last three's offsets in it.
    part: []u8 = &.{},
    words: usize = 0,
    scales: usize = 0,
    biases: usize = 0,

    /// The staged `span`'s n-gram part from `local` on, where a late gather writes the rows of `ids`.
    pub fn arm(r: *Round, rows: usize, span: []u8, local: usize, words: usize, scales: usize, biases: usize) void {
        r.rows = rows;
        r.part = span[local..];
        r.words = words - local;
        r.scales = scales - local;
        r.biases = biases - local;
    }
};

/// A round's late gather, upload and `ple.kv` projection: the same launches every time a recorded round replays.
pub const Late = struct {
    host: *fwd.Host,
    /// On the aux stream when the launcher has one, so the projection overlaps what the round queued before it.
    o: hip.ops.Ops,
    m: *const model.Model,
    in: fwd.Inputs,
    rows: usize,
    /// The arena span the projection takes, reserved before the layers so no layer's scratch shares it.
    base: usize,
    end: usize,
    kv: hip.ops.Tensor,

    /// The projection's memory taken now and nothing launched.
    pub fn plan(o: hip.ops.Ops, m: *const model.Model, host: *fwd.Host, in: fwd.Inputs, rows: usize) !Late {
        var dry = o;
        dry.stream = hip.counting;
        const base = o.arena.used;
        const kv = try ple_layer.pleKv(dry, m, host, in, &.{}, 0, rows);
        var on = o;
        const use_aux = true;
        if (use_aux and o.stream != hip.counting) if (o.l.exl3.m5.aux_stream) |aux| {
            on.stream = aux;
        };
        return .{ .host = host, .o = on, .m = m, .in = in, .rows = rows, .base = base, .end = o.arena.used, .kv = kv };
    }

    /// Runs now, or as a host cut of the round being recorded: every replay then gathers its own rows.
    pub fn issue(l: Late, main: hip.abi.Stream) !void {
        if (main == hip.counting) return;
        const rec = hip.vote.active_recorder orelse return l.run(main);
        const kept = try l.host.gpa.create(Late);
        kept.* = l;
        try rec.cutHost(.{ .call = cut, .ctx = kept, .drop = drop });
    }

    fn run(l: *const Late, main: hip.abi.Stream) !void {
        const h = l.host;
        const r = &h.late;
        const t = h.tables;
        const n16 = r.rows * ngram.heads;
        const flat: []const u32 = @as([*]const u32, @ptrCast(&r.ids))[0..n16];
        try t.gather(
            flat,
            r.part[r.words..][0 .. n16 * t.wordBytes()],
            r.part[r.scales..][0 .. n16 * t.tableBytes()],
            r.part[r.biases..][0 .. n16 * t.biasBytes()],
        );
        try hip.runtime.check(h.d.api.hipMemcpyHtoDAsync(@ptrFromInt(l.in.local), r.part.ptr, r.part.len, l.o.stream));
        const used = l.o.arena.used;
        l.o.arena.used = l.base;
        defer l.o.arena.used = used;
        const kv = try ple_layer.pleKv(l.o, l.m, h, l.in, &.{}, 0, l.rows);
        if (kv.ptr != l.kv.ptr or l.o.arena.used != l.end) return error.PleReservationMoved;
        if (l.o.stream != main) try hip.launches.exl3.m5.joinAux(l.o.l, main);
    }

    fn cut(ptr: *anyopaque, main: hip.abi.Stream) anyerror!void {
        const l: *const Late = @ptrCast(@alignCast(ptr));
        return l.run(main);
    }

    fn drop(ptr: *anyopaque) void {
        const l: *Late = @ptrCast(@alignCast(ptr));
        l.host.gpa.destroy(l);
    }
};
