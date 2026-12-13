//! Cached HIP graphs for DFlash2 frame forward + candidate fetch, keyed by (streams, block).
const std = @import("std");
const hip = @import("hip");
const frame = @import("frame.zig");

const max_entries = 16;

const Entry = struct {
    streams: u16 = 0,
    block: u16 = 0,
    exec: hip.graph.Exec = undefined,
    live: bool = false,
};

pub const Cache = struct {
    entries: [max_entries]Entry = @splat(.{}),
    disabled: bool = false,

    pub fn deinit(self: *Cache) void {
        for (&self.entries) |*e| {
            if (e.live) {
                e.exec.deinit();
                e.live = false;
            }
        }
    }

    pub fn run(self: *Cache, d: anytype, streams: usize, block: usize) !void {
        if (self.disabled or streams > std.math.maxInt(u16) or block > std.math.maxInt(u16)) {
            return runBody(d, streams, block);
        }
        const sk: u16 = @intCast(streams);
        const bk: u16 = @intCast(block);
        for (&self.entries) |*e| {
            if (e.live and e.streams == sk and e.block == bk) {
                return e.exec.launchOn(d.e.stream);
            }
        }
        var slot: ?*Entry = null;
        for (&self.entries) |*e| {
            if (!e.live) {
                slot = e;
                break;
            }
        }
        const dst = slot orelse return runBody(d, streams, block);
        if (hip.graph.beginCapture(d.e.stream, .thread_local)) |_| {
            const body_res = runBody(d, streams, block);
            var g = hip.graph.endCapture(d.e.stream) catch {
                self.disabled = true;
                return runBody(d, streams, block);
            };
            defer g.deinit();
            body_res catch |err| return err;
            var exec = g.instantiate() catch {
                self.disabled = true;
                return runBody(d, streams, block);
            };
            exec.upload(d.e.stream) catch {};
            dst.* = .{ .streams = sk, .block = bk, .exec = exec, .live = true };
            return dst.exec.launchOn(d.e.stream);
        } else |_| {
            self.disabled = true;
            return runBody(d, streams, block);
        }
    }

    fn runBody(d: anytype, streams: usize, block: usize) !void {
        const l = d.layout;
        const c = d.c;
        d.arena.reset();
        const out = try frame.forward(d.e.ops(&d.arena), d.net(), l, d.scalars_dev, streams, block);
        const rows = streams * (block - 1);
        const need_top = out.top_ids != d.scalars_dev + l.top_ids;
        const need_hp = out.hp != d.scalars_dev + l.hp;
        const hp_off = l.hp - l.top_ids;
        if (need_top and need_hp and out.hp == out.top_ids + hp_off) {
            try d.fetch(l.top_ids, out.top_ids, hp_off + 2 * rows * c.rank);
        } else {
            if (need_top) try d.fetch(l.top_ids, out.top_ids, l.top_vals - l.top_ids + 2 * rows * c.topk);
            if (need_hp) try d.fetch(l.hp, out.hp, 2 * rows * c.rank);
        }
    }
};
