//! The prompt cache's hooks for Flash Next's lanes: a kept state's bytes, its save, restore and drop on every rank.
const std = @import("std");
const builtin = @import("builtin");
const cache = @import("cache.zig");
const snapshot = @import("snapshot.zig");
const worker = @import("worker.zig");
const lanes = @import("lanes.zig");
const lanes_mod = @import("lanes");
const Stream = lanes_mod.Stream;
const Image = lanes_mod.stream.Image;
const pc = @import("engine_api").prompt_cache;
const vision = @import("vision.zig");

const Fx = lanes.Fx;
const Lane = lanes.Lane;

/// A prompt chunk's kept rows not saved yet: its marks, the row at its end, and the prompt's report after the last.
pub const Keeps = struct {
    lane: *Lane,
    s: *Stream,
    marks: [cache.max_window]lanes.Marked,
    n: usize,
    live: ?usize,
    last: bool,
    from: usize,
    kept0: u64,
};

/// Restores the longest matching cached prefix for `s` into `lane` and populates `fill`.
/// Called for every stream under TF_R1_VCACHE=1 only; image streams restore only single-rank with key == prompt.
pub fn begin(f: *Fx, s: *Stream, lane: *Lane, prompt: []const u32, fill: *lanes.Fill) void {
    if (s.images.len != 0 and (f.link != null or s.key.len != prompt.len)) {
        if (!builtin.is_test and f.link == null and f.store != null) std.log.info(
            "prompt cache: vision skipped (key_len={d} prompt_len={d} images={d})",
            .{ s.key.len, prompt.len, s.images.len },
        );
        return;
    }
    const st = if (f.store) |*st| st else return;
    var arena: std.heap.ArenaAllocator = .init(f.gpa);
    defer arena.deinit();
    const previous_salt = st.salt;
    st.salt = s.cache_salt;
    defer st.salt = previous_salt;
    const previous_images = st.image_query;
    st.image_query = if (s.images.len != 0) s.images else null;
    defer st.image_query = previous_images;
    fill.kept0 = st.counts.kept;
    const key = if (s.key.len != 0) s.key else prompt;
    const plan = st.begin(arena.allocator(), key, s.history_len, s.shared_prefixes, &.{}, lane, &.{}) catch pc.Plan{};
    fill.at = plan.from;
    fill.from = plan.from;
    fill.count = @min(plan.marks.len, fill.stops.len);
    for (plan.marks[0..fill.count], 0..) |mk, i| fill.stops[i] = mk;
    if (s.images.len != 0) noteVisionMiss(st, key, s.images, plan);
}

fn noteVisionMiss(st: *const pc.Store, key: []const u32, images: []const Image, plan: pc.Plan) void {
    if (builtin.is_test) return;
    const w = plan.why;
    const log_it = switch (w.reason) {
        .image_changed, .frame_changed, .restore_failed, .bypass => true,
        .none, .cold, .too_short, .between_marks, .ends_inside, .off_grid => false,
        else => plan.from == 0 or w.lost() >= 64,
    };
    if (!log_it) return;
    var best: ?*const pc.Entry = null;
    var best_shared: usize = 0;
    for (st.entries.items) |e| {
        if (e.expired or e.salt != st.salt or e.at <= plan.from) continue;
        const d = std.mem.indexOfDiff(u32, e.tokens, key) orelse @min(e.tokens.len, key.len);
        if (d > best_shared or (d == best_shared and best != null and e.at > best.?.at)) {
            best = e;
            best_shared = d;
        }
    }
    const e = best orelse {
        std.log.info(
            "prompt cache: vision miss reason={s} prompt={d} resumed={d} shared={d} images={d}",
            .{ @tagName(w.reason), key.len, plan.from, w.shared, images.len },
        );
        return;
    };
    var idx: usize = 0;
    for (images) |im| {
        if (im.at >= e.tokens.len) break;
        if (idx >= e.images.len) {
            std.log.info(
                "prompt cache: vision miss reason={s} prompt={d} cached_len={d} resumed={d} diff_at={d} images={d} kept_images={d} img_diff=extra[{d}]@{{{d},{d},0x{x}}}",
                .{ @tagName(w.reason), key.len, e.tokens.len, plan.from, best_shared, images.len, e.images.len, idx, im.at, im.tokens, im.hash },
            );
            return;
        }
        const k = e.images[idx];
        if (k.at != im.at or k.tokens != im.tokens or k.gh != im.gh or k.gw != im.gw or k.hash != im.hash) {
            std.log.info(
                "prompt cache: vision miss reason={s} prompt={d} cached_len={d} resumed={d} diff_at={d} images={d} kept_images={d} img_diff=[{d}] kept={{{d},{d},0x{x}}} got={{{d},{d},0x{x}}}",
                .{ @tagName(w.reason), key.len, e.tokens.len, plan.from, best_shared, images.len, e.images.len, idx, k.at, k.tokens, k.hash, im.at, im.tokens, im.hash },
            );
            return;
        }
        idx += 1;
    }
    std.log.info(
        "prompt cache: vision miss reason={s} prompt={d} cached_len={d} resumed={d} diff_at={d} images={d} kept_images={d} matched_prefix_images={d}",
        .{ @tagName(w.reason), key.len, e.tokens.len, plan.from, best_shared, images.len, e.images.len, idx },
    );
}

/// The keeps a prompt chunk left (Fx.keeps) saved, before any step that writes a stream's caches or window.
/// Base mode (TF_R1_VCACHE unset or enc): unchanged saves. Prefix mode: image rows are saved only with their identity
/// (keepBornImages) and only where begin can restore them.
pub fn settle(f: *Fx) void {
    const k = f.keeps orelse return;
    f.keeps = null;
    if (f.lanes.get(k.s) != k.lane) return; // its stream gone without a release: nothing to save from
    const st = if (f.store) |*st| st else return;
    const prompt = k.s.prompt();
    const key = if (k.s.key.len != 0) k.s.key else prompt;
    const previous_salt = st.salt;
    st.salt = k.s.cache_salt;
    defer st.salt = previous_salt;
    if (vision.vcacheMode() != .prefix) {
        for (k.marks[0..k.n]) |mk| {
            f.marked = mk;
            _ = st.keep(key, @intCast(mk.at), k.lane, &.{}, &.{});
        }
        f.marked = null; // a kept row at the chunk's end saves the live caches
        if (k.live) |at| _ = st.keep(key, @intCast(at), k.lane, &.{}, &.{});
    } else if (k.s.images.len == 0 or (f.link == null and k.s.key.len == prompt.len)) {
        for (k.marks[0..k.n]) |mk| {
            f.marked = mk;
            _ = st.keepBornImages(key, @intCast(key.len), @intCast(mk.at), k.lane, &.{}, &.{}, k.s.images);
        }
        f.marked = null; // a kept row at the chunk's end saves the live caches
        if (k.live) |at| _ = st.keepBornImages(key, @intCast(key.len), @intCast(at), k.lane, &.{}, &.{}, k.s.images);
    }
    if (k.last) st.report(prompt.len, @intCast(k.from), st.counts.kept - k.kept0, std.Io.Timestamp.now(f.e.io, .awake).nanoseconds);
}

pub fn bytes(ptr: *anyopaque, at: u32) u64 {
    const f: *Fx = @ptrCast(@alignCast(ptr));
    var buf: [64]bool = undefined;
    const kinds = f.e.kinds(&buf) catch return std.math.maxInt(u64);
    const main = cache.Layout.of(f.e.weights.model.dims, kinds, 64, f.e.act).stateBytes(at);
    const head = if (f.e.weights.model.mtp) |h|
        cache.Layout.of(h.dims, &.{false}, 64, f.e.act).stateBytes(at)
    else
        0;
    return main + head;
}

pub fn save(ptr: *anyopaque, owner: ?*anyopaque, at: u32) anyerror!pc.Saved {
    const f = Fx.of(ptr);
    const lane: *Lane = @ptrCast(@alignCast(owner orelse return error.NoOwner));
    const head = if (lane.head) |*h| h else null;
    if (f.marked == null) try f.e.flushPending(&lane.caches);
    const saved = if (f.marked) |mk| if (mk.at == at)
        try snapshot.saveMarked(f.gpa, f.copy(), f.e.stream, &lane.caches, head, at, f.e.cfg.index_ratio, mk.side, mk.history)
    else
        return error.SnapshotNotAtMark else try snapshot.save(f.gpa, f.copy(), f.e.stream, &lane.caches, head, at, f.e.cfg.index_ratio);
    saved.slot = f.next_slot;
    f.next_slot += 1;
    if (f.link != null) try f.send(&.{ @backingInt(worker.Op.snap), lane.id, saved.slot, at });
    return saved;
}

/// Every rank resumes from the state, or every rank starts the prompt over; a group that cannot do either stops.
pub fn restore(ptr: *anyopaque, owner: ?*anyopaque, saved: pc.Saved) anyerror!void {
    const f = Fx.of(ptr);
    const lane: *Lane = @ptrCast(@alignCast(owner orelse return error.NoOwner));
    const s: *snapshot.Saved = @ptrCast(@alignCast(saved));
    // a follower that got the step waits for every rank's word on it: a rank 0 that cannot send stops too
    if (f.link != null) f.send(&.{ @backingInt(worker.Op.restore), lane.id, s.slot }) catch |err| {
        f.e.stopped = true;
        return err;
    };
    if (f.e.anchor) |st| st.resetSlot(lane.caches.id);
    snapshot.restoreAgreed(
        f.gpa,
        f.copy(),
        f.e.stream,
        s,
        &lane.caches,
        if (lane.head) |*h| h else null,
        f.e.cfg.index_ratio,
        f.e.eos,
        f.link,
    ) catch |err| {
        if (err == error.GroupStopped) f.e.stopped = true;
        return err;
    };
}

pub fn drop(ptr: *anyopaque, saved: pc.Saved) void {
    const f: *Fx = @ptrCast(@alignCast(ptr));
    const s: *snapshot.Saved = @ptrCast(@alignCast(saved));
    if (f.link != null) f.send(&.{ @backingInt(worker.Op.drop), s.slot }) catch {};
    snapshot.drop(f.gpa, s);
}
