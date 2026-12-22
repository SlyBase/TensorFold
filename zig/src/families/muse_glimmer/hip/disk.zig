//! Muse Glimmer's kept states as disk images (--prompt-cache-disk): its position, then snap.zig's pages in order.
const std = @import("std");
const hip = @import("hip");
const api = @import("engine_api");
const c = @import("muse_glimmer_config");
const kv = @import("kv.zig");
const snap = @import("snap.zig");

const rows = api.prompt_cache.rows;
const Part = rows.image.Part;
const Range = rows.image.Range;
const Saved = api.prompt_cache.Saved;
const Allocator = std.mem.Allocator;

/// The words before the pages: the state's position.
pub const Words = extern struct { at: u64, pad: u64 = 0 };
pub const words = @sizeOf(Words);

/// As snap.each lays them out: each layer's four planes; a global plane's whole pages are rows of 64 positions.
pub fn parts(at: u32, out: *std.ArrayList(Part), a: Allocator) !void {
    try out.append(a, .{ .bytes = words });
    for (0..c.layers) |li| {
        const kind = kv.kindOf(li);
        const n = snap.span(kind, at).n;
        if (n == 0) continue;
        const part: Part = if (kind == .full) .{ .bytes = n * snap.plane_page, .row = snap.plane_page, .per = hip.mg_attention.page } else .{ .bytes = n * snap.plane_page };
        for (0..snap.planes) |_| try out.append(a, part);
    }
}

/// What the disk image reads beyond its bytes: the layer split, a plane page, the sliding window and the page.
pub fn facts() [5]u64 {
    return .{ c.slidingLayers(), c.fullLayers(), snap.plane_page, c.sliding_window, hip.mg_attention.page };
}

/// Copies between the image's `ranges` and `host` (back to back): out of the state, or into it.
pub fn copy(stream: hip.Stream, st: *snap.Saved, ranges: []const Range, host: []u8, out: bool) !void {
    try stream.synchronize();
    var w: Words = .{ .at = st.at };
    var o: usize = 0;
    for (ranges) |g| {
        var off: usize = @intCast(g.off);
        var len: usize = @intCast(g.len);
        if (off + len > words + snap.bytes(st.at)) return error.BadKeptRange;
        if (off < words) {
            const n = @min(len, words - off);
            const bytes = std.mem.asBytes(&w)[off..][0..n];
            if (out) @memcpy(host[o..][0..n], bytes) else @memcpy(bytes, host[o..][0..n]);
            o += n;
            off += n;
            len -= n;
        }
        if (len == 0) continue;
        const kept = st.buf.bytes[off - words ..][0..len];
        if (out) @memcpy(host[o..][0..len], kept) else @memcpy(kept, host[o..][0..len]);
        o += len;
    }
    if (!out and w.at != st.at) return error.KeptWordsDiffer;
}

test "muse_glimmer hip disk: the parts sum to the state's bytes and only global pages are rows" {
    const a = std.testing.allocator;
    for ([_]u32{ 1, 63, 64, 2047, 2048, 2049, 5000, 32768 }) |at| {
        var list: std.ArrayList(Part) = .empty;
        defer list.deinit(a);
        try parts(at, &list, a);
        var sum: u64 = 0;
        var row_bytes: u64 = 0;
        for (list.items) |p| {
            sum += p.bytes;
            if (p.row != 0) {
                try std.testing.expectEqual(@as(u64, 0), p.bytes % p.row);
                row_bytes += p.bytes;
            }
        }
        try std.testing.expectEqual(words + snap.bytes(at), sum);
        try std.testing.expectEqual(@as(u64, c.fullLayers() * snap.planes) * snap.span(.full, at).n * snap.plane_page, row_bytes);
    }
}
