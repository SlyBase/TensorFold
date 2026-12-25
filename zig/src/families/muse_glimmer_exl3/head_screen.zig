//! Draft2b-only 2-bit LM-head screen for Muse-Glimmer DFlash2 (no 1 GiB exact-screen planes).
const std = @import("std");
const hip = @import("hip");

const exl3 = hip.launches.exl3;
const sl = exl3.mm16.screen;
const Ops = hip.ops.Ops;
const Tensor = hip.ops.Tensor;
const Projection = hip.ops.Projection;

pub const hot: usize = 32;
pub const draft_hot: usize = 4;
var draft_hot_cached: ?usize = null;

pub fn parseDraftHot(raw: ?[]const u8) usize {
    const s = raw orelse return draft_hot;
    const v = std.fmt.parseInt(usize, s, 10) catch return draft_hot;
    if (v >= 4 and v <= hot) return v;
    return draft_hot;
}

/// Active draft_hot block count (TF_DRAFT_HOT env var, default 4, valid 4..32).
pub fn draftHot() usize {
    if (draft_hot_cached) |v| return v;
    const raw: ?[]const u8 = if (std.c.getenv("TF_DRAFT_HOT")) |p| std.mem.span(p) else null;
    const v = parseDraftHot(raw);
    draft_hot_cached = v;
    return v;
}

fn storedHead(h: anytype, k: usize, n: usize) exl3.Trellis {
    if (h.packed_nb) {
        const sk: usize = 8 * 4 * @as(usize, h.halves);
        return .{ .words = h.trellis, .halves = h.halves, .stride_k = sk, .stride_nb = (k / 16) * sk };
    }
    return exl3.stored(h.trellis, h.halves, n);
}

/// Persistent 2-bit drafter plane bytes (codes + scales; excludes exact 4b/6b screen planes).
pub fn draft2bPlaneBytes(k: usize, n: usize) usize {
    return sl.code2Bytes(k, n) + sl.scaleBytes(k, n);
}

/// Total VRAM held by Draft2b including bmax and block-pick scratch.
pub fn draft2bTotalBytes(k: usize, n: usize) usize {
    return draft2bPlaneBytes(k, n) + sl.most_rows_2b * (n / 128) * 4 + sl.most_rows_2b * hot * 4;
}

/// Fast 2-bit drafter-only head screen with separate padded row stride `n` and `active_vocab`.
pub const Draft2b = struct {
    codes: hip.DeviceBuffer,
    scales: hip.DeviceBuffer,
    bmax: hip.DeviceBuffer,
    list: hip.DeviceBuffer,
    k: usize,
    n: usize,
    active_vocab: usize,

    pub fn attach(
        gpa: std.mem.Allocator,
        d: *const hip.Runtime,
        l: *const hip.Launcher,
        stream: hip.Stream,
        head: Projection,
        active_vocab: usize,
    ) !?Draft2b {
        const h = head.exl3 orelse return null;
        const k: usize = head.k;
        const n: usize = head.n;
        if (!l.dense.wmma12 or l.exl3.flags == 0 or h.experts != 1 or head.partial or !sl.fits(k, n)) return null;
        if (active_vocab == 0 or active_vocab > n) return null;
        if (!h.mul24 and std.mem.indexOfScalar(u32, &exl3.mm16.widths, h.halves) == null) return null;
        if (h.mul24 and hip.launches.exl3_mul24.widthIdx(h.halves) == null) return null;

        var codes = try hip.DeviceBuffer.alloc(d, sl.code2Bytes(k, n));
        errdefer codes.free();
        try codes.fill8(0);
        var scales = try hip.DeviceBuffer.alloc(d, sl.scaleBytes(k, n));
        errdefer scales.free();
        try scales.fill8(0);

        const eye = try gpa.alloc(u16, k * k);
        defer gpa.free(eye);
        @memset(eye, 0);
        for (0..k) |i| eye[i * k + i] = 0x3c00;
        var x = try hip.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(eye));
        defer x.free();
        var w = try hip.DeviceBuffer.alloc(d, 128 * n * 4);
        defer w.free();

        const one: exl3.mm16.Member = .{ .suh = h.suh, .t = storedHead(h, k, n), .svh = h.svh, .y = 0, .n = n };
        try sl.build2bEx(l, x.base(), w.base(), one, codes.base(), scales.base(), k, h.mul24, stream.handle);
        try stream.synchronize();

        var bmax = try hip.DeviceBuffer.alloc(d, sl.most_rows_2b * (n / 128) * 4);
        errdefer bmax.free();
        var list = try hip.DeviceBuffer.alloc(d, sl.most_rows_2b * hot * 4);
        errdefer list.free();

        return .{
            .codes = codes,
            .scales = scales,
            .bmax = bmax,
            .list = list,
            .k = k,
            .n = n,
            .active_vocab = active_vocab,
        };
    }

    pub fn deinit(sc: *Draft2b) void {
        sc.list.free();
        sc.bmax.free();
        sc.scales.free();
        sc.codes.free();
        sc.* = undefined;
    }

    pub fn bytes(sc: *const Draft2b) usize {
        return sc.codes.len + sc.scales.len + sc.bmax.len + sc.list.len;
    }

    /// Screened drafter logits [rows, head.n] (chunks >32 rows so C4 60-row draft stays on Draft2b).
    pub fn screenedDraft(sc: *const Draft2b, o: Ops, head: Projection, mixed: Tensor, rows: usize) !?Tensor {
        if (rows == 0 or !sl.fits(sc.k, sc.n) or mixed.kind != .bf16 or !o.fused() or o.prefill) return null;
        const h = head.exl3 orelse return null;
        const k = sc.k;
        const n = sc.n;
        const y: Tensor = .{ .ptr = try o.arena.take(rows * n * 2), .kind = .bf16 };
        const mark_at = o.arena.mark();
        defer o.arena.release(mark_at);
        const xh = try o.arena.take(rows * k * 2);
        try exl3.rotIn(o.l, mixed.ptr, @backingInt(mixed.kind), h.suh, xh, rows, k, o.stream);
        var c0: usize = 0;
        while (c0 < rows) : (c0 += sl.most_rows_2b) {
            const chunk = @min(sl.most_rows_2b, rows - c0);
            const y_c = y.ptr + c0 * n * 2;
            const xh_c = xh + c0 * k * 2;
            try sl.screen2b(o.l, .{
                .xh = xh_c,
                .codes = sc.codes.base(),
                .scales = sc.scales.base(),
                .y = y_c,
                .bmax = sc.bmax.base(),
                .y_kind = 2,
                .m = @intCast(chunk),
                .k = @intCast(k),
                .n = @intCast(n),
            }, o.stream);
            try sl.pick(o.l, sc.bmax.base(), sc.list.base(), chunk, n / 128, hot, o.stream);
            var r0: usize = 0;
            while (r0 < chunk) : (r0 += 16) {
                const part = @min(16, chunk - r0);
                const one: exl3.mm16.Member = .{ .suh = h.suh, .t = storedHead(h, k, n), .svh = h.svh, .y = y_c + r0 * n * 2, .n = n };
                try sl.projectEx(o.l, xh_c + r0 * k * 2, one, 2, part, k, sc.list.base() + r0 * hot * 4, part * hot, h.mul24, o.stream);
            }
        }
        return y;
    }

    /// Fast 2-bit screen + exact rescore of `draft_hot` blocks + 1-launch top-k (chunks >32 rows for C4).
    pub fn screenedDraftTopk(
        sc: *const Draft2b,
        o: Ops,
        head: Projection,
        mixed: Tensor,
        rows: usize,
        topk: usize,
        out_ids: u64,
        out_vals: u64,
    ) !bool {
        if (rows == 0 or !sl.fits(sc.k, sc.n) or mixed.kind != .bf16 or !o.fused() or o.prefill or topk == 0 or topk > 32) return false;
        const h = head.exl3 orelse return false;
        const k = sc.k;
        const n = sc.n;
        const mark_at = o.arena.mark();
        defer o.arena.release(mark_at);
        const y_chunk_rows = @min(sl.most_rows_2b, rows);
        const y_ptr = try o.arena.take(y_chunk_rows * n * 2);
        const xh = try o.arena.take(rows * k * 2);
        try exl3.rotIn(o.l, mixed.ptr, @backingInt(mixed.kind), h.suh, xh, rows, k, o.stream);
        const dh = draftHot();
        var c0: usize = 0;
        while (c0 < rows) : (c0 += sl.most_rows_2b) {
            const chunk = @min(sl.most_rows_2b, rows - c0);
            const xh_c = xh + c0 * k * 2;
            try sl.screen2b(o.l, .{
                .xh = xh_c,
                .codes = sc.codes.base(),
                .scales = sc.scales.base(),
                .y = 0,
                .bmax = sc.bmax.base(),
                .y_kind = 2,
                .m = @intCast(chunk),
                .k = @intCast(k),
                .n = @intCast(n),
            }, o.stream);
            try sl.pick(o.l, sc.bmax.base(), sc.list.base(), chunk, n / 128, dh, o.stream);
            var r0: usize = 0;
            while (r0 < chunk) : (r0 += 16) {
                const part = @min(16, chunk - r0);
                const one: exl3.mm16.Member = .{ .suh = h.suh, .t = storedHead(h, k, n), .svh = h.svh, .y = y_ptr + r0 * n * 2, .n = n };
                try sl.projectEx(o.l, xh_c + r0 * k * 2, one, 2, part, k, sc.list.base() + r0 * dh * 4, part * dh, h.mul24, o.stream);
            }
            try sl.draftTopk(o.l, y_ptr, sc.list.base(), chunk, n, sc.active_vocab, dh, topk, out_ids + c0 * topk * 4, out_vals + c0 * topk * 4, o.stream);
        }
        return true;
    }
};

test "Draft2b sizing fits Muse 6656x202112 at ~341 MiB without 1 GiB exact planes" {
    const k: usize = 6656;
    const n: usize = 202112;
    try std.testing.expect(sl.fits(k, n));
    try std.testing.expect(sl.takes2b(15, k, n));
    try std.testing.expect(sl.takes2b(16, k, n));
    try std.testing.expect(exl3.mm16.sliceFits(k, 1));
    try std.testing.expect(!sl.fits(8192, n));
    try std.testing.expectEqual(@as(usize, 336314368), sl.code2Bytes(k, n));
    try std.testing.expectEqual(@as(usize, 21019648), sl.scaleBytes(k, n));
    try std.testing.expectEqual(@as(usize, 357334016), draft2bPlaneBytes(k, n));
    try std.testing.expectEqual(@as(usize, 357334016 + 32 * 1579 * 4 + 32 * 32 * 4), draft2bTotalBytes(k, n));
}

test "parseDraftHot accepts 4..32 and defaults to 4" {
    try std.testing.expectEqual(@as(usize, 4), parseDraftHot(null));
    try std.testing.expectEqual(@as(usize, 4), parseDraftHot("4"));
    try std.testing.expectEqual(@as(usize, 8), parseDraftHot("8"));
    try std.testing.expectEqual(@as(usize, 16), parseDraftHot("16"));
    try std.testing.expectEqual(@as(usize, 32), parseDraftHot("32"));
    try std.testing.expectEqual(@as(usize, 4), parseDraftHot("3"));
    try std.testing.expectEqual(@as(usize, 4), parseDraftHot("33"));
    try std.testing.expectEqual(@as(usize, 4), parseDraftHot("bad"));
}
