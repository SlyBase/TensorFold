//! Exact lossless 4b+2b `head_screen=on` for decode rounds (rows <= 8, greedy + top_k sampled).
const std = @import("std");
const hip = @import("hip");
const model = @import("model.zig");

const exl3 = hip.launches.exl3;
const sl = exl3.mm16.screen;
const Ops = hip.ops.Ops;
const Tensor = hip.ops.Tensor;

/// Initial top blocks rescored by mm16 to tighten `best_val[r]` before Stage 2 pruning (drafter keeps 32).
pub const hot: usize = 32;
pub const exact_hot: usize = 16;

/// Optional fast 2-bit plane attached only when a drafter opens (drafter tokens are verified by exact target).
pub const Draft2b = struct { codes: u64, scales: u64, bmax: u64, list: u64 };

/// Persistent 4b+2b planes, exact L2 residual norms, fixed per-round scratch, and optional drafter 2-bit plane.
pub const Screen = struct {
    codes4: u64,
    scales4: u64,
    codes2: u64,
    scales2: u64,
    enorm4: u64,
    enorm6: u64,
    bmax: u64,
    bub4: u64,
    xstats: u64,
    list: u64,
    best_val: u64,
    need_s2: u64,
    surv_list: u64,
    k_req: u64,
    draft2b: ?Draft2b = null,
};

/// Build the exact 4b+4b screen of the trellis `head` (null where unsupported); its buffers join `buffers`.
pub fn build(gpa: std.mem.Allocator, d: *const hip.Runtime, l: *const hip.Launcher, stream: hip.Stream, head: model.Projection, buffers: *std.ArrayList(hip.DeviceBuffer)) !?Screen {
    const h = head.exl3 orelse return null;
    const k: usize = head.k;
    const n: usize = head.n;
    if (!l.dense.wmma12 or l.exl3.flags == 0 or h.experts != 1 or head.partial or !sl.fits(k, n)) return null;
    if (std.mem.indexOfScalar(u32, &exl3.mm16.widths, h.halves) == null) return null;
    const nb = n / 128;
    var sc: Screen = undefined;
    inline for (
        .{ "codes4", "scales4", "codes2", "scales2", "enorm4", "enorm6", "bmax", "bub4", "xstats", "list", "best_val", "need_s2", "surv_list", "k_req" },
        .{
            sl.code4Bytes(k, n),
            sl.scaleBytes(k, n),
            sl.code4Bytes(k, n),
            sl.scaleBytes(k, n),
            sl.enormBytes(n),
            sl.enormBytes(n),
            sl.most_rows * nb * 4,
            sl.bub4Bytes(sl.most_rows, n),
            sl.xstatsBytes(sl.most_rows, k),
            sl.most_rows * hot * 4,
            sl.most_rows * 4,
            nb,
            nb * 4,
            sl.most_rows * 4,
        },
    ) |f, bytes| {
        var b = try hip.DeviceBuffer.alloc(d, bytes);
        errdefer b.free();
        try b.fill8(0);
        try buffers.append(gpa, b);
        @field(sc, f) = b.base();
    }
    // The head's columns in rotated space: identity rows of xh through the decode head's own mm16, in fp32.
    const eye = try gpa.alloc(u16, k * k);
    defer gpa.free(eye);
    @memset(eye, 0);
    for (0..k) |i| eye[i * k + i] = 0x3c00;
    var x = try hip.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(eye));
    defer x.free();
    var w = try hip.DeviceBuffer.alloc(d, 128 * n * 4);
    defer w.free();
    var wsq = try hip.DeviceBuffer.alloc(d, n * 4);
    defer wsq.free();
    const one: exl3.mm16.Member = .{ .suh = h.suh, .t = exl3.stored(h.trellis, h.halves, n), .svh = h.svh, .y = 0, .n = n };
    const planes: sl.Planes = .{
        .codes4 = sc.codes4,
        .scales4 = sc.scales4,
        .codes2 = sc.codes2,
        .scales2 = sc.scales2,
        .enorm4 = sc.enorm4,
        .enorm6 = sc.enorm6,
    };
    try sl.buildEx(l, x.base(), w.base(), wsq.base(), one, planes, k, h.mul24, stream.handle);
    try stream.synchronize();
    sc.draft2b = null;
    return sc;
}

/// Build the fast 2-bit drafter-only plane on an existing screen (no-op if screen absent or already built).
pub fn attachDraft2b(gpa: std.mem.Allocator, d: *const hip.Runtime, l: *const hip.Launcher, stream: hip.Stream, m: *model.Model, buffers: *std.ArrayList(hip.DeviceBuffer)) !void {
    const sc = &(m.head_screen orelse return);
    if (sc.draft2b != null) return;
    const h = m.head.exl3 orelse return;
    const k: usize = m.head.k;
    const n: usize = m.head.n;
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
    const one: exl3.mm16.Member = .{ .suh = h.suh, .t = exl3.stored(h.trellis, h.halves, n), .svh = h.svh, .y = 0, .n = n };
    try sl.build2bEx(l, x.base(), w.base(), one, codes.base(), scales.base(), k, h.mul24, stream.handle);
    try stream.synchronize();
    try buffers.append(gpa, codes);
    errdefer _ = buffers.pop();
    try buffers.append(gpa, scales);
    errdefer _ = buffers.pop();
    var bmax = try hip.DeviceBuffer.alloc(d, sl.most_rows_2b * (n / 128) * 4);
    errdefer bmax.free();
    var list = try hip.DeviceBuffer.alloc(d, sl.most_rows_2b * hot * 4);
    errdefer list.free();
    try buffers.append(gpa, bmax);
    errdefer _ = buffers.pop();
    try buffers.append(gpa, list);
    sc.draft2b = .{ .codes = codes.base(), .scales = scales.base(), .bmax = bmax.base(), .list = list.base() };
}

/// Whether `screened` ran for a non-prefill decode round of `rows` rows on `m`.
pub fn takes(m: *const model.Model, rows: usize) bool {
    if (m.head_screen == null or m.tp != null or m.act != .bf16) return false;
    return sl.takes(rows, m.head.k, m.head.n);
}

/// Stage per-row top-k thresholds before `e.round`; a row needing full logits marks the round full (no screen).
pub fn stageK(e: anytype, reqs: anytype) void {
    e.drawer.full_round = false;
    if (!takes(&e.weights.model, reqs.len)) return;
    const dst = e.drawer.screenK(reqs.len);
    for (reqs, dst) |r, *k| {
        k.* = @intCast(r.screenK() orelse 1);
        if (r.needsFullLogits()) e.drawer.full_round = true;
    }
}

/// A round's logits [rows, vocab], through the exact screen when eligible, and greedy rows' argmax on the device.
pub fn roundLogits(e: anytype, o: Ops, mixed: Tensor, rows: usize) !Tensor {
    const m = &e.weights.model;
    const k_host: ?[]const u8 = if (m.head_screen != null and takes(m, rows)) std.mem.sliceAsBytes(e.drawer.screenK(rows)) else null;
    const screen = if (e.drawer.full_round) null else try screenedWithK(o, m, mixed, rows, &e.driver, k_host);
    const logits = screen orelse try e.logits(o, mixed, rows);
    if (m.tp == null and rows <= e.drawer.rows) {
        try o.argmaxRows(logits, rows, e.cfg.vocab, e.drawer.argmaxAt());
        if (o.stream != hip.counting) try e.drawer.downloadArgmax(rows, o.stream);
    }
    return logits;
}

/// Recompute exact full logits from `mixed` when a screened round has non-greedy draws, masks, penalties, or logprobs.
pub fn resolveFull(e: anytype, o: Ops, mixed: Tensor, logits: Tensor, reqs: anytype, out: anytype, argmax_copied: *bool) !Tensor {
    const full = e.drawer.full_round;
    e.drawer.full_round = false;
    if (full or !takes(&e.weights.model, reqs.len)) return logits;
    var need = false;
    for (reqs) |r| if (r.needsFullLogits()) {
        need = true;
        break;
    };
    if (!need) for (out) |v| if (v.rows.len > 0) {
        need = true;
        break;
    };
    if (!need) return logits;
    argmax_copied.* = false;
    return try e.logits(o, mixed, reqs.len);
}

/// Exact lossless screened logits [rows, vocab] (surviving blocks carry mm16 bits; pruned columns < exact argmax).
pub fn screened(o: Ops, m: *const model.Model, mixed: Tensor, rows: usize) !?Tensor {
    return screenedWithK(o, m, mixed, rows, null, null);
}

fn screenedWithK(o: Ops, m: *const model.Model, mixed: Tensor, rows: usize, d: ?*const hip.Runtime, k_host: ?[]const u8) !?Tensor {
    const sc = m.head_screen orelse return null;
    if (m.tp != null or !sl.takes(rows, m.head.k, m.head.n) or mixed.kind != .bf16 or !o.fused() or o.prefill) return null;
    const h = m.head.exl3 orelse return null;
    const k: usize = m.head.k;
    const n: usize = m.head.n;
    const nb = n / 128;
    const y: Tensor = .{ .ptr = try o.arena.take(rows * n * 2), .kind = .bf16 };
    const mark_at = o.arena.mark();
    defer o.arena.release(mark_at);
    const xh = try o.arena.take(rows * k * 2);
    const y_f32 = try o.arena.take(rows * n * 4);
    var k_req_dev: u64 = 0;
    if (k_host) |bytes| if (d) |drv| {
        k_req_dev = sc.k_req;
        if (o.stream != hip.counting) try hip.runtime.check(drv.api.hipMemcpyHtoDAsync(@ptrFromInt(sc.k_req), bytes.ptr, bytes.len, o.stream));
    };
    try exl3.rotIn(o.l, mixed.ptr, @backingInt(mixed.kind), h.suh, xh, rows, k, o.stream);
    try sl.screen(o.l, .{
        .xh = xh,
        .codes = sc.codes4,
        .scales = sc.scales4,
        .enorm = sc.enorm4,
        .y = y.ptr,
        .y_f32 = y_f32,
        .bmax = sc.bmax,
        .bub = sc.bub4,
        .xstats = sc.xstats,
        .y_kind = 2,
        .m = @intCast(rows),
        .k = @intCast(k),
        .n = @intCast(n),
    }, o.stream);
    try sl.pick(o.l, sc.bmax, sc.list, rows, nb, exact_hot, o.stream);
    const one: exl3.mm16.Member = .{ .suh = h.suh, .t = exl3.stored(h.trellis, h.halves, n), .svh = h.svh, .y = y.ptr, .n = n };
    try sl.projectEx(o.l, xh, one, 2, rows, k, sc.list, rows * exact_hot, h.mul24, o.stream);
    try sl.mark(o.l, .{
        .y = y.ptr,
        .list0 = sc.list,
        .bub4 = sc.bub4,
        .best_val = sc.best_val,
        .need_s2 = sc.need_s2,
        .k_req = k_req_dev,
        .y_kind = 2,
        .m = @intCast(rows),
        .n = @intCast(n),
        .hot = @intCast(exact_hot),
    }, o.stream);
    try sl.refine(o.l, .{
        .xh = xh,
        .codes2 = sc.codes2,
        .scales2 = sc.scales2,
        .enorm6 = sc.enorm6,
        .enorm4 = sc.enorm4,
        .xstats = sc.xstats,
        .y_f32 = y_f32,
        .need_s2 = sc.need_s2,
        .best_val = sc.best_val,
        .y = y.ptr,
        .surv_list = sc.surv_list,
        .y_kind = 2,
        .m = @intCast(rows),
        .k = @intCast(k),
        .n = @intCast(n),
    }, o.stream);
    try sl.projectEx(o.l, xh, one, 2, rows, k, sc.surv_list, nb, h.mul24, o.stream);
    return y;
}

/// Fast 2-bit top-hot screen for drafter logits only (never used for target draws; falls back to `screened`).
pub fn screenedDraft(o: Ops, m: *const model.Model, mixed: Tensor, rows: usize) !?Tensor {
    const sc = m.head_screen orelse return null;
    const d2 = sc.draft2b orelse return screened(o, m, mixed, rows);
    if (m.tp != null or !sl.takes2b(rows, m.head.k, m.head.n) or mixed.kind != .bf16 or !o.fused() or o.prefill) return null;
    const h = m.head.exl3 orelse return null;
    const k: usize = m.head.k;
    const n: usize = m.head.n;
    const y: Tensor = .{ .ptr = try o.arena.take(rows * n * 2), .kind = .bf16 };
    const mark_at = o.arena.mark();
    defer o.arena.release(mark_at);
    const xh = try o.arena.take(rows * k * 2);
    try exl3.rotIn(o.l, mixed.ptr, @backingInt(mixed.kind), h.suh, xh, rows, k, o.stream);
    try sl.screen2b(o.l, .{ .xh = xh, .codes = d2.codes, .scales = d2.scales, .y = y.ptr, .bmax = d2.bmax, .y_kind = 2, .m = @intCast(rows), .k = @intCast(k), .n = @intCast(n) }, o.stream);
    try sl.pick(o.l, d2.bmax, d2.list, rows, n / 128, hot, o.stream);
    // the hot blocks' exact rescoring takes 16 rows a launch, each with its own rows' picks
    var r0: usize = 0;
    while (r0 < rows) : (r0 += 16) {
        const part = @min(16, rows - r0);
        const one: exl3.mm16.Member = .{ .suh = h.suh, .t = exl3.stored(h.trellis, h.halves, n), .svh = h.svh, .y = y.ptr + r0 * n * 2, .n = n };
        try sl.projectEx(o.l, xh + r0 * k * 2, one, 2, part, k, d2.list + r0 * hot * 4, part * hot, h.mul24, o.stream);
    }
    return y;
}
