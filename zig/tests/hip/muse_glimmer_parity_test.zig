//! Muse Glimmer HIP prompt logits, teacher-forced, against a PyTorch reference's fp32 rows (KL, top-1, max diff).
const std = @import("std");
const hip = @import("hip");
const core = @import("core");
const family = @import("muse_glimmer");
const platform = @import("sys");
const c = family.config;
const Engine = family.engine.Engine;
const a = std.testing.allocator;

/// The worst row KL(ref || hip) a pass admits; a top-1 flip within `tie_ulps` bf16 steps of the logit is a near-tie.
const max_kl = 0.05;
const tie_ulps = 2;

/// The bf16 step at `x`: the engine keeps logits in bf16, so it cannot order tokens closer than this.
fn ulp(x: f32) f32 {
    return std.math.ldexp(@as(f32, 1), std.math.ilogb(@abs(x)) - 7);
}

const Tally = struct {
    rows: usize = 0,
    kl_sum: f64 = 0,
    kl_max: f64 = 0,
    flips: usize = 0,
    ties: usize = 0,
    max_abs: f32 = 0,

    fn row(t: *Tally, ref: []const f32, got: []const u16, at: usize) void {
        var rm: f32 = -std.math.inf(f32);
        var gm: f32 = -std.math.inf(f32);
        var rtop: usize = 0;
        var gtop: usize = 0;
        for (ref, got, 0..) |r, bits, i| {
            const g: f32 = @bitCast(@as(u32, bits) << 16);
            t.max_abs = @max(t.max_abs, @abs(r - g));
            if (r > rm) {
                rm = r;
                rtop = i;
            }
            if (g > gm) {
                gm = g;
                gtop = i;
            }
        }
        var rs: f64 = 0;
        var gs: f64 = 0;
        for (ref, got) |r, bits| {
            rs += @exp(@as(f64, r - rm));
            gs += @exp(@as(f64, @as(f32, @bitCast(@as(u32, bits) << 16)) - gm));
        }
        const rl = @log(rs);
        const gl = @log(gs);
        var kl: f64 = 0;
        for (ref, got) |r, bits| {
            const lp = @as(f64, r - rm) - rl;
            const lq = @as(f64, @as(f32, @bitCast(@as(u32, bits) << 16)) - gm) - gl;
            kl += @exp(lp) * (lp - lq);
        }
        t.rows += 1;
        t.kl_sum += kl;
        t.kl_max = @max(t.kl_max, kl);
        if (rtop != gtop) {
            const g_r: f32 = @bitCast(@as(u32, got[rtop]) << 16);
            std.debug.print("  row {d}: ref top {d} ({d:.3}) over {d} by {d:.3}; hip top {d} ({d:.3}) over {d} by {d:.3}; KL {e:.2}\n", .{ at, rtop, ref[rtop], gtop, ref[rtop] - ref[gtop], gtop, gm, rtop, gm - g_r, kl });
            if (ref[rtop] - ref[gtop] < tie_ulps * ulp(ref[rtop])) t.ties += 1 else t.flips += 1;
        }
    }

    fn report(t: Tally, name: []const u8) void {
        std.debug.print("{s}: rows {d} mean KL {e:.3} max KL {e:.3} top-1 flips {d} near-ties {d} max |diff| {d:.4}\n", .{ name, t.rows, t.kl_sum / @as(f64, @floatFromInt(t.rows)), t.kl_max, t.flips, t.ties, t.max_abs });
    }

    fn check(t: Tally) !void {
        try std.testing.expect(t.kl_max < max_kl);
        try std.testing.expectEqual(@as(usize, 0), t.flips);
    }
};

fn compare(e: *Engine, logits: u64, n: usize, ref: []const f32, first: usize, t: *Tally) !void {
    try e.stream.synchronize();
    const got = try a.alloc(u16, n * c.vocab);
    defer a.free(got);
    const device: hip.DeviceBuffer = .{ .r = e.stream.r, .ptr = @ptrFromInt(logits), .len = got.len * 2 };
    try device.download(0, std.mem.sliceAsBytes(got));
    for (0..n) |i| t.row(ref[(first + i) * c.vocab ..][0..c.vocab], got[i * c.vocab ..][0..c.vocab], first + i);
}

test "muse_glimmer HIP parity: the bf16 step doubles with each binade" {
    try std.testing.expectEqual(@as(f32, 0.125), ulp(17.8));
    try std.testing.expectEqual(@as(f32, 0.0625), ulp(-9.5));
}

test "muse_glimmer HIP parity: teacher-forced logits match the PyTorch reference in prompt, verify and decode rows" {
    const dir = platform.getenv("TF_MG_DIR") orelse return error.MissingCheckpointPath;
    const ids_path = platform.getenv("TF_MG_IDS") orelse return error.MissingReferenceIds;
    const rows_path = platform.getenv("TF_MG_ROWS") orelse return error.MissingReferenceRows;
    const ids_bytes = try std.Io.Dir.cwd().readFileAlloc(std.testing.io, ids_path, a, .limited(1 << 20));
    defer a.free(ids_bytes);
    const parsed = try std.json.parseFromSlice([]u32, a, ids_bytes, .{});
    defer parsed.deinit();
    const ids = parsed.value;
    const rows_bytes = try std.Io.Dir.cwd().readFileAlloc(std.testing.io, rows_path, a, .limited(1 << 30));
    defer a.free(rows_bytes);
    const arr = try core.npy.parse(rows_bytes);
    try std.testing.expectEqualStrings("<f4", arr.descr);
    try std.testing.expectEqual(ids.len * c.vocab * 4, arr.data.len);
    const ref = try a.alloc(f32, ids.len * c.vocab);
    defer a.free(ref);
    @memcpy(std.mem.sliceAsBytes(ref), arr.data);
    const chunk: usize = @max(256, std.mem.alignForward(usize, ids.len, 32));
    const dev: hip.Device = .{ .index = 0, .caps = hip.Device.capsOf(0) orelse return error.NoDevice, .policy = .{} };
    const e = try Engine.load(a, std.testing.io, dev, dir, .{ .window = 4096, .streams = 1, .chunk = chunk });
    defer e.deinit();
    try e.kv.open(0, 4096);
    var rounds: Tally = .{};
    var at: usize = 0;
    while (at < ids.len) : (at += family.engine.round_rows) {
        const n = @min(family.engine.round_rows, ids.len - at);
        const seg = [_]family.engine.Segment{.{ .slot = 0, .tokens = ids[at..][0..n], .p0 = at, .splice = null }};
        const logits = (try e.forward(&seg, true, n)).?;
        try compare(e, logits, n, ref, at, &rounds);
    }
    rounds.report("32-row prompt rounds (GEMV, prefill attention)");
    var verified: Tally = .{};
    at = 0;
    while (at < ids.len) : (at += family.engine.round_rows) {
        const n = @min(family.engine.round_rows, ids.len - at);
        const seg = [_]family.engine.Segment{.{ .slot = 0, .tokens = ids[at..][0..n], .p0 = at, .splice = null }};
        const logits = (try e.forward(&seg, false, n)).?;
        try compare(e, logits, n, ref, at, &verified);
    }
    verified.report("32-row verify rounds (16-row groups)");
    var decoded: Tally = .{};
    for (0..ids.len) |i| {
        const seg = [_]family.engine.Segment{.{ .slot = 0, .tokens = ids[i..][0..1], .p0 = i, .splice = null }};
        const logits = (try e.forward(&seg, false, 1)).?;
        try compare(e, logits, 1, ref, i, &decoded);
    }
    decoded.report("one-row decode");
    var whole: Tally = .{};
    const heads = @min(family.engine.round_rows, ids.len);
    const seg = [_]family.engine.Segment{.{ .slot = 0, .tokens = ids, .p0 = 0, .splice = null }};
    const logits = (try e.forward(&seg, true, heads)).?;
    try compare(e, logits, heads, ref, ids.len - heads, &whole);
    whole.report("one chunk (every prompt row in one forward)");
    try rounds.check();
    try verified.check();
    try decoded.check();
    try whole.check();
}
