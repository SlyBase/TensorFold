//! F1 (TF_R1_F1=1) host tests: eligibility, layout, dispatch gate, load-time pack with a fake device. No GPU.
const std = @import("std");
const f1 = @import("hip/ops/exl3_f1.zig");
const Matrix = @import("core/quant/exl3.zig").Matrix;

fn gdn(halves: u8) Matrix {
    return .{ .trellis = 0x1000, .suh = 0x2000, .svh = 0x3000, .halves = halves, .packed_nb = true };
}

test "flag: only the exact value 1 turns F1 on" {
    try std.testing.expect(!f1.enabledFrom(null));
    for ([_][]const u8{ "", "0", "true", "on", "2", "01", " 1", "1 " }) |v| try std.testing.expect(!f1.enabledFrom(v));
    try std.testing.expect(f1.enabledFrom("1"));
}

test "eligible: mul1 k12 GDN out_proj 4096x2048 only" {
    try std.testing.expect(f1.eligible(gdn(12), 4096, 2048));
    var mul24 = gdn(12);
    mul24.mul24 = true;
    try std.testing.expect(!f1.eligible(mul24, 4096, 2048));
    try std.testing.expect(!f1.eligible(gdn(8), 4096, 2048));
    try std.testing.expect(!f1.eligible(gdn(16), 4096, 2048));
    try std.testing.expect(!f1.eligible(gdn(12), 2048, 4096));
    try std.testing.expect(!f1.eligible(gdn(12), 4096, 4096));
    var stack = gdn(12);
    stack.experts = 4;
    try std.testing.expect(!f1.eligible(stack, 4096, 2048));
    var done = gdn(12);
    done.int8_pre = 0x9000;
    try std.testing.expect(!f1.eligible(done, 4096, 2048));
}

test "dispatch gate: prefill rows 17..511, never window, never without copy" {
    const p: u64 = 0x9000;
    try std.testing.expect(!f1.usable(true, false, 16, p, 4096, 2048));
    try std.testing.expect(f1.usable(true, false, 17, p, 4096, 2048));
    try std.testing.expect(f1.usable(true, false, 90, p, 4096, 2048));
    try std.testing.expect(f1.usable(true, false, 511, p, 4096, 2048));
    try std.testing.expect(!f1.usable(true, false, 512, p, 4096, 2048));
    try std.testing.expect(!f1.usable(true, true, 90, p, 4096, 2048));
    try std.testing.expect(!f1.usable(false, false, 90, p, 4096, 2048));
    try std.testing.expect(!f1.usable(true, false, 90, 0, 4096, 2048));
    try std.testing.expect(!f1.usable(true, false, 90, p, 4096, 4096));
}

test "layout: strides mirror the existing prepack consumer for packed and raw trellis" {
    const a = f1.strides(true, 4096, 2048);
    try std.testing.expectEqual(@as(i64, 8 * 64), a.stride_k);
    try std.testing.expectEqual(@as(i64, (4096 / 16) * 8 * 64), a.stride_nb);
    const b = f1.strides(false, 4096, 2048);
    try std.testing.expectEqual(@as(i64, (2048 / 16) * 64), b.stride_k);
    try std.testing.expectEqual(@as(i64, 8 * 64), b.stride_nb);
    try std.testing.expectEqual(@as(usize, 4096 * 2048), f1.copyBytes(4096, 2048));
    // one uint8 per weight: 64 words (256 B) per 16x16 tile
    try std.testing.expectEqual(@as(usize, 4096 / 16 * 2048 / 16 * 256), f1.copyBytes(4096, 2048));
}

const Fake = struct {
    next: u64 = 0x100000,
    live: usize = 0,
    fail_alloc_at: ?usize = null,
    fail_prepack_at: ?usize = null,
    fail_sync: bool = false,
    fail_adopt_at: ?usize = null,
    allocs: usize = 0,
    prepacks: usize = 0,
    syncs: usize = 0,
    adopts: usize = 0,
    synced_before_adopt: bool = true,
    alloc_len: usize = 0,
    last: struct { halves: u32 = 0, t: u64 = 0, q: u64 = 0, k: usize = 0, n: usize = 0 } = .{},
    owner: std.ArrayList(u64) = .empty,

    pub const Buf = struct { ptr: u64 };
    pub fn alloc(s: *Fake, len: usize) !Buf {
        if (s.fail_alloc_at) |i| if (s.allocs == i) return error.OutOfMemory;
        s.allocs += 1;
        s.alloc_len = len;
        s.live += 1;
        s.next += 0x10000;
        return .{ .ptr = s.next };
    }
    pub fn free(s: *Fake, b: Buf) void {
        _ = b;
        s.live -= 1;
    }
    pub fn adopt(s: *Fake, b: Buf) !void {
        if (s.syncs == 0) s.synced_before_adopt = false;
        if (s.fail_adopt_at) |i| if (s.adopts == i) return error.OutOfMemory;
        s.adopts += 1;
        try s.owner.append(std.testing.allocator, b.ptr);
    }
    pub fn prepack(s: *Fake, halves: u32, t: u64, q: u64, k: usize, n: usize) !void {
        if (s.fail_prepack_at) |i| if (s.prepacks == i) return error.LaunchFailed;
        s.prepacks += 1;
        s.last = .{ .halves = halves, .t = t, .q = q, .k = k, .n = n };
    }
    pub fn sync(s: *Fake) !void {
        if (s.fail_sync) return error.SyncFailed;
        s.syncs += 1;
    }
};

const Item = f1.Item(Matrix);

fn items(comptime n: usize, mats: *[n]Matrix, k: usize, nn: usize) [n]Item {
    var out: [n]Item = undefined;
    for (&out, mats) |*it, *m| it.* = .{ .mat = m, .k = k, .n = nn };
    return out;
}

test "pack: copies only eligible, keeps the original trellis, one sync before commit" {
    var f: Fake = .{};
    defer f.owner.deinit(std.testing.allocator);
    var mats = [_]Matrix{ gdn(12), gdn(12), gdn(8) };
    const its = items(3, &mats, 4096, 2048);
    const rep = try f1.pack(Matrix, &f, &its, true);
    try std.testing.expectEqual(@as(usize, 2), rep.packed_count);
    try std.testing.expectEqual(@as(usize, 1), rep.skipped);
    try std.testing.expectEqual(@as(usize, 2 * 4096 * 2048), rep.bytes);
    try std.testing.expectEqual(@as(usize, 1), f.syncs);
    try std.testing.expect(f.synced_before_adopt);
    try std.testing.expectEqual(@as(usize, 4096 * 2048), f.alloc_len);
    try std.testing.expectEqual(@as(u32, 12), f.last.halves);
    try std.testing.expectEqual(@as(u64, 0x1000), f.last.t); // source = the stored trellis
    try std.testing.expectEqual(f.owner.items[1], f.last.q);
    for (mats[0..2], f.owner.items) |m, p| {
        try std.testing.expectEqual(p, m.int8_pre);
        try std.testing.expectEqual(@as(u64, 0x1000), m.trellis); // original kept for decode/verify
        try std.testing.expectEqual(@as(u64, 0x2000), m.suh);
        try std.testing.expect(m.packed_nb);
    }
    try std.testing.expectEqual(@as(u64, 0), mats[2].int8_pre);
    try std.testing.expectEqual(@as(usize, 2), f.live); // ownership moved to the weights list, freed there
}

test "pack: exl3_int8 not on is an error, no allocation" {
    var f: Fake = .{};
    defer f.owner.deinit(std.testing.allocator);
    var mats = [_]Matrix{gdn(12)};
    const its = items(1, &mats, 4096, 2048);
    try std.testing.expectError(error.NeedsInt8, f1.pack(Matrix, &f, &its, false));
    try std.testing.expectEqual(@as(usize, 0), f.allocs);
    try std.testing.expectEqual(@as(u64, 0), mats[0].int8_pre);
}

test "pack: nothing eligible is an error, not silent success" {
    var f: Fake = .{};
    defer f.owner.deinit(std.testing.allocator);
    var mats = [_]Matrix{ gdn(8), gdn(16) };
    const its = items(2, &mats, 4096, 2048);
    try std.testing.expectError(error.NothingPacked, f1.pack(Matrix, &f, &its, true));
    try std.testing.expectError(error.NothingPacked, f1.pack(Matrix, &f, &.{}, true));
    try std.testing.expectEqual(@as(usize, 0), f.allocs);
}

test "pack: second pack over the same matrices is refused" {
    var f: Fake = .{};
    defer f.owner.deinit(std.testing.allocator);
    var mats = [_]Matrix{gdn(12)};
    const its = items(1, &mats, 4096, 2048);
    _ = try f1.pack(Matrix, &f, &its, true);
    try std.testing.expectError(error.AlreadyPacked, f1.pack(Matrix, &f, &its, true));
    try std.testing.expectEqual(@as(usize, 1), f.allocs);
}

test "pack: alloc, launch, sync and adopt failures free everything and leave no pointer" {
    const Case = struct { alloc: ?usize = null, pre: ?usize = null, sync: bool = false, adopt: ?usize = null, err: anyerror };
    const cases = [_]Case{
        .{ .alloc = 2, .err = error.OutOfMemory },
        .{ .pre = 1, .err = error.LaunchFailed },
        .{ .sync = true, .err = error.SyncFailed },
        .{ .adopt = 1, .err = error.OutOfMemory },
    };
    for (cases) |c| {
        var f: Fake = .{ .fail_alloc_at = c.alloc, .fail_prepack_at = c.pre, .fail_sync = c.sync, .fail_adopt_at = c.adopt };
        defer f.owner.deinit(std.testing.allocator);
        var mats = [_]Matrix{ gdn(12), gdn(12), gdn(12) };
        const its = items(3, &mats, 4096, 2048);
        try std.testing.expectError(c.err, f1.pack(Matrix, &f, &its, true));
        for (mats) |m| try std.testing.expectEqual(@as(u64, 0), m.int8_pre);
        // what the owner list already holds is freed with the weights; everything else was freed here
        try std.testing.expectEqual(f.owner.items.len, f.live);
    }
}

test "dispatch counter records hits and reports a silent run" {
    f1.resetHits();
    try std.testing.expectError(error.NeverDispatched, f1.requireHits(true));
    f1.recordHit();
    f1.recordHit();
    try std.testing.expectEqual(@as(u64, 2), f1.hits());
    try f1.requireHits(true);
    f1.resetHits();
    try f1.requireHits(false); // F1 off: zero hits is the expected state
}

test "enabled() reads TF_R1_F1 from the environment (default off in the test run)" {
    const v = std.c.getenv(f1.env_name);
    const want = if (v) |p| f1.enabledFrom(std.mem.span(p)) else false;
    try std.testing.expectEqual(want, f1.enabled());
}
