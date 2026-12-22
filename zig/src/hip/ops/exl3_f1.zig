//! F1 (opt-in `TF_R1_F1=1`): a load-time uint8 prepack copy of Flash Next's GDN `linear_attn.out_proj` (mul1, k12,
//! K=4096, N=2048) for prefill rows 17..511 outside windows. Pure host logic: eligibility, layout, dispatch gate, load pack.
const std = @import("std");

pub const env_name = "TF_R1_F1";
/// Prefill rows served from the copy: [min_rows, max_rows). From `prepack_min_rows` the arena prepack already applies.
pub const min_rows: usize = 17;
pub const max_rows: usize = 512;
pub const k_dim: usize = 4096;
pub const n_dim: usize = 2048;
pub const halves: u8 = 12;
pub const max_items: usize = 256;

pub const Error = error{ NeedsInt8, NothingPacked, AlreadyPacked, TooMany, NeverDispatched };

/// On only for the exact value `1`.
pub fn enabledFrom(v: ?[]const u8) bool {
    const s = v orelse return false;
    return std.mem.eql(u8, s, "1");
}

pub fn enabled() bool {
    const p = std.c.getenv(env_name) orelse return false;
    return enabledFrom(std.mem.span(p));
}

/// The matrix `m` (K=`k`, N=`n`) takes a copy: mul1 k12 4096x2048, single, not yet copied.
pub fn eligible(m: anytype, k: usize, n: usize) bool {
    return m.halves == halves and !m.mul24 and m.experts == 1 and m.int8_pre == 0 and k == k_dim and n == n_dim;
}

/// Prefill dispatch: a copy exists, 17..511 rows, prefill and not a window (decode and verify).
pub fn usable(prefill: bool, window: bool, rows: usize, int8_pre: u64, k: usize, n: usize) bool {
    return prefill and !window and int8_pre != 0 and rows >= min_rows and rows < max_rows and k == k_dim and n == n_dim;
}

pub const Strides = struct { stride_k: i64, stride_nb: i64 };

/// Strides (32-bit words) of the copy, the same the arena prepack consumer uses: tile order follows the stored trellis.
pub fn strides(packed_nb: bool, k: usize, n: usize) Strides {
    if (packed_nb) {
        const sk: i64 = 8 * 64;
        return .{ .stride_k = sk, .stride_nb = @as(i64, @intCast(k / 16)) * sk };
    }
    return .{ .stride_k = @intCast((n / 16) * 64), .stride_nb = 8 * 64 };
}

pub fn copyBytes(k: usize, n: usize) usize {
    return k * n;
}

var hit_count: std.atomic.Value(u64) = .init(0);
pub fn recordHit() void {
    _ = hit_count.fetchAdd(1, .monotonic);
}
pub fn hits() u64 {
    return hit_count.load(.monotonic);
}
pub fn resetHits() void {
    hit_count.store(0, .monotonic);
}
/// With F1 on, a run that never took the copy is a failure to report, not a quiet pass.
pub fn requireHits(on: bool) Error!void {
    if (on and hits() == 0) return error.NeverDispatched;
}

pub fn Item(comptime Matrix: type) type {
    return struct { mat: *Matrix, k: usize, n: usize };
}

pub const Report = struct { packed_count: usize, skipped: usize, bytes: usize };

/// Packs a uint8 copy of each eligible matrix with `be` (the existing prepack kernel), originals untouched.
/// `be`: `Buf`, `alloc(len) !Buf`, `free(Buf)`, `adopt(Buf) !void` (owner frees later; on error the caller frees),
/// `prepack(halves, t, q, k, n) !void`, `sync() !void`. Pointers are published only after every launch finished and
/// every buffer has an owner; on any error nothing is published and unowned buffers are freed.
pub fn pack(comptime Matrix: type, be: anytype, list: []const Item(Matrix), int8_on: bool) !Report {
    if (!int8_on) return error.NeedsInt8;
    if (list.len > max_items) return error.TooMany;
    const Buf = @TypeOf(be.*).Buf;
    var bufs: [max_items]Buf = undefined;
    var which: [max_items]usize = undefined;
    var staged: usize = 0;
    var owned: usize = 0;
    var skipped: usize = 0;
    errdefer for (bufs[owned..staged]) |b| be.free(b);
    for (list, 0..) |it, i| {
        if (it.mat.int8_pre != 0) return error.AlreadyPacked;
        if (!eligible(it.mat.*, it.k, it.n)) {
            skipped += 1;
            continue;
        }
        const b = try be.alloc(copyBytes(it.k, it.n));
        bufs[staged] = b;
        which[staged] = i;
        staged += 1;
        try be.prepack(it.mat.halves, it.mat.trellis, b.ptr, it.k, it.n);
    }
    if (staged == 0) return error.NothingPacked;
    try be.sync();
    while (owned < staged) {
        try be.adopt(bufs[owned]);
        owned += 1;
    }
    var bytes: usize = 0;
    for (bufs[0..staged], which[0..staged]) |b, i| {
        list[i].mat.int8_pre = b.ptr;
        bytes += copyBytes(list[i].k, list[i].n);
    }
    return .{ .packed_count = staged, .skipped = skipped, .bytes = bytes };
}
