//! The argmax of a wide row in parts against the one-block argmax: the same pick, ties, NaNs and every width.

const std = @import("std");
const rig = @import("rig.zig");
const DeviceBuffer = @import("../memory.zig").DeviceBuffer;

const Rig = rig.Rig;
const gpa = rig.gpa;
const at = rig.at;

fn ptr(b: DeviceBuffer) ?*anyopaque {
    return @ptrFromInt(at(b));
}

/// Logits of `kind` (1 fp16, 2 bf16): `levels` > 0 draws from that many values so many tie; `nans` puts a few NaNs in.
fn logits(kind: c_int, rng: *rig.Rng, n: usize, levels: u32, nans: bool) ![]u16 {
    const out = try gpa.alloc(u16, n);
    for (out, 0..) |*v, i| {
        const f: f32 = if (levels > 0) @floatFromInt(rng.next() % levels) else @floatCast(4 * rng.normal());
        v.* = if (kind == 1) rig.f16Bits(f) else rig.bf16Bits(f);
        if (nans and i % 7919 == 1234) v.* = if (kind == 1) 0x7e00 else 0x7fc0;
    }
    return out;
}

test "the argmax in parts picks the one-block argmax's id: random, tied, NaN and every width" {
    const t = try Rig.open(1 << 20);
    defer t.close();
    var rng: rig.Rng = .{ .state = 0xA4A };
    var cases: usize = 0;
    for ([_]c_int{ 1, 2 }) |kind| for ([_]usize{ 1, 3, 4 }) |rows| for (
        [_]usize{ 2048, 49152, 131072, 131073, 5000 },
    ) |n| {
        for ([_]u32{ 0, 2, 50 }) |levels| for ([_]bool{ false, true }) |nans| {
            const host = try logits(kind, &rng, rows * n, levels, nans);
            defer gpa.free(host);
            var x = try t.upload(host);
            defer x.free();
            var outs: [2]DeviceBuffer = .{ try t.alloc(rows * 4), try t.alloc(rows * 4) };
            defer for (&outs) |*o| o.free();
            const parts = (n + 1023) / 1024;
            var v = try t.alloc(rows * parts * 4);
            defer v.free();
            var ix = try t.alloc(rows * parts * 4);
            defer ix.free();
            const s = t.stream.handle;
            try t.on.tf_argmax_rows(ptr(x), kind, @intCast(rows), @intCast(n), @ptrFromInt(at(outs[0])), s);
            try t.on.tf_argmax_parts(
                ptr(x),
                kind,
                @intCast(rows),
                @intCast(n),
                1024,
                @intCast(parts),
                ptr(v),
                @ptrFromInt(at(ix)),
                @ptrFromInt(at(outs[1])),
                s,
            );
            try t.stream.synchronize();
            const a = try rig.download(i32, outs[0]);
            defer gpa.free(a);
            const b = try rig.download(i32, outs[1]);
            defer gpa.free(b);
            try rig.expect(
                std.mem.eql(i32, a, b),
                "argmax kind {d}, {d} rows of {d}, {d} levels, NaNs {}: {any} against {any}",
                .{ kind, rows, n, levels, nans, b, a },
            );
            cases += 1;
        };
    };
    std.debug.print("  argmax in parts: {d} cases, the one-block argmax's ids\n", .{cases});
}

test "topkRows split-vocab two-pass matches exact (value desc, id asc) including ties, zeros, and radix fallback" {
    const t = try Rig.open(8 << 20);
    defer t.close();
    var rng: rig.Rng = .{ .state = 0x51c7 };
    const rows = 6;
    const n = 16421; // > 2 * 4096 with non-multiple tail (37 values in last part)
    const stride = 64;
    const ks = [_]i32{ 16, 64, 0, 1, 20, 32 };
    const hl = try gpa.alloc(u16, rows * n);
    defer gpa.free(hl);
    for (hl) |*x| x.* = t.bits(rng.unit() * 6.0);
    // Row 0: exact cross-part ties at top value.
    hl[0 * n + 5] = t.bits(10.0);
    hl[0 * n + 4096 + 5] = t.bits(10.0);
    hl[0 * n + 16384 + 12] = t.bits(10.0);
    // Row 1: adversarial >256 elements above thread-max lower bound (all high values in first 400 ids of part 0).
    for (0..400) |j| hl[1 * n + j] = t.bits(9.0 + @as(f32, @floatFromInt(j % 32)) * 0.125);
    // Row 4: all negative except -0.0 and +0.0 across parts so zero tie-break enters top-k.
    for (hl[4 * n ..][0..n]) |*x| x.* = t.bits(-@abs(rng.unit() * 5.0) - 0.5);
    hl[4 * n + 3] = 0x8000;
    hl[4 * n + 4096 + 2] = 0x0000;
    hl[4 * n + 8192 + 7] = 0x8000;
    hl[4 * n + 16384 + 36] = t.bits(11.0);
    // Row 5: all equal values across entire row (forces exact ascending id 0..31).
    for (hl[5 * n ..][0..n]) |*x| x.* = t.bits(2.5);

    var d_logits = try t.upload(hl);
    defer d_logits.free();
    var dev_ks = try t.upload(&ks);
    defer dev_ks.free();
    var ids = try t.alloc(rows * stride * 4);
    defer ids.free();
    var vals = try t.alloc(rows * stride * 2);
    defer vals.free();
    try ids.fill8(0xff);

    const o = t.ops(&t.on);
    try o.topkRows(.{ .ptr = at(d_logits), .kind = if (t.bf16) .bf16 else .f16 }, rows, n, at(dev_ks), stride, at(ids), at(vals));
    try t.stream.synchronize();

    const gi = try rig.download(i32, ids);
    defer gpa.free(gi);
    const gv = try rig.download(u16, vals);
    defer gpa.free(gv);
    const order = try gpa.alloc(usize, n);
    defer gpa.free(order);
    for (0..rows) |r| {
        const k: usize = @intCast(ks[r]);
        if (k == 0) {
            try std.testing.expectEqual(@as(i32, -1), gi[r * stride]);
            continue;
        }
        const row = hl[r * n ..][0..n];
        for (order, 0..) |*x, idx| x.* = idx;
        const Ctx = struct {
            t: *const Rig,
            row: []const u16,
            fn before(c: @This(), a: usize, b: usize) bool {
                const va = c.t.value(c.row[a]);
                const vb = c.t.value(c.row[b]);
                return va > vb or (va == vb and a < b);
            }
        };
        std.mem.sort(usize, order, Ctx{ .t = t, .row = row }, Ctx.before);
        for (0..k) |idx| {
            try std.testing.expectEqual(@as(i32, @intCast(order[idx])), gi[r * stride + idx]);
            try std.testing.expectEqual(row[order[idx]], gv[r * stride + idx]);
        }
    }
}
