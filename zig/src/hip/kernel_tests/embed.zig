//! The unquantized embedding gather: BF16 rows byte-exact as stored, fp32 rows rounded once to the output's kind.

const std = @import("std");
const rig = @import("rig.zig");
const quant = @import("core").quant;
const DeviceBuffer = @import("../memory.zig").DeviceBuffer;
const HostPin = @import("../memory.zig").HostPin;
const Ops = @import("../ops/ops.zig").Ops;

const Rig = rig.Rig;
const gpa = rig.gpa;
const at = rig.at;

const vocab = 1031;
const width = 4096;
const ids = [_]i32{ 0, vocab - 1, 7, 7, 512, 1030, 3, 999, 0 };

/// A table whose values span many binades, every bit pattern finite: row r's element c from a mixed hash.
fn table(rng: *rig.Rng, comptime T: type) ![]T {
    const out = try gpa.alloc(T, vocab * width);
    for (out) |*v| {
        const x: f32 = @floatCast(rng.normal() * std.math.pow(f64, 2, @floatFromInt(@as(i32, @intCast(rng.next() % 40)) - 20)));
        v.* = if (T == u16) quant.convert.bf16(x) else x;
    }
    return out;
}

fn gather(t: *Rig, tab: DeviceBuffer, kind: c_int, out_kind: c_int, out_size: usize) ![]u8 {
    var dev_ids = try t.upload(&ids);
    defer dev_ids.free();
    var out = try t.alloc(ids.len * width * out_size);
    defer out.free();
    try out.fill8(0xa5);
    try t.on.tf_embed_dense(@ptrFromInt(at(tab)), kind, @ptrFromInt(at(dev_ids)), ids.len, width, @ptrFromInt(at(out)), out_kind, t.stream.handle);
    try t.stream.synchronize();
    return rig.download(u8, out);
}

test "a bf16 table's rows come out byte-exact as bf16 and widen exactly to fp32" {
    const t = try Rig.open(1 << 20);
    defer t.close();
    var rng: rig.Rng = .{ .state = 0xE3BD };
    const host = try table(&rng, u16);
    defer gpa.free(host);
    var tab = try t.upload(host);
    defer tab.free();
    const brain = try gather(t, tab, 2, 2, 2);
    defer gpa.free(brain);
    const wide = try gather(t, tab, 2, 0, 4);
    defer gpa.free(wide);
    for (ids, 0..) |id, r| {
        const row = host[@as(usize, @intCast(id)) * width ..][0..width];
        try rig.expect(std.mem.eql(u8, std.mem.sliceAsBytes(row), brain[r * width * 2 ..][0 .. width * 2]), "bf16 row {d} (id {d}) differs", .{ r, id });
        for (row, 0..) |b, c| {
            const got = std.mem.readInt(u32, wide[(r * width + c) * 4 ..][0..4], .little);
            try rig.expect(got == @as(u32, b) << 16, "fp32 row {d} col {d}: {x} for bf16 {x}", .{ r, c, got, b });
        }
    }
}

test "an fp32 table's rows round to nearest even into bf16, as before the table kind" {
    const t = try Rig.open(1 << 20);
    defer t.close();
    var rng: rig.Rng = .{ .state = 0x5EED };
    const host = try table(&rng, f32);
    defer gpa.free(host);
    var tab = try t.upload(host);
    defer tab.free();
    const brain = try gather(t, tab, 0, 2, 2);
    defer gpa.free(brain);
    for (ids, 0..) |id, r| for (0..width) |c| {
        const want = quant.convert.bf16(host[@as(usize, @intCast(id)) * width + c]);
        const got = std.mem.readInt(u16, brain[(r * width + c) * 2 ..][0..2], .little);
        try rig.expect(got == want, "row {d} col {d}: {x}, round to nearest even gives {x}", .{ r, c, got, want });
    };
}

test "embedRows reads a bf16 projection's table through the gather" {
    const t = try Rig.open(1 << 20);
    defer t.close();
    if (!t.bf16) return error.SkipZigTest;
    var rng: rig.Rng = .{ .state = 0xB16 };
    const host = try table(&rng, u16);
    defer gpa.free(host);
    var tab = try t.upload(host);
    defer tab.free();
    var dev_ids = try t.upload(&ids);
    defer dev_ids.free();
    var out = try t.alloc(ids.len * width * 2);
    defer out.free();
    const o: Ops = t.ops(&t.on);
    try o.embedRows(.{ .n = vocab, .k = width, .handle = .{ .bf16 = .{ .weight = at(tab) } } }, at(dev_ids), ids.len, .{ .ptr = at(out), .kind = .bf16 });
    try t.stream.synchronize();
    const got = try rig.download(u16, out);
    defer gpa.free(got);
    for (ids, 0..) |id, r| try rig.expect(std.mem.eql(u16, host[@as(usize, @intCast(id)) * width ..][0..width], got[r * width ..][0..width]), "row {d} differs", .{r});
}

test "embedRowsCopies broadcasts dense BF16 rows across streams byte-exact" {
    const t = try Rig.open(1 << 20);
    defer t.close();
    if (!t.bf16) return error.SkipZigTest;
    var rng: rig.Rng = .{ .state = 0xC091 };
    const host = try table(&rng, u16);
    defer gpa.free(host);
    var tab = try t.upload(host);
    defer tab.free();
    const streams = 4;
    var dup_ids: [ids.len * streams]i32 = undefined;
    for (ids, 0..) |id, r| for (0..streams) |s| {
        dup_ids[r * streams + s] = id;
    };
    var dev_ids = try t.upload(&dup_ids);
    defer dev_ids.free();
    var out = try t.alloc(ids.len * streams * width * 2);
    defer out.free();
    try out.fill8(0xa5);
    const o: Ops = t.ops(&t.on);
    try o.embedRowsCopies(.{ .n = vocab, .k = width, .handle = .{ .dense = .{ .weight = at(tab), .dtype = .bf16 } } }, at(dev_ids), ids.len, streams, streams, .{ .ptr = at(out), .kind = .bf16 });
    try t.stream.synchronize();
    const got = try rig.download(u16, out);
    defer gpa.free(got);
    for (ids, 0..) |id, r| for (0..streams) |s| {
        const want = host[@as(usize, @intCast(id)) * width ..][0..width];
        const actual = got[(r * streams + s) * width ..][0..width];
        try rig.expect(std.mem.eql(u16, want, actual), "row {d} stream {d} differs", .{ r, s });
    };

    const fus = @import("../launches/exl3_fused.zig");
    const row_stride = width + 128;
    const stream_stride = ids.len * row_stride + 256;
    const n_sq = ids.len * streams * (width / 128);
    var planar = try t.alloc(streams * stream_stride * 2);
    defer planar.free();
    try planar.fill8(0xa5);
    var ref_sq = try t.alloc(n_sq * 4);
    defer ref_sq.free();
    var fused_sq = try t.alloc(n_sq * 4);
    defer fused_sq.free();
    try fus.hcBranchSq(&t.on, .{
        .h = at(out),
        .branch = 0,
        .inject = 0,
        .part_sq = at(ref_sq),
        .kind = 2,
        .m = ids.len,
        .d = width,
        .streams = streams,
        .m0 = 0,
    }, ids.len, t.stream.handle);
    try fus.hc_pre.embedSq(&t.on, at(tab), at(dev_ids), at(planar), at(fused_sq), ids.len, streams, width, .{
        .row_stride = row_stride,
        .stream_stride = stream_stride,
    }, t.stream.handle);
    try t.stream.synchronize();
    const rows = try rig.download(u16, planar);
    defer gpa.free(rows);
    for (0..streams) |s| for (0..ids.len) |r| {
        const spatial = s * stream_stride + r * row_stride;
        try std.testing.expectEqualSlices(u16, got[(r * streams + s) * width ..][0..width], rows[spatial..][0..width]);
        for (rows[spatial + width ..][0 .. row_stride - width]) |padding| try std.testing.expectEqual(@as(u16, 0xa5a5), padding);
    };
    const want_sq = try rig.download(f32, ref_sq);
    defer gpa.free(want_sq);
    const got_sq = try rig.download(f32, fused_sq);
    defer gpa.free(got_sq);
    try std.testing.expectEqualSlices(f32, want_sq, got_sq);
}

test "q8_0 embed gather matches CPU fp32(q)*fp32(s) bit-for-bit across bf16, fp16 and fp32 outputs" {
    const t = try Rig.open(1 << 20);
    defer t.close();
    const q_rows: usize = 512;
    const q_dims: usize = 128;
    const n_out: usize = 16384;
    var rng: rig.Rng = .{ .state = 0x9800 };
    const words = try gpa.alloc(i8, q_rows * q_dims);
    defer gpa.free(words);
    const edge_q = [_]i8{ -128, -127, -64, -1, 0, 1, 63, 127 };
    for (words, 0..) |*w, i| {
        w.* = if (i < q_dims) edge_q[i % edge_q.len] else @intCast(@as(i32, @intCast(rng.next() % 255)) - 127);
    }
    const q_ids = try gpa.alloc(i32, n_out);
    defer gpa.free(q_ids);
    for (q_ids, 0..) |*id, i| id.* = @intCast((i * 131 + 7) % q_rows);
    var dev_w = try t.upload(words);
    defer dev_w.free();
    var dev_ids = try t.upload(q_ids);
    defer dev_ids.free();

    const edge_sc = [_]u16{ 0x0000, 0x8000, 0x0001, 0x0400, 0x211e, 0x3c00, 0xbc00, 0x4500 };
    for ([_]usize{ 32, 128 }) |group| {
        const groups = q_dims / group;
        const scales = try gpa.alloc(u16, q_rows * groups);
        defer gpa.free(scales);
        for (scales, 0..) |*sc, i| {
            if (i < edge_sc.len) {
                sc.* = edge_sc[i];
            } else {
                const sf: f16 = @floatCast(@abs(rng.normal()) * 0.015 + 1e-4);
                sc.* = @bitCast(sf);
            }
        }
        var dev_sc = try t.upload(scales);
        defer dev_sc.free();
        for ([_]struct { kind: c_int, size: usize }{ .{ .kind = 2, .size = 2 }, .{ .kind = 1, .size = 2 }, .{ .kind = 0, .size = 4 } }) |ok| {
            var out = try t.alloc(n_out * q_dims * ok.size);
            defer out.free();
            try out.fill8(0x5a);
            try t.on.tf_embed_rows_q8(@ptrFromInt(at(dev_w)), @ptrFromInt(at(dev_sc)), @ptrFromInt(at(dev_ids)), @intCast(n_out), @intCast(group), @intCast(q_dims), @ptrFromInt(at(out)), ok.kind, t.stream.handle);
            try t.stream.synchronize();
            const got = try rig.download(u8, out);
            defer gpa.free(got);
            for (q_ids, 0..) |id, r| {
                const uid: usize = @intCast(id);
                for (0..q_dims) |c| {
                    const qv: f32 = @floatFromInt(words[uid * q_dims + c]);
                    const sc_f16: f16 = @bitCast(scales[uid * groups + c / group]);
                    const y: f32 = qv * @as(f32, @floatCast(sc_f16));
                    const idx = r * q_dims + c;
                    switch (ok.kind) {
                        2 => {
                            const want = quant.convert.bf16(y);
                            const actual = std.mem.readInt(u16, got[idx * 2 ..][0..2], .little);
                            try rig.expect(actual == want, "g={d} bf16 r={d} c={d}: got {x} want {x}", .{ group, r, c, actual, want });
                        },
                        1 => {
                            const want: u16 = @bitCast(@as(f16, @floatCast(y)));
                            const actual = std.mem.readInt(u16, got[idx * 2 ..][0..2], .little);
                            try rig.expect(actual == want, "g={d} f16 r={d} c={d}: got {x} want {x}", .{ group, r, c, actual, want });
                        },
                        else => {
                            const want: u32 = @bitCast(y);
                            const actual = std.mem.readInt(u32, got[idx * 4 ..][0..4], .little);
                            try rig.expect(actual == want, "g={d} f32 r={d} c={d}: got {x} want {x}", .{ group, r, c, actual, want });
                        },
                    }
                }
            }
        }
    }
}

test "q8_0 sharded zero-copy gather over HostPin matches CPU bit-for-bit across split modes" {
    const t = try Rig.open(1 << 20);
    defer t.close();
    const q_dims: usize = 128;
    const group: usize = 32;
    const groups = q_dims / group;
    const sizes = [_]u32{ 101, 101, 100, 100 }; // remainder split: wide=101, narrow=100, extra=2
    const starts_host = [_]u32{ 0, 101, 202, 302, 402 };
    const total_rows: usize = 402;
    var rng: rig.Rng = .{ .state = 0x54A2D };
    const words = try gpa.alignedAlloc(i8, .fromByteUnits(4096), total_rows * q_dims);
    defer gpa.free(words);
    const scales = try gpa.alignedAlloc(u16, .fromByteUnits(4096), total_rows * groups);
    defer gpa.free(scales);
    for (words) |*w| w.* = @intCast(@as(i32, @intCast(rng.next() % 255)) - 127);
    for (scales) |*sc| sc.* = @bitCast(@as(f16, @floatCast(@abs(rng.normal()) * 0.02 + 1e-4)));

    var w_pin = try HostPin.register(&t.r, std.mem.sliceAsBytes(words), @import("../abi.zig").host_register_mapped);
    defer w_pin.unregister();
    var s_pin = try HostPin.register(&t.r, std.mem.sliceAsBytes(scales), @import("../abi.zig").host_register_mapped);
    defer s_pin.unregister();

    var sw_ptrs: [sizes.len]u64 = undefined;
    var ss_ptrs: [sizes.len]u64 = undefined;
    for (0..sizes.len) |i| {
        sw_ptrs[i] = w_pin.dev + @as(u64, starts_host[i]) * q_dims;
        ss_ptrs[i] = s_pin.dev + @as(u64, starts_host[i]) * groups * 2;
    }
    var d_sw = try t.upload(&sw_ptrs);
    defer d_sw.free();
    var d_ss = try t.upload(&ss_ptrs);
    defer d_ss.free();
    var d_starts = try t.upload(&starts_host);
    defer d_starts.free();

    const n_out: usize = 4096;
    const q_ids = try gpa.alloc(u32, n_out);
    defer gpa.free(q_ids);
    for (q_ids, 0..) |*id, i| id.* = @intCast((i * 197 + 13) % total_rows);
    var d_ids = try t.upload(q_ids);
    defer d_ids.free();

    // Test both fast remainder-split addressing (wide=101) and general binary-search addressing (wide=0).
    for ([_]struct { wide: u32, narrow: u32, extra: u32 }{
        .{ .wide = 101, .narrow = 100, .extra = 2 },
        .{ .wide = 0, .narrow = 0, .extra = 0 },
    }) |mode| {
        for ([_]struct { kind: c_int, size: usize }{ .{ .kind = 2, .size = 2 }, .{ .kind = 0, .size = 4 } }) |ok| {
            var out = try t.alloc(n_out * q_dims * ok.size);
            defer out.free();
            try out.fill8(0x5a);
            try t.on.tf_embed_rows_q8_sharded(
                @ptrFromInt(at(d_sw)),
                @ptrFromInt(at(d_ss)),
                @ptrFromInt(at(d_starts)),
                sizes.len,
                mode.wide,
                mode.narrow,
                mode.extra,
                @ptrFromInt(at(d_ids)),
                @intCast(n_out),
                @intCast(group),
                @intCast(q_dims),
                @ptrFromInt(at(out)),
                ok.kind,
                t.stream.handle,
            );
            try t.stream.synchronize();
            const got = try rig.download(u8, out);
            defer gpa.free(got);
            for (q_ids, 0..) |uid, r| {
                for (0..q_dims) |c| {
                    const qv: f32 = @floatFromInt(words[uid * q_dims + c]);
                    const sc_f16: f16 = @bitCast(scales[uid * groups + c / group]);
                    const y: f32 = qv * @as(f32, @floatCast(sc_f16));
                    const idx = r * q_dims + c;
                    if (ok.kind == 2) {
                        const want = quant.convert.bf16(y);
                        const actual = std.mem.readInt(u16, got[idx * 2 ..][0..2], .little);
                        try rig.expect(actual == want, "sharded bf16 wide={d} r={d} c={d}: got {x} want {x}", .{ mode.wide, r, c, actual, want });
                    } else {
                        const want: u32 = @bitCast(y);
                        const actual = std.mem.readInt(u32, got[idx * 4 ..][0..4], .little);
                        try rig.expect(actual == want, "sharded f32 wide={d} r={d} c={d}: got {x} want {x}", .{ mode.wide, r, c, actual, want });
                    }
                }
            }
        }
    }

    // Out-of-range id (>= starts[num_shards]) must not fault or overwrite sentinel bytes, and bad launcher args fail.
    var oob_ids = [_]u32{ total_rows, total_rows + 999 };
    var d_oob = try t.upload(&oob_ids);
    defer d_oob.free();
    var oob_out = try t.alloc(oob_ids.len * q_dims * 2);
    defer oob_out.free();
    try oob_out.fill8(0x5a);
    try t.on.tf_embed_rows_q8_sharded(@ptrFromInt(at(d_sw)), @ptrFromInt(at(d_ss)), @ptrFromInt(at(d_starts)), sizes.len, 101, 100, 2, @ptrFromInt(at(d_oob)), 2, @intCast(group), @intCast(q_dims), @ptrFromInt(at(oob_out)), 2, t.stream.handle);
    try t.stream.synchronize();
    const oob_got = try rig.download(u8, oob_out);
    defer gpa.free(oob_got);
    for (oob_got) |b| try std.testing.expectEqual(@as(u8, 0x5a), b);
    try std.testing.expectError(error.Invalid, t.on.tf_embed_rows_q8_sharded(@ptrFromInt(at(d_sw)), @ptrFromInt(at(d_ss)), @ptrFromInt(at(d_starts)), sizes.len, 101, 100, 2, @ptrFromInt(at(d_oob)), -1, 32, 128, @ptrFromInt(at(oob_out)), 2, t.stream.handle));
    try std.testing.expectError(error.Invalid, t.on.tf_embed_rows_q8_sharded(@ptrFromInt(at(d_sw)), @ptrFromInt(at(d_ss)), @ptrFromInt(at(d_starts)), sizes.len, 101, 0, 2, @ptrFromInt(at(d_oob)), 2, 32, 128, @ptrFromInt(at(oob_out)), 2, t.stream.handle));
    try std.testing.expectError(error.Invalid, t.on.tf_embed_rows_q8_sharded(@ptrFromInt(at(d_sw)), @ptrFromInt(at(d_ss)), @ptrFromInt(at(d_starts)), sizes.len, 101, 100, 2, @ptrFromInt(at(d_oob)), 2, 32, 128, @ptrFromInt(at(oob_out)), 3, t.stream.handle));
    try std.testing.expectError(error.Invalid, t.on.tf_embed_rows_q8_sharded(@ptrFromInt(at(d_sw)), @ptrFromInt(at(d_ss)), @ptrFromInt(at(d_starts)), sizes.len, 101, 100, 2, @ptrFromInt(at(d_oob)), 2, 32, 128, @ptrFromInt(at(oob_out) + 2), 2, t.stream.handle));
}
