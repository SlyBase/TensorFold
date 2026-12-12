//! Lane A2 GPU check: the pipelined mm16 projection gives every row of an M-row launch the bits of that row alone.
const std = @import("std");
const core = @import("core");
const rig = @import("rig.zig");
const exl3_test = @import("exl3.zig");
const exl3 = @import("../launches/exl3.zig");

const fmt = core.exl3_format;
const Rig = rig.Rig;
const gpa = rig.gpa;
const at = rig.at;
const DeviceBuffer = @import("../memory.zig").DeviceBuffer;

const ns = [_]usize{ 1024, 640 };
const most = exl3.mm16.most_rows;

fn checkWidth(t: *Rig, rng: *rig.Rng, halves: u32, k: usize, rot: bool) !void {
    const w = fmt.Width{ .halves = @intCast(halves) };
    const sk = exl3.mm16.splitK(k);
    var trs: [ns.len]exl3.Trellis = undefined;
    var bufs: [3 * ns.len]DeviceBuffer = undefined;
    var live: usize = 0;
    defer for (bufs[0..live]) |*b| b.free();
    var total_nb: usize = 0;
    for (ns, 0..) |n, i| {
        const words = try exl3_test.randomTrellis(rng, w, k, n);
        defer gpa.free(words);
        const suh = try exl3_test.randomHalves(rng, k);
        defer gpa.free(suh);
        const svh = try exl3_test.randomHalves(rng, n);
        defer gpa.free(svh);
        bufs[3 * i] = try t.upload(words);
        bufs[3 * i + 1] = try t.upload(suh);
        bufs[3 * i + 2] = try t.upload(svh);
        live += 3;
        const st = exl3_test.layout(w, k, n, false);
        trs[i] = .{ .words = at(bufs[3 * i]), .halves = halves, .stride_k = st[0], .stride_nb = st[1] };
        total_nb += n / 128;
    }
    const x_all = try gpa.alloc(u16, most * k);
    defer gpa.free(x_all);
    for (x_all) |*v| v.* = if (rot) rig.bf16Bits(rng.unit() * 0.5) else rig.f16Bits(rng.unit() * 0.5);
    var dx = try t.upload(x_all);
    defer dx.free();
    var dflags = try t.alloc(total_nb * 4);
    defer dflags.free();
    const zero = try gpa.alloc(u32, total_nb);
    defer gpa.free(zero);
    @memset(zero, 0);
    try dflags.upload(0, std.mem.sliceAsBytes(zero));
    var dz = try t.alloc(exl3.mm16.partialBytes(sk, most, total_nb) + 16);
    defer dz.free();
    var dy_m = try t.alloc(most * 1024 * 4 * ns.len);
    defer dy_m.free();
    var dy_1 = try t.alloc(1024 * 4 * ns.len);
    defer dy_1.free();
    const x_kind: c_int = if (rot) 2 else 1;

    for ([_]usize{ 2, 3, 5, 8, 9, 16, 17, 24, 31, 32 }) |rows| {
        var mb: [ns.len]exl3.mm16.Member = undefined;
        for (ns, 0..) |n, i| {
            const y = at(dy_m) + i * most * 1024 * 4;
            mb[i] = .{ .suh = at(bufs[3 * i + 1]), .t = trs[i], .svh = at(bufs[3 * i + 2]), .y = y, .n = n };
        }
        try exl3.mm16.project(&t.on, at(dx), x_kind, rot, &mb, 0, rows, k, sk, at(dz), at(dflags), t.stream.handle);
        try t.stream.synchronize();
        const many = try rig.download(u32, dy_m);
        defer gpa.free(many);
        for (0..rows) |r| {
            var one_mb = mb;
            for (ns, 0..) |_, i| one_mb[i].y = at(dy_1) + i * 1024 * 4;
            const xr = at(dx) + r * k * 2;
            try exl3.mm16.project(&t.on, xr, x_kind, rot, &one_mb, 0, 1, k, sk, at(dz), at(dflags), t.stream.handle);
            try t.stream.synchronize();
            const one = try rig.download(u32, dy_1);
            defer gpa.free(one);
            for (ns, 0..) |n, i| {
                const want = one[i * 1024 ..][0..n];
                const got = many[i * most * 1024 + r * n ..][0..n];
                try std.testing.expectEqualSlices(u32, want, got);
            }
        }
    }
}

test "lane A2 mm16 pipelined projection: M-row launches match M=1 bit for bit (k12/k16, rot and xh, SK 1..4)" {
    const t = try Rig.open(64 * 1024 * 1024);
    defer t.close();
    if (!t.on.dense.wmma12) return error.SkipZigTest;
    var rng: rig.Rng = .{ .state = 0xA2_316 };
    for ([_]u32{ 12, 16 }) |halves| {
        for ([_]usize{ 384, 512, 2048, 4096 }) |k| {
            try checkWidth(t, &rng, halves, k, true);
        }
        try checkWidth(t, &rng, halves, 2048, false);
    }
}
