//! Lane B2 GPU check: hc_norm_gates_i8's M=1 kernel on a rows-high grid (verify rows) equals the M=16 tile and M=1.
const std = @import("std");
const rig = @import("rig.zig");
const cuts = @import("lane_n_cuts.zig");
const exl3 = @import("../launches/exl3_plain.zig");
const DeviceBuffer = @import("../memory.zig").DeviceBuffer;

const Rig = rig.Rig;
const gpa = rig.gpa;
const at = rig.at;

const rows16: usize = 16;
const streams: usize = 4;
const dims: usize = 2048;
const low: usize = 256;
const wide: usize = streams * dims;
const eps: f32 = 1e-6;

const Out = struct {
    h: DeviceBuffer,
    x: DeviceBuffer,
    act: DeviceBuffer,
    inj: DeviceBuffer,

    fn init(t: *Rig) !Out {
        return .{ .h = try t.alloc(rows16 * wide * 2), .x = try t.alloc(rows16 * wide * 2), .act = try t.alloc(rows16 * low * 2), .inj = try t.alloc(rows16 * streams * 2) };
    }

    fn deinit(o: *Out) void {
        inline for (.{ &o.h, &o.x, &o.act, &o.inj }) |p| p.free();
    }

    fn zero(o: *const Out) !void {
        inline for (.{ o.h, o.x, o.act, o.inj }) |p| try p.fill8(0);
    }

    /// The first `rows` rows of every output, as u16 words.
    fn same(a: *const Out, b: *const Out, rows: usize) !void {
        const per = [_]usize{ wide, wide, low, streams };
        inline for (.{ "h", "x", "act", "inj" }, 0..) |f, i| {
            const u = try rig.download(u16, @field(a, f));
            defer gpa.free(u);
            const v = try rig.download(u16, @field(b, f));
            defer gpa.free(v);
            try std.testing.expectEqualSlices(u16, u[0 .. rows * per[i]], v[0 .. rows * per[i]]);
        }
    }
};

test "lane B2 hcNormGatesI8 verify rows: M=1 kernel on a rows-high grid == M=16 tile == one row at a time" {
    var t = try Rig.open(8 * 1024 * 1024);
    defer t.close();
    var rng: rig.Rng = .{ .state = 0x4232_5652 };

    const hh = try gpa.alloc(u16, rows16 * wide);
    defer gpa.free(hh);
    const hb = try gpa.alloc(u16, rows16 * dims);
    defer gpa.free(hb);
    const hinj = try gpa.alloc(u16, rows16 * streams);
    defer gpa.free(hinj);
    const hsc = try gpa.alloc(f32, wide);
    defer gpa.free(hsc);
    for (hh) |*v| v.* = rig.bf16Bits(rng.unit() * 0.5);
    for (hb) |*v| v.* = rig.bf16Bits(rng.unit() * 0.3);
    for (hinj) |*v| v.* = rig.bf16Bits(0.8 + 0.4 * rng.unit());
    for (hsc) |*v| v.* = 0.8 + 0.4 * rng.unit();
    const dn = try cuts.quantRow128(&rng, low + streams, wide);
    defer gpa.free(dn.q);
    defer gpa.free(dn.sc);

    var dh = try t.upload(hh);
    defer dh.free();
    var db = try t.upload(hb);
    defer db.free();
    var dinj = try t.upload(hinj);
    defer dinj.free();
    var dsc = try t.upload(hsc);
    defer dsc.free();
    var ddn_q = try t.upload(dn.q);
    defer ddn_q.free();
    var ddn_sc = try t.upload(dn.sc);
    defer ddn_sc.free();

    var grid = try Out.init(t);
    defer grid.deinit();
    var tile = try Out.init(t);
    defer tile.deinit();
    var one = try Out.init(t);
    defer one.deinit();

    // with a branch and inject out (n = low + streams), then a layer's first norm and the final mix (n = low)
    for ([_]bool{ true, false }) |branch| {
        const n = if (branch) low + streams else low;
        for ([_]usize{ 2, 3, 4, 5, 8, 13, 16 }) |rows| {
            for ([_]*const Out{ &grid, &tile, &one }) |o| try o.zero();
            inline for (.{ false, true }) |tile16| {
                const o = if (tile16) &tile else &grid;
                try exl3.hcNormGatesI8On(&t.on, at(dh), if (branch) at(db) else 0, if (branch) at(dinj) else 0, if (branch) at(o.h) else 0, at(o.x), at(dsc), eps, at(ddn_q), at(ddn_sc), at(o.act), if (branch) at(o.inj) else 0, 2, rows, n, low, tile16, t.stream.handle);
            }
            for (0..rows) |r| {
                try exl3.hcNormGatesI8(&t.on, at(dh) + r * wide * 2, if (branch) at(db) + r * dims * 2 else 0, if (branch) at(dinj) + r * streams * 2 else 0, if (branch) at(one.h) + r * wide * 2 else 0, at(one.x) + r * wide * 2, at(dsc), eps, at(ddn_q), at(ddn_sc), at(one.act) + r * low * 2, if (branch) at(one.inj) + r * streams * 2 else 0, 2, 1, n, low, t.stream.handle);
            }
            try t.stream.synchronize();
            try Out.same(&grid, &tile, rows);
            try Out.same(&grid, &one, rows);
        }
    }
}
