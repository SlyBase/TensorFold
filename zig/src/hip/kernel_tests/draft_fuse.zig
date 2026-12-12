//! GPU byte tests of the drafter's fused launches (absorb pass, rotating attention, WMMA pair) against their parts.
const std = @import("std");
const rig = @import("rig.zig");
const draft_l = @import("../launches/draft.zig");
const draft = @import("../ops/draft.zig");
const Tensor = @import("../ops/types.zig").Tensor;
const Projection = @import("core").quant.Projection;
const DeviceBuffer = @import("../memory.zig").DeviceBuffer;
const Rig = rig.Rig;
const gpa = rig.gpa;
const at = rig.at;

fn rand16(rng: *rig.Rng, n: usize, scale: f32) ![]u16 {
    const out = try gpa.alloc(u16, n);
    for (out) |*x| x.* = rig.bf16Bits(rng.unit() * scale);
    return out;
}

fn randF32(rng: *rig.Rng, n: usize, bias: f32, scale: f32) ![]f32 {
    const out = try gpa.alloc(f32, n);
    for (out) |*x| x.* = bias + rng.unit() * scale;
    return out;
}

fn view(t: *Rig, ptr: u64, len: usize) DeviceBuffer {
    return .{ .r = &t.r, .ptr = @ptrFromInt(ptr), .len = len };
}

fn expectSame(a: DeviceBuffer, b: DeviceBuffer) !void {
    const x = try rig.download(u16, a);
    defer gpa.free(x);
    const y = try rig.download(u16, b);
    defer gpa.free(y);
    try std.testing.expectEqualSlices(u16, x, y);
}

const kvh = 2;
const hd = 128;
const heads = 16;
const eps: f32 = 1e-6;
const theta: f32 = 10000000.0;

test "every layer's absorb in one pass launch equals absorbKv a layer, a stream at a time" {
    const t = try Rig.open(1 << 24);
    defer t.close();
    const o = t.ops(&t.on);
    var rng: rig.Rng = .{ .state = 0xD7A1 };
    const layers = 3;
    const ring_rows = 64;
    const kvw = kvh * hd;
    const n = [_]usize{ 3, 5 };
    const put = [_]u64{ 61, 7 };
    const rows = n[0] + n[1];
    const hkv = try rand16(&rng, rows * layers * 2 * kvw, 1.5);
    defer gpa.free(hkv);
    const hnorm = try randF32(&rng, layers * hd, 1.0, 0.25);
    defer gpa.free(hnorm);
    var hpos: [rows]i32 = undefined;
    for (0..rows) |i| hpos[i] = @intCast(if (i < n[0]) put[0] + i else put[1] + i - n[0]);
    var dkv = try t.upload(hkv);
    defer dkv.free();
    var dnorm = try t.upload(hnorm);
    defer dnorm.free();
    var dpos = try t.upload(&hpos);
    defer dpos.free();
    const ring_layer = 2 * ring_rows * kvw * 2;
    var ref = [2]DeviceBuffer{ try t.alloc(layers * ring_layer), try t.alloc(layers * ring_layer) };
    defer for (&ref) |*r| r.free();
    var got = [2]DeviceBuffer{ try t.alloc(layers * ring_layer), try t.alloc(layers * ring_layer) };
    defer for (&got) |*r| r.free();
    for (ref, got) |a, b| {
        try a.fill8(0x55);
        try b.fill8(0x55);
    }
    // the reference: a layer's keys and values a stream at a time, out of the stacked rows
    var row0: usize = 0;
    var keys = try t.alloc(rows * kvw * 2);
    defer keys.free();
    var values = try t.alloc(rows * kvw * 2);
    defer values.free();
    for (0..2) |s| {
        for (0..layers) |z| {
            for (0..n[s]) |r| {
                const src = hkv[((row0 + r) * layers + z) * 2 * kvw ..];
                try keys.upload(r * kvw * 2, std.mem.sliceAsBytes(src[0..kvw]));
                try values.upload(r * kvw * 2, std.mem.sliceAsBytes(src[kvw .. 2 * kvw]));
            }
            const k: Tensor = .{ .ptr = at(keys), .kind = .bf16 };
            const v: Tensor = .{ .ptr = at(values), .kind = .bf16 };
            const ring = at(ref[s]) + z * ring_layer;
            try draft.absorbKv(o, k, v, at(dnorm) + z * hd * 4, at(dpos) + 4 * row0, ring, ring + ring_layer / 2, n[s], kvh, put[s], ring_rows, theta, eps);
            try t.stream.synchronize();
        }
        row0 += n[s];
    }
    var p: draft.Pass = .{};
    for (0..2) |s| p.add(at(got[s]), at(got[s]) + ring_layer / 2, put[s], ring_rows, n[s]);
    try draft.absorbKvPass(o, .{ .ptr = at(dkv), .kind = .bf16 }, at(dnorm), at(dpos), p, layers, ring_layer, kvh, ring_rows, theta, eps);
    try t.stream.synchronize();
    for (ref, got) |a, b| try expectSame(a, b);
}

test "the rotating drafter attention equals qkRope then attention" {
    const t = try Rig.open(1 << 24);
    defer t.close();
    const o = t.ops(&t.on);
    var rng: rig.Rng = .{ .state = 0xD7A2 };
    const streams = 2;
    const block = 8;
    const rows = streams * block;
    const w_ring = 1024;
    const kvw = kvh * hd;
    const hq = try rand16(&rng, rows * heads * hd, 1.5);
    defer gpa.free(hq);
    const hk = try rand16(&rng, rows * kvw, 1.5);
    defer gpa.free(hk);
    const hv = try rand16(&rng, rows * kvw, 1.0);
    defer gpa.free(hv);
    const hring = try rand16(&rng, 2 * w_ring * kvw, 1.0);
    defer gpa.free(hring);
    const hqn = try randF32(&rng, hd, 1.0, 0.25);
    defer gpa.free(hqn);
    const hkn = try randF32(&rng, hd, 1.0, 0.25);
    defer gpa.free(hkn);
    var hpos: [rows]i32 = undefined;
    for (0..rows) |i| hpos[i] = @intCast(300 + i);
    var hmask: [rows]u32 = undefined;
    for (0..rows) |i| hmask[i] = @truncate((@as(u64, 2) << @intCast(i % block)) - 1);
    var dq = try t.upload(hq);
    defer dq.free();
    var dk = try t.upload(hk);
    defer dk.free();
    var dv = try t.upload(hv);
    defer dv.free();
    var dring = try t.upload(hring);
    defer dring.free();
    var dqn = try t.upload(hqn);
    defer dqn.free();
    var dkn = try t.upload(hkn);
    defer dkn.free();
    var dpos = try t.upload(&hpos);
    defer dpos.free();
    var dmask = try t.upload(&hmask);
    defer dmask.free();
    var q32 = try t.alloc(rows * heads * hd * 4);
    defer q32.free();
    var k32 = try t.alloc(rows * kvw * 4);
    defer k32.free();
    var dparts = try t.alloc(draft_l.Partials.bytes(rows, heads));
    defer dparts.free();
    var out_r = try t.alloc(rows * heads * hd * 2);
    defer out_r.free();
    var out_g = try t.alloc(rows * heads * hd * 2);
    defer out_g.free();
    const parts = draft_l.Partials.at(at(dparts), rows, heads);
    const q: Tensor = .{ .ptr = at(dq), .kind = .bf16 };
    const k: Tensor = .{ .ptr = at(dk), .kind = .bf16 };
    const v: Tensor = .{ .ptr = at(dv), .kind = .bf16 };
    try draft.qkRope(o, q, k, at(dqn), at(dkn), at(dpos), at(q32), at(k32), rows, heads, kvh, theta, eps);
    for ([_][2]i64{ .{ 11, 20 }, .{ 130, 305 }, .{ 900, 1015 } }) |lens| {
        const segs = [_]draft_l.Segment{
            .{ .ring = at(dring), .begin = 0, .position = lens[0] },
            .{ .ring = at(dring), .begin = 5, .position = lens[1] },
        };
        var dsegs = try t.upload(&segs);
        defer dsegs.free();
        const shape: draft_l.Attention = .{ .rows = rows, .block_rows = block, .heads = heads, .kv_heads = kvh, .ring_rows = w_ring, .window = w_ring, .layer = 0 };
        for ([_]?u64{ null, at(dmask) }) |mask| {
            const ot: Tensor = .{ .ptr = at(out_g), .kind = .bf16 };
            try draft.attention(o, at(q32), at(k32), v, mask, at(dsegs), shape, parts, .{ .ptr = at(out_r), .kind = .bf16 });
            if (!try draft.attentionRope(o, q, k, v, .{ at(dqn), at(dkn) }, at(dpos), theta, eps, mask, at(dsegs), shape, parts, ot)) return error.SkipZigTest;
            try t.stream.synchronize();
            try expectSame(out_r, out_g);
        }
    }
}

test "the WMMA gate/up pair with silu as its epilogue equals the group launch then siluMul" {
    const t = try Rig.open(1 << 26);
    defer t.close();
    var o = t.ops(&t.on);
    o.draft = true;
    var rng: rig.Rng = .{ .state = 0xD7A3 };
    const n = 512;
    const k = 2048;
    const most = 32;
    const hx = try rand16(&rng, most * k, 1.0);
    defer gpa.free(hx);
    var dx = try t.upload(hx);
    defer dx.free();
    var ps: [2]Projection = undefined;
    var bufs: [6]DeviceBuffer = undefined;
    defer for (&bufs) |*b| b.free();
    for (&ps, 0..) |*p, i| {
        const words = try gpa.alloc(u32, n * k / 8);
        defer gpa.free(words);
        for (words) |*w| w.* = @truncate(rng.next());
        const scales = try rand16(&rng, n * k / 64, 0.02);
        defer gpa.free(scales);
        const biases = try rand16(&rng, n * k / 64, 0.1);
        defer gpa.free(biases);
        bufs[3 * i] = try t.upload(words);
        bufs[3 * i + 1] = try t.upload(scales);
        bufs[3 * i + 2] = try t.upload(biases);
        p.* = .{ .n = n, .k = k, .handle = .{ .mlx = .{ .words = at(bufs[3 * i]), .scale = at(bufs[3 * i + 1]), .bias = at(bufs[3 * i + 2]), .tables = .bf16, .bits = 4, .group = 64 } } };
    }
    for ([_]usize{ 1, 7, 16, 24 }) |m| {
        t.arena.reset();
        const x: Tensor = .{ .ptr = at(dx), .kind = .bf16 };
        var outs: [4]Tensor = undefined;
        if (!try o.projectGroup(x, &ps, m, &outs)) return error.SkipZigTest;
        const ref: Tensor = .{ .ptr = try o.arena.take(m * n * 2), .kind = .bf16 };
        try o.siluMul(outs[0], outs[1], ref, m * n);
        const got = (try o.projectPairSilu(x, ps[0], ps[1], m)) orelse return error.SkipZigTest;
        try t.stream.synchronize();
        const a = try gpa.alloc(u16, m * n);
        defer gpa.free(a);
        const b = try gpa.alloc(u16, m * n);
        defer gpa.free(b);
        try view(t, ref.ptr, m * n * 2).download(0, std.mem.sliceAsBytes(a));
        try view(t, got.ptr, m * n * 2).download(0, std.mem.sliceAsBytes(b));
        try std.testing.expectEqualSlices(u16, a, b);
    }
}
