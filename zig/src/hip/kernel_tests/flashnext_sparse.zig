//! Flash Next's two sparse attention kernels on the same rows: the lanes kernel's parts equal the scalar kernel's bits.
const std = @import("std");
const rig = @import("rig.zig");
const fx = @import("flashnext.zig");
const Rig = rig.Rig;
const gpa = rig.gpa;
const ptr = fx.ptr;
const DeviceBuffer = @import("../memory.zig").DeviceBuffer;
const Launcher = @import("../launches.zig").Launcher;

const Shape = struct { heads: c_int, kv_heads: c_int, dims: c_int, parts: c_int };

test "sparse attention: the lanes kernel gives the scalar kernel's bits at every count, part and cache kind" {
    const t = try Rig.open(1 << 22);
    defer t.close();
    const shapes = [_]Shape{
        .{ .heads = 24, .kv_heads = 2, .dims = 256, .parts = 16 },
        .{ .heads = 24, .kv_heads = 2, .dims = 256, .parts = 1 },
        .{ .heads = 16, .kv_heads = 2, .dims = 256, .parts = 16 },
        .{ .heads = 7, .kv_heads = 1, .dims = 72, .parts = 16 },
        .{ .heads = 6, .kv_heads = 1, .dims = 256, .parts = 3 },
        .{ .heads = 6, .kv_heads = 2, .dims = 128, .parts = 16 },
        .{ .heads = 12, .kv_heads = 1, .dims = 128, .parts = 5 },
    };
    for ([_]c_int{ 2, 1 }) |kind| for (shapes, 0..) |s, i| try same(t, s, kind, 0x5A11 + i);
}

fn same(t: *Rig, s: Shape, kind: c_int, seed: u64) !void {
    var rng: rig.Rng = .{ .state = seed };
    const heads: usize = @intCast(s.heads);
    const kvh: usize = @intCast(s.kv_heads);
    const dims: usize = @intCast(s.dims);
    const parts: usize = @intCast(s.parts);
    const cap = 2100;
    const stride = 2048;
    // counts across tile seams, a part shorter than a tile, empty rows and the indexer's full budget
    const count = [_]i32{ 0, 1, 7, 31, 32, 33, 63, 64, 65, 97, 300, 2000, 2048, 650 };
    const sparse = [_]i32{ 1, 1, 0, 1, 0, 1, 1, 0, 1, 1, 0, 1, 1, 0 };
    const rows = count.len;
    const keys = try gpa.alloc(u16, kvh * cap * dims * 2);
    defer gpa.free(keys);
    for (keys) |*x| {
        const v = rng.unit() * 2.0;
        x.* = if (kind == 2) rig.bf16Bits(v) else rig.f16Bits(v);
    }
    const hq = try gpa.alloc(f32, rows * heads * dims);
    defer gpa.free(hq);
    for (hq) |*x| x.* = rng.unit() * 4.0;
    const ids = try gpa.alloc(i32, rows * stride);
    defer gpa.free(ids);
    for (0..rows) |r| for (0..stride) |j| {
        ids[r * stride + j] = @intCast((j * 37 + r * 11 + (j * j) % 13) % cap);
    };
    var dk = try t.upload(keys[0 .. kvh * cap * dims]);
    defer dk.free();
    var dv = try t.upload(keys[kvh * cap * dims ..]);
    defer dv.free();
    var dq = try t.upload(hq);
    defer dq.free();
    var di = try t.upload(ids);
    defer di.free();
    var dc = try t.upload(&count);
    defer dc.free();
    var ds = try t.upload(&sparse);
    defer ds.free();
    var outs: [2][3]DeviceBuffer = undefined;
    for (&outs) |*o| {
        o[0] = try t.alloc(rows * heads * parts * dims * 4);
        o[1] = try t.alloc(rows * heads * parts * 2 * 4);
        o[2] = try t.alloc(rows * heads * dims * 4);
    }
    defer for (&outs) |*o| for (o) |*b| b.free();
    const scale: f32 = 1.0 / 16.0;
    const st = t.stream.handle;
    const Fn = *const @TypeOf(Launcher.fn_sparse_attention);
    for ([_]Fn{ &Launcher.fn_sparse_attention_scalar, &Launcher.fn_sparse_attention }, 0..) |call, w| {
        try call(
            &t.on,
            ptr(?[*]const f32, dq),
            ptr(?*const anyopaque, dk),
            ptr(?*const anyopaque, dv),
            kind,
            ptr(?[*]const i32, di),
            stride,
            ptr(?[*]const i32, dc),
            ptr(?[*]const i32, ds),
            ptr(?[*]f32, outs[w][0]),
            ptr(?[*]f32, outs[w][1]),
            ptr(?[*]f32, outs[w][2]),
            @intCast(rows),
            s.heads,
            s.kv_heads,
            s.dims,
            cap,
            scale,
            s.parts,
            st,
        );
    }
    try t.stream.synchronize();
    for (0..3) |b| {
        const want = try rig.download(u32, outs[0][b]);
        defer gpa.free(want);
        const got = try rig.download(u32, outs[1][b]);
        defer gpa.free(got);
        for (want, got, 0..) |x, y, i| try rig.expect(
            x == y,
            "kind {d} heads {d}/{d} dims {d} parts {d}: buffer {d} word {d}: scalar {x} lanes {x}",
            .{ kind, s.heads, s.kv_heads, s.dims, s.parts, b, i, x, y },
        );
    }
}

test "sparse attention and indexer produce bit-identical decode (1-row graphed) and prefill (multi-row) outputs" {
    const t = try Rig.open(1 << 24);
    defer t.close();
    var rng: rig.Rng = .{ .state = 0xD3C0DE57 };
    const heads: usize = 16;
    const kvh: usize = 2;
    const dims: usize = 256;
    const iheads: usize = 4;
    const idims: usize = 128;
    const top: usize = 512;
    const ratio: usize = 4;
    const parts: usize = 16;
    const cap: usize = 2600;
    const bound: usize = cap / ratio; // 650 blocks (> 512)
    const key_stride: usize = top * ratio + ratio;
    const kind: c_int = 2; // bf16
    const scale: f32 = 1.0 / 16.0;
    const st = t.stream.handle;

    const kv_n = kvh * cap * dims;
    const hk = try gpa.alloc(u16, kv_n);
    defer gpa.free(hk);
    const hv = try gpa.alloc(u16, kv_n);
    defer gpa.free(hv);
    for (hk) |*x| x.* = rig.bf16Bits(rng.unit() * 0.5);
    for (hv) |*x| x.* = rig.bf16Bits(rng.unit() * 0.5);
    const hp = try gpa.alloc(u16, bound * idims);
    defer gpa.free(hp);
    for (hp) |*x| x.* = rig.bf16Bits(rng.unit() * 0.5);
    var dk = try t.upload(hk);
    defer dk.free();
    var dv = try t.upload(hv);
    defer dv.free();
    var dp = try t.upload(hp);
    defer dp.free();

    // Test both dense (pos0=23..86, end<=2048, listed=false) and sparse (pos0=2484..2499, end>2048, listed=true).
    const cases = [_]struct { pos0: usize, rows: usize }{
        .{ .pos0 = 23, .rows = 64 },
        .{ .pos0 = 2484, .rows = 16 },
    };
    for (cases) |c| {
        const hq = try gpa.alloc(f32, c.rows * heads * dims);
        defer gpa.free(hq);
        for (hq) |*x| x.* = rng.unit() * 0.25;
        const hiq = try gpa.alloc(f32, c.rows * iheads * idims);
        defer gpa.free(hiq);
        for (hiq) |*x| x.* = rng.unit() * 0.25;
        var dq = try t.upload(hq);
        defer dq.free();
        var diq = try t.upload(hiq);
        defer diq.free();

        const ends_h = try gpa.alloc(i32, c.rows);
        defer gpa.free(ends_h);
        const comp_h = try gpa.alloc(i32, c.rows);
        defer gpa.free(comp_h);
        var any_sparse = false;
        for (0..c.rows) |r| {
            ends_h[r] = @intCast(c.pos0 + r + 1);
            comp_h[r] = @divFloor(ends_h[r], @as(i32, ratio));
            any_sparse = any_sparse or comp_h[r] > @as(i32, top);
        }
        var d_ends = try t.upload(ends_h);
        defer d_ends.free();
        var d_comp = try t.upload(comp_h);
        defer d_comp.free();

        // Prefill path (multi-row, graphed=false, nb=complete[rows-1]).
        const nb_pre: usize = @intCast(comp_h[c.rows - 1]);
        var pre_ids = try t.alloc(c.rows * key_stride * 4);
        defer pre_ids.free();
        var pre_cnt = try t.alloc(c.rows * 4);
        defer pre_cnt.free();
        var pre_flg = try t.alloc(c.rows * 4);
        defer pre_flg.free();
        if (any_sparse) {
            var sc = try t.alloc(c.rows * nb_pre * 4);
            defer sc.free();
            try t.on.fn_idx_scores(ptr(?[*]const f32, diq), ptr(?*const anyopaque, dp), ptr(?[*]const i32, d_comp), ptr(?[*]f32, sc), kind, @intCast(c.rows), iheads, idims, @intCast(nb_pre), @intCast(nb_pre), top, st);
            try t.on.fn_idx_select_work(ptr(?[*]const f32, sc), @intCast(nb_pre), ptr(?[*]const i32, d_comp), ptr(?[*]const i32, d_ends), ptr(?[*]i32, pre_ids), key_stride, ptr(?[*]i32, pre_cnt), ptr(?[*]i32, pre_flg), @intCast(c.rows), top, ratio, null, @intCast(nb_pre), st);
        }
        var pre_po = try t.alloc(c.rows * heads * parts * dims * 4);
        defer pre_po.free();
        var pre_pm = try t.alloc(c.rows * heads * parts * 2 * 4);
        defer pre_pm.free();
        var pre_out = try t.alloc(c.rows * heads * dims * 4);
        defer pre_out.free();
        try t.on.fn_sparse_attention(
            ptr(?[*]const f32, dq),
            ptr(?*const anyopaque, dk),
            ptr(?*const anyopaque, dv),
            kind,
            if (any_sparse) ptr(?[*]const i32, pre_ids) else null,
            key_stride,
            if (any_sparse) ptr(?[*]const i32, pre_cnt) else ptr(?[*]const i32, d_ends),
            if (any_sparse) ptr(?[*]const i32, pre_flg) else null,
            ptr(?[*]f32, pre_po),
            ptr(?[*]f32, pre_pm),
            ptr(?[*]f32, pre_out),
            @intCast(c.rows),
            heads,
            kvh,
            dims,
            cap,
            scale,
            parts,
            st,
        );
        try t.stream.synchronize();
        const pre_bytes = try rig.download(u8, pre_out);
        defer gpa.free(pre_bytes);

        // Decode path (1-row graphed=true, always runs indexer over `bound` blocks) on first, mid, last rows.
        var dec_sc = try t.alloc(bound * 4);
        defer dec_sc.free();
        var dec_ids = try t.alloc(key_stride * 4);
        defer dec_ids.free();
        var dec_cnt = try t.alloc(4);
        defer dec_cnt.free();
        var dec_flg = try t.alloc(4);
        defer dec_flg.free();
        var dec_po = try t.alloc(heads * parts * dims * 4);
        defer dec_po.free();
        var dec_pm = try t.alloc(heads * parts * 2 * 4);
        defer dec_pm.free();
        var dec_out = try t.alloc(heads * dims * 4);
        defer dec_out.free();
        const row_bytes = heads * dims * 4;
        for ([_]usize{ 0, c.rows / 2, c.rows - 1 }) |r| {
            const iq_r: ?[*]const f32 = @ptrFromInt(rig.at(diq) + r * iheads * idims * 4);
            const q_r: ?[*]const f32 = @ptrFromInt(rig.at(dq) + r * heads * dims * 4);
            const comp_r: ?[*]const i32 = @ptrFromInt(rig.at(d_comp) + r * 4);
            const ends_r: ?[*]const i32 = @ptrFromInt(rig.at(d_ends) + r * 4);
            try t.on.fn_idx_scores(iq_r, ptr(?*const anyopaque, dp), comp_r, ptr(?[*]f32, dec_sc), kind, 1, iheads, idims, bound, bound, top, st);
            try t.on.fn_idx_select_work(ptr(?[*]const f32, dec_sc), bound, comp_r, ends_r, ptr(?[*]i32, dec_ids), key_stride, ptr(?[*]i32, dec_cnt), ptr(?[*]i32, dec_flg), 1, top, ratio, null, bound, st);
            try t.on.fn_sparse_attention(
                q_r,
                ptr(?*const anyopaque, dk),
                ptr(?*const anyopaque, dv),
                kind,
                ptr(?[*]const i32, dec_ids),
                key_stride,
                ptr(?[*]const i32, dec_cnt),
                ptr(?[*]const i32, dec_flg),
                ptr(?[*]f32, dec_po),
                ptr(?[*]f32, dec_pm),
                ptr(?[*]f32, dec_out),
                1,
                heads,
                kvh,
                dims,
                cap,
                scale,
                parts,
                st,
            );
            try t.stream.synchronize();
            const dec_bytes = try rig.download(u8, dec_out);
            defer gpa.free(dec_bytes);
            const want = pre_bytes[r * row_bytes ..][0..row_bytes];
            try std.testing.expectEqual(std.hash.Fnv1a_64.hash(want), std.hash.Fnv1a_64.hash(dec_bytes));
            try std.testing.expectEqualSlices(u8, want, dec_bytes);
        }
    }
}
