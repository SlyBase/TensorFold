//! ModelOpt NVFP4's product against the format's float64 reference, at every row count the engine serves.

const std = @import("std");
const rig = @import("rig.zig");
const launch = @import("../launches/nvfp4.zig");
const quant = @import("core").quant;

const Rig = rig.Rig;
const gpa = rig.gpa;
const at = rig.at;

/// A projection as the checkpoint stores it: e2m1 nibbles, an E4M3 scale a 16 inputs, one global scale.
const Proj = struct {
    codes: []u8,
    scales: []u8,
    global: f32,
    n: usize,
    k: usize,

    fn init(a: std.mem.Allocator, rng: *rig.Rng, n: usize, k: usize, global: f32) !Proj {
        const codes = try a.alloc(u8, n * k / 2);
        for (codes) |*c| c.* = @intCast(rng.next() & 0xff);
        const scales = try a.alloc(u8, n * (k / quant.nvfp4.group));
        // E4M3 in [0.5, 1.875]: every byte holds a finite positive value
        for (scales) |*s| s.* = @intCast(0x30 + (rng.next() & 0x0f));
        return .{ .codes = codes, .scales = scales, .global = global, .n = n, .k = k };
    }

    fn deinit(p: Proj) void {
        gpa.free(p.codes);
        gpa.free(p.scales);
    }
};

/// The ModelOpt tensors behind one key, as the loader reads them.
const Fake = struct {
    w: quant.Tensor,
    s: quant.Tensor,
    g: quant.Tensor,

    pub fn get(f: *const Fake, key: []const u8) !quant.Tensor {
        if (std.mem.endsWith(u8, key, ".weight")) return f.w;
        if (std.mem.endsWith(u8, key, ".weight_scale_2")) return f.g;
        if (std.mem.endsWith(u8, key, ".weight_scale")) return f.s;
        return error.MissingTensor;
    }

    pub fn has(f: *const Fake, key: []const u8) bool {
        _ = f;
        return std.mem.endsWith(u8, key, ".weight_scale_2");
    }
};

/// `hx`'s rows (each `k` wide, the activation's bits) times `p`, f32 out: the one product kernel.
fn product(t: *Rig, p: Proj, hx: []const u16) ![]f32 {
    const rows = hx.len / p.k;
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    // the projection through the format's own reader, so the oracle reads the table the engine uploads
    const fake: Fake = .{
        .w = .{ .dtype = .u8, .rank = 2, .shape = .{ p.n, p.k / 2, 1, 1, 1 }, .bytes = p.codes },
        .s = .{ .dtype = .f8_e4m3, .rank = 2, .shape = .{ p.n, p.k / quant.nvfp4.group, 1, 1, 1 }, .bytes = p.scales },
        .g = .{ .dtype = .f32, .rank = 1, .shape = .{ 1, 1, 1, 1, 1 }, .bytes = std.mem.sliceAsBytes((&[_]f32{p.global})[0..]) },
    };
    const h = try quant.nvfp4.read(a, &fake, "p");
    const wq = try a.alloc(f64, p.n * p.k);
    try quant.nvfp4.reference(h, wq);
    // the product is the test's own f64 sum: the format reads back exactly, and the product rounds once to f32
    const want = try a.alloc(f64, rows * p.n);
    const mag = try a.alloc(f64, rows * p.n);
    for (0..rows) |r| {
        for (0..p.n) |c| {
            var acc: f64 = 0;
            var abs: f64 = 0;
            for (0..p.k) |j| {
                const term = rig.bf16Value(hx[r * p.k + j]) * wq[c * p.k + j];
                acc += term;
                abs += @abs(term);
            }
            want[r * p.n + c] = acc;
            mag[r * p.n + c] = abs;
        }
    }

    var x = try t.upload(hx);
    defer x.free();
    var codes = try t.upload(p.codes);
    defer codes.free();
    var scale = try t.upload(std.mem.bytesAsSlice(u16, h.scale.bytes));
    defer scale.free();
    var out = try t.alloc(rows * p.n * 4);
    defer out.free();

    const w: launch.Weight = .{
        .x = at(x),
        .words = at(codes),
        .scale = .{ .p = at(scale), .kind = @backingInt(quant.Tables.bf16) },
        .out = at(out),
        .m = @intCast(rows),
        .n = @intCast(p.n),
        .k = @intCast(p.k),
        .global = p.global,
    };
    try launch.Kernels.gemmGo(&t.on.nvfp4, &t.r, w, t.stream.handle);
    try t.stream.synchronize();

    const bits = try rig.download(u32, out);
    errdefer gpa.free(bits);
    const got: []f32 = @ptrCast(bits);
    // the product's own chain: k fmaf into a group's q, then one a group into acc, then the global once
    const u = std.math.pow(f64, 2, -24);
    const per_element = @as(f64, @floatFromInt(p.k + p.k / quant.nvfp4.group)) * u;
    var worst: f64 = 0;
    for (want, 0..) |wv, i| {
        const tol = per_element * mag[i];
        if (mag[i] > 0) worst = @max(worst, @abs(@as(f64, got[i]) - wv) / tol);
        if (!@import("finite.zig").within(got[i], wv, tol)) {
            std.debug.print("nvfp4 {d}x{d} rows {d} x[0]={d} wq[0]={d} wq[1]={d} want[{d}]={d} got={d}\n", .{ p.n, p.k, rows, rig.bf16Value(hx[0]), wq[0], wq[1], i, wv, got[i] });
            return error.TestUnexpectedResult;
        }
    }
    std.debug.print("nvfp4 {d}x{d} rows {d}: worst |got - want| is {d:.3} of the derived bound\n", .{ p.n, p.k, rows, worst });
    return got;
}

fn draw(a: std.mem.Allocator, _: *const Rig, rng: *rig.Rng, rows: usize, k: usize) ![]u16 {
    const hx = try a.alloc(u16, rows * k);
    for (hx) |*v| v.* = rig.bf16Bits(rng.unit());
    return hx;
}

test "NVFP4: the product holds the format reference at one row, at three and at five" {
    const t = try Rig.open(1 << 16);
    defer t.close();
    var rng: rig.Rng = .{ .state = 0x4F9D21 };
    for ([_][2]usize{ .{ 64, 64 }, .{ 160, 128 } }) |shape| {
        // a global scale that is no power of two, so the multiply is exercised and not a shift
        const p = try Proj.init(gpa, &rng, shape[0], shape[1], if (shape[0] == 64) 0.25 else 0.3);
        defer p.deinit();
        for ([_]usize{ 1, 3, 5 }) |rows| {
            const hx = try draw(gpa, t, &rng, rows, p.k);
            defer gpa.free(hx);
            const got = try product(t, p, hx);
            gpa.free(got);
        }
    }
}

test "NVFP4: a row's bits are the same alone and in a round of seventeen" {
    const t = try Rig.open(1 << 16);
    defer t.close();
    var rng: rig.Rng = .{ .state = 0x51A6E7 };
    // K above a chunk, so the round's tile folds two chunks where the one row folds one
    const p = try Proj.init(gpa, &rng, 96, 192, 0.5);
    defer p.deinit();
    const hx = try draw(gpa, t, &rng, 17, p.k);
    defer gpa.free(hx);
    const alone = try product(t, p, hx[0..p.k]);
    defer gpa.free(alone);
    const round = try product(t, p, hx);
    defer gpa.free(round);
    try std.testing.expectEqualSlices(f32, alone, round[0..p.n]);
}

const DeviceBuffer = @import("../memory.zig").DeviceBuffer;
const wmma = @import("../launches/nvfp4_wmma.zig");
const fp8 = @import("../launches/nvfp4_fp8.zig");

fn packProj(t: *Rig, p: Proj) !struct { pack: DeviceBuffer, cfold: DeviceBuffer } {
    var codes = try t.upload(p.codes);
    defer codes.free();
    var scales = try t.upload(p.scales);
    defer scales.free();
    var pack = try t.alloc(wmma.packBytes(p.n, p.k));
    errdefer pack.free();
    try t.on.nvfp4_wmma.pack(&t.r, at(codes), at(scales), at(pack), p.n, p.k, t.stream.handle);
    var cfold = try t.alloc(p.n * @sizeOf(f32));
    errdefer cfold.free();
    try t.on.nvfp4_fp8.colFold(&t.r, at(pack), p.n, p.k, at(cfold), t.stream.handle);
    try t.stream.synchronize();
    return .{ .pack = pack, .cfold = cfold };
}

fn relRmsBf16(ref: []const u16, got: []const u16) !f64 {
    try std.testing.expectEqual(ref.len, got.len);
    var num: f64 = 0;
    var den: f64 = 0;
    for (ref, got) |r, g| {
        const rv = rig.bf16Value(r);
        const gv = rig.bf16Value(g);
        try std.testing.expect(std.math.isFinite(gv));
        const d = gv - rv;
        num += d * d;
        den += rv * rv;
    }
    return @sqrt(num / (den + 1e-30));
}

fn relRmsF32(ref: []const f32, got: []const f32) !f64 {
    try std.testing.expectEqual(ref.len, got.len);
    var num: f64 = 0;
    var den: f64 = 0;
    for (ref, got) |r, g| {
        try std.testing.expect(std.math.isFinite(g));
        const d = @as(f64, g) - @as(f64, r);
        num += d * d;
        den += @as(f64, r) * @as(f64, r);
    }
    return @sqrt(num / (den + 1e-30));
}

test "NVFP4 WMMA: r48 and r64 match r16 bit-for-bit across f32, bf16, grouped and swiglu" {
    const t = try Rig.open(1 << 16);
    defer t.close();
    if (!t.on.nvfp4_wmma.wmma12) return;
    var rng: rig.Rng = .{ .state = 0x7711A3 };
    const k: usize = 512;
    const p0 = try Proj.init(gpa, &rng, 192, k, 0.35);
    defer p0.deinit();
    const p1 = try Proj.init(gpa, &rng, 192, k, 0.25);
    defer p1.deinit();
    const p2 = try Proj.init(gpa, &rng, 96, k, 0.45);
    defer p2.deinit();

    var w0 = try packProj(t, p0);
    defer {
        w0.pack.free();
        w0.cfold.free();
    }
    var w1 = try packProj(t, p1);
    defer {
        w1.pack.free();
        w1.cfold.free();
    }
    var w2 = try packProj(t, p2);
    defer {
        w2.pack.free();
        w2.cfold.free();
    }

    for ([_]usize{ 48, 64 }) |m| {
        const hx = try draw(gpa, t, &rng, m, k);
        defer gpa.free(hx);
        var dx = try t.upload(hx);
        defer dx.free();

        // Single f32: compare full launch (r48/r64) against 16-row chunks (r16)
        var out_full = try t.alloc(m * p0.n * 4);
        defer out_full.free();
        var out_ref = try t.alloc(m * p0.n * 4);
        defer out_ref.free();
        try t.on.nvfp4_wmma.go(&t.r, at(dx), k, m, k, &.{.{ .pack = at(w0.pack), .out = at(out_full), .global = p0.global, .n = p0.n, .ldo = p0.n }}, .f32, t.stream.handle);
        var r0: usize = 0;
        while (r0 < m) : (r0 += 16) {
            try t.on.nvfp4_wmma.go(&t.r, at(dx) + r0 * k * 2, k, 16, k, &.{.{ .pack = at(w0.pack), .out = at(out_ref) + r0 * p0.n * 4, .global = p0.global, .n = p0.n, .ldo = p0.n }}, .f32, t.stream.handle);
        }
        try t.stream.synchronize();
        const got_f32 = try rig.download(u32, out_full);
        defer gpa.free(got_f32);
        const ref_f32 = try rig.download(u32, out_ref);
        defer gpa.free(ref_f32);
        try std.testing.expectEqualSlices(u32, ref_f32, got_f32);

        // Grouped bf16 (p0=192, p2=96) vs separate r16 chunks
        var g0 = try t.alloc(m * p0.n * 2);
        defer g0.free();
        var g2 = try t.alloc(m * p2.n * 2);
        defer g2.free();
        var r0_buf = try t.alloc(m * p0.n * 2);
        defer r0_buf.free();
        var r2_buf = try t.alloc(m * p2.n * 2);
        defer r2_buf.free();
        try t.on.nvfp4_wmma.go(&t.r, at(dx), k, m, k, &.{
            .{ .pack = at(w0.pack), .out = at(g0), .global = p0.global, .n = p0.n, .ldo = p0.n },
            .{ .pack = at(w2.pack), .out = at(g2), .global = p2.global, .n = p2.n, .ldo = p2.n },
        }, .bf16, t.stream.handle);
        r0 = 0;
        while (r0 < m) : (r0 += 16) {
            try t.on.nvfp4_wmma.go(&t.r, at(dx) + r0 * k * 2, k, 16, k, &.{.{ .pack = at(w0.pack), .out = at(r0_buf) + r0 * p0.n * 2, .global = p0.global, .n = p0.n, .ldo = p0.n }}, .bf16, t.stream.handle);
            try t.on.nvfp4_wmma.go(&t.r, at(dx) + r0 * k * 2, k, 16, k, &.{.{ .pack = at(w2.pack), .out = at(r2_buf) + r0 * p2.n * 2, .global = p2.global, .n = p2.n, .ldo = p2.n }}, .bf16, t.stream.handle);
        }
        try t.stream.synchronize();
        const got_g0 = try rig.download(u16, g0);
        defer gpa.free(got_g0);
        const ref_g0 = try rig.download(u16, r0_buf);
        defer gpa.free(ref_g0);
        try std.testing.expectEqualSlices(u16, ref_g0, got_g0);
        const got_g2 = try rig.download(u16, g2);
        defer gpa.free(got_g2);
        const ref_g2 = try rig.download(u16, r2_buf);
        defer gpa.free(ref_g2);
        try std.testing.expectEqualSlices(u16, ref_g2, got_g2);

        // SwiGLU (p0, p1) vs r16 SwiGLU chunks
        var sw_full = try t.alloc(m * p0.n * 2);
        defer sw_full.free();
        var sw_ref = try t.alloc(m * p0.n * 2);
        defer sw_ref.free();
        try t.on.nvfp4_wmma.go(&t.r, at(dx), k, m, k, &.{
            .{ .pack = at(w0.pack), .out = at(sw_full), .global = p0.global, .n = p0.n, .ldo = p0.n },
            .{ .pack = at(w1.pack), .out = at(sw_full), .global = p1.global, .n = p1.n, .ldo = p1.n },
        }, .swiglu, t.stream.handle);
        r0 = 0;
        while (r0 < m) : (r0 += 16) {
            try t.on.nvfp4_wmma.go(&t.r, at(dx) + r0 * k * 2, k, 16, k, &.{
                .{ .pack = at(w0.pack), .out = at(sw_ref) + r0 * p0.n * 2, .global = p0.global, .n = p0.n, .ldo = p0.n },
                .{ .pack = at(w1.pack), .out = at(sw_ref) + r0 * p0.n * 2, .global = p1.global, .n = p1.n, .ldo = p1.n },
            }, .swiglu, t.stream.handle);
        }
        try t.stream.synchronize();
        const got_sw = try rig.download(u16, sw_full);
        defer gpa.free(got_sw);
        const ref_sw = try rig.download(u16, sw_ref);
        defer gpa.free(ref_sw);
        try std.testing.expectEqualSlices(u16, ref_sw, got_sw);
    }
}

test "NVFP4 FP8 WMMA: f16 through f256 match exact BF16 and are bit-for-bit batch-invariant across all M" {
    const t = try Rig.open(1 << 16);
    defer t.close();
    if (!t.on.nvfp4_fp8.wmma12) return;
    var rng: rig.Rng = .{ .state = 0x9B3C41 };
    const k: usize = 1024;
    // N=192 exercises N % 128 == 64 (same trailing half-block as lm_head); 96+160 crosses a 128-col block.
    const p0 = try Proj.init(gpa, &rng, 192, k, 0.08);
    defer p0.deinit();
    const p1 = try Proj.init(gpa, &rng, 192, k, 0.07);
    defer p1.deinit();
    const p2 = try Proj.init(gpa, &rng, 96, k, 0.09);
    defer p2.deinit();
    const p3 = try Proj.init(gpa, &rng, 160, k, 0.06);
    defer p3.deinit();

    var w0 = try packProj(t, p0);
    defer {
        w0.pack.free();
        w0.cfold.free();
    }
    var w1 = try packProj(t, p1);
    defer {
        w1.pack.free();
        w1.cfold.free();
    }
    var w2 = try packProj(t, p2);
    defer {
        w2.pack.free();
        w2.cfold.free();
    }
    var w3 = try packProj(t, p3);
    defer {
        w3.pack.free();
        w3.cfold.free();
    }

    // Verify column folds are finite positive powers of two
    const hcf = try rig.download(f32, w0.cfold);
    defer gpa.free(hcf);
    for (hcf) |v| {
        try std.testing.expect(std.math.isFinite(v) and v > 0);
        const bits: u32 = @bitCast(v);
        try std.testing.expectEqual(@as(u32, 0), bits & 0x007fffff);
    }

    // Draw 272 rows once so we verify both accuracy against BF16 and bit-exact batch-invariance against M=1 solo.
    const max_m: usize = 272;
    const hx_all = try draw(gpa, t, &rng, max_m, k);
    defer gpa.free(hx_all);
    var dx_all = try t.upload(hx_all);
    defer dx_all.free();
    var solo_f32_b = try t.alloc(p0.n * 4);
    defer solo_f32_b.free();
    var solo_g2_b = try t.alloc(p2.n * 2);
    defer solo_g2_b.free();
    var solo_g3_b = try t.alloc(p3.n * 2);
    defer solo_g3_b.free();
    var solo_sw_b = try t.alloc(p0.n * 2);
    defer solo_sw_b.free();
    var solo_xq = try t.alloc(k);
    defer solo_xq.free();
    var solo_xsc = try t.alloc(@sizeOf(f32));
    defer solo_xsc.free();
    try t.on.nvfp4_fp8.quantX(&t.r, at(dx_all), k, 1, k, at(solo_xq), at(solo_xsc), t.stream.handle);
    try t.on.nvfp4_fp8.go(&t.r, at(solo_xq), at(solo_xsc), 1, k, &.{.{ .pack = at(w0.pack), .cfold = at(w0.cfold), .out = at(solo_f32_b), .global = p0.global, .n = p0.n, .ldo = p0.n }}, .f32, t.stream.handle);
    try t.on.nvfp4_fp8.go(&t.r, at(solo_xq), at(solo_xsc), 1, k, &.{
        .{ .pack = at(w2.pack), .cfold = at(w2.cfold), .out = at(solo_g2_b), .global = p2.global, .n = p2.n, .ldo = p2.n },
        .{ .pack = at(w3.pack), .cfold = at(w3.cfold), .out = at(solo_g3_b), .global = p3.global, .n = p3.n, .ldo = p3.n },
    }, .bf16, t.stream.handle);
    try t.on.nvfp4_fp8.go(&t.r, at(solo_xq), at(solo_xsc), 1, k, &.{
        .{ .pack = at(w0.pack), .cfold = at(w0.cfold), .out = at(solo_sw_b), .global = p0.global, .n = p0.n, .ldo = p0.n },
        .{ .pack = at(w1.pack), .cfold = at(w1.cfold), .out = at(solo_sw_b), .global = p1.global, .n = p1.n, .ldo = p1.n },
    }, .swiglu, t.stream.handle);
    try t.stream.synchronize();
    const solo_f32 = try rig.download(u32, solo_f32_b);
    defer gpa.free(solo_f32);
    const solo_g2 = try rig.download(u16, solo_g2_b);
    defer gpa.free(solo_g2);
    const solo_g3 = try rig.download(u16, solo_g3_b);
    defer gpa.free(solo_g3);
    const solo_sw = try rig.download(u16, solo_sw_b);
    defer gpa.free(solo_sw);

    for ([_]usize{ 1, 16, 32, 48, 64, 96, 128, 240, 272 }) |m| {
        var dxq = try t.alloc(m * k);
        defer dxq.free();
        var dxsc = try t.alloc(m * @sizeOf(f32));
        defer dxsc.free();
        try t.on.nvfp4_fp8.quantX(&t.r, at(dx_all), k, m, k, at(dxq), at(dxsc), t.stream.handle);

        // Single f32 on N=192 (partial 128-col tail)
        var ref_f32_b = try t.alloc(m * p0.n * 4);
        defer ref_f32_b.free();
        var got_f32_b = try t.alloc(m * p0.n * 4);
        defer got_f32_b.free();
        try t.on.nvfp4_wmma.go(&t.r, at(dx_all), k, m, k, &.{.{ .pack = at(w0.pack), .out = at(ref_f32_b), .global = p0.global, .n = p0.n, .ldo = p0.n }}, .f32, t.stream.handle);
        try t.on.nvfp4_fp8.go(&t.r, at(dxq), at(dxsc), m, k, &.{.{ .pack = at(w0.pack), .cfold = at(w0.cfold), .out = at(got_f32_b), .global = p0.global, .n = p0.n, .ldo = p0.n }}, .f32, t.stream.handle);
        try t.stream.synchronize();
        const rf32 = try rig.download(f32, ref_f32_b);
        defer gpa.free(rf32);
        const gf32_u = try rig.download(u32, got_f32_b);
        defer gpa.free(gf32_u);
        const gf32: []const f32 = @ptrCast(gf32_u);
        const err_f32 = try relRmsF32(rf32, gf32);
        try std.testing.expect(err_f32 < 0.05);
        try std.testing.expectEqualSlices(u32, solo_f32, gf32_u[0..p0.n]);

        // Grouped bf16 (p2=96 + p3=160)
        var r2 = try t.alloc(m * p2.n * 2);
        defer r2.free();
        var r3 = try t.alloc(m * p3.n * 2);
        defer r3.free();
        var g2 = try t.alloc(m * p2.n * 2);
        defer g2.free();
        var g3 = try t.alloc(m * p3.n * 2);
        defer g3.free();
        try t.on.nvfp4_wmma.go(&t.r, at(dx_all), k, m, k, &.{
            .{ .pack = at(w2.pack), .out = at(r2), .global = p2.global, .n = p2.n, .ldo = p2.n },
            .{ .pack = at(w3.pack), .out = at(r3), .global = p3.global, .n = p3.n, .ldo = p3.n },
        }, .bf16, t.stream.handle);
        try t.on.nvfp4_fp8.go(&t.r, at(dxq), at(dxsc), m, k, &.{
            .{ .pack = at(w2.pack), .cfold = at(w2.cfold), .out = at(g2), .global = p2.global, .n = p2.n, .ldo = p2.n },
            .{ .pack = at(w3.pack), .cfold = at(w3.cfold), .out = at(g3), .global = p3.global, .n = p3.n, .ldo = p3.n },
        }, .bf16, t.stream.handle);
        try t.stream.synchronize();
        const hr2 = try rig.download(u16, r2);
        defer gpa.free(hr2);
        const hg2 = try rig.download(u16, g2);
        defer gpa.free(hg2);
        const hr3 = try rig.download(u16, r3);
        defer gpa.free(hr3);
        const hg3 = try rig.download(u16, g3);
        defer gpa.free(hg3);
        try std.testing.expect((try relRmsBf16(hr2, hg2)) < 0.05);
        try std.testing.expect((try relRmsBf16(hr3, hg3)) < 0.05);
        try std.testing.expectEqualSlices(u16, solo_g2, hg2[0..p2.n]);
        try std.testing.expectEqualSlices(u16, solo_g3, hg3[0..p3.n]);

        // SwiGLU (p0=192, p1=192)
        var rsw = try t.alloc(m * p0.n * 2);
        defer rsw.free();
        var gsw = try t.alloc(m * p0.n * 2);
        defer gsw.free();
        try t.on.nvfp4_wmma.go(&t.r, at(dx_all), k, m, k, &.{
            .{ .pack = at(w0.pack), .out = at(rsw), .global = p0.global, .n = p0.n, .ldo = p0.n },
            .{ .pack = at(w1.pack), .out = at(rsw), .global = p1.global, .n = p1.n, .ldo = p1.n },
        }, .swiglu, t.stream.handle);
        try t.on.nvfp4_fp8.go(&t.r, at(dxq), at(dxsc), m, k, &.{
            .{ .pack = at(w0.pack), .cfold = at(w0.cfold), .out = at(gsw), .global = p0.global, .n = p0.n, .ldo = p0.n },
            .{ .pack = at(w1.pack), .cfold = at(w1.cfold), .out = at(gsw), .global = p1.global, .n = p1.n, .ldo = p1.n },
        }, .swiglu, t.stream.handle);
        try t.stream.synchronize();
        const hrsw = try rig.download(u16, rsw);
        defer gpa.free(hrsw);
        const hgsw = try rig.download(u16, gsw);
        defer gpa.free(hgsw);
        const err_sw = try relRmsBf16(hrsw, hgsw);
        try std.testing.expect(err_sw < 0.08);
        try std.testing.expectEqualSlices(u16, solo_sw, hgsw[0..p0.n]);
        std.debug.print("nvfp4_fp8 M={d}: f32 rel_rms={d:.4}, swiglu rel_rms={d:.4} (bit-exact vs M=1)\n", .{ m, err_f32, err_sw });
    }
}
