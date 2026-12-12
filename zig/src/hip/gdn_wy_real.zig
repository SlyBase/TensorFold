//! Real-weight EXL3 GDN prefill accuracy and COLD benchmark (M = 2K, 8K, 32K) vs the loader's recurrent path.

const std = @import("std");
const core = @import("core");
const hip = @import("root.zig");
const gdn_wy = hip.launches.gdn_wy;
const exl3_ops = @import("ops/exl3.zig");

const hk: usize = 16;
const hv: usize = 32;
const d: usize = 128;
const hidden: usize = 2048;
const kw: usize = hk * d;
const vw: usize = hv * d;
const ch: usize = 2 * kw + vw;
const flush_bytes: usize = 128 << 20;
const test_layers = [_]usize{ 0, 16, 28, 38 };
const lengths = [_]usize{ 2048, 8192, 32768 };

fn bf16ToF64(b: u16) f64 {
    const u: u32 = @as(u32, b) << 16;
    return @as(f64, @as(f32, @bitCast(u)));
}

const Metrics = struct { rel_l2: f64, max_abs: f64, cos: f64, nonfinite: usize };

fn compareBf16(got: []const u16, ref: []const u16) Metrics {
    var num: f64 = 0;
    var den: f64 = 0;
    var dot: f64 = 0;
    var gn: f64 = 0;
    var mx: f64 = 0;
    var nf: usize = 0;
    for (got, ref) |gb, rb| {
        const g = bf16ToF64(gb);
        const r = bf16ToF64(rb);
        if (!std.math.isFinite(g) or !std.math.isFinite(r)) {
            nf += 1;
            continue;
        }
        const diff = g - r;
        num += diff * diff;
        den += r * r;
        gn += g * g;
        dot += g * r;
        mx = @max(mx, @abs(diff));
    }
    const rel = if (den > 0) @sqrt(num / den) else @sqrt(num);
    const cos = if (gn > 0 and den > 0) dot / (@sqrt(gn) * @sqrt(den)) else 1.0;
    return .{ .rel_l2 = rel, .max_abs = mx, .cos = cos, .nonfinite = nf };
}

fn compareF32(got: []const f32, ref: []const f32) Metrics {
    var num: f64 = 0;
    var den: f64 = 0;
    var dot: f64 = 0;
    var gn: f64 = 0;
    var mx: f64 = 0;
    var nf: usize = 0;
    for (got, ref) |gv, rv| {
        const g: f64 = gv;
        const r: f64 = rv;
        if (!std.math.isFinite(g) or !std.math.isFinite(r)) {
            nf += 1;
            continue;
        }
        const diff = g - r;
        num += diff * diff;
        den += r * r;
        gn += g * g;
        dot += g * r;
        mx = @max(mx, @abs(diff));
    }
    const rel = if (den > 0) @sqrt(num / den) else @sqrt(num);
    const cos = if (gn > 0 and den > 0) dot / (@sqrt(gn) * @sqrt(den)) else 1.0;
    return .{ .rel_l2 = rel, .max_abs = mx, .cos = cos, .nonfinite = nf };
}

const Exl3Mat = struct {
    proj: core.quant.Projection,
    mat: core.quant.exl3.Matrix,
    bufs: [3]hip.DeviceBuffer,

    fn load(a: std.mem.Allocator, r: *const hip.Runtime, ck: *core.checkpoint.Checkpoint, stem: []const u8) !Exl3Mat {
        const tr = try ck.get(try std.fmt.allocPrint(a, "{s}.trellis", .{stem}));
        const suh = try ck.get(try std.fmt.allocPrint(a, "{s}.suh", .{stem}));
        const svh = try ck.get(try std.fmt.allocPrint(a, "{s}.svh", .{stem}));
        const halves = core.quant.exl3.halvesOf(tr.shape[2]) orelse return error.UnsupportedExl3Width;
        const k = tr.shape[0] * 16;
        const n = tr.shape[1] * 16;
        var b0 = try hip.DeviceBuffer.fromHost(r, tr.bytes);
        errdefer b0.free();
        var b1 = try hip.DeviceBuffer.fromHost(r, suh.bytes);
        errdefer b1.free();
        var b2 = try hip.DeviceBuffer.fromHost(r, svh.bytes);
        errdefer b2.free();
        const mat: core.quant.exl3.Matrix = .{ .trellis = b0.base(), .suh = b1.base(), .svh = b2.base(), .halves = halves };
        return .{
            .proj = .{ .n = @intCast(n), .k = @intCast(k), .exl3 = mat },
            .mat = mat,
            .bufs = .{ b0, b1, b2 },
        };
    }

    fn free(self: *Exl3Mat) void {
        for (&self.bufs) |*b| b.free();
    }
};

const PlainMat = struct {
    proj: core.quant.Projection,
    buf: hip.DeviceBuffer,

    fn load(r: *const hip.Runtime, ck: *core.checkpoint.Checkpoint, name: []const u8) !PlainMat {
        const w = try ck.get(name);
        const buf = try hip.DeviceBuffer.fromHost(r, w.bytes);
        return .{
            .proj = .{ .n = @intCast(w.shape[0]), .k = @intCast(w.shape[1]), .handle = .{ .dense = .{ .weight = buf.base(), .dtype = .f16 } } },
            .buf = buf,
        };
    }

    fn free(self: *PlainMat) void {
        self.buf.free();
    }
};

fn uploadF32(a: std.mem.Allocator, r: *const hip.Runtime, ck: *core.checkpoint.Checkpoint, name: []const u8) !hip.DeviceBuffer {
    const t = try core.quant.convert.float32(a, try ck.get(name));
    return hip.DeviceBuffer.fromHost(r, t.bytes);
}

fn flushCache(r: *const hip.Runtime, stream: hip.Stream, buf: *const hip.DeviceBuffer, seed: u8) !void {
    if (r.api.hipMemsetAsync(buf.ptr, seed, flush_bytes, stream.handle) != 0) return error.HipMemsetFailed;
}

fn run(gpa: std.mem.Allocator, io: std.Io, dir: []const u8) !void {
    var r = try hip.Runtime.open();
    defer r.close();
    var ctx = try hip.Context.init(&r, 0);
    defer ctx.deinit();
    var stream = try hip.Stream.init(&r);
    defer stream.deinit();
    var lib = try hip.Launcher.load(&r, .{}, hip.kernels.images);
    defer lib.unload();
    if (!lib.gdn_wy.wmma12) return error.NeedsGfx12Wmma;

    var ck = try core.checkpoint.Checkpoint.openModel(gpa, io, dir);
    defer ck.close();

    var ev0 = try hip.Event.init(&r, true);
    defer ev0.deinit();
    var ev1 = try hip.Event.init(&r, true);
    defer ev1.deinit();

    const max_len = lengths[lengths.len - 1];
    const embed_t = try ck.get("model.language_model.embed_tokens.weight");
    const vocab = embed_t.shape[0];
    const hx = try gpa.alloc(u16, max_len * hidden);
    defer gpa.free(hx);
    const emb_u16 = std.mem.bytesAsSlice(u16, embed_t.bytes);
    for (0..max_len) |row| {
        const tok_id = (1000 + row * 97 + (row / 64) * 31) % vocab;
        @memcpy(hx[row * hidden ..][0..hidden], emb_u16[tok_id * hidden ..][0..hidden]);
    }
    var d_x = try hip.DeviceBuffer.fromHost(&r, std.mem.sliceAsBytes(hx));
    defer d_x.free();

    const inv = std.math.pow(f64, @floatFromInt(d), -0.5);
    const qk_eps: f32 = @floatCast(1e-6 * inv * inv);
    const h_qw = try gpa.alloc(f32, d);
    defer gpa.free(h_qw);
    const h_kw = try gpa.alloc(f32, d);
    defer gpa.free(h_kw);
    @memset(h_qw, @floatCast(inv * inv));
    @memset(h_kw, @floatCast(inv));
    var d_qw = try hip.DeviceBuffer.fromHost(&r, std.mem.sliceAsBytes(h_qw));
    defer d_qw.free();
    var d_kw = try hip.DeviceBuffer.fromHost(&r, std.mem.sliceAsBytes(h_kw));
    defer d_kw.free();

    var d_flush = try hip.DeviceBuffer.alloc(&r, flush_bytes);
    defer d_flush.free();
    var d_ws = try hip.DeviceBuffer.alloc(&r, gdn_wy.Workspace.bytesFor(max_len, gdn_wy.sub_tokens, hk, hv));
    defer d_ws.free();
    var d_out_wy = try hip.DeviceBuffer.alloc(&r, max_len * vw * 2);
    defer d_out_wy.free();
    var d_out_ref = try hip.DeviceBuffer.alloc(&r, max_len * vw * 2);
    defer d_out_ref.free();
    var d_st_wy = try hip.DeviceBuffer.alloc(&r, hv * d * d * 4);
    defer d_st_wy.free();
    var d_st_ref = try hip.DeviceBuffer.alloc(&r, hv * d * d * 4);
    defer d_st_ref.free();
    var d_nst_wy = try hip.DeviceBuffer.alloc(&r, 3 * ch * 4);
    defer d_nst_wy.free();
    var d_nst_ref = try hip.DeviceBuffer.alloc(&r, 3 * ch * 4);
    defer d_nst_ref.free();
    var d_qf = try hip.DeviceBuffer.alloc(&r, max_len * kw * 4);
    defer d_qf.free();
    var d_kf = try hip.DeviceBuffer.alloc(&r, max_len * kw * 4);
    defer d_kf.free();
    var d_vf = try hip.DeviceBuffer.alloc(&r, max_len * vw * 4);
    defer d_vf.free();
    var d_gf = try hip.DeviceBuffer.alloc(&r, max_len * hv * 4);
    defer d_gf.free();
    var d_bf = try hip.DeviceBuffer.alloc(&r, max_len * hv * 4);
    defer d_bf.free();
    var d_yf = try hip.DeviceBuffer.alloc(&r, max_len * vw * 4);
    defer d_yf.free();
    var d_yn = try hip.DeviceBuffer.alloc(&r, max_len * vw * 4);
    defer d_yn.free();

    const h_st0 = try gpa.alloc(f32, hv * d * d);
    defer gpa.free(h_st0);
    @memset(h_st0, 0);

    var arena = try hip.Arena.init(&r, 1536 << 20);
    defer arena.deinit();
    const ops: hip.ops.Ops = .{ .l = &lib, .bf16 = true, .stream = stream.handle, .arena = &arena };

    var scratch_a: std.heap.ArenaAllocator = .init(gpa);
    defer scratch_a.deinit();

    for (test_layers) |li| {
        _ = scratch_a.reset(.retain_capacity);
        const aa = scratch_a.allocator();
        const base = try std.fmt.allocPrint(aa, "model.language_model.layers.{d}.linear_attn", .{li});
        var m_qkv = try Exl3Mat.load(aa, &r, &ck, try std.fmt.allocPrint(aa, "{s}.in_proj_qkv", .{base}));
        defer m_qkv.free();
        var m_z = try Exl3Mat.load(aa, &r, &ck, try std.fmt.allocPrint(aa, "{s}.in_proj_z", .{base}));
        defer m_z.free();
        var m_a = try PlainMat.load(&r, &ck, try std.fmt.allocPrint(aa, "{s}.in_proj_a.weight", .{base}));
        defer m_a.free();
        var m_b = try PlainMat.load(&r, &ck, try std.fmt.allocPrint(aa, "{s}.in_proj_b.weight", .{base}));
        defer m_b.free();
        var d_cw = try uploadF32(aa, &r, &ck, try std.fmt.allocPrint(aa, "{s}.conv1d.weight", .{base}));
        defer d_cw.free();
        var d_alog = try uploadF32(aa, &r, &ck, try std.fmt.allocPrint(aa, "{s}.A_log", .{base}));
        defer d_alog.free();
        var d_dt = try uploadF32(aa, &r, &ck, try std.fmt.allocPrint(aa, "{s}.dt_bias", .{base}));
        defer d_dt.free();
        var d_nw = try uploadF32(aa, &r, &ck, try std.fmt.allocPrint(aa, "{s}.norm.weight", .{base}));
        defer d_nw.free();

        // Project real embeddings through this layer's real EXL3 QKV/Z and FP16 A/B weights once for max_len.
        const amark = arena.mark();
        defer arena.release(amark);
        const x_t: hip.ops.Tensor = .{ .ptr = d_x.base(), .kind = .bf16 };
        const qkv_t = try exl3_ops.project(ops, x_t, m_qkv.proj, m_qkv.mat, max_len, false);
        const z_t = try exl3_ops.project(ops, x_t, m_z.proj, m_z.mat, max_len, false);
        const a_t = try exl3_ops.plain(ops, x_t, m_a.proj, m_a.buf.base(), max_len, false);
        const b_t = try exl3_ops.plain(ops, x_t, m_b.proj, m_b.buf.base(), max_len, false);
        try stream.synchronize();

        for (lengths) |len| {
            try d_st_wy.upload(0, std.mem.sliceAsBytes(h_st0));
            try d_st_ref.upload(0, std.mem.sliceAsBytes(h_st0));
            const pa: gdn_wy.PrefillArgs = .{
                .qkv = qkv_t.ptr,
                .cw = d_cw.base(),
                .cst = 0,
                .nst = d_nst_wy.base(),
                .qw = d_qw.base(),
                .kw_w = d_kw.base(),
                .qk_eps = qk_eps,
                .a_in = a_t.ptr,
                .b_in = b_t.ptr,
                .a_log = d_alog.base(),
                .dt_bias = d_dt.base(),
                .state = d_st_wy.base(),
                .norm_w = d_nw.base(),
                .z = z_t.ptr,
                .out = d_out_wy.base(),
                .norm_eps = 1e-6,
                .sigmoid_gate = true,
                .kind = 2,
                .length = len,
                .key_heads = hk,
                .value_heads = hv,
                .scratch = d_ws.base(),
            };
            try gdn_wy.prefill(&lib, pa, stream.handle);
            try lib.tf_gdn_prompt_prep(
                @ptrFromInt(qkv_t.ptr),
                2,
                @ptrFromInt(d_cw.base()),
                null,
                @ptrFromInt(d_nst_ref.base()),
                @ptrFromInt(d_qf.base()),
                @ptrFromInt(d_kf.base()),
                @ptrFromInt(d_vf.base()),
                @ptrFromInt(d_qw.base()),
                @ptrFromInt(d_kw.base()),
                qk_eps,
                @intCast(len),
                @intCast(kw),
                @intCast(vw),
                4,
                @ptrFromInt(a_t.ptr),
                @ptrFromInt(b_t.ptr),
                @ptrFromInt(d_alog.base()),
                @ptrFromInt(d_dt.base()),
                @ptrFromInt(d_gf.base()),
                @ptrFromInt(d_bf.base()),
                @intCast(hv),
                stream.handle,
            );
            try lib.tf_gated_delta(
                @ptrFromInt(d_qf.base()),
                @ptrFromInt(d_kf.base()),
                @ptrFromInt(d_vf.base()),
                @ptrFromInt(d_gf.base()),
                @ptrFromInt(d_bf.base()),
                @ptrFromInt(d_st_ref.base()),
                @ptrFromInt(d_yf.base()),
                1,
                @intCast(len),
                @intCast(hk),
                @intCast(hv),
                d,
                d,
                stream.handle,
                null,
            );
            try lib.tf_rms(@ptrFromInt(d_yf.base()), @ptrFromInt(d_nw.base()), @ptrFromInt(d_yn.base()), 0, @intCast(len * hv), d, 1e-6, stream.handle);
            try lib.tf_gnorm_silu(@ptrFromInt(d_yn.base()), @ptrFromInt(z_t.ptr), @ptrFromInt(d_out_ref.base()), 2, @intCast(len * vw), 1, stream.handle);
            try stream.synchronize();

            const got_out = try gpa.alloc(u16, len * vw);
            defer gpa.free(got_out);
            const ref_out = try gpa.alloc(u16, len * vw);
            defer gpa.free(ref_out);
            try d_out_wy.download(0, std.mem.sliceAsBytes(got_out));
            try d_out_ref.download(0, std.mem.sliceAsBytes(ref_out));
            const got_st = try gpa.alloc(f32, hv * d * d);
            defer gpa.free(got_st);
            const ref_st = try gpa.alloc(f32, hv * d * d);
            defer gpa.free(ref_st);
            try d_st_wy.download(0, std.mem.sliceAsBytes(got_st));
            try d_st_ref.download(0, std.mem.sliceAsBytes(ref_st));
            const got_nst = try gpa.alloc(f32, 3 * ch);
            defer gpa.free(got_nst);
            const ref_nst = try gpa.alloc(f32, 3 * ch);
            defer gpa.free(ref_nst);
            try d_nst_wy.download(0, std.mem.sliceAsBytes(got_nst));
            try d_nst_ref.download(0, std.mem.sliceAsBytes(ref_nst));

            const mo = compareBf16(got_out, ref_out);
            const ms = compareF32(got_st, ref_st);
            const mn = compareF32(got_nst, ref_nst);
            std.debug.print(
                "REAL L{d:>2} M={d:>5}: out relL2={e:.2} max={e:.2} cos={d:.6} nf={d} | st relL2={e:.2} cos={d:.6} | nst={e:.1}\n",
                .{ li, len, mo.rel_l2, mo.max_abs, mo.cos, mo.nonfinite, ms.rel_l2, ms.cos, mn.rel_l2 },
            );
            if (mo.nonfinite != 0 or ms.nonfinite != 0 or mn.nonfinite != 0) return error.NonFiniteOutput;
            if (mo.rel_l2 >= 5e-3 or mo.cos <= 0.99999 or ms.rel_l2 >= 2e-3 or mn.rel_l2 >= 1e-6) return error.ToleranceExceeded;

            if (li == 0) {
                const reps: usize = if (len <= 8192) 7 else 3;
                var wy_sum: f64 = 0;
                var wy_best: f64 = 1e9;
                for (0..reps) |rep| {
                    try flushCache(&r, stream, &d_flush, @truncate(rep +% 1));
                    try d_st_wy.upload(0, std.mem.sliceAsBytes(h_st0));
                    try ev0.record(stream);
                    try gdn_wy.prefill(&lib, pa, stream.handle);
                    try ev1.record(stream);
                    try ev1.synchronize();
                    const dt: f64 = try hip.Event.elapsedMs(ev0, ev1);
                    wy_sum += dt;
                    wy_best = @min(wy_best, dt);
                }
                var ref_sum: f64 = 0;
                const rreps: usize = if (len <= 8192) 3 else 1;
                for (0..rreps) |rep| {
                    try flushCache(&r, stream, &d_flush, @truncate(rep +% 9));
                    try d_st_ref.upload(0, std.mem.sliceAsBytes(h_st0));
                    try ev0.record(stream);
                    try lib.tf_gdn_prompt_prep(
                        @ptrFromInt(qkv_t.ptr),
                        2,
                        @ptrFromInt(d_cw.base()),
                        null,
                        @ptrFromInt(d_nst_ref.base()),
                        @ptrFromInt(d_qf.base()),
                        @ptrFromInt(d_kf.base()),
                        @ptrFromInt(d_vf.base()),
                        @ptrFromInt(d_qw.base()),
                        @ptrFromInt(d_kw.base()),
                        qk_eps,
                        @intCast(len),
                        @intCast(kw),
                        @intCast(vw),
                        4,
                        @ptrFromInt(a_t.ptr),
                        @ptrFromInt(b_t.ptr),
                        @ptrFromInt(d_alog.base()),
                        @ptrFromInt(d_dt.base()),
                        @ptrFromInt(d_gf.base()),
                        @ptrFromInt(d_bf.base()),
                        @intCast(hv),
                        stream.handle,
                    );
                    try lib.tf_gated_delta(
                        @ptrFromInt(d_qf.base()),
                        @ptrFromInt(d_kf.base()),
                        @ptrFromInt(d_vf.base()),
                        @ptrFromInt(d_gf.base()),
                        @ptrFromInt(d_bf.base()),
                        @ptrFromInt(d_st_ref.base()),
                        @ptrFromInt(d_yf.base()),
                        1,
                        @intCast(len),
                        @intCast(hk),
                        @intCast(hv),
                        d,
                        d,
                        stream.handle,
                        null,
                    );
                    try lib.tf_rms(@ptrFromInt(d_yf.base()), @ptrFromInt(d_nw.base()), @ptrFromInt(d_yn.base()), 0, @intCast(len * hv), d, 1e-6, stream.handle);
                    try lib.tf_gnorm_silu(@ptrFromInt(d_yn.base()), @ptrFromInt(z_t.ptr), @ptrFromInt(d_out_ref.base()), 2, @intCast(len * vw), 1, stream.handle);
                    try ev1.record(stream);
                    try ev1.synchronize();
                    ref_sum += try hip.Event.elapsedMs(ev0, ev1);
                }
                const wy_avg = wy_sum / @as(f64, @floatFromInt(reps));
                const ref_avg = ref_sum / @as(f64, @floatFromInt(rreps));
                const wy_us = wy_avg * 30000.0 / @as(f64, @floatFromInt(len));
                const ref_us = ref_avg * 30000.0 / @as(f64, @floatFromInt(len));
                std.debug.print(
                    "BENCH REAL L0 M={d:>5} COLD: WY {d:>6.3} ms/L (best {d:>6.3}, {d:>5.2} us/tok) vs REF {d:>6.3} ms/L ({d:>5.2} us/tok) -> {d:.2}x\n",
                    .{ len, wy_avg, wy_best, wy_us, ref_avg, ref_us, ref_avg / wy_avg },
                );
            }
        }
    }
    std.debug.print("REAL_GDN_WY_OK\n", .{});
}

pub fn main(init: std.process.Init) !u8 {
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    if (args.len < 2) {
        std.debug.print("usage: tf-hip-gdn-wy-real <exl3_model_dir>\n", .{});
        return 2;
    }
    run(init.gpa, init.io, args[1]) catch |err| {
        std.debug.print("FAIL {t}\n", .{err});
        if (@errorReturnTrace()) |t| std.debug.dumpErrorReturnTrace(t);
        return 1;
    };
    return 0;
}
