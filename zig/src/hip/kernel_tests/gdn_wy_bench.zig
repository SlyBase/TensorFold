//! hip-gdn-wy-bench: COLD Qwen4 GDN prefill microbenchmark (M = 2K, 4K, 8K, 32K) against 157.9 TF and 629.9 GB/s roofs.

const std = @import("std");
const rig = @import("rig.zig");
const Rig = rig.Rig;
const gpa = rig.gpa;
const at = rig.at;
const gdn_wy = @import("../launches/gdn_wy.zig");
const exl3 = @import("../launches/exl3.zig");
const Event = @import("../stream.zig").Event;

const hk: usize = 16;
const hv: usize = 32;
const d: usize = 128;
const ch: usize = 2 * hk * d + hv * d;
const eps: f32 = 1e-6;
const inv_sqrt_d: f32 = 0.08838834764831844;
const flush_bytes: usize = 128 << 20;
const lengths = [_]usize{ 2048, 4096, 8192, 32768 };

fn flushCache(t: *Rig, buf: *const rig.Buffer, seed: u8) !void {
    if (t.r.api.hipMemsetAsync(buf.buf.ptr, seed, flush_bytes, t.stream.handle) != 0) return error.HipMemsetFailed;
}

test "hip-gdn-wy-bench: COLD prep+scan+gnorm at M = 2K, 4K, 8K and 32K (Hk=16, Hv=32, D=128)" {
    const t = try Rig.open(64 << 20);
    defer t.close();
    if (!t.on.gdn_wy.wmma12) return error.SkipZigTest;

    const max_len = lengths[lengths.len - 1];
    var rng: rig.Rng = .{ .state = 0x9e3779b97f4a7c15 };
    const h_qkv = try gpa.alloc(u16, max_len * ch);
    defer gpa.free(h_qkv);
    const h_z = try gpa.alloc(u16, max_len * hv * d);
    defer gpa.free(h_z);
    const h_a = try gpa.alloc(u16, max_len * hv);
    defer gpa.free(h_a);
    const h_b = try gpa.alloc(u16, max_len * hv);
    defer gpa.free(h_b);
    const h_cw = try gpa.alloc(f32, ch * 4);
    defer gpa.free(h_cw);
    const h_cst = try gpa.alloc(f32, 3 * ch);
    defer gpa.free(h_cst);
    const h_qw = try gpa.alloc(f32, d);
    defer gpa.free(h_qw);
    const h_kw = try gpa.alloc(f32, d);
    defer gpa.free(h_kw);
    const h_alog = try gpa.alloc(f32, hv);
    defer gpa.free(h_alog);
    const h_dt = try gpa.alloc(f32, hv);
    defer gpa.free(h_dt);
    const h_nw = try gpa.alloc(f32, d);
    defer gpa.free(h_nw);
    const h_st0 = try gpa.alloc(f32, hv * d * d);
    defer gpa.free(h_st0);

    for (h_qkv) |*x| x.* = t.bits(@floatCast(rng.unit() * 0.8));
    for (h_z) |*x| x.* = t.bits(@floatCast(rng.unit() * 1.5));
    for (h_a) |*x| x.* = t.bits(@floatCast(rng.unit() - 2.0));
    for (h_b) |*x| x.* = t.bits(@floatCast(rng.unit() * 1.5));
    for (h_cw) |*x| x.* = rng.unit() * 0.5;
    for (h_cst) |*x| x.* = rng.unit() * 0.3;
    for (h_qw, h_kw, h_nw) |*q, *k, *nw| {
        q.* = inv_sqrt_d * inv_sqrt_d;
        k.* = inv_sqrt_d;
        nw.* = 0.8 + 0.4 * rng.unit();
    }
    for (h_alog, h_dt, 0..) |*al, *dt, i| {
        al.* = @floatCast(-0.7 + 2.7 * @as(f64, @floatFromInt(i)) / @as(f64, @floatFromInt(hv)));
        dt.* = -1.5 + 0.5 * rng.unit();
    }
    for (h_st0) |*x| x.* = rng.unit() * 0.1;

    var d_flush = try rig.Buffer.alloc(t, flush_bytes);
    defer d_flush.free();
    var d_qkv = try t.upload(h_qkv);
    defer d_qkv.free();
    var d_z = try t.upload(h_z);
    defer d_z.free();
    var d_a = try t.upload(h_a);
    defer d_a.free();
    var d_b = try t.upload(h_b);
    defer d_b.free();
    var d_cw = try t.upload(h_cw);
    defer d_cw.free();
    var d_cst = try t.upload(h_cst);
    defer d_cst.free();
    var d_qw = try t.upload(h_qw);
    defer d_qw.free();
    var d_kw = try t.upload(h_kw);
    defer d_kw.free();
    var d_alog = try t.upload(h_alog);
    defer d_alog.free();
    var d_dt = try t.upload(h_dt);
    defer d_dt.free();
    var d_nw = try t.upload(h_nw);
    defer d_nw.free();
    var d_st = try t.upload(h_st0);
    defer d_st.free();
    var d_nst = try t.alloc(3 * ch * 4);
    defer d_nst.free();
    var d_out = try t.alloc(max_len * hv * d * 2);
    defer d_out.free();
    var d_xh = try t.alloc(max_len * hv * d * 2);
    defer d_xh.free();
    const h_suh = try gpa.alloc(u16, hv * d);
    defer gpa.free(h_suh);
    for (h_suh) |*x| x.* = @bitCast(@as(f16, if (rng.unit() >= 0) 1.0 else -1.0));
    var d_suh = try t.upload(h_suh);
    defer d_suh.free();
    var d_ws = try t.alloc(gdn_wy.Workspace.bytesFor(max_len, gdn_wy.sub_tokens, hk, hv));
    defer d_ws.free();

    var ev0 = try Event.init(&t.r, true);
    defer ev0.deinit();
    var ev1 = try Event.init(&t.r, true);
    defer ev1.deinit();

    for (lengths) |len| {
        const wy_flops = @as(f64, @floatFromInt(len)) * (@as(f64, hk) * (2.0 * 64.0 * 128.0 * 2.0 * 0.625) +
            @as(f64, hv) * (2.0 * 64.0 * 128.0 * 2.0 * 0.625 + 3.0 * 2.0 * 128.0 * 128.0 + 2.0 * 64.0 * 128.0 * 0.625));
        const min_dram_bytes = @as(f64, @floatFromInt(len)) * @as(f64, ch + 2 * hv * d + 2 * hv) * 2.0 + @as(f64, hv * d * d * 8);
        const pa: gdn_wy.PrefillArgs = .{
            .qkv = at(d_qkv),
            .cw = at(d_cw),
            .cst = at(d_cst),
            .nst = at(d_nst),
            .qw = at(d_qw),
            .kw_w = at(d_kw),
            .qk_eps = eps,
            .a_in = at(d_a),
            .b_in = at(d_b),
            .a_log = at(d_alog),
            .dt_bias = at(d_dt),
            .state = at(d_st),
            .norm_w = at(d_nw),
            .z = at(d_z),
            .out = at(d_out),
            .norm_eps = eps,
            .sigmoid_gate = true,
            .kind = t.kind(),
            .length = len,
            .key_heads = hk,
            .value_heads = hv,
            .scratch = at(d_ws),
        };
        try gdn_wy.prefill(&t.on, pa, t.stream.handle);
        try t.stream.synchronize();

        const reps: usize = if (len <= 8192) 7 else 3;
        var sum_ms: f64 = 0;
        var best_ms: f64 = 1e9;
        for (0..reps) |r| {
            try flushCache(t, &d_flush, @truncate(r +% 1));
            try d_st.upload(0, std.mem.sliceAsBytes(h_st0));
            try ev0.record(t.stream);
            try gdn_wy.prefill(&t.on, pa, t.stream.handle);
            try ev1.record(t.stream);
            try ev1.synchronize();
            const ms: f64 = try Event.elapsedMs(ev0, ev1);
            sum_ms += ms;
            best_ms = @min(best_ms, ms);
        }
        const avg_ms = sum_ms / @as(f64, @floatFromInt(reps));
        const launches = ((len + gdn_wy.sub_tokens - 1) / gdn_wy.sub_tokens) * 3;
        const us_tok_30 = avg_ms * 30.0 * 1000.0 / @as(f64, @floatFromInt(len));
        const tflops = wy_flops / (avg_ms * 1e9);
        const gbps = min_dram_bytes / (avg_ms * 1e6);
        std.debug.print(
            "GDN_WY M={d:>5} COLD ({d:>3}L): {d:>6.3} ms/L (best {d:>6.3}) | {d:>5.2} us/tok (30L) [{d:>5.3} us/t/L] | {d:>5.1} TF ({d:>4.1}%) | {d:>5.1} GB/s ({d:>4.1}%)\n",
            .{ len, launches, avg_ms, best_ms, us_tok_30, us_tok_30 / 30.0, tflops, 100.0 * tflops / 157.9, gbps, 100.0 * gbps / 629.9 },
        );

        if (len == 8192 or len == 32768) {
            var pa_rot = pa;
            pa_rot.suh = at(d_suh);
            try gdn_wy.prefill(&t.on, pa_rot, t.stream.handle);
            try t.stream.synchronize();
            var rot_sum: f64 = 0;
            var rot_best: f64 = 1e9;
            var sep_sum: f64 = 0;
            for (0..reps) |r| {
                try flushCache(t, &d_flush, @truncate(r +% 41));
                try d_st.upload(0, std.mem.sliceAsBytes(h_st0));
                try ev0.record(t.stream);
                try gdn_wy.prefill(&t.on, pa_rot, t.stream.handle);
                try ev1.record(t.stream);
                try ev1.synchronize();
                const ms: f64 = try Event.elapsedMs(ev0, ev1);
                rot_sum += ms;
                rot_best = @min(rot_best, ms);

                try flushCache(t, &d_flush, @truncate(r +% 71));
                try d_st.upload(0, std.mem.sliceAsBytes(h_st0));
                try ev0.record(t.stream);
                try gdn_wy.prefill(&t.on, pa, t.stream.handle);
                try exl3.rotIn(&t.on, at(d_out), t.kind(), at(d_suh), at(d_xh), len, hv * d, t.stream.handle);
                try ev1.record(t.stream);
                try ev1.synchronize();
                sep_sum += try Event.elapsedMs(ev0, ev1);
            }
            const rot_avg = rot_sum / @as(f64, @floatFromInt(reps));
            const sep_avg = sep_sum / @as(f64, @floatFromInt(reps));
            const rot_us = rot_avg * 30.0 * 1000.0 / @as(f64, @floatFromInt(len));
            const sep_us = sep_avg * 30.0 * 1000.0 / @as(f64, @floatFromInt(len));
            std.debug.print(
                "GDN_WY+ROT M={d:>5} COLD: fused {d:>6.3} ms/L (best {d:>6.3}, {d:>5.2} us/t) vs unfused+rotIn {d:>6.3} ms/L ({d:>5.2} us/t) -> save {d:>6.3} ms/L ({d:>4.2} us/t 30L)\n",
                .{ len, rot_avg, rot_best, rot_us, sep_avg, sep_us, sep_avg - rot_avg, sep_us - rot_us },
            );
        }

        if (len == 4096 or len == 8192) {
            const w = gdn_wy.Workspace.slice(at(d_ws), gdn_wy.sub_tokens, hk, hv);
            const stages = [_][]const u8{ "conv", "prep", "rec" };
            for (stages, 0..) |st_name, si| {
                var st_best: f64 = 1e9;
                for (0..5) |r| {
                    if (si == 0 or si == 2) try flushCache(t, &d_flush, @truncate(r +% 17));
                    try ev0.record(t.stream);
                    var off: usize = 0;
                    while (off < len) : (off += gdn_wy.sub_tokens) {
                        const sl = @min(gdn_wy.sub_tokens, len - off);
                        switch (si) {
                            0 => try gdn_wy.launchConv(&t.on, pa, w, off, sl, off + sl >= len, t.stream.handle),
                            1 => try gdn_wy.launchPrep(&t.on, pa, w, sl, t.stream.handle),
                            else => try gdn_wy.launchRec(&t.on, pa, w, off, sl, t.stream.handle),
                        }
                    }
                    try ev1.record(t.stream);
                    try ev1.synchronize();
                    st_best = @min(st_best, @as(f64, try Event.elapsedMs(ev0, ev1)));
                }
                std.debug.print("  stage M={d} {s:>5}: {d:>6.3} ms/L ({d:>4.2} us/tok 30L)\n", .{
                    len, st_name, st_best, st_best * 30.0 * 1000.0 / @as(f64, @floatFromInt(len)),
                });
            }
        }
    }
}
