//! Flash Next decode fusion tests: VREG1 WMMA + fused gate, sparse_prep_at, GDN decode step (fp32/fp16), hc_norm_bf16.
const std = @import("std");
const rig = @import("rig.zig");
const fx = @import("flashnext.zig");
const Rig = rig.Rig;
const gpa = rig.gpa;
const ptr = fx.ptr;
const DeviceBuffer = @import("../memory.zig").DeviceBuffer;

fn toF32(bits: u16, kind: c_int) f32 {
    return if (kind == 2) @bitCast(@as(u32, bits) << 16) else @floatCast(@as(f16, @bitCast(bits)));
}

fn randF32(rng: *rig.Rng, n: usize, bias: f32, scale: f32) ![]f32 {
    const out = try gpa.alloc(f32, n);
    for (out) |*x| x.* = bias + rng.unit() * scale;
    return out;
}

fn rand16(rng: *rig.Rng, n: usize, kind: c_int, scale: f32) ![]u16 {
    const out = try gpa.alloc(u16, n);
    for (out) |*x| x.* = if (kind == 2) rig.bf16Bits(rng.unit() * scale) else rig.f16Bits(rng.unit() * scale);
    return out;
}

test "vreg1 sparse attention + fused gate matches scalar + attn_gate (bf16 & f16)" {
    const t = try Rig.open(1 << 24);
    defer t.close();
    const fnx = @import("../launches/flashnext.zig");
    const heads: usize = 16;
    const kvh: usize = 2;
    const dims: usize = 256;
    const parts: usize = 16;
    const cap: usize = 512;
    const stride: usize = 512;
    const count = [_]i32{ 0, 1, 15, 16, 17, 63, 257, 400 };
    const sparse = [_]i32{ 1, 1, 0, 1, 0, 1, 0, 1 };
    const rows = count.len;
    const scale: f32 = @floatCast(1.0 / std.math.sqrt(@as(f64, @floatFromInt(dims))));
    const st = t.stream.handle;
    for ([_]c_int{ 2, 1 }) |kind| {
        var rng: rig.Rng = .{ .state = 0x7E91 + @as(u64, @intCast(kind)) };
        const hk = try rand16(&rng, kvh * cap * dims, kind, 1.5);
        defer gpa.free(hk);
        const hv = try rand16(&rng, kvh * cap * dims, kind, 1.5);
        defer gpa.free(hv);
        const hq = try randF32(&rng, rows * heads * dims, 0, 1.0);
        defer gpa.free(hq);
        const hqg = try rand16(&rng, rows * heads * 2 * dims, kind, 2.0);
        defer gpa.free(hqg);
        const hids = try gpa.alloc(i32, rows * stride);
        defer gpa.free(hids);
        for (0..rows) |r| for (0..stride) |j| {
            hids[r * stride + j] = @intCast((j * 13 + r * 7) % cap);
        };
        var bufs = [_]DeviceBuffer{
            try t.upload(hq),                          try t.upload(hk),                     try t.upload(hv),                     try t.upload(hqg),
            try t.upload(hids),                        try t.upload(&count),                 try t.upload(&sparse),                try t.alloc(rows * heads * parts * dims * 4),
            try t.alloc(rows * heads * parts * 2 * 4), try t.alloc(rows * heads * dims * 4), try t.alloc(rows * heads * dims * 2), try t.alloc(rows * heads * dims * 2),
        };
        defer for (&bufs) |*b| b.free();
        try t.on.fn_sparse_attention_scalar(ptr(?[*]const f32, bufs[0]), ptr(?*const anyopaque, bufs[1]), ptr(?*const anyopaque, bufs[2]), kind, ptr(?[*]const i32, bufs[4]), stride, ptr(?[*]const i32, bufs[5]), ptr(?[*]const i32, bufs[6]), ptr(?[*]f32, bufs[7]), ptr(?[*]f32, bufs[8]), ptr(?[*]f32, bufs[9]), @intCast(rows), heads, kvh, dims, cap, scale, parts, st);
        try t.on.tf_attn_gate(ptr(?[*]const f32, bufs[9]), ptr(?*const anyopaque, bufs[3]), ptr(?*anyopaque, bufs[10]), kind, rows, heads, dims, 1, st);
        try fnx.sparseAttentionGated(&t.on, ptr(?[*]const f32, bufs[0]), ptr(?*const anyopaque, bufs[1]), ptr(?*const anyopaque, bufs[2]), kind, ptr(?[*]const i32, bufs[4]), stride, ptr(?[*]const i32, bufs[5]), ptr(?[*]const i32, bufs[6]), ptr(?[*]f32, bufs[7]), ptr(?[*]f32, bufs[8]), ptr(?*const anyopaque, bufs[3]), ptr(?*anyopaque, bufs[11]), @intCast(rows), heads, kvh, dims, cap, scale, parts, st);
        try t.stream.synchronize();
        const ref_b = try rig.download(u16, bufs[10]);
        defer gpa.free(ref_b);
        const got_b = try rig.download(u16, bufs[11]);
        defer gpa.free(got_b);
        var worst: f32 = 0;
        for (ref_b, got_b) |a, b| {
            const fa = toF32(a, kind);
            const fb = toF32(b, kind);
            worst = @max(worst, @abs(fa - fb));
        }
        try std.testing.expect(worst <= 0.02);
    }
}

test "fused tf_fn_sparse_prep_at matches 5-launch decode prep chain bit for bit" {
    const t = try Rig.open(1 << 24);
    defer t.close();
    const fnx = @import("../launches/flashnext.zig");
    var rng: rig.Rng = .{ .state = 0x59A7E9 };
    const heads: usize = 16;
    const kvh: usize = 2;
    const iheads: usize = 4;
    const hd: usize = 256;
    const di: usize = 128;
    const cap: usize = 64;
    const raw_cap: usize = 16;
    const ratio: usize = 4;
    const rows: usize = 4;
    const kind: c_int = 2;
    const eps: f32 = 1e-6;
    const theta: f32 = 1000000.0;
    const st = t.stream.handle;
    const idx_w = (iheads + 1) * di;
    const hqg = try rand16(&rng, rows * heads * 2 * hd, kind, 1.5);
    defer gpa.free(hqg);
    const hk = try rand16(&rng, rows * kvh * hd, kind, 1.5);
    defer gpa.free(hk);
    const hv = try rand16(&rng, rows * kvh * hd, kind, 1.5);
    defer gpa.free(hv);
    const hidx = try rand16(&rng, rows * idx_w, kind, 1.5);
    defer gpa.free(hidx);
    const hraw0 = try rand16(&rng, raw_cap * di, kind, 1.5);
    defer gpa.free(hraw0);
    const hqn = try randF32(&rng, hd, 1.0, 0.25);
    defer gpa.free(hqn);
    const hkn = try randF32(&rng, hd, 1.0, 0.25);
    defer gpa.free(hkn);
    const hiqn = try randF32(&rng, di, 1.0, 0.25);
    defer gpa.free(hiqn);
    const hikn = try randF32(&rng, di, 1.0, 0.25);
    defer gpa.free(hikn);
    const z_kv = try gpa.alloc(u16, kvh * cap * hd);
    defer gpa.free(z_kv);
    @memset(z_kv, 0);
    const z_pool = try gpa.alloc(u16, (cap / ratio) * di);
    defer gpa.free(z_pool);
    @memset(z_pool, 0);
    var b = [_]DeviceBuffer{
        try t.upload(hqg),                       try t.upload(hk),                   try t.upload(hv),                    try t.upload(hidx),
        try t.upload(hqn),                       try t.upload(hkn),                  try t.upload(hiqn),                  try t.upload(hikn),
        try t.upload(&[_]i32{ 10, 11, 12, 13 }), try t.alloc(rows * heads * hd * 4), try t.alloc(rows * iheads * di * 4), try t.upload(z_kv),
        try t.upload(z_kv),                      try t.upload(hraw0),                try t.upload(z_pool),                try t.alloc(rows * heads * hd * 4),
        try t.alloc(rows * iheads * di * 4),     try t.upload(z_kv),                 try t.upload(z_kv),                  try t.upload(hraw0),
        try t.upload(z_pool),
    };
    defer for (&b) |*x| x.free();
    try t.on.tf_qk_rope(ptr(?*const anyopaque, b[0]), kind, heads * 2 * hd, 2 * hd, ptr(?[*]const f32, b[4]), eps, rows, heads, hd, 64, theta, ptr(?[*]const i32, b[8]), ptr(?[*]f32, b[9]), null, 0, st);
    try t.on.tf_qk_rope(ptr(?*const anyopaque, b[3]), kind, idx_w, di, ptr(?[*]const f32, b[6]), eps, rows, iheads, di, 64, theta, ptr(?[*]const i32, b[8]), ptr(?[*]f32, b[10]), null, 0, st);
    try t.on.tf_qk_rope(ptr(?*const anyopaque, b[1]), kind, kvh * hd, hd, ptr(?[*]const f32, b[5]), eps, rows, kvh, hd, 64, theta, ptr(?[*]const i32, b[8]), null, ptr(?*anyopaque, b[11]), cap, st);
    try t.on.tf_kv_write_at(ptr(?*const anyopaque, b[2]), ptr(?*anyopaque, b[12]), kind, rows, kvh, hd, cap, ptr(?[*]const i32, b[8]), st);
    try t.on.fn_idx_update_at(ptr(?*const anyopaque, b[3]), idx_w, iheads * di, ptr(?*anyopaque, b[13]), raw_cap, ptr(?*anyopaque, b[14]), ptr(?[*]const f32, b[7]), kind, ptr(?[*]const i32, b[8]), rows, di, ratio, 64, theta, eps, st);
    try fnx.sparsePrepAt(&t.on, ptr(?*const anyopaque, b[0]), ptr(?*const anyopaque, b[1]), ptr(?*const anyopaque, b[2]), ptr(?*const anyopaque, b[3]), ptr(?[*]const f32, b[4]), ptr(?[*]const f32, b[5]), ptr(?[*]const f32, b[6]), ptr(?[*]const f32, b[7]), ptr(?[*]const i32, b[8]), ptr(?[*]f32, b[15]), ptr(?[*]f32, b[16]), ptr(?*anyopaque, b[17]), ptr(?*anyopaque, b[18]), ptr(?*anyopaque, b[19]), ptr(?*anyopaque, b[20]), kind, rows, heads, kvh, iheads, cap, raw_cap, ratio, theta, eps, st);
    try t.stream.synchronize();
    for (0..6) |i| {
        const ref_s = try rig.download(u8, b[9 + i]);
        defer gpa.free(ref_s);
        const got_s = try rig.download(u8, b[15 + i]);
        defer gpa.free(got_s);
        try std.testing.expectEqualSlices(u8, ref_s, got_s);
    }
}

test "fused tf_gdn_decode_step_128 vh2 & vh3 (fp32 & fp16 state) matches 3-launch chain bit for bit" {
    const t = try Rig.open(1 << 24);
    defer t.close();
    const launches = @import("../launches.zig");
    var rng: rig.Rng = .{ .state = 0x6D4057E9 };
    const nkh: usize = 16;
    const d: usize = 128;
    const slots: usize = 2;
    const eps: f32 = 1e-6;
    const st = t.stream.handle;
    for ([_]usize{ 2, 3 }) |ratio| {
        const nvh: usize = nkh * ratio;
        const kw = nkh * d;
        const vw = nvh * d;
        const ch = 2 * kw + vw;
        const kind: c_int = if (ratio == 2) 2 else 1;
        const hqkv = try rand16(&rng, slots * ch, kind, 1.5);
        defer gpa.free(hqkv);
        const hcw = try randF32(&rng, ch * 4, 0, 0.5);
        defer gpa.free(hcw);
        const hqw = try randF32(&rng, d, 0.8, 0.4);
        defer gpa.free(hqw);
        const hkw = try randF32(&rng, d, 0.8, 0.4);
        defer gpa.free(hkw);
        const hga = try rand16(&rng, slots * nvh, kind, 2.0);
        defer gpa.free(hga);
        const hgb = try rand16(&rng, slots * nvh, kind, 2.0);
        defer gpa.free(hgb);
        const halog = try randF32(&rng, nvh, -1.0, 0.5);
        defer gpa.free(halog);
        const hdt = try randF32(&rng, nvh, 0, 0.5);
        defer gpa.free(hdt);
        const hnw = try randF32(&rng, d, 1.0, 0.3);
        defer gpa.free(hnw);
        const hz = try rand16(&rng, slots * vw, kind, 2.0);
        defer gpa.free(hz);
        const hcs0 = try randF32(&rng, slots * 3 * ch, 0, 0.5);
        defer gpa.free(hcs0);
        const hst32 = try randF32(&rng, slots * nvh * d * d, 0, 0.25);
        defer gpa.free(hst32);
        const hst16 = try rand16(&rng, slots * nvh * d * d, 1, 0.25);
        defer gpa.free(hst16);
        for ([_]bool{ false, true }) |f16_st| {
            var b = [_]DeviceBuffer{
                try t.upload(hqkv),                                       try t.upload(hcw),                                        try t.upload(hqw),             try t.upload(hkw),
                try t.upload(hga),                                        try t.upload(hgb),                                        try t.upload(halog),           try t.upload(hdt),
                try t.upload(hnw),                                        try t.upload(hz),                                         try t.upload(hcs0),            try t.upload(hcs0),
                if (f16_st) try t.upload(hst16) else try t.upload(hst32), if (f16_st) try t.upload(hst16) else try t.upload(hst32), try t.alloc(slots * kw * 4),   try t.alloc(slots * kw * 4),
                try t.alloc(slots * vw * 4),                              try t.alloc(slots * nvh * 4),                             try t.alloc(slots * nvh * 4),  try t.alloc(slots * vw * 4),
                try t.alloc(slots * vw * 2),                              try t.alloc(slots * vw * 2),                              try t.upload(&[_]i32{ 0, 1 }), try t.upload(&[_]i32{ 1, 1 }),
            };
            defer for (&b) |*x| x.free();
            const cs_stride: u64 = 3 * ch * 4;
            const st_stride: u64 = nvh * d * d * (if (f16_st) @as(u64, 2) else @as(u64, 4));
            var dd_r = try t.upload(&[_]u64{ 0, 0, rig.at(b[10]), rig.at(b[12]), 0, 0, rig.at(b[10]) + cs_stride, rig.at(b[12]) + st_stride });
            defer dd_r.free();
            var dd_f = try t.upload(&[_]u64{ 0, 0, rig.at(b[11]), rig.at(b[13]), 0, 0, rig.at(b[11]) + cs_stride, rig.at(b[13]) + st_stride });
            defer dd_f.free();
            var dp_r = try t.upload(&[_]u64{ rig.at(dd_r), rig.at(dd_r) + 32 });
            defer dp_r.free();
            var dp_f = try t.upload(&[_]u64{ rig.at(dd_f), rig.at(dd_f) + 32 });
            defer dp_f.free();
            const pr: launches.PlanRef = .{ .args = .{ .first = rig.at(b[22]), .count = rig.at(b[23]), .desc = rig.at(dp_r) }, .rows = slots, .slots = slots };
            const pf: launches.PlanRef = .{ .args = .{ .first = rig.at(b[22]), .count = rig.at(b[23]), .desc = rig.at(dp_f) }, .rows = slots, .slots = slots };

            for ([_]bool{ false, true }) |sig| {
                try t.on.tf_conv_split(.{
                    .x = rig.at(b[0]),
                    .kind = kind,
                    .weight = rig.at(b[1]),
                    .state = 0,
                    .qn = rig.at(b[14]),
                    .kn = rig.at(b[15]),
                    .v = rig.at(b[16]),
                    .channels = @intCast(ch),
                    .kernel = 4,
                    .rows = @intCast(slots),
                    .kw = @intCast(kw),
                    .vw = @intCast(vw),
                    .qw = rig.at(b[2]),
                    .kw_w = rig.at(b[3]),
                    .eps = eps,
                    .norm = 128,
                    .ga = rig.at(b[4]),
                    .gb = rig.at(b[5]),
                    .a_log = rig.at(b[6]),
                    .dt_bias = rig.at(b[7]),
                    .gate = rig.at(b[17]),
                    .beta = rig.at(b[18]),
                    .gcount = @intCast(slots * nvh),
                    .heads = @intCast(nvh),
                    .plan = pr.args,
                    .layer = 0,
                    .slots = @intCast(slots),
                }, st);
                if (f16_st)
                    try launches.gdn_f16.planGatedDeltaSingle(&t.on, rig.at(b[14]), rig.at(b[15]), rig.at(b[16]), rig.at(b[17]), rig.at(b[18]), rig.at(b[19]), pr, 0, nkh, nvh, d, st)
                else
                    try t.on.planGatedDeltaSingle(rig.at(b[14]), rig.at(b[15]), rig.at(b[16]), rig.at(b[17]), rig.at(b[18]), rig.at(b[19]), pr, 0, nkh, nvh, d, st);
                try t.on.tf_gnorm_out(ptr(?[*]const f32, b[19]), ptr(?[*]const f32, b[8]), ptr(?*const anyopaque, b[9]), ptr(?*anyopaque, b[20]), kind, @intCast(slots * nvh), d, eps, if (sig) 1 else 0, st);
                try launches.gdn_f16.planGatedDeltaDecodeStep(&t.on, f16_st, rig.at(b[0]), rig.at(b[1]), rig.at(b[2]), rig.at(b[3]), eps, rig.at(b[4]), rig.at(b[5]), rig.at(b[6]), rig.at(b[7]), rig.at(b[8]), rig.at(b[9]), rig.at(b[21]), kind, eps, sig, pf, 0, nkh, nvh, st);
                try t.stream.synchronize();
                for ([_][2]DeviceBuffer{ .{ b[20], b[21] }, .{ b[10], b[11] }, .{ b[12], b[13] } }) |pair| {
                    const a_s = try rig.download(u8, pair[0]);
                    defer gpa.free(a_s);
                    const b_s = try rig.download(u8, pair[1]);
                    defer gpa.free(b_s);
                    try std.testing.expectEqualSlices(u8, a_s, b_s);
                }
            }
        }
    }
}

test "vreg1 rescale (>14 and ~10 score jumps) + t.off gated merge 0-ULP parity" {
    const t = try Rig.open(1 << 23);
    defer t.close();
    const fnx = @import("../launches/flashnext.zig");
    var rng: rig.Rng = .{ .state = 0x7E915CA1 };
    const heads: usize = 16;
    const kvh: usize = 2;
    const dims: usize = 256;
    const parts: usize = 4;
    const cap: usize = 64;
    const rows: usize = 2;
    const kind: c_int = 2;
    const scale: f32 = @floatCast(1.0 / std.math.sqrt(@as(f64, @floatFromInt(dims))));
    const st = t.stream.handle;
    const hq = try randF32(&rng, rows * heads * dims, 0, 0.25);
    defer gpa.free(hq);
    const hk = try rand16(&rng, kvh * cap * dims, kind, 0.25);
    defer gpa.free(hk);
    const hv = try rand16(&rng, kvh * cap * dims, kind, 1.0);
    defer gpa.free(hv);
    const hqg = try rand16(&rng, rows * heads * 2 * dims, kind, 2.0);
    defer gpa.free(hqg);
    // Row 0: moderate (~10, below kGrow=14) jump on tile 2; row 1: >14 jump on tile 2 forcing VREG1 rescale.
    for (0..heads) |h| for (0..dims) |d| {
        hq[(0 * heads + h) * dims + d] = 0.65;
        hq[(1 * heads + h) * dims + d] = 1.15;
    };
    for (0..kvh) |g| for (0..dims) |d| {
        hk[(g * cap + 35) * dims + d] = rig.bf16Bits(1.0);
    };
    var b = [_]DeviceBuffer{
        try t.upload(hq),                     try t.upload(hk),                             try t.upload(hv),                          try t.upload(hqg),
        try t.upload(&[_]i32{ 48, 48 }),      try t.alloc(rows * heads * parts * dims * 4), try t.alloc(rows * heads * parts * 2 * 4), try t.alloc(rows * heads * dims * 4),
        try t.alloc(rows * heads * dims * 2), try t.alloc(rows * heads * dims * 2),         try t.alloc(rows * heads * dims * 2),
    };
    defer for (&b) |*x| x.free();
    try t.on.fn_sparse_attention_scalar(ptr(?[*]const f32, b[0]), ptr(?*const anyopaque, b[1]), ptr(?*const anyopaque, b[2]), kind, null, cap, ptr(?[*]const i32, b[4]), null, ptr(?[*]f32, b[5]), ptr(?[*]f32, b[6]), ptr(?[*]f32, b[7]), rows, heads, kvh, dims, cap, scale, parts, st);
    try t.on.tf_attn_gate(ptr(?[*]const f32, b[7]), ptr(?*const anyopaque, b[3]), ptr(?*anyopaque, b[8]), kind, rows, heads, dims, 1, st);
    try fnx.sparseAttentionGated(&t.off, ptr(?[*]const f32, b[0]), ptr(?*const anyopaque, b[1]), ptr(?*const anyopaque, b[2]), kind, null, cap, ptr(?[*]const i32, b[4]), null, ptr(?[*]f32, b[5]), ptr(?[*]f32, b[6]), ptr(?*const anyopaque, b[3]), ptr(?*anyopaque, b[9]), rows, heads, kvh, dims, cap, scale, parts, st);
    try fnx.sparseAttentionGated(&t.on, ptr(?[*]const f32, b[0]), ptr(?*const anyopaque, b[1]), ptr(?*const anyopaque, b[2]), kind, null, cap, ptr(?[*]const i32, b[4]), null, ptr(?[*]f32, b[5]), ptr(?[*]f32, b[6]), ptr(?*const anyopaque, b[3]), ptr(?*anyopaque, b[10]), rows, heads, kvh, dims, cap, scale, parts, st);
    try t.stream.synchronize();
    const ref_u8 = try rig.download(u8, b[8]);
    defer gpa.free(ref_u8);
    const off_u8 = try rig.download(u8, b[9]);
    defer gpa.free(off_u8);
    try std.testing.expectEqualSlices(u8, ref_u8, off_u8);
    const ref16 = try rig.download(u16, b[8]);
    defer gpa.free(ref16);
    const on16 = try rig.download(u16, b[10]);
    defer gpa.free(on16);
    var worst: f32 = 0;
    for (ref16, on16) |x, y| worst = @max(worst, @abs(toF32(x, 2) - toF32(y, 2)));
    try std.testing.expect(worst <= 0.02);
}

test "tf_fn_hc_norm_bf16 matches tf_fn_hc_norm (in-place h==h_out and branch==null)" {
    const t = try Rig.open(1 << 22);
    defer t.close();
    var rng: rig.Rng = .{ .state = 0xBC1094 };
    const rows: usize = 3;
    const streams: usize = 4;
    const dims: usize = 2048;
    const st = t.stream.handle;
    const hh = try rand16(&rng, rows * streams * dims, 2, 1.5);
    defer gpa.free(hh);
    const hbr = try rand16(&rng, rows * dims, 2, 1.5);
    defer gpa.free(hbr);
    const hinj = try rand16(&rng, rows * streams, 2, 1.0);
    defer gpa.free(hinj);
    const hsc = try randF32(&rng, streams * dims, 1.0, 0.3);
    defer gpa.free(hsc);
    for ([_]bool{ false, true }) |with_branch| {
        var b = [_]DeviceBuffer{
            try t.upload(hh),                       try t.upload(hh),                       try t.upload(hbr), try t.upload(hinj), try t.upload(hsc),
            try t.alloc(rows * streams * dims * 2), try t.alloc(rows * streams * dims * 2),
        };
        defer for (&b) |*x| x.free();
        const br_p: ?*const anyopaque = if (with_branch) ptr(?*const anyopaque, b[2]) else null;
        const inj_p: ?*const anyopaque = if (with_branch) ptr(?*const anyopaque, b[3]) else null;
        try t.off.fn_hc_norm(ptr(?*const anyopaque, b[0]), br_p, inj_p, ptr(?*anyopaque, b[0]), ptr(?*anyopaque, b[5]), ptr(?[*]const f32, b[4]), 2, rows, streams, dims, 1e-6, st);
        try t.on.fn_hc_norm(ptr(?*const anyopaque, b[1]), br_p, inj_p, ptr(?*anyopaque, b[1]), ptr(?*anyopaque, b[6]), ptr(?[*]const f32, b[4]), 2, rows, streams, dims, 1e-6, st);
        try t.stream.synchronize();
        for ([_][2]DeviceBuffer{ .{ b[0], b[1] }, .{ b[5], b[6] } }) |pair| {
            const ra = try rig.download(u16, pair[0]);
            defer gpa.free(ra);
            const rb = try rig.download(u16, pair[1]);
            defer gpa.free(rb);
            var worst: f32 = 0;
            for (ra, rb) |x, y| worst = @max(worst, @abs(toF32(x, 2) - toF32(y, 2)));
            try std.testing.expect(worst <= 1e-3);
        }
    }
}

test "1-launch vreg1_gate (n=0,64,128,320; sparse=0,1; M=1 vs M=4 bit-exact; flags=0)" {
    const t = try Rig.open(1 << 24);
    defer t.close();
    const fnx = @import("../launches/flashnext.zig");
    const exl3 = @import("../launches/exl3.zig");
    var rng: rig.Rng = .{ .state = 0x5A1C0DE1 };
    const heads: usize = 16;
    const kvh: usize = 2;
    const dims: usize = 256;
    const cap: usize = 384;
    const rows: usize = 4;
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(dims)));
    const st = t.stream.handle;
    const hq = try randF32(&rng, rows * heads * dims, 0, 0.7);
    defer gpa.free(hq);
    for ([_]c_int{ 1, 2 }) |kind| {
        const hk = try rand16(&rng, kvh * cap * dims, kind, 0.7);
        defer gpa.free(hk);
        const hv = try rand16(&rng, kvh * cap * dims, kind, 0.7);
        defer gpa.free(hv);
        const hqg = try rand16(&rng, rows * heads * 2 * dims, kind, 1.2);
        defer gpa.free(hqg);
        const hids = try gpa.alloc(i32, rows * cap);
        defer gpa.free(hids);
        for (0..rows) |r| for (0..cap) |j| {
            hids[r * cap + j] = @intCast((j * 13 + r * 7) % cap);
        };
        const counts = [_]i32{ 0, 64, 128, 320 };
        const sparses = [_]i32{ 0, 1, 0, 1 };
        const parts: c_int = 16;
        var b = [_]DeviceBuffer{
            try t.upload(hq),                                                try t.upload(hk),
            try t.upload(hv),                                                try t.upload(hqg),
            try t.upload(hids),                                              try t.upload(&counts),
            try t.upload(&sparses),                                          try t.alloc(rows * heads * @as(usize, @intCast(parts)) * dims * 4),
            try t.alloc(rows * heads * @as(usize, @intCast(parts)) * 2 * 4), try t.alloc(rows * heads * dims * 4),
            try t.alloc(rows * heads * dims * 2),                            try t.alloc(rows * heads * dims * 2),
            try t.alloc(heads * dims * 2),
        };
        defer for (&b) |*x| x.free();
        try t.on.fn_sparse_attention_scalar(ptr(?[*]const f32, b[0]), ptr(?*const anyopaque, b[1]), ptr(?*const anyopaque, b[2]), kind, ptr(?[*]const i32, b[4]), cap, ptr(?[*]const i32, b[5]), ptr(?[*]const i32, b[6]), ptr(?[*]f32, b[7]), ptr(?[*]f32, b[8]), ptr(?[*]f32, b[9]), rows, heads, kvh, dims, cap, scale, parts, st);
        try t.on.tf_attn_gate(ptr(?[*]const f32, b[9]), ptr(?*const anyopaque, b[3]), ptr(?*anyopaque, b[10]), kind, rows, heads, dims, 1, st);
        try fnx.sparseAttentionGated(&t.on, ptr(?[*]const f32, b[0]), ptr(?*const anyopaque, b[1]), ptr(?*const anyopaque, b[2]), kind, ptr(?[*]const i32, b[4]), cap, ptr(?[*]const i32, b[5]), ptr(?[*]const i32, b[6]), ptr(?[*]f32, b[7]), ptr(?[*]f32, b[8]), ptr(?*const anyopaque, b[3]), ptr(?*anyopaque, b[11]), rows, heads, kvh, dims, cap, scale, parts, st);
        const r3_q: ?[*]const f32 = @ptrFromInt(rig.at(b[0]) + 3 * heads * dims * 4);
        const r3_ids: ?[*]const i32 = @ptrFromInt(rig.at(b[4]) + 3 * cap * 4);
        const r3_cnt: ?[*]const i32 = @ptrFromInt(rig.at(b[5]) + 3 * 4);
        const r3_sp: ?[*]const i32 = @ptrFromInt(rig.at(b[6]) + 3 * 4);
        const r3_qg: ?*const anyopaque = @ptrFromInt(rig.at(b[3]) + 3 * heads * 2 * dims * 2);
        try fnx.sparseAttentionGated(&t.on, r3_q, ptr(?*const anyopaque, b[1]), ptr(?*const anyopaque, b[2]), kind, r3_ids, cap, r3_cnt, r3_sp, ptr(?[*]f32, b[7]), ptr(?[*]f32, b[8]), r3_qg, ptr(?*anyopaque, b[12]), 1, heads, kvh, dims, cap, scale, parts, st);
        try t.stream.synchronize();
        const ref16 = try rig.download(u16, b[10]);
        defer gpa.free(ref16);
        const got16 = try rig.download(u16, b[11]);
        defer gpa.free(got16);
        const m1_16 = try rig.download(u16, b[12]);
        defer gpa.free(m1_16);
        var worst: f32 = 0;
        for (ref16, got16) |x, y| worst = @max(worst, @abs(toF32(x, kind) - toF32(y, kind)));
        try std.testing.expect(worst <= 0.02);
        try std.testing.expectEqualSlices(u16, got16[3 * heads * dims .. 4 * heads * dims], m1_16);
        if (t.on.exl3.flags != 0) {
            const flg = try gpa.alloc(u32, exl3.Fns.flags_cap);
            defer gpa.free(flg);
            try std.testing.expectEqual(@as(c_int, 0), t.r.api.hipMemcpyDtoH(@ptrCast(flg.ptr), @ptrFromInt(t.on.exl3.flags), flg.len * @sizeOf(u32)));
            for (flg) |v| try std.testing.expectEqual(@as(u32, 0), v);
        }
    }
}
