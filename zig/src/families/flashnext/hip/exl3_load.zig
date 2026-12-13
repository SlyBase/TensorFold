//! An EXL3 checkpoint of Flash Next onto one HIP device: trellis matrices as stored, fp16 linears, float tensors.
const std = @import("std");
const hip = @import("hip");
const core = @import("core");
const config = @import("../config.zig");
const tensors = @import("tensors.zig");
const model = @import("model.zig");
const weights = @import("load.zig");

const quant = core.quant;
const Tensor = core.checkpoint.Tensor;
const Projection = model.Projection;
const Allocator = std.mem.Allocator;
const Set = hip.moe_exl3.Set;
const stems = tensors.transformers;

/// One stored trellis matrix (n, k): its words, suh and svh as the checkpoint holds them, its width, and mul24 flag.
const Stored = struct { trellis: Tensor, suh: Tensor, svh: Tensor, halves: u8, n: usize, k: usize, mul24: bool };

fn flat(bytes: []const u8) Tensor {
    var shape: [core.safetensors.max_rank]usize = @splat(1);
    shape[0] = bytes.len;
    return .{ .dtype = .u8, .rank = 1, .shape = shape, .bytes = bytes };
}

const Loader = struct {
    a: Allocator,
    ck: *core.checkpoint.Checkpoint,
    up: hip.Upload,
    /// The checkpoint stores centred norms as gamma (true) or as gamma - 1 (false).
    around_one: bool,
    /// Quantize HC weights at load: `.off`, `.on` (per-128 sym int8), or `.q6` (per-32 affine 6-bit).
    hc_mode: hip.policy.HcI8,
    /// Pack GFX12 BF16 WMMA HC int8 weights into coalesced fragment order in-place (0 extra VRAM).
    pack_w12: bool,
    fn named(l: *const Loader, stem: []const u8, name: []const u8) ![]const u8 {
        return std.fmt.allocPrint(l.a, "{s}.{s}", .{ stem, name });
    }
    fn weight(l: *const Loader, stem: []const u8, name: []const u8) ![]const u8 {
        return std.fmt.allocPrint(l.a, "{s}.{s}.weight", .{ stem, name });
    }
    fn put(l: *const Loader, t: Tensor) !u64 {
        return (try l.up.uploader().tensor(t)).ptr;
    }
    /// The matrix `stem`: mul1 (0x83DCD12D) or EXL3-INT8 mul24 (0x00DCD12D) codebook, whole-bit tiles, no bias.
    fn stored(l: *const Loader, stem: []const u8) !Stored {
        const mul1 = try l.named(stem, "mul1");
        if (!l.ck.has(mul1)) {
            std.log.err("{s}: EXL3 on HIP reads the mul1/mul24 codebook alone", .{stem});
            return error.UnsupportedExl3Codebook;
        }
        const m_t = try l.ck.get(mul1);
        if (m_t.bytes.len != 4) return error.UnsupportedExl3Codebook;
        const m_val = std.mem.readInt(u32, m_t.bytes[0..4], .little);
        const mul24 = switch (m_val) {
            core.exl3_format.Mul1Mul => false,
            core.exl3_format.Mul24Mul => true,
            else => {
                std.log.err("{s}: unsupported EXL3 mul1 marker 0x{x:0>8}", .{ stem, m_val });
                return error.UnsupportedExl3Codebook;
            },
        };
        if (l.ck.has(try l.named(stem, "bias"))) return error.UnsupportedExl3Bias;
        const tr = try l.ck.get(try l.named(stem, "trellis"));
        if (tr.dtype != .i16 or tr.rank != 3) return error.UnexpectedExl3Tensor;
        const halves = quant.exl3.halvesOf(tr.shape[2]) orelse return error.UnsupportedExl3Width;
        if (hip.launches.exl3.widthIndex(halves) == null) return error.UnsupportedExl3Width;
        if (mul24 and halves != 8 and halves != 12) return error.UnsupportedExl3Width;
        const k = tr.shape[0] * 16;
        const n = tr.shape[1] * 16;
        if (!hip.launches.exl3.fits(1, k, n)) return error.UnexpectedExl3Tensor;
        const suh = try l.ck.get(try l.named(stem, "suh"));
        const svh = try l.ck.get(try l.named(stem, "svh"));
        if (suh.dtype != .f16 or suh.numel() != k or svh.dtype != .f16 or svh.numel() != n) return error.UnexpectedExl3Tensor;
        return .{ .trellis = tr, .suh = suh, .svh = svh, .halves = halves, .n = n, .k = k, .mul24 = mul24 };
    }
    fn exl3Mode(l: *const Loader, stem: []const u8, pack: bool) !Projection {
        const m = try l.stored(stem);
        const pk = try @import("exl3_load_pack.zig").packBytes(l.a, m.trellis.bytes, m.k, m.n, m.halves, pack and (m.mul24 or m.halves == 12 or m.halves == 16));
        return .{ .n = @intCast(m.n), .k = @intCast(m.k), .exl3 = .{ .trellis = try l.put(flat(pk.data)), .suh = try l.put(m.suh), .svh = try l.put(m.svh), .halves = m.halves, .mul24 = m.mul24, .packed_nb = pk.packed_nb } };
    }
    fn exl3(l: *const Loader, stem: []const u8) !Projection {
        return l.exl3Mode(stem, true);
    }
    /// Routed stack [0..count) + shared expert [count] sharing combined suh/svh + per-expert pointer/width tables.
    fn stackWithShared(l: *const Loader, layer_stem: []const u8, which: []const u8, shared_name: []const u8, count: usize) !struct {
        routed: Projection,
        shared: Projection,
        tp: u64,
        k2: u64,
        suh: u64,
        svh: u64,
    } {
        var buf: [256]u8 = undefined;
        const first = try l.stored(try tensors.expert(&buf, layer_stem, 0, which));
        const sh = try l.stored(try l.named(layer_stem, shared_name));
        if (sh.k != first.k or sh.n != first.n) return error.UnexpectedExl3Tensor;
        const tw = first.trellis.bytes.len;
        const e_tot = count + 1;
        const pack_r = first.mul24 and quant.exl3.canPackMul24Nb(first.k, first.n, first.halves);
        const words = try l.a.alignedAlloc(u8, .@"4", count * tw);
        const suh = try l.a.alloc(u8, e_tot * first.k * 2);
        const svh = try l.a.alloc(u8, e_tot * first.n * 2);
        for (0..count) |e| {
            const m = if (e == 0) first else try l.stored(try tensors.expert(&buf, layer_stem, e, which));
            if (m.halves != first.halves or m.k != first.k or m.n != first.n or m.mul24 != first.mul24) return error.UnevenExl3Experts;
            @import("exl3_load_pack.zig").copyExpert(words[e * tw ..][0..tw], m.trellis.bytes, first.k, first.n, first.halves, pack_r);
            @memcpy(suh[e * first.k * 2 ..][0 .. first.k * 2], m.suh.bytes);
            @memcpy(svh[e * first.n * 2 ..][0 .. first.n * 2], m.svh.bytes);
        }
        @memcpy(suh[count * first.k * 2 ..][0 .. first.k * 2], sh.suh.bytes);
        @memcpy(svh[count * first.n * 2 ..][0 .. first.n * 2], sh.svh.bytes);
        const routed_words = try l.put(flat(words));
        const sh_pk = try @import("exl3_load_pack.zig").packBytes(l.a, sh.trellis.bytes, sh.k, sh.n, sh.halves, sh.mul24);
        const shared_words = try l.put(flat(sh_pk.data));
        const suh_dev = try l.put(flat(suh));
        const svh_dev = try l.put(flat(svh));
        const tps = try l.a.alloc(u64, e_tot);
        const k2s = try l.a.alloc(i32, e_tot);
        for (0..count) |e| {
            tps[e] = routed_words + e * tw;
            k2s[e] = first.halves;
        }
        tps[count] = shared_words;
        k2s[count] = sh.halves;
        return .{
            .routed = .{ .n = @intCast(first.n), .k = @intCast(first.k), .exl3 = .{
                .trellis = routed_words,
                .suh = suh_dev,
                .svh = svh_dev,
                .halves = first.halves,
                .experts = @intCast(count),
                .mul24 = first.mul24,
                .packed_nb = pack_r,
            } },
            .shared = .{ .n = @intCast(sh.n), .k = @intCast(sh.k), .exl3 = .{
                .trellis = shared_words,
                .suh = suh_dev + count * first.k * 2,
                .svh = svh_dev + count * first.n * 2,
                .halves = sh.halves,
                .experts = 1,
                .mul24 = sh.mul24,
                .packed_nb = sh_pk.packed_nb,
            } },
            .tp = try l.put(flat(std.mem.sliceAsBytes(tps))),
            .k2 = try l.put(flat(std.mem.sliceAsBytes(k2s))),
            .suh = suh_dev,
            .svh = svh_dev,
        };
    }
    /// Exact IEEE-754 round-to-nearest-even to [-127, 127], matching HIP `__float2int_rn`.
    fn rneI8(x: f32) i8 {
        const c = std.math.clamp(x, -127.0, 127.0);
        const magic: f32 = 8388608.0;
        const r = if (c >= 0.0) (c + magic) - magic else (c - magic) + magic;
        return @intFromFloat(r);
    }
    const PackMode = enum { row_major, w12_down, w12_up, w12_col };
    /// Quantizes row-major fp16 [rows, K] into per-128-block symmetric INT8 [-127..127] + FP32 scales on the device.
    fn quantF16I8(l: *const Loader, t: Tensor, pack: PackMode) !struct { q: u64, sc: u64 } {
        const rows = t.shape[0];
        const k = t.shape[1];
        if (k == 0 or k % 128 != 0) return .{ .q = 0, .sc = 0 };
        const n_kb = k / 128;
        const q_buf = try l.a.alloc(u8, rows * k);
        const sc_buf = try l.a.alloc(f32, rows * n_kb);
        for (0..rows) |r| {
            for (0..n_kb) |kb| {
                const base = r * k + kb * 128;
                var vals: [128]f32 = undefined;
                var am: f32 = 0.0;
                for (0..128) |j| {
                    const bits = std.mem.readInt(u16, t.bytes[(base + j) * 2 ..][0..2], .little);
                    const v: f32 = @floatCast(@as(f16, @bitCast(bits)));
                    vals[j] = v;
                    am = @max(am, @abs(v));
                }
                sc_buf[r * n_kb + kb] = if (am > 0.0) am * (1.0 / 127.0) else 0.0;
                const inv: f32 = if (am > 0.0) 127.0 / am else 0.0;
                for (0..128) |j| q_buf[base + j] = @bitCast(rneI8(vals[j] * inv));
            }
        }
        const up_q = switch (pack) {
            .row_major => q_buf,
            .w12_down => blk: {
                const dst = try l.a.alloc(u8, q_buf.len);
                hip.exl3.hc_plain.packDownW12(q_buf, dst, rows);
                break :blk dst;
            },
            .w12_up, .w12_col => blk: {
                const dst = try l.a.alloc(u8, q_buf.len);
                if (pack == .w12_up) hip.exl3.hc_plain.packUpW12(q_buf, dst) else hip.exl3.hc_plain.packColW12(q_buf, dst, rows, k);
                break :blk dst;
            },
        };
        return .{ .q = try l.put(flat(up_q)), .sc = try l.put(flat(std.mem.sliceAsBytes(sc_buf))) };
    }

    fn rneU6(x: f32) u8 {
        const c = std.math.clamp(x, 0.0, 63.0);
        const magic: f32 = 8388608.0;
        const r = (c + magic) - magic;
        return @intFromFloat(r);
    }

    /// Quantizes row-major fp16 [rows, K] into per-32 affine 6-bit (lo4 + hi2 + half2 scale/min) on the device.
    fn quantF16Q6(l: *const Loader, t: Tensor) !struct { lo: u64, hi: u64, sc: u64 } {
        const rows = t.shape[0];
        const k = t.shape[1];
        if (k == 0 or k % 128 != 0) return .{ .lo = 0, .hi = 0, .sc = 0 };
        const n_g = k / 32;
        const lo_buf = try l.a.alloc(u8, rows * (k / 2));
        const hi_buf = try l.a.alloc(u8, rows * (k / 4));
        const sc_buf = try l.a.alloc([2]u16, rows * n_g);
        for (0..rows) |r| {
            for (0..n_g) |g| {
                const base = r * k + g * 32;
                var vals: [32]f32 = undefined;
                var mn: f32 = std.math.inf(f32);
                var mx: f32 = -std.math.inf(f32);
                for (0..32) |j| {
                    const bits = std.mem.readInt(u16, t.bytes[(base + j) * 2 ..][0..2], .little);
                    const v: f32 = @floatCast(@as(f16, @bitCast(bits)));
                    vals[j] = v;
                    mn = @min(mn, v);
                    mx = @max(mx, v);
                }
                const span = mx - mn;
                const sc_h: f16 = @floatCast(if (span > 0.0) span * (1.0 / 63.0) else 0.0);
                const mn_h: f16 = @floatCast(mn);
                sc_buf[r * n_g + g] = .{ @bitCast(sc_h), @bitCast(mn_h) };
                const sc_f: f32 = @floatCast(sc_h);
                const mn_f: f32 = @floatCast(mn_h);
                const inv: f32 = if (sc_f > 0.0) 1.0 / sc_f else 0.0;
                for (0..2) |half| {
                    const hb = base + half * 16;
                    var w0: u32 = 0;
                    var w1: u32 = 0;
                    var hiw: u32 = 0;
                    for (0..8) |j| {
                        const q0 = rneU6((vals[half * 16 + j] - mn_f) * inv);
                        w0 |= @as(u32, q0 & 0xf) << @intCast(4 * j);
                        hiw |= @as(u32, (q0 >> 4) & 0x3) << @intCast(2 * j);
                        const q1 = rneU6((vals[half * 16 + 8 + j] - mn_f) * inv);
                        w1 |= @as(u32, q1 & 0xf) << @intCast(4 * j);
                        hiw |= @as(u32, (q1 >> 4) & 0x3) << @intCast(2 * (8 + j));
                    }
                    std.mem.writeInt(u32, lo_buf[(hb / 2)..][0..4], w0, .little);
                    std.mem.writeInt(u32, lo_buf[(hb / 2) + 4 ..][0..4], w1, .little);
                    std.mem.writeInt(u32, hi_buf[(hb / 4)..][0..4], hiw, .little);
                }
            }
        }
        return .{
            .lo = try l.put(flat(lo_buf)),
            .hi = try l.put(flat(hi_buf)),
            .sc = try l.put(flat(std.mem.sliceAsBytes(sc_buf))),
        };
    }

    /// Dequantizes an Int8W32 tensor (I8 [rows, K] + F16 [rows, K/32] scales) to F16 [rows, K].
    fn dequantInt8W32F16(l: *const Loader, stem: []const u8) !Tensor {
        const qs = try l.ck.get(try l.named(stem, "int8_w32"));
        const sc = try l.ck.get(try l.named(stem, "int8_w32_scales"));
        if (qs.dtype != .i8 or qs.rank != 2 or sc.dtype != .f16 or sc.rank != 2) return error.UnexpectedExl3Tensor;
        const rows = qs.shape[0];
        const k = qs.shape[1];
        if (k == 0 or k % 32 != 0 or sc.shape[0] != rows or sc.shape[1] != k / 32) return error.UnexpectedExl3Tensor;
        const out_u16 = try l.a.alloc(u16, rows * k);
        const n_blk = rows * (k / 32);
        for (0..n_blk) |b| {
            const sb = std.mem.readInt(u16, sc.bytes[b * 2 ..][0..2], .little);
            const sf: f32 = @floatCast(@as(f16, @bitCast(sb)));
            const base = b * 32;
            for (0..32) |j| {
                const q: i8 = @bitCast(qs.bytes[base + j]);
                const h: f16 = @floatCast(@as(f32, @floatFromInt(q)) * sf);
                out_u16[base + j] = @bitCast(h);
            }
        }
        var shape: [core.safetensors.max_rank]usize = @splat(1);
        shape[0] = rows;
        shape[1] = k;
        return .{ .dtype = .f16, .rank = 2, .shape = shape, .bytes = std.mem.sliceAsBytes(out_u16) };
    }

    /// An fp16 matrix (n, k) as stored (or Int8W32 dequantized to fp16), with `under`'s rows stacked below when given.
    fn plainTensor(l: *const Loader, name: []const u8, under: ?[]const u8) !Tensor {
        const w = if (l.ck.has(name)) blk: {
            const t = try l.ck.get(name);
            if (t.dtype != .f16 or t.rank != 2) return error.UnexpectedExl3Tensor;
            break :blk t;
        } else if (std.mem.endsWith(u8, name, ".weight"))
            try l.dequantInt8W32F16(name[0 .. name.len - ".weight".len])
        else
            return error.UnexpectedExl3Tensor;
        var t = w;
        if (under) |u| {
            const v = try l.ck.get(u);
            if (v.dtype != .f16 or v.rank != 2 or v.shape[1] != w.shape[1]) return error.UnexpectedExl3Tensor;
            const bytes = try l.a.alloc(u8, w.bytes.len + v.bytes.len);
            @memcpy(bytes[0..w.bytes.len], w.bytes);
            @memcpy(bytes[w.bytes.len..], v.bytes);
            t.shape[0] += v.shape[0];
            t.bytes = bytes;
        }
        return t;
    }

    fn plain(l: *const Loader, name: []const u8, under: ?[]const u8) !Projection {
        const t = try l.plainTensor(name, under);
        const handle: quant.Handle = .{ .dense = .{ .weight = try l.put(t), .dtype = .f16 } };
        return .{ .n = @intCast(t.shape[0]), .k = @intCast(t.shape[1]), .handle = handle };
    }

    /// A float tensor widened to fp32 values.
    fn floats(l: *const Loader, name: []const u8) ![]f32 {
        const t = try quant.convert.float32(l.a, try l.ck.get(name));
        const v = try l.a.alloc(f32, t.bytes.len / 4);
        @memcpy(std.mem.sliceAsBytes(v), t.bytes);
        return v;
    }

    /// A float tensor on the device as fp32 (a conv's taps, A_log, dt_bias, the gated norm's weight).
    fn vector(l: *const Loader, name: []const u8) !u64 {
        return l.put(flat(std.mem.sliceAsBytes(try l.floats(name))));
    }

    /// A centred RMSNorm's fp32 scale from its stored value (tensors.centred).
    fn scale(l: *const Loader, name: []const u8) !u64 {
        const v = try l.floats(name);
        for (v) |*x| x.* = tensors.centred(x.*, l.around_one);
        return l.put(flat(std.mem.sliceAsBytes(v)));
    }

    fn hc(l: *const Loader, base: []const u8, inject: bool) !model.Hc {
        const t = tensors.hc;
        const dn_t = try l.plainTensor(try l.weight(base, t.down), if (inject) try l.weight(base, t.inject) else null);
        const up_t = try l.plainTensor(try l.weight(base, t.up), null);
        const qi8: model.HcI8 = switch (l.hc_mode) {
            .off => .{},
            .on => blk: {
                const w12 = l.pack_w12 and (dn_t.shape[0] == 256 or dn_t.shape[0] == 260) and
                    dn_t.shape[1] == 8192 and up_t.shape[0] == 8192 and up_t.shape[1] == 256;
                const dn_q = try l.quantF16I8(dn_t, if (w12) .w12_down else .row_major);
                const up_q = try l.quantF16I8(up_t, if (w12) .w12_up else .row_major);
                break :blk .{
                    .down_q = dn_q.q,
                    .down_sc = dn_q.sc,
                    .up_q = up_q.q,
                    .up_sc = up_q.sc,
                    .w12_packed = w12,
                };
            },
            .q6 => blk: {
                const dn_q = try l.quantF16Q6(dn_t);
                const up_q = try l.quantF16Q6(up_t);
                break :blk .{ .down_q = dn_q.lo, .down_hi = dn_q.hi, .down_sc = dn_q.sc, .up_q = up_q.lo, .up_hi = up_q.hi, .up_sc = up_q.sc };
            },
        };
        return .{
            .scale = try l.scale(try l.named(base, t.norm)),
            .down = .{ .n = @intCast(dn_t.shape[0]), .k = @intCast(dn_t.shape[1]), .handle = .{ .dense = .{ .weight = try l.put(dn_t), .dtype = .f16 } } },
            .up = .{ .n = @intCast(up_t.shape[0]), .k = @intCast(up_t.shape[1]), .handle = .{ .dense = .{ .weight = try l.put(up_t), .dtype = .f16 } } },
            .i8 = qi8,
        };
    }

    fn linear(l: *const Loader, base: []const u8) !model.Linear {
        const t = tensors.linear;
        return .{
            .qkv = try l.exl3(try l.named(base, t.qkv)),
            .z = try l.exl3(try l.named(base, t.z)),
            .a = try l.plain(try l.weight(base, t.a), null),
            .b = try l.plain(try l.weight(base, t.b), null),
            .out = try l.exl3(try l.named(base, t.out)),
            // [C, 1, taps] as stored: the same bytes as the device's (channels, taps)
            .conv = try l.vector(try l.named(base, t.conv)),
            .a_log = try l.vector(try l.named(base, t.a_log)),
            .dt_bias = try l.vector(try l.named(base, t.dt_bias)),
            .norm = try l.vector(try l.named(base, t.norm)),
        };
    }

    fn sparse(l: *const Loader, base: []const u8) !model.Sparse {
        const t = tensors.sparse;
        return .{
            .q = try l.exl3(try l.named(base, t.q)),
            .k = try l.exl3(try l.named(base, t.k)),
            .v = try l.exl3(try l.named(base, t.v)),
            .o = try l.exl3(try l.named(base, t.o)),
            .index = try l.exl3(try l.named(base, t.index)),
            .q_norm = try l.scale(try l.named(base, t.q_norm)),
            .k_norm = try l.scale(try l.named(base, t.k_norm)),
            .iq_norm = try l.scale(try l.named(base, t.iq_norm)),
            .ik_norm = try l.scale(try l.named(base, t.ik_norm)),
        };
    }

    /// The router's rows in fp32 with the shared expert's gate last, the routed stacks and the shared expert.
    fn moe(l: *const Loader, base: []const u8, c: *const config.Config) !model.Routed {
        const t = tensors.moe;
        const gate_t = try l.ck.get(try l.weight(base, t.gate));
        const shared_t = try l.ck.get(try l.weight(base, t.shared_gate));
        const gate = try l.floats(try l.weight(base, t.gate));
        const shared_gate = try l.floats(try l.weight(base, t.shared_gate));
        if (gate.len != c.experts * c.hidden or shared_gate.len != c.hidden) return error.UnexpectedExl3Tensor;
        const rows = try std.mem.concat(l.a, f32, &.{ gate, shared_gate });
        var rows_f16: u64 = 0;
        if (gate_t.dtype == .f16 and shared_t.dtype == .f16) {
            const f16_bytes = try std.mem.concat(l.a, u8, &.{ gate_t.bytes, shared_t.bytes });
            rows_f16 = try l.put(flat(f16_bytes));
        }
        var bf16_exact = true;
        for (rows) |v| {
            if ((@as(u32, @bitCast(v)) & 0xffff) != 0) {
                bf16_exact = false;
                break;
            }
        }
        const g = try l.stackWithShared(base, "gate_proj", t.shared[0], c.experts);
        const u = try l.stackWithShared(base, "up_proj", t.shared[1], c.experts);
        const d = try l.stackWithShared(base, "down_proj", t.shared[2], c.experts);
        const routed: Set = .{ .gate = g.routed, .up = u.routed, .down = d.routed };
        const shared: Set = .{ .gate = g.shared, .up = u.shared, .down = d.shared };
        const table: hip.moe_exl3.Table = .{
            .tp_g = g.tp,
            .tp_u = u.tp,
            .tp_d = d.tp,
            .k2_g = g.k2,
            .k2_u = u.k2,
            .k2_d = d.k2,
            .suh_g = g.suh,
            .suh_u = u.suh,
            .svh_g = g.svh,
            .svh_u = u.svh,
            .suh_d = d.suh,
            .svh_d = d.svh,
        };
        const rows16: u64 = if (bf16_exact) blk: {
            const b16 = try l.a.alloc(u16, rows.len);
            for (rows, 0..) |v, j| b16[j] = @intCast(@as(u32, @bitCast(v)) >> 16);
            break :blk try l.put(flat(std.mem.sliceAsBytes(b16)));
        } else 0;
        if (routed.gate.n != c.expert_width or routed.down.n != c.hidden or shared.down.n != c.hidden) return error.UnexpectedExl3Tensor;
        return .{
            .rows32 = try l.put(flat(std.mem.sliceAsBytes(rows))),
            .rows16 = rows16,
            .rows_f16 = rows_f16,
            .top_k = c.topk,
            .rows = c.experts + 1,
            .exact = true,
            .bf16_exact = bf16_exact,
            .experts = .{
                .fused = routed.gate,
                .down = routed.down,
                .count = c.experts,
                .width = c.expert_width,
                .dims = c.hidden,
                .exl3 = .{ .routed = routed, .shared = shared, .table = table },
            },
        };
    }

    fn layer(l: *const Loader, base: []const u8, c: *const config.Config, kind: config.Kind) !model.Layer {
        return .{
            .ahc = try l.hc(try l.named(base, tensors.hc.attn), true),
            .mhc = try l.hc(try l.named(base, tensors.hc.mlp), true),
            .mixer = switch (kind) {
                .linear_attention => .{ .linear = try l.linear(base) },
                .sparse_attention => .{ .sparse = try l.sparse(base) },
            },
            .moe = try l.moe(base, c),
        };
    }

    fn ple(l: *const Loader, base: []const u8, index: usize, allow_w12: bool) !model.Ple {
        const t = tensors.ple;
        const kv_t = try l.plainTensor(try l.weight(base, t.key), try l.weight(base, t.value));
        const kv_w12 = allow_w12 and l.hc_mode != .off and l.pack_w12 and kv_t.shape[0] % 16 == 0 and kv_t.shape[1] % 256 == 0;
        const qi = if (l.hc_mode != .off) try l.quantF16I8(kv_t, if (kv_w12) .w12_col else .row_major) else null;
        return .{
            .layer = index,
            .kv_q = if (qi) |v| v.q else 0,
            .kv_sc = if (qi) |v| v.sc else 0,
            .kv_w12 = kv_w12,
            .kv = .{ .n = @intCast(kv_t.shape[0]), .k = @intCast(kv_t.shape[1]), .handle = .{ .dense = .{ .weight = try l.put(kv_t), .dtype = .f16 } } },
            .key_scale = try l.scale(try l.named(base, t.norm_key)),
            .query_scale = try l.scale(try l.named(base, t.norm_query)),
            .conv_scale = try l.scale(try l.named(base, t.norm_conv)),
            .conv = try l.vector(try l.named(base, t.conv)),
        };
    }
};

/// Whether the centred norms are stored as gamma, from every layer's attention hc norm mean (tensors.normsAroundOne).
fn aroundOne(a: Allocator, ck: *core.checkpoint.Checkpoint, layers: usize) !bool {
    const means = try a.alloc(f64, layers);
    for (means, 0..) |*m, i| {
        var buf: [128]u8 = undefined;
        const stem = try tensors.layerIn(&buf, stems, i);
        const name = try std.fmt.allocPrint(a, "{s}.{s}.{s}", .{ stem, tensors.hc.attn, tensors.hc.norm });
        const t = try quant.convert.float32(a, try ck.get(name));
        const n = t.bytes.len / 4;
        var sum: f64 = 0;
        for (0..n) |j| sum += @as(f32, @bitCast(std.mem.readInt(u32, t.bytes[j * 4 ..][0..4], .little)));
        m.* = sum / @as(f64, @floatFromInt(n));
    }
    return tensors.normsAroundOne(means);
}

/// The whole model on one device from `ck` (EXL3 under transformers' names), with the MTP head under `mtp_root`.
pub fn load(gpa: Allocator, d: *const hip.Runtime, ck: *core.checkpoint.Checkpoint, c: *const config.Config, act: model.Kind, mtp_root: []const u8, hc_mode: hip.policy.HcI8, pack_w12: bool) !weights.Weights {
    var w: weights.Weights = .{ .gpa = gpa };
    errdefer w.deinit();
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const l: Loader = .{ .a = a, .ck = ck, .up = .{ .r = d, .buffers = &w.buffers, .gpa = gpa }, .around_one = try aroundOne(a, ck, c.layers), .hc_mode = hc_mode, .pack_w12 = pack_w12 };
    w.layers = try gpa.alloc(model.Layer, c.layers);
    var ple: ?model.Ple = null;
    // each layer read past the page cache by threads, the next while one uploads; the n-gram layer stays mapped
    var direct = core.checkpoint.direct.Layers.init(gpa, ck, try core.checkpoint.loadReaders());
    defer direct.deinit();
    for (0..c.layers) |i| {
        _ = arena.reset(.retain_capacity);
        var buf: [128]u8 = undefined;
        var at: [2][136]u8 = undefined;
        const here = try std.fmt.bufPrint(&at[0], "{s}.", .{try tensors.layerIn(&buf, stems, i)});
        const next = if (i + 1 < c.layers and !c.ple[i + 1])
            try std.fmt.bufPrint(&at[1], "{s}.", .{try tensors.layerIn(&buf, stems, i + 1)})
        else
            null;
        if (c.ple[i]) direct.mapped() else try direct.enter(here, next);
        const base = try tensors.layerIn(&buf, stems, i);
        w.layers[i] = try l.layer(base, c, try c.kind(i));
        if (c.ple[i]) {
            ple = try l.ple(base, i, true);
        }
    }
    direct.mapped();
    _ = arena.reset(.retain_capacity);
    const embed_ptr: u64 = if (ck.has(stems.embed ++ ".weight")) blk: {
        const embed = try ck.get(stems.embed ++ ".weight");
        if (embed.dtype != .bf16 or embed.rank != 2 or embed.shape[0] != c.vocab or embed.shape[1] != c.hidden) return error.UnexpectedExl3Tensor;
        break :blk try l.put(embed);
    } else blk: {
        const qs = try ck.get(stems.embed ++ ".int8_w32");
        const sc = try ck.get(stems.embed ++ ".int8_w32_scales");
        if (qs.dtype != .i8 or qs.rank != 2 or qs.shape[0] != c.vocab or qs.shape[1] != c.hidden or c.hidden % 32 != 0)
            return error.UnexpectedExl3Tensor;
        if (sc.dtype != .f16 or sc.rank != 2 or sc.shape[0] != c.vocab or sc.shape[1] != c.hidden / 32)
            return error.UnexpectedExl3Tensor;
        const out_u16 = try a.alloc(u16, c.vocab * c.hidden);
        for (0..c.vocab * (c.hidden / 32)) |b| {
            const sf: f32 = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, sc.bytes[b * 2 ..][0..2], .little))));
            for (0..32) |j| {
                const v: f32 = @as(f32, @floatFromInt(@as(i8, @bitCast(qs.bytes[b * 32 + j])))) * sf;
                const u: u32 = @bitCast(v);
                out_u16[b * 32 + j] = if (v != v) 0x7fc0 else @intCast((u +% (((u >> 16) & 1) +% 0x7fff)) >> 16);
            }
        }
        break :blk try l.put(flat(std.mem.sliceAsBytes(out_u16)));
    };
    const head = try l.exl3Mode(stems.lm_head, false);
    if (head.n != c.vocab or head.k != c.hidden) return error.UnexpectedExl3Tensor;
    const table: quant.Handle = .{ .dense = .{ .weight = embed_ptr, .dtype = .bf16 } };
    w.model = .{
        .dims = try model.Dims.of(c, 1),
        .act = act,
        .embed = .{ .n = @intCast(c.vocab), .k = @intCast(c.hidden), .handle = table },
        .layers = w.layers,
        .mix = try l.hc(stems.mixer, false),
        .head = head,
        .ple = ple orelse return error.NoPleLayer,
    };
    if (c.mtp.layers > 0) {
        _ = arena.reset(.retain_capacity);
        const nm = try weights.mtpNames(a, mtp_root);
        w.model.mtp = .{
            .e_norm = try l.scale(nm.norm_embedding),
            .h_norm = try l.scale(nm.norm_hidden),
            .fc_e = try l.exl3(nm.fc_embedding),
            .fc_h = try l.exl3(nm.fc_hidden),
            .layer = try l.layer(nm.layer0, c, c.mtp.kinds[0]),
            .mix = try l.hc(nm.mixer, false),
            .dims = w.model.dims,
            // the trellis mixes rows in 128-wide blocks: the engine reads the draft rows out of it (draft_head.zig)
            .draft = head,
        };
    }
    return w;
}
