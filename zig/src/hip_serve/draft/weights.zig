//! The DFlash2 drafter's weights on the HIP device: projections quantized to MLX affine-4 g64 on the host.
const std = @import("std");
const hip = @import("hip");
const core = @import("core");
const config = @import("config.zig");

const quant = core.quant;
const Projection = hip.quant.Projection;
/// The drafter's safetensors as `load` reads them.
pub const Checkpoint = core.Checkpoint;

pub const Layer = struct {
    input_norm: u64, // fp32 rows of the norms, as the target's
    post_norm: u64,
    q: Projection,
    k: Projection,
    v: Projection,
    o: Projection,
    q_norm: u64,
    k_norm: u64,
    gate: Projection,
    up: Projection,
    down: Projection,
    attn_conv: Projection, // kernel_projection: hidden -> 4 * groups dynamic coefficients
    attn_base: u64, // base_kernel (2 branches, 2 lags, hidden) fp32
    mlp_conv: Projection,
    mlp_base: u64,
};

pub const Weights = struct {
    gpa: std.mem.Allocator,
    buffers: std.ArrayList(hip.DeviceBuffer) = .empty,
    fc: Projection = undefined, // the taps' concatenation -> hidden
    hidden_norm: u64 = 0,
    final_norm: u64 = 0,
    selector: Projection = undefined, // hidden_projection: hidden -> rank
    kv: Projection = undefined, // every layer's k then v rows, stacked: the layers' k and v are views of it
    k_norms: u64 = 0, // every layer's k norm, head_dim fp32 apart
    predecessor: []u16 = &.{}, // codebooks (vocab, rank) bf16, on the host
    successor: []u16 = &.{},
    layers: []Layer = &.{},

    pub fn deinit(w: *Weights) void {
        for (w.buffers.items) |*b| b.free();
        w.buffers.deinit(w.gpa);
        w.gpa.free(w.predecessor);
        w.gpa.free(w.successor);
        w.gpa.free(w.layers);
        w.* = undefined;
    }

    /// Device bytes of every uploaded tensor.
    pub fn deviceBytes(w: *const Weights) usize {
        var n: usize = 0;
        for (w.buffers.items) |b| n += b.len;
        return n;
    }
};

/// The drafter's widths the loader needs.
pub const Shape = struct {
    hidden: usize,
    intermediate: usize,
    layers: usize,
    vocab: usize,
    q_width: usize,
    kv_width: usize,
    head_dim: usize,
    dynamic: usize,
    rank: usize,
    taps: usize,

    pub fn of(c: config.Config) Shape {
        return .{
            .hidden = c.hidden,
            .intermediate = c.intermediate,
            .layers = c.layers,
            .vocab = c.vocab,
            .q_width = c.qWidth(),
            .kv_width = c.kvWidth(),
            .head_dim = c.head_dim,
            .dynamic = c.dynamic(),
            .rank = c.rank,
            .taps = c.n_taps,
        };
    }
};

fn bf16(h: u16) f32 {
    return @bitCast(@as(u32, h) << 16);
}

fn toBf16(x: f32) u16 {
    // round to nearest even, as the device does
    const u: u32 = @bitCast(x);
    const rounding: u32 = 0x7fff + ((u >> 16) & 1);
    return @intCast((u +% rounding) >> 16);
}

/// One (n, k) projection in MLX's affine layout: words (n, k / 8) low nibble first, tables (n, k / 64) bf16.
pub const Quantized = struct {
    words: []u32,
    scales: []u16,
    biases: []u16,
    n: usize,
    k: usize,
    bits: u8 = 4,

    pub fn deinit(q: *Quantized, gpa: std.mem.Allocator) void {
        gpa.free(q.words);
        gpa.free(q.scales);
        gpa.free(q.biases);
        q.* = undefined;
    }

    /// The tensors as an MLX checkpoint stores them, which the HIP MLX format uploads as they are.
    pub fn host(q: *const Quantized) quant.mlx.Host {
        const g = q.k / 64;
        const per_word: usize = 32 / @as(usize, q.bits);
        const sb = std.mem.sliceAsBytes;
        return .{
            .words = .{ .dtype = .i32, .rank = 2, .shape = .{ q.n, q.k / per_word, 1, 1, 1 }, .bytes = sb(q.words) },
            .scales = .{ .dtype = .bf16, .rank = 2, .shape = .{ q.n, g, 1, 1, 1 }, .bytes = sb(q.scales) },
            .biases = .{ .dtype = .bf16, .rank = 2, .shape = .{ q.n, g, 1, 1, 1 }, .bytes = sb(q.biases) },
            .bits = q.bits,
            .group = 64,
        };
    }
};

/// MLX affine-4, group 64: scale bf16((max - min) / 15), bias bf16(min), nibbles round((w - bias) / scale), low first.
pub fn quantize(gpa: std.mem.Allocator, w: []align(1) const u16, n: usize, k: usize) !Quantized {
    return quantizeBits(gpa, w, n, k, 4);
}

/// MLX affine-4 or affine-8, group 64: low code first inside each u32 word.
pub fn quantizeBits(gpa: std.mem.Allocator, w: []align(1) const u16, n: usize, k: usize, bits: u8) !Quantized {
    if (bits != 4 and bits != 8) return error.UnsupportedDraftBits;
    if (n == 0 or k == 0 or k % 64 != 0 or w.len != n * k) return error.BadDraftShape;
    const groups = k / 64;
    const per_word: usize = 32 / @as(usize, bits);
    const words_per_group: usize = 64 / per_word;
    const max_q: f32 = if (bits == 4) 15.0 else 255.0;
    const words = try gpa.alloc(u32, n * (k / per_word));
    errdefer gpa.free(words);
    const scales = try gpa.alloc(u16, n * groups);
    errdefer gpa.free(scales);
    const biases = try gpa.alloc(u16, n * groups);
    errdefer gpa.free(biases);
    for (0..n) |r| {
        for (0..groups) |g| {
            const row = w[r * k + g * 64 ..][0..64];
            var lo: f32 = std.math.inf(f32);
            var hi: f32 = -std.math.inf(f32);
            for (row) |h| {
                const x = bf16(h);
                if (!std.math.isFinite(x)) return error.BadDraftWeights;
                lo = @min(lo, x);
                hi = @max(hi, x);
            }
            const scale = toBf16((hi - lo) / max_q);
            const bias = toBf16(lo);
            scales[r * groups + g] = scale;
            biases[r * groups + g] = bias;
            const s = bf16(scale);
            const b = bf16(bias);
            const inv = if (s == 0) 0.0 else 1.0 / s;
            for (0..words_per_group) |j| {
                var word: u32 = 0;
                for (0..per_word) |i| {
                    const q = std.math.clamp(@round((bf16(row[j * per_word + i]) - b) * inv), 0.0, max_q);
                    word |= @as(u32, @intFromFloat(q)) << @intCast(@as(usize, bits) * i);
                }
                words[(r * k + g * 64) / per_word + j] = word;
            }
        }
    }
    return .{ .words = words, .scales = scales, .biases = biases, .n = n, .k = k, .bits = bits };
}

fn packW12InPlace(gpa: std.mem.Allocator, q: *Quantized) !void {
    const groups = q.k / 64;
    const nt_n = q.n / 16;
    const pw = try gpa.alloc(u32, q.words.len);
    errdefer gpa.free(pw);
    const ps = try gpa.alloc(u16, q.scales.len);
    errdefer gpa.free(ps);
    const pb = try gpa.alloc(u16, q.biases.len);
    errdefer gpa.free(pb);
    for (0..nt_n) |nt| {
        for (0..groups) |g| {
            for (0..2) |rh| {
                for (0..16) |cl| {
                    const lane = rh * 16 + cl;
                    const src = (nt * 16 + cl) * (q.k / 8) + g * 8 + rh * 4;
                    const dst = ((nt * groups + g) * 32 + lane) * 4;
                    @memcpy(pw[dst..][0..4], q.words[src..][0..4]);
                }
            }
            for (0..16) |cl| {
                const src = (nt * 16 + cl) * groups + g;
                const dst = (nt * groups + g) * 16 + cl;
                ps[dst] = q.scales[src];
                pb[dst] = q.biases[src];
            }
        }
    }
    gpa.free(q.words);
    gpa.free(q.scales);
    gpa.free(q.biases);
    q.words = pw;
    q.scales = ps;
    q.biases = pb;
}

const Loader = struct {
    gpa: std.mem.Allocator,
    up: hip.Upload,
    ck: *core.Checkpoint,
    pack_w12: bool = false,
    bits: u8 = 4,

    /// A bf16 (n, k) tensor uploaded directly (bits=0) or quantized on the host as MLX affine-4 (bits=4).
    fn linear(l: Loader, name: []const u8, n: usize, k: usize) !Projection {
        const t = try l.ck.expect(name, .bf16, &.{ n, k });
        if (l.bits == 0) {
            return .{
                .n = @intCast(n),
                .k = @intCast(k),
                .handle = .{ .dense = .{ .weight = (try l.up.uploader().tensor(t)).ptr, .dtype = .bf16 } },
            };
        }
        var q = try quantizeBits(l.gpa, std.mem.bytesAsSlice(u16, t.bytes), n, k, l.bits);
        defer q.deinit(l.gpa);
        const do_pack = l.pack_w12 and l.bits == 4 and n % 16 == 0 and k % 64 == 0;
        if (do_pack) try packW12InPlace(l.gpa, &q);
        var view = try hip.quant.view(try hip.quant.upload(l.up.uploader(), .{ .mlx = q.host() }), false);
        if (do_pack) view.handle.?.mlx.packed_w12 = true;
        return view;
    }

    /// A bf16 vector widened to fp32 on the device, as the target keeps its norms.
    fn vector(l: Loader, name: []const u8, shape: []const usize) !u64 {
        const t = try l.ck.expect(name, .bf16, shape);
        const wide = try quant.convert.float32(l.gpa, t);
        defer l.gpa.free(wide.bytes);
        return (try l.up.uploader().tensor(wide)).ptr;
    }

    /// Every layer's k_proj then v_proj, uploaded as one stacked product (BF16 when bits=0, else affine-4).
    fn stackedKv(l: Loader, s: Shape) !Projection {
        const n = 2 * s.layers * s.kv_width;
        if (l.bits == 0) {
            const all_bf16 = try l.gpa.alloc(u16, n * s.hidden);
            defer l.gpa.free(all_bf16);
            var buf0: [96]u8 = undefined;
            for (0..2 * s.layers) |j| {
                const name = try std.fmt.bufPrint(&buf0, "layers.{d}.self_attn.{s}_proj.weight", .{ j / 2, if (j % 2 == 0) "k" else "v" });
                const t = try l.ck.expect(name, .bf16, &.{ s.kv_width, s.hidden });
                const src = std.mem.bytesAsSlice(u16, t.bytes);
                @memcpy(all_bf16[j * src.len ..][0..src.len], src);
            }
            const bytes = std.mem.sliceAsBytes(all_bf16);
            const ptr = (try l.up.uploader().tensor(.{ .dtype = .bf16, .rank = 2, .shape = .{ n, s.hidden, 1, 1, 1 }, .bytes = bytes })).ptr;
            return .{ .n = @intCast(n), .k = @intCast(s.hidden), .handle = .{ .dense = .{ .weight = ptr, .dtype = .bf16 } } };
        }
        const per_word: usize = 32 / @as(usize, l.bits);
        var all: Quantized = .{ .n = n, .k = s.hidden, .bits = l.bits, .words = try l.gpa.alloc(u32, n * (s.hidden / per_word)), .scales = &.{}, .biases = &.{} };
        defer l.gpa.free(all.words);
        all.scales = try l.gpa.alloc(u16, n * s.hidden / 64);
        defer l.gpa.free(all.scales);
        all.biases = try l.gpa.alloc(u16, n * s.hidden / 64);
        defer l.gpa.free(all.biases);
        var buf: [96]u8 = undefined;
        for (0..2 * s.layers) |j| {
            const name = try std.fmt.bufPrint(&buf, "layers.{d}.self_attn.{s}_proj.weight", .{ j / 2, if (j % 2 == 0) "k" else "v" });
            const t = try l.ck.expect(name, .bf16, &.{ s.kv_width, s.hidden });
            var q = try quantizeBits(l.gpa, std.mem.bytesAsSlice(u16, t.bytes), s.kv_width, s.hidden, l.bits);
            defer q.deinit(l.gpa);
            @memcpy(all.words[j * q.words.len ..][0..q.words.len], q.words);
            @memcpy(all.scales[j * q.scales.len ..][0..q.scales.len], q.scales);
            @memcpy(all.biases[j * q.biases.len ..][0..q.biases.len], q.biases);
        }
        const do_pack = l.pack_w12 and l.bits == 4 and n % 16 == 0 and s.hidden % 64 == 0;
        if (do_pack) try packW12InPlace(l.gpa, &all);
        var view = try hip.quant.view(try hip.quant.upload(l.up.uploader(), .{ .mlx = all.host() }), false);
        if (do_pack) view.handle.?.mlx.packed_w12 = true;
        return view;
    }

    /// Every layer's k norm widened to fp32, in layer order in one buffer.
    fn stackedNorms(l: Loader, s: Shape) !u64 {
        const all = try l.gpa.alloc(f32, s.layers * s.head_dim);
        defer l.gpa.free(all);
        var buf: [96]u8 = undefined;
        for (0..s.layers) |i| {
            const t = try l.ck.expect(try std.fmt.bufPrint(&buf, "layers.{d}.self_attn.k_norm.weight", .{i}), .bf16, &.{s.head_dim});
            for (all[i * s.head_dim ..][0..s.head_dim], std.mem.bytesAsSlice(u16, t.bytes)) |*o, h| o.* = bf16(h);
        }
        const bytes = std.mem.sliceAsBytes(all);
        return (try l.up.uploader().tensor(.{ .dtype = .f32, .rank = 1, .shape = .{ all.len, 1, 1, 1, 1 }, .bytes = bytes })).ptr;
    }

    fn hostBf16(l: Loader, name: []const u8, shape: []const usize) ![]u16 {
        const t = try l.ck.expect(name, .bf16, shape);
        const out = try l.gpa.alloc(u16, t.bytes.len / 2);
        @memcpy(out, std.mem.bytesAsSlice(u16, t.bytes));
        return out;
    }
};

/// Rows `first` .. `first + n` of an MLX or BF16 dense projection, at its own addresses.
pub fn rowsOf(p: Projection, first: usize, n: usize) Projection {
    var v = p;
    switch (p.handle.?) {
        .mlx => |m0| {
            var m = m0;
            m.words += first * p.k * @as(usize, m.bits) / 8;
            m.scale += first * (p.k / 64) * 2;
            m.bias += first * (p.k / 64) * 2;
            v.handle = .{ .mlx = m };
        },
        .dense => |d0| {
            var d = d0;
            d.weight += first * p.k * 2;
            v.handle = .{ .dense = d };
        },
        .bf16 => |b0| {
            var b = b0;
            b.weight += first * p.k * 2;
            v.handle = .{ .bf16 = b };
        },
    }
    v.n = @intCast(n);
    return v;
}

/// The drafter checkpoint in `dir` (model.safetensors) on the device `d`, shaped as `s`.
pub fn load(gpa: std.mem.Allocator, io: std.Io, d: *const hip.Runtime, dir: []const u8, s: Shape) !Weights {
    return loadWithBits(gpa, io, d, dir, s, false, 4);
}

pub fn loadWith(gpa: std.mem.Allocator, io: std.Io, d: *const hip.Runtime, dir: []const u8, s: Shape, pack_w12: bool) !Weights {
    return loadWithBits(gpa, io, d, dir, s, pack_w12, 4);
}

pub fn loadWithBits(gpa: std.mem.Allocator, io: std.Io, d: *const hip.Runtime, dir: []const u8, s: Shape, pack_w12: bool, bits: u8) !Weights {
    if (bits != 0 and bits != 4 and bits != 8) return error.UnsupportedDraftBits;
    var ck = try Checkpoint.openModel(gpa, io, dir);
    defer ck.close();
    var w: Weights = .{ .gpa = gpa };
    errdefer w.deinit();
    const l: Loader = .{ .gpa = gpa, .up = .{ .r = d, .buffers = &w.buffers, .gpa = gpa }, .ck = &ck, .pack_w12 = pack_w12 and bits == 4, .bits = bits };
    w.fc = try l.linear("fc.weight", s.hidden, s.taps * s.hidden);
    w.hidden_norm = try l.vector("hidden_norm.weight", &.{s.hidden});
    w.final_norm = try l.vector("norm.weight", &.{s.hidden});
    w.selector = try l.linear("candidate_selector.hidden_projection.weight", s.rank, s.hidden);
    w.predecessor = try l.hostBf16("candidate_selector.predecessor_codebook", &.{ s.vocab, s.rank });
    w.successor = try l.hostBf16("candidate_selector.successor_codebook", &.{ s.vocab, s.rank });
    w.layers = try gpa.alloc(Layer, s.layers);
    w.kv = try l.stackedKv(s);
    w.k_norms = try l.stackedNorms(s);
    for (w.layers, 0..) |*layer, i| {
        var buf: [96]u8 = undefined;
        const Name = struct {
            buf: *[96]u8,
            i: usize,
            fn of(self: @This(), suffix: []const u8) ![]const u8 {
                return std.fmt.bufPrint(self.buf, "layers.{d}.{s}", .{ self.i, suffix });
            }
        };
        const nm: Name = .{ .buf = &buf, .i = i };
        layer.* = .{
            .input_norm = try l.vector(try nm.of("input_layernorm.weight"), &.{s.hidden}),
            .post_norm = try l.vector(try nm.of("post_attention_layernorm.weight"), &.{s.hidden}),
            .q = try l.linear(try nm.of("self_attn.q_proj.weight"), s.q_width, s.hidden),
            .k = rowsOf(w.kv, 2 * i * s.kv_width, s.kv_width),
            .v = rowsOf(w.kv, (2 * i + 1) * s.kv_width, s.kv_width),
            .o = try l.linear(try nm.of("self_attn.o_proj.weight"), s.hidden, s.q_width),
            .q_norm = try l.vector(try nm.of("self_attn.q_norm.weight"), &.{s.head_dim}),
            .k_norm = w.k_norms + 4 * i * s.head_dim,
            .gate = try l.linear(try nm.of("mlp.gate_proj.weight"), s.intermediate, s.hidden),
            .up = try l.linear(try nm.of("mlp.up_proj.weight"), s.intermediate, s.hidden),
            .down = try l.linear(try nm.of("mlp.down_proj.weight"), s.hidden, s.intermediate),
            .attn_conv = try l.linear(try nm.of("attention_conv.kernel_projection.weight"), s.dynamic, s.hidden),
            .attn_base = try l.vector(try nm.of("attention_conv.base_kernel"), &.{ 2, 2, s.hidden }),
            .mlp_conv = try l.linear(try nm.of("mlp_conv.kernel_projection.weight"), s.dynamic, s.hidden),
            .mlp_base = try l.vector(try nm.of("mlp_conv.base_kernel"), &.{ 2, 2, s.hidden }),
        };
    }
    return w;
}
