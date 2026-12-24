//! The DFlash2 drafter's weights on HIP: BF16 projections as MLX affine-4 g64, a ModelOpt checkpoint's as stored.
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

    pub fn deinit(q: *Quantized, gpa: std.mem.Allocator) void {
        gpa.free(q.words);
        gpa.free(q.scales);
        gpa.free(q.biases);
        q.* = undefined;
    }

    /// The tensors as an MLX checkpoint stores them, which the HIP MLX format uploads as they are.
    pub fn host(q: *const Quantized) quant.mlx.Host {
        const g = q.k / 64;
        const sb = std.mem.sliceAsBytes;
        return .{
            .words = .{ .dtype = .i32, .rank = 2, .shape = .{ q.n, q.k / 8, 1, 1, 1 }, .bytes = sb(q.words) },
            .scales = .{ .dtype = .bf16, .rank = 2, .shape = .{ q.n, g, 1, 1, 1 }, .bytes = sb(q.scales) },
            .biases = .{ .dtype = .bf16, .rank = 2, .shape = .{ q.n, g, 1, 1, 1 }, .bytes = sb(q.biases) },
            .bits = 4,
            .group = 64,
        };
    }
};

/// MLX affine-4, group 64: scale bf16((max - min) / 15), bias bf16(min), nibbles round((w - bias) / scale), low first.
pub fn quantize(gpa: std.mem.Allocator, w: []align(1) const u16, n: usize, k: usize) !Quantized {
    if (n == 0 or k == 0 or k % 64 != 0 or w.len != n * k) return error.BadDraftShape;
    const groups = k / 64;
    const words = try gpa.alloc(u32, n * k / 8);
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
            const scale = toBf16((hi - lo) / 15.0);
            const bias = toBf16(lo);
            scales[r * groups + g] = scale;
            biases[r * groups + g] = bias;
            const s = bf16(scale);
            const b = bf16(bias);
            const inv = if (s == 0) 0.0 else 1.0 / s;
            for (0..8) |j| {
                var word: u32 = 0;
                for (0..8) |i| {
                    const q = std.math.clamp(@round((bf16(row[j * 8 + i]) - b) * inv), 0.0, 15.0);
                    word |= @as(u32, @intFromFloat(q)) << @intCast(4 * i);
                }
                words[(r * k + g * 64) / 8 + j] = word;
            }
        }
    }
    return .{ .words = words, .scales = scales, .biases = biases, .n = n, .k = k };
}

/// How a checkpoint keeps its projections: BF16 the loader quantizes, or ModelOpt's as it wrote them.
pub const Stored = enum { bf16, modelopt };

/// A ModelOpt checkpoint quantizes fc, which every DFlash2 drafter has: its group scales name the format.
pub fn stored(ck: *const core.Checkpoint) Stored {
    return if (ck.has("fc.weight_scale")) .modelopt else .bf16;
}

/// The load-time repack of NVFP4 projections into gfx12 WMMA records (hip.nvfp4_wmma) and FP8 column folds.
pub const Packer = struct {
    kernels: *const hip.nvfp4_wmma.Kernels,
    fp8: *const hip.nvfp4_fp8.Kernels,
    stream: hip.Stream,

    pub const Packed = struct { records: u64, col_fold: u64 };

    /// A packer when `lib` carries the WMMA bodies (gfx12), else null.
    pub fn of(lib: *const hip.Launcher, stream: hip.Stream) ?Packer {
        return if (lib.nvfp4_wmma.wmma12) .{ .kernels = &lib.nvfp4_wmma, .fp8 = &lib.nvfp4_fp8, .stream = stream } else null;
    }

    /// Codes (n, k / 2) and E4M3 scales (n, k / 16) on the host into records + FP8 column folds appended to `up`'s.
    pub fn records(p: Packer, up: *const hip.Upload, codes: []const u8, scales: []const u8, n: usize, k: usize) !Packed {
        var cb = try hip.DeviceBuffer.fromHost(up.r, codes);
        defer cb.free();
        var sb = try hip.DeviceBuffer.fromHost(up.r, scales);
        defer sb.free();
        var rb = try hip.DeviceBuffer.alloc(up.r, hip.nvfp4_wmma.packBytes(n, k));
        errdefer rb.free();
        try p.kernels.pack(up.r, cb.base(), sb.base(), rb.base(), n, k, p.stream.handle);
        var col_fold: u64 = 0;
        if (p.fp8.wmma12) {
            var cf = try hip.DeviceBuffer.alloc(up.r, n * @sizeOf(f32));
            errdefer cf.free();
            try p.fp8.colFold(up.r, rb.base(), n, k, cf.base(), p.stream.handle);
            try p.stream.synchronize();
            try up.buffers.append(up.gpa, cf);
            col_fold = cf.base();
        } else {
            try p.stream.synchronize();
        }
        try up.buffers.append(up.gpa, rb);
        return .{ .records = rb.base(), .col_fold = col_fold };
    }
};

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
    stored: Stored,
    packer: ?Packer = null,
    /// BF16 matrices go to rocBLAS (the target's handle) rather than the dot2 dense tile.
    blas: bool = false,

    /// An (n, k) 4-bit projection in the WMMA12 record layout, for a drafter conv the fused path reads.
    fn linearPacked(l: Loader, name: []const u8, n: usize, k: usize) !Projection {
        if (l.stored == .modelopt) return l.linear(name, n, k);
        const t = try l.ck.expect(name, .bf16, &.{ n, k });
        if (n % 16 != 0 or k % 64 != 0) return l.linear(name, n, k);
        var q = try quantize(l.gpa, std.mem.bytesAsSlice(u16, t.bytes), n, k);
        defer q.deinit(l.gpa);
        try packW12InPlace(l.gpa, &q);
        var m = try quant.mlx.view(try quant.mlx.upload(l.up.uploader(), q.host()), false);
        m.matrix.packed_w12 = true;
        return .{ .n = @intCast(n), .k = @intCast(k), .handle = .{ .mlx = m.matrix } };
    }
    /// An (n, k) projection: quantized to MLX affine-4 from BF16, or a ModelOpt checkpoint's own NVFP4 or BF16.
    fn linear(l: Loader, name: []const u8, n: usize, k: usize) !Projection {
        if (l.stored == .modelopt) return l.kept(name, n, k);
        const t = try l.ck.expect(name, .bf16, &.{ n, k });
        var q = try quantize(l.gpa, std.mem.bytesAsSlice(u16, t.bytes), n, k);
        defer q.deinit(l.gpa);
        return hip.quant.view(try hip.quant.upload(l.up.uploader(), .{ .mlx = q.host() }), false);
    }

    /// A ModelOpt projection as stored: NVFP4 where `name`'s group scales sit beside it, else its BF16 rows.
    fn kept(l: Loader, name: []const u8, n: usize, k: usize) !Projection {
        const suffix = ".weight";
        if (!std.mem.endsWith(u8, name, suffix)) return error.BadDraftWeights;
        const key = name[0 .. name.len - suffix.len];
        var buf: [96]u8 = undefined;
        if (!l.ck.has(try std.fmt.bufPrint(&buf, "{s}.weight_scale", .{key}))) {
            const t = try l.ck.expect(name, .bf16, &.{ n, k });
            if (l.blas) return hip.quant.view(try hip.quant.upload(l.up.uploader(), .{ .bf16 = .{ .weight = t } }), false);
            return hip.quant.view(try hip.quant.upload(l.up.uploader(), .{ .dense = .{ .weight = t } }), false);
        }
        if (l.packer) |p| if (hip.nvfp4_wmma.fits(n, k)) {
            const codes = try l.ck.expect(name, .u8, &.{ n, k / 2 });
            const scales = try l.ck.expect(try std.fmt.bufPrint(&buf, "{s}.weight_scale", .{key}), .f8_e4m3, &.{ n, k / quant.nvfp4.group });
            const g = try l.ck.get(try std.fmt.bufPrint(&buf, "{s}.weight_scale_2", .{key}));
            if (g.dtype != .f32 or g.bytes.len != 4) return error.UnexpectedTensor;
            const global: f32 = @bitCast(std.mem.readInt(u32, g.bytes[0..4], .little));
            const packed_w = try p.records(&l.up, codes.bytes, scales.bytes, n, k);
            return .{ .n = @intCast(n), .k = @intCast(k), .nvfp4 = .{ .codes = 0, .scale = 0, .tables = .bf16, .global = global, .records = packed_w.records, .col_fold = packed_w.col_fold } };
        };
        var arena: std.heap.ArenaAllocator = .init(l.gpa);
        defer arena.deinit();
        const h = try quant.nvfp4.read(arena.allocator(), l.ck, key);
        const w = h.weight;
        if (w.rank != 2 or w.shape[0] != n or w.shape[1] * 2 != k or h.scale.shape[1] * quant.nvfp4.group != k)
            return error.UnexpectedTensor;
        const v = try quant.nvfp4.view(try quant.nvfp4.upload(l.up.uploader(), h), false);
        return .{ .n = v.n, .k = v.k, .nvfp4 = v.matrix };
    }

    /// A bf16 vector widened to fp32 on the device, as the target keeps its norms.
    fn vector(l: Loader, name: []const u8, shape: []const usize) !u64 {
        const t = try l.ck.expect(name, .bf16, shape);
        const wide = try quant.convert.float32(l.gpa, t);
        defer l.gpa.free(wide.bytes);
        return (try l.up.uploader().tensor(wide)).ptr;
    }

    fn hostBf16(l: Loader, name: []const u8, shape: []const usize) ![]u16 {
        const t = try l.ck.expect(name, .bf16, shape);
        const out = try l.gpa.alloc(u16, t.bytes.len / 2);
        @memcpy(out, std.mem.bytesAsSlice(u16, t.bytes));
        return out;
    }
};

/// The drafter checkpoint in `dir` (model.safetensors) on the device `d`, shaped as `s`.
pub fn load(gpa: std.mem.Allocator, io: std.Io, d: *const hip.Runtime, dir: []const u8, s: Shape, packer: ?Packer, blas: bool) !Weights {
    var ck = try Checkpoint.openModel(gpa, io, dir);
    defer ck.close();
    var w: Weights = .{ .gpa = gpa };
    errdefer w.deinit();
    const l: Loader = .{ .gpa = gpa, .up = .{ .r = d, .buffers = &w.buffers, .gpa = gpa }, .ck = &ck, .stored = stored(&ck), .packer = packer, .blas = blas };
    w.fc = try l.linear("fc.weight", s.hidden, s.taps * s.hidden);
    w.hidden_norm = try l.vector("hidden_norm.weight", &.{s.hidden});
    w.final_norm = try l.vector("norm.weight", &.{s.hidden});
    w.selector = try l.linear("candidate_selector.hidden_projection.weight", s.rank, s.hidden);
    w.predecessor = try l.hostBf16("candidate_selector.predecessor_codebook", &.{ s.vocab, s.rank });
    w.successor = try l.hostBf16("candidate_selector.successor_codebook", &.{ s.vocab, s.rank });
    w.layers = try gpa.alloc(Layer, s.layers);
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
            .k = try l.linear(try nm.of("self_attn.k_proj.weight"), s.kv_width, s.hidden),
            .v = try l.linear(try nm.of("self_attn.v_proj.weight"), s.kv_width, s.hidden),
            .o = try l.linear(try nm.of("self_attn.o_proj.weight"), s.hidden, s.q_width),
            .q_norm = try l.vector(try nm.of("self_attn.q_norm.weight"), &.{s.head_dim}),
            .k_norm = try l.vector(try nm.of("self_attn.k_norm.weight"), &.{s.head_dim}),
            .gate = try l.linear(try nm.of("mlp.gate_proj.weight"), s.intermediate, s.hidden),
            .up = try l.linear(try nm.of("mlp.up_proj.weight"), s.intermediate, s.hidden),
            .down = try l.linear(try nm.of("mlp.down_proj.weight"), s.hidden, s.intermediate),
            .attn_conv = try l.linearPacked(try nm.of("attention_conv.kernel_projection.weight"), s.dynamic, s.hidden),
            .attn_base = try l.vector(try nm.of("attention_conv.base_kernel"), &.{ 2, 2, s.hidden }),
            .mlp_conv = try l.linearPacked(try nm.of("mlp_conv.kernel_projection.weight"), s.dynamic, s.hidden),
            .mlp_base = try l.vector(try nm.of("mlp_conv.base_kernel"), &.{ 2, 2, s.hidden }),
        };
    }
    return w;
}
