//! Muse Glimmer 1.5's image tower, adapter, projection and perception norm on HIP: patches to text rows bf16.
const std = @import("std");
const hip = @import("hip");
const core = @import("core");
const VisionConfig = @import("vision_config.zig").VisionConfig;
const vplan = @import("vision_plan.zig");
/// The host plan and decoders the contract checks the device decoders against.
pub const vision_plan = vplan;
pub const splice = @import("vision_splice.zig");
pub const media = @import("media.zig");
pub const Config = VisionConfig;

const Allocator = std.mem.Allocator;

/// The tensor families the tower reads; the text loader skips them.
pub const prefixes = [_][]const u8{ "model.vision_tower.", "model.vision_adapter.", "model.vision_projection." };

/// `packed`: checkpoint codes, a layer decoded to bf16 before its products (1.73 GB); `bf16`: all at load (3.84 GB).
pub const Storage = enum { @"packed", bf16 };

/// One projection [rows, cols] on the device: bf16, MXFP8 g32 (e8m0 scales) or W4A16 NVFP4 g16 (e4m3 scales, scale_2).
pub const Linear = struct {
    kind: Kind,
    data: u64,
    scales: u64 = 0,
    scale2: f32 = 1,
    rows: usize,
    cols: usize,

    pub const Kind = enum { bf16, mxfp8, nvfp4 };

    pub fn bytes(kind: Kind, rows: usize, cols: usize) usize {
        return switch (kind) {
            .bf16 => rows * cols * 2,
            .mxfp8 => rows * cols + rows * cols / 32,
            .nvfp4 => rows * cols / 2 + rows * cols / 16,
        };
    }
};

pub const Kernels = @import("hip_vision_kernels.zig").Kernels;

pub const Layer = struct {
    norm1_w: u64,
    norm1_b: u64,
    qkv: Linear, // [3 D, D]: q, k, v rows
    qkv_b: u64,
    proj: Linear,
    proj_b: u64,
    norm2_w: u64,
    norm2_b: u64,
    fc1: Linear,
    fc1_b: u64,
    fc2: Linear,
    fc2_b: u64,
};

/// The tower's weights on the device.
pub const Weights = struct {
    gpa: Allocator,
    buffers: std.ArrayList(hip.DeviceBuffer) = .empty,
    bytes: u64 = 0,
    storage: Storage,
    patch_w: u64 = 0,
    pos: u64 = 0,
    ln_pre_w: u64 = 0,
    ln_pre_b: u64 = 0,
    ln_post_w: u64 = 0,
    ln_post_b: u64 = 0,
    layers: []Layer = &.{},
    ad1: Linear = undefined,
    ad2: Linear = undefined,
    proj: Linear = undefined,

    pub fn deinit(w: *Weights) void {
        for (w.buffers.items) |*b| b.free();
        w.buffers.deinit(w.gpa);
        w.gpa.free(w.layers);
        w.* = undefined;
    }

    fn upload(w: *Weights, r: *const hip.Runtime, bytes: []const u8) !u64 {
        var b = try hip.DeviceBuffer.fromHost(r, bytes);
        errdefer b.free();
        try w.buffers.append(w.gpa, b);
        w.bytes += bytes.len;
        return b.base();
    }

    fn alloc(w: *Weights, r: *const hip.Runtime, n: usize) !u64 {
        var b = try hip.DeviceBuffer.alloc(r, n);
        errdefer b.free();
        try w.buffers.append(w.gpa, b);
        w.bytes += n;
        return b.base();
    }

    /// Packed projections stay as the checkpoint stores them; `bf16` storage decodes each on the device at load.
    pub fn load(gpa: Allocator, io: std.Io, r: *const hip.Runtime, s: hip.Stream, k: *const Kernels, dir: []const u8, c: *const VisionConfig, storage: Storage) !Weights {
        var ck = try core.Checkpoint.openModelPrefixes(gpa, io, dir, &prefixes);
        defer ck.close();
        var w: Weights = .{ .gpa = gpa, .storage = storage };
        errdefer w.deinit();
        const D: usize = c.hidden_size;
        const F: usize = c.intermediate_size;
        const P: usize = c.projector_hidden_size;
        if (c.out_hidden_size != 4 * D or D > Kernels.norm_most or c.headDim() != Kernels.head_dim) return error.UnsupportedVisionConfig;
        var nb: [256]u8 = undefined;
        w.patch_w = try w.upload(r, (try ck.expect("model.vision_tower.patch_embedder.patch_embedding.weight", .bf16, &.{ D, c.patchInputDim() })).bytes);
        w.pos = try w.upload(r, (try ck.expect("model.vision_tower.patch_embedder.position_embedding_table.weight", .bf16, &.{ @as(usize, c.pos_emb_height) * c.pos_emb_width, D })).bytes);
        w.ln_pre_w = try w.vec(r, &ck, "model.vision_tower.ln_pre.weight", D);
        w.ln_pre_b = try w.vec(r, &ck, "model.vision_tower.ln_pre.bias", D);
        w.ln_post_w = try w.vec(r, &ck, "model.vision_tower.ln_post.weight", D);
        w.ln_post_b = try w.vec(r, &ck, "model.vision_tower.ln_post.bias", D);
        w.layers = try gpa.alloc(Layer, c.num_hidden_layers);
        for (w.layers, 0..) |*l, i| {
            l.qkv = try w.fused(r, s, k, &ck, &nb, i, D);
            var qkv_b: [3 * Kernels.norm_most]u16 = undefined;
            for ([_][]const u8{ "attn.q_proj", "attn.k_proj", "attn.v_proj" }, 0..) |part, j| {
                const b = try ck.expect(try layerName(&nb, i, part, ".bias"), .bf16, &.{D});
                @memcpy(std.mem.sliceAsBytes(qkv_b[j * D ..][0..D]), b.bytes);
            }
            l.qkv_b = try w.upload(r, std.mem.sliceAsBytes(qkv_b[0 .. 3 * D]));
            l.proj = try w.linear(r, s, k, &ck, try layerName(&nb, i, "attn.proj", ""), D, D);
            l.fc1 = try w.linear(r, s, k, &ck, try layerName(&nb, i, "mlp.fc1", ""), F, D);
            l.fc2 = try w.linear(r, s, k, &ck, try layerName(&nb, i, "mlp.fc2", ""), D, F);
            l.proj_b = try w.vec(r, &ck, try layerName(&nb, i, "attn.proj", ".bias"), D);
            l.fc1_b = try w.vec(r, &ck, try layerName(&nb, i, "mlp.fc1", ".bias"), F);
            l.fc2_b = try w.vec(r, &ck, try layerName(&nb, i, "mlp.fc2", ".bias"), D);
            l.norm1_w = try w.vec(r, &ck, try layerName(&nb, i, "norm1", ".weight"), D);
            l.norm1_b = try w.vec(r, &ck, try layerName(&nb, i, "norm1", ".bias"), D);
            l.norm2_w = try w.vec(r, &ck, try layerName(&nb, i, "norm2", ".weight"), D);
            l.norm2_b = try w.vec(r, &ck, try layerName(&nb, i, "norm2", ".bias"), D);
        }
        w.ad1 = try w.linear(r, s, k, &ck, "model.vision_adapter.fc1", P, c.out_hidden_size);
        w.ad2 = try w.linear(r, s, k, &ck, "model.vision_adapter.fc2", P, P);
        w.proj = try w.linear(r, s, k, &ck, "model.vision_projection", c.text_hidden_size, P);
        if (ck.unused() != 0) return error.UnexpectedTensor;
        ck.release();
        return w;
    }

    fn vec(w: *Weights, r: *const hip.Runtime, ck: *core.Checkpoint, name: []const u8, n: usize) !u64 {
        return w.upload(r, (try ck.expect(name, .bf16, &.{n})).bytes);
    }

    /// The checkpoint's `base`.weight [rows, cols] as it is stored, or decoded to bf16 under `bf16` storage.
    fn linear(w: *Weights, r: *const hip.Runtime, s: hip.Stream, k: *const Kernels, ck: *core.Checkpoint, base: []const u8, rows: usize, cols: usize) !Linear {
        const l = try w.stored(r, ck, base, rows, cols);
        return w.widen(r, s, k, l);
    }

    fn stored(w: *Weights, r: *const hip.Runtime, ck: *core.Checkpoint, base: []const u8, rows: usize, cols: usize) !Linear {
        var b: [256]u8 = undefined;
        var sb: [256]u8 = undefined;
        const wname = try std.fmt.bufPrint(&b, "{s}.weight", .{base});
        const t = try ck.get(wname);
        switch (t.dtype) {
            .bf16 => return .{ .kind = .bf16, .data = try w.upload(r, (try ck.expect(wname, .bf16, &.{ rows, cols })).bytes), .rows = rows, .cols = cols },
            .f8_e4m3 => {
                if (cols % 32 != 0) return error.UnsupportedVisionWeight;
                const e = try ck.expect(wname, .f8_e4m3, &.{ rows, cols });
                const sc = try ck.expect(try std.fmt.bufPrint(&sb, "{s}.weight_scale_inv", .{base}), .u8, &.{ rows, cols / 32 });
                return .{ .kind = .mxfp8, .data = try w.upload(r, e.bytes), .scales = try w.upload(r, sc.bytes), .rows = rows, .cols = cols };
            },
            .u8 => {
                if (cols % 16 != 0) return error.UnsupportedVisionWeight;
                const e = try ck.expect(wname, .u8, &.{ rows, cols / 2 });
                const sc = try ck.expect(try std.fmt.bufPrint(&sb, "{s}.weight_scale", .{base}), .f8_e4m3, &.{ rows, cols / 16 });
                const s2 = try ck.expect(try std.fmt.bufPrint(&sb, "{s}.weight_scale_2", .{base}), .f32, &.{1});
                return .{ .kind = .nvfp4, .data = try w.upload(r, e.bytes), .scales = try w.upload(r, sc.bytes), .scale2 = @bitCast(std.mem.readInt(u32, s2.bytes[0..4], .little)), .rows = rows, .cols = cols };
            },
            else => return error.UnsupportedVisionWeight,
        }
    }

    /// Under `bf16` storage a packed projection is decoded into its own buffer and its codes released.
    fn widen(w: *Weights, r: *const hip.Runtime, s: hip.Stream, k: *const Kernels, l: Linear) !Linear {
        if (w.storage == .@"packed" or l.kind == .bf16) return l;
        const out = try w.alloc(r, Linear.bytes(.bf16, l.rows, l.cols));
        try k.decode(s, l, out);
        try s.synchronize();
        try w.release(l.data);
        try w.release(l.scales);
        return .{ .kind = .bf16, .data = out, .rows = l.rows, .cols = l.cols };
    }

    fn release(w: *Weights, ptr: u64) !void {
        for (w.buffers.items, 0..) |*b, i| if (b.base() == ptr) {
            w.bytes -= b.len;
            b.free();
            _ = w.buffers.swapRemove(i);
            return;
        };
        return error.UnknownVisionBuffer;
    }

    /// q, k and v rows of layer i as one [3 D, D] projection: their codes, or their bf16 rows, end to end.
    fn fused(w: *Weights, r: *const hip.Runtime, s: hip.Stream, k: *const Kernels, ck: *core.Checkpoint, nb: *[256]u8, i: usize, D: usize) !Linear {
        var parts: [3]Linear = undefined;
        for ([_][]const u8{ "attn.q_proj", "attn.k_proj", "attn.v_proj" }, &parts) |name, *p| p.* = try w.stored(r, ck, try layerName(nb, i, name, ""), D, D);
        defer for (parts) |p| {
            w.release(p.data) catch {};
            if (p.scales != 0) w.release(p.scales) catch {};
        };
        const kind = parts[0].kind;
        for (parts[1..]) |p| if (p.kind != kind or p.scale2 != parts[0].scale2) return error.UnsupportedVisionWeight;
        const code_bytes = switch (kind) {
            .bf16 => D * D * 2,
            .mxfp8 => D * D,
            .nvfp4 => D * D / 2,
        };
        const scale_bytes = switch (kind) {
            .bf16 => 0,
            .mxfp8 => D * D / 32,
            .nvfp4 => D * D / 16,
        };
        var out: Linear = .{ .kind = kind, .data = try w.alloc(r, 3 * code_bytes), .scale2 = parts[0].scale2, .rows = 3 * D, .cols = D };
        if (scale_bytes != 0) out.scales = try w.alloc(r, 3 * scale_bytes);
        for (parts, 0..) |p, j| {
            try copyDevice(r, s, out.data + j * code_bytes, p.data, code_bytes);
            if (scale_bytes != 0) try copyDevice(r, s, out.scales + j * scale_bytes, p.scales, scale_bytes);
        }
        try s.synchronize();
        return w.widen(r, s, k, out);
    }
};

fn copyDevice(r: *const hip.Runtime, s: hip.Stream, dst: u64, src: u64, n: usize) !void {
    try hip.runtime.check(r.api.hipMemcpyDtoDAsync(@ptrFromInt(dst), @ptrFromInt(src), n, s.handle));
}

fn layerName(buf: *[256]u8, i: usize, part: []const u8, tail: []const u8) ![]const u8 {
    return std.fmt.bufPrint(buf, "model.vision_tower.layers.{d}.{s}{s}", .{ i, part, tail });
}

/// One image's device buffers at `rows` patches, 256-byte aligned in one allocation.
pub const Scratch = struct {
    px: u64 = 0, // f32 [N, K]
    pxb: u64 = 0, // bf16 [N, K]
    h: u64 = 0, // f32 [N, D]: the residual; then the projection's bf16 rows [T, text]
    n: u64 = 0, // bf16 [N, D]: a norm's rows
    att: u64 = 0, // bf16 [N, D]; then the adapter's second rows [T, P]
    qkv: u64 = 0, // bf16 [N, 3 D]; then the adapter's first rows [T, P]
    mlp: u64 = 0, // bf16 [N, F]; then the merged rows [T, 4 D]
    acc: u64 = 0, // f32 [N, max(F, 3 D)]: the products' sums before their epilogues
    idx: u64 = 0, // i32 [N, 4]
    tw: u64 = 0, // f32 [N, 4]
    cs: u64 = 0, // bf16 [N, head_dim / 2]
    sn: u64 = 0,
    src: u64 = 0, // u32 [N]
    spans: u64 = 0, // u32 [windows + 1, 2]: the windows, then the whole image
    bytes: u64 = 0,

    pub fn of(c: *const VisionConfig, rows: u64) Scratch {
        const D: u64 = c.hidden_size;
        const F: u64 = c.intermediate_size;
        const half: u64 = c.headDim() / 2;
        var s: Scratch = .{};
        const parts = [_]struct { *u64, u64 }{
            .{ &s.px, rows * c.patchInputDim() * 4 }, .{ &s.pxb, rows * c.patchInputDim() * 2 },
            .{ &s.h, rows * D * 4 },                  .{ &s.n, rows * D * 2 },
            .{ &s.att, rows * D * 2 },                .{ &s.qkv, rows * 3 * D * 2 },
            .{ &s.mlp, rows * F * 2 },                .{ &s.acc, rows * @max(F, 3 * D) * 4 },
            .{ &s.idx, rows * 16 },                   .{ &s.tw, rows * 16 },
            .{ &s.cs, rows * half * 2 },              .{ &s.sn, rows * half * 2 },
            .{ &s.src, rows * 4 },                    .{ &s.spans, (rows + 1) * 8 },
        };
        for (parts) |p| {
            p[0].* = s.bytes;
            s.bytes += std.mem.alignForward(u64, p[1], 256);
        }
        return s;
    }

    fn at(s: Scratch, base: u64) Scratch {
        var out = s;
        inline for (.{ "px", "pxb", "h", "n", "att", "qkv", "mlp", "acc", "idx", "tw", "cs", "sn", "src", "spans" }) |f| @field(out, f) += base;
        return out;
    }
};

/// The bf16 rows a packed layer decodes into: its four projections side by side.
pub fn stagingBytes(c: *const VisionConfig) u64 {
    const D: u64 = c.hidden_size;
    const F: u64 = c.intermediate_size;
    return 2 * (4 * D * D + 2 * D * F) + 4 * 256;
}

/// Weight bytes of the tower under `storage`, for the 30B checkpoint's layout (MXFP8 attention and fc2, NVFP4 fc1).
pub fn weightBytes(c: *const VisionConfig, storage: Storage) u64 {
    const D: u64 = c.hidden_size;
    const F: u64 = c.intermediate_size;
    const P: u64 = c.projector_hidden_size;
    const small = 2 * (D * c.patchInputDim() + @as(u64, c.pos_emb_height) * c.pos_emb_width * D + 4 * D +
        P * c.out_hidden_size + P * P + @as(u64, c.text_hidden_size) * P);
    const vectors = 2 * (9 * D + F);
    const projections: u64 = switch (storage) {
        .bf16 => 2 * (4 * D * D + 2 * D * F),
        .@"packed" => Linear.bytes(.mxfp8, 4 * D, D) + Linear.bytes(.mxfp8, D, F) + Linear.bytes(.nvfp4, F, D),
    };
    return small + c.num_hidden_layers * (vectors + projections);
}

/// Device bytes: weights, the packed layer's staging, scratch at max_image_tokens and rocBLAS's 32 MiB.
pub fn deviceBytes(c: *const VisionConfig, storage: Storage) u64 {
    const staging: u64 = if (storage == .@"packed") stagingBytes(c) else 0;
    return weightBytes(c, storage) + staging + Scratch.of(c, @as(u64, c.max_image_tokens) * 4).bytes + hip.blas.workspace_bytes;
}

pub const Tower = struct {
    gpa: Allocator,
    r: *const hip.Runtime,
    s: hip.Stream,
    c: VisionConfig,
    w: Weights,
    k: Kernels,
    blas: hip.blas.Blas,
    staging: ?hip.DeviceBuffer = null,
    scratch: ?hip.DeviceBuffer = null,
    cap: u64 = 0,

    /// The tower over `dir`'s config and vision tensors on stream `s`; a checkpoint without vision_config is refused.
    pub fn open(gpa: Allocator, io: std.Io, r: *const hip.Runtime, s: hip.Stream, dir: []const u8, storage: Storage) !*Tower {
        const c = (try VisionConfig.loadFromDir(gpa, io, dir)) orelse return error.VisionNotInCheckpoint;
        const t = try gpa.create(Tower);
        errdefer gpa.destroy(t);
        var k = try Kernels.load(r);
        errdefer k.unload();
        var w = try Weights.load(gpa, io, r, s, &k, dir, &c, storage);
        errdefer w.deinit();
        var blas = try hip.blas.Blas.open(s);
        errdefer blas.close();
        t.* = .{ .gpa = gpa, .r = r, .s = s, .c = c, .w = w, .k = k, .blas = blas };
        if (storage == .@"packed") t.staging = try hip.DeviceBuffer.alloc(r, stagingBytes(&c));
        return t;
    }

    pub fn deinit(t: *Tower) void {
        t.s.synchronize() catch {};
        if (t.scratch) |*b| b.free();
        if (t.staging) |*b| b.free();
        t.blas.close();
        t.w.deinit();
        t.k.unload();
        const gpa = t.gpa;
        gpa.destroy(t);
    }

    /// The image tokens a grid of gh x gw patches gives.
    pub fn tokensOf(t: *const Tower, gh: u32, gw: u32) u32 {
        return (gh / t.c.merge_size) * (gw / t.c.merge_size);
    }

    /// Device bytes the tower holds now: weights, staging and the scratch of the largest image so far.
    pub fn heldBytes(t: *const Tower) u64 {
        const staging: u64 = if (t.staging) |b| b.len else 0;
        return t.w.bytes + staging + t.cap;
    }

    fn ensure(t: *Tower, rows: u64) !Scratch {
        const plan = Scratch.of(&t.c, rows);
        if (t.scratch == null or plan.bytes > t.cap) {
            try t.s.synchronize();
            if (t.scratch) |*b| b.free();
            t.scratch = null;
            t.cap = 0;
            t.scratch = try hip.DeviceBuffer.alloc(t.r, plan.bytes);
            t.cap = plan.bytes;
        }
        return plan.at(t.scratch.?.base());
    }

    /// The bf16 rows of `l`: its own under bf16 storage, else decoded into staging slot `slot`.
    fn rowsOf(t: *Tower, l: Linear, slot: u64) !u64 {
        if (l.kind == .bf16) return l.data;
        const at = t.staging.?.base() + slot;
        try t.k.decode(t.s, l, at);
        return at;
    }

    fn upload(t: *Tower, dst: u64, bytes: []const u8) !void {
        try hip.runtime.check(t.r.api.hipMemcpyHtoDAsync(@ptrFromInt(dst), bytes.ptr, bytes.len, t.s.handle));
    }

    /// One image's raster patches [gh gw, 1176] f32 to text rows bf16 at `out`; drains the stream, returns tokens.
    pub fn encode(t: *Tower, pixels: []const f32, gh: u32, gw: u32, out: u64) !u32 {
        const c = &t.c;
        var p = try vplan.Plan.init(t.gpa, c, gh, gw);
        defer p.deinit(t.gpa);
        const N: usize = p.rows();
        const T: usize = p.tokens();
        if (T > c.max_image_tokens) return error.TooManyImageTokens;
        const K: usize = c.patchInputDim();
        if (pixels.len != N * K) return error.InvalidVisionPixels;
        const D: usize = c.hidden_size;
        const F: usize = c.intermediate_size;
        const P: usize = c.projector_hidden_size;
        const H: usize = c.num_attention_heads;
        const hd: usize = c.headDim();
        const s = t.s;
        const a = try t.ensure(N);
        // the rows go in window order: every step before attention and after it is per row
        const px = try t.gpa.alloc(f32, N * K);
        defer t.gpa.free(px);
        for (p.perm, 0..) |orig, row| @memcpy(px[row * K ..][0..K], pixels[orig * K ..][0..K]);
        const spans = try t.gpa.alloc(u32, 2 * (p.windows.len + 1));
        defer t.gpa.free(spans);
        var longest: usize = 0;
        for (p.windows, 0..) |win, i| {
            spans[2 * i] = win.start;
            spans[2 * i + 1] = win.len;
            longest = @max(longest, win.len);
        }
        spans[2 * p.windows.len] = 0;
        spans[2 * p.windows.len + 1] = @intCast(N);
        errdefer s.synchronize() catch {};
        try t.upload(a.px, std.mem.sliceAsBytes(px));
        try t.upload(a.idx, std.mem.sliceAsBytes(p.tap_idx));
        try t.upload(a.tw, std.mem.sliceAsBytes(p.tap_w));
        try t.upload(a.cs, std.mem.sliceAsBytes(p.cos));
        try t.upload(a.sn, std.mem.sliceAsBytes(p.sin));
        try t.upload(a.src, std.mem.sliceAsBytes(p.merge_src));
        try t.upload(a.spans, std.mem.sliceAsBytes(spans));
        const whole = a.spans + p.windows.len * 8;

        const g = &t.blas;
        const k = &t.k;
        const eps = c.layer_norm_eps;
        try k.cast(s, a.px, a.pxb, N * K);
        try g.project(a.pxb, t.w.patch_w, a.n, N, D, K);
        try k.posAdd(s, a.n, t.w.pos, a.idx, a.tw, a.n, N, D);
        // the residual stays fp32: past layer 35 a few rows reach 10^5, where bf16 rows lose their other channels
        try k.layerNorm(s, a.n, t.w.ln_pre_w, t.w.ln_pre_b, a.h, N, D, eps, true);
        const scale: f32 = @floatCast(1.0 / @sqrt(@as(f64, @floatFromInt(hd))));
        const slot_proj: u64 = 3 * D * D * 2;
        const slot_fc1: u64 = slot_proj + D * D * 2;
        const slot_fc2: u64 = slot_fc1 + F * D * 2;
        for (t.w.layers, 0..) |l, i| {
            try k.layerNorm(s, a.h, l.norm1_w, l.norm1_b, a.n, N, D, eps, false);
            try g.projectF32(a.n, try t.rowsOf(l.qkv, 0), a.acc, N, 3 * D, D);
            try k.qkvRope(s, a.acc, l.qkv_b, a.cs, a.sn, a.qkv, N, H, hd);
            if (c.is_full_layer[i]) {
                try k.attention(s, a.qkv, whole, 1, N, a.att, H, scale);
            } else {
                try k.attention(s, a.qkv, a.spans, p.windows.len, longest, a.att, H, scale);
            }
            try g.projectF32(a.att, try t.rowsOf(l.proj, slot_proj), a.acc, N, D, D);
            try k.residual(s, a.h, a.acc, l.proj_b, N, D);
            try k.layerNorm(s, a.h, l.norm2_w, l.norm2_b, a.n, N, D, eps, false);
            try g.projectF32(a.n, try t.rowsOf(l.fc1, slot_fc1), a.acc, N, F, D);
            try k.biasGelu(s, a.acc, l.fc1_b, a.mlp, N, F);
            try g.projectF32(a.mlp, try t.rowsOf(l.fc2, slot_fc2), a.acc, N, D, F);
            try k.residual(s, a.h, a.acc, l.fc2_b, N, D);
        }
        try k.layerNorm(s, a.h, t.w.ln_post_w, t.w.ln_post_b, a.n, N, D, eps, false);
        try k.merge(s, a.n, a.src, a.mlp, T, D);
        try g.project(a.mlp, try t.rowsOf(t.w.ad1, 0), a.qkv, T, P, 4 * D);
        try k.gelu(s, a.qkv, T * P);
        try g.project(a.qkv, try t.rowsOf(t.w.ad2, 0), a.att, T, P, P);
        try k.gelu(s, a.att, T * P);
        try g.project(a.att, try t.rowsOf(t.w.proj, 0), a.h, T, c.text_hidden_size, P);
        try k.rms(s, a.h, out, T, c.text_hidden_size, c.perception_norm_eps);
        try s.synchronize();
        return @intCast(T);
    }
};

/// Copies a prefill chunk's image rows from the tower's `rows` [*, width] into its hidden rows `h` per `copies`.
pub fn spliceRows(r: *const hip.Runtime, s: hip.Stream, rows: u64, h: u64, width: usize, copies: []const splice.Copy) !void {
    const row_bytes: u64 = width * 2;
    for (copies) |cp| {
        if (cp.count == 0) continue;
        try copyDevice(r, s, h + cp.dst_row * row_bytes, rows + cp.src_row * row_bytes, cp.count * row_bytes);
    }
}

/// What the server reads of the tower: processor, image token, markers and limits (as cuda_vision.Offer).
pub const Offer = struct {
    pub const part_type = "image_url";
    pub const Marks = struct { open: u32, image: u32, close: u32 };
    pub const Limits = struct { image_tokens: u32, max_images: u32 };
    /// tokenizer.json's <|image_start|> and <|image_end|>, around image_token_id's run.
    pub const image_open: u32 = 200080;
    pub const image_close: u32 = 200081;

    tower: *Tower,
    io: std.Io,
    marks: Marks,
    mark_ids: [3]u32,
    limits: Limits,

    pub fn init(tower: *Tower, io: std.Io, limits: Limits) Offer {
        const image = tower.c.image_token_id;
        return .{
            .tower = tower,
            .io = io,
            .marks = .{ .open = image_open, .image = image, .close = image_close },
            .mark_ids = .{ image_open, image, image_close },
            .limits = .{ .image_tokens = @min(limits.image_tokens, tower.c.max_image_tokens), .max_images = limits.max_images },
        };
    }

    /// The server's processor (on the HTTP thread): media.zig's resize and patches, at most `max_tokens` tokens.
    pub fn prepare(o: *Offer, a: Allocator, bytes: []const u8, max_tokens: u32) !media.PreparedImage {
        return media.prepareImage(o.io, a, &o.tower.c, bytes, @min(max_tokens, o.limits.image_tokens));
    }

    pub fn explain(err: anyerror) ?[]const u8 {
        return switch (err) {
            error.ImageTooSmall => "the image is too small for Muse Glimmer 1.5's 28-pixel merge blocks",
            error.TooManyImageTokens => "the request's images exceed Muse Glimmer 1.5's image token budget: send fewer or smaller images",
            error.ImageRowsMismatch, error.ImageRowsOverlap => "an image's placeholder tokens do not match its rows: send images as image_url parts",
            else => null,
        };
    }
};

test "weightBytes: the 30B checkpoint's tower is 3,843,691,520 bytes in bf16 (as CUDA uploads) and 1.73 GB packed" {
    const c: VisionConfig = .{};
    try std.testing.expectEqual(@as(u64, 3_843_691_520), weightBytes(&c, .bf16));
    try std.testing.expectEqual(@as(u64, 1_730_769_920), weightBytes(&c, .@"packed"));
}

test "Scratch: every buffer 256-byte aligned and inside the allocation, the spans table holds every window" {
    const c: VisionConfig = .{};
    const s = Scratch.of(&c, 16384);
    inline for (.{ "px", "pxb", "h", "n", "att", "qkv", "mlp", "acc", "idx", "tw", "cs", "sn", "src", "spans" }) |f| {
        try std.testing.expectEqual(@as(u64, 0), @field(s, f) % 256);
        try std.testing.expect(@field(s, f) < s.bytes);
    }
    // the projection's bf16 rows [T, text] fit in the residual; the merged rows [T, 4 D] in mlp
    try std.testing.expect(16384 / 4 * @as(u64, c.text_hidden_size) * 2 <= s.n - s.h);
    try std.testing.expect(16384 / 4 * 4 * @as(u64, c.hidden_size) * 2 <= s.acc - s.mlp);
}

test "Linear.bytes: MXFP8 one byte and a scale per 32, NVFP4 half a byte and a scale per 16" {
    try std.testing.expectEqual(@as(usize, 1536 * 1536 + 1536 * 48), Linear.bytes(.mxfp8, 1536, 1536));
    try std.testing.expectEqual(@as(usize, 8960 * 768 + 8960 * 96), Linear.bytes(.nvfp4, 8960, 1536));
}

test {
    _ = &Offer.prepare;
    _ = &spliceRows;
    _ = @import("hip_vision_kernels.zig");
    _ = vplan;
    _ = splice;
}
