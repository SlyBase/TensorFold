//! Muse Glimmer 1.5's image tower, adapter, projection and perception norm on CUDA: patches [gh gw, 1176] f32
//! to the text model's rows [gh gw / 4, text hidden] bf16, over cuda.vit's GEMMs, norms and full attention.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const VisionConfig = @import("vision_config.zig").VisionConfig;
const vplan = @import("vision_plan.zig");
pub const splice = @import("vision_splice.zig");
pub const media = @import("media.zig");
pub const Config = VisionConfig;

const vit = cuda.vit;
const Allocator = std.mem.Allocator;
const DType = core.checkpoint.DType;

/// The tensor families the tower reads; the text loader skips them.
pub const prefixes = [_][]const u8{ "model.vision_tower.", "model.vision_adapter.", "model.vision_projection." };
/// Plans of past image sizes kept by vit.Gemms before they go.
pub const max_plans = 48;

pub const Layer = struct {
    norm1_w: u64,
    norm1_b: u64,
    qkv_w: u64, // [3 D, D]: q, k, v rows
    qkv_b: u64,
    proj_w: u64,
    proj_b: u64,
    norm2_w: u64,
    norm2_b: u64,
    fc1_w: u64,
    fc1_b: u64,
    fc2_w: u64,
    fc2_b: u64,
};

/// The tower's weights on the device, every projection in bf16 (MXFP8 and NVFP4 decoded at load).
pub const Weights = struct {
    gpa: Allocator,
    buffers: std.ArrayList(cuda.DeviceBuffer) = .empty,
    bytes: u64 = 0,
    patch_w: u64 = 0,
    pos: u64 = 0,
    ln_pre_w: u64 = 0,
    ln_pre_b: u64 = 0,
    ln_post_w: u64 = 0,
    ln_post_b: u64 = 0,
    layers: []Layer = &.{},
    ad1: u64 = 0,
    ad2: u64 = 0,
    proj: u64 = 0,

    pub fn deinit(w: *Weights) void {
        for (w.buffers.items) |*b| b.free();
        w.buffers.deinit(w.gpa);
        w.gpa.free(w.layers);
        w.* = undefined;
    }

    fn upload(w: *Weights, d: *const cuda.Driver, bytes: []const u8) !u64 {
        var b = try cuda.DeviceBuffer.fromHost(d, bytes);
        errdefer b.free();
        try w.buffers.append(w.gpa, b);
        w.bytes += bytes.len;
        return b.ptr;
    }

    pub fn load(gpa: Allocator, io: std.Io, d: *const cuda.Driver, dir: []const u8, c: *const VisionConfig) !Weights {
        var ck = try core.Checkpoint.openModelPrefixes(gpa, io, dir, &prefixes);
        defer ck.close();
        var w: Weights = .{ .gpa = gpa };
        errdefer w.deinit();
        const D: usize = c.hidden_size;
        const F: usize = c.intermediate_size;
        const P: usize = c.projector_hidden_size;
        if (c.out_hidden_size != 4 * D) return error.UnsupportedVisionConfig;
        const host = try gpa.alloc(u16, @max(F * D, @max(3 * D * D, @max(P * c.out_hidden_size, c.text_hidden_size * P))));
        defer gpa.free(host);
        var nb: [256]u8 = undefined;
        w.patch_w = try w.upload(d, (try ck.expect("model.vision_tower.patch_embedder.patch_embedding.weight", .bf16, &.{ D, c.patchInputDim() })).bytes);
        w.pos = try w.upload(d, (try ck.expect("model.vision_tower.patch_embedder.position_embedding_table.weight", .bf16, &.{ @as(usize, c.pos_emb_height) * c.pos_emb_width, D })).bytes);
        w.ln_pre_w = try w.vec(d, &ck, "model.vision_tower.ln_pre.weight", D);
        w.ln_pre_b = try w.vec(d, &ck, "model.vision_tower.ln_pre.bias", D);
        w.ln_post_w = try w.vec(d, &ck, "model.vision_tower.ln_post.weight", D);
        w.ln_post_b = try w.vec(d, &ck, "model.vision_tower.ln_post.bias", D);
        w.layers = try gpa.alloc(Layer, c.num_hidden_layers);
        if (D > 4096) return error.UnsupportedVisionConfig;
        for (w.layers, 0..) |*l, i| {
            var qkv_b: [3 * 4096]u16 = undefined;
            for ([_][]const u8{ "attn.q_proj", "attn.k_proj", "attn.v_proj" }, 0..) |part, j| {
                try linear(&ck, try layerName(&nb, i, part, ""), host[j * D * D ..][0 .. D * D], D, D);
                const b = try ck.expect(try layerName(&nb, i, part, ".bias"), .bf16, &.{D});
                @memcpy(std.mem.sliceAsBytes(qkv_b[j * D ..][0..D]), b.bytes);
            }
            l.qkv_w = try w.upload(d, std.mem.sliceAsBytes(host[0 .. 3 * D * D]));
            l.qkv_b = try w.upload(d, std.mem.sliceAsBytes(qkv_b[0 .. 3 * D]));
            try linear(&ck, try layerName(&nb, i, "attn.proj", ""), host[0 .. D * D], D, D);
            l.proj_w = try w.upload(d, std.mem.sliceAsBytes(host[0 .. D * D]));
            try linear(&ck, try layerName(&nb, i, "mlp.fc1", ""), host[0 .. F * D], F, D);
            l.fc1_w = try w.upload(d, std.mem.sliceAsBytes(host[0 .. F * D]));
            try linear(&ck, try layerName(&nb, i, "mlp.fc2", ""), host[0 .. D * F], D, F);
            l.fc2_w = try w.upload(d, std.mem.sliceAsBytes(host[0 .. D * F]));
            l.proj_b = try w.vec(d, &ck, try layerName(&nb, i, "attn.proj", ".bias"), D);
            l.fc1_b = try w.vec(d, &ck, try layerName(&nb, i, "mlp.fc1", ".bias"), F);
            l.fc2_b = try w.vec(d, &ck, try layerName(&nb, i, "mlp.fc2", ".bias"), D);
            l.norm1_w = try w.vec(d, &ck, try layerName(&nb, i, "norm1", ".weight"), D);
            l.norm1_b = try w.vec(d, &ck, try layerName(&nb, i, "norm1", ".bias"), D);
            l.norm2_w = try w.vec(d, &ck, try layerName(&nb, i, "norm2", ".weight"), D);
            l.norm2_b = try w.vec(d, &ck, try layerName(&nb, i, "norm2", ".bias"), D);
        }
        try linear(&ck, "model.vision_adapter.fc1", host[0 .. P * c.out_hidden_size], P, c.out_hidden_size);
        w.ad1 = try w.upload(d, std.mem.sliceAsBytes(host[0 .. P * c.out_hidden_size]));
        try linear(&ck, "model.vision_adapter.fc2", host[0 .. P * P], P, P);
        w.ad2 = try w.upload(d, std.mem.sliceAsBytes(host[0 .. P * P]));
        try linear(&ck, "model.vision_projection", host[0 .. c.text_hidden_size * P], c.text_hidden_size, P);
        w.proj = try w.upload(d, std.mem.sliceAsBytes(host[0 .. @as(usize, c.text_hidden_size) * P]));
        if (ck.unused() != 0) return error.UnexpectedTensor;
        ck.release();
        return w;
    }

    fn vec(w: *Weights, d: *const cuda.Driver, ck: *core.Checkpoint, name: []const u8, n: usize) !u64 {
        return w.upload(d, (try ck.expect(name, .bf16, &.{n})).bytes);
    }
};

fn layerName(buf: *[256]u8, i: usize, part: []const u8, tail: []const u8) ![]const u8 {
    return std.fmt.bufPrint(buf, "model.vision_tower.layers.{d}.{s}{s}", .{ i, part, tail });
}

/// `base`.weight [rows, cols] to bf16 in `out`: bf16 as stored, MXFP8 (e4m3 + weight_scale_inv e8m0 / 32) or
/// W4A16 NVFP4 (packed e2m1 + weight_scale e4m3 / 16 + weight_scale_2), refusing any other layout.
fn linear(ck: *core.Checkpoint, base: []const u8, out: []u16, rows: usize, cols: usize) !void {
    var b: [256]u8 = undefined;
    const wname = try std.fmt.bufPrint(&b, "{s}.weight", .{base});
    const t = try ck.get(wname);
    switch (t.dtype) {
        .bf16 => {
            const e = try ck.expect(wname, .bf16, &.{ rows, cols });
            @memcpy(std.mem.sliceAsBytes(out), e.bytes);
        },
        .f8_e4m3 => {
            const e = try ck.expect(wname, .f8_e4m3, &.{ rows, cols });
            var sb: [256]u8 = undefined;
            const s = try ck.expect(try std.fmt.bufPrint(&sb, "{s}.weight_scale_inv", .{base}), .u8, &.{ rows, cols / 32 });
            try vplan.mxfp8(out, e.bytes, s.bytes, rows, cols);
        },
        .u8 => {
            const e = try ck.expect(wname, .u8, &.{ rows, cols / 2 });
            var sb: [256]u8 = undefined;
            const s = try ck.expect(try std.fmt.bufPrint(&sb, "{s}.weight_scale", .{base}), .f8_e4m3, &.{ rows, cols / 16 });
            const s2 = try ck.expect(try std.fmt.bufPrint(&sb, "{s}.weight_scale_2", .{base}), .f32, &.{1});
            const scale2: f32 = @bitCast(std.mem.readInt(u32, s2.bytes[0..4], .little));
            try vplan.nvfp4(out, e.bytes, s.bytes, scale2, rows, cols);
        },
        else => return error.UnsupportedVisionWeight,
    }
}

/// muse_glimmer_vision.cu's launches.
pub const Kernels = struct {
    mod: cuda.Module,
    pos_add_fn: cuda.Function,
    rope_fn: cuda.Function,
    merge_fn: cuda.Function,
    norm_from_f32_fn: cuda.Function,
    norm_to_f32_fn: cuda.Function,
    residual_fn: cuda.Function,

    const threads = 256;
    /// The LayerNorm rows' widest: 256 threads of 8.
    pub const norm_most = 8 * threads;

    pub fn load(d: *const cuda.Driver) !Kernels {
        if (!cuda.kernels.available) return error.BuiltWithoutKernels;
        var mod = try cuda.Module.load(d, cuda.kernels.muse_glimmer_vision);
        errdefer mod.unload();
        return .{
            .mod = mod,
            .pos_add_fn = try mod.function("tf_mgv_pos_add"),
            .rope_fn = try mod.function("tf_mgv_rope"),
            .merge_fn = try mod.function("tf_mgv_merge"),
            .norm_from_f32_fn = try mod.function("tf_mgv_layer_norm_f32"),
            .norm_to_f32_fn = try mod.function("tf_mgv_layer_norm_to_f32"),
            .residual_fn = try mod.function("tf_mgv_residual"),
        };
    }

    pub fn unload(k: *Kernels) void {
        k.mod.unload();
    }

    /// o [rows, d] = bf16(x + bf16(sum of the four taps idx/w [rows, 4] into table [*, d])); x may be o.
    pub fn posAdd(k: *const Kernels, s: cuda.Stream, x: u64, table: u64, idx: u64, w: u64, o: u64, rows: usize, d: usize) !void {
        if (rows == 0) return;
        var a: cuda.Args = .{};
        for ([_]u64{ x, table, idx, w, o }) |p| a.add(p);
        a.add(@as(i32, @intCast(d)));
        try cuda.launch.launch(k.pos_add_fn, .{ .grid = .{ .x = @intCast(rows), .y = @intCast((d + threads - 1) / threads) }, .block = .{ .x = threads } }, s, &a);
    }

    /// qkv [rows, 3 heads dim]'s q and k heads rotated in place by bf16 cos and sin [rows, dim / 2].
    pub fn ropeQk(k: *const Kernels, s: cuda.Stream, qkv: u64, cs: u64, sn: u64, rows: usize, heads: usize, dim: usize) !void {
        if (rows == 0) return;
        if (dim % 2 != 0) return error.RowShape;
        var a: cuda.Args = .{};
        for ([_]u64{ qkv, cs, sn }) |p| a.add(p);
        a.add(@as(i32, @intCast(heads)));
        a.add(@as(i32, @intCast(dim)));
        try cuda.launch.launch(k.rope_fn, .{ .grid = .{ .x = @intCast(rows) }, .block = .{ .x = threads } }, s, &a);
    }

    /// y [rows, d] = LayerNorm(x) w + b: x fp32 and y bf16 (`to_f32` false), or x bf16 and y fp32 (true).
    pub fn layerNorm(k: *const Kernels, s: cuda.Stream, x: u64, w: u64, b: u64, y: u64, rows: usize, d: usize, eps: f32, to_f32: bool) !void {
        if (rows == 0) return;
        if (d > norm_most) return error.RowShape;
        var a: cuda.Args = .{};
        for ([_]u64{ x, w, b, y }) |p| a.add(p);
        a.add(@as(i32, @intCast(d)));
        a.add(eps);
        try cuda.launch.launch(if (to_f32) k.norm_to_f32_fn else k.norm_from_f32_fn, .{ .grid = .{ .x = @intCast(rows) }, .block = .{ .x = threads } }, s, &a);
    }

    /// h [rows, n] fp32 += acc [rows, n] fp32 + b [n] bf16.
    pub fn residual(k: *const Kernels, s: cuda.Stream, h: u64, acc: u64, b: u64, rows: usize, n: usize) !void {
        if (rows == 0) return;
        var a: cuda.Args = .{};
        for ([_]u64{ h, acc, b }) |p| a.add(p);
        a.add(@as(i32, @intCast(n)));
        try cuda.launch.launch(k.residual_fn, .{ .grid = .{ .x = @intCast(rows), .y = @intCast((n + threads - 1) / threads) }, .block = .{ .x = threads } }, s, &a);
    }

    /// y [rows, 4 c] = the 2 x 2 merge's channel-major fold of x's rows src [4 rows].
    pub fn merge(k: *const Kernels, s: cuda.Stream, x: u64, src: u64, y: u64, rows: usize, c: usize) !void {
        if (rows == 0) return;
        var a: cuda.Args = .{};
        for ([_]u64{ x, src, y }) |p| a.add(p);
        a.add(@as(i32, @intCast(c)));
        try cuda.launch.launch(k.merge_fn, .{ .grid = .{ .x = @intCast(rows) }, .block = .{ .x = threads } }, s, &a);
    }
};

/// One image's device buffers at `rows` patches, 256-byte aligned in one allocation.
const Scratch = struct {
    px: u64 = 0, // f32 [N, K]
    pxb: u64 = 0, // bf16 [N, K]
    h: u64 = 0, // f32 [N, D]: the residual; then the projection's bf16 rows [T, text]
    n: u64 = 0, // bf16 [N, D]: a norm's rows
    att: u64 = 0, // bf16 [N, D]; then the adapter's second rows [T, P]
    qkv: u64 = 0, // bf16 [N, 3 D]; then the adapter's first rows [T, P]
    mlp: u64 = 0, // bf16 [N, F]; then the merged rows [T, 4 D]
    acc: u64 = 0, // f32 [N, F]: the residual projections' sums, and vit.linear's when cuBLASLt cannot fuse the bias
    idx: u64 = 0, // i32 [N, 4]
    tw: u64 = 0, // f32 [N, 4]
    cs: u64 = 0, // bf16 [N, head_dim / 2]
    sn: u64 = 0,
    src: u64 = 0, // u32 [N]
    bytes: u64 = 0,

    fn of(c: *const VisionConfig, rows: u64) Scratch {
        const D: u64 = c.hidden_size;
        const F: u64 = c.intermediate_size;
        const half: u64 = c.headDim() / 2;
        var s: Scratch = .{};
        const parts = [_]struct { *u64, u64 }{
            .{ &s.px, rows * c.patchInputDim() * 4 }, .{ &s.pxb, rows * c.patchInputDim() * 2 },
            .{ &s.h, rows * D * 4 },                  .{ &s.n, rows * D * 2 },
            .{ &s.att, rows * D * 2 },                .{ &s.qkv, rows * 3 * D * 2 },
            .{ &s.mlp, rows * F * 2 },                .{ &s.acc, rows * F * 4 },
            .{ &s.idx, rows * 16 },                   .{ &s.tw, rows * 16 },
            .{ &s.cs, rows * half * 2 },              .{ &s.sn, rows * half * 2 },
            .{ &s.src, rows * 4 },
        };
        for (parts) |p| {
            p[0].* = s.bytes;
            s.bytes += std.mem.alignForward(u64, p[1], 256);
        }
        return s;
    }

    fn at(s: Scratch, base: u64) Scratch {
        var out = s;
        inline for (.{ "px", "pxb", "h", "n", "att", "qkv", "mlp", "acc", "idx", "tw", "cs", "sn", "src" }) |f| @field(out, f) += base;
        return out;
    }
};

/// The device bytes the tower takes: its bf16 weights, one image's scratch at max_image_tokens, and vit.Gemms'
/// workspace (cuda/vit.zig's 32 MiB).
pub fn deviceBytes(c: *const VisionConfig) u64 {
    const D: u64 = c.hidden_size;
    const F: u64 = c.intermediate_size;
    const P: u64 = c.projector_hidden_size;
    const layer = 4 * D * D + 2 * D * F + 9 * D + F;
    const elems = D * c.patchInputDim() + @as(u64, c.pos_emb_height) * c.pos_emb_width * D + 4 * D + c.num_hidden_layers * layer +
        P * c.out_hidden_size + P * P + @as(u64, c.text_hidden_size) * P;
    return 2 * elems + Scratch.of(c, @as(u64, c.max_image_tokens) * 4).bytes + (32 << 20);
}

/// deviceBytes for `dir`'s config; 0 for a checkpoint without vision_config.
pub fn openBytes(a: Allocator, io: std.Io, dir: []const u8) !u64 {
    const c = (try VisionConfig.loadFromDir(a, io, dir)) orelse return 0;
    return deviceBytes(&c);
}

pub const Tower = struct {
    gpa: Allocator,
    d: *const cuda.Driver,
    c: VisionConfig,
    w: Weights,
    vk: vit.Kernels,
    att: vit.Attention,
    norms: cuda.norms.Norms,
    gemms: vit.Gemms,
    own: Kernels,
    scratch: ?cuda.DeviceBuffer = null,
    cap: u64 = 0,

    /// The tower over `dir`'s config and vision tensors; null-free: a checkpoint without vision_config is refused.
    pub fn open(gpa: Allocator, io: std.Io, d: *const cuda.Driver, dir: []const u8) !*Tower {
        const c = (try VisionConfig.loadFromDir(gpa, io, dir)) orelse return error.VisionNotInCheckpoint;
        const t = try gpa.create(Tower);
        errdefer gpa.destroy(t);
        var w = try Weights.load(gpa, io, d, dir, &c);
        errdefer w.deinit();
        var vk = try vit.Kernels.load(d);
        errdefer vk.unload();
        var att = try vit.Attention.load(d);
        errdefer att.unload();
        var norms = try cuda.norms.Norms.load(d);
        errdefer norms.unload();
        var gemms = try vit.Gemms.init(gpa, d);
        errdefer gemms.deinit();
        const own = try Kernels.load(d);
        t.* = .{ .gpa = gpa, .d = d, .c = c, .w = w, .vk = vk, .att = att, .norms = norms, .gemms = gemms, .own = own };
        return t;
    }

    pub fn deinit(t: *Tower) void {
        if (t.scratch) |*b| b.free();
        t.own.unload();
        t.gemms.deinit();
        t.norms.unload();
        t.att.unload();
        t.vk.unload();
        t.w.deinit();
        const gpa = t.gpa;
        gpa.destroy(t);
    }

    /// The image tokens a grid of gh x gw patches gives.
    pub fn tokensOf(t: *const Tower, gh: u32, gw: u32) u32 {
        return (gh / t.c.merge_size) * (gw / t.c.merge_size);
    }

    fn ensure(t: *Tower, s: cuda.Stream, rows: u64) !Scratch {
        const plan = Scratch.of(&t.c, rows);
        if (t.scratch == null or plan.bytes > t.cap) {
            try s.synchronize();
            if (t.scratch) |*b| b.free();
            t.scratch = null;
            t.scratch = try cuda.DeviceBuffer.alloc(t.d, plan.bytes);
            t.cap = plan.bytes;
        }
        return plan.at(t.scratch.?.ptr);
    }

    /// One image's patches [gh gw, patchInputDim] f32 (raster order, media.zig's) to rows [tokens, text hidden]
    /// bf16 at `out` on `s`; returns the token count. The stream is drained before it returns.
    pub fn encode(t: *Tower, s: cuda.Stream, pixels: []const f32, gh: u32, gw: u32, out: u64) !u32 {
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

        if (t.gemms.plans.count() >= max_plans) {
            try s.synchronize();
            var it = t.gemms.plans.valueIterator();
            while (it.next()) |l| l.deinit();
            t.gemms.plans.clearRetainingCapacity();
        }
        const a = try t.ensure(s, N);
        // the rows go in window order: every step before attention and after it is per row
        const px = try t.gpa.alloc(f32, N * K);
        defer t.gpa.free(px);
        for (p.perm, 0..) |orig, r| @memcpy(px[r * K ..][0..K], pixels[orig * K ..][0..K]);
        try cuda.copy_source.enqueue(t.d, a.px, std.mem.sliceAsBytes(px), s);
        try cuda.copy_source.enqueue(t.d, a.idx, std.mem.sliceAsBytes(p.tap_idx), s);
        try cuda.copy_source.enqueue(t.d, a.tw, std.mem.sliceAsBytes(p.tap_w), s);
        try cuda.copy_source.enqueue(t.d, a.cs, std.mem.sliceAsBytes(p.cos), s);
        try cuda.copy_source.enqueue(t.d, a.sn, std.mem.sliceAsBytes(p.sin), s);
        try cuda.copy_source.enqueue(t.d, a.src, std.mem.sliceAsBytes(p.merge_src), s);

        const g = &t.gemms;
        const vk = &t.vk;
        const eps = c.layer_norm_eps;
        try vk.cast(s, a.px, a.pxb, N * K);
        try g.run(s, a.pxb, t.w.patch_w, a.n, N, D, K, .bf16);
        try t.own.posAdd(s, a.n, t.w.pos, a.idx, a.tw, a.n, N, D);
        // the residual stays fp32: past layer 35 a few rows reach 10^5, where bf16 rows lose their other channels
        try t.own.layerNorm(s, a.n, t.w.ln_pre_w, t.w.ln_pre_b, a.h, N, D, eps, true);
        const scale: f32 = @floatCast(1.0 / @sqrt(@as(f64, @floatFromInt(hd))));
        for (t.w.layers, 0..) |l, i| {
            try t.own.layerNorm(s, a.h, l.norm1_w, l.norm1_b, a.n, N, D, eps, false);
            try vit.linear(g, vk, s, a.acc, a.n, l.qkv_w, l.qkv_b, a.qkv, N, 3 * D, D);
            try t.own.ropeQk(s, a.qkv, a.cs, a.sn, N, H, hd);
            if (c.is_full_layer[i]) {
                try t.att.full(s, a.qkv, a.att, N, H, hd, scale);
            } else for (p.windows) |win| {
                try t.att.full(s, a.qkv + @as(u64, win.start) * 3 * D * 2, a.att + @as(u64, win.start) * D * 2, win.len, H, hd, scale);
            }
            try g.run(s, a.att, l.proj_w, a.acc, N, D, D, .f32);
            try t.own.residual(s, a.h, a.acc, l.proj_b, N, D);
            try t.own.layerNorm(s, a.h, l.norm2_w, l.norm2_b, a.n, N, D, eps, false);
            try vit.linearAct(g, vk, s, a.acc, a.n, l.fc1_w, l.fc1_b, a.mlp, N, F, D, null, a.mlp, .gelu);
            try g.run(s, a.mlp, l.fc2_w, a.acc, N, D, F, .f32);
            try t.own.residual(s, a.h, a.acc, l.fc2_b, N, D);
        }
        try t.own.layerNorm(s, a.h, t.w.ln_post_w, t.w.ln_post_b, a.n, N, D, eps, false);
        try t.own.merge(s, a.n, a.src, a.mlp, T, D);
        try g.run(s, a.mlp, t.w.ad1, a.qkv, T, P, 4 * D, .bf16);
        try vk.pointwise(s, a.qkv, null, a.qkv, T * P, .gelu);
        try g.run(s, a.qkv, t.w.ad2, a.att, T, P, P, .bf16);
        try vk.pointwise(s, a.att, null, a.att, T * P, .gelu);
        try g.run(s, a.att, t.w.proj, a.h, T, c.text_hidden_size, P, .bf16);
        try t.norms.rms(s, a.h, .bf16, null, out, .bf16, T, c.text_hidden_size, c.perception_norm_eps);
        try s.synchronize();
        return @intCast(T);
    }
};

/// Copies a prefill chunk's image rows from the tower's output `rows` [*, width] bf16 into the chunk's
/// hidden rows `h` [chunk rows, width] bf16 on `s`: `copies` from vision_splice.chunkCopies.
pub fn spliceRows(d: *const cuda.Driver, s: cuda.Stream, rows: u64, h: u64, width: usize, copies: []const splice.Copy) !void {
    const row_bytes: u64 = width * 2;
    for (copies) |cp| {
        if (cp.count == 0) continue;
        try d.check(d.api.cuMemcpyDtoDAsync_v2(h + cp.dst_row * row_bytes, rows + cp.src_row * row_bytes, cp.count * row_bytes, s.handle), "cuMemcpyDtoDAsync");
    }
}

/// What the server reads of the tower (native/cuda_vision_offer.zig): the processor, the image token and the
/// markers the server writes around each image's placeholder run, and the request limits.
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

test "deviceBytes: the 30B checkpoint's tower weights are 3,843,691,520 bf16 bytes (as Weights.load uploads)" {
    const c: VisionConfig = .{};
    const scratch = Scratch.of(&c, 4096 * 4).bytes;
    try std.testing.expectEqual(@as(u64, 3_843_691_520), deviceBytes(&c) - scratch - (32 << 20));
}

test {
    _ = vplan;
    _ = splice;
}
