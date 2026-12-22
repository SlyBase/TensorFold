//! Flash Next HIP vision tower and request-owned image rows + M-RoPE positions (Qwen4 / Qwen-VL).
const std = @import("std");
const builtin = @import("builtin");
const hip = @import("hip");
const core = @import("core");
const api = @import("engine_api");
const lanes = @import("lanes");
const shared = @import("qwen_hip_vision");
const CancelCheck = @import("lanes").stream.CancelCheck;
const cancels = @import("hip_serve").cancel;
const vl = core.qwen_vl;
const vision_rows = @import("vision_rows.zig");
const vision_cache = @import("vision_cache.zig");

/// Borrowed device pointers for one image-bearing stream's forward and MTP head passes.
pub const MediaView = @import("media.zig").MediaView;

/// TF_R1_VCACHE. Unset or 0: unchanged path. 1: the 0023 port (images inside a restored prompt-cache prefix
/// are not encoded; needs the prompt cache, which restores KV). enc: encoder-output cache only (no KV reuse).
pub const VcacheMode = enum { off, prefix, enc };

pub fn vcacheMode() VcacheMode {
    const raw = std.c.getenv("TF_R1_VCACHE") orelse return .off;
    const s = std.mem.span(raw);
    if (std.mem.eql(u8, s, "1")) return .prefix;
    if (std.mem.eql(u8, s, "enc")) return .enc;
    return .off;
}

fn envUsize(name: [*:0]const u8, default: usize) usize {
    const raw = std.c.getenv(name) orelse return default;
    return std.fmt.parseInt(usize, std.mem.span(raw), 10) catch default;
}

pub const Vision = struct {
    gpa: std.mem.Allocator,
    io: std.Io,
    c: vl.Config,
    video_token: ?u32,
    limits: api.VisionOpen,
    markers: [3]u32,
    tower: *shared.Tower,
    /// Host-side encoder-output cache (TF_R1_VCACHE=enc only); null in every other mode.
    enc: ?vision_cache.Cache = null,
    enc_params: vision_cache.Key = @splat(0),
    pub const explain = vl.geometry.problem;

    pub fn config(a: std.mem.Allocator, io: std.Io, dir: []const u8) !struct { c: vl.Config, video_token: ?u32 } {
        var arena = std.heap.ArenaAllocator.init(a);
        defer arena.deinit();
        const aa = arena.allocator();
        const cfg = try read(aa, io, dir, "config.json") orelse return error.NoQwenVision;
        if (!api.visionDeclared(aa, cfg)) return error.NoQwenVision;
        const c = try vl.Config.parse(
            aa,
            cfg,
            try read(aa, io, dir, "preprocessor_config.json"),
            try read(aa, io, dir, "processor_config.json"),
        ) orelse return error.UnsupportedQwenVision;
        const video = try checkTextRope(aa, cfg);
        return .{ .c = c, .video_token = video };
    }

    pub fn patchCapacity(limits: api.VisionOpen) !usize {
        if (limits.image_tokens == 0 or limits.image_tokens > shared.max_patches / 4 or limits.max_images == 0 or limits.max_images > 64)
            return error.BadImageLimits;
        return @as(usize, limits.image_tokens) * 4;
    }

    pub fn bytes(c: vl.Config, limits: api.VisionOpen) !usize {
        const capacity = try patchCapacity(limits);
        return try shared.weightBytes(c) + try shared.scratchBytes(c, capacity);
    }

    pub fn open(
        a: std.mem.Allocator,
        io: std.Io,
        r: *const hip.Runtime,
        s: hip.Stream,
        lib: *const hip.Launcher,
        dir: []const u8,
        width: usize,
        vocab: usize,
        limits: api.VisionOpen,
    ) !*Vision {
        const capacity = try patchCapacity(limits);
        const parsed = try config(a, io, dir);
        const c = parsed.c;
        try shared.check(c);
        if (c.out_hidden != width) return error.UnsupportedQwenVision;
        var marks: [4]u32 = undefined;
        var count: usize = 0;
        for ([_]?u32{ c.image_token, parsed.video_token, c.vision_start, c.vision_end }) |mk| if (mk) |id| {
            marks[count] = id;
            count += 1;
        };
        for (marks[0..count], 0..) |id, i| {
            if (id >= vocab) return error.UnsupportedQwenVision;
            for (marks[0..i]) |prior| if (prior == id) return error.UnsupportedQwenVision;
        }
        const v = try a.create(Vision);
        errdefer a.destroy(v);
        v.* = .{
            .gpa = a,
            .io = io,
            .c = c,
            .video_token = parsed.video_token,
            .limits = limits,
            .markers = .{ c.vision_start, c.image_token, c.vision_end },
            .tower = try shared.Tower.init(a, io, r, s, lib, dir, c, capacity),
        };
        if (vcacheMode() == .enc) {
            const mb = envUsize("TF_R1_VCACHE_MB", 256);
            v.enc = vision_cache.Cache.init(a, io, mb << 20, envUsize("TF_R1_VCACHE_N", 64));
            v.enc_params = vision_cache.paramsDigest(&.{
                dir,
                std.mem.asBytes(&c.out_hidden),
                std.mem.asBytes(&c.patch),
                std.mem.asBytes(&c.merge),
                std.mem.asBytes(&c.temporal),
                std.mem.asBytes(&limits.image_tokens),
                std.mem.asBytes(&limits.max_images),
            });
        }
        return v;
    }

    pub fn openOptional(
        a: std.mem.Allocator,
        io: std.Io,
        r: *const hip.Runtime,
        s: hip.Stream,
        lib: *const hip.Launcher,
        dir: []const u8,
        width: usize,
        vocab: usize,
        limits: ?api.VisionOpen,
        world: usize,
        bf16: bool,
    ) !?*Vision {
        const tower = if (limits == null) false else if (config(a, io, dir)) |_| true else |err| switch (err) {
            error.NoQwenVision => false,
            else => return err,
        };
        if (!try api.visionGate(limits != null, tower)) return null;
        if (world > 1) return error.VisionTensorParallelUnsupported;
        if (!bf16) return error.VisionRequiresBf16;
        return try open(a, io, r, s, lib, dir, width, vocab, limits.?);
    }

    pub fn deinit(v: *Vision) void {
        if (v.enc) |*e| e.deinit();
        v.tower.deinit();
        v.gpa.destroy(v);
    }

    pub fn prepare(v: *const Vision, a: std.mem.Allocator, bytes_: []const u8, max_tokens: u32) !vl.geometry.Prepared {
        return vl.geometry.prepare(v.io, a, bytes_, v.c, @min(max_tokens, @min(v.limits.image_tokens, shared.max_patches / 4)));
    }
};

fn checkTextRope(a: std.mem.Allocator, cfg_json: []const u8) !?u32 {
    const doc = std.json.parseFromSliceLeaky(std.json.Value, a, cfg_json, .{}) catch return error.UnsupportedQwenVision;
    if (doc != .object) return error.UnsupportedQwenVision;
    const root = doc.object;
    var video: ?u32 = null;
    if (root.get("video_token_id")) |v| {
        if (v != .integer or v.integer < 0 or v.integer > std.math.maxInt(u32)) return error.UnsupportedQwenVision;
        video = @intCast(v.integer);
    }
    const tc = root.get("text_config");
    const text = if (tc != null and tc.? == .object) tc.?.object else root;
    const rope = text.get("rope_parameters") orelse return error.UnsupportedQwenVision;
    if (rope != .object) return error.UnsupportedQwenVision;
    const inter = rope.object.get("mrope_interleaved") orelse return error.UnsupportedQwenVision;
    const sec = rope.object.get("mrope_section") orelse return error.UnsupportedQwenVision;
    if (inter != .bool or !inter.bool or sec != .array or sec.array.items.len != 3) return error.UnsupportedQwenVision;
    for (sec.array.items, [_]i64{ 11, 11, 10 }) |x, want|
        if (x != .integer or x.integer != want) return error.UnsupportedQwenVision;
    return video;
}

fn read(a: std.mem.Allocator, io: std.Io, dir: []const u8, name: []const u8) !?[]const u8 {
    const path = try std.fs.path.join(a, &.{ dir, name });
    return std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(16 << 20)) catch |err| switch (err) {
        error.FileNotFound => null,
        else => err,
    };
}

pub const Request = struct {
    features: hip.DeviceBuffer,
    src: hip.DeviceBuffer,
    rope: hip.DeviceBuffer,
    n: usize,
    delta: i32,
    width: usize,
    ops: *const shared.Kernels,

    pub fn initCancelable(
        v: *Vision,
        images: []const lanes.stream.Image,
        prompt: []const u32,
        cancel: ?CancelCheck,
    ) !Request {
        return initCancelableFrom(v, images, prompt, 0, cancel);
    }

    /// Plans M-RoPE across every image, and allocates/encodes only images with rows at or past `from`.
    /// `from` = 0 is the base path (every image encoded, identical rows and kernels).
    pub fn initCancelableFrom(
        v: *Vision,
        images: []const lanes.stream.Image,
        prompt: []const u32,
        from: usize,
        cancel: ?CancelCheck,
    ) !Request {
        try cancels.poll(cancel);
        const c = v.c;
        const planned = try plan(c, v.video_token, v.limits, images, prompt);
        const host_src = try v.gpa.alloc(i32, prompt.len);
        defer v.gpa.free(host_src);
        const encode_rows = vision_rows.fillSources(images, from, host_src);
        var features = try hip.DeviceBuffer.alloc(v.tower.r, encode_rows * c.out_hidden * 2);
        errdefer features.free();
        var src_buf = try hip.DeviceBuffer.alloc(v.tower.r, prompt.len * 4);
        errdefer src_buf.free();
        var rope_buf = try hip.DeviceBuffer.alloc(v.tower.r, prompt.len * 3 * 4);
        errdefer rope_buf.free();
        const host_pos = try v.gpa.alloc([3]i32, prompt.len);
        defer v.gpa.free(host_pos);
        for (host_pos, 0..) |*p, i| p.* = planned.layout.position(@intCast(i));
        try src_buf.upload(0, std.mem.sliceAsBytes(host_src));
        try rope_buf.upload(0, std.mem.sliceAsBytes(host_pos));
        var at: usize = 0;
        var encoded: usize = 0;
        errdefer v.tower.s.synchronize() catch @panic("Flash Next HIP image request did not drain");
        for (images) |im| {
            if (!vision_rows.needsEncode(im, from)) continue;
            try cancels.poll(cancel);
            try encodeOne(v, im, features, at, cancel);
            at += im.tokens;
            encoded += 1;
        }
        if (!builtin.is_test and from != 0) std.log.info(
            "flash next vision: encoded {d}/{d} images ({d} rows, skipped {d} before from={d})",
            .{ encoded, images.len, encode_rows, images.len - encoded, from },
        );
        return .{
            .features = features,
            .src = src_buf,
            .rope = rope_buf,
            .n = prompt.len,
            .delta = planned.layout.shift,
            .width = c.out_hidden,
            .ops = &v.tower.ops,
        };
    }

    pub fn deinit(r: *Request) void {
        r.features.free();
        r.src.free();
        r.rope.free();
    }

    pub fn view(r: *const Request) MediaView {
        return .{
            .features = r.features.base(),
            .src = r.src.base(),
            .rope = r.rope.base(),
            .n = r.n,
            .delta = r.delta,
            .width = r.width,
            .splice_fn = r.ops.splice_fn,
        };
    }
};

pub const needsEncode = vision_rows.needsEncode;
pub const fillSources = vision_rows.fillSources;

/// One image's tower call into its feature rows at row `at`. With TF_R1_VCACHE=enc, identical pixels, grid,
/// token count, content size and tower parameters reuse the host copy of the encoder's bf16 output; a miss
/// runs the unchanged encoder and stores its bytes. The cache never holds KV, prefill or decode state.
fn encodeOne(v: *Vision, im: lanes.stream.Image, features: hip.DeviceBuffer, at: usize, cancel: ?CancelCheck) !void {
    const off = at * v.c.out_hidden * 2;
    const out = features.base() + off;
    if (v.enc) |*ec| {
        const len = @as(usize, im.tokens) * v.c.out_hidden * 2;
        const k = vision_cache.key(v.enc_params, im.pixels, im.gh, im.gw, im.tokens, im.content_size);
        const buf = try v.gpa.alloc(u8, len);
        defer v.gpa.free(buf);
        if (ec.get(k, buf)) return features.upload(off, buf);
        try v.tower.encodeCancelable(im.pixels, &.{.{ .h = im.gh, .w = im.gw }}, out, cancel);
        try features.download(off, buf);
        ec.put(k, buf) catch {};
        return;
    }
    return v.tower.encodeCancelable(im.pixels, &.{.{ .h = im.gh, .w = im.gw }}, out, cancel);
}

pub fn plan(
    c: vl.Config,
    video_token: ?u32,
    limits: api.VisionOpen,
    images: []const lanes.stream.Image,
    prompt: []const u32,
) !struct { layout: vl.rope.Layout, rows: usize } {
    if (images.len == 0 or images.len > limits.max_images) return error.TooManyImages;
    const layout = try vl.rope.Layout.init(prompt, images, .{ .start = c.vision_start, .image = c.image_token, .end = c.vision_end }, c.merge);
    var count: usize = 0;
    for (images) |im| {
        _ = try shared.rowsOf(&.{.{ .h = im.gh, .w = im.gw }}, im.pixels.len);
        count += im.tokens;
        if (count > limits.image_tokens) return error.ImageTokensExceeded;
    }
    for (prompt, 0..) |id, p| {
        if (video_token) |vid| if (id == vid) return error.QwenVideoUnsupported;
        if (id == c.image_token and !layout.holds(@intCast(p), 1)) return error.BadImagePlaceholders;
    }
    return .{ .layout = layout, .rows = count };
}

test "Flash Next HIP vision admission checks Qwen4 72-wide tower, M-RoPE [11,11,10] and placeholders" {
    const a = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const json =
        \\{"vision_config":{"depth":27,"hidden_size":1152,"num_heads":16,"intermediate_size":4304,"patch_size":16,
        \\"temporal_patch_size":2,"spatial_merge_size":2,"in_channels":3,"num_position_embeddings":2304,
        \\"hidden_act":"gelu_pytorch_tanh","deepstack_visual_indexes":[],"out_hidden_size":2048},
        \\"text_config":{"rope_parameters":{"mrope_interleaved":true,"mrope_section":[11,11,10]}},
        \\"image_token_id":248056,"video_token_id":248057,"vision_start_token_id":248053,"vision_end_token_id":248054}
    ;
    const c = (try vl.Config.parse(arena.allocator(), json, null, null)).?;
    try shared.check(c);
    try std.testing.expectEqual(@as(?u32, 248057), try checkTextRope(arena.allocator(), json));
    const prompt = [_]u32{ 7, c.vision_start, c.image_token, c.image_token, c.image_token, c.image_token, c.image_token, c.image_token, c.vision_end, 9 };
    var pixels: [24 * shared.patch_width]f32 = undefined;
    const im: lanes.stream.Image = .{ .at = 2, .gh = 4, .gw = 6, .tokens = 6, .pixels = &pixels };
    const pl = try plan(c, 248057, .{}, &.{im}, &prompt);
    try std.testing.expectEqual(@as(usize, 6), pl.rows);
    try std.testing.expectEqual(@as(i32, -3), pl.layout.shift);
    try std.testing.expectEqual([3]i32{ 7, 7, 7 }, pl.layout.position(10));
    var bad_video = prompt;
    bad_video[0] = 248057;
    try std.testing.expectError(error.QwenVideoUnsupported, plan(c, 248057, .{}, &.{im}, &bad_video));
}
