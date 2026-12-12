//! Flash Next's bytes on one HIP rank: the weights as tensor parallelism splits them, a token's keys, a stream's state.
const std = @import("std");
const config = @import("../config.zig");
const Spec = @import("../spec.zig").Spec;
const Config = config.Config;

/// Where a checkpoint's text weights live on a rank of `world`.
pub const Weights = struct {
    /// On every rank: hyper-connections, routers, the embedding, indexers, the PLE projections, norms.
    replicated: u64 = 0,
    /// This rank's share: routed experts by rank, heads and value heads, the vocabulary rows of the head.
    split: u64 = 0,
    /// Rank 0 alone: the shared experts.
    shared: u64 = 0,
    /// The n-gram tables, read from host memory a few rows a token.
    host: u64 = 0,

    pub fn device(w: Weights, rank: u32) u64 {
        return w.replicated + w.split + if (rank == 0) w.shared else 0;
    }

    pub fn total(w: Weights, world: u32) u64 {
        return w.replicated + w.split * world + w.shared + w.host;
    }
};

/// Bytes of an MLX affine matrix: packed codes, then a bf16 scale and bias a group.
fn affine(s: Spec, n: u64, k: u64) u64 {
    return n * k * s.bits / 8 + 4 * n * (k / s.group);
}

const bf16 = 2;

fn even(n: u64, world: u32) !u64 {
    if (n % world != 0) return error.UnevenSplit;
    return n / world;
}

/// One decoder layer's bytes; `kind` names its mixer, as the config's layer types do.
fn layer(c: *const Config, s: Spec, kind: config.Kind, world: u32, w: *Weights) !void {
    const d: u64 = c.hidden;
    const wide: u64 = try c.wide();
    for (0..2) |_| w.replicated += 2 * affine(s, c.hc_lowrank, wide) + affine(s, c.hc_count, wide) + wide * bf16;
    w.replicated += c.experts * d * bf16; // the router is stored in bf16
    w.shared += 3 * affine(s, c.shared_width, d) + affine(s, 1, d);
    w.split += try even(c.experts, world) * 3 * affine(s, c.expert_width, d);
    if (kind == .linear_attention) {
        const keys: u64 = try c.keyWidth();
        const values: u64 = try c.valueWidth();
        const heads = try even(c.value_heads, world);
        _ = try even(c.key_heads, world);
        const conv = (2 * keys + values) / world;
        w.split += affine(s, conv, d) + affine(s, values / world, d) + 2 * affine(s, heads, d) + affine(s, d, values / world);
        w.split += conv * c.conv * bf16 + 2 * heads * bf16;
        w.replicated += c.value_dim * bf16;
    } else {
        const hd: u64 = c.head_dim;
        const heads = try even(c.heads, world);
        const kv: u64 = c.kv_heads / @min(world, c.kv_heads);
        w.split += affine(s, 2 * heads * hd, d) + affine(s, d, heads * hd) + 2 * affine(s, kv * hd, d);
        w.replicated += affine(s, (c.index_heads + c.index_kv_heads) * c.index_dim, d) + 2 * hd * bf16 + 2 * c.index_dim * bf16;
    }
}

/// The weights of `c` with every matrix at `s` on one rank of `world` (none of the vision tower).
pub fn weights(c: *const Config, s: Spec, world: u32) !Weights {
    var w: Weights = .{};
    const d: u64 = c.hidden;
    const wide: u64 = try c.wide();
    w.replicated += affine(s, c.vocab, d) + 2 * affine(s, c.hc_lowrank, wide) + wide * bf16;
    w.split += affine(s, try even(c.vocab, world), d);
    for (0..c.layers) |i| {
        try layer(c, s, try c.kind(i), world, &w);
        if (!c.ple[i]) continue;
        const heads: u64 = try c.ngramHeadCount();
        w.replicated += affine(s, wide, c.ple_dim) + affine(s, d, c.ple_dim) + 3 * wide * bf16 + wide * c.ple_conv * bf16 + (3 + 2 * heads) * 8;
        const rows = try tableRows(c);
        const base = rows / c.ngram_shards;
        const extra = rows % c.ngram_shards;
        w.host += (c.ngram_shards - extra) * affine(s, base, c.ple_dim / heads) + extra * affine(s, base + 1, c.ple_dim / heads);
    }
    if (c.mtp.layers > 0) {
        w.replicated += 2 * affine(s, d, d) + (d + wide) * bf16 + 2 * affine(s, c.hc_lowrank, wide) + wide * bf16;
        for (c.mtp.kinds[0..c.mtp.layers]) |kind| try layer(c, s, kind, world, &w);
    }
    return w;
}

/// Rows of the n-gram tables: the heads' prime table sizes together, rounded up to the vocabulary divisor.
pub fn tableRows(c: *const Config) !u64 {
    const ref = try config.pleRef(c);
    var rows: u64 = 0;
    for (ref.sizes) |n| rows += @intCast(n);
    return try std.math.divCeil(u64, rows, c.ngram_divisor) * c.ngram_divisor;
}

/// MTP sparse layers loaded on the device.
pub fn effectiveMtp(c: *const Config) u64 {
    return c.mtp.layers;
}

/// A position's cache bytes on one rank: keys and values (kv_dtype bytes) and pooled indexer keys (bf16).
pub fn tokenBytes(c: *const Config, world: u32, kv_dtype: u64) !u64 {
    var layers: u64 = effectiveMtp(c);
    for (0..c.layers) |i| layers += @intFromBool(try c.kind(i) == .sparse_attention);
    const kv: u64 = c.kv_heads / @min(world, c.kv_heads);
    const index: u64 = c.index_kv_heads * c.index_dim * bf16;
    return layers * (2 * kv * c.head_dim * kv_dtype + index / c.index_ratio);
}

/// A stream's fixed state on one rank: DeltaNet recurrences and conv tails, open-block raw rings, PLE tail.
pub fn streamBytes(c: *const Config, world: u32) !u64 {
    var linear: u64 = 0;
    var sparse: u64 = effectiveMtp(c);
    for (0..c.layers) |i| {
        if (try c.kind(i) == .linear_attention) linear += 1 else sparse += 1;
    }
    const heads = try even(c.value_heads, world);
    const conv: u64 = (try c.convWidth()) / world;
    const ple: u64 = c.ple_count * c.ngram * (c.ple_conv - 1) * (try c.wide()) * bf16;
    const raw_slots: u64 = std.mem.alignForward(usize, c.index_ratio - 1 + 8, c.index_ratio);
    const raw_ring: u64 = sparse * raw_slots * c.index_kv_heads * c.index_dim * bf16;
    return linear * (heads * c.key_dim * c.value_dim * 4 + (c.conv - 1) * conv * bf16) + ple + raw_ring;
}

/// A position's device cache bytes in tiered KV mode: only pooled indexer keys stay per-token on device.
pub fn tieredTokenBytes(c: *const Config, world: u32) !u64 {
    _ = world;
    var layers: u64 = effectiveMtp(c);
    for (0..c.layers) |i| layers += @intFromBool(try c.kind(i) == .sparse_attention);
    return layers * (c.index_kv_heads * c.index_dim * bf16 / c.index_ratio);
}

/// A stream's fixed device bytes in tiered KV mode: GDN + PLE + raw ring + recent/hot block pools + miss scratch.
pub fn tieredStreamBytes(c: *const Config, world: u32, kv_dtype: u64, window_tokens: u64, hot_blocks: u64) !u64 {
    var sparse: u64 = effectiveMtp(c);
    for (0..c.layers) |i| sparse += @intFromBool(try c.kind(i) == .sparse_attention);
    const kv: u64 = c.kv_heads / @min(world, c.kv_heads);
    const blk_bytes: u64 = 2 * kv * c.index_ratio * c.head_dim * kv_dtype;
    const recent_slots: u64 = @max(window_tokens / c.index_ratio, 4) + 4;
    const dev_pool: u64 = sparse * (recent_slots + hot_blocks) * blk_bytes;
    return try streamBytes(c, world) + dev_pool;
}

/// Host RAM bytes a tiered KV stream requires (`host_only`: full cold KV; else capped LRU budget).
pub fn tieredHostBytes(c: *const Config, world: u32, kv_dtype: u64, window: u64, host_only: bool, host_mib: u64) !u64 {
    var sparse: u64 = effectiveMtp(c);
    for (0..c.layers) |i| sparse += @intFromBool(try c.kind(i) == .sparse_attention);
    const kv: u64 = c.kv_heads / @min(world, c.kv_heads);
    const blk_bytes: u64 = 2 * kv * c.index_ratio * c.head_dim * kv_dtype;
    const max_blocks: u64 = window / c.index_ratio + 2;
    const all_bytes: u64 = sparse * max_blocks * blk_bytes;
    const table_bytes: u64 = sparse * max_blocks * 4;
    if (host_only) return all_bytes + table_bytes;
    const budget: u64 = if (host_mib > 0) host_mib << 20 else 256 << 20;
    return @min(all_bytes, @max(budget, 514 * blk_bytes)) + table_bytes;
}

/// Disk bytes an NVMe-backed tiered KV stream can reach at `window` tokens.
pub fn tieredDiskBytes(c: *const Config, world: u32, kv_dtype: u64, window: u64) !u64 {
    var sparse: u64 = effectiveMtp(c);
    for (0..c.layers) |i| sparse += @intFromBool(try c.kind(i) == .sparse_attention);
    const kv: u64 = c.kv_heads / @min(world, c.kv_heads);
    const blk_bytes: u64 = 2 * kv * c.index_ratio * c.head_dim * kv_dtype;
    return sparse * (window / c.index_ratio + 2) * blk_bytes;
}

/// Whether the GDN replay plan replaces per-row window snapshots for `c` (saving 502.5 MiB/stream on Qwen4-35B).
pub fn gdnPlanned(c: *const Config, world: u32) bool {
    if (c.key_dim != 128 or c.conv < 1 or c.conv > 8 or c.layers == 0) return false;
    if (c.value_dim % 8 != 0 or c.key_heads < world or c.value_heads % c.key_heads != 0) return false;
    return true;
}

/// Device bytes of one stream's GDN replay plan (`gdn_replay.Plan.bytes`), when `gdnPlanned` is true.
pub fn gdnPlanBytes(c: *const Config, world: u32) !u64 {
    const kh = try even(c.key_heads, world);
    const vh = try even(c.value_heads, world);
    const conv: u64 = (try c.convWidth()) / world;
    const width: u64 = kh * c.key_dim + vh * c.value_dim + 2 * vh;
    const words: u64 = 4 * (12 + 4 * c.layers + 2 * 2 * (2 + 2 * c.layers));
    return words + 4 * 8 * width * c.layers + 4 * 8 * conv * c.layers;
}

/// Host LRU (MiB) for `kv=nvme`: 40% of available host RAM split across streams (the server's own pages come later).
pub fn recommendedHostLruMib(host_avail: u64, streams: u64, disk_per_stream: u64) u32 {
    const usable = (host_avail * 40) / 100;
    const per = usable / @max(streams, 1);
    const cap_bytes = @min(disk_per_stream, per);
    const mib = @max(cap_bytes >> 20, 256);
    return @intCast(@min(mib, std.math.maxInt(u32)));
}

/// Computes `recommendedHostLruMib` from `/proc/meminfo` when available, or returns `0` if unavailable.
pub fn autoHostLruMib(gpa: std.mem.Allocator, io: std.Io, c: *const Config, world: u32, act: u64, cap: u64, want: u64) u32 {
    const text = @import("hip").admission.procText(gpa, io, "/proc/meminfo");
    defer if (text) |t| gpa.free(t);
    const avail: u64 = if (text) |t| (if (@import("hip").admission.meminfo(t)) |mi| mi.available else 0) else 0;
    if (avail == 0) return 0;
    const disk = tieredDiskBytes(c, world, act, cap) catch return 0;
    const mib = recommendedHostLruMib(avail, @max(want, 1), disk);
    std.log.info("kv=nvme host LRU: {d} MiB a stream ({d} MiB available at load)", .{ mib, avail >> 20 });
    return mib;
}

/// Full per-stream device bytes (caches, window snapshots or GDN plan, cin, MTP head, stream rows).
pub fn fullStreamVramBytes(
    c: *const Config,
    world: u32,
    kv_dtype: u64,
    cap: u64,
    tiered: bool,
    window_tokens: u64,
    hot_blocks: u64,
) !u64 {
    var linear: u64 = 0;
    var sparse: u64 = 0;
    for (0..c.layers) |i| {
        if (try c.kind(i) == .linear_attention) linear += 1 else sparse += 1;
    }
    const kv: u64 = c.kv_heads / @min(world, c.kv_heads);
    const heads = try even(c.value_heads, world);
    const conv: u64 = (try c.convWidth()) / world;
    const wide: u64 = try c.wide();
    const raw_slots: u64 = std.mem.alignForward(usize, c.index_ratio - 1 + 8, c.index_ratio);
    const raw_bytes: u64 = raw_slots * c.index_kv_heads * c.index_dim * kv_dtype;
    const pooled_bytes: u64 = (cap / c.index_ratio + 1) * c.index_kv_heads * c.index_dim * kv_dtype;
    const kv_bytes: u64 = kv * cap * c.head_dim * kv_dtype;
    const blk_bytes: u64 = 2 * kv * c.index_ratio * c.head_dim * kv_dtype;
    const recent_slots: u64 = @max(window_tokens / c.index_ratio, 4) + 4;
    const dev_slots: u64 = recent_slots + hot_blocks;
    const mtp = effectiveMtp(c);
    const sparse_total: u64 = sparse + mtp;
    const sparse_vram: u64 = sparse_total * (raw_bytes + pooled_bytes + if (tiered) dev_slots * blk_bytes else 2 * kv_bytes);
    const linear_one: u64 = (c.conv - 1) * conv * 4 + heads * c.key_dim * c.value_dim * 4;
    const tail_rows: u64 = c.ngram * (c.ple_conv - 1);
    const tail_bytes: u64 = tail_rows * wide * kv_dtype;
    const planned = gdnPlanned(c, world);
    const window_or_plan: u64 = if (planned) try gdnPlanBytes(c, world) else 8 * linear * linear_one;
    const cin_bytes: u64 = tail_bytes + 8 * wide * kv_dtype;
    const head_extra: u64 = if (mtp > 0) cin_bytes + 4 else 0;
    const miss_scratch: u64 = if (tiered) (if (mtp > 0) @as(u64, 2) else @as(u64, 1)) * (16 * 513 * 4 + 4 + 513 * 4 + 4) else 0;
    const stream_rows: u64 = 8 * wide * kv_dtype;
    return sparse_vram + linear * linear_one + tail_bytes + window_or_plan + cin_bytes + head_extra + miss_scratch + stream_rows;
}

pub const TierMode = enum { device, host, nvme };
pub const Bottleneck = enum { ok, vram, host, nvme };

pub const TierFit = struct {
    vram_per_stream: u64,
    host_per_stream: u64,
    nvme_per_stream: u64,
    vram_fit: u64,
    host_fit: u64,
    nvme_fit: u64,
    streams: u64,
    bottleneck: Bottleneck,

    pub fn checkOvercommit(f: TierFit, want_streams: u64) error{ VramOvercommit, HostOvercommit, NvmeOvercommit }!void {
        if (f.vram_fit < want_streams) return error.VramOvercommit;
        if (f.host_fit < want_streams) return error.HostOvercommit;
        if (f.nvme_fit < want_streams) return error.NvmeOvercommit;
    }
};

/// Decoupled multi-tier admission across VRAM, host RAM, and NVMe disk for any weight footprint (e.g. EXL3).
pub fn admitTiered(
    c: *const Config,
    world: u32,
    kv_dtype: u64,
    window: u64,
    mode: TierMode,
    window_tokens: u64,
    hot_blocks: u64,
    host_mib: u64,
    weights_vram: u64,
    scratch_vram: u64,
    vram_room: u64,
    host_avail: u64,
    nvme_avail: u64,
    want_streams: u64,
) !TierFit {
    const cap = std.mem.alignForward(u64, window + 9, 64);
    const vram_per = try fullStreamVramBytes(c, world, kv_dtype, cap, mode != .device, window_tokens, hot_blocks);
    const host_per: u64 = switch (mode) {
        .device => 0,
        .host => try tieredHostBytes(c, world, kv_dtype, cap, true, host_mib),
        .nvme => try tieredHostBytes(c, world, kv_dtype, cap, false, host_mib),
    };
    const nvme_per: u64 = if (mode == .nvme) try tieredDiskBytes(c, world, kv_dtype, cap) else 0;
    const fixed = weights_vram +| scratch_vram;
    const vram_left = vram_room -| fixed;
    const vram_fit = vram_left / vram_per;
    const host_fit = if (host_per == 0) std.math.maxInt(u64) else host_avail / host_per;
    const nvme_fit = if (nvme_per == 0) std.math.maxInt(u64) else nvme_avail / nvme_per;
    const streams = @min(vram_fit, @min(host_fit, nvme_fit));
    const bottleneck: Bottleneck = if (streams >= want_streams and streams > 0)
        .ok
    else if (vram_fit <= host_fit and vram_fit <= nvme_fit)
        .vram
    else if (host_fit <= nvme_fit)
        .host
    else
        .nvme;
    return .{
        .vram_per_stream = vram_per,
        .host_per_stream = host_per,
        .nvme_per_stream = nvme_per,
        .vram_fit = vram_fit,
        .host_fit = host_fit,
        .nvme_fit = nvme_fit,
        .streams = streams,
        .bottleneck = bottleneck,
    };
}

/// What a rank needs at `window` positions for `streams` streams, past its weights and `scratch`, against `room`.
pub const Fit = struct {
    weights: u64,
    lanes: u64,
    room: u64,

    pub fn fits(f: Fit) bool {
        return f.weights + f.lanes <= f.room;
    }

    /// Positions one stream may hold in what the weights and `scratch` leave of `room`, or 0.
    pub fn window(room: u64, weights_bytes: u64, scratch: u64, token: u64, stream: u64) u64 {
        const fixed = weights_bytes + scratch + stream;
        return if (fixed >= room) 0 else (room - fixed) / token;
    }
};

pub fn fit(c: *const Config, s: Spec, world: u32, rank: u32, window: u64, streams: u64, scratch: u64, room: u64) !Fit {
    const w = try weights(c, s, world);
    const lanes = streams * (window * try tokenBytes(c, world, bf16) + try streamBytes(c, world)) + scratch;
    return .{ .weights = w.device(rank), .lanes = lanes, .room = room };
}

test "the plan counts every text byte of the 3-, 4- and 6-bit checkpoints, and splits them without loss" {
    const fixture = @embedFile("../fixtures/config.json");
    // the published checkpoints' safetensors headers, less the vision tower
    const totals = [_]struct { bits: []const u8, bytes: u64 }{ .{ .bits = "6", .bytes = 157182349016 }, .{ .bits = "4", .bytes = 112311293016 }, .{ .bits = "3", .bytes = 89875765016 } };
    for (totals) |t| {
        var buf: [16]u8 = undefined;
        const text = try std.mem.replaceOwned(u8, std.testing.allocator, fixture, "\"bits\": 6", try std.fmt.bufPrint(&buf, "\"bits\": {s}", .{t.bits}));
        defer std.testing.allocator.free(text);
        var c = try config.parse(std.testing.allocator, text);
        defer c.deinit();
        const one = try weights(&c, c.global_affine, 1);
        try std.testing.expectEqual(t.bytes, one.total(1));
        for ([_]u32{ 2, 4 }) |world| {
            const w = try weights(&c, c.global_affine, world);
            try std.testing.expectEqual(one.host, w.host);
            try std.testing.expectEqual(one.shared, w.shared);
            try std.testing.expect(w.total(world) >= one.total(1)); // replicated parts add, nothing is lost
        }
    }
}

test "a 4-bit checkpoint fits four 30 GiB cards at the model's window; 4-bit on two 45 GiB cards leaves a shorter one" {
    var c = try config.parse(std.testing.allocator, @embedFile("../fixtures/config.json"));
    defer c.deinit();
    const q4 = try Spec.init(4, 32);
    const q3 = try Spec.init(3, 32);
    const gib: u64 = 1 << 30;
    const v620: u64 = 28 * gib; // a V620's free memory less its reserve, near enough
    const w7800: u64 = 43 * gib;
    try std.testing.expect((try fit(&c, q4, 4, 0, 262144, 1, 2 * gib, v620)).fits());
    try std.testing.expect(!(try fit(&c, q4, 1, 0, 4096, 1, 2 * gib, v620)).fits());
    try std.testing.expect(!(try fit(&c, q4, 2, 0, 262144, 1, 2 * gib, w7800)).fits());
    try std.testing.expect((try fit(&c, q4, 2, 0, 65536, 1, 2 * gib, w7800)).fits());
    try std.testing.expect((try fit(&c, q3, 2, 0, 262144, 1, 2 * gib, w7800)).fits());
    try std.testing.expectError(error.UnevenSplit, weights(&c, q4, 3));
    // the KV and pooled indexer bytes of a position: 13 attention layers (12 and the MTP head's), raw ring is fixed
    try std.testing.expectEqual(@as(u64, 13 * (2 * 2 * 256 * 2 + 64)), try tokenBytes(&c, 1, 2));
    try std.testing.expectEqual(@as(u64, 13 * (2 * 1 * 256 * 2 + 64)), try tokenBytes(&c, 4, 2));
    // tiered mode charges VRAM only for pooled indexer keys per token, decoupling context length from VRAM
    try std.testing.expectEqual(@as(u64, 13 * 64), try tieredTokenBytes(&c, 1));
    try std.testing.expect(try tieredStreamBytes(&c, 1, 2, 4096, 1600) < 512 << 20);
}

test "450K EXL3 admission plan on 32 GB R9700 refuses VRAM, host RAM, and NVMe overcommit" {
    // Qwen4-35B-A3B EXL3 geometry: 40L (30 GDN + 10 QSA), MTP off, hidden=2048, vh=32, kh=16, kv=2, hd=256.
    var c = try config.parse(std.testing.allocator, @embedFile("../fixtures/config.json"));
    defer c.deinit();
    c.format = .exl3;
    c.mtp.layers = 0; // the weight and runtime figures below are the MTP-off boot's
    c.layers = 40;
    c.hidden = 2048;
    c.value_heads = 32;
    c.heads = 16;
    c.ngram = 3;
    c.ple_conv = 4;

    const gib: u64 = 1 << 30;
    const r9700_room: u64 = 34_208_743_424 - gib; // 31.86 GiB VRAM - 1.00 GiB discrete reserve = 30.86 GiB
    const exl3_weights: u64 = 20_098_006_588; // 18.72 GiB EXL3-4.08 weights; real boot = 19.45 GiB (+0.73 GiB runtime)
    const exl3_runtime: u64 = @as(u64, @intFromFloat(19.45 * @as(f64, gib))) - exl3_weights;
    const host_32g: u64 = 19 * gib; // available host RAM on a 32 GB host
    const nvme_200g: u64 = 200 * gib;

    // kv=device at 450K (10 sparse layers, GDN planned): ~8.93 GiB/stream -> 1 fits, 2 refused as VramOvercommit.
    const dev = try admitTiered(&c, 1, 2, 450_000, .device, 4096, 1600, 0, exl3_weights, exl3_runtime, r9700_room, host_32g, nvme_200g, 2);
    try std.testing.expectEqual(@as(u64, 1), dev.streams);
    try std.testing.expectEqual(Bottleneck.vram, dev.bottleneck);
    try std.testing.expectError(error.VramOvercommit, dev.checkOvercommit(2));

    // kv=host at 450K (hot_blocks=1600, 10 sparse layers): ~0.548 GiB VRAM/stream (20 fit), ~8.59 GiB host (2 fit).
    const host = try admitTiered(&c, 1, 2, 450_000, .host, 4096, 1600, 0, exl3_weights, exl3_runtime, r9700_room, host_32g, nvme_200g, 2);
    try std.testing.expectEqual(@as(u64, 20), host.vram_fit);
    try std.testing.expectEqual(@as(u64, 2), host.host_fit);
    try std.testing.expectEqual(@as(u64, 2), host.streams);
    try host.checkOvercommit(2);
    try std.testing.expectError(error.HostOvercommit, host.checkOvercommit(3));

    // kv=nvme at 450K (hot_blocks=1600, 256 MiB LRU): 20 streams fit in 32G VRAM, 19G host, 200G NVMe.
    const nvme = try admitTiered(&c, 1, 2, 450_000, .nvme, 4096, 1600, 256, exl3_weights, exl3_runtime, r9700_room, host_32g, nvme_200g, 20);
    try std.testing.expectEqual(@as(u64, 20), nvme.vram_fit);
    try std.testing.expectEqual(@as(u64, 20), nvme.streams);
    try nvme.checkOvercommit(20);
    try std.testing.expectError(error.VramOvercommit, nvme.checkOvercommit(21));

    // kv=nvme with hot_blocks=0: ~0.426 GiB VRAM/stream -> 26 VRAM fit, 23 fit on 200 GiB NVMe (8.58 GiB/stream).
    const nvme0 = try admitTiered(&c, 1, 2, 450_000, .nvme, 4096, 0, 256, exl3_weights, exl3_runtime, r9700_room, host_32g, nvme_200g, 23);
    try std.testing.expectEqual(@as(u64, 26), nvme0.vram_fit);
    try std.testing.expectEqual(@as(u64, 23), nvme0.streams);

    // Host LRU: ~0.84 GiB/stream for 9 streams on 19 GiB available; at most the NVMe file per stream.
    const lru_mib = recommendedHostLruMib(host_32g, 9, nvme.nvme_per_stream);
    try std.testing.expect(lru_mib >= 768 and lru_mib <= 1024);
    const disk_mib: u32 = @intCast(nvme.nvme_per_stream >> 20);
    try std.testing.expectEqual(@min(disk_mib, 3891), recommendedHostLruMib(host_32g, 2, nvme.nvme_per_stream));
    try std.testing.expectEqual(@min(disk_mib, 7782), recommendedHostLruMib(host_32g, 1, nvme.nvme_per_stream));

    // Overcommitting NVMe disk (only 30 GiB free -> fits 3 streams of 8.58 GiB) must refuse 4 streams.
    const tight_nvme = try admitTiered(&c, 1, 2, 450_000, .nvme, 4096, 1600, 256, exl3_weights, exl3_runtime, r9700_room, host_32g, 30 * gib, 4);
    try std.testing.expectEqual(@as(u64, 3), tight_nvme.nvme_fit);
    try std.testing.expectEqual(Bottleneck.nvme, tight_nvme.bottleneck);
    try std.testing.expectError(error.NvmeOvercommit, tight_nvme.checkOvercommit(4));
}
