//! Muse Glimmer 1.5 CUDA global NoPE i8_wht & fp8_wht KV cache launches (muse_glimmer_kv8.cu).
const std = @import("std");
const cuda = @import("cuda");
const c = @import("config.zig");

const Args = cuda.Args;
const Function = cuda.Function;
const Stream = cuda.Stream;

pub const page: usize = 512;
pub const max_segs: usize = 8;
pub const pattn_rows: usize = 16;
pub const pattn_heads: usize = 4;
pub const pattn_threads: usize = 128;
pub const pattn_smem: u32 = 4 * (64 * 128 + 64 * 4);
pub const pattn_fp8_rows: usize = 32;
pub const pattn_fp8_threads: usize = 256;
pub const pattn_fp8_smem: u32 = (6144 + 64 + 1) * 16; // 99344 bytes (fits 99 KiB opt-in on sm_89/120/121)
pub const scale: f32 = 1.0 / @sqrt(@as(f32, c.head_dim));

/// TF_MG_CUDA_KV: global NoPE KV cache format on CUDA (default fp8_wht on sm_89+, i8_wht on sm_80/86).
pub const KvFmt = enum(u32) {
    bf16 = 0,
    i8_wht = 1,
    fp8_wht = 2,
};

pub fn selectKvFmt(env_val: ?u32, cap: u32) KvFmt {
    const req: KvFmt = if (env_val) |v| @fromBackingInt(v) else if (cap >= 89) .fp8_wht else .i8_wht;
    return if (req == .fp8_wht and cap < 89) .i8_wht else req;
}

/// muse_glimmer_kv8.cu AttnSegsI8: per-stream i8 codes, f32 scales, metadata, page table, byte stride.
pub const AttnSegsI8 = extern struct {
    kc: [max_segs]u64,
    vc: [max_segs]u64,
    ks: [max_segs]u64,
    vs: [max_segs]u64,
    meta: [max_segs]u64,
    pt: [max_segs]u64,
    ps: i64,
    row0: [max_segs]c_int,
    n: c_int,
};

const QkW = extern struct { q: u64, k: u64, bf16: i32 };

fn int(x: usize) c_int {
    return @intCast(x);
}

fn go(f: Function, s: Stream, grid: [3]usize, block: usize, smem: u32, a: *Args, pdl: bool) !void {
    const g: cuda.Dim3 = .{ .x = @intCast(grid[0]), .y = @intCast(grid[1]), .z = @intCast(grid[2]) };
    try cuda.launch.launch(f, .{ .grid = g, .block = .{ .x = @intCast(block) }, .shared = smem, .pdl = pdl }, s, a);
}

pub const Kv8 = struct {
    mod: cuda.Module,
    qk_kv: Function,
    pattn: Function,
    pattn_gate: Function,
    chunk: Function,
    merge: Function,
    qk_kv_fp8: Function,
    pattn_fp8: Function,
    pattn_fp8_gate: Function,
    chunk_fp8: Function,

    pub fn load(d: *const cuda.Driver) !Kv8 {
        var mod = try cuda.Module.load(d, cuda.kernels.muse_glimmer_kv8);
        errdefer mod.unload();
        const k: Kv8 = .{
            .mod = mod,
            .qk_kv = try mod.function("tf_mg_qk_kv_i8_wht"),
            .pattn = try mod.function("tf_mg_pattn_gqa_128_i8_wht"),
            .pattn_gate = try mod.function("tf_mg_pattn_gqa_128_i8_wht_gate"),
            .chunk = try mod.function("tf_mg_attn_chunk_segs_i8"),
            .merge = try mod.function("tf_mg_attn_merge_segs_wht"),
            .qk_kv_fp8 = try mod.function("tf_mg_qk_kv_fp8_wht"),
            .pattn_fp8 = try mod.function("tf_mg_pattn_gqa_128_fp8_wht"),
            .pattn_fp8_gate = try mod.function("tf_mg_pattn_gqa_128_fp8_wht_gate"),
            .chunk_fp8 = try mod.function("tf_mg_attn_chunk_segs_fp8"),
        };
        try k.pattn.allowDynamicShared(pattn_smem);
        try k.pattn_gate.allowDynamicShared(pattn_smem);
        try k.pattn_fp8.allowDynamicShared(pattn_fp8_smem);
        try k.pattn_fp8_gate.allowDynamicShared(pattn_fp8_smem);
        return k;
    }

    pub fn deinit(k: *Kv8) void {
        k.mod.unload();
    }

    /// Fused NoPE QK-norm + WHT-128 + paged INT8 K/V cache write.
    pub fn qkKv(k: *const Kv8, s: Stream, src: cuda.qk_rows.Src, norms: ?u64, sg: AttnSegsI8, q_out: u64, rows: usize, h: usize, hk: usize, eps: f32, pdl: bool) !void {
        if (rows == 0) return;
        const nq = norms orelse 0;
        const nw: QkW = .{ .q = nq, .k = if (nq != 0) nq + c.head_dim * 4 else 0, .bf16 = 0 };
        var a: Args = .{};
        a.add(src);
        a.add(nw);
        a.add(sg);
        a.add(q_out);
        a.add(@as(i64, @intCast(h * c.head_dim)));
        a.add(int(h));
        a.add(int(hk));
        a.add(eps);
        try go(k.qk_kv, s, .{ rows, (h + 2 * hk + 3) / 4, 1 }, 128, 0, &a, pdl);
    }

    /// Prefill GQA attention over paged i8_wht KV caches with inverse WHT-128 epilogue.
    pub fn prompt(k: *const Kv8, s: Stream, q: u64, kc: u64, vc: u64, ks: u64, vs: u64, out: u64, p0: usize, rows: usize, h: usize, hk: usize, pt: u64, ps_bytes: usize) !void {
        const g = h / hk;
        var a: Args = .{};
        for ([_]u64{ q, kc, vc, ks, vs, out }) |v| a.add(v);
        for ([_]usize{ p0, rows, h, hk, g }) |v| a.add(int(v));
        a.add(scale);
        a.add(pt);
        a.add(@as(i64, @intCast(ps_bytes)));
        try go(k.pattn, s, .{ (rows + pattn_rows - 1) / pattn_rows, hk * (g / pattn_heads), 1 }, pattn_threads, pattn_smem, &a, false);
    }

    /// Prefill GQA attention over paged i8_wht KV caches with inverse WHT-128 and fused output sigmoid gate.
    pub fn promptGate(k: *const Kv8, s: Stream, q: u64, kc: u64, vc: u64, ks: u64, vs: u64, gate: u64, gate_ld: usize, out: u64, p0: usize, rows: usize, h: usize, hk: usize, pt: u64, ps_bytes: usize) !void {
        const g = h / hk;
        var a: Args = .{};
        for ([_]u64{ q, kc, vc, ks, vs, gate }) |v| a.add(v);
        a.add(int(gate_ld));
        a.add(out);
        for ([_]usize{ p0, rows, h, hk, g }) |v| a.add(int(v));
        a.add(scale);
        a.add(pt);
        a.add(@as(i64, @intCast(ps_bytes)));
        try go(k.pattn_gate, s, .{ (rows + pattn_rows - 1) / pattn_rows, hk * (g / pattn_heads), 1 }, pattn_threads, pattn_smem, &a, false);
    }

    /// Decode/verify split-K attention over paged i8_wht KV caches with inverse WHT-128 merge.
    pub fn attend(k: *const Kv8, s: Stream, sg: AttnSegsI8, q: u64, po: u64, pm: u64, pl: u64, out: u64, rows: usize, h: usize, hk: usize, nch: usize, z: usize) !void {
        const g = h / hk;
        const q_w = h * c.head_dim;
        var a: Args = .{};
        a.add(sg);
        a.add(q);
        for ([_]u64{ po, pm, pl }) |v| a.add(v);
        for ([_]usize{ q_w, h, hk, g, page, nch }) |v| a.add(int(v));
        a.add(scale);
        try go(k.chunk, s, .{ rows, hk, z }, 256, 0, &a, false);
        var b: Args = .{};
        b.add(sg);
        for ([_]u64{ po, pm, pl, out }) |v| b.add(v);
        for ([_]usize{ h, hk, g, page, nch }) |v| b.add(int(v));
        try go(k.merge, s, .{ rows, hk, 1 }, 256, 0, &b, false);
    }

    /// Fused NoPE QK-norm + WHT-128 + paged FP8 E4M3 K/V cache write (sm_89+).
    pub fn qkKvFp8(k: *const Kv8, s: Stream, src: cuda.qk_rows.Src, norms: ?u64, sg: AttnSegsI8, q_out: u64, rows: usize, h: usize, hk: usize, eps: f32, pdl: bool) !void {
        if (rows == 0) return;
        const nq = norms orelse 0;
        const nw: QkW = .{ .q = nq, .k = if (nq != 0) nq + c.head_dim * 4 else 0, .bf16 = 0 };
        var a: Args = .{};
        a.add(src);
        a.add(nw);
        a.add(sg);
        a.add(q_out);
        a.add(@as(i64, @intCast(h * c.head_dim)));
        a.add(int(h));
        a.add(int(hk));
        a.add(eps);
        try go(k.qk_kv_fp8, s, .{ rows, (h + 2 * hk + 3) / 4, 1 }, 128, 0, &a, pdl);
    }

    /// Prefill GQA attention over paged fp8_wht KV caches with inverse WHT-128 epilogue (sm_89+).
    pub fn promptFp8(k: *const Kv8, s: Stream, q: u64, kc: u64, vc: u64, out: u64, p0: usize, rows: usize, h: usize, hk: usize, pt: u64, ps_bytes: usize) !void {
        const g = h / hk;
        var a: Args = .{};
        for ([_]u64{ q, kc, vc, out }) |v| a.add(v);
        for ([_]usize{ p0, rows, h, hk, g }) |v| a.add(int(v));
        a.add(scale);
        a.add(pt);
        a.add(@as(i64, @intCast(ps_bytes)));
        try go(k.pattn_fp8, s, .{ (rows + pattn_fp8_rows - 1) / pattn_fp8_rows, hk * (g / pattn_heads), 1 }, pattn_fp8_threads, pattn_fp8_smem, &a, false);
    }

    /// Prefill GQA attention over paged fp8_wht KV caches with inverse WHT-128 and fused output sigmoid gate (sm_89+).
    pub fn promptGateFp8(k: *const Kv8, s: Stream, q: u64, kc: u64, vc: u64, gate: u64, gate_ld: usize, out: u64, p0: usize, rows: usize, h: usize, hk: usize, pt: u64, ps_bytes: usize) !void {
        const g = h / hk;
        var a: Args = .{};
        for ([_]u64{ q, kc, vc, gate }) |v| a.add(v);
        a.add(int(gate_ld));
        a.add(out);
        for ([_]usize{ p0, rows, h, hk, g }) |v| a.add(int(v));
        a.add(scale);
        a.add(pt);
        a.add(@as(i64, @intCast(ps_bytes)));
        try go(k.pattn_fp8_gate, s, .{ (rows + pattn_fp8_rows - 1) / pattn_fp8_rows, hk * (g / pattn_heads), 1 }, pattn_fp8_threads, pattn_fp8_smem, &a, false);
    }

    /// Decode/verify split-K attention over paged fp8_wht KV caches with inverse WHT-128 merge (sm_89+).
    pub fn attendFp8(k: *const Kv8, s: Stream, sg: AttnSegsI8, q: u64, po: u64, pm: u64, pl: u64, out: u64, rows: usize, h: usize, hk: usize, nch: usize, z: usize) !void {
        const g = h / hk;
        const q_w = h * c.head_dim;
        var a: Args = .{};
        a.add(sg);
        a.add(q);
        for ([_]u64{ po, pm, pl }) |v| a.add(v);
        for ([_]usize{ q_w, h, hk, g, page, nch }) |v| a.add(int(v));
        a.add(scale);
        try go(k.chunk_fp8, s, .{ rows, hk, z }, 256, 0, &a, false);
        var b: Args = .{};
        b.add(sg);
        for ([_]u64{ po, pm, pl, out }) |v| b.add(v);
        for ([_]usize{ h, hk, g, page, nch }) |v| b.add(int(v));
        try go(k.merge, s, .{ rows, hk, 1 }, 256, 0, &b, false);
    }
};

test "kv8 format default, shared bytes, and AttnSegsI8 ABI size" {
    try std.testing.expectEqual(KvFmt.fp8_wht, selectKvFmt(null, 89));
    try std.testing.expectEqual(KvFmt.fp8_wht, selectKvFmt(null, 121));
    try std.testing.expectEqual(KvFmt.i8_wht, selectKvFmt(null, 86));
    try std.testing.expectEqual(KvFmt.i8_wht, selectKvFmt(2, 80));
    try std.testing.expectEqual(KvFmt.bf16, selectKvFmt(0, 121));
    try std.testing.expectEqual(KvFmt.i8_wht, selectKvFmt(1, 121));
    try std.testing.expectEqual(KvFmt.fp8_wht, selectKvFmt(2, 121));
    try std.testing.expectEqual(@as(u32, 33792), pattn_smem);
    try std.testing.expectEqual(@as(u32, 99344), pattn_fp8_smem);
    try std.testing.expectEqual(@as(usize, 432), @sizeOf(AttnSegsI8));
}
