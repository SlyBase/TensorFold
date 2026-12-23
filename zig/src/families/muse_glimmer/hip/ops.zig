//! Muse Glimmer 1.5's HIP text kernels (kernels/hip/muse_glimmer/text.hip) and their launches.
const std = @import("std");
const hip = @import("hip");
const kernels = @import("muse_glimmer_kernels");

const Function = hip.Function;
const Stream = hip.Stream;

pub const threads: u32 = 256;
pub const head_dim: usize = 128;
pub const q_heads: usize = 32;
pub const kv_heads: usize = 2;
/// One NVFP4 projection on the device as the WMMA kernels' load-time records (nvfp4_wmma.packBytes), its global scale.
pub const Proj = struct {
    pack: u64,
    cfold: u64 = 0,
    global: f32,
    n: usize,
    k: usize,

    /// This projection writing its (rows, n) output at `out`.
    pub fn part(p: Proj, out: u64) hip.nvfp4_wmma.Part {
        return .{ .pack = p.pack, .out = out, .global = p.global, .n = p.n, .ldo = p.n };
    }

    /// This projection for W4A8 FP8 WMMA writing its (rows, n) output at `out`.
    pub fn partFp8(p: Proj, out: u64) hip.nvfp4_fp8.Part {
        return .{ .pack = p.pack, .cfold = p.cfold, .out = out, .global = p.global, .n = p.n, .ldo = p.n };
    }
};

/// The embedding as stored, for the row gather: codes (vocab, k / 2), E4M3 scales (vocab, k / 16), the global scale.
pub const Table = struct { codes: u64, scales: u64, global: f32, k: usize };

/// tf_mg_qk_kv's launch argument (text.hip QkKvArgs).
pub const QkKvArgs = extern struct {
    q: u64,
    k: u64,
    v: u64,
    meta: u64,
    inv: u64,
    q_out: u64,
    tables: u64,
    kpool: u64,
    vpool: u64,
    qk_scale: f32,
    eps: f32,
    table_ld: c_int,
    wrap: c_int,
    count: u32,
    pad: c_int = 0,
};

/// tf_mg_qk_kv_i8_wht's launch argument (text.hip QkKvI8Args).
pub const QkKvI8Args = extern struct {
    q: u64,
    k: u64,
    v: u64,
    meta: u64,
    inv: u64,
    q_out: u64,
    tables: u64,
    kpool: u64,
    vpool: u64,
    kscale: u64,
    vscale: u64,
    qk_scale: f32,
    eps: f32,
    table_ld: c_int,
    wrap: c_int,
    count: u32,
    pad: c_int = 0,
};

/// tf_mg_nv4_tail_r*'s second argument (text.hip TailArgs).
pub const TailArgs = extern struct { h: u64, pw: u64, nw: u64, x: u64, ticket: u64, peps: f32, neps: f32 };
/// The row width text.hip's tail keeps in registers (kHidden); its grid, 52 workgroups, stays resident.
pub const tail_width: usize = 6656;

comptime {
    std.debug.assert(@sizeOf(QkKvArgs) == 96);
    std.debug.assert(@sizeOf(QkKvI8Args) == 112);
    std.debug.assert(@sizeOf(TailArgs) == 48);
}

pub const Ops = struct {
    module: hip.Module,
    embed_norm: Function,
    rms_fn: Function,
    rms_q8_fn: Function,
    post_add: Function,
    post_add_q8: Function,
    qk_fn: Function,
    qk_kv_fn: Function,
    qk_kv_row_fn: Function,
    qk_kv_i8_wht_fn: Function,
    qk_kv_i8_wht_row_fn: Function,
    softcap_fn: Function,
    /// tf_mg_nv4_tail_r16 and _r32: the NVFP4 projection with tf_mg_post_add_rms inside.
    tail_fns: [2]Function,
    gfx12: bool,

    pub fn load(r: *hip.Runtime, device: c_int) !Ops {
        var buf: [64]u8 = undefined;
        const full = try hip.Device.archName(r, device, &buf);
        const arch = full[0 .. std.mem.indexOfScalar(u8, full, ':') orelse full.len];
        var module = try hip.Module.loadForArchitecture(r, &.{.{ .arch = kernels.arch, .bytes = kernels.bytes[0..] }}, arch);
        errdefer module.unload();
        return .{
            .module = module,
            .embed_norm = try module.function("tf_mg_embed_norm"),
            .rms_fn = try module.function("tf_mg_rms"),
            .rms_q8_fn = try module.function("tf_mg_rms_q8"),
            .post_add = try module.function("tf_mg_post_add_rms"),
            .post_add_q8 = try module.function("tf_mg_post_add_rms_q8"),
            .qk_fn = try module.function("tf_mg_qk"),
            .qk_kv_fn = try module.function("tf_mg_qk_kv"),
            .qk_kv_row_fn = try module.function("tf_mg_qk_kv_row"),
            .qk_kv_i8_wht_fn = try module.function("tf_mg_qk_kv_i8_wht"),
            .qk_kv_i8_wht_row_fn = try module.function("tf_mg_qk_kv_i8_wht_row"),
            .softcap_fn = try module.function("tf_mg_softcap"),
            .tail_fns = .{ try module.function("tf_mg_nv4_tail_r16"), try module.function("tf_mg_nv4_tail_r32") },
            .gfx12 = std.mem.startsWith(u8, arch, "gfx12"),
        };
    }

    pub fn unload(o: *Ops) void {
        o.module.unload();
        o.* = undefined;
    }

    fn go(f: Function, s: Stream, grid: hip.launch.Dim3, block: u32, args: anytype) !void {
        var a: hip.launch.Args = .{};
        inline for (args) |v| try a.add(v);
        try hip.launch.launch(f, .{ .grid = grid, .block = .{ .x = block } }, s, &a);
    }

    fn count(n: usize) !u32 {
        const blocks = (n + threads - 1) / threads;
        if (blocks == 0 or blocks > std.math.maxInt(u32)) return error.Invalid;
        return @intCast(blocks);
    }

    /// h = rmsnorm(embed(ids)) without a weight; the embedding is NVFP4 like the projections.
    pub fn embedNorm(o: *const Ops, s: Stream, ids: u64, table: Table, h: u64, rows: usize, eps: f32) !void {
        try go(o.embed_norm, s, .{ .x = @intCast(rows) }, threads, .{ ids, table.codes, table.scales, table.global, h, @as(c_int, @intCast(table.k)), eps });
    }

    /// out = rmsnorm(x) * w (w 0: weight-less), each of `rows` rows of `n`.
    pub fn rms(o: *const Ops, s: Stream, x: u64, w: u64, out: u64, rows: usize, n: usize, eps: f32) !void {
        try go(o.rms_fn, s, .{ .x = @intCast(rows) }, threads, .{ x, w, out, @as(c_int, @intCast(n)), eps });
    }

    /// Fused rmsnorm(x) * w + E4M3 quantization into (xq, xsc).
    pub fn rmsQ8(o: *const Ops, s: Stream, x: u64, w: u64, xq: u64, xsc: u64, rows: usize, n: usize, eps: f32) !void {
        try go(o.rms_q8_fn, s, .{ .x = @intCast(rows) }, threads, .{ x, w, xq, xsc, @as(c_int, @intCast(n)), eps });
    }

    /// h += rmsnorm(o) * pw; x = rmsnorm(h) * nw.
    pub fn postAddRms(o: *const Ops, s: Stream, out: u64, h: u64, pw: u64, peps: f32, nw: u64, neps: f32, x: u64, rows: usize, n: usize) !void {
        try go(o.post_add, s, .{ .x = @intCast(rows) }, threads, .{ out, h, pw, peps, nw, neps, x, @as(c_int, @intCast(n)) });
    }

    /// Fused h += rmsnorm(o) * pw; (xq, xsc) = quant_e4m3(rmsnorm(h) * nw).
    pub fn postAddRmsQ8(o: *const Ops, s: Stream, out: u64, h: u64, pw: u64, peps: f32, nw: u64, neps: f32, xq: u64, xsc: u64, rows: usize, n: usize) !void {
        try go(o.post_add_q8, s, .{ .x = @intCast(rows) }, threads, .{ out, h, pw, peps, nw, neps, xq, xsc, @as(c_int, @intCast(n)) });
    }

    /// Per-head QK norms and RoPE where `inv` is set: the q rows into `q_out`, the k rows into `k_out` (may be `k`).
    pub fn qk(o: *const Ops, s: Stream, q: u64, k: u64, pos: u64, inv: u64, qk_scale: f32, eps: f32, q_out: u64, k_out: u64, rows: usize) !void {
        try go(o.qk_fn, s, .{ .x = @intCast(rows), .y = q_heads + kv_heads }, head_dim, .{ q, k, pos, inv, qk_scale, eps, q_out, k_out });
    }

    /// `qk` with the normed k rows and the v rows written into the bf16 KV pages (tf_mg_kv_write_bf16's layout).
    pub fn qkKv(o: *const Ops, s: Stream, a: QkKvArgs, rows: usize) !void {
        if (rows == 0 or a.count == 0 or a.table_ld <= 0 or a.meta % 8 != 0 or a.tables % 4 != 0) return error.Invalid;
        if (o.gfx12 and rows >= 64) {
            return go(o.qk_kv_row_fn, s, .{ .x = @intCast(rows) }, threads, .{a});
        }
        try go(o.qk_kv_fn, s, .{ .x = @intCast(rows), .y = q_heads + kv_heads }, head_dim, .{a});
    }

    /// `qk` with WHT-128 and symmetric INT8 K/V + per-key f32 scales written into the KV pages.
    pub fn qkKvI8Wht(o: *const Ops, s: Stream, a: QkKvI8Args, rows: usize) !void {
        if (rows == 0 or a.count == 0 or a.table_ld <= 0 or a.meta % 8 != 0 or a.tables % 4 != 0 or a.kscale == 0 or a.vscale == 0) return error.Invalid;
        if (o.gfx12 and rows >= 64) {
            return go(o.qk_kv_i8_wht_row_fn, s, .{ .x = @intCast(rows) }, threads, .{a});
        }
        try go(o.qk_kv_i8_wht_fn, s, .{ .x = @intCast(rows), .y = q_heads + kv_heads }, head_dim, .{a});
    }

    /// out = x . W^T for `part` (bf16, n = ldo = tail_width), then postAddRms on its rows, in one launch.
    pub fn projectTail(o: *const Ops, s: Stream, x: u64, k: usize, rows: usize, part: hip.nvfp4_wmma.Part, t: TailArgs) !void {
        if (rows == 0 or rows > 32 or part.n != tail_width or part.ldo != tail_width or t.ticket % 8 != 0) return error.Invalid;
        var a = try hip.nvfp4_wmma.args(x, k, rows, k, &.{part}, .bf16);
        a.m = @intCast(rows);
        a.tiles = @intCast(part.n / 16);
        a.mem[0].tiles = a.tiles;
        const r16 = rows <= 16;
        const grid: u32 = @intCast(if (r16) (part.n / 16 + 3) / 4 else (part.n / 16 + 7) / 8);
        try go(o.tail_fns[if (r16) 0 else 1], s, .{ .x = grid }, if (r16) 128 else threads, .{ a, t });
    }

    pub fn softcap(o: *const Ops, s: Stream, x: u64, n: usize, cap: f32) !void {
        try go(o.softcap_fn, s, .{ .x = try count(n) }, threads, .{ x, @as(i64, @intCast(n)), cap });
    }
};
