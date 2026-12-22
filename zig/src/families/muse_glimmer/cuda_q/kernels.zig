//! Muse Glimmer 1.5 CUDA launches: shared operators (linears, norms, QK rows, attention, gates, softcap) + NVFP4 embed.
const std = @import("std");
const cuda = @import("cuda");
const c = @import("config.zig");
pub const kv8_mod = @import("kv8.zig");
pub const KvFmt = kv8_mod.KvFmt;
pub const AttnSegsI8 = kv8_mod.AttnSegsI8;

const Args = cuda.Args;
const Function = cuda.Function;
const Stream = cuda.Stream;

/// prefill_attention.cu tf_pattn_gqa_128 over paged caches: pattn_kernel<128, 8, 8, 8>'s bits, 4 heads a block.
pub const pattn_sym = "tf_pattn_gqa_128";
pub const pattn_gate_sym = "tf_pattn_gqa_128_gate";
pub const pattn_smem: u32 = 2 * 64 * 128 * 2; // 32768
pub const pattn_rows: usize = 16;
pub const pattn_heads: usize = 4;
pub const pattn_threads: usize = 128;
/// Positions a full-attention KV page holds (nemotron_attention.cu PAGE and prefill_attention_rows.cuh 512).
pub const page: usize = 512;
/// Streams one shared-window attention launch takes (nemotron_attention.cu MAXSEG).
pub const max_segs: usize = 8;
/// Attention softmax scale: head_dim^-0.5.
pub const scale: f32 = 1.0 / @sqrt(@as(f32, c.head_dim));

/// nemotron_attention.cu AttnSegs: each stream caches, position, page table and first row.
pub const AttnSegs = extern struct {
    kc: [max_segs]u64,
    vc: [max_segs]u64,
    meta: [max_segs]u64,
    pt: [max_segs]u64,
    ps: i64,
    row0: [max_segs]c_int,
    n: c_int,
};

const images = .{ "sample", "tree_round", "prefill_attention", "nemotron_attention", "muse_glimmer" };

fn go(f: Function, s: Stream, grid: [3]usize, block: usize, smem: u32, a: *Args) !void { return goDep(f, s, grid, block, smem, a, false); }

fn int(x: usize) c_int { return @intCast(x); }

/// go() as a dependent launch when `pdl`: the kernel waits on its predecessor itself (griddepcontrol.wait).
fn goDep(f: Function, s: Stream, grid: [3]usize, block: usize, smem: u32, a: *Args, pdl: bool) !void {
    const g: cuda.Dim3 = .{ .x = @intCast(grid[0]), .y = @intCast(grid[1]), .z = @intCast(grid[2]) };
    try cuda.launch.launch(f, .{ .grid = g, .block = .{ .x = @intCast(block) }, .shared = smem, .pdl = pdl }, s, a);
}

pub const Kernels = struct {
    mods: [images.len]cuda.Module,
    lane: cuda.qmmf.Lane,
    prompt16: cuda.nvfp4.Prompt,
    pack: cuda.modelopt.Packer,
    draws: cuda.sample.Draws,
    grammar_mask: Function, // sample.cu's tf_grammar_mask: structured output's disallowed tokens to -inf
    round: cuda.tree_round.Kernels,
    embed: cuda.embed_rows.EmbedRows,
    norms: cuda.norms.Norms,
    qk: cuda.qk_rows.QkRows,
    act: cuda.act_rows.ActRows,
    win: cuda.window_attention.WindowAttention,
    pattn: Function,
    pattn_gate: Function,
    kv_write: Function,
    chunk: Function,
    merge: Function,
    embed_nvfp4: Function,
    kv8: kv8_mod.Kv8,
    kv_fmt: KvFmt = .i8_wht,
    w4a4: ?W4a4 = null,
    frag: bool = false,
    down4: Down4 = .two, // TF_MG_DOWN4 at load: how prompt MLP down takes its rows
    mlp4: Mlp4 = .two, // TF_MG_MLP4 at load: which MLP rows take W4A4
    attn4: Attn4 = .off, // TF_MG_ATTN4 at load: whether prompt qkvg and o take two-term W4A4 rows

    pub fn load(ctx: *const cuda.Context, precision: ?Precision) !Kernels {
        const d = ctx.d;
        if (!cuda.kernels.available) return error.BuiltWithoutKernels;
        var k: Kernels = undefined;
        var loaded: usize = 0;
        errdefer for (k.mods[0..loaded]) |*m| m.unload();
        inline for (images, 0..) |name, i| {
            k.mods[i] = try cuda.Module.load(d, @field(cuda.kernels, name));
            loaded += 1;
        }
        const m = &k.mods;
        k.draws = try cuda.sample.Draws.resolve(m[0]);
        k.grammar_mask = try m[0].function("tf_grammar_mask");
        k.round = try cuda.tree_round.Kernels.resolve(m[1]);
        k.pattn = try m[2].function(pattn_sym);
        try k.pattn.allowDynamicShared(pattn_smem);
        k.pattn_gate = try m[2].function(pattn_gate_sym);
        try k.pattn_gate.allowDynamicShared(pattn_smem);
        k.kv_write = try m[3].function("tf_nemo_kv_write_segs");
        k.chunk = try m[3].function("tf_nemo_attn_chunk_segs");
        k.merge = try m[3].function("tf_nemo_attn_merge_segs");
        k.embed_nvfp4 = try m[4].function("tf_mg_embed_nvfp4");
        const cap_major = (try ctx.capability()) / 10;
        k.frag = cap_major == 12;
        k.lane = try cuda.qmmf.Lane.loadImage(d, cap_major, if (k.frag) cuda.kernels.qmmf_frag else cuda.kernels.qmmf);
        k.lane.pdl = true;
        errdefer k.lane.unload();
        try cuda.qmmf.fix.enable(&k.lane, d);
        try cuda.qmmf.rows.enable(&k.lane);
        k.prompt16 = try cuda.nvfp4.Prompt.loadImage(d, if (k.frag) cuda.kernels.prompt16_frag else cuda.kernels.prompt16);
        errdefer k.prompt16.unload();
        k.pack = try cuda.modelopt.Packer.load(d);
        errdefer k.pack.unload();
        k.embed = try cuda.embed_rows.EmbedRows.load(d);
        errdefer k.embed.unload();
        k.norms = try cuda.norms.Norms.load(d);
        errdefer k.norms.unload();
        k.qk = try cuda.qk_rows.QkRows.load(d);
        errdefer k.qk.unload();
        k.act = try cuda.act_rows.ActRows.load(d);
        errdefer k.act.unload();
        k.win = try cuda.window_attention.WindowAttention.load(d);
        k.norms.pdl = true;
        k.act.pdl = true;
        k.qk.pdl = true;
        errdefer k.win.unload();
        k.w4a4 = if (cap_major == 12) try W4a4.loadImage(d, if (k.frag) cuda.kernels.muse_glimmer_w4a4_frag else cuda.kernels.muse_glimmer_w4a4) else null;
        errdefer if (k.w4a4) |*q| q.mod.unload();
        k.kv8 = try kv8_mod.Kv8.load(d);
        const env = @import("sys").environment;
        k.kv_fmt = kv8_mod.selectKvFmt(try env.read(?u32, "TF_MG_CUDA_KV", null));
        const ffn = promptFfn(precision, try env.read(?u32, "TF_MG_MLP4", null), try env.read(?u32, "TF_MG_DOWN4", null));
        k.mlp4 = ffn.mlp4;
        k.down4 = ffn.down4;
        k.attn4 = promptAttn(precision, k.mlp4, try env.read(?u32, "TF_MG_ATTN4", null));
        return k;
    }

    pub fn deinit(k: *Kernels) void {
        k.kv8.deinit();
        if (k.w4a4) |*q| q.mod.unload();
        k.win.unload();
        k.act.unload();
        k.qk.unload();
        k.norms.unload();
        k.embed.unload();
        k.pack.unload();
        k.prompt16.unload();
        k.lane.unload();
        for (&k.mods) |*m| m.unload();
    }

    pub fn linear(k: *const Kernels) cuda.qlinear.Linear { return .{ .lane = &k.lane, .nvfp4_prompt = &k.prompt16 }; }

    /// W4A16 NVFP4 embedding lookup: ids[rows] -> out[rows, d] bf16, d % 16 == 0.
    pub fn embedNvfp4(k: *const Kernels, s: Stream, ids: u64, codes: u64, scales: u64, scale2: f32, out: u64, rows: usize, d: usize) !void {
        if (d % 16 != 0) return error.RowShape;
        if (rows == 0) return;
        var a: Args = .{};
        for ([_]u64{ ids, codes, scales }) |v| a.add(v);
        a.add(scale2);
        a.add(out);
        a.add(int(d));
        try go(k.embed_nvfp4, s, .{ rows, (d / 16 + 255) / 256, 1 }, 256, 0, &a);
    }

    /// Write rows of interleaved [k, v] (width 2 * kv_width) into paged KV caches.
    pub fn kvWrite(k: *const Kernels, s: Stream, sg: AttnSegs, kv: u64, rows: usize, kv_w: usize) !void {
        var a: Args = .{};
        a.add(sg);
        a.add(kv);
        a.add(int(2 * kv_w));
        a.add(@as(c_int, 0));
        a.add(int(kv_w));
        try go(k.kv_write, s, .{ rows, 1, 1 }, 256, 0, &a);
    }

    /// Decode attention over paged KV caches (G=8 or 16, head_dim=128).
    pub fn attend(k: *const Kernels, s: Stream, sg: AttnSegs, q: u64, po: u64, pm: u64, pl: u64, out: u64, xs: u64, rows: usize, h: usize, hk: usize, nch: usize, z: usize) !void {
        const g = h / hk;
        const q_w = h * c.head_dim;
        var a: Args = .{};
        a.add(sg);
        a.add(q);
        for ([_]u64{ po, pm, pl }) |v| a.add(v);
        for ([_]usize{ q_w, h, hk, g, page, nch }) |v| a.add(int(v));
        a.add(scale);
        try go(k.chunk, s, .{ rows, hk, z }, 256, 0, &a);
        var b: Args = .{};
        b.add(sg);
        for ([_]u64{ po, pm, pl, out, xs }) |v| b.add(v);
        for ([_]usize{ h, hk, g, page, nch }) |v| b.add(int(v));
        try go(k.merge, s, .{ rows, hk, 1 }, 256, 0, &b);
    }

    /// Prompt attention over paged KV caches (tf_pattn_gqa_128, G a multiple of 4).
    pub fn prompt(k: *const Kernels, s: Stream, q: u64, kc: u64, vc: u64, out: u64, p0: usize, rows: usize, h: usize, hk: usize, pt: u64, ps: usize) !void {
        const g = h / hk;
        var a: Args = .{};
        for ([_]u64{ q, kc, vc, out }) |v| a.add(v);
        for ([_]usize{ p0, rows, h, hk, g }) |v| a.add(int(v));
        a.add(scale);
        a.add(pt);
        a.add(@as(i64, @intCast(ps)));
        try go(k.pattn, s, .{ (rows + pattn_rows - 1) / pattn_rows, hk * (g / pattn_heads), 1 }, pattn_threads, pattn_smem, &a);
    }

    /// Prompt attention over paged KV caches with fused output sigmoid gate (`tf_pattn_gqa_128_gate`).
    pub fn promptGate(k: *const Kernels, s: Stream, q: u64, kc: u64, vc: u64, gate: u64, gate_ld: usize, out: u64, p0: usize, rows: usize, h: usize, hk: usize, pt: u64, ps: usize) !void {
        const g = h / hk;
        var a: Args = .{};
        for ([_]u64{ q, kc, vc, gate }) |v| a.add(v);
        a.add(int(gate_ld));
        a.add(out);
        for ([_]usize{ p0, rows, h, hk, g }) |v| a.add(int(v));
        a.add(scale);
        a.add(pt);
        a.add(@as(i64, @intCast(ps)));
        try go(k.pattn_gate, s, .{ (rows + pattn_rows - 1) / pattn_rows, hk * (g / pattn_heads), 1 }, pattn_threads, pattn_smem, &a);
    }
};

/// --precision: checkpoint, one-term W4A4 gate|up as the checkpoint's input_scale gives it; full, W4A16 throughout.
pub const Precision = enum { checkpoint, full };

/// The prompt FFN's modes: --precision when given, else TF_MG_MLP4 (default two) with TF_MG_DOWN4 following it.
pub fn promptFfn(precision: ?Precision, mlp4_env: ?u32, down4_env: ?u32) struct { mlp4: Mlp4, down4: Down4 } {
    if (precision) |p| return switch (p) {
        .checkpoint => .{ .mlp4 = .prompt, .down4 = .off },
        .full => .{ .mlp4 = .off, .down4 = .off },
    };
    const mlp4: Mlp4 = if (mlp4_env) |v| @fromBackingInt(v) else .two;
    const down4: Down4 = if (down4_env) |v| @fromBackingInt(v) else if (mlp4 == .two) .two else .off;
    return .{ .mlp4 = mlp4, .down4 = down4 };
}

test "prompt FFN: two-term by default, --precision over the environment, unset down follows gate|up" {
    const two = promptFfn(null, null, null);
    try std.testing.expectEqual(Mlp4.two, two.mlp4);
    try std.testing.expectEqual(Down4.two, two.down4);
    const ck = promptFfn(.checkpoint, @backingInt(Mlp4.two), @backingInt(Down4.two));
    try std.testing.expectEqual(Mlp4.prompt, ck.mlp4);
    try std.testing.expectEqual(Down4.off, ck.down4);
    const full = promptFfn(.full, null, null);
    try std.testing.expectEqual(Mlp4.off, full.mlp4);
    try std.testing.expectEqual(Down4.off, full.down4);
    const one = promptFfn(null, @backingInt(Mlp4.prompt), null);
    try std.testing.expectEqual(Down4.off, one.down4);
    const off_two = promptFfn(null, @backingInt(Mlp4.off), @backingInt(Down4.two));
    try std.testing.expectEqual(Mlp4.off, off_two.mlp4);
    try std.testing.expectEqual(Down4.two, off_two.down4);
}

/// TF_MG_DOWN4: prompt down on W4A16, one-term per-token or two-term (hi + lo) W4A4 rows (default with MLP4 two).
pub const Down4 = enum(u32) { off, one, two };
/// TF_MG_MLP4: W4A4 prompt MLPs; W4A4 gate|up on all rows, W4A16 down; W4A16; or two-term prompt gate|up (default).
pub const Mlp4 = enum(u32) { prompt, gate_up, off, two };
/// Prompt attention mode: --precision keeps W4A16; otherwise unset TF_MG_ATTN4 follows two-term MLP into `qg`.
pub fn promptAttn(precision: ?Precision, mlp4: Mlp4, attn4_env: ?u32) Attn4 {
    if (precision != null) return .off;
    if (attn4_env) |v| return @fromBackingInt(v);
    return if (mlp4 == .two) .qg else .off;
}

test "prompt attention: qg follows two-term MLP, --precision keeps W4A16" {
    try std.testing.expectEqual(Attn4.qg, promptAttn(null, .two, null));
    try std.testing.expectEqual(Attn4.off, promptAttn(null, .prompt, null));
    try std.testing.expectEqual(Attn4.off, promptAttn(.full, .two, @backingInt(Attn4.qg)));
    try std.testing.expectEqual(Attn4.off, promptAttn(.checkpoint, .two, null));
    try std.testing.expectEqual(Attn4.off, promptAttn(null, .two, @backingInt(Attn4.off)));
}

/// TF_MG_ATTN4: prompt attention on W4A16, both qkvg and o two-term, qkvg only, o only, or q|gate two-term + k|v W4A16.
pub const Attn4 = enum(u32) {
    off,
    two,
    qkvg,
    o,
    qg,

    /// Whether the qkvg (else the o) projection takes two-term rows.
    pub fn takes(a: Attn4, qkvg_proj: bool) bool {
        return a == .two or a == (if (qkvg_proj) Attn4.qkvg else Attn4.o);
    }
};

/// muse_glimmer_w4a4.cu: the prompt MLP as trained, NVFP4 rows x NVFP4 weights on the block-scaled FP4 mma.
pub const W4a4 = struct {
    mod: cuda.Module,
    quant: Function,
    quant_row: Function,
    gemm: Function,
    gemm_narrow: Function,
    gemm_swiglu: Function,
    quant_row2: Function,
    quant_row2_amax: Function,
    gemm2: Function,
    gemm2_narrow: Function,
    gemm_swiglu_decode: Function,
    gemm2_swiglu: Function,
    gemm2_swiglu_amax: Function,
    gemm2_swiglu_d16: Function,
    gemm2_swiglu_d64: Function,
    gemm2_swiglu_d256: Function,
    gemm2_d16: Function,
    gemm2_d64: Function,
    add_rms_quant2: Function,
    rms_add_rms_quant2: Function,

    /// Activation scales: the package's static input_scale, or the QAT recipe's per-token 2688 / row amax.
    pub const Scales = enum { static, token };
    const bm = 128;
    const threads = 256;
    const threads2 = 288;
    /// Row tiles a band of the raster, so a wave of tiles shares its weight and row loads in L2.
    const band = 8;
    /// Down takes 192-column tiles up to this many row tiles, where they fill the waves better than 256.
    const narrow_rows_t = 8;
    /// muse_glimmer_w4a4.cu stages of 2 steps: 128 rows (32 + 4 B), `tiles` weight tiles (2048 + 256 B), 2 mbarriers.
    fn shared(stages: u32, tiles: u32) u32 {
        return stages * 2 * (bm * 32 + bm * 4 + tiles * (2048 + 256)) + stages * 16;
    }
    /// Wide (gate|up, down) and Narrow (down at few row tiles).
    pub const smem: u32 = shared(3, 4);
    pub const smem_narrow: u32 = shared(4, 3);
    /// Two-term rows, stages of `ks` steps: 2 x `bm_t` rows (36 B/row), `tiles` weights (2304 B), 2 mbarriers.
    fn shared2BM(bm_t: u32, stages: u32, ks: u32, tiles: u32) u32 {
        return stages * ks * (2 * (bm_t * 32 + bm_t * 4) + tiles * (2048 + 256)) + stages * 16;
    }
    /// Pair2 (2 blocks/SM, 128-col tile) and Narrow2: projections on two-term rows.
    pub const smem2: u32 = shared2BM(bm, 3, 1, 2);
    pub const smem2_narrow: u32 = shared2BM(bm, 5, 1, 3);
    /// Decode and verify tiles for 1 to 256 rows: the same bits as Pair2 and Narrow2.
    pub const smem2_d16: u32 = shared2BM(16, 4, 2, 2);
    pub const smem2_d64: u32 = shared2BM(64, 4, 1, 2);
    pub const smem2_d256: u32 = shared2BM(256, 4, 1, 2);
    pub const smem2_d16n: u32 = shared2BM(16, 4, 2, 1);
    pub const smem2_d64n: u32 = shared2BM(64, 4, 1, 1);
    /// Decode gate|up: 128-column tiles (64 SwiGLU features), three stages.
    pub const smem_decode: u32 = shared(3, 2);

    /// Load the default muse_glimmer_w4a4 image.
    pub fn load(d: *const cuda.Driver) !W4a4 { return loadImage(d, cuda.kernels.muse_glimmer_w4a4); }

    pub fn loadImage(d: *const cuda.Driver, image: []const u8) !W4a4 {
        var mod = try cuda.Module.load(d, image);
        errdefer mod.unload();
        const q: W4a4 = .{
            .mod = mod,
            .quant = try mod.function("tf_mg4_quant"),
            .quant_row = try mod.function("tf_mg4_quant_row"),
            .gemm = try mod.function("tf_mg4_gemm"),
            .gemm_narrow = try mod.function("tf_mg4_gemm_narrow"),
            .gemm_swiglu = try mod.function("tf_mg4_gemm_swiglu"),
            .quant_row2 = try mod.function("tf_mg4_quant_row2"),
            .quant_row2_amax = try mod.function("tf_mg4_quant_row2_amax"),
            .gemm2 = try mod.function("tf_mg4_gemm2"),
            .gemm2_narrow = try mod.function("tf_mg4_gemm2_narrow"),
            .gemm_swiglu_decode = try mod.function("tf_mg4_gemm_swiglu_decode"),
            .gemm2_swiglu = try mod.function("tf_mg4_gemm2_swiglu"),
            .gemm2_swiglu_amax = try mod.function("tf_mg4_gemm2_swiglu_amax"),
            .gemm2_swiglu_d16 = try mod.function("tf_mg4_gemm2_swiglu_d16"),
            .gemm2_swiglu_d64 = try mod.function("tf_mg4_gemm2_swiglu_d64"),
            .gemm2_swiglu_d256 = try mod.function("tf_mg4_gemm2_swiglu_d256"),
            .gemm2_d16 = try mod.function("tf_mg4_gemm2_d16"),
            .gemm2_d64 = try mod.function("tf_mg4_gemm2_d64"),
            .add_rms_quant2 = try mod.function("tf_mg4_add_rms_quant2"),
            .rms_add_rms_quant2 = try mod.function("tf_mg4_rms_add_rms_quant2"),
        };
        try q.gemm.allowDynamicShared(smem);
        try q.gemm_narrow.allowDynamicShared(smem_narrow);
        try q.gemm_swiglu.allowDynamicShared(smem);
        try q.gemm2.allowDynamicShared(smem2);
        try q.gemm2_narrow.allowDynamicShared(smem2_narrow);
        try q.gemm_swiglu_decode.allowDynamicShared(smem_decode);
        try q.gemm2_swiglu.allowDynamicShared(smem2);
        try q.gemm2_swiglu_amax.allowDynamicShared(smem2);
        try q.gemm2_swiglu_d16.allowDynamicShared(smem2_d16);
        try q.gemm2_swiglu_d64.allowDynamicShared(smem2_d64);
        try q.gemm2_swiglu_d256.allowDynamicShared(smem2_d256);
        try q.gemm2_d16.allowDynamicShared(smem2_d16n);
        try q.gemm2_d64.allowDynamicShared(smem2_d64n);
        return q;
    }

    /// Whether the MLP weights take this path: NVFP4 with input scales, 128-input stages, 128-feature tiles.
    pub fn eligible(gate: cuda.qmmf.Weight, up: cuda.qmmf.Weight, down: cuda.qmmf.Weight) bool {
        return gate.mode == .fp4 and up.mode == .fp4 and down.mode == .fp4 and gate.act > 0 and up.act == gate.act and
            down.act > 0 and gate.n == up.n and gate.k == up.k and gate.k % 128 == 0 and down.k == gate.n and
            down.k % 128 == 0 and gate.n % 128 == 0 and down.n % 64 == 0;
    }

    /// Whether `w` takes two-term rows: NVFP4 qmm.pack, 64-input steps, 64-feature tiles.
    pub fn eligible2(w: cuda.qmmf.Weight) bool { return w.mode == .fp4 and w.k % 64 == 0 and w.n % 64 == 0; }

    /// x [rows, k] bf16 to two-term per-token rows (hi + lo on one g) in gemm2's tiles; codes, sf: rows to 128 x k.
    pub fn quantize2(q: *const W4a4, s: Stream, x: u64, ldx: usize, k: usize, rows: usize, codes: u64, sf: u64, inv: u64) !void {
        var a: Args = .{};
        a.add(x);
        a.add(int(ldx));
        a.add(int(k));
        for ([_]u64{ codes, sf, inv }) |v| a.add(v);
        try goDep(q.quant_row2, s, .{ rows, 1, 1 }, 256, 0, &a, rows <= 256);
    }

    /// out [rows, w.n] = x w^T on two-term rows: Pair2 (2 blocks/SM, 128-col tile; band 4 at K > 8192 for L2 fit).
    pub fn rows2(q: *const W4a4, s: Stream, w: cuda.qmmf.Weight, x: u64, codes: u64, sf: u64, inv: u64, out: u64, rows: usize) !void {
        try q.quantize2(s, x, w.k, w.k, rows, codes, sf, inv);
        try q.rows2Pre(s, w, codes, sf, inv, w.scale, out, rows);
    }

    /// Two-term GEMM on quantized rows: 1-row-tile kernels to 256 rows, Pair2 past; the same bits either way.
    pub fn rows2Pre(q: *const W4a4, s: Stream, w: cuda.qmmf.Weight, codes: u64, sf: u64, inv: u64, alpha: f32, out: u64, rows: usize) !void {
        if (rows <= 16 and w.k % 128 == 0) {
            try productTile(s, q.gemm2_d16, 16, 128, smem2_d16n, 64, band, codes, sf, inv, w, alpha, null, 0, out, rows, true);
        } else if (rows <= 64) {
            try productTile(s, q.gemm2_d64, 64, 128, smem2_d64n, 64, band, codes, sf, inv, w, alpha, null, 0, out, rows, true);
        } else if (rows <= 256 and w.n <= 16384) {
            try productTile(s, q.gemm2_narrow, bm, threads, smem2_narrow, 192, band, codes, sf, inv, w, alpha, null, 0, out, rows, true);
        } else {
            const b: usize = if (w.k > 8192) 4 else band;
            try productEx(s, q.gemm2, threads2, smem2, 128, b, codes, sf, inv, w, alpha, null, 0, out, rows, rows <= 256);
        }
    }

    /// y [rows, inter] = swiglu(gate x, up x) on two-term rows, tf_swiglu_rows' epilogue; codes, sf: rows to 128 x k.
    pub fn gateUp2(q: *const W4a4, s: Stream, x: u64, gate: cuda.qmmf.Weight, up: cuda.qmmf.Weight, y: u64, codes: u64, sf: u64, inv: u64, rows: usize) !void {
        try q.quantize2(s, x, gate.k, gate.k, rows, codes, sf, inv);
        try gateUp2Rows(q, s, gate, up, y, codes, sf, inv, rows);
    }

    /// gateUp2 on quantized rows (addRmsQuant2): 1-row-tile kernels to 256 rows, Pair2 64-feature tiles past.
    pub fn gateUp2Rows(q: *const W4a4, s: Stream, gate: cuda.qmmf.Weight, up: cuda.qmmf.Weight, y: u64, codes: u64, sf: u64, inv: u64, rows: usize) !void {
        if (rows <= 16 and gate.k % 128 == 0) {
            try productTile(s, q.gemm2_swiglu_d16, 16, 128, smem2_d16, 64, band, codes, sf, inv, gate, gate.scale, up, up.scale, y, rows, true);
        } else if (rows <= 192) {
            try productTile(s, q.gemm2_swiglu_d64, 64, 256, smem2_d64, 64, band, codes, sf, inv, gate, gate.scale, up, up.scale, y, rows, true);
        } else if (rows <= 256) {
            try productTile(s, q.gemm2_swiglu_d256, 256, 256, smem2_d256, 64, band, codes, sf, inv, gate, gate.scale, up, up.scale, y, rows, true);
        } else try productEx(s, q.gemm2_swiglu, threads2, smem2, 64, band, codes, sf, inv, gate, gate.scale, up, up.scale, y, rows, false);
    }

    /// One-pass two-term per-token quant using precomputed bit-exact row_amax (uint32_t order-preserving abs max).
    pub fn quantize2Amax(q: *const W4a4, s: Stream, x: u64, ldx: usize, k: usize, row_amax: u64, rows: usize, codes: u64, sf: u64, inv: u64) !void {
        var a: Args = .{};
        a.add(x);
        a.add(int(ldx));
        a.add(int(k));
        for ([_]u64{ row_amax, codes, sf, inv }) |v| a.add(v);
        try go(q.quant_row2_amax, s, .{ rows, 1, 1 }, 256, 0, &a);
    }

    /// Two-term GEMM on rows quantized via precomputed bit-exact `row_amax` (1-pass DRAM read of `x`).
    pub fn rows2Amax(q: *const W4a4, s: Stream, w: cuda.qmmf.Weight, x: u64, row_amax: u64, codes: u64, sf: u64, inv: u64, out: u64, rows: usize) !void {
        try q.quantize2Amax(s, x, w.k, w.k, row_amax, rows, codes, sf, inv);
        try q.rows2Pre(s, w, codes, sf, inv, w.scale, out, rows);
    }

    /// gateUp2Rows plus bit-exact per-row abs max into `row_amax` (u32[rows]) for 1-pass down quantization.
    pub fn gateUp2RowsAmax(q: *const W4a4, d: *const cuda.Driver, s: Stream, gate: cuda.qmmf.Weight, up: cuda.qmmf.Weight, y: u64, row_amax: u64, codes: u64, sf: u64, inv: u64, rows: usize) !void {
        try d.check(d.api.cuMemsetD32Async(row_amax, 0, rows, s.handle), "cuMemsetD32Async");
        const rows_t = (rows + bm - 1) / bm;
        var a: Args = .{};
        for ([_]u64{ codes, sf, inv, gate.codes, gate.scales }) |v| a.add(v);
        a.add(gate.scale);
        a.add(up.codes);
        a.add(up.scales);
        a.add(up.scale);
        a.add(y);
        for ([_]usize{ rows, gate.n, gate.k, @min(rows_t, band) }) |v| a.add(int(v));
        a.add(row_amax);
        try goDep(q.gemm2_swiglu_amax, s, .{ rows_t * ((gate.n + 63) / 64), 1, 1 }, threads2, smem2, &a, false);
    }

    /// norms.addRmsH (f32 weights) and quantize2 of its output in one launch, the same bytes; y stored unless null.
    pub fn addRmsQuant2(q: *const W4a4, s: Stream, x: u64, r: u64, w: u64, h: u64, y: ?u64, rows: usize, width: usize, eps: f32, codes: u64, sf: u64, inv: u64) !void {
        if (width % 64 != 0 or width > 8192) return error.RowShape;
        if (rows == 0) return;
        var a: Args = .{};
        for ([_]u64{ x, r, w, h, y orelse 0 }) |v| a.add(v);
        a.add(int(width));
        a.add(eps);
        for ([_]u64{ codes, sf, inv }) |v| a.add(v);
        try goDep(q.add_rms_quant2, s, .{ rows, 1, 1 }, 256, 0, &a, true);
    }

    /// rms(o, wb, eps_b) as norms.rms stores it, then addRmsQuant2(that branch, r, ...) in one launch, the same bytes.
    pub fn rmsAddRmsQuant2(q: *const W4a4, s: Stream, o: u64, wb: u64, eps_b: f32, r: u64, w: u64, h: u64, y: ?u64, rows: usize, width: usize, eps: f32, codes: u64, sf: u64, inv: u64) !void {
        if (width % 64 != 0 or width > 8192) return error.RowShape;
        if (rows == 0) return;
        var a: Args = .{};
        a.add(o);
        a.add(wb);
        a.add(eps_b);
        for ([_]u64{ r, w, h, y orelse 0 }) |v| a.add(v);
        a.add(int(width));
        a.add(eps);
        for ([_]u64{ codes, sf, inv }) |v| a.add(v);
        try goDep(q.rms_add_rms_quant2, s, .{ rows, 1, 1 }, 256, 0, &a, true);
    }

    /// x [rows, k] bf16 to NVFP4 codes and e4m3 scales in the GEMMs' 128-row tiles, and (token) fp32 inv [rows].
    fn quantize(q: *const W4a4, s: Stream, scales: Scales, x: u64, rows: usize, k: usize, act: f32, codes: u64, sf: u64, inv: u64) !void {
        return q.quantizeDep(s, scales, x, rows, k, act, codes, sf, inv, false);
    }

    fn quantizeDep(q: *const W4a4, s: Stream, scales: Scales, x: u64, rows: usize, k: usize, act: f32, codes: u64, sf: u64, inv: u64, pdl: bool) !void {
        var a: Args = .{};
        a.add(x);
        a.add(int(k));
        switch (scales) {
            .static => {
                a.add(int(rows));
                a.add(int(k));
                a.add(1.0 / act);
                a.add(codes);
                a.add(sf);
                try goDep(q.quant, s, .{ (rows * (k / 16) + 127) / 128, 1, 1 }, 128, 0, &a, pdl);
            },
            .token => {
                a.add(int(k));
                a.add(codes);
                a.add(sf);
                a.add(inv);
                try go(q.quant_row, s, .{ rows, 1, 1 }, 256, 0, &a);
            },
        }
    }

    /// One GEMM launch over row tiles x column tiles of `cols` outputs (SwiGLU: gate and up features each).
    fn product(s: Stream, f: Function, shared_bytes: u32, cols: usize, codes: u64, sf: u64, inv: u64, w: cuda.qmmf.Weight, alpha: f32, w2: ?cuda.qmmf.Weight, alpha2: f32, out: u64, rows: usize) !void {
        return productTile(s, f, bm, threads, shared_bytes, cols, band, codes, sf, inv, w, alpha, w2, alpha2, out, rows, false);
    }

    fn productDep(s: Stream, f: Function, shared_bytes: u32, cols: usize, codes: u64, sf: u64, inv: u64, w: cuda.qmmf.Weight, alpha: f32, w2: ?cuda.qmmf.Weight, alpha2: f32, out: u64, rows: usize, pdl: bool) !void {
        return productTile(s, f, bm, threads, shared_bytes, cols, band, codes, sf, inv, w, alpha, w2, alpha2, out, rows, pdl);
    }

    fn productEx(s: Stream, f: Function, block_threads: usize, shared_bytes: u32, cols: usize, grp_band: usize, codes: u64, sf: u64, inv: u64, w: cuda.qmmf.Weight, alpha: f32, w2: ?cuda.qmmf.Weight, alpha2: f32, out: u64, rows: usize, pdl: bool) !void {
        return productTile(s, f, bm, block_threads, shared_bytes, cols, grp_band, codes, sf, inv, w, alpha, w2, alpha2, out, rows, pdl);
    }

    /// One launch over `bm_t`-row tiles x `cols`-output tiles, `grp_band` row tiles a raster band.
    fn productTile(s: Stream, f: Function, bm_t: usize, block_threads: usize, shared_bytes: u32, cols: usize, grp_band: usize, codes: u64, sf: u64, inv: u64, w: cuda.qmmf.Weight, alpha: f32, w2: ?cuda.qmmf.Weight, alpha2: f32, out: u64, rows: usize, pdl: bool) !void {
        const rows_t = (rows + bm_t - 1) / bm_t;
        var a: Args = .{};
        for ([_]u64{ codes, sf, inv, w.codes, w.scales }) |v| a.add(v);
        a.add(alpha);
        a.add(if (w2) |u| u.codes else 0);
        a.add(if (w2) |u| u.scales else 0);
        a.add(alpha2);
        a.add(out);
        for ([_]usize{ rows, w.n, w.k, @min(rows_t, grp_band) }) |v| a.add(int(v));
        try goDep(f, s, .{ rows_t * ((w.n + cols - 1) / cols), 1, 1 }, block_threads, shared_bytes, &a, pdl);
    }

    /// y [rows, inter] = swiglu(gate x, up x) on static scales; one row's bits whatever the row count (decode too).
    pub fn gateUp(q: *const W4a4, s: Stream, x: u64, gate: cuda.qmmf.Weight, up: cuda.qmmf.Weight, y: u64, codes: u64, sf: u64, rows: usize) !void {
        const dec = rows <= bm; // decode rows: the narrower tile, dependent launches (prompt rows: Wide, its bits too)
        try q.quantizeDep(s, .static, x, rows, gate.k, gate.act, codes, sf, 0, dec);
        const f = if (dec) q.gemm_swiglu_decode else q.gemm_swiglu;
        try productDep(s, f, if (dec) smem_decode else smem, if (dec) 64 else 128, codes, sf, 0, gate, gate.scale * gate.act, up, up.scale * up.act, y, rows, dec);
    }

    /// y = swiglu(gate x, up x) on `scales`, then out = down(y) unless `d` is null; codes, sf: rows to 128.
    pub fn mlp(q: *const W4a4, s: Stream, scales: Scales, x: u64, gate: cuda.qmmf.Weight, up: cuda.qmmf.Weight, d: ?cuda.qmmf.Weight, down4: Down4, y: u64, codes: u64, sf: u64, inv: u64, out: u64, rows: usize) !void {
        const tok = scales == .token;
        const row_inv: u64 = if (tok) inv else 0;
        try q.quantize(s, scales, x, rows, gate.k, gate.act, codes, sf, inv);
        const ag = if (tok) gate.scale else gate.scale * gate.act;
        const au = if (tok) up.scale else up.scale * up.act;
        try product(s, q.gemm_swiglu, smem, 128, codes, sf, row_inv, gate, ag, up, au, y, rows);
        try q.downRows(s, d orelse return, down4, y, codes, sf, inv, out, rows);
    }

    /// out = down(y) on one-term per-token or two-term W4A4 rows (`down4` not off); codes, sf: rows to 128.
    pub fn downRows(q: *const W4a4, s: Stream, dw: cuda.qmmf.Weight, down4: Down4, y: u64, codes: u64, sf: u64, inv: u64, out: u64, rows: usize) !void {
        if (down4 == .two) return q.rows2(s, dw, y, codes, sf, inv, out, rows);
        // down's rows on per-token scales: last-row KL 0.020 / 0.012 vs static's 0.028 / 0.013 (24 / 72 prompts)
        try q.quantize(s, .token, y, rows, dw.k, dw.act, codes, sf, inv);
        const ad = dw.scale;
        if ((rows + bm - 1) / bm <= narrow_rows_t) {
            try product(s, q.gemm_narrow, smem_narrow, 192, codes, sf, inv, dw, ad, null, 0, out, rows);
        } else try product(s, q.gemm, smem, 256, codes, sf, inv, dw, ad, null, 0, out, rows);
    }
};

test "W4A4 prompt tile shared bytes match muse_glimmer_w4a4.cu" {
    const W = W4a4;
    const got = [_]u32{ W.smem, W.smem_narrow, W.smem2, W.smem2_narrow, W.smem2_d16, W.smem2_d64, W.smem2_d16n, W.smem2_d64n, W.smem2_d256, W.smem_decode };
    try std.testing.expectEqualSlices(u32, &.{ 82992, 92224, 41520, 80720, 46144, 36928, 27712, 27712, 92224, 55344 }, &got);
    try std.testing.expectEqual(@as(usize, 16), c.query_heads / c.kv_heads);
    try std.testing.expectEqual(@as(usize, 304), @sizeOf(AttnSegs));
    try std.testing.expectEqual(@as(u32, 32768), pattn_smem);
    try std.testing.expectEqual(@as(usize, 0), (c.query_heads / c.kv_heads) % pattn_heads);
    try std.testing.expectEqual(@as(usize, 0), c.hidden % 64);
    try std.testing.expectEqual(@as(usize, 0), c.intermediate % 64);
}
