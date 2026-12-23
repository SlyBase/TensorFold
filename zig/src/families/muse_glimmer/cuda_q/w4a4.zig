//! Muse Glimmer 1.5 W4A4 CUDA launches (muse_glimmer_w4a4.cu): one-term and two-term NVFP4 GEMMs and fused norms.
const std = @import("std");
const cuda = @import("cuda");

const Args = cuda.Args;
const Function = cuda.Function;
const Stream = cuda.Stream;

fn go(f: Function, s: Stream, grid: [3]usize, block: usize, smem: u32, a: *Args) !void {
    return goDep(f, s, grid, block, smem, a, false);
}

fn int(x: usize) c_int {
    return @intCast(x);
}

/// go() as a dependent launch when `pdl`: the kernel waits on its predecessor itself (griddepcontrol.wait).
fn goDep(f: Function, s: Stream, grid: [3]usize, block: usize, smem: u32, a: *Args, pdl: bool) !void {
    const g: cuda.Dim3 = .{ .x = @intCast(grid[0]), .y = @intCast(grid[1]), .z = @intCast(grid[2]) };
    try cuda.launch.launch(f, .{ .grid = g, .block = .{ .x = @intCast(block) }, .shared = smem, .pdl = pdl }, s, a);
}

/// TF_MG_DOWN4: prompt down on W4A16, one-term per-token or two-term (hi + lo) W4A4 rows (default with MLP4 two).
pub const Down4 = enum(u32) { off, one, two };

/// muse_glimmer_w4a4.cu: the prompt MLP as trained, NVFP4 rows x NVFP4 weights on the block-scaled FP4 mma.
pub const W4a4 = struct {
    mod: cuda.Module,
    quant: Function,
    quant_row: Function,
    gemm: Function,
    gemm_narrow: Function,
    gemm_swiglu: Function,
    gemm_p1: Function,
    gemm_swiglu_p1: Function,
    quant_row2: Function,
    quant_row2_amax: Function,
    gemm2: Function,
    gemm2_narrow: Function,
    gemm_swiglu_decode: Function,
    gemm2_swiglu: Function,
    gemm2_swiglu_amax: Function,
    gemm2_swiglu_d16: Function,
    gemm2_swiglu_d64: Function,
    gemm2_swiglu_d64_amax: Function,
    gemm2_swiglu_d256: Function,
    gemm2_d16: Function,
    gemm2_d64: Function,
    gemm2_d64w: Function,
    gate_quant2_head128: Function,
    gemm2_head128_s3: Function,
    gemm2_head128_s4: Function,
    gemm2_head128_n192: Function,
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
    /// One-term per-token rows, Pair1 (2 blocks/SM, 128-col tile) and Pair1Swi (SwiGLU).
    pub const smem_p1: u32 = 4 * (bm * 32 + bm * 4 + 2 * (2048 + 256)) + 4 * 16;
    pub const smem_p1_swi: u32 = shared(3, 2);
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
    pub const smem2_h64s3: u32 = shared2BM(64, 3, 1, 2);
    pub const smem2_h64s4: u32 = shared2BM(64, 4, 1, 2);
    pub const smem2_h128n192: u32 = shared2BM(128, 3, 1, 3);
    /// Decode gate|up: 128-column tiles (64 SwiGLU features), three stages.
    pub const smem_decode: u32 = shared(3, 2);

    /// Load the default muse_glimmer_w4a4 image.
    pub fn load(d: *const cuda.Driver) !W4a4 {
        return loadImage(d, cuda.kernels.muse_glimmer_w4a4);
    }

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
            .gemm_p1 = try mod.function("tf_mg4_gemm_p1"),
            .gemm_swiglu_p1 = try mod.function("tf_mg4_gemm_swiglu_p1"),
            .quant_row2 = try mod.function("tf_mg4_quant_row2"),
            .quant_row2_amax = try mod.function("tf_mg4_quant_row2_amax"),
            .gemm2 = try mod.function("tf_mg4_gemm2"),
            .gemm2_narrow = try mod.function("tf_mg4_gemm2_narrow"),
            .gemm_swiglu_decode = try mod.function("tf_mg4_gemm_swiglu_decode"),
            .gemm2_swiglu = try mod.function("tf_mg4_gemm2_swiglu"),
            .gemm2_swiglu_amax = try mod.function("tf_mg4_gemm2_swiglu_amax"),
            .gemm2_swiglu_d16 = try mod.function("tf_mg4_gemm2_swiglu_d16"),
            .gemm2_swiglu_d64 = try mod.function("tf_mg4_gemm2_swiglu_d64"),
            .gemm2_swiglu_d64_amax = try mod.function("tf_mg4_gemm2_swiglu_d64_amax"),
            .gemm2_swiglu_d256 = try mod.function("tf_mg4_gemm2_swiglu_d256"),
            .gemm2_d16 = try mod.function("tf_mg4_gemm2_d16"),
            .gemm2_d64 = try mod.function("tf_mg4_gemm2_d64"),
            .gemm2_d64w = try mod.function("tf_mg4_gemm2_d64w"),
            .gate_quant2_head128 = try mod.function("tf_mg4_gate_quant2_head128"),
            .gemm2_head128_s3 = try mod.function("tf_mg4_gemm2_head128_s3"),
            .gemm2_head128_s4 = try mod.function("tf_mg4_gemm2_head128_s4"),
            .gemm2_head128_n192 = try mod.function("tf_mg4_gemm2_head128_n192"),
            .add_rms_quant2 = try mod.function("tf_mg4_add_rms_quant2"),
            .rms_add_rms_quant2 = try mod.function("tf_mg4_rms_add_rms_quant2"),
        };
        try q.gemm.allowDynamicShared(smem);
        try q.gemm_narrow.allowDynamicShared(smem_narrow);
        try q.gemm_swiglu.allowDynamicShared(smem);
        try q.gemm_p1.allowDynamicShared(smem_p1);
        try q.gemm_swiglu_p1.allowDynamicShared(smem_p1_swi);
        try q.gemm2.allowDynamicShared(smem2);
        try q.gemm2_narrow.allowDynamicShared(smem2_narrow);
        try q.gemm_swiglu_decode.allowDynamicShared(smem_decode);
        try q.gemm2_swiglu.allowDynamicShared(smem2);
        try q.gemm2_swiglu_amax.allowDynamicShared(smem2);
        try q.gemm2_swiglu_d16.allowDynamicShared(smem2_d16);
        try q.gemm2_swiglu_d64.allowDynamicShared(smem2_d64);
        try q.gemm2_swiglu_d64_amax.allowDynamicShared(smem2_d64);
        try q.gemm2_swiglu_d256.allowDynamicShared(smem2_d256);
        try q.gemm2_d16.allowDynamicShared(smem2_d16n);
        try q.gemm2_d64.allowDynamicShared(smem2_d64n);
        try q.gemm2_d64w.allowDynamicShared(smem2_d64);
        try q.gemm2_head128_s3.allowDynamicShared(smem2_h64s3);
        try q.gemm2_head128_s4.allowDynamicShared(smem2_h64s4);
        try q.gemm2_head128_n192.allowDynamicShared(smem2_h128n192);
        return q;
    }

    /// Whether the MLP weights take this path: NVFP4 with input scales, 128-input stages, 128-feature tiles.
    pub fn eligible(gate: cuda.qmmf.Weight, up: cuda.qmmf.Weight, down: cuda.qmmf.Weight) bool {
        return gate.mode == .fp4 and up.mode == .fp4 and down.mode == .fp4 and gate.act > 0 and up.act == gate.act and
            down.act > 0 and gate.n == up.n and gate.k == up.k and gate.k % 128 == 0 and down.k == gate.n and
            down.k % 128 == 0 and gate.n % 128 == 0 and down.n % 64 == 0;
    }

    /// Whether `w` takes two-term rows: NVFP4 qmm.pack, 64-input steps, 64-feature tiles.
    pub fn eligible2(w: cuda.qmmf.Weight) bool {
        return w.mode == .fp4 and w.k % 64 == 0 and w.n % 64 == 0;
    }

    /// Whether `w` takes per-head (128-col) two-term rows (o_proj): NVFP4, 128-input heads, 64-feature tiles.
    pub fn eligibleHead2(w: cuda.qmmf.Weight) bool {
        return w.mode == .fp4 and w.k % 128 == 0 and w.n % 64 == 0;
    }

    /// Fused output gate (when gate != 0) + per-head 128-col two-term W4A4 o_proj; bit-exact across row counts.
    pub fn oHead2(q: *const W4a4, s: Stream, att: u64, gate: u64, gate_ld: usize, w: cuda.qmmf.Weight, codes: u64, sf: u64, inv_head: u64, out: u64, rows: usize) !void {
        if (rows == 0) return;
        const pdl = rows <= 256;
        var qa: Args = .{};
        qa.add(att);
        qa.add(gate);
        qa.add(int(gate_ld));
        qa.add(int(w.k));
        for ([_]u64{ codes, sf, inv_head }) |v| qa.add(v);
        const head_blocks = (w.k / 128 + 7) / 8;
        try goDep(q.gate_quant2_head128, s, .{ rows, head_blocks, 1 }, 256, 0, &qa, pdl);
        const use_n192 = rows > 64 and rows <= 128;
        const bm_t: usize = if (use_n192) 128 else 64;
        const bn_t: usize = if (use_n192) 192 else 128;
        const rows_t = (rows + bm_t - 1) / bm_t;
        var ga: Args = .{};
        for ([_]u64{ codes, sf, inv_head, w.codes, w.scales }) |v| ga.add(v);
        ga.add(w.scale);
        ga.add(out);
        for ([_]usize{ rows, w.n, w.k, @min(rows_t, band) }) |v| ga.add(int(v));
        const f = if (rows <= 64) q.gemm2_head128_s3 else if (use_n192) q.gemm2_head128_n192 else q.gemm2_head128_s4;
        const sm = if (rows <= 64) smem2_h64s3 else if (use_n192) smem2_h128n192 else smem2_h64s4;
        try goDep(f, s, .{ rows_t * ((w.n + bn_t - 1) / bn_t), 1, 1 }, threads, sm, &ga, pdl);
    }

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

    /// Two-term GEMM on quantized rows: 1-row-tile kernels to 128 rows, Pair2 past; the same bits either way.
    pub fn rows2Pre(q: *const W4a4, s: Stream, w: cuda.qmmf.Weight, codes: u64, sf: u64, inv: u64, alpha: f32, out: u64, rows: usize) !void {
        if (rows <= 16 and w.k % 128 == 0) {
            try productTile(s, q.gemm2_d16, 16, 128, smem2_d16n, 64, band, codes, sf, inv, w, alpha, null, 0, out, rows, true);
        } else if (rows <= 64) {
            try productTile(s, q.gemm2_d64, 64, 128, smem2_d64n, 64, band, codes, sf, inv, w, alpha, null, 0, out, rows, true);
        } else if (rows <= 128 and w.n <= 16384) {
            try productTile(s, q.gemm2_narrow, bm, threads, smem2_narrow, 192, band, codes, sf, inv, w, alpha, null, 0, out, rows, true);
        } else if (rows <= 192 and w.n <= 16384) {
            try productTile(s, q.gemm2_d64w, 64, threads, smem2_d64, 128, band, codes, sf, inv, w, alpha, null, 0, out, rows, true);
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

    /// gateUp2 on quantized rows (addRmsQuant2): 1-row-tile kernels to 128 rows, Pair2 64-feature tiles past.
    pub fn gateUp2Rows(q: *const W4a4, s: Stream, gate: cuda.qmmf.Weight, up: cuda.qmmf.Weight, y: u64, codes: u64, sf: u64, inv: u64, rows: usize) !void {
        if (rows <= 16 and gate.k % 128 == 0) {
            try productTile(s, q.gemm2_swiglu_d16, 16, 128, smem2_d16, 64, band, codes, sf, inv, gate, gate.scale, up, up.scale, y, rows, true);
        } else if (rows <= 128) {
            try productTile(s, q.gemm2_swiglu_d64, 64, 256, smem2_d64, 64, band, codes, sf, inv, gate, gate.scale, up, up.scale, y, rows, true);
        } else try productEx(s, q.gemm2_swiglu, threads2, smem2, 64, band, codes, sf, inv, gate, gate.scale, up, up.scale, y, rows, rows <= 256);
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
        const bm_t: usize = if (rows <= 128) 64 else bm;
        const rows_t = (rows + bm_t - 1) / bm_t;
        var a: Args = .{};
        for ([_]u64{ codes, sf, inv, gate.codes, gate.scales }) |v| a.add(v);
        a.add(gate.scale);
        a.add(up.codes);
        a.add(up.scales);
        a.add(up.scale);
        a.add(y);
        for ([_]usize{ rows, gate.n, gate.k, @min(rows_t, band) }) |v| a.add(int(v));
        a.add(row_amax);
        const f = if (rows <= 128) q.gemm2_swiglu_d64_amax else q.gemm2_swiglu_amax;
        const thr: usize = if (rows <= 128) threads else threads2;
        const sm = if (rows <= 128) smem2_d64 else smem2;
        try goDep(f, s, .{ rows_t * ((gate.n + 63) / 64), 1, 1 }, thr, sm, &a, rows <= 256);
    }

    /// One-term per-token row quantization (drafter W4A4).
    pub fn quantize1(q: *const W4a4, s: Stream, x: u64, ldx: usize, k: usize, rows: usize, codes: u64, sf: u64, inv: u64) !void {
        var a: Args = .{};
        a.add(x);
        a.add(int(ldx));
        a.add(int(k));
        for ([_]u64{ codes, sf, inv }) |v| a.add(v);
        try goDep(q.quant_row, s, .{ rows, 1, 1 }, 256, 0, &a, rows <= 256);
    }

    /// One-term per-token GEMM on quantized rows: Pair1 (BN=128) for smaller shapes, Narrow (BN=192) for wide/deep.
    pub fn rows1Pre(q: *const W4a4, s: Stream, w: cuda.qmmf.Weight, codes: u64, sf: u64, inv: u64, alpha: f32, out: u64, rows: usize) !void {
        const b: usize = if (w.k > 8192) 4 else band;
        if (w.k % 128 == 0 and (w.k > 8192 or w.n > 8192)) {
            try productEx(s, q.gemm_narrow, threads, smem_narrow, 192, b, codes, sf, inv, w, alpha, null, 0, out, rows, rows <= 256);
        } else {
            try productEx(s, q.gemm_p1, threads2, smem_p1, 128, b, codes, sf, inv, w, alpha, null, 0, out, rows, rows <= 256);
        }
    }

    /// out [rows, w.n] = x w^T on one-term per-token rows (drafter W4A4).
    pub fn rows1(q: *const W4a4, s: Stream, w: cuda.qmmf.Weight, x: u64, codes: u64, sf: u64, inv: u64, out: u64, rows: usize) !void {
        try q.quantize1(s, x, w.k, w.k, rows, codes, sf, inv);
        try q.rows1Pre(s, w, codes, sf, inv, w.scale, out, rows);
    }

    /// y [rows, inter] = swiglu(gate x, up x) on one-term per-token rows (drafter W4A4).
    pub fn gateUp1(q: *const W4a4, s: Stream, x: u64, gate: cuda.qmmf.Weight, up: cuda.qmmf.Weight, y: u64, codes: u64, sf: u64, inv: u64, rows: usize) !void {
        try q.quantize1(s, x, gate.k, gate.k, rows, codes, sf, inv);
        if (gate.k % 128 == 0) {
            try productEx(s, q.gemm_swiglu_p1, threads2, smem_p1_swi, 64, band, codes, sf, inv, gate, gate.scale, up, up.scale, y, rows, rows <= 256);
        } else {
            try productEx(s, q.gemm_swiglu, threads, smem, 128, band, codes, sf, inv, gate, gate.scale, up, up.scale, y, rows, rows <= 256);
        }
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
