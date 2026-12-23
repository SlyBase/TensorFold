//! Muse Glimmer 1.5 DFlash-2 drafter lifecycle, weight sharding, and lanes.Drafter vtable.
const std = @import("std");
const core = @import("core");
const cuda = @import("cuda");
const lanes = @import("lanes");
const c = @import("config.zig");
const wts = @import("weights.zig");
const kern = @import("kernels.zig");
const mdl = @import("model.zig");
const dc = @import("dflash2_config.zig");
const run = @import("dflash2_run.zig");

const dr = lanes.drafter;
const Stream = lanes.Stream;
const DeviceBuffer = cuda.DeviceBuffer;
const bfr = core.bf16_round;

pub const DConfig = dc.DConfig;
pub const block = dc.block;
pub const draft_depth = dc.draft_depth;
pub const head_dim = dc.head_dim;
pub const num_layers = dc.num_layers;
pub const num_taps = dc.num_taps;
pub const max_batch = dc.max_batch;
pub const absorb_rows = dc.absorb_rows;
pub const max_pieces = dc.max_pieces;
pub const laneBytesFor = dc.laneBytesFor;
pub const laneBytes = dc.laneBytes;
pub const streamBytesFor = dc.streamBytesFor;
pub const streamBytes = dc.streamBytes;
pub const selWalk = dc.selWalk;

const windows = dc.windows;
const PrepSeg = dc.PrepSeg;
const AttnSeg = dc.AttnSeg;
const DLayer = dc.DLayer;
const DKernels = dc.DKernels;
const Lane = dc.Lane;
const Piece = dc.Piece;

pub const Drafter = struct {
    gpa: std.mem.Allocator,
    io: std.Io,
    d: *const cuda.Driver,
    m: *mdl.Model,
    tk: *const kern.Kernels,
    s: cuda.Stream,
    cfg: DConfig,
    heads: usize = 32,
    kv_heads: usize = 8,
    inter: usize = c.intermediate,
    dk: DKernels,

    // Weights
    fc: wts.Proj,
    hidden_norm: u64, // bf16 [hidden]
    norm_bf16: u64, // bf16 [hidden] (for candidate_selector)
    norm_head_f32: u64, // f32 [hidden] = norm * output_multiplier (for lm_head)
    sel_proj: wts.Proj, // bf16 [256, 6656]
    layers: [num_layers]DLayer,
    w_bufs: std.ArrayList(DeviceBuffer) = .empty,
    w_bytes: usize = 0,
    pred_cb: []u16, // host bf16 [vocab, 256]
    succ_cb: []u16, // host bf16 [vocab, 256]

    // Scratch buffers (fixed for max_batch streams and absorb_rows)
    inv: u64 = 0, // f32 [64]
    ids: u64 = 0, // i32 [max_batch * block]
    resid: u64 = 0, // bf16 [max_batch * block, hidden]
    x: u64 = 0, // bf16 [max_batch * block, hidden]
    xc: u64 = 0, // bf16 [max_batch * block, hidden]
    y: u64 = 0, // bf16 [max_batch * block, hidden]
    yc: u64 = 0, // bf16 [max_batch * block, hidden]
    dyn: u64 = 0, // bf16 [max_batch * block, 1664]
    q_raw: u64 = 0, // bf16 [max_batch * block, 4096]
    k_raw: u64 = 0, // bf16 [max_batch * block, 1024]
    v_raw: u64 = 0, // bf16 [max_batch * block, 1024]
    qkv_raw: u64 = 0, // bf16 [max_batch * block, 6144] (fused [q | k | v])
    kv_pack: u64 = 0, // bf16 [absorb_rows, 2048] (shared for absorb and block k|v pack)
    q_rot: u64 = 0, // bf16 [max_batch * block, 4096]
    att: u64 = 0, // bf16 [max_batch * block, 4096]
    pm: u64 = 0, // f32 [max_batch * 32 * 16 * 18]
    pl: u64 = 0, // f32 [max_batch * 32 * 16 * 18]
    po: u64 = 0, // f32 [max_batch * 32 * 16 * 18 * 128]
    mg: u64 = 0, // bf16 [max_batch * block, inter]
    mu: u64 = 0, // bf16 [max_batch * block, inter]
    act: u64 = 0, // bf16 [max_batch * block, inter]
    tk_head: u64 = 0, // bf16 [max_batch * draft_depth, hidden]
    tk_sel: u64 = 0, // bf16 [max_batch * draft_depth, hidden]
    logits: u64 = 0, // bf16 [max_batch * draft_depth, vocab]
    vals: u64 = 0, // f32 [max_batch * draft_depth, 16]
    top_ids: u64 = 0, // u32 [max_batch * draft_depth, 16]
    topk_v: u64 = 0, // f32 [max_batch * draft_depth, topk_chunks, 16]: chunk winners
    topk_i: u64 = 0, // i32, the same shape
    topk_bad: u64 = 0, // i32 [max_batch * draft_depth, topk_chunks]: a nonfinite logit in the chunk
    hid: u64 = 0, // bf16 [max_batch * draft_depth, 256]
    tap_in: u64 = 0, // bf16 [absorb_rows, num_taps * hidden]
    fcx: u64 = 0, // bf16 [absorb_rows, hidden]
    hctx: u64 = 0, // bf16 [absorb_rows, hidden]
    k_abs: u64 = 0, // bf16 [absorb_rows, 1024]
    v_abs: u64 = 0, // bf16 [absorb_rows, 1024]
    psegs: u64 = 0, // PrepSeg [layers * max_batch]
    asegs: u64 = 0, // AttnSeg [layers * max_batch]
    csegs: u64 = 0, // PrepSeg [layers * max_pieces]
    part: u64 = 0, // qmmf slice partials
    s_bufs: std.ArrayList(DeviceBuffer) = .empty,
    h_vals_buf: ?cuda.HostBuffer = null,
    h_ids_buf: ?cuda.HostBuffer = null,
    h_hid_buf: ?cuda.HostBuffer = null,
    h_vals: []f32 = &.{},
    h_ids: []u32 = &.{},
    h_hid: []u16 = &.{},

    // Runtime state
    lanes: std.AutoHashMapUnmanaged(*const Stream, *Lane) = .empty,
    pool: std.ArrayList(*Lane) = .empty,
    by_id: std.ArrayList(*Lane) = .empty,
    pieces: std.ArrayList(Piece) = .empty,
    abs_rows: usize = 0,
    made: usize = 0,
    step_ms: f64 = 0,
    costs: [windows]lanes.config.Cost = undefined,
    n_costs: usize = 0,
    shared: [dc.shared_widths.len]lanes.config.Cost = undefined, // verify ms past 16 rows, timed at load
    n_shared: usize = 0,
    graphs: [max_batch + 1]?cuda.graph.Exec = @splat(null),

    fn allocS(dr_: *Drafter, bytes: usize) !u64 {
        const b = try DeviceBuffer.alloc(dr_.d, @max(bytes, 256));
        errdefer {
            var x_ = b;
            x_.free();
        }
        try dr_.s_bufs.append(dr_.gpa, b);
        return b.ptr;
    }

    fn uploadW(dr_: *Drafter, bytes: []const u8) !u64 {
        const b = try DeviceBuffer.fromHost(dr_.d, bytes);
        errdefer {
            var x_ = b;
            x_.free();
        }
        try dr_.w_bufs.append(dr_.gpa, b);
        dr_.w_bytes += bytes.len;
        return b.ptr;
    }

    fn allocW(dr_: *Drafter, bytes: usize) !u64 {
        const b = try DeviceBuffer.alloc(dr_.d, @max(bytes, 256));
        errdefer {
            var x_ = b;
            x_.free();
        }
        try dr_.w_bufs.append(dr_.gpa, b);
        dr_.w_bytes += @max(bytes, 256);
        return b.ptr;
    }

    /// Load a drafter conv kernel_projection: quantize BF16 [n, k] to NVFP4 on sm_12x so W4A4 runs it at 43 us.
    fn loadConvProj(dr_: *Drafter, ck: *core.checkpoint.Checkpoint, stage: *DeviceBuffer, name: []const u8, n: usize, k_in: usize) !wts.Proj {
        var sb: [160]u8 = undefined;
        if (ck.has(try std.fmt.bufPrint(&sb, "{s}.weight_scale", .{name})) or dr_.tk.w4a4 == null or n % 64 != 0 or k_in % 128 != 0) {
            return wts.loadProj(dr_.gpa, dr_.d, dr_.s, dr_.tk, ck, stage, name, n, k_in, &dr_.w_bufs, &dr_.w_bytes);
        }
        const t = try ck.expect(try std.fmt.bufPrint(&sb, "{s}.weight", .{name}), .bf16, &.{ n, k_in });
        var amax: f32 = 0;
        for (0..n * k_in) |idx| {
            const v = @abs(bfr.value(std.mem.readInt(u16, t.bytes[2 * idx ..][0..2], .little)));
            if (v > amax) amax = v;
        }
        const g: f32 = @max(amax / (6.0 * 448.0), 1e-12);
        const codes_bytes = n * (k_in / 2);
        const scales_bytes = n * (k_in / 16);
        if (codes_bytes + scales_bytes > stage.len) return error.StageTooSmall;
        const row_f = try dr_.gpa.alloc(f32, k_in);
        defer dr_.gpa.free(row_f);
        const c_tmp = try dr_.gpa.alloc(u8, codes_bytes);
        defer dr_.gpa.free(c_tmp);
        const s_tmp = try dr_.gpa.alloc(u8, scales_bytes);
        defer dr_.gpa.free(s_tmp);
        for (0..n) |r| {
            for (0..k_in) |j| row_f[j] = bfr.value(std.mem.readInt(u16, t.bytes[2 * (r * k_in + j) ..][0..2], .little));
            try core.nvfp4_store.quantize(.{ .global = g, .nan = .zero }, row_f, c_tmp[r * (k_in / 2) ..][0 .. k_in / 2], s_tmp[r * (k_in / 16) ..][0 .. k_in / 16]);
        }
        try stage.upload(0, c_tmp);
        try stage.upload(codes_bytes, s_tmp);
        const words = try dr_.allocW(cuda.modelopt.padded(n) * (k_in / 2));
        const tiles = try dr_.allocW(cuda.modelopt.padded(n) * (k_in / 16));
        try dr_.tk.pack.fp4LaneIn(dr_.s, stage.ptr, stage.ptr + codes_bytes, words, tiles, n, k_in, dr_.tk.frag);
        try dr_.s.synchronize();
        return .{ .nvfp4 = cuda.nvfp4.weight(words, tiles, g, n, k_in) };
    }

    pub fn open(gpa: std.mem.Allocator, io: std.Io, d: *const cuda.Driver, m: *mdl.Model, tk: *const kern.Kernels, s: cuda.Stream, dir: []const u8) !*Drafter {
        const cfg_path = try std.fs.path.join(gpa, &.{ dir, "config.json" });
        defer gpa.free(cfg_path);
        const cfg_txt = try std.Io.Dir.cwd().readFileAlloc(io, cfg_path, gpa, .limited(1 << 20));
        defer gpa.free(cfg_txt);
        const cfg = try DConfig.parse(gpa, cfg_txt);

        const heads_loc = cfg.heads;
        const kv_heads_loc = cfg.kv_heads;
        const inter_loc = cfg.inter;

        const self = try gpa.create(Drafter);
        errdefer gpa.destroy(self);
        self.* = .{
            .gpa = gpa,
            .io = io,
            .d = d,
            .m = m,
            .tk = tk,
            .s = s,
            .cfg = cfg,
            .heads = heads_loc,
            .kv_heads = kv_heads_loc,
            .inter = inter_loc,
            .dk = try DKernels.load(d),
            .fc = undefined,
            .hidden_norm = 0,
            .norm_bf16 = 0,
            .norm_head_f32 = 0,
            .sel_proj = undefined,
            .layers = undefined,
            .pred_cb = &.{},
            .succ_cb = &.{},
        };
        errdefer self.deinit();

        var ck = try core.checkpoint.Checkpoint.openModel(gpa, io, dir);
        defer ck.close();

        var stage = try DeviceBuffer.alloc(d, @max(cfg.hidden * num_taps * cfg.hidden / 2, cfg.inter * cfg.hidden * 2) + 4096);
        defer stage.free();

        self.fc = try wts.loadProj(gpa, d, s, tk, &ck, &stage, "fc", cfg.hidden, num_taps * cfg.hidden, &self.w_bufs, &self.w_bytes);
        self.hidden_norm = try self.uploadW((try ck.expect("hidden_norm.weight", .bf16, &.{cfg.hidden})).bytes);
        const nt = try ck.expect("norm.weight", .bf16, &.{cfg.hidden});
        self.norm_bf16 = try self.uploadW(nt.bytes);
        {
            const f = try gpa.alloc(f32, cfg.hidden);
            defer gpa.free(f);
            const mult = cfg.out_mult;
            for (f, 0..) |*o, i| o.* = bfr.value(std.mem.readInt(u16, nt.bytes[2 * i ..][0..2], .little)) * mult;
            self.norm_head_f32 = try self.uploadW(std.mem.sliceAsBytes(f));
        }
        self.sel_proj = try wts.loadProj(gpa, d, s, tk, &ck, &stage, "candidate_selector.hidden_projection", cfg.sel_rank, cfg.hidden, &self.w_bufs, &self.w_bytes);

        const pc = try ck.expect("candidate_selector.predecessor_codebook", .bf16, &.{ cfg.vocab, cfg.sel_rank });
        const sc = try ck.expect("candidate_selector.successor_codebook", .bf16, &.{ cfg.vocab, cfg.sel_rank });
        self.pred_cb = try gpa.alloc(u16, cfg.vocab * cfg.sel_rank);
        self.succ_cb = try gpa.alloc(u16, cfg.vocab * cfg.sel_rank);
        @memcpy(std.mem.sliceAsBytes(self.pred_cb), pc.bytes);
        @memcpy(std.mem.sliceAsBytes(self.succ_cb), sc.bytes);

        const q_w_full = cfg.heads * cfg.head_dim;
        const kv_w_full = cfg.kv_heads * cfg.head_dim;
        const q_w = heads_loc * cfg.head_dim;
        const kv_w = kv_heads_loc * cfg.head_dim;
        const dyn_w = 2 * cfg.conv_k * (cfg.hidden / cfg.conv_g);
        var nb: [160]u8 = undefined;
        for (0..cfg.layers) |i| {
            var L: DLayer = undefined;
            L.in_norm = try self.uploadW((try ck.expect(try std.fmt.bufPrint(&nb, "layers.{d}.input_layernorm.weight", .{i}), .bf16, &.{cfg.hidden})).bytes);
            L.post_norm = try self.uploadW((try ck.expect(try std.fmt.bufPrint(&nb, "layers.{d}.post_attention_layernorm.weight", .{i}), .bf16, &.{cfg.hidden})).bytes);
            L.q_norm = try self.uploadW((try ck.expect(try std.fmt.bufPrint(&nb, "layers.{d}.self_attn.q_norm.weight", .{i}), .bf16, &.{cfg.head_dim})).bytes);
            L.k_norm = try self.uploadW((try ck.expect(try std.fmt.bufPrint(&nb, "layers.{d}.self_attn.k_norm.weight", .{i}), .bf16, &.{cfg.head_dim})).bytes);
            var sb_q: [160]u8 = undefined;
            var sb_k: [160]u8 = undefined;
            var sb_v: [160]u8 = undefined;
            const qkv_nvfp4 = ck.has(try std.fmt.bufPrint(&sb_q, "layers.{d}.self_attn.q_proj.weight_scale", .{i})) and
                ck.has(try std.fmt.bufPrint(&sb_k, "layers.{d}.self_attn.k_proj.weight_scale", .{i})) and
                ck.has(try std.fmt.bufPrint(&sb_v, "layers.{d}.self_attn.v_proj.weight_scale", .{i})) and
                q_w_full % 128 == 0 and kv_w_full % 128 == 0;
            if (qkv_nvfp4) {
                const qkv_n = q_w_full + 2 * kv_w_full;
                const words = try self.allocW(qkv_n * (cfg.hidden / 2));
                const tiles = try self.allocW(qkv_n * (cfg.hidden / 16));
                L.q = try wts.loadProjInto(gpa, d, s, tk, &ck, &stage, try std.fmt.bufPrint(&nb, "layers.{d}.self_attn.q_proj", .{i}), q_w_full, cfg.hidden, &self.w_bufs, &self.w_bytes, .{ words, tiles });
                L.k = try wts.loadProjInto(gpa, d, s, tk, &ck, &stage, try std.fmt.bufPrint(&nb, "layers.{d}.self_attn.k_proj", .{i}), kv_w_full, cfg.hidden, &self.w_bufs, &self.w_bytes, .{ words + q_w_full * (cfg.hidden / 2), tiles + q_w_full * (cfg.hidden / 16) });
                L.v = try wts.loadProjInto(gpa, d, s, tk, &ck, &stage, try std.fmt.bufPrint(&nb, "layers.{d}.self_attn.v_proj", .{i}), kv_w_full, cfg.hidden, &self.w_bufs, &self.w_bytes, .{ words + (q_w_full + kv_w_full) * (cfg.hidden / 2), tiles + (q_w_full + kv_w_full) * (cfg.hidden / 16) });
                const g_q = L.q.nvfp4.scale;
                const kv_ok = L.k.nvfp4.scale == L.v.nvfp4.scale;
                L.qkv = if (kv_ok and g_q == L.k.nvfp4.scale) .{ .nvfp4 = cuda.nvfp4.weight(words, tiles, g_q, qkv_n, cfg.hidden) } else null;
                L.kv = if (kv_ok) .{ .nvfp4 = cuda.nvfp4.weight(words + q_w_full * (cfg.hidden / 2), tiles + q_w_full * (cfg.hidden / 16), L.k.nvfp4.scale, 2 * kv_w_full, cfg.hidden) } else null;
            } else {
                L.q = try wts.loadProj(gpa, d, s, tk, &ck, &stage, try std.fmt.bufPrint(&nb, "layers.{d}.self_attn.q_proj", .{i}), q_w_full, cfg.hidden, &self.w_bufs, &self.w_bytes);
                L.k = try wts.loadProj(gpa, d, s, tk, &ck, &stage, try std.fmt.bufPrint(&nb, "layers.{d}.self_attn.k_proj", .{i}), kv_w_full, cfg.hidden, &self.w_bufs, &self.w_bytes);
                L.v = try wts.loadProj(gpa, d, s, tk, &ck, &stage, try std.fmt.bufPrint(&nb, "layers.{d}.self_attn.v_proj", .{i}), kv_w_full, cfg.hidden, &self.w_bufs, &self.w_bytes);
                L.qkv = null;
                L.kv = null;
            }
            L.o = try wts.loadProj(gpa, d, s, tk, &ck, &stage, try std.fmt.bufPrint(&nb, "layers.{d}.self_attn.o_proj", .{i}), cfg.hidden, q_w_full, &self.w_bufs, &self.w_bytes);
            L.gate = try wts.loadProj(gpa, d, s, tk, &ck, &stage, try std.fmt.bufPrint(&nb, "layers.{d}.mlp.gate_proj", .{i}), cfg.inter, cfg.hidden, &self.w_bufs, &self.w_bytes);
            L.up = try wts.loadProj(gpa, d, s, tk, &ck, &stage, try std.fmt.bufPrint(&nb, "layers.{d}.mlp.up_proj", .{i}), cfg.inter, cfg.hidden, &self.w_bufs, &self.w_bytes);
            L.down = try wts.loadProj(gpa, d, s, tk, &ck, &stage, try std.fmt.bufPrint(&nb, "layers.{d}.mlp.down_proj", .{i}), cfg.hidden, cfg.inter, &self.w_bufs, &self.w_bytes);
            L.aconv.proj = try self.loadConvProj(&ck, &stage, try std.fmt.bufPrint(&nb, "layers.{d}.attention_conv.kernel_projection", .{i}), dyn_w, cfg.hidden);
            L.aconv.base = try self.uploadW((try ck.expect(try std.fmt.bufPrint(&nb, "layers.{d}.attention_conv.base_kernel", .{i}), .bf16, &.{ 2, cfg.conv_k, cfg.hidden })).bytes);
            L.mconv.proj = try self.loadConvProj(&ck, &stage, try std.fmt.bufPrint(&nb, "layers.{d}.mlp_conv.kernel_projection", .{i}), dyn_w, cfg.hidden);
            L.mconv.base = try self.uploadW((try ck.expect(try std.fmt.bufPrint(&nb, "layers.{d}.mlp_conv.base_kernel", .{i}), .bf16, &.{ 2, cfg.conv_k, cfg.hidden })).bytes);
            self.layers[i] = L;
        }

        // Allocate scratch buffers
        const max_r = max_batch * block;
        const max_n1 = max_batch * draft_depth;
        const parts = max_batch * heads_loc * block * cfg.attnChunks();
        self.inv = try self.allocS(head_dim / 2 * 4);
        const inv = mdl.inverseFrequencies(cfg.theta);
        try (DeviceBuffer{ .d = d, .ptr = self.inv, .len = inv.len * 4, .borrowed = true }).upload(0, std.mem.sliceAsBytes(&inv));

        self.ids = try self.allocS(max_r * 4);
        self.resid = try self.allocS(max_r * cfg.hidden * 2);
        self.x = try self.allocS(max_r * cfg.hidden * 2);
        self.xc = try self.allocS(max_r * cfg.hidden * 2);
        self.y = try self.allocS(max_r * cfg.hidden * 2);
        self.yc = try self.allocS(max_r * cfg.hidden * 2);
        self.dyn = try self.allocS(max_r * dyn_w * 2);
        self.q_raw = try self.allocS(max_r * q_w * 2);
        self.k_raw = try self.allocS(max_r * kv_w * 2);
        self.v_raw = try self.allocS(max_r * kv_w * 2);
        self.qkv_raw = try self.allocS(max_r * (q_w + 2 * kv_w) * 2);
        self.kv_pack = try self.allocS(@as(usize, @max(absorb_rows, max_r)) * 2 * kv_w * 2);
        self.q_rot = try self.allocS(max_r * q_w * 2);
        self.att = try self.allocS(max_r * q_w * 2);
        self.pm = try self.allocS(parts * 4);
        self.pl = try self.allocS(parts * 4);
        self.po = try self.allocS(parts * head_dim * 4);
        self.mg = try self.allocS(max_r * inter_loc * 2);
        self.mu = try self.allocS(max_r * inter_loc * 2);
        self.act = try self.allocS(max_r * inter_loc * 2);
        self.tk_head = try self.allocS(max_n1 * cfg.hidden * 2);
        self.tk_sel = try self.allocS(max_n1 * cfg.hidden * 2);
        self.logits = try self.allocS(max_n1 * cfg.vocab * 2);
        self.vals = try self.allocS(max_n1 * cfg.sel_top_k * 4);
        self.top_ids = try self.allocS(max_n1 * cfg.sel_top_k * 4);
        self.topk_v = try self.allocS(max_n1 * dc.topk_chunks * 16 * 4);
        self.topk_i = try self.allocS(max_n1 * dc.topk_chunks * 16 * 4);
        self.topk_bad = try self.allocS(max_n1 * dc.topk_chunks * 4);
        self.hid = try self.allocS(max_n1 * cfg.sel_rank * 2);
        self.tap_in = try self.allocS(absorb_rows * num_taps * cfg.hidden * 2);
        self.fcx = try self.allocS(absorb_rows * cfg.hidden * 2);
        self.h_vals_buf = try cuda.HostBuffer.alloc(d, max_n1 * cfg.sel_top_k * @sizeOf(f32));
        self.h_ids_buf = try cuda.HostBuffer.alloc(d, max_n1 * cfg.sel_top_k * @sizeOf(u32));
        self.h_hid_buf = try cuda.HostBuffer.alloc(d, max_n1 * cfg.sel_rank * @sizeOf(u16));
        self.h_vals = self.h_vals_buf.?.slice(f32);
        self.h_ids = self.h_ids_buf.?.slice(u32);
        self.h_hid = self.h_hid_buf.?.slice(u16);
        self.hctx = try self.allocS(absorb_rows * cfg.hidden * 2);
        self.k_abs = try self.allocS(absorb_rows * kv_w * 2);
        self.v_abs = try self.allocS(absorb_rows * kv_w * 2);
        self.psegs = try self.allocS(cfg.layers * max_batch * @sizeOf(PrepSeg));
        self.asegs = try self.allocS(cfg.layers * max_batch * @sizeOf(AttnSeg));
        self.csegs = try self.allocS(cfg.layers * max_pieces * @sizeOf(PrepSeg));

        var max_part: usize = 0;
        for (1..@as(usize, @max(max_r, absorb_rows)) + 1) |rows| {
            if (rows <= max_r) {
                max_part = @max(max_part, partOf(tk, rows, m.w.head));
                max_part = @max(max_part, partOf(tk, rows, self.sel_proj));
                for (self.layers) |L| {
                    for ([_]wts.Proj{ L.q, L.k, L.v, L.o, L.gate, L.up, L.down, L.aconv.proj, L.mconv.proj }) |p| {
                        max_part = @max(max_part, partOf(tk, rows, p));
                    }
                }
            }
            if (rows <= 128) {
                max_part = @max(max_part, partOf(tk, rows, self.fc));
            }
        }
        self.part = try self.allocS(max_part);
        try self.pieces.ensureTotalCapacity(gpa, max_pieces);
        try s.synchronize();
        std.log.info("Muse Glimmer 1.5 DFlash-2 drafter loaded ({d:.2} GiB weights, 5 layers, block 16, window {d})", .{
            @as(f64, @floatFromInt(self.w_bytes)) / (1 << 30), cfg.window,
        });
        return self;
    }

    pub fn deinit(self: *Drafter) void {
        for (&self.graphs) |*g| {
            if (g.*) |*ex| ex.deinit();
            g.* = null;
        }
        var it = self.lanes.valueIterator();
        while (it.next()) |lp| {
            lp.*.ring.free();
            self.gpa.destroy(lp.*);
        }
        self.lanes.deinit(self.gpa);
        for (self.pool.items) |l| {
            l.ring.free();
            self.gpa.destroy(l);
        }
        self.pool.deinit(self.gpa);
        self.by_id.deinit(self.gpa);
        self.pieces.deinit(self.gpa);
        for (self.s_bufs.items) |*b| b.free();
        self.s_bufs.deinit(self.gpa);
        for (self.w_bufs.items) |*b| b.free();
        self.w_bufs.deinit(self.gpa);
        if (self.pred_cb.len > 0) self.gpa.free(self.pred_cb);
        if (self.succ_cb.len > 0) self.gpa.free(self.succ_cb);
        if (self.h_vals_buf) |*b| b.free();
        if (self.h_ids_buf) |*b| b.free();
        if (self.h_hid_buf) |*b| b.free();
        self.dk.unload();
        self.gpa.destroy(self);
    }

    pub fn reserve(self: *Drafter, asked: u32) !void {
        const want = @min(@as(usize, asked), self.m.slots);
        try self.pool.ensureTotalCapacity(self.gpa, want);
        try self.by_id.ensureTotalCapacity(self.gpa, want);
        while (self.made < want) {
            var ring = try DeviceBuffer.alloc(self.d, laneBytesFor(self.cfg, self.kv_heads));
            errdefer ring.free();
            try ring.fill8(0, self.s.handle);
            const l = try self.gpa.create(Lane);
            l.* = .{ .id = @intCast(self.made), .ring = ring };
            self.pool.appendAssumeCapacity(l);
            self.by_id.appendAssumeCapacity(l);
            self.made += 1;
        }
        try self.s.synchronize();
    }

    pub fn ringK(self: *const Drafter, l: *const Lane, layer: usize) u64 {
        const layer_bytes = 2 * self.cfg.ringRows() * self.kv_heads * head_dim * 2;
        return l.ring.ptr + layer * layer_bytes;
    }

    pub fn ringV(self: *const Drafter, l: *const Lane, layer: usize) u64 {
        return self.ringK(l, layer) + self.cfg.ringRows() * self.kv_heads * head_dim * 2;
    }

    pub fn drafter(self: *Drafter) dr.Drafter {
        return .{
            .kind = "DFlash2",
            .ptr = self,
            .vtable = &.{
                .taps = tapsFn,
                .facts = factsFn,
                .open = openFn,
                .absorb = run.absorbFn,
                .hold = run.holdFn,
                .held = heldFn,
                .chances = chancesFn,
                .release = releaseFn,
            },
        };
    }

    pub fn cast(ptr: *anyopaque) *Drafter {
        return @ptrCast(@alignCast(ptr));
    }

    fn tapsFn(ptr: *anyopaque) []const u32 {
        return &cast(ptr).cfg.taps;
    }

    pub fn facts(self: *const Drafter) dr.Facts {
        const cs = self.costs[0..self.n_costs];
        return .{
            .depth = draft_depth,
            .step_ms = self.step_ms,
            .fixed_block = true,
            .plain_guard = true,
            .batched = true,
            .chances = true,
            .slack = draft_depth, // the block drafts them all: every hold offers its whole depth
            .stream_bytes = streamBytesFor(self.cfg, self.kv_heads),
            .window_costs = cs,
            .lane_costs = cs,
            .shared_costs = self.shared[0..self.n_shared],
        };
    }

    fn factsFn(ptr: *anyopaque) dr.Facts {
        return cast(ptr).facts();
    }

    fn openFn(ptr: *anyopaque, st: *Stream) anyerror!void {
        const self = cast(ptr);
        if (self.lanes.contains(st)) return error.DraftStreamOpen;
        if (self.pool.items.len == 0) try self.reserve(@intCast(self.made + 1));
        const l = self.pool.pop() orelse return error.DraftStreamsPastReserve;
        errdefer self.pool.appendAssumeCapacity(l);
        l.* = .{ .id = l.id, .ring = l.ring };
        try self.lanes.put(self.gpa, st, l);
    }

    fn releaseFn(ptr: *anyopaque, st: *Stream) void {
        const self = cast(ptr);
        if (self.lanes.fetchRemove(st)) |e| self.pool.appendAssumeCapacity(e.value);
    }

    fn heldFn(ptr: *anyopaque, streams: []const *Stream, out: []const []u32) anyerror!void {
        const self = cast(ptr);
        for (streams, out) |st, o| {
            const l = self.lanes.get(st) orelse return error.DraftStreamUnknown;
            if (o.len > l.held_len) return error.DraftHeldFewer;
            @memcpy(o, l.held[0..o.len]);
        }
    }

    /// Each held draft's chance of landing: the product of its chain's shares up to it.
    fn chancesFn(ptr: *anyopaque, st: *Stream, out: []f64) anyerror!bool {
        const l = cast(ptr).lanes.get(st) orelse return false;
        if (!l.greedy or l.held_len == 0 or out.len > l.held_len) return false;
        var reach: f64 = 1;
        for (out, l.probs[0..out.len]) |*o, p| {
            reach *= p;
            o.* = reach;
        }
        return true;
    }

    pub fn calibrate(self: *Drafter) !dr.Facts {
        return run.calibrate(self);
    }
};

fn partOf(k: *const kern.Kernels, rows: usize, p: wts.Proj) usize {
    return switch (p) {
        .nvfp4, .bf16, .fp8g, .fp8, .mxfp8 => |q| k.lane.partBytes(rows, q),
        else => 0,
    };
}
