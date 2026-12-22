//! The model-free kernels launched from Zig on the embedded code objects, one module a source group.

const std = @import("std");
const runtime = @import("runtime.zig");
const kernels = @import("kernels.zig");
const launch = @import("launch.zig");
const Module = @import("module.zig").Module;
const Function = @import("module.zig").Function;
const Stream = @import("stream.zig").Stream;
const caps = @import("caps.zig");
const affine = @import("launches/affine.zig");
const nvfp4 = @import("launches/nvfp4.zig");
const fp8 = @import("launches/fp8.zig");
pub const dense = @import("launches/dense.zig");
pub const item = @import("launches/matrix_item.zig");
pub const matrix_rows = @import("launches/matrix_rows.zig");

const util = @import("launches/util.zig");
pub const Error = util.Error;
const S = util.S;
const P = util.P;
const C = util.C;
const F = util.F;
const CF = util.CF;
const I = util.I;
const CI = util.CI;
const Dim3 = util.Dim3;
const Args = util.Args;
const Triple = util.Triple;
const ad = util.ad;
const dim = util.dim;
const cdiv = util.cdiv;

const norms = @import("launches/norms.zig");
const conv = @import("launches/conv.zig");
const rope = @import("launches/rope.zig");
const moe = @import("launches/moe.zig");
const attention = @import("launches/attention.zig");
const recurrence = @import("launches/recurrence.zig");
const plan = @import("launches/plan.zig");
pub const anchor = @import("launches/anchor.zig");
const elementwise = @import("launches/elementwise.zig");
const draw = @import("launches/draw.zig");
const tp = @import("launches/tp.zig");
pub const flashnext = @import("launches/flashnext.zig");
const flashnext_qsa = @import("launches/flashnext_qsa.zig");
const plan_fns = @import("launches/plan_fns.zig");
const mamba = @import("launches/mamba.zig");
const nemotron_moe = @import("launches/nemotron_moe.zig");
const columns = @import("launches/columns.zig");
const vision = @import("launches/vision.zig");
const dense_text = @import("launches/dense_text.zig");
pub const draft = @import("launches/draft.zig");
pub const exl3 = @import("launches/exl3.zig");
pub const exl3_prefill = @import("launches/exl3_prefill.zig");
pub const exl3_fused = @import("launches/exl3_fused.zig");
pub const exl3_w4a8 = @import("launches/exl3_w4a8.zig");
pub const exl3_w4a8_ptw1 = @import("launches/exl3_w4a8_ptw1.zig");
pub const exl3_fp8 = @import("launches/exl3_fp8.zig");
pub const exl3_rows = @import("launches/exl3_rows.zig");
pub const exl3_mul24 = @import("launches/exl3_mul24.zig");
pub const muse_glimmer = @import("launches/muse_glimmer.zig");
pub const dsv41 = @import("launches/dsv41.zig");
pub const tfq6 = @import("launches/tfq6.zig");
pub const gdn_wy = @import("launches/gdn_wy.zig");
pub const gdn_f16 = @import("launches/gdn_f16.zig");

pub const ConvArgs = conv.ConvArgs;
pub const PlanArgs = plan.PlanArgs;
pub const PlanRef = plan.PlanRef;
pub const IdCompact = flashnext_qsa.IdCompact;
pub const GdnConvPlan1Args = plan.GdnConvPlan1Args;
/// Rows of one slot a block of the shared-row score kernels takes.
pub const score_rows = plan.score_rows;
/// Rows of one slot a block of the shared-row values kernels takes.
pub const apply_rows = plan.apply_rows;
pub const PlanKeep = plan.Keep;
pub const AnchorSlot = anchor.AnchorSlot;
pub const AnchorRound = anchor.AnchorRound;
pub const ConvRingArgs = anchor.ConvRingArgs;
pub const GdnConvAnchorArgs = anchor.GdnConvAnchorArgs;
/// The stream tile's columns a lane, for launches that copy its geometry.
pub const stream_pick = @import("launches/stream_pick.zig");

pub const Launcher = struct {
    r: *const runtime.Runtime,
    mods: [kernels.group_count]Module,
    rms: Triple,
    columns: columns.Functions,
    vision: vision.Functions,
    dense_text: dense_text.Functions,
    /// rms_kernel after tf_add (or tf_add_wide) in one launch, fp16 and bf16.
    add_rms: [2]Function,
    conv_decode: Function,
    conv_rows: Function,
    rope_decode: Function,
    moe_router: [2]Function, // fp16, bf16
    moe_select: Function,
    moe_act: [2]Function,
    moe_combine: Triple,
    /// the same sum with a shared expert run beside the stack, weighted by wts' last slot
    moe_combine_gate: Function,
    gdn_gate: Triple,
    gated_delta_tile: [2]Function, // dk 128, 16
    gated_delta_wave: [2]Function,
    gdn_prompt: Function, // dk = dv = 128, a prompt's rows, half a value head a block
    score_keys: Triple, // by cache kind
    apply_values: Triple,
    causal: Triple,
    fa_prefill: Triple,
    fa_wide: [2]Function, // the 64-row prefill tile, fp16 and bf16 caches
    fa_paged: [2]Function, // the same tile over a stream's pages
    fa_wide_edge: [2]Function, // after each, where dot2 ignores a zero's sign: a block whose masked keys are non-finite
    fa_paged_edge: [2]Function,
    softmax_stats: Function,
    sum_partials: Function,
    op: Ops,
    /// decode.hip's kernels: a round's few rows, and the launches that merge several small ones.
    dec: Decode,
    /// plan.hip's kernels and the DeltaNet's over a round's plan.
    plan: plan_fns.PlanFns,
    /// decode.hip's merged launches are on (off keeps the launches they replace).
    fuse: bool,
    /// The 64-row prefill attention tile is on.
    wide: bool,
    /// The edge pass runs after the prompt tile (`edge_pass`; tests turn it off to see the tile alone).
    edge: bool,
    /// The MLX affine products and the registry that picks their tiles.
    affine: affine.Kernels,
    /// The BF16 dense GEMM (raw BF16 weights through the dot2 GEMM tile).
    dense: dense.Kernels,
    /// ModelOpt NVFP4: one product kernel for a prompt's rows and a round's, weights decoded in flight.
    nvfp4: nvfp4.Kernels,
    /// ModelOpt FP8: the same product, E4M3 codes decoded in flight and one scale a projection.
    fp8: fp8.Kernels,
    /// Flash Next's kernels: its residual streams, n-gram rows, indexer and sparse attention.
    fnx: flashnext.Fns,
    /// Flash Next gfx12 WMMA prefill QSA + indexer kernels.
    fnx_qsa: flashnext_qsa.Fns,
    /// Nemotron's Mamba-2 mixer kernels.
    mamba: mamba.Fns,
    /// Nemotron-H's MoE pick and relu^2 (nemotron_moe.hpp).
    nemo: nemotron_moe.Fns,
    /// The DFlash2 drafter's kernels (draft/draft.hip).
    draft: draft.Fns,
    /// EXL3 projections for decode rows (exl3/exl3.hip).
    exl3: exl3.Fns,
    /// EXL3 prefill dense and grouped MoE kernels (exl3_moe.hip, exl3_dense.hip).
    exl3_prefill: exl3_prefill.Fns,
    /// Fused EXL3 prefill HC, RMSNorm, gating, and epilogue kernels (exl3_hc_fused.hip, exl3_dense_fused.hip).
    exl3_fused: exl3_fused.Fns,
    /// Opt-in EXL3 W4A8 INT8 WMMA prefill & MoE kernels (exl3_w4a8.hip, gfx1201).
    exl3_w4a8: exl3_w4a8.Fns,
    /// Opt-in EXL3 W4A8 INT8 PTW=1 vector-cache-direct dense/fused prefill kernels (exl3_w4a8_ptw1.hip, gfx1201).
    exl3_w4a8_ptw1: exl3_w4a8_ptw1.Fns,
    /// Load-time bound EXL3 prefill adapter (off by default; opts into W4A8 INT8 on gfx1201).
    exl3_adapter: exl3_w4a8.Adapter,
    /// Opt-in gfx12 FP8 WMMA EXL3 dense prefill kernels (exl3_dense_fp8.hip).
    exl3_fp8: exl3_fp8.Fns,
    /// One-pass multi-row (17..128) gfx12 WMMA EXL3 decode projections (exl3_rows.hip).
    exl3_rows: exl3_rows.Fns,
    /// EXL3-INT8 (mul24 = 0x00DCD12D, RDNA4 WMMA B-fragment) kernels (exl3_mul24.hip).
    exl3_mul24: exl3_mul24.Fns,
    muse_glimmer: muse_glimmer.Fns,
    /// Load-time bound EXL3 FP8 prefill adapter (off by default; opts into FP8 WMMA on gfx1201).
    exl3_fp8_adapter: exl3_fp8.Adapter = .{},
    /// Bound at load: true when opt-in FP8 WMMA sparse union8 QSA prefill is enabled on gfx1201 (`qsa_fp8=on`).
    qsa_fp8: bool = false,
    /// Bound at load: true when gfx12 WMMA EXL3 prefill kernels are enabled by hardware and policy.
    exl3_prefill_on: bool = false,
    /// DeepSeek-V4.1's indexer top-512 and MoE route (deepseek_v41/topk512.hip, route.hip).
    dsv41: dsv41.Fns,
    /// TFQ v6 wave32 A8 Hadamard MoE kernels (quant/tfq6_moe.hip).
    tfq6: tfq6.Fns,
    /// Chunked WY gated delta prefill on gfx12 WMMA (recurrence/gdn_wy.hip).
    gdn_wy: gdn_wy.Fns,
    gdn_f16: gdn_f16.Fns,
    hc_i8: bool = false,
    gdn_state_f16: bool = false,

    const Decode = struct {
        router: [2]Function, // fp16, bf16
        /// The router over the stored bf16 rows: the same logits' bits from half the bytes.
        router_bf16: [2]Function, // fp16, bf16
        tail: Function,
        conv_split: Function,
        conv_split_ring: Function,
        conv_flush_ring: Function,
        rms2: Function,
        gnorm_out: Function,
        select: Function,
    };

    const Ops = struct {
        embed_rows: Function,
        embed_rows_wave32: Function,
        embed_rows_q8_wave32: Function,
        embed_rows_q8_sharded: Function,
        embed_dense: Function,
        embed_dense_bf16: Function,
        cast: Function,
        silu_mul: Function,
        add: Function,
        attn_gate: Function,
        heads_rows: Function,
        gnorm_silu: Function,
        copy_cols: Function,
        rope_prefill: Function,
        kv_write: Function,
        kv_write_at: Function,
        argmax: Function,
        argmax_part: Function,
        argmax_part_masked: Function,
        argmax_join: Function,
        topk: Function,
        topk_merge_tail: Function,
        topk_part: Function,
        topk_filter: Function,
        topk_join: Function,
        conv_prefill: Function,
        gdn_prompt_prep: Function,
        gdn_gate_prefill: Function,
        dense_rows: Function,
        moe_route: Function,
        router_rows: [2]Function, // fp16, bf16
        router_tile: [2]Function,
        router_small: [2]Function,
        rms_rows: Function,
        qk_rope: Function,
        add_wide: Function,
        moe_localize: Function,
        moe_foreign_items: Function,
        moe_zero_foreign: Function,
        token_prob: Function,
    };

    /// The prompt tile keeps main's sums and needs the edge pass after it: dot2 here ignores a zero's sign.
    pub const edge_pass = if (caps.Caps.of(kernels.arch)) |c| !c.dot2_signed_zero else true;

    /// Which kernels a run takes where two give the same bits; every one defaults on (exl3_int8/exl3_fp8 default off).
    pub const Choices = struct {
        fuse: bool = true,
        wide: bool = true,
        products: affine.Choices = .{},
        exl3_int8: exl3_w4a8.Mode = .off,
        exl3_fp8: exl3_fp8.Mode = .off,
        hc_i8: bool = false,
        gdn_state_f16: bool = false,
        qsa_fp8: flashnext_qsa.QsaFp8Mode = .off,
    };

    /// Loads the code objects on the current device and resolves every kernel the launchers use.
    pub fn load(r: *const runtime.Runtime, choices: Choices, images: [kernels.group_count][]align(8) const u8) Error!Launcher {
        var l: Launcher = undefined;
        l.r = r;
        var loaded: usize = 0;
        errdefer for (l.mods[0..loaded]) |*m| m.unload();
        for (images, 0..) |img, i| {
            l.mods[i] = try Module.load(r, img);
            loaded += 1;
        }
        const ops = l.mods[@backingInt(kernels.Group.ops)];
        const act = l.mods[@backingInt(kernels.Group.act)];
        const att = l.mods[@backingInt(kernels.Group.attention)];
        const gd = l.mods[@backingInt(kernels.Group.gated_delta)];
        const pre = l.mods[@backingInt(kernels.Group.prefill)];
        const dec = l.mods[@backingInt(kernels.Group.decode)];
        const pl = l.mods[@backingInt(kernels.Group.plan)];
        const plr = l.mods[@backingInt(kernels.Group.plan_rows)];
        l.fuse = choices.fuse;
        l.wide = choices.wide;
        l.edge = edge_pass;
        l.hc_i8 = choices.hc_i8;
        l.gdn_state_f16 = choices.gdn_state_f16;
        l.gdn_f16 = try gdn_f16.Fns.load(gd);
        l.dec = .{ .router = .{ try dec.function("tf_router_decode_f16"), try dec.function("tf_router_decode_bf16") }, .router_bf16 = .{ try dec.function("tf_router_bf16_f16"), try dec.function("tf_router_bf16") }, .tail = try dec.function("tf_tail"), .conv_split = try dec.function("tf_conv_split"), .conv_split_ring = try dec.function("tf_conv_split_ring"), .conv_flush_ring = try dec.function("tf_conv_flush_ring"), .rms2 = try dec.function("tf_rms2"), .gnorm_out = try dec.function("tf_gnorm_out"), .select = try dec.function("tf_select_decode") };
        l.plan = try plan_fns.PlanFns.load(pl, plr, gd);
        l.fa_wide = .{ try pre.function("tf_fa_wide_f16"), try pre.function("tf_fa_wide_bf16") };
        l.fa_paged = .{ try pre.function("tf_fa_paged_f16"), try pre.function("tf_fa_paged_bf16") };
        l.fa_wide_edge = .{ try pre.function("tf_fa_wide_edge_f16"), try pre.function("tf_fa_wide_edge_bf16") };
        l.fa_paged_edge = .{ try pre.function("tf_fa_paged_edge_f16"), try pre.function("tf_fa_paged_edge_bf16") };
        l.columns = try columns.Functions.load(ops);
        l.vision = try vision.Functions.load(ops, pre);
        l.dense_text = try dense_text.Functions.load(ops);
        l.op = .{
            .embed_rows = try ops.function("tf_embed_rows"),
            .embed_rows_wave32 = try ops.function("tf_embed_rows_wave32"),
            .embed_rows_q8_wave32 = try ops.function("tf_embed_rows_q8_wave32"),
            .embed_rows_q8_sharded = try ops.function("tf_embed_rows_q8_sharded"),
            .embed_dense = try ops.function("tf_embed_dense"),
            .embed_dense_bf16 = try ops.function("tf_embed_dense_bf16"),
            .cast = try ops.function("tf_cast"),
            .silu_mul = try ops.function("tf_silu_mul"),
            .add = try ops.function("tf_add"),
            .attn_gate = try ops.function("tf_attn_gate"),
            .heads_rows = try ops.function("tf_heads_rows"),
            .gnorm_silu = try ops.function("tf_gnorm_silu"),
            .copy_cols = try ops.function("tf_copy_cols"),
            .rope_prefill = try ops.function("tf_rope_prefill"),
            .kv_write = try ops.function("tf_kv_write"),
            .kv_write_at = try ops.function("tf_kv_write_at"),
            .argmax = try ops.function("tf_argmax"),
            .argmax_part = try ops.function("tf_argmax_part"),
            .argmax_part_masked = try ops.function("tf_argmax_part_masked"),
            .argmax_join = try ops.function("tf_argmax_join"),
            .topk = try ops.function("tf_topk"),
            .topk_merge_tail = try ops.function("tf_topk_merge_tail"),
            .topk_part = try ops.function("tf_topk_part"),
            .topk_filter = try ops.function("tf_topk_filter"),
            .topk_join = try ops.function("tf_topk_join"),
            .conv_prefill = try ops.function("tf_conv_prefill"),
            .gdn_prompt_prep = try ops.function("tf_gdn_prompt_prep"),
            .gdn_gate_prefill = try ops.function("tf_gdn_gate_prefill"),
            .dense_rows = try ops.function("tf_dense_rows"),
            .moe_route = try ops.function("tf_moe_route"),
            .router_rows = .{ try ops.function("tf_router_rows_f16"), try ops.function("tf_router_rows_bf16") },
            .router_tile = .{ try ops.function("tf_router_tile_f16"), try ops.function("tf_router_tile_bf16") },
            .router_small = .{ try ops.function("tf_router_small_f16"), try ops.function("tf_router_small_bf16") },
            .rms_rows = try ops.function("tf_rms_rows"),
            .qk_rope = try ops.function("tf_qk_rope"),
            .add_wide = try ops.function("tf_add_wide"),
            .moe_localize = try ops.function("tf_moe_localize"),
            .moe_foreign_items = try ops.function("tf_moe_foreign_items"),
            .moe_zero_foreign = try ops.function("tf_moe_zero_foreign"),
            .token_prob = try ops.function("tf_token_prob"),
        };
        const ns = "_ZN2tf4rocm";
        l.rms = .{
            try act.function(ns ++ "10rms_kernelIfEEvPKT_PKfPS2_if"),
            try act.function(ns ++ "10rms_kernelI6__halfEEvPKT_PKfPS3_if"),
            try act.function(ns ++ "10rms_kernelI12hip_bfloat16EEvPKT_PKfPS3_if"),
        };
        l.add_rms = .{ try act.function("tf_add_rms_f16"), try act.function("tf_add_rms_bf16") };
        l.conv_decode = try act.function("tf_conv_decode");
        l.conv_rows = try act.function("tf_conv_rows");
        l.rope_decode = try act.function("tf_rope_decode");
        l.moe_router = .{
            try act.function(ns ++ "17moe_router_kernelI6__halfEEvPKT_PKfPfii"),
            try act.function(ns ++ "17moe_router_kernelI12hip_bfloat16EEvPKT_PKfPfii"),
        };
        l.moe_select = try act.function("tf_moe_select");
        l.moe_act = .{
            try act.function(ns ++ "14moe_act_kernelI6__halfEEvPKfPT_ifx"),
            try act.function(ns ++ "14moe_act_kernelI12hip_bfloat16EEvPKfPT_ifx"),
        };
        l.moe_combine = .{
            try act.function(ns ++ "18moe_combine_kernelIfEEvPKfS3_PT_ii"),
            try act.function(ns ++ "18moe_combine_kernelI6__halfEEvPKfS4_PT_ii"),
            try act.function(ns ++ "18moe_combine_kernelI12hip_bfloat16EEvPKfS4_PT_ii"),
        };
        l.moe_combine_gate = try act.function("tf_moe_combine_gate");
        l.gdn_gate = .{
            try act.function(ns ++ "15gdn_gate_kernelIfEEvPKT_S4_PKfS6_PfS7_ii"),
            try act.function(ns ++ "15gdn_gate_kernelI6__halfEEvPKT_S5_PKfS7_PfS8_ii"),
            try act.function(ns ++ "15gdn_gate_kernelI12hip_bfloat16EEvPKT_S5_PKfS7_PfS8_ii"),
        };
        l.gated_delta_tile = .{
            try gd.function(ns ++ "16gated_delta_tileILi128ELi8ELi16EEEvPKfS3_S3_S3_S3_PfS4_iiiiS4_"),
            try gd.function(ns ++ "16gated_delta_tileILi16ELi8ELi16EEEvPKfS3_S3_S3_S3_PfS4_iiiiS4_"),
        };
        l.gdn_prompt = try gd.function("tf_gdn_prompt_128");
        l.gated_delta_wave = .{
            try gd.function(ns ++ "18gated_delta_kernelILi128EEEvPKfS3_S3_S3_S3_PfS4_iiiiS4_"),
            try gd.function(ns ++ "18gated_delta_kernelILi16EEEvPKfS3_S3_S3_S3_PfS4_iiiiS4_"),
        };
        l.score_keys = .{
            try att.function("_Z10score_keysI6__halfEvPKfPKT_PfiiiifixxxPKi"),
            try att.function("_Z10score_keysI12hip_bfloat16EvPKfPKT_PfiiiifixxxPKi"),
            try att.function("_Z10score_keysIfEvPKfPKT_PfiiiifixxxPKi"),
        };
        l.apply_values = .{
            try att.function("_Z12apply_valuesI6__halfEvPKfS2_PKT_PfiiiiixxxPKi"),
            try att.function("_Z12apply_valuesI12hip_bfloat16EvPKfS2_PKT_PfiiiiixxxPKi"),
            try att.function("_Z12apply_valuesIfEvPKfS1_PKT_PfiiiiixxxPKi"),
        };
        l.causal = .{
            try att.function(ns ++ "13causal_kernelI6__halfEEvPKfPKT_S7_Pfiiiiifixxxxxx"),
            try att.function(ns ++ "13causal_kernelI12hip_bfloat16EEvPKfPKT_S7_Pfiiiiifixxxxxx"),
            try att.function(ns ++ "13causal_kernelIfEEvPKfPKT_S6_Pfiiiiifixxxxxx"),
        };
        l.fa_prefill = .{
            try att.function(ns ++ "10fa_prefillI6__halfLi64EEEvPKfPKT_S7_Pfiiiiifixxxxxx"),
            try att.function(ns ++ "10fa_prefillI12hip_bfloat16Li64EEEvPKfPKT_S7_Pfiiiiifixxxxxx"),
            try att.function(ns ++ "10fa_prefillIfLi32EEEvPKfPKT_S6_Pfiiiiifixxxxxx"),
        };
        l.nemo = try nemotron_moe.Fns.load(ops);
        l.softmax_stats = try att.function("tf_softmax_stats");
        l.sum_partials = try att.function("tf_sum_partials");
        l.mamba = try mamba.Fns.load(l.mods[@backingInt(kernels.Group.mamba)]);
        l.draft = try draft.Fns.load(l.mods[@backingInt(kernels.Group.draft)]);
        l.exl3 = try exl3.Fns.load(l.mods[@backingInt(kernels.Group.exl3)]);
        l.exl3_prefill = try exl3_prefill.Fns.load(
            l.mods[@backingInt(kernels.Group.exl3_moe)],
            l.mods[@backingInt(kernels.Group.exl3_dense)],
        );
        l.exl3_fused = try exl3_fused.Fns.load(
            l.mods[@backingInt(kernels.Group.exl3_hc)],
            l.mods[@backingInt(kernels.Group.exl3_dense_fused)],
        );
        l.exl3_w4a8 = try exl3_w4a8.Fns.load(l.mods[@backingInt(kernels.Group.exl3_w4a8)]);
        l.exl3_w4a8_ptw1 = try exl3_w4a8_ptw1.Fns.load(l.mods[@backingInt(kernels.Group.exl3_w4a8_ptw1)]);
        l.exl3_fp8 = try exl3_fp8.Fns.load(l.mods[@backingInt(kernels.Group.exl3_dense_fp8)]);
        l.exl3_rows = try exl3_rows.Fns.load(l.mods[@backingInt(kernels.Group.exl3_rows)]);
        l.exl3_mul24 = try exl3_mul24.Fns.load(l.mods[@backingInt(kernels.Group.exl3_mul24)]);
        l.muse_glimmer = try muse_glimmer.Fns.load(l.mods[@backingInt(kernels.Group.muse_glimmer)]);
        try l.exl3.initFlags(r);
        errdefer l.exl3.deinitFlags(r);
        l.dsv41 = try dsv41.Fns.load(l.mods[@backingInt(kernels.Group.dsv41)], l.mods[@backingInt(kernels.Group.dsv41_route)]);
        const chip = caps.Caps.of(kernels.arch) orelse return error.Invalid;
        l.tfq6 = try tfq6.Fns.load(l.mods[@backingInt(kernels.Group.tfq6)]);
        l.tfq6.configureWmma(chip, choices.products.matrix != .off);
        const tiles = l.mods[@backingInt(kernels.Group.affine_tiles)];
        const dot2 = l.mods[@backingInt(kernels.Group.affine_dot2)];
        l.exl3_adapter = exl3_w4a8.Adapter.bind(choices.exl3_int8, chip.matrix == .wmma12);
        l.exl3_prefill_on = (chip.matrix == .wmma12) and choices.products.gemm and (choices.products.matrix != .off);
        l.exl3_fp8_adapter = exl3_fp8.Adapter.bind(choices.exl3_fp8, l.exl3_prefill_on);
        l.qsa_fp8 = (chip.matrix == .wmma12) and choices.fuse and (choices.products.matrix != .off) and
            (choices.qsa_fp8 == .on);
        l.affine = try affine.Kernels.load(tiles, dot2, chip, choices.products);
        l.dense = try dense.Kernels.load(tiles, chip.act == .bf16, chip.matrix == .wmma12, choices.products.matrix);
        l.gdn_wy = try gdn_wy.Fns.load(r, l.mods[@backingInt(kernels.Group.gdn_wy)], chip.matrix == .wmma12 and choices.products.matrix != .off);
        errdefer l.gdn_wy.unload();
        l.nvfp4 = try nvfp4.Kernels.load(tiles);
        l.fp8 = try fp8.Kernels.load(tiles);
        try l.affine.fillByteLut(r, dot2);
        const fnx_mod = l.mods[@backingInt(kernels.Group.flashnext)];
        l.fnx = try flashnext.Fns.load(fnx_mod);
        l.fnx_qsa = try flashnext_qsa.Fns.load(fnx_mod);
        return l;
    }

    pub fn unload(l: *Launcher) void {
        l.gdn_wy.unload();
        l.exl3.deinitFlags(l.r);
        for (&l.mods) |*m| m.unload();
    }

    pub const tf_rms = norms.tf_rms;
    pub const tf_rms2 = norms.tf_rms2;
    pub const tf_gnorm_out = norms.tf_gnorm_out;
    pub const tf_tail = norms.tf_tail;
    pub const tf_add_rms = norms.tf_add_rms;
    pub const tf_conv_decode = conv.tf_conv_decode;
    pub const tf_conv_rows = conv.tf_conv_rows;
    pub const tf_conv_split = conv.tf_conv_split;
    pub const tf_conv_split_ring = anchor.convSplitRing;
    pub const tf_conv_flush_ring = anchor.convFlushRing;
    pub const planGdnAnchor = anchor.planGdnAnchor;
    pub const planGdnAnchorFlush = anchor.planGdnAnchorFlush;
    pub const planGdnConvAnchor = anchor.planGdnConvAnchor;
    pub const planGdnConvAnchorM8 = anchor.planGdnConvAnchorM8;
    pub const tf_conv_prefill = conv.tf_conv_prefill;
    pub const tf_gdn_prompt_prep = conv.tf_gdn_prompt_prep;
    pub const tf_qk_rope = rope.tf_qk_rope;
    pub const tf_rope_decode = rope.tf_rope_decode;
    pub const tf_rope_prefill = rope.tf_rope_prefill;
    pub const routerTile = moe.routerTile;
    pub const routerBf16 = moe.routerBf16;
    pub const routerWith = moe.routerWith;
    pub const routerWindow = moe.routerWindow;
    pub const tf_moe_router = moe.tf_moe_router;
    pub const tf_moe_select = moe.tf_moe_select;
    pub const tf_moe_act = moe.tf_moe_act;
    pub const tf_moe_combine = moe.tf_moe_combine;
    pub const tf_moe_combine_gate = moe.tf_moe_combine_gate;
    pub const tf_moe_route = moe.tf_moe_route;
    pub const tf_causal = attention.tf_causal;
    pub const tf_attn_gate = attention.tf_attn_gate;
    pub const tf_heads_rows = attention.tf_heads_rows;
    pub const tf_kv_write = attention.tf_kv_write;
    pub const tf_kv_write_at = attention.tf_kv_write_at;
    pub const tf_argmax_rows = draw.tf_argmax_rows;
    pub const tf_argmax_parts = draw.tf_argmax_parts;
    pub const tf_argmax_parts_masked = draw.tf_argmax_parts_masked;
    pub const tf_topk_rows = draw.tf_topk_rows;
    pub const tf_topk_merge_tail = draw.tf_topk_merge_tail;
    pub const tf_topk_parts = draw.tf_topk_parts;
    pub const tf_add_wide = tp.tf_add_wide;
    pub const tf_moe_localize = tp.tf_moe_localize;
    pub const tf_moe_foreign_items = tp.tf_moe_foreign_items;
    pub const tf_moe_zero_foreign = tp.tf_moe_zero_foreign;
    pub const tf_token_prob = tp.tf_token_prob;
    pub const pagedCausal = attention.pagedCausal;
    pub const tf_gdn_gate = recurrence.tf_gdn_gate;
    pub const tf_gated_delta = recurrence.tf_gated_delta;
    pub const planKvWrite = plan.planKvWrite;
    pub const planCausal = plan.planCausal;
    pub const planCausalAs = plan.planCausalAs;
    pub const planScore = plan.planScore;
    pub const planApply = plan.planApply;
    pub const planKvWriteAct = plan.planKvWriteAct;
    pub const planTap = plan.planTap;
    pub const tapRows = plan.tapRows;
    pub const tapRingRows = plan.tapRingRows;
    pub const planAttend = plan.planAttend;
    pub const planGatedDelta = plan.planGatedDelta;
    pub const planGatedDeltaSingle = plan.planGatedDeltaSingle;
    pub const planGdnConvSingle = plan.planGdnConvSingle;
    pub const planKeep = plan.planKeep;
    pub const planGdnReplay = plan.planGdnReplay;
    pub const pagesWrite = plan.pagesWrite;
    pub const pagesGather = plan.pagesGather;
    pub const planGather = plan.planGather;
    pub const tf_gdn_gate_prefill = recurrence.tf_gdn_gate_prefill;
    pub const tf_gnorm_silu = recurrence.tf_gnorm_silu;
    pub const tf_embed_rows = elementwise.tf_embed_rows;
    pub const tf_embed_rows_q8 = elementwise.tf_embed_rows_q8;
    pub const tf_embed_rows_q8_sharded = elementwise.tf_embed_rows_q8_sharded;
    pub const tf_embed_dense = elementwise.tf_embed_dense;
    pub const tf_embed_dense_copies = elementwise.tf_embed_dense_copies;
    pub const tf_embed_dense_copies_strided = elementwise.tf_embed_dense_copies_strided;
    pub const tf_cast = elementwise.tf_cast;
    pub const tf_silu_mul = elementwise.tf_silu_mul;
    pub const tf_add = elementwise.tf_add;
    pub const tf_copy_cols = elementwise.tf_copy_cols;
    pub const tf_dense_rows = elementwise.tf_dense_rows;
    pub const fn_hc_norm = flashnext.hcNorm;
    pub const fn_hc_norm_shares = flashnext.hcNormShares;
    pub const fn_hc_norm_strided = flashnext.hcNormStrided;
    pub const fn_hc_gates = flashnext.hcGates;
    pub const fn_hc_mix = flashnext.hcMix;
    pub const fn_rms_wide = flashnext.rmsWide;
    pub const fn_wide_width = flashnext.wide_width;
    pub const fn_wide_waves = flashnext.wide_waves;
    pub const fn_ple_gate = flashnext.pleGate;
    pub const fn_ple_gate_strided = flashnext.pleGateStrided;
    pub const fn_ple_conv = flashnext.pleConv;
    pub const fn_ple_conv_strided = flashnext.pleConvStrided;
    pub const fn_ple_shift = flashnext.pleShift;
    pub const fn_ngram_ids = flashnext.ngramIds;
    pub const fn_qk_mrope = flashnext.qkMrope;
    pub const fn_idx_pool = flashnext.idxPool;
    pub const fn_idx_pool_at = flashnext.idxPoolAt;
    pub const fn_idx_pool_strided = flashnext.idxPoolStrided;
    pub const fn_idx_update_at = flashnext.idxUpdateAt;
    pub const fn_idx_pool_mrope = flashnext.idxPoolMrope;
    pub const fn_idx_pool_strided_mrope = flashnext.idxPoolStridedMrope;
    pub const fn_idx_update_at_mrope = flashnext.idxUpdateAtMrope;
    pub const fn_idx_scores = flashnext.idxScores;
    pub const fn_idx_select = flashnext.idxSelect;
    pub const fn_idx_select_work = flashnext.idxSelectWork;
    pub const fn_idx_sel_work_bytes = flashnext.idx_sel_work_bytes;
    pub const fn_kv_write_blk = flashnext.kvWriteBlk;
    pub const fn_kv_resolve = flashnext.kvResolve;
    pub const fn_kv_gather = flashnext.kvGather;
    pub const fn_kv_mark = flashnext.kvMark;
    pub const fn_kv_stage = flashnext.kvStage;
    pub const fn_sparse_attention = flashnext.sparseAttention;
    pub const fn_sparse_attention_scalar = flashnext.sparseAttentionScalar;
    pub const fn_qsa_prefill_eligible = flashnext_qsa.qsaPrefillEligible;
    pub const fn_qk_rope_q16 = flashnext_qsa.qkRopeQ16;
    pub const fn_idx_prefill_wmma12 = flashnext_qsa.idxPrefillWmma12;
    pub const fn_idx_prefill_wmma12_fused = flashnext_qsa.idxPrefillWmma12Fused;
    pub const fn_idx_score_stride = flashnext_qsa.idxScoreStride;
    pub const fn_idx_scratch_bytes = flashnext_qsa.idxScratchBytes;
    pub const fn_pack_q16 = flashnext_qsa.packQ16;
    pub const fn_dense_attn_wmma12 = flashnext_qsa.denseAttnWmma12;
    pub const fn_cluster_rows = flashnext_qsa.clusterRows;
    pub const fn_build_union8 = flashnext_qsa.buildUnion8;
    pub const fn_sparse_union8_wmma12 = flashnext_qsa.sparseUnion8Wmma12;
    pub const fn_quant_q_fp8 = flashnext_qsa.quantQFp8;
    pub const fn_quant_kv_fp8 = flashnext_qsa.quantKvFp8;
    pub const fn_sparse_union8_wmma12_fp8 = flashnext_qsa.sparseUnion8Wmma12Fp8;
    pub const fn_sparse_pair_wmma12 = flashnext_qsa.sparsePairWmma12;
    pub const fn_sparse_attn_wmma12 = flashnext_qsa.sparseAttnWmma12;
    pub const tf_mamba_conv = mamba.tf_mamba_conv;
    pub const tf_mamba_dt = mamba.tf_mamba_dt;
    pub const tf_mamba_scan = mamba.tf_mamba_scan;
    pub const tf_mamba_gnorm = mamba.tf_mamba_gnorm;
    pub const tf_mamba_window = mamba.tf_mamba_window;
    pub const draftGather = draft.gather;
    pub const draftRingPut = draft.ringPut;
    pub const draftDynConv = draft.dynConv;
    pub const draftMaskRows = draft.maskRows;
    pub const draftAttention = draft.attention;

    /// Launches on `s`; the counting stream runs nothing.
    pub fn go(l: *const Launcher, f: Function, grid: Dim3, block: Dim3, shared: u32, s: S, args: *Args) Error!void {
        if (s == util.counting) return;
        try launch.launch(f, .{ .grid = grid, .block = block, .shared = shared }, Stream{ .r = l.r, .handle = s }, args);
    }

    pub fn tf_affine(l: *const Launcher, x: C, words: C, scale: C, bias: C, scale_kind: c_int, out: P, m: c_int, n: c_int, k: c_int, bits: c_int, group: c_int, schedule: c_int, fp16: c_int, s: S, partial: F, splits: c_int, out_half: c_int) Error!void {
        try l.affine.run(l.r, .{ .x = ad(x), .words = ad(words), .scale = .{ .p = ad(scale), .kind = scale_kind }, .bias = .{ .p = ad(bias), .kind = scale_kind }, .out = ad(out), .m = m, .n = n, .k = k, .bits = bits, .group = group, .fp16 = fp16 }, schedule, s, ad(partial), splits, out_half != 0);
    }

    pub fn tf_affine_routed(l: *const Launcher, x: C, words: C, scale: C, bias: C, scale_kind: c_int, out: P, items: CI, count: c_int, members: CI, x_div: c_int, rows: c_int, n: c_int, k: c_int, bits: c_int, group: c_int, fp16: c_int, s: S) Error!void {
        try l.affine.routed(l.r, .{ .x = ad(x), .words = ad(words), .scale = .{ .p = ad(scale), .kind = scale_kind }, .bias = .{ .p = ad(bias), .kind = scale_kind }, .out = ad(out), .m = rows, .n = n, .k = k, .bits = bits, .group = group, .fp16 = fp16, .route = .{ .items = ad(items), .members = ad(members), .x_div = x_div } }, count, s);
    }

    /// The 256-thread, one-element-a-thread launch of an ops.hip kernel over `n` elements.
    pub fn flat(l: *const Launcher, f: Function, n: i64, s: S, a: *Args) Error!void {
        if (n == 0) return;
        try l.go(f, dim(cdiv(n, 256), 1, 1), dim(256, 1, 1), 0, s, a);
    }
};
