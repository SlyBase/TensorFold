//! Muse Glimmer 1.5 W4A4 GEMM contract metadata: prompt tiles and decode/verify two-term tiles (M = 1..256).
const std = @import("std");
const core = @import("core");
const c = core.contract.spec;

/// Prompt GEMMs (BM=128) and decode/verify two-term GEMMs (BM=16, 64, 256).
pub const Kind = enum {
    wide,
    narrow,
    swiglu,
    wide2,
    narrow2,
    swiglu2,
    d16,
    d64,
    swiglu_d16,
    swiglu_d64,
    swiglu_d256,
};

pub const count = std.enums.values(Kind).len;

/// The gate/up pairs: two weights, bf16(silu(gate) * up) out.
pub fn paired(kind: Kind) bool {
    return switch (kind) {
        .swiglu, .swiglu2, .swiglu_d16, .swiglu_d64, .swiglu_d256 => true,
        else => false,
    };
}

/// Whether this tile is a decode/verify specialization whose gate-3 baseline is Narrow2 or Wide2 SwiGLU.
pub fn isDecode(kind: Kind) bool {
    return switch (kind) {
        .d16, .d64, .swiglu_d16, .swiglu_d64, .swiglu_d256 => true,
        else => false,
    };
}

pub fn rowTile(kind: Kind) usize {
    return switch (kind) {
        .d16, .swiglu_d16 => 16,
        .d64, .swiglu_d64 => 64,
        .swiglu_d256 => 256,
        else => 128,
    };
}

pub fn cols(kind: Kind) usize {
    return switch (kind) {
        .wide => 256,
        .wide2 => 128, // Pair2
        .narrow, .narrow2 => 192,
        .swiglu => 128,
        .swiglu2 => 64,
        .d16, .d64, .swiglu_d16, .swiglu_d64, .swiglu_d256 => 64,
    };
}

pub fn threads(kind: Kind) u32 {
    return switch (kind) {
        .d16, .d64, .swiglu_d16 => 128,
        .wide2, .swiglu2 => 288, // Pair2: 8 mma warps and a copy warp
        else => 256,
    };
}

/// Row terms a weight input: gemm2's rows hold hi then lo codes at 64-input steps 2s and 2s + 1 for weight step s.
pub fn rowTerms(kind: Kind) usize {
    return switch (kind) {
        .wide, .narrow, .swiglu => 1,
        else => 2,
    };
}

pub fn smem(kind: Kind) u32 {
    return switch (kind) {
        .wide, .swiglu => 82992,
        .narrow => 92224,
        .wide2, .swiglu2 => 41520,
        .narrow2 => 80720,
        .d16, .d64 => 27712,
        .swiglu_d16 => 46144,
        .swiglu_d64 => 36928,
        .swiglu_d256 => 92224,
    };
}

pub fn baseRowTile(kind: Kind) usize {
    return if (isDecode(kind)) 128 else rowTile(kind);
}

pub fn baseCols(kind: Kind) usize {
    if (!isDecode(kind)) return cols(kind);
    return if (paired(kind)) cols(.swiglu2) else cols(.narrow2);
}

pub fn baseThreads(kind: Kind) u32 {
    if (!isDecode(kind)) return threads(kind);
    return if (paired(kind)) threads(.swiglu2) else threads(.narrow2);
}

pub fn baseSmem(kind: Kind) u32 {
    if (!isDecode(kind)) return smem(kind);
    return if (paired(kind)) smem(.swiglu2) else smem(.narrow2);
}

/// Gate-3 baselines: frag_b1 for prompt tiles, Narrow2 / Pair2 SwiGLU for decode/verify tiles.
pub fn baseline(kind: Kind) [:0]const u8 {
    return switch (kind) {
        .wide => "tf_mg4_gemm_b1",
        .narrow => "tf_mg4_gemm_narrow_b1",
        .swiglu => "tf_mg4_gemm_swiglu_b1",
        .wide2 => "tf_mg4_gemm2_b1",
        .narrow2 => "tf_mg4_gemm2_narrow_b1",
        .swiglu2 => "tf_mg4_gemm2_swiglu_b1",
        .d16, .d64 => "tf_mg4_gemm2_narrow",
        .swiglu_d16, .swiglu_d64, .swiglu_d256 => "tf_mg4_gemm2_swiglu",
    };
}

pub fn symbol(kind: Kind) [:0]const u8 {
    return switch (kind) {
        .wide => "tf_mg4_gemm",
        .narrow => "tf_mg4_gemm_narrow",
        .swiglu => "tf_mg4_gemm_swiglu",
        .wide2 => "tf_mg4_gemm2",
        .narrow2 => "tf_mg4_gemm2_narrow",
        .swiglu2 => "tf_mg4_gemm2_swiglu",
        .d16 => "tf_mg4_gemm2_d16",
        .d64 => "tf_mg4_gemm2_d64",
        .swiglu_d16 => "tf_mg4_gemm2_swiglu_d16",
        .swiglu_d64 => "tf_mg4_gemm2_swiglu_d64",
        .swiglu_d256 => "tf_mg4_gemm2_swiglu_d256",
    };
}

pub fn stepDepth(s: c.Shape) usize {
    return s.k / 64 + 64;
}

pub fn stepDepth2(s: c.Shape) usize {
    return 2 * s.k / 64 + 64;
}

const rule = "FP4 codes hold no NaN: a NaN, a +Inf and a -Inf in inv (token rows) and a 0x7f e4m3 block scale in a row " ++
    "and in a weight column; every output's class equals float64's on the formula";

const down = [_]c.Shape{ .{ .rows = 512, .n = 6656, .k = 19968 }, .{ .rows = 129, .n = 6656, .k = 19968 }, .{ .rows = 300, .n = 6656, .k = 19968 } };
const wide = down ++ [_]c.Shape{.{ .rows = 1152, .n = 6656, .k = 19968 }};
const gate_up = [_]c.Shape{ .{ .rows = 512, .n = 19968, .k = 6656 }, .{ .rows = 129, .n = 19968, .k = 6656 }, .{ .rows = 300, .n = 19968, .k = 6656 } };
const attn = [_]c.Shape{ .{ .rows = 512, .n = 8704, .k = 6656 }, .{ .rows = 300, .n = 6656, .k = 4096 } };
const attn_wide = [_]c.Shape{ .{ .rows = 512, .n = 8192, .k = 6656 }, .{ .rows = 1152, .n = 8704, .k = 6656 }, .{ .rows = 1152, .n = 6656, .k = 4096 } };
const wide2 = wide ++ attn_wide;
const narrow2 = down ++ attn;
const dec_d16 = [_]c.Shape{ .{ .rows = 1, .n = 6656, .k = 19968 }, .{ .rows = 13, .n = 6656, .k = 19968 }, .{ .rows = 16, .n = 6656, .k = 19968 } };
const dec_d64 = [_]c.Shape{ .{ .rows = 24, .n = 6656, .k = 19968 }, .{ .rows = 48, .n = 6656, .k = 19968 }, .{ .rows = 64, .n = 6656, .k = 19968 } };
const dec_swi16 = [_]c.Shape{ .{ .rows = 1, .n = 19968, .k = 6656 }, .{ .rows = 13, .n = 19968, .k = 6656 }, .{ .rows = 16, .n = 19968, .k = 6656 } };
const dec_swi64 = [_]c.Shape{ .{ .rows = 48, .n = 19968, .k = 6656 }, .{ .rows = 128, .n = 19968, .k = 6656 }, .{ .rows = 192, .n = 19968, .k = 6656 } };
const dec_swi256 = [_]c.Shape{ .{ .rows = 193, .n = 19968, .k = 6656 }, .{ .rows = 256, .n = 19968, .k = 6656 } };

pub fn spec(kind: Kind, control: bool) c.Spec {
    const n_step: usize = if (paired(kind) and !isDecode(kind)) 128 else 64;
    const n_tile: c.Tile = .{ .size = cols(kind), .step = n_step, .min = n_step };
    const names = [count][2][]const u8{
        .{ "cuda muse_glimmer tf_mg4_gemm (W4A4 128x256 tiles)", "control: muse_glimmer tf_mg4_gemm told whole column tiles only" },
        .{ "cuda muse_glimmer tf_mg4_gemm_narrow (W4A4 128x192 tiles)", "control: muse_glimmer tf_mg4_gemm_narrow told whole column tiles only" },
        .{ "cuda muse_glimmer tf_mg4_gemm_swiglu (W4A4 gate and up, SwiGLU)", "control: muse_glimmer tf_mg4_gemm_swiglu told whole row tiles only" },
        .{ "cuda muse_glimmer tf_mg4_gemm2 (W4A4 two-term rows, 128x256 tiles)", "control: muse_glimmer tf_mg4_gemm2 told whole column tiles only" },
        .{ "cuda muse_glimmer tf_mg4_gemm2_narrow (W4A4 two-term rows, 128x192 tiles)", "control: muse_glimmer tf_mg4_gemm2_narrow told whole column tiles only" },
        .{ "cuda muse_glimmer tf_mg4_gemm2_swiglu (W4A4 two-term rows, gate and up, SwiGLU)", "control: muse_glimmer tf_mg4_gemm2_swiglu told whole row tiles only" },
        .{ "cuda muse_glimmer tf_mg4_gemm2_d16 (W4A4 two-term rows, 16x64 KS=2)", "control: muse_glimmer tf_mg4_gemm2_d16 told whole row tiles only" },
        .{ "cuda muse_glimmer tf_mg4_gemm2_d64 (W4A4 two-term rows, 64x64)", "control: muse_glimmer tf_mg4_gemm2_d64 told whole row tiles only" },
        .{ "cuda muse_glimmer tf_mg4_gemm2_swiglu_d16 (W4A4 two-term SwiGLU, 16x128 KS=2)", "control: muse_glimmer tf_mg4_gemm2_swiglu_d16 told whole row tiles only" },
        .{ "cuda muse_glimmer tf_mg4_gemm2_swiglu_d64 (W4A4 two-term SwiGLU, 64x128)", "control: muse_glimmer tf_mg4_gemm2_swiglu_d64 told whole row tiles only" },
        .{ "cuda muse_glimmer tf_mg4_gemm2_swiglu_d256 (W4A4 two-term SwiGLU, 256x128)", "control: muse_glimmer tf_mg4_gemm2_swiglu_d256 told whole row tiles only" },
    };
    return .{
        .name = names[@backingInt(kind)][@intFromBool(control)],
        .accum = .f32,
        .depth = if (rowTerms(kind) == 2) stepDepth2 else stepDepth,
        .ops = if (paired(kind)) 0 else 2,
        .out = .bf16,
        .nan = .{ .stated = rule },
        .replaces = if (control) null else switch (kind) {
            .wide => "tf_mg4_gemm_b1 (B fragments nibble by nibble)",
            .narrow => "tf_mg4_gemm_narrow_b1 (B fragments nibble by nibble)",
            .swiglu => "tf_mg4_gemm_swiglu_b1 (B fragments nibble by nibble)",
            .wide2 => "tf_mg4_gemm2_b1 (B fragments nibble by nibble)",
            .narrow2 => "tf_mg4_gemm2_narrow_b1 (B fragments nibble by nibble)",
            .swiglu2 => "tf_mg4_gemm2_swiglu_b1 (B fragments nibble by nibble)",
            .d16, .d64 => "tf_mg4_gemm2_narrow (BM=128 two-term baseline)",
            .swiglu_d16, .swiglu_d64, .swiglu_d256 => "tf_mg4_gemm2_swiglu (BM=128 two-term SwiGLU baseline)",
        },
        .tiles = .{ .{ .size = rowTile(kind) }, n_tile, .{ .size = 128, .step = 128, .min = 128 } },
        .served = switch (kind) {
            .wide => &wide,
            .narrow => &down,
            .wide2 => &wide2,
            .narrow2 => &narrow2,
            .swiglu, .swiglu2 => &gate_up,
            .d16 => &dec_d16,
            .d64 => &dec_d64,
            .swiglu_d16 => &dec_swi16,
            .swiglu_d64 => &dec_swi64,
            .swiglu_d256 => &dec_swi256,
        },
    };
}
