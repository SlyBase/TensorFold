//! Muse Glimmer TF_MG_* registry rows, split from environment.zig's stock table to keep it under the 600-line cap.
const Rule = @import("environment.zig").Rule;

pub const rules = [_]Rule{
    .{ .name = "TF_MG_HIP_KV", .scope = .hip, .kind = .word, .words = &.{ "bf16", "fp8", "i8_wht" }, .forms = "bf16, fp8 (e4m3, per-key scales) or i8_wht (WHT-128 INT8, per-key scales; the default): the HIP global KV cache" },
    .{ .name = "TF_MG_DOWN4", .scope = .cuda, .kind = .word, .words = &.{ "off", "one", "two" }, .forms = "off (prompt MLP down on W4A16; the default unless TF_MG_MLP4 is two), one (one-term per-token W4A4 rows) or two (two-term hi + lo W4A4 rows; the default with TF_MG_MLP4 two)" },
    .{ .name = "TF_MG_MLP4", .scope = .cuda, .kind = .word, .words = &.{ "prompt", "gate_up", "off", "two" }, .forms = "prompt (one-term W4A4 gate|up on prompt rows), gate_up (W4A4 gate|up on prompt and decode rows, W4A16 down), off (W4A16) or two (two-term W4A4 gate|up on prompt rows, the default)" },
    .{ .name = "TF_MG_ATTN4", .scope = .cuda, .kind = .word, .words = &.{ "off", "two", "qkvg", "o", "qg", "qgo" }, .forms = "off (prompt attention projections on W4A16), two (qkvg and o on two-term W4A4 rows), qkvg, o, qg (q and gate on two-term W4A4 rows, k and v on W4A16), or qgo (qg and o; the default with TF_MG_MLP4 two)" },
    .{ .name = "TF_MG_CUDA_KV", .scope = .cuda, .kind = .word, .words = &.{ "bf16", "i8_wht", "fp8_wht" }, .forms = "bf16, i8_wht (WHT-128 INT8, per-key scales) or fp8_wht (WHT-128 FP8 E4M3, unscaled; default on sm_89+): the CUDA global KV cache" },
};
