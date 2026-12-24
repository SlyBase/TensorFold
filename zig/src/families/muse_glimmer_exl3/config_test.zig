//! CPU unit tests for Muse-Glimmer EXL3 config parsing.
const std = @import("std");
const cfg = @import("config.zig");

test "parses real Muse-Glimmer-1.5-30B EXL3 config" {
    const j = "{\"model_type\":\"muse_glimmer\",\"quantization_config\":{\"quant_method\":\"exl3\",\"codebook\":\"mul1\"},\"text_config\":{\"model_type\":\"muse_glimmer_text\",\"hidden_size\":6656,\"intermediate_size\":19968,\"num_attention_heads\":32,\"num_key_value_heads\":2,\"head_dim\":128,\"num_hidden_layers\":4,\"sliding_window\":2048,\"layer_types\":[\"sliding_attention\",\"sliding_attention\",\"sliding_attention\",\"full_attention\"],\"layer_rope_theta\":[500000.0,500000.0,500000.0,0],\"rms_norm_eps\":1e-5,\"post_norm_eps\":1e-8,\"qk_scale_factor\":3.87,\"output_multiplier\":0.19611613513818404,\"final_logit_softcapping\":20.0,\"vocab_size\":202048,\"hidden_activation\":\"silu\",\"attention_bias\":false,\"tie_word_embeddings\":false,\"eos_token_id\":200001}}";
    const c = try cfg.Config.parse(std.testing.allocator, j, "{\"eos_token_id\":[200001,200002]}");
    try std.testing.expectEqual(@as(usize, 4), c.layers);
    try std.testing.expectEqual(@as(usize, 6656), c.hidden);
    try std.testing.expectEqual(@as(usize, 2047), c.window);
    try std.testing.expect(!c.full[0] and c.full[3]);
    try std.testing.expectEqual(@as(f32, 500000.0), c.ropeTheta(0));
    try std.testing.expectEqual(@as(f32, 0.0), c.ropeTheta(3));
    try std.testing.expectEqual(@as(usize, 2047), c.windowPast(0));
    try std.testing.expectEqual(@as(usize, 0), c.windowPast(3));
    try std.testing.expectApproxEqAbs(@as(f32, 0.3420629), c.smScale(), 1e-5);
    try std.testing.expect(c.isEos(200001) and c.isEos(200002) and !c.isEos(42));
    try std.testing.expectEqual(@as(usize, 2), c.eos_len);
    const c_eot = try cfg.Config.parse(std.testing.allocator, j, "{\"eos_token_id\":[200001,200008]}");
    try std.testing.expect(c_eot.isEos(200001) and c_eot.isEos(200008) and !c_eot.isEos(42));
    try std.testing.expectEqual(@as(usize, 2), c_eot.eos_len);
    const c_merge = try cfg.Config.parse(std.testing.allocator, j, "{\"eos_token_id\":[200008]}");
    try std.testing.expect(c_merge.isEos(200001) and c_merge.isEos(200008));
    try std.testing.expectEqual(@as(usize, 2), c_merge.eos_len);
}

test "refuses non-exl3 or unsupported codebook" {
    const bad_q = "{\"model_type\":\"muse_glimmer\",\"quantization_config\":{\"quant_method\":\"bf16\"},\"text_config\":{\"model_type\":\"muse_glimmer_text\"}}";
    try std.testing.expectError(error.NotExl3, cfg.Config.parse(std.testing.allocator, bad_q, null));
    const bad_cb = "{\"model_type\":\"muse_glimmer\",\"quantization_config\":{\"quant_method\":\"exl3\",\"codebook\":\"mcg\"},\"text_config\":{\"model_type\":\"muse_glimmer_text\"}}";
    try std.testing.expectError(error.UnsupportedCodebook, cfg.Config.parse(std.testing.allocator, bad_cb, null));
}
