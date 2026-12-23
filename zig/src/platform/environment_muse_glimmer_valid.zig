//! Valid parse cases for the Muse Glimmer TF_MG_* settings.
pub fn cases(comptime Case: type) @TypeOf(Cases(Case).all) {
    return Cases(Case).all;
}

fn Cases(comptime Case: type) type {
    return struct {
        const all = [_]Case{
            .{ .name = "TF_MG_HIP_KV", .raw = "bf16", .n = 0 },
            .{ .name = "TF_MG_HIP_KV", .raw = "fp8", .n = 1 },
            .{ .name = "TF_MG_HIP_KV", .raw = "i8_wht", .n = 2 },
            .{ .name = "TF_MG_DOWN4", .raw = "off", .n = 0 },
            .{ .name = "TF_MG_DOWN4", .raw = "one", .n = 1 },
            .{ .name = "TF_MG_DOWN4", .raw = "two", .n = 2 },
            .{ .name = "TF_MG_MLP4", .raw = "prompt", .n = 0 },
            .{ .name = "TF_MG_MLP4", .raw = "gate_up", .n = 1 },
            .{ .name = "TF_MG_MLP4", .raw = "off", .n = 2 },
            .{ .name = "TF_MG_MLP4", .raw = "two", .n = 3 },
            .{ .name = "TF_MG_ATTN4", .raw = "off", .n = 0 },
            .{ .name = "TF_MG_ATTN4", .raw = "two", .n = 1 },
            .{ .name = "TF_MG_ATTN4", .raw = "qkvg", .n = 2 },
            .{ .name = "TF_MG_ATTN4", .raw = "o", .n = 3 },
            .{ .name = "TF_MG_ATTN4", .raw = "qg", .n = 4 },
            .{ .name = "TF_MG_ATTN4", .raw = "qgo", .n = 5 },
            .{ .name = "TF_MG_CUDA_KV", .raw = "bf16", .n = 0 },
            .{ .name = "TF_MG_CUDA_KV", .raw = "i8_wht", .n = 1 },
            .{ .name = "TF_MG_CUDA_KV", .raw = "fp8_wht", .n = 2 },
        };
    };
}
