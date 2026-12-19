//! Muse Glimmer 1.5's image tower CUDA launches: muse_glimmer_vision.cu's steps and norms, attention at head dim 96.
const registry = @import("registry.zig");

/// nvcc 13.0's usage, the compiler of the release fatbins.
pub const cuda = [_]registry.CudaRecord{
    .{ .launch = .{ .name = "muse_glimmer_vision tf_mgv_pos_add", .symbol = "tf_mgv_pos_add", .image = "muse_glimmer_vision", .threads = 256 }, .usage = .{ .{ .regs = 26, .static = 0, .bound = 256 }, .{ .regs = 26, .static = 0, .bound = 256 }, .{ .regs = 26, .static = 0, .bound = 256 }, .{ .regs = 24, .static = 0, .bound = 256 }, .{ .regs = 24, .static = 0, .bound = 256 } } },
    .{ .launch = .{ .name = "muse_glimmer_vision tf_mgv_rope", .symbol = "tf_mgv_rope", .image = "muse_glimmer_vision", .threads = 256 }, .usage = .{ .{ .regs = 32, .static = 0, .bound = 256 }, .{ .regs = 38, .static = 0, .bound = 256 }, .{ .regs = 38, .static = 0, .bound = 256 }, .{ .regs = 37, .static = 0, .bound = 256 }, .{ .regs = 37, .static = 0, .bound = 256 } } },
    .{ .launch = .{ .name = "muse_glimmer_vision tf_mgv_merge", .symbol = "tf_mgv_merge", .image = "muse_glimmer_vision", .threads = 256 }, .usage = .{ .{ .regs = 26, .static = 0, .bound = 256 }, .{ .regs = 30, .static = 0, .bound = 256 }, .{ .regs = 30, .static = 0, .bound = 256 }, .{ .regs = 26, .static = 0, .bound = 256 }, .{ .regs = 26, .static = 0, .bound = 256 } } },
    .{ .launch = .{ .name = "muse_glimmer_vision tf_mgv_layer_norm_f32", .symbol = "tf_mgv_layer_norm_f32", .image = "muse_glimmer_vision", .threads = 256 }, .usage = .{ .{ .regs = 38, .static = 32, .bound = 256 }, .{ .regs = 40, .static = 32, .bound = 256 }, .{ .regs = 40, .static = 32, .bound = 256 }, .{ .regs = 40, .static = 32, .bound = 256 }, .{ .regs = 40, .static = 32, .bound = 256 } } },
    .{ .launch = .{ .name = "muse_glimmer_vision tf_mgv_layer_norm_to_f32", .symbol = "tf_mgv_layer_norm_to_f32", .image = "muse_glimmer_vision", .threads = 256 }, .usage = .{ .{ .regs = 38, .static = 32, .bound = 256 }, .{ .regs = 40, .static = 32, .bound = 256 }, .{ .regs = 40, .static = 32, .bound = 256 }, .{ .regs = 40, .static = 32, .bound = 256 }, .{ .regs = 40, .static = 32, .bound = 256 } } },
    .{ .launch = .{ .name = "muse_glimmer_vision tf_mgv_residual", .symbol = "tf_mgv_residual", .image = "muse_glimmer_vision", .threads = 256 }, .usage = .{ .{ .regs = 12, .static = 0, .bound = 256 }, .{ .regs = 12, .static = 0, .bound = 256 }, .{ .regs = 12, .static = 0, .bound = 256 }, .{ .regs = 12, .static = 0, .bound = 256 }, .{ .regs = 12, .static = 0, .bound = 256 } } },
    .{ .launch = .{ .name = "muse_glimmer_vision vit vision_kernel<96, 8>", .symbol = "_ZN20tf_prefill_attention13vision_kernelILi96ELi8EEEvPK13__nv_bfloat16PS1_iif", .image = "prefill_attention", .threads = 256, .dynamic = 53248, .opt_in = true }, .usage = .{ .{ .regs = 166, .static = 0, .bound = 256 }, .{ .regs = 170, .static = 0, .bound = 256 }, .{ .regs = 170, .static = 0, .bound = 256 }, .{ .regs = 152, .static = 0, .bound = 256 }, .{ .regs = 152, .static = 0, .bound = 256 } } },
};

test "Muse Glimmer vision CUDA: every launch is in the live registry and fits every SM" {
    const t = @import("std").testing;
    for (cuda) |r| {
        var found: usize = 0;
        for (registry.all_cuda) |active| found += @intFromBool(@import("std").mem.eql(u8, active.launch.name, r.launch.name));
        try t.expectEqual(@as(usize, 1), found);
        try t.expectEqual(@as(usize, 0), try registry.checkCuda(t.allocator, &.{r}, true));
    }
}
