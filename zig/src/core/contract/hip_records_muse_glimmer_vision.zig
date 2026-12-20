//! Compiler-derived usage of Muse Glimmer 1.5's HIP image-tower launches on gfx1030, gfx1100, gfx1151 and gfx1201.
const Record = @import("hip_records.zig").Record;
pub const records = [_]Record{
    .{
        .launch = .{ .name = "muse_glimmer_vision tf_mgv_cast", .symbol = "tf_mgv_cast", .image = "muse_glimmer_vision", .threads = 256 },
        .usage = .{
            .{ .vgprs = 9, .sgprs = 18, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 8, .sgprs = 18, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 8, .sgprs = 18, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 8, .sgprs = 16, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
        },
    },
    .{
        .launch = .{ .name = "muse_glimmer_vision tf_mgv_pos_add", .symbol = "tf_mgv_pos_add", .image = "muse_glimmer_vision", .threads = 256 },
        .usage = .{
            .{ .vgprs = 10, .sgprs = 24, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 12, .sgprs = 24, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 10, .sgprs = 24, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 10, .sgprs = 24, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
        },
    },
    .{
        .launch = .{ .name = "muse_glimmer_vision tf_mgv_layer_norm_f32", .symbol = "tf_mgv_layer_norm_f32", .image = "muse_glimmer_vision", .threads = 256 },
        .usage = .{
            .{ .vgprs = 34, .sgprs = 23, .lds = 32, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 34, .sgprs = 26, .lds = 32, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 33, .sgprs = 23, .lds = 32, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 33, .sgprs = 26, .lds = 32, .private = 0, .bound = 256, .wave = 32 },
        },
    },
    .{
        .launch = .{ .name = "muse_glimmer_vision tf_mgv_layer_norm_to_f32", .symbol = "tf_mgv_layer_norm_to_f32", .image = "muse_glimmer_vision", .threads = 256 },
        .usage = .{
            .{ .vgprs = 40, .sgprs = 23, .lds = 32, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 35, .sgprs = 26, .lds = 32, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 34, .sgprs = 23, .lds = 32, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 34, .sgprs = 26, .lds = 32, .private = 0, .bound = 256, .wave = 32 },
        },
    },
    .{
        .launch = .{ .name = "muse_glimmer_vision tf_mgv_qkv_rope", .symbol = "tf_mgv_qkv_rope", .image = "muse_glimmer_vision", .threads = 256 },
        .usage = .{
            .{ .vgprs = 17, .sgprs = 36, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 16, .sgprs = 37, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 15, .sgprs = 38, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 15, .sgprs = 38, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
        },
    },
    .{
        .launch = .{ .name = "muse_glimmer_vision tf_mgv_residual", .symbol = "tf_mgv_residual", .image = "muse_glimmer_vision", .threads = 256 },
        .usage = .{
            .{ .vgprs = 7, .sgprs = 14, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 7, .sgprs = 18, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 7, .sgprs = 14, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 7, .sgprs = 12, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
        },
    },
    .{
        .launch = .{ .name = "muse_glimmer_vision tf_mgv_bias_gelu", .symbol = "tf_mgv_bias_gelu", .image = "muse_glimmer_vision", .threads = 256 },
        .usage = .{
            .{ .vgprs = 8, .sgprs = 14, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 8, .sgprs = 18, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 8, .sgprs = 14, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 8, .sgprs = 10, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
        },
    },
    .{
        .launch = .{ .name = "muse_glimmer_vision tf_mgv_gelu", .symbol = "tf_mgv_gelu", .image = "muse_glimmer_vision", .threads = 256 },
        .usage = .{
            .{ .vgprs = 11, .sgprs = 14, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 10, .sgprs = 18, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 10, .sgprs = 14, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 10, .sgprs = 14, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
        },
    },
    .{
        .launch = .{ .name = "muse_glimmer_vision tf_mgv_merge", .symbol = "tf_mgv_merge", .image = "muse_glimmer_vision", .threads = 256 },
        .usage = .{
            .{ .vgprs = 26, .sgprs = 18, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 24, .sgprs = 18, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 24, .sgprs = 16, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 24, .sgprs = 18, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
        },
    },
    .{
        .launch = .{ .name = "muse_glimmer_vision tf_mgv_rms", .symbol = "tf_mgv_rms", .image = "muse_glimmer_vision", .threads = 256 },
        .usage = .{
            .{ .vgprs = 16, .sgprs = 14, .lds = 32, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 15, .sgprs = 18, .lds = 32, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 15, .sgprs = 14, .lds = 32, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 15, .sgprs = 16, .lds = 32, .private = 0, .bound = 256, .wave = 32 },
        },
    },
    .{
        .launch = .{ .name = "muse_glimmer_vision tf_mgv_mxfp8", .symbol = "tf_mgv_mxfp8", .image = "muse_glimmer_vision", .threads = 256 },
        .usage = .{
            .{ .vgprs = 16, .sgprs = 33, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 16, .sgprs = 33, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 16, .sgprs = 33, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 16, .sgprs = 36, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
        },
    },
    .{
        .launch = .{ .name = "muse_glimmer_vision tf_mgv_nvfp4", .symbol = "tf_mgv_nvfp4", .image = "muse_glimmer_vision", .threads = 256 },
        .usage = .{
            .{ .vgprs = 19, .sgprs = 36, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 18, .sgprs = 36, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 18, .sgprs = 36, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 18, .sgprs = 38, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
        },
    },
    .{
        .launch = .{ .name = "muse_glimmer_vision tf_mgv_attention96", .symbol = "tf_mgv_attention96", .image = "muse_glimmer_vision", .threads = 256 },
        .usage = .{
            .{ .vgprs = 202, .sgprs = 24, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 189, .sgprs = 24, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 188, .sgprs = 25, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 224, .sgprs = 27, .lds = 45568, .private = 0, .bound = 256, .wave = 32 },
        },
    },
};
