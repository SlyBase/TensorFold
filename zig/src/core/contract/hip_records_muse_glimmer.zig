//! Compiler-derived Muse Glimmer text launch usage on gfx1030, gfx1100, gfx1151 and gfx1201.
const Record = @import("hip_records.zig").Record;
pub const records = [_]Record{
    .{ .launch = .{ .name = "Muse Glimmer tf_mg_embed_norm", .symbol = "tf_mg_embed_norm", .image = "muse_glimmer", .threads = 256 }, .usage = .{
        .{ .vgprs = 21, .sgprs = 22, .lds = 32, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 22, .sgprs = 22, .lds = 32, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 22, .sgprs = 22, .lds = 32, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 21, .sgprs = 24, .lds = 32, .private = 0, .bound = 256, .wave = 32 },
    } },
    .{ .launch = .{ .name = "Muse Glimmer tf_mg_rms", .symbol = "tf_mg_rms", .image = "muse_glimmer", .threads = 256 }, .usage = .{
        .{ .vgprs = 16, .sgprs = 18, .lds = 32, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 12, .sgprs = 18, .lds = 32, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 12, .sgprs = 18, .lds = 32, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 12, .sgprs = 16, .lds = 32, .private = 0, .bound = 256, .wave = 32 },
    } },
    .{ .launch = .{ .name = "Muse Glimmer tf_mg_post_add_rms", .symbol = "tf_mg_post_add_rms", .image = "muse_glimmer", .threads = 256 }, .usage = .{
        .{ .vgprs = 126, .sgprs = 24, .lds = 32, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 124, .sgprs = 24, .lds = 32, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 124, .sgprs = 24, .lds = 32, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 122, .sgprs = 26, .lds = 32, .private = 0, .bound = 256, .wave = 32 },
    } },
    .{ .launch = .{ .name = "Muse Glimmer tf_mg_qk", .symbol = "tf_mg_qk", .image = "muse_glimmer", .threads = 128 }, .usage = .{
        .{ .vgprs = 20, .sgprs = 21, .lds = 528, .private = 0, .bound = 128, .wave = 32 },
        .{ .vgprs = 28, .sgprs = 21, .lds = 528, .private = 0, .bound = 128, .wave = 32 },
        .{ .vgprs = 20, .sgprs = 21, .lds = 528, .private = 0, .bound = 128, .wave = 32 },
        .{ .vgprs = 20, .sgprs = 21, .lds = 528, .private = 0, .bound = 128, .wave = 32 },
    } },
    .{ .launch = .{ .name = "Muse Glimmer tf_mg_softcap", .symbol = "tf_mg_softcap", .image = "muse_glimmer", .threads = 256 }, .usage = .{
        .{ .vgprs = 8, .sgprs = 10, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 8, .sgprs = 18, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 8, .sgprs = 10, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 8, .sgprs = 10, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
    } },
    .{ .launch = .{ .name = "Muse Glimmer tf_mg_qk_kv", .symbol = "tf_mg_qk_kv", .image = "muse_glimmer", .threads = 128 }, .usage = .{
        .{ .vgprs = 20, .sgprs = 34, .lds = 528, .private = 0, .bound = 128, .wave = 32 },
        .{ .vgprs = 28, .sgprs = 34, .lds = 528, .private = 0, .bound = 128, .wave = 32 },
        .{ .vgprs = 20, .sgprs = 34, .lds = 528, .private = 0, .bound = 128, .wave = 32 },
        .{ .vgprs = 20, .sgprs = 32, .lds = 528, .private = 0, .bound = 128, .wave = 32 },
    } },
    .{ .launch = .{ .name = "Muse Glimmer tf_mg_qk_kv_i8_wht", .symbol = "tf_mg_qk_kv_i8_wht", .image = "muse_glimmer", .threads = 128 }, .usage = .{
        .{ .vgprs = 26, .sgprs = 37, .lds = 528, .private = 0, .bound = 128, .wave = 32 },
        .{ .vgprs = 34, .sgprs = 38, .lds = 528, .private = 0, .bound = 128, .wave = 32 },
        .{ .vgprs = 26, .sgprs = 37, .lds = 528, .private = 0, .bound = 128, .wave = 32 },
        .{ .vgprs = 26, .sgprs = 40, .lds = 528, .private = 0, .bound = 128, .wave = 32 },
    } },
    .{ .launch = .{ .name = "Muse Glimmer tf_mg_qk_kv_row", .symbol = "tf_mg_qk_kv_row", .image = "muse_glimmer", .threads = 256 }, .usage = .{
        .{ .vgprs = 0, .served = false },
        .{ .vgprs = 0, .served = false },
        .{ .vgprs = 0, .served = false },
        .{ .vgprs = 30, .sgprs = 33, .lds = 512, .private = 0, .bound = 256, .wave = 32 },
    } },
    .{ .launch = .{ .name = "Muse Glimmer tf_mg_qk_kv_i8_wht_row", .symbol = "tf_mg_qk_kv_i8_wht_row", .image = "muse_glimmer", .threads = 256 }, .usage = .{
        .{ .vgprs = 0, .served = false },
        .{ .vgprs = 0, .served = false },
        .{ .vgprs = 0, .served = false },
        .{ .vgprs = 31, .sgprs = 37, .lds = 512, .private = 0, .bound = 256, .wave = 32 },
    } },
    .{ .launch = .{ .name = "Muse Glimmer tf_mg_nv4_tail_r16", .symbol = "tf_mg_nv4_tail_r16", .image = "muse_glimmer", .threads = 128 }, .usage = .{
        .{ .vgprs = 0, .served = false },
        .{ .vgprs = 0, .served = false },
        .{ .vgprs = 0, .served = false },
        .{ .vgprs = 135, .sgprs = 44, .lds = 8240, .private = 0, .bound = 128, .wave = 32 },
    } },
    .{ .launch = .{ .name = "Muse Glimmer tf_mg_nv4_tail_r32", .symbol = "tf_mg_nv4_tail_r32", .image = "muse_glimmer", .threads = 256 }, .usage = .{
        .{ .vgprs = 0, .served = false },
        .{ .vgprs = 0, .served = false },
        .{ .vgprs = 0, .served = false },
        .{ .vgprs = 150, .sgprs = 42, .lds = 16432, .private = 0, .bound = 256, .wave = 32 },
    } },
};
