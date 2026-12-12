//! Gate 5's records of the embedding gathers in elementwise.hpp (dense, BF16 vectorized, and wave32 PLE rows).
const limits = @import("limits.zig");
const Record = @import("hip_records.zig").Record;

pub const records = [_]Record{
    .{
        .launch = .{ .name = "embedding gather tf_embed_dense", .symbol = "tf_embed_dense", .image = "ops", .threads = 256 },
        .usage = .{
            .{ .vgprs = 13, .sgprs = 21, .lds = 0, .private = 0, .bound = 1024, .wave = 32 },
            .{ .vgprs = 13, .sgprs = 21, .lds = 0, .private = 0, .bound = 1024, .wave = 32 },
            .{ .vgprs = 13, .sgprs = 21, .lds = 0, .private = 0, .bound = 1024, .wave = 32 },
            .{ .vgprs = 13, .sgprs = 23, .lds = 0, .private = 0, .bound = 1024, .wave = 32 },
        },
    },
    .{
        .launch = .{ .name = "embedding gather tf_embed_dense_bf16", .symbol = "tf_embed_dense_bf16", .image = "ops", .threads = 256 },
        .usage = .{
            .{ .vgprs = 6, .sgprs = 18, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 6, .sgprs = 18, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 6, .sgprs = 18, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 6, .sgprs = 18, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
        },
    },
    .{
        .launch = .{ .name = "embedding gather tf_embed_rows_wave32", .symbol = "tf_embed_rows_wave32", .image = "ops", .threads = 256 },
        .usage = .{
            .{ .vgprs = 9, .sgprs = 19, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 9, .sgprs = 22, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 9, .sgprs = 20, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 9, .sgprs = 20, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
        },
    },
    .{
        .launch = .{ .name = "embedding gather tf_embed_rows_q8_wave32", .symbol = "tf_embed_rows_q8_wave32", .image = "ops", .threads = 256 },
        .usage = .{
            .{ .vgprs = 8, .sgprs = 14, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 8, .sgprs = 18, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 8, .sgprs = 14, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 8, .sgprs = 14, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
        },
    },
    .{
        .launch = .{ .name = "embedding gather tf_embed_rows_q8_sharded", .symbol = "tf_embed_rows_q8_sharded", .image = "ops", .threads = 256 },
        .usage = .{
            .{ .vgprs = 21, .sgprs = 19, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 20, .sgprs = 19, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 20, .sgprs = 20, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 20, .sgprs = 20, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
        },
    },
};
