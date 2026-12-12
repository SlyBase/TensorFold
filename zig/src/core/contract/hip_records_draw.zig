//! Gate 5's record of the drawer's masked greedy argmax (draw.hpp's tf_argmax_part_masked).
const Record = @import("hip_records.zig").Record;

pub const records = [1]Record{
    .{
        .launch = .{ .name = "argmax tf_argmax_part_masked", .symbol = "tf_argmax_part_masked", .image = "ops", .threads = 256 },
        .usage = .{
            .{ .vgprs = 9, .sgprs = 22, .lds = 2048, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 9, .sgprs = 21, .lds = 2048, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 9, .sgprs = 22, .lds = 2048, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 9, .sgprs = 20, .lds = 2048, .private = 0, .bound = 256, .wave = 32 },
        },
    },
};
