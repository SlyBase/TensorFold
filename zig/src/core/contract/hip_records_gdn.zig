//! Gate 5's records of the DeltaNet launches (recurrence/gated_delta.hip, recurrence/gdn_wy.hip, ops/linear.hpp).
const Record = @import("hip_records.zig").Record;

pub const records = [_]Record{
    .{
        .launch = .{ .name = "DeltaNet tf_gdn_prompt_128", .symbol = "tf_gdn_prompt_128", .image = "gated_delta", .threads = 128 },
        .usage = .{
            .{ .vgprs = 171, .sgprs = 38, .lds = 20608, .private = 0, .bound = 128, .wave = 32 },
            .{ .vgprs = 181, .sgprs = 38, .lds = 20608, .private = 0, .bound = 128, .wave = 32 },
            .{ .vgprs = 181, .sgprs = 38, .lds = 20608, .private = 0, .bound = 128, .wave = 32 },
            .{ .vgprs = 181, .sgprs = 38, .lds = 20608, .private = 0, .bound = 128, .wave = 32 },
        },
    },
    .{
        .launch = .{ .name = "DeltaNet tf_gdn_prompt_prep", .symbol = "tf_gdn_prompt_prep", .image = "ops", .threads = 256 },
        .usage = .{
            .{ .vgprs = 90, .sgprs = 59, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 90, .sgprs = 59, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 90, .sgprs = 59, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 90, .sgprs = 60, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
        },
    },
    .{
        .launch = .{ .name = "DeltaNet WY tf_gdn_wy_conv", .symbol = "tf_gdn_wy_conv", .image = "gdn_wy", .threads = 64 },
        .usage = .{
            .{ .vgprs = 97, .sgprs = 61, .lds = 0, .private = 0, .bound = 64, .wave = 32 },
            .{ .vgprs = 95, .sgprs = 61, .lds = 0, .private = 0, .bound = 64, .wave = 32 },
            .{ .vgprs = 95, .sgprs = 61, .lds = 0, .private = 0, .bound = 64, .wave = 32 },
            .{ .vgprs = 97, .sgprs = 63, .lds = 0, .private = 0, .bound = 64, .wave = 32 },
        },
    },
    .{
        .launch = .{ .name = "DeltaNet WY tf_gdn_wy_prep", .symbol = "tf_gdn_wy_prep", .image = "gdn_wy", .threads = 256 },
        .usage = .{
            .{ .vgprs = 0, .served = false },
            .{ .vgprs = 0, .served = false },
            .{ .vgprs = 0, .served = false },
            .{ .vgprs = 176, .sgprs = 86, .lds = 32768, .private = 0, .bound = 256, .wave = 32 },
        },
    },
    .{
        .launch = .{ .name = "DeltaNet WY tf_gdn_wy_rec", .symbol = "tf_gdn_wy_rec", .image = "gdn_wy", .threads = 512 },
        .usage = .{
            .{ .vgprs = 0, .served = false },
            .{ .vgprs = 0, .served = false },
            .{ .vgprs = 0, .served = false },
            .{ .vgprs = 141, .sgprs = 50, .lds = 65536, .private = 0, .bound = 512, .wave = 32 },
        },
    },
    .{
        .launch = .{ .name = "DeltaNet WY tf_gdn_wy_rec_rot", .symbol = "tf_gdn_wy_rec_rot", .image = "gdn_wy", .threads = 512 },
        .usage = .{
            .{ .vgprs = 0, .served = false },
            .{ .vgprs = 0, .served = false },
            .{ .vgprs = 0, .served = false },
            .{ .vgprs = 155, .sgprs = 50, .lds = 65536, .private = 0, .bound = 512, .wave = 32 },
        },
    },
    .{
        .launch = .{ .name = "DeltaNet WY tf_gdn_wy_rec_f16", .symbol = "tf_gdn_wy_rec_f16", .image = "gdn_wy", .threads = 512 },
        .usage = .{
            .{ .vgprs = 0, .served = false },
            .{ .vgprs = 0, .served = false },
            .{ .vgprs = 0, .served = false },
            .{ .vgprs = 146, .sgprs = 50, .lds = 65536, .private = 0, .bound = 512, .wave = 32 },
        },
    },
    .{
        .launch = .{ .name = "DeltaNet WY tf_gdn_wy_rec_rot_f16", .symbol = "tf_gdn_wy_rec_rot_f16", .image = "gdn_wy", .threads = 512 },
        .usage = .{
            .{ .vgprs = 0, .served = false },
            .{ .vgprs = 0, .served = false },
            .{ .vgprs = 0, .served = false },
            .{ .vgprs = 158, .sgprs = 49, .lds = 65536, .private = 0, .bound = 512, .wave = 32 },
        },
    },
    .{
        .launch = .{ .name = "DeltaNet tf_gdn_plan1_128", .symbol = "tf_gdn_plan1_128", .image = "gated_delta", .threads = 256 },
        .usage = .{
            .{ .vgprs = 26, .sgprs = 26, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 26, .sgprs = 26, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 26, .sgprs = 26, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 26, .sgprs = 24, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
        },
    },
    .{
        .launch = .{ .name = "DeltaNet tf_gdn_plan1_128_f16", .symbol = "tf_gdn_plan1_128_f16", .image = "gated_delta", .threads = 128 },
        .usage = .{
            .{ .vgprs = 60, .sgprs = 26, .lds = 0, .private = 0, .bound = 128, .wave = 32 },
            .{ .vgprs = 60, .sgprs = 25, .lds = 0, .private = 0, .bound = 128, .wave = 32 },
            .{ .vgprs = 60, .sgprs = 25, .lds = 0, .private = 0, .bound = 128, .wave = 32 },
            .{ .vgprs = 60, .sgprs = 27, .lds = 0, .private = 0, .bound = 128, .wave = 32 },
        },
    },
    .{
        .launch = .{ .name = "DeltaNet tf_gdn_plan_128_f16", .symbol = "tf_gdn_plan_128_f16", .image = "gated_delta", .threads = 128 },
        .usage = .{
            .{ .vgprs = 45, .sgprs = 36, .lds = 17024, .private = 0, .bound = 128, .wave = 32 },
            .{ .vgprs = 45, .sgprs = 36, .lds = 17024, .private = 0, .bound = 128, .wave = 32 },
            .{ .vgprs = 45, .sgprs = 36, .lds = 17024, .private = 0, .bound = 128, .wave = 32 },
            .{ .vgprs = 45, .sgprs = 43, .lds = 17024, .private = 0, .bound = 128, .wave = 32 },
        },
    },
    .{
        .launch = .{ .name = "DeltaNet tf_gdn_replay_128_f16", .symbol = "tf_gdn_replay_128_f16", .image = "gated_delta", .threads = 128 },
        .usage = .{
            .{ .vgprs = 42, .sgprs = 29, .lds = 8832, .private = 0, .bound = 128, .wave = 32 },
            .{ .vgprs = 42, .sgprs = 29, .lds = 8832, .private = 0, .bound = 128, .wave = 32 },
            .{ .vgprs = 42, .sgprs = 29, .lds = 8832, .private = 0, .bound = 128, .wave = 32 },
            .{ .vgprs = 42, .sgprs = 36, .lds = 8832, .private = 0, .bound = 128, .wave = 32 },
        },
    },
    .{
        .launch = .{ .name = "DeltaNet tf_gdn_tile_128_f16", .symbol = "tf_gdn_tile_128_f16", .image = "gated_delta", .threads = 128 },
        .usage = .{
            .{ .vgprs = 54, .sgprs = 38, .lds = 17024, .private = 0, .bound = 128, .wave = 32 },
            .{ .vgprs = 54, .sgprs = 38, .lds = 17024, .private = 0, .bound = 128, .wave = 32 },
            .{ .vgprs = 54, .sgprs = 38, .lds = 17024, .private = 0, .bound = 128, .wave = 32 },
            .{ .vgprs = 54, .sgprs = 41, .lds = 17024, .private = 0, .bound = 128, .wave = 32 },
        },
    },
    .{
        .launch = .{ .name = "DeltaNet tf_gdn_anchor_128", .symbol = "tf_gdn_anchor_128", .image = "gated_delta", .threads = 256 },
        .usage = .{
            .{ .vgprs = 38, .sgprs = 51, .lds = 17024, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 38, .sgprs = 51, .lds = 17024, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 38, .sgprs = 51, .lds = 17024, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 38, .sgprs = 48, .lds = 17024, .private = 0, .bound = 256, .wave = 32 },
        },
    },
    .{
        .launch = .{ .name = "DeltaNet tf_gdn_anchor_128_f16", .symbol = "tf_gdn_anchor_128_f16", .image = "gated_delta", .threads = 128 },
        .usage = .{
            .{ .vgprs = 42, .sgprs = 51, .lds = 17024, .private = 0, .bound = 128, .wave = 32 },
            .{ .vgprs = 42, .sgprs = 51, .lds = 17024, .private = 0, .bound = 128, .wave = 32 },
            .{ .vgprs = 42, .sgprs = 51, .lds = 17024, .private = 0, .bound = 128, .wave = 32 },
            .{ .vgprs = 42, .sgprs = 52, .lds = 17024, .private = 0, .bound = 128, .wave = 32 },
        },
    },
    .{
        .launch = .{ .name = "DeltaNet tf_gdn_anchor_flush_128", .symbol = "tf_gdn_anchor_flush_128", .image = "gated_delta", .threads = 256 },
        .usage = .{
            .{ .vgprs = 34, .sgprs = 27, .lds = 8832, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 34, .sgprs = 27, .lds = 8832, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 34, .sgprs = 27, .lds = 8832, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 34, .sgprs = 27, .lds = 8832, .private = 0, .bound = 256, .wave = 32 },
        },
    },
    .{
        .launch = .{ .name = "DeltaNet tf_gdn_anchor_flush_128_f16", .symbol = "tf_gdn_anchor_flush_128_f16", .image = "gated_delta", .threads = 128 },
        .usage = .{
            .{ .vgprs = 34, .sgprs = 25, .lds = 8832, .private = 0, .bound = 128, .wave = 32 },
            .{ .vgprs = 34, .sgprs = 25, .lds = 8832, .private = 0, .bound = 128, .wave = 32 },
            .{ .vgprs = 34, .sgprs = 25, .lds = 8832, .private = 0, .bound = 128, .wave = 32 },
            .{ .vgprs = 34, .sgprs = 29, .lds = 8832, .private = 0, .bound = 128, .wave = 32 },
        },
    },
    .{
        .launch = .{ .name = "DeltaNet conv ring tf_conv_split_ring", .symbol = "tf_conv_split_ring", .image = "decode", .threads = 128 },
        .usage = .{
            .{ .vgprs = 91, .sgprs = 56, .lds = 516, .private = 0, .bound = 128, .wave = 32 },
            .{ .vgprs = 91, .sgprs = 58, .lds = 516, .private = 0, .bound = 128, .wave = 32 },
            .{ .vgprs = 91, .sgprs = 56, .lds = 516, .private = 0, .bound = 128, .wave = 32 },
            .{ .vgprs = 91, .sgprs = 60, .lds = 516, .private = 0, .bound = 128, .wave = 32 },
        },
    },
    .{
        .launch = .{ .name = "DeltaNet conv ring tf_conv_flush_ring", .symbol = "tf_conv_flush_ring", .image = "decode", .threads = 128 },
        .usage = .{
            .{ .vgprs = 13, .sgprs = 22, .lds = 0, .private = 0, .bound = 128, .wave = 32 },
            .{ .vgprs = 13, .sgprs = 26, .lds = 0, .private = 0, .bound = 128, .wave = 32 },
            .{ .vgprs = 13, .sgprs = 22, .lds = 0, .private = 0, .bound = 128, .wave = 32 },
            .{ .vgprs = 13, .sgprs = 21, .lds = 0, .private = 0, .bound = 128, .wave = 32 },
        },
    },
    .{
        .launch = .{ .name = "Flash Next PLE shift tf_fn_ple_shift", .symbol = "tf_fn_ple_shift", .image = "flashnext", .threads = 256 },
        .usage = .{
            .{ .vgprs = 23, .sgprs = 20, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 23, .sgprs = 22, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 23, .sgprs = 20, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 23, .sgprs = 20, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
        },
    },
    .{
        .launch = .{ .name = "DeltaNet tf_gdn_decode_step_128", .symbol = "tf_gdn_decode_step_128", .image = "gated_delta", .threads = 768 },
        .usage = .{
            .{ .vgprs = 50, .sgprs = 32, .lds = 4096, .private = 0, .bound = 768, .wave = 32 },
            .{ .vgprs = 50, .sgprs = 32, .lds = 4096, .private = 0, .bound = 768, .wave = 32 },
            .{ .vgprs = 50, .sgprs = 32, .lds = 4096, .private = 0, .bound = 768, .wave = 32 },
            .{ .vgprs = 50, .sgprs = 30, .lds = 4096, .private = 0, .bound = 768, .wave = 32 },
        },
    },
    .{
        .launch = .{ .name = "DeltaNet tf_gdn_decode_step_128_f16", .symbol = "tf_gdn_decode_step_128_f16", .image = "gated_delta", .threads = 768 },
        .usage = .{
            .{ .vgprs = 62, .sgprs = 32, .lds = 4096, .private = 0, .bound = 768, .wave = 32 },
            .{ .vgprs = 62, .sgprs = 30, .lds = 4096, .private = 0, .bound = 768, .wave = 32 },
            .{ .vgprs = 62, .sgprs = 30, .lds = 4096, .private = 0, .bound = 768, .wave = 32 },
            .{ .vgprs = 62, .sgprs = 30, .lds = 4096, .private = 0, .bound = 768, .wave = 32 },
        },
    },
    .{
        .launch = .{ .name = "DeltaNet tf_gdn_decode_step_128_vh2", .symbol = "tf_gdn_decode_step_128_vh2", .image = "gated_delta", .threads = 512 },
        .usage = .{
            .{ .vgprs = 50, .sgprs = 32, .lds = 3072, .private = 0, .bound = 512, .wave = 32 },
            .{ .vgprs = 50, .sgprs = 32, .lds = 3072, .private = 0, .bound = 512, .wave = 32 },
            .{ .vgprs = 50, .sgprs = 32, .lds = 3072, .private = 0, .bound = 512, .wave = 32 },
            .{ .vgprs = 50, .sgprs = 30, .lds = 3072, .private = 0, .bound = 512, .wave = 32 },
        },
    },
    .{
        .launch = .{ .name = "DeltaNet tf_gdn_decode_step_128_vh2_f16", .symbol = "tf_gdn_decode_step_128_vh2_f16", .image = "gated_delta", .threads = 512 },
        .usage = .{
            .{ .vgprs = 62, .sgprs = 32, .lds = 3072, .private = 0, .bound = 512, .wave = 32 },
            .{ .vgprs = 62, .sgprs = 30, .lds = 3072, .private = 0, .bound = 512, .wave = 32 },
            .{ .vgprs = 62, .sgprs = 30, .lds = 3072, .private = 0, .bound = 512, .wave = 32 },
            .{ .vgprs = 62, .sgprs = 30, .lds = 3072, .private = 0, .bound = 512, .wave = 32 },
        },
    },
    .{
        .launch = .{ .name = "DeltaNet tf_gdn_conv_plan1_128", .symbol = "tf_gdn_conv_plan1_128", .image = "gated_delta", .threads = 256 },
        .usage = .{
            .{ .vgprs = 45, .sgprs = 62, .lds = 2228, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 47, .sgprs = 62, .lds = 2228, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 45, .sgprs = 62, .lds = 2228, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 45, .sgprs = 61, .lds = 2228, .private = 0, .bound = 256, .wave = 32 },
        },
    },
    .{
        .launch = .{ .name = "DeltaNet tf_gdn_conv_plan1_128_b1", .symbol = "tf_gdn_conv_plan1_128_b1", .image = "gated_delta", .threads = 256 },
        .usage = .{
            .{ .vgprs = 46, .sgprs = 62, .lds = 2612, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 46, .sgprs = 62, .lds = 2612, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 46, .sgprs = 62, .lds = 2612, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 46, .sgprs = 61, .lds = 2612, .private = 0, .bound = 256, .wave = 32 },
        },
    },
    .{
        .launch = .{ .name = "DeltaNet tf_gdn_conv_plan1_128_f16", .symbol = "tf_gdn_conv_plan1_128_f16", .image = "gated_delta", .threads = 256 },
        .usage = .{
            .{ .vgprs = 51, .sgprs = 62, .lds = 2228, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 51, .sgprs = 62, .lds = 2228, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 51, .sgprs = 62, .lds = 2228, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 53, .sgprs = 61, .lds = 2228, .private = 0, .bound = 256, .wave = 32 },
        },
    },
    .{
        .launch = .{ .name = "DeltaNet tf_gdn_conv_plan1_128_f16_b1", .symbol = "tf_gdn_conv_plan1_128_f16_b1", .image = "gated_delta", .threads = 256 },
        .usage = .{
            .{ .vgprs = 54, .sgprs = 62, .lds = 2612, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 54, .sgprs = 62, .lds = 2612, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 54, .sgprs = 62, .lds = 2612, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 56, .sgprs = 61, .lds = 2612, .private = 0, .bound = 256, .wave = 32 },
        },
    },
    .{
        .launch = .{ .name = "DeltaNet tf_gdn_conv_anchor_128", .symbol = "tf_gdn_conv_anchor_128", .image = "gated_delta", .threads = 256 },
        .usage = .{
            .{ .vgprs = 89, .sgprs = 99, .lds = 19076, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 88, .sgprs = 101, .lds = 19076, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 88, .sgprs = 101, .lds = 19076, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 88, .sgprs = 98, .lds = 19076, .private = 0, .bound = 256, .wave = 32 },
        },
    },
    .{
        .launch = .{ .name = "DeltaNet tf_gdn_conv_anchor_128_m8", .symbol = "tf_gdn_conv_anchor_128_m8", .image = "gated_delta", .threads = 256 },
        .usage = .{
            .{ .vgprs = 89, .sgprs = 99, .lds = 10628, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 88, .sgprs = 101, .lds = 10628, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 88, .sgprs = 101, .lds = 10628, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 88, .sgprs = 98, .lds = 10628, .private = 0, .bound = 256, .wave = 32 },
        },
    },
};
