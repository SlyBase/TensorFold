//! Measured resources of the ModelOpt products on gfx1030, gfx1100, gfx1151 and gfx1201, in limits.rdna order.
const Record = @import("hip_records.zig").Record;

pub const records = [_]Record{
    .{
        .launch = .{ .name = "ModelOpt NVFP4 product", .symbol = "tf_nvfp4_gemm", .image = "affine_tiles", .threads = 256 },
        .usage = .{
            .{ .vgprs = 138, .sgprs = 38, .lds = 16384, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 144, .sgprs = 38, .lds = 16384, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 144, .sgprs = 38, .lds = 16384, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 143, .sgprs = 36, .lds = 16384, .private = 0, .bound = 256, .wave = 32 },
        },
    },
    .{
        .launch = .{ .name = "ModelOpt FP8 product", .symbol = "tf_fp8_gemm", .image = "affine_tiles", .threads = 256 },
        .usage = .{
            .{ .vgprs = 58, .sgprs = 49, .lds = 18432, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 56, .sgprs = 49, .lds = 18432, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 56, .sgprs = 49, .lds = 18432, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 58, .sgprs = 48, .lds = 18432, .private = 0, .bound = 256, .wave = 32 },
        },
    },
    .{
        .launch = .{ .name = "ModelOpt NVFP4 decode, one row", .symbol = "tf_nvfp4_col1", .image = "affine_tiles", .threads = 256 },
        .usage = .{
            .{ .vgprs = 130, .sgprs = 22, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 138, .sgprs = 22, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 138, .sgprs = 22, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 138, .sgprs = 23, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
        },
    },
    .{
        .launch = .{ .name = "ModelOpt NVFP4 decode, two rows", .symbol = "tf_nvfp4_col2", .image = "affine_tiles", .threads = 256 },
        .usage = .{
            .{ .vgprs = 164, .sgprs = 26, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 165, .sgprs = 26, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 165, .sgprs = 26, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 164, .sgprs = 28, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
        },
    },
    .{
        .launch = .{ .name = "ModelOpt NVFP4 decode, three rows", .symbol = "tf_nvfp4_col3", .image = "affine_tiles", .threads = 256 },
        .usage = .{
            .{ .vgprs = 148, .sgprs = 31, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 145, .sgprs = 30, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 145, .sgprs = 30, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 147, .sgprs = 34, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
        },
    },
    .{
        .launch = .{ .name = "ModelOpt NVFP4 decode, four rows", .symbol = "tf_nvfp4_col4", .image = "affine_tiles", .threads = 256 },
        .usage = .{
            .{ .vgprs = 121, .sgprs = 32, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 141, .sgprs = 32, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 141, .sgprs = 32, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 144, .sgprs = 38, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
        },
    },
    .{
        .launch = .{ .name = "ModelOpt NVFP4 routed decode, col1", .symbol = "tf_nvfp4_routed_col1", .image = "affine_tiles", .threads = 256 },
        .usage = .{
            .{ .vgprs = 140, .sgprs = 34, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 136, .sgprs = 34, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 136, .sgprs = 34, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 131, .sgprs = 34, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
        },
    },
    .{
        .launch = .{ .name = "ModelOpt NVFP4 routed block", .symbol = "tf_nvfp4_routed_block", .image = "affine_tiles", .threads = 256 },
        .usage = .{
            .{ .vgprs = 180, .sgprs = 44, .lds = 11520, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 180, .sgprs = 44, .lds = 11520, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 179, .sgprs = 45, .lds = 11520, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 179, .sgprs = 45, .lds = 11520, .private = 0, .bound = 256, .wave = 32 },
        },
    },
};

/// gfx12's NVFP4 W4A16 WMMA launches (quant/nvfp4_wmma.hpp), after the frozen base table.
pub const wmma_records = [_]Record{
    .{
        .launch = .{ .name = "ModelOpt NVFP4 W4A16 WMMA, 16 rows", .symbol = "tf_nv4_r16", .image = "affine_tiles", .threads = 128 },
        .usage = .{
            .{ .vgprs = 0, .served = false },
            .{ .vgprs = 0, .served = false },
            .{ .vgprs = 0, .served = false },
            .{ .vgprs = 133, .sgprs = 30, .lds = 8192, .private = 0, .bound = 128, .wave = 32 },
        },
    },
    .{
        .launch = .{ .name = "ModelOpt NVFP4 W4A16 WMMA, 32 rows", .symbol = "tf_nv4_r32", .image = "affine_tiles", .threads = 256 },
        .usage = .{
            .{ .vgprs = 0, .served = false },
            .{ .vgprs = 0, .served = false },
            .{ .vgprs = 0, .served = false },
            .{ .vgprs = 147, .sgprs = 28, .lds = 16384, .private = 0, .bound = 256, .wave = 32 },
        },
    },
    .{
        .launch = .{ .name = "ModelOpt NVFP4 W4A16 WMMA, SwiGLU 32 rows paired", .symbol = "tf_nv4_r32_pair", .image = "affine_tiles", .threads = 256 },
        .usage = .{
            .{ .vgprs = 0, .served = false },
            .{ .vgprs = 0, .served = false },
            .{ .vgprs = 0, .served = false },
            .{ .vgprs = 229, .sgprs = 30, .lds = 16384, .private = 0, .bound = 256, .wave = 32 },
        },
    },
    .{
        .launch = .{ .name = "ModelOpt NVFP4 W4A16 WMMA, DTVB1 64-row slices", .symbol = "tf_nv4_d64", .image = "affine_tiles", .threads = 128 },
        .usage = .{
            .{ .vgprs = 0, .served = false },
            .{ .vgprs = 0, .served = false },
            .{ .vgprs = 0, .served = false },
            .{ .vgprs = 106, .sgprs = 29, .lds = 16384, .private = 0, .bound = 128, .wave = 32 },
        },
    },
    .{
        .launch = .{ .name = "ModelOpt NVFP4 W4A16 WMMA, DTVB1 64-row slices paired", .symbol = "tf_nv4_d64_pair", .image = "affine_tiles", .threads = 128 },
        .usage = .{
            .{ .vgprs = 0, .served = false },
            .{ .vgprs = 0, .served = false },
            .{ .vgprs = 0, .served = false },
            .{ .vgprs = 176, .sgprs = 33, .lds = 32768, .private = 0, .bound = 128, .wave = 32 },
        },
    },
    .{
        .launch = .{ .name = "ModelOpt NVFP4 W4A16 WMMA, DTVB1 128-row slices", .symbol = "tf_nv4_d128", .image = "affine_tiles", .threads = 128 },
        .usage = .{
            .{ .vgprs = 0, .served = false },
            .{ .vgprs = 0, .served = false },
            .{ .vgprs = 0, .served = false },
            .{ .vgprs = 170, .sgprs = 29, .lds = 16384, .private = 0, .bound = 128, .wave = 32 },
        },
    },
    .{
        .launch = .{ .name = "ModelOpt NVFP4 W4A16 WMMA, DTVB1 128-row slices paired", .symbol = "tf_nv4_d128_pair", .image = "affine_tiles", .threads = 128 },
        .usage = .{
            .{ .vgprs = 0, .served = false },
            .{ .vgprs = 0, .served = false },
            .{ .vgprs = 0, .served = false },
            .{ .vgprs = 252, .sgprs = 31, .lds = 32768, .private = 0, .bound = 128, .wave = 32 },
        },
    },
    .{
        .launch = .{ .name = "ModelOpt NVFP4 W4A16 WMMA records repack", .symbol = "tf_nv4_pack", .image = "affine_tiles", .threads = 256 },
        .usage = .{
            .{ .vgprs = 20, .sgprs = 22, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 18, .sgprs = 22, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 17, .sgprs = 22, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 17, .sgprs = 24, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
        },
    },
    .{
        .launch = .{ .name = "embedding gather tf_embed_nvfp4", .symbol = "tf_embed_nvfp4", .image = "ops", .threads = 256 },
        .usage = .{
            .{ .vgprs = 13, .sgprs = 21, .lds = 0, .private = 0, .bound = 1024, .wave = 32 },
            .{ .vgprs = 13, .sgprs = 21, .lds = 0, .private = 0, .bound = 1024, .wave = 32 },
            .{ .vgprs = 13, .sgprs = 21, .lds = 0, .private = 0, .bound = 1024, .wave = 32 },
            .{ .vgprs = 13, .sgprs = 24, .lds = 0, .private = 0, .bound = 1024, .wave = 32 },
        },
    },
    .{
        .launch = .{ .name = "draw topk part tf_topk_part", .symbol = "tf_topk_part", .image = "ops", .threads = 256 },
        .usage = .{
            .{ .vgprs = 70, .sgprs = 65, .lds = 2604, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 70, .sgprs = 65, .lds = 2604, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 70, .sgprs = 65, .lds = 2604, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 70, .sgprs = 64, .lds = 2604, .private = 0, .bound = 256, .wave = 32 },
        },
    },
    .{
        .launch = .{ .name = "draw topk join tf_topk_join", .symbol = "tf_topk_join", .image = "ops", .threads = 256 },
        .usage = .{
            .{ .vgprs = 78, .sgprs = 63, .lds = 2604, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 71, .sgprs = 63, .lds = 2604, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 71, .sgprs = 63, .lds = 2604, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 71, .sgprs = 63, .lds = 2604, .private = 0, .bound = 256, .wave = 32 },
        },
    },
};
