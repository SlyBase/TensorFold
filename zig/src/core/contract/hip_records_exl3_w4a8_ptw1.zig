//! Gate 5's records of opt-in gfx12 W4A8 INT8 256x128 fast dense, fused-HC & prepack kernels (exl3_w4a8_ptw1.hip).
const limits = @import("limits.zig");
const Record = @import("hip_records.zig").Record;

const U = limits.HipUsage;

fn recGfx12(comptime symbol: []const u8, threads: u32, g12: [3]u32) Record {
    var usage: [limits.rdna.len]U = undefined;
    for (&usage, 0..) |*x, i| {
        x.* = if (i == 3)
            .{ .vgprs = g12[0], .sgprs = g12[1], .lds = g12[2], .bound = threads }
        else
            .{ .vgprs = 0, .served = false, .bound = threads };
    }
    return .{
        .launch = .{ .name = "exl3_w4a8_ptw1 " ++ symbol, .symbol = symbol, .image = "exl3_w4a8_ptw1", .threads = threads },
        .usage = usage,
    };
}

pub const records = [_]Record{
    recGfx12("tf_exl3_w4a8_ptw1_dense_k4", 256, .{ 186, 30, 18944 }),
    recGfx12("tf_exl3_w4a8_ptw1_dense_group_k4", 256, .{ 186, 47, 18944 }),
    recGfx12("tf_exl3_w4a8_ptw1_dense_hc_k4", 256, .{ 186, 56, 18944 }),
    recGfx12("tf_exl3_w4a8_ptw1_dense_k6", 256, .{ 185, 30, 19456 }),
    recGfx12("tf_exl3_w4a8_ptw1_dense_group_k6", 256, .{ 185, 47, 19456 }),
    recGfx12("tf_exl3_w4a8_ptw1_dense_hc_k6", 256, .{ 185, 56, 19456 }),
    recGfx12("tf_exl3_w4a8_ptw1_dense_k8", 256, .{ 187, 32, 20992 }),
    recGfx12("tf_exl3_w4a8_ptw1_dense_group_k8", 256, .{ 187, 47, 20992 }),
    recGfx12("tf_exl3_w4a8_ptw1_dense_hc_k8", 256, .{ 188, 56, 20992 }),
    recGfx12("tf_exl3_w4a8_ptw1_dense_k10", 256, .{ 185, 30, 21504 }),
    recGfx12("tf_exl3_w4a8_ptw1_dense_group_k10", 256, .{ 185, 47, 21504 }),
    recGfx12("tf_exl3_w4a8_ptw1_dense_hc_k10", 256, .{ 185, 56, 21504 }),
    recGfx12("tf_exl3_w4a8_ptw1_dense_k12", 256, .{ 185, 32, 23552 }),
    recGfx12("tf_exl3_w4a8_ptw1_dense_group_k12", 256, .{ 185, 47, 23552 }),
    recGfx12("tf_exl3_w4a8_ptw1_dense_hc_k12", 256, .{ 185, 56, 23552 }),
    recGfx12("tf_exl3_w4a8_ptw1_dense_k16", 256, .{ 171, 30, 25600 }),
    recGfx12("tf_exl3_w4a8_ptw1_dense_group_k16", 256, .{ 171, 47, 25600 }),
    recGfx12("tf_exl3_w4a8_ptw1_dense_hc_k16", 256, .{ 185, 56, 25600 }),
    recGfx12("tf_exl3_w4a8_ptw1_dense_pre", 256, .{ 192, 32, 24576 }),
    recGfx12("tf_exl3_w4a8_ptw1_dense_group_pre", 256, .{ 192, 47, 24576 }),
    recGfx12("tf_exl3_w4a8_ptw1_dense_hc_pre", 256, .{ 192, 70, 24576 }),
    recGfx12("tf_exl3_w4a8_prepack_k4", 256, .{ 23, 8, 0 }),
    recGfx12("tf_exl3_w4a8_prepack_k6", 256, .{ 25, 8, 0 }),
    recGfx12("tf_exl3_w4a8_prepack_k8", 256, .{ 15, 8, 0 }),
    recGfx12("tf_exl3_w4a8_prepack_k10", 256, .{ 23, 8, 0 }),
    recGfx12("tf_exl3_w4a8_prepack_k12", 256, .{ 20, 8, 0 }),
    recGfx12("tf_exl3_w4a8_prepack_k16", 256, .{ 21, 8, 0 }),
    recGfx12("tf_exl3_w4a8_ptw1_dense_wide", 512, .{ 189, 29, 65536 }),
    recGfx12("tf_exl3_w4a8_ptw1_dense_group_wide", 512, .{ 189, 39, 65536 }),
    recGfx12("tf_exl3_w4a8_ptw1_dense_hc_wide", 512, .{ 189, 73, 65536 }),
    recGfx12("tf_exl3_w4a8_ptw1_dense_nb128", 256, .{ 192, 26, 24576 }),
    recGfx12("tf_exl3_w4a8_ptw1_dense_group_nb128", 256, .{ 192, 39, 24576 }),
    recGfx12("tf_exl3_w4a8_prepack_nb_group_k4", 256, .{ 24, 46, 1024 }),
    recGfx12("tf_exl3_w4a8_prepack_nb_group_k6", 256, .{ 25, 46, 1536 }),
    recGfx12("tf_exl3_w4a8_prepack_nb_group_k8", 256, .{ 24, 46, 2048 }),
    recGfx12("tf_exl3_w4a8_prepack_nb_group_k10", 256, .{ 25, 46, 2560 }),
    recGfx12("tf_exl3_w4a8_prepack_nb_group_k12", 256, .{ 30, 46, 3072 }),
    recGfx12("tf_exl3_w4a8_prepack_nb_group_k16", 256, .{ 26, 46, 4096 }),
    recGfx12("tf_exl3_f16_dense_group_wide", 512, .{ 181, 30, 65536 }),
    recGfx12("tf_exl3_f16_prepack_nb_group_k4", 256, .{ 22, 46, 512 }),
    recGfx12("tf_exl3_f16_prepack_nb_group_k6", 256, .{ 23, 46, 768 }),
    recGfx12("tf_exl3_f16_prepack_nb_group_k8", 256, .{ 13, 46, 1024 }),
    recGfx12("tf_exl3_f16_prepack_nb_group_k10", 256, .{ 23, 46, 1280 }),
    recGfx12("tf_exl3_f16_prepack_nb_group_k12", 256, .{ 16, 46, 1536 }),
    recGfx12("tf_exl3_f16_prepack_nb_group_k16", 256, .{ 16, 46, 2048 }),
};
