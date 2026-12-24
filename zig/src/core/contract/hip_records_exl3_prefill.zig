//! Gate 5's records of EXL3's prefill dense, grouped MoE, and opt-in RDNA4 W4A8 kernels.
const std = @import("std");
const limits = @import("limits.zig");
const Record = @import("hip_records.zig").Record;

const U = limits.HipUsage;

fn rec(
    comptime image: []const u8,
    comptime symbol: []const u8,
    threads: u32,
    dynamic: u32,
    u: [limits.rdna.len][3]u32,
) Record {
    var usage: [limits.rdna.len]U = undefined;
    for (&usage, u) |*x, v| x.* = .{ .vgprs = v[0], .sgprs = v[1], .lds = v[2], .bound = threads };
    return .{
        .launch = .{ .name = image ++ " " ++ symbol, .symbol = symbol, .image = image, .threads = threads, .dynamic = dynamic },
        .usage = usage,
    };
}

fn recGfx12(comptime image: []const u8, comptime symbol: []const u8, threads: u32, v: [3]u32) Record {
    return .{
        .launch = .{ .name = image ++ " " ++ symbol, .symbol = symbol, .image = image, .threads = threads, .dynamic = 0 },
        .usage = .{
            .{ .vgprs = 0, .served = false },
            .{ .vgprs = 0, .served = false },
            .{ .vgprs = 0, .served = false },
            .{ .vgprs = v[0], .sgprs = v[1], .lds = v[2], .bound = threads },
        },
    };
}

pub const records = [_]Record{
    rec("exl3_moe", "tf_exl3_moe_route", 256, 37888, .{ .{ 56, 28, 0 }, .{ 56, 28, 0 }, .{ 54, 30, 0 }, .{ 55, 29, 0 } }),
    rec("exl3_moe", "tf_exl3_moe_rot_in", 128, 0, .{ .{ 31, 32, 0 }, .{ 26, 28, 0 }, .{ 26, 30, 0 }, .{ 26, 29, 0 } }),
    rec("exl3_moe", "tf_exl3_moe_combine", 256, 0, .{ .{ 16, 31, 0 }, .{ 15, 31, 0 }, .{ 15, 31, 0 }, .{ 15, 32, 0 } }),
    rec("exl3_moe", "tf_exl3_moe_gateup_k4", 256, 0, .{ .{ 139, 58, 16896 }, .{ 138, 59, 16896 }, .{ 138, 59, 16896 }, .{ 187, 45, 26624 } }),
    rec("exl3_moe", "tf_exl3_moe_down_k4", 256, 0, .{ .{ 136, 64, 16640 }, .{ 134, 65, 16640 }, .{ 134, 65, 16640 }, .{ 188, 40, 16640 } }),
    rec("exl3_moe", "tf_exl3_moe_gateup_k6", 256, 0, .{ .{ 140, 58, 16896 }, .{ 139, 59, 16896 }, .{ 139, 59, 16896 }, .{ 187, 45, 27648 } }),
    rec("exl3_moe", "tf_exl3_moe_down_k6", 256, 0, .{ .{ 137, 64, 16640 }, .{ 135, 65, 16640 }, .{ 135, 65, 16640 }, .{ 189, 40, 16640 } }),
    rec("exl3_moe", "tf_exl3_moe_gateup_k8", 256, 0, .{ .{ 134, 57, 16896 }, .{ 133, 58, 16896 }, .{ 133, 58, 16896 }, .{ 189, 45, 28672 } }),
    rec("exl3_moe", "tf_exl3_moe_down_k8", 256, 0, .{ .{ 131, 63, 16640 }, .{ 129, 64, 16640 }, .{ 129, 64, 16640 }, .{ 187, 42, 28672 } }),
    rec("exl3_moe", "tf_exl3_moe_gateup_k10", 256, 0, .{ .{ 140, 58, 17408 }, .{ 139, 59, 17408 }, .{ 139, 59, 17408 }, .{ 187, 45, 29696 } }),
    rec("exl3_moe", "tf_exl3_moe_down_k10", 256, 0, .{ .{ 137, 64, 16640 }, .{ 135, 65, 16640 }, .{ 135, 65, 16640 }, .{ 189, 40, 17408 } }),
    rec("exl3_moe", "tf_exl3_moe_gateup_k12", 256, 0, .{ .{ 137, 58, 18432 }, .{ 136, 59, 18432 }, .{ 136, 59, 18432 }, .{ 184, 45, 30720 } }),
    rec("exl3_moe", "tf_exl3_moe_down_k12", 256, 0, .{ .{ 134, 64, 16640 }, .{ 132, 65, 16640 }, .{ 132, 65, 16640 }, .{ 187, 40, 18432 } }),
    rec("exl3_moe", "tf_exl3_moe_gateup_k16", 256, 0, .{ .{ 137, 58, 20480 }, .{ 136, 59, 20480 }, .{ 136, 59, 20480 }, .{ 185, 45, 32768 } }),
    rec("exl3_moe", "tf_exl3_moe_down_k16", 256, 0, .{ .{ 134, 64, 16640 }, .{ 132, 65, 16640 }, .{ 132, 65, 16640 }, .{ 187, 40, 20480 } }),
    rec("exl3_dense", "tf_exl3_rot_in_group", 128, 0, .{ .{ 24, 13, 0 }, .{ 20, 18, 0 }, .{ 20, 15, 0 }, .{ 20, 15, 0 } }),
    rec("exl3_dense", "tf_exl3_dense_k4", 256, 0, .{ .{ 124, 44, 16896 }, .{ 122, 46, 16896 }, .{ 122, 46, 16896 }, .{ 192, 32, 25088 } }),
    rec("exl3_dense", "tf_exl3_dense_group_k4", 256, 0, .{ .{ 124, 44, 16896 }, .{ 122, 46, 16896 }, .{ 122, 46, 16896 }, .{ 192, 42, 25088 } }),
    rec("exl3_dense", "tf_exl3_dense_gateup_k4", 256, 0, .{ .{ 139, 58, 16896 }, .{ 138, 60, 16896 }, .{ 138, 60, 16896 }, .{ 187, 38, 26624 } }),
    rec("exl3_dense", "tf_exl3_dense_k6", 256, 0, .{ .{ 125, 44, 16896 }, .{ 123, 46, 16896 }, .{ 123, 46, 16896 }, .{ 192, 32, 25344 } }),
    rec("exl3_dense", "tf_exl3_dense_group_k6", 256, 0, .{ .{ 125, 44, 16896 }, .{ 123, 46, 16896 }, .{ 123, 46, 16896 }, .{ 192, 42, 25344 } }),
    rec("exl3_dense", "tf_exl3_dense_gateup_k6", 256, 0, .{ .{ 140, 58, 16896 }, .{ 139, 60, 16896 }, .{ 139, 60, 16896 }, .{ 187, 39, 27648 } }),
    rec("exl3_dense", "tf_exl3_dense_k8", 256, 0, .{ .{ 119, 44, 16896 }, .{ 117, 46, 16896 }, .{ 117, 46, 16896 }, .{ 190, 32, 25600 } }),
    rec("exl3_dense", "tf_exl3_dense_group_k8", 256, 0, .{ .{ 119, 44, 16896 }, .{ 117, 46, 16896 }, .{ 117, 46, 16896 }, .{ 190, 42, 25600 } }),
    rec("exl3_dense", "tf_exl3_dense_gateup_k8", 256, 0, .{ .{ 134, 58, 16896 }, .{ 133, 58, 16896 }, .{ 133, 58, 16896 }, .{ 181, 39, 28672 } }),
    rec("exl3_dense", "tf_exl3_dense_k10", 256, 0, .{ .{ 125, 44, 16896 }, .{ 123, 46, 16896 }, .{ 123, 46, 16896 }, .{ 191, 33, 25856 } }),
    rec("exl3_dense", "tf_exl3_dense_group_k10", 256, 0, .{ .{ 125, 44, 16896 }, .{ 123, 46, 16896 }, .{ 123, 46, 16896 }, .{ 191, 42, 25856 } }),
    rec("exl3_dense", "tf_exl3_dense_gateup_k10", 256, 0, .{ .{ 140, 58, 17408 }, .{ 139, 60, 17408 }, .{ 139, 60, 17408 }, .{ 187, 39, 29696 } }),
    rec("exl3_dense", "tf_exl3_dense_k12", 256, 0, .{ .{ 122, 44, 16896 }, .{ 120, 46, 16896 }, .{ 120, 46, 16896 }, .{ 192, 33, 26112 } }),
    rec("exl3_dense", "tf_exl3_dense_group_k12", 256, 0, .{ .{ 122, 44, 16896 }, .{ 120, 46, 16896 }, .{ 120, 46, 16896 }, .{ 192, 42, 26112 } }),
    rec("exl3_dense", "tf_exl3_dense_gateup_k12", 256, 0, .{ .{ 137, 58, 18432 }, .{ 136, 60, 18432 }, .{ 136, 60, 18432 }, .{ 184, 39, 30720 } }),
    rec("exl3_dense", "tf_exl3_dense_k16", 256, 0, .{ .{ 122, 44, 16896 }, .{ 120, 46, 16896 }, .{ 120, 46, 16896 }, .{ 192, 32, 26624 } }),
    rec("exl3_dense", "tf_exl3_dense_group_k16", 256, 0, .{ .{ 122, 44, 16896 }, .{ 120, 46, 16896 }, .{ 120, 46, 16896 }, .{ 192, 42, 26624 } }),
    rec("exl3_dense", "tf_exl3_dense_gateup_k16", 256, 0, .{ .{ 137, 58, 20480 }, .{ 136, 60, 20480 }, .{ 136, 60, 20480 }, .{ 185, 39, 32768 } }),
    rec("exl3_w4a8", "tf_exl3_w4a8_route_hist", 256, 2048, .{ .{ 7, 12, 0 }, .{ 7, 18, 0 }, .{ 7, 14, 0 }, .{ 7, 12, 0 } }),
    rec("exl3_w4a8", "tf_exl3_w4a8_route_scan", 256, 6144, .{ .{ 40, 40, 64 }, .{ 35, 41, 64 }, .{ 35, 41, 64 }, .{ 35, 41, 64 } }),
    rec("exl3_w4a8", "tf_exl3_w4a8_route_scatter", 256, 4096, .{ .{ 10, 20, 0 }, .{ 10, 20, 0 }, .{ 10, 20, 0 }, .{ 10, 20, 0 } }),
    rec("exl3_w4a8", "tf_exl3_w4a8_rot_in_group", 256, 0, .{ .{ 64, 42, 128 }, .{ 64, 44, 128 }, .{ 64, 44, 128 }, .{ 64, 44, 128 } }),
    rec("exl3_w4a8", "tf_exl3_w4a8_moe_rot_in", 256, 0, .{ .{ 140, 60, 8320 }, .{ 130, 62, 8320 }, .{ 129, 62, 8320 }, .{ 162, 64, 8320 } }),
    rec("exl3_w4a8", "tf_exl3_w4a8_moe_rot_in_tok", 64, 0, .{ .{ 102, 58, 64 }, .{ 92, 58, 64 }, .{ 92, 58, 64 }, .{ 92, 58, 64 } }),
    rec("exl3_w4a8", "tf_exl3_w4a8_quant_rows", 256, 0, .{ .{ 41, 13, 0 }, .{ 36, 18, 0 }, .{ 36, 15, 0 }, .{ 36, 15, 0 } }),
    rec("exl3_w4a8", "tf_exl3_w4a8_silu_rot_in", 256, 0, .{ .{ 58, 26, 0 }, .{ 53, 28, 0 }, .{ 53, 28, 0 }, .{ 53, 28, 0 } }),
    rec("exl3_w4a8", "tf_exl3_w4a8_moe_silu_rot_in", 256, 0, .{ .{ 56, 32, 1024 }, .{ 49, 32, 1024 }, .{ 49, 32, 1024 }, .{ 47, 32, 1024 } }),
    recGfx12("exl3_w4a8", "tf_exl3_w4a8_dense_k4", 256, .{ 192, 34, 18944 }),
    recGfx12("exl3_w4a8", "tf_exl3_w4a8_dense_group_k4", 256, .{ 192, 50, 18944 }),
    recGfx12("exl3_w4a8", "tf_exl3_w4a8_moe_gateup_k4", 512, .{ 198, 57, 36864 }),
    recGfx12("exl3_w4a8", "tf_exl3_w4a8_moe_gateup_split_k4", 256, .{ 193, 50, 18436 }),
    recGfx12("exl3_w4a8", "tf_exl3_w4a8_moe_down_k4", 256, .{ 193, 42, 19456 }),
    recGfx12("exl3_w4a8", "tf_exl3_w4a8_dense_k6", 256, .{ 193, 34, 19456 }),
    recGfx12("exl3_w4a8", "tf_exl3_w4a8_dense_group_k6", 256, .{ 193, 50, 19456 }),
    recGfx12("exl3_w4a8", "tf_exl3_w4a8_moe_gateup_k6", 512, .{ 199, 55, 38912 }),
    recGfx12("exl3_w4a8", "tf_exl3_w4a8_moe_gateup_split_k6", 256, .{ 190, 50, 19456 }),
    recGfx12("exl3_w4a8", "tf_exl3_w4a8_moe_down_k6", 256, .{ 190, 42, 19456 }),
    recGfx12("exl3_w4a8", "tf_exl3_w4a8_dense_k8", 256, .{ 178, 34, 20480 }),
    recGfx12("exl3_w4a8", "tf_exl3_w4a8_dense_group_k8", 256, .{ 178, 50, 20480 }),
    recGfx12("exl3_w4a8", "tf_exl3_w4a8_moe_gateup_k8", 512, .{ 188, 55, 40960 }),
    recGfx12("exl3_w4a8", "tf_exl3_w4a8_moe_gateup_split_k8", 256, .{ 189, 50, 20992 }),
    recGfx12("exl3_w4a8", "tf_exl3_w4a8_moe_down_k8", 256, .{ 189, 42, 20992 }),
    recGfx12("exl3_w4a8", "tf_exl3_w4a8_dense_k10", 256, .{ 193, 34, 21504 }),
    recGfx12("exl3_w4a8", "tf_exl3_w4a8_dense_group_k10", 256, .{ 193, 50, 21504 }),
    recGfx12("exl3_w4a8", "tf_exl3_w4a8_moe_gateup_k10", 512, .{ 201, 55, 43008 }),
    recGfx12("exl3_w4a8", "tf_exl3_w4a8_moe_gateup_split_k10", 256, .{ 197, 50, 21504 }),
    recGfx12("exl3_w4a8", "tf_exl3_w4a8_moe_down_k10", 256, .{ 189, 48, 22528 }),
    recGfx12("exl3_w4a8", "tf_exl3_w4a8_dense_k12", 256, .{ 180, 32, 22528 }),
    recGfx12("exl3_w4a8", "tf_exl3_w4a8_dense_group_k12", 256, .{ 180, 50, 22528 }),
    recGfx12("exl3_w4a8", "tf_exl3_w4a8_moe_gateup_k12", 512, .{ 199, 53, 45056 }),
    recGfx12("exl3_w4a8", "tf_exl3_w4a8_moe_gateup_split_k12", 256, .{ 193, 50, 22528 }),
    recGfx12("exl3_w4a8", "tf_exl3_w4a8_moe_down_k12", 256, .{ 193, 42, 22528 }),
    recGfx12("exl3_w4a8", "tf_exl3_w4a8_dense_k16", 256, .{ 187, 32, 24576 }),
    recGfx12("exl3_w4a8", "tf_exl3_w4a8_dense_group_k16", 256, .{ 187, 50, 24576 }),
    recGfx12("exl3_w4a8", "tf_exl3_w4a8_moe_gateup_k16", 512, .{ 200, 55, 49152 }),
    recGfx12("exl3_w4a8", "tf_exl3_w4a8_moe_gateup_split_k16", 256, .{ 192, 48, 24576 }),
    recGfx12("exl3_w4a8", "tf_exl3_w4a8_moe_down_k16", 256, .{ 192, 40, 24576 }),
    recGfx12("exl3_w4a8", "tf_exl3_w4a8_moe_down_acc_k8", 256, .{ 189, 54, 20992 }),
    recGfx12("exl3_w4a8", "tf_exl3_w4a8_moe_down_acc_k10", 256, .{ 189, 60, 22528 }),
    rec("exl3_w4a8", "tf_exl3_w4a8_moe_combine_hc_i32", 128, 0, .{ .{ 61, 34, 0 }, .{ 63, 34, 0 }, .{ 63, 34, 0 }, .{ 63, 38, 0 } }),
};
