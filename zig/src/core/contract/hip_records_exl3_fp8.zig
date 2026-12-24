//! Gate 5's records of opt-in gfx12 FP8 EXL3 dense prefill kernels (exl3_dense_fp8.hip).
const limits = @import("limits.zig");
const Record = @import("hip_records.zig").Record;

const U = limits.HipUsage;

fn recAll(
    comptime symbol: []const u8,
    threads: u32,
    u: [limits.rdna.len][3]u32,
) Record {
    var usage: [limits.rdna.len]U = undefined;
    for (&usage, u) |*x, v| x.* = .{ .vgprs = v[0], .sgprs = v[1], .lds = v[2], .bound = threads };
    return .{
        .launch = .{ .name = "exl3_dense_fp8 " ++ symbol, .symbol = symbol, .image = "exl3_dense_fp8", .threads = threads },
        .usage = usage,
    };
}

fn recGfx12(comptime symbol: []const u8, threads: u32, g12: [3]u32) Record {
    var usage: [limits.rdna.len]U = undefined;
    for (&usage, 0..) |*x, i| {
        x.* = if (i == 3)
            .{ .vgprs = g12[0], .sgprs = g12[1], .lds = g12[2], .bound = threads }
        else
            .{ .vgprs = 0, .served = false, .bound = threads };
    }
    return .{
        .launch = .{ .name = "exl3_dense_fp8 " ++ symbol, .symbol = symbol, .image = "exl3_dense_fp8", .threads = threads },
        .usage = usage,
    };
}

pub const records = [_]Record{
    recAll("tf_exl3_rot_in_group_fp8", 128, .{ .{ 29, 53, 0 }, .{ 29, 56, 0 }, .{ 29, 56, 0 }, .{ 28, 54, 0 } }),
    recAll("tf_exl3_quant_xh_group_fp8", 256, .{ .{ 24, 16, 0 }, .{ 24, 18, 0 }, .{ 24, 18, 0 }, .{ 21, 16, 0 } }),
    recGfx12("tf_exl3_dense_fp8_k4", 256, .{ 191, 39, 26624 }),
    recGfx12("tf_exl3_dense_group_fp8_k4", 256, .{ 191, 46, 26624 }),
    recGfx12("tf_exl3_dense_fused_fp8_k4", 256, .{ 191, 82, 26624 }),
    recGfx12("tf_exl3_dense_fp8_k6", 256, .{ 191, 39, 27136 }),
    recGfx12("tf_exl3_dense_group_fp8_k6", 256, .{ 191, 46, 27136 }),
    recGfx12("tf_exl3_dense_fused_fp8_k6", 256, .{ 191, 82, 27136 }),
    recGfx12("tf_exl3_dense_fp8_k8", 256, .{ 191, 40, 27648 }),
    recGfx12("tf_exl3_dense_group_fp8_k8", 256, .{ 191, 46, 27648 }),
    recGfx12("tf_exl3_dense_fused_fp8_k8", 256, .{ 191, 82, 27648 }),
    recGfx12("tf_exl3_dense_fp8_k10", 256, .{ 191, 41, 28160 }),
    recGfx12("tf_exl3_dense_group_fp8_k10", 256, .{ 191, 46, 28160 }),
    recGfx12("tf_exl3_dense_fused_fp8_k10", 256, .{ 191, 82, 28160 }),
    recGfx12("tf_exl3_dense_fp8_k12", 256, .{ 191, 42, 28672 }),
    recGfx12("tf_exl3_dense_group_fp8_k12", 256, .{ 191, 46, 28672 }),
    recGfx12("tf_exl3_dense_fused_fp8_k12", 256, .{ 191, 82, 28672 }),
    recGfx12("tf_exl3_dense_fp8_k16", 256, .{ 191, 40, 29696 }),
    recGfx12("tf_exl3_dense_group_fp8_k16", 256, .{ 191, 46, 29696 }),
    recGfx12("tf_exl3_dense_fused_fp8_k16", 256, .{ 191, 82, 29696 }),
};
