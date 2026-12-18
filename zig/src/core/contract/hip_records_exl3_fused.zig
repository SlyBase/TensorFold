//! Gate 5's records of EXL3 fused HC and prologue/epilogue kernels (exl3_hc_fused.hip, exl3_dense_fused.hip).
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

fn recGfx12(comptime image: []const u8, comptime symbol: []const u8, threads: u32, g12: [3]u32) Record {
    var usage: [limits.rdna.len]U = undefined;
    for (&usage, 0..) |*x, i| {
        x.* = if (i == 3)
            .{ .vgprs = g12[0], .sgprs = g12[1], .lds = g12[2], .bound = threads }
        else
            .{ .vgprs = 0, .served = false, .bound = threads };
    }
    return .{
        .launch = .{ .name = image ++ " " ++ symbol, .symbol = symbol, .image = image, .threads = threads },
        .usage = usage,
    };
}

pub const records = [_]Record{
    recGfx12("exl3_hc", "tf_exl3_router_select", 256, .{ 175, 48, 18432 }),
    recGfx12("exl3_hc", "tf_exl3_router_select_bf16", 256, .{ 183, 48, 20480 }),
    recGfx12("exl3_hc", "tf_exl3_router_logits_bf16", 32, .{ 96, 48, 0 }),
    recGfx12("exl3_hc", "tf_exl3_router_select_from_logits", 256, .{ 96, 48, 0 }),
    rec("exl3_hc", "tf_exl3_gnorm_rot_in", 128, 0, .{ .{ 28, 18, 2048 }, .{ 23, 22, 2048 }, .{ 23, 18, 2048 }, .{ 23, 17, 2048 } }),
    recGfx12("exl3_hc", "tf_exl3_gnorm_rot_in_fp8", 128, .{ 28, 20, 2048 }),
    rec("exl3_hc", "tf_exl3_attn_gate_rot_in", 128, 0, .{ .{ 19, 17, 0 }, .{ 19, 18, 0 }, .{ 19, 17, 0 }, .{ 19, 18, 0 } }),
    recGfx12("exl3_hc", "tf_exl3_attn_gate_rot_in_fp8", 128, .{ 20, 24, 0 }),
    rec("exl3_hc", "tf_exl3_rms_rot_in_group", 256, 0, .{ .{ 24, 38, 32772 }, .{ 17, 40, 32772 }, .{ 17, 40, 32772 }, .{ 17, 40, 32772 } }),
    rec("exl3_hc", "tf_exl3_moe_combine_hc", 128, 0, .{ .{ 21, 43, 0 }, .{ 20, 43, 0 }, .{ 20, 43, 0 }, .{ 20, 42, 0 } }),
    rec("exl3_hc", "tf_exl3_hc_branch_sq", 128, 0, .{ .{ 29, 28, 0 }, .{ 28, 28, 0 }, .{ 28, 26, 0 }, .{ 28, 24, 0 } }),
    rec("exl3_hc", "tf_exl3_plain_wmma", 128, 0, .{ .{ 77, 30, 20480 }, .{ 77, 30, 20480 }, .{ 77, 30, 20480 }, .{ 95, 30, 20480 } }),
    recGfx12("exl3_hc", "tf_exl3_plain_w12_128", 256, .{ 146, 34, 32768 }),
    recGfx12("exl3_hc", "tf_exl3_plain_w12_64", 128, .{ 164, 34, 16384 }),
    rec("exl3_hc", "tf_exl3_hc_down_gates_f16", 256, 0, .{ .{ 165, 50, 26240 }, .{ 165, 50, 26240 }, .{ 164, 50, 26240 }, .{ 182, 52, 26240 } }),
    rec("exl3_hc", "tf_exl3_hc_down_gates_bf16", 256, 0, .{ .{ 165, 50, 26240 }, .{ 165, 50, 26240 }, .{ 164, 50, 26240 }, .{ 182, 52, 26240 } }),
    rec("exl3_hc", "tf_exl3_hc_down_gates_n128_f16", 256, 0, .{ .{ 119, 50, 32000 }, .{ 119, 50, 32000 }, .{ 118, 52, 32000 }, .{ 126, 52, 32000 } }),
    rec("exl3_hc", "tf_exl3_hc_down_gates_n128_bf16", 256, 0, .{ .{ 119, 50, 32000 }, .{ 119, 50, 32000 }, .{ 118, 52, 32000 }, .{ 126, 52, 32000 } }),
    rec("exl3_hc", "tf_exl3_hc_down_gates_w12_f16", 256, 0, .{ .{ 119, 50, 32000 }, .{ 119, 50, 32000 }, .{ 118, 52, 32000 }, .{ 184, 48, 24576 } }),
    rec("exl3_hc", "tf_exl3_hc_down_gates_w12_bf16", 256, 0, .{ .{ 119, 50, 32000 }, .{ 119, 50, 32000 }, .{ 118, 52, 32000 }, .{ 184, 48, 24576 } }),
    recGfx12("exl3_hc", "tf_exl3_hc_down_gates_w12f_f16", 128, .{ 114, 48, 32768 }),
    recGfx12("exl3_hc", "tf_exl3_hc_down_gates_w12f_bf16", 128, .{ 106, 48, 32768 }),
    rec("exl3_hc", "tf_exl3_hc_up_mix_rot_f16", 256, 0, .{ .{ 158, 86, 30720 }, .{ 159, 86, 30720 }, .{ 159, 86, 30720 }, .{ 176, 85, 30720 } }),
    rec("exl3_hc", "tf_exl3_hc_up_mix_rot_bf16", 256, 0, .{ .{ 159, 86, 30720 }, .{ 159, 86, 30720 }, .{ 159, 86, 30720 }, .{ 176, 85, 30720 } }),
    rec("exl3_hc", "tf_exl3_hc_up_mix_rot_w12_f16", 256, 0, .{ .{ 158, 86, 30720 }, .{ 159, 86, 30720 }, .{ 159, 86, 30720 }, .{ 165, 57, 26624 } }),
    rec("exl3_hc", "tf_exl3_hc_up_mix_rot_w12_bf16", 256, 0, .{ .{ 159, 86, 30720 }, .{ 159, 86, 30720 }, .{ 159, 86, 30720 }, .{ 165, 57, 26624 } }),
    recGfx12("exl3_hc", "tf_exl3_hc_up_mix_rot_fp8_f16", 256, .{ 176, 79, 30720 }),
    recGfx12("exl3_hc", "tf_exl3_hc_up_mix_rot_fp8_bf16", 256, .{ 176, 79, 30720 }),
    recGfx12("exl3_hc", "tf_exl3_hc_up_mix_rot_w12_fp8_f16", 256, .{ 165, 67, 26624 }),
    recGfx12("exl3_hc", "tf_exl3_hc_up_mix_rot_w12_fp8_bf16", 256, .{ 165, 67, 26624 }),
    recGfx12("exl3_hc", "tf_exl3_hc_down_gates_w12p_f16", 256, .{ 191, 51, 24576 }),
    recGfx12("exl3_hc", "tf_exl3_hc_up_mix_rot_w12p_f16", 256, .{ 184, 57, 26624 }),
    recGfx12("exl3_hc", "tf_exl3_hc_up_mix_rot_w12p_fp8_f16", 256, .{ 184, 66, 26624 }),
    rec("exl3_hc", "tf_exl3_hc_embed_sq", 128, 0, .{ .{ 12, 22, 0 }, .{ 12, 18, 0 }, .{ 12, 20, 0 }, .{ 12, 22, 0 } }),
    rec("exl3_dense_fused", "tf_exl3_dense_fused_k4", 256, 0, .{ .{ 124, 86, 16896 }, .{ 123, 87, 16896 }, .{ 123, 87, 16896 }, .{ 192, 80, 25088 } }),
    rec("exl3_dense_fused", "tf_exl3_dense_fused_k6", 256, 0, .{ .{ 125, 86, 16896 }, .{ 124, 87, 16896 }, .{ 124, 87, 16896 }, .{ 192, 80, 25344 } }),
    rec("exl3_dense_fused", "tf_exl3_dense_fused_k8", 256, 0, .{ .{ 119, 86, 16896 }, .{ 118, 87, 16896 }, .{ 118, 87, 16896 }, .{ 190, 80, 25600 } }),
    rec("exl3_dense_fused", "tf_exl3_dense_fused_k10", 256, 0, .{ .{ 125, 86, 16896 }, .{ 124, 87, 16896 }, .{ 124, 87, 16896 }, .{ 191, 80, 25856 } }),
    rec("exl3_dense_fused", "tf_exl3_dense_fused_k12", 256, 0, .{ .{ 122, 86, 16896 }, .{ 121, 87, 16896 }, .{ 121, 87, 16896 }, .{ 192, 80, 26112 } }),
    rec("exl3_dense_fused", "tf_exl3_dense_fused_k16", 256, 0, .{ .{ 122, 86, 16896 }, .{ 120, 87, 16896 }, .{ 120, 87, 16896 }, .{ 192, 80, 26624 } }),
    recGfx12("exl3_dense_fused", "tf_exl3_dense_fused_wide", 512, .{ 181, 92, 65536 }),
};
