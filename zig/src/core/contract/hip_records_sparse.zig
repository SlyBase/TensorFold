//! Gate 5's records of Flash Next's indexer block scores and sparse attention on HIP.
const std = @import("std");
const hip_records = @import("hip_records.zig");
const limits = @import("limits.zig");
const Record = hip_records.Record;

/// A gfx1201-only WMMA prefill kernel in `flashnext` (unserved on RDNA2/RDNA3; 0 spills on gfx1201).
fn wmma12(comptime symbol: []const u8, comptime threads: u32, comptime vgprs: u32, comptime sgprs: u32, comptime lds: u32) Record {
    const unserved: limits.HipUsage = .{ .vgprs = 0, .served = false };
    return .{
        .launch = .{ .name = "flashnext " ++ symbol, .symbol = symbol, .image = "flashnext", .threads = threads },
        .usage = .{
            unserved,
            unserved,
            unserved,
            .{ .vgprs = vgprs, .sgprs = sgprs, .lds = lds, .private = 0, .bound = threads, .wave = 32 },
        },
    };
}

/// Flash Next's lanes sparse attention, 12 query heads a kv head, one cache kind (`early` VGPRs: gfx1030, gfx1100).
fn sparseLanes(comptime kind: []const u8, comptime early: u32, comptime late: u32) Record {
    const symbol = "tf_fn_sparse_lanes12_" ++ kind;
    return .{
        .launch = .{ .name = "flashnext " ++ symbol, .symbol = symbol, .image = "flashnext", .threads = 256 },
        .usage = .{
            .{ .vgprs = early, .sgprs = 55, .lds = 31264, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = early, .sgprs = 55, .lds = 31264, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = late, .sgprs = 57, .lds = 31264, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = late, .sgprs = 59, .lds = 31264, .private = 0, .bound = 256, .wave = 32 },
        },
    };
}

pub const records = [_]Record{
    .{
        .launch = .{
            .name = "flashnext tf_fn_idx_scores",
            .symbol = "tf_fn_idx_scores",
            .image = "flashnext",
            .threads = 256,
        },
        .usage = .{
            .{ .vgprs = 24, .sgprs = 39, .lds = 16384, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 24, .sgprs = 39, .lds = 16384, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 24, .sgprs = 39, .lds = 16384, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 23, .sgprs = 40, .lds = 16384, .private = 0, .bound = 256, .wave = 32 },
        },
    },
    sparseLanes("f16", 74, 72),
    sparseLanes("bf16", 84, 83),
    wmma12("tf_fn_idx_prefill_wmma12_f16", 256, 157, 50, 32528),
    wmma12("tf_fn_idx_prefill_wmma12_bf16", 256, 157, 50, 32528),
    wmma12("tf_fn_idx_keys_wmma12_f16", 256, 145, 23, 16384),
    wmma12("tf_fn_idx_keys_wmma12_bf16", 256, 145, 23, 16384),
    wmma12("tf_fn_idx_keys_select_f16", 128, 120, 59, 16384),
    wmma12("tf_fn_idx_keys_select_bf16", 128, 120, 59, 16384),
    wmma12("tf_fn_qk_rope_q16_f16", 256, 53, 23, 0),
    wmma12("tf_fn_qk_rope_q16_bf16", 256, 58, 23, 0),
    wmma12("tf_fn_pack_q16_f16", 256, 12, 8, 0),
    wmma12("tf_fn_pack_q16_bf16", 256, 18, 8, 0),
    wmma12("tf_fn_dense_attn_wmma12_f16", 256, 232, 41, 32768),
    wmma12("tf_fn_dense_attn_wmma12_bf16", 256, 237, 38, 32768),
    wmma12("tf_fn_cluster_rows", 256, 17, 22, 16384),
    wmma12("tf_fn_build_union8", 256, 68, 64, 28720),
    wmma12("tf_fn_sparse_union8_wmma12_f16", 128, 240, 62, 16384),
    wmma12("tf_fn_sparse_union8_wmma12_bf16", 128, 238, 62, 16384),
    wmma12("tf_fn_quant_q_fp8_f16", 256, 20, 12, 0),
    wmma12("tf_fn_quant_q_fp8_bf16", 256, 20, 12, 0),
    wmma12("tf_fn_quant_kv_fp8_f16", 256, 18, 18, 0),
    wmma12("tf_fn_quant_kv_fp8_bf16", 256, 18, 18, 0),
    wmma12("tf_fn_sparse_union8_wmma12_fp8_f16", 128, 240, 65, 17024),
    wmma12("tf_fn_sparse_union8_wmma12_fp8_bf16", 128, 238, 65, 17024),
    wmma12("tf_fn_sparse_pair_wmma12_f16", 128, 239, 48, 0),
    wmma12("tf_fn_sparse_pair_wmma12_bf16", 128, 252, 48, 0),
    wmma12("tf_fn_sparse_attn_wmma12_f16", 128, 249, 42, 12544),
    wmma12("tf_fn_sparse_attn_wmma12_bf16", 128, 249, 42, 12544),
    wmma12("tf_fn_sparse_attn_wmma12_dual_bf16", 128, 249, 42, 12544),
    wmma12("tf_fn_sparse_vreg1_f16", 32, 256, 48, 0),
    wmma12("tf_fn_sparse_vreg1_bf16", 32, 256, 48, 0),
    wmma12("tf_fn_sparse_vreg1_gate_f16", 256, 209, 56, 33284),
    wmma12("tf_fn_sparse_vreg1_gate_bf16", 256, 201, 56, 33284),
    wmma12("tf_fn_sparse_vreg1_gate_batch_f16", 256, 209, 55, 33284),
    wmma12("tf_fn_sparse_vreg1_gate_batch_bf16", 256, 201, 55, 33284),
    .{
        .launch = .{ .name = "flashnext tf_fn_sparse_merge_vec", .symbol = "tf_fn_sparse_merge_vec", .image = "flashnext", .threads = 32 },
        .usage = .{
            .{ .vgprs = 49, .sgprs = 42, .lds = 0, .private = 0, .bound = 32, .wave = 32 },
            .{ .vgprs = 49, .sgprs = 42, .lds = 0, .private = 0, .bound = 32, .wave = 32 },
            .{ .vgprs = 49, .sgprs = 45, .lds = 0, .private = 0, .bound = 32, .wave = 32 },
            .{ .vgprs = 48, .sgprs = 45, .lds = 0, .private = 0, .bound = 32, .wave = 32 },
        },
    },
    .{
        .launch = .{ .name = "flashnext tf_fn_sparse_prep_batch", .symbol = "tf_fn_sparse_prep_batch", .image = "flashnext", .threads = 32 },
        .usage = .{
            .{ .vgprs = 44, .sgprs = 76, .lds = 0, .private = 0, .bound = 32, .wave = 32 },
            .{ .vgprs = 44, .sgprs = 76, .lds = 0, .private = 0, .bound = 32, .wave = 32 },
            .{ .vgprs = 43, .sgprs = 76, .lds = 0, .private = 0, .bound = 32, .wave = 32 },
            .{ .vgprs = 43, .sgprs = 78, .lds = 0, .private = 0, .bound = 32, .wave = 32 },
        },
    },
    .{
        .launch = .{ .name = "flashnext tf_fn_idx_scores_batch_bf16_128_h4", .symbol = "tf_fn_idx_scores_batch_bf16_128_h4", .image = "flashnext", .threads = 64 },
        .usage = .{
            .{ .vgprs = 43, .sgprs = 20, .lds = 0, .private = 0, .bound = 64, .wave = 32 },
            .{ .vgprs = 43, .sgprs = 18, .lds = 0, .private = 0, .bound = 64, .wave = 32 },
            .{ .vgprs = 43, .sgprs = 18, .lds = 0, .private = 0, .bound = 64, .wave = 32 },
            .{ .vgprs = 43, .sgprs = 16, .lds = 0, .private = 0, .bound = 64, .wave = 32 },
        },
    },
    .{
        .launch = .{ .name = "flashnext tf_fn_ple_conv_batch_bf16", .symbol = "tf_fn_ple_conv_batch_bf16", .image = "flashnext", .threads = 256 },
        .usage = .{
            .{ .vgprs = 57, .sgprs = 28, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 57, .sgprs = 26, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 57, .sgprs = 26, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 57, .sgprs = 26, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
        },
    },
    .{
        .launch = .{ .name = "flashnext tf_fn_sparse_prep_at", .symbol = "tf_fn_sparse_prep_at", .image = "flashnext", .threads = 32 },
        .usage = .{
            .{ .vgprs = 49, .sgprs = 72, .lds = 0, .private = 0, .bound = 32, .wave = 32 },
            .{ .vgprs = 54, .sgprs = 72, .lds = 0, .private = 0, .bound = 32, .wave = 32 },
            .{ .vgprs = 46, .sgprs = 73, .lds = 0, .private = 0, .bound = 32, .wave = 32 },
            .{ .vgprs = 46, .sgprs = 73, .lds = 0, .private = 0, .bound = 32, .wave = 32 },
        },
    },
    .{
        .launch = .{ .name = "flashnext tf_fn_hc_norm_bf16", .symbol = "tf_fn_hc_norm_bf16", .image = "flashnext", .threads = 256 },
        .usage = .{
            .{ .vgprs = 38, .sgprs = 30, .lds = 32, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 38, .sgprs = 32, .lds = 32, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 38, .sgprs = 30, .lds = 32, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 38, .sgprs = 38, .lds = 32, .private = 0, .bound = 256, .wave = 32 },
        },
    },
    .{
        .launch = .{ .name = "flashnext tf_fn_qk_mrope", .symbol = "tf_fn_qk_mrope", .image = "flashnext", .threads = 256 },
        .usage = .{
            .{ .vgprs = 30, .sgprs = 31, .lds = 16384, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 34, .sgprs = 31, .lds = 16384, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 28, .sgprs = 31, .lds = 16384, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 28, .sgprs = 32, .lds = 16384, .private = 0, .bound = 256, .wave = 32 },
        },
    },
    .{
        .launch = .{ .name = "flashnext tf_fn_idx_pool_mrope", .symbol = "tf_fn_idx_pool_mrope", .image = "flashnext", .threads = 256 },
        .usage = .{
            .{ .vgprs = 17, .sgprs = 30, .lds = 1056, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 25, .sgprs = 30, .lds = 1056, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 17, .sgprs = 30, .lds = 1056, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 17, .sgprs = 30, .lds = 1056, .private = 0, .bound = 256, .wave = 32 },
        },
    },
    .{
        .launch = .{ .name = "flashnext tf_fn_ple_conv_bf16", .symbol = "tf_fn_ple_conv_bf16", .image = "flashnext", .threads = 256 },
        .usage = .{
            .{ .vgprs = 51, .sgprs = 36, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 51, .sgprs = 36, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 51, .sgprs = 36, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 53, .sgprs = 40, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
        },
    },
    .{
        .launch = .{ .name = "flashnext tf_fn_ple_gate", .symbol = "tf_fn_ple_gate", .image = "flashnext", .threads = 256 },
        .usage = .{
            .{ .vgprs = 79, .sgprs = 56, .lds = 64, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 86, .sgprs = 55, .lds = 64, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 86, .sgprs = 57, .lds = 64, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 85, .sgprs = 64, .lds = 64, .private = 0, .bound = 256, .wave = 32 },
        },
    },
    .{
        .launch = .{ .name = "flashnext tf_fn_rms_wide", .symbol = "tf_fn_rms_wide", .image = "flashnext", .threads = 256 },
        .usage = .{
            .{ .vgprs = 41, .sgprs = 21, .lds = 32, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 41, .sgprs = 21, .lds = 32, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 41, .sgprs = 21, .lds = 32, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 41, .sgprs = 22, .lds = 32, .private = 0, .bound = 256, .wave = 32 },
        },
    },
    .{
        .launch = .{ .name = "flashnext tf_fn_rms_wide_planar", .symbol = "tf_fn_rms_wide_planar", .image = "flashnext", .threads = 256 },
        .usage = .{
            .{ .vgprs = 39, .sgprs = 27, .lds = 32, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 39, .sgprs = 27, .lds = 32, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 38, .sgprs = 28, .lds = 32, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 38, .sgprs = 30, .lds = 32, .private = 0, .bound = 256, .wave = 32 },
        },
    },
    .{
        .launch = .{ .name = "flashnext tf_fn_sparse_prep_idx_sel_bf16", .symbol = "tf_fn_sparse_prep_idx_sel_bf16", .image = "flashnext", .threads = 256 },
        .usage = .{
            .{ .vgprs = 59, .sgprs = 65, .lds = 12348, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 67, .sgprs = 65, .lds = 12348, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 58, .sgprs = 65, .lds = 12348, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 58, .sgprs = 61, .lds = 12348, .private = 0, .bound = 256, .wave = 32 },
        },
    },
};

test "tf_fn_idx_scores carries its LDS-staged Gate 5 record and fits every served RDNA chip" {
    var found: ?Record = null;
    for (hip_records.records) |r| if (std.mem.eql(u8, r.launch.symbol, "tf_fn_idx_scores")) {
        found = r;
    };
    const rec = found orelse return error.MissingRecord;
    try std.testing.expectEqual(@as(u32, 16384), rec.usage[0].lds);
    try std.testing.expectEqual(@as(usize, 0), try hip_records.check(std.testing.allocator, &.{rec}, true));
}
