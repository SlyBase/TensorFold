//! Gate 5's records of the one-pass multi-row EXL3 decode projections (exl3_rows.hip, gfx12 WMMA only).
const limits = @import("limits.zig");
const Record = @import("hip_records.zig").Record;

const U = limits.HipUsage;

/// A gfx12-only exl3_rows.hip launch: (VGPRs, SGPRs, LDS bytes) on gfx1201.
fn gfx12(comptime symbol: []const u8, u: [3]u32) Record {
    const off: U = .{ .vgprs = 0, .served = false };
    const on: U = .{ .vgprs = u[0], .sgprs = u[1], .lds = u[2], .private = 0, .bound = 256, .wave = 32 };
    return .{ .launch = .{ .name = "exl3_rows " ++ symbol, .symbol = symbol, .image = "exl3_rows", .threads = 256 }, .usage = .{ off, off, off, on } };
}

pub const records = [_]Record{
    gfx12("tf_exl3_mm_rows_k12_w4_t1", .{ 139, 44, 37124 }),
    gfx12("tf_exl3_mm_rows_k12_w4_t2", .{ 166, 44, 37380 }),
    gfx12("tf_exl3_mm_rows_k12_w4_t4", .{ 216, 44, 37892 }),
    gfx12("tf_exl3_mm_rows_k12_w4_t8", .{ 244, 44, 38916 }),
    gfx12("tf_exl3_mm_rows_k16_w4_t1", .{ 139, 48, 37124 }),
    gfx12("tf_exl3_mm_rows_k16_w4_t2", .{ 165, 48, 37380 }),
    gfx12("tf_exl3_mm_rows_k16_w4_t4", .{ 215, 48, 37892 }),
    gfx12("tf_exl3_mm_rows_k16_w4_t8", .{ 243, 48, 38916 }),
    gfx12("tf_exl3_dense_rot_sk_k16_m32", .{ 192, 88, 32772 }),
};
