//! Gate 5's records of Muse Glimmer's NVFP4 prompt products (muse_glimmer/nvfp4_prefill.hip), served on gfx12 only.
const limits = @import("limits.zig");
const Record = @import("hip_records.zig").Record;

const U = limits.HipUsage;
const off: U = .{ .vgprs = 0, .served = false };

/// A launch and its gfx1201 (VGPRs, SGPRs, static LDS bytes, bound); the other chips keep empty bodies.
fn launch(comptime symbol: []const u8, threads: u32, u: [4]u32) Record {
    const l: limits.HipLaunch = .{ .name = "mg_prefill " ++ symbol, .symbol = symbol, .image = "mg_prefill", .threads = threads };
    return .{ .launch = l, .usage = .{ off, off, off, .{ .vgprs = u[0], .sgprs = u[1], .lds = u[2], .bound = u[3] } } };
}

pub const records = [_]Record{
    // 256 x 128 outputs a 512-thread block, two LDS buffers of 256 + 128 rows of 80 bytes
    launch("tf_mg_pre_gemm_bf16", 512, .{ 150, 50, 61440, 512 }),
    launch("tf_mg_pre_swiglu_bf16", 512, .{ 151, 38, 61440, 512 }),
    launch("tf_mg_pre_gemm_fp8", 512, .{ 164, 54, 61440, 512 }),
    launch("tf_mg_pre_swiglu_fp8", 512, .{ 164, 46, 61440, 512 }),
    // the FP8 arm's activations: a 256-thread block a row, eight wave maxima in LDS
    launch("tf_mg_pre_quant_rows", 256, .{ 10, 16, 32, 256 }),
};
