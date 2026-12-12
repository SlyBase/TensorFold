//! Gate 5's records of the DFlash2 drafter's kernels (draft.hip's tf_draft_*: gathers, ring writes, conv, attention).
const limits = @import("limits.zig");
const Record = @import("hip_records.zig").Record;

const U = limits.HipUsage;

/// A draft.hip launch and its (VGPRs, SGPRs, LDS bytes) on each chip, wave32 with no scratch.
fn drafter(comptime name: []const u8, threads: u32, u: [limits.rdna.len][3]u32) Record {
    var usage: [limits.rdna.len]U = undefined;
    for (&usage, u) |*x, v| x.* = .{ .vgprs = v[0], .sgprs = v[1], .lds = v[2], .bound = threads };
    const symbol = "tf_draft_" ++ name;
    return .{ .launch = .{ .name = "drafter " ++ symbol, .symbol = symbol, .image = "draft", .threads = threads }, .usage = usage };
}

/// An ops image launch the drafter takes (its wide top-k in parts), recorded the same way.
fn ops(comptime name: []const u8, threads: u32, u: [limits.rdna.len][3]u32) Record {
    var usage: [limits.rdna.len]U = undefined;
    for (&usage, u) |*x, v| x.* = .{ .vgprs = v[0], .sgprs = v[1], .lds = v[2], .bound = threads };
    const symbol = "tf_" ++ name;
    return .{ .launch = .{ .name = "top-k " ++ symbol, .symbol = symbol, .image = "ops", .threads = threads }, .usage = usage };
}

/// A gfx1201-only WMMA kernel in `draft` (unserved on RDNA2/RDNA3; 0 spills on gfx1201).
fn wmma12(comptime name: []const u8, threads: u32, vgprs: u32, sgprs: u32, lds: u32) Record {
    const unserved: U = .{ .vgprs = 0, .served = false };
    const symbol = "tf_draft_" ++ name;
    return .{
        .launch = .{ .name = "drafter " ++ symbol, .symbol = symbol, .image = "draft", .threads = threads },
        .usage = .{
            unserved,
            unserved,
            unserved,
            .{ .vgprs = vgprs, .sgprs = sgprs, .lds = lds, .private = 0, .bound = threads, .wave = 32 },
        },
    };
}

pub const records = [_]Record{
    ops("topk_part", 256, .{ .{ 13, 22, 64 }, .{ 12, 22, 64 }, .{ 12, 22, 64 }, .{ 12, 22, 64 } }),
    ops("topk_filter", 256, .{ .{ 18, 24, 8 }, .{ 18, 24, 8 }, .{ 18, 25, 8 }, .{ 18, 24, 8 } }),
    ops("topk_join", 1024, .{ .{ 41, 54, 19360 }, .{ 41, 54, 19360 }, .{ 41, 54, 19360 }, .{ 41, 54, 19360 } }),
    drafter("gather", 256, .{ .{ 5, 23, 0 }, .{ 5, 23, 0 }, .{ 5, 23, 0 }, .{ 5, 24, 0 } }),
    drafter("ring_put", 256, .{ .{ 12, 23, 0 }, .{ 11, 23, 0 }, .{ 11, 23, 0 }, .{ 11, 27, 0 } }),
    drafter("dyn_conv", 256, .{ .{ 12, 38, 0 }, .{ 11, 38, 0 }, .{ 11, 38, 0 }, .{ 11, 38, 0 } }),
    drafter("mask_rows", 256, .{ .{ 5, 24, 0 }, .{ 6, 24, 0 }, .{ 6, 24, 0 }, .{ 6, 28, 0 } }),
    drafter("attn_partial", 128, .{ .{ 102, 55, 28928 }, .{ 102, 55, 28928 }, .{ 102, 55, 28928 }, .{ 101, 57, 28928 } }),
    drafter("attn_merge", 32, .{ .{ 21, 19, 0 }, .{ 21, 19, 0 }, .{ 19, 20, 0 }, .{ 19, 20, 0 } }),
    drafter("absorb_kv", 32, .{ .{ 21, 26, 0 }, .{ 29, 26, 0 }, .{ 20, 26, 0 }, .{ 20, 26, 0 } }),
    drafter("absorb_kv_pass", 32, .{ .{ 21, 28, 0 }, .{ 29, 28, 0 }, .{ 20, 28, 0 }, .{ 20, 29, 0 } }),
    drafter("qk_rope", 32, .{ .{ 22, 32, 0 }, .{ 30, 32, 0 }, .{ 21, 32, 0 }, .{ 21, 30, 0 } }),
    drafter("dyn_conv_rms", 256, .{ .{ 22, 57, 64 }, .{ 20, 57, 64 }, .{ 20, 57, 64 }, .{ 20, 58, 64 } }),
    wmma12("attn_wmma12_f16", 256, 130, 55, 33284),
    wmma12("attn_wmma12_bf16", 256, 130, 55, 33284),
    wmma12("attn_wmma12_rope_bf16", 256, 134, 59, 33284),
};
