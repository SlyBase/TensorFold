//! Gate 5's records of Muse Glimmer's gfx12 attention (muse_glimmer/attention.hip); other chips compile empty bodies.
const limits = @import("limits.zig");
const Record = @import("hip_records.zig").Record;

/// A launch of the mg_attention image; `usage` is its RECORD line from hip-kernel-contract-limits, pasted.
fn launch(comptime symbol: []const u8, threads: u32, usage: [limits.rdna.len]limits.HipUsage) Record {
    return .{ .launch = .{ .name = "mg_attention " ++ symbol, .symbol = symbol, .image = "mg_attention", .threads = threads, .dynamic = 0 }, .usage = usage };
}

/// A gfx12-only launch: its body is empty elsewhere, so only gfx1201's usage is checked.
fn gfx12(comptime symbol: []const u8, threads: u32, usage: [limits.rdna.len]limits.HipUsage) Record {
    var r = launch(symbol, threads, usage);
    for (r.usage[0 .. limits.rdna.len - 1]) |*u| u.served = false;
    return r;
}

pub const records = [_]Record{
    gfx12("tf_mg_attn_prefill_bf16", 256, .{
        .{ .vgprs = 0, .sgprs = 0, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 0, .sgprs = 0, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 0, .sgprs = 0, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 240, .sgprs = 71, .lds = 16384, .private = 20, .bound = 256, .wave = 32 },
    }),
    gfx12("tf_mg_attn_decode_bf16", 128, .{
        .{ .vgprs = 0, .sgprs = 0, .lds = 0, .private = 0, .bound = 128, .wave = 32 },
        .{ .vgprs = 0, .sgprs = 0, .lds = 0, .private = 0, .bound = 128, .wave = 32 },
        .{ .vgprs = 0, .sgprs = 0, .lds = 0, .private = 0, .bound = 128, .wave = 32 },
        .{ .vgprs = 254, .sgprs = 88, .lds = 0, .private = 0, .bound = 128, .wave = 32 },
    }),
    gfx12("tf_mg_attn_verify_bf16", 512, .{
        .{ .vgprs = 0, .sgprs = 0, .lds = 0, .private = 0, .bound = 512, .wave = 32 },
        .{ .vgprs = 0, .sgprs = 0, .lds = 0, .private = 0, .bound = 512, .wave = 32 },
        .{ .vgprs = 0, .sgprs = 0, .lds = 0, .private = 0, .bound = 512, .wave = 32 },
        .{ .vgprs = 256, .sgprs = 71, .lds = 16384, .private = 8, .bound = 512, .wave = 32 },
    }),
    launch("tf_mg_attn_merge", 512, .{
        .{ .vgprs = 14, .sgprs = 28, .lds = 2080, .private = 0, .bound = 512, .wave = 32 },
        .{ .vgprs = 14, .sgprs = 28, .lds = 2080, .private = 0, .bound = 512, .wave = 32 },
        .{ .vgprs = 14, .sgprs = 26, .lds = 2080, .private = 0, .bound = 512, .wave = 32 },
        .{ .vgprs = 14, .sgprs = 26, .lds = 2080, .private = 0, .bound = 512, .wave = 32 },
    }),
    launch("tf_mg_kv_write_bf16", 256, .{
        .{ .vgprs = 16, .sgprs = 22, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 18, .sgprs = 22, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 16, .sgprs = 22, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 16, .sgprs = 21, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
    }),
    gfx12("tf_mg_attn_prefill_fp8", 256, .{
        .{ .vgprs = 0, .sgprs = 0, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 0, .sgprs = 0, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 0, .sgprs = 0, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 235, .sgprs = 78, .lds = 16896, .private = 0, .bound = 256, .wave = 32 },
    }),
    gfx12("tf_mg_attn_decode_fp8", 128, .{
        .{ .vgprs = 0, .sgprs = 0, .lds = 0, .private = 0, .bound = 128, .wave = 32 },
        .{ .vgprs = 0, .sgprs = 0, .lds = 0, .private = 0, .bound = 128, .wave = 32 },
        .{ .vgprs = 0, .sgprs = 0, .lds = 0, .private = 0, .bound = 128, .wave = 32 },
        .{ .vgprs = 253, .sgprs = 100, .lds = 0, .private = 12, .bound = 128, .wave = 32 },
    }),
    gfx12("tf_mg_attn_verify_fp8", 512, .{
        .{ .vgprs = 0, .sgprs = 0, .lds = 0, .private = 0, .bound = 512, .wave = 32 },
        .{ .vgprs = 0, .sgprs = 0, .lds = 0, .private = 0, .bound = 512, .wave = 32 },
        .{ .vgprs = 0, .sgprs = 0, .lds = 0, .private = 0, .bound = 512, .wave = 32 },
        .{ .vgprs = 236, .sgprs = 98, .lds = 16896, .private = 0, .bound = 512, .wave = 32 },
    }),
    gfx12("tf_mg_kv_write_fp8", 256, .{
        .{ .vgprs = 0, .sgprs = 0, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 0, .sgprs = 0, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 0, .sgprs = 0, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 38, .sgprs = 21, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
    }),
    gfx12("tf_mg_attn_prefill_f8mm", 256, .{
        .{ .vgprs = 0, .sgprs = 0, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 0, .sgprs = 0, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 0, .sgprs = 0, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 240, .sgprs = 70, .lds = 17440, .private = 112, .bound = 256, .wave = 32 },
    }),
    gfx12("tf_mg_attn_prefill_i8_wht", 256, .{
        .{ .vgprs = 0, .sgprs = 0, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 0, .sgprs = 0, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 0, .sgprs = 0, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 240, .sgprs = 76, .lds = 33792, .private = 108, .bound = 256, .wave = 32 },
    }),
    gfx12("tf_mg_attn_decode_i8", 128, .{
        .{ .vgprs = 0, .sgprs = 0, .lds = 0, .private = 0, .bound = 128, .wave = 32 },
        .{ .vgprs = 0, .sgprs = 0, .lds = 0, .private = 0, .bound = 128, .wave = 32 },
        .{ .vgprs = 0, .sgprs = 0, .lds = 0, .private = 0, .bound = 128, .wave = 32 },
        .{ .vgprs = 253, .sgprs = 100, .lds = 0, .private = 0, .bound = 128, .wave = 32 },
    }),
    gfx12("tf_mg_attn_verify_i8", 512, .{
        .{ .vgprs = 0, .sgprs = 0, .lds = 0, .private = 0, .bound = 512, .wave = 32 },
        .{ .vgprs = 0, .sgprs = 0, .lds = 0, .private = 0, .bound = 512, .wave = 32 },
        .{ .vgprs = 0, .sgprs = 0, .lds = 0, .private = 0, .bound = 512, .wave = 32 },
        .{ .vgprs = 241, .sgprs = 98, .lds = 16896, .private = 0, .bound = 512, .wave = 32 },
    }),
    launch("tf_mg_attn_merge_wht", 512, .{
        .{ .vgprs = 15, .sgprs = 28, .lds = 2080, .private = 0, .bound = 512, .wave = 32 },
        .{ .vgprs = 15, .sgprs = 28, .lds = 2080, .private = 0, .bound = 512, .wave = 32 },
        .{ .vgprs = 15, .sgprs = 26, .lds = 2080, .private = 0, .bound = 512, .wave = 32 },
        .{ .vgprs = 15, .sgprs = 26, .lds = 2080, .private = 0, .bound = 512, .wave = 32 },
    }),
};
