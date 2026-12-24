//! N-block-major kb128 trellis packing helper for EXL3-INT8 (mul24) checkpoint loading (0 extra VRAM).
const std = @import("std");
const core = @import("core");
const quant = core.quant;

pub fn packBytes(a: std.mem.Allocator, bytes: []const u8, k: usize, n: usize, halves: u8, pack: bool) !struct { data: []const u8, packed_nb: bool } {
    if (!(pack and quant.exl3.canPackNb(k, n, halves))) return .{ .data = bytes, .packed_nb = false };
    const dst = try a.alignedAlloc(u8, .@"4", bytes.len);
    quant.exl3.packNb(bytes, dst, k, n, halves);
    return .{ .data = dst, .packed_nb = true };
}

pub fn copyExpert(dst: []u8, src: []const u8, k: usize, n: usize, halves: u8, pack_nb: bool) void {
    if (pack_nb) {
        quant.exl3.packNb(src, dst, k, n, halves);
    } else {
        @memcpy(dst, src);
    }
}
