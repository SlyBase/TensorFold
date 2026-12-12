//! EXL3 trellis matrices on a device, as a checkpoint stores them: a format the engine names beside core's, as NVFP4.

/// One matrix (or a stack of `experts` of one shape) on the device: mul1 trellis words, then fp16 suh and svh.
pub const Matrix = struct {
    /// [experts][K/16, N/16, 16 * bits] int16, the checkpoint's own layout.
    trellis: u64,
    /// fp16 [experts][K] and [experts][N].
    suh: u64,
    svh: u64,
    /// Twice the bits a weight (the tile's int16 words over 8).
    halves: u8,
    experts: u32 = 1,
    /// True for EXL3-INT8 (0x00DCD12D mul24 codebook, RDNA4 WMMA B-fragment tile placement).
    mul24: bool = false,
};

/// The bits of a stored trellis from its tile's last dimension (16 a bit), null for a half-bit or odd width.
pub fn halvesOf(last: usize) ?u8 {
    if (last == 0 or last % 16 != 0 or last / 16 > 8) return null;
    return @intCast(last / 8);
}

test "a trellis's width from its tiles: whole bits only" {
    const std = @import("std");
    try std.testing.expectEqual(@as(?u8, 8), halvesOf(64));
    try std.testing.expectEqual(@as(?u8, 16), halvesOf(128));
    try std.testing.expectEqual(@as(?u8, null), halvesOf(72));
    try std.testing.expectEqual(@as(?u8, null), halvesOf(144));
}
