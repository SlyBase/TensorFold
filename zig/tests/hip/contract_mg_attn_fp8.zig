//! Muse Glimmer's FP8 cache on the host: e4m3 bytes, and kv_write_fp8's quantizer in its own fp32 steps.
const std = @import("std");

/// An e4m3 byte's value (0x7f and 0xff are NaN; no infinities).
pub fn decode(b: u8) f64 {
    if (b & 0x7f == 0x7f) return std.math.nan(f64);
    const e: i32 = (b >> 3) & 15;
    const m: f64 = @floatFromInt(b & 7);
    const v = if (e == 0) std.math.ldexp(m, -9) else std.math.ldexp(8 + m, e - 10);
    return if (b & 0x80 != 0) -v else v;
}

fn even(x: f64) f64 {
    const f = @floor(x);
    const r = x - f;
    if (r > 0.5) return f + 1;
    if (r < 0.5) return f;
    return if (@mod(f, 2) == 0) f else f + 1;
}

/// `y` (within +-448, or NaN) as e4m3 rounded to nearest even, the sign of zero kept.
pub fn encode(y: f32) u8 {
    if (std.math.isNan(y)) return 0x7f;
    const sign: u8 = if (std.math.signbit(y)) 0x80 else 0;
    const a: f64 = @abs(y);
    if (a < 0x1p-6) {
        const m = even(a * 0x1p9);
        return sign | @as(u8, @intFromFloat(m)); // 8 rounds up into the least normal, 0x08
    }
    var e: i32 = std.math.ilogb(a);
    var m = even((a / std.math.ldexp(@as(f64, 1), e) - 1) * 8);
    if (m == 8) {
        m = 0;
        e += 1;
    }
    return sign | @as(u8, @intCast((e + 7) << 3)) | @as(u8, @intFromFloat(m));
}

/// fmaxf: the other operand when one is NaN.
fn fmax(x: f32, y: f32) f32 {
    if (std.math.isNan(x)) return y;
    if (std.math.isNan(y)) return x;
    return @max(x, y);
}

fn fmin(x: f32, y: f32) f32 {
    if (std.math.isNan(x)) return y;
    if (std.math.isNan(y)) return x;
    return @min(x, y);
}

/// One key's 128 values of one KV head as kv_write_fp8 stores them: bytes at 448 / absmax, and absmax / 448.
pub fn quantize(x: []const f32, out: []u8) f32 {
    var amax: f32 = 0;
    for (x) |v| amax = fmax(amax, @abs(v));
    const inv: f32 = if (amax > 0) 448.0 / amax else 0;
    for (x, out) |v, *b| b.* = encode(fmin(fmax(v * inv, -448), 448));
    return amax / 448.0;
}
