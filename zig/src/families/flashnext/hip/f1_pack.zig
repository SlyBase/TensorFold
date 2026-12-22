//! F1 (`TF_R1_F1=1`, default off): load-time uint8 copy of the GDN `linear_attn.out_proj` matrices (mul1 k12 4096x2048)
//! with the existing `tf_exl3_w4a8_prepack_k12` kernel. Originals stay; the copies join the weights' buffer list.
const std = @import("std");
const hip = @import("hip");
const core = @import("core");
const model = @import("model.zig");

const f1 = hip.ops.f1;
const ptw1 = hip.launches.exl3_w4a8_ptw1;
const Matrix = core.quant.exl3.Matrix;

const Device = struct {
    gpa: std.mem.Allocator,
    d: *const hip.Runtime,
    l: *const hip.Launcher,
    stream: hip.Stream,
    buffers: *std.ArrayList(hip.DeviceBuffer),

    pub const Buf = struct { buf: hip.DeviceBuffer, ptr: u64 };
    pub fn alloc(s: *Device, len: usize) !Buf {
        const b = try hip.DeviceBuffer.alloc(s.d, len);
        return .{ .buf = b, .ptr = b.base() };
    }
    pub fn free(s: *Device, b: Buf) void {
        _ = s;
        var x = b.buf;
        x.free();
    }
    pub fn adopt(s: *Device, b: Buf) !void {
        try s.buffers.append(s.gpa, b.buf);
    }
    pub fn prepack(s: *Device, halves: u32, t: u64, q: u64, k: usize, n: usize) !void {
        try ptw1.prepack(s.l, halves, t, q, k, n, s.stream.handle);
    }
    pub fn sync(s: *Device) !void {
        try s.stream.synchronize();
    }
};

/// Packs the copies for every GDN out_proj of `layers`. `int8_on`: policy exl3_int8=on with the prefill kernels bound.
/// Errors (no silent success): exl3_int8 not on, nothing eligible, launch or sync failure.
pub fn apply(gpa: std.mem.Allocator, d: *const hip.Runtime, l: *const hip.Launcher, stream: hip.Stream, layers: []model.Layer, buffers: *std.ArrayList(hip.DeviceBuffer), int8_on: bool) !void {
    const Item = f1.Item(Matrix);
    var list: std.ArrayList(Item) = .empty;
    defer list.deinit(gpa);
    for (layers) |*layer| switch (layer.mixer) {
        .linear => |*lin| if (lin.out.exl3) |*mx| try list.append(gpa, .{ .mat = mx, .k = lin.out.k, .n = lin.out.n }),
        .sparse => {},
    };
    var dev: Device = .{ .gpa = gpa, .d = d, .l = l, .stream = stream, .buffers = buffers };
    const rep = f1.pack(Matrix, &dev, list.items, int8_on) catch |e| {
        std.log.err("TF_R1_F1=1 but the INT8 copies were not made: {t} (needs exl3_int8=on and GDN out_proj mul1 k12 4096x2048)", .{e});
        return e;
    };
    std.log.info("TF_R1_F1: {d} GDN out_proj copies packed ({d} MiB), {d} skipped; prefill rows 17..511 only", .{ rep.packed_count, rep.bytes >> 20, rep.skipped });
}
