//! tf-muse-glimmer-vision: Muse Glimmer 1.5's CUDA image tower on one image's patches, its rows written as
//! f32 for a reference to compare, with load and encode times.
const std = @import("std");
const cuda = @import("cuda");
const mg = @import("muse_glimmer_vision");

const usage =
    \\usage: tf-muse-glimmer-vision MODEL_DIR PIXELS.f32 GH GW OUT.f32 [REPEATS]
    \\  PIXELS.f32: [GH GW, 1176] f32 patches in raster order (the processor's pixel_values)
    \\  OUT.f32: the image rows [GH GW / 4, text hidden] as f32
    \\
;

pub fn main(init: std.process.Init) !u8 {
    const gpa = std.heap.page_allocator;
    const a = init.arena.allocator();
    const io = init.io;
    const args = try init.minimal.args.toSlice(a);
    if (args.len != 6 and args.len != 7) {
        std.debug.print("{s}", .{usage});
        return 2;
    }
    const gh = try std.fmt.parseInt(u32, args[3], 10);
    const gw = try std.fmt.parseInt(u32, args[4], 10);
    const repeats: usize = if (args.len == 7) try std.fmt.parseInt(usize, args[6], 10) else 3;
    const raw = try std.Io.Dir.cwd().readFileAlloc(io, args[2], a, .limited(1 << 30));
    if (raw.len % 4 != 0) return error.InvalidVisionPixels;
    const pixels = try a.alloc(f32, raw.len / 4);
    @memcpy(std.mem.sliceAsBytes(pixels), raw);

    var driver = try cuda.Driver.open();
    defer driver.close();
    var ctx = try cuda.Context.init(&driver, 0);
    defer ctx.deinit();
    var s = try cuda.Stream.init(&driver, true);
    defer s.deinit();

    var t0 = std.Io.Clock.awake.now(io);
    const t = try mg.Tower.open(gpa, io, &driver, args[1]);
    defer t.deinit();
    const load_ms = lapMs(io, &t0);
    std.debug.print("load: {d:.1} ms, {d} weight bytes\n", .{ load_ms, t.w.bytes });

    const tokens = t.tokensOf(gh, gw);
    const width: usize = t.c.text_hidden_size;
    var out = try cuda.DeviceBuffer.alloc(&driver, @as(usize, tokens) * width * 2);
    defer out.free();
    var times: std.ArrayList(f64) = .empty;
    for (0..repeats + 1) |_| {
        t0 = std.Io.Clock.awake.now(io);
        const got = try t.encode(s, pixels, gh, gw, out.ptr);
        try times.append(a, lapMs(io, &t0));
        if (got != tokens) return error.InvalidVisionGrid;
    }
    std.debug.print("grid {d}x{d}: {d} patches, {d} tokens\nencode ms: first {d:.1}", .{ gh, gw, gh * gw, tokens, times.items[0] });
    var best: f64 = std.math.inf(f64);
    for (times.items[1..]) |ms| {
        std.debug.print(", {d:.1}", .{ms});
        best = @min(best, ms);
    }
    std.debug.print("\nencode ms (warm, best of {d}): {d:.1}\n", .{ repeats, best });

    const host = try a.alloc(u16, @as(usize, tokens) * width);
    try out.download(0, std.mem.sliceAsBytes(host));
    const f = try a.alloc(f32, host.len);
    var finite = true;
    for (host, f) |h, *v| {
        v.* = @bitCast(@as(u32, h) << 16);
        finite = finite and std.math.isFinite(v.*);
    }
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = args[5], .data = std.mem.sliceAsBytes(f) });
    std.debug.print("wrote {s}: [{d}, {d}] f32, finite {}\n", .{ args[5], tokens, width, finite });
    return if (finite) 0 else 1;
}

fn lapMs(io: std.Io, t0: *std.Io.Timestamp) f64 {
    const now = std.Io.Clock.awake.now(io);
    defer t0.* = now;
    return @as(f64, @floatFromInt(t0.durationTo(now).toNanoseconds())) / 1e6;
}
