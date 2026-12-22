//! Model-free borrowed device pointers for one image-bearing stream's forward and MTP head passes.
const hip = @import("hip");

pub const MediaView = struct {
    features: u64,
    src: u64,
    rope: u64,
    n: usize,
    delta: i32,
    width: usize,
    splice_fn: hip.Function,

    /// Replaces image placeholder rows in `out` (repeated `copies` times per row) with encoded features.
    pub fn inject(m: MediaView, s: hip.Stream, out: u64, at: usize, rows: usize, copies: usize) !void {
        if (m.features == 0 or at >= m.n or rows == 0 or m.width == 0 or copies == 0) return;
        const gy = (m.width * copies + 255) / 256;
        var args: hip.launch.Args = .{};
        try args.add(m.features);
        try args.add(m.src);
        try args.add(out);
        try args.add(@as(c_int, @intCast(at)));
        try args.add(@as(c_int, @intCast(m.n)));
        try args.add(@as(c_int, @intCast(m.width)));
        try args.add(@as(c_int, @intCast(copies)));
        try hip.launch.launch(
            m.splice_fn,
            .{ .grid = .{ .x = @intCast(rows), .y = @intCast(gy) }, .block = .{ .x = 256 } },
            s,
            &args,
        );
    }
};
