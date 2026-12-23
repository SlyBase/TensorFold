//! Several short prompts in one pass: each stream is left as its own prompt pass leaves it.
const lanes = @import("lanes");
const c = @import("config.zig");
const mdl = @import("model.zig");
const be = @import("backend.zig");

const Backend = be.Backend;
const Stream = lanes.Stream;

/// Streams a call takes, and the most tokens a prompt may have while others fill or decode.
pub const many_streams: u32 = 16;
pub const many_rows: u32 = 512;

/// Fresh text prompts whole, packed into passes of up to prompt_rows rows; false for any other prompt.
pub fn prefillMany(ptr: *anyopaque, ss: []const *Stream) anyerror!bool {
    const x = Backend.self(ptr);
    if (ss.len == 0 or ss.len > many_streams) return false;
    for (ss) |s| {
        const n = s.prompt().len;
        if (n == 0 or n > be.prompt_rows or s.images.len != 0 or s.reuse.saved != null or x.lanes.contains(s)) return false;
    }
    errdefer for (ss) |s| {
        x.dropLane(s);
        s.fill_at.store(0, .monotonic);
    };
    for (ss) |s| _ = try x.opening(s);
    var at: usize = 0;
    while (at < ss.len) {
        var rows: usize = 0;
        var n: usize = 0;
        while (at + n < ss.len and rows + ss[at + n].prompt().len <= be.prompt_rows) : (n += 1) rows += ss[at + n].prompt().len;
        try pass(x, ss[at..][0..n]);
        at += n;
    }
    return true;
}

fn pass(x: *Backend, ss: []const *Stream) !void {
    var chains: [many_streams]mdl.Chain = undefined;
    for (ss, chains[0..ss.len]) |s, *ch| {
        if (s.isCancelled()) return error.Cancelled;
        ch.* = .{ .slot = x.lanes.getPtr(s).?.slot, .p0 = 0, .tokens = s.prompt() };
    }
    const head0 = if (ss.len == 1) chains[0].tokens.len - 1 else 0;
    try mdl.forward(x.m, x.k, x.s, chains[0..ss.len], true, head0, ss.len);
    const row_bytes = c.vocab * 2;
    for (ss, 0..) |s, j| {
        const l = x.lanes.getPtr(s).?;
        const n: u32 = @intCast(s.prompt().len);
        try x.d.check(x.d.api.cuMemcpyDtoDAsync_v2(l.last, x.m.s.logits + j * row_bytes, row_bytes, x.s.handle), "cuMemcpyDtoDAsync");
        l.hi = n;
        l.len = n;
        // The rows below a mark are all still in the rings, so its state is the one a pass cut there leaves.
        if (s.reuse.hook) |hk| for (s.reuse.marks) |mk| if (mk > 0 and mk <= n) {
            l.fill = mk;
            hk.at(hk.ptr, s, mk);
        };
        l.fill = null;
        s.fill_at.store(n, .monotonic);
    }
}
