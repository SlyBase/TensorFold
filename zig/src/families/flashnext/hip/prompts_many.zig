//! Flash Next prefill_many on HIP: fresh prompts in packed passes, each left as its own pass leaves it.
const std = @import("std");
const hip = @import("hip");
const lanes = @import("lanes");
const lanes_hip = @import("lanes.zig");
const forward = @import("forward.zig");
const head_mod = @import("head.zig");
const states = @import("lanes_states.zig");
const taps_mod = @import("taps.zig");
const draw = @import("hip_serve").draw;

const Fx = lanes_hip.Fx;
const Lane = lanes_hip.Lane;

/// Prompts of at most this many tokens go together beside chunked fills; a pass packs whole prompts up to the chunk.
pub const many_rows: u32 = 1024;
/// Streams one call takes at most (the lane core's max_together).
const most = lanes.Engine.max_together;

/// Whole prompts in passes packed up to the chunk; false (its own chunks resume) when one cannot go together.
pub fn prefillMany(ptr: *anyopaque, ss: []const *lanes.Stream) anyerror!bool {
    const f = Fx.of(ptr);
    states.settle(f);
    const e = f.e;
    if (f.link != null or ss.len < 2 or ss.len > most) return false;
    const m = &e.weights.model;
    var total_rows: usize = 0;
    for (ss) |s| total_rows += s.prompt().len;
    const capture_taps = m.taps.prompt_ring != 0 and m.taps.prompt_rows > 0 and taps_mod.capturePrompt(&m.taps, ss.len, total_rows);
    const cap = if (capture_taps) @min(e.o.chunk, m.taps.prompt_rows) else e.o.chunk;
    for (ss) |s| {
        if (s.isCancelled() or s.images.len > 0 or s.prompt_logprobs != null or s.logprobs != null or s.grammar != null) return false;
        if (s.prompt().len > cap or f.lanes.get(s) != null) return false;
        // a prompt below the prompt kernels' rows runs alone on the decode kernels: packed it would round otherwise
        if (s.prompt().len < hip.ops.exl3.prefill_wmma_min_rows) return false;
    }
    var ls: [most]*Lane = undefined;
    for (ss, ls[0..ss.len]) |s, *l| {
        l.* = f.begin(s) catch |err| return if (err == error.LaneMemory) false else err; // each waits on its own
        // a kept prefix or a cut to keep: the stream's own chunks resume from its plan
        if (l.*.fill.?.at != 0 or l.*.fill.?.count != 0) return false;
    }
    var i: usize = 0;
    while (i < ss.len) {
        var j = i;
        var rows: usize = 0;
        while (j < ss.len and rows + ss[j].prompt().len <= cap) : (j += 1) rows += ss[j].prompt().len;
        try pass(f, ss[i..j], ls[i..j]);
        i = j;
    }
    return true;
}

/// One prompt pass over `ss`' whole prompts (each from position 0 on its own caches), then each one's first token.
fn pass(f: *Fx, ss: []const *lanes.Stream, ls: []const *Lane) !void {
    const e = f.e;
    const m = &e.weights.model;
    if (e.stopped) return error.GroupStopped;
    var segs: [most]forward.Seg = undefined;
    for (ss, ls, segs[0..ss.len]) |s, l, *g| g.* = .{ .c = &l.caches, .tokens = s.prompt(), .pos = 0 };
    // the staging is reused and the PLE pipe's rows are another pass's: queued uploads first, as a round does
    if (e.ple_pipe) |p| p.invalidate();
    try e.syncHost();
    e.host.used = 0;
    for (segs[0..ss.len]) |g| try g.c.prepareWrite(g.pos, g.tokens.len, e.stream.handle);
    e.arena.reset();
    const staged = try forward.stage(m, &e.host, segs[0..ss.len], false);
    e.host_dirty = true;
    const out = try forward.run(e.ops(&e.arena), m, &e.host, segs[0..ss.len], false, staged);
    for (segs[0..ss.len]) |g| g.c.len += g.tokens.len;
    const o = e.ops(&e.arena);
    const mixed_bytes = m.dims.hidden * m.act.size();
    const last = try forward.take(o, m.act, ss.len * m.dims.hidden);
    var pass_rows: usize = 0;
    for (ss) |s| pass_rows += s.prompt().len;
    const capture_taps = m.taps.prompt_ring != 0 and m.taps.prompt_rows > 0 and taps_mod.capturePrompt(&m.taps, ss.len, pass_rows);
    const tap_gen = if (capture_taps) taps_mod.beginPromptBatch(m) else 0;
    const skip_mtp_prompt = @import("draft_batch.zig").headIdle(f);
    var off: usize = 0;
    for (ss, ls, 0..) |s, l, k| {
        const n = s.prompt().len;
        if (capture_taps) try taps_mod.notePromptAt(m, &e.driver, e.stream, &l.caches, tap_gen, off, n);
        if (l.head) |*hc| {
            if (skip_mtp_prompt) {
                l.head_stale = true;
            } else if (n > 1) {
                // the head's keys for every prompt row with a next token (the last waits for the first draw)
                try head_mod.runPrompt(e.ops(&e.arena), m, &e.host, hc, s.prompt()[1..], 0, null, out, off, f.ones);
            }
        }
        if (m.taps.n == 0 and !l.head_stale) try out.copyRow(m.dims, l.streams, off + n - 1, e.stream.handle);
        try hip.runtime.check(e.driver.api.hipMemcpyDtoDAsync(
            @ptrFromInt(last.ptr + k * mixed_bytes),
            @ptrFromInt(out.mixed.ptr + (off + n - 1) * mixed_bytes),
            mixed_bytes,
            e.stream.handle,
        ));
        off += n;
    }
    try f.signalDraftReady();
    const logits = try e.logits(o, last, ss.len);
    var reqs: [most]draw.Request = undefined;
    var tokens: [most]u32 = undefined;
    for (ss, reqs[0..ss.len]) |s, *r| r.* = .{ .sampling = Fx.sampling(s), .position = s.prompt().len };
    try e.drawer.draw(o, e.stream, logits, reqs[0..ss.len], tokens[0..ss.len], false);
    e.markHostSynced();
    for (ls, tokens[0..ss.len]) |l, t| {
        l.first_token = t;
        l.fill = null;
    }
}
