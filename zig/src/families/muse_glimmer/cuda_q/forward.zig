//! Muse Glimmer 1.5 forward pass: prompt prefill, decode/verify, and slot-independent CUDA graphs.
const std = @import("std");
const cuda = @import("cuda");
const c = @import("config.zig");
const wts = @import("weights.zig");
const kern = @import("kernels.zig");
const mdl = @import("model.zig");
const vision = @import("muse_glimmer_vision");

const Stream = cuda.Stream;
const Model = mdl.Model;
const Chain = mdl.Chain;
const prompt_rows = mdl.prompt_rows;
const round_rows = mdl.round_rows;
const ring = mdl.ring;
const tap_rows = mdl.tap_rows;

const Pass = struct {
    m: *const Model,
    k: *const kern.Kernels,
    s: Stream,
    chains: []const Chain,
    rows: usize,
    prompt: bool,
    graphed: bool = false,

    fn project(p: Pass, w: wts.Proj, x: u64, out: u64, rows: usize) !void {
        const lin = p.k.linear();
        const in: cuda.qlinear.Rows = .{ .x = x, .part = p.m.s.part };
        if (p.prompt and w == .nvfp4) return lin.prompt(p.s, w, in, out, rows);
        var at: usize = 0;
        while (at < rows) : (at += round_rows) {
            const n = @min(round_rows, rows - at);
            const slice: cuda.qlinear.Rows = .{ .x = x + at * w.inputs() * 2, .part = in.part };
            try lin.decode(p.s, w, slice, out + at * w.outputs() * 2, n);
        }
    }

    fn projectMany(p: Pass, ws: []const wts.Proj, x: u64, outs: []const u64, rows: usize) !void {
        if (p.prompt) {
            for (ws, outs) |w, out| try p.project(w, x, out, rows);
            return;
        }
        const lin = p.k.linear();
        const in: cuda.qlinear.Rows = .{ .x = x, .part = p.m.s.part };
        try lin.decodeMany(p.s, ws, in, outs, rows);
    }

    fn mlpW4a16(p: Pass, l: wts.Layer, mg: u64, mu: u64, rows: usize) !void {
        const x = p.m.s;
        const inter = p.m.w.inter;
        // prompt rows: gate, up and tf_swiglu_rows in one lean launch, the separate chain's bits
        if (p.prompt and l.mlp_gate == .nvfp4 and l.mlp_up == .nvfp4 and cuda.nvfp4.Prompt.pairs(l.mlp_gate.nvfp4, l.mlp_up.nvfp4)) {
            try p.k.prompt16.swigluRows(p.s, x.x, c.hidden, rows, l.mlp_gate.nvfp4, l.mlp_up.nvfp4, x.y);
        } else {
            try p.projectMany(&.{ l.mlp_gate, l.mlp_up }, x.x, &.{ mg, mu }, rows);
            try p.k.act.swiglu(p.s, mg, inter, mu, inter, x.y, null, rows, inter);
        }
        try p.mlpDown(l, rows);
    }

    /// x.o = down(x.y): two-term W4A4 down runs on prompt and decode/verify (bit-identical); one-term prompt only.
    fn mlpDown(p: Pass, l: wts.Layer, rows: usize) !void {
        const x = p.m.s;
        if (p.k.down4 == .two and p.k.w4a4 != null and l.mlp_down == .nvfp4 and kern.W4a4.eligible2(l.mlp_down.nvfp4)) {
            return p.k.w4a4.?.rows2(p.s, l.mlp_down.nvfp4, x.y, x.q4_codes, x.q4_scales, x.q4_inv, x.o, rows);
        }
        const ws = if (p.prompt and p.k.down4 != .off and p.k.w4a4 != null) mlpW4a4(l) else null;
        if (ws) |w| {
            try p.k.w4a4.?.downRows(p.s, w[2], p.k.down4, x.y, x.q4_codes, x.q4_scales, x.q4_inv, x.o, rows);
        } else try p.project(l.mlp_down, x.y, x.o, rows);
    }

    /// A prompt attention projection (qkvg, else o) on two-term W4A4 rows as TF_MG_ATTN4 takes it, or project().
    fn attnProject(p: Pass, w: wts.Proj, qkvg: bool, x: u64, out: u64, rows: usize) !void {
        if (p.prompt and p.k.attn4.takes(qkvg) and w == .nvfp4 and kern.W4a4.eligible2(w.nvfp4)) {
            if (p.k.w4a4) |*q| return q.rows2(p.s, w.nvfp4, x, p.m.s.q4_codes, p.m.s.q4_scales, p.m.s.q4_inv, out, rows);
        }
        return p.project(w, x, out, rows);
    }

    fn slidingAttn(p: Pass, idx: usize, gate: ?u64, gate_ld: usize) !void {
        const x = p.m.s;
        const m = p.m;
        const w: cuda.window_attention.Window = .{
            .h = m.w.q_heads,
            .hk = m.w.kv_heads,
            .d = c.head_dim,
            .win = c.sliding_window,
            .ring = ring,
            .scale = kern.scale,
            .gqa = true, // prompt rows on tf_wattn_gqa_128(_gate)
        };
        if (p.prompt) {
            const qb = m.w.q_width * 2;
            var row: usize = 0;
            for (p.chains) |ch| {
                const off = ch.slot * ring * m.w.kv_width * 2;
                const kc = m.ringOf(idx, false) + off;
                const vc = m.ringOf(idx, true) + off;
                const n = ch.tokens.len;
                if (gate) |g| {
                    try p.k.win.promptGqaGate(p.s, x.q + row * qb, kc, vc, g + row * gate_ld * 2, gate_ld, x.y + row * qb, ch.p0, n, w);
                } else try p.k.win.prompt(p.s, x.q + row * qb, kc, vc, x.att + row * qb, ch.p0, n, w);
                row += n;
            }
            return;
        }
        try p.k.win.decode(p.s, x.q, m.ringOf(idx, false), m.ringOf(idx, true), x.att, x.pos, x.slot, w, 0, p.rows);
    }

    fn fullAttn(p: Pass, idx: usize, gate: ?u64, gate_ld: usize) !void {
        const x = p.m.s;
        const m = p.m;
        const pe = m.pageElems();
        const kvw = m.w.kv_width;
        const qw = m.w.q_width;
        const kc = m.cache(idx, false);
        const vc = m.cache(idx, true);
        var row0: usize = 0;
        var at: usize = 0;
        while (at < p.chains.len) : (at += kern.max_segs) {
            const group = p.chains[at..@min(p.chains.len, at + kern.max_segs)];
            var sg = std.mem.zeroes(kern.AttnSegs);
            var rows: usize = 0;
            for (group, 0..) |ch, j| {
                sg.kc[j] = kc;
                sg.vc[j] = vc;
                sg.meta[j] = x.meta + (at + j) * 4;
                sg.pt[j] = if (p.graphed) x.cur_pt else m.tableOf(ch.slot);
                sg.row0[j] = @intCast(rows);
                rows += ch.tokens.len;
            }
            sg.ps = @intCast(pe);
            sg.n = @intCast(group.len);
            try p.k.kvWrite(p.s, sg, x.kv + row0 * 2 * kvw * 2, rows, kvw);
            const qa = x.q + row0 * qw * 2;
            const ya = (if (gate != null) x.y else x.att) + row0 * qw * 2;
            if (p.prompt) {
                for (group, sg.row0[0..group.len]) |ch, first| {
                    const r: usize = @intCast(first);
                    const n = ch.tokens.len;
                    if (gate) |g| {
                        try p.k.promptGate(p.s, qa + r * qw * 2, kc, vc, g + (row0 + r) * gate_ld * 2, gate_ld, ya + r * qw * 2, ch.p0, n, m.w.q_heads, m.w.kv_heads, m.tableOf(ch.slot), pe);
                    } else try p.k.prompt(p.s, qa + r * qw * 2, kc, vc, ya + r * qw * 2, ch.p0, n, m.w.q_heads, m.w.kv_heads, m.tableOf(ch.slot), pe);
                }
            } else {
                if (rows > mdl.attn_po_rows) return error.BadWindow;
                const xa = x.xs + row0 * (qw / 64) * 4;
                try p.k.attend(p.s, sg, qa, x.po, x.pm, x.pl, ya, xa, rows, m.w.q_heads, m.w.kv_heads, m.chunks(), m.chunkBlocks());
            }
            row0 += rows;
        }
    }

    fn fullAttnKv8(p: Pass, idx: usize, src: cuda.qk_rows.Src, gate: ?u64, gate_ld: usize) !void {
        const x = p.m.s;
        const m = p.m;
        const pb = m.pageBytes();
        const qw = m.w.q_width;
        const pl = m.cacheI8(idx);
        const fp8 = m.kv_fmt == .fp8_wht;
        var row0: usize = 0;
        var at: usize = 0;
        while (at < p.chains.len) : (at += kern.max_segs) {
            const group = p.chains[at..@min(p.chains.len, at + kern.max_segs)];
            var sg = std.mem.zeroes(kern.AttnSegsI8);
            var rows: usize = 0;
            for (group, 0..) |ch, j| {
                sg.kc[j] = pl.kc;
                sg.vc[j] = pl.vc;
                sg.ks[j] = pl.ks;
                sg.vs[j] = pl.vs;
                sg.meta[j] = x.meta + (at + j) * 4;
                sg.pt[j] = if (p.graphed) x.cur_pt else m.tableOf(ch.slot);
                sg.row0[j] = @intCast(rows);
                rows += ch.tokens.len;
            }
            sg.ps = @intCast(pb);
            sg.n = @intCast(group.len);
            const s_grp: cuda.qk_rows.Src = .{
                .q = src.q + row0 * @as(usize, @intCast(src.q_ld)) * 2,
                .q_ld = src.q_ld,
                .q_hs = src.q_hs,
                .k = src.k + row0 * @as(usize, @intCast(src.k_ld)) * 2,
                .k_ld = src.k_ld,
                .k_hs = src.k_hs,
                .v = src.v + row0 * @as(usize, @intCast(src.v_ld)) * 2,
                .v_ld = src.v_ld,
                .v_hs = src.v_hs,
            };
            const qa = x.q + row0 * qw * 2;
            if (fp8) {
                try p.k.kv8.qkKvFp8(p.s, s_grp, m.w.qk_norms, sg, qa, rows, m.w.q_heads, m.w.kv_heads, m.w.config.rms_norm_eps, !p.prompt);
            } else {
                try p.k.kv8.qkKv(p.s, s_grp, m.w.qk_norms, sg, qa, rows, m.w.q_heads, m.w.kv_heads, m.w.config.rms_norm_eps, !p.prompt);
            }
            const ya = (if (gate != null) x.y else x.att) + row0 * qw * 2;
            if (p.prompt) {
                for (group, sg.row0[0..group.len]) |ch, first| {
                    const r: usize = @intCast(first);
                    const n = ch.tokens.len;
                    if (fp8) {
                        if (gate) |g| {
                            try p.k.kv8.promptGateFp8(p.s, qa + r * qw * 2, pl.kc, pl.vc, g + (row0 + r) * gate_ld * 2, gate_ld, ya + r * qw * 2, ch.p0, n, m.w.q_heads, m.w.kv_heads, m.tableOf(ch.slot), pb);
                        } else try p.k.kv8.promptFp8(p.s, qa + r * qw * 2, pl.kc, pl.vc, ya + r * qw * 2, ch.p0, n, m.w.q_heads, m.w.kv_heads, m.tableOf(ch.slot), pb);
                    } else if (gate) |g| {
                        try p.k.kv8.promptGate(p.s, qa + r * qw * 2, pl.kc, pl.vc, pl.ks, pl.vs, g + (row0 + r) * gate_ld * 2, gate_ld, ya + r * qw * 2, ch.p0, n, m.w.q_heads, m.w.kv_heads, m.tableOf(ch.slot), pb);
                    } else try p.k.kv8.prompt(p.s, qa + r * qw * 2, pl.kc, pl.vc, pl.ks, pl.vs, ya + r * qw * 2, ch.p0, n, m.w.q_heads, m.w.kv_heads, m.tableOf(ch.slot), pb);
                }
            } else {
                if (rows > mdl.attn_po_rows) return error.BadWindow;
                if (fp8) {
                    try p.k.kv8.attendFp8(p.s, sg, qa, x.po, x.pm, x.pl, ya, rows, m.w.q_heads, m.w.kv_heads, m.chunks(), m.chunkBlocks());
                } else {
                    try p.k.kv8.attend(p.s, sg, qa, x.po, x.pm, x.pl, ya, rows, m.w.q_heads, m.w.kv_heads, m.chunks(), m.chunkBlocks());
                }
            }
            row0 += rows;
        }
    }
};

/// Two projections in one buffer as one decode weight, on the K slices each takes alone: the same bits.
fn sliced(both: wts.Proj, one: wts.Proj) !wts.Proj {
    return .{ .nvfp4 = try cuda.qmmf.pinned(both.nvfp4, cuda.qmmf.slices(one.nvfp4)) };
}

/// gate and up when they take two-term rows (TF_MG_MLP4=two): NVFP4, one shape.
fn gateUpTwo(l: wts.Layer) ?[2]cuda.qmmf.Weight {
    if (l.mlp_gate != .nvfp4 or l.mlp_up != .nvfp4) return null;
    const g = l.mlp_gate.nvfp4;
    const u = l.mlp_up.nvfp4;
    const ok = kern.W4a4.eligible2(g) and kern.W4a4.eligible2(u) and g.n == u.n and g.k == u.k and g.n % 128 == 0;
    return if (ok) .{ g, u } else null;
}

/// The MLP's three NVFP4 weights when they take the W4A4 prompt path.
fn mlpW4a4(l: wts.Layer) ?[3]cuda.qmmf.Weight {
    if (l.mlp_gate != .nvfp4 or l.mlp_up != .nvfp4 or l.mlp_down != .nvfp4) return null;
    const ws = [3]cuda.qmmf.Weight{ l.mlp_gate.nvfp4, l.mlp_up.nvfp4, l.mlp_down.nvfp4 };
    return if (kern.W4a4.eligible(ws[0], ws[1], ws[2])) ws else null;
}

fn uploadMeta(m: *const Model, s: Stream, chains: []const Chain, rows: usize) !void {
    const buf = try m.gpa.alloc(i32, 3 * rows + chains.len);
    defer m.gpa.free(buf);
    var at: usize = 0;
    for (chains, 0..) |ch, j| {
        for (ch.tokens, 0..) |t, i| {
            buf[at + i] = @intCast(t);
            buf[rows + at + i] = @intCast(ch.p0 + i);
            buf[2 * rows + at + i] = @intCast(ch.slot);
        }
        buf[3 * rows + j] = @intCast(ch.p0);
        at += ch.tokens.len;
    }
    const x = m.s;
    try cuda.copy_source.enqueue(m.d, x.ids, std.mem.sliceAsBytes(buf[0..rows]), s);
    try cuda.copy_source.enqueue(m.d, x.pos, std.mem.sliceAsBytes(buf[rows .. 2 * rows]), s);
    try cuda.copy_source.enqueue(m.d, x.slot, std.mem.sliceAsBytes(buf[2 * rows .. 3 * rows]), s);
    try cuda.copy_source.enqueue(m.d, x.meta, std.mem.sliceAsBytes(buf[3 * rows .. 3 * rows + chains.len]), s);
}

/// Forward prompt chunk or decode window chains; writes bf16 logits for rows [head0, head0 + heads) into m.s.logits.
fn recordTap(m: *const Model, s: Stream, chains: []const Chain, layer_idx: usize, h: u64) !void {
    const ti = std.mem.indexOfScalar(u32, m.taps[0..m.n_taps], @intCast(layer_idx)) orelse return;
    const h_bytes: usize = c.hidden * 2;
    const dst_pitch: usize = m.tapRowBytes();
    const col_off: usize = ti * h_bytes;
    var row0: usize = 0;
    for (chains) |ch| {
        const ring_base = m.tapRing(ch.slot) orelse return error.NoTaps;
        var done: usize = 0;
        while (done < ch.tokens.len) {
            const at = (ch.p0 + done) % tap_rows;
            const n = @min(ch.tokens.len - done, tap_rows - at);
            const cp: cuda.abi.Memcpy2D = .{
                .src = h + (row0 + done) * h_bytes,
                .src_pitch = h_bytes,
                .dst = ring_base + at * dst_pitch + col_off,
                .dst_pitch = dst_pitch,
                .width = h_bytes,
                .height = n,
            };
            try m.d.check(m.d.api.cuMemcpy2DAsync_v2(&cp, s.handle), "cuMemcpy2DAsync");
            done += n;
        }
        row0 += ch.tokens.len;
    }
}

/// Copy staged tap_out [rows, n_taps * hidden] into slot tapRing at positions [p0, p0 + rows).
fn scatterTaps(m: *const Model, s: Stream, ch: Chain) !void {
    if (m.n_taps == 0) return;
    const row_bytes = m.tapRowBytes();
    const ring_base = m.tapRing(ch.slot) orelse return error.NoTaps;
    var done: usize = 0;
    while (done < ch.tokens.len) {
        const at = (ch.p0 + done) % tap_rows;
        const n = @min(ch.tokens.len - done, tap_rows - at);
        try m.d.check(m.d.api.cuMemcpyDtoDAsync_v2(
            ring_base + at * row_bytes,
            m.s.tap_out + done * row_bytes,
            n * row_bytes,
            s.handle,
        ), "cuMemcpyDtoDAsync");
        done += n;
    }
}

/// Prompts or decode chains; bf16 logits of rows [head0, head0 + heads), or of each of several prompts' last row.
pub fn forward(m: *Model, k: *const kern.Kernels, s: Stream, chains: []const Chain, prompt: bool, head0: usize, heads: usize) !void {
    return forwardEx(m, k, s, chains, prompt, head0, heads, false);
}

pub fn forwardEx(m: *Model, k: *const kern.Kernels, s: Stream, chains: []const Chain, prompt: bool, head0: usize, heads: usize, skip_softcap: bool) !void {
    var rows: usize = 0;
    for (chains) |ch| {
        if (ch.tokens.len == 0 or ch.slot >= m.slots or ch.p0 + ch.tokens.len > m.context) return error.BadChain;
        if (ch.p0 + ch.tokens.len > m.caps[ch.slot]) return error.PastPages;
        if (!prompt and ch.tokens.len + c.sliding_window > ring) return error.BadWindow;
        for (ch.tokens) |t| if (t >= c.vocab) return error.InvalidMuseGlimmerToken;
        rows += ch.tokens.len;
    }
    if (rows > @as(usize, if (prompt) prompt_rows else round_rows) or (prompt and chains.len != 1 and (head0 != 0 or heads != chains.len))) return error.BadWindow;
    if (chains.len > round_rows or heads > round_rows or head0 + heads > rows) return error.BadWindow;

    try uploadMeta(m, s, chains, rows);

    // Single-chain decode/verify (rows 1..16): replay slot-independent CUDA graph.
    const use_graph = !prompt and !skip_softcap and chains.len == 1 and head0 == 0 and heads == rows and rows <= 16;
    if (use_graph) {
        const ch = chains[0];
        try m.d.check(m.d.api.cuMemcpyDtoDAsync_v2(m.s.cur_pt, m.tableOf(ch.slot), m.perSlot() * 4, s.handle), "cuMemcpyDtoDAsync");
        if (m.graphs[rows] == null or m.graph_taps != m.n_taps) {
            if (m.graph_taps != m.n_taps) m.clearGraphs();
            // Warm up once before capturing
            try forwardBody(m, k, s, chains, rows, false, 0, rows, true, false);
            try s.synchronize();
            try cuda.graph.beginCapture(s, .thread_local);
            forwardBody(m, k, s, chains, rows, false, 0, rows, true, false) catch |err| {
                if (cuda.graph.endCapture(s)) |g| {
                    var gg = g;
                    gg.deinit();
                } else |_| {}
                return err;
            };
            var g = try cuda.graph.endCapture(s);
            defer g.deinit();
            m.graphs[rows] = try g.instantiate();
            m.graph_taps = m.n_taps;
            // Warm-up already computed this round outputs and staged tap_out; scatter taps and return!
            try scatterTaps(m, s, ch);
            return;
        }
        try m.graphs[rows].?.launchOn(s);
        try scatterTaps(m, s, ch);
        return;
    }

    try forwardBody(m, k, s, chains, rows, prompt, head0, heads, false, skip_softcap);
}

fn forwardBody(m: *const Model, k: *const kern.Kernels, s: Stream, chains: []const Chain, rows: usize, prompt: bool, head0: usize, heads: usize, graphed: bool, skip_softcap: bool) !void {
    const p: Pass = .{ .m = m, .k = k, .s = s, .chains = chains, .rows = rows, .prompt = prompt, .graphed = graphed };
    const x = m.s;
    const w = m.w;
    const cfg = &w.config;

    // 1. Embeddings + weight-less RMSNorm (MuseGlimmerTextNormedEmbedding)
    if (w.embed_nvfp4) |e| {
        try k.embedNvfp4(s, x.ids, e.codes, e.scales, e.scale2, x.r, rows, c.hidden);
    } else {
        try k.embed.bf16(s, x.ids, w.embed_bf16, x.r, rows, c.hidden);
    }
    try k.norms.rms(s, x.r, .bf16, null, x.h, .bf16, rows, c.hidden, cfg.rms_norm_eps);
    // 1b. A prompt chunk's image rows replace their placeholders' embeddings (the tower ends in the same norm)
    if (prompt and chains.len == 1) if (chains[0].images) |im| try vision.spliceRows(m.d, s, im.rows, x.h, c.hidden, im.copies);

    const qw = w.q_width;
    const kvw = w.kv_width;
    const inter = w.inter;
    const q_raw = x.wide;
    const k_raw = q_raw + rows * qw * 2;
    const v_raw = k_raw + rows * kvw * 2;
    const g_raw = v_raw + rows * kvw * 2;
    const qkvg_w = 2 * qw + 2 * kvw;
    const mg = x.wide;
    const mu = x.wide + rows * inter * 2;

    // One-term W4A4 gate|up, static input_scale (TF_MG_MLP4=prompt or gate_up); the default is two-term (ffn2).
    const mlp4 = k.w4a4 != null and (k.mlp4 == .gate_up or (prompt and k.mlp4 == .prompt));
    var full_at: usize = 0;
    var sliding_at: usize = 0;
    var pre_q2 = false;
    for (w.layers, 0..) |l, li| {
        // Pre-attention centered RMSNorm (on layers > 0, the previous layer's post-FFN norm and residual add ran it)
        if (li == 0) {
            try k.norms.rms(s, x.h, .bf16, l.input_norm, x.x, .bf16, rows, c.hidden, cfg.rms_norm_eps);
        } else {
            if (m.n_taps > 0) {
                if (graphed) {
                    if (std.mem.indexOfScalar(u32, m.taps[0..m.n_taps], @intCast(li - 1))) |ti| {
                        const h_bytes: usize = c.hidden * 2;
                        const cp: cuda.abi.Memcpy2D = .{
                            .src = x.h,
                            .src_pitch = h_bytes,
                            .dst = x.tap_out + ti * h_bytes,
                            .dst_pitch = m.tapRowBytes(),
                            .width = h_bytes,
                            .height = rows,
                        };
                        try m.d.check(m.d.api.cuMemcpy2DAsync_v2(&cp, s.handle), "cuMemcpy2DAsync");
                    }
                } else {
                    try recordTap(m, s, chains, li - 1, x.h);
                }
            }
        }

        // [q|gate] two-term W4A4 + [k|v] W4A16 when TF_MG_ATTN4 splits (qg/qgo), else one [q|gate|k|v] prompt GEMM.
        const use_qg = k.attn4.splits() and k.w4a4 != null and l.qg != null and l.kv != null and l.qg.? == .nvfp4 and kern.W4a4.eligible2(l.qg.?.nvfp4);
        const one = if (prompt and !use_qg) l.qkvg else null;
        var ld: [4]usize = .{ qw, kvw, kvw, qw };
        var at: [4]u64 = .{ q_raw, k_raw, v_raw, g_raw };
        if (use_qg) {
            if (!pre_q2) try k.w4a4.?.quantize2(s, x.x, c.hidden, c.hidden, rows, x.q4_codes, x.q4_scales, x.q4_inv);
            try k.w4a4.?.rows2Pre(s, l.qg.?.nvfp4, x.q4_codes, x.q4_scales, x.q4_inv, l.qg.?.nvfp4.scale, x.wide, rows);
            // [k | v] past [q | gate]: a round of several attention groups reads it after the first group wrote x.att
            const kv = x.wide + rows * 2 * qw * 2;
            try p.project(if (prompt) l.kv.? else try sliced(l.kv.?, l.k), x.x, kv, rows);
            ld = .{ 2 * qw, 2 * kvw, 2 * kvw, 2 * qw };
            at = .{ x.wide, kv, kv + kvw * 2, x.wide + qw * 2 };
        } else if (one) |f| {
            try p.attnProject(f, true, x.x, x.wide, rows);
            ld = @splat(qkvg_w);
            at = .{ x.wide, x.wide + 2 * qw * 2, x.wide + (2 * qw + kvw) * 2, x.wide + qw * 2 };
        } else if (!prompt and l.qg != null and l.kv != null) {
            const kv = x.wide + rows * 2 * qw * 2;
            try p.project(try sliced(l.qg.?, l.q), x.x, x.wide, rows);
            try p.project(try sliced(l.kv.?, l.k), x.x, kv, rows);
            ld = .{ 2 * qw, 2 * kvw, 2 * kvw, 2 * qw };
            at = .{ x.wide, kv, kv + kvw * 2, x.wide + qw * 2 };
        } else {
            try p.projectMany(&.{ l.q, l.gate }, x.x, &.{ q_raw, g_raw }, rows);
            try p.projectMany(&.{ l.k, l.v }, x.x, &.{ k_raw, v_raw }, rows);
        }

        // QK-norm (q * 3.87, k * 1.0) + RoPE (sliding) or NoPE (full) + cache write + attention
        const src: cuda.qk_rows.Src = .{
            .q = at[0],
            .q_ld = @intCast(ld[0]),
            .q_hs = c.head_dim,
            .k = at[1],
            .k_ld = @intCast(ld[1]),
            .k_hs = c.head_dim,
            .v = at[2],
            .v_ld = @intCast(ld[2]),
            .v_hs = c.head_dim,
        };
        const ag: ?u64 = if (prompt) at[3] else null;
        if (!l.sliding and m.kv_fmt != .bf16) {
            try p.fullAttnKv8(full_at, src, ag, ld[3]);
            full_at += 1;
        } else {
            const qk_shape: cuda.qk_rows.Shape = .{
                .norms = w.qk_norms,
                .norms_bf16 = false,
                .inv = if (l.sliding) m.inv else null,
                .rot = if (l.sliding) c.head_dim else 0,
                .eps = cfg.rms_norm_eps,
                .round = false,
            };
            var qk_out: cuda.qk_rows.Out = .{
                .q = x.q,
                .k = x.kv,
                .v = x.kv + kvw * 2,
                .kv_ld = 2 * kvw,
            };
            if (l.sliding) {
                qk_out.kc = m.ringOf(sliding_at, false);
                qk_out.vc = m.ringOf(sliding_at, true);
                qk_out.len = ring;
            }
            try k.qk.rowsFrom(s, src, .{ .h = w.q_heads, .hk = w.kv_heads, .dim = c.head_dim }, qk_shape, x.pos, x.slot, qk_out, rows);
            if (l.sliding) {
                try p.slidingAttn(sliding_at, ag, ld[3]);
                sliding_at += 1;
            } else {
                try p.fullAttn(full_at, ag, ld[3]);
                full_at += 1;
            }
        }

        // Sigmoid gate + o_proj: per-head two-term W4A4 on layers > 0 (qg all rows, qgo decode); qgo prompt uses Pair2.
        const use_o_head2 = li > 0 and (k.attn4 == .qg or (!prompt and k.attn4 == .qgo)) and k.w4a4 != null and l.o == .nvfp4 and kern.W4a4.eligibleHead2(l.o.nvfp4);
        if (use_o_head2) {
            const o_in = if (ag == null) x.att else x.y;
            const o_gate: u64 = if (ag == null) at[3] else 0;
            try k.w4a4.?.oHead2(s, o_in, o_gate, ld[3], l.o.nvfp4, x.q4_codes, x.q4_scales, x.xs, x.o, rows);
        } else {
            if (ag == null) try k.act.outputGate(s, x.att, at[3], ld[3], c.head_dim, x.y, null, rows, w.q_heads, c.head_dim);
            try p.attnProject(l.o, false, x.y, x.o, rows);
        }
        // TF_MG_MLP4=two: post-attention norm, add and pre-FFN norm hand gate|up its two-term rows in one launch
        const two = if (k.mlp4 == .two and k.w4a4 != null) gateUpTwo(l) else null;
        if (two != null) {
            try k.w4a4.?.rmsAddRmsQuant2(s, x.o, l.post_attn_norm, cfg.post_norm_eps, x.h, l.pre_ffn_norm, x.h, null, rows, c.hidden, cfg.rms_norm_eps, x.q4_codes, x.q4_scales, x.q4_inv);
        } else {
            // (rms(o) -> r, then addRmsH(r, h) -> h, x, in one launch with the same bits)
            try k.norms.rmsAddRmsH(s, x.o, l.post_attn_norm, cfg.post_norm_eps, x.h, l.pre_ffn_norm, x.x, null, rows, c.hidden, cfg.rms_norm_eps);
        }

        // SwiGLU MLP + post-FFN centered RMSNorm (eps=1e-8) (2-way fused on NVFP4 decode; W4A4 as trained on prompts)
        const w4a4 = if (mlp4) mlpW4a4(l) else null;
        if (two) |gu| {
            // prompt or >16 verify rows: gate|up + SwiGLU + row_amax (x.xs scratch) -> 1-pass two-term down
            if ((prompt or rows > 16) and k.down4 == .two and l.mlp_down == .nvfp4 and kern.W4a4.eligible2(l.mlp_down.nvfp4)) {
                try k.w4a4.?.gateUp2RowsAmax(m.d, s, gu[0], gu[1], x.y, x.xs, x.q4_codes, x.q4_scales, x.q4_inv, rows);
                try k.w4a4.?.rows2Amax(s, l.mlp_down.nvfp4, x.y, x.xs, x.q4_codes, x.q4_scales, x.q4_inv, x.o, rows);
            } else {
                try k.w4a4.?.gateUp2Rows(s, gu[0], gu[1], x.y, x.q4_codes, x.q4_scales, x.q4_inv, rows);
                try p.mlpDown(l, rows);
            }
        } else if (w4a4) |ws| {
            if (k.mlp4 == .gate_up) {
                try k.w4a4.?.gateUp(s, x.x, ws[0], ws[1], x.y, x.q4_codes, x.q4_scales, rows);
                try p.project(l.mlp_down, x.y, x.o, rows);
            } else {
                // down stays W4A16 unless TF_MG_DOWN4 (one-term KL 0.035 / two-term 0.029 vs W4A16, 60 prompts)
                const d4 = k.down4 != .off;
                try k.w4a4.?.mlp(s, .static, x.x, ws[0], ws[1], if (d4) ws[2] else null, k.down4, x.y, x.q4_codes, x.q4_scales, x.q4_inv, x.o, rows);
                if (!d4) try p.project(l.mlp_down, x.y, x.o, rows);
            }
        } else try p.mlpW4a16(l, mg, mu, rows);
        // Post-FFN norm, residual add, and next input (or final) norm; fuse next two-term [q | gate] quant when active.
        const next_norm = if (li + 1 < w.layers.len) w.layers[li + 1].input_norm else w.final_norm_scaled;
        const next_qg = if (li + 1 < w.layers.len and k.attn4.splits() and k.w4a4 != null) blk: {
            const nl = w.layers[li + 1];
            break :blk nl.qg != null and nl.kv != null and nl.qg.? == .nvfp4 and kern.W4a4.eligible2(nl.qg.?.nvfp4);
        } else false;
        if (next_qg) {
            try k.w4a4.?.rmsAddRmsQuant2(s, x.o, l.post_ffn_norm, cfg.post_norm_eps, x.h, next_norm, x.h, x.x, rows, c.hidden, cfg.rms_norm_eps, x.q4_codes, x.q4_scales, x.q4_inv);
            pre_q2 = true;
        } else {
            try k.norms.rmsAddRmsH(s, x.o, l.post_ffn_norm, cfg.post_norm_eps, x.h, next_norm, x.x, null, rows, c.hidden, cfg.rms_norm_eps);
            pre_q2 = false;
        }
    }

    // Final residual add + standard RMSNorm (pre-scaled by output_multiplier): the last layer's fused norm ran it
    if (w.layers.len == 0) {
        try k.norms.rms(s, x.h, .bf16, w.final_norm_scaled, x.x, .bf16, rows, c.hidden, cfg.rms_norm_eps);
    }

    if (heads == 0) return;
    var hx = x.x + head0 * c.hidden * 2;
    if (prompt and chains.len > 1) {
        const row_b: usize = c.hidden * 2;
        var end: usize = 0;
        for (chains, 0..) |ch, j| {
            end += ch.tokens.len;
            try m.d.check(m.d.api.cuMemcpyDtoDAsync_v2(x.r + j * row_b, x.x + (end - 1) * row_b, row_b, s.handle), "cuMemcpyDtoDAsync");
        }
        hx = x.r;
    }
    if (k.mlp4 == .two and k.w4a4 != null and w.head == .nvfp4 and kern.W4a4.eligible2(w.head.nvfp4)) {
        try k.w4a4.?.rows2(s, w.head.nvfp4, hx, x.q4_codes, x.q4_scales, x.q4_inv, x.logits, heads);
    } else {
        try k.linear().decode(s, w.head, .{ .x = hx, .part = x.part }, x.logits, heads);
    }
    if (!skip_softcap) try k.act.softcap(s, x.logits, x.logits, heads, c.vocab, cfg.final_logit_softcapping);
}
