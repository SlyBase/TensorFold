//! What a run may use, resolved once at open; nothing below the engine reads the environment, it reads this.

const std = @import("std");
const Launcher = @import("launches.zig").Launcher;
const affine = @import("launches/affine.zig");
const exl3_w4a8 = @import("launches/exl3_w4a8.zig");
const exl3_fp8 = @import("launches/exl3_fp8.zig");
const flashnext_qsa = @import("launches/flashnext_qsa.zig");
const Caps = @import("caps.zig").Caps;

pub const Choice = enum { auto, on, off };
/// The prefill attention tile: `f32` keeps the one-row kernel.
pub const Attention = enum { auto, f32 };
/// One kernel family switched to its reference, apart from `kernels=reference` that switches them all.
pub const Pick = enum { auto, reference };
/// Opt-in EXL3 W4A8 INT8 prefill mode (off by default): `moe` enables MoE+shared, `on` enables MoE+shared+dense.
pub const Exl3Int8 = exl3_w4a8.Mode;
/// EXL3 n-gram PLE table format: `bf16` (default) or `q8` (`optional/ngram_embedding.q8.safetensors`).
pub const PleTable = enum { bf16, q8 };
/// Host n-gram PLE table I/O: `auto` uses `mmap` (keeps touched rows warm in page cache); `pread`/`direct` opt in.
pub const PleIo = enum { auto, mmap, pread, direct };
/// Opt-in EXL3 FP8 WMMA prefill mode (off by default): `dense` enables fused mixer dense, `on` adds standalone dense.
pub const Exl3Fp8 = exl3_fp8.Mode;
/// Opt-in load-quantized HC weights: `on` (per-128 sym int8 + fp32 scale), `q6` (per-32 affine 6-bit + fp16 scale/min).
pub const HcI8 = enum { off, on, q6 };
/// DeltaNet recurrent state dtype: `f32` (default) or `f16` (halves state bytes and bandwidth).
pub const GdnState = enum { f32, f16 };
/// Opt-in gfx12 FP8 WMMA sparse union8 QSA prefill mode (`off` default; `on` enables FP8 union8 on gfx1201).
pub const QsaFp8 = flashnext_qsa.QsaFp8Mode;
/// Opt-in EXL3 head screen: `on` scores decode rounds of at most 4 rows with a 2-bit copy, best blocks exact.
pub const HeadScreen = enum { off, on };

/// MTP drafting: `--mtp-drafts` and `--mtp-confidence`.
pub const Mtp = struct { drafts: u8 = 3, confidence: f64 = 0.3 };

/// A path a rank reads locally (it never travels with the policy).
pub const Path = struct {
    buf: [160]u8 = @splat(0),

    pub fn slice(p: *const Path) ?[]const u8 {
        const n = std.mem.indexOfScalar(u8, &p.buf, 0) orelse p.buf.len;
        return if (n == 0) null else p.buf[0..n];
    }

    fn set(p: *Path, text: []const u8) error{BadValue}!void {
        if (text.len >= p.buf.len) return error.BadValue;
        p.buf = @splat(0);
        @memcpy(p.buf[0..text.len], text);
    }
};

pub const Policy = struct {
    /// Where sparse-attention KV blocks live: all on device (default, zero overhead), mapped host RAM, or NVMe-backed.
    pub const KvTier = enum { device, host, nvme };
    /// Device KV on pages of one shared pool (HIP virtual memory): `auto` when the asked streams' windows do not fit.
    pub const KvPages = enum { auto, on, off };

    matrix: Choice = .auto,
    attention: Attention = .auto,
    kernels: Pick = .auto,
    graphs: Choice = .auto,
    /// Reference kernels one at a time: decode stream tile, prefill GEMM tile, fused decode tails.
    stream: Pick = .auto,
    gemm: Pick = .auto,
    fuse: Pick = .auto,
    /// Opt-in EXL3 W4A8 INT8 prefill adapter (off by default, bound at load on gfx1201).
    exl3_int8: Exl3Int8 = .off,
    /// EXL3 n-gram PLE table format (`bf16` default) and host I/O mode (`auto` default), resolved once at load.
    ple_table: PleTable = .bf16,
    ple_io: PleIo = .auto,
    /// Opt-in EXL3 FP8 WMMA prefill adapter (off by default, bound at load on gfx1201).
    exl3_fp8: Exl3Fp8 = .off,
    /// Opt-in load-quantized INT8 HC weights (off by default, resolved once at load).
    hc_i8: HcI8 = .off,
    /// Opt-in 16-bit DeltaNet recurrent state (f32 default, f16 halves state bytes/bandwidth).
    gdn_state: GdnState = .f32,
    /// Sparse KV placement (`device`: flat device KV, zero overhead; `host`: mapped host LRU; `nvme`: O_DIRECT file).
    kv: KvTier = .device,
    /// KV ranges backed by a shared page pool as streams grow (`auto`: when flat KV admits too few). Local.
    kv_pages: KvPages = .auto,
    /// Recent token window kept resident on device in tiered KV mode (default 4096 tokens = 1024 blocks). Local.
    kv_window: u32 = 4096,
    /// Hot block cache slots per sparse layer per stream on device in tiered KV mode (default 1600). Local.
    kv_hot_blocks: u32 = 1600,
    /// Host RAM budget (MiB) for tiered KV LRU (0: auto). Local to a rank.
    kv_host_mib: u32 = 0,
    /// Directory for per-stream O_DIRECT NVMe KV block files when `kv=nvme` (empty: /tmp). Local to a rank.
    kv_dir: Path = .{},
    /// Planted test fault: corrupt cold logical block id on cold readback (-1: off). Local to a rank.
    kv_corrupt_block: i32 = -1,
    /// Opt-in gfx12 FP8 WMMA sparse union8 QSA prefill adapter (off by default, bound at load on gfx1201).
    qsa_fp8: QsaFp8 = .off,
    /// Opt-in EXL3 head screen (off by default, built at load on gfx12).
    head_screen: HeadScreen = .off,
    prefill_step: u32 = 1024,
    /// Prompt rows a chunk while other streams decode: a multiple of 64 dividing 1024 (the idle chunk).
    fill_rows: u32 = 512,
    /// gfx12's matrix prompt tiles (TF_HIP_GFX12_WMMA=1): faster, but they change a prompt's bytes, so off by default.
    gfx12_wmma: bool = false,
    /// Least rows of an idle prompt's first (remainder) chunk, hiding the next n-gram gather (0: a full first chunk).
    prefill_ramp: u32 = 2048,
    /// Set from the serve flags, not keys: rank 0's travel to the other ranks.
    mtp: Mtp = .{},
    /// Snapshots the radix prompt cache keeps (`--checkpoint-slots`).
    slots: u32 = 8,
    /// Rank whose graph capture fails on purpose, for the tests of the fallback (-1: none). Local to a rank.
    graph_fail: i32 = -1,
    /// The RCCL library to load first. Local to a rank.
    rccl_lib: Path = .{},

    pub const Error = error{ UnknownKey, BadValue, StepNotAligned };

    /// The defaults of a GPU serving alone (`ranks` 1): RDNA 3.5 iGPUs and RDNA 4 cards take larger chunks.
    pub fn forCaps(caps: Caps, ranks: u32) Policy {
        if (ranks != 1) return .{};
        return .{ .prefill_step = switch (caps.generation) {
            .rdna4 => 8192,
            .rdna3_5 => 4096,
            else => 1024,
        } };
    }

    /// Whether the decode stream tile is on.
    pub fn streamOn(p: *const Policy) bool {
        return p.kernels != .reference and p.stream != .reference;
    }

    /// Whether the prefill GEMM tile (not the reference block tile) takes the products.
    pub fn gemmOn(p: *const Policy) bool {
        return p.kernels != .reference and p.gemm != .reference;
    }

    /// Whether decode.hip's merged launches are on.
    pub fn fused(p: *const Policy) bool {
        return p.kernels != .reference and p.fuse != .reference;
    }

    /// What the kernel launches choose under this policy.
    pub fn choices(p: *const Policy) Launcher.Choices {
        const matrix: affine.Matrix = switch (p.matrix) {
            .auto => .auto,
            .on => .on,
            .off => .off,
        };
        return .{
            .fuse = p.fused(),
            .wide = p.wideAttention(),
            .products = .{ .matrix = matrix, .stream = p.streamOn(), .gemm = p.gemmOn(), .gfx12 = p.gfx12_wmma },
            .exl3_int8 = if (p.kernels == .reference) .off else p.exl3_int8,
            .exl3_fp8 = if (p.kernels == .reference) .off else p.exl3_fp8,
            .hc_i8 = p.kernels != .reference and p.hc_i8 != .off,
            .gdn_state_f16 = p.kernels != .reference and p.gdn_state == .f16,
            .qsa_fp8 = if (p.kernels == .reference) .off else p.qsa_fp8,
        };
    }

    /// Whether the 64-row prefill attention tile is on.
    pub fn wideAttention(p: *const Policy) bool {
        return p.attention != .f32;
    }

    /// Whether rounds replay captured graphs, on one rank or a group: only `graphs=off` turns them off.
    pub fn graphsOn(p: *const Policy) bool {
        return p.graphs != .off;
    }

    /// Whether rank `rank` declines its captures on purpose (`graph_fail`), to check that every rank falls back.
    pub fn failsCapture(p: *const Policy, rank: usize) bool {
        return p.graph_fail >= 0 and @as(usize, @intCast(p.graph_fail)) == rank;
    }

    /// Applies `key=value,key=value` (`--policy`'s and TF_POLICY's syntax) over this policy, all of it or none.
    pub fn apply(p: *Policy, text: []const u8) Error!void {
        var next = p.*;
        var it = std.mem.tokenizeAny(u8, text, ", ");
        while (it.next()) |pair| {
            const eq = std.mem.indexOfScalar(u8, pair, '=') orelse return error.BadValue;
            try next.set(pair[0..eq], pair[eq + 1 ..]);
        }
        if (next.prefill_step == 0 or next.prefill_step % 64 != 0) return error.StepNotAligned;
        if (next.fill_rows == 0 or next.fill_rows % 64 != 0 or 1024 % next.fill_rows != 0) return error.StepNotAligned;
        if (next.prefill_ramp % 64 != 0) return error.StepNotAligned;
        p.* = next;
    }

    fn set(p: *Policy, key: []const u8, value: []const u8) Error!void {
        const eql = std.mem.eql;
        if (eql(u8, key, "matrix")) p.matrix = try parseEnum(Choice, value) else if (eql(u8, key, "attention")) p.attention = try parseEnum(Attention, value) else if (eql(u8, key, "kernels")) p.kernels = try parseEnum(Pick, value) else if (eql(u8, key, "graphs")) p.graphs = try parseEnum(Choice, value) else if (eql(u8, key, "stream")) p.stream = try parseEnum(Pick, value) else if (eql(u8, key, "gemm")) p.gemm = try parseEnum(Pick, value) else if (eql(u8, key, "fuse")) p.fuse = try parseEnum(Pick, value) else if (eql(u8, key, "exl3_int8")) p.exl3_int8 = try parseEnum(Exl3Int8, value) else if (eql(u8, key, "exl3_fp8")) p.exl3_fp8 = try parseEnum(Exl3Fp8, value) else if (eql(u8, key, "hc_i8")) p.hc_i8 = try parseEnum(HcI8, value) else if (eql(u8, key, "gdn_state")) p.gdn_state = try parseEnum(GdnState, value) else if (eql(u8, key, "qsa_fp8")) p.qsa_fp8 = try parseEnum(QsaFp8, value) else if (eql(u8, key, "head_screen")) p.head_screen = try parseEnum(HeadScreen, value) else if (eql(u8, key, "ple_table")) p.ple_table = try parseEnum(PleTable, value) else if (eql(u8, key, "ple_io")) p.ple_io = try parseEnum(PleIo, value) else if (eql(u8, key, "prefill_step")) {
            p.prefill_step = std.fmt.parseInt(u32, value, 10) catch return error.BadValue;
        } else if (eql(u8, key, "fill_rows")) {
            p.fill_rows = std.fmt.parseInt(u32, value, 10) catch return error.BadValue;
        } else if (eql(u8, key, "prefill_ramp")) {
            p.prefill_ramp = std.fmt.parseInt(u32, value, 10) catch return error.BadValue;
        } else if (eql(u8, key, "graph_fail")) {
            p.graph_fail = std.fmt.parseInt(i32, value, 10) catch return error.BadValue;
        } else if (eql(u8, key, "rccl_lib")) {
            try p.rccl_lib.set(value);
        } else if (eql(u8, key, "kv")) {
            p.kv = try parseEnum(KvTier, value);
        } else if (eql(u8, key, "kv_pages")) {
            p.kv_pages = try parseEnum(KvPages, value);
        } else if (eql(u8, key, "kv_window")) {
            p.kv_window = std.fmt.parseInt(u32, value, 10) catch return error.BadValue;
            if (p.kv_window < 64 or p.kv_window % 64 != 0) return error.BadValue;
        } else if (eql(u8, key, "kv_hot_blocks")) {
            p.kv_hot_blocks = std.fmt.parseInt(u32, value, 10) catch return error.BadValue;
        } else if (eql(u8, key, "kv_host_mib")) {
            p.kv_host_mib = std.fmt.parseInt(u32, value, 10) catch return error.BadValue;
        } else if (eql(u8, key, "kv_dir")) {
            try p.kv_dir.set(value);
        } else if (eql(u8, key, "kv_corrupt_block")) {
            p.kv_corrupt_block = std.fmt.parseInt(i32, value, 10) catch return error.BadValue;
        } else return error.UnknownKey;
    }

    fn parseEnum(comptime E: type, value: []const u8) Error!E {
        return std.meta.stringToEnum(E, value) orelse error.BadValue;
    }

    /// One line for the start-up log and server info; default and local fields are left out of the keys.
    pub fn format(p: Policy, w: *std.Io.Writer) std.Io.Writer.Error!void {
        try w.print("matrix={t},attention={t},kernels={t},graphs={t},prefill_step={d},fill_rows={d}", .{ p.matrix, p.attention, p.kernels, p.graphs, p.prefill_step, p.fill_rows });
        if (p.stream != .auto) try w.print(",stream={t}", .{p.stream});
        if (p.gemm != .auto) try w.print(",gemm={t}", .{p.gemm});
        if (p.fuse != .auto) try w.print(",fuse={t}", .{p.fuse});
        if (p.gfx12_wmma) try w.writeAll(",gfx12_wmma=1");
        if (p.exl3_int8 != .off) try w.print(",exl3_int8={t}", .{p.exl3_int8});
        if (p.ple_table != .bf16) try w.print(",ple_table={t}", .{p.ple_table});
        if (p.ple_io != .auto) try w.print(",ple_io={t}", .{p.ple_io});
        if (p.exl3_fp8 != .off) try w.print(",exl3_fp8={t}", .{p.exl3_fp8});
        if (p.hc_i8 != .off) try w.print(",hc_i8={t}", .{p.hc_i8});
        if (p.gdn_state != .f32) try w.print(",gdn_state={t}", .{p.gdn_state});
        if (p.kv != .device) try w.print(",kv={t}", .{p.kv});
        if (p.kv_pages != .auto) try w.print(",kv_pages={t}", .{p.kv_pages});
        if (p.qsa_fp8 != .off) try w.print(",qsa_fp8={t}", .{p.qsa_fp8});
        if (p.head_screen != .off) try w.print(",head_screen={t}", .{p.head_screen});
        if (p.prefill_ramp != 2048) try w.print(",prefill_ramp={d}", .{p.prefill_ramp});
        if (p.graph_fail >= 0) try w.print(",graph_fail={d}", .{p.graph_fail});
        if (p.rccl_lib.slice()) |path| try w.print(",rccl_lib={s}", .{path});
        try w.print("; mtp drafts {d} under {d}, {d} snapshots", .{ p.mtp.drafts, p.mtp.confidence, p.slots });
    }

    pub const word_count = 8;

    /// The policy as a fixed set of words, for rank 0 to send and every rank to use the same.
    pub fn words(p: Policy) [word_count]u32 {
        const conf: u64 = @bitCast(p.mtp.confidence);
        const pack = [_]u32{
            @backingInt(p.matrix),    @backingInt(p.attention), @backingInt(p.kernels),  @backingInt(p.graphs),
            @backingInt(p.stream),    @backingInt(p.gemm),      @backingInt(p.fuse),     @backingInt(p.exl3_int8),
            @backingInt(p.ple_table), @backingInt(p.ple_io),    @backingInt(p.exl3_fp8), @backingInt(p.kv),
            @backingInt(p.hc_i8),     @backingInt(p.gdn_state),
        };
        var nibbles: [2]u32 = .{ 0, 0 };
        for (pack, 0..) |v, i| nibbles[i / 8] |= v << @intCast(4 * (i % 8));
        return .{ nibbles[0], nibbles[1] | @as(u32, p.mtp.drafts) << 24, p.prefill_step, @truncate(conf), @intCast(conf >> 32), p.slots, p.fill_rows, @backingInt(p.qsa_fp8) | @as(u32, @backingInt(p.head_screen)) << 8 | @as(u32, @intFromBool(p.gfx12_wmma)) << 12 | (p.prefill_ramp / 64) << 16 };
    }

    /// `local` with every field rank 0 sent; a rank keeps its own graph fault and library path.
    pub fn fromWords(w: [word_count]u32, local: Policy) Policy {
        var p = local;
        var vals: [14]u32 = undefined;
        for (&vals, 0..) |*v, i| v.* = (w[i / 8] >> @intCast(4 * (i % 8))) & 0xf;
        p.matrix = @fromBackingInt(@intCast(vals[0]));
        p.attention = @fromBackingInt(@intCast(vals[1]));
        p.kernels = @fromBackingInt(@intCast(vals[2]));
        p.graphs = @fromBackingInt(@intCast(vals[3]));
        p.stream = @fromBackingInt(@intCast(vals[4]));
        p.gemm = @fromBackingInt(@intCast(vals[5]));
        p.fuse = @fromBackingInt(@intCast(vals[6]));
        p.exl3_int8 = @fromBackingInt(@intCast(vals[7]));
        p.ple_table = @fromBackingInt(@intCast(vals[8]));
        p.ple_io = @fromBackingInt(@intCast(vals[9]));
        p.exl3_fp8 = @fromBackingInt(@intCast(vals[10]));
        p.kv = @fromBackingInt(@intCast(vals[11]));
        p.hc_i8 = @fromBackingInt(@intCast(vals[12]));
        p.gdn_state = @fromBackingInt(@intCast(vals[13]));
        p.gfx12_wmma = ((w[7] >> 12) & 1) != 0;
        p.qsa_fp8 = @fromBackingInt(@intCast(w[7] & 0xff));
        p.head_screen = @fromBackingInt(@intCast((w[7] >> 8) & 0xf));
        p.prefill_ramp = (w[7] >> 16) * 64;
        p.mtp = .{ .drafts = @truncate(w[1] >> 24), .confidence = @bitCast(@as(u64, w[3]) | @as(u64, w[4]) << 32) };
        p.prefill_step = w[2];
        p.slots = w[5];
        p.fill_rows = w[6];
        return p;
    }

    /// Where TF_POLICY and TF_HIP_GFX12_WMMA are read from, once, at resolution.
    pub const Env = struct {
        /// Read the process's variables after `vars`.
        process: bool = false,
        vars: []const [2][]const u8 = &.{},

        pub const none: Env = .{};
        pub const current: Env = .{ .process = true };

        fn get(e: Env, name: [:0]const u8) ?[]const u8 {
            for (e.vars) |v| if (std.mem.eql(u8, v[0], name)) return v[1];
            if (!e.process) return null;
            return std.mem.span(std.c.getenv(name.ptr) orelse return null);
        }
    };

    /// What resolution found besides the flags (TF_POLICY), for the start-up line.
    pub const Notes = struct {
        buf: [768]u8 = undefined,
        len: usize = 0,

        pub fn add(n: *Notes, comptime fmt: []const u8, args: anytype) void {
            const out = std.fmt.bufPrint(n.buf[n.len..], fmt, args) catch return;
            n.len += out.len;
        }

        pub fn text(n: *const Notes) []const u8 {
            return n.buf[0..n.len];
        }
    };

    /// The policy: defaults, `flags` (`--policy`), TF_POLICY, then TF_HIP_GFX12_WMMA; `notes` says when they acted.
    pub fn resolve(flags: []const u8, env: Env, notes: *Notes) Error!Policy {
        return resolveFrom(.{}, flags, env, notes);
    }

    /// `resolve` over `base` (a GPU's defaults) in place of the plain defaults.
    pub fn resolveFrom(base: Policy, flags: []const u8, env: Env, notes: *Notes) Error!Policy {
        var p = base;
        try p.apply(flags);
        if (env.get("TF_POLICY")) |text| {
            notes.add("TF_POLICY={s}; ", .{text});
            try p.apply(text);
        }
        if (env.get("TF_HIP_GFX12_WMMA")) |text| if (text.len != 0) {
            notes.add("TF_HIP_GFX12_WMMA={s}; ", .{text});
            p.gfx12_wmma = if (std.mem.eql(u8, text, "1")) true else if (std.mem.eql(u8, text, "0")) false else return error.BadValue;
        };
        return p;
    }
};

/// The next chunk down from `rows` toward the fallback's `small`: half of it on 64 rows, never under `small`.
pub fn halve(rows: usize, small: usize) usize {
    return @max(small, std.mem.alignBackward(usize, rows / 2, 64));
}

/// Whether the smaller chunk admits more of `want` streams than the larger's in `room`, after the `slots` bytes.
pub fn narrows(room: u64, slots: u64, larger: u64, smaller: u64, per: u64, want: u64) bool {
    return @min(want, (room -| slots -| smaller) / per) > @min(want, (room -| slots -| larger) / per);
}

test "apply sets fields and refuses what it does not know" {
    var p: Policy = .{};
    try p.apply("matrix=off, kernels=reference,prefill_step=2048");
    try std.testing.expectEqual(Choice.off, p.matrix);
    try std.testing.expectEqual(Pick.reference, p.kernels);
    try std.testing.expectEqual(@as(u32, 2048), p.prefill_step);
    try std.testing.expectError(error.UnknownKey, p.apply("wmma=on"));
    try std.testing.expectError(error.UnknownKey, p.apply("mtp_drafts=2"));
    try std.testing.expectError(error.BadValue, p.apply("matrix=maybe"));
    try std.testing.expectError(error.StepNotAligned, p.apply("prefill_step=1000"));
    try std.testing.expectError(error.StepNotAligned, p.apply("prefill_ramp=1000"));
    try p.apply("fill_rows=256");
    try std.testing.expectEqual(@as(u32, 256), p.fill_rows);
    for ([_][]const u8{ "fill_rows=0", "fill_rows=100", "fill_rows=384", "fill_rows=2048" }) |bad| try std.testing.expectError(error.StepNotAligned, p.apply(bad));
    try std.testing.expectEqual(@as(u32, 256), p.fill_rows);
}

test "RDNA 3.5 iGPUs and RDNA 4 cards default to larger prompt chunks and every flag still overrides" {
    var notes: Policy.Notes = .{};
    const igpu = Policy.forCaps(Caps.of("gfx1151").?, 1);
    try std.testing.expectEqual(@as(u32, 4096), igpu.prefill_step);
    try std.testing.expectEqual(@as(u32, 8192), Policy.forCaps(Caps.of("gfx1201").?, 1).prefill_step);
    try std.testing.expectEqual(@as(u32, 1024), Policy.forCaps(Caps.of("gfx1201").?, 2).prefill_step);
    try std.testing.expectEqual(@as(u32, 1024), Policy.forCaps(Caps.of("gfx1100").?, 1).prefill_step);
    // a group keeps 1024: the larger chunk's scratch has no fallback agreed across ranks
    try std.testing.expectEqual(@as(u32, 1024), Policy.forCaps(Caps.of("gfx1151").?, 2).prefill_step);
    try std.testing.expectEqual(@as(u32, 4096), (try Policy.resolveFrom(igpu, "", .none, &notes)).prefill_step);
    try std.testing.expectEqual(@as(u32, 1024), (try Policy.resolveFrom(igpu, "prefill_step=1024", .none, &notes)).prefill_step);
    const env: Policy.Env = .{ .vars = &.{.{ "TF_POLICY", "prefill_step=2048" }} };
    try std.testing.expectEqual(@as(u32, 2048), (try Policy.resolveFrom(igpu, "", env, &notes)).prefill_step);
}

test "a policy survives its words" {
    var p: Policy = .{ .mtp = .{ .drafts = 2, .confidence = 0.25 }, .slots = 4, .graph_fail = 1 };
    try p.apply("matrix=on,attention=f32,graphs=off,fuse=reference,exl3_int8=moe,exl3_fp8=dense,qsa_fp8=on,fill_rows=128,ple_table=q8,ple_io=mmap,prefill_ramp=1024");
    try std.testing.expectEqual(PleTable.q8, p.ple_table);
    try std.testing.expectEqual(PleIo.mmap, p.ple_io);
    try std.testing.expectError(error.BadValue, p.apply("ple_table=int4"));
    try std.testing.expectError(error.BadValue, p.apply("ple_io=o_direct"));
    const back = Policy.fromWords(p.words(), .{ .graph_fail = 1 });
    try std.testing.expectEqualDeep(p, back);
    try std.testing.expectEqual(Exl3Int8.off, (Policy{}).exl3_int8);
    try std.testing.expectEqual(Exl3Fp8.off, (Policy{}).exl3_fp8);
    try std.testing.expectEqual(QsaFp8.off, (Policy{}).qsa_fp8);
    try std.testing.expectEqual(Exl3Int8.moe, back.choices().exl3_int8);
    try std.testing.expectEqual(Exl3Fp8.dense, back.choices().exl3_fp8);
    try std.testing.expectEqual(QsaFp8.on, back.choices().qsa_fp8);
    try p.apply("kernels=reference");
    try std.testing.expectEqual(Exl3Int8.off, p.choices().exl3_int8);
    try std.testing.expectEqual(Exl3Fp8.off, p.choices().exl3_fp8);
    try std.testing.expectEqual(QsaFp8.off, p.choices().qsa_fp8);
}

test "TF_POLICY speaks after the flags, and the reference switches" {
    var notes: Policy.Notes = .{};
    const env: Policy.Env = .{ .vars = &.{.{ "TF_POLICY", "matrix=on,stream=reference,attention=f32,graphs=off" }} };
    const p = try Policy.resolve("matrix=off", env, &notes);
    try std.testing.expectEqual(Choice.on, p.matrix);
    try std.testing.expect(!p.streamOn() and p.gemmOn() and p.fused() and !p.wideAttention());
    try std.testing.expect(!p.graphsOn());
    try std.testing.expect(std.mem.indexOf(u8, notes.text(), "TF_POLICY=") != null);
    var reference: Policy = .{};
    try reference.apply("kernels=reference");
    try std.testing.expect(!reference.streamOn() and !reference.gemmOn() and !reference.fused());
}

test "graphs are on at any world size unless the policy turns them off" {
    var p: Policy = .{};
    try std.testing.expect(p.graphsOn());
    try p.apply("graphs=on");
    try std.testing.expect(p.graphsOn());
    try p.apply("graphs=off");
    try std.testing.expect(!p.graphsOn());
}

test "TF_HIP_GFX12_WMMA turns gfx12's matrix prompt tiles on, only as 1, and they stay off by default" {
    var notes: Policy.Notes = .{};
    try std.testing.expect(!(try Policy.resolve("", .none, &notes)).gfx12_wmma);
    try std.testing.expect(!(try Policy.resolve("", .{ .vars = &.{.{ "TF_HIP_GFX12_WMMA", "" }} }, &notes)).gfx12_wmma);
    try std.testing.expect(!(try Policy.resolve("", .{ .vars = &.{.{ "TF_HIP_GFX12_WMMA", "0" }} }, &notes)).gfx12_wmma);
    const on = try Policy.resolve("", .{ .vars = &.{.{ "TF_HIP_GFX12_WMMA", "1" }} }, &notes);
    try std.testing.expect(on.gfx12_wmma and on.choices().products.gfx12);
    try std.testing.expect(!(Policy{}).choices().products.gfx12);
    try std.testing.expectError(error.BadValue, Policy.resolve("", .{ .vars = &.{.{ "TF_HIP_GFX12_WMMA", "on" }} }, &notes));
}

test "a chunk halves on 64 rows down to the fallback and no further" {
    try std.testing.expectEqual(@as(usize, 4096), halve(8192, 1024));
    try std.testing.expectEqual(@as(usize, 1024), halve(2048, 1024));
    try std.testing.expectEqual(@as(usize, 1024), halve(1024, 1024));
    try std.testing.expectEqual(@as(usize, 1472), halve(3000, 1024));
}

test "tiered KV policy keys parse, validate alignment, and survive words round-trip" {
    var p: Policy = .{};
    try std.testing.expectEqual(Policy.KvTier.device, p.kv);
    try p.apply("kv=nvme,kv_window=256,kv_hot_blocks=0,kv_host_mib=32,kv_dir=/tmp,kv_corrupt_block=3");
    try std.testing.expectEqual(Policy.KvTier.nvme, p.kv);
    try std.testing.expectEqual(@as(u32, 256), p.kv_window);
    try std.testing.expectEqual(@as(u32, 0), p.kv_hot_blocks);
    try std.testing.expectEqual(@as(u32, 32), p.kv_host_mib);
    try std.testing.expectEqualStrings("/tmp", p.kv_dir.slice().?);
    try std.testing.expectEqual(@as(i32, 3), p.kv_corrupt_block);
    const back = Policy.fromWords(p.words(), .{});
    try std.testing.expectEqual(Policy.KvTier.nvme, back.kv);
    try std.testing.expectError(error.BadValue, p.apply("kv=tape"));
    try std.testing.expectError(error.BadValue, p.apply("kv_window=32"));
    try std.testing.expectError(error.BadValue, p.apply("kv_window=100"));
}

test "hc_i8 and gdn_state policy keys parse, survive words round-trip, and clear under kernels=reference" {
    var p: Policy = .{};
    try std.testing.expectEqual(HcI8.off, p.hc_i8);
    try std.testing.expectEqual(GdnState.f32, p.gdn_state);
    try p.apply("hc_i8=on,gdn_state=f16");
    try std.testing.expectEqual(HcI8.on, p.hc_i8);
    try std.testing.expectEqual(GdnState.f16, p.gdn_state);
    try std.testing.expect(p.choices().hc_i8);
    try std.testing.expect(p.choices().gdn_state_f16);
    const back = Policy.fromWords(p.words(), .{});
    try std.testing.expectEqual(HcI8.on, back.hc_i8);
    try std.testing.expectEqual(GdnState.f16, back.gdn_state);
    try p.apply("hc_i8=q6");
    try std.testing.expectEqual(HcI8.q6, p.hc_i8);
    try std.testing.expect(p.choices().hc_i8);
    try std.testing.expectEqual(HcI8.q6, Policy.fromWords(p.words(), .{}).hc_i8);
    try std.testing.expectError(error.BadValue, p.apply("hc_i8=fp8"));
    try std.testing.expectError(error.BadValue, p.apply("gdn_state=bf16"));
    try p.apply("kernels=reference");
    try std.testing.expect(!p.choices().hc_i8);
    try std.testing.expect(!p.choices().gdn_state_f16);
}

test "every packed policy key and the mtp draft count survive words together" {
    var p: Policy = .{ .mtp = .{ .drafts = 7, .confidence = 0.25 } };
    try p.apply("kv=host,hc_i8=q6,gdn_state=f16,qsa_fp8=on,exl3_fp8=dense,ple_io=mmap,head_screen=on");
    const back = Policy.fromWords(p.words(), .{});
    try std.testing.expectEqual(@as(u8, 7), back.mtp.drafts);
    try std.testing.expectEqual(Policy.KvTier.host, back.kv);
    try std.testing.expectEqual(HcI8.q6, back.hc_i8);
    try std.testing.expectEqual(GdnState.f16, back.gdn_state);
    try std.testing.expectEqual(QsaFp8.on, back.qsa_fp8);
    try std.testing.expectEqual(HeadScreen.on, back.head_screen);
    try std.testing.expectEqual(HeadScreen.off, Policy.fromWords((Policy{}).words(), .{}).head_screen);
}

test "a chunk narrows only when its scratch costs a stream the server asked for" {
    const gib: u64 = 1 << 30;
    // one stream asked, room for many either way: the larger chunk stays
    try std.testing.expect(!narrows(40 * gib, 0, 7 * gib, 2 * gib, 3 * gib, 1));
    // one stream fits only beside the smaller chunk's scratch
    try std.testing.expect(narrows(9 * gib, 0, 7 * gib, 2 * gib, 4 * gib, 1));
    // four asked: the larger chunk leaves three, the smaller four
    try std.testing.expect(narrows(20 * gib, 0, 7 * gib, 2 * gib, 4 * gib, 4));
    // four asked and four fit beside either
    try std.testing.expect(!narrows(30 * gib, 0, 7 * gib, 2 * gib, 4 * gib, 4));
    // neither fits one: nothing to gain
    try std.testing.expect(!narrows(3 * gib, 0, 7 * gib, 2 * gib, 4 * gib, 1));
}

test "the chunk fallback leaves the window plan slots' bytes off the room" {
    const gib: u64 = 1 << 30;
    // one stream fits beside either chunk's scratch: the larger stays
    try std.testing.expect(!narrows(13 * gib, 0, 7 * gib, 2 * gib, 4 * gib, 1));
    // the same room with the slots' bytes off it: one stream fits only beside the smaller chunk's scratch
    try std.testing.expect(narrows(13 * gib, 4 * gib, 7 * gib, 2 * gib, 4 * gib, 1));
    // the room was already tight for four with no slots: the subtraction stays a narrowing
    try std.testing.expect(narrows(20 * gib, 4 * gib, 7 * gib, 2 * gib, 4 * gib, 4));
}
