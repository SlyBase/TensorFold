//! Muse Glimmer's gfx12 attention under the contract: prefill, decode and verify each through merge, and kv_write.
const std = @import("std");
const hip = @import("hip");
const core = @import("core");
const controls = @import("hip_controls");
const rig_ = @import("contract_rig.zig");
const Profile = @import("contract_entry.zig").Profile;
const ref = @import("contract_mg_attn_ref.zig");
const fp8 = @import("contract_mg_attn_fp8.zig");

const c = core.contract.spec;
const g = core.contract.gates;
const mg = hip.mg_attention;

pub const Path = enum { prefill, decode, verify };
/// The launch of a path a planted control takes the place of: the attention kernel or the merge.
pub const Slot = enum { attend, merge };
pub const Plant = struct { symbol: [:0]const u8, slot: Slot, gate: g.Gate };
/// math: the prefill's products; f8mm is opt-in, i8mm serves the i8_wht cache.
pub const Case = struct { name: []const u8, path: Path, window: u32, gated: bool, cache: mg.Cache = .bf16, math: ref.Math = .bf16, plant: ?Plant = null };

/// Each path at full and 2,048-key windows on both caches, then the controls: each turns on one Exact fault.
pub const cases = [_]Case{
    .{ .name = "hip mg_attn prefill (full)", .path = .prefill, .window = 0, .gated = false },
    .{ .name = "hip mg_attn prefill (full, gate)", .path = .prefill, .window = 0, .gated = true },
    .{ .name = "hip mg_attn prefill (window 2048)", .path = .prefill, .window = 2048, .gated = false },
    .{ .name = "hip mg_attn prefill (window 2048, gate)", .path = .prefill, .window = 2048, .gated = true },
    .{ .name = "hip mg_attn decode then merge (full, gate)", .path = .decode, .window = 0, .gated = true },
    .{ .name = "hip mg_attn decode then merge (window 2048)", .path = .decode, .window = 2048, .gated = false },
    .{ .name = "hip mg_attn verify then merge (full, gate)", .path = .verify, .window = 0, .gated = true },
    .{ .name = "hip mg_attn verify then merge (window 2048)", .path = .verify, .window = 2048, .gated = false },
    .{ .name = "hip mg_attn prefill fp8 (full, gate)", .path = .prefill, .window = 0, .gated = true, .cache = .fp8 },
    .{ .name = "hip mg_attn prefill fp8 (window 2048)", .path = .prefill, .window = 2048, .gated = false, .cache = .fp8 },
    .{ .name = "hip mg_attn prefill f8mm (full, gate)", .path = .prefill, .window = 0, .gated = true, .cache = .fp8, .math = .f8mm },
    .{ .name = "hip mg_attn prefill f8mm (window 2048)", .path = .prefill, .window = 2048, .gated = false, .cache = .fp8, .math = .f8mm },
    .{ .name = "hip mg_attn decode fp8 then merge (full, gate)", .path = .decode, .window = 0, .gated = true, .cache = .fp8 },
    .{ .name = "hip mg_attn decode fp8 then merge (window 2048)", .path = .decode, .window = 2048, .gated = false, .cache = .fp8 },
    .{ .name = "hip mg_attn verify fp8 then merge (full, gate)", .path = .verify, .window = 0, .gated = true, .cache = .fp8 },
    .{ .name = "hip mg_attn verify fp8 then merge (window 2048)", .path = .verify, .window = 2048, .gated = false, .cache = .fp8 },
    .{ .name = "hip mg_attn prefill i8_wht (full, gate)", .path = .prefill, .window = 0, .gated = true, .cache = .i8_wht, .math = .i8mm },
    .{ .name = "hip mg_attn prefill i8_wht (window 2048)", .path = .prefill, .window = 2048, .gated = false, .cache = .i8_wht, .math = .i8mm },
    .{ .name = "hip mg_attn decode i8 then merge_wht (full, gate)", .path = .decode, .window = 0, .gated = true, .cache = .i8_wht },
    .{ .name = "hip mg_attn decode i8 then merge_wht (window 2048)", .path = .decode, .window = 2048, .gated = false, .cache = .i8_wht },
    .{ .name = "hip mg_attn verify i8 then merge_wht (full, gate)", .path = .verify, .window = 0, .gated = true, .cache = .i8_wht },
    .{ .name = "hip mg_attn verify i8 then merge_wht (window 2048)", .path = .verify, .window = 2048, .gated = false, .cache = .i8_wht },
    .{ .name = "control: mg_attn prefill keeps masked keys' V", .path = .prefill, .window = 2048, .gated = true, .plant = .{ .symbol = "tf_ctl_mg_prefill_keep_masked_v", .slot = .attend, .gate = .nonfinite } },
    .{ .name = "control: mg_attn prefill drops each row's last tile", .path = .prefill, .window = 0, .gated = false, .plant = .{ .symbol = "tf_ctl_mg_prefill_drop_last_tile", .slot = .attend, .gate = .shapes } },
    .{ .name = "control: mg_attn decode keeps masked keys' V", .path = .decode, .window = 2048, .gated = false, .plant = .{ .symbol = "tf_ctl_mg_decode_keep_masked_v", .slot = .attend, .gate = .nonfinite } },
    .{ .name = "control: mg_attn decode drops each row's last tile", .path = .decode, .window = 0, .gated = true, .plant = .{ .symbol = "tf_ctl_mg_decode_drop_last_tile", .slot = .attend, .gate = .shapes } },
    .{ .name = "control: mg_attn verify keeps masked keys' V", .path = .verify, .window = 0, .gated = true, .plant = .{ .symbol = "tf_ctl_mg_verify_keep_masked_v", .slot = .attend, .gate = .nonfinite } },
    .{ .name = "control: mg_attn verify drops each row's last tile", .path = .verify, .window = 2048, .gated = false, .plant = .{ .symbol = "tf_ctl_mg_verify_drop_last_tile", .slot = .attend, .gate = .shapes } },
    .{ .name = "control: mg_attn merge drops each row's last chunk", .path = .decode, .window = 0, .gated = true, .plant = .{ .symbol = "tf_ctl_mg_merge_drop_last", .slot = .merge, .gate = .shapes } },
    .{ .name = "control: mg_attn prefill fp8 keeps masked keys' V", .path = .prefill, .window = 0, .gated = true, .cache = .fp8, .plant = .{ .symbol = "tf_ctl_mg_prefill_fp8_keep_masked_v", .slot = .attend, .gate = .nonfinite } },
    .{ .name = "control: mg_attn decode fp8 drops each row's last tile", .path = .decode, .window = 2048, .gated = false, .cache = .fp8, .plant = .{ .symbol = "tf_ctl_mg_decode_fp8_drop_last_tile", .slot = .attend, .gate = .shapes } },
    .{ .name = "control: mg_attn verify fp8 keeps masked keys' V", .path = .verify, .window = 0, .gated = true, .cache = .fp8, .plant = .{ .symbol = "tf_ctl_mg_verify_fp8_keep_masked_v", .slot = .attend, .gate = .nonfinite } },
    .{ .name = "control: mg_attn prefill f8mm drops P's e4m3 lift", .path = .prefill, .window = 0, .gated = false, .cache = .fp8, .math = .f8mm, .plant = .{ .symbol = "tf_ctl_mg_prefill_f8mm_drop_p_scale", .slot = .attend, .gate = .shapes } },
    .{ .name = "control: mg_attn prefill i8_wht reads P as int8", .path = .prefill, .window = 0, .gated = false, .cache = .i8_wht, .math = .i8mm, .plant = .{ .symbol = "tf_ctl_mg_prefill_i8mm_signed_p", .slot = .attend, .gate = .shapes } },
    .{ .name = "control: mg_attn prefill i8_wht drops Q's low bytes", .path = .prefill, .window = 0, .gated = false, .cache = .i8_wht, .math = .i8mm, .plant = .{ .symbol = "tf_ctl_mg_prefill_i8mm_drop_q_low", .slot = .attend, .gate = .shapes } },
    .{ .name = "control: mg_attn prefill i8_wht reads Q's high bytes as low ones", .path = .prefill, .window = 0, .gated = false, .cache = .i8_wht, .math = .i8mm, .plant = .{ .symbol = "tf_ctl_mg_prefill_i8mm_high_unscaled", .slot = .attend, .gate = .shapes } },
    .{ .name = "control: mg_attn prefill i8_wht counts a tile scored again twice", .path = .prefill, .window = 0, .gated = false, .cache = .i8_wht, .math = .i8mm, .plant = .{ .symbol = "tf_ctl_mg_prefill_i8mm_count_twice", .slot = .attend, .gate = .shapes } },
    .{ .name = "control: mg_attn prefill i8_wht weighs masked keys", .path = .prefill, .window = 2048, .gated = true, .cache = .i8_wht, .math = .i8mm, .plant = .{ .symbol = "tf_ctl_mg_prefill_i8mm_keep_masked_p", .slot = .attend, .gate = .nonfinite } },
    .{ .name = "control: mg_attn prefill i8_wht drops each row's last tile", .path = .prefill, .window = 0, .gated = true, .cache = .i8_wht, .math = .i8mm, .plant = .{ .symbol = "tf_ctl_mg_prefill_i8mm_drop_last_tile", .slot = .attend, .gate = .shapes } },
};

/// Prompt chunks (rows from position k, n the query heads): from 0, after several pages, and across the window.
const prefill_full = [_]c.Shape{
    .{ .rows = 64, .n = 32, .k = 0 },
    .{ .rows = 512, .n = 32, .k = 0 },
    .{ .rows = 200, .n = 32, .k = 320 },
    .{ .rows = 300, .n = 32, .k = 1000 },
    .{ .rows = 512, .n = 32, .k = 1536 },
};
/// i8_wht's prompt chunks: the same, then one deep enough that most tiles hold under a sixteenth of a row's sum.
const prefill_i8 = prefill_full ++ [_]c.Shape{.{ .rows = 64, .n = 32, .k = 12000 }};
const prefill_window = [_]c.Shape{
    .{ .rows = 64, .n = 32, .k = 2300 },
    .{ .rows = 512, .n = 32, .k = 0 },
    .{ .rows = 256, .n = 32, .k = 1900 },
    .{ .rows = 512, .n = 32, .k = 3000 },
};
/// Decode and draft rows: rows in all, n consecutive rows a sequence, sequence s's last at k - 37 s.
const decode_full = [_]c.Shape{
    .{ .rows = 16, .n = 16, .k = 2100 },
    .{ .rows = 1, .n = 1, .k = 3000 },
    .{ .rows = 4, .n = 4, .k = 777 },
    .{ .rows = 5, .n = 1, .k = 1500 },
    .{ .rows = 128, .n = 16, .k = 1300 },
    .{ .rows = 13, .n = 13, .k = 65545 },
};
const decode_window = [_]c.Shape{
    .{ .rows = 16, .n = 16, .k = 2100 },
    .{ .rows = 1, .n = 1, .k = 3000 },
    .{ .rows = 5, .n = 1, .k = 1500 },
    .{ .rows = 128, .n = 16, .k = 5000 },
    .{ .rows = 7, .n = 7, .k = 200000 },
};

fn served(p: Path, window: u32, math: ref.Math) []const c.Shape {
    if (p == .prefill and math == .i8mm and window == 0) return &prefill_i8;
    if (p == .prefill) return if (window == 0) &prefill_full else &prefill_window;
    return if (window == 0) &decode_full else &decode_window;
}

/// The default allowance's depth; `bounds` derives each output's own.
fn depth(s: c.Shape) usize {
    return 32 + 5 * ((s.k + s.rows) / mg.page + 2);
}

pub fn spec(case: Case) c.Spec {
    return .{
        .name = case.name,
        .accum = .f32,
        .depth = depth,
        .ops = 8,
        .out = .bf16,
        .replaces = if (case.path != .verify) null else switch (case.cache) {
            .bf16 => "tf_mg_attn_decode_bf16 then tf_mg_attn_merge",
            .fp8 => "tf_mg_attn_decode_fp8 then tf_mg_attn_merge",
            .i8_wht => "tf_mg_attn_decode_i8 then tf_mg_attn_merge_wht",
        },
        .served = served(case.path, case.window, case.math),
    };
}

/// One case's rows over their pages; prefill writes out itself, decode and verify through the workspace and merge.
pub const Attn = struct {
    rig: rig_.Rig,
    l: *const hip.Launcher,
    case: Case,
    planted: ?hip.Function = null,
    arena: std.heap.ArenaAllocator,
    f: ref.Fixture = undefined,
    allow: []f64 = &.{},
    pool: mg.Pool = undefined,
    chunk: mg.Chunk = undefined,
    rows: mg.Rows = undefined,
    to: mg.Merge = undefined,
    groups: u64 = 0,
    group_count: u32 = 0,
    supers: u32 = 0,
    base: u64 = 0,

    pub fn init(a: std.mem.Allocator, rt: *const hip.Runtime, s: hip.Stream, l: *const hip.Launcher, case: Case) Attn {
        return .{ .rig = .{ .a = a, .r = rt, .s = s }, .l = l, .case = case, .arena = .init(a) };
    }

    pub fn deinit(self: *Attn) void {
        self.arena.deinit();
        self.rig.deinit();
    }

    pub fn kernel(self: *Attn) g.Kernel {
        return .{ .spec = spec(self.case), .ctx = self, .vt = &vt, .control = if (self.case.plant) |p| p.gate else null };
    }

    const vt = g.hooks(Attn);

    fn input(self: *Attn, data: anytype) !u64 {
        return self.rig.input(std.mem.sliceAsBytes(data));
    }

    pub fn prepare(self: *Attn, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        const p = self.case.path;
        if (shape.rows == 0 or shape.rows > 65535) return false;
        if (p == .prefill and shape.n != mg.heads) return false;
        if (p != .prefill and (shape.n == 0 or shape.n > mg.group_rows or shape.k + 1 < 37 * ((shape.rows - 1) / shape.n) + shape.n)) return false;
        self.rig.reset();
        _ = self.arena.reset(.retain_capacity);
        const a = self.arena.allocator();
        const meta = if (p == .prefill) try ref.prefillRows(a, shape.rows, shape.k) else try ref.decodeRows(a, shape.rows, shape.n, shape.k);
        self.f = try ref.build(a, meta, self.case.window, self.case.cache, self.case.math, self.case.gated, fill, seed);
        const f = &self.f;
        self.allow = try a.alloc(f64, self.count());
        self.pool = if (f.cache == .bf16)
            .{ .k = try self.input(f.kpool), .v = try self.input(f.vpool), .count = f.count, .wrap = f.wrap }
        else
            .{ .k = try self.input(f.kbytes), .v = try self.input(f.vbytes), .count = f.count, .wrap = f.wrap, .cache = f.cache, .kscale = try self.input(f.kscale), .vscale = try self.input(f.vscale) };
        const q = try self.input(f.q);
        const gate = if (f.gate.len > 0) try self.input(f.gate) else 0;
        const tables = try self.input(f.tables);
        const out_bytes = meta.len * mg.q_width * 2;
        const out = try self.rig.output(out_bytes);
        self.to = .{ .gate = gate, .out = out };
        if (p == .prefill) {
            self.chunk = .{ .q = q, .gate = gate, .out = out, .table = tables, .rows = @intCast(meta.len), .p0 = @intCast(shape.k), .window = self.case.window };
            return true;
        }
        const chunks = mg.maxChunks(meta, self.case.window);
        self.rows = .{
            .q = q,
            .meta = try self.input(meta),
            .tables = tables,
            .table_ld = f.table_ld,
            .rows = @intCast(meta.len),
            .window = self.case.window,
            .max_chunks = chunks,
            .part_o = try self.rig.scratch(mg.partOBytes(meta.len, chunks)),
            .part_ml = try self.rig.scratch(mg.partMlBytes(meta.len, chunks)),
        };
        if (p == .verify) {
            const groups = try a.alloc(mg.Group, meta.len);
            self.group_count = @intCast(try mg.buildGroups(meta, groups));
            self.groups = try self.input(groups[0..self.group_count]);
            self.supers = mg.verifySupers(meta, self.case.window);
            self.base = try self.rig.scratch(out_bytes);
        }
        return true;
    }

    fn pick(self: *const Attn, slot: Slot, served_fn: hip.Function) hip.Function {
        const p = self.case.plant orelse return served_fn;
        return if (p.slot == slot) self.planted.? else served_fn;
    }

    pub fn run(self: *Attn) !void {
        const k = self.l.mg_attention;
        const st = self.rig.s.handle;
        switch (self.case.path) {
            .prefill => {
                const served_fn = if (self.case.math == .f8mm) k.prefill_f8mm else switch (self.case.cache) {
                    .bf16 => k.prefill,
                    .fp8 => k.prefill8,
                    .i8_wht => k.prefill_i8_wht,
                };
                try mg.prefillWith(self.l, self.pick(.attend, served_fn), self.pool, self.chunk, ref.scale, st);
            },
            .decode => {
                const served_fn = switch (self.case.cache) {
                    .bf16 => k.decode,
                    .fp8 => k.decode8,
                    .i8_wht => k.decode_i8,
                };
                try mg.decodeWith(self.l, self.pick(.attend, served_fn), self.pool, self.rows, ref.scale, st);
            },
            .verify => {
                const served_fn = switch (self.case.cache) {
                    .bf16 => k.verify,
                    .fp8 => k.verify8,
                    .i8_wht => k.verify_i8,
                };
                try mg.verifyWith(self.l, self.pick(.attend, served_fn), self.pool, self.rows, self.groups, self.group_count, self.supers, ref.scale, st);
            },
        }
        if (self.case.path != .prefill) {
            const merge_fn = if (self.case.cache == .i8_wht) k.merge_wht else k.merge;
            try mg.mergeWith(self.l, self.pick(.merge, merge_fn), self.rows, self.to, st);
        }
        try self.rig.s.synchronize();
    }

    /// Verify's baseline: the served decode and merge on the same inputs, into their own output.
    pub fn replaced(self: *Attn) ![]const u8 {
        const k = self.l.mg_attention;
        const st = self.rig.s.handle;
        var to = self.to;
        to.out = self.base;
        const dec_fn = switch (self.case.cache) {
            .bf16 => k.decode,
            .fp8 => k.decode8,
            .i8_wht => k.decode_i8,
        };
        const merge_fn = if (self.case.cache == .i8_wht) k.merge_wht else k.merge;
        try mg.decodeWith(self.l, dec_fn, self.pool, self.rows, ref.scale, st);
        try mg.mergeWith(self.l, merge_fn, self.rows, to, st);
        return self.rig.bytes(self.base, self.count() * 2);
    }

    pub fn count(self: *Attn) usize {
        return self.f.meta.len * mg.q_width;
    }

    pub fn reference(self: *Attn, want: []f64, mag: []f64) !void {
        try ref.reference(self.rig.a, &self.f, want, mag, self.allow);
    }

    /// Each output's derived allowance (bf16 or e4m3 P, fp32 scores and sums, the gate); exact sums on stress inputs.
    pub fn bounds(self: *Attn, want: []const f64, _: []const f64, allow: []f64) !void {
        if (self.f.fill == .stress) {
            for (want, allow) |w, *x| x.* = c.boundExact(spec(self.case), w);
        } else @memcpy(allow, self.allow);
    }

    pub fn simulate(self: *Attn, acc: c.Accum, order: g.Order, out: []f64) !void {
        try ref.simulate(self.rig.a, &self.f, acc, order, out);
    }
};

fn none(_: c.Shape) usize {
    return 0;
}

const kv_names = [2][2][]const u8{
    .{ "hip mg_kv_write_bf16", "control: mg_kv_write stores V key-major" },
    .{ "hip mg_kv_write_fp8", "control: mg_kv_write_fp8 stores each key's K scale one ulp high" },
};

pub fn kvSpec(cache: mg.Cache, planted: bool) c.Spec {
    const idx: usize = if (cache == .bf16) 0 else 1;
    return .{
        .name = kv_names[idx][@intFromBool(planted)],
        .accum = .none,
        .depth = none,
        .out = .bf16,
        .nan = .{ .stated = if (cache == .bf16)
            "copies each value's bits, NaN and infinities included, and nothing else"
        else
            "fmaxf skips NaN in absmax and clamps a NaN value to -448; an infinity's scale is inf and its key's bytes -448 or 0" },
        // a decode row, rows of single-row sequences, draft windows, and a ring past its first lap
        .served = &.{ .{ .rows = 1, .n = 1, .k = 3000 }, .{ .rows = 16, .n = 16, .k = 100 }, .{ .rows = 128, .n = 16, .k = 700 }, .{ .rows = 16, .n = 16, .k = 5000 } },
    };
}

/// Rows of K and V [rows][256] bf16 into poisoned pools at their slots (fragment order), with fp8 scales; nothing else.
pub const KvWrite = struct {
    rig: rig_.Rig,
    l: *const hip.Launcher,
    cache: mg.Cache,
    planted: ?hip.Function = null,
    arena: std.heap.ArenaAllocator,
    want: []u8 = &.{},
    pool: mg.Pool = undefined,
    w: mg.Write = undefined,

    pub fn init(a: std.mem.Allocator, rt: *const hip.Runtime, s: hip.Stream, l: *const hip.Launcher, cache: mg.Cache) KvWrite {
        return .{ .rig = .{ .a = a, .r = rt, .s = s }, .l = l, .cache = cache, .arena = .init(a) };
    }

    pub fn deinit(self: *KvWrite) void {
        self.arena.deinit();
        self.rig.deinit();
    }

    pub fn kernel(self: *KvWrite) g.Kernel {
        const planted = self.planted != null;
        return .{ .spec = kvSpec(self.cache, planted), .ctx = self, .vt = &kv_vt, .control = if (planted) .shapes else null };
    }

    const kv_vt = g.hooks(KvWrite);

    pub fn prepare(self: *KvWrite, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.n == 0 or shape.n > mg.group_rows or shape.k + 1 < 37 * ((shape.rows - 1) / shape.n) + shape.n) return false;
        self.rig.reset();
        _ = self.arena.reset(.retain_capacity);
        const a = self.arena.allocator();
        const meta = try ref.decodeRows(a, shape.rows, shape.n, shape.k);
        const f = try ref.build(a, meta, if (shape.k >= 4096) 2048 else 0, .bf16, .bf16, false, .random, seed);
        var prng = std.Random.DefaultPrng.init(seed ^ 0x6b76);
        const rng = prng.random();
        const n = meta.len * mg.kv_width;
        const k = try a.alloc(u16, n);
        const v = try a.alloc(u16, n);
        for (k, v) |*x, *y| {
            x.* = c.toBf16(@floatCast(rng.floatNorm(f64)));
            y.* = c.toBf16(@floatCast(rng.floatNorm(f64)));
        }
        if (fill == .nonfinite) for ([_]u16{ 0x7fc0, 0x7f80, 0xff80 }, 0..) |bad, i| {
            k[(i * 37) % n] = bad;
            v[(i * 53 + 1) % n] = bad;
        };
        const elems = @as(usize, f.count) * mg.kv_heads * mg.page_elems;
        self.w = .{
            .k = try self.rig.input(std.mem.sliceAsBytes(k)),
            .v = try self.rig.input(std.mem.sliceAsBytes(v)),
            .meta = try self.rig.input(std.mem.sliceAsBytes(meta)),
            .tables = try self.rig.input(std.mem.sliceAsBytes(f.tables)),
            .table_ld = f.table_ld,
            .rows = @intCast(meta.len),
        };
        if (self.cache == .bf16) {
            const want = try a.alloc(u16, 2 * elems);
            @memset(want, 0xffff);
            for (meta, 0..) |m, r| {
                const p: usize = @intCast(m.pos);
                const pg = f.pageOf(@intCast(m.seq), p);
                for (0..mg.kv_heads) |h| for (0..mg.d) |e| {
                    const base = (h * f.count + pg) * mg.page_elems;
                    want[base + mg.kAt(p % mg.page, e)] = k[r * mg.kv_width + h * mg.d + e];
                    want[elems + base + mg.vAt(p % mg.page, e)] = v[r * mg.kv_width + h * mg.d + e];
                };
            }
            self.want = std.mem.sliceAsBytes(want);
            self.pool = .{ .k = try self.rig.output(elems * 2), .v = try self.rig.output(elems * 2), .count = f.count, .wrap = f.wrap };
            return true;
        }
        const scales = elems / mg.d;
        self.want = try a.alloc(u8, 2 * elems + 8 * scales);
        @memset(self.want, 0xff);
        const sc: []align(1) f32 = std.mem.bytesAsSlice(f32, self.want[2 * elems ..]);
        var x: [mg.d]f32 = undefined;
        var q: [mg.d]u8 = undefined;
        for (meta, 0..) |m, r| {
            const p: usize = @intCast(m.pos);
            const pg = f.pageOf(@intCast(m.seq), p);
            for (0..mg.kv_heads) |h| for ([2][]const u16{ k, v }, 0..) |src, which| {
                for (&x, src[r * mg.kv_width + h * mg.d ..][0..mg.d]) |*y, b| y.* = @floatCast(c.fromBf16(b));
                const base = (h * f.count + pg) * mg.page_elems;
                sc[which * scales + base / mg.d + p % mg.page] = fp8.quantize(&x, &q);
                for (q, 0..) |b, e| self.want[which * elems + base + if (which == 0) mg.kAt(p % mg.page, e) else mg.vAt(p % mg.page, e)] = b;
            };
        }
        self.pool = .{
            .k = try self.rig.output(elems),
            .v = try self.rig.output(elems),
            .count = f.count,
            .wrap = f.wrap,
            .cache = .fp8,
            .kscale = try self.rig.output(4 * scales),
            .vscale = try self.rig.output(4 * scales),
        };
        return true;
    }

    pub fn run(self: *KvWrite) !void {
        const k = self.l.mg_attention;
        const served_fn = if (self.cache == .fp8) k.kv_write8 else k.kv_write;
        try mg.kvWriteWith(self.l, self.planted orelse served_fn, self.pool, self.w, self.rig.s.handle);
        try self.rig.s.synchronize();
    }

    /// The pools' bytes as bf16 pairs: `check` decides, and the gates read no element.
    pub fn count(self: *KvWrite) usize {
        return self.want.len / 2;
    }

    pub fn reference(self: *KvWrite, want: []f64, mag: []f64) !void {
        for (want, 0..) |*x, i| x.* = c.fromBf16(std.mem.readInt(u16, self.want[2 * i ..][0..2], .little));
        @memset(mag, 0);
    }

    /// Every output byte for byte: each written slot and scale, and every other byte still the poison.
    pub fn check(self: *KvWrite, _: g.Gate) !?[]const u8 {
        const got = try self.rig.outputBytes();
        if (std.mem.eql(u8, got, self.want)) return null;
        return "a pool or scale byte differs from the row's at its slot, or a slot no row owns changed";
    }
};

/// The kv_write registrations: each cache served, then planted.
const kv_plants = [_]struct { cache: mg.Cache, symbol: ?[:0]const u8 }{
    .{ .cache = .bf16, .symbol = null },
    .{ .cache = .bf16, .symbol = "tf_ctl_mg_kv_write_plain_v" },
    .{ .cache = .fp8, .symbol = null },
    .{ .cache = .fp8, .symbol = "tf_ctl_mg_kv_write_fp8_scale_ulp" },
};

/// Every case and kv_write registration, bound to the controls they plant.
pub const Suite = struct {
    attn: [cases.len]Attn,
    kv: [kv_plants.len]KvWrite,

    pub fn init(self: *Suite, a: std.mem.Allocator, rt: *const hip.Runtime, s: hip.Stream, l: *const hip.Launcher) void {
        for (&self.attn, cases) |*x, case| x.* = .init(a, rt, s, l, case);
        for (&self.kv, kv_plants) |*x, p| x.* = .init(a, rt, s, l, p.cache);
    }

    pub fn deinit(self: *Suite) void {
        for (&self.attn) |*x| x.deinit();
        for (&self.kv) |*x| x.deinit();
    }

    /// Every registration on gfx12; elsewhere only kv_write_bf16, whose body is the same on every chip.
    pub fn append(self: *Suite, a: std.mem.Allocator, ctl: hip.Module, list: *std.ArrayList(g.Kernel), gfx12: bool) !void {
        if (gfx12) for (&self.attn) |*x| {
            if (x.case.plant) |p| x.planted = try ctl.function(p.symbol);
            try list.append(a, x.kernel());
        };
        for (&self.kv, kv_plants) |*x, p| if (gfx12 or p.cache == .bf16) {
            if (p.symbol) |sym| x.planted = try ctl.function(sym);
            try list.append(a, x.kernel());
        };
    }
};

/// Muse Glimmer attention's contract entry: every case and control through gates 1-4; both profiles run the same.
pub fn run(a: std.mem.Allocator, _: std.Io, _: Profile) anyerror!g.Tally {
    var r = try hip.Runtime.open();
    defer r.close();
    var ctx = try hip.Context.init(&r, 0);
    defer ctx.deinit();
    var s = try hip.Stream.init(&r);
    defer s.deinit();
    var l = try hip.Launcher.load(&r, .{}, hip.kernels.images);
    defer l.unload();
    var ctl = try hip.Module.load(&r, &controls.bytes);
    defer ctl.unload();
    var suite: Suite = undefined;
    suite.init(a, &r, s, &l);
    defer suite.deinit();
    var kernels: std.ArrayList(g.Kernel) = .empty;
    defer kernels.deinit(a);
    if (!l.mg_attention.served) std.debug.print("N/A  hip mg_attn prefill, decode, verify, merge and the fp8 cache: not served off gfx12\n", .{});
    try suite.append(a, ctl, &kernels, l.mg_attention.served);
    var t: g.Tally = .{};
    try g.runAll(a, kernels.items, 0x6b63, &t);
    return t;
}
