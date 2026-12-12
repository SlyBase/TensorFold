//! EXL3 n-gram tables: BF16 rows (default) or opt-in symmetric int8 Q8_0 (`--policy ple_table=q8`).
const std = @import("std");
const core = @import("core");
const config = @import("../config.zig");
const tensors = @import("tensors.zig");
const tables = @import("tables.zig");
const ple_io = @import("ple_io.zig");

/// The file beside an EXL3 checkpoint's shards that holds the source's n-gram tables unquantized.
pub const file = "ngram_embedding.safetensors";

/// Subfolder and filename of the opt-in symmetric int8 Q8_0 n-gram table (~20.3 GiB for group=32).
pub const q8_subdir = "optional";
pub const q8_file = "ngram_embedding.q8.safetensors";

/// Attaches one EXL3 n-gram table (never both): optional/ngram_embedding.q8.safetensors (or root) when Q8, else BF16.
pub fn addTable(gpa: std.mem.Allocator, ck: *core.checkpoint.Checkpoint, dir: []const u8, ple_q8: bool) !void {
    if (!ple_q8) return ck.add(dir, file);
    const opt_dir = try std.fs.path.join(gpa, &.{ dir, q8_subdir });
    defer gpa.free(opt_dir);
    ck.add(opt_dir, q8_file) catch |err| switch (err) {
        error.FileNotFound, error.NotDir => return ck.add(dir, q8_file),
        else => return err,
    };
}

/// Validated metadata fields from a Q8_0 n-gram safetensors header (`__metadata__`).
pub const Q8Meta = struct {
    group_size: ?usize = null,
    scale_suffix: []const u8 = ".scale",
};

/// Parses and validates `__metadata__` (`quant`, `group_size`, `scale_suffix`) from a safetensors JSON header.
pub fn parseQ8Meta(a: std.mem.Allocator, header_json: []const u8) !Q8Meta {
    var out: Q8Meta = .{};
    const parsed = try std.json.parseFromSliceLeaky(std.json.Value, a, header_json, .{});
    if (parsed != .object) return error.BadSafetensors;
    const meta_val = parsed.object.get("__metadata__") orelse return out;
    if (meta_val != .object) return error.BadSafetensors;
    const meta = meta_val.object;
    if (meta.get("quant")) |qv| {
        if (qv != .string or !std.mem.eql(u8, qv.string, "int8_symmetric")) return error.UnsupportedQuantization;
    }
    if (meta.get("group_size")) |gv| {
        const g: usize = switch (gv) {
            .string => |s| std.fmt.parseInt(usize, s, 10) catch return error.UnexpectedNgramTable,
            .integer => |n| if (n > 0) @intCast(n) else return error.UnexpectedNgramTable,
            else => return error.UnexpectedNgramTable,
        };
        if (g != 32 and g != 64 and g != 128) return error.UnexpectedNgramTable;
        out.group_size = g;
    }
    if (meta.get("scale_suffix")) |sv| {
        if (sv != .string or sv.string.len == 0) return error.UnexpectedNgramTable;
        out.scale_suffix = try a.dupe(u8, sv.string);
    }
    return out;
}

/// Reads Q8_0 `__metadata__` from the mapped safetensors file in `ck` that owns `weight_bytes`.
fn readQ8Meta(a: std.mem.Allocator, ck: *const core.checkpoint.Checkpoint, weight_bytes: []const u8) !Q8Meta {
    if (weight_bytes.len == 0) return .{};
    const p = @intFromPtr(weight_bytes.ptr);
    for (ck.files.items) |f| {
        const mem = f.map.memory;
        const base = @intFromPtr(mem.ptr);
        if (p >= base and p + weight_bytes.len <= base + mem.len) {
            if (mem.len < 8) return error.BadSafetensors;
            const hdr_len = try core.safetensors.headerSize(std.mem.readInt(u64, mem[0..8], .little), mem.len);
            return parseQ8Meta(a, mem[8..][0..hdr_len]);
        }
    }
    return .{};
}

/// Shard `i`'s stem: the source's `shard_N` spelling under the layer's stem.
fn shardStem(a: std.mem.Allocator, layer_stem: []const u8, i: usize) ![]const u8 {
    var nb: [256]u8 = undefined;
    return a.dupe(u8, try tensors.ple.table(&nb, layer_stem, "shard_", i));
}

/// The tables of PLE layer `layer` under `stems`, BF16 rows of `ple_dim / heads` values, split as the reference does.
pub fn init(
    a: std.mem.Allocator,
    gpa: std.mem.Allocator,
    ck: *core.checkpoint.Checkpoint,
    io: std.Io,
    c: *const config.Config,
    layer: usize,
    stems: tensors.Stems,
    io_policy: ple_io.IoPolicy,
) !tables.Tables {
    const heads = try c.ngramHeadCount();
    const ref = try config.pleRef(c);
    var lb: [128]u8 = undefined;
    const stem = try tensors.layerIn(&lb, stems, layer);
    try sameOffsets(a, ck, stem, ref);
    var total: usize = 0;
    for (ref.sizes) |s| total += @intCast(s);
    const rows = try std.math.divCeil(usize, total, c.ngram_divisor) * c.ngram_divisor;
    const base = rows / c.ngram_shards;
    const extra = rows % c.ngram_shards;
    const dims = c.ple_dim / heads;
    const shards = try a.alloc(tables.Shard, c.ngram_shards);
    const starts = try a.alloc(usize, c.ngram_shards + 1);
    starts[0] = 0;
    for (shards, 0..) |*s, i| {
        const name = try std.fmt.allocPrint(a, "{s}.weight", .{try shardStem(a, stem, i)});
        const n = base + @intFromBool(i < extra);
        starts[i + 1] = starts[i] + n;
        const w = try ck.get(name);
        if (w.dtype != .bf16 or w.rank != 2 or w.shape[0] != n or w.shape[1] != dims) return error.UnexpectedNgramTable;
        // a gather reads these rows in no order: readahead per row would fetch a window for it
        try ck.adviseRandom(name);
        s.* = .{ .words = w.bytes, .scales = &.{}, .biases = &.{} };
    }
    const sizes = tables.Rows.split(starts);
    return tables.Tables.fromRows(a, gpa, ck, io, c, .{
        .shards = shards,
        .starts = starts,
        .wide = sizes.wide,
        .narrow = sizes.narrow,
        .extra = sizes.extra,
        .dims = dims,
        .bits = 16,
        .group = dims,
        .raw = true,
    }, io_policy);
}

/// Whether the checkpoint's n-gram table is exl3_ngram_trellis rings (`shard_N.trellis`) instead of BF16 rows.
pub fn hasTrellis(a: std.mem.Allocator, ck: *core.checkpoint.Checkpoint, layer: usize, stems: tensors.Stems) bool {
    var lb: [128]u8 = undefined;
    const stem = tensors.layerIn(&lb, stems, layer) catch return false;
    const name = std.fmt.allocPrint(a, "{s}.trellis", .{shardStem(a, stem, 0) catch return false}) catch return false;
    defer a.free(name);
    return ck.has(name);
}

/// The trellis n-gram tables of PLE layer `layer`: I16 [n, 1 + dims * K / 16] rings per shard and F16 [heads, dims] head biases.
pub fn initTrellis(
    a: std.mem.Allocator,
    gpa: std.mem.Allocator,
    ck: *core.checkpoint.Checkpoint,
    io: std.Io,
    c: *const config.Config,
    layer: usize,
    stems: tensors.Stems,
    io_policy: ple_io.IoPolicy,
) !tables.Tables {
    const heads = try c.ngramHeadCount();
    const ref = try config.pleRef(c);
    var lb: [128]u8 = undefined;
    const stem = try tensors.layerIn(&lb, stems, layer);
    var total: usize = 0;
    for (ref.sizes) |s| total += @intCast(s);
    const rows = try std.math.divCeil(usize, total, c.ngram_divisor) * c.ngram_divisor;
    const base = rows / c.ngram_shards;
    const extra = rows % c.ngram_shards;
    const dims = c.ple_dim / heads;
    const shards = try a.alloc(tables.Shard, c.ngram_shards);
    const starts = try a.alloc(usize, c.ngram_shards + 1);
    starts[0] = 0;
    var k: usize = 0;
    for (shards, 0..) |*s, i| {
        const name = try std.fmt.allocPrint(a, "{s}.trellis", .{try shardStem(a, stem, i)});
        const n = base + @intFromBool(i < extra);
        starts[i + 1] = starts[i] + n;
        const w = try ck.get(name);
        if (w.dtype != .i16 or w.rank != 2 or w.shape[0] != n or w.shape[1] < 2) return error.UnexpectedNgramTable;
        const ring_k = (w.shape[1] - 1) * 16 / dims;
        if (ring_k < 1 or ring_k > 8 or 1 + dims * ring_k / 16 != w.shape[1]) return error.UnexpectedNgramTable;
        if (k == 0) k = ring_k else if (k != ring_k) return error.UnexpectedNgramTable;
        try ck.adviseRandom(name);
        s.* = .{ .words = w.bytes, .scales = &.{}, .biases = &.{} };
    }
    const bname = try std.fmt.allocPrint(a, "{s}.ple.ple_embedding.ngram_embedding.head_bias", .{stem});
    const b = try ck.get(bname);
    if (b.dtype != .f16 or b.rank != 2 or b.shape[0] != heads or b.shape[1] != dims) return error.UnexpectedNgramTable;
    const bias = try a.alloc(u16, heads * dims);
    for (bias, 0..) |*v, i| v.* = std.mem.readInt(u16, b.bytes[i * 2 ..][0..2], .little);
    const sizes = tables.Rows.split(starts);
    return tables.Tables.fromRows(a, gpa, ck, io, c, .{
        .shards = shards,
        .starts = starts,
        .wide = sizes.wide,
        .narrow = sizes.narrow,
        .extra = sizes.extra,
        .dims = dims,
        .bits = 16,
        .group = dims,
        .raw = true,
        .trellis = .{
            .k = k,
            .src_bytes = (1 + dims * k / 16) * 2,
            .offsets = try a.dupe(i64, &ref.offsets),
            .bias = bias,
        },
    }, io_policy);
}

/// Opt-in symmetric int8 Q8_0 n-gram tables: I8 [n, dims] weights + F16 [n, dims / group] scales, no biases.
pub fn initQ8(
    a: std.mem.Allocator,
    gpa: std.mem.Allocator,
    ck: *core.checkpoint.Checkpoint,
    io: std.Io,
    c: *const config.Config,
    layer: usize,
    stems: tensors.Stems,
    io_policy: ple_io.IoPolicy,
) !tables.Tables {
    const heads = try c.ngramHeadCount();
    const ref = try config.pleRef(c);
    var lb: [128]u8 = undefined;
    const stem = try tensors.layerIn(&lb, stems, layer);
    try sameOffsets(a, ck, stem, ref);
    var total: usize = 0;
    for (ref.sizes) |s| total += @intCast(s);
    const rows = try std.math.divCeil(usize, total, c.ngram_divisor) * c.ngram_divisor;
    const base = rows / c.ngram_shards;
    const extra = rows % c.ngram_shards;
    const dims = c.ple_dim / heads;
    const shards = try a.alloc(tables.Shard, c.ngram_shards);
    const starts = try a.alloc(usize, c.ngram_shards + 1);
    starts[0] = 0;
    var group: usize = 0;
    var meta: Q8Meta = .{};
    for (shards, 0..) |*s, i| {
        const sh_stem = try shardStem(a, stem, i);
        const w_name = try std.fmt.allocPrint(a, "{s}.weight", .{sh_stem});
        const n = base + @intFromBool(i < extra);
        starts[i + 1] = starts[i] + n;
        const w = try ck.get(w_name);
        if (i == 0) {
            meta = try readQ8Meta(a, ck, w.bytes);
            if (meta.group_size) |mg| group = mg;
        }
        const sc_name = try std.fmt.allocPrint(a, "{s}.weight{s}", .{ sh_stem, meta.scale_suffix });
        const sc = try ck.get(sc_name);
        if (w.dtype != .i8 or w.rank != 2 or w.shape[0] != n or w.shape[1] != dims) return error.UnexpectedNgramTable;
        if (sc.dtype != .f16 or sc.rank != 2 or sc.shape[0] != n or sc.shape[1] == 0 or dims % sc.shape[1] != 0)
            return error.UnexpectedNgramTable;
        const g = dims / sc.shape[1];
        if (g != 32 and g != 64 and g != 128) return error.UnexpectedNgramTable;
        if (group == 0) group = g else if (group != g) return error.UnexpectedNgramTable;
        try ck.adviseRandom(w_name);
        try ck.adviseRandom(sc_name);
        s.* = .{ .words = w.bytes, .scales = sc.bytes, .biases = &.{} };
    }
    const sizes = tables.Rows.split(starts);
    return tables.Tables.fromRows(a, gpa, ck, io, c, .{
        .shards = shards,
        .starts = starts,
        .wide = sizes.wide,
        .narrow = sizes.narrow,
        .extra = sizes.extra,
        .dims = dims,
        .bits = 8,
        .group = group,
        .raw = false,
        .sym = true,
    }, io_policy);
}

/// The file's head offsets and table sizes, where it keeps them, are the ones the config derives.
fn sameOffsets(a: std.mem.Allocator, ck: *core.checkpoint.Checkpoint, stem: []const u8, ref: config.PleRef) !void {
    for ([_]struct { []const u8, []const i64 }{
        .{ "ngram_heads_offsets", &ref.offsets },
        .{ "ngram_heads_vocab_sizes", &ref.sizes },
    }) |pair| {
        const name = try std.fmt.allocPrint(a, "{s}.ple.ple_embedding.{s}", .{ stem, pair[0] });
        if (!ck.has(name)) continue;
        const t = try ck.get(name);
        if (t.dtype != .i64 or t.bytes.len != pair[1].len * 8) return error.UnexpectedNgramTable;
        for (pair[1], 0..) |want, i| {
            if (std.mem.readInt(i64, t.bytes[i * 8 ..][0..8], .little) != want) return error.UnexpectedNgramTable;
        }
    }
}

test "a BF16 table's rows carry no group tables, and Q8_0 rows carry fp16 scales with no biases" {
    const r: tables.Rows = .{ .shards = &.{}, .starts = &.{0}, .wide = 0, .narrow = 0, .extra = 0, .dims = 128, .bits = 16, .group = 128, .raw = true };
    try std.testing.expectEqual(@as(usize, 256), r.wordBytes());
    try std.testing.expectEqual(@as(usize, 0), r.tableBytes());
    try std.testing.expectEqual(@as(usize, 0), r.biasBytes());
    const q: tables.Rows = .{ .shards = &.{}, .starts = &.{0}, .wide = 0, .narrow = 0, .extra = 0, .dims = 128, .bits = 8, .group = 32, .sym = true };
    try std.testing.expectEqual(@as(usize, 128), q.wordBytes());
    try std.testing.expectEqual(@as(usize, 8), q.tableBytes());
    try std.testing.expectEqual(@as(usize, 0), q.biasBytes());
}

test "Q8_0 metadata parser accepts the HF quant-lab header and rejects mismatched schemes" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const good = try parseQ8Meta(
        a,
        "{\"__metadata__\":{\"group_size\":\"32\",\"quant\":\"int8_symmetric\",\"scale_suffix\":\".scale\"}}",
    );
    try std.testing.expectEqual(@as(?usize, 32), good.group_size);
    try std.testing.expectEqualStrings(".scale", good.scale_suffix);
    const bare = try parseQ8Meta(a, "{}");
    try std.testing.expectEqual(@as(?usize, null), bare.group_size);
    try std.testing.expectEqualStrings(".scale", bare.scale_suffix);
    try std.testing.expectError(
        error.UnsupportedQuantization,
        parseQ8Meta(a, "{\"__metadata__\":{\"quant\":\"int4_affine\"}}"),
    );
    try std.testing.expectError(
        error.UnexpectedNgramTable,
        parseQ8Meta(a, "{\"__metadata__\":{\"group_size\":\"16\"}}"),
    );
}

test "addTable loads optional/ngram_embedding.q8.safetensors exclusively without colliding with BF16" {
    const t = std.testing;
    const a = t.allocator;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();

    const makeSt = struct {
        fn build(alloc: std.mem.Allocator, hdr: []const u8, n_bytes: usize, fill: u8) ![]u8 {
            const buf = try alloc.alloc(u8, 8 + hdr.len + n_bytes);
            std.mem.writeInt(u64, buf[0..8], hdr.len, .little);
            @memcpy(buf[8..][0..hdr.len], hdr);
            @memset(buf[8 + hdr.len ..], fill);
            return buf;
        }
    }.build;

    const bf16_st = try makeSt(a, "{\"t\":{\"dtype\":\"BF16\",\"shape\":[2],\"data_offsets\":[0,4]}}", 4, 0x11);
    defer a.free(bf16_st);
    const q8_opt_st = try makeSt(a, "{\"t\":{\"dtype\":\"I8\",\"shape\":[2],\"data_offsets\":[0,2]}}", 2, 0x22);
    defer a.free(q8_opt_st);
    const q8_root_st = try makeSt(a, "{\"t\":{\"dtype\":\"I8\",\"shape\":[2],\"data_offsets\":[0,2]}}", 2, 0x33);
    defer a.free(q8_root_st);

    try tmp.dir.writeFile(t.io, .{ .sub_path = file, .data = bf16_st });
    try tmp.dir.createDirPath(t.io, q8_subdir);
    try tmp.dir.writeFile(t.io, .{ .sub_path = q8_subdir ++ "/" ++ q8_file, .data = q8_opt_st });
    try tmp.dir.writeFile(t.io, .{ .sub_path = q8_file, .data = q8_root_st });

    const dir = try tmp.dir.realPathFileAlloc(t.io, ".", a);
    defer a.free(dir);

    // BF16 mode opens only ngram_embedding.safetensors.
    var ck_bf16: core.checkpoint.Checkpoint = .{ .gpa = a, .io = t.io };
    defer ck_bf16.close();
    try addTable(a, &ck_bf16, dir, false);
    try t.expectEqual(@as(usize, 1), ck_bf16.files.items.len);
    try t.expectEqual(core.safetensors.DType.bf16, (try ck_bf16.get("t")).dtype);

    // Q8 mode prefers optional/ngram_embedding.q8.safetensors and never opens BF16.
    var ck_q8: core.checkpoint.Checkpoint = .{ .gpa = a, .io = t.io };
    defer ck_q8.close();
    try addTable(a, &ck_q8, dir, true);
    try t.expectEqual(@as(usize, 1), ck_q8.files.items.len);
    const got_opt = try ck_q8.get("t");
    try t.expectEqual(core.safetensors.DType.i8, got_opt.dtype);
    try t.expectEqual(@as(u8, 0x22), got_opt.bytes[0]);

    // When optional/ is absent, Q8 mode falls back to root ngram_embedding.q8.safetensors.
    try tmp.dir.deleteFile(t.io, q8_subdir ++ "/" ++ q8_file);
    var ck_fb: core.checkpoint.Checkpoint = .{ .gpa = a, .io = t.io };
    defer ck_fb.close();
    try addTable(a, &ck_fb, dir, true);
    try t.expectEqual(@as(usize, 1), ck_fb.files.items.len);
    try t.expectEqual(@as(u8, 0x33), (try ck_fb.get("t")).bytes[0]);
}
