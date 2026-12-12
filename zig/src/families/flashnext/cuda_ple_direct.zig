//! TF_FLASHNEXT_PLE_IO=direct: n-gram rows past the page cache through one block cache of TF_FLASHNEXT_PLE_CACHE_MIB.
const std = @import("std");
const core = @import("core");
const Ngram = @import("cuda_ple.zig").Ngram;

/// The block cache over the table's open files, bound into each shard's reader (after cuda_ple.zig's load).
pub fn bind(g: *Ngram) !void {
    const mib = try @import("sys").environment.read(usize, "TF_FLASHNEXT_PLE_CACHE_MIB", 1024);
    const files = g.files.items;
    const paths = try g.gpa.alloc([:0]const u8, files.len);
    defer g.gpa.free(paths);
    var made: usize = 0;
    defer for (paths[0..made]) |p| g.gpa.free(p);
    const sizes = try g.gpa.alloc(u64, files.len);
    defer g.gpa.free(sizes);
    for (files, 0..) |*o, i| {
        paths[i] = try g.gpa.dupeSentinel(u8, o.file.path, 0);
        made += 1;
        sizes[i] = o.file.map.memory.len;
    }
    const cache = try core.block_cache.BlockCache.create(g.gpa, paths, sizes, mib);
    errdefer cache.destroy();
    for (g.readers[0..g.hash.shards]) |*r| {
        r.cache_file = for (files, 0..) |*o, i| {
            if (o.file.file.handle == r.file.handle) break i;
        } else return error.UnexpectedTensor;
        r.cache = cache;
    }
    g.cache = cache;
    std.debug.print("n-gram table: direct reads through a {d} MiB block cache\n", .{mib});
}
