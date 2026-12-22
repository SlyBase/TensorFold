//! Muse Glimmer 1.5's HIP text family: ModelOpt NVFP4 weights, paged ring and global KV, and the native registry entry.
pub const config = @import("muse_glimmer_config");
pub const ops = @import("ops.zig");
pub const kv = @import("kv.zig");
pub const snap = @import("snap.zig");
pub const disk = @import("disk.zig");
pub const weights = @import("weights.zig");
pub const engine = @import("engine.zig");
pub const lanes = @import("lanes.zig");
pub const draft = @import("draft.zig");
pub const native = @import("native.zig");

test {
    _ = ops;
    _ = kv;
    _ = snap;
    _ = disk;
    _ = weights;
    _ = engine;
    _ = @import("plan.zig");
    _ = native;
    _ = draft;
    _ = @import("resume_test.zig");
    @import("std").testing.refAllDecls(lanes.Hip);
}
