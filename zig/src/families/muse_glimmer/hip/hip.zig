//! Muse Glimmer 1.5's HIP text family: ModelOpt NVFP4 weights, ring and global caches, and the native registry entry.
pub const config = @import("muse_glimmer_config");
pub const ops = @import("ops.zig");
pub const weights = @import("weights.zig");
pub const engine = @import("engine.zig");
pub const lanes = @import("lanes.zig");
pub const native = @import("native.zig");

test {
    _ = ops;
    _ = weights;
    _ = engine;
    _ = native;
    @import("std").testing.refAllDecls(lanes.Hip);
}
