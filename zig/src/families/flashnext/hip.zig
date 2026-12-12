//! Qwen3.8 Flash Next for the native HIP engine: the family's config and index checks, the plan of a rank's bytes.
pub const config = @import("config.zig");
pub const Config = config.Config;
pub const index = @import("index.zig");
pub const Spec = @import("spec.zig").Spec;
pub const plan = @import("hip/plan.zig");
pub const ngram = @import("hip/ngram.zig");
pub const host_pages = @import("host_pages.zig");
pub const model = @import("hip/model.zig");
pub const load = @import("hip/load.zig");
pub const cache = @import("hip/cache.zig");
pub const ple_io = @import("hip/ple_io.zig");
pub const ple_pin = @import("hip/ple_pin.zig");
pub const ple_pipe = @import("hip/ple_pipe.zig");
pub const vision = @import("hip/vision.zig");
pub const tables = @import("hip/tables.zig");
pub const forward = @import("hip/forward.zig");
pub const mixers = @import("hip/mixers.zig");
pub const engine = @import("hip/engine.zig");
pub const head = @import("hip/head.zig");
pub const lanes = @import("hip/lanes.zig");
pub const worker = @import("hip/worker.zig");
pub const snapshot = @import("hip/snapshot.zig");
pub const kv_tier_store = @import("kv_tier_store.zig");
/// The registry entry of the native server.
pub const native = @import("hip/native.zig");

test {
    _ = config;
    _ = index;
    _ = plan;
    _ = ngram;
    _ = host_pages;
    _ = model;
    _ = cache;
    _ = kv_tier_store;
    _ = ple_io;
    _ = ple_pin;
    _ = ple_pipe;
    _ = vision;
    @import("std").testing.refAllDecls(engine.Engine);
    @import("std").testing.refAllDecls(load);
    @import("std").testing.refAllDecls(forward);
    @import("std").testing.refAllDecls(mixers);
    @import("std").testing.refAllDecls(tables.Tables);
    @import("std").testing.refAllDecls(lanes.Fx);
    @import("std").testing.refAllDecls(head);
    @import("std").testing.refAllDecls(worker);
    @import("std").testing.refAllDecls(snapshot);
    _ = native;
    _ = @import("hip/state_test.zig");
    _ = @import("hip/fused_prep_test.zig");
    _ = @import("hip/mtp_drafts_test.zig");
    _ = @import("hip/draft_head.zig");
    _ = @import("hip/taps.zig");
    _ = @import("hip/native_draft.zig");
    _ = @import("hip/timed.zig");
    _ = @import("hip/logrows.zig");
}
