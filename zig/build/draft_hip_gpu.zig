//! The HIP DFlash2 drafter's GPU checks: reference checkpoints and cases come from the environment, not the cache.
const std = @import("std");
const hydrox = @import("hip.zig");

/// The drafter's first round against reference taps (TF_DRAFT_PARITY_*), built and run on a device.
pub fn parity(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, gpu: hydrox.Engine) void {
    const draft_parity = b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("zig/src/hip_serve/draft/parity_gpu_test.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{ .{ .name = "hip", .module = gpu.hip }, .{ .name = "core", .module = gpu.hip.import_table.get("core").? }, .{ .name = "lanes", .module = gpu.lanes }, .{ .name = "hip_serve", .module = gpu.serve } },
    }) });
    const draft_parity_run = b.addRunArtifact(draft_parity);
    draft_parity_run.has_side_effects = true; // the checkpoints and cases TF_DRAFT_PARITY_* name are not cached inputs
    b.step("draft-parity-hip-gpu-build", "Compile the DFlash2 drafter's first-round parity check without running it").dependOn(&draft_parity.step);
    b.step("draft-parity-hip-gpu-test", "The DFlash2 drafter's first round against reference taps (TF_DRAFT_PARITY_*)").dependOn(&draft_parity_run.step);
}
