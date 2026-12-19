//! Muse Glimmer 1.5 paged NVFP4/BF16 CUDA family module and GPU-free host tests.
const std = @import("std");

pub fn module(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, cuda: *std.Build.Module, core: *std.Build.Module, lanes: *std.Build.Module) *std.Build.Module {
    return b.createModule(.{
        .root_source_file = b.path("zig/src/families/muse_glimmer/cuda_q/muse_glimmer.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "cuda", .module = cuda },
            .{ .name = "core", .module = core },
            .{ .name = "lanes", .module = lanes },
            .{ .name = "muse_glimmer_vision", .module = @import("muse_glimmer_vision_cuda.zig").module(b, target, optimize, cuda, core) },
        },
    });
}

pub fn host(b: *std.Build, m: *std.Build.Module, all: *std.Build.Step) void {
    const run = b.addRunArtifact(b.addTest(.{ .root_module = m }));
    b.step("test-muse-glimmer-q-host", "Muse Glimmer 1.5 config admission, schedule, cache sizes, snapshots and refusals (no GPU)").dependOn(&run.step);
    all.dependOn(&run.step);
}
