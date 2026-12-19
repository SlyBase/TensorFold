//! tf-muse-glimmer-vision: Muse Glimmer 1.5's CUDA image tower on one image's patches (parity and timing).
const std = @import("std");

/// The tower module (`cuda_vision.zig`) over the runtime and the core, and its tool; cuda.zig installs it.
pub fn install(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, strip: bool, cuda: *std.Build.Module, core: *std.Build.Module) void {
    const tower = b.createModule(.{ .root_source_file = b.path("zig/src/families/muse_glimmer/cuda_vision.zig"), .target = target, .optimize = optimize, .link_libc = true, .imports = &.{ .{ .name = "cuda", .module = cuda }, .{ .name = "core", .module = core } } });
    const tool = b.createModule(.{ .root_source_file = b.path("zig/tests/muse_glimmer_vision_cuda.zig"), .target = target, .optimize = optimize, .link_libc = true, .strip = strip, .imports = &.{ .{ .name = "cuda", .module = cuda }, .{ .name = "muse_glimmer_vision", .module = tower } } });
    const exe = b.addInstallArtifact(b.addExecutable(.{ .name = "tf-muse-glimmer-vision", .root_module = tool }), .{});
    b.getInstallStep().dependOn(&exe.step);
    b.step("muse-glimmer-vision-cuda", "tf-muse-glimmer-vision: Muse Glimmer 1.5's CUDA image tower rows and encode time on one image").dependOn(&exe.step);
}
