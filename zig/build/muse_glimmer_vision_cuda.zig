//! Muse Glimmer 1.5's CUDA image tower module (`cuda_vision.zig`: tower, processor, splice) and its tool.
const std = @import("std");

/// The tower over the runtime and the core, with media.zig's processor through core_bridge.
pub fn module(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, cuda: *std.Build.Module, core: *std.Build.Module) *std.Build.Module {
    const bridge = b.createModule(.{ .root_source_file = b.path("zig/src/families/muse_glimmer/core_bridge.zig"), .target = target, .optimize = optimize, .imports = &.{.{ .name = "core", .module = core }} });
    return b.createModule(.{ .root_source_file = b.path("zig/src/families/muse_glimmer/cuda_vision.zig"), .target = target, .optimize = optimize, .link_libc = true, .imports = &.{ .{ .name = "cuda", .module = cuda }, .{ .name = "core", .module = core }, .{ .name = "core_bridge", .module = bridge } } });
}

/// tf-muse-glimmer-vision: one image's patches through the tower (parity and timing); cuda.zig installs it.
pub fn install(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, strip: bool, cuda: *std.Build.Module, core: *std.Build.Module) void {
    const tool = b.createModule(.{ .root_source_file = b.path("zig/tests/muse_glimmer_vision_cuda.zig"), .target = target, .optimize = optimize, .link_libc = true, .strip = strip, .imports = &.{ .{ .name = "cuda", .module = cuda }, .{ .name = "muse_glimmer_vision", .module = module(b, target, optimize, cuda, core) } } });
    const exe = b.addInstallArtifact(b.addExecutable(.{ .name = "tf-muse-glimmer-vision", .root_module = tool }), .{});
    b.getInstallStep().dependOn(&exe.step);
    b.step("muse-glimmer-vision-cuda", "tf-muse-glimmer-vision: Muse Glimmer 1.5's CUDA image tower rows and encode time on one image").dependOn(&exe.step);
}
