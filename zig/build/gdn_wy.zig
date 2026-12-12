//! Build steps for the gfx12 WY GDN prefill GPU tests and COLD microbenchmark.
const std = @import("std");

fn wyMod(
    b: *std.Build,
    root: []const u8,
    target: std.Build.ResolvedTarget,
    hip_include: []const u8,
    objects: *std.Build.Module,
    core: *std.Build.Module,
) *std.Build.Module {
    const mod = b.createModule(.{ .root_source_file = b.path(root), .target = target, .link_libc = true });
    mod.addIncludePath(.{ .cwd_relative = hip_include });
    mod.addCSourceFile(.{ .file = b.path("zig/src/hip/device_arch.c"), .flags = &.{"-D__HIP_PLATFORM_AMD__"} });
    mod.addImport("hip_kernels", objects);
    mod.addImport("core", core);
    return mod;
}

pub fn benchSteps(
    b: *std.Build,
    target: std.Build.ResolvedTarget,
    hip_include: []const u8,
    objects: *std.Build.Module,
    core: *std.Build.Module,
) void {
    const bench = b.addTest(.{ .name = "tf-hip-gdn-wy-bench", .root_module = wyMod(b, "zig/src/hip/gdn_wy_bench.zig", target, hip_include, objects, core) });
    b.step("hip-gdn-wy-bench-build", "Compile the gfx12 WY GDN prefill microbenchmark without running it").dependOn(&b.addInstallArtifact(bench, .{}).step);
    const bench_run = b.addRunArtifact(bench);
    bench_run.has_side_effects = true;
    b.step("hip-gdn-wy-bench", "Time the gfx12 WY GDN prefill pipeline cold at 2K, 4K, 8K and 32K (-Dhip-arch)").dependOn(&bench_run.step);

    const ktest = b.addTest(.{ .name = "tf-hip-gdn-wy-test", .root_module = wyMod(b, "zig/src/hip/gdn_wy_test.zig", target, hip_include, objects, core) });
    b.step("hip-gdn-wy-test-build", "Compile the gfx12 WY GDN prefill GPU correctness tests without running them").dependOn(&b.addInstallArtifact(ktest, .{}).step);
    const ktest_run = b.addRunArtifact(ktest);
    ktest_run.has_side_effects = true;
    b.step("hip-gdn-wy-test", "Verify the gfx12 WY GDN prefill pipeline on tails and 1K-32K (-Dhip-arch)").dependOn(&ktest_run.step);

    const real = b.addExecutable(.{ .name = "tf-hip-gdn-wy-real", .root_module = wyMod(b, "zig/src/hip/gdn_wy_real.zig", target, hip_include, objects, core) });
    b.step("hip-gdn-wy-real-build", "Compile the real-weight EXL3 GDN WY accuracy and COLD benchmark tool").dependOn(&b.addInstallArtifact(real, .{}).step);
}
