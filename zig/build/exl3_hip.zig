//! Build steps for the HIP EXL3 prefill & MoE GPU tests and microbenchmark.
const std = @import("std");

pub fn bench(
    b: *std.Build,
    target: std.Build.ResolvedTarget,
    hip_include: []const u8,
    objects: *std.Build.Module,
    core: *std.Build.Module,
) void {
    const bench_mod = b.createModule(.{
        .root_source_file = b.path("zig/src/hip/exl3_bench.zig"),
        .target = target,
        .link_libc = true,
    });
    bench_mod.addIncludePath(.{ .cwd_relative = hip_include });
    bench_mod.addCSourceFile(.{ .file = b.path("zig/src/hip/device_arch.c"), .flags = &.{"-D__HIP_PLATFORM_AMD__"} });
    bench_mod.addImport("hip_kernels", objects);
    bench_mod.addImport("core", core);
    const bench_exe = b.addTest(.{ .name = "tf-hip-exl3-bench", .root_module = bench_mod });
    const test_mod = b.createModule(.{
        .root_source_file = b.path("zig/src/hip/exl3_test.zig"),
        .target = target,
        .link_libc = true,
    });
    test_mod.addIncludePath(.{ .cwd_relative = hip_include });
    test_mod.addCSourceFile(.{ .file = b.path("zig/src/hip/device_arch.c"), .flags = &.{"-D__HIP_PLATFORM_AMD__"} });
    test_mod.addImport("hip_kernels", objects);
    test_mod.addImport("core", core);
    const test_exe = b.addTest(.{ .name = "tf-hip-exl3-test", .root_module = test_mod });
    const fused_mod = b.createModule(.{
        .root_source_file = b.path("zig/src/hip/exl3_fused_bench.zig"),
        .target = target,
        .link_libc = true,
    });
    fused_mod.addIncludePath(.{ .cwd_relative = hip_include });
    fused_mod.addCSourceFile(.{ .file = b.path("zig/src/hip/device_arch.c"), .flags = &.{"-D__HIP_PLATFORM_AMD__"} });
    fused_mod.addImport("hip_kernels", objects);
    fused_mod.addImport("core", core);
    const fused_exe = b.addTest(.{ .name = "tf-hip-exl3-fused-bench", .root_module = fused_mod });
    const glue_mod = b.createModule(.{
        .root_source_file = b.path("zig/src/hip/c3_glue_bench.zig"),
        .target = target,
        .link_libc = true,
    });
    glue_mod.addIncludePath(.{ .cwd_relative = hip_include });
    glue_mod.addCSourceFile(.{ .file = b.path("zig/src/hip/device_arch.c"), .flags = &.{"-D__HIP_PLATFORM_AMD__"} });
    glue_mod.addImport("hip_kernels", objects);
    glue_mod.addImport("core", core);
    const glue_exe = b.addTest(.{ .name = "tf-hip-c3-glue-bench", .root_module = glue_mod, .filters = &.{"c3 bench"} });
    const build_step = b.step("hip-exl3-bench-build", "Compile and install EXL3 prefill/MoE GPU test and bench");
    build_step.dependOn(&b.addInstallArtifact(bench_exe, .{}).step);
    build_step.dependOn(&b.addInstallArtifact(test_exe, .{}).step);
    build_step.dependOn(&b.addInstallArtifact(fused_exe, .{}).step);
    build_step.dependOn(&b.addInstallArtifact(glue_exe, .{}).step);
    const run = b.addRunArtifact(bench_exe);
    run.has_side_effects = true;
    b.step("hip-exl3-bench", "Time EXL3 prefill and MoE kernels at Qwen4-35B-A3B shapes (-Dhip-arch)")
        .dependOn(&run.step);
    const run_fused = b.addRunArtifact(fused_exe);
    run_fused.has_side_effects = true;
    b.step("hip-exl3-fused-bench", "Time EXL3 fused HC & prologue/epilogue kernels cold at 4K/8K (-Dhip-arch)")
        .dependOn(&run_fused.step);
    const run_glue = b.addRunArtifact(glue_exe);
    run_glue.has_side_effects = true;
    b.step("hip-c3-glue-bench", "Time the shared-round GDN recurrence and HC site at M = 1..32 (-Dhip-arch)")
        .dependOn(&run_glue.step);
}
