//! `zig build hip-exl3-bench`: times EXL3 prefill MoE, shared, GDN, and QSA kernels at Qwen4-35B-A3B shapes.

test {
    _ = @import("kernel_tests/exl3_bench.zig");
}
