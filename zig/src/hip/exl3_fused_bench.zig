//! `zig build hip-exl3-fused-bench`: cold 4K/8K/2K/32K before-vs-after benchmark for Lane I fused HC & epilogues.

test {
    _ = @import("kernel_tests/exl3_fused_bench.zig");
    _ = @import("kernel_tests/exl3_fp8_bench.zig");
    _ = @import("kernel_tests/exl3_w4a8_ptw1_bench.zig");
}
