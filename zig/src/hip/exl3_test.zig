//! Standalone GPU correctness runner for EXL3 prefill dense, grouped, and MoE kernels.

test {
    _ = @import("kernel_tests/exl3.zig");
    _ = @import("kernel_tests/exl3_routed.zig");
    _ = @import("kernel_tests/exl3_prefill.zig");
    _ = @import("kernel_tests/exl3_fused.zig");
    _ = @import("kernel_tests/exl3_fp8.zig");
    _ = @import("kernel_tests/exl3_hc_test.zig");
    _ = @import("kernel_tests/exl3_hc_frag_test.zig");
    _ = @import("kernel_tests/exl3_hc_i8_test.zig");
    _ = @import("kernel_tests/exl3_hc_real_test.zig");
    _ = @import("kernel_tests/exl3_moe_test.zig");
    _ = @import("kernel_tests/exl3_w4a8_test.zig");
    _ = @import("kernel_tests/exl3_w4a8_exact_test.zig");
    _ = @import("kernel_tests/exl3_w4a8_ptw1_test.zig");
    _ = @import("kernel_tests/exl3_w4a8_hc_wide_test.zig");
    _ = @import("kernel_tests/exl3_mul24_test.zig");
}
