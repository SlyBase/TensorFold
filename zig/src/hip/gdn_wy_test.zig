//! Standalone GPU test runner for the gfx12 WY GDN prefill pipeline (`hip-gdn-wy-test`).
test {
    _ = @import("kernel_tests/gdn_wy.zig");
}
