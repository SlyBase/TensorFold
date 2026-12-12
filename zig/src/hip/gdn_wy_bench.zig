//! `zig build hip-gdn-wy-bench`: COLD microbenchmark of gfx12 WY GDN prefill at M = 2K, 4K, 8K and 32K.

test {
    _ = @import("kernel_tests/gdn_wy_bench.zig");
}
