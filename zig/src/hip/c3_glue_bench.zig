//! `zig build hip-c3-glue-bench`: shared-round GDN recurrence and HC site timings plus x1 == xM checks at M = 1..32.

test {
    _ = @import("kernel_tests/c3_glue_bench.zig");
}
