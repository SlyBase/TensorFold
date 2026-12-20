//! Muse Glimmer TF_MG_* registry rows, split from environment.zig's stock table to keep it under the 600-line cap.
const Rule = @import("environment.zig").Rule;

pub const rules = [_]Rule{
    .{ .name = "TF_MG_DOWN4", .scope = .cuda, .kind = .word, .words = &.{ "off", "one", "two" }, .forms = "off (prompt MLP down on W4A16, the default), one (one-term per-token W4A4 rows) or two (two-term hi + lo W4A4 rows)" },
};
