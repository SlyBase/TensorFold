//! Valid parse cases for the Muse Glimmer TF_MG_* settings.
pub fn cases(comptime Case: type) @TypeOf(Cases(Case).all) {
    return Cases(Case).all;
}

fn Cases(comptime Case: type) type {
    return struct {
        const all = [_]Case{
            .{ .name = "TF_MG_DOWN4", .raw = "off", .n = 0 },
            .{ .name = "TF_MG_DOWN4", .raw = "one", .n = 1 },
            .{ .name = "TF_MG_DOWN4", .raw = "two", .n = 2 },
        };
    };
}
