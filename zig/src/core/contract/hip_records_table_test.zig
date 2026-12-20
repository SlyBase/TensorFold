const std = @import("std");
const hip = @import("hip_records.zig");
const mgv = @import("hip_records_muse_glimmer_vision.zig").records;
const mgt = @import("hip_records_muse_glimmer.zig").records;
const mgp = @import("hip_records_mg_prefill.zig").records;
const mg = @import("hip_records_mg_attention.zig").records;

test "table rows: HIP base records retain all original values and order" {
    try std.testing.expectEqual(@as(usize, 41), hip.own_count);
    try std.testing.expectEqual(@as(usize, 446), hip.base_records.len);
    try std.testing.expectEqual(@as(usize, 454 + @import("hip_records_flashnext_decode.zig").records.len + mgv.len + mgt.len + mg.len + mgp.len + @import("hip_records_nvfp4.zig").wmma_records.len), hip.records.len);
    const bytes = try std.json.Stringify.valueAlloc(std.testing.allocator, hip.records[0..hip.base_records.len], .{});
    defer std.testing.allocator.free(bytes);
    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(bytes, &digest, .{});
    try std.testing.expectEqualStrings("8dc0cfe694bae84428716571d8b20202d89aa8bb08d1f6596b1b6e198151a592", &std.fmt.bytesToHex(digest, .lower));
}

test "table rows: EXL3 extensions follow the frozen base exactly once in symbol order" {
    const extensions = @import("hip_records_exl3.zig").routed_records;
    const symbols = [_][]const u8{
        "tf_exl3_rot_in_routed",     "tf_exl3_linear_routed_k4",  "tf_exl3_linear_routed_k6",
        "tf_exl3_linear_routed_k8",  "tf_exl3_linear_routed_k10", "tf_exl3_linear_routed_k12",
        "tf_exl3_linear_routed_k16", "tf_exl3_plain",
    };
    try std.testing.expectEqual(symbols.len, extensions.len);
    const fnd = @import("hip_records_flashnext_decode.zig").records;
    try std.testing.expectEqual(hip.base_records.len + extensions.len + fnd.len + mgv.len + mgt.len + mg.len + mgp.len + @import("hip_records_nvfp4.zig").wmma_records.len, hip.records.len);
    for (symbols, extensions, hip.records[hip.base_records.len..][0..extensions.len]) |symbol, expected, actual| {
        try std.testing.expectEqualStrings(symbol, actual.launch.symbol);
        try std.testing.expect(std.meta.eql(expected, actual));
        var count: usize = 0;
        for (hip.records) |r| if (std.mem.eql(u8, r.launch.symbol, symbol)) {
            count += 1;
        };
        try std.testing.expectEqual(@as(usize, 1), count);
    }
}

test "table rows: flashnext decode fusion extensions follow EXL3 routed records uniquely" {
    const routed = @import("hip_records_exl3.zig").routed_records;
    const fnd = @import("hip_records_flashnext_decode.zig").records;
    const start = hip.base_records.len + routed.len;
    try std.testing.expectEqual(start + fnd.len + mgv.len + mgt.len + mg.len + mgp.len + @import("hip_records_nvfp4.zig").wmma_records.len, hip.records.len);
    for (fnd, hip.records[start..][0..fnd.len]) |expected, actual| {
        try std.testing.expect(std.meta.eql(expected, actual));
        var count: usize = 0;
        for (hip.records) |r| if (std.mem.eql(u8, r.launch.symbol, expected.launch.symbol)) {
            count += 1;
        };
        try std.testing.expectEqual(@as(usize, 1), count);
    }
}

test "table rows: Muse Glimmer vision records follow the flashnext decode records uniquely" {
    const start = hip.records.len - @import("hip_records_nvfp4.zig").wmma_records.len - mgp.len - mg.len - mgt.len - mgv.len;
    for (mgv, hip.records[start..][0..mgv.len]) |expected, actual| {
        try std.testing.expect(std.meta.eql(expected, actual));
        var count: usize = 0;
        for (hip.records) |r| if (std.mem.eql(u8, r.launch.symbol, expected.launch.symbol)) {
            count += 1;
        };
        try std.testing.expectEqual(@as(usize, 1), count);
    }
}

test "table rows: Muse Glimmer text records follow its vision records uniquely" {
    const start = hip.records.len - @import("hip_records_nvfp4.zig").wmma_records.len - mgp.len - mg.len - mgt.len;
    for (mgt, hip.records[start..][0..mgt.len]) |expected, actual| {
        try std.testing.expect(std.meta.eql(expected, actual));
        var count: usize = 0;
        for (hip.records) |r| if (std.mem.eql(u8, r.launch.symbol, expected.launch.symbol)) {
            count += 1;
        };
        try std.testing.expectEqual(@as(usize, 1), count);
    }
}

test "table rows: Muse Glimmer attention records follow its text records uniquely" {
    const start = hip.records.len - @import("hip_records_nvfp4.zig").wmma_records.len - mgp.len - mg.len;
    for (mg, hip.records[start..][0..mg.len]) |expected, actual| {
        try std.testing.expect(std.meta.eql(expected, actual));
        var count: usize = 0;
        for (hip.records) |r| if (std.mem.eql(u8, r.launch.symbol, expected.launch.symbol)) {
            count += 1;
        };
        try std.testing.expectEqual(@as(usize, 1), count);
    }
}

test "table rows: Muse Glimmer prompt products follow its attention records uniquely" {
    const start = hip.records.len - @import("hip_records_nvfp4.zig").wmma_records.len - mgp.len;
    for (mgp, hip.records[start..][0..mgp.len]) |expected, actual| {
        try std.testing.expect(std.meta.eql(expected, actual));
        var count: usize = 0;
        for (hip.records) |r| if (std.mem.eql(u8, r.launch.symbol, expected.launch.symbol)) {
            count += 1;
        };
        try std.testing.expectEqual(@as(usize, 1), count);
    }
}

test "table rows: gfx12 NVFP4 WMMA records close the table uniquely" {
    const wmma = @import("hip_records_nvfp4.zig").wmma_records;
    const start = hip.records.len - wmma.len;
    for (wmma, hip.records[start..]) |expected, actual| {
        try std.testing.expect(std.meta.eql(expected, actual));
        var count: usize = 0;
        for (hip.records) |r| if (std.mem.eql(u8, r.launch.symbol, expected.launch.symbol)) {
            count += 1;
        };
        try std.testing.expectEqual(@as(usize, 1), count);
    }
}
