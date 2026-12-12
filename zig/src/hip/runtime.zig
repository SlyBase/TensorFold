//! Complete model-free HIP runtime admission; partial symbol tables never escape.
const std = @import("std");
const builtin = @import("builtin");
const platform = @import("sys");
const abi = @import("abi.zig");
pub const Error = error{ DriverUnavailable, MissingSymbol, HipFailed, Invalid };

/// The runtime's file names, most specific first: Windows' unversioned DLL, then the SDK's versioned copies.
const names: []const []const u8 = if (builtin.os.tag == .windows)
    &.{ "amdhip64.dll", "amdhip64_7.dll", "amdhip64_6.dll" }
else
    &.{"libamdhip64.so"};

/// Hardware queues for this process's streams: 2 beats the runtime's 4 for prompts, and 8 slows one-stream decode.
pub const hw_queues = "2";

pub const Runtime = struct {
    lib: platform.DynLib,
    api: abi.Api,

    pub fn open() Error!Runtime {
        if (platform.getenv("TENSORFOLD_HIP")) |path| return openPath(path);
        for (names) |name| {
            return openPath(name) catch |err| switch (err) {
                error.DriverUnavailable => continue,
                else => return err,
            };
        }
        return error.DriverUnavailable;
    }

    pub fn openPath(path: []const u8) Error!Runtime {
        // read when the runtime starts, so set before it loads; a value the environment names stands
        _ = platform.env.setenv("GPU_MAX_HW_QUEUES", hw_queues, 0);
        var lib = platform.DynLib.open(path) catch return error.DriverUnavailable;
        errdefer lib.close();
        const api = try @import("symbols.zig").resolve(abi.Api, &lib);
        try check(api.hipInit(0));
        return .{ .lib = lib, .api = api };
    }

    /// HIP's name for a failed call's result, for logs (`hipErrorOutOfMemory` ...).
    pub fn errorName(self: *const Runtime, result: abi.Result) []const u8 {
        const name = self.api.hipGetErrorName(result) orelse return "unknown HIP error";
        return std.mem.span(name);
    }

    /// The GPUs this process sees.
    pub fn deviceCount(self: *const Runtime) Error!c_int {
        var n: c_int = 0;
        try check(self.api.hipGetDeviceCount(&n));
        return n;
    }

    pub fn close(self: *Runtime) void {
        self.lib.close();
        self.* = undefined;
    }
};

pub fn check(result: abi.Result) Error!void {
    if (result != 0) return error.HipFailed;
}

test "complete runtime refuses absent library" {
    try std.testing.expectError(error.DriverUnavailable, Runtime.openPath("/nonexistent/hip-runtime.so"));
}
