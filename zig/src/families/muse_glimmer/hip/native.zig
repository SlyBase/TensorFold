//! Muse Glimmer 1.5 (ModelOpt NVFP4) for the native HIP server: one rank, text, W4A16 products.
const std = @import("std");
const hip = @import("hip");
const api = @import("engine_api");
const lanes = @import("lanes");
const serve = @import("hip_serve");
const eng = @import("engine.zig");
const Hip = @import("lanes.zig").Hip;

pub const model_type = "muse_glimmer";
pub const also_model_types: []const []const u8 = &.{"muse_glimmer_text"};
pub const formats: []const []const u8 = &.{"modelopt-nvfp4"};
pub const default_context: i64 = 32768;
/// The lane core asks for whole prompts; the family cuts them into chunks of its own (Hip.reach).
pub const prefill_step: u32 = 0;
pub const slide_refusal = "--slide: Muse Glimmer on HIP has no Sliding Weights learner";
pub const confidence_refusal = "--mtp-confidence: Muse Glimmer has no MTP head; its drafts come from a DFlash-2 drafter";
pub const tp_refusal = "--tp: Muse Glimmer on HIP runs on one GPU; serve with --tp 1";

pub fn refusal(o: api.Open) ?[]const u8 {
    if (o.tp != 1) return tp_refusal;
    if (o.mtp_drafts) |n| if (n > 0) return "--mtp-drafts: Muse Glimmer has no MTP head";
    if (o.precision != null) return "--precision: Muse Glimmer's NVFP4 arithmetic on HIP is fixed (W4A16); serve without --precision";
    if (o.prompt_int8) return "--prompt-precision int8: Muse Glimmer's prompt products keep the checkpoint's arithmetic on HIP";
    return null;
}

const Owned = struct {
    gpa: std.mem.Allocator,
    e: *eng.Engine,
    h: *Hip,
    startup: []const u8,
};

pub const Loaded = struct {
    backend: lanes.backend.Backend,
    facts: lanes.Model,
    rows: u32 = eng.round_rows,
    ctx: *anyopaque,
    deinit: *const fn (*anyopaque) void,
    streams: usize,
    startup: []const u8,
    offer: serve.Offer,
};

fn refuse(a: std.mem.Allocator, problem: *[]const u8, comptime fmt: []const u8, args: anytype) error{Refused} {
    problem.* = std.fmt.allocPrint(a, fmt, args) catch fmt;
    return error.Refused;
}

fn release(ptr: *anyopaque) void {
    const own: *Owned = @ptrCast(@alignCast(ptr));
    own.e.ctx.makeCurrent() catch {};
    own.h.deinit();
    own.e.deinit();
    own.gpa.free(own.startup);
    own.gpa.destroy(own);
}

pub fn open(a: std.mem.Allocator, gpa: std.mem.Allocator, io: std.Io, dev: hip.Device, dir: []const u8, o: serve.Options, problem: *[]const u8) !Loaded {
    if (o.world != 1 or o.rank != 0 or dev.group != null) return refuse(a, problem, "{s}", .{tp_refusal});
    if (o.cache_gib) |g| if (g > 0) std.log.info("muse_glimmer HIP: no prompt cache yet; --prompt-cache-gib is ignored", .{});
    // the policy's prefill_step (--policy prefill_step=N) is the prompt chunk; the ring holds a chunk past the window
    const chunk = @max(@as(usize, dev.policy.prefill_step), eng.round_rows);
    const e = eng.Engine.load(gpa, io, dev, dir, .{ .window = o.window, .streams = o.streams, .chunk = chunk, .fixed = o.fixed }) catch |err| return refuse(a, problem, "cannot load Muse Glimmer on HIP: {s}", .{@import("sys").optional_libraries.explain(err) orelse @errorName(err)});
    errdefer e.deinit();
    const h = try Hip.init(gpa, e);
    errdefer h.deinit();
    const own = try gpa.create(Owned);
    errdefer gpa.destroy(own);
    const startup = try std.fmt.allocPrint(gpa, "Muse Glimmer 1.5 NVFP4 (W4A16) on HIP {s}, device {d}; weights {d:.2} GiB; {d} streams at context {d}, {d:.2} GiB cache each; prompt chunks of {d} rows", .{
        hip.kernels.arch,
        dev.index,
        @as(f64, @floatFromInt(e.w.bytes)) / (1 << 30),
        e.caches.len,
        e.window,
        @as(f64, @floatFromInt(e.layout.bytes)) / (1 << 30),
        chunk,
    });
    own.* = .{ .gpa = gpa, .e = e, .h = h, .startup = startup };
    return .{ .backend = h.backend(), .facts = h.facts(), .ctx = own, .deinit = release, .streams = e.caches.len, .startup = startup, .offer = .{} };
}

pub fn follow(a: std.mem.Allocator, _: std.mem.Allocator, _: std.Io, _: hip.Device, _: []const u8, _: serve.Options, problem: *[]const u8) !void {
    return refuse(a, problem, "{s}", .{tp_refusal});
}

test "muse_glimmer hip native: refusals come before any load" {
    try std.testing.expectEqualStrings(tp_refusal, refusal(.{ .dir = "d", .model_type = model_type, .tp = 2 }).?);
    try std.testing.expect(refusal(.{ .dir = "d", .model_type = model_type, .mtp_drafts = 2 }) != null);
    try std.testing.expect(refusal(.{ .dir = "d", .model_type = model_type }) == null);
}
