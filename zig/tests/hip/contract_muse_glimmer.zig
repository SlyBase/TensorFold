//! Muse Glimmer's contract entry: every text kernel of the muse_glimmer image through gates 1-4, then its controls.
const std = @import("std");
const hip = @import("hip");
const core = @import("core");
const Profile = @import("contract_entry.zig").Profile;
const Ops = @import("muse_glimmer_ops").Ops;
const norm = @import("contract_muse_glimmer_norm.zig");
const qk = @import("contract_muse_glimmer_qk.zig");
const attn = @import("contract_muse_glimmer_attn.zig");
const combine = @import("contract_muse_glimmer_combine.zig");
const point = @import("contract_muse_glimmer_point.zig");

const g = core.contract.gates;

/// The tests a run owns; each keeps its own buffers, so the list holds pointers into this.
const Set = struct {
    norms: [std.enums.values(norm.Which).len]norm.Norm = undefined,
    qks: [2]qk.Qk = undefined,
    attention: [2]attn.Attention = undefined,
    short: attn.Attention = undefined,
    merge: combine.Combine = undefined,
    drop: combine.Combine = undefined,
    softcap: point.Softcap = undefined,

    fn init(t: *Set, a: std.mem.Allocator, r: *const hip.Runtime, s: hip.Stream, ops: *const Ops, profile: Profile) void {
        for (&t.norms, std.enums.values(norm.Which)) |*x, w| x.* = .init(a, r, s, ops, w, profile);
        for (&t.qks, [_]bool{ true, false }) |*x, rope| x.* = .init(a, r, s, ops, rope, profile);
        for (&t.attention, [_]bool{ false, true }) |*x, global| x.* = .init(a, r, s, ops, global, profile);
        t.short = .init(a, r, s, ops, false, profile);
        t.short.short = true;
        t.merge = .init(a, r, s, ops, profile);
        t.drop = .init(a, r, s, ops, profile);
        t.drop.drop = true;
        t.softcap = .init(a, r, s, ops, profile);
    }

    fn deinit(t: *Set) void {
        for (&t.norms) |*x| x.deinit();
        for (&t.qks) |*x| x.deinit();
        for (&t.attention) |*x| x.deinit();
        t.short.deinit();
        t.merge.deinit();
        t.drop.deinit();
        t.softcap.deinit();
    }

    fn list(t: *Set, a: std.mem.Allocator, out: *std.ArrayList(g.Kernel)) !void {
        for (&t.norms) |*x| try out.append(a, x.kernel());
        for (&t.qks) |*x| try out.append(a, x.kernel());
        for (&t.attention) |*x| try out.append(a, x.kernel());
        try out.append(a, t.merge.kernel());
        try out.append(a, t.softcap.kernel());
        try out.append(a, t.short.kernel());
        try out.append(a, t.drop.kernel());
    }
};

/// Every Muse Glimmer text kernel at the served shapes (smoke: the decode ones), then the two planted controls.
pub fn run(a: std.mem.Allocator, _: std.Io, profile: Profile) anyerror!g.Tally {
    var r = try hip.Runtime.open();
    defer r.close();
    var ctx = try hip.Context.init(&r, 0);
    defer ctx.deinit();
    var s = try hip.Stream.init(&r);
    defer s.deinit();
    var ops = try Ops.load(&r, 0);
    defer ops.unload();
    const set = try a.create(Set);
    defer a.destroy(set);
    set.init(a, &r, s, &ops, profile);
    defer set.deinit();
    var kernels: std.ArrayList(g.Kernel) = .empty;
    defer kernels.deinit(a);
    try set.list(a, &kernels);
    var t: g.Tally = .{};
    try g.runAll(a, kernels.items, 0x6d67, &t);
    return t;
}
