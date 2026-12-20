//! Muse Glimmer's HIP head softcap under the gates: 20 tanh(x / 20) in place over the logits.
const std = @import("std");
const hip = @import("hip");
const core = @import("core");
const mg = @import("muse_glimmer_ops");
const Rig = @import("contract_rig.zig").Rig;
const Profile = @import("contract_entry.zig").Profile;
const m = @import("contract_muse_glimmer_ref.zig");

const c = core.contract.spec;
const g = core.contract.gates;

fn depth(_: c.Shape) usize {
    return 0;
}

const softcap_smoke = [_]c.Shape{ .{ .rows = 1, .n = m.vocab, .k = 1 }, .{ .rows = 3, .n = m.vocab, .k = 1 } };
const softcap_full = softcap_smoke ++ [_]c.Shape{.{ .rows = 32, .n = m.vocab, .k = 1 }};

pub const Softcap = struct {
    const vt = g.hooks(Softcap);
    rig: Rig,
    ops: *const mg.Ops,
    profile: Profile,
    arena: std.heap.ArenaAllocator,
    shape: c.Shape = undefined,
    x: []f64 = &.{},
    dev: struct { x: u64 = 0, out: u64 = 0 } = .{},

    pub fn init(a: std.mem.Allocator, r: *const hip.Runtime, s: hip.Stream, ops: *const mg.Ops, profile: Profile) Softcap {
        return .{ .rig = .{ .a = a, .r = r, .s = s }, .ops = ops, .profile = profile, .arena = .init(a) };
    }

    pub fn deinit(p: *Softcap) void {
        p.rig.deinit();
        p.arena.deinit();
    }

    pub fn kernel(p: *Softcap) g.Kernel {
        const s: c.Spec = .{
            .name = "hip Muse Glimmer softcap",
            .accum = .none,
            .depth = depth,
            // divide, tanh (two ulp), product
            .ops = 6,
            .out = .bf16,
            .in_place = true,
            .served = m.pick(p.profile, &softcap_smoke, &softcap_full),
            .tiles = .{ .{}, .{ .size = 256 }, .{} },
        };
        return .{ .spec = s, .ctx = p, .vt = &vt };
    }

    pub fn count(p: *Softcap) usize {
        return p.shape.rows * p.shape.n;
    }

    pub fn prepare(p: *Softcap, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.n == 0 or shape.rows * shape.n > 64 << 20) return false;
        p.rig.reset();
        _ = p.arena.reset(.retain_capacity);
        p.shape = shape;
        const a = p.arena.allocator();
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const n = p.count();
        const xb = try a.alloc(u16, n);
        // logits up to +-80 reach the cap's flat ends
        m.randomBf16(rng, xb, 80);
        if (fill == .nonfinite) m.plant(xb, shape.n);
        p.x = try a.alloc(f64, n);
        for (p.x, xb) |*v, b| v.* = m.val(b);
        p.dev.x = try p.rig.input(std.mem.sliceAsBytes(xb));
        p.dev.out = try p.rig.output(n * 2);
        return true;
    }

    pub fn run(p: *Softcap) !void {
        const s = p.rig.s;
        const n = p.count();
        const dst: hip.DeviceBuffer = .{ .r = p.rig.r, .ptr = @ptrFromInt(p.dev.out), .len = n * 2 };
        try dst.copyFromAsync(0, p.dev.x, n * 2, s);
        try p.ops.softcap(s, p.dev.out, n, m.softcap);
        try s.synchronize();
    }

    pub fn reference(p: *Softcap, want: []f64, mag: []f64) !void {
        const cap: f64 = m.softcap;
        for (want, mag, p.x) |*w, *a, x| {
            w.* = cap * std.math.tanh(x / cap);
            a.* = @abs(w.*);
        }
    }
};
