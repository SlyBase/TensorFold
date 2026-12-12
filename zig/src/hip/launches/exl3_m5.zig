//! M5 plain-x1 decode launches: fused MoE down+combine, fused GDN gnorm+out_proj, and aux_stream HIP-graph overlap.

const std = @import("std");
const abi = @import("../abi.zig");
const runtime = @import("../runtime.zig");
const Launcher = @import("../launches.zig").Launcher;
const Module = @import("../module.zig").Module;
const Function = @import("../module.zig").Function;
const util = @import("util.zig");
const exl3 = @import("exl3.zig");

const S = util.S;
const Args = util.Args;
const Error = util.Error;
const dim = util.dim;
const invalid = util.invalid;

/// Matches Exl3DownSk2CombineM1Args in experts_fused_m5.hpp.
pub const DownSk2CombineM1Args = extern struct {
    xd: u64,
    tp_d: u64,
    k2_d: u64,
    svh_d: u64,
    pick: u64,
    wts: u64,
    z_down: u64,
    flags: u64,
    out: u64,
    y_kind: c_int,
    i: c_int,
    d: c_int,
    slots: c_int,
    strips: c_int = 0,
};

/// Matches Exl3DenseGnormM1Args in dense_fused.hpp.
pub const DenseGnormM1Args = extern struct {
    gnorm_y: u64,
    gnorm_w: u64,
    gnorm_z: u64,
    suh: u64,
    t: u64,
    stride_k: c_longlong,
    stride_nb: c_longlong,
    svh: u64,
    y: u64,
    z: u64,
    flags: u64,
    x_kind: c_int,
    y_kind: c_int,
    gnorm_sig: c_int,
    gnorm_eps: f32,
    k: c_int,
    n: c_int,
    sk: c_int,
};

/// Fused M=2..16 GDN gnorm_out + rot_in + Split-K dense out_proj; matches Exl3DenseGnormM16Args.
pub const DenseGnormM16Args = extern struct {
    gnorm_y: u64,
    gnorm_w: u64,
    gnorm_z: u64,
    suh: u64,
    t: u64,
    stride_k: i64,
    stride_nb: i64,
    svh: u64,
    y: u64,
    z: u64,
    flags: u64,
    x_kind: c_int,
    y_kind: c_int,
    gnorm_sig: c_int,
    gnorm_eps: f32,
    m: c_int,
    k: c_int,
    n: c_int,
    sk: c_int,
};

pub const Fns = struct {
    moe_down_sk2_combine_m1: Function,
    moe_down_fused_m16: Function,
    dense_rot_sk_gnorm_m1: [exl3.group_widths.len]Function,
    dense_rot_sk_gnorm_m16: [2]Function,
    /// The same kernels with 2 or 4 output blocks a workgroup (512 or 1024 threads), which stage a split's x once.
    dense_rot_sk_gnorm_m16w: [2]Function,
    /// Non-blocking auxiliary stream and fork/join events for parallel HIP-graph branches (PLE kv, QSA indexer).
    aux_stream: abi.Stream = null,
    aux_fork: abi.Event = null,
    aux_join: abi.Event = null,

    pub fn load(m: Module) Error!Fns {
        @setEvalBranchQuota(200_000);
        var f: Fns = .{
            .moe_down_sk2_combine_m1 = try m.function("tf_exl3_moe_down_sk2_combine_m1"),
            .moe_down_fused_m16 = try m.function("tf_exl3_moe_down_fused_m16"),
            .dense_rot_sk_gnorm_m1 = undefined,
            .dense_rot_sk_gnorm_m16 = undefined,
            .dense_rot_sk_gnorm_m16w = undefined,
        };
        inline for (exl3.group_widths, 0..) |k2, i| {
            f.dense_rot_sk_gnorm_m1[i] = try m.function(std.fmt.comptimePrint("tf_exl3_dense_rot_sk_gnorm_k{d}_m1", .{k2}));
        }
        inline for ([_]u32{ 12, 16 }, 0..) |k2, i| {
            f.dense_rot_sk_gnorm_m16[i] = try m.function(std.fmt.comptimePrint("tf_exl3_dense_rot_sk_gnorm_k{d}_m16", .{k2}));
            f.dense_rot_sk_gnorm_m16w[i] = try m.function(std.fmt.comptimePrint("tf_exl3_dense_rot_sk_gnorm_k{d}_m16w", .{k2}));
        }
        return f;
    }

    pub fn initAux(f: *Fns, r: *const runtime.Runtime) Error!void {
        const stream_non_blocking: c_uint = 1;
        var st: abi.Stream = null;
        if (r.api.hipStreamCreateWithFlags(&st, stream_non_blocking) != 0) return error.HipFailed;
        errdefer _ = r.api.hipStreamDestroy(st);
        var fk: abi.Event = null;
        if (r.api.hipEventCreateWithFlags(&fk, abi.event_disable_timing) != 0) return error.HipFailed;
        errdefer _ = r.api.hipEventDestroy(fk);
        var jn: abi.Event = null;
        if (r.api.hipEventCreateWithFlags(&jn, abi.event_disable_timing) != 0) return error.HipFailed;
        f.aux_stream = st;
        f.aux_fork = fk;
        f.aux_join = jn;
    }

    pub fn deinitAux(f: *Fns, r: *const runtime.Runtime) void {
        if (f.aux_join != null) {
            _ = r.api.hipEventDestroy(f.aux_join);
            f.aux_join = null;
        }
        if (f.aux_fork != null) {
            _ = r.api.hipEventDestroy(f.aux_fork);
            f.aux_fork = null;
        }
        if (f.aux_stream != null) {
            _ = r.api.hipStreamDestroy(f.aux_stream);
            f.aux_stream = null;
        }
    }
};

/// Fork `aux_stream` from `main` (graph-capture safe via event record + stream wait).
pub fn forkAux(l: *const Launcher, main: S) Error!S {
    if (main == util.counting) return util.counting;
    const aux = l.exl3.m5.aux_stream orelse return invalid("exl3 aux_stream");
    const fk = l.exl3.m5.aux_fork orelse return invalid("exl3 aux_fork");
    if (l.r.api.hipEventRecord(fk, main) != 0) return error.HipFailed;
    if (l.r.api.hipStreamWaitEvent(aux, fk, 0) != 0) return error.HipFailed;
    return aux;
}

/// Join `aux_stream` back into `main` (graph-capture safe via event record + stream wait).
pub fn joinAux(l: *const Launcher, main: S) Error!void {
    if (main == util.counting) return;
    const aux = l.exl3.m5.aux_stream orelse return invalid("exl3 aux_stream");
    const jn = l.exl3.m5.aux_join orelse return invalid("exl3 aux_join");
    if (l.r.api.hipEventRecord(jn, aux) != 0) return error.HipFailed;
    if (l.r.api.hipStreamWaitEvent(main, jn, 0) != 0) return error.HipFailed;
}

/// Fused M=1 SK=2 MoE down + Last-Split finish_combine (128T, 0 sh_xd copy).
pub fn moeDownSk2CombineM1(l: *const Launcher, arg: DownSk2CombineM1Args, s: S) Error!void {
    if (arg.slots <= 0 or arg.slots > 16 or arg.i <= 0 or @rem(arg.i, 256) != 0) return invalid("exl3 moe_down_sk2_combine_m1");
    if (arg.d <= 0 or @rem(arg.d, 128) != 0 or arg.flags == 0 or (arg.y_kind != 0 and arg.y_kind != 2)) {
        return invalid("exl3 moe_down_sk2_combine_m1");
    }
    var a: Args = .{};
    try a.add(arg);
    const nb: usize = @intCast(@divExact(arg.d, 128));
    const slots: usize = @intCast(arg.slots);
    try l.go(l.exl3.m5.moe_down_sk2_combine_m1, dim(nb, slots, 2), dim(128, 1, 1), 0, s, &a);
}

/// Fused M=1 GDN gnorm_out + rot_in + Split-K dense out_proj (256T 4x2, Pair12Map D=4).
pub fn denseRotSkGnormM1(l: *const Launcher, halves: u32, arg: DenseGnormM1Args, s: S) Error!void {
    const wi = exl3.groupWidthIndex(halves) orelse return invalid("exl3 dense_rot_sk_gnorm_m1 width");
    if (arg.k <= 0 or arg.n <= 0 or @rem(arg.k, 128) != 0 or @rem(arg.n, 128) != 0) return invalid("exl3 dense_rot_sk_gnorm_m1");
    if (arg.sk <= 0 or @rem(arg.k, arg.sk * 128) != 0 or @divExact(arg.k, arg.sk) > 2048) return invalid("exl3 dense_rot_sk_gnorm_m1 sk");
    if ((arg.x_kind != 1 and arg.x_kind != 2) or (arg.y_kind != 0 and arg.y_kind != 2)) return invalid("exl3 dense_rot_sk_gnorm_m1 kind");
    if (arg.sk > 1 and (arg.z == 0 or arg.flags == 0)) return invalid("exl3 dense_rot_sk_gnorm_m1 flags");
    var a: Args = .{};
    try a.add(arg);
    const nb: usize = @intCast(@divExact(arg.n, 128));
    const sk: usize = @intCast(arg.sk);
    try l.go(l.exl3.m5.dense_rot_sk_gnorm_m1[wi], dim(nb, sk, 1), dim(256, 1, 1), 0, s, &a);
}

/// Fused M=2..16 GDN gnorm_out + rot_in + Split-K dense out_proj (256T 4x2 an output block, 0-ULP bit-exact).
pub fn denseRotSkGnormM16(l: *const Launcher, halves: u32, arg: DenseGnormM16Args, s: S) Error!void {
    const wi: usize = switch (halves) {
        12 => 0,
        16 => 1,
        else => return invalid("exl3 dense_rot_sk_gnorm_m16 width"),
    };
    if (arg.m < 2 or arg.m > 16 or arg.k <= 0 or arg.n <= 0 or @rem(arg.k, 128) != 0 or @rem(arg.n, 128) != 0)
        return invalid("exl3 dense_rot_sk_gnorm_m16");
    if (arg.sk <= 0 or @rem(arg.k, arg.sk * 128) != 0 or @as(usize, @intCast(arg.m)) * @as(usize, @intCast(@divExact(arg.k, arg.sk))) > 8192)
        return invalid("exl3 dense_rot_sk_gnorm_m16 sk");
    if ((arg.x_kind != 1 and arg.x_kind != 2) or (arg.y_kind != 0 and arg.y_kind != 2))
        return invalid("exl3 dense_rot_sk_gnorm_m16 kind");
    if (arg.sk > 1 and (arg.z == 0 or arg.flags == 0)) return invalid("exl3 dense_rot_sk_gnorm_m16 flags");
    var a: Args = .{};
    try a.add(arg);
    const nb: usize = @intCast(@divExact(arg.n, 128));
    const sk: usize = @intCast(arg.sk);
    const nbw = gnormBlocks(l.dense.wmma12, @intCast(arg.m), nb);
    const f = if (nbw > 1) l.exl3.m5.dense_rot_sk_gnorm_m16w[wi] else l.exl3.m5.dense_rot_sk_gnorm_m16[wi];
    try l.go(f, dim(nb / nbw, sk, 1), dim(256 * nbw, 1, 1), 0, s, &a);
}

/// Output blocks a gnorm dense workgroup holds on gfx12: 2 past 4 rows, 4 past 8, sharing a split's staged x.
pub fn gnormBlocks(gfx12: bool, m: usize, nb: usize) usize {
    if (!gfx12 or m <= 4) return 1;
    if (m > 8 and nb % 4 == 0) return 4;
    return if (nb % 2 == 0) 2 else 1;
}

test "exl3 m5: argument structs match HIP kernel layouts" {
    try std.testing.expectEqual(@as(usize, 9 * 8 + 5 * 4 + 4), @sizeOf(DownSk2CombineM1Args));
    try std.testing.expectEqual(@as(usize, 11 * 8 + 7 * 4 + 4), @sizeOf(DenseGnormM1Args));
}
