//! Flash Next for the native server on HIP: the checkpoint and its rank's bytes admitted before anything loads.
const std = @import("std");
const hip = @import("hip");
const lanes = @import("lanes");
const serve = @import("hip_serve");
const config = @import("../config.zig");
const index = @import("../index.zig");
const plan = @import("plan.zig");
const Spec = @import("../spec.zig").Spec;
const Engine = @import("engine.zig").Engine;
const cache = @import("cache.zig");
const lanes_mod = @import("lanes.zig");
const vision = @import("vision.zig");
const worker = @import("worker.zig");
const native_draft = @import("native_draft.zig");

pub const model_type = "qwen4_exp";
/// Most MTP drafts `--mtp-drafts` may ask of the head.
pub const mtp_max_drafts = @import("facts.zig").mtp_max_drafts;
/// The MLX affine checkpoints the plan admits (2- to 8-bit codes in groups of 32 to 128), and EXL3 mul1 on one GPU.
pub const formats: []const []const u8 = &.{ "mlx-q3g32", "mlx-q4g32", "mlx-q6g32", "exl3" };
/// Positions a stream holds when neither --context nor the checkpoint's config names a window.
pub const default_context: i64 = 32768;
/// The engine cuts prompts itself.
pub const prefill_step: u32 = 0;
/// Flash Next's MTP floor on one RDNA 3.5 GPU serving alone, unless `--mtp-confidence` says otherwise.
pub const mtp_confidence_rdna3_5: f64 = 0.8;
/// --drafter loads a DFlash2 drafter (Qwen4-35B-A3B-Dflash2) over the engine's taps, on one rank.
pub const takes_drafter = true;
/// Device bytes a rank keeps for the forward's scratch until the engine counts its own.
pub const scratch_bytes: u64 = 2 << 30;

/// What the native server drives, as the other HIP families hand it over.
pub const Loaded = struct {
    backend: lanes.backend.Backend,
    facts: lanes.Model,
    rows: u32,
    ctx: *anyopaque,
    deinit: *const fn (*anyopaque) void,
    streams: usize,
    startup: []const u8,
    offer: serve.Offer = .{},
    /// The DFlash2 drafter --drafter loaded, its taps filling the streams' rings (null: none).
    drafter: ?lanes.drafter.Drafter = null,
};

pub const Refused = error{Refused};

fn refuse(a: std.mem.Allocator, problem: *[]const u8, comptime fmt: []const u8, args: anytype) Refused {
    problem.* = std.fmt.allocPrint(a, fmt, args) catch fmt;
    return error.Refused;
}

fn gibs(bytes: u64) f64 {
    return @as(f64, @floatFromInt(bytes)) / (1 << 30);
}

/// The checkpoint's verdict: its format and tensors, and whether a rank's share and one stream fit `room`.
pub const Verdict = struct {
    spec: Spec,
    weights: u64,
    host: u64,
    /// The longest window one stream may hold beside the weights and scratch.
    most: u64,
    fits: bool,
};

/// Admits `c` with the index text `index_json` on rank `rank` of `world` at `window` positions in `room` bytes.
pub fn admit(a: std.mem.Allocator, gpa: std.mem.Allocator, c: *const config.Config, index_json: []const u8, world: u32, rank: u32, window: u64, room: u64, problem: *[]const u8) Refused!Verdict {
    return admitWithPolicy(a, gpa, c, index_json, world, rank, window, room, .{}, problem);
}

/// `admit` with load-time `policy`: when `policy.kv != .device`, decouples context length from VRAM.
pub fn admitWithPolicy(
    a: std.mem.Allocator,
    gpa: std.mem.Allocator,
    c: *const config.Config,
    index_json: []const u8,
    world: u32,
    rank: u32,
    window: u64,
    room: u64,
    policy: hip.Policy,
    problem: *[]const u8,
) Refused!Verdict {
    const spec = c.global_affine;
    if (spec.group != 32) return refuse(a, problem, "Flash Next on HIP reads group-32 MLX affine checkpoints; this one has groups of {d}", .{spec.group});
    _ = index.admit(gpa, index_json, c) catch |err| return refuse(a, problem, "the checkpoint's index lacks a Flash Next tensor ({s})", .{@errorName(err)});
    const w = plan.weights(c, spec, world) catch |err| return refuse(a, problem, "--tp {d} does not split Flash Next's heads, experts and vocabulary evenly ({s})", .{ world, @errorName(err) });
    const token = if (policy.kv == .device)
        plan.tokenBytes(c, world, 2) catch return refuse(a, problem, "Flash Next's layer types are unreadable", .{})
    else
        plan.tieredTokenBytes(c, world) catch return refuse(a, problem, "Flash Next's layer types are unreadable", .{});
    const stream = if (policy.kv == .device)
        plan.streamBytes(c, world) catch return refuse(a, problem, "Flash Next's DeltaNet heads do not split over --tp {d}", .{world})
    else
        plan.tieredStreamBytes(c, world, 2, policy.kv_window, policy.kv_hot_blocks) catch return refuse(a, problem, "Flash Next's DeltaNet heads do not split over --tp {d}", .{world});
    const most = plan.Fit.window(room, w.device(rank), scratch_bytes, token, stream);
    return .{ .spec = spec, .weights = w.device(rank), .host = w.host, .most = most, .fits = most >= window };
}

/// Checks VRAM, host RAM, and NVMe disk budgets together and refuses any overcommit with the exact bottleneck.
pub fn admitResources(
    a: std.mem.Allocator,
    c: *const config.Config,
    world: u32,
    window: u64,
    policy: hip.Policy,
    weights_vram: u64,
    vram_room: u64,
    host_avail: u64,
    nvme_avail: u64,
    want_streams: u64,
    problem: *[]const u8,
) Refused!plan.TierFit {
    const mode: plan.TierMode = switch (policy.kv) {
        .device => .device,
        .host => .host,
        .nvme => .nvme,
    };
    const fit = plan.admitTiered(
        c,
        world,
        2,
        window,
        mode,
        policy.kv_window,
        policy.kv_hot_blocks,
        policy.kv_host_mib,
        weights_vram,
        scratch_bytes,
        vram_room,
        host_avail,
        nvme_avail,
        want_streams,
    ) catch |err| return refuse(a, problem, "Flash Next tiered admission failed ({s})", .{@errorName(err)});
    fit.checkOvercommit(want_streams) catch |err| switch (err) {
        error.VramOvercommit => return refuse(
            a,
            problem,
            "Flash Next kv={t} at {d} tokens needs {d:.2} GiB VRAM/stream ({d} fit of {d} requested)",
            .{ policy.kv, window, gibs(fit.vram_per_stream), fit.vram_fit, want_streams },
        ),
        error.HostOvercommit => return refuse(
            a,
            problem,
            "Flash Next kv={t} at {d} tokens needs {d:.2} GiB host RAM/stream and {d:.2} GiB is available ({d} fit of {d})",
            .{ policy.kv, window, gibs(fit.host_per_stream), gibs(host_avail), fit.host_fit, want_streams },
        ),
        error.NvmeOvercommit => return refuse(
            a,
            problem,
            "Flash Next kv=nvme at {d} tokens needs {d:.2} GiB disk/stream and {d:.2} GiB is free ({d} fit of {d})",
            .{ window, gibs(fit.nvme_per_stream), gibs(nvme_avail), fit.nvme_fit, want_streams },
        ),
    };
    return fit;
}

fn hostAvailableBytes(gpa: std.mem.Allocator, io: std.Io) u64 {
    if (@import("builtin").os.tag != .linux) return std.math.maxInt(u64);
    const text = hip.admission.procText(gpa, io, "/proc/meminfo") orelse return std.math.maxInt(u64);
    defer gpa.free(text);
    const m = hip.admission.meminfo(text) orelse return std.math.maxInt(u64);
    return m.available;
}

const LinuxStatfs = extern struct {
    f_type: isize,
    f_bsize: isize,
    f_blocks: u64,
    f_bfree: u64,
    f_bavail: u64,
    f_files: u64,
    f_ffree: u64,
    f_fsid: [2]i32,
    f_namelen: isize,
    f_frsize: isize,
    f_flags: isize,
    f_spare: [4]isize,
};

fn diskAvailableBytes(dir: []const u8) u64 {
    if (@import("builtin").os.tag != .linux) return std.math.maxInt(u64);
    var path_buf: [192]u8 = @splat(0);
    if (dir.len >= path_buf.len) return 0;
    @memcpy(path_buf[0..dir.len], dir);
    var st: LinuxStatfs = undefined;
    const rc = std.os.linux.syscall2(.statfs, @intFromPtr(&path_buf), @intFromPtr(&st));
    if (std.os.linux.errno(rc) != .SUCCESS) return 0;
    const unit: u64 = if (st.f_frsize > 0) @intCast(st.f_frsize) else if (st.f_bsize > 0) @intCast(st.f_bsize) else 4096;
    return st.f_bavail *| unit;
}

fn readIndex(a: std.mem.Allocator, io: std.Io, dir: []const u8) ![]u8 {
    const path = try std.fs.path.join(a, &.{ dir, "model.safetensors.index.json" });
    return std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(1 << 26));
}

/// The bytes this rank's card grants a plan.
fn cardRoom(gpa: std.mem.Allocator, io: std.Io, dev: hip.Device) !u64 {
    var r = try hip.Runtime.open();
    defer r.close();
    var ctx = try hip.Context.init(&r, dev.index);
    defer ctx.deinit();
    const pool = try hip.admission.budget(gpa, io, ctx);
    return pool.room(hip.usage(false).device);
}

/// Admission before anything loads: the format, the tensors and whether the rank's share and one stream fit.
fn check(
    a: std.mem.Allocator,
    gpa: std.mem.Allocator,
    io: std.Io,
    dev: hip.Device,
    dir: []const u8,
    o: anytype,
    problem: *[]const u8,
) Refused!void {
    var c = config.Config.read(gpa, io, dir) catch |err| return refuse(a, problem, "{s} is not a Flash Next checkpoint the HIP engine reads ({s})", .{ dir, @errorName(err) });
    defer c.deinit();
    const text = readIndex(a, io, dir) catch |err| return refuse(a, problem, "cannot read {s}/model.safetensors.index.json ({s})", .{ dir, @errorName(err) });
    var bytes = cardRoom(gpa, io, dev) catch |err| return refuse(a, problem, "the native HIP engine cannot read the GPU's memory ({s})", .{@errorName(err)});
    if (@hasField(@TypeOf(o), "vision")) if (o.vision) |lim| {
        if (vision.Vision.config(gpa, io, dir)) |vc| {
            const vb = vision.Vision.bytes(vc.c, lim) catch |err| return refuse(a, problem, "Flash Next vision limits invalid ({s})", .{@errorName(err)});
            bytes -|= vb;
        } else |err| switch (err) {
            error.NoQwenVision => {},
            else => return refuse(a, problem, "Flash Next vision config unreadable ({s})", .{@errorName(err)}),
        }
    };
    if (c.format == .exl3) return checkExl3(a, gpa, io, &c, text, o, dev.policy, bytes, problem);
    const v = admitWithPolicy(a, gpa, &c, text, o.world, o.rank, o.window, bytes, dev.policy, problem) catch |err| return err;
    if (!v.fits) return refuse(
        a,
        problem,
        "Flash Next {d}-bit on {d} rank(s) holds {d:.2} GiB of weights a rank " ++
            "({d:.1} GiB of n-gram tables in host memory) and {d:.1} GiB of scratch, " ++
            "of the {d:.2} GiB this card grants: a {d}-token window does not fit (at most {d}); " ++
            "lower --context, add ranks (--tp), or use a lower-bit checkpoint",
        .{ v.spec.bits, o.world, gibs(v.weights), gibs(v.host), gibs(scratch_bytes), gibs(bytes), o.window, v.most },
    );
    if (dev.policy.kv != .device) {
        const host_avail = hostAvailableBytes(gpa, io);
        const nvme_avail = if (dev.policy.kv == .nvme) diskAvailableBytes(dev.policy.kv_dir.slice() orelse "/tmp") else std.math.maxInt(u64);
        _ = try admitResources(a, &c, o.world, o.window, dev.policy, v.weights, bytes, host_avail, nvme_avail, 1, problem);
    }
}

/// An EXL3 checkpoint's admission (exl3_admit.zig): one rank, its names, its bytes and tiered resources in `room`.
fn checkExl3(a: std.mem.Allocator, gpa: std.mem.Allocator, io: std.Io, c: *const config.Config, text: []const u8, o: anytype, policy: hip.Policy, room: u64, problem: *[]const u8) Refused!void {
    var missing: []const u8 = "";
    const v = @import("exl3_admit.zig").admitWithPolicy(a, c, text, o.world, o.window, room, scratch_bytes, policy, &missing) catch |err| return switch (err) {
        error.Exl3OneRank => refuse(a, problem, "Flash Next EXL3 on HIP serves on one GPU; serve without --tp", .{}),
        error.MissingExl3Tensor => refuse(a, problem, "the EXL3 checkpoint's index lacks {s}", .{missing}),
        else => refuse(a, problem, "the EXL3 checkpoint's index is unreadable ({s})", .{@errorName(err)}),
    };
    if (!v.fits) return refuse(
        a,
        problem,
        "Flash Next EXL3 holds {d:.2} GiB of weights ({d:.1} GiB of n-gram tables in host memory) and {d:.1} GiB of " ++
            "scratch, of the {d:.2} GiB this card grants: a {d}-token window does not fit (at most {d}); lower --context",
        .{ gibs(v.weights), gibs(v.host), gibs(scratch_bytes), gibs(room), o.window, v.most },
    );
    if (policy.kv != .device) {
        const host_avail = hostAvailableBytes(gpa, io);
        const nvme_avail = if (policy.kv == .nvme) diskAvailableBytes(policy.kv_dir.slice() orelse "/tmp") else std.math.maxInt(u64);
        _ = try admitResources(a, c, o.world, o.window, policy, v.weights, room, host_avail, nvme_avail, 1, problem);
    }
}

/// The positions a stream holds: the window and a verify's rows past it, on 64.
fn capacity(window: usize) usize {
    return std.mem.alignForward(usize, window + cache.max_window + 1, 64);
}

fn engineOf(
    gpa: std.mem.Allocator,
    io: std.Io,
    dev: hip.Device,
    dir: []const u8,
    o: anytype,
    steps: *hip.Startup,
) !*Engine {
    return Engine.load(gpa, io, dir, .{
        .device = dev.index,
        .rank = o.rank,
        .world = o.world,
        .group = dev.group,
        .startup = steps,
        .policy = dev.policy,
        .capacity = capacity(o.window),
        .chunk = @max(dev.policy.prefill_step, dev.policy.fill_rows),
        .fallback = if (dev.fallback_step) |s| @max(s, dev.policy.fill_rows) else null,
        .want = @max(o.streams, 1),
        .mark_sides = markSides(o),
        .vision = if (@hasField(@TypeOf(o), "vision")) o.vision else null,
    });
}

/// One rank's engine at the window every rank took, and the streams every rank's memory holds.
const Prepared = struct { e: *Engine, window: usize, fit: usize, per: usize, room: u64, shared: bool = false, why: []const u8 = "" };

/// Every rank, in steps over the link: rank 0's window, this rank's admission and engine, then the streams that fit.
fn prepare(
    a: std.mem.Allocator,
    gpa: std.mem.Allocator,
    io: std.Io,
    dev: hip.Device,
    dir: []const u8,
    o: anytype,
    steps: *hip.Startup,
    problem: *[]const u8,
) (Refused || std.mem.Allocator.Error)!Prepared {
    // every rank sizes its caches for rank 0's window: the windows rank 0 sends fit them
    var mine = o;
    mine.window = @intCast((try steps.together(a, .{ o.window, 0 }, .first, problem))[0]);
    check(a, gpa, io, dev, dir, mine, problem) catch |err| {
        steps.refuse(problem.*);
        return err;
    };
    _ = try steps.together(a, .{ 0, 0 }, .first, problem);
    const e = engineOf(gpa, io, dev, dir, mine, steps) catch |err| return switch (err) {
        error.PeerRefused, error.LinkFailed => steps.stoppedBy(a, problem),
        else => steps.refuseAll(
            a,
            problem,
            "the native HIP engine cannot load Flash Next from {s} ({s})",
            .{ dir, @errorName(err) },
        ),
    };
    errdefer e.deinit();
    // the streams the memory left after the weights and the scratch holds at the window
    const pool = hip.admission.budget(gpa, io, e.ctx) catch |err| return steps.refuseAll(
        a,
        problem,
        "the native HIP engine cannot read the GPU's memory ({s})",
        .{@errorName(err)},
    );
    const room = pool.room(hip.usage(false).device);
    const has_drafter = @hasField(@TypeOf(o), "drafter") and o.drafter != null;
    const per = e.streamBytesFor(capacity(mine.window), !has_drafter);
    var local_fit: u64 = room / per;
    var why: []const u8 = std.fmt.allocPrint(a, "{d:.2} GiB of VRAM a stream, {d:.2} GiB left", .{ gibs(per), gibs(room) }) catch "";
    if (dev.policy.kv != .device) {
        const cap = capacity(mine.window);
        const host_per = plan.tieredHostBytes(&e.cfg, mine.world, e.act.size(), cap, dev.policy.kv == .host, e.o.policy.kv_host_mib) catch std.math.maxInt(u64);
        const host_avail = hostAvailableBytes(gpa, io);
        if (host_per > 0 and host_avail / host_per < local_fit) {
            local_fit = host_avail / host_per;
            why = std.fmt.allocPrint(a, "{d:.2} GiB of host RAM a stream, {d:.2} GiB available", .{ gibs(host_per), gibs(host_avail) }) catch "";
        }
        if (dev.policy.kv == .nvme) {
            const disk_per = plan.tieredDiskBytes(&e.cfg, mine.world, e.act.size(), cap) catch std.math.maxInt(u64);
            const disk_avail = diskAvailableBytes(dev.policy.kv_dir.slice() orelse "/tmp");
            if (disk_per > 0 and disk_avail / disk_per < local_fit) {
                local_fit = disk_avail / disk_per;
                why = std.fmt.allocPrint(a, "{d:.2} GiB of kv_dir disk a stream, {d:.2} GiB free", .{ gibs(disk_per), gibs(disk_avail) }) catch "";
            }
        }
    }
    // the least over the ranks: a follower takes a stream's caches when rank 0 begins it
    const fit: usize = @intCast((try steps.together(a, .{ local_fit, 0 }, .least, problem))[0]);
    // every rank holds the same least, so every rank refuses here alike
    if (fit == 0) return refuse(
        a,
        problem,
        "one stream at a {d}-token window takes {d:.2} GiB and {d:.2} GiB is left after the weights; " ++
            "lower --context or add ranks (--tp)",
        .{ mine.window, gibs(per), gibs(room) },
    );
    const shared = hip.admission.sharesHost(gpa, io, e.ctx);
    return .{ .e = e, .window = mine.window, .fit = fit, .per = per, .room = room, .shared = shared, .why = why };
}

const Owned = struct {
    gpa: std.mem.Allocator,
    e: *Engine,
    fx: *lanes_mod.Fx,
    startup: []const u8,
    draft: ?*native_draft.Draft = null,

    fn release(p: *anyopaque) void {
        const own: *Owned = @ptrCast(@alignCast(p));
        const e = own.e;
        own.free();
        e.deinit();
    }

    /// Everything but the engine.
    fn free(own: *Owned) void {
        if (own.draft) |d| d.deinit();
        own.fx.deinit();
        own.gpa.free(own.startup);
        own.gpa.destroy(own);
    }
};

/// One mark side per stream when one rank keeps prompts so chunks run past the kept row.
fn markSides(o: anytype) usize {
    if (!@hasField(@TypeOf(o), "cache_gib") or o.world != 1) return 0;
    return if (o.cache_gib) |g| @intFromBool(g > 0) else 1;
}

/// The prompt cache's bytes: the flag's, else 16 GiB; on shared pages no more than the room the streams leave.
fn promptCacheBytes(flag: ?f64, shared: bool, room: u64, streams: u64) u64 {
    if (flag) |g| return @intFromFloat(g * (1 << 30));
    const most: u64 = 16 << 30;
    return if (shared) @min(most, room -| streams) else most;
}

test promptCacheBytes {
    const g: u64 = 1 << 30;
    // a card: host RAM is apart
    try std.testing.expectEqual(@as(u64, 16 * g), promptCacheBytes(null, false, 20 * g, 16 * g));
    // shared: what the streams leave
    try std.testing.expectEqual(@as(u64, 4 * g), promptCacheBytes(null, true, 20 * g, 16 * g));
    // shared, roomy: the default
    try std.testing.expectEqual(@as(u64, 16 * g), promptCacheBytes(null, true, 40 * g, 8 * g));
    // nothing left: no cache
    try std.testing.expectEqual(@as(u64, 0), promptCacheBytes(null, true, 16 * g, 16 * g));
    // the flag wins
    try std.testing.expectEqual(@as(u64, 12 * g), promptCacheBytes(12.0, true, 16 * g, 16 * g));
}

/// Rank 0's lanes over `p.e` for `streams` streams, with the server's startup line.
fn lanesOf(gpa: std.mem.Allocator, dev: hip.Device, o: anytype, p: Prepared, streams: usize) !*Owned {
    const own = try gpa.create(Owned);
    errdefer gpa.destroy(own);
    const fx = try lanes_mod.Fx.init(gpa, p.e, streams);
    errdefer fx.deinit();
    // the first stream's caches at load: a first prompt otherwise waits on allocating and clearing them
    try p.e.makeFirstSlot();
    // kept prompt states live in host memory: --prompt-cache-gib, else 16 GiB (on shared pages, what the streams leave)
    fx.keepPrompts(promptCacheBytes(o.cache_gib, p.shared, p.room, p.per * streams));
    var why: [96]u8 = undefined;
    const narrowed = if (p.e.narrowed) |n|
        std.fmt.bufPrint(&why, " ({d}-row chunks would admit fewer of the streams asked for)", .{n}) catch ""
    else
        "";
    const startup = try std.fmt.allocPrint(
        gpa,
        "HIP {s} device {d}, rank {d} of {d}: Flash Next, {d:.2} GiB on the device, " ++
            "{d} stream{s} of {d} positions, {d:.2} GiB each; prompts in {d}-row chunks{s}",
        .{
            hip.kernels.arch,
            dev.index,
            o.rank,
            o.world,
            gibs(hip.usage(false).device),
            streams,
            if (streams == 1) "" else "s",
            capacity(p.window),
            gibs(p.per),
            p.e.o.chunk,
            narrowed,
        },
    );
    own.* = .{ .gpa = gpa, .e = p.e, .fx = fx, .startup = startup };
    return own;
}

/// The engine for `dir` on `dev`; under tensor parallelism this is rank 0, which serves.
pub fn open(
    a: std.mem.Allocator,
    gpa: std.mem.Allocator,
    io: std.Io,
    dev: hip.Device,
    dir: []const u8,
    o: anytype,
    problem: *[]const u8,
) anyerror!Loaded {
    var steps: hip.Startup = .{ .link = if (dev.group) |g| g.link() else null };
    const p = try prepare(a, gpa, io, dev, dir, o, &steps, problem);
    errdefer p.e.deinit();
    if (p.fit < o.streams and o.fixed) return steps.refuseAll(
        a,
        problem,
        "--parallel {d} does not fit at a {d}-token window ({s}): serve --parallel {d}, or lower --context",
        .{ o.streams, p.window, p.why, p.fit },
    );
    const asked = @min(p.fit, @max(o.streams, 1));
    // the drafter's taps come before the first slot (lanesOf times the windows on one): each slot's ring with it
    const dir_d: ?[]const u8 = if (comptime @hasField(@TypeOf(o), "drafter")) o.drafter else null;
    const d: ?*native_draft.Draft = if (dir_d) |x| native_draft.open(gpa, io, p.e, x, asked) catch |err| return steps.refuseAll(
        a,
        problem,
        "the native HIP engine cannot load the drafter {s} over Flash Next ({s})",
        .{ x, @errorName(err) },
    ) else null;
    var unowned = d;
    errdefer if (unowned) |x| x.deinit();
    // the drafter's weights, scratch, shared prompt ring and each slot's compact tap + drafter rings come out of room
    const cap = capacity(p.window);
    const per = if (d) |x| native_draft.streamBytes(p.e, cap, x) else p.per;
    const fit = if (d) |x| blk: {
        const room = (hip.admission.budget(gpa, io, p.e.ctx) catch |err| return steps.refuseAll(a, problem, "the native HIP engine cannot read the GPU's memory ({s})", .{@errorName(err)})).room(hip.usage(false).device);
        break :blk @min(p.fit, native_draft.fitStreams(room, p.e, cap, x));
    } else p.fit;
    if (fit < o.streams and o.fixed) return steps.refuseAll(a, problem, "--parallel {d} with the drafter does not fit at a {d}-token window ({d:.2} GiB of VRAM a stream with its draft taps): serve --parallel {d}, drop --drafter, or lower --context", .{ o.streams, p.window, gibs(per), fit });
    var p_fit = p;
    p_fit.per = per;
    const streams = @min(fit, asked);
    const credited: u64 = if (d) |x| x.pool.items.len * x.streamBytes() else 0;
    @import("kv_pages.zig").open(p.e, streams, per, credited) catch |err| return steps.refuseAll(a, problem, "the native HIP engine cannot make the KV page pool ({s})", .{@errorName(err)});
    const own = lanesOf(gpa, dev, o, p_fit, streams) catch |err| return steps.refuseAll(
        a,
        problem,
        "the native HIP engine cannot start Flash Next's lanes ({s})",
        .{@errorName(err)},
    );
    if (d) |x| native_draft.price(x, own.fx.timed);
    own.draft = d;
    unowned = null;
    errdefer own.free();
    // rank 0 serves only once every follower is ready behind it
    _ = try steps.together(a, .{ 0, 0 }, .first, problem);
    if (dev.group) |g| own.fx.withLink(g.link());
    return .{
        .backend = own.fx.backend(),
        .facts = own.fx.facts(),
        .rows = cache.max_window,
        .ctx = own,
        .deinit = Owned.release,
        .streams = streams,
        .startup = own.startup,
        .offer = .{ .vision = serve.vision.offer(p.e.vision) },
        .drafter = if (d) |x| x.drafter() else null,
    };
}

/// A rank above 0: holds its share of the model and runs rank 0's steps until rank 0 stops.
pub fn follow(a: std.mem.Allocator, gpa: std.mem.Allocator, io: std.Io, dev: hip.Device, dir: []const u8, o: anytype, problem: *[]const u8) anyerror!void {
    var steps: hip.Startup = .{ .link = dev.group.?.link() };
    const p = try prepare(a, gpa, io, dev, dir, o, &steps, problem);
    defer p.e.deinit();
    _ = try steps.together(a, .{ 0, 0 }, .first, problem);
    try worker.follow(gpa, p.e, dev.group.?.link());
}

const gib: u64 = 1 << 30;

fn fixture(bits: u8) !config.Config {
    var buf: [16]u8 = undefined;
    const text = try std.mem.replaceOwned(u8, std.testing.allocator, @embedFile("../fixtures/config.json"), "\"bits\": 6", try std.fmt.bufPrint(&buf, "\"bits\": {d}", .{bits}));
    defer std.testing.allocator.free(text);
    return config.parse(std.testing.allocator, text);
}

test "admission: the 4-bit checkpoint on four V620s takes the model's window, on one it is refused with a reason" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var c = try fixture(4);
    defer c.deinit();
    var problem: []const u8 = "";
    const idx = @embedFile("../fixtures/index.json");
    const four = try admit(a, std.testing.allocator, &c, idx, 4, 0, 262144, 28 * gib, &problem);
    const one = try admit(a, std.testing.allocator, &c, idx, 1, 0, 4096, 28 * gib, &problem);
    try std.testing.expect(four.fits and four.most >= 262144 and !one.fits and one.most == 0);
    try std.testing.expectError(error.Refused, admit(a, std.testing.allocator, &c, idx, 3, 0, 4096, 28 * gib, &problem));
    try std.testing.expect(std.mem.indexOf(u8, problem, "--tp 3") != null);
    try std.testing.expectError(error.Refused, admit(a, std.testing.allocator, &c, "{\"weight_map\": {\"x\": \"a.safetensors\"}}", 4, 0, 4096, 28 * gib, &problem));
    try std.testing.expect(std.mem.indexOf(u8, problem, "lacks") != null);
}

test "admission: on two W7800s the 3-bit checkpoint takes the model's window and the 4-bit one a shorter window" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const idx = @embedFile("../fixtures/index.json");
    var problem: []const u8 = "";
    var q3 = try fixture(3);
    defer q3.deinit();
    var q4 = try fixture(4);
    defer q4.deinit();
    const three = try admit(a, std.testing.allocator, &q3, idx, 2, 0, 262144, 43 * gib, &problem);
    const four = try admit(a, std.testing.allocator, &q4, idx, 2, 0, 262144, 43 * gib, &problem);
    try std.testing.expect(three.fits and !four.fits and four.most >= 65536 and four.weights > three.weights and four.host > three.host);
    var tp: hip.Policy = .{};
    try tp.apply("kv=host");
    const tiered = try admitWithPolicy(a, std.testing.allocator, &q4, idx, 2, 0, 262144, 43 * gib, tp, &problem);
    try std.testing.expect(tiered.fits and tiered.most >= 262144);
    try std.testing.expectError(error.Refused, admitResources(a, &q4, 1, 450_000, .{}, 20 * gib, 30 * gib, 64 * gib, 200 * gib, 2, &problem));
    try std.testing.expect(std.mem.indexOf(u8, problem, "VRAM") != null);
    try std.testing.expectError(error.Refused, admitResources(a, &q4, 1, 450_000, tp, 19 * gib, 30 * gib, 10 * gib, 200 * gib, 2, &problem));
    try std.testing.expect(std.mem.indexOf(u8, problem, "host RAM") != null);
    var np: hip.Policy = .{};
    try np.apply("kv=nvme,kv_host_mib=256");
    try std.testing.expectError(error.Refused, admitResources(a, &q4, 1, 450_000, np, 19 * gib, 30 * gib, 19 * gib, 20 * gib, 3, &problem));
    try std.testing.expect(std.mem.indexOf(u8, problem, "disk") != null);
}
