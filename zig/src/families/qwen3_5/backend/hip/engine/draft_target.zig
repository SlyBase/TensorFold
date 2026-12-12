//! The qwen3_5 HIP engine as the DFlash2 drafter's target: its launches, embedding, head and tap rings.
const hip = @import("hip");
const engine = @import("engine.zig");
const draft = @import("hip_serve").draft;
const draft_prior = @import("../../../draft_prior.zig");

const Engine = engine.Engine;

comptime {
    // the drafter's window check reads its own copy of the rows the engine's tap rings keep
    if (draft.config.tap_window != engine.tap_window) @compileError("the drafter's tap window is the engine's");
}

/// `e` behind the drafter's view; its taps must already be the drafter's. The 27B drafter runs its blocks unmasked.
pub fn of(e: *Engine) draft.Target {
    const m = e.model();
    return .{
        .ctx = e,
        .ops_fn = ops,
        .driver = &e.driver,
        .stream = e.stream,
        .embed = m.embed,
        .head = m.head,
        .act = m.act,
        .shape = draft.config.Target.of(m.spec),
        .taps = m.taps.layers[0..m.taps.n],
        .tap_rows = &m.taps.rows,
        .split = m.tp != null,
        .prior = &draft_prior.prior,
    };
}

fn ops(ctx: *anyopaque, arena: *hip.Arena) hip.ops.Ops {
    const e: *Engine = @ptrCast(@alignCast(ctx));
    return e.ops(arena);
}
