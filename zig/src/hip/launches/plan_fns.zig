//! plan.hip, plan_rows.hip and the planned DeltaNet kernels, resolved once at load.

const Module = @import("../module.zig").Module;
const Function = @import("../module.zig").Function;
const Error = @import("util.zig").Error;

/// The kernels over a round's plan: KV writes, taps, scores, attend/apply, keep and the planned DeltaNet steps.
pub const PlanFns = struct {
    kv_write: Function,
    kv_write_act: Function,
    /// A drafter's tap rings: a round's rows from the plan, and a prompt's rows from one position.
    tap: Function,
    tap_rows: Function,
    tap_ring_rows: Function,
    score: [2]Function, // fp16, bf16
    score_act: [2]Function,
    score2: [2]Function, // the same at two keys a warp, for short spans
    score2_act: [2]Function,
    score256: [2]Function, // d 256 on long spans, kScoreSteps steps a block
    score256_act: [2]Function,
    /// score256, q fp32, in a multi-row launch (plan_rows.hip): one-row slots' rows, then the others' chunks
    score256_lone: [2]Function,
    score256_rows: [2]Function,
    sum_act: Function,
    attend: [2]Function,
    apply: [2]Function,
    /// apply at d 256 on long spans, q fp32, in a multi-row launch (plan_rows.hip): as score256_lone and _rows
    apply_lone: [2]Function,
    apply_rows: [2]Function,
    keep: Function,
    gather: Function,
    gdn: [2]Function, // dk 128, 16
    gdn1: Function, // dk 128, single-token multi-slot (0 LDS)
    gdn_conv1: Function, // dk 128, fused conv + a/b + single-token multi-slot
    gdn_conv1_b1: Function, // dk 128, 1 WG per value head for batched multi-slot (>=4)
    gdn_replay: [2]Function, // dk 128, 16
    gdn_anchor: Function,
    gdn_anchor_flush: Function,
    gdn_conv_anchor: Function,
    gdn_conv_anchor_m8: Function,
    page_write: Function,
    page_gather: Function,

    /// Every plan kernel from plan.hip (`pl`), plan_rows.hip (`plr`) and the gated-delta image (`gd`).
    pub fn load(pl: Module, plr: Module, gd: Module) Error!PlanFns {
        return .{
            .kv_write = try pl.function("tf_plan_kv_write"),
            .kv_write_act = try pl.function("tf_plan_kv_write_act"),
            .tap = try pl.function("tf_plan_tap"),
            .tap_rows = try pl.function("tf_tap_rows"),
            .tap_ring_rows = try pl.function("tf_tap_ring_rows"),
            .score = .{ try pl.function("tf_plan_score_f16"), try pl.function("tf_plan_score_bf16") },
            .score_act = .{ try pl.function("tf_plan_score_act_f16"), try pl.function("tf_plan_score_act_bf16") },
            .score2 = .{ try pl.function("tf_plan_score2_f16"), try pl.function("tf_plan_score2_bf16") },
            .score2_act = .{ try pl.function("tf_plan_score2_act_f16"), try pl.function("tf_plan_score2_act_bf16") },
            .score256 = .{ try pl.function("tf_plan_score256_f16"), try pl.function("tf_plan_score256_bf16") },
            .score256_act = .{ try pl.function("tf_plan_score256_act_f16"), try pl.function("tf_plan_score256_act_bf16") },
            .score256_lone = .{ try plr.function("tf_plan_lone_score256_f16"), try plr.function("tf_plan_lone_score256_bf16") },
            .score256_rows = .{ try plr.function("tf_plan_rows_score256_f16"), try plr.function("tf_plan_rows_score256_bf16") },
            .sum_act = try pl.function("tf_sum_partials_act"),
            .attend = .{ try pl.function("tf_plan_attend_f16"), try pl.function("tf_plan_attend_bf16") },
            .apply = .{ try pl.function("tf_plan_apply_f16"), try pl.function("tf_plan_apply_bf16") },
            .apply_lone = .{ try plr.function("tf_plan_lone_apply_f16"), try plr.function("tf_plan_lone_apply_bf16") },
            .apply_rows = .{ try plr.function("tf_plan_rows_apply_f16"), try plr.function("tf_plan_rows_apply_bf16") },
            .keep = try pl.function("tf_plan_keep"),
            .gather = try pl.function("tf_plan_gather"),
            .gdn = .{ try gd.function("tf_gdn_plan_128"), try gd.function("tf_gdn_plan_16") },
            .gdn1 = try gd.function("tf_gdn_plan1_128"),
            .gdn_conv1 = try gd.function("tf_gdn_conv_plan1_128"),
            .gdn_conv1_b1 = try gd.function("tf_gdn_conv_plan1_128_b1"),
            .gdn_replay = .{ try gd.function("tf_gdn_replay_128"), try gd.function("tf_gdn_replay_16") },
            .gdn_anchor = try gd.function("tf_gdn_anchor_128"),
            .gdn_anchor_flush = try gd.function("tf_gdn_anchor_flush_128"),
            .gdn_conv_anchor = try gd.function("tf_gdn_conv_anchor_128"),
            .gdn_conv_anchor_m8 = try gd.function("tf_gdn_conv_anchor_128_m8"),
            .page_write = try pl.function("tf_page_write"),
            .page_gather = try pl.function("tf_page_gather"),
        };
    }
};
