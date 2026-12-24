//! EXL3 MoE expert selection: the 512T top-k, softmax and grouping by expert, with optional member chunks.

const Launcher = @import("../launches.zig").Launcher;
const util = @import("util.zig");
const S = util.S;
const Args = util.Args;
const Error = util.Error;
const dim = util.dim;
const invalid = util.invalid;
const verify_most_rows = @import("exl3_moe.zig").verify_most_rows;

/// Fused 512T top-k selection + bf16 softmax + shared gate + expert grouping for M <= 128, E <= 256, top_k <= 8.
pub fn moeSelectGroup(
    l: *const Launcher,
    logits: u64,
    pick: u64,
    wts: u64,
    uids: u64,
    ucount: u64,
    members: u64,
    rows: usize,
    experts: usize,
    top_k: usize,
    include_shared: bool,
    maxm: usize,
    s: S,
) Error!void {
    return moeSelectGroupItems(l, logits, pick, wts, uids, ucount, members, rows, experts, top_k, include_shared, maxm, 0, 0, s);
}

/// moeSelectGroup that also lists each expert's member chunks past its first `chunk` in `xitems` (0: none).
pub fn moeSelectGroupItems(
    l: *const Launcher,
    logits: u64,
    pick: u64,
    wts: u64,
    uids: u64,
    ucount: u64,
    members: u64,
    rows: usize,
    experts: usize,
    top_k: usize,
    include_shared: bool,
    maxm: usize,
    xitems: u64,
    chunk: usize,
    s: S,
) Error!void {
    if ((xitems == 0) != (chunk == 0)) return invalid("exl3 moe_select_group items");
    if (rows == 0 or rows > verify_most_rows or experts == 0 or experts > 256 or top_k == 0 or top_k > 8 or maxm == 0) {
        return invalid("exl3 moe_select_group");
    }
    var a: Args = .{};
    try a.add(logits);
    try a.add(pick);
    try a.add(wts);
    try a.add(uids);
    try a.add(ucount);
    try a.add(members);
    try a.add(@as(c_int, @intCast(rows)));
    try a.add(@as(c_int, @intCast(experts)));
    try a.add(@as(c_int, @intCast(top_k)));
    try a.add(@as(c_int, @intFromBool(include_shared)));
    try a.add(@as(c_int, @intCast(maxm)));
    try a.add(xitems);
    try a.add(@as(c_int, @intCast(chunk)));
    const f = if (rows > 16) l.exl3.moe_select_group_m128 else l.exl3.moe_select_group;
    try l.go(f, dim(1, 1, 1), dim(512, 1, 1), 0, s, &a);
}
