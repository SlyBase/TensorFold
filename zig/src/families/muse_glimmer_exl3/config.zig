//! Muse-Glimmer-1.5-30B text checkpoint configuration (EXL3 mul1/mul24 on HIP).

const std = @import("std");

pub const model_type = "muse_glimmer";
pub const text_type = "muse_glimmer_text";
pub const prefix = "model.language_model.";
pub const max_layers = 64;

pub const Config = struct {
    layers: usize,
    hidden: usize,
    intermediate: usize,
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
    window: usize,
    full: [max_layers]bool = @splat(false),
    theta: [max_layers]f64 = @splat(0),
    vocab: usize,
    eps: f64,
    post_eps: f64,
    qk_scale: f64,
    out_mult: f64,
    softcap: f64,
    eos: [8]u32 = @splat(0),
    eos_len: usize = 0,

    pub fn isEos(c: Config, t: u32) bool {
        return std.mem.indexOfScalar(u32, c.eos[0..c.eos_len], t) != null;
    }

    pub fn ropeTheta(c: Config, layer: usize) f32 {
        return @floatCast(c.theta[layer]);
    }

    pub fn windowPast(c: Config, layer: usize) usize {
        return if (c.full[layer]) 0 else c.window;
    }

    pub fn smScale(c: Config) f32 {
        return @floatCast(c.qk_scale * std.math.pow(f64, @floatFromInt(c.head_dim), -0.5));
    }

    pub fn parse(gpa: std.mem.Allocator, config_json: []const u8, generation_json: ?[]const u8) !Config {
        const parsed = try std.json.parseFromSlice(std.json.Value, gpa, config_json, .{});
        defer parsed.deinit();
        if (parsed.value != .object) return error.BadConfig;
        const top = parsed.value.object;
        if (!std.mem.eql(u8, str(top, "model_type") orelse "", model_type)) return error.NotMuseGlimmer;
        if (top.get("quantization_config")) |qv| {
            if (qv != .object) return error.BadConfig;
            if (!std.mem.eql(u8, str(qv.object, "quant_method") orelse "", "exl3")) return error.NotExl3;
            const cb = str(qv.object, "codebook") orelse "mul1";
            if (!std.mem.eql(u8, cb, "mul1") and !std.mem.eql(u8, cb, "mul24")) return error.UnsupportedCodebook;
        } else return error.NotExl3;
        const tv = top.get("text_config") orelse return error.MissingField;
        if (tv != .object) return error.BadConfig;
        const o = tv.object;
        if (!std.mem.eql(u8, str(o, "model_type") orelse text_type, text_type)) return error.NotMuseGlimmer;
        if (boolean(o, "attention_bias") or boolean(o, "tie_word_embeddings")) return error.Unsupported;
        const act = str(o, "hidden_activation") orelse str(o, "hidden_act") orelse "silu";
        if (!std.mem.eql(u8, act, "silu")) return error.UnsupportedActivation;
        if (o.get("rope_parameters")) |rp| if (rp == .object) {
            if (!std.mem.eql(u8, str(rp.object, "rope_type") orelse "default", "default")) return error.UnsupportedRope;
        };
        const sw = try need(o, "sliding_window");
        if (sw <= 1) return error.BadSlidingWindow;
        const layers = try need(o, "num_hidden_layers");
        if (layers == 0 or layers > max_layers) return error.TooManyLayers;
        const heads = try need(o, "num_attention_heads");
        const kv_heads = try need(o, "num_key_value_heads");
        if (heads == 0 or kv_heads == 0 or heads % kv_heads != 0) return error.BadHeadCount;
        const head_dim = try need(o, "head_dim");
        if (head_dim == 0 or head_dim > 256 or (head_dim & 1) != 0) return error.BadHeadDim;
        var c: Config = .{
            .layers = layers,
            .hidden = try need(o, "hidden_size"),
            .intermediate = try need(o, "intermediate_size"),
            .heads = heads,
            .kv_heads = kv_heads,
            .head_dim = head_dim,
            .window = sw - 1,
            .vocab = try need(o, "vocab_size"),
            .eps = try numNeed(o, "rms_norm_eps"),
            .post_eps = if (o.get("post_norm_eps")) |v| try num(v) else try numNeed(o, "rms_norm_eps"),
            .qk_scale = if (o.get("qk_scale_factor")) |v| try num(v) else 1.0,
            .out_mult = if (o.get("output_multiplier")) |v| try num(v) else 1.0,
            .softcap = if (o.get("final_logit_softcapping")) |v| try num(v) else 0.0,
        };
        if (c.hidden == 0 or c.intermediate == 0 or c.vocab == 0) return error.BadConfig;
        if (c.eps <= 0 or c.post_eps <= 0) return error.BadConfig;
        const lt = o.get("layer_types") orelse return error.MissingField;
        if (lt != .array or lt.array.items.len != layers) return error.BadLayerTypes;
        for (lt.array.items, 0..) |item, i| {
            if (item != .string) return error.BadLayerTypes;
            if (std.mem.eql(u8, item.string, "full_attention")) {
                c.full[i] = true;
            } else if (std.mem.eql(u8, item.string, "sliding_attention")) {
                c.full[i] = false;
            } else return error.BadLayerTypes;
        }
        const default_theta: f64 = if (o.get("rope_parameters")) |rp| blk: {
            if (rp == .object) if (rp.object.get("rope_theta")) |tv2| break :blk try num(tv2);
            break :blk 500000.0;
        } else 500000.0;
        if (o.get("layer_rope_theta")) |rt| {
            if (rt != .array or rt.array.items.len != layers) return error.BadLayerRope;
            for (rt.array.items, 0..) |item, i| c.theta[i] = try num(item);
        } else {
            for (0..layers) |i| c.theta[i] = default_theta;
        }
        if (top.get("eos_token_id")) |ev| appendEos(&c, ev);
        if (c.eos_len == 0) {
            if (o.get("eos_token_id")) |ev| appendEos(&c, ev);
        }
        if (generation_json) |gj| {
            const gp = try std.json.parseFromSlice(std.json.Value, gpa, gj, .{});
            defer gp.deinit();
            if (gp.value == .object) if (gp.value.object.get("eos_token_id")) |ev| {
                appendEos(&c, ev);
            };
        }
        return c;
    }
};

fn addEosId(c: *Config, n: i64) void {
    if (n < 0) return;
    const id = std.math.cast(u32, n) orelse return;
    if (id >= c.vocab or c.isEos(id) or c.eos_len >= c.eos.len) return;
    c.eos[c.eos_len] = id;
    c.eos_len += 1;
}

fn appendEos(c: *Config, v: std.json.Value) void {
    switch (v) {
        .integer => |n| addEosId(c, n),
        .array => |arr| for (arr.items) |it| switch (it) {
            .integer => |n| addEosId(c, n),
            else => {},
        },
        else => {},
    }
}

fn str(o: std.json.ObjectMap, key: []const u8) ?[]const u8 {
    const v = o.get(key) orelse return null;
    return if (v == .string) v.string else null;
}

fn boolean(o: std.json.ObjectMap, key: []const u8) bool {
    const v = o.get(key) orelse return false;
    return v == .bool and v.bool;
}

fn need(o: std.json.ObjectMap, key: []const u8) !usize {
    const v = o.get(key) orelse return error.MissingField;
    return switch (v) {
        .integer => |n| if (n >= 0) @intCast(n) else error.BadConfig,
        else => error.BadConfig,
    };
}

fn num(v: std.json.Value) !f64 {
    return switch (v) {
        .integer => |n| @floatFromInt(n),
        .float => |x| x,
        else => error.BadConfig,
    };
}

fn numNeed(o: std.json.ObjectMap, key: []const u8) !f64 {
    return num(o.get(key) orelse return error.MissingField);
}
