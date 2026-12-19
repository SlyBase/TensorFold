//! A request's ``chat_template_kwargs`` as template variables (``current_date``, say), as vLLM and SGLang pass them.
const std = @import("std");
const json = @import("json");
const Allocator = std.mem.Allocator;

/// Names the server sets itself from the request (its thinking switches, checked hidden tools) or renders with.
const derived = [_][]const u8{ "enable_thinking", "thinking", "reasoning_effort", "clear_thinking", "hidden_tools", "messages", "tools", "add_generation_prompt" };

/// Whether a kwarg reaches the template as given: every name but those the server derives.
pub fn passes(name: []const u8) bool {
    for (derived) |d| if (std.mem.eql(u8, d, name)) return false;
    return true;
}

/// Each passing entry of `kwargs` (an object; anything else gives none) into the template's `context`.
pub fn put(a: Allocator, context: *std.json.ObjectMap, kwargs: ?json.Value) Allocator.Error!void {
    const kw = kwargs orelse return;
    if (kw != .object) return;
    const toStd = @import("hf_text.zig").toStd;
    for (kw.object.keys(), kw.object.values()) |k, v| if (passes(k)) try context.put(a, k, try toStd(a, v));
}
