//! A chat request's chat_template_kwargs reach the template as variables; the server's own switches keep theirs.
const std = @import("std");
const json = @import("json");
const HfText = @import("hf_text.zig").HfText;
const Cx = @import("errors.zig").Cx;

test "chat_template_kwargs: a request's current_date renders in place of the template's default" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "tokenizer.json", .data =
        \\{"model":{"type":"BPE","vocab":{"H":0},"merges":[]},"added_tokens":[]}
    });
    try tmp.dir.writeFile(io, .{ .sub_path = "tokenizer_config.json", .data =
        \\{"chat_template":"{{ current_date | default('today') }}|{{ enable_thinking }}|{{ messages[0].content }}"}
    });
    const dir = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    var problem: []const u8 = "";
    const loaded = try HfText.load(gpa, io, dir, null, a, &problem);
    defer loaded.deinit();
    const text = loaded.text();
    const messages = (try json.parse(a, "[{\"role\":\"user\",\"content\":\"H\"}]")).ok;
    // the chat route's template fields (openai.copiedFields) carry the request's kwargs to the render
    var cx: Cx = .{ .a = a };
    const body = (try json.parse(a, "{\"chat_template_kwargs\":{\"current_date\":\"2026-01-01\",\"enable_thinking\":\"x\",\"messages\":[]}}")).ok;
    const fields = try @import("openai.zig").copiedFields(&cx, body);
    const kwargs = (json.Value{ .object = fields }).get("chat_template_kwargs");
    try std.testing.expect(kwargs != null);
    try std.testing.expectEqualStrings("today|False|H", (try text.render(a, messages, .{}, &problem)).text);
    // enable_thinking and messages stay the server's: only the other names pass
    try std.testing.expectEqualStrings("2026-01-01|False|H", (try text.render(a, messages, .{ .template_kwargs = kwargs }, &problem)).text);
    try std.testing.expectEqualStrings("today|False|H", (try text.render(a, messages, .{ .template_kwargs = .{ .string = "x" } }, &problem)).text);
}

/// Renders the template_kwargs' current_date (or "none"), then each message's content.
const Dated = struct {
    fn text(t: *@This()) @import("model_text.zig").Text {
        var base: late.DropLate = .{};
        var vt = base.text().vtable.*;
        vt.render = render;
        const held = std.testing.allocator.create(@import("model_text.zig").Text.VTable) catch unreachable;
        held.* = vt;
        return .{ .ctx = t, .vtable = held };
    }

    fn render(_: *anyopaque, a: std.mem.Allocator, messages: json.Value, options: @import("model_text.zig").RenderOptions, _: *[]const u8) @import("model_text.zig").Error!@import("model_text.zig").Rendered {
        var out: std.ArrayList(u8) = .empty;
        const date = if (options.template_kwargs) |kw| late.textOf(kw, "current_date") else "none";
        try out.print(a, "[{s}]", .{date});
        if (messages == .array) for (messages.array) |m| try out.appendSlice(a, late.textOf(m, "content"));
        return .{ .text = out.items };
    }
};

const late = @import("late_system_test.zig");

test "chat_template_kwargs: a chat request's kwargs reach the render through the HTTP route" {
    var dated: Dated = .{};
    const t = dated.text();
    defer std.testing.allocator.destroy(t.vtable);
    var backend: late.Capture = .{ .reply = "Done." };
    defer std.testing.allocator.free(backend.prompt);
    const srv = try @import("root.zig").Server.init(std.testing.allocator, std.testing.io, backend.engine(), t, .{
        .served_name = "m",
        .model_ids = &.{"m"},
        .enable_thinking = false,
        .use_drafts = false,
    }, null);
    defer srv.deinit();
    const body = "{\"model\":\"m\",\"max_tokens\":8,\"messages\":[{\"role\":\"user\",\"content\":\"go\"}],\"chat_template_kwargs\":{\"current_date\":\"2026-01-01\"}}";
    const got = try late.exchange(srv, "/v1/chat/completions", body);
    defer std.testing.allocator.free(got.body);
    try std.testing.expectEqual(@as(u16, 200), got.status);
    const prompt = try std.testing.allocator.alloc(u8, backend.prompt.len);
    defer std.testing.allocator.free(prompt);
    for (backend.prompt, prompt) |id, *byte| byte.* = @intCast(id);
    try std.testing.expectEqualStrings("[2026-01-01]go", prompt);
}
