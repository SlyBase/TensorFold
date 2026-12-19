//! The dense OCR decoders' layouts: two query heads a block at head 128 (groups 6 and 2) and 64 (group 2).
const c = @import("core").contract.spec;
const paged = @import("contract_paged_attn.zig");
const Form = paged.Form;
const Cfg = paged.Cfg;

const hpc2_128 = "_ZN20tf_prefill_attention12pattn_kernelILi128ELi8ELi2ELi8EEEvPK13__nv_bfloat16S3_S3_PS1_iiiiifPKix";
const hpc2_64 = "_ZN20tf_prefill_attention12pattn_kernelILi64ELi8ELi2ELi8EEEvPK13__nv_bfloat16S3_S3_PS1_iiiiifPKix";
pub const p128: Form = .{ .prompt = .{ .sym = hpc2_128, .rows = 64, .smem = 8 * 32 * 16 * 16 } };
const p64: Form = .{ .prompt = .{ .sym = hpc2_64, .rows = 64, .smem = 8 * 32 * 8 * 16 } };
const c128: Form = .{ .prompt = .{ .sym = "tf_ctl_pattn_128_hpc2", .rows = 64, .smem = 8 * 32 * 16 * 16 } };
const c64: Form = .{ .prompt = .{ .sym = "tf_ctl_pattn_64_hpc2", .rows = 64, .smem = 8 * 32 * 8 * 16 } };
pub const d128: Form = .{ .decode = .{ .chunk = "tf_nemo_attn_chunk_segs", .merge = "tf_nemo_attn_merge_segs" } };
const dctl: Form = .{ .decode = .{ .chunk = "tf_ctl_nemo_attn_chunk_segs", .merge = "tf_nemo_attn_merge_segs" } };

/// The file's prompt and decode shapes at `h` query heads, and one whole 1024-row prompt chunk from key 0.
fn prompt(comptime h: usize) [4]c.Shape {
    return .{ .{ .rows = 256, .n = h, .k = 0 }, .{ .rows = 64, .n = h, .k = 3000 }, .{ .rows = 100, .n = h, .k = 500 }, .{ .rows = 1024, .n = h, .k = 0 } };
}
fn decode(comptime h: usize) [4]c.Shape {
    return .{ .{ .rows = 1, .n = h, .k = 3000 }, .{ .rows = 16, .n = h, .k = 1500 }, .{ .rows = 128, .n = h, .k = 700 }, .{ .rows = 8, .n = h, .k = 4000 } };
}
const prompt12 = prompt(12);
const prompt16 = prompt(16);
const decode12 = decode(12);
const decode16 = decode(16);

// 48/8 GQA-6 with exact 2K/8K endpoints and offset chunks spanning a page boundary.
pub const prompt48 = [_]c.Shape{
    .{ .rows = 64, .n = 48, .k = 1984 },
    .{ .rows = 64, .n = 48, .k = 8128 },
    .{ .rows = 4, .n = 48, .k = 2046 },
    .{ .rows = 4, .n = 48, .k = 7678 },
};
// Decode k is the endpoint of stream zero, whereas prompt k is the first position.
pub const decode48 = [_]c.Shape{
    .{ .rows = 1, .n = 48, .k = 2048 },
    .{ .rows = 1, .n = 48, .k = 8192 },
    .{ .rows = 4, .n = 48, .k = 2050 },
    .{ .rows = 4, .n = 48, .k = 7682 },
};

pub const cfgs = [_]Cfg{
    // Nanbeige4.3-3B: 48 query heads over 8 KV heads of 128.
    .{ .name = "cuda paged prompt 48/8 heads of 128", .h = 48, .hk = 8, .d = 128, .form = p128, .served = &prompt48 },
    .{ .name = "control: cuda paged prompt 48/8, shifted V dims", .h = 48, .hk = 8, .d = 128, .form = c128, .control = true, .served = &prompt48 },
    .{ .name = "cuda paged decode 48/8 heads of 128", .h = 48, .hk = 8, .d = 128, .form = d128, .served = &decode48 },
    .{ .name = "control: cuda paged decode 48/8, shifted V dims", .h = 48, .hk = 8, .d = 128, .form = dctl, .control = true, .served = &decode48 },
    // dots.mocr: 12 query heads over 2 KV heads of 128
    .{ .name = "cuda paged prompt pattn_kernel<128, 8, 2, 8>, 12/2 heads of 128, 512-key pages", .h = 12, .hk = 2, .d = 128, .form = p128, .served = &prompt12 },
    .{ .name = "control: paged prompt rows at head 128, two heads a block, 12/2, values from the neighbouring 8 dims", .h = 12, .hk = 2, .d = 128, .form = c128, .control = true, .served = &prompt12 },
    .{ .name = "cuda paged decode tf_nemo_attn_chunk_segs + tf_nemo_attn_merge_segs, 12/2 heads of 128, 512-key pages", .h = 12, .hk = 2, .d = 128, .form = d128, .served = &decode12 },
    .{ .name = "control: paged decode at head 128, 12/2, values from the neighbouring lane's dims", .h = 12, .hk = 2, .d = 128, .form = dctl, .control = true, .served = &decode12 },
    // GLM-OCR: 16 query heads over 8 KV heads of 128
    .{ .name = "cuda paged prompt pattn_kernel<128, 8, 2, 8>, 16/8 heads of 128, 512-key pages", .h = 16, .hk = 8, .d = 128, .form = p128, .served = &prompt16 },
    .{ .name = "control: paged prompt rows at head 128, two heads a block, 16/8, values from the neighbouring 8 dims", .h = 16, .hk = 8, .d = 128, .form = c128, .control = true, .served = &prompt16 },
    .{ .name = "cuda paged decode tf_nemo_attn_chunk_segs + tf_nemo_attn_merge_segs, 16/8 heads of 128, 512-key pages", .h = 16, .hk = 8, .d = 128, .form = d128, .served = &decode16 },
    .{ .name = "control: paged decode at head 128, 16/8, values from the neighbouring lane's dims", .h = 16, .hk = 8, .d = 128, .form = dctl, .control = true, .served = &decode16 },
    // Nemotron Parse: 16 query heads over 8 KV heads of 64
    .{ .name = "cuda paged prompt pattn_kernel<64, 8, 2, 8>, 16/8 heads of 64, 512-key pages", .h = 16, .hk = 8, .d = 64, .form = p64, .served = &prompt16 },
    .{ .name = "control: paged prompt rows at head 64, two heads a block, 16/8, values from the neighbouring 8 dims", .h = 16, .hk = 8, .d = 64, .form = c64, .control = true, .served = &prompt16 },
};
