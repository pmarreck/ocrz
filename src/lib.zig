//! ocrz core: pure computation, no I/O.
const std = @import("std");

pub const version = "0.1.0";
pub const metrics = @import("metrics.zig");
pub const charset = @import("charset.zig");
pub const recognize = @import("recognize.zig");
pub const layout = @import("layout.zig");
pub const deskew = @import("deskew.zig");
pub const image = @import("image.zig");
pub const gemm = @import("nn/gemm.zig");
pub const ctc = @import("nn/ctc.zig");
pub const layers = @import("nn/layers.zig");
pub const model = @import("nn/model.zig");
pub const adam = @import("nn/adam.zig");
pub const weights = @import("nn/weights.zig");
pub const lattice = @import("lattice.zig");
pub const beam = @import("beam.zig");
pub const lm_file = @import("lm_file.zig");
pub const parallel = @import("parallel.zig");
pub const small_caps = @import("small_caps.zig");

test {
	std.testing.refAllDecls(@This());
}
