//! ocrz core: pure computation, no I/O.
const std = @import("std");

pub const version = "0.1.0";
pub const metrics = @import("metrics.zig");
pub const image = @import("image.zig");
pub const gemm = @import("nn/gemm.zig");
pub const ctc = @import("nn/ctc.zig");
pub const layers = @import("nn/layers.zig");
pub const model = @import("nn/model.zig");

test {
	std.testing.refAllDecls(@This());
}
