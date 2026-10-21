//! ocrz core: pure computation, no I/O.
const std = @import("std");

pub const version = "0.1.0";
pub const metrics = @import("metrics.zig");
pub const image = @import("image.zig");

test {
	std.testing.refAllDecls(@This());
}
