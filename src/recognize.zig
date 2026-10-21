//! Recognition-side preprocessing shared by training and inference, so the
//! model always sees identically prepared input.
const std = @import("std");
const Gray = @import("image.zig").Gray;

/// Model input height in pixels.
pub const line_height: u32 = 32;

/// Convert gray pixels (0 = black) to ink intensities in [0, 1] (1 = ink),
/// stretching each line's darkest pixel to 1 and lightest to 0. A flat image
/// (no contrast) becomes all zeros.
pub fn inkFromGray(comptime T: type, image: Gray, out: []T) void {
	const darkest = std.mem.min(u8, image.pixels);
	const lightest = std.mem.max(u8, image.pixels);
	if (darkest == lightest) {
		@memset(out[0..image.pixels.len], 0);
		return;
	}
	const range: T = @floatFromInt(lightest - darkest);
	for (image.pixels, out[0..image.pixels.len]) |p, *o| o.* = @as(T, @floatFromInt(lightest - p)) / range;
}

// ── Tests ───────────────────────────────────────────────────────────

const testing = std.testing;

test "ink stretches the darkest pixel to 1 and the lightest to 0" {
	var pixels = [_]u8{ 200, 100, 150, 200 };
	var out: [4]f32 = undefined;
	inkFromGray(f32, .{ .width = 4, .height = 1, .pixels = &pixels }, &out);
	try testing.expectEqualSlices(f32, &.{ 0, 1, 0.5, 0 }, &out);
}

test "a flat image has no ink" {
	var pixels = [_]u8{ 180, 180, 180 };
	var out: [3]f32 = undefined;
	inkFromGray(f32, .{ .width = 3, .height = 1, .pixels = &pixels }, &out);
	try testing.expectEqualSlices(f32, &.{ 0, 0, 0 }, &out);
}
