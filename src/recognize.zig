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

const image_mod = @import("image.zig");
const model = @import("nn/model.zig");
const ctc = @import("nn/ctc.zig");
const charset = @import("charset.zig");
const Allocator = std.mem.Allocator;

/// Architecture id 1: the default 32-pixel recognizer over the current alphabet.
pub const default_architecture = model.defaultArchitecture(charset.class_count);
pub const default_architecture_id: u16 = 1;

pub const dense_architecture = model.denseFramesArchitecture(charset.class_count);
pub const dense_architecture_id: u16 = 2;

pub fn architectureFor(id: u16) ?[]const model.Layer {
	return switch (id) {
		default_architecture_id => &default_architecture,
		dense_architecture_id => &dense_architecture,
		else => null,
	};
}

pub const ReadError = Allocator.Error || error{InvalidModel};

pub const Logits = struct {
	/// frames x classes, row-major (caller owns); empty for lines too narrow.
	scores: []f32,
	frames: usize,
	classes: usize,
};

/// The recognizer's per-frame class scores for one line, after the same
/// framing, resizing and ink conversion readLine uses (for other decoders).
pub fn lineLogits(allocator: Allocator, architecture: []const model.Layer, params: []const f32, line: Gray) ReadError!Logits {
	if (params.len != model.parameterCount(architecture)) return error.InvalidModel;
	const framed = try frameLine(allocator, line);
	defer framed.deinit(allocator);
	const resized = try image_mod.resizeToHeight(allocator, framed, line_height);
	defer resized.deinit(allocator);
	const empty: Logits = .{ .scores = try allocator.alloc(f32, 0), .frames = 0, .classes = charset.class_count };
	const shape = model.outputShape(architecture, .{ .channels = 1, .height = line_height, .width = resized.width }) catch return empty;
	if (shape.width == 0) return empty;
	allocator.free(empty.scores);
	const ink = try allocator.alloc(f32, resized.pixels.len);
	defer allocator.free(ink);
	inkFromGray(f32, resized, ink);
	var trace = model.forward(f32, allocator, architecture, params, ink, line_height, resized.width) catch |err| switch (err) {
		error.OutOfMemory => return error.OutOfMemory,
		error.InvalidShape => return error.InvalidModel,
	};
	defer trace.deinit();
	return .{ .scores = try model.logits(f32, allocator, &trace), .frames = shape.width, .classes = shape.channels };
}

/// Read one text line: add paper-colored margins, resize to the model height,
/// convert to ink, run the
/// network, best-path CTC decode, and return UTF-8 text (caller owns).
/// Lines too narrow to yield a CTC frame read as empty.
pub fn readLine(allocator: Allocator, architecture: []const model.Layer, params: []const f32, line: Gray) ReadError![]u8 {
	const lg = try lineLogits(allocator, architecture, params, line);
	defer allocator.free(lg.scores);
	const decoded = try ctc.greedyDecode(allocator, f32, lg.scores, lg.frames, lg.classes);
	defer allocator.free(decoded);
	return charset.decode(allocator, decoded) catch |err| switch (err) {
		error.OutOfMemory => return error.OutOfMemory,
		error.Unsupported => return error.InvalidModel,
	};
}

/// Margin added around every line before recognition, as fractions of its height.
pub const frame_vertical: f32 = 0.2;
pub const frame_horizontal: f32 = 0.4;

/// Estimated paper brightness: the 90th percentile of the line's pixels.
pub fn paperLevel(line: Gray) u8 {
	var histogram = [_]usize{0} ** 256;
	for (line.pixels) |p| histogram[p] += 1;
	const target = line.pixels.len * 9 / 10;
	var cumulative: usize = 0;
	for (histogram, 0..) |count, level| {
		cumulative += count;
		if (cumulative > target) return @intCast(level);
	}
	return 255;
}

/// Surround a line with paper-colored margins so tightly cropped lines (ascenders
/// touching the edge, glyphs at the ends) match the framing the model trained on.
pub fn frameLine(allocator: Allocator, line: Gray) Allocator.Error!Gray {
	const h: f32 = @floatFromInt(line.height);
	const top: u32 = @intFromFloat(@round(h * frame_vertical));
	const side: u32 = @intFromFloat(@round(h * frame_horizontal));
	const framed = try Gray.init(allocator, line.width + 2 * side, line.height + 2 * top);
	@memset(framed.pixels, paperLevel(line));
	for (0..line.height) |y| {
		@memcpy(framed.pixels[(y + top) * framed.width + side ..][0..line.width], line.pixels[y * line.width ..][0..line.width]);
	}
	return framed;
}

const layout = @import("layout.zig");
const deskew = @import("deskew.zig");

/// Read a whole page: level its skew (deskew.zig), find its text lines in
/// reading order (layout.findLines), read each, and join them with newlines.
/// Returns UTF-8 (caller owns).
pub fn readPage(allocator: Allocator, architecture: []const model.Layer, params: []const f32, page: Gray) ReadError![]u8 {
	if (params.len != model.parameterCount(architecture)) return error.InvalidModel;
	const level = try deskew.deskew(allocator, page);
	defer level.deinit(allocator);
	const boxes = try layout.findLines(allocator, level);
	defer allocator.free(boxes);
	var out: std.ArrayList(u8) = .empty;
	errdefer out.deinit(allocator);
	for (boxes, 0..) |box, i| {
		const line = image_mod.cropBox(allocator, level, box.x, box.y, box.width, box.height) catch |err| switch (err) {
			error.OutOfMemory => return error.OutOfMemory,
			error.OutOfBounds => unreachable,
		};
		defer line.deinit(allocator);
		const text = try readLine(allocator, architecture, params, line);
		defer allocator.free(text);
		if (i > 0) try out.append(allocator, '\n');
		try out.appendSlice(allocator, text);
	}
	return out.toOwnedSlice(allocator);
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

fn testParams(allocator: Allocator) ![]f32 {
	const params = try allocator.alloc(f32, model.parameterCount(&default_architecture));
	var prng = std.Random.DefaultPrng.init(3);
	model.initParameters(f32, &default_architecture, prng.random(), params);
	return params;
}

fn stripes(allocator: Allocator, width: u32, height: u32) !Gray {
	const img = try Gray.init(allocator, width, height);
	for (0..height) |y| for (0..width) |x| {
		img.pixels[y * width + x] = if (x % 7 < 2 and y > height / 4 and y < 3 * height / 4) 20 else 235;
	};
	return img;
}

test "readLine returns deterministic valid UTF-8 for any input height" {
	const params = try testParams(testing.allocator);
	defer testing.allocator.free(params);
	for ([_]u32{ 16, 32, 57 }) |h| {
		const img = try stripes(testing.allocator, 300, h);
		defer img.deinit(testing.allocator);
		const a = try readLine(testing.allocator, &default_architecture, params, img);
		defer testing.allocator.free(a);
		const b = try readLine(testing.allocator, &default_architecture, params, img);
		defer testing.allocator.free(b);
		try testing.expectEqualStrings(a, b);
		try testing.expect(std.unicode.utf8ValidateSlice(a));
	}
}

test "readLine rejects a parameter count that does not match the architecture" {
	const img = try stripes(testing.allocator, 100, 32);
	defer img.deinit(testing.allocator);
	const params = [_]f32{0} ** 10;
	try testing.expectError(error.InvalidModel, readLine(testing.allocator, &default_architecture, &params, img));
}


test "paper level is the 90th percentile brightness" {
	var pixels: [100]u8 = undefined;
	for (&pixels, 0..) |*p, i| p.* = @intCast(i * 2);
	try testing.expectEqual(@as(u8, 180), paperLevel(.{ .width = 10, .height = 10, .pixels = &pixels }));
}

test "frameLine pads with paper color and keeps the line intact in the middle" {
	const line = try stripes(testing.allocator, 50, 20);
	defer line.deinit(testing.allocator);
	const framed = try frameLine(testing.allocator, line);
	defer framed.deinit(testing.allocator);
	try testing.expectEqual(@as(u32, 20 + 2 * 4), framed.height);
	try testing.expectEqual(@as(u32, 50 + 2 * 8), framed.width);
	const paper = paperLevel(line);
	for (0..framed.width) |x| {
		try testing.expectEqual(paper, framed.at(@intCast(x), 0));
		try testing.expectEqual(paper, framed.at(@intCast(x), framed.height - 1));
	}
	for (0..line.height) |y| for (0..line.width) |x| {
		try testing.expectEqual(line.at(@intCast(x), @intCast(y)), framed.at(@intCast(x + 8), @intCast(y + 4)));
	};
}

test "tiny images read without error and architecture ids resolve" {
	const params = try testParams(testing.allocator);
	defer testing.allocator.free(params);
	for ([_][2]u32{ .{ 1, 1 }, .{ 3, 32 }, .{ 2, 1 } }) |size| {
		const img = try stripes(testing.allocator, size[0], size[1]);
		defer img.deinit(testing.allocator);
		const text = try readLine(testing.allocator, &default_architecture, params, img);
		defer testing.allocator.free(text);
		try testing.expect(std.unicode.utf8ValidateSlice(text));
	}
	try testing.expect(architectureFor(1) != null);
	try testing.expect(architectureFor(3) == null);
}

test "readPage returns one newline-separated entry per detected line" {
	const params = try testParams(testing.allocator);
	defer testing.allocator.free(params);
	const page = try Gray.init(testing.allocator, 500, 200);
	defer page.deinit(testing.allocator);
	@memset(page.pixels, 235);
	for ([_]u32{ 20, 70, 120 }) |top| for (top..top + 28) |y| for (30..430) |x| {
		if (x % 7 < 2) page.pixels[y * page.width + x] = 25;
	};
	const text = try readPage(testing.allocator, &default_architecture, params, page);
	defer testing.allocator.free(text);
	try testing.expectEqual(@as(usize, 2), std.mem.count(u8, text, "\n"));
	try testing.expect(std.unicode.utf8ValidateSlice(text));
	@memset(page.pixels, 235);
	const blank = try readPage(testing.allocator, &default_architecture, params, page);
	defer testing.allocator.free(blank);
	try testing.expectEqualStrings("", blank);
}

test "readPage levels a tilted page before finding lines" {
	const params = try testParams(testing.allocator);
	defer testing.allocator.free(params);
	const page = try Gray.init(testing.allocator, 900, 700);
	defer page.deinit(testing.allocator);
	@memset(page.pixels, 235);
	// Eight lines descending 4 degrees: tilted bands overlap without deskewing.
	const slope = @tan(@as(f32, 4) * std.math.pi / 180);
	for (0..8) |i| for (0..700) |dx| {
		if (dx % 6 >= 2) continue;
		const shift: usize = @intFromFloat(@round(@as(f32, @floatFromInt(dx)) * slope));
		for (0..22) |dy| page.pixels[(100 + i * 48 + dy + shift) * page.width + 80 + dx] = 30;
	};
	const text = try readPage(testing.allocator, &default_architecture, params, page);
	defer testing.allocator.free(text);
	try testing.expectEqual(@as(usize, 7), std.mem.count(u8, text, "\n"));
}

test "architecture id 2 resolves to the dense-frame recognizer" {
	const arch = architectureFor(2) orelse return error.TestExpectedArchitecture;
	try testing.expectEqual(model.parameterCount(&default_architecture), model.parameterCount(arch));
}
