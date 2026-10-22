//! Grayscale images and Netpbm (PGM/PPM) decoding from in-memory bytes.
//! Pixels are 8-bit luminance, row-major, 0 = black ink, 255 = white paper.
const std = @import("std");
const Allocator = std.mem.Allocator;

pub const Gray = struct {
	width: u32,
	height: u32,
	pixels: []u8,

	pub fn init(allocator: Allocator, width: u32, height: u32) Allocator.Error!Gray {
		const pixels = try allocator.alloc(u8, @as(usize, width) * height);
		return .{ .width = width, .height = height, .pixels = pixels };
	}

	pub fn deinit(self: Gray, allocator: Allocator) void {
		allocator.free(self.pixels);
	}

	pub fn at(self: Gray, x: u32, y: u32) u8 {
		return self.pixels[@as(usize, y) * self.width + x];
	}
};

/// Largest accepted image (pixels); guards allocation against hostile headers.
pub const max_pixels: u64 = 1 << 28;

pub const DecodeError = Allocator.Error || error{ InvalidHeader, UnsupportedFormat, Truncated, TooLarge };

const Header = struct {
	channels: u2,
	width: u32,
	height: u32,
	maxval: u16,
	raster_offset: usize,
};

/// Netpbm header tokenizer: skips whitespace and `#` comments between fields.
const HeaderReader = struct {
	bytes: []const u8,
	pos: usize = 0,

	fn skipSeparators(self: *HeaderReader) void {
		while (self.pos < self.bytes.len) {
			const c = self.bytes[self.pos];
			if (c == '#') {
				while (self.pos < self.bytes.len and self.bytes[self.pos] != '\n') self.pos += 1;
			} else if (std.ascii.isWhitespace(c)) {
				self.pos += 1;
			} else break;
		}
	}

	fn number(self: *HeaderReader) DecodeError!u64 {
		self.skipSeparators();
		const start = self.pos;
		var value: u64 = 0;
		while (self.pos < self.bytes.len and std.ascii.isDigit(self.bytes[self.pos])) : (self.pos += 1) {
			value = std.math.mul(u64, value, 10) catch return error.InvalidHeader;
			value = std.math.add(u64, value, self.bytes[self.pos] - '0') catch return error.InvalidHeader;
		}
		if (self.pos == self.bytes.len) return error.Truncated;
		if (self.pos == start or !std.ascii.isWhitespace(self.bytes[self.pos]) and self.bytes[self.pos] != '#')
			return error.InvalidHeader;
		return value;
	}
};

fn parseHeader(bytes: []const u8) DecodeError!Header {
	if (bytes.len < 2) return if (bytes.len == 0 or bytes[0] == 'P') error.Truncated else error.UnsupportedFormat;
	if (bytes[0] != 'P') return error.UnsupportedFormat;
	const channels: u2 = switch (bytes[1]) {
		'5' => 1,
		'6' => 3,
		else => return error.UnsupportedFormat,
	};
	var reader: HeaderReader = .{ .bytes = bytes, .pos = 2 };
	const width = try reader.number();
	const height = try reader.number();
	const maxval = try reader.number();
	if (width == 0 or height == 0 or width > std.math.maxInt(u32) or height > std.math.maxInt(u32)) return error.InvalidHeader;
	if (maxval == 0 or maxval > std.math.maxInt(u16)) return error.InvalidHeader;
	if (width * height > max_pixels) return error.TooLarge;
	// Exactly one whitespace byte separates maxval from the raster.
	if (!std.ascii.isWhitespace(bytes[reader.pos])) return error.InvalidHeader;
	return .{
		.channels = channels,
		.width = @intCast(width),
		.height = @intCast(height),
		.maxval = @intCast(maxval),
		.raster_offset = reader.pos + 1,
	};
}

/// Decode binary PGM (P5) or PPM (P6, converted to luma) with maxval 1..65535.
pub fn decodePnm(allocator: Allocator, bytes: []const u8) DecodeError!Gray {
	const header = try parseHeader(bytes);
	const sample_bytes: usize = if (header.maxval > 255) 2 else 1;
	const pixel_count = @as(usize, header.width) * header.height;
	const raster_len = pixel_count * header.channels * sample_bytes;
	if (bytes.len - header.raster_offset < raster_len) return error.Truncated;
	const raster = bytes[header.raster_offset..][0..raster_len];

	const image = try Gray.init(allocator, header.width, header.height);
	// 8-bit gray at full range is already the result (luma v * 1000, rescaled
	// from 255 to 255, rounds to v): copy it.
	if (header.channels == 1 and header.maxval == 255) {
		@memcpy(image.pixels, raster);
		return image;
	}
	const maxval: u32 = header.maxval;
	for (image.pixels, 0..) |*pixel, i| {
		var channel_values: [3]u32 = undefined;
		for (0..header.channels) |c| {
			const at_byte = (i * header.channels + c) * sample_bytes;
			const raw: u32 = if (sample_bytes == 2)
				std.mem.readInt(u16, raster[at_byte..][0..2], .big)
			else
				raster[at_byte];
			channel_values[c] = @min(raw, maxval);
		}
		// Rec. 601 luma in thousandths, then rescale maxval to 255 with rounding.
		const luma_milli: u64 = if (header.channels == 3)
			@as(u64, channel_values[0]) * 299 + @as(u64, channel_values[1]) * 587 + @as(u64, channel_values[2]) * 114
		else
			@as(u64, channel_values[0]) * 1000;
		const denominator = @as(u64, maxval) * 1000;
		pixel.* = @intCast((luma_milli * 255 + denominator / 2) / denominator);
	}
	return image;
}

/// Encode as binary PGM (P5, maxval 255).
pub fn encodePgm(allocator: Allocator, image: Gray) Allocator.Error![]u8 {
	var out: std.ArrayList(u8) = .empty;
	errdefer out.deinit(allocator);
	try out.print(allocator, "P5\n{d} {d}\n255\n", .{ image.width, image.height });
	try out.appendSlice(allocator, image.pixels);
	return out.toOwnedSlice(allocator);
}

/// 1-D area-weighted resample: each destination cell averages the source span it
/// covers, with fractional weights at the span ends (used when shrinking).
fn areaResample(src: []const f32, dst: []f32) void {
	const ratio = @as(f32, @floatFromInt(src.len)) / @as(f32, @floatFromInt(dst.len));
	for (dst, 0..) |*d, i| {
		const start = @as(f32, @floatFromInt(i)) * ratio;
		const end = start + ratio;
		var j: usize = @intFromFloat(@floor(start));
		var acc: f32 = 0;
		while (j < src.len and @as(f32, @floatFromInt(j)) < end) : (j += 1) {
			const lo = @max(start, @as(f32, @floatFromInt(j)));
			const hi = @min(end, @as(f32, @floatFromInt(j + 1)));
			acc += src[j] * (hi - lo);
		}
		d.* = acc / ratio;
	}
}

/// 1-D linear interpolation at pixel centers (used when enlarging).
fn linearResample(src: []const f32, dst: []f32) void {
	const ratio = @as(f32, @floatFromInt(src.len)) / @as(f32, @floatFromInt(dst.len));
	const last: f32 = @floatFromInt(src.len - 1);
	for (dst, 0..) |*d, i| {
		const s = std.math.clamp((@as(f32, @floatFromInt(i)) + 0.5) * ratio - 0.5, 0, last);
		const j: usize = @intFromFloat(@floor(s));
		const f = s - @floor(s);
		d.* = src[j] * (1 - f) + src[@min(j + 1, src.len - 1)] * f;
	}
}

fn resampleAxis(src: []const f32, dst: []f32) void {
	if (dst.len < src.len) areaResample(src, dst) else linearResample(src, dst);
}

/// Resample to `target_height` rows preserving aspect ratio (area averaging when
/// shrinking, bilinear when enlarging). Separable: columns first, then rows.
/// Caller owns the result.
pub fn resizeToHeight(allocator: Allocator, line: Gray, target_height: u32) Allocator.Error!Gray {
	const scale = @as(f32, @floatFromInt(target_height)) / @as(f32, @floatFromInt(line.height));
	const target_width: u32 = @max(1, @as(u32, @intFromFloat(@round(@as(f32, @floatFromInt(line.width)) * scale))));
	const out = try Gray.init(allocator, target_width, target_height);
	errdefer out.deinit(allocator);
	if (target_height == line.height and target_width == line.width) {
		@memcpy(out.pixels, line.pixels);
		return out;
	}
	// Vertical pass into a float buffer of size width x target_height.
	const mid = try allocator.alloc(f32, @as(usize, line.width) * target_height);
	defer allocator.free(mid);
	const column = try allocator.alloc(f32, line.height);
	defer allocator.free(column);
	const column_out = try allocator.alloc(f32, target_height);
	defer allocator.free(column_out);
	for (0..line.width) |x| {
		for (column, 0..) |*v, y| v.* = @floatFromInt(line.pixels[y * line.width + x]);
		resampleAxis(column, column_out);
		for (column_out, 0..) |v, y| mid[y * line.width + x] = v;
	}
	const row_out = try allocator.alloc(f32, target_width);
	defer allocator.free(row_out);
	for (0..target_height) |y| {
		resampleAxis(mid[y * line.width ..][0..line.width], row_out);
		for (row_out, 0..) |v, x| out.pixels[y * target_width + x] = @intFromFloat(@round(std.math.clamp(v, 0, 255)));
	}
	return out;
}

/// Copy rows [top, top + rows) into a new image (caller owns). Used to crop a
/// rendered line's vertical margins the way a tight line detector would.
pub fn cropRows(allocator: Allocator, image: Gray, top: u32, rows: u32) (Allocator.Error || error{OutOfBounds})!Gray {
	if (rows == 0 or @as(u64, top) + rows > image.height) return error.OutOfBounds;
	const out = try Gray.init(allocator, image.width, rows);
	@memcpy(out.pixels, image.pixels[@as(usize, top) * image.width ..][0 .. @as(usize, rows) * image.width]);
	return out;
}

/// Copy columns [left, left + cols) into a new image (caller owns).
pub fn cropColumns(allocator: Allocator, image: Gray, left: u32, cols: u32) (Allocator.Error || error{OutOfBounds})!Gray {
	if (cols == 0 or @as(u64, left) + cols > image.width) return error.OutOfBounds;
	const out = try Gray.init(allocator, cols, image.height);
	for (0..image.height) |y| @memcpy(out.pixels[y * cols ..][0..cols], image.pixels[y * image.width + left ..][0..cols]);
	return out;
}

/// Copy the rectangle (x, y, width, height) into a new image (caller owns).
pub fn cropBox(allocator: Allocator, image: Gray, x: u32, y: u32, width: u32, height: u32) (Allocator.Error || error{OutOfBounds})!Gray {
	const rows = try cropRows(allocator, image, y, height);
	defer rows.deinit(allocator);
	return cropColumns(allocator, rows, x, width);
}

// ── Tests ───────────────────────────────────────────────────────────

const testing = std.testing;

fn expectImage(expected_width: u32, expected_height: u32, expected: []const u8, actual: Gray) !void {
	try testing.expectEqual(expected_width, actual.width);
	try testing.expectEqual(expected_height, actual.height);
	try testing.expectEqualSlices(u8, expected, actual.pixels);
}

/// Share of pixels darker than `level` (0 for an empty image).
pub fn darkShare(image: Gray, level: u8) f64 {
	if (image.pixels.len == 0) return 0;
	var dark: usize = 0;
	for (image.pixels) |p| dark += @intFromBool(p < level);
	return @as(f64, @floatFromInt(dark)) / @as(f64, @floatFromInt(image.pixels.len));
}

/// The photographic negative: light text on a dark page becomes dark on light.
pub fn invert(allocator: Allocator, image: Gray) Allocator.Error!Gray {
	const out = try Gray.init(allocator, image.width, image.height);
	for (out.pixels, image.pixels) |*o, p| o.* = 255 - p;
	return out;
}

test "dark share and inversion" {
	var pixels = [_]u8{ 10, 200, 30, 40, 250 };
	const img: Gray = .{ .width = 5, .height = 1, .pixels = &pixels };
	try std.testing.expectEqual(@as(f64, 0.6), darkShare(img, 64));
	const neg = try invert(std.testing.allocator, img);
	defer neg.deinit(std.testing.allocator);
	try std.testing.expectEqualSlices(u8, &.{ 245, 55, 225, 215, 5 }, neg.pixels);
}

test "decode P5 with comments and mixed whitespace" {
	const img = try decodePnm(testing.allocator, "P5 # made by hand\n3\t2\n# max\n255\n\x00\x80\xff\x01\x02\x03");
	defer img.deinit(testing.allocator);
	try expectImage(3, 2, &.{ 0, 128, 255, 1, 2, 3 }, img);
	try testing.expectEqual(@as(u8, 3), img.at(2, 1));
}

test "decode P5 rescales maxval to 0..255" {
	const img = try decodePnm(testing.allocator, "P5\n3 1\n15\n\x00\x07\x0f");
	defer img.deinit(testing.allocator);
	try expectImage(3, 1, &.{ 0, 119, 255 }, img);
}

test "decode 16-bit P5 (big-endian samples)" {
	const img = try decodePnm(testing.allocator, "P5\n2 1\n65535\n\x00\x00\xff\xff");
	defer img.deinit(testing.allocator);
	try expectImage(2, 1, &.{ 0, 255 }, img);
}

test "decode P6 converts RGB to luma" {
	const img = try decodePnm(testing.allocator, "P6\n3 1\n255\n\xff\x00\x00\x00\xff\x00\xff\xff\xff");
	defer img.deinit(testing.allocator);
	// Rec. 601 luma, rounded: red 76, green 150, white 255.
	try expectImage(3, 1, &.{ 76, 150, 255 }, img);
}

test "reject unsupported, malformed and oversized headers" {
	try testing.expectError(error.UnsupportedFormat, decodePnm(testing.allocator, "P2\n1 1\n255\n0"));
	try testing.expectError(error.UnsupportedFormat, decodePnm(testing.allocator, "\x89PNG\r\n"));
	try testing.expectError(error.InvalidHeader, decodePnm(testing.allocator, "P5\n0 1\n255\n"));
	try testing.expectError(error.InvalidHeader, decodePnm(testing.allocator, "P5\n1 1\n0\n\x00"));
	try testing.expectError(error.InvalidHeader, decodePnm(testing.allocator, "P5\n1 1\n65536\n\x00\x00"));
	try testing.expectError(error.InvalidHeader, decodePnm(testing.allocator, "P5\n1x 1\n255\n\x00"));
	try testing.expectError(error.TooLarge, decodePnm(testing.allocator, "P5\n100000 100000\n255\n"));
	try testing.expectError(error.InvalidHeader, decodePnm(testing.allocator, "P5\n99999999999999999999 1\n255\n"));
}

test "every proper prefix of a valid file is rejected without crashing" {
	const valid = "P5 # c\n3 2\n255\n\x00\x80\xff\x01\x02\x03";
	for (0..valid.len) |n| {
		if (decodePnm(testing.allocator, valid[0..n])) |img| {
			img.deinit(testing.allocator);
			return error.TestUnexpectedResult;
		} else |_| {}
	}
}

test "encode then decode is identity over seeded random images" {
	var prng = std.Random.DefaultPrng.init(0x0c72);
	const random = prng.random();
	for (0..200) |_| {
		const img = try Gray.init(testing.allocator, random.intRangeAtMost(u32, 1, 17), random.intRangeAtMost(u32, 1, 9));
		defer img.deinit(testing.allocator);
		random.bytes(img.pixels);
		const encoded = try encodePgm(testing.allocator, img);
		defer testing.allocator.free(encoded);
		const decoded = try decodePnm(testing.allocator, encoded);
		defer decoded.deinit(testing.allocator);
		try expectImage(img.width, img.height, img.pixels, decoded);
	}
}

test "decode then encode reproduces canonical P5 bytes" {
	const canonical = "P5\n3 2\n255\n\x00\x80\xff\x01\x02\x03";
	const img = try decodePnm(testing.allocator, canonical);
	defer img.deinit(testing.allocator);
	const encoded = try encodePgm(testing.allocator, img);
	defer testing.allocator.free(encoded);
	try testing.expectEqualStrings(canonical, encoded);
}

test "fuzz: decoder never crashes or leaks on arbitrary bytes" {
	try testing.fuzz({}, struct {
		fn run(_: void, smith: *testing.Smith) anyerror!void {
			var buf: [256]u8 = undefined;
			const len = smith.slice(&buf);
			if (decodePnm(testing.allocator, buf[0..len])) |img| {
				defer img.deinit(testing.allocator);
				try testing.expectEqual(@as(usize, img.width) * img.height, img.pixels.len);
			} else |_| {}
		}
	}.run, .{});
}

test "resizeToHeight preserves aspect ratio and ink" {
	const img = try strokeLine(testing.allocator);
	defer img.deinit(testing.allocator);
	const small = try resizeToHeight(testing.allocator, img, 24);
	defer small.deinit(testing.allocator);
	try testing.expectEqual(@as(u32, 24), small.height);
	try testing.expectEqual(@as(u32, 100), small.width);
	try testing.expect(std.mem.min(u8, small.pixels) < 64);
	try testing.expectEqual(@as(u8, 255), small.at(50, 1));
	const big = try resizeToHeight(testing.allocator, img, 96);
	defer big.deinit(testing.allocator);
	try testing.expectEqual(@as(u32, 400), big.width);
	const same = try resizeToHeight(testing.allocator, img, 48);
	defer same.deinit(testing.allocator);
	try testing.expectEqualSlices(u8, img.pixels, same.pixels);
}

fn strokeLine(allocator: Allocator) !Gray {
	const img = try Gray.init(allocator, 200, 48);
	for (0..img.height) |y| for (0..img.width) |x| {
		img.pixels[y * img.width + x] = if (x % 12 < 3 and y > 10 and y < 38) 0 else 255;
	};
	return img;
}

test "cropRows copies exactly the requested rows and rejects out-of-bounds ranges" {
	const img = try Gray.init(testing.allocator, 3, 4);
	defer img.deinit(testing.allocator);
	for (img.pixels, 0..) |*p, i| p.* = @intCast(i);
	const middle = try cropRows(testing.allocator, img, 1, 2);
	defer middle.deinit(testing.allocator);
	try expectImage(3, 2, &.{ 3, 4, 5, 6, 7, 8 }, middle);
	const all = try cropRows(testing.allocator, img, 0, 4);
	defer all.deinit(testing.allocator);
	try testing.expectEqualSlices(u8, img.pixels, all.pixels);
	try testing.expectError(error.OutOfBounds, cropRows(testing.allocator, img, 3, 2));
	try testing.expectError(error.OutOfBounds, cropRows(testing.allocator, img, 0, 0));
}

test "cropColumns copies exactly the requested columns and rejects out-of-bounds ranges" {
	const img = try Gray.init(testing.allocator, 4, 2);
	defer img.deinit(testing.allocator);
	for (img.pixels, 0..) |*p, i| p.* = @intCast(i);
	const middle = try cropColumns(testing.allocator, img, 1, 2);
	defer middle.deinit(testing.allocator);
	try expectImage(2, 2, &.{ 1, 2, 5, 6 }, middle);
	try testing.expectError(error.OutOfBounds, cropColumns(testing.allocator, img, 3, 2));
	try testing.expectError(error.OutOfBounds, cropColumns(testing.allocator, img, 0, 0));
}
