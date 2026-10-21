//! Augmentation policy: samples a random but reproducible mix of scan
//! degradations for one rendered line and applies them in a physically
//! sensible order (geometry, then paper and stains, then optics and sensor).
const std = @import("std");
const Allocator = std.mem.Allocator;
const Random = std.Random;
const Gray = @import("ocrz").image.Gray;
const degrade = @import("degrade");

/// Probability of each effect and the range of its strength.
pub const Profile = struct {
	rotate: f32 = 0.7,
	max_rotation: f32 = 0.035, // radians, about 2 degrees
	shear: f32 = 0.3,
	max_shear: f32 = 0.12,
	curl: f32 = 0.2,
	max_curl: f32 = 0.25, // fraction of line height
	age: f32 = 0.8,
	coffee: f32 = 0.12,
	water: f32 = 0.08,
	bleed: f32 = 0.2,
	gutter: f32 = 0.1,
	low_resolution: f32 = 0.35,
	blur: f32 = 0.7,
	noise: f32 = 0.85,

	/// Every effect at full probability, for showcases and stress tests.
	pub const everything: Profile = .{
		.rotate = 1, .shear = 1, .curl = 1, .age = 1, .coffee = 1, .water = 1,
		.bleed = 1, .gutter = 1, .low_resolution = 1, .blur = 1, .noise = 1,
	};
	/// No effects: the clean rendering.
	pub const none: Profile = .{
		.rotate = 0, .shear = 0, .curl = 0, .age = 0, .coffee = 0, .water = 0,
		.bleed = 0, .gutter = 0, .low_resolution = 0, .blur = 0, .noise = 0,
	};
};

fn chance(random: Random, probability: f32) bool {
	return random.float(f32) < probability;
}

fn between(random: Random, lo: f32, hi: f32) f32 {
	return lo + (hi - lo) * random.float(f32);
}

fn signed(random: Random, magnitude: f32) f32 {
	return (random.float(f32) * 2 - 1) * magnitude;
}

/// Free margin between the ink bounding box (pixels darker than white) and the
/// canvas edges, minus a safety pixel for bilinear spread. null if no ink.
const Margins = struct { horizontal: f32, vertical: f32 };

fn inkMargins(line: Gray) ?Margins {
	var min_x: u32 = line.width;
	var max_x: u32 = 0;
	var min_y: u32 = line.height;
	var max_y: u32 = 0;
	for (0..line.height) |y| for (0..line.width) |x| {
		if (line.pixels[y * line.width + x] == 255) continue;
		min_x = @min(min_x, @as(u32, @intCast(x)));
		max_x = @max(max_x, @as(u32, @intCast(x)));
		min_y = @min(min_y, @as(u32, @intCast(y)));
		max_y = @max(max_y, @as(u32, @intCast(y)));
	};
	if (min_x > max_x) return null;
	const safety = 2;
	const h_margin = @min(min_x, line.width - 1 - max_x);
	const v_margin = @min(min_y, line.height - 1 - max_y);
	return .{
		.horizontal = @max(0, @as(f32, @floatFromInt(h_margin)) - safety),
		.vertical = @max(0, @as(f32, @floatFromInt(v_margin)) - safety),
	};
}

/// Degrade a rendered line in place. `verso` is an optional line of other text
/// (same size) used for show-through.
pub fn degradeLine(allocator: Allocator, line: Gray, verso: ?Gray, random: Random, profile: Profile) Allocator.Error!void {
	const h: f32 = @floatFromInt(line.height);
	const w: f32 = @floatFromInt(line.width);
	// Geometry first, on white paper, so aging later tints any uncovered area.
	// Each transform is capped so ink stays inside the canvas and matches its label:
	// rotation and curl share the vertical margin, shear uses the horizontal one.
	const margins = inkMargins(line) orelse Margins{ .horizontal = w, .vertical = h };
	if (chance(random, profile.rotate)) {
		const lever = @max(w, h) / 2;
		const limit = @min(profile.max_rotation, std.math.asin(@min(1, margins.vertical / 2 / lever)));
		try degrade.rotate(allocator, line, signed(random, limit));
	}
	if (chance(random, profile.shear)) {
		const limit = @min(profile.max_shear, margins.horizontal / 2 / @max(h / 2, 1));
		try degrade.shear(allocator, line, signed(random, limit));
	}
	if (chance(random, profile.curl)) {
		const limit = @min(profile.max_curl * h, margins.vertical / 2);
		try degrade.curl(allocator, line, between(random, 0.25, 1) * limit, random.boolean());
	}
	// Paper and what has happened to it.
	if (chance(random, profile.age)) degrade.age(line, random, .{
		.paper = @intFromFloat(between(random, 190, 248)),
		.ink = @intFromFloat(between(random, 0, 70)),
		.mottle = between(random, 0, 30),
	});
	if (verso) |v| if (chance(random, profile.bleed)) degrade.bleedThrough(line, v, between(random, 0.05, 0.25));
	if (chance(random, profile.coffee)) degrade.coffeeStain(line, random, .{
		.center_x = between(random, 0, w),
		.center_y = between(random, -h, 2 * h),
		.radius = h * between(random, 0.6, 3),
		.tint = between(random, 0.04, 0.18),
		.rim = between(random, 0.15, 0.45),
	});
	if (chance(random, profile.water)) try degrade.waterDamage(allocator, line, random, .{
		.center_x = between(random, 0, w),
		.center_y = between(random, 0, h),
		.radius = h * between(random, 0.8, 3),
		.smear = between(random, 1, 3.5),
		.tide = between(random, 0.1, 0.35),
	});
	if (chance(random, profile.gutter)) degrade.gutterShadow(line, between(random, 0.2, 0.6), random.boolean());
	// Scanner optics and sensor.
	if (chance(random, profile.low_resolution)) try degrade.lowResolution(allocator, line, between(random, 1.3, 3));
	if (chance(random, profile.blur)) try degrade.blur(allocator, line, between(random, 0.3, 1.3));
	if (chance(random, profile.noise)) degrade.noise(line, random, between(random, 2, 10), between(random, 0, 0.004));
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
pub fn normalizeHeight(allocator: Allocator, line: Gray, target_height: u32) Allocator.Error!Gray {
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

// ── Tests ───────────────────────────────────────────────────────────

const testing = std.testing;

fn strokeLine(allocator: Allocator) !Gray {
	const img = try Gray.init(allocator, 200, 48);
	for (0..img.height) |y| for (0..img.width) |x| {
		img.pixels[y * img.width + x] = if (x % 12 < 3 and y > 10 and y < 38) 0 else 255;
	};
	return img;
}

test "the none profile leaves the line untouched" {
	const img = try strokeLine(testing.allocator);
	defer img.deinit(testing.allocator);
	const original = try testing.allocator.dupe(u8, img.pixels);
	defer testing.allocator.free(original);
	var prng = Random.DefaultPrng.init(1);
	try degradeLine(testing.allocator, img, null, prng.random(), Profile.none);
	try testing.expectEqualSlices(u8, original, img.pixels);
}

test "same seed reproduces the same degraded line" {
	const a = try strokeLine(testing.allocator);
	defer a.deinit(testing.allocator);
	const b = try strokeLine(testing.allocator);
	defer b.deinit(testing.allocator);
	var ra = Random.DefaultPrng.init(77);
	var rb = Random.DefaultPrng.init(77);
	try degradeLine(testing.allocator, a, null, ra.random(), .{});
	try degradeLine(testing.allocator, b, null, rb.random(), .{});
	try testing.expectEqualSlices(u8, a.pixels, b.pixels);
}

test "geometry runs before aging, so no blank-white wedges survive on aged paper" {
	for (0..20) |seed| {
		const img = try strokeLine(testing.allocator);
		defer img.deinit(testing.allocator);
		var prng = Random.DefaultPrng.init(seed);
		var profile = Profile.none;
		profile.rotate = 1;
		profile.curl = 1;
		profile.shear = 1;
		profile.age = 1;
		try degradeLine(testing.allocator, img, null, prng.random(), profile);
		const corners = [_]u8{ img.at(0, 0), img.at(img.width - 1, 0), img.at(0, img.height - 1), img.at(img.width - 1, img.height - 1) };
		for (corners) |p| try testing.expect(p < 255);
	}
}

test "the everything profile runs every effect without error on many seeds" {
	const verso = try strokeLine(testing.allocator);
	defer verso.deinit(testing.allocator);
	for (0..30) |seed| {
		const img = try strokeLine(testing.allocator);
		defer img.deinit(testing.allocator);
		var prng = Random.DefaultPrng.init(seed);
		try degradeLine(testing.allocator, img, verso, prng.random(), Profile.everything);
		try testing.expectEqual(@as(u32, 200), img.width);
	}
}

test "normalizeHeight preserves aspect ratio and ink" {
	const img = try strokeLine(testing.allocator);
	defer img.deinit(testing.allocator);
	const small = try normalizeHeight(testing.allocator, img, 24);
	defer small.deinit(testing.allocator);
	try testing.expectEqual(@as(u32, 24), small.height);
	try testing.expectEqual(@as(u32, 100), small.width);
	try testing.expect(std.mem.min(u8, small.pixels) < 64);
	try testing.expectEqual(@as(u8, 255), small.at(50, 1));
	const big = try normalizeHeight(testing.allocator, img, 96);
	defer big.deinit(testing.allocator);
	try testing.expectEqual(@as(u32, 400), big.width);
	const same = try normalizeHeight(testing.allocator, img, 48);
	defer same.deinit(testing.allocator);
	try testing.expectEqualSlices(u8, img.pixels, same.pixels);
}

test "geometry never pushes ink off the canvas, even on long lines" {
	for (0..40) |seed| {
		const img = try Gray.init(testing.allocator, 1400, 72);
		defer img.deinit(testing.allocator);
		// Ink fills everything except a 12-pixel margin, like a rendered line.
		for (0..img.height) |y| for (0..img.width) |x| {
			const inside = x >= 12 and x < img.width - 12 and y >= 12 and y < img.height - 12;
			img.pixels[y * img.width + x] = if (inside and (x / 4) % 2 == 0) 0 else 255;
		};
		var prng = Random.DefaultPrng.init(seed);
		var profile = Profile.none;
		profile.rotate = 1;
		profile.shear = 1;
		profile.curl = 1;
		try degradeLine(testing.allocator, img, null, prng.random(), profile);
		for (0..img.width) |x| {
			try testing.expectEqual(@as(u8, 255), img.at(@intCast(x), 0));
			try testing.expectEqual(@as(u8, 255), img.at(@intCast(x), img.height - 1));
		}
		for (0..img.height) |y| {
			try testing.expectEqual(@as(u8, 255), img.at(0, @intCast(y)));
			try testing.expectEqual(@as(u8, 255), img.at(img.width - 1, @intCast(y)));
		}
	}
}
