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
	ink_spread: f32 = 0.15,
	ink_erosion: f32 = 0.15,
	age: f32 = 0.8,
	coffee: f32 = 0.12,
	water: f32 = 0.08,
	bleed: f32 = 0.2,
	gutter: f32 = 0.1,
	low_resolution: f32 = 0.35,
	blur: f32 = 0.7,
	noise: f32 = 0.85,
	/// 1-bit scans (many PDFs): thresholded after everything else.
	bilevel: f32 = 0.25,

	/// Every effect at full probability, for showcases and stress tests.
	pub const everything: Profile = .{
		.rotate = 1, .shear = 1, .curl = 1, .ink_spread = 1, .ink_erosion = 1, .age = 1, .coffee = 1, .water = 1,
		.bleed = 1, .gutter = 1, .low_resolution = 1, .blur = 1, .noise = 1, .bilevel = 1,
	};
	/// No effects: the clean rendering.
	pub const none: Profile = .{
		.rotate = 0, .shear = 0, .curl = 0, .ink_spread = 0, .ink_erosion = 0, .age = 0, .coffee = 0, .water = 0,
		.bleed = 0, .gutter = 0, .low_resolution = 0, .blur = 0, .noise = 0, .bilevel = 0,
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
	// Printing: absorbent paper spreads ink, worn type and faded ink thin it.
	const ink_radius: u32 = @max(1, @as(u32, @intFromFloat(@round(h / 60))));
	if (chance(random, profile.ink_spread)) try degrade.inkSpread(allocator, line, ink_radius, between(random, 0.3, 1));
	if (chance(random, profile.ink_erosion)) try degrade.inkErosion(allocator, line, ink_radius, between(random, 0.3, 1));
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
		.smear = between(random, 0.8, 2.2),
		.tide = between(random, 0.1, 0.35),
	});
	if (chance(random, profile.gutter)) degrade.gutterShadow(line, between(random, 0.2, 0.6), random.boolean());
	// Scanner optics and sensor.
	if (chance(random, profile.low_resolution)) try degrade.lowResolution(allocator, line, between(random, 1.3, 3));
	if (chance(random, profile.blur)) try degrade.blur(allocator, line, between(random, 0.3, 1.3));
	if (chance(random, profile.noise)) degrade.noise(line, random, between(random, 2, 10), between(random, 0, 0.004));
	if (chance(random, profile.bilevel)) degrade.binarize(line, between(random, 0.35, 0.6));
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

test "bilevel scanning comes last: a bilevel line holds only pure ink and paper" {
	var profile = Profile.everything;
	profile.bilevel = 1;
	for (0..10) |seed| {
		const img = try strokeLine(testing.allocator);
		defer img.deinit(testing.allocator);
		var prng = Random.DefaultPrng.init(seed);
		try degradeLine(testing.allocator, img, null, prng.random(), profile);
		for (img.pixels) |p| try testing.expect(p == 0 or p == 255);
	}
}
