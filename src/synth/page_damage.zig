//! Page-level damage for synthetic pages: damage that crosses lines. Geometry
//! (whole-page skew and binding curvature) moves pixels, so it is applied to
//! the truth too: boxes and baselines are mapped through the same transform.
//! Everything else (a crease, stains spanning several lines, show-through of a
//! mirrored other page, aged paper, uneven lighting, shadows, blur, noise)
//! changes pixels only and never sees the truth.
const std = @import("std");
const Allocator = std.mem.Allocator;
const Random = std.Random;
const Gray = @import("ocrz").image.Gray;
const degrade = @import("degrade");
const page = @import("page");
const Point = page.Point;
const Box = page.Box;

/// Whole-page geometric transform: rotation by `angle` radians about the page
/// center (the convention of ocrz's deskew: positive makes lines descend to
/// the right), then binding curvature, which moves every pixel down by
/// curl * t^2, t running from 0 at the free edge to 1 at the bound edge.
/// Pixel centers are at integer coordinates.
pub const Warp = struct {
	width: u32,
	height: u32,
	angle: f32 = 0,
	curl: f32 = 0,
	curl_toward_right: bool = true,

	fn center(self: Warp) Point {
		return .{ .x = @as(f32, @floatFromInt(self.width - 1)) / 2, .y = @as(f32, @floatFromInt(self.height - 1)) / 2 };
	}

	/// Downward shift of column x by the curvature.
	fn sag(self: Warp, x: f32) f32 {
		if (self.curl == 0) return 0;
		const t0 = x / @as(f32, @floatFromInt(@max(self.width, 2) - 1));
		const t = if (self.curl_toward_right) t0 else 1 - t0;
		return self.curl * t * t;
	}

	/// Where the content at page point `p` ends up.
	pub fn forward(self: Warp, p: Point) Point {
		const c = self.center();
		const cos = @cos(self.angle);
		const sin = @sin(self.angle);
		const dx = p.x - c.x;
		const dy = p.y - c.y;
		const r: Point = .{ .x = c.x + cos * dx - sin * dy, .y = c.y + sin * dx + cos * dy };
		return .{ .x = r.x, .y = r.y + self.sag(r.x) };
	}

	/// Which page point lands at `q` (exact inverse of forward: curvature
	/// keeps x, so it is undone first, then the rotation).
	pub fn inverse(self: Warp, q: Point) Point {
		const r: Point = .{ .x = q.x, .y = q.y - self.sag(q.x) };
		const c = self.center();
		const cos = @cos(self.angle);
		const sin = @sin(self.angle);
		const dx = r.x - c.x;
		const dy = r.y - c.y;
		return .{ .x = c.x + cos * dx + sin * dy, .y = c.y - sin * dx + cos * dy };
	}

	pub fn isIdentity(self: Warp) bool {
		return self.angle == 0 and self.curl == 0;
	}
};

fn toByte(value: f32) u8 {
	return @intFromFloat(@round(std.math.clamp(value, 0, 255)));
}

/// Bilinear sample; neighbors off the image count as `fill`.
fn sample(image: Gray, x: f32, y: f32, fill: f32) f32 {
	const fx = @floor(x);
	const fy = @floor(y);
	const ax = x - fx;
	const ay = y - fy;
	const ix: i64 = @intFromFloat(fx);
	const iy: i64 = @intFromFloat(fy);
	const at = struct {
		fn f(img: Gray, px: i64, py: i64, background: f32) f32 {
			if (px < 0 or py < 0 or px >= img.width or py >= img.height) return background;
			return @floatFromInt(img.pixels[@as(usize, @intCast(py)) * img.width + @as(usize, @intCast(px))]);
		}
	}.f;
	const top = at(image, ix, iy, fill) * (1 - ax) + at(image, ix + 1, iy, fill) * ax;
	const bottom = at(image, ix, iy + 1, fill) * (1 - ax) + at(image, ix + 1, iy + 1, fill) * ax;
	return top * (1 - ay) + bottom * ay;
}

/// Resample `image` through `warp` in place (bilinear on the inverse map;
/// uncovered area takes `fill`).
pub fn warpImage(allocator: Allocator, image: Gray, warp: Warp, fill: u8) Allocator.Error!void {
	if (warp.isIdentity()) return;
	const source = try allocator.dupe(u8, image.pixels);
	defer allocator.free(source);
	const src: Gray = .{ .width = image.width, .height = image.height, .pixels = source };
	const background: f32 = @floatFromInt(fill);
	for (0..image.height) |y| for (0..image.width) |x| {
		const s = warp.inverse(.{ .x = @floatFromInt(x), .y = @floatFromInt(y) });
		// Far outside the source is background without the arithmetic.
		const v = if (s.x < -2 or s.y < -2 or s.x > @as(f32, @floatFromInt(image.width)) + 1 or s.y > @as(f32, @floatFromInt(image.height)) + 1) background else sample(src, s.x, s.y, background);
		image.pixels[y * image.width + x] = toByte(v);
	};
}

/// Boundary sampling step for warpBox, in pixels.
const boundary_step = 0.5;

/// Where the pixels of `box` can land after warpImage. An output pixel takes
/// ink from source pixels less than one pixel from where it samples, so the
/// box grown by one pixel is mapped; a continuous one-to-one map sends a
/// rectangle's interior inside the image of its boundary, so the boundary,
/// sampled every half pixel, bounds it.
pub fn warpBox(box: Box, warp: Warp) error{OutOfCanvas}!Box {
	const x0 = @as(f32, @floatFromInt(box.x)) - 1;
	const y0 = @as(f32, @floatFromInt(box.y)) - 1;
	const x1 = @as(f32, @floatFromInt(box.x + box.width - 1)) + 1;
	const y1 = @as(f32, @floatFromInt(box.y + box.height - 1)) + 1;
	var min: Point = .{ .x = std.math.inf(f32), .y = std.math.inf(f32) };
	var max: Point = .{ .x = -std.math.inf(f32), .y = -std.math.inf(f32) };
	const edges = [_][2]Point{
		.{ .{ .x = x0, .y = y0 }, .{ .x = x1, .y = y0 } },
		.{ .{ .x = x1, .y = y0 }, .{ .x = x1, .y = y1 } },
		.{ .{ .x = x1, .y = y1 }, .{ .x = x0, .y = y1 } },
		.{ .{ .x = x0, .y = y1 }, .{ .x = x0, .y = y0 } },
	};
	for (edges) |e| {
		const length = @max(@abs(e[1].x - e[0].x), @abs(e[1].y - e[0].y));
		const steps: usize = @intFromFloat(@ceil(length / boundary_step));
		for (0..steps + 1) |i| {
			const t = @as(f32, @floatFromInt(i)) / @as(f32, @floatFromInt(@max(steps, 1)));
			const q = warp.forward(.{ .x = e[0].x + t * (e[1].x - e[0].x), .y = e[0].y + t * (e[1].y - e[0].y) });
			min = .{ .x = @min(min.x, q.x), .y = @min(min.y, q.y) };
			max = .{ .x = @max(max.x, q.x), .y = @max(max.y, q.y) };
		}
	}
	// Integer pixels strictly inside the mapped region (pixel centers at integers).
	const left = @floor(min.x) + 1;
	const top = @floor(min.y) + 1;
	const right = @ceil(max.x) - 1;
	const bottom = @ceil(max.y) - 1;
	if (left < 0 or top < 0 or right > @as(f32, @floatFromInt(warp.width - 1)) or bottom > @as(f32, @floatFromInt(warp.height - 1))) return error.OutOfCanvas;
	return .{ .x = @intFromFloat(left), .y = @intFromFloat(top), .width = @intFromFloat(right - left + 1), .height = @intFromFloat(bottom - top + 1) };
}

/// Map every line box, baseline and column of `truth` through `warp`.
/// Leaves `truth` untouched when any line would leave the canvas.
pub fn warpTruth(truth: *page.Truth, warp: Warp) error{OutOfCanvas}!void {
	for (truth.lines) |l| _ = try warpBox(l.box, warp);
	for (truth.lines) |*l| {
		l.box = warpBox(l.box, warp) catch unreachable;
		for (&l.baseline) |*p| p.* = warp.forward(p.*);
		for (&l.outline) |*p| p.* = warp.forward(p.*);
	}
	// Columns are regions, not ink: clamp them to the canvas instead of failing.
	for (truth.columns) |*col| {
		col.* = warpBox(col.*, warp) catch clampedBox(col.*, warp);
	}
}

/// Axis-aligned box of `points` (pixel centers) after mapping them through
/// `warp`, clamped to the canvas: how an evaluator brings a line outline into
/// another frame, such as a deskewed page, without the growth that
/// re-boxing an already axis-aligned box would add.
pub fn outlineBox(points: []const Point, warp: Warp) Box {
	var min: Point = .{ .x = std.math.inf(f32), .y = std.math.inf(f32) };
	var max: Point = .{ .x = -std.math.inf(f32), .y = -std.math.inf(f32) };
	for (points) |p| {
		const q = warp.forward(p);
		min = .{ .x = @min(min.x, q.x), .y = @min(min.y, q.y) };
		max = .{ .x = @max(max.x, q.x), .y = @max(max.y, q.y) };
	}
	const w: f32 = @floatFromInt(warp.width - 1);
	const h: f32 = @floatFromInt(warp.height - 1);
	const left = std.math.clamp(@round(min.x), 0, w);
	const top = std.math.clamp(@round(min.y), 0, h);
	const right = std.math.clamp(@round(max.x), left, w);
	const bottom = std.math.clamp(@round(max.y), top, h);
	return .{ .x = @intFromFloat(left), .y = @intFromFloat(top), .width = @intFromFloat(right - left + 1), .height = @intFromFloat(bottom - top + 1) };
}

fn clampedBox(box: Box, warp: Warp) Box {
	var min: Point = .{ .x = std.math.inf(f32), .y = std.math.inf(f32) };
	var max: Point = .{ .x = -std.math.inf(f32), .y = -std.math.inf(f32) };
	const x0: f32 = @floatFromInt(box.x);
	const y0: f32 = @floatFromInt(box.y);
	const x1: f32 = @floatFromInt(box.x + box.width - 1);
	const y1: f32 = @floatFromInt(box.y + box.height - 1);
	for ([_]Point{ .{ .x = x0, .y = y0 }, .{ .x = x1, .y = y0 }, .{ .x = x0, .y = y1 }, .{ .x = x1, .y = y1 } }) |p| {
		const q = warp.forward(p);
		min = .{ .x = @min(min.x, q.x), .y = @min(min.y, q.y) };
		max = .{ .x = @max(max.x, q.x), .y = @max(max.y, q.y) };
	}
	const w: f32 = @floatFromInt(warp.width - 1);
	const h: f32 = @floatFromInt(warp.height - 1);
	const left = std.math.clamp(@floor(min.x), 0, w);
	const top = std.math.clamp(@floor(min.y), 0, h);
	const right = std.math.clamp(@ceil(max.x), left, w);
	const bottom = std.math.clamp(@ceil(max.y), top, h);
	return .{ .x = @intFromFloat(left), .y = @intFromFloat(top), .width = @intFromFloat(right - left + 1), .height = @intFromFloat(bottom - top + 1) };
}

/// A fold line across the page: a soft dark valley along the fold with a
/// fainter shadow beside it. Darkens only; the line runs through (cx, cy) at
/// `angle` radians from horizontal.
fn crease(image: Gray, cx: f32, cy: f32, angle: f32, width: f32, strength: f32) void {
	const nx = -@sin(angle);
	const ny = @cos(angle);
	for (0..image.height) |y| for (0..image.width) |x| {
		const d = (@as(f32, @floatFromInt(x)) - cx) * nx + (@as(f32, @floatFromInt(y)) - cy) * ny;
		if (@abs(d) > 8 * width) continue;
		const valley = strength * @exp(-(d / width) * (d / width));
		const side = (d - 2 * width) / (3 * width);
		const shadow = if (d > 0) 0.35 * strength * @exp(-side * side) else 0;
		const i = y * image.width + x;
		image.pixels[i] = toByte(@as(f32, @floatFromInt(image.pixels[i])) * (1 - valley - shadow));
	};
}

/// Uneven lighting: a linear falloff in a random direction times a radial
/// vignette around a random point. Darkens only.
fn lighting(image: Gray, random: Random, gradient: f32, vignette: f32) void {
	const w: f32 = @floatFromInt(image.width);
	const h: f32 = @floatFromInt(image.height);
	const theta = random.float(f32) * 2 * std.math.pi;
	const gx = @cos(theta);
	const gy = @sin(theta);
	const vx = w * random.float(f32);
	const vy = h * random.float(f32);
	const reach = @sqrt(w * w + h * h);
	for (0..image.height) |y| for (0..image.width) |x| {
		const fx: f32 = @floatFromInt(x);
		const fy: f32 = @floatFromInt(y);
		// Projection onto the gradient direction, 0..1 across the page.
		const along = ((fx - w / 2) * gx + (fy - h / 2) * gy) / reach + 0.5;
		const r = @sqrt((fx - vx) * (fx - vx) + (fy - vy) * (fy - vy)) / reach;
		const keep = (1 - gradient * along) * (1 - vignette * r * r);
		const i = y * image.width + x;
		image.pixels[i] = toByte(@as(f32, @floatFromInt(image.pixels[i])) * keep);
	};
}

/// A soft-edged shadow over one side of the page (a hand, a book cover or the
/// scanner lid): darkening by `strength` beyond a line at `offset` pixels from
/// that edge, blending over `softness` pixels. Darkens only.
fn edgeShadow(image: Gray, side: u2, offset: f32, softness: f32, strength: f32) void {
	for (0..image.height) |y| for (0..image.width) |x| {
		const d: f32 = switch (side) {
			0 => @as(f32, @floatFromInt(x)),
			1 => @as(f32, @floatFromInt(image.width - 1 - x)),
			2 => @as(f32, @floatFromInt(y)),
			3 => @as(f32, @floatFromInt(image.height - 1 - y)),
		};
		const shade = strength / (1 + @exp((d - offset) / softness));
		if (shade < 0.002) continue;
		const i = y * image.width + x;
		image.pixels[i] = toByte(@as(f32, @floatFromInt(image.pixels[i])) * (1 - shade));
	};
}

/// The paper level of a page: its 90th-percentile gray.
fn paperLevel(image: Gray) u8 {
	var histogram = [_]usize{0} ** 256;
	for (image.pixels) |p| histogram[p] += 1;
	const rank = image.pixels.len * 9 / 10;
	var count: usize = 0;
	for (histogram, 0..) |n, level| {
		count += n;
		if (count > rank) return @intCast(level);
	}
	return 255;
}

/// Halvings tried before giving up on a warp that carries text off the page.
const max_warp_halvings = 6;

/// Probability of each damage and the range of its strength.
pub const Profile = struct {
	skew: f32 = 0.7,
	max_skew: f32 = 0.035, // radians, about 2 degrees
	curl: f32 = 0.3,
	max_curl: f32 = 0.02, // fraction of page height
	crease: f32 = 0.25,
	stains: f32 = 0.3,
	show_through: f32 = 0.3,
	age: f32 = 0.6,
	lighting: f32 = 0.5,
	shadow: f32 = 0.3,
	blur: f32 = 0.6,
	noise: f32 = 0.7,

	pub const none: Profile = .{ .skew = 0, .curl = 0, .crease = 0, .stains = 0, .show_through = 0, .age = 0, .lighting = 0, .shadow = 0, .blur = 0, .noise = 0 };
	pub const everything: Profile = .{ .skew = 1, .curl = 1, .crease = 1, .stains = 1, .show_through = 1, .age = 1, .lighting = 1, .shadow = 1, .blur = 1, .noise = 1 };

	pub fn any(self: Profile) bool {
		inline for (.{ "skew", "curl", "crease", "stains", "show_through", "age", "lighting", "shadow", "blur", "noise" }) |f| {
			if (@field(self, f) > 0) return true;
		}
		return false;
	}
};

/// Damage a composed page: paper-side damage (show-through of `verso`, which
/// is mirrored, stains, a crease, aging), then the geometric warp of pixels
/// and truth, then scanner-side damage (lighting, shadow, blur, noise). The
/// warp is halved until every line stays on the canvas. Records what was
/// applied in truth.damage.
pub fn damage(allocator: Allocator, random: Random, image: *Gray, truth: *page.Truth, verso: ?Gray, profile: Profile) Allocator.Error!void {
	const img = image.*;
	const w: f32 = @floatFromInt(img.width);
	const h: f32 = @floatFromInt(img.height);
	const line = truth.body_size;
	var record: page.Damage = .{};
	// Sample the geometry first so the random stream does not depend on what
	// the pixel stages draw.
	var warp: Warp = .{ .width = img.width, .height = img.height };
	if (chance(random, profile.skew)) warp.angle = signed(random, profile.max_skew);
	if (chance(random, profile.curl)) {
		warp.curl = between(random, 0.25, 1) * profile.max_curl * h;
		warp.curl_toward_right = random.boolean();
	}

	// Paper side: what happened to this sheet.
	if (verso) |v| if (chance(random, profile.show_through)) {
		// Ink seen through paper is faint and diffused: blur a copy of the verso.
		record.show_through = between(random, 0.04, 0.14);
		const diffused = try Gray.init(allocator, v.width, v.height);
		defer diffused.deinit(allocator);
		@memcpy(diffused.pixels, v.pixels);
		try degrade.blur(allocator, diffused, between(random, 0.8, 2));
		degrade.bleedThrough(img, diffused, record.show_through);
	};
	if (chance(random, profile.stains)) {
		record.stains = random.intRangeAtMost(u8, 1, 3);
		for (0..record.stains) |_| {
			// Radius of two to six body lines, so one stain spans several lines.
			const radius = line * between(random, 2, 6);
			const cx = between(random, 0.1, 0.9) * w;
			const cy = between(random, 0.1, 0.9) * h;
			if (random.uintLessThan(u8, 3) == 0) {
				try degrade.waterDamage(allocator, img, random, .{ .center_x = cx, .center_y = cy, .radius = radius, .smear = between(random, 0.5, 1.2), .tide = between(random, 0.1, 0.3) });
			} else degrade.coffeeStain(img, random, .{ .center_x = cx, .center_y = cy, .radius = radius, .tint = between(random, 0.04, 0.16), .rim = between(random, 0.15, 0.4) });
		}
	}
	if (chance(random, profile.crease)) {
		record.crease = true;
		// Folds run across or down the page, a few degrees off true.
		const across = random.boolean();
		const angle = (if (across) @as(f32, 0) else std.math.pi / 2.0) + signed(random, 0.06);
		crease(img, between(random, 0.25, 0.75) * w, between(random, 0.25, 0.75) * h, angle, between(random, 1.5, 4), between(random, 0.12, 0.35));
	}
	if (chance(random, profile.age)) degrade.age(img, random, .{
		.paper = @intFromFloat(between(random, 205, 250)),
		.ink = @intFromFloat(between(random, 0, 60)),
		.mottle = between(random, 0, 25),
	});

	// Geometry: halve until every line stays on the canvas.
	if (!warp.isIdentity()) {
		var halvings: usize = 0;
		while (true) : (halvings += 1) {
			const lost = for (truth.lines) |l| {
				_ = warpBox(l.box, warp) catch break true;
			} else false;
			if (!lost) break;
			if (halvings == max_warp_halvings) {
				warp.angle = 0;
				warp.curl = 0;
				break;
			}
			warp.angle /= 2;
			warp.curl /= 2;
		}
		if (!warp.isIdentity()) {
			try warpImage(allocator, img, warp, paperLevel(img));
			warpTruth(truth, warp) catch unreachable;
			record.skew = warp.angle;
			record.curl = if (warp.curl_toward_right) warp.curl else -warp.curl;
		}
	}

	// Scanner side.
	if (chance(random, profile.lighting)) {
		record.lighting = true;
		lighting(img, random, between(random, 0.05, 0.3), between(random, 0, 0.35));
	}
	if (chance(random, profile.shadow)) {
		record.shadow = true;
		const side: u2 = @intCast(random.uintLessThan(u8, 4));
		const extent = if (side < 2) w else h;
		edgeShadow(img, side, extent * between(random, 0, 0.06), extent * between(random, 0.005, 0.03), between(random, 0.25, 0.6));
	}
	if (chance(random, profile.blur)) {
		record.blur = between(random, 0.4, 1.1);
		try degrade.blur(allocator, img, record.blur);
	}
	if (chance(random, profile.noise)) {
		record.noise = between(random, 2, 9);
		degrade.noise(img, random, record.noise, 0.0002);
	}
	truth.damage = record;
}

fn chance(random: Random, probability: f32) bool {
	return random.float(f32) < probability;
}

fn between(random: Random, lo: f32, hi: f32) f32 {
	return lo + (hi - lo) * random.float(f32);
}

fn signed(random: Random, magnitude: f32) f32 {
	return (random.float(f32) * 2 - 1) * magnitude;
}

// ── Tests ───────────────────────────────────────────────────────────

const testing = std.testing;
const render = @import("render");
const serif_bytes = @embedFile("test_font_serif");

fn expectPoint(expected: Point, actual: Point, tolerance: f32) !void {
	try testing.expectApproxEqAbs(expected.x, actual.x, tolerance);
	try testing.expectApproxEqAbs(expected.y, actual.y, tolerance);
}

test "rotation maps points as the closed form says and inverse undoes forward" {
	const warp: Warp = .{ .width = 801, .height = 601, .angle = 0.03 };
	const cx: f32 = 400;
	const cy: f32 = 300;
	const cos = @cos(@as(f32, 0.03));
	const sin = @sin(@as(f32, 0.03));
	// A point right of center swings down (lines descend to the right), one below swings left.
	try expectPoint(.{ .x = cx + 350 * cos, .y = cy + 350 * sin }, warp.forward(.{ .x = cx + 350, .y = cy }), 1e-3);
	try expectPoint(.{ .x = cx - 250 * sin, .y = cy + 250 * cos }, warp.forward(.{ .x = cx, .y = cy + 250 }), 1e-3);
	try expectPoint(.{ .x = cx, .y = cy }, warp.forward(.{ .x = cx, .y = cy }), 1e-4);
	// A box corner up and left of center under negative skew (lines rise to the right): it moves down.
	const lifted: Warp = .{ .width = 801, .height = 601, .angle = -0.05 };
	try expectPoint(.{ .x = cx + (-300) * @cos(@as(f32, -0.05)) - (-100) * @sin(@as(f32, -0.05)), .y = cy + (-300) * @sin(@as(f32, -0.05)) + (-100) * @cos(@as(f32, -0.05)) }, lifted.forward(.{ .x = 100, .y = 200 }), 1e-3);
	var y: f32 = 0;
	while (y < 601) : (y += 37) {
		var x: f32 = 0;
		while (x < 801) : (x += 41) {
			const p: Point = .{ .x = x, .y = y };
			const curled: Warp = .{ .width = 801, .height = 601, .angle = -0.02, .curl = 9, .curl_toward_right = false };
			try expectPoint(p, curled.inverse(curled.forward(p)), 1e-2);
		}
	}
}

test "curvature moves the bound edge down by curl, the free edge not at all, the middle by a quarter" {
	const right: Warp = .{ .width = 101, .height = 80, .curl = 8, .curl_toward_right = true };
	try expectPoint(.{ .x = 100, .y = 10 + 8 }, right.forward(.{ .x = 100, .y = 10 }), 1e-4);
	try expectPoint(.{ .x = 0, .y = 10 }, right.forward(.{ .x = 0, .y = 10 }), 1e-4);
	try expectPoint(.{ .x = 50, .y = 10 + 2 }, right.forward(.{ .x = 50, .y = 10 }), 1e-4);
	const left: Warp = .{ .width = 101, .height = 80, .curl = 8, .curl_toward_right = false };
	try expectPoint(.{ .x = 0, .y = 18 }, left.forward(.{ .x = 0, .y = 10 }), 1e-4);
	try expectPoint(.{ .x = 100, .y = 10 }, left.forward(.{ .x = 100, .y = 10 }), 1e-4);
}

fn inkBox(image: Gray) ?Box {
	var x0: u32 = image.width;
	var y0: u32 = image.height;
	var x1: u32 = 0;
	var y1: u32 = 0;
	for (0..image.height) |y| for (0..image.width) |x| {
		if (image.at(@intCast(x), @intCast(y)) == 255) continue;
		x0 = @min(x0, @as(u32, @intCast(x)));
		y0 = @min(y0, @as(u32, @intCast(y)));
		x1 = @max(x1, @as(u32, @intCast(x)));
		y1 = @max(y1, @as(u32, @intCast(y)));
	};
	if (x0 > x1) return null;
	return .{ .x = x0, .y = y0, .width = x1 - x0 + 1, .height = y1 - y0 + 1 };
}

test "a mark drawn inside a box stays inside the warped box, which stays tight around it" {
	var prng = std.Random.DefaultPrng.init(7);
	const random = prng.random();
	for (0..60) |_| {
		const img = try Gray.init(testing.allocator, 320, 220);
		defer img.deinit(testing.allocator);
		@memset(img.pixels, 255);
		const box: Box = .{ .x = 60 + random.uintLessThan(u32, 100), .y = 60 + random.uintLessThan(u32, 60), .width = 4 + random.uintLessThan(u32, 90), .height = 3 + random.uintLessThan(u32, 40) };
		// The mark fills the box, so the box is its exact ink box.
		for (box.y..box.y + box.height) |y| for (box.x..box.x + box.width) |x| {
			img.pixels[y * img.width + x] = random.uintLessThan(u8, 200);
		};
		const warp: Warp = .{ .width = 320, .height = 220, .angle = (random.float(f32) * 2 - 1) * 0.08, .curl = random.float(f32) * 12, .curl_toward_right = random.boolean() };
		try warpImage(testing.allocator, img, warp, 255);
		const moved = try warpBox(box, warp);
		const ink = inkBox(img).?;
		try testing.expect(ink.x >= moved.x and ink.y >= moved.y);
		try testing.expect(ink.x + ink.width <= moved.x + moved.width);
		try testing.expect(ink.y + ink.height <= moved.y + moved.height);
		// Tight: at most two pixels of slack on any side.
		try testing.expect(ink.x <= moved.x + 2 and ink.y <= moved.y + 2);
		try testing.expect(moved.x + moved.width <= ink.x + ink.width + 2);
		try testing.expect(moved.y + moved.height <= ink.y + ink.height + 2);
	}
}

test "a box carried off the canvas is an error" {
	const warp: Warp = .{ .width = 100, .height = 100, .angle = 0.3 };
	try testing.expectError(error.OutOfCanvas, warpBox(.{ .x = 0, .y = 0, .width = 10, .height = 10 }, warp));
}

const test_text = [_]page.Paragraph{
	.{ .text = "Heading Text", .heading = true },
	.{ .text = "Damage that crosses lines must leave the answer key exact: a stain may darken six lines and a crease may cut a column in two, but no label moves unless the pixels under it move, and then by the same transform." },
	.{ .text = "A second paragraph gives the page enough lines that skew and curvature carry boxes over real distances, where a wrong sign or a swapped axis would show." },
} ** 8;

fn composeTest(seed: u64) !page.Composed {
	const font = try render.Font.init(serif_bytes);
	var prng = std.Random.DefaultPrng.init(seed);
	return page.compose(testing.allocator, prng.random(), .{ .body = &font }, .{ .width = 700, .height = 900, .min_body_size = 16, .max_body_size = 22, .running_head = "RUNNING HEAD" }, &test_text, .{});
}

test "pixel-only damage leaves the truth unchanged" {
	var pixel_only = Profile.everything;
	pixel_only.skew = 0;
	pixel_only.curl = 0;
	for (0..4) |seed| {
		var composed = try composeTest(seed);
		defer composed.deinit(testing.allocator);
		const verso = try composeTest(seed + 100);
		defer verso.deinit(testing.allocator);
		const before_lines = try testing.allocator.dupe(page.Line, composed.truth.lines);
		defer testing.allocator.free(before_lines);
		const before_columns = try testing.allocator.dupe(Box, composed.truth.columns);
		defer testing.allocator.free(before_columns);
		const before_pixels = try testing.allocator.dupe(u8, composed.image.pixels);
		defer testing.allocator.free(before_pixels);
		var prng = std.Random.DefaultPrng.init(seed);
		try damage(testing.allocator, prng.random(), &composed.image, &composed.truth, verso.image, pixel_only);
		try testing.expectEqualDeep(before_lines, composed.truth.lines);
		try testing.expectEqualDeep(before_columns, composed.truth.columns);
		try testing.expect(!std.mem.eql(u8, before_pixels, composed.image.pixels));
		try testing.expect(composed.truth.damage.crease and composed.truth.damage.stains > 0 and composed.truth.damage.show_through > 0);
	}
}

test "geometric damage carries every box with its ink: all ink stays inside the warped line boxes" {
	var geometry = Profile.none;
	geometry.skew = 1;
	geometry.curl = 1;
	for (0..6) |seed| {
		var composed = try composeTest(seed);
		defer composed.deinit(testing.allocator);
		var prng = std.Random.DefaultPrng.init(seed);
		try damage(testing.allocator, prng.random(), &composed.image, &composed.truth, null, geometry);
		const t = composed.truth;
		try testing.expect(t.damage.skew != 0 and t.damage.curl != 0);
		const img = composed.image;
		for (0..img.height) |y| for (0..img.width) |x| {
			if (img.at(@intCast(x), @intCast(y)) == 255) continue;
			var inside = false;
			for (t.lines) |l| {
				if (x >= l.box.x and x < l.box.x + l.box.width and y >= l.box.y and y < l.box.y + l.box.height) inside = true;
			}
			if (!inside) {
				std.debug.print("seed {d}: ink outside every box at {d},{d}\n", .{ seed, x, y });
				return error.TestUnexpectedResult;
			}
		};
		// Baselines follow too: each baseline point lies inside its line's box.
		for (t.lines) |l| for (l.baseline) |p| {
			try testing.expect(p.x >= @as(f32, @floatFromInt(l.box.x)) - 1 and p.x <= @as(f32, @floatFromInt(l.box.x + l.box.width)) + 1);
			try testing.expect(p.y >= @as(f32, @floatFromInt(l.box.y)) - 1 and p.y <= @as(f32, @floatFromInt(l.box.y + l.box.height)) + 1);
		};
	}
}

// An independent check of the angle convention: ocrz's deskew estimator must
// recover the warp's angle. Single-column pages only: on multi-column pages
// whose baselines do not line up across columns the estimator is biased by
// up to about 0.8 degrees on level pages (measured 2026-10-21), a deskew
// weakness rather than a property of the warp.
test "ocrz's own skew estimator recovers the warp's angle, sign included" {
	for ([_]f32{ -0.03, -0.012, 0.008, 0.025 }) |angle| {
		const composed = try composeTest(0);
		defer composed.deinit(testing.allocator);
		try testing.expectEqual(@as(usize, 1), composed.truth.columns.len);
		try warpImage(testing.allocator, composed.image, .{ .width = composed.image.width, .height = composed.image.height, .angle = angle }, 255);
		const estimate = try @import("ocrz").deskew.estimateSkew(testing.allocator, composed.image);
		try testing.expectApproxEqAbs(angle, estimate, 0.1 * std.math.pi / 180.0);
	}
}

test "outlines follow the warp: rotating them back recovers the original box" {
	for (0..4) |seed| {
		var composed = try composeTest(seed);
		defer composed.deinit(testing.allocator);
		const original = try testing.allocator.dupe(page.Line, composed.truth.lines);
		defer testing.allocator.free(original);
		const angle: f32 = 0.03 - 0.02 * @as(f32, @floatFromInt(seed));
		const warp: Warp = .{ .width = composed.image.width, .height = composed.image.height, .angle = angle };
		try warpTruth(&composed.truth, warp);
		const back: Warp = .{ .width = warp.width, .height = warp.height, .angle = -angle };
		for (original, composed.truth.lines) |before, after| {
			for (before.outline, after.outline) |p, q| try expectPoint(warp.forward(p), q, 1e-3);
			const recovered = outlineBox(&after.outline, back);
			try testing.expect(@abs(@as(i64, recovered.x) - before.box.x) <= 1 and @abs(@as(i64, recovered.y) - before.box.y) <= 1);
			try testing.expect(@abs(@as(i64, recovered.width) - before.box.width) <= 1 and @abs(@as(i64, recovered.height) - before.box.height) <= 1);
		}
	}
}

test "damage is reproducible from its seed" {
	var a = try composeTest(3);
	defer a.deinit(testing.allocator);
	var b = try composeTest(3);
	defer b.deinit(testing.allocator);
	var pa = std.Random.DefaultPrng.init(11);
	var pb = std.Random.DefaultPrng.init(11);
	try damage(testing.allocator, pa.random(), &a.image, &a.truth, null, .everything);
	try damage(testing.allocator, pb.random(), &b.image, &b.truth, null, .everything);
	try testing.expectEqualSlices(u8, a.image.pixels, b.image.pixels);
	try testing.expectEqualDeep(a.truth, b.truth);
}
