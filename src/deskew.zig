//! Page skew estimation and correction. Text lines on a scanned page are
//! rarely exactly horizontal; line finding by horizontal projection needs them
//! to be. Skew is the angle maximizing the energy (sum of squares) of the ink
//! projection profile along sheared rows, searched coarse to fine.
const std = @import("std");
const Allocator = std.mem.Allocator;
const Gray = @import("image.zig").Gray;
const layout = @import("layout.zig");
const otsuThreshold = layout.otsuThreshold;

/// Largest skew searched, in degrees either way.
pub const max_degrees: f32 = 8;
const coarse_step_degrees: f32 = 0.25;
const fine_step_degrees: f32 = 0.02;
/// Ink pixels sampled for scoring; denser pages are strided down to this.
const max_points = 200_000;
/// Below this many ink pixels there is too little text to measure.
const min_points = 64;
/// Skews smaller than this are left alone (resampling would only blur).
const negligible_degrees: f32 = 0.05;

const Point = struct { x: f32, y: f32 };

/// Estimated skew in radians: positive when lines descend to the right
/// (image y grows downward), so rotating by the negative levels them.
pub fn estimateSkew(allocator: Allocator, page: Gray) Allocator.Error!f32 {
	var lo: u8 = 255;
	var hi: u8 = 0;
	for (page.pixels) |p| {
		lo = @min(lo, p);
		hi = @max(hi, p);
	}
	if (hi -| lo < layout.min_contrast) return 0;
	const threshold = otsuThreshold(page);
	var ink: usize = 0;
	for (page.pixels) |p| ink += @intFromBool(p <= threshold);
	if (ink < min_points) return 0;
	const stride = (ink + max_points - 1) / max_points;
	var points: std.ArrayList(Point) = .empty;
	defer points.deinit(allocator);
	var seen: usize = 0;
	const cx = @as(f32, @floatFromInt(page.width)) / 2;
	const cy = @as(f32, @floatFromInt(page.height)) / 2;
	for (0..page.height) |y| for (0..page.width) |x| {
		if (page.pixels[y * page.width + x] > threshold) continue;
		if (seen % stride == 0) try points.append(allocator, .{ .x = @as(f32, @floatFromInt(x)) - cx, .y = @as(f32, @floatFromInt(y)) - cy });
		seen += 1;
	};

	// Profile bins span every sheared row a point can land in.
	const reach = @as(f32, @floatFromInt(page.width)) * @tan(radians(max_degrees)) + @as(f32, @floatFromInt(page.height));
	const bins = try allocator.alloc(u32, @as(usize, @intFromFloat(reach)) + 2);
	defer allocator.free(bins);
	const offset = reach / 2;

	var best = try searchAngles(points.items, bins, offset, -max_degrees, max_degrees, coarse_step_degrees);
	best = try searchAngles(points.items, bins, offset, best - coarse_step_degrees, best + coarse_step_degrees, fine_step_degrees);
	return radians(best);
}

/// The angle in [from, to] (degrees, stepping by `step`) whose sheared-row
/// projection profile has the most energy.
fn searchAngles(points: []const Point, bins: []u32, offset: f32, from: f32, to: f32, step: f32) Allocator.Error!f32 {
	var best_angle: f32 = 0;
	var best_score: u64 = 0;
	var i: u32 = 0;
	while (true) : (i += 1) {
		const angle = from + @as(f32, @floatFromInt(i)) * step;
		if (angle > to + step / 2) break;
		const slope = @tan(radians(angle));
		@memset(bins, 0);
		for (points) |p| {
			const row = p.y - p.x * slope + offset;
			bins[@intFromFloat(@max(0, @min(row, @as(f32, @floatFromInt(bins.len - 1)))))] += 1;
		}
		var score: u64 = 0;
		for (bins) |b| score += @as(u64, b) * b;
		if (score > best_score) {
			best_score = score;
			best_angle = angle;
		}
	}
	return best_angle;
}

fn radians(d: f32) f32 {
	return d * std.math.pi / 180;
}

/// The 90th-percentile gray level: the paper, on a page that is mostly paper.
fn paperLevel(page: Gray) u8 {
	var histogram = [_]usize{0} ** 256;
	for (page.pixels) |p| histogram[p] += 1;
	const target = page.pixels.len * 9 / 10;
	var count: usize = 0;
	for (histogram, 0..) |h, level| {
		count += h;
		if (count > target) return @intCast(level);
	}
	return 255;
}

/// Rotates `page` by `angle` radians about its center (positive is clockwise
/// on screen, so a skew s is undone by rotating by -s), filling uncovered
/// corners with the paper level. Bilinear sampling of the inverse mapping.
pub fn rotate(allocator: Allocator, page: Gray, angle: f32) Allocator.Error!Gray {
	const out = try Gray.init(allocator, page.width, page.height);
	const paper: f32 = @floatFromInt(paperLevel(page));
	const cos = @cos(angle);
	const sin = @sin(angle);
	const cx = @as(f32, @floatFromInt(page.width - 1)) / 2;
	const cy = @as(f32, @floatFromInt(page.height - 1)) / 2;
	const w: f32 = @floatFromInt(page.width);
	const h: f32 = @floatFromInt(page.height);
	for (0..page.height) |y| for (0..page.width) |x| {
		// Source of output pixel (x, y): rotate back by -angle.
		const dx = @as(f32, @floatFromInt(x)) - cx;
		const dy = @as(f32, @floatFromInt(y)) - cy;
		const sx = cos * dx + sin * dy + cx;
		const sy = -sin * dx + cos * dy + cy;
		var value = paper;
		if (sx >= 0 and sy >= 0 and sx <= w - 1 and sy <= h - 1) {
			const x0: usize = @intFromFloat(sx);
			const y0: usize = @intFromFloat(sy);
			const x1 = @min(x0 + 1, page.width - 1);
			const y1 = @min(y0 + 1, page.height - 1);
			const fx = sx - @as(f32, @floatFromInt(x0));
			const fy = sy - @as(f32, @floatFromInt(y0));
			const at = struct {
				fn f(g: Gray, px: usize, py: usize) f32 {
					return @floatFromInt(g.pixels[py * g.width + px]);
				}
			}.f;
			const top = at(page, x0, y0) * (1 - fx) + at(page, x1, y0) * fx;
			const bottom = at(page, x0, y1) * (1 - fx) + at(page, x1, y1) * fx;
			value = top * (1 - fy) + bottom * fy;
		}
		out.pixels[y * page.width + x] = @intFromFloat(@round(value));
	};
	return out;
}

/// A levelled copy of `page` (an unchanged copy when the skew is negligible).
pub fn deskew(allocator: Allocator, page: Gray) Allocator.Error!Gray {
	const skew = try estimateSkew(allocator, page);
	if (@abs(skew) < radians(negligible_degrees)) {
		const copy = try Gray.init(allocator, page.width, page.height);
		@memcpy(copy.pixels, page.pixels);
		return copy;
	}
	return rotate(allocator, page, -skew);
}

// ── Tests ───────────────────────────────────────────────────────────

const testing = std.testing;

fn blankPage(allocator: Allocator, width: u32, height: u32) !Gray {
	const page = try Gray.init(allocator, width, height);
	@memset(page.pixels, 235);
	return page;
}

/// A fake text line (2-px strokes every 6 px) whose rows descend by
/// tan(angle) per column: the left end at (x0, y0).
fn drawSkewedLine(page: Gray, x0: u32, y0: u32, length: u32, height: u32, angle: f32) void {
	const slope = @tan(angle);
	for (0..length) |dx| {
		if (dx % 6 >= 2) continue;
		const shift: i64 = @intFromFloat(@round(@as(f32, @floatFromInt(dx)) * slope));
		for (0..height) |dy| {
			const y = @as(i64, y0) + @as(i64, @intCast(dy)) + shift;
			const x = x0 + dx;
			if (y >= 0 and y < page.height and x < page.width) page.pixels[@as(usize, @intCast(y)) * page.width + x] = 30;
		}
	}
}

fn degrees(d: f32) f32 {
	return radians(d);
}

fn pageWithLines(allocator: Allocator, angle: f32) !Gray {
	const page = try blankPage(allocator, 900, 700);
	for (0..8) |i| drawSkewedLine(page, 80, @intCast(150 + i * 48), 700, 22, angle);
	return page;
}

test "skew is estimated within a tenth of a degree across the searched range" {
	for ([_]f32{ -6, -2.5, -0.4, 0, 0.7, 3, 7.5 }) |d| {
		const page = try pageWithLines(testing.allocator, degrees(d));
		defer page.deinit(testing.allocator);
		const estimate = try estimateSkew(testing.allocator, page);
		if (@abs(estimate - degrees(d)) > degrees(0.1)) {
			std.debug.print("skew {d} deg: estimated {d} deg\n", .{ d, estimate * 180 / std.math.pi });
			return error.TestExpectedApproxEqAbs;
		}
	}
}

test "a blank page has no skew" {
	const page = try blankPage(testing.allocator, 300, 200);
	defer page.deinit(testing.allocator);
	try testing.expectEqual(@as(f32, 0), try estimateSkew(testing.allocator, page));
}

test "deskewing a tilted page lets line finding see every line separately" {
	const page = try pageWithLines(testing.allocator, degrees(4));
	defer page.deinit(testing.allocator);
	const tilted = try layout.findLines(testing.allocator, page);
	defer testing.allocator.free(tilted);
	// A 4-degree tilt over 700 px drops 49 px, more than a line pitch: the
	// bands merge before deskewing.
	try testing.expect(tilted.len != 8);
	const level = try deskew(testing.allocator, page);
	defer level.deinit(testing.allocator);
	const lines = try layout.findLines(testing.allocator, level);
	defer testing.allocator.free(lines);
	try testing.expectEqual(@as(usize, 8), lines.len);
	for (lines) |l| try testing.expect(l.height < 34);
}

test "rotation keeps the image size and fills corners with paper" {
	const page = try pageWithLines(testing.allocator, 0);
	defer page.deinit(testing.allocator);
	const turned = try rotate(testing.allocator, page, degrees(5));
	defer turned.deinit(testing.allocator);
	try testing.expectEqual(page.width, turned.width);
	try testing.expectEqual(page.height, turned.height);
	try testing.expectEqual(@as(u8, 235), turned.pixels[0]);
	try testing.expectEqual(@as(u8, 235), turned.pixels[turned.pixels.len - 1]);
}
