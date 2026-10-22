//! Page skew estimation and correction. Text lines on a scanned page are
//! rarely exactly horizontal; line finding by horizontal projection needs them
//! to be. Skew is the angle maximizing the energy (sum of squares) of the ink
//! projection profile along sheared rows, searched coarse to fine.
const std = @import("std");
const Allocator = std.mem.Allocator;
const Gray = @import("image.zig").Gray;
const layout = @import("layout.zig");
const parallel = @import("parallel.zig");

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
	return estimateSkewThreaded(allocator, page, 1);
}

/// estimateSkew with the ink mask and the angle search split over `threads`
/// threads (0: one per CPU core); the estimate is the same for any count.
pub fn estimateSkewThreaded(allocator: Allocator, page: Gray, threads: usize) Allocator.Error!f32 {
	var lo: u8 = 255;
	var hi: u8 = 0;
	for (page.pixels) |p| {
		lo = @min(lo, p);
		hi = @max(hi, p);
	}
	if (hi -| lo < layout.min_contrast) return 0;
	const mask = try layout.inkMaskThreaded(allocator, page, threads);
	defer allocator.free(mask);
	var ink: usize = 0;
	for (mask) |m| ink += @intFromBool(m);
	if (ink < min_points) return 0;
	const stride = (ink + max_points - 1) / max_points;
	var points: std.ArrayList(Point) = .empty;
	defer points.deinit(allocator);
	var seen: usize = 0;
	const cx = @as(f32, @floatFromInt(page.width)) / 2;
	const cy = @as(f32, @floatFromInt(page.height)) / 2;
	for (0..page.height) |y| for (0..page.width) |x| {
		if (!mask[y * page.width + x]) continue;
		if (seen % stride == 0) try points.append(allocator, .{ .x = @as(f32, @floatFromInt(x)) - cx, .y = @as(f32, @floatFromInt(y)) - cy });
		seen += 1;
	};

	// Profile bins span every sheared row a point can land in.
	const reach = @as(f32, @floatFromInt(page.width)) * @tan(radians(max_degrees)) + @as(f32, @floatFromInt(page.height));
	const bin_count = @as(usize, @intFromFloat(reach)) + 2;
	const offset = reach / 2;

	var best = try searchAngles(allocator, points.items, bin_count, offset, -max_degrees, max_degrees, coarse_step_degrees, threads);
	best = try searchAngles(allocator, points.items, bin_count, offset, best - coarse_step_degrees, best + coarse_step_degrees, fine_step_degrees, threads);
	return radians(best);
}

/// Projection-profile energies of candidate angles [start, end), each worker
/// with its own bins.
const AngleScores = struct {
	points: []const Point,
	bins: []u32,
	bin_count: usize,
	offset: f32,
	from: f32,
	step: f32,
	scores: []u64,

	fn run(self: AngleScores, start: usize, end: usize) void {
		const bins = self.bins[start * self.bin_count ..][0 .. (end - start) * self.bin_count];
		for (start..end, 0..) |i, k| {
			const own = bins[k * self.bin_count ..][0..self.bin_count];
			const angle = self.from + @as(f32, @floatFromInt(i)) * self.step;
			const slope = @tan(radians(angle));
			@memset(own, 0);
			for (self.points) |p| {
				const row = p.y - p.x * slope + self.offset;
				own[@intFromFloat(@max(0, @min(row, @as(f32, @floatFromInt(own.len - 1)))))] += 1;
			}
			var score: u64 = 0;
			for (own) |b| score += @as(u64, b) * b;
			self.scores[i] = score;
		}
	}
};

/// The angle in [from, to] (degrees, stepping by `step`) whose sheared-row
/// projection profile has the most energy (the first such, scanning up).
/// Angles are scored on up to `threads` threads.
fn searchAngles(allocator: Allocator, points: []const Point, bin_count: usize, offset: f32, from: f32, to: f32, step: f32, threads: usize) Allocator.Error!f32 {
	var count: usize = 0;
	while (from + @as(f32, @floatFromInt(count)) * step <= to + step / 2) count += 1;
	const scores = try allocator.alloc(u64, count);
	defer allocator.free(scores);
	// One set of bins per angle keeps workers apart: angles x bins counters.
	const bins = try allocator.alloc(u32, count * bin_count);
	defer allocator.free(bins);
	parallel.forRanges(count, threads, AngleScores{ .points = points, .bins = bins, .bin_count = bin_count, .offset = offset, .from = from, .step = step, .scores = scores }, AngleScores.run);
	var best_angle: f32 = 0;
	var best_score: u64 = 0;
	for (scores, 0..) |score, i| {
		if (score > best_score) {
			best_score = score;
			best_angle = from + @as(f32, @floatFromInt(i)) * step;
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
	return rotateThreaded(allocator, page, angle, 1);
}

/// Rows [start, end) of a rotation (rotate); rows are independent.
const Rotation = struct {
	page: Gray,
	out: Gray,
	paper: f32,
	cos: f32,
	sin: f32,

	fn rows(self: Rotation, start: usize, end: usize) void {
		const page = self.page;
		const cos = self.cos;
		const sin = self.sin;
		const paper = self.paper;
		const cx = @as(f32, @floatFromInt(page.width - 1)) / 2;
		const cy = @as(f32, @floatFromInt(page.height - 1)) / 2;
		const w: f32 = @floatFromInt(page.width);
		const h: f32 = @floatFromInt(page.height);
		for (start..end) |y| for (0..page.width) |x| {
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
			self.out.pixels[y * page.width + x] = @intFromFloat(@round(value));
		};
	}
};

/// rotate with its rows split over `threads` threads (0: one per CPU core);
/// the image is the same for any count.
pub fn rotateThreaded(allocator: Allocator, page: Gray, angle: f32, threads: usize) Allocator.Error!Gray {
	const out = try Gray.init(allocator, page.width, page.height);
	const rotation: Rotation = .{ .page = page, .out = out, .paper = @floatFromInt(paperLevel(page)), .cos = @cos(angle), .sin = @sin(angle) };
	parallel.forRanges(page.height, threads, rotation, Rotation.rows);
	return out;
}

/// A levelled copy of `page` (an unchanged copy when the skew is negligible).
pub fn deskew(allocator: Allocator, page: Gray) Allocator.Error!Gray {
	return deskewThreaded(allocator, page, 1);
}

/// deskew on up to `threads` threads (0: one per CPU core); the image is
/// the same for any count.
pub fn deskewThreaded(allocator: Allocator, page: Gray, threads: usize) Allocator.Error!Gray {
	const skew = try estimateSkewThreaded(allocator, page, threads);
	if (@abs(skew) < radians(negligible_degrees)) {
		const copy = try Gray.init(allocator, page.width, page.height);
		@memcpy(copy.pixels, page.pixels);
		return copy;
	}
	return rotateThreaded(allocator, page, -skew, threads);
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

test "deskew and line finding give the same result on any number of threads" {
	for ([_]f32{ -3, 0.7 }) |d| {
		const page = try pageWithLines(testing.allocator, degrees(d));
		defer page.deinit(testing.allocator);
		const one = try deskewThreaded(testing.allocator, page, 1);
		defer one.deinit(testing.allocator);
		const boxes = try layout.findLinesThreaded(testing.allocator, one, 1);
		defer testing.allocator.free(boxes);
		for ([_]usize{ 0, 2, 3, 7, 64 }) |threads| {
			const many = try deskewThreaded(testing.allocator, page, threads);
			defer many.deinit(testing.allocator);
			try testing.expectEqualSlices(u8, one.pixels, many.pixels);
			const found = try layout.findLinesThreaded(testing.allocator, many, threads);
			defer testing.allocator.free(found);
			try testing.expectEqualSlices(layout.Box, boxes, found);
		}
	}
}
