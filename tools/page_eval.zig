//! Developer tool (not shipped): line-detection precision and recall of the
//! current layout (`ocrz.layout.findLines` on the deskewed page, exactly as
//! read-page runs it) against synthetic page truth written by
//! ocrz-synth-pages. A detected box matches a true line box one-to-one when
//! their intersection over union reaches the threshold (greedy, best IoU
//! first). Also counts merges (a detected box holding the centers of two or
//! more true lines) and splits (a true line holding the centers of two or
//! more detected boxes). Prints one JSON object.
//! Usage: ocrz-page-eval DIR
const std = @import("std");
const ocrz = @import("ocrz");
const page = @import("page");
const page_damage = @import("page_damage");
const Allocator = std.mem.Allocator;
const Box = page.Box;

pub fn iou(a: Box, b: Box) f64 {
	const x0 = @max(a.x, b.x);
	const y0 = @max(a.y, b.y);
	const x1 = @min(a.x + a.width, b.x + b.width);
	const y1 = @min(a.y + a.height, b.y + b.height);
	if (x1 <= x0 or y1 <= y0) return 0;
	const inter: f64 = @floatFromInt(@as(u64, x1 - x0) * (y1 - y0));
	const area_a: f64 = @floatFromInt(@as(u64, a.width) * a.height);
	const area_b: f64 = @floatFromInt(@as(u64, b.width) * b.height);
	return inter / (area_a + area_b - inter);
}

fn containsCenter(outer: Box, inner: Box) bool {
	const cx = @as(u64, inner.x) * 2 + inner.width;
	const cy = @as(u64, inner.y) * 2 + inner.height;
	return cx >= @as(u64, outer.x) * 2 and cx < (@as(u64, outer.x) + outer.width) * 2 and cy >= @as(u64, outer.y) * 2 and cy < (@as(u64, outer.y) + outer.height) * 2;
}

pub const Counts = struct {
	truth: usize = 0,
	detected: usize = 0,
	matched: usize = 0,
	merges: usize = 0,
	splits: usize = 0,

	fn add(self: *Counts, other: Counts) void {
		inline for (std.meta.fields(Counts)) |f| @field(self, f.name) += @field(other, f.name);
	}
};

/// One-to-one matching at `threshold` IoU, greedy by descending IoU. When
/// `matched_truth` is given, it is set for each true box that found a match.
pub fn match(allocator: Allocator, truth: []const Box, detected: []const Box, threshold: f64, matched_truth: ?[]bool) Allocator.Error!Counts {
	const Pair = struct { t: usize, d: usize, score: f64 };
	var pairs: std.ArrayList(Pair) = .empty;
	defer pairs.deinit(allocator);
	for (truth, 0..) |t, ti| for (detected, 0..) |d, di| {
		const s = iou(t, d);
		if (s >= threshold) try pairs.append(allocator, .{ .t = ti, .d = di, .score = s });
	};
	std.mem.sort(Pair, pairs.items, {}, struct {
		fn gt(_: void, a: Pair, b: Pair) bool {
			return a.score > b.score;
		}
	}.gt);
	const used_t = try allocator.alloc(bool, truth.len);
	defer allocator.free(used_t);
	const used_d = try allocator.alloc(bool, detected.len);
	defer allocator.free(used_d);
	@memset(used_t, false);
	@memset(used_d, false);
	var counts: Counts = .{ .truth = truth.len, .detected = detected.len };
	for (pairs.items) |p| {
		if (used_t[p.t] or used_d[p.d]) continue;
		used_t[p.t] = true;
		used_d[p.d] = true;
		counts.matched += 1;
	}
	if (matched_truth) |m| @memcpy(m, used_t);
	for (detected) |d| {
		var n: usize = 0;
		for (truth) |t| n += @intFromBool(containsCenter(d, t));
		counts.merges += @intFromBool(n >= 2);
	}
	for (truth) |t| {
		var n: usize = 0;
		for (detected) |d| n += @intFromBool(containsCenter(t, d));
		counts.splits += @intFromBool(n >= 2);
	}
	return counts;
}

const Stratum = struct { name: []const u8, pages: usize = 0, at50: Counts = .{}, at75: Counts = .{} };

const strata_names = [_][]const u8{ "all", "undamaged", "damaged", "skew", "curl", "stains", "crease", "show_through", "shadow", "columns_1", "columns_2", "columns_3", "text_weight", "thin_weight", "monospace", "proportional", "text_proportional" };

fn inStratum(name: []const u8, t: page.Truth) bool {
	const d = t.damage;
	const damaged = d.skew != 0 or d.curl != 0 or d.crease or d.stains > 0 or d.lighting or d.shadow or d.show_through > 0 or d.blur > 0 or d.noise > 0;
	if (std.mem.eql(u8, name, "all")) return true;
	if (std.mem.eql(u8, name, "undamaged")) return !damaged;
	if (std.mem.eql(u8, name, "damaged")) return damaged;
	if (std.mem.eql(u8, name, "skew")) return d.skew != 0;
	if (std.mem.eql(u8, name, "curl")) return d.curl != 0;
	if (std.mem.eql(u8, name, "stains")) return d.stains > 0;
	if (std.mem.eql(u8, name, "crease")) return d.crease;
	if (std.mem.eql(u8, name, "show_through")) return d.show_through > 0;
	if (std.mem.eql(u8, name, "shadow")) return d.shadow;
	if (std.mem.eql(u8, name, "columns_1")) return t.columns.len == 1;
	if (std.mem.eql(u8, name, "columns_2")) return t.columns.len == 2;
	if (std.mem.eql(u8, name, "columns_3")) return t.columns.len == 3;
	if (std.mem.eql(u8, name, "text_weight")) return !page.isThinWeightName(t.font);
	if (std.mem.eql(u8, name, "thin_weight")) return page.isThinWeightName(t.font);
	if (std.mem.eql(u8, name, "monospace")) return t.monospace;
	if (std.mem.eql(u8, name, "proportional")) return !t.monospace;
	if (std.mem.eql(u8, name, "text_proportional")) return !t.monospace and !page.isThinWeightName(t.font);
	return false;
}

pub fn main(init: std.process.Init) !void {
	const gpa = init.gpa;
	const io = init.io;
	const arena = init.arena.allocator();
	const args = try init.minimal.args.toSlice(arena);
	if (args.len != 2 and !(args.len == 4 and std.mem.eql(u8, args[2], "--boxes"))) {
		std.debug.print("usage: ocrz-page-eval DIR [--boxes OUT_DIR]\n", .{});
		std.process.exit(2);
	}
	// Optional diagnostics: OUT_DIR/ID.boxes, one "x y width height" line per detected box.
	var boxes_dir: ?std.Io.Dir = null;
	defer if (boxes_dir) |*d| d.close(io);
	if (args.len == 4) {
		try std.Io.Dir.cwd().createDirPath(io, args[3]);
		boxes_dir = try std.Io.Dir.cwd().openDir(io, args[3], .{});
	}
	var dir = try std.Io.Dir.cwd().openDir(io, args[1], .{ .iterate = true });
	defer dir.close(io);
	var ids: std.ArrayList([]const u8) = .empty;
	var it = dir.iterate();
	while (try it.next(io)) |entry| {
		// Pages are keyed by their images, so other JSON files in DIR are ignored.
		if (std.mem.endsWith(u8, entry.name, ".pgm")) try ids.append(arena, try arena.dupe(u8, entry.name[0 .. entry.name.len - 4]));
	}
	std.mem.sort([]const u8, ids.items, {}, struct {
		fn lt(_: void, a: []const u8, b: []const u8) bool {
			return std.mem.lessThan(u8, a, b);
		}
	}.lt);

	var strata: [strata_names.len]Stratum = undefined;
	for (&strata, strata_names) |*s, n| s.* = .{ .name = n };
	var role_truth = [_]usize{0} ** std.meta.fields(page.Role).len;
	var role_found = [_]usize{0} ** std.meta.fields(page.Role).len;
	// Deskew diagnostics: pages it rotated, and its mean absolute angle error.
	var rotated_pages: usize = 0;
	var skew_error_sum: f64 = 0;
	for (ids.items) |id| {
		const json = try dir.readFileAlloc(io, try std.fmt.allocPrint(arena, "{s}.json", .{id}), gpa, .limited(64 << 20));
		defer gpa.free(json);
		const parsed = try page.decodeTruth(gpa, json);
		defer parsed.deinit();
		const truth = parsed.value;
		const pgm = try dir.readFileAlloc(io, try std.fmt.allocPrint(arena, "{s}.pgm", .{id}), gpa, .limited(1 << 28));
		defer gpa.free(pgm);
		const img = try ocrz.image.decodePnm(gpa, pgm);
		defer img.deinit(gpa);
		// read-page levels the page first; when it rotates, carry the truth along.
		const level = try ocrz.deskew.deskew(gpa, img);
		defer level.deinit(gpa);
		const estimate = try ocrz.deskew.estimateSkew(gpa, img);
		skew_error_sum += @abs(@as(f64, estimate) - truth.damage.skew);
		if (!std.mem.eql(u8, level.pixels, img.pixels)) {
			rotated_pages += 1;
			const skew = estimate;
			const warp: page_damage.Warp = .{ .width = img.width, .height = img.height, .angle = -skew };
			// Map each line's outline (oriented with its text), not its box:
			// re-boxing a box that already encloses a slanted line would grow it.
			for (truth.lines) |*l| l.box = page_damage.outlineBox(&l.outline, warp);
		}
		const detected = try ocrz.layout.findLines(gpa, level);
		defer gpa.free(detected);
		const truth_boxes = try arena.alloc(Box, truth.lines.len);
		for (truth_boxes, truth.lines) |*b, l| b.* = l.box;
		const det_boxes = try arena.alloc(Box, detected.len);
		for (det_boxes, detected) |*b, d| b.* = .{ .x = d.x, .y = d.y, .width = d.width, .height = d.height };
		if (boxes_dir) |d| {
			var listing: std.ArrayList(u8) = .empty;
			for (det_boxes) |b| try listing.print(arena, "{d} {d} {d} {d}\n", .{ b.x, b.y, b.width, b.height });
			try d.writeFile(io, .{ .sub_path = try std.fmt.allocPrint(arena, "{s}.boxes", .{id}), .data = listing.items });
		}
		const found = try arena.alloc(bool, truth_boxes.len);
		const at50 = try match(gpa, truth_boxes, det_boxes, 0.5, found);
		const at75 = try match(gpa, truth_boxes, det_boxes, 0.75, null);
		for (truth.lines, found) |l, f| {
			role_truth[@intFromEnum(l.role)] += 1;
			role_found[@intFromEnum(l.role)] += @intFromBool(f);
		}
		for (&strata) |*s| if (inStratum(s.name, truth)) {
			s.pages += 1;
			s.at50.add(at50);
			s.at75.add(at75);
		};
	}

	var out: std.ArrayList(u8) = .empty;
	defer out.deinit(gpa);
	const mean_skew_error_degrees = if (ids.items.len == 0) 0 else skew_error_sum / @as(f64, @floatFromInt(ids.items.len)) * 180 / std.math.pi;
	try out.print(gpa, "{{\"pages\":{d},\"deskew\":{{\"rotated_pages\":{d},\"mean_abs_error_degrees\":{d:.4}}},\"strata\":{{", .{ ids.items.len, rotated_pages, mean_skew_error_degrees });
	for (strata, 0..) |s, i| {
		if (i > 0) try out.append(gpa, ',');
		try out.print(gpa, "\"{s}\":{{\"pages\":{d}", .{ s.name, s.pages });
		for ([_]struct { []const u8, Counts }{ .{ "iou50", s.at50 }, .{ "iou75", s.at75 } }) |entry| {
			const c = entry[1];
			try out.print(gpa, ",\"{s}\":{{\"truth\":{d},\"detected\":{d},\"matched\":{d},\"precision\":{d:.4},\"recall\":{d:.4},\"merges\":{d},\"splits\":{d}}}", .{ entry[0], c.truth, c.detected, c.matched, ratio(c.matched, c.detected), ratio(c.matched, c.truth), c.merges, c.splits });
		}
		try out.append(gpa, '}');
	}
	try out.appendSlice(gpa, "},\"recall_by_role_iou50\":{");
	inline for (std.meta.fields(page.Role), 0..) |f, i| {
		if (i > 0) try out.append(gpa, ',');
		try out.print(gpa, "\"{s}\":{{\"truth\":{d},\"recall\":{d:.4}}}", .{ f.name, role_truth[i], ratio(role_found[i], role_truth[i]) });
	}
	try out.appendSlice(gpa, "}}\n");
	var buf: [4096]u8 = undefined;
	var w = std.Io.File.stdout().writer(io, &buf);
	try w.interface.writeAll(out.items);
	try w.interface.flush();
}

fn ratio(a: usize, b: usize) f64 {
	return if (b == 0) 0 else @as(f64, @floatFromInt(a)) / @as(f64, @floatFromInt(b));
}

const testing = std.testing;

test "IoU of identical, disjoint, half-overlapping and nested boxes" {
	const a: Box = .{ .x = 10, .y = 10, .width = 100, .height = 20 };
	try testing.expectEqual(@as(f64, 1), iou(a, a));
	try testing.expectEqual(@as(f64, 0), iou(a, .{ .x = 200, .y = 10, .width = 50, .height = 20 }));
	try testing.expectEqual(@as(f64, 0), iou(a, .{ .x = 110, .y = 10, .width = 50, .height = 20 })); // touching
	try testing.expectApproxEqAbs(@as(f64, 1.0 / 3.0), iou(a, .{ .x = 60, .y = 10, .width = 100, .height = 20 }), 1e-12);
	try testing.expectApproxEqAbs(@as(f64, 0.25), iou(a, .{ .x = 10, .y = 10, .width = 25, .height = 20 }), 1e-12);
}

test "matching is one-to-one and counts merges and splits" {
	const truth = [_]Box{
		.{ .x = 0, .y = 0, .width = 100, .height = 20 },
		.{ .x = 0, .y = 30, .width = 100, .height = 20 },
		.{ .x = 0, .y = 60, .width = 100, .height = 20 },
	};
	// One exact hit, one box merging lines 2 and 3, and the merged pair's halves of nothing.
	const detected = [_]Box{
		.{ .x = 1, .y = 0, .width = 99, .height = 20 },
		.{ .x = 0, .y = 30, .width = 100, .height = 50 },
	};
	const c = try match(testing.allocator, &truth, &detected, 0.5, null);
	try testing.expectEqual(@as(usize, 3), c.truth);
	try testing.expectEqual(@as(usize, 2), c.detected);
	// The merged box has IoU 20*100/(50*100) = 0.4 with each line: no match.
	try testing.expectEqual(@as(usize, 1), c.matched);
	try testing.expectEqual(@as(usize, 1), c.merges);
	try testing.expectEqual(@as(usize, 0), c.splits);
	// A line split in two halves: each half has IoU 0.5 with it, but only one may match.
	const halves = [_]Box{
		.{ .x = 0, .y = 0, .width = 50, .height = 20 },
		.{ .x = 50, .y = 0, .width = 50, .height = 20 },
	};
	const s = try match(testing.allocator, truth[0..1], &halves, 0.5, null);
	try testing.expectEqual(@as(usize, 1), s.matched);
	try testing.expectEqual(@as(usize, 1), s.splits);
	try testing.expectEqual(@as(usize, 0), s.merges);
}
