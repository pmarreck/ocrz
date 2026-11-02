//! Page layout analysis: binarize a page, split it into blocks by whitespace
//! (recursive XY-cut, which separates columns), and find text-line bands in
//! each block, returned in reading order (block by block, top to bottom).
const std = @import("std");
const parallel = @import("parallel.zig");
const Allocator = std.mem.Allocator;
const Gray = @import("image.zig").Gray;

pub const Box = struct {
	x: u32,
	y: u32,
	width: u32,
	height: u32,
};

/// Otsu's threshold: the gray level that maximizes between-class variance of
/// the histogram. Pixels at or below it are ink.
pub fn otsuThreshold(image: Gray) u8 {
	var histogram = [_]f64{0} ** 256;
	for (image.pixels) |p| histogram[p] += 1;
	const total: f64 = @floatFromInt(image.pixels.len);
	var sum_all: f64 = 0;
	for (histogram, 0..) |h, level| sum_all += @as(f64, @floatFromInt(level)) * h;
	var weight_below: f64 = 0;
	var sum_below: f64 = 0;
	var best: f64 = -1;
	var threshold: u8 = 0;
	for (histogram, 0..) |h, level| {
		weight_below += h;
		if (weight_below == 0) continue;
		const weight_above = total - weight_below;
		if (weight_above == 0) break;
		sum_below += @as(f64, @floatFromInt(level)) * h;
		const mean_below = sum_below / weight_below;
		const mean_above = (sum_all - sum_below) / weight_above;
		const between = weight_below * weight_above * (mean_below - mean_above) * (mean_below - mean_above);
		if (between > best) {
			best = between;
			threshold = @intCast(level);
		}
	}
	return threshold;
}


/// Sauvola's local threshold: T = m * (1 + k * (s / R - 1)) over a window
/// around each pixel, with mean m and standard deviation s from integral
/// images (O(1) per pixel). Unlike one global threshold, browned or stained
/// paper stays paper while ink darker than its surroundings is kept.
const sauvola_k: f64 = 0.2;
const sauvola_r: f64 = 128;

/// Ink mask (true = ink) by Sauvola thresholding; the window scales with the
/// page so it spans a few text lines at typical scan resolutions.
pub fn inkMask(allocator: Allocator, page: Gray) Allocator.Error![]bool {
	return inkMaskThreaded(allocator, page, 1);
}

/// Sauvola thresholds for rows [start, end) of a page. The window sums come
/// from sliding windows: per column, the sum and the sum of squares over the
/// window's rows (updated a row at a time), then a running sum across the
/// window's columns. Each chunk starts its own window, so rows split across
/// threads; the integers equal the integral-image box sums exactly, at O(width)
/// memory instead of two (width + 1) x (height + 1) tables.
const Thresholding = struct {
	page: Gray,
	half: usize,
	ink: []bool,
	/// Per chunk: the column sums, then the column sums of squares (2 x width).
	scratch: []u64,

	fn rows(self: Thresholding, chunk: usize, start: usize, end: usize) void {
		const w: usize = self.page.width;
		const h: usize = self.page.height;
		const px = self.page.pixels;
		const col_sum = self.scratch[chunk * 2 * w ..][0..w];
		const col_sq = self.scratch[chunk * 2 * w + w ..][0..w];
		@memset(col_sum, 0);
		@memset(col_sq, 0);
		var top = start -| self.half;
		var bottom = top;
		for (start..end) |y| {
			const y0 = y -| self.half;
			const y1 = @min(h, y + self.half + 1);
			while (bottom < y1) : (bottom += 1) for (px[bottom * w ..][0..w], col_sum, col_sq) |p, *cs, *cq| {
				cs.* += p;
				cq.* += @as(u64, p) * p;
			};
			while (top < y0) : (top += 1) for (px[top * w ..][0..w], col_sum, col_sq) |p, *cs, *cq| {
				cs.* -= p;
				cq.* -= @as(u64, p) * p;
			};
			const rows_in: usize = y1 - y0;
			var s: u64 = 0;
			var q: u64 = 0;
			for (0..@min(w, self.half)) |x| {
				s += col_sum[x];
				q += col_sq[x];
			}
			for (0..w) |x| {
				if (x + self.half < w) {
					s += col_sum[x + self.half];
					q += col_sq[x + self.half];
				}
				if (x > self.half) {
					s -= col_sum[x - self.half - 1];
					q -= col_sq[x - self.half - 1];
				}
				const x0 = x -| self.half;
				const x1 = @min(w, x + self.half + 1);
				const n: f64 = @floatFromInt(rows_in * (x1 - x0));
				const mean = @as(f64, @floatFromInt(s)) / n;
				const variance = @max(0, @as(f64, @floatFromInt(q)) / n - mean * mean);
				const threshold = mean * (1 + sauvola_k * (@sqrt(variance) / sauvola_r - 1));
				self.ink[y * w + x] = @as(f64, @floatFromInt(px[y * w + x])) <= threshold;
			}
		}
	}
};

/// inkMask with its thresholding split over `threads` threads (0: one per
/// CPU core); the mask is the same for any count.
pub fn inkMaskThreaded(allocator: Allocator, page: Gray, threads: usize) Allocator.Error![]bool {
	const w: usize = page.width;
	const h: usize = page.height;
	const half: usize = std.math.clamp(@min(w, h) / 40, 7, 37);
	const chunks = parallel.chunkCount(h, threads);
	const scratch = try allocator.alloc(u64, chunks * 2 * w);
	defer allocator.free(scratch);
	const ink = try allocator.alloc(bool, w * h);
	parallel.forChunks(h, threads, Thresholding{ .page = page, .half = half, .ink = ink, .scratch = scratch }, Thresholding.rows);
	return ink;
}

fn boxSum(table: []const u64, stride: usize, x0: usize, y0: usize, x1: usize, y1: usize) u64 {
	return table[y1 * stride + x1] + table[y0 * stride + x0] - table[y0 * stride + x1] - table[y1 * stride + x0];
}

/// Rules (thin lines between columns or under headings), banner bars and
/// edge bars are ink that no text produces: runs far longer than a stroke.
/// Erasing them lets XY-cut see the gutters they cross. Thresholds scale with
/// the median vertical ink run (text strokes, on most pages), with floors
/// proportional to the page size.
const rule_vertical_multiple = 6;
const rule_horizontal_multiple = 12;

/// Vertical ink runs, scanned a row at a time (row-major, so the mask is
/// read in order) with each column's current run length in `lengths`
/// (width entries, zeroed here). `found(context, x, end, length)` is called
/// once per run, for column x ending above row `end`.
fn verticalRuns(ink: []const bool, width: u32, height: u32, lengths: []u32, context: anytype, comptime found: fn (@TypeOf(context), usize, usize, u32) Allocator.Error!void) Allocator.Error!void {
	@memset(lengths, 0);
	for (0..height) |y| {
		for (ink[y * width ..][0..width], lengths, 0..) |c, *l, x| {
			if (c) {
				l.* += 1;
			} else if (l.* > 0) {
				try found(context, x, y, l.*);
				l.* = 0;
			}
		}
	}
	for (lengths, 0..) |l, x| {
		if (l > 0) try found(context, x, height, l);
	}
}

fn removeRules(allocator: Allocator, ink: []bool, width: u32, height: u32) Allocator.Error!void {
	var runs: std.ArrayList(u32) = .empty;
	defer runs.deinit(allocator);
	const lengths = try allocator.alloc(u32, width);
	defer allocator.free(lengths);
	const Collect = struct {
		allocator: Allocator,
		runs: *std.ArrayList(u32),
		fn found(self: @This(), _: usize, _: usize, length: u32) Allocator.Error!void {
			try self.runs.append(self.allocator, length);
		}
	};
	try verticalRuns(ink, width, height, lengths, Collect{ .allocator = allocator, .runs = &runs }, Collect.found);
	if (runs.items.len == 0) return;
	std.mem.sort(u32, runs.items, {}, std.sort.asc(u32));
	const stroke = @max(1, runs.items[runs.items.len / 2]);
	// Page-proportional floors keep halftone dots, which drag the median down,
	// from shrinking the thresholds below real strokes.
	const long_vertical = @max(stroke * rule_vertical_multiple, height / 12);
	const long_horizontal = @max(stroke * rule_horizontal_multiple, width / 6);
	// Mark both directions before erasing, so a rule's crossing is not split.
	const doomed = try allocator.alloc(bool, ink.len);
	defer allocator.free(doomed);
	@memset(doomed, false);
	const Mark = struct {
		doomed: []bool,
		width: usize,
		long: u32,
		fn found(self: @This(), x: usize, end: usize, length: u32) Allocator.Error!void {
			if (length <= self.long) return;
			for (end - length..end) |yy| self.doomed[yy * self.width + x] = true;
		}
	};
	try verticalRuns(ink, width, height, lengths, Mark{ .doomed = doomed, .width = width, .long = long_vertical }, Mark.found);
	for (0..height) |y| {
		const row = ink[y * width ..][0..width];
		var x: usize = 0;
		while (x < width) {
			while (x < width and !row[x]) x += 1;
			const start = x;
			while (x < width and row[x]) x += 1;
			if (x - start > long_horizontal) @memset(doomed[y * width + start ..][0 .. x - start], true);
		}
	}
	for (ink, doomed) |*i, d| {
		if (d) i.* = false;
	}
}

/// Components this many times taller than a text line, or this many times
/// wider, are pictures, frames or connected line art. (The median component is
/// no measure of a character: an engraving's hatching is thousands of strokes.)
const max_component_line_multiple = 4;
const max_component_width_line_multiple = 18;

fn findRoot(parent: []u32, label: u32) u32 {
	var root = label;
	while (parent[root] != root) root = parent[root];
	var l = label;
	while (parent[l] != root) {
		const next = parent[l];
		parent[l] = root;
		l = next;
	}
	return root;
}

/// 8-connected ink components by two-pass union-find labeling: one root
/// label per ink pixel (0 = paper), labels below `count`. Caller frees labels.
const Components = struct {
	labels: []u32,
	count: usize,
};

fn labelComponents(allocator: Allocator, ink: []const bool, width: u32, height: u32) Allocator.Error!Components {
	const labels = try allocator.alloc(u32, ink.len);
	errdefer allocator.free(labels);
	var parent: std.ArrayList(u32) = .empty;
	defer parent.deinit(allocator);
	try parent.append(allocator, 0); // label 0 is background
	for (0..height) |y| for (0..width) |x| {
		const i = y * width + x;
		if (!ink[i]) {
			labels[i] = 0;
			continue;
		}
		var label: u32 = 0;
		const neighbors = [_]?usize{
			if (x > 0) i - 1 else null,
			if (y > 0 and x > 0) i - width - 1 else null,
			if (y > 0) i - width else null,
			if (y > 0 and x + 1 < width) i - width + 1 else null,
		};
		for (neighbors) |maybe| {
			const n = maybe orelse continue;
			if (labels[n] == 0) continue;
			const r = findRoot(parent.items, labels[n]);
			if (label == 0) {
				label = r;
			} else if (r != label) {
				const lo = @min(r, label);
				parent.items[@max(r, label)] = lo;
				label = lo;
			}
		}
		if (label == 0) {
			label = @intCast(parent.items.len);
			try parent.append(allocator, label);
		}
		labels[i] = label;
	};
	for (labels) |*l| {
		if (l.* != 0) l.* = findRoot(parent.items, l.*);
	}
	return .{ .labels = labels, .count = parent.items.len };
}

const Bounds = struct { x0: u32, y0: u32, x1: u32, y1: u32, area: u32 };

/// Bounding box and pixel count of every component label.
fn componentBounds(allocator: Allocator, c: Components, width: u32) Allocator.Error![]Bounds {
	const bounds = try allocator.alloc(Bounds, c.count);
	@memset(bounds, .{ .x0 = std.math.maxInt(u32), .y0 = std.math.maxInt(u32), .x1 = 0, .y1 = 0, .area = 0 });
	for (c.labels, 0..) |l, i| {
		if (l == 0) continue;
		const b = &bounds[l];
		const x: u32 = @intCast(i % width);
		const y: u32 = @intCast(i / width);
		b.x0 = @min(b.x0, x);
		b.y0 = @min(b.y0, y);
		b.x1 = @max(b.x1, x + 1);
		b.y1 = @max(b.y1, y + 1);
		b.area += 1;
	}
	return bounds;
}

/// A large component is solid (a woodcut initial, an engraving), not a frame
/// around other things, when its own ink covers at least this many tenths of
/// the middle half of its box.
const min_solid_center_tenths = 1;
/// A solid component's contents are erased with it only when it encloses at
/// least this many smaller components (a decorated initial's cut-apart
/// filigree: hundreds; a display capital: a few letters set in its opening)
/// and its box is clear of the page edge by `solid_edge_margin` pixels (scan
/// shadows and borders reach the edge and take in nearby text).
const min_solid_pieces = 20;
const min_enclosed_sides = 3;
const solid_edge_margin = 3;

/// The middle half of a box, in each direction.
fn centerHalf(b: Bounds) Bounds {
	const qw = (b.x1 - b.x0) / 4;
	const qh = (b.y1 - b.y0) / 4;
	return .{ .x0 = b.x0 + qw, .y0 = b.y0 + qh, .x1 = b.x1 - qw, .y1 = b.y1 - qh, .area = (b.x1 - b.x0 - 2 * qw) * (b.y1 - b.y0 - 2 * qh) };
}

fn contains(outer: Bounds, inner: Bounds) bool {
	return outer.x0 <= inner.x0 and inner.x1 <= outer.x1 and outer.y0 <= inner.y0 and inner.y1 <= outer.y1;
}

/// The extent of one component's ink along each row and column of its box,
/// to tell what it encloses from what merely lies inside its box (text in
/// the bay of an L-shaped picture, letters in a capital's opening).
const Hull = struct {
	b: Bounds,
	/// First and one-past-last column of ink on each row of the box: row_x[2r], row_x[2r+1].
	row_x: []u32,
	/// First and one-past-last row of ink on each column of the box: col_y[2c], col_y[2c+1].
	col_y: []u32,

	fn init(allocator: Allocator, labels: []const u32, width: u32, b: Bounds, label: u32) Allocator.Error!Hull {
		const row_x = try allocator.alloc(u32, 2 * (b.y1 - b.y0));
		errdefer allocator.free(row_x);
		const col_y = try allocator.alloc(u32, 2 * (b.x1 - b.x0));
		for (0..row_x.len / 2) |r| row_x[2 * r ..][0..2].* = .{ std.math.maxInt(u32), 0 };
		for (0..col_y.len / 2) |k| col_y[2 * k ..][0..2].* = .{ std.math.maxInt(u32), 0 };
		for (b.y0..b.y1) |y| for (b.x0..b.x1) |x| {
			if (labels[y * width + x] != label) continue;
			const r = 2 * (y - b.y0);
			const k = 2 * (x - b.x0);
			row_x[r] = @min(row_x[r], @as(u32, @intCast(x)));
			row_x[r + 1] = @max(row_x[r + 1], @as(u32, @intCast(x + 1)));
			col_y[k] = @min(col_y[k], @as(u32, @intCast(y)));
			col_y[k + 1] = @max(col_y[k + 1], @as(u32, @intCast(y + 1)));
		};
		return .{ .b = b, .row_x = row_x, .col_y = col_y };
	}

	fn deinit(self: Hull, allocator: Allocator) void {
		allocator.free(self.row_x);
		allocator.free(self.col_y);
	}

	/// Whether the component's ink stands beyond `p` on at least
	/// `min_enclosed_sides` of its four sides, looking along p's middle row
	/// and middle column: the leaves of an ornamental border stand out past
	/// the frame on one side, text in the bay of an L-shaped picture has ink
	/// on two.
	fn encloses(self: Hull, p: Bounds) bool {
		if (!contains(self.b, p)) return false;
		const r = 2 * ((p.y0 + p.y1) / 2 - self.b.y0);
		const k = 2 * ((p.x0 + p.x1) / 2 - self.b.x0);
		const sides = @as(u32, @intFromBool(self.row_x[r] < p.x0)) + @intFromBool(p.x1 < self.row_x[r + 1]) + @intFromBool(self.col_y[k] < p.y0) + @intFromBool(p.y1 < self.col_y[k + 1]);
		return sides >= min_enclosed_sides;
	}
};

/// Erases ink components far larger than a text line: picture frames,
/// engravings whose hatching connects, large solid shapes, which otherwise
/// hide the gutters between pictures and text. The small components a solid
/// one (ink through the middle of its box, unlike a frame) encloses go too:
/// the filigree a decorated initial's outline cuts apart, crumbs of
/// hatching, which would otherwise join the lines beside it.
fn removeLargeComponents(allocator: Allocator, ink: []bool, width: u32, height: u32, line_height: u32) Allocator.Error!void {
	const c = try labelComponents(allocator, ink, width, height);
	defer allocator.free(c.labels);
	const bounds = try componentBounds(allocator, c, width);
	defer allocator.free(bounds);
	const large = struct {
		// Labels merged away by union-find have no pixels and no box.
		fn is(b: Bounds, lh: u32) bool {
			return b.area > 0 and (b.y1 - b.y0 > max_component_line_multiple * lh or b.x1 - b.x0 > max_component_width_line_multiple * lh);
		}
	}.is;
	// Each large component's ink in the middle half of its box.
	const center = try allocator.alloc(u32, c.count);
	defer allocator.free(center);
	@memset(center, 0);
	for (c.labels, 0..) |l, i| {
		if (l == 0 or !large(bounds[l], line_height)) continue;
		const m = centerHalf(bounds[l]);
		const x: u32 = @intCast(i % width);
		const y: u32 = @intCast(i / width);
		if (x >= m.x0 and x < m.x1 and y >= m.y0 and y < m.y1) center[l] += 1;
	}
	var solid: std.ArrayList(Hull) = .empty;
	defer {
		for (solid.items) |h| h.deinit(allocator);
		solid.deinit(allocator);
	}
	for (bounds[1..], center[1..], 1..) |b, n, l| {
		const inside_page = b.x0 >= solid_edge_margin and b.y0 >= solid_edge_margin and b.x1 + solid_edge_margin <= width and b.y1 + solid_edge_margin <= height;
		if (!inside_page or !large(b, line_height) or @as(u64, n) * 10 < @as(u64, min_solid_center_tenths) * centerHalf(b).area) continue;
		const hull = try Hull.init(allocator, c.labels, width, b, @intCast(l));
		var pieces: u32 = 0;
		for (bounds[1..]) |p| {
			if (p.area > 0 and !large(p, line_height) and hull.encloses(p)) pieces += 1;
		}
		if (pieces < min_solid_pieces) {
			hull.deinit(allocator);
			continue;
		}
		solid.append(allocator, hull) catch |err| {
			hull.deinit(allocator);
			return err;
		};
	}
	const erase = try allocator.alloc(bool, c.count);
	defer allocator.free(erase);
	erase[0] = false;
	for (bounds[1..], erase[1..]) |b, *e| {
		// Specks anywhere in its box go too: too small to be letters, they
		// would stretch a line box back over the erased picture.
		e.* = large(b, line_height) or b.area > 0 and for (solid.items) |h| {
			if (h.encloses(b) or (isSpeck(b) and contains(h.b, b))) break true;
		} else false;
	}
	for (ink, c.labels) |*i, l| {
		if (erase[l]) i.* = false;
	}
}


/// A speck: a component at most this many pixels across and `speck_area` in area.
const speck_side = 3;
const speck_area = 6;

fn isSpeck(b: Bounds) bool {
	return b.area > 0 and b.area <= speck_area and b.x1 - b.x0 <= speck_side and b.y1 - b.y0 <= speck_side;
}
/// Specks are counted in `screen_bin`-pixel bins; a speck with `screen_specks`
/// or more specks within `screen_radius` bins of its own (a 36-pixel window,
/// half of it at a screen edge) is part of a screen.
const screen_bin = 4;
const screen_radius = 4;
const screen_specks = 10;

/// Erases dot screens (tints behind letterheads, halftone backgrounds) and
/// salt-and-pepper noise: specks too dense to be the dots and periods of text.
/// Size-free: it runs before the line height is known, since a screen's rows
/// would distort that estimate. Speck counts per bin go into a summed-area
/// table, so each window count is four lookups.
fn removeScreens(allocator: Allocator, ink: []bool, width: u32, height: u32) Allocator.Error!void {
	const c = try labelComponents(allocator, ink, width, height);
	defer allocator.free(c.labels);
	const bounds = try componentBounds(allocator, c, width);
	defer allocator.free(bounds);
	const speck = isSpeck;
	const bw: usize = (width + screen_bin - 1) / screen_bin;
	const bh: usize = (height + screen_bin - 1) / screen_bin;
	// Summed-area table with a zero first row and column: sat[(y+1)*(bw+1)+(x+1)].
	const sat = try allocator.alloc(u32, (bw + 1) * (bh + 1));
	defer allocator.free(sat);
	@memset(sat, 0);
	var any = false;
	for (bounds[1..]) |b| {
		if (!speck(b)) continue;
		any = true;
		sat[(b.y0 / screen_bin + 1) * (bw + 1) + b.x0 / screen_bin + 1] += 1;
	}
	if (!any) return;
	for (1..bh + 1) |y| for (1..bw + 1) |x| {
		const i = y * (bw + 1) + x;
		sat[i] += sat[i - 1] + sat[i - (bw + 1)] - sat[i - (bw + 1) - 1];
	};
	for (ink, c.labels) |*i, l| {
		if (l == 0) continue;
		const b = bounds[l];
		if (!speck(b)) continue;
		const cx: usize = b.x0 / screen_bin;
		const cy: usize = b.y0 / screen_bin;
		const x0 = cx -| screen_radius;
		const y0 = cy -| screen_radius;
		const x1 = @min(cx + screen_radius + 1, bw);
		const y1 = @min(cy + screen_radius + 1, bh);
		const n = sat[y1 * (bw + 1) + x1] + sat[y0 * (bw + 1) + x0] - sat[y0 * (bw + 1) + x1] - sat[y1 * (bw + 1) + x0];
		if (n >= screen_specks) i.* = false;
	}
}

/// A copy of `page` with the specks `removeScreens` erases (dot screens,
/// salt-and-pepper noise) painted with the brightest gray within two pixels,
/// the paper around them, so line crops read clean. Caller frees.
pub fn despeckle(allocator: Allocator, page: Gray) Allocator.Error!Gray {
	const out = try Gray.init(allocator, page.width, page.height);
	errdefer out.deinit(allocator);
	@memcpy(out.pixels, page.pixels);
	if (page.pixels.len == 0 or std.mem.max(u8, page.pixels) - std.mem.min(u8, page.pixels) < min_contrast) return out;
	const ink = try inkMask(allocator, page);
	defer allocator.free(ink);
	const kept = try allocator.dupe(bool, ink);
	defer allocator.free(kept);
	try removeScreens(allocator, kept, page.width, page.height);
	const w: usize = page.width;
	const h: usize = page.height;
	for (ink, kept, 0..) |was, still, i| {
		if (!was or still) continue;
		const x = i % w;
		const y = i / w;
		var paper: u8 = 0;
		for ((y -| 2)..@min(y + 3, h)) |yy| for ((x -| 2)..@min(x + 3, w)) |xx| {
			paper = @max(paper, page.pixels[yy * w + xx]);
		};
		out.pixels[i] = paper;
	}
	return out;
}

/// Minimum gray-level spread for a page to contain any ink at all.
pub const min_contrast = 48;

const Region = struct { x0: u32, y0: u32, x1: u32, y1: u32 };

/// Ink pixels in a run of mask cells, 32 at a time.
fn countInk(cells: []const bool) u32 {
	const lanes = 32;
	const bytes: []const u8 = @ptrCast(cells);
	var n: u32 = 0;
	var i: usize = 0;
	while (i + lanes <= bytes.len) : (i += lanes) {
		const v: @Vector(lanes, u8) = bytes[i..][0..lanes].*;
		n += @reduce(.Add, @as(@Vector(lanes, u16), v));
	}
	for (bytes[i..]) |b| n += b;
	return n;
}

const Analyzer = struct {
	allocator: Allocator,
	width: u32,
	ink: []const bool,
	/// Column prefix sums: [y * width + x] is the ink in column x above row y
	/// (height + 1 rows). XY-cut counts every column of every region, and
	/// headingSplit again at every gap between lines, so a column count is two
	/// lookups instead of a walk down the mask a page width per pixel.
	column_sums: []const u32 = &.{},
	line_height: u32,
	/// Typical blank width between words on the page (0 when too few lines
	/// to tell); a fixed-pitch word space is about a line height.
	word_space: u32 = 0,
	lines: std.ArrayList(Box) = .empty,

	/// Narrowest column gutter: a line height (about three proportional word
	/// spaces), or 1.7 measured word spaces when wider (2.5 split typewritten
	/// lines best but hid real gutters on justified book pages, BHL). Short
	/// gutters need `short_gutter_word_space_tenths` (gutterQualifies).
	fn columnGap(self: *const Analyzer) u32 {
		return @max(self.line_height, self.word_space * gutter_word_space_tenths / 10);
	}

	/// Narrowest gutter of tightly set columns: a word space, or half a line
	/// height when no word space was measured. Narrower than `columnGap`, it
	/// must run down `narrow_gutter_lines` (gutterQualifies). A third of a line
	/// height also let through word spaces that happen to line up over a few
	/// lines above pictures standing side by side (NOD j034).
	fn narrowColumnGap(self: *const Analyzer) u32 {
		return @max(@max(self.word_space, self.line_height / 2), 1);
	}

	/// Line heights of rows a gutter narrower than `columnGap` needs text on
	/// both sides of: word spaces of proportional text line up over a few
	/// lines by chance, never over a dozen (a three-column gothic index sets
	/// its columns 1.3 word spaces apart, SETAF Bible index).
	const narrow_gutter_lines = 12;
	/// Line heights of text column a narrow gutter needs on each side
	/// (columnBeside): the index's columns are 15, while a table of figures
	/// sets its columns as tightly 8 apart (UNLV doe3 6294_166), read across.
	const narrow_column_lines = 12;

	/// Widest narrow gutter of `r` whose columns each hold at most a line
	/// height of ink: overhanging letters and line-end hyphens reach into the
	/// narrow gutters of tightly set columns from a few lines (SETAF index,
	/// 15 to 41 pixels a column over a 3,900-row block), while a pixel column
	/// through text crosses letters on many lines. Only runs narrower than
	/// `columnGap`, which qualify as narrow gutters do (gutterQualifies); wider
	/// gaps keep the stricter emptiness of widestGap.
	fn narrowGutter(self: *const Analyzer, r: Region) ?Gap {
		const allowance = self.narrowAllowance(r);
		const min_width = self.narrowColumnGap();
		var best: ?Gap = null;
		var x = r.x0;
		while (x < r.x1) {
			if (self.columnCount(r, x) > allowance) {
				x += 1;
				continue;
			}
			const s = x;
			while (x < r.x1 and self.columnCount(r, x) <= allowance) x += 1;
			if (s == r.x0 or x == r.x1 or x - s < min_width or x - s >= self.columnGap()) continue;
			if (best != null and x - s <= best.?.end - best.?.start) continue;
			if (self.gutterQualifies(r, s, x)) best = .{ .start = s, .end = x };
		}
		return best;
	}

	/// A column beside the narrow gutter start..end of `r` (left of it, or
	/// right) is a text column (narrow_column_lines wide), or one reaching the
	/// block's edge that is a text column of `min_column_lines`, or narrower
	/// but with its ink between the text rows across the gap (inkBetweenRows):
	/// a strip of page edges or a rule (vd-sbb branchri 22), not line numbers
	/// on the rows of their lines (UNLV doe3 1788_229). Not a table's column
	/// of figures, nor a picture's stripes between other narrow gaps (NOD
	/// j013).
	fn narrowGutterSide(self: *const Analyzer, r: Region, start: u32, end: u32, left: bool) bool {
		const side = self.columnBeside(r, start, end, left);
		if (side.width >= self.line_height * narrow_column_lines) return true;
		if (!side.edge) return false;
		if (side.width >= self.line_height * min_column_lines) return true;
		return if (left) self.inkBetweenRows(r, r.x0, start, end, r.x1) else self.inkBetweenRows(r, end, r.x1, r.x0, start);
	}

	/// Whether the ink in columns side_x0..side_x1 of `r` falls on rows blank
	/// in far_x0..far_x1 at least half as often as rows do at large: ink
	/// running down between the far side's text lines, as page edges and
	/// rules do, rather than on their rows, as words do.
	fn inkBetweenRows(self: *const Analyzer, r: Region, side_x0: u32, side_x1: u32, far_x0: u32, far_x1: u32) bool {
		const w: usize = self.width;
		var side_rows: u64 = 0;
		var side_off: u64 = 0;
		var far_blank: u64 = 0;
		for (r.y0..r.y1) |y| {
			const row = self.ink[y * w ..];
			const far = countInk(row[far_x0..far_x1]) > 0;
			const ink = countInk(row[side_x0..side_x1]) > 0;
			far_blank += @intFromBool(!far);
			side_rows += @intFromBool(ink);
			side_off += @intFromBool(ink and !far);
		}
		if (side_rows == 0 or far_blank == 0) return false;
		return side_off * 2 * (r.y1 - r.y0) >= far_blank * side_rows;
	}

	/// A column beside a gap (columnBeside): its width, and whether it reaches
	/// the region's edge rather than another gap.
	const Beside = struct { width: u32, edge: bool };

	/// Ink a column of a narrow gutter may hold: a line height (narrowGutter).
	fn narrowAllowance(self: *const Analyzer, r: Region) u32 {
		return @max(dustCount(r.y1 - r.y0), self.line_height);
	}

	/// Width of the column of `r` beside the gap start..end (left of it, or
	/// right): to the nearest other gap between columns (empty columns, as
	/// widestGap counts them, a third of a line height wide: a table sets its
	/// columns of figures closer than a word space, UNLV doe3 6294_166), else
	/// to the region's edge. Columns within narrowAllowance next to the gap
	/// belong to it (a strictly empty gap ends where overhangs begin), and so
	/// does an inked band no wider than maxRuleWidth followed by empty columns
	/// a third of a line height wide, as widestGap bridges rules (marks just
	/// past the gutter before indented text, BHL Conchologia 0236); further
	/// in, the sparse ink of indents and short lines is the column's.
	fn columnBeside(self: *const Analyzer, r: Region, gap_start: u32, gap_end: u32, left: bool) Beside {
		const allowance = self.narrowAllowance(r);
		const min_width = @max(self.line_height / 3, 1);
		var start = gap_start;
		while (true) {
			while (start > r.x0 and self.columnCount(r, start - 1) <= allowance) start -= 1;
			// The band ends at its last inked column within maxRuleWidth.
			var band = start;
			var j = start;
			while (j > r.x0 and start - j < self.maxRuleWidth()) {
				j -= 1;
				if (!self.isGapLine(r, true, j)) band = j;
			}
			var empty = band;
			while (empty > r.x0 and band - empty < min_width and self.isGapLine(r, true, empty - 1)) empty -= 1;
			if (band == start or band - empty < min_width) break;
			start = empty;
		}
		var end = gap_end;
		while (true) {
			while (end < r.x1 and self.columnCount(r, end) <= allowance) end += 1;
			var band = end;
			var j = end;
			while (j < r.x1 and j - end < self.maxRuleWidth()) : (j += 1) {
				if (!self.isGapLine(r, true, j)) band = j + 1;
			}
			var empty = band;
			while (empty < r.x1 and empty - band < min_width and self.isGapLine(r, true, empty)) empty += 1;
			if (band == end or empty - band < min_width) break;
			end = empty;
		}
		var run: u32 = 0;
		if (left) {
			var x = start;
			while (x > r.x0) {
				x -= 1;
				run = if (self.isGapLine(r, true, x)) run + 1 else 0;
				if (run >= min_width) return .{ .width = start - (x + run), .edge = false };
			}
			return .{ .width = start - r.x0, .edge = true };
		}
		var x = end;
		while (x < r.x1) : (x += 1) {
			run = if (self.isGapLine(r, true, x)) run + 1 else 0;
			if (run >= min_width) return .{ .width = x + 1 - run - end, .edge = false };
		}
		return .{ .width = r.x1 - end, .edge = true };
	}

	/// Word spaces a gutter must exceed, in tenths.
	const gutter_word_space_tenths = 17;
	/// A gutter flanked by fewer than `long_gutter_lines` lines must exceed
	/// this many tenths of a word space: a fixed-pitch double space is about
	/// 1.9, and chance alignments of them span only a few lines, while a real
	/// column gutter runs down many.
	const short_gutter_word_space_tenths = 20;
	const long_gutter_lines = 6;
	/// Fewest word spaces measured before `word_space` is trusted.
	const min_word_spaces = 20;

	/// Typical word space: blank runs between ink columns inside text-line
	/// bands of `r` are gaps between letters (most of them) and between words;
	/// the median of the runs wider than twice the median of all is the word
	/// space. 0 with fewer than `min_word_spaces` such runs, or when they are
	/// wider than 1.5 line heights (gutters, not words).
	fn measureWordSpace(self: *const Analyzer, r: Region) Allocator.Error!u32 {
		var runs: std.ArrayList(u32) = .empty;
		defer runs.deinit(self.allocator);
		const w: usize = self.width;
		var y = r.y0;
		while (y < r.y1) {
			while (y < r.y1 and self.rowCount(r, y) < minCount(r.x1 - r.x0)) y += 1;
			const start = y;
			while (y < r.y1 and self.rowCount(r, y) >= minCount(r.x1 - r.x0)) y += 1;
			const tall = y - start;
			if (tall * 3 < self.line_height or tall * 2 > self.line_height * 5) continue;
			var gap_start: ?u32 = null;
			var seen_ink = false;
			for (r.x0..r.x1) |x| {
				const any = self.column_sums[@as(usize, y) * w + x] != self.column_sums[@as(usize, start) * w + x];
				if (any) {
					if (gap_start) |g| {
						if (seen_ink) try runs.append(self.allocator, @as(u32, @intCast(x)) - g);
					}
					gap_start = null;
					seen_ink = true;
				} else if (gap_start == null) gap_start = @intCast(x);
			}
		}
		if (runs.items.len == 0) return 0;
		std.mem.sort(u32, runs.items, {}, std.sort.asc(u32));
		const median = runs.items[runs.items.len / 2];
		var first: usize = 0;
		while (first < runs.items.len and runs.items[first] <= 2 * median) first += 1;
		const words = runs.items[first..];
		if (words.len < min_word_spaces) return 0;
		const space = words[words.len / 2];
		return if (space * 2 > self.line_height * 3) 0 else space;
	}

	fn isInk(self: *const Analyzer, x: usize, y: usize) bool {
		return self.ink[y * self.width + x];
	}

	/// A row or column counts as text when it holds at least this many ink pixels,
	/// so isolated dust does not create lines or bridge gaps.
	/// Whether the ink in columns [x0, x1) of `r` spans most of its height, as
	/// a column rule does and a punctuation mark in one line does not.
	fn runsDown(self: *const Analyzer, r: Region, x0: u32, x1: u32) bool {
		var first: ?usize = null;
		var last: usize = 0;
		for (r.y0..r.y1) |y| for (x0..x1) |x| {
			if (!self.isInk(x, y)) continue;
			if (first == null) first = y;
			last = y;
			break;
		};
		const top = first orelse return false;
		return (last + 1 - top) * 10 >= @as(usize, r.y1 - r.y0) * 6;
	}

	/// Whether columns [x0, x1) of `r` hold less ink than a letter would: at
	/// most a line height of pixels in all.
	fn isSpeck(self: *const Analyzer, r: Region, x0: u32, x1: u32) bool {
		var ink: u32 = 0;
		for (x0..x1) |x| ink += self.columnCount(r, @intCast(x));
		return ink <= self.line_height;
	}

	/// Bands of text rows in `r` separated by empty rows, counting no further
	/// than `limit`.
	fn textBands(self: *const Analyzer, r: Region, limit: u32) u32 {
		var bands: u32 = 0;
		var inside = false;
		for (r.y0..r.y1) |y| {
			const text = self.rowCount(r, @intCast(y)) >= minCount(r.x1 - r.x0);
			if (text and !inside) {
				bands += 1;
				if (bands >= limit) return bands;
			}
			inside = text;
		}
		return bands;
	}

	fn isGapLine(self: *const Analyzer, r: Region, vertical: bool, i: u32) bool {
		return if (vertical) self.columnCount(r, i) <= dustCount(r.y1 - r.y0) else self.rowCount(r, i) < minCount(r.x1 - r.x0);
	}

	/// Widest inked band inside a gap that is taken for a rule, not text.
	fn maxRuleWidth(self: *const Analyzer) u32 {
		return @max(2, self.line_height / 2);
	}

	/// Ink pixels a column may hold and still count as empty in a gap: a speck
	/// of dust anywhere down a page-high gutter must not hide it.
	fn dustCount(span: u32) u32 {
		return @max(2, span / 100);
	}

	fn minCount(span: u32) u32 {
		return @max(2, span / 500);
	}

	fn rowCount(self: *const Analyzer, r: Region, y: u32) u32 {
		return countInk(self.ink[@as(usize, y) * self.width ..][r.x0..r.x1]);
	}

	fn columnCount(self: *const Analyzer, r: Region, x: u32) u32 {
		const w: usize = self.width;
		return self.column_sums[@as(usize, r.y1) * w + x] - self.column_sums[@as(usize, r.y0) * w + x];
	}

	/// Fills `sums` ((height + 1) * width) with the mask's column prefix sums,
	/// a row at a time (call again after the mask changes).
	fn sumColumns(self: *Analyzer, sums: []u32) void {
		const w: usize = self.width;
		@memset(sums[0..w], 0);
		var y: usize = 0;
		while ((y + 1) * w < sums.len) : (y += 1) {
			for (sums[(y + 1) * w ..][0..w], sums[y * w ..][0..w], self.ink[y * w ..][0..w]) |*below, above, c| below.* = above + @intFromBool(c);
		}
		self.column_sums = sums;
	}

	/// Shrink a region to the rows and columns that carry text.
	fn trim(self: *const Analyzer, r: Region) ?Region {
		var t = r;
		while (t.y0 < t.y1 and self.rowCount(t, t.y0) < minCount(t.x1 - t.x0)) t.y0 += 1;
		while (t.y1 > t.y0 and self.rowCount(t, t.y1 - 1) < minCount(t.x1 - t.x0)) t.y1 -= 1;
		if (t.y0 >= t.y1) return null;
		while (t.x0 < t.x1 and self.columnCount(t, t.x0) < 1) t.x0 += 1;
		while (t.x1 > t.x0 and self.columnCount(t, t.x1 - 1) < 1) t.x1 -= 1;
		if (t.x0 >= t.x1) return null;
		return t;
	}

	const Gap = struct { start: u32, end: u32 };

	/// Widest interior run of empty columns (vertical) or rows (horizontal).
	/// Vertical runs narrower than `min_vertical` are ignored, and so are runs
	/// narrower than `wide_gutter_lines` without text on both sides over more
	/// than one line (`gutterQualifies`).
	fn widestGap(self: *const Analyzer, r: Region, vertical: bool, min_vertical: u32) ?Gap {
		var best: ?Gap = null;
		var run_start: ?u32 = null;
		// Three text bands, or a block taller than any one line of large type
		// (columns set at different pitches leave few rows blank across).
		const bridge_rules = vertical and (self.textBands(r, 3) >= 3 or r.y1 - r.y0 > bridge_min_lines * self.line_height);
		const lo = if (vertical) r.x0 else r.y0;
		const hi = if (vertical) r.x1 else r.y1;
		var i = lo;
		while (i < hi) : (i += 1) {
			const empty = self.isGapLine(r, vertical, i);
			if (empty) {
				if (run_start == null) run_start = i;
			} else if (run_start) |s| {
				// A faint or broken column rule that rule removal left (BHL
				// Conchologia): an inked band no wider than maxRuleWidth (half a line
				// height; the blurred rule there is 12 pixels in the mask) with
				// empty runs of at least a third of a line height on both
				// sides belongs to the gap, in a region of three or more text
				// lines (one line of large type would bridge stroke to stroke).
				// Rule removal can leave the rule as fragments in scattered
				// columns (empty columns between), so it ends at the last inked
				// column within maxRuleWidth. A speck of dust there, too small
				// for a letter, is bridged the same way, and so is a band too
				// thin for any print mark: what binarization keeps of a faint
				// rule over only part of the block (Conchologia 0547).
				const side = self.line_height / 3;
				if (bridge_rules and i - s >= side) {
					var end = i + 1;
					var j = i + 1;
					while (j < hi and j - i <= self.maxRuleWidth()) : (j += 1) {
						if (!self.isGapLine(r, true, j)) end = j + 1;
					}
					var k = end;
					while (k < hi and k - end < side and self.isGapLine(r, true, k)) k += 1;
					const thin = end - i <= max_rule_fragment_width;
					if (k - end >= side and (thin or self.runsDown(r, i, end) or self.isSpeck(r, i, end))) {
						i = end;
						continue;
					}
				}
				const wider = best == null or i - s > best.?.end - best.?.start;
				const qualifies = !vertical or (i - s >= min_vertical and self.gutterQualifies(r, s, i));
				if (s > lo and wider and qualifies) best = .{ .start = s, .end = i };
				run_start = null;
			}
		}
		return best;
	}

	/// Inked bands in a gutter at most this many pixels wide are rule
	/// fragments, not print (widestGap).
	const max_rule_fragment_width = 3;

	/// Rules are bridged in blocks taller than this many line heights even
	/// when they show fewer than three text bands (widestGap); headlines run
	/// up to max_line_multiple.
	const bridge_min_lines = 2 * max_line_multiple;

	/// A gap this many line heights wide is never a word space, so it is a
	/// gutter (or empty space inside a picture) without further evidence.
	const wide_gutter_lines = 3;

	/// A column gutter has text beside it on both sides over several lines. A
	/// word space wider than a line height (justified text) can also run
	/// through a short block when the lines below it end before it, as a
	/// paragraph's last line does, but text flanks it on one line only. A gap
	/// `wide_gutter_lines` wide needs no such support (never a word space;
	/// also empty space inside a picture). A supported gap with a side
	/// of a word's width but narrower than `min_column_lines` is a table's (a numbered list set as
	/// names and marriages): its rows are read across. A region one line tall
	/// is cut only at gaps of `line_gap_lines` line heights: left stays before
	/// right, so reading order is kept (and pictures fall apart into dense
	/// pieces), but fixed-pitch double spaces must not split a line apart.
	fn gutterQualifies(self: *const Analyzer, r: Region, start: u32, end: u32) bool {
		if ((r.y1 - r.y0) * 2 <= self.line_height * 3) return end - start >= line_gap_lines * self.line_height;
		const wide = end - start >= wide_gutter_lines * self.line_height;
		const flanked = self.flankedRows(r, start, end) * 2;
		if (end - start < self.columnGap()) return flanked >= self.line_height * narrow_gutter_lines * 2 and
			self.narrowGutterSide(r, start, end, true) and
			self.narrowGutterSide(r, start, end, false);
		if (flanked <= self.line_height * 3) return wide;
		if (flanked < self.line_height * long_gutter_lines * 2 and (end - start) * 10 < self.word_space * short_gutter_word_space_tenths) return false;
		const table = (self.tableSide(start - r.x0) and !self.pageEdgeStrip(r, r.x0, start, end, r.x1)) or
			(self.tableSide(r.x1 - end) and !self.pageEdgeStrip(r, end, r.x1, r.x0, start));
		// A side under a line height is a rule or bar beside the gap, not words.
		const bar = start - r.x0 < self.line_height or r.x1 - end < self.line_height;
		if (flanked <= self.line_height * 5 and !bar) return wide and !table;
		return !table;
	}

	/// Whether columns side_x0..side_x1 of `r`, as narrow as a table's column
	/// beside a wide gap, are a strip of stacked page edges: ink on nearly
	/// every row (strip_row_coverage_tenths / 10), as edges running the page's
	/// height have and a column of words or figures, inked on its text rows
	/// only, has not (BHL Birds 0334: about half), and falling between the
	/// text rows across the gap (inkBetweenRows). OCR17 Pradon 0038: 99%.
	fn pageEdgeStrip(self: *const Analyzer, r: Region, side_x0: u32, side_x1: u32, far_x0: u32, far_x1: u32) bool {
		var inked: u64 = 0;
		for (r.y0..r.y1) |y| inked += @intFromBool(countInk(self.ink[y * @as(usize, self.width) ..][side_x0..side_x1]) > 0);
		if (inked * 10 < @as(u64, r.y1 - r.y0) * strip_row_coverage_tenths) return false;
		return self.inkBetweenRows(r, side_x0, side_x1, far_x0, far_x1);
	}

	const strip_row_coverage_tenths = 9;

	/// Text-column sides narrower than this many line heights make a table.
	const min_column_lines = 6;

	/// A side wide enough for a word but narrower than a text column. Sides
	/// under a line height (a column rule, a bar) hold no words.
	fn tableSide(self: *const Analyzer, width: u32) bool {
		return width >= self.line_height and width < self.line_height * min_column_lines;
	}

	/// A single line splits only at a gap this many line heights wide.
	const line_gap_lines = 2;

	/// Rows on which text flanks the gap on both sides. Over one line the gap
	/// is a word space unless wide; over two lines too, since fixed-pitch word
	/// spaces line up on two lines often (UNLV typewritten letters) and on
	/// three far less.
	fn flankedRows(self: *const Analyzer, r: Region, start: u32, end: u32) u32 {
		var rows: u32 = 0;
		for (r.y0..r.y1) |y| {
			const left = for (r.x0..start) |x| {
				if (self.isInk(x, y)) break true;
			} else false;
			if (!left) continue;
			const right = for (end..r.x1) |x| {
				if (self.isInk(x, y)) break true;
			} else false;
			rows += @intFromBool(right);
		}
		return rows;
	}

	/// Recursive XY-cut: split at the widest whitespace gap (columns before
	/// blocks when both qualify, relative to their thresholds), otherwise emit
	/// the region's line bands.
	fn cut(self: *Analyzer, region: Region) Allocator.Error!void {
		const r = self.trim(region) orelse return;
		const column_gap = self.columnGap();
		const block_gap = self.line_height * 3 / 2;
		const v = self.widestGap(r, true, self.narrowColumnGap()) orelse self.narrowGutter(r);
		const h = self.widestGap(r, false, 0);
		// A narrow gutter (gutterQualifies) counts as one of `column_gap`.
		const v_score: f32 = if (v) |g| @max(1, @as(f32, @floatFromInt(g.end - g.start)) / @as(f32, @floatFromInt(column_gap))) else 0;
		const h_score: f32 = if (h) |g| @as(f32, @floatFromInt(g.end - g.start)) / @as(f32, @floatFromInt(block_gap)) else 0;
		if (v_score >= 1 and v_score >= h_score) {
			const g = v.?;
			if (h) |hg| if (self.headOverGutter(r, hg, g)) {
				try self.cut(.{ .x0 = r.x0, .y0 = r.y0, .x1 = r.x1, .y1 = hg.start });
				try self.cut(.{ .x0 = r.x0, .y0 = hg.end, .x1 = r.x1, .y1 = r.y1 });
				return;
			};
			if (try self.isRowTable(r, g)) return self.emitLines(r);
			try self.cut(.{ .x0 = r.x0, .y0 = r.y0, .x1 = g.start, .y1 = r.y1 });
			try self.cut(.{ .x0 = g.end, .y0 = r.y0, .x1 = r.x1, .y1 = r.y1 });
			return;
		}
		if (h_score >= 1) {
			const g = h.?;
			try self.cut(.{ .x0 = r.x0, .y0 = r.y0, .x1 = r.x1, .y1 = g.start });
			try self.cut(.{ .x0 = r.x0, .y0 = g.end, .x1 = r.x1, .y1 = r.y1 });
			return;
		}
		if (self.headingSplit(r, column_gap)) |g| {
			const above: Region = .{ .x0 = r.x0, .y0 = r.y0, .x1 = r.x1, .y1 = g.start };
			const below: Region = .{ .x0 = r.x0, .y0 = g.end, .x1 = r.x1, .y1 = r.y1 };
			// Columns on both sides whose gutters overlap are one pair of
			// columns whose gutter drifts (residual skew, BHL Conchologia):
			// each column is read down both parts before the next.
			if (self.columnGutter(above, column_gap)) |a| if (self.columnGutter(below, column_gap)) |b| {
				if (a.start < b.end and b.start < a.end) {
					try self.cut(.{ .x0 = r.x0, .y0 = above.y0, .x1 = a.start, .y1 = above.y1 });
					try self.cut(.{ .x0 = r.x0, .y0 = below.y0, .x1 = b.start, .y1 = below.y1 });
					try self.cut(.{ .x0 = a.end, .y0 = above.y0, .x1 = r.x1, .y1 = above.y1 });
					try self.cut(.{ .x0 = b.end, .y0 = below.y0, .x1 = r.x1, .y1 = below.y1 });
					return;
				}
			};
			try self.cut(above);
			try self.cut(below);
			return;
		}
		try self.emitLines(r);
	}

	/// Whether the part of `r` above the row gap `h` is one short centered
	/// line across the column gutter `g`: a running head whose word space
	/// happens to fall on the gutter (BHL Conchologia), which is cut off before
	/// the columns rather than read in halves. Footers below are left alone:
	/// cutting one off can cost the rest its gutter (Conchologia 0627).
	fn headOverGutter(self: *const Analyzer, r: Region, h: Gap, g: Gap) bool {
		const t = self.trim(.{ .x0 = r.x0, .y0 = r.y0, .x1 = r.x1, .y1 = h.start }) orelse return false;
		const one_line = t.y1 - t.y0 <= head_max_lines * self.line_height;
		const short = (t.x1 - t.x0) * 10 < (r.x1 - r.x0) * head_max_width_tenths;
		return one_line and short and t.x0 < g.start and t.x1 > g.end;
	}

	const head_max_lines = 2;
	const head_max_width_tenths = 6;

	/// A blank band between table rows (or paragraphs) is at least this many
	/// tenths of a line height tall; the space between lines of text is less.
	const row_gap_tenths = 7;

	/// Interior runs of rows with no text across `r` at least `row_gap_tenths`
	/// of a line height tall. Caller frees.
	fn rowGaps(self: *const Analyzer, r: Region) Allocator.Error![]Gap {
		var gaps: std.ArrayList(Gap) = .empty;
		errdefer gaps.deinit(self.allocator);
		const min_gap = self.line_height * row_gap_tenths / 10;
		var y = r.y0;
		while (y < r.y1 and self.rowCount(r, y) < minCount(r.x1 - r.x0)) y += 1;
		while (y < r.y1) {
			while (y < r.y1 and self.rowCount(r, y) >= minCount(r.x1 - r.x0)) y += 1;
			const start = y;
			while (y < r.y1 and self.rowCount(r, y) < minCount(r.x1 - r.x0)) y += 1;
			if (y < r.y1 and y - start >= min_gap) try gaps.append(self.allocator, .{ .start = start, .end = y });
		}
		return gaps.toOwnedSlice(self.allocator);
	}

	/// A table with wide cells (UNLV doe3): blank bands between its rows cross
	/// the column gutter, at least `min_table_rows` of them, and most blank
	/// bands on either side of the gutter are such full-width bands. Text
	/// columns break paragraphs at independent heights. A table is read line
	/// by line across all its cells, as its transcriptions and Tesseract do.
	fn isRowTable(self: *const Analyzer, r: Region, g: Gap) Allocator.Error!bool {
		// Cells hold words: a side narrower than that is a rule, bar or frame.
		const min_cell = min_table_cell_lines * self.line_height;
		if (g.start - r.x0 < min_cell or r.x1 - g.end < min_cell) return false;
		const across = try self.rowGaps(r);
		defer self.allocator.free(across);
		if (across.len < min_table_rows) return false;
		// Rows a dozen lines tall on two plain text columns are text blocks
		// whose breaks line up (BHL Conchologia species), not cells. A side
		// with columns of its own (UNLV doe3 5117_023, a gravity survey), or
		// mostly empty across its width (5673_020: a year and a discharge
		// column), is a table with tall rows.
		if (r.y1 - r.y0 > (across.len + 1) * max_table_row_lines * self.line_height) {
			const column_gap = self.columnGap();
			const left: Region = .{ .x0 = r.x0, .y0 = r.y0, .x1 = g.start, .y1 = r.y1 };
			const right: Region = .{ .x0 = g.end, .y0 = r.y0, .x1 = r.x1, .y1 = r.y1 };
			const plain = for ([_]Region{ left, right }) |side| {
				if (self.hasColumns(side, column_gap) or !self.inkedAcross(side)) break false;
			} else true;
			if (plain) return false;
		}
		var level: usize = 0;
		var total: usize = 0;
		for ([_]Region{ .{ .x0 = r.x0, .y0 = r.y0, .x1 = g.start, .y1 = r.y1 }, .{ .x0 = g.end, .y0 = r.y0, .x1 = r.x1, .y1 = r.y1 } }) |side| {
			const t = self.trim(side) orelse continue;
			const gaps = try self.rowGaps(t);
			defer self.allocator.free(gaps);
			total += gaps.len;
			for (gaps) |sg| {
				for (across) |a| {
					if (sg.start < a.end and a.start < sg.end) {
						level += 1;
						break;
					}
				}
			}
		}
		return level * 10 >= total * 7;
	}

	/// Whether ink reaches at least `text_column_ink_tenths` of the slices,
	/// half a line height wide, across `side` (trimmed), as running text does
	/// down a column; letter gaps are narrower than a slice.
	fn inkedAcross(self: *const Analyzer, side: Region) bool {
		const t = self.trim(side) orelse return false;
		const slice = @max(1, self.line_height / 2);
		var slices: u32 = 0;
		var inked: u32 = 0;
		var x = t.x0;
		while (x < t.x1) : (x += slice) {
			slices += 1;
			const end = @min(t.x1, x + slice);
			const any = for (x..end) |col| {
				if (!self.isGapLine(t, true, @intCast(col))) break true;
			} else false;
			inked += @intFromBool(any);
		}
		return inked * 10 >= slices * text_column_ink_tenths;
	}

	const text_column_ink_tenths = 9;
	const min_table_rows = 2;
	/// Table rows average at most this many line heights.
	const max_table_row_lines = 12;
	const min_table_cell_lines = 2;

	/// A wide heading set close above (or below) columns hides their gutter
	/// from the whole-region test, and no row gap is block-sized. Returns the
	/// first interior row gap, top to bottom, that leaves a column-width
	/// gutter on either side, so the columns can still be cut apart.
	fn headingSplit(self: *const Analyzer, r: Region, column_gap: u32) ?Gap {
		// The lowest gap with columns above it (the most column text before
		// a heading or caption across the gutter), else the first with columns
		// below it (a heading above them). Cutting at the first gap with
		// columns on either side, as before, split two-column text a line or
		// two at a time above a spanning heading (BHL Conchologia).
		var lowest_above: ?Gap = null;
		var first_below: ?Gap = null;
		var y = r.y0;
		while (y < r.y1 and self.rowCount(r, y) < minCount(r.x1 - r.x0)) y += 1;
		while (y < r.y1) {
			while (y < r.y1 and self.rowCount(r, y) >= minCount(r.x1 - r.x0)) y += 1;
			const start = y;
			while (y < r.y1 and self.rowCount(r, y) < minCount(r.x1 - r.x0)) y += 1;
			if (y == r.y1) break;
			const gap: Gap = .{ .start = start, .end = y };
			if (self.hasColumns(.{ .x0 = r.x0, .y0 = r.y0, .x1 = r.x1, .y1 = start }, column_gap)) {
				lowest_above = gap;
			} else if (lowest_above == null and first_below == null and self.hasColumns(.{ .x0 = r.x0, .y0 = y, .x1 = r.x1, .y1 = r.y1 }, column_gap)) {
				first_below = gap;
			}
		}
		return lowest_above orelse first_below;
	}

	/// Whether `side` (trimmed) is more than one line and has a column gutter.
	/// One line has no columns to free (and its word spaces pass the gutter
	/// test, which is waived for single lines).
	fn hasColumns(self: *const Analyzer, side: Region, column_gap: u32) bool {
		return self.columnGutter(side, column_gap) != null;
	}

	/// The gutter between `side`'s columns (see hasColumns), in page x.
	fn columnGutter(self: *const Analyzer, side: Region, column_gap: u32) ?Gap {
		const t = self.trim(side) orelse return null;
		if ((t.y1 - t.y0) * 2 <= self.line_height * 3) return null;
		return self.widestGap(t, true, column_gap);
	}

	/// Pictures are not text: a halftone or photo makes one band as tall as the
	/// picture, and solid areas cover far more of their box than print does.
	/// Headlines up to `max_line_multiple` body lines tall still qualify. Nor
	/// is a box under `min_line_width_fifths` of a line height wide: it holds
	/// one narrow glyph at most (i, l, 1, a stop), which read alone is a stroke
	/// (recognize.isStrokeNoise) or a stray mark; hairline page edges broken
	/// into pieces make such boxes (Guillet 1546: a column of them, each read
	/// as "Ill").
	fn looksLikeText(self: *const Analyzer, band: Region) bool {
		if (band.y1 - band.y0 > max_line_multiple * self.line_height) return false;
		if ((band.x1 - band.x0) * 5 < self.line_height * min_line_width_fifths) return false;
		return self.printDensity(band);
	}

	const min_line_width_fifths = 2;

	/// Whether ink covers no more of `band` than print does (max_text_density);
	/// solid areas and photos cover more.
	fn printDensity(self: *const Analyzer, band: Region) bool {
		var ink: u64 = 0;
		for (band.y0..band.y1) |y| ink += self.rowCount(band, @intCast(y));
		const area: u64 = @as(u64, band.y1 - band.y0) * (band.x1 - band.x0);
		return @as(f64, @floatFromInt(ink)) <= max_text_density * @as(f64, @floatFromInt(area));
	}

	const max_line_multiple = 4;
	const max_text_density = 0.55;

	/// Line bands: maximal runs of text rows; bands too short to be text, and
	/// picture-like bands, are dropped.
	fn emitLines(self: *Analyzer, r: Region) Allocator.Error!void {
		const min_band = @max(3, self.line_height * 3 / 10);
		var y = r.y0;
		while (y < r.y1) {
			while (y < r.y1 and self.rowCount(r, y) < minCount(r.x1 - r.x0)) y += 1;
			const start = y;
			while (y < r.y1 and self.rowCount(r, y) >= minCount(r.x1 - r.x0)) y += 1;
			if (y - start < min_band) continue;
			const band = self.trim(.{ .x0 = r.x0, .y0 = start, .x1 = r.x1, .y1 = y }) orelse continue;
			if (self.isDashedRule(band)) continue;
			try self.emitBand(band);
		}
	}

	/// A thin band is a typed or printed dashed rule (- - - or dot-matrix
	/// dashes, UNLV doe3), not text, when the ink runs along its densest row
	/// are long for its height: letters cross a row in strokes, dashes run
	/// along it. Thin means under `dashed_rule_tenths` of a line height.
	fn isDashedRule(self: *const Analyzer, band: Region) bool {
		const height = band.y1 - band.y0;
		if (height * 10 >= self.line_height * dashed_rule_tenths) return false;
		var densest = band.y0;
		for (band.y0..band.y1) |y| {
			if (self.rowCount(band, @intCast(y)) > self.rowCount(band, densest)) densest = @intCast(y);
		}
		var runs: u32 = 0;
		var ink: u32 = 0;
		var inside = false;
		for (band.x0..band.x1) |x| {
			const on = self.isInk(x, densest);
			if (on) ink += 1;
			if (on and !inside) runs += 1;
			inside = on;
		}
		// Mean run at least 1.5 band heights.
		return runs > 0 and ink * 2 >= runs * height * 3;
	}

	const dashed_rule_tenths = 4;

	/// A band from rows of tightly set lines whose ascenders and descenders
	/// touch spans several lines. Its row profile still dips deeply between
	/// lines (only those strokes cross), unlike a picture's even texture, so it
	/// is cut at the lowest row of each deep valley at least half a line inside
	/// that has a line body (dense rows) on both sides; a large heading's
	/// sparse ascender or descender rows have none on one side.
	fn emitBand(self: *Analyzer, band: Region) Allocator.Error!void {
		const height = band.y1 - band.y0;
		if (height * 2 > self.line_height * 3) {
			const counts = try self.allocator.alloc(u32, height);
			defer self.allocator.free(counts);
			for (counts, band.y0..) |*c, y| c.* = self.rowCount(band, @intCast(y));
			const sorted = try self.allocator.dupe(u32, counts);
			defer self.allocator.free(sorted);
			std.mem.sort(u32, sorted, {}, std.sort.asc(u32));
			const valley = @as(f32, @floatFromInt(sorted[sorted.len / 2])) * max_valley_fraction;
			const margin = self.line_height / 2;
			// dense_before[k]: rows above the valley threshold among the first k.
			const dense_before = try self.allocator.alloc(u32, height + 1);
			defer self.allocator.free(dense_before);
			dense_before[0] = 0;
			for (counts, 0..) |c, k| dense_before[k + 1] = dense_before[k] + @intFromBool(@as(f32, @floatFromInt(c)) > valley);
			const min_body = @max(1, self.line_height / 4);
			var top = band.y0;
			var i: u32 = margin;
			while (i + margin < height) {
				if (@as(f32, @floatFromInt(counts[i])) > valley) {
					i += 1;
					continue;
				}
				// The middle of the valley's lowest rows.
				const run_start = i;
				var lowest = counts[i];
				while (i < height and @as(f32, @floatFromInt(counts[i])) <= valley) : (i += 1) lowest = @min(lowest, counts[i]);
				var first = run_start;
				while (counts[first] != lowest) first += 1;
				var last = i - 1;
				while (counts[last] != lowest) last -= 1;
				const cut_at = band.y0 + (first + last + 1) / 2;
				const above = dense_before[cut_at - band.y0] - dense_before[top - band.y0];
				const below = dense_before[height] - dense_before[cut_at - band.y0];
				if (cut_at - top >= margin and above >= min_body and below >= min_body) {
					try self.emitText(.{ .x0 = band.x0, .y0 = top, .x1 = band.x1, .y1 = cut_at });
					top = cut_at;
				}
			}
			if (top != band.y0) return self.emitText(.{ .x0 = band.x0, .y0 = top, .x1 = band.x1, .y1 = band.y1 });
		}
		try self.emitText(band);
	}

	/// Lines twice the usual height whose gap long strokes cross (italic long
	/// s and f, BHL Piscium Querelae) survive the band valleys. With at least
	/// `pitch_min_lines` lines, a box over `pitch_split_tenths` / 10 of the
	/// usual height is cut at its lowest row within its middle half when that
	/// row holds at most half the ink of the densest row on each side and each
	/// side has a dense body (consecutive rows with half its peak) at least half
	/// a line height tall, or a third across a clean valley (lineCut); a cut
	/// through tall capitals leaves only short serif and bar runs on each side,
	/// so a large heading stays whole. The usual height is the box height at
	/// 1/`usual_height_rank` from the shortest, not the median: tall single
	/// lines with ascenders and descenders and the joined pairs themselves
	/// raised the median past the pairs (vd-sbb betrdrzwt 61).
	fn splitTallLines(self: *Analyzer) Allocator.Error!void {
		const lines = &self.lines;
		if (lines.items.len < pitch_min_lines) return;
		const heights = try self.allocator.alloc(u32, lines.items.len);
		defer self.allocator.free(heights);
		for (lines.items, heights) |l, *h| h.* = l.height;
		std.mem.sort(u32, heights, {}, std.sort.asc(u32));
		const usual = heights[heights.len / usual_height_rank];
		var k: usize = 0;
		while (k < lines.items.len) {
			const l = lines.items[k];
			if (l.height * 10 <= usual * pitch_split_tenths) {
				k += 1;
				continue;
			}
			const r: Region = .{ .x0 = l.x, .y0 = l.y, .x1 = l.x + l.width, .y1 = l.y + l.height };
			const best = self.lineCut(r, 1) orelse {
				k += 1;
				continue;
			};
			const upper = self.trim(.{ .x0 = r.x0, .y0 = r.y0, .x1 = r.x1, .y1 = best });
			const lower = self.trim(.{ .x0 = r.x0, .y0 = best, .x1 = r.x1, .y1 = r.y1 });
			if (upper == null or lower == null) {
				k += 1;
				continue;
			}
			const toBox = struct {
				fn f(g: Region) Box {
					return .{ .x = g.x0, .y = g.y0, .width = g.x1 - g.x0, .height = g.y1 - g.y0 };
				}
			}.f;
			lines.items[k] = toBox(upper.?);
			try lines.insert(self.allocator, k + 1, toBox(lower.?));
		}
	}

	/// The row to cut `r` at between two lines: its lowest row within its middle
	/// half, when that row holds at most half the ink of the densest row on each
	/// side and each side has a line's dense body (x-height band) at least half
	/// a line height tall, not the few serif or bar rows a cut through tall
	/// capitals leaves; null when there is no such row. Across a clean valley
	/// (at most 1/`clean_valley_ratio` of that ink) a third of a line height
	/// is enough: in tightly set italic the line-height estimate is near the
	/// pitch and the x-height band under half of it (Corneille 1664, desRoches
	/// 1585 valleys under a twelfth), while a line with marks above it or plate
	/// labels leave a fifth to a half. Across a clean valley the dense body is
	/// also measured against each side's typical heavy row (heavyRows) rather
	/// than its single heaviest; elsewhere the heaviest row keeps pictures'
	/// hatching from being cut into lines (NOD d014, a086, j033).
	/// When the lowest row fails (it can lie in the gap under a short line,
	/// whose own peak is low: vd-sbb durrgeda 51), the next lowest at least
	/// half a line height from every row tried is tested, up to `tries` rows.
	/// emitText tries `max_cut_candidates`, since a band too tall for a line
	/// that is not cut is dropped; splitTallLines tries one, since a box not
	/// cut is still read, and a second choice there split lines with marks
	/// above them (BHL Trudy 0158).
	fn lineCut(self: *const Analyzer, r: Region, tries: usize) ?u32 {
		const height = r.y1 - r.y0;
		const lo = r.y0 + height / 4;
		const hi = r.y1 - height / 4;
		if (hi <= lo) return null;
		const apart = @max(1, self.line_height / 2);
		var tried: [max_cut_candidates]u32 = undefined;
		var n: usize = 0;
		while (n < @min(tries, max_cut_candidates)) {
			var best: ?u32 = null;
			for (lo..hi) |y| {
				const row: u32 = @intCast(y);
				const near = for (tried[0..n]) |t| {
					if ((if (row > t) row - t else t - row) < apart) break true;
				} else false;
				if (near) continue;
				if (best == null or self.rowCount(r, row) < self.rowCount(r, best.?)) best = row;
			}
			const candidate = best orelse return null;
			if (self.cutQualifies(r, candidate)) return candidate;
			tried[n] = candidate;
			n += 1;
		}
		return null;
	}

	const max_cut_candidates = 6;

	/// Whether `r` may be cut at row `best` (lineCut's test).
	fn cutQualifies(self: *const Analyzer, r: Region, best: u32) bool {
		var peak_above: u32 = 0;
		for (r.y0..best) |y| peak_above = @max(peak_above, self.rowCount(r, @intCast(y)));
		var peak_below: u32 = 0;
		for (best..r.y1) |y| peak_below = @max(peak_below, self.rowCount(r, @intCast(y)));
		const valley = self.rowCount(r, best);
		const peak = @min(peak_above, peak_below);
		const clean = valley * clean_valley_ratio <= peak;
		const body = @max(1, if (clean) self.line_height / 3 else self.line_height / 2);
		if (valley * 2 > peak or
			self.denseRows(r, r.y0, best, if (clean) self.heavyRows(r, r.y0, best) else peak_above) < body or
			self.denseRows(r, best, r.y1, if (clean) self.heavyRows(r, best, r.y1) else peak_below) < body) return false;
		return true;
	}

	/// The ink of a typical heavy row of `r` in [y0, y1): the mean of the rows
	/// holding at least the mean. A line's x-height band holds most of its
	/// ink, so this is its typical row, where the single heaviest row (a
	/// baseline of serifs) can be twice as heavy (Racine 1676 0049: 1,626
	/// against 520-1,150), and half the heaviest row broke the band into short
	/// runs. Capitals' serif and bar rows still stand out from their stems.
	/// Used across clean valleys only (lineCut).
	fn heavyRows(self: *const Analyzer, r: Region, y0: u32, y1: u32) u32 {
		var total: u64 = 0;
		for (y0..y1) |y| total += self.rowCount(r, @intCast(y));
		const rows: u64 = y1 - y0;
		if (rows == 0) return 0;
		var heavy: u64 = 0;
		var count: u64 = 0;
		for (y0..y1) |y| {
			const c = self.rowCount(r, @intCast(y));
			if (@as(u64, c) * rows < total) continue;
			heavy += c;
			count += 1;
		}
		return @intCast(heavy / @max(count, 1));
	}

	/// The longest run of consecutive rows of `r` in [y0, y1) holding at least
	/// half of `peak` ink pixels (a line's x-height band; capitals' serif and
	/// bar rows make only short runs).
	fn denseRows(self: *const Analyzer, r: Region, y0: u32, y1: u32, peak: u32) u32 {
		var longest: u32 = 0;
		var run: u32 = 0;
		for (y0..y1) |y| {
			run = if (self.rowCount(r, @intCast(y)) * 2 >= peak) run + 1 else 0;
			longest = @max(longest, run);
		}
		return longest;
	}

	const pitch_min_lines = 4;
	const pitch_split_tenths = 16;
	const usual_height_rank = 3;
	const clean_valley_ratio = 8;

	const max_valley_fraction = 0.3;

	fn emitText(self: *Analyzer, region: Region) Allocator.Error!void {
		const band = self.trim(region) orelse return;
		// Over max_line_multiple lines tall at the density of print: tightly
		// set lines whose gaps strokes cross (dense italic), not a picture.
		// Cut it between two lines and judge each part.
		if (band.y1 - band.y0 > max_line_multiple * self.line_height and self.printDensity(band)) {
			if (self.lineCut(band, max_cut_candidates)) |y| {
				try self.emitText(.{ .x0 = band.x0, .y0 = band.y0, .x1 = band.x1, .y1 = y });
				try self.emitText(.{ .x0 = band.x0, .y0 = y, .x1 = band.x1, .y1 = band.y1 });
				return;
			}
		}
		if (!self.looksLikeText(band)) return;
		try self.lines.append(self.allocator, .{ .x = band.x0, .y = band.y0, .width = band.x1 - band.x0, .height = band.y1 - band.y0 });
	}
};

const line_height_strips = 16;
/// Runs taller than this many first estimates (merged columns, pictures that
/// survived erasing) do not count toward the refined estimate.
const refine_line_multiple = 4;
const min_strip_width = 64;

/// The first line-height estimate ignores runs taller than this fraction of
/// the region: pictures, merged columns.
const first_cap_divisor = 8;
/// No page holds more text lines than this; a plain median of row runs that
/// would make more means the runs are paper grain, not text.
const max_lines_per_region = 250;

/// Line height estimate from text-row runs. With `refine_cap` (after large
/// components are erased): the height-weighted median of runs no taller than
/// it. The first estimate: the plain median, or where that is implausibly small
/// (paper grain on high-resolution scans), the larger of it and the weighted
/// median of runs up to 1/first_cap_divisor of the region. Weighting by height
/// lets the rows text fills outvote many short runs; the region cap keeps
/// pictures out before they are erased. Runs are
/// measured in vertical strips: across the whole page, a picture beside a
/// column fills every row and merges the column's lines into one run, while
/// within strips the picture adds a few long runs and the text many short ones.
fn estimateLineHeight(allocator: Allocator, analyzer: *const Analyzer, page: Region, refine_cap: ?u32) Allocator.Error!u32 {
	var runs: std.ArrayList(u32) = .empty;
	defer runs.deinit(allocator);
	const strip_width = @max(min_strip_width, (page.x1 - page.x0) / line_height_strips);
	var x0 = page.x0;
	while (x0 < page.x1) : (x0 += strip_width) {
		const strip: Region = .{ .x0 = x0, .y0 = page.y0, .x1 = @min(x0 + strip_width, page.x1), .y1 = page.y1 };
		const min_count = Analyzer.minCount(strip.x1 - strip.x0);
		var y = strip.y0;
		while (y < strip.y1) {
			while (y < strip.y1 and analyzer.rowCount(strip, y) < min_count) y += 1;
			const start = y;
			while (y < strip.y1 and analyzer.rowCount(strip, y) >= min_count) y += 1;
			if (y - start >= 3) try runs.append(allocator, y - start);
		}
	}
	if (runs.items.len == 0) return 0;
	std.mem.sort(u32, runs.items, {}, std.sort.asc(u32));
	const median = runs.items[runs.items.len / 2];
	if (refine_cap) |cap| return weightedMedian(runs.items, cap) orelse median;
	// First estimate: the plain median, unless it is implausibly small for the
	// region (more than max_lines_per_region lines), as paper grain on a
	// high-resolution scan makes it. Then the region-capped weighted median,
	// if larger; it can come out too small itself where lines are taller than
	// the cap (a zone a few lines tall), and too large on a mostly-picture
	// page, where the plain median is right.
	if (median * max_lines_per_region >= page.y1 - page.y0) return median;
	const region_cap = @max(3, (page.y1 - page.y0) / first_cap_divisor);
	return @max(median, weightedMedian(runs.items, region_cap) orelse median);
}

/// Median weighted by run height over sorted runs up to `cap`: the height
/// below which half of those rows lie, or null when no run is that short.
/// Hatching and paper grain make many short runs, but text makes most rows.
fn weightedMedian(sorted: []const u32, cap: u32) ?u32 {
	var total: u64 = 0;
	for (sorted) |r| total += if (r <= cap) r else 0;
	if (total == 0) return null;
	var below: u64 = 0;
	for (sorted) |r| {
		if (r > cap) break;
		below += r;
		if (below * 2 >= total) return r;
	}
	unreachable;
}

/// Text-line boxes in reading order: block by block from a recursive XY-cut
/// (columns left to right, blocks top to bottom), lines top to bottom.
pub fn findLines(allocator: Allocator, page: Gray) Allocator.Error![]Box {
	return findLinesThreaded(allocator, page, 1);
}

/// findLines with its ink mask split over `threads` threads (0: one per CPU
/// core); the boxes are the same for any count.
pub fn findLinesThreaded(allocator: Allocator, page: Gray, threads: usize) Allocator.Error![]Box {
	var prepared = (try prepare(allocator, page, threads)) orelse return allocator.alloc(Box, 0);
	defer prepared.deinit(allocator);
	const analyzer = &prepared.analyzer;
	try analyzer.cut(.{ .x0 = 0, .y0 = 0, .x1 = page.width, .y1 = page.height });
	try analyzer.splitTallLines();
	return analyzer.lines.toOwnedSlice(allocator);
}

/// A page's cleaned ink mask and the Analyzer measured on it (line height,
/// word space), ready to cut; owns the mask and column sums.
const Prepared = struct {
	analyzer: Analyzer,
	ink: []bool,
	column_sums: []u32,

	fn deinit(self: *Prepared, allocator: Allocator) void {
		self.analyzer.lines.deinit(allocator);
		allocator.free(self.column_sums);
		allocator.free(self.ink);
	}
};

/// Ink mask with screens, rules and components far larger than a line
/// erased, and the page's line height and word space measured on what is
/// left; null for a page without text (blank, no contrast, no lines).
fn prepare(allocator: Allocator, page: Gray, threads: usize) Allocator.Error!?Prepared {
	if (page.pixels.len == 0) return null;
	if (std.mem.max(u8, page.pixels) - std.mem.min(u8, page.pixels) < min_contrast) return null;
	const ink = try inkMaskThreaded(allocator, page, threads);
	errdefer allocator.free(ink);
	try removeScreens(allocator, ink, page.width, page.height);
	try removeRules(allocator, ink, page.width, page.height);
	const column_sums = try allocator.alloc(u32, ink.len + page.width);
	errdefer allocator.free(column_sums);
	var analyzer: Analyzer = .{ .allocator = allocator, .width = page.width, .ink = ink, .line_height = 0 };
	analyzer.sumColumns(column_sums);
	const whole: Region = .{ .x0 = 0, .y0 = 0, .x1 = page.width, .y1 = page.height };
	// Erase what is far larger than a line, then measure lines again without it.
	const first_estimate = try estimateLineHeight(allocator, &analyzer, whole, null);
	if (first_estimate == 0) {
		allocator.free(column_sums);
		allocator.free(ink);
		return null;
	}
	try removeLargeComponents(allocator, ink, page.width, page.height, first_estimate);
	analyzer.sumColumns(column_sums);
	analyzer.line_height = try estimateLineHeight(allocator, &analyzer, whole, refine_line_multiple * first_estimate);
	if (analyzer.line_height == 0) {
		allocator.free(column_sums);
		allocator.free(ink);
		return null;
	}
	analyzer.word_space = try analyzer.measureWordSpace(whole);
	return .{ .analyzer = analyzer, .ink = ink, .column_sums = column_sums };
}

// ── Tests ───────────────────────────────────────────────────────────

const testing = std.testing;

/// Draw a fake text line: vertical strokes 2 px wide every 6 px, full height.
fn drawLine(page: Gray, box: Box) void {
	for (box.y..box.y + box.height) |y| for (box.x..box.x + box.width) |x| {
		if ((x - box.x) % 6 < 2) page.pixels[y * page.width + x] = 30;
	};
}

/// Solid ink over `box` (a dash, a rule), unlike drawLine's text strokes.
fn fillBox(page: Gray, box: Box) void {
	for (box.y..box.y + box.height) |y| @memset(page.pixels[y * page.width + box.x ..][0..box.width], 30);
}

fn blankPage(allocator: Allocator, width: u32, height: u32) !Gray {
	const page = try Gray.init(allocator, width, height);
	@memset(page.pixels, 235);
	return page;
}

fn expectNear(expected: Box, actual: Box, tolerance: u32) !void {
	const close = struct {
		fn f(a: u32, b: u32, t: u32) bool {
			return (if (a > b) a - b else b - a) <= t;
		}
	}.f;
	if (!close(expected.x, actual.x, tolerance) or !close(expected.y, actual.y, tolerance) or
		!close(expected.width, actual.width, tolerance) or !close(expected.height, actual.height, tolerance))
	{
		std.debug.print("expected {any}, got {any}\n", .{ expected, actual });
		return error.TestExpectedEqual;
	}
}

test "Otsu separates ink from paper" {
	var pixels = [_]u8{ 20, 25, 30, 22, 200, 210, 205, 220, 215, 230 };
	const t = otsuThreshold(.{ .width = 10, .height = 1, .pixels = &pixels });
	try testing.expect(t >= 30 and t < 200);
}

test "single column: lines found top to bottom" {
	const page = try blankPage(testing.allocator, 400, 300);
	defer page.deinit(testing.allocator);
	const truth = [_]Box{
		.{ .x = 20, .y = 20, .width = 300, .height = 24 },
		.{ .x = 20, .y = 60, .width = 340, .height = 24 },
		.{ .x = 20, .y = 100, .width = 200, .height = 24 },
	};
	for (truth) |b| drawLine(page, b);
	const lines = try findLines(testing.allocator, page);
	defer testing.allocator.free(lines);
	try testing.expectEqual(truth.len, lines.len);
	for (truth, lines) |t, l| try expectNear(t, l, 6);
}

test "two columns are read column by column" {
	const page = try blankPage(testing.allocator, 700, 200);
	defer page.deinit(testing.allocator);
	const left = [_]Box{ .{ .x = 20, .y = 20, .width = 280, .height = 20 }, .{ .x = 20, .y = 52, .width = 280, .height = 20 } };
	const right = [_]Box{ .{ .x = 380, .y = 20, .width = 290, .height = 20 }, .{ .x = 380, .y = 52, .width = 250, .height = 20 }, .{ .x = 380, .y = 84, .width = 270, .height = 20 } };
	for (left) |b| drawLine(page, b);
	for (right) |b| drawLine(page, b);
	const lines = try findLines(testing.allocator, page);
	defer testing.allocator.free(lines);
	try testing.expectEqual(@as(usize, 5), lines.len);
	for (left, lines[0..2]) |t, l| try expectNear(t, l, 6);
	for (right, lines[2..5]) |t, l| try expectNear(t, l, 6);
}

/// Draw 16 justified lines of proportional text (words of 3 to 9 strokes,
/// 10-pixel word spaces, 20-pixel line height, 30-pixel pitch) in each column
/// `column_width` wide starting at `column_x`.
fn drawColumns(page: Gray, column_x: []const u32, column_width: u32) void {
	var prng = std.Random.DefaultPrng.init(5);
	const random = prng.random();
	for (column_x) |x0| for (0..16) |i| {
		const y: u32 = @intCast(20 + 30 * i);
		var x = x0;
		while (x < x0 + column_width) {
			const width = @min(6 * random.intRangeAtMost(u32, 3, 9) + 2, x0 + column_width - x);
			drawLine(page, .{ .x = x, .y = y, .width = width, .height = 20 });
			x += width + 10;
		}
	};
}

/// Expect drawColumns' lines, read column by column.
fn expectColumns(lines: []const Box, column_x: []const u32, column_width: u32) !void {
	try testing.expectEqual(@as(usize, 16 * column_x.len), lines.len);
	for (lines, 0..) |l, i| {
		const x0 = column_x[i / 16];
		try testing.expect(l.x + 6 >= x0 and l.x <= x0 + 4);
		try testing.expect(l.x + l.width <= x0 + column_width + 4);
		try testing.expectEqual(@as(u32, @intCast(20 + 30 * (i % 16))), l.y);
	}
}

test "tightly set columns whose gutters are narrower than a line height are read column by column" {
	// A three-column gothic index (SETAF Bible index, pages 838-842): gutters
	// of 1.3 to 1.5 word spaces, under a line height, but blank down sixty
	// lines, where word spaces of proportional text never line up. Read as
	// one column, each line ran across all three.
	const page = try blankPage(testing.allocator, 860, 520);
	defer page.deinit(testing.allocator);
	const column_x = [_]u32{ 20, 294, 568 };
	drawColumns(page, &column_x, 260);
	const lines = try findLines(testing.allocator, page);
	defer testing.allocator.free(lines);
	try expectColumns(lines, &column_x, 260);
}

test "a narrow gutter that a few overhanging letters reach into still separates the columns" {
	// The first gutter of the SETAF index: line-end hyphens and overhanging
	// letters put 15 to 41 pixels of ink in each of its columns, over 1% of
	// the page height, so no column of it was empty.
	const page = try blankPage(testing.allocator, 860, 520);
	defer page.deinit(testing.allocator);
	const column_x = [_]u32{ 20, 294, 568 };
	drawColumns(page, &column_x, 260);
	// A hyphen hanging out of the first column, a letter reaching back out
	// of the second.
	drawLine(page, .{ .x = 282, .y = 110, .width = 8, .height = 20 });
	drawLine(page, .{ .x = 291, .y = 290, .width = 2, .height = 20 });
	const lines = try findLines(testing.allocator, page);
	defer testing.allocator.free(lines);
	try expectColumns(lines, &column_x, 260);
}

test "a few marks beside a narrow gutter, before a column's indented text, do not narrow the column" {
	// BHL Conchologia 0236: a thin band of marks just past the gutter, then
	// empty columns before the second column's text, measured as a column
	// four pixels wide between two gaps. A band as thin as a rule belongs to
	// the gutter, as in widestGap. (Here a heading split happens to rescue the
	// columns, so the gutter itself is checked.)
	const page = try blankPage(testing.allocator, 620, 520);
	defer page.deinit(testing.allocator);
	drawColumns(page, &[_]u32{20}, 280);
	drawColumns(page, &[_]u32{330}, 264);
	for ([_]u32{ 2, 5, 8 }) |row| drawLine(page, .{ .x = 314, .y = 20 + 30 * row, .width = 8, .height = 20 });
	var prepared = (try prepare(testing.allocator, page, 1)).?;
	defer prepared.deinit(testing.allocator);
	const analyzer = &prepared.analyzer;
	const r = analyzer.trim(.{ .x0 = 0, .y0 = 0, .x1 = page.width, .y1 = page.height }).?;
	const gap = analyzer.widestGap(r, true, analyzer.narrowColumnGap()) orelse return error.TestExpectedGutter;
	try testing.expect(gap.start >= 296 and gap.start <= 300 and gap.end == 314);
}

test "a page-edge strip beyond a speckled margin is cut off at the narrow gap before the text" {
	// vd-sbb branchri 22: the stacked edges of the following leaves (0-123),
	// a margin of paper specks (123-445, each column under a line height of
	// ink, so no column empty), then empty columns up to the text. The side
	// reaching the page's edge is the strip and its margin, nine line heights
	// wide, not a table's column of words.
	const page = try blankPage(testing.allocator, 460, 520);
	defer page.deinit(testing.allocator);
	var prng = std.Random.DefaultPrng.init(3);
	const random = prng.random();
	// The leaf edges: short strokes in every column, more ink than a line's.
	var x: u32 = 0;
	while (x < 30) : (x += 2) for (0..10) |_| fillBox(page, .{ .x = x, .y = random.uintLessThan(u32, 510), .width = 2, .height = 8 });
	// The margin: two specks in every pair of columns, under a line's ink.
	while (x < 140) : (x += 2) for (0..2) |_| fillBox(page, .{ .x = x, .y = random.uintLessThan(u32, 512), .width = 2, .height = 6 });
	drawColumns(page, &[_]u32{154}, 280);
	const lines = try findLines(testing.allocator, page);
	defer testing.allocator.free(lines);
	var text_lines: usize = 0;
	for (lines) |l| {
		if (l.x + l.width > 160) {
			try testing.expect(l.x >= 150);
			text_lines += 1;
		}
	}
	try testing.expectEqual(@as(usize, 16), text_lines);
}

test "a page-edge strip a few line heights wide is cut off at a wide gap before the text" {
	// OCR17 Pradon 1697 0038: the stacked edges of the following leaves, about
	// two line heights wide at the page's left edge, then five line heights
	// of paper before the text. The gap is wide, but its left side was taken
	// for a table's column (between one and six line heights), so no column
	// was cut and every line box ran from the strip: half the lines had no
	// box of their own. The strip's ink runs between the text rows.
	const page = try blankPage(testing.allocator, 520, 520);
	defer page.deinit(testing.allocator);
	var prng = std.Random.DefaultPrng.init(5);
	const random = prng.random();
	var x: u32 = 0;
	while (x < 60) : (x += 2) for (0..12) |_| fillBox(page, .{ .x = x, .y = random.uintLessThan(u32, 510), .width = 2, .height = 8 });
	drawColumns(page, &[_]u32{140}, 360);
	const lines = try findLines(testing.allocator, page);
	defer testing.allocator.free(lines);
	var text_lines: usize = 0;
	for (lines) |l| {
		if (l.x + l.width > 160) {
			try testing.expect(l.x >= 135);
			text_lines += 1;
		}
	}
	try testing.expectEqual(@as(usize, 16), text_lines);
}

test "hairline page edges broken into short pieces make no line boxes" {
	// Guillet 1546 (fondue16): the edges of the following leaves, two or
	// three parallel hairlines down the left margin, broken into pieces too
	// short to be erased as rules. Each piece, a quarter of a line height
	// wide, became a line box and read as "Ill" or "ll".
	const page = try blankPage(testing.allocator, 520, 520);
	defer page.deinit(testing.allocator);
	var prng = std.Random.DefaultPrng.init(9);
	const random = prng.random();
	for ([_]u32{ 12, 14, 16 }) |x| {
		var y: u32 = random.uintLessThan(u32, 12);
		while (y < 500) {
			const length = @min(random.intRangeAtMost(u32, 8, 36), 500 - y);
			fillBox(page, .{ .x = x, .y = y, .width = 1, .height = length });
			y += length + random.intRangeAtMost(u32, 3, 12);
		}
	}
	drawColumns(page, &[_]u32{100}, 360);
	// A margin column of two-digit verse numbers stays.
	for ([_]u32{ 4, 9, 14 }) |i| drawLine(page, .{ .x = 496, .y = @intCast(20 + 30 * i), .width = 14, .height = 20 });
	const lines = try findLines(testing.allocator, page);
	defer testing.allocator.free(lines);
	var numbers: usize = 0;
	for (lines) |l| {
		try testing.expect(l.x >= 95);
		if (l.x >= 490) numbers += 1;
	}
	try testing.expectEqual(@as(usize, 16 + 3), lines.len);
	try testing.expectEqual(@as(usize, 3), numbers);
}

test "an index's page-number column beside a wide gap stays with its names" {
	// BHL Birds of Great Britain 0334: names, a wide gap, then a narrow column
	// of volume and page numbers, some on rows the names leave blank (a
	// heading, marks between entries), so its ink falls between the rows
	// almost as often as at large. It has ink on about half the rows, where a
	// strip of page edges has ink on nearly all of them; read as a strip, the
	// numbers were cut off from their names.
	const page = try blankPage(testing.allocator, 460, 520);
	defer page.deinit(testing.allocator);
	for (0..16) |i| {
		const y: u32 = @intCast(20 + 30 * i);
		drawLine(page, .{ .x = 20, .y = y, .width = 280, .height = 20 });
		if (i % 8 < 5) drawLine(page, .{ .x = 380, .y = y, .width = 40, .height = 20 });
		// Marks between entries without numbers (rows 5-7, 13-15).
		if (i == 5 or i == 6 or i == 13 or i == 14) fillBox(page, .{ .x = 390, .y = y + 20, .width = 20, .height = 10 });
	}
	fillBox(page, .{ .x = 380, .y = 4, .width = 40, .height = 12 }); // a heading above the numbers
	const lines = try findLines(testing.allocator, page);
	defer testing.allocator.free(lines);
	var across: usize = 0;
	for (lines) |l| across += @intFromBool(l.x <= 22 and l.x + l.width >= 415);
	// Of the ten rows with numbers, the one under the heading and one past
	// the last marks can form blocks of their own; the rest read across.
	try testing.expect(across >= 8);
}

test "line numbers at the edge, on the text's rows, stay with their lines" {
	// A program listing (UNLV doe3 1788_229): line numbers in a column at the
	// left, a narrow gap, then the code. The numbers are part of the lines,
	// read across with them; a page-edge strip's ink runs between the rows.
	const page = try blankPage(testing.allocator, 400, 520);
	defer page.deinit(testing.allocator);
	for (0..16) |i| drawLine(page, .{ .x = 20, .y = @intCast(20 + 30 * i), .width = 14, .height = 20 });
	drawColumns(page, &[_]u32{48}, 300);
	const lines = try findLines(testing.allocator, page);
	defer testing.allocator.free(lines);
	try testing.expectEqual(@as(usize, 16), lines.len);
	for (lines) |l| try testing.expect(l.x <= 22 and l.width > 300);
}

test "a table of figures set in tight columns is read row by row" {
	// UNLV doe3 6294_166: thirteen columns of figures 20 pixels apart at a
	// line height of 24, eight line heights from gap to gap. Gaps that narrow
	// between columns that narrow are a table's, read across.
	const page = try blankPage(testing.allocator, 1080, 520);
	defer page.deinit(testing.allocator);
	var column_x: [6]u32 = undefined;
	for (&column_x, 0..) |*x, i| x.* = @intCast(20 + 174 * i);
	drawColumns(page, &column_x, 160);
	const lines = try findLines(testing.allocator, page);
	defer testing.allocator.free(lines);
	try testing.expectEqual(@as(usize, 16), lines.len);
	for (lines) |l| try testing.expect(l.width > 1000);
}

test "a table of one-figure columns is read row by row" {
	// Columns narrower than a line height between narrow gaps are a table's
	// (or a picture's stripes, NOD j013), not a rule beside a gutter: only a
	// side that reaches the block's edge is.
	const page = try blankPage(testing.allocator, 620, 520);
	defer page.deinit(testing.allocator);
	for (0..16) |row| for (0..20) |column| {
		drawLine(page, .{ .x = @intCast(20 + 28 * column), .y = @intCast(20 + 30 * row), .width = 14, .height = 20 });
	};
	const lines = try findLines(testing.allocator, page);
	defer testing.allocator.free(lines);
	try testing.expectEqual(@as(usize, 16), lines.len);
	for (lines) |l| try testing.expect(l.width > 500);
}

test "a wide word space above a paragraph's short last line is not a gutter" {
	// Justified text: the full line has a word space wider than a line height,
	// and the short last line ends before it, so the space runs through the
	// whole two-line block. Read as a gutter, it would put "bore the" after
	// "Major." (NOD page h040).
	const page = try blankPage(testing.allocator, 700, 200);
	defer page.deinit(testing.allocator);
	drawLine(page, .{ .x = 20, .y = 20, .width = 280, .height = 20 });
	drawLine(page, .{ .x = 330, .y = 20, .width = 290, .height = 20 });
	drawLine(page, .{ .x = 20, .y = 52, .width = 100, .height = 20 });
	const lines = try findLines(testing.allocator, page);
	defer testing.allocator.free(lines);
	try testing.expectEqual(@as(usize, 2), lines.len);
	try expectNear(.{ .x = 20, .y = 20, .width = 598, .height = 20 }, lines[0], 6);
	try expectNear(.{ .x = 20, .y = 52, .width = 100, .height = 20 }, lines[1], 6);
}

test "fixed-pitch word spaces that line up on three lines are not a column gutter" {
	// Typewritten letters (UNLV bus pages 8500_001, 8737_001): double spaces
	// fall over each other on consecutive lines, a gap wider than a line
	// height with text on both sides. Cut there, lines were read as two
	// columns and their halves reordered. A fixed-pitch word space is about a
	// line height, so a gutter must be wider than a few of them.
	const page = try blankPage(testing.allocator, 700, 260);
	defer page.deinit(testing.allocator);
	const pitch: u32 = 12;
	for (0..6) |i| {
		const y: u32 = @intCast(20 + 32 * i);
		// Words of 5-9 characters, single spaces; lines 0 to 2 also have a
		// double space starting at character 25.
		var col: u32 = @intCast(i % 3);
		while (col < 50) {
			const len: u32 = 5 + @as(u32, @intCast((col * 7 + i * 3) % 5));
			const end = @min(col + len, 50);
			drawLine(page, .{ .x = 20 + col * pitch, .y = y, .width = (end - col) * pitch - 2, .height = 20 });
			col = end + 1;
			if (i < 3 and col < 25 and col + 10 > 25) {
				drawLine(page, .{ .x = 20 + col * pitch, .y = y, .width = (25 - col) * pitch - 2, .height = 20 });
				col = 27;
			}
		}
	}
	const lines = try findLines(testing.allocator, page);
	defer testing.allocator.free(lines);
	try testing.expectEqual(@as(usize, 6), lines.len);
	for (lines, 0..) |l, i| {
		try testing.expectEqual(@as(u32, @intCast(20 + 32 * i)), l.y);
		try testing.expect(l.width > 500);
	}
}

test "a table whose rows are separated by blank bands across every column is read line by line across" {
	// UNLV doe3 page 0206_048: three wide columns (directive, description,
	// requirements), each row's cells starting level, rows separated by a
	// blank band across the whole table. Truth and Tesseract read each text
	// line across all cells; read column by column it scored 33% CER.
	const page = try blankPage(testing.allocator, 900, 520);
	defer page.deinit(testing.allocator);
	const cells_x = [_]u32{ 20, 320, 620 };
	const lines_per_cell = [3][3]u32{ .{ 3, 5, 2 }, .{ 2, 4, 4 }, .{ 2, 3, 1 } };
	var row_y: u32 = 20;
	var expected_lines: usize = 0;
	for (lines_per_cell) |row| {
		var most: u32 = 0;
		for (cells_x, row) |x, n| {
			for (0..n) |k| drawLine(page, .{ .x = x, .y = row_y + 30 * @as(u32, @intCast(k)), .width = 250, .height = 20 });
			most = @max(most, n);
		}
		expected_lines += most;
		row_y += 30 * most + 30;
	}
	const lines = try findLines(testing.allocator, page);
	defer testing.allocator.free(lines);
	try testing.expectEqual(expected_lines, lines.len);
	for (lines[1..], lines[0 .. lines.len - 1]) |b, a| try testing.expect(b.y > a.y);
	try expectNear(.{ .x = 20, .y = 20, .width = 850, .height = 20 }, lines[0], 6);
}

test "two columns between a centered title and a centered footer are read column by column" {
	// BHL Conchologia Iconica pages: a title above and a date line below are
	// both centered over the gutter, so neither the part below the title nor
	// the part above the footer shows it. Read across, both columns were
	// interleaved line by line (52.8% CER).
	const page = try blankPage(testing.allocator, 700, 400);
	defer page.deinit(testing.allocator);
	drawLine(page, .{ .x = 250, .y = 20, .width = 200, .height = 24 });
	for (0..8) |k| {
		const y: u32 = @intCast(70 + 30 * k);
		drawLine(page, .{ .x = 20, .y = y, .width = 300, .height = 20 });
		drawLine(page, .{ .x = 370, .y = y, .width = 300, .height = 20 });
	}
	drawLine(page, .{ .x = 300, .y = 330, .width = 100, .height = 20 });
	const lines = try findLines(testing.allocator, page);
	defer testing.allocator.free(lines);
	try testing.expectEqual(@as(usize, 18), lines.len);
	try expectNear(.{ .x = 250, .y = 20, .width = 200, .height = 24 }, lines[0], 6);
	for (lines[1..9]) |l| try expectNear(.{ .x = 20, .y = l.y, .width = 300, .height = 20 }, l, 6);
	for (lines[9..17]) |l| try expectNear(.{ .x = 370, .y = l.y, .width = 300, .height = 20 }, l, 6);
	try expectNear(.{ .x = 300, .y = 330, .width = 100, .height = 20 }, lines[17], 6);
}

test "a faint rule down the middle of a narrow gutter does not join the columns" {
	// BHL Conchologia Iconica: a light, broken column rule halves a 50-pixel
	// gutter, and neither half is a gutter's width; read across, the columns
	// were interleaved (56% CER).
	const page = try blankPage(testing.allocator, 760, 400);
	defer page.deinit(testing.allocator);
	for (0..8) |k| {
		const y: u32 = @intCast(20 + 44 * k);
		drawLine(page, .{ .x = 20, .y = y, .width = 320, .height = 30 });
		drawLine(page, .{ .x = 390, .y = y, .width = 340, .height = 30 });
	}
	for (10..380) |y| for (364..366) |x| {
		if (y % 8 < 4) page.pixels[y * page.width + x] = 20;
	};
	const lines = try findLines(testing.allocator, page);
	defer testing.allocator.free(lines);
	try testing.expectEqual(@as(usize, 16), lines.len);
	for (lines[0..8]) |l| try expectNear(.{ .x = 20, .y = l.y, .width = 320, .height = 30 }, l, 6);
	for (lines[8..16]) |l| try expectNear(.{ .x = 390, .y = l.y, .width = 340, .height = 30 }, l, 6);
}

test "a punctuation mark between aligned word spaces is not a rule to bridge" {
	// NOD page h037: "1786; married" over two lines whose word spaces line up
	// with the gaps beside the semicolon. Bridged like a rule, the gap became
	// a gutter and the rows were read in two halves.
	const page = try blankPage(testing.allocator, 700, 200);
	defer page.deinit(testing.allocator);
	for (0..3) |k| {
		const y: u32 = @intCast(20 + 32 * k);
		drawLine(page, .{ .x = 20, .y = y, .width = 270, .height = 20 });
		drawLine(page, .{ .x = 322, .y = y, .width = 300, .height = 20 });
	}
	for (30..44) |y| for (303..307) |x| {
		page.pixels[y * page.width + x] = 20;
	};
	const lines = try findLines(testing.allocator, page);
	defer testing.allocator.free(lines);
	try testing.expectEqual(@as(usize, 3), lines.len);
	for (lines) |l| try testing.expect(l.width > 580);
}

test "a speck of dust in a column gutter does not join the columns" {
	// BHL Conchologia Iconica: one speck anywhere down a 2,300-pixel gutter
	// left no empty pixel column, and both columns were read across.
	const page = try blankPage(testing.allocator, 700, 300);
	defer page.deinit(testing.allocator);
	for (0..8) |k| {
		const y: u32 = @intCast(20 + 30 * k);
		drawLine(page, .{ .x = 20, .y = y, .width = 300, .height = 20 });
		drawLine(page, .{ .x = 370, .y = y, .width = 300, .height = 20 });
	}
	for (140..142) |y| for (344..346) |x| {
		page.pixels[y * page.width + x] = 20;
	};
	const lines = try findLines(testing.allocator, page);
	defer testing.allocator.free(lines);
	try testing.expectEqual(@as(usize, 16), lines.len);
	for (lines[0..8]) |l| try expectNear(.{ .x = 20, .y = l.y, .width = 300, .height = 20 }, l, 6);
	for (lines[8..16]) |l| try expectNear(.{ .x = 370, .y = l.y, .width = 300, .height = 20 }, l, 6);
}

test "pieces of a page frame beside each text block do not make the page a table" {
	// NOD page e046: what is left of a frame's side line runs beside each
	// block of text, and the blocks are separated by blank bands. The gap
	// between frame and text is no table gutter: the frame side holds no words.
	const page = try blankPage(testing.allocator, 700, 400);
	defer page.deinit(testing.allocator);
	const blocks = [_][2]u32{ .{ 20, 1 }, .{ 80, 5 }, .{ 260, 3 } };
	var truth: std.ArrayList(Box) = .empty;
	defer truth.deinit(testing.allocator);
	for (blocks) |b| {
		for (0..b[1]) |k| {
			const box: Box = .{ .x = 60, .y = b[0] + 30 * @as(u32, @intCast(k)), .width = 600, .height = 20 };
			drawLine(page, box);
			try truth.append(testing.allocator, box);
		}
		for (b[0]..b[0] + 30 * b[1] - 10) |y| for (12..15) |x| {
			page.pixels[y * page.width + x] = 20;
		};
	}
	const lines = try findLines(testing.allocator, page);
	defer testing.allocator.free(lines);
	try testing.expectEqual(truth.items.len, lines.len);
	for (truth.items, lines) |t, l| try expectNear(t, l, 6);
}

test "two text columns whose paragraph breaks fall at different heights are read column by column" {
	const page = try blankPage(testing.allocator, 700, 420);
	defer page.deinit(testing.allocator);
	// Left: paragraphs of 4, 3 and 4 lines; right: 2, 4 and 4 lines. Each
	// paragraph break is one blank line, and no break is level with one in
	// the other column.
	var n: usize = 0;
	for ([_]u32{ 20, 380 }, [_][3]u32{ .{ 4, 3, 4 }, .{ 2, 4, 4 } }) |x, paragraphs| {
		var y: u32 = 20;
		for (paragraphs) |count| {
			for (0..count) |_| {
				drawLine(page, .{ .x = x, .y = y, .width = 290, .height = 20 });
				y += 30;
				n += 1;
			}
			y += 30;
		}
	}
	const lines = try findLines(testing.allocator, page);
	defer testing.allocator.free(lines);
	try testing.expectEqual(n, lines.len);
	for (lines[0..11]) |l| try testing.expectEqual(@as(u32, 20), l.x);
	for (lines[11..]) |l| try testing.expect(l.x >= 375);
}

test "a list set as a two-column table is read row by row" {
	// Numbered names, a wide space, then their marriages (NOD page h027):
	// the space has text on both sides on every row, but the name column is
	// far narrower than any text column, so the rows are lines.
	const page = try blankPage(testing.allocator, 700, 220);
	defer page.deinit(testing.allocator);
	for (0..4) |i| {
		const y: u32 = @intCast(20 + 32 * i);
		drawLine(page, .{ .x = 20, .y = y, .width = 70, .height = 20 });
		drawLine(page, .{ .x = 180, .y = y, .width = 260 + 20 * @as(u32, @intCast(i)), .height = 20 });
	}
	const lines = try findLines(testing.allocator, page);
	defer testing.allocator.free(lines);
	try testing.expectEqual(@as(usize, 4), lines.len);
	for (lines, 0..) |l, i| try expectNear(.{ .x = 20, .y = @intCast(20 + 32 * i), .width = 160 + 260 + 20 * @as(u32, @intCast(i)), .height = 20 }, l, 6);
}

test "a dashed rule between table rows is not a text line" {
	// UNLV doe3 2093_061: a typed rule of dashes under a table's heading came
	// out as a line 8 px tall among 28 px text; read, it was 200 characters of
	// language-model babble ("ghe age a me e me ni e ..."), and the truth marks
	// it unreadable.
	const page = try blankPage(testing.allocator, 640, 220);
	defer page.deinit(testing.allocator);
	drawLine(page, .{ .x = 20, .y = 20, .width = 580, .height = 20 });
	// Dot-matrix dashes: 13 px long, 4 px apart, each a little off level.
	var x: u32 = 20;
	var dash: u32 = 0;
	while (x + 13 <= 600) : ({
		x += 17;
		dash += 1;
	}) fillBox(page, .{ .x = x, .y = 58 + dash % 3, .width = 13, .height = 4 + dash % 2 });
	for (0..3) |k| drawLine(page, .{ .x = 20, .y = @intCast(90 + 30 * k), .width = 580, .height = 20 });
	const lines = try findLines(testing.allocator, page);
	defer testing.allocator.free(lines);
	try testing.expectEqual(@as(usize, 4), lines.len);
	for (lines) |l| try testing.expect(l.height >= 14);
}

test "two columns cut by a heading across the gutter are read column by column above and below it" {
	// BHL Conchologia Iconica (0326 and 165 other pages over 500 edits worse
	// than Tesseract): species headings and captions span both columns part
	// way down, so the region has no gutter; the heading split cut after the
	// first line that showed one and, applied again below, interleaved the
	// columns a line or two at a time.
	const page = try blankPage(testing.allocator, 700, 400);
	defer page.deinit(testing.allocator);
	for (0..5) |k| {
		const y: u32 = @intCast(20 + 30 * k);
		drawLine(page, .{ .x = 20, .y = y, .width = 300, .height = 20 });
		drawLine(page, .{ .x = 380, .y = y, .width = 300, .height = 20 });
	}
	drawLine(page, .{ .x = 150, .y = 170, .width = 400, .height = 20 });
	for (0..2) |k| {
		const y: u32 = @intCast(200 + 30 * k);
		drawLine(page, .{ .x = 20, .y = y, .width = 300, .height = 20 });
		drawLine(page, .{ .x = 380, .y = y, .width = 300, .height = 20 });
	}
	const lines = try findLines(testing.allocator, page);
	defer testing.allocator.free(lines);
	try testing.expectEqual(@as(usize, 15), lines.len);
	const want_x = [_]u32{ 20, 20, 20, 20, 20, 380, 380, 380, 380, 380, 150, 20, 20, 380, 380 };
	const want_y = [_]u32{ 20, 50, 80, 110, 140, 20, 50, 80, 110, 140, 170, 200, 230, 200, 230 };
	for (lines, want_x, want_y) |l, x, y| try expectNear(.{ .x = x, .y = y, .width = l.width, .height = 20 }, l, 6);
}

test "faint ink on light paper is still ink" {
	// BHL Conchologia 0084: text around gray 175 on paper around 230. With
	// Sauvola k 0.34 the threshold there fell near 157, the left column's ink
	// counted as paper, and each line lost its first words.
	const page = try Gray.init(testing.allocator, 600, 200);
	defer page.deinit(testing.allocator);
	@memset(page.pixels, 230);
	for (0..4) |k| {
		const y0 = 20 + 40 * k;
		for (y0..y0 + 20) |y| for (20..580) |x| {
			if ((x - 20) % 6 < 2) page.pixels[y * page.width + x] = 175;
		};
	}
	const lines = try findLines(testing.allocator, page);
	defer testing.allocator.free(lines);
	try testing.expectEqual(@as(usize, 4), lines.len);
	for (lines, 0..) |l, k| try expectNear(.{ .x = 20, .y = @intCast(20 + 40 * k), .width = 560, .height = 20 }, l, 6);
}

test "two lines joined by long strokes are still cut at the line pitch" {
	// BHL Piscium Querelae 0042: one band holds a whole column; every gap
	// between lines is cut at a valley but one, where long s and f strokes
	// cross so its lowest row keeps more ink than the band's valley threshold;
	// that piece is twice the line pitch and was read as one line (+205 edits
	// on the page). Six lines at a 30 px pitch, sparse strokes across every
	// gap (one band, cut at each valley) and dense ones between lines 3 and 4.
	const page = try blankPage(testing.allocator, 520, 240);
	defer page.deinit(testing.allocator);
	for (0..6) |k| drawLine(page, .{ .x = 20, .y = @intCast(20 + 30 * k), .width = 480, .height = 20 });
	// Long letters extend the lines' own strokes into the gaps: every 8th
	// stroke, or every 2nd between lines 3 and 4.
	for (0..5) |k| {
		const every: u32 = if (k == 2) 2 else 8;
		var j: u32 = 0;
		while (20 + 6 * j < 500) : (j += 1) {
			if (j % every != 0) continue;
			const x = 20 + 6 * j;
			for (40 + 30 * k..50 + 30 * k) |y| {
				page.pixels[y * page.width + x] = 30;
				page.pixels[y * page.width + x + 1] = 30;
			}
		}
	}
	const lines = try findLines(testing.allocator, page);
	defer testing.allocator.free(lines);
	try testing.expectEqual(@as(usize, 6), lines.len);
	for (lines) |l| try testing.expect(l.height < 45);
}

test "joined pairs are split though tall single lines raise the median box height" {
	// vd-sbb betrdrzwt 61: 7 of 29 boxes are two lines joined by long
	// strokes, 93 to 106 px against single lines of 44 to 85 px, many of them
	// tall with ascenders and descenders. The median box (68) put the split
	// bound at 109, so the pairs stayed whole and read as one garbled line.
	// Here: plain lines 20 px tall, lines with sparse ascender and descender
	// strokes 32 px tall (most of the boxes), and pairs 50 px tall.
	const page = try blankPage(testing.allocator, 520, 840);
	defer page.deinit(testing.allocator);
	const kinds = "SAAPSAAPSAAPSASAS";
	var y: u32 = 10;
	var pairs: usize = 0;
	for (kinds) |kind| {
		switch (kind) {
			'S' => drawLine(page, .{ .x = 20, .y = y, .width = 480, .height = 20 }),
			'A' => {
				drawLine(page, .{ .x = 20, .y = y + 6, .width = 480, .height = 20 });
				var x: u32 = 20;
				while (x < 500) : (x += 24) for ([_]u32{ y, y + 26 }) |y0| fillBox(page, .{ .x = x, .y = y0, .width = 2, .height = 6 });
			},
			else => {
				drawLine(page, .{ .x = 20, .y = y, .width = 480, .height = 20 });
				drawLine(page, .{ .x = 20, .y = y + 30, .width = 480, .height = 20 });
				// Long letters cross the gap on every 2nd stroke.
				var x: u32 = 20;
				while (x < 500) : (x += 12) fillBox(page, .{ .x = x, .y = y + 20, .width = 2, .height = 10 });
				pairs += 1;
			},
		}
		y += @as(u32, switch (kind) {
			'S' => 20,
			'A' => 32,
			else => 50,
		}) + 16;
	}
	const lines = try findLines(testing.allocator, page);
	defer testing.allocator.free(lines);
	try testing.expectEqual(kinds.len + pairs, lines.len);
	for (lines) |l| try testing.expect(l.height <= 34);
}

test "joined lines with a small x-height are cut although their dense band is a third of the pitch" {
	// Corneille 1664 Examen (ocr17), tightly set italic: the x-height band
	// is about 42 rows of a 120-row pitch, and long s, f and p reach almost
	// from line to line, so the line-height estimate is near the pitch. Joined
	// pairs and triples were kept whole because each side's dense band was
	// under half that estimate (46-48 rows against 48 on page 0040); read as
	// one line, they lost the other lines (4,500 omitted characters over six
	// pages). Six lines at a 36 px pitch: a 12 px x-height band, ascenders and
	// descenders of 10 px on every 3rd stroke (under half the band's ink, so
	// not part of the dense band, but counted in the line height), 4 rows
	// between lines that every 8th stroke crosses, and every 9th between
	// lines 3 and 4 (the valley is a ninth of the band's ink there).
	const page = try blankPage(testing.allocator, 520, 260);
	defer page.deinit(testing.allocator);
	for (0..6) |k| {
		const y0: u32 = @intCast(30 + 36 * k);
		drawLine(page, .{ .x = 20, .y = y0, .width = 480, .height = 12 });
		var j: u32 = 0;
		while (20 + 6 * j < 500) : (j += 1) {
			const x = 20 + 6 * j;
			const rise: u32 = if (j % 3 == 0) 10 else 0;
			const cross: u32 = if (k == 2) 9 else 8;
			const fall: u32 = if (k < 5 and j % cross == 0) 24 else if (j % 3 == 0) 10 else 0;
			for (y0 - rise..y0) |y| @memset(page.pixels[y * page.width + x ..][0..2], 30);
			for (y0 + 12..y0 + 12 + fall) |y| @memset(page.pixels[y * page.width + x ..][0..2], 30);
		}
	}
	const lines = try findLines(testing.allocator, page);
	defer testing.allocator.free(lines);
	try testing.expectEqual(@as(usize, 6), lines.len);
	for (lines) |l| try testing.expect(l.height < 50);
}

test "a large capital heading is not cut through its stems" {
	// NOD d015 "THE CHILD OF THE": capitals twice the body height are dense
	// in their serif and bar rows and sparse along the stems between, which
	// looked like a gap between two lines.
	const page = try blankPage(testing.allocator, 520, 260);
	defer page.deinit(testing.allocator);
	// Ten capitals 44 px tall, 30 px wide, 10 px apart: 4 px bars at top,
	// middle and bottom joined by two stems.
	var x: u32 = 20;
	while (x < 420) : (x += 40) {
		for ([_]u32{ 20, 40, 60 }) |y0| fillBox(page, .{ .x = x, .y = y0, .width = 30, .height = 4 });
		fillBox(page, .{ .x = x, .y = 20, .width = 4, .height = 44 });
		fillBox(page, .{ .x = x + 26, .y = 20, .width = 4, .height = 44 });
	}
	for (0..5) |k| drawLine(page, .{ .x = 20, .y = @intCast(90 + 30 * k), .width = 480, .height = 20 });
	const lines = try findLines(testing.allocator, page);
	defer testing.allocator.free(lines);
	try testing.expectEqual(@as(usize, 6), lines.len);
	try expectNear(.{ .x = 20, .y = 20, .width = 390, .height = 44 }, lines[0], 4);
}

test "a blank page has no lines; isolated specks are ignored" {
	const page = try blankPage(testing.allocator, 300, 200);
	defer page.deinit(testing.allocator);
	const none = try findLines(testing.allocator, page);
	defer testing.allocator.free(none);
	try testing.expectEqual(@as(usize, 0), none.len);
	drawLine(page, .{ .x = 30, .y = 50, .width = 200, .height = 22 });
	page.pixels[150 * page.width + 250] = 0; // dust
	page.pixels[10 * page.width + 10] = 0;
	const lines = try findLines(testing.allocator, page);
	defer testing.allocator.free(lines);
	try testing.expectEqual(@as(usize, 1), lines.len);
	try expectNear(.{ .x = 30, .y = 50, .width = 200, .height = 22 }, lines[0], 6);
}

test "a dark stain across part of the page is paper, not ink" {
	const page = try blankPage(testing.allocator, 600, 260);
	defer page.deinit(testing.allocator);
	// A broad browned region (gray 130) over the left third, fading to paper over
	// 60 px, as from water or coffee damage; ink stays darker than the stain.
	for (0..page.height) |y| for (0..230) |x| {
		page.pixels[y * page.width + x] = if (x < 170) 130 else @intCast(130 + (x - 170) * 105 / 60);
	};
	const truth = [_]Box{
		.{ .x = 20, .y = 30, .width = 500, .height = 22 },
		.{ .x = 20, .y = 90, .width = 520, .height = 22 },
		.{ .x = 20, .y = 150, .width = 480, .height = 22 },
	};
	for (truth) |b| drawLine(page, b);
	const lines = try findLines(testing.allocator, page);
	defer testing.allocator.free(lines);
	try testing.expectEqual(truth.len, lines.len);
	for (truth, lines) |t, l| try expectNear(t, l, 6);
}

test "halftone pictures and solid blocks are not read as text lines" {
	const page = try blankPage(testing.allocator, 700, 500);
	defer page.deinit(testing.allocator);
	const text = [_]Box{
		.{ .x = 20, .y = 20, .width = 600, .height = 22 },
		.{ .x = 20, .y = 60, .width = 640, .height = 22 },
		.{ .x = 20, .y = 400, .width = 610, .height = 22 },
	};
	for (text) |b| drawLine(page, b);
	// A photo printed as a halftone: a dot screen whose dots grow toward the
	// dark side of the picture until they merge.
	for (130..360) |y| for (40..400) |x| {
		const tone = @as(f32, @floatFromInt(x - 40)) / 360; // 0 light .. 1 dark
		const dx = @as(f32, @floatFromInt(x % 4)) - 1.5;
		const dy = @as(f32, @floatFromInt(y % 4)) - 1.5;
		if (dx * dx + dy * dy < 1 + tone * 4) page.pixels[y * page.width + x] = 20;
	};
	// A solid black box (a rule block or a dark photo) beside it.
	for (150..300) |y| for (460..640) |x| {
		page.pixels[y * page.width + x] = 15;
	};
	const lines = try findLines(testing.allocator, page);
	defer testing.allocator.free(lines);
	try testing.expectEqual(text.len, lines.len);
	for (text, lines) |t, l| try expectNear(t, l, 6);
}

test "a dot-screen tint behind a heading is paper: the heading and the text below are the only lines" {
	// Letterhead printed on a tint (UNLV bus page 8505_001): a screen of 2x2
	// dots on a 4 x 8 grid around a large heading. Read as ink, the screen
	// made many lines of "o e a me" (17,481 edits on 1,682 characters).
	const page = try blankPage(testing.allocator, 700, 400);
	defer page.deinit(testing.allocator);
	for (10..170) |y| for (10..690) |x| {
		if (x % 4 < 2 and y % 8 < 2) page.pixels[y * page.width + x] = 20;
	};
	// Heading strokes stand apart further than a dot can bridge.
	for (60..100) |y| for (60..632) |x| {
		if ((x - 60) % 14 < 5) page.pixels[y * page.width + x] = 15;
	};
	const text = [_]Box{
		.{ .x = 60, .y = 60, .width = 571, .height = 40 },
		.{ .x = 20, .y = 220, .width = 600, .height = 22 },
		.{ .x = 20, .y = 260, .width = 640, .height = 22 },
		.{ .x = 20, .y = 300, .width = 610, .height = 22 },
	};
	for (text[1..]) |b| drawLine(page, b);
	const lines = try findLines(testing.allocator, page);
	defer testing.allocator.free(lines);
	try testing.expectEqual(text.len, lines.len);
	for (text, lines) |t, l| try expectNear(t, l, 6);
}

test "despeckle paints a dot screen as the paper around it and leaves text and lone periods as they are" {
	const page = try blankPage(testing.allocator, 300, 200);
	defer page.deinit(testing.allocator);
	for (10..90) |y| for (10..290) |x| {
		if (x % 4 < 2 and y % 8 < 2) page.pixels[y * page.width + x] = 20;
	};
	drawLine(page, .{ .x = 40, .y = 120, .width = 200, .height = 20 });
	// A period after the line: a speck, but alone.
	for (136..139) |y| for (250..253) |x| {
		page.pixels[y * page.width + x] = 20;
	};
	const clean = try despeckle(testing.allocator, page);
	defer clean.deinit(testing.allocator);
	for (0..100) |y| for (0..300) |x| try testing.expectEqual(@as(u8, 235), clean.pixels[y * page.width + x]);
	try testing.expectEqualSlices(u8, page.pixels[100 * page.width ..], clean.pixels[100 * page.width ..]);
}

test "a solid bar one line tall (redaction, thick rule) is not a text line" {
	const page = try blankPage(testing.allocator, 600, 200);
	defer page.deinit(testing.allocator);
	drawLine(page, .{ .x = 20, .y = 20, .width = 500, .height = 22 });
	drawLine(page, .{ .x = 20, .y = 120, .width = 500, .height = 22 });
	for (70..90) |y| for (20..420) |x| {
		page.pixels[y * page.width + x] = 10;
	};
	const lines = try findLines(testing.allocator, page);
	defer testing.allocator.free(lines);
	try testing.expectEqual(@as(usize, 2), lines.len);
}

test "a heading spanning two columns is read before them, then column by column" {
	const page = try blankPage(testing.allocator, 700, 260);
	defer page.deinit(testing.allocator);
	const heading: Box = .{ .x = 60, .y = 20, .width = 560, .height = 40 };
	const left = [_]Box{ .{ .x = 20, .y = 100, .width = 280, .height = 20 }, .{ .x = 20, .y = 132, .width = 280, .height = 20 }, .{ .x = 20, .y = 164, .width = 250, .height = 20 } };
	const right = [_]Box{ .{ .x = 380, .y = 100, .width = 290, .height = 20 }, .{ .x = 380, .y = 132, .width = 270, .height = 20 } };
	drawLine(page, heading);
	for (left) |b| drawLine(page, b);
	for (right) |b| drawLine(page, b);
	const lines = try findLines(testing.allocator, page);
	defer testing.allocator.free(lines);
	try testing.expectEqual(@as(usize, 6), lines.len);
	try expectNear(heading, lines[0], 6);
	for (left, lines[1..4]) |t, l| try expectNear(t, l, 6);
	for (right, lines[4..6]) |t, l| try expectNear(t, l, 6);
}

test "a heading close above two columns still lets the columns separate" {
	const page = try blankPage(testing.allocator, 700, 220);
	defer page.deinit(testing.allocator);
	// Only 16 px (under one body line) between the heading and the columns.
	const heading: Box = .{ .x = 60, .y = 20, .width = 560, .height = 30 };
	const left = [_]Box{ .{ .x = 20, .y = 66, .width = 280, .height = 20 }, .{ .x = 20, .y = 98, .width = 280, .height = 20 }, .{ .x = 20, .y = 130, .width = 250, .height = 20 } };
	const right = [_]Box{ .{ .x = 380, .y = 66, .width = 290, .height = 20 }, .{ .x = 380, .y = 98, .width = 270, .height = 20 }, .{ .x = 380, .y = 130, .width = 200, .height = 20 } };
	drawLine(page, heading);
	for (left) |b| drawLine(page, b);
	for (right) |b| drawLine(page, b);
	const lines = try findLines(testing.allocator, page);
	defer testing.allocator.free(lines);
	try testing.expectEqual(@as(usize, 7), lines.len);
	try expectNear(heading, lines[0], 6);
	for (left, lines[1..4]) |t, l| try expectNear(t, l, 6);
	for (right, lines[4..7]) |t, l| try expectNear(t, l, 6);
}

test "a running head whose word space falls on the gutter is read whole, first" {
	// BHL Conchologia 0014 and 0152 once the gutter stands upright: the
	// running head BULIMUS.-PLATE I. is centered over the gutter with a word
	// space on it, close above the columns, and the vertical cut read its
	// halves at the top of each column.
	const page = try blankPage(testing.allocator, 700, 300);
	defer page.deinit(testing.allocator);
	drawLine(page, .{ .x = 230, .y = 20, .width = 98, .height = 24 });
	drawLine(page, .{ .x = 362, .y = 20, .width = 110, .height = 24 });
	for (0..6) |k| {
		const y: u32 = @intCast(64 + 30 * k);
		drawLine(page, .{ .x = 20, .y = y, .width = 302, .height = 20 });
		drawLine(page, .{ .x = 362, .y = y, .width = 302, .height = 20 });
	}
	const lines = try findLines(testing.allocator, page);
	defer testing.allocator.free(lines);
	try testing.expectEqual(@as(usize, 13), lines.len);
	try expectNear(.{ .x = 230, .y = 20, .width = 242, .height = 24 }, lines[0], 6);
	for (lines[1..7]) |l| try testing.expect(l.x < 30);
	for (lines[7..13]) |l| try testing.expect(l.x > 350);
}

test "a speck in a narrow gutter does not join the columns" {
	// A 4-pixel speck (wider than a rule fragment) splits a gutter in a short
	// block into two runs narrower than a column gap, and the block was read
	// across both columns.
	const page = try blankPage(testing.allocator, 700, 280);
	defer page.deinit(testing.allocator);
	for (0..8) |k| {
		const y: u32 = @intCast(20 + 30 * k);
		drawLine(page, .{ .x = 20, .y = y, .width = 302, .height = 20 });
		drawLine(page, .{ .x = 362, .y = y, .width = 302, .height = 20 });
	}
	fillBox(page, .{ .x = 340, .y = 100, .width = 4, .height = 4 });
	const lines = try findLines(testing.allocator, page);
	defer testing.allocator.free(lines);
	try testing.expectEqual(@as(usize, 16), lines.len);
	for (lines[0..8]) |l| try testing.expect(l.x < 30 and l.width < 320);
	for (lines[8..16]) |l| try testing.expect(l.x > 350);
}

test "a broken rule between columns of different line pitch still separates them" {
	// BHL Conchologia 0547: the columns' lines are set at different pitches,
	// so few rows are blank across both and the block counts as fewer than
	// three text bands; rule bridging was off there, and a faint broken rule
	// down the middle of the gutter left two runs too narrow for one.
	const page = try blankPage(testing.allocator, 700, 400);
	defer page.deinit(testing.allocator);
	// Descenders reach into every gap between lines, so no row is blank
	// across the block.
	for (0..12) |k| {
		drawLine(page, .{ .x = 20, .y = @intCast(20 + 30 * k), .width = 302, .height = 22 });
		fillBox(page, .{ .x = @intCast(40 + 13 * k), .y = @intCast(42 + 30 * k), .width = 2, .height = 8 });
	}
	for (0..10) |k| {
		drawLine(page, .{ .x = 362, .y = @intCast(20 + 37 * k), .width = 302, .height = 22 });
		fillBox(page, .{ .x = @intCast(400 + 17 * k), .y = @intCast(42 + 37 * k), .width = 2, .height = 15 });
	}
	var y: u32 = 20;
	while (y < 380) : (y += 12) fillBox(page, .{ .x = 341, .y = y, .width = 1, .height = 5 });
	const lines = try findLines(testing.allocator, page);
	defer testing.allocator.free(lines);
	try testing.expectEqual(@as(usize, 22), lines.len);
	for (lines[0..12]) |l| try testing.expect(l.x < 30 and l.width < 320);
	for (lines[12..22]) |l| try testing.expect(l.x > 350);
}

test "what survives of a faint rule over part of the gutter still separates the columns" {
	// BHL Conchologia 0547: binarization keeps only scattered pieces of a
	// faint column rule, over a third of a block's height, too little to run
	// down it, too much for a speck; they split the gutter into two runs
	// narrower than a column gap.
	const page = try blankPage(testing.allocator, 700, 280);
	defer page.deinit(testing.allocator);
	for (0..8) |k| {
		const y: u32 = @intCast(20 + 30 * k);
		drawLine(page, .{ .x = 20, .y = y, .width = 302, .height = 20 });
		drawLine(page, .{ .x = 362, .y = y, .width = 302, .height = 20 });
	}
	var y: u32 = 20;
	while (y < 100) : (y += 10) fillBox(page, .{ .x = 341, .y = y, .width = 1, .height = 6 });
	const lines = try findLines(testing.allocator, page);
	defer testing.allocator.free(lines);
	try testing.expectEqual(@as(usize, 16), lines.len);
	for (lines[0..8]) |l| try testing.expect(l.x < 30 and l.width < 320);
	for (lines[8..16]) |l| try testing.expect(l.x > 350);
}

test "paragraph breaks at one height in both columns do not split the page across" {
	// BHL Conchologia 0175: species breaks in both columns line up, leaving
	// a blank band across the page taller than a block gap, and the page read
	// as the top of each column, then the bottom of each.
	const page = try blankPage(testing.allocator, 700, 500);
	defer page.deinit(testing.allocator);
	for (0..14) |k| {
		const y: u32 = @intCast(20 + 30 * k + @as(u32, if (k >= 7) 40 else 0));
		drawLine(page, .{ .x = 20, .y = y, .width = 302, .height = 20 });
		drawLine(page, .{ .x = 362, .y = y, .width = 302, .height = 20 });
	}
	const lines = try findLines(testing.allocator, page);
	defer testing.allocator.free(lines);
	try testing.expectEqual(@as(usize, 28), lines.len);
	for (lines[0..14]) |l| try testing.expect(l.x < 30);
	for (lines[14..28]) |l| try testing.expect(l.x > 350);
}

test "long text columns whose few breaks line up are not a table" {
	// BHL Conchologia 0127: each column's only blank bands are the breaks
	// between species, set at the same heights in both, so every one crosses
	// the gutter and the page passed for a table with wide cells and was read
	// across. Its row blocks are a dozen lines tall; table rows are not.
	const page = try blankPage(testing.allocator, 700, 1000);
	defer page.deinit(testing.allocator);
	for (0..30) |k| {
		const y: u32 = @intCast(20 + 30 * k + 30 * (k / 10));
		drawLine(page, .{ .x = 20, .y = y, .width = 302, .height = 20 });
		drawLine(page, .{ .x = 362, .y = y, .width = 302, .height = 20 });
	}
	const lines = try findLines(testing.allocator, page);
	defer testing.allocator.free(lines);
	try testing.expectEqual(@as(usize, 60), lines.len);
	for (lines[0..30]) |l| try testing.expect(l.x < 30 and l.width < 320);
	for (lines[30..60]) |l| try testing.expect(l.x > 350);
}

test "a numeric table with tall row blocks is still read across" {
	// UNLV doe3 5117_023: a gravity survey whose row blocks run thirty lines
	// between blank bands across it; each side of its widest gutter has
	// columns of its own, so it stays a table read line by line across.
	const page = try blankPage(testing.allocator, 1200, 1000);
	defer page.deinit(testing.allocator);
	const cells_x = [_]u32{ 20, 200, 380, 590, 770, 950 };
	for (0..30) |k| {
		const y: u32 = @intCast(20 + 30 * k + 30 * (k / 10));
		for (cells_x) |x| drawLine(page, .{ .x = x, .y = y, .width = 140, .height = 20 });
	}
	const lines = try findLines(testing.allocator, page);
	defer testing.allocator.free(lines);
	try testing.expectEqual(@as(usize, 30), lines.len);
	for (lines) |l| try testing.expect(l.width > 1000);
}

test "a table of text cells beside narrow figure columns with tall rows is still read across" {
	// UNLV doe3 5673_020: station descriptions beside a year column and a
	// discharge column, a dozen lines per station; the figure columns are too
	// narrow to count as columns of their own, but their side is mostly empty
	// between them, which a text column is not.
	const page = try blankPage(testing.allocator, 900, 1000);
	defer page.deinit(testing.allocator);
	for (0..30) |k| {
		const y: u32 = @intCast(20 + 30 * k + 30 * (k / 10));
		drawLine(page, .{ .x = 20, .y = y, .width = 400, .height = 20 });
		drawLine(page, .{ .x = 500, .y = y, .width = 80, .height = 20 });
		drawLine(page, .{ .x = 760, .y = y, .width = 80, .height = 20 });
	}
	const lines = try findLines(testing.allocator, page);
	defer testing.allocator.free(lines);
	try testing.expectEqual(@as(usize, 30), lines.len);
	for (lines) |l| try testing.expect(l.width > 800);
}

test "two columns whose gutter drifts down the page are read column by column" {
	// BHL Conchologia 0014 (+1,450 edits over Tesseract): residual skew moves
	// both columns 20 px right down the page, so no straight gutter crosses
	// the whole body, while the upper part alone has one. The heading split
	// cut there, and the page read as the upper part of each column, then
	// the lower part of each.
	const page = try blankPage(testing.allocator, 680, 460);
	defer page.deinit(testing.allocator);
	var left: [14]Box = undefined;
	var right: [14]Box = undefined;
	for (0..14) |k| {
		const shift: u32 = @intCast(k * 3 / 2);
		const y: u32 = @intCast(20 + 30 * k);
		left[k] = .{ .x = 20 + shift, .y = y, .width = 278, .height = 20 };
		right[k] = .{ .x = 332 + shift, .y = y, .width = 278, .height = 20 };
		drawLine(page, left[k]);
		drawLine(page, right[k]);
	}
	const lines = try findLines(testing.allocator, page);
	defer testing.allocator.free(lines);
	try testing.expectEqual(@as(usize, 28), lines.len);
	for (left, lines[0..14]) |t, l| try expectNear(t, l, 6);
	for (right, lines[14..28]) |t, l| try expectNear(t, l, 6);
}

test "column rules, banner bars and edge bars do not hide the columns" {
	const page = try blankPage(testing.allocator, 760, 420);
	defer page.deinit(testing.allocator);
	const left = [_]Box{ .{ .x = 20, .y = 80, .width = 300, .height = 20 }, .{ .x = 20, .y = 112, .width = 300, .height = 20 }, .{ .x = 20, .y = 144, .width = 260, .height = 20 } };
	const right = [_]Box{ .{ .x = 380, .y = 80, .width = 300, .height = 20 }, .{ .x = 380, .y = 112, .width = 280, .height = 20 } };
	for (left) |b| drawLine(page, b);
	for (right) |b| drawLine(page, b);
	// A thin rule between the columns, a solid banner across the top and a
	// thick bar down the right edge, as on reference sheets and newspapers.
	for (60..400) |y| for (349..351) |x| {
		page.pixels[y * page.width + x] = 20;
	};
	for (20..50) |y| for (10..700) |x| {
		page.pixels[y * page.width + x] = 15;
	};
	for (0..420) |y| for (720..750) |x| {
		page.pixels[y * page.width + x] = 15;
	};
	const lines = try findLines(testing.allocator, page);
	defer testing.allocator.free(lines);
	try testing.expectEqual(@as(usize, 5), lines.len);
	for (left, lines[0..3]) |t, l| try expectNear(t, l, 6);
	for (right, lines[3..5]) |t, l| try expectNear(t, l, 6);
}

test "a framed engraving beside a text column does not swallow the column" {
	const page = try blankPage(testing.allocator, 800, 500);
	defer page.deinit(testing.allocator);
	const text = [_]Box{ .{ .x = 20, .y = 40, .width = 200, .height = 20 }, .{ .x = 20, .y = 72, .width = 210, .height = 20 }, .{ .x = 20, .y = 104, .width = 190, .height = 20 }, .{ .x = 20, .y = 136, .width = 205, .height = 20 } };
	for (text) |b| drawLine(page, b);
	// An engraving 30 px to the right: a frame around diagonal hatching whose
	// strokes connect into one large component.
	for (30..470) |y| for (260..780) |x| {
		const frame = y < 33 or y >= 467 or x < 263 or x >= 777;
		const hatch = (x + y) % 9 < 2 or (x + 2 * y) % 23 < 2;
		if (frame or hatch) page.pixels[y * page.width + x] = 25;
	};
	const lines = try findLines(testing.allocator, page);
	defer testing.allocator.free(lines);
	// The column comes first and intact; crumbs of hatching cut off where the
	// frame was erased may remain, but none larger than a character.
	try testing.expect(lines.len >= text.len);
	for (text, lines[0..text.len]) |t, l| try expectNear(t, l, 6);
	for (lines[text.len..]) |l| try testing.expect(l.width <= 20 and l.height <= 20);
}


test "an engraving of fine disconnected strokes beside a text column does not hide the column" {
	// Real engravings are mostly separate short hatching strokes, not one
	// component, so they survive component erasure. Spanning most rows of the
	// page, they must not stand in for the line height.
	const page = try blankPage(testing.allocator, 1200, 700);
	defer page.deinit(testing.allocator);
	var text: [16]Box = undefined;
	for (&text, 0..) |*b, i| {
		b.* = .{ .x = 20, .y = @intCast(40 + 36 * i), .width = @intCast(200 + (i % 3) * 10), .height = 22 };
		drawLine(page, b.*);
	}
	for (20..680) |y| for (300..1180) |x| {
		// Strokes in 4x4 cells with 2 px gaps, staggered by column so every row
		// holds ink while no stroke joins its neighbors.
		const cell_x = x % 6;
		const cell_y = (y + 3 * (x / 6)) % 6;
		if (cell_x < 4 and cell_y < 4 and (cell_x + cell_y) % 3 == 0) page.pixels[y * page.width + x] = 25;
	};
	const lines = try findLines(testing.allocator, page);
	defer testing.allocator.free(lines);
	try testing.expect(lines.len >= text.len);
	for (text, lines[0..text.len]) |t, l| try expectNear(t, l, 6);
}

test "the filigree inside a decorated initial does not join the lines beside it" {
	// A woodcut initial four lines tall: a dark square whose white windows
	// hold small, separate strokes of ornament (as the white outline of the
	// letter cuts its filigree apart). The square is erased as a component far
	// larger than a line; the strokes inside it are text-sized and must go too.
	const page = try blankPage(testing.allocator, 900, 380);
	defer page.deinit(testing.allocator);
	var text: [8]Box = undefined;
	for (&text, 0..) |*b, i| {
		b.* = if (i < 4)
			.{ .x = 190, .y = @intCast(10 + 40 * i), .width = 600, .height = 24 }
		else
			.{ .x = 20, .y = @intCast(196 + 40 * (i - 4)), .width = 780, .height = 24 };
		drawLine(page, b.*);
	}
	// 160 px square of diagonal cross-hatching (one component, no straight
	// runs for the rule eraser) 10 px left of the lines, with 4 x 4 windows of
	// 30 px each holding five separate strokes, as dense as text.
	for (16..176) |y| for (20..180) |x| {
		const wx = (x - 20) % 38;
		const wy = (y - 16) % 38;
		const window = wx >= 8 and wy >= 8 and x < 172 and y < 168;
		const hatch = (x + y) % 6 < 2 or (x + 600 - y) % 6 < 2;
		const stroke = wx >= 10 and wx < 36 and (wx - 10) % 6 < 2 and wy >= 12 and wy < 34;
		const corner = (x - 20) + (y - 16) < 12;
		if ((hatch and !window and !corner) or stroke) page.pixels[y * page.width + x] = 25;
	};
	// A speck of dust in the cut-away corner, with the square's ink on two
	// sides only (durrgeda 35 has one at the same place).
	page.pixels[17 * page.width + 21] = 25;
	page.pixels[18 * page.width + 21] = 25;
	// Its top edge is ornamented like a woodcut border (durrgeda 35): hatched
	// merlons every 20 px joined to the square, and between them separate
	// leaves with no ink of the square above them on their own columns.
	for (6..16) |y| for (40..180) |x| {
		const cx = (x - 20) % 20;
		const hatch = (x + y) % 6 < 2 or (x + 600 - y) % 6 < 2;
		const leaf = cx >= 11 and cx < 17 and x < 160 and y >= 8 and y < 14;
		if ((cx < 8 and hatch) or leaf) page.pixels[y * page.width + x] = 25;
	};
	const lines = try findLines(testing.allocator, page);
	defer testing.allocator.free(lines);
	try testing.expectEqual(text.len, lines.len);
	for (text, lines) |t, l| try expectNear(t, l, 6);
}

/// Whether some line box takes in `x` on row `y`.
fn anyLineCovers(lines: []const Box, x: u32, y: u32) bool {
	for (lines) |l| {
		if (x >= l.x and x < l.x + l.width and y >= l.y and y < l.y + l.height) return true;
	}
	return false;
}

test "letters set inside a large display capital's box are kept" {
	// A hatched C 120 px tall in a heading over 20-px body lines: erased as a
	// component far larger than a line, but the few letters set in its
	// opening are text (durrgeda 35's display capitals hold 2 to 12 pieces,
	// its decorated initial 216).
	const page = try blankPage(testing.allocator, 700, 360);
	defer page.deinit(testing.allocator);
	for (20..140) |y| for (20..140) |x| {
		const opening = x >= 70 and y >= 60 and y < 100;
		const hatch = (x + y) % 6 < 2 or (x + 600 - y) % 6 < 2;
		if (hatch and !opening) page.pixels[y * page.width + x] = 25;
	};
	const word: Box = .{ .x = 80, .y = 68, .width = 50, .height = 24 };
	drawLine(page, word);
	drawLine(page, .{ .x = 160, .y = 68, .width = 340, .height = 24 });
	for (0..4) |i| drawLine(page, .{ .x = 20, .y = @intCast(180 + 36 * i), .width = 600, .height = 20 });
	const lines = try findLines(testing.allocator, page);
	defer testing.allocator.free(lines);
	try testing.expect(anyLineCovers(lines, word.x + 2, word.y + 12));
}

test "text set beside an irregular picture whose box takes it in is kept" {
	// UNLV bus 8731_001, NOD a056: an L-shaped picture, a block with a foot
	// running under the text beside it, is solid and its box covers that
	// text, but its ink stands on one side of the lines only.
	const page = try blankPage(testing.allocator, 700, 400);
	defer page.deinit(testing.allocator);
	for (20..300) |y| for (20..680) |x| {
		const block = x < 300 or y >= 260;
		const hatch = (x + y) % 6 < 2 or (x + 600 - y) % 6 < 2;
		if (block and hatch) page.pixels[y * page.width + x] = 25;
	};
	var text: [6]Box = undefined;
	for (&text, 0..) |*b, i| {
		b.* = .{ .x = 330, .y = @intCast(30 + 36 * i), .width = 330, .height = 20 };
		drawLine(page, b.*);
	}
	const lines = try findLines(testing.allocator, page);
	defer testing.allocator.free(lines);
	for (text) |t| try testing.expect(anyLineCovers(lines, t.x + 2, t.y + 10));
}

test "a catchword inside the box of a dark scan edge is kept" {
	// The scanner's shadow along the page foot is one solid component whose
	// box reaches the page edge and takes in the catchword above it; text
	// near the edge is not part of it (durrgeda 35's "wer-").
	const page = try blankPage(testing.allocator, 700, 360);
	defer page.deinit(testing.allocator);
	for (0..5) |i| drawLine(page, .{ .x = 20, .y = @intCast(20 + 36 * i), .width = 600, .height = 20 });
	const catchword: Box = .{ .x = 540, .y = 214, .width = 60, .height = 20 };
	drawLine(page, catchword);
	// Shadow: hatching right of x 300 to the page edge, rising to the paper
	// around the catchword, with a patch dithered into separate 4 px dots
	// that it surrounds (about a hundred pieces; the real shadow holds 389).
	for (240..360) |y| for (300..700) |x| {
		const hatch = (x + y) % 6 < 2 or (x + 600 - y) % 6 < 2;
		const dot = x % 8 < 4 and y % 8 < 4;
		const patch = x >= 516 and x < 668 and y >= 276 and y < 340;
		const ink = if (patch) x >= 520 and x < 664 and y >= 280 and y < 336 and dot else hatch;
		if (ink) page.pixels[y * page.width + x] = 25;
	};
	for (205..240) |y| for (300..700) |x| {
		const reach = x < 530 or x >= 610;
		const hatch = (x + y) % 6 < 2 or (x + 600 - y) % 6 < 2;
		if (hatch and reach) page.pixels[y * page.width + x] = 25;
	};
	const lines = try findLines(testing.allocator, page);
	defer testing.allocator.free(lines);
	try testing.expect(anyLineCovers(lines, catchword.x + 2, catchword.y + 10));
}

test "lines set so tightly that ascenders and descenders touch are still separated" {
	// Each 20-px line has a dense core (x-height) and sparse ascender and
	// descender rows; with no blank row between lines they form one band whose
	// row profile still dips deeply between lines. A normally leaded paragraph
	// below gives the line height.
	const page = try blankPage(testing.allocator, 600, 420);
	defer page.deinit(testing.allocator);
	var text: [11]Box = undefined;
	for (&text, 0..) |*b, i| {
		const top: u32 = if (i < 7) @intCast(40 + 20 * i) else @intCast(240 + 32 * (i - 7));
		b.* = .{ .x = 30, .y = top, .width = 500, .height = 20 };
		for (b.y..b.y + b.height) |y| for (b.x..b.x + b.width) |x| {
			const row = y - b.y;
			const core = row >= 4 and row < 16;
			const stroke = (x - b.x) % 6 < 2;
			const tall = (x - b.x + 18 * i) % 42 < 2;
			if (stroke and (core or tall)) page.pixels[y * page.width + x] = 30;
		};
	}
	const lines = try findLines(testing.allocator, page);
	defer testing.allocator.free(lines);
	try testing.expectEqual(text.len, lines.len);
	for (text, lines) |t, l| try expectNear(t, l, 5);
}

test "a large heading whose ascender rows are sparse stays one line" {
	// A 60-px heading over 20-px body lines: its top third holds only the
	// ascenders and its bottom sixth only descenders, both well below the
	// valley threshold, but neither side of such a cut holds a line body.
	const page = try blankPage(testing.allocator, 700, 300);
	defer page.deinit(testing.allocator);
	const heading: Box = .{ .x = 30, .y = 30, .width = 605, .height = 60 };
	for (heading.y..heading.y + heading.height) |y| for (heading.x..heading.x + heading.width) |x| {
		const row = y - heading.y;
		const body = row >= 20 and row < 50;
		const stroke = (x - heading.x) % 15 < 5;
		const tall = (x - heading.x) % 90 < 5;
		if (stroke and (body or tall)) page.pixels[y * page.width + x] = 30;
	};
	const body = [_]Box{ .{ .x = 30, .y = 130, .width = 600, .height = 20 }, .{ .x = 30, .y = 162, .width = 580, .height = 20 }, .{ .x = 30, .y = 194, .width = 600, .height = 20 }, .{ .x = 30, .y = 226, .width = 590, .height = 20 } };
	for (body) |b| drawLine(page, b);
	const lines = try findLines(testing.allocator, page);
	defer testing.allocator.free(lines);
	try testing.expectEqual(@as(usize, 1 + body.len), lines.len);
	try expectNear(heading, lines[0], 5);
	for (body, lines[1..]) |b, l| try expectNear(b, l, 5);
}
test "a short dense body is cut off only across a clean valley" {
	// Two dense bodies of 12 and 14 rows at line height 30 (more than a third,
	// less than half) joined by eight rows of valley. Lines joined by long
	// strokes leave a valley of at most a twelfth of their ink (Corneille 1664,
	// desRoches 1585); a line with marks above it (BHL Trudy 0158) or plate
	// labels leave a fifth to a half, and cutting them splits one line in two.
	const w: u32 = 400;
	const h: u32 = 44;
	const ink = try testing.allocator.alloc(bool, w * h);
	defer testing.allocator.free(ink);
	var analyzer: Analyzer = .{ .allocator = testing.allocator, .width = w, .ink = ink, .line_height = 30 };
	const r: Region = .{ .x0 = 0, .y0 = 5, .x1 = w, .y1 = 39 };
	for ([_]u32{ 20, 60 }) |valley_period| {
		@memset(ink, false);
		for (5..39) |y| for (20..380) |x| {
			const period: usize = if (y >= 17 and y < 25) valley_period else 6;
			if (x % period < 2) ink[y * w + x] = true;
		};
		const cut = analyzer.lineCut(r, 1);
		// 36 of 120 ink pixels in the valley rows: kept whole; 12 of 120: cut.
		if (valley_period == 20) try testing.expectEqual(@as(?u32, null), cut) else try testing.expect(cut != null and cut.? >= 17 and cut.? < 25);
	}
}

test "a dense body is measured against its typical rows, not one heavy row" {
	// Racine 1676 0049: below a clean valley, each line's x-height band holds
	// 520-1,150 ink pixels a row but one row 1,626, so rows with half that
	// peak made only short runs at the band's top and bottom and the band
	// (three lines, too tall for one) was dropped as a picture. Two bodies of
	// 16 rows at line height 30, every 3rd column inked, each with one row
	// inked throughout, and six rows of sparse ascenders above the first and
	// descenders below the second.
	const w: u32 = 400;
	const h: u32 = 52;
	const ink = try testing.allocator.alloc(bool, w * h);
	defer testing.allocator.free(ink);
	@memset(ink, false);
	var analyzer: Analyzer = .{ .allocator = testing.allocator, .width = w, .ink = ink, .line_height = 30 };
	for (2..50) |y| for (20..380) |x| {
		const body = (y >= 8 and y < 24) or (y >= 28 and y < 44);
		const heavy = y == 22 or y == 42;
		if (if (body) x % 3 == 0 or heavy else (y < 8 or y >= 44) and x % 12 == 0) ink[y * w + x] = true;
	};
	const cut = analyzer.lineCut(.{ .x0 = 0, .y0 = 2, .x1 = w, .y1 = 50 }, 1);
	try testing.expect(cut != null and cut.? >= 24 and cut.? <= 28);
}

test "a band is cut at a line gap when its lowest row lies under a short line" {
	// vd-sbb durrgeda 51: a running head, a short line, then four lines of
	// dense Fraktur in one band too tall for a line. Its lowest row within the
	// middle half was in the gap under the head, which holds more than half
	// the head's ink, so the band was refused a cut and dropped; the gaps
	// between the text lines would have qualified. A narrow head (20 ink
	// pixels a row), 12 pixels in the gap under it, two lines of 120 with 40
	// between them, at line height 30.
	const w: u32 = 400;
	const h: u32 = 64;
	const ink = try testing.allocator.alloc(bool, w * h);
	defer testing.allocator.free(ink);
	@memset(ink, false);
	var analyzer: Analyzer = .{ .allocator = testing.allocator, .width = w, .ink = ink, .line_height = 30 };
	for (0..h) |y| for (20..380) |x| {
		const on = if (y < 12) x >= 180 and x < 240 and x % 3 == 0 else if (y < 18) x % 30 == 0 else if (y >= 40 and y < 44) x % 9 == 0 else x % 3 == 0;
		if (on) ink[y * w + x] = true;
	};
	const cut = analyzer.lineCut(.{ .x0 = 0, .y0 = 0, .x1 = w, .y1 = h }, Analyzer.max_cut_candidates);
	// One try (splitTallLines) keeps the box whole.
	try testing.expectEqual(@as(?u32, null), analyzer.lineCut(.{ .x0 = 0, .y0 = 0, .x1 = w, .y1 = h }, 1));
	try testing.expect(cut != null and cut.? >= 40 and cut.? < 44);
}

test "line height is measured from text rows, not from the many short runs of picture hatching" {
	// Eighteen text lines 24 rows tall beside a picture of horizontal hatching: 4-row
	// strokes 3 rows apart, which make far more row runs than the text does
	// (NOD page a086: estimate 9 against lines about 36 tall), though fewer
	// rows. A page that is mostly such a picture is a known limit.
	const w: u32 = 1200;
	const h: u32 = 800;
	const ink = try testing.allocator.alloc(bool, w * h);
	defer testing.allocator.free(ink);
	@memset(ink, false);
	for (0..18) |line| for (40 + line * 40..64 + line * 40) |y| for (20..500) |x| {
		if (x % 6 < 2) ink[y * w + x] = true;
	};
	var y: usize = 20;
	while (y + 4 < 780) : (y += 7) for (y..y + 4) |yy| for (560..860) |x| {
		ink[yy * w + x] = true;
	};
	const column_sums = try testing.allocator.alloc(u32, ink.len + w);
	defer testing.allocator.free(column_sums);
	var analyzer: Analyzer = .{ .allocator = testing.allocator, .width = w, .ink = ink, .line_height = 0 };
	analyzer.sumColumns(column_sums);
	// The plain median is fooled; 4 rows is still a plausible line height for
	// an 800-row page, so the first estimate keeps it.
	const first = try estimateLineHeight(testing.allocator, &analyzer, .{ .x0 = 0, .y0 = 0, .x1 = w, .y1 = h }, null);
	try testing.expect(first < 10);
	// The refined pass gets its cap from the first estimate, made before the
	// picture was erased (right on a086: 23).
	const estimate = try estimateLineHeight(testing.allocator, &analyzer, .{ .x0 = 0, .y0 = 0, .x1 = w, .y1 = h }, refine_line_multiple * 24);
	try testing.expect(estimate >= 20 and estimate <= 28);
}

test "on a high-resolution scan, paper grain does not shrink the line height and cut lines into words" {
	// Twenty lines 80 rows tall, as a 17th-century page scanned at high
	// resolution, with 4-pixel grain on the paper. The grain makes far more
	// short row runs than the text (OCR17plus and OCR-D VD pages: first
	// estimate 8-17 against lines of 84-171), and the refined estimate was
	// capped at four first estimates, below a text line.
	const allocator = testing.allocator;
	const page = try blankPage(allocator, 2400, 3000);
	defer page.deinit(allocator);
	var truth: [20]Box = undefined;
	for (&truth, 0..) |*b, i| {
		b.* = .{ .x = 300, .y = @intCast(200 + i * 130), .width = 1800, .height = 80 };
		drawLine(page, b.*);
	}
	var prng = std.Random.DefaultPrng.init(17);
	const random = prng.random();
	for (0..2000) |_| {
		const x = random.uintLessThan(u32, page.width - 4);
		const y = random.uintLessThan(u32, page.height - 4);
		for (y..y + 4) |yy| @memset(page.pixels[yy * page.width + x ..][0..4], 60);
	}
	const lines = try findLines(allocator, page);
	defer allocator.free(lines);
	var found: usize = 0;
	for (truth) |t| {
		for (lines) |l| {
			if (l.width >= t.width / 2 and l.y + l.height / 2 >= t.y and l.y + l.height / 2 < t.y + t.height) {
				found += 1;
				break;
			}
		}
	}
	try testing.expectEqual(truth.len, found);
}

test "a zone one or two lines tall is measured by its lines" {
	// UNLV pages are read zone by zone; a zone can be one line, so no cap
	// relative to the region may fall below a line.
	const allocator = testing.allocator;
	for ([_]u32{ 1, 2 }) |count| {
		const page = try blankPage(allocator, 700, 20 + count * 45);
		defer page.deinit(allocator);
		for (0..count) |i| drawLine(page, .{ .x = 20, .y = @intCast(10 + i * 45), .width = 600, .height = 30 });
		const lines = try findLines(allocator, page);
		defer allocator.free(lines);
		try testing.expectEqual(@as(usize, count), lines.len);
		for (lines, 0..) |l, i| try expectNear(.{ .x = 20, .y = @intCast(10 + i * 45), .width = 600, .height = 30 }, l, 6);
	}
	// Four lines 40 tall in a zone 220 tall, with a few specks: the specks' short
	// runs must not set the measure because the lines are taller than 1/8 of it.
	const zone = try blankPage(allocator, 700, 220);
	defer zone.deinit(allocator);
	for (0..4) |i| drawLine(zone, .{ .x = 20, .y = @intCast(10 + i * 52), .width = 600, .height = 40 });
	for ([_]u32{ 30, 200, 400, 650 }) |x| for (48..52) |y| @memset(zone.pixels[y * zone.width + x ..][0..4], 30);
	const four = try findLines(allocator, zone);
	defer allocator.free(four);
	try testing.expectEqual(@as(usize, 4), four.len);
}


test "a block of tightly set lines whose gaps strokes cross is cut into its lines, not dropped" {
	// Dense italic (Corneille 1664, OCR17plus): descenders and ascenders cross
	// every gap, so no gap falls under the band-wide valley threshold and the
	// block came out as one band over four lines tall, which was dropped as
	// a picture: ten lines of the page went missing.
	const allocator = testing.allocator;
	const page = try blankPage(allocator, 700, 900);
	defer page.deinit(allocator);
	var truth: [16]Box = undefined;
	for (0..10) |i| truth[i] = .{ .x = 20, .y = @intCast(20 + i * 50), .width = 600, .height = 36 };
	for (0..6) |i| truth[10 + i] = .{ .x = 20, .y = @intCast(540 + i * 40), .width = 600, .height = 36 };
	for (truth) |t| {
		// Ascender and descender rows sparse, the x-height body dense.
		for (t.y..t.y + t.height) |y| for (t.x..t.x + t.width) |x| {
			const row = y - t.y;
			const body = row >= 8 and row < 28;
			if ((x - t.x) % (if (body) @as(usize, 6) else 12) < 2) page.pixels[y * page.width + x] = 30;
		};
	}
	// Strokes crossing each gap of the tight block.
	for (0..5) |i| for (576 + i * 40..580 + i * 40) |y| for (20..620) |x| {
		if ((x - 20) % 8 < 2) page.pixels[y * page.width + x] = 30;
	};
	const lines = try findLines(allocator, page);
	defer allocator.free(lines);
	var found: usize = 0;
	for (truth) |t| {
		for (lines) |l| {
			const mid = l.y + l.height / 2;
			if (mid >= t.y and mid < t.y + t.height and l.height < t.height * 3 / 2) {
				found += 1;
				break;
			}
		}
	}
	try testing.expectEqual(truth.len, found);
}

test "a dashed column rule does not merge the columns" {
	const page = try blankPage(testing.allocator, 700, 300);
	defer page.deinit(testing.allocator);
	const left = [_]Box{ .{ .x = 20, .y = 40, .width = 290, .height = 20 }, .{ .x = 20, .y = 72, .width = 290, .height = 20 }, .{ .x = 20, .y = 104, .width = 250, .height = 20 }, .{ .x = 20, .y = 136, .width = 280, .height = 20 } };
	const right = [_]Box{ .{ .x = 370, .y = 40, .width = 300, .height = 20 }, .{ .x = 370, .y = 72, .width = 290, .height = 20 }, .{ .x = 370, .y = 104, .width = 300, .height = 20 }, .{ .x = 370, .y = 136, .width = 260, .height = 20 } };
	for (left) |b| drawLine(page, b);
	for (right) |b| drawLine(page, b);
	// A dashed rule in the 60-px gutter: 6 px dashes every 10 px.
	for (20..280) |y| for (339..341) |x| {
		if (y % 10 < 6) page.pixels[y * page.width + x] = 20;
	};
	const lines = try findLines(testing.allocator, page);
	defer testing.allocator.free(lines);
	try testing.expectEqual(@as(usize, 8), lines.len);
	for (left, lines[0..4]) |t, l| try expectNear(t, l, 6);
	for (right, lines[4..8]) |t, l| try expectNear(t, l, 6);
}

test "a faint column rule left in fragments over several columns does not merge the columns" {
	// BHL Conchologia: rule removal leaves a faint gutter rule as specks in
	// scattered columns (1204, 1207, 1209-1211, 1214 on page 0326) with empty
	// columns between; the bridge stopped at the first empty one, the gutter
	// pieces on either side were narrower than a column gap, and the columns
	// were read as merged lines.
	const page = try blankPage(testing.allocator, 640, 300);
	defer page.deinit(testing.allocator);
	const left = [_]Box{ .{ .x = 20, .y = 40, .width = 290, .height = 20 }, .{ .x = 20, .y = 72, .width = 290, .height = 20 }, .{ .x = 20, .y = 104, .width = 250, .height = 20 }, .{ .x = 20, .y = 136, .width = 280, .height = 20 } };
	const right = [_]Box{ .{ .x = 350, .y = 40, .width = 270, .height = 20 }, .{ .x = 350, .y = 72, .width = 260, .height = 20 }, .{ .x = 350, .y = 104, .width = 270, .height = 20 }, .{ .x = 350, .y = 136, .width = 240, .height = 20 } };
	for (left) |b| drawLine(page, b);
	for (right) |b| drawLine(page, b);
	// Gutter 310-350: 15 px clear, rule fragments in 325-333, 16 px clear.
	for (20..280) |y| for ([_]u32{ 325, 328, 330, 331, 333 }) |x| {
		if ((y + x * 3) % 12 < 5) page.pixels[y * page.width + x] = 20;
	};
	const lines = try findLines(testing.allocator, page);
	defer testing.allocator.free(lines);
	try testing.expectEqual(@as(usize, 8), lines.len);
	for (left, lines[0..4]) |t, l| try expectNear(t, l, 6);
	for (right, lines[4..8]) |t, l| try expectNear(t, l, 6);
}

test "countInk counts like a plain loop for every length and offset" {
	var cells: [200]bool = undefined;
	var prng = std.Random.DefaultPrng.init(7);
	for (&cells) |*c| c.* = prng.random().boolean();
	for (0..cells.len) |start| for (start..cells.len + 1) |end| {
		var expected: u32 = 0;
		for (cells[start..end]) |c| expected += @intFromBool(c);
		try testing.expectEqual(expected, countInk(cells[start..end]));
	};
}

// The integral-image Sauvola the sliding windows replaced, kept as the
// reference they must match bit for bit.
/// Test reference: Sauvola thresholds from integral images.
const ReferenceThresholding = struct {
	page: Gray,
	sums: []const u64,
	squares: []const u64,
	half: usize,
	ink: []bool,

	fn rows(self: ReferenceThresholding, start: usize, end: usize) void {
		const w: usize = self.page.width;
		const h: usize = self.page.height;
		for (start..end) |y| {
			const y0 = y -| self.half;
			const y1 = @min(h, y + self.half + 1);
			for (0..w) |x| {
				const x0 = x -| self.half;
				const x1 = @min(w, x + self.half + 1);
				const n: f64 = @floatFromInt((y1 - y0) * (x1 - x0));
				const s = boxSum(self.sums, w + 1, x0, y0, x1, y1);
				const q = boxSum(self.squares, w + 1, x0, y0, x1, y1);
				const mean = @as(f64, @floatFromInt(s)) / n;
				const variance = @max(0, @as(f64, @floatFromInt(q)) / n - mean * mean);
				const threshold = mean * (1 + sauvola_k * (@sqrt(variance) / sauvola_r - 1));
				self.ink[y * w + x] = @as(f64, @floatFromInt(self.page.pixels[y * w + x])) <= threshold;
			}
		}
	}
};

fn referenceInkMask(allocator: Allocator, page: Gray, threads: usize) Allocator.Error![]bool {
	const w: usize = page.width;
	const h: usize = page.height;
	const half: usize = std.math.clamp(@min(w, h) / 40, 7, 37);
	// Integral images with a zero row and column in front.
	const sums = try allocator.alloc(u64, (w + 1) * (h + 1));
	defer allocator.free(sums);
	const squares = try allocator.alloc(u64, (w + 1) * (h + 1));
	defer allocator.free(squares);
	@memset(sums[0 .. w + 1], 0);
	@memset(squares[0 .. w + 1], 0);
	for (0..h) |y| {
		var row_sum: u64 = 0;
		var row_squares: u64 = 0;
		sums[(y + 1) * (w + 1)] = 0;
		squares[(y + 1) * (w + 1)] = 0;
		for (0..w) |x| {
			const p: u64 = page.pixels[y * w + x];
			row_sum += p;
			row_squares += p * p;
			sums[(y + 1) * (w + 1) + x + 1] = sums[y * (w + 1) + x + 1] + row_sum;
			squares[(y + 1) * (w + 1) + x + 1] = squares[y * (w + 1) + x + 1] + row_squares;
		}
	}
	const ink = try allocator.alloc(bool, w * h);
	parallel.forRanges(h, threads, ReferenceThresholding{ .page = page, .sums = sums, .squares = squares, .half = half, .ink = ink }, ReferenceThresholding.rows);
	return ink;
}

test "sliding-window Sauvola matches the integral-image reference bit for bit" {
	var prng = std.Random.DefaultPrng.init(11);
	const random = prng.random();
	for ([_][2]u32{ .{ 1, 1 }, .{ 3, 50 }, .{ 50, 3 }, .{ 17, 17 }, .{ 300, 200 }, .{ 640, 97 }, .{ 129, 1500 } }) |size| for ([_]usize{ 1, 3, 0 }) |threads| {
		const page = try Gray.init(testing.allocator, size[0], size[1]);
		defer page.deinit(testing.allocator);
		// Paper with dark strokes and noise, so thresholds vary.
		for (page.pixels, 0..) |*p, i| p.* = if (i % 7 < 2) random.intRangeAtMost(u8, 0, 90) else random.intRangeAtMost(u8, 150, 255);
		const expected = try referenceInkMask(testing.allocator, page, 1);
		defer testing.allocator.free(expected);
		const actual = try inkMaskThreaded(testing.allocator, page, threads);
		defer testing.allocator.free(actual);
		try testing.expectEqualSlices(bool, expected, actual);
	};
}
