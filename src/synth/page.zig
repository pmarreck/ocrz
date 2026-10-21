//! Synthetic page composer with exact layout ground truth: flows source
//! paragraphs into one to three columns with headings, headers, footers and
//! page numbers, rendering each word with the line renderer, and records for
//! every printed line its ink box, baseline, text, column, reading-order index,
//! paragraph, role, whether it ends its paragraph and what kind of line-end
//! hyphen it carries. Pure: fonts, text and a seeded random source in, pixels
//! and truth out.
const std = @import("std");
const Allocator = std.mem.Allocator;
const Random = std.Random;
const Gray = @import("ocrz").image.Gray;
const render = @import("render");
const degrade = @import("degrade");

pub const Role = enum { body, heading, header, footer, page_number };

/// Whether the paragraph goes on after this line (on the next line, column or
/// page) or ends with it. Furniture (headers, footers, page numbers) always ends.
pub const End = enum { continues, ends };

/// The line-end hyphen: none; soft, inserted by the composer to break a word
/// (a dehyphenator should remove it); or hard, a real hyphen of the source
/// text (a compound such as "well-known") that happened to fall at the line end.
pub const Hyphen = enum { none, soft, hard };

pub const Point = struct { x: f32, y: f32 };

/// Pixel box: columns x..x+width-1 and rows y..y+height-1.
pub const Box = struct { x: u32, y: u32, width: u32, height: u32 };

/// Baseline samples per line, evenly spaced across the line's ink width
/// (collinear on an undamaged page, curved after binding curvature).
pub const baseline_points = 5;

pub const Line = struct {
	/// Reading-order index, 0..lines.len-1.
	order: u32,
	role: Role,
	/// Index into Truth.columns; null for furniture spanning the text block.
	column: ?u8,
	/// Index of the source paragraph; null for furniture.
	paragraph: ?u32,
	end: End,
	hyphen: Hyphen,
	/// Tight box of the line's ink (every pixel darker than paper).
	box: Box,
	baseline: [baseline_points]Point,
	/// Polygon around the ink: baseline_points along the top edge left to
	/// right, then as many along the bottom edge right to left (pixel
	/// centers). A rectangle on an undamaged page; mapped point by point
	/// through skew and curvature, so it stays oriented with the text where
	/// the axis-aligned box cannot.
	outline: [2 * baseline_points]Point,
	/// The text as printed, single-spaced, including a soft hyphen if any.
	text: []const u8,
};

/// A position in the source: paragraph index, word index within it, and a
/// byte offset into that word (nonzero when a page ends inside a broken word).
pub const Cursor = struct { paragraph: u32 = 0, word: u32 = 0, byte: u32 = 0 };

/// Page-level damage applied after composition (see page_damage.zig); all
/// zero on an undamaged page. Recorded so results can be split by stratum.
pub const Damage = struct {
	skew: f32 = 0,
	curl: f32 = 0,
	crease: bool = false,
	stains: u8 = 0,
	lighting: bool = false,
	shadow: bool = false,
	show_through: f32 = 0,
	blur: f32 = 0,
	noise: f32 = 0,
};

pub const format_name = "ocrz-page-truth";
pub const format_version = 1;

/// Ground truth for one page. Lines are stored in reading order.
pub const Truth = struct {
	format: []const u8 = format_name,
	version: u32 = format_version,
	width: u32,
	height: u32,
	/// Body text pixel height (ascent to descent).
	body_size: f32,
	/// Body column rectangles, left to right.
	columns: []Box,
	lines: []Line,
	/// Source span set on this page: start inclusive, end exclusive.
	start: Cursor,
	end: Cursor,
	damage: Damage = .{},
	/// File name of the body font, set by the tool that generates the page
	/// (borrowed: not freed by deinit). Empty when unknown.
	font: []const u8 = "",
	/// Whether the body face is monospaced (typewriter-like spacing).
	monospace: bool = false,

	/// Frees what compose allocated (not for decoded truth, which an arena owns).
	pub fn deinit(self: Truth, allocator: Allocator) void {
		for (self.lines) |l| allocator.free(l.text);
		allocator.free(self.lines);
		allocator.free(self.columns);
	}
};

/// A source paragraph: normalized text (single spaces, no newlines).
pub const Paragraph = struct { text: []const u8, heading: bool = false };

pub const Fonts = struct {
	body: *const render.Font,
	/// Bold face for headings; without one, headings get synthetic bold (ink spread).
	bold: ?*const render.Font = null,
};

/// Ranges the composer samples from. Probabilities are per page.
pub const Spec = struct {
	width: u32 = 1275,
	height: u32 = 1650,
	min_columns: u8 = 1,
	max_columns: u8 = 3,
	/// Gap between columns in pixels.
	min_gap: u32 = 24,
	max_gap: u32 = 80,
	/// Side margins as a fraction of page width; top and bottom of page height.
	min_margin: f32 = 0.05,
	max_margin: f32 = 0.11,
	/// Body text pixel height; lowered when a column would be narrower than
	/// `min_column_ems` of it.
	min_body_size: f32 = 22,
	max_body_size: f32 = 34,
	min_column_ems: f32 = 12,
	justified: f32 = 0.5,
	hyphenate: f32 = 0.6,
	header: f32 = 0.6,
	footer: f32 = 0.5,
	roman: f32 = 0.25,
	page_number: u32 = 1,
	/// Running head printed in the header (empty: page number only).
	running_head: []const u8 = "",
	/// Running foot printed in the footer (empty: none).
	footer_text: []const u8 = "",
};

pub const Composed = struct {
	image: Gray,
	truth: Truth,

	pub fn deinit(self: Composed, allocator: Allocator) void {
		self.image.deinit(allocator);
		self.truth.deinit(allocator);
	}
};

pub const ComposeError = render.RenderError || error{ LineTooTall, InvalidSpec };

fn between(random: Random, lo: f32, hi: f32) f32 {
	return lo + (hi - lo) * random.float(f32);
}

fn chance(random: Random, probability: f32) bool {
	return random.float(f32) < probability;
}

/// Page geometry and typography sampled once per page.
const Layout = struct {
	size: f32,
	pitch: f32,
	ascent: u32,
	space: f32,
	justified: bool,
	hyphenate: bool,
	indent: f32,
	paragraph_space: f32,
	heading_size: f32,
	heading_bold: bool,
	heading_centered: bool,
};

/// One run of text placed on a line: its rendered image (dark ink on white,
/// with `pad` pixels of padding) and where its pen starts.
const Run = struct { image: Gray, pen_x: f32, pad: u32, baseline_row: u32 };

/// A rendered line not yet placed vertically: runs, plus the ink extent of the
/// whole line relative to its baseline (top is negative: above the baseline).
const Rendered = struct {
	runs: std.ArrayList(Run) = .empty,
	ink_left: i64 = std.math.maxInt(i64),
	ink_right: i64 = std.math.minInt(i64),
	ink_top: i64 = std.math.maxInt(i64),
	ink_bottom: i64 = std.math.minInt(i64),

	fn deinit(self: *Rendered, allocator: Allocator) void {
		for (self.runs.items) |r| r.image.deinit(allocator);
		self.runs.deinit(allocator);
	}

	fn hasInk(self: *const Rendered) bool {
		return self.ink_left <= self.ink_right;
	}
};

/// Render `text` at `size` (synthetic bold by a one-pixel ink spread when no
/// bold face is given) and add it to `line` with its pen at `pen_x`.
fn addRun(allocator: Allocator, line: *Rendered, font: *const render.Font, fake_bold: bool, text: []const u8, size: f32, pen_x: f32) ComposeError!void {
	const pad: u32 = @as(u32, @intFromFloat(@ceil(size / 4))) + 2;
	const image = try render.renderLine(allocator, font, text, .{ .pixel_height = size, .padding = pad });
	errdefer image.deinit(allocator);
	if (fake_bold) try degrade.inkSpread(allocator, image, 1, 1);
	const baseline_row = pad + render.baselineOffset(font, size);
	const left: i64 = @as(i64, @intFromFloat(@round(pen_x))) - pad;
	for (0..image.height) |y| for (0..image.width) |x| {
		if (image.pixels[y * image.width + x] == 255) continue;
		const px = left + @as(i64, @intCast(x));
		const py = @as(i64, @intCast(y)) - baseline_row;
		line.ink_left = @min(line.ink_left, px);
		line.ink_right = @max(line.ink_right, px);
		line.ink_top = @min(line.ink_top, py);
		line.ink_bottom = @max(line.ink_bottom, py);
	};
	try line.runs.append(allocator, .{ .image = image, .pen_x = pen_x, .pad = pad, .baseline_row = baseline_row });
}

/// Darken the page with each run of `line`, its baseline on page row `baseline`.
fn stamp(page: Gray, line: *const Rendered, baseline: i64) void {
	for (line.runs.items) |r| {
		const left: i64 = @as(i64, @intFromFloat(@round(r.pen_x))) - r.pad;
		const top: i64 = baseline - r.baseline_row;
		for (0..r.image.height) |y| for (0..r.image.width) |x| {
			const v = r.image.pixels[y * r.image.width + x];
			if (v == 255) continue;
			const px = left + @as(i64, @intCast(x));
			const py = top + @as(i64, @intCast(y));
			if (px < 0 or py < 0 or px >= page.width or py >= page.height) continue;
			const i = @as(usize, @intCast(py)) * page.width + @as(usize, @intCast(px));
			page.pixels[i] = @min(page.pixels[i], v);
		};
	}
}

/// A line break decision: the pieces set on the line (slices of source words),
/// the line-end hyphen, and where the next line resumes.
const Break = struct {
	pieces: std.ArrayList([]const u8) = .empty,
	hyphen: Hyphen = .none,
	next_word: u32,
	next_byte: u32,
	ends: bool,
	natural_width: f32 = 0,

	fn deinit(self: *Break, allocator: Allocator) void {
		self.pieces.deinit(allocator);
	}
};

const Measure = struct {
	allocator: Allocator,
	font: *const render.Font,
	size: f32,

	fn width(self: Measure, text: []const u8) ComposeError!f32 {
		return render.textAdvance(self.font, text, self.size);
	}

	fn hyphenated(self: Measure, prefix: []const u8) ComposeError!f32 {
		return try self.width(prefix) + try self.width("-");
	}
};

/// Shortest word parts on either side of an inserted hyphen, and the shortest
/// word the composer will hyphenate.
const min_hyphen_prefix = 2;
const min_hyphen_suffix = 3;
const min_hyphenated_word = 6;

/// Longest prefix of `piece` ending in one of its own hyphens (with a letter or
/// digit before and something after) whose width fits in `room`.
fn hardSplit(m: Measure, piece: []const u8, room: f32) ComposeError!?usize {
	var k = piece.len - 1;
	while (k > 0) : (k -= 1) {
		// Never leave the next line starting with punctuation ("--," breaks before nothing).
		if (piece[k] != '-' or piece[k + 1 ..].len == 0 or (piece[k + 1] < 0x80 and !std.ascii.isAlphanumeric(piece[k + 1]))) continue;
		if (!std.ascii.isAlphanumeric(piece[k - 1]) and piece[k - 1] != '-') continue;
		if (try m.width(piece[0 .. k + 1]) <= room) return k + 1;
	}
	return null;
}

/// Longest prefix where a soft hyphen may go and `prefix-` fits in `room`:
/// between two letters, with enough letters on both sides. When `forced`
/// (a word wider than the whole line), any codepoint boundary will do.
fn softSplit(m: Measure, piece: []const u8, room: f32, forced: bool) ComposeError!?usize {
	if (!forced) {
		var letters: usize = 0;
		for (piece) |ch| {
			if (std.ascii.isAlphabetic(ch)) letters += 1;
		}
		if (letters < min_hyphenated_word) return null;
	}
	var k = piece.len - 1;
	while (k > 0) : (k -= 1) {
		if (forced) {
			if (piece[k] & 0xC0 == 0x80) continue;
		} else {
			if (k < min_hyphen_prefix or piece.len - k < min_hyphen_suffix) continue;
			var ok = true;
			for (piece[k - min_hyphen_prefix .. k + min_hyphen_suffix]) |ch| ok = ok and std.ascii.isAlphabetic(ch);
			if (!ok) continue;
		}
		if (try m.hyphenated(piece[0..k]) <= room) return k;
	}
	return null;
}

/// Greedy first-fit line breaking of `words` from (word, byte) into `avail`
/// pixels. A word that does not fit is broken after one of its own hyphens
/// when possible (a hard hyphen), else hyphenated between letters when the
/// page hyphenates (a soft hyphen), else moved to the next line. A word wider
/// than an empty line is always split.
fn breakLine(m: Measure, words: []const []const u8, word: u32, byte: u32, avail: f32, space: f32, hyphenate: bool) ComposeError!Break {
	var b: Break = .{ .next_word = word, .next_byte = byte, .ends = false };
	errdefer b.deinit(m.allocator);
	var w = word;
	var offset = byte;
	while (w < words.len) {
		const piece = words[w][offset..];
		const gap: f32 = if (b.pieces.items.len > 0) space else 0;
		const need = try m.width(piece);
		if (b.natural_width + gap + need <= avail) {
			try b.pieces.append(m.allocator, piece);
			b.natural_width += gap + need;
			w += 1;
			offset = 0;
			continue;
		}
		const room = avail - b.natural_width - gap;
		const empty = b.pieces.items.len == 0;
		if (try hardSplit(m, piece, room)) |k| {
			try b.pieces.append(m.allocator, piece[0..k]);
			b.natural_width += gap + try m.width(piece[0..k]);
			b.hyphen = .hard;
			offset += @intCast(k);
		} else if (if (hyphenate or empty) try softSplit(m, piece, room, false) else null) |k| {
			try b.pieces.append(m.allocator, piece[0..k]);
			b.natural_width += gap + try m.hyphenated(piece[0..k]);
			b.hyphen = .soft;
			offset += @intCast(k);
		} else if (empty) {
			if (try softSplit(m, piece, room, true)) |k| {
				try b.pieces.append(m.allocator, piece[0..k]);
				b.natural_width += try m.hyphenated(piece[0..k]);
				b.hyphen = .soft;
				offset += @intCast(k);
			} else {
				// Not even one character fits: set the piece anyway and overhang.
				try b.pieces.append(m.allocator, piece);
				b.natural_width += need;
				w += 1;
				offset = 0;
			}
		}
		break;
	}
	b.next_word = w;
	b.next_byte = offset;
	b.ends = w == words.len;
	return b;
}

/// The printed text of a break: pieces joined by single spaces, plus "-" for a soft hyphen.
fn breakText(allocator: Allocator, b: *const Break) Allocator.Error![]u8 {
	var out: std.ArrayList(u8) = .empty;
	errdefer out.deinit(allocator);
	for (b.pieces.items, 0..) |p, i| {
		if (i > 0) try out.append(allocator, ' ');
		try out.appendSlice(allocator, p);
	}
	if (b.hyphen == .soft) try out.append(allocator, '-');
	return out.toOwnedSlice(allocator);
}

/// Lowest multiple of a body line kept between the header or footer and the body.
const furniture_gap_lines = 1.2;
/// Justified lines stay ragged when the stretch would exceed this many spaces per gap.
const max_stretch_spaces = 4;

const Composer = struct {
	allocator: Allocator,
	random: Random,
	fonts: Fonts,
	spec: Spec,
	page: Gray,
	lines: std.ArrayList(Line) = .empty,
	layout: Layout,

	fn deinit(self: *Composer) void {
		for (self.lines.items) |l| self.allocator.free(l.text);
		self.lines.deinit(self.allocator);
	}

	fn record(self: *Composer, line: *const Rendered, baseline: i64, text: []u8, fields: Line) Allocator.Error!void {
		errdefer self.allocator.free(text);
		const left: u32 = @intCast(line.ink_left);
		const right: u32 = @intCast(line.ink_right);
		var l = fields;
		l.text = text;
		l.box = .{ .x = left, .y = @intCast(baseline + line.ink_top), .width = right - left + 1, .height = @intCast(line.ink_bottom - line.ink_top + 1) };
		const y: f32 = @floatFromInt(baseline);
		const x0: f32 = @floatFromInt(left);
		const x1: f32 = @floatFromInt(right);
		const top: f32 = @floatFromInt(l.box.y);
		const bottom: f32 = @floatFromInt(l.box.y + l.box.height - 1);
		for (0..baseline_points) |i| {
			const t = @as(f32, @floatFromInt(i)) / (baseline_points - 1);
			l.baseline[i] = .{ .x = x0 + t * (x1 - x0), .y = y };
			l.outline[i] = .{ .x = x0 + t * (x1 - x0), .y = top };
			l.outline[baseline_points + i] = .{ .x = x1 - t * (x1 - x0), .y = bottom };
		}
		try self.lines.append(self.allocator, l);
	}

	/// Set one line of furniture text at `x`, sitting on `baseline`.
	fn furniture(self: *Composer, text: []const u8, size: f32, x: f32, baseline: i64, role: Role) ComposeError!void {
		var line: Rendered = .{};
		defer line.deinit(self.allocator);
		try addRun(self.allocator, &line, self.fonts.body, false, text, size, x);
		if (!line.hasInk()) return;
		stamp(self.page, &line, baseline);
		const owned = try self.allocator.dupe(u8, text);
		try self.record(&line, baseline, owned, .{ .order = 0, .role = role, .column = null, .paragraph = null, .end = .ends, .hyphen = .none, .box = undefined, .baseline = undefined, .outline = undefined, .text = undefined });
	}

	fn width(self: *Composer, text: []const u8, size: f32) ComposeError!f32 {
		return render.textAdvance(self.fonts.body, text, size);
	}
};

const PageNumberPlace = enum { none, header_outer, footer_center, footer_outer };

/// Compose one page from `source`, starting at `start`, until the columns are
/// full or the source ends. The page is white paper with dark ink; `truth`
/// lists every line in reading order: header items left to right, body
/// columns left to right and top to bottom, footer items left to right.
pub fn compose(allocator: Allocator, random: Random, fonts: Fonts, spec: Spec, source: []const Paragraph, start: Cursor) ComposeError!Composed {
	if (spec.min_columns < 1 or spec.min_columns > spec.max_columns or spec.min_gap > spec.max_gap or spec.width < 64 or spec.height < 64) return error.InvalidSpec;
	const page = try Gray.init(allocator, spec.width, spec.height);
	errdefer page.deinit(allocator);
	@memset(page.pixels, 255);

	const w: f32 = @floatFromInt(spec.width);
	const h: f32 = @floatFromInt(spec.height);
	const columns_n: u32 = random.intRangeAtMost(u32, spec.min_columns, spec.max_columns);
	const gap: u32 = random.intRangeAtMost(u32, spec.min_gap, spec.max_gap);
	const margin_x: u32 = @intFromFloat(@round(w * between(random, spec.min_margin, spec.max_margin)));
	const margin_top: f32 = h * between(random, spec.min_margin, spec.max_margin);
	const margin_bottom: f32 = h * between(random, spec.min_margin, spec.max_margin);
	const text_width = spec.width - 2 * margin_x;
	if (text_width <= (columns_n - 1) * gap) return error.InvalidSpec;
	const column_width = (text_width - (columns_n - 1) * gap) / columns_n;
	var size = between(random, spec.min_body_size, spec.max_body_size);
	size = @min(size, @as(f32, @floatFromInt(column_width)) / spec.min_column_ems);
	const leading = between(random, 1.15, 1.45);
	const indented = random.boolean();
	var layout: Layout = .{
		.size = size,
		.pitch = size * leading,
		.ascent = render.baselineOffset(fonts.body, size),
		.space = render.spaceAdvance(fonts.body, size),
		.justified = chance(random, spec.justified),
		.hyphenate = chance(random, spec.hyphenate),
		.indent = if (indented) size * between(random, 1, 2.5) else 0,
		.paragraph_space = 0,
		.heading_size = size * between(random, 1.25, 1.8),
		.heading_bold = random.boolean(),
		.heading_centered = random.boolean(),
	};
	layout.paragraph_space = layout.pitch * (if (indented) between(random, 0, 0.4) else between(random, 0.4, 1.0));

	var c: Composer = .{ .allocator = allocator, .random = random, .fonts = fonts, .spec = spec, .page = page, .layout = layout };
	defer c.deinit();

	// Furniture: running head and page number above the body, running foot below.
	const has_header = chance(random, spec.header);
	const has_footer = chance(random, spec.footer);
	const recto = random.boolean();
	var place: PageNumberPlace = .none;
	if (has_header) place = .header_outer;
	if (has_footer and (place == .none or random.boolean())) place = if (random.boolean()) .footer_center else .footer_outer;
	var number_buf: [48]u8 = undefined;
	var numeral_buf: [24]u8 = undefined;
	const numeral = if (chance(random, spec.roman) and spec.page_number >= 1 and spec.page_number < 4000)
		roman(&numeral_buf, spec.page_number, random.boolean())
	else
		std.fmt.bufPrint(&numeral_buf, "{d}", .{spec.page_number}) catch unreachable;
	const number_text = if (random.uintLessThan(u8, 4) == 0) std.fmt.bufPrint(&number_buf, "- {s} -", .{numeral}) catch unreachable else numeral;
	const furniture_size = size * between(random, 0.8, 1.0);
	const left_edge: f32 = @floatFromInt(margin_x);
	const right_edge: f32 = @floatFromInt(margin_x + text_width);

	var body_top: f32 = margin_top;
	var body_bottom: f32 = h - margin_bottom;
	const furniture_ascent: f32 = @floatFromInt(render.baselineOffset(fonts.body, furniture_size));
	if (has_header) {
		const baseline: i64 = @intFromFloat(@round(margin_top + furniture_ascent));
		const show_number = place == .header_outer;
		const number_w = if (show_number) try c.width(number_text, furniture_size) else 0;
		const head = spec.running_head;
		if (head.len > 0) {
			const head_w = try c.width(head, furniture_size);
			// Running head at the inner side or centered, page number at the outer side.
			var x: f32 = if (random.boolean()) (left_edge + right_edge - head_w) / 2 else if (recto) left_edge else right_edge - head_w;
			const number_left = if (recto) right_edge - number_w else left_edge;
			const clear = furniture_size;
			if (show_number and x < number_left + number_w + clear and number_left < x + head_w + clear) x = if (recto) left_edge else right_edge - head_w;
			if (!show_number or x + head_w + clear <= number_left or number_left + number_w + clear <= x)
				try c.furniture(head, furniture_size, x, baseline, .header);
		}
		if (show_number) try c.furniture(number_text, furniture_size, if (recto) right_edge - number_w else left_edge, baseline, .page_number);
		body_top = margin_top + furniture_ascent + layout.pitch * furniture_gap_lines + size;
	}
	const header_count = c.lines.items.len;
	if (has_footer) {
		const baseline: i64 = @intFromFloat(@round(h - margin_bottom));
		const foot = spec.footer_text;
		var items: usize = 0;
		const number_w = try c.width(number_text, furniture_size);
		const number_x = switch (place) {
			.footer_center => (left_edge + right_edge - number_w) / 2,
			.footer_outer => if (recto) right_edge - number_w else left_edge,
			else => 0,
		};
		const number_shown = place == .footer_center or place == .footer_outer;
		if (foot.len > 0) {
			const foot_w = try c.width(foot, furniture_size);
			const x = if (recto) left_edge else right_edge - foot_w;
			const clear = furniture_size;
			if (!number_shown or x + foot_w + clear <= number_x or number_x + number_w + clear <= x) {
				try c.furniture(foot, furniture_size, x, baseline, .footer);
				items += 1;
			}
		}
		if (number_shown) {
			try c.furniture(number_text, furniture_size, number_x, baseline, .page_number);
			items += 1;
		}
		if (items > 0) body_bottom = h - margin_bottom - furniture_ascent - layout.pitch * furniture_gap_lines;
	}
	// Footer lines were appended after the header ones; keep them aside so body lines come between.
	var footer_lines: std.ArrayList(Line) = .empty;
	defer {
		for (footer_lines.items) |l| allocator.free(l.text);
		footer_lines.deinit(allocator);
	}
	try footer_lines.appendSlice(allocator, c.lines.items[header_count..]);
	c.lines.items.len = header_count;
	sortByX(c.lines.items);
	sortByX(footer_lines.items);

	const top: u32 = @intFromFloat(@ceil(body_top));
	const bottom: u32 = @intFromFloat(@floor(body_bottom));
	if (bottom <= top + @as(u32, @intFromFloat(layout.pitch * 2))) return error.InvalidSpec;
	const columns = try allocator.alloc(Box, columns_n);
	errdefer allocator.free(columns);
	for (columns, 0..) |*col, i| col.* = .{ .x = margin_x + @as(u32, @intCast(i)) * (column_width + gap), .y = top, .width = column_width, .height = bottom - top };

	const end = try flowBody(&c, columns, source, start);

	const lines = try allocator.alloc(Line, c.lines.items.len + footer_lines.items.len);
	@memcpy(lines[0..c.lines.items.len], c.lines.items);
	@memcpy(lines[c.lines.items.len..], footer_lines.items);
	for (lines, 0..) |*l, i| l.order = @intCast(i);
	c.lines.items.len = 0;
	footer_lines.items.len = 0;
	return .{ .image = page, .truth = .{
		.width = spec.width,
		.height = spec.height,
		.body_size = size,
		.columns = columns,
		.lines = lines,
		.start = start,
		.end = end,
		.monospace = isMonospaced(fonts.body),
	} };
}

fn sortByX(lines: []Line) void {
	std.mem.sort(Line, lines, {}, struct {
		fn lt(_: void, a: Line, b: Line) bool {
			return a.box.x < b.box.x;
		}
	}.lt);
}

/// Flow paragraphs into the columns top to bottom, left to right. Each line is
/// rendered before it is placed, so it can be pushed down until its ink clears
/// the line above (boxes never overlap) and moved to the next column when its
/// ink would cross the column bottom. Returns where the source resumes.
fn flowBody(c: *Composer, columns: []const Box, source: []const Paragraph, start: Cursor) ComposeError!Cursor {
	const allocator = c.allocator;
	const lay = c.layout;
	var cursor = start;
	var column: usize = 0;
	var y: f32 = @floatFromInt(columns[0].y); // top of the next line's body
	var previous_bottom: i64 = @as(i64, columns[0].y) - 1;
	var at_column_top = true;
	var words: std.ArrayList([]const u8) = .empty;
	defer words.deinit(allocator);
	while (cursor.paragraph < source.len) {
		const para = source[cursor.paragraph];
		words.clearRetainingCapacity();
		var it = std.mem.tokenizeScalar(u8, para.text, ' ');
		while (it.next()) |word| try words.append(allocator, word);
		if (words.items.len == 0 or cursor.word >= words.items.len) {
			cursor = .{ .paragraph = cursor.paragraph + 1 };
			continue;
		}
		const size = if (para.heading) lay.heading_size else lay.size;
		const pitch = if (para.heading) lay.heading_size * 1.2 else lay.pitch;
		const font = if (para.heading) (c.fonts.bold orelse c.fonts.body) else c.fonts.body;
		const fake_bold = para.heading and lay.heading_bold and c.fonts.bold == null;
		const m: Measure = .{ .allocator = allocator, .font = font, .size = size };
		const space = render.spaceAdvance(font, size);
		const ascent: f32 = @floatFromInt(render.baselineOffset(font, size));
		var fresh = cursor.word == 0 and cursor.byte == 0;
		if (fresh and !at_column_top) y += if (para.heading) lay.pitch * 0.8 else lay.paragraph_space;
		while (true) {
			const col = columns[column];
			const col_x: f32 = @floatFromInt(col.x);
			const col_w: f32 = @floatFromInt(col.width);
			const indent: f32 = if (fresh and !para.heading) lay.indent else 0;
			var b = try breakLine(m, words.items, cursor.word, cursor.byte, col_w - indent, space, lay.hyphenate and !para.heading);
			defer b.deinit(allocator);
			var line: Rendered = .{};
			defer line.deinit(allocator);
			// Horizontal placement: justified stretch, centered heading, or flush left.
			var stretch: f32 = 0;
			const slack = col_w - indent - b.natural_width;
			if (!para.heading and lay.justified and !b.ends and b.pieces.items.len > 1) {
				stretch = slack / @as(f32, @floatFromInt(b.pieces.items.len - 1));
				if (stretch > max_stretch_spaces * space) stretch = 0;
			}
			var pen = col_x + indent + (if (para.heading and lay.heading_centered) @max(0, slack / 2) else 0);
			for (b.pieces.items, 0..) |piece, i| {
				const last = i + 1 == b.pieces.items.len;
				const run_text = if (last and b.hyphen == .soft) try std.mem.concat(allocator, u8, &.{ piece, "-" }) else piece;
				defer if (last and b.hyphen == .soft) allocator.free(run_text);
				try addRun(allocator, &line, font, fake_bold, run_text, size, pen);
				pen += try m.width(run_text) + space + stretch;
			}
			if (!line.hasInk()) return error.LineTooTall;
			// Vertical placement: nominal baseline, pushed down to clear the previous line's ink.
			var baseline: i64 = @intFromFloat(@round(y + ascent));
			baseline = @max(baseline, previous_bottom + 1 - line.ink_top);
			if (baseline + line.ink_bottom >= @as(i64, col.y + col.height)) {
				if (at_column_top) return error.LineTooTall;
				column += 1;
				if (column == columns.len) return cursor;
				y = @floatFromInt(columns[column].y);
				previous_bottom = @as(i64, columns[column].y) - 1;
				at_column_top = true;
				continue;
			}
			stamp(c.page, &line, baseline);
			const text = try breakText(allocator, &b);
			try c.record(&line, baseline, text, .{
				.order = 0,
				.role = if (para.heading) .heading else .body,
				.column = @intCast(column),
				.paragraph = cursor.paragraph,
				.end = if (b.ends) .ends else .continues,
				.hyphen = b.hyphen,
				.box = undefined,
				.baseline = undefined,
				.outline = undefined,
				.text = undefined,
			});
			previous_bottom = baseline + line.ink_bottom;
			y = @as(f32, @floatFromInt(baseline)) - ascent + pitch;
			at_column_top = false;
			fresh = false;
			cursor.word = b.next_word;
			cursor.byte = b.next_byte;
			if (b.ends) {
				if (para.heading) y += lay.pitch * 0.3;
				cursor = .{ .paragraph = cursor.paragraph + 1 };
				break;
			}
		}
	}
	return cursor;
}

/// Whether a font file name names a weight lighter than Light (Thin,
/// Hairline, ExtraLight, UltraLight, and Fira's Hair, Two, Four and Eight), whose strokes can be thinner than a
/// pixel at body sizes and which books rarely set body text in.
pub fn isThinWeightName(name: []const u8) bool {
	// The style is what follows the last '-' ("Raleway-ThinItalic.ttf"); a
	// name without one has no style part ("Thinker.ttf").
	const dash = std.mem.lastIndexOfScalar(u8, name, '-') orelse return false;
	var buf: [64]u8 = undefined;
	const style = name[dash + 1 ..];
	const lower = std.ascii.lowerString(buf[0..@min(style.len, buf.len)], style[0..@min(style.len, buf.len)]);
	// Fira names its lightest weights Hair, Two, Four and Eight.
	for ([_][]const u8{ "thin", "hair", "extralight", "ultralight", "two", "four", "eight" }) |weight| {
		if (std.mem.startsWith(u8, lower, weight)) return true;
	}
	return false;
}

/// Whether every glyph has the same advance, judged by the narrowest and
/// widest lowercase letters.
pub fn isMonospaced(font: *const render.Font) bool {
	const size = 100;
	const narrow = render.textAdvance(font, "i", size) catch unreachable;
	const wide = render.textAdvance(font, "m", size) catch unreachable;
	return @abs(narrow - wide) < 0.5;
}

/// Roman numeral for 1..3999 in canonical subtractive form.
pub fn roman(buffer: []u8, n: u32, upper: bool) []const u8 {
	const values = [_]u32{ 1000, 900, 500, 400, 100, 90, 50, 40, 10, 9, 5, 4, 1 };
	const symbols = [_][]const u8{ "M", "CM", "D", "CD", "C", "XC", "L", "XL", "X", "IX", "V", "IV", "I" };
	var rest = n;
	var len: usize = 0;
	for (values, symbols) |v, s| {
		while (rest >= v) : (rest -= v) {
			for (s) |ch| {
				buffer[len] = if (upper) ch else std.ascii.toLower(ch);
				len += 1;
			}
		}
	}
	return buffer[0..len];
}

/// Truth as JSON (format documented in docs/synthetic-page-truth.md).
pub fn encodeTruth(allocator: Allocator, truth: Truth) Allocator.Error![]u8 {
	return std.json.Stringify.valueAlloc(allocator, truth, .{ .whitespace = .indent_1 });
}

pub const DecodeError = std.json.ParseError(std.json.Scanner) || error{UnsupportedFormat};

/// Parse truth JSON; the result's arena owns every slice.
pub fn decodeTruth(allocator: Allocator, bytes: []const u8) DecodeError!std.json.Parsed(Truth) {
	const parsed = try std.json.parseFromSlice(Truth, allocator, bytes, .{});
	if (!std.mem.eql(u8, parsed.value.format, format_name) or parsed.value.version != format_version) {
		parsed.deinit();
		return error.UnsupportedFormat;
	}
	return parsed;
}

// ── Tests ───────────────────────────────────────────────────────────

const testing = std.testing;
const serif_bytes = @embedFile("test_font_serif");

const test_source = [_]Paragraph{
	.{ .text = "Chapter One", .heading = true },
	.{ .text = "It was a bright cold day in April, and the clocks were striking thirteen. A well-known compositor once set this paragraph by hand, letter by letter, and justified every line with thin spaces cut from brass." },
	.{ .text = "The second paragraph is longer still, so that it must wrap across several lines of every column width the composer may choose; extraordinarily lengthy words such as incomprehensibilities and counterrevolutionaries invite hyphenation at line ends." },
	.{ .text = "Short one." },
	.{ .text = "Notes on Method", .heading = true },
	.{ .text = "Self-evident truths, mother-in-law jokes and twenty-five well-tempered clavier pieces give the line breaker many real hyphens to break after, which a dehyphenator must keep rather than remove." },
	.{ .text = "The quick brown fox jumps over the lazy dog. Pack my box with five dozen liquor jugs. How vexingly quick daft zebras jump! Sphinx of black quartz, judge my vow. The five boxing wizards jump quickly." },
	.{ .text = "Again and again the same text returns, because a page needs more words than a test wants to write out by hand, and repetition costs nothing here." },
} ** 6;

fn testFonts(font: *const render.Font) Fonts {
	return .{ .body = font };
}

fn composeTest(seed: u64, spec: Spec) !Composed {
	const font = try render.Font.init(serif_bytes);
	var prng = std.Random.DefaultPrng.init(seed);
	return compose(testing.allocator, prng.random(), .{ .body = &font }, spec, &test_source, .{});
}

fn boxesOverlap(a: Box, b: Box) bool {
	return a.x < b.x + b.width and b.x < a.x + a.width and a.y < b.y + b.height and b.y < a.y + a.height;
}

const small_spec: Spec = .{ .width = 900, .height = 1100, .min_body_size = 18, .max_body_size = 26, .running_head = "A RUNNING HEAD", .footer_text = "Printed for testing" };

test "reading order is a permutation and follows header, columns top to bottom, footer" {
	for (0..12) |seed| {
		const page = try composeTest(seed, small_spec);
		defer page.deinit(testing.allocator);
		const lines = page.truth.lines;
		try testing.expect(lines.len > 10);
		const seen = try testing.allocator.alloc(bool, lines.len);
		defer testing.allocator.free(seen);
		@memset(seen, false);
		for (lines) |l| {
			try testing.expect(l.order < lines.len);
			try testing.expect(!seen[l.order]);
			seen[l.order] = true;
		}
		// Sorted by order: furniture of the header first, footer last, body by column then height.
		const sorted = try testing.allocator.dupe(Line, lines);
		defer testing.allocator.free(sorted);
		std.mem.sort(Line, sorted, {}, struct {
			fn lt(_: void, a: Line, b: Line) bool {
				return a.order < b.order;
			}
		}.lt);
		var phase: u8 = 0; // 0 header, 1 body, 2 footer
		var last_column: u8 = 0;
		var last_bottom: u32 = 0;
		for (sorted) |l| {
			const p: u8 = if (l.column != null) 1 else if (l.box.y < page.truth.columns[0].y) 0 else 2;
			try testing.expect(p >= phase);
			phase = p;
			if (l.column) |c| {
				if (c != last_column) {
					try testing.expect(c > last_column);
					last_column = c;
				} else try testing.expect(l.box.y >= last_bottom);
				last_bottom = l.box.y + l.box.height;
			}
		}
	}
}

test "no two line boxes overlap and every line lies inside its column" {
	for (0..12) |seed| {
		const page = try composeTest(seed, small_spec);
		defer page.deinit(testing.allocator);
		const t = page.truth;
		for (t.lines, 0..) |a, i| for (t.lines[i + 1 ..]) |b| {
			if (boxesOverlap(a.box, b.box)) {
				std.debug.print("seed {d}: '{s}' overlaps '{s}'\n", .{ seed, a.text, b.text });
				return error.TestUnexpectedResult;
			}
		};
		// Glyph bearings may overhang the measured column by a fraction of an em.
		const slack: u32 = @intFromFloat(@ceil(0.15 * t.body_size));
		for (t.lines) |l| {
			const c = l.column orelse continue;
			const col = t.columns[c];
			try testing.expect(l.box.x + slack >= col.x);
			try testing.expect(l.box.x + l.box.width <= col.x + col.width + slack);
			try testing.expect(l.box.y >= col.y);
			try testing.expect(l.box.y + l.box.height <= col.y + col.height);
		}
	}
}

test "line boxes are the tight ink boxes: all ink is inside a box and every box edge touches ink" {
	for (0..6) |seed| {
		const page = try composeTest(seed, small_spec);
		defer page.deinit(testing.allocator);
		const img = page.image;
		for (0..img.height) |y| for (0..img.width) |x| {
			if (img.at(@intCast(x), @intCast(y)) == 255) continue;
			var inside = false;
			for (page.truth.lines) |l| {
				if (x >= l.box.x and x < l.box.x + l.box.width and y >= l.box.y and y < l.box.y + l.box.height) inside = true;
			}
			if (!inside) {
				std.debug.print("seed {d}: stray ink at {d},{d}\n", .{ seed, x, y });
				return error.TestUnexpectedResult;
			}
		};
		for (page.truth.lines) |l| {
			const b = l.box;
			var top = false;
			var bottom = false;
			var left = false;
			var right = false;
			for (b.x..b.x + b.width) |x| {
				top = top or img.at(@intCast(x), b.y) < 255;
				bottom = bottom or img.at(@intCast(x), b.y + b.height - 1) < 255;
			}
			for (b.y..b.y + b.height) |y| {
				left = left or img.at(b.x, @intCast(y)) < 255;
				right = right or img.at(b.x + b.width - 1, @intCast(y)) < 255;
			}
			try testing.expect(top and bottom and left and right);
		}
	}
}

/// The body text the truth says was set, rebuilt from line texts alone:
/// a soft hyphen is removed and the word joined, a hard hyphen kept and
/// joined, other line ends become a space; paragraphs are separated by '\n'.
fn flowText(allocator: Allocator, truth: Truth) ![]u8 {
	var out: std.ArrayList(u8) = .empty;
	errdefer out.deinit(allocator);
	var previous: ?Line = null;
	for (truth.lines) |l| {
		if (l.paragraph == null) continue;
		if (previous) |p| {
			if (p.paragraph.? != l.paragraph.?) {
				try out.append(allocator, '\n');
			} else if (p.hyphen == .soft) {
				out.items.len -= 1; // the inserted hyphen
			} else if (p.hyphen == .none) try out.append(allocator, ' ');
		}
		try out.appendSlice(allocator, l.text);
		previous = l;
	}
	// A word broken across the page end: its rest is on the next page.
	if (previous) |p| if (p.hyphen == .soft) {
		out.items.len -= 1;
	};
	return out.toOwnedSlice(allocator);
}

/// Source text between two cursors, in the same shape as flowText.
fn sourceSpan(allocator: Allocator, source: []const Paragraph, from: Cursor, to: Cursor) ![]u8 {
	var out: std.ArrayList(u8) = .empty;
	errdefer out.deinit(allocator);
	var p = from.paragraph;
	while (p <= to.paragraph and p < source.len) : (p += 1) {
		var words: std.ArrayList([]const u8) = .empty;
		defer words.deinit(allocator);
		var it = std.mem.splitScalar(u8, source[p].text, ' ');
		while (it.next()) |w| try words.append(allocator, w);
		const first_word = if (p == from.paragraph) from.word else 0;
		const first_byte = if (p == from.paragraph) from.byte else 0;
		const last_word = if (p == to.paragraph) to.word else @as(u32, @intCast(words.items.len));
		if (p == to.paragraph and to.word == 0 and to.byte == 0) break;
		if (out.items.len > 0) try out.append(allocator, '\n');
		var w = first_word;
		while (w < last_word) : (w += 1) {
			if (w > first_word) try out.append(allocator, ' ');
			try out.appendSlice(allocator, words.items[w][if (w == first_word) first_byte else 0..]);
		}
		if (p == to.paragraph and to.byte > 0) {
			if (last_word > first_word) try out.append(allocator, ' ');
			try out.appendSlice(allocator, words.items[to.word][if (to.word == first_word) first_byte else 0..to.byte]);
		}
	}
	return out.toOwnedSlice(allocator);
}

test "concatenated truth text equals the source span, soft hyphens removed and hard ones kept" {
	var softs: usize = 0;
	var hards: usize = 0;
	for (0..24) |seed| {
		const page = try composeTest(seed, small_spec);
		defer page.deinit(testing.allocator);
		const flowed = try flowText(testing.allocator, page.truth);
		defer testing.allocator.free(flowed);
		const expected = try sourceSpan(testing.allocator, &test_source, page.truth.start, page.truth.end);
		defer testing.allocator.free(expected);
		try testing.expectEqualStrings(expected, flowed);
		for (page.truth.lines) |l| {
			switch (l.hyphen) {
				.soft => {
					softs += 1;
					try testing.expect(std.mem.endsWith(u8, l.text, "-"));
				},
				.hard => {
					hards += 1;
					try testing.expect(std.mem.endsWith(u8, l.text, "-"));
				},
				.none => {},
			}
			if (l.end == .ends) try testing.expect(l.hyphen == .none);
		}
	}
	// Both kinds actually occur, so the check above is not vacuous.
	try testing.expect(softs > 0);
	try testing.expect(hards > 0);
}

test "a page continues where the previous one ended" {
	const font = try render.Font.init(serif_bytes);
	var prng = std.Random.DefaultPrng.init(5);
	const first = try compose(testing.allocator, prng.random(), .{ .body = &font }, small_spec, &test_source, .{});
	defer first.deinit(testing.allocator);
	const second = try compose(testing.allocator, prng.random(), .{ .body = &font }, small_spec, &test_source, first.truth.end);
	defer second.deinit(testing.allocator);
	try testing.expectEqualDeep(first.truth.end, second.truth.start);
	const flowed = try flowText(testing.allocator, second.truth);
	defer testing.allocator.free(flowed);
	const expected = try sourceSpan(testing.allocator, &test_source, second.truth.start, second.truth.end);
	defer testing.allocator.free(expected);
	try testing.expectEqualStrings(expected, flowed);
}

test "on an undamaged page the outline runs along the top and bottom edges of the box" {
	const page = try composeTest(9, small_spec);
	defer page.deinit(testing.allocator);
	for (page.truth.lines) |l| {
		const left: f32 = @floatFromInt(l.box.x);
		const right: f32 = @floatFromInt(l.box.x + l.box.width - 1);
		const top: f32 = @floatFromInt(l.box.y);
		const bottom: f32 = @floatFromInt(l.box.y + l.box.height - 1);
		for (0..baseline_points) |i| {
			const t = @as(f32, @floatFromInt(i)) / (baseline_points - 1);
			try testing.expectEqual(Point{ .x = left + t * (right - left), .y = top }, l.outline[i]);
			try testing.expectEqual(Point{ .x = right - t * (right - left), .y = bottom }, l.outline[baseline_points + i]);
		}
	}
}

test "same seed gives the same page; different seeds differ" {
	const a = try composeTest(42, small_spec);
	defer a.deinit(testing.allocator);
	const b = try composeTest(42, small_spec);
	defer b.deinit(testing.allocator);
	const c = try composeTest(43, small_spec);
	defer c.deinit(testing.allocator);
	try testing.expectEqualSlices(u8, a.image.pixels, b.image.pixels);
	try testing.expectEqualDeep(a.truth, b.truth);
	try testing.expect(!std.mem.eql(u8, a.image.pixels, c.image.pixels));
}

test "column count and gaps respect the requested ranges, and every count occurs" {
	var counts = [_]usize{0} ** 4;
	for (0..30) |seed| {
		const page = try composeTest(seed, .{ .width = 1100, .height = 900, .min_columns = 2, .max_columns = 3, .min_gap = 30, .max_gap = 50, .min_body_size = 16, .max_body_size = 20 });
		defer page.deinit(testing.allocator);
		const cols = page.truth.columns;
		try testing.expect(cols.len >= 2 and cols.len <= 3);
		counts[cols.len] += 1;
		for (cols[0 .. cols.len - 1], cols[1..]) |l, r| {
			const gap = r.x - (l.x + l.width);
			try testing.expect(gap >= 30 and gap <= 50);
			try testing.expectEqual(l.width, r.width);
		}
		for (page.truth.lines) |l| if (l.column) |c| try testing.expect(c < cols.len);
	}
	try testing.expect(counts[2] > 0 and counts[3] > 0);
}

test "roles: headings, headers, footers and page numbers appear with the right properties" {
	var seen = [_]usize{0} ** 5;
	var roman_numbers: usize = 0;
	for (0..24) |seed| {
		var spec = small_spec;
		spec.page_number = 14;
		const page = try composeTest(seed, spec);
		defer page.deinit(testing.allocator);
		for (page.truth.lines) |l| {
			seen[@intFromEnum(l.role)] += 1;
			switch (l.role) {
				.body, .heading => try testing.expect(l.column != null and l.paragraph != null),
				.header, .footer, .page_number => {
					try testing.expect(l.column == null and l.paragraph == null and l.end == .ends);
				},
			}
			if (l.role == .heading) try testing.expect(test_source[l.paragraph.?].heading);
			if (l.role == .body) try testing.expect(!test_source[l.paragraph.?].heading);
			if (l.role == .page_number) {
				if (std.mem.indexOf(u8, l.text, "14") == null) {
					try testing.expect(std.mem.indexOf(u8, l.text, "xiv") != null or std.mem.indexOf(u8, l.text, "XIV") != null);
					roman_numbers += 1;
				}
			}
		}
	}
	for (seen) |n| try testing.expect(n > 0);
	try testing.expect(roman_numbers > 0);
}

test "headings are set larger than body text" {
	for (0..8) |seed| {
		const page = try composeTest(seed, small_spec);
		defer page.deinit(testing.allocator);
		var heading_height: u32 = 0;
		var body_height: u32 = 0;
		for (page.truth.lines) |l| {
			// Capital-height comparison: tallest line box of each role.
			if (l.role == .heading) heading_height = @max(heading_height, l.box.height);
			if (l.role == .body) body_height = @max(body_height, l.box.height);
		}
		if (heading_height > 0) try testing.expect(heading_height > body_height);
	}
}

test "roman numerals: canonical forms round-trip over 1..3999" {
	var buf: [32]u8 = undefined;
	try testing.expectEqualStrings("xiv", roman(&buf, 14, false));
	try testing.expectEqualStrings("MCMXCIV", roman(&buf, 1994, true));
	try testing.expectEqualStrings("MMMCMXCIX", roman(&buf, 3999, true));
	try testing.expectEqualStrings("iv", roman(&buf, 4, false));
	// An independent decoder: sum values, subtracting a symbol smaller than its successor.
	var seen = std.StringHashMap(void).init(testing.allocator);
	defer {
		var it = seen.keyIterator();
		while (it.next()) |k| testing.allocator.free(k.*);
		seen.deinit();
	}
	for (1..4000) |n| {
		const r = roman(&buf, @intCast(n), true);
		var total: i64 = 0;
		for (r, 0..) |ch, i| {
			const v = romanValue(ch);
			const next = if (i + 1 < r.len) romanValue(r[i + 1]) else 0;
			total += if (v < next) -v else v;
		}
		try testing.expectEqual(@as(i64, @intCast(n)), total);
		try testing.expect(!seen.contains(r));
		try seen.put(try testing.allocator.dupe(u8, r), {});
	}
}

fn romanValue(ch: u8) i64 {
	return switch (ch) {
		'I' => 1,
		'V' => 5,
		'X' => 10,
		'L' => 50,
		'C' => 100,
		'D' => 500,
		'M' => 1000,
		else => 0,
	};
}

test "truth serialization round-trips exactly" {
	for (0..4) |seed| {
		const page = try composeTest(seed, small_spec);
		defer page.deinit(testing.allocator);
		var truth = page.truth;
		truth.damage = .{ .skew = 0.0123, .curl = 7.5, .crease = true, .stains = 2, .show_through = 0.2 };
		// Baselines with arbitrary floats, as damage produces them.
		const lines = try testing.allocator.dupe(Line, truth.lines);
		defer testing.allocator.free(lines);
		for (lines, 0..) |*l, i| l.baseline[2].y += @as(f32, @floatFromInt(i)) * 0.1 + 1.0 / 3.0;
		truth.lines = lines;
		const encoded = try encodeTruth(testing.allocator, truth);
		defer testing.allocator.free(encoded);
		const decoded = try decodeTruth(testing.allocator, encoded);
		defer decoded.deinit();
		try testing.expectEqualDeep(truth, decoded.value);
		// And encode(decode(y)) == y for the produced text.
		const again = try encodeTruth(testing.allocator, decoded.value);
		defer testing.allocator.free(again);
		try testing.expectEqualStrings(encoded, again);
	}
}

test "a proportional face is recorded as not monospaced" {
	const page = try composeTest(1, small_spec);
	defer page.deinit(testing.allocator);
	try testing.expect(!page.truth.monospace);
	const font = try render.Font.init(serif_bytes);
	try testing.expect(!isMonospaced(&font));
}

test "thin-weight classifier over a set of font file names" {
	const thin = [_][]const u8{ "Lato-Hairline.ttf", "Raleway-Thin.ttf", "Montserrat-ExtraLight.otf", "SourceSans3-ExtraLight.otf", "Overpass-UltraLight.ttf", "IBMPlexSans-ThinItalic.otf", "Roboto-Thin.ttf", "Cantarell-Thin.otf", "Fira-Extralight.otf", "FiraSans-TwoItalic.otf", "FiraSansCompressed-FourItalic.ttf", "FiraSans-Hair.otf", "FiraSansCondensed-EightItalic.otf" };
	const text_weights = [_][]const u8{ "FiraSans-Book.otf", "FiraSans-Regular.otf", "Lato-Regular.ttf", "Raleway-Light.ttf", "Montserrat-Bold.otf", "LiberationSerif-Regular.ttf", "EBGaramond-Medium.otf", "Merriweather-LightItalic.ttf", "Thinker.ttf", "RobotoSlab-Black.ttf" };
	for (thin) |n| try testing.expect(isThinWeightName(n));
	for (text_weights) |n| try testing.expect(!isThinWeightName(n));
}

test "decoding rejects other formats and versions" {
	try testing.expectError(error.UnsupportedFormat, decodeTruth(testing.allocator,
		\\{"format":"something-else","version":1,"width":1,"height":1,"body_size":1,"columns":[],"lines":[],"start":{"paragraph":0,"word":0,"byte":0},"end":{"paragraph":0,"word":0,"byte":0},"damage":{}}
	));
	try testing.expectError(error.UnsupportedFormat, decodeTruth(testing.allocator,
		\\{"format":"ocrz-page-truth","version":99,"width":1,"height":1,"body_size":1,"columns":[],"lines":[],"start":{"paragraph":0,"word":0,"byte":0},"end":{"paragraph":0,"word":0,"byte":0},"damage":{}}
	));
}
