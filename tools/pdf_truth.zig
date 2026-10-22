//! Born-digital PDF pages as training truth (private track): pure parsing of
//! poppler's text outputs (pdftotext -bbox-layout, pdffonts, pdfimages -list),
//! the per-document classifier (born-digital, scanned, scanned with an OCR
//! layer, no text) and the per-line filters that decide whether a text-layer
//! line is exact truth for its rendered crop. No I/O; tools/pdf_lines.zig and
//! tools/pdf-lines are the adapters.
const std = @import("std");
const ocrz = @import("ocrz");
const Allocator = std.mem.Allocator;
const Gray = ocrz.image.Gray;

/// Rectangle in PDF points, origin at the top left (pdftotext's convention).
pub const Box = struct {
	x0: f64,
	y0: f64,
	x1: f64,
	y1: f64,

	pub fn width(b: Box) f64 {
		return b.x1 - b.x0;
	}
	pub fn height(b: Box) f64 {
		return b.y1 - b.y0;
	}
};

pub const Word = struct { box: Box, text: []const u8 };
pub const Line = struct { box: Box, words: []const Word };
pub const Page = struct { width: f64, height: f64, lines: []const Line };

pub const ParseError = Allocator.Error || error{ NoPage, BadAttribute };

// ── pdftotext -bbox-layout ─────────────────────────────────────────

/// Value of attribute `name` inside one tag's text (`<line xMin="1" ...>`).
fn attribute(tag: []const u8, name: []const u8) ?[]const u8 {
	var from: usize = 0;
	while (std.mem.indexOfPos(u8, tag, from, name)) |at| {
		from = at + name.len;
		if (at > 0 and tag[at - 1] != ' ') continue;
		if (tag.len < from + 2 or tag[from] != '=' or tag[from + 1] != '"') continue;
		const start = from + 2;
		const end = std.mem.indexOfScalarPos(u8, tag, start, '"') orelse return null;
		return tag[start..end];
	}
	return null;
}

fn number(tag: []const u8, name: []const u8) error{BadAttribute}!f64 {
	const text = attribute(tag, name) orelse return error.BadAttribute;
	return std.fmt.parseFloat(f64, text) catch error.BadAttribute;
}

fn boxOf(tag: []const u8) error{BadAttribute}!Box {
	return .{ .x0 = try number(tag, "xMin"), .y0 = try number(tag, "yMin"), .x1 = try number(tag, "xMax"), .y1 = try number(tag, "yMax") };
}

/// XML character data with the five predefined entities and numeric
/// references decoded; an unknown or malformed reference is kept verbatim.
pub fn decodeEntities(arena: Allocator, text: []const u8) Allocator.Error![]const u8 {
	if (std.mem.indexOfScalar(u8, text, '&') == null) return text;
	var out: std.ArrayList(u8) = .empty;
	var buf: [4]u8 = undefined;
	var i: usize = 0;
	while (i < text.len) {
		if (text[i] == '&') if (std.mem.indexOfScalarPos(u8, text, i, ';')) |semi| if (entity(text[i + 1 .. semi], &buf)) |bytes| {
			try out.appendSlice(arena, bytes);
			i = semi + 1;
			continue;
		};
		try out.append(arena, text[i]);
		i += 1;
	}
	return out.items;
}

/// Bytes for one entity name (between & and ;), or null if it is not one.
fn entity(name: []const u8, buf: *[4]u8) ?[]const u8 {
	const named = [_]struct { []const u8, []const u8 }{ .{ "amp", "&" }, .{ "lt", "<" }, .{ "gt", ">" }, .{ "quot", "\"" }, .{ "apos", "'" } };
	for (named) |n| if (std.mem.eql(u8, name, n[0])) return n[1];
	if (name.len < 2 or name[0] != '#') return null;
	const hex = name[1] == 'x' or name[1] == 'X';
	const cp = std.fmt.parseInt(u21, name[if (hex) 2 else 1..], if (hex) 16 else 10) catch return null;
	const n = std.unicode.utf8Encode(cp, buf) catch return null;
	return buf[0..n];
}

/// The first page of pdftotext -bbox-layout XHTML: its size and every line
/// with its words, in the order pdftotext wrote them (its reading order).
pub fn parseBboxLayout(arena: Allocator, html: []const u8) ParseError!Page {
	const page_at = std.mem.indexOf(u8, html, "<page ") orelse return error.NoPage;
	const page_end = std.mem.indexOfScalarPos(u8, html, page_at, '>') orelse return error.NoPage;
	const page_tag = html[page_at..page_end];
	var page: Page = .{ .width = try number(page_tag, "width"), .height = try number(page_tag, "height"), .lines = &.{} };
	const stop = std.mem.indexOfPos(u8, html, page_end, "</page>") orelse html.len;
	var lines: std.ArrayList(Line) = .empty;
	var words: std.ArrayList(Word) = .empty;
	var line_box: ?Box = null;
	var i = page_end;
	while (std.mem.indexOfScalarPos(u8, html, i, '<')) |lt| {
		if (lt >= stop) break;
		const gt = std.mem.indexOfScalarPos(u8, html, lt, '>') orelse break;
		const tag = html[lt + 1 .. gt];
		i = gt + 1;
		if (std.mem.startsWith(u8, tag, "line ")) {
			line_box = try boxOf(tag);
			words = .empty;
		} else if (std.mem.startsWith(u8, tag, "word ")) {
			const close = std.mem.indexOfPos(u8, html, i, "</word>") orelse break;
			try words.append(arena, .{ .box = try boxOf(tag), .text = try decodeEntities(arena, html[i..close]) });
			i = close + "</word>".len;
		} else if (std.mem.eql(u8, tag, "/line")) {
			if (line_box) |b| try lines.append(arena, .{ .box = b, .words = words.items });
			line_box = null;
		}
	}
	page.lines = lines.items;
	return page;
}

// ── pdffonts ───────────────────────────────────────────────────────

pub const Font = struct { name: []const u8, kind: []const u8, encoding: []const u8, embedded: bool, unicode: bool };

/// Rows of pdffonts' table, sliced by the column widths its dashed rule
/// gives (font types such as "CID TrueType" contain spaces).
pub fn parseFonts(arena: Allocator, text: []const u8) Allocator.Error![]const Font {
	var fonts: std.ArrayList(Font) = .empty;
	var it = std.mem.splitScalar(u8, text, '\n');
	var cols: [8][2]usize = undefined;
	var ncols: usize = 0;
	while (it.next()) |line| {
		if (ncols == 0) {
			if (!std.mem.startsWith(u8, line, "---")) continue;
			var j: usize = 0;
			while (j < line.len and ncols < cols.len) {
				while (j < line.len and line[j] == ' ') j += 1;
				const start = j;
				while (j < line.len and line[j] == '-') j += 1;
				if (j > start) {
					cols[ncols] = .{ start, j };
					ncols += 1;
				}
			}
			if (ncols < 6) ncols = 0;
			continue;
		}
		if (std.mem.trim(u8, line, " \r").len == 0) continue;
		var field: [6][]const u8 = undefined;
		for (0..6) |c| {
			const a = @min(cols[c][0], line.len);
			const b = if (c + 1 < ncols) @min(cols[c + 1][0], line.len) else line.len;
			field[c] = std.mem.trim(u8, line[a..b], " \r");
		}
		try fonts.append(arena, .{ .name = field[0], .kind = field[1], .encoding = field[2], .embedded = std.mem.eql(u8, field[3], "yes"), .unicode = std.mem.eql(u8, field[5], "yes") });
	}
	return fonts.items;
}

/// Font name without a subset tag ("ABCDEF+Times-Roman" -> "Times-Roman").
pub fn baseFontName(name: []const u8) []const u8 {
	if (name.len > 7 and name[6] == '+') {
		for (name[0..6]) |c| if (c < 'A' or c > 'Z') return name;
		return name[7..];
	}
	return name;
}

/// Tesseract's and similar OCR engines' invisible text-layer font.
pub fn isOcrLayerFont(name: []const u8) bool {
	return std.ascii.indexOfIgnoreCase(baseFontName(name), "glyphless") != null;
}

// ── pdfimages -list ────────────────────────────────────────────────

pub const Image = struct { page: u32, kind: []const u8, width: u32, height: u32, x_ppi: f64, y_ppi: f64 };

/// Rows of pdfimages -list (columns: page num type width height color comp
/// bpc enc interp object-id(2) x-ppi y-ppi size ratio).
pub fn parseImages(arena: Allocator, text: []const u8) Allocator.Error![]const Image {
	var images: std.ArrayList(Image) = .empty;
	var it = std.mem.splitScalar(u8, text, '\n');
	while (it.next()) |line| {
		var tok = std.mem.tokenizeAny(u8, line, " \r");
		var f: [14][]const u8 = undefined;
		var n: usize = 0;
		while (tok.next()) |t| : (n += 1) {
			if (n == f.len) break;
			f[n] = t;
		}
		if (n < 14) continue;
		const page = std.fmt.parseInt(u32, f[0], 10) catch continue;
		try images.append(arena, .{
			.page = page,
			.kind = f[2],
			.width = std.fmt.parseInt(u32, f[3], 10) catch continue,
			.height = std.fmt.parseInt(u32, f[4], 10) catch continue,
			.x_ppi = std.fmt.parseFloat(f64, f[12]) catch continue,
			.y_ppi = std.fmt.parseFloat(f64, f[13]) catch continue,
		});
	}
	return images.items;
}

/// Share of the page area drawn as images or stencil masks (soft masks
/// excluded: they repeat their image's area), capped at 1.
pub fn imageCoverage(images: []const Image, page_width: f64, page_height: f64) f64 {
	if (page_width <= 0 or page_height <= 0) return 0;
	var area: f64 = 0;
	for (images) |im| {
		if (!std.mem.eql(u8, im.kind, "image") and !std.mem.eql(u8, im.kind, "stencil")) continue;
		if (im.x_ppi <= 0 or im.y_ppi <= 0) continue;
		area += (@as(f64, @floatFromInt(im.width)) / im.x_ppi * 72) * (@as(f64, @floatFromInt(im.height)) / im.y_ppi * 72);
	}
	return @min(1, area / (page_width * page_height));
}

// ── Classification ─────────────────────────────────────────────────

/// A page is image-backed when images cover this share of it (a scan).
pub const scan_coverage = 0.85;
/// A page carries text when its text layer has this many non-space characters.
pub const text_chars = 50;
/// Pages whose images cover this share are mostly figures: no lines taken.
pub const figure_coverage = 0.5;

/// Kinds of sampled page. `image_text` is text over a full-page image that
/// may be an invisible OCR layer; `text_on_image` is text shown to be drawn
/// over one (textVisible), as in illustrated books.
pub const PageKind = enum { text, image_text, text_on_image, image, empty };

/// `visible` is whether the page's text changes its rendering (null: not
/// measured); it only matters for text over a full-page image.
pub fn pageKind(chars: usize, coverage: f64, visible: ?bool) PageKind {
	const has_text = chars >= text_chars;
	if (coverage >= scan_coverage) {
		if (!has_text) return .image;
		return if (visible orelse false) .text_on_image else .image_text;
	}
	return if (has_text) .text else .empty;
}

/// Pixels whose levels differ by at least this much between the renders...
pub const visible_level = 64;
/// ...must make up this share of the page for its text to count as drawn.
pub const visible_share = 0.002;

/// Whether a page's text is drawn, from the page rendered with and without
/// text (Ghostscript -dFILTERTEXT): an OCR layer (render mode 3, or text
/// under the scan) leaves the two renders identical. Renders of different
/// sizes are not comparable and count as not visible.
pub fn textVisible(with_text: Gray, without_text: Gray) bool {
	if (with_text.width != without_text.width or with_text.height != without_text.height or with_text.pixels.len == 0) return false;
	var changed: usize = 0;
	for (with_text.pixels, without_text.pixels) |a, b| changed += @intFromBool(@abs(@as(i16, a) - b) >= visible_level);
	return @as(f64, @floatFromInt(changed)) >= visible_share * @as(f64, @floatFromInt(with_text.pixels.len));
}

pub const DocClass = enum {
	born_digital,
	scanned,
	scanned_ocr,
	no_text,

	pub fn label(c: DocClass) []const u8 {
		return switch (c) {
			.born_digital => "born-digital",
			.scanned => "scanned",
			.scanned_ocr => "scanned-ocr",
			.no_text => "no-text",
		};
	}
};

/// Counts of sampled pages by kind, plus whether any font is an OCR layer's.
pub const DocFacts = struct { text: u32 = 0, image_text: u32 = 0, text_on_image: u32 = 0, image: u32 = 0, empty: u32 = 0, ocr_font: bool = false };

/// Document class from its sampled pages. An OCR-layer font, or at least as
/// many scan-like pages (full-page images without drawn text) as pages with
/// drawn text, means a scan (with an OCR layer if most of those carry text);
/// otherwise drawn text makes it born-digital, provided at least a quarter
/// of the sample has it.
pub fn classify(f: DocFacts) DocClass {
	const sampled = f.text + f.image_text + f.text_on_image + f.image + f.empty;
	if (f.ocr_font) return .scanned_ocr;
	const backed = f.image_text + f.image;
	const drawn = f.text + f.text_on_image;
	if (backed > 0 and backed >= drawn) return if (f.image_text >= f.image) .scanned_ocr else .scanned;
	if (drawn > 0 and drawn * 4 >= sampled) return .born_digital;
	return .no_text;
}

// ── Line truth ─────────────────────────────────────────────────────

pub const Reject = enum {
	replacement,
	private_use,
	control,
	charset,
	short,
	height,
	aspect,
	bounds,
	word_order,
	overlap,
	no_ink,
	figure_page,
	no_text_page,
	page_geometry,
};

fn expansion(cp: u21) ?[]const u8 {
	return switch (cp) {
		0xFB00 => "ff",
		0xFB01 => "fi",
		0xFB02 => "fl",
		0xFB03 => "ffi",
		0xFB04 => "ffl",
		0xFB05, 0xFB06 => "st",
		0xA0, 0x2002...0x200A, 0x202F => " ",
		0xAD, 0x2010, 0x2011 => "-",
		0x200B...0x200D, 0xFEFF => "", // zero-width: nothing drawn
		else => null,
	};
}

/// Gap between words, as a share of the line height, below which pdftotext's
/// word break is a font change inside one word (faux small capitals, a
/// bracket in another font), not a space. A word space is about 0.25 em.
pub const space_gap = 0.1;

/// Line text from its words: a single space between words that are apart
/// (see space_gap), none between pieces of one word. Ligature code points
/// become their letters (the crop shows the ligature glyph, which reads as
/// them), no-break and fixed-width spaces become spaces, and soft and
/// non-breaking hyphens become hyphen-minus (a drawn soft hyphen is visible).
/// Invalid UTF-8 is kept byte for byte so textReject sees it.
pub fn lineText(arena: Allocator, line: Line) Allocator.Error![]const u8 {
	const words = line.words;
	var out: std.ArrayList(u8) = .empty;
	for (words, 0..) |w, i| {
		if (i > 0 and w.box.x0 - words[i - 1].box.x1 >= space_gap * line.box.height()) try out.append(arena, ' ');
		const view = std.unicode.Utf8View.init(w.text) catch {
			try out.appendSlice(arena, w.text);
			continue;
		};
		var it = view.iterator();
		while (it.nextCodepointSlice()) |s| {
			const cp = std.unicode.utf8Decode(s) catch unreachable;
			try out.appendSlice(arena, expansion(cp) orelse s);
		}
	}
	return out.items;
}

/// Why a line's text is not usable truth, or null. U+FFFD and private-use
/// code points mark unmapped glyphs; control characters mark broken
/// encodings; anything else outside the recognizer's alphabet cannot be a
/// label. Fewer than two non-space characters is too little to learn from.
pub fn textReject(text: []const u8) ?Reject {
	const view = std.unicode.Utf8View.init(text) catch return .replacement;
	var it = view.iterator();
	var visible: usize = 0;
	var worst: ?Reject = null;
	while (it.nextCodepoint()) |cp| {
		const r: ?Reject = switch (cp) {
			0xFFFD => .replacement,
			0xE000...0xF8FF, 0xF0000...0x10FFFF => .private_use,
			0...0x1F, 0x7F...0x9F => .control,
			else => if (ocrz.charset.classOf(cp) == null) .charset else null,
		};
		if (r) |reason| {
			if (worst == null or @intFromEnum(reason) < @intFromEnum(worst.?)) worst = reason;
		}
		if (cp != ' ') visible += 1;
	}
	if (worst) |w| return w;
	if (visible < 2) return .short;
	return null;
}

/// Smallest and largest plausible line heights in points.
pub const min_height_pt = 3.0;
pub const max_height_pt = 60.0;
/// Slack in points for box comparisons (rounding in poppler's output).
const slack = 0.5;

fn intersects(a: Box, b: Box) bool {
	return a.x0 < b.x1 - slack and b.x0 < a.x1 - slack and a.y0 < b.y1 - slack and b.y0 < a.y1 - slack;
}

/// Why line `index` of `page` has implausible geometry, or null: a height
/// outside [min_height_pt, max_height_pt], narrower than tall (vertical or
/// rotated text), outside the page, words out of left-to-right order, or a
/// box that overlaps another line's (drop caps, overprinted text).
pub fn geometryReject(page: Page, index: usize) ?Reject {
	const line = page.lines[index];
	const b = line.box;
	if (b.height() < min_height_pt or b.height() > max_height_pt) return .height;
	if (b.width() < b.height()) return .aspect;
	if (b.x0 < -slack or b.y0 < -slack or b.x1 > page.width + slack or b.y1 > page.height + slack) return .bounds;
	for (line.words[0..line.words.len -| 1], line.words[@min(1, line.words.len)..]) |w, next| {
		if (next.box.x0 < w.box.x1 - slack) return .word_order;
	}
	for (page.lines, 0..) |other, j| {
		if (j != index and intersects(b, other.box)) return .overlap;
	}
	return null;
}

/// Pixel rectangle of a crop.
pub const Rect = struct { x: u32, y: u32, width: u32, height: u32 };

/// Margins around a line, as shares of its height.
pub const margin_vertical = 0.2;
pub const margin_horizontal = 0.4;

/// Crop rectangle of line `index` in a page image of the given pixel size:
/// the line box plus margins, each margin shrunk to half the gap to the
/// nearest neighbouring line on that side so the crop holds no other line.
pub fn cropRect(page: Page, index: usize, image_width: u32, image_height: u32) Rect {
	const b = page.lines[index].box;
	var top = margin_vertical * b.height();
	var bottom = top;
	var left = margin_horizontal * b.height();
	var right = left;
	for (page.lines, 0..) |o, j| {
		if (j == index) continue;
		const box = o.box;
		const shares_columns = box.x0 < b.x1 and b.x0 < box.x1;
		const shares_rows = box.y0 < b.y1 and b.y0 < box.y1;
		if (shares_columns and box.y1 <= b.y0 + slack) top = @min(top, @max(0, (b.y0 - box.y1) / 2));
		if (shares_columns and box.y0 >= b.y1 - slack) bottom = @min(bottom, @max(0, (box.y0 - b.y1) / 2));
		if (shares_rows and box.x1 <= b.x0 + slack) left = @min(left, @max(0, (b.x0 - box.x1) / 2));
		if (shares_rows and box.x0 >= b.x1 - slack) right = @min(right, @max(0, (box.x0 - b.x1) / 2));
	}
	const sx = @as(f64, @floatFromInt(image_width)) / page.width;
	const sy = @as(f64, @floatFromInt(image_height)) / page.height;
	const x0 = std.math.clamp(@floor((b.x0 - left) * sx), 0, @as(f64, @floatFromInt(image_width)));
	const y0 = std.math.clamp(@floor((b.y0 - top) * sy), 0, @as(f64, @floatFromInt(image_height)));
	const x1 = std.math.clamp(@ceil((b.x1 + right) * sx), x0, @as(f64, @floatFromInt(image_width)));
	const y1 = std.math.clamp(@ceil((b.y1 + bottom) * sy), y0, @as(f64, @floatFromInt(image_height)));
	return .{ .x = @intFromFloat(x0), .y = @intFromFloat(y0), .width = @intFromFloat(x1 - x0), .height = @intFromFloat(y1 - y0) };
}

/// Darkest pixel a line crop must reach, and the share of its pixels that
/// must be at least that dark, for its text to count as drawn.
pub const ink_level = 128;
pub const min_ink_share = 0.003;

/// .no_ink when a crop holds no visible text: invisible text (render mode
/// 3), white-on-white or text hidden under an opaque object. The check reads
/// the rendered pixels, not the text layer, so a text layer cannot vouch for itself.
pub fn inkReject(crop: Gray) ?Reject {
	if (crop.pixels.len == 0) return .no_ink;
	return if (ocrz.image.darkShare(crop, ink_level) < min_ink_share) .no_ink else null;
}

// ── Whole pages and documents ──────────────────────────────────────

/// Non-space characters (code points) in a page's text layer.
pub fn pageChars(page: Page) usize {
	var n: usize = 0;
	for (page.lines) |l| for (l.words) |w| for (w.text) |c| {
		n += @intFromBool(c != ' ' and c & 0xC0 != 0x80);
	};
	return n;
}

/// One sampled page's poppler outputs: pdftotext -bbox-layout, pdfimages
/// -list and pdffonts, each for that page alone; optionally the page
/// rendered with and without its text, for textVisible.
pub const PageInput = struct {
	html: []const u8,
	images: []const u8,
	fonts: []const u8,
	with_text: ?Gray = null,
	without_text: ?Gray = null,
};

pub const Summary = struct { class: DocClass, facts: DocFacts, fonts: []const []const u8, unembedded: usize };

/// Classifies a document from its sampled pages, and lists the distinct
/// font names (subset tags removed, sorted) with how many are not embedded.
pub fn summarize(arena: Allocator, pages: []const PageInput) Allocator.Error!Summary {
	var facts: DocFacts = .{};
	var names: std.StringArrayHashMapUnmanaged(bool) = .empty;
	for (pages) |p| {
		const visible: ?bool = if (p.with_text != null and p.without_text != null) textVisible(p.with_text.?, p.without_text.?) else null;
		const kind: PageKind = if (parseBboxLayout(arena, p.html)) |page|
			pageKind(pageChars(page), imageCoverage(try parseImages(arena, p.images), page.width, page.height), visible)
		else |err| switch (err) {
			error.OutOfMemory => return error.OutOfMemory,
			else => .empty,
		};
		switch (kind) {
			.text => facts.text += 1,
			.image_text => facts.image_text += 1,
			.text_on_image => facts.text_on_image += 1,
			.image => facts.image += 1,
			.empty => facts.empty += 1,
		}
		for (try parseFonts(arena, p.fonts)) |f| {
			if (isOcrLayerFont(f.name)) facts.ocr_font = true;
			const gop = try names.getOrPut(arena, baseFontName(f.name));
			gop.value_ptr.* = if (gop.found_existing) gop.value_ptr.* and f.embedded else f.embedded;
		}
	}
	const fonts = try arena.dupe([]const u8, names.keys());
	std.mem.sort([]const u8, fonts, {}, struct {
		fn lessThan(_: void, a: []const u8, b: []const u8) bool {
			return std.mem.lessThan(u8, a, b);
		}
	}.lessThan);
	var unembedded: usize = 0;
	for (names.values()) |embedded| unembedded += @intFromBool(!embedded);
	return .{ .class = classify(facts), .facts = facts, .fonts = fonts, .unembedded = unembedded };
}

/// Largest relative difference between the render's and the page's aspect ratios.
pub const aspect_tolerance = 0.02;

fn sameAspect(page: Page, image: Gray) bool {
	if (page.width <= 0 or page.height <= 0 or image.width == 0 or image.height == 0) return false;
	const rendered = @as(f64, @floatFromInt(image.width)) / @as(f64, @floatFromInt(image.height));
	return @abs(rendered / (page.width / page.height) - 1) <= aspect_tolerance;
}

/// One line's fate: its 1-based number on the page, its text, and either a
/// rejection or the crop to keep.
pub const Outcome = struct { line: u32, text: []const u8, reject: ?Reject, crop: ?Gray };

pub const PagePlan = struct { reject: ?Reject, outcomes: []const Outcome };

/// Every line of one born-digital page, checked in order: text, then box
/// geometry, then ink in the rendered crop. A page with no text layer or
/// one mostly covered by images (figures, plates, scanned inserts) yields
/// no lines, and so does a page whose render does not have the text layer's
/// aspect ratio (a /Rotate page: pdftotext's boxes are unrotated). `image`
/// is the page rendered at any resolution; box scaling follows from its size.
pub fn planPage(arena: Allocator, html: []const u8, images: []const u8, image: Gray) Allocator.Error!PagePlan {
	const page = parseBboxLayout(arena, html) catch |err| switch (err) {
		error.OutOfMemory => return error.OutOfMemory,
		else => return .{ .reject = .no_text_page, .outcomes = &.{} },
	};
	if (page.lines.len == 0) return .{ .reject = .no_text_page, .outcomes = &.{} };
	if (!sameAspect(page, image)) return .{ .reject = .page_geometry, .outcomes = &.{} };
	if (imageCoverage(try parseImages(arena, images), page.width, page.height) >= figure_coverage) return .{ .reject = .figure_page, .outcomes = &.{} };
	const outcomes = try arena.alloc(Outcome, page.lines.len);
	for (page.lines, 0..) |l, i| {
		const text = try lineText(arena, l);
		outcomes[i] = .{ .line = @intCast(i + 1), .text = text, .reject = textReject(text) orelse geometryReject(page, i), .crop = null };
		if (outcomes[i].reject != null) continue;
		const r = cropRect(page, i, image.width, image.height);
		const crop = ocrz.image.cropBox(arena, image, r.x, r.y, r.width, r.height) catch |err| switch (err) {
			error.OutOfMemory => return error.OutOfMemory,
			error.OutOfBounds => {
				outcomes[i].reject = .bounds;
				continue;
			},
		};
		outcomes[i].reject = inkReject(crop);
		if (outcomes[i].reject == null) outcomes[i].crop = crop;
	}
	return .{ .reject = null, .outcomes = outcomes };
}

// ── Tests ──────────────────────────────────────────────────────────

const testing = std.testing;

test "summarize: sampled pages to a class and a font list" {
	var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
	defer arena_state.deinit();
	const arena = arena_state.allocator();
	const text_page = try std.fmt.allocPrint(arena, "<page width=\"612\" height=\"792\"><line xMin=\"72\" yMin=\"100\" xMax=\"300\" yMax=\"112\"><word xMin=\"72\" yMin=\"100\" xMax=\"300\" yMax=\"112\">{s}</word></line></page>", .{"x" ** 60});
	const born: [3]PageInput = .{
		.{ .html = text_page, .images = "", .fonts = fonts_fixture[0 .. std.mem.indexOf(u8, fonts_fixture, "Times").?] },
		.{ .html = text_page, .images = images_fixture[0 .. std.mem.indexOf(u8, images_fixture, "   1     1").?], .fonts = "" }, // a scanned insert
		.{ .html = text_page, .images = "", .fonts = "" },
	};
	const s = try summarize(arena, &born);
	try testing.expectEqual(DocClass.born_digital, s.class);
	try testing.expectEqual(DocFacts{ .text = 2, .image_text = 1 }, s.facts);
	try testing.expectEqual(2, s.fonts.len);
	try testing.expectEqualStrings("Helvetica-Bold", s.fonts[0]);
	try testing.expectEqualStrings("Wingdings-Regular", s.fonts[1]);
	try testing.expectEqual(0, s.unembedded);

	const scan: [2]PageInput = .{
		.{ .html = text_page, .images = "", .fonts = fonts_fixture },
		.{ .html = "garbage", .images = "", .fonts = "" },
	};
	const t = try summarize(arena, &scan);
	try testing.expectEqual(DocClass.scanned_ocr, t.class); // GlyphLessFont
	try testing.expectEqual(DocFacts{ .text = 1, .empty = 1, .ocr_font = true }, t.facts);
	try testing.expectEqual(4, t.fonts.len);
	try testing.expectEqual(1, t.unembedded); // Times-Roman

	// One font on two pages, not embedded on the first: one name, counted as unembedded.
	const header = fonts_fixture[0 .. std.mem.indexOf(u8, fonts_fixture, "BPWOHY").?];
	const times = fonts_fixture[std.mem.indexOf(u8, fonts_fixture, "Times-Roman").?..std.mem.indexOf(u8, fonts_fixture, "GlyphLess").?];
	const subset = try std.fmt.allocPrint(arena, "{s}ABCDEF+Times-Roman                   Type 1C           Custom           yes yes yes     40  0\n", .{header});
	const twice: [2]PageInput = .{
		.{ .html = text_page, .images = "", .fonts = try std.mem.concat(arena, u8, &.{ header, times }) },
		.{ .html = text_page, .images = "", .fonts = subset },
	};
	const u = try summarize(arena, &twice);
	try testing.expectEqual(1, u.fonts.len);
	try testing.expectEqualStrings("Times-Roman", u.fonts[0]);
	try testing.expectEqual(1, u.unembedded);

	// Full-page images under text: renders with and without the text decide
	// between an OCR layer (identical renders) and drawn text.
	const covered = images_fixture[0 .. std.mem.indexOf(u8, images_fixture, "   1     1").?];
	const plain = try Gray.init(arena, 50, 50);
	@memset(plain.pixels, 255);
	const drawn = try Gray.init(arena, 50, 50);
	@memset(drawn.pixels, 255);
	@memset(drawn.pixels[500..700], 0);
	const ocr_layer: [2]PageInput = .{
		.{ .html = text_page, .images = covered, .fonts = "", .with_text = plain, .without_text = plain },
		.{ .html = text_page, .images = covered, .fonts = "" }, // not rendered: stays a possible OCR layer
	};
	const v = try summarize(arena, &ocr_layer);
	try testing.expectEqual(DocFacts{ .image_text = 2 }, v.facts);
	try testing.expectEqual(DocClass.scanned_ocr, v.class);
	const illustrated: [2]PageInput = .{
		.{ .html = text_page, .images = covered, .fonts = "", .with_text = drawn, .without_text = plain },
		.{ .html = text_page, .images = covered, .fonts = "", .with_text = drawn, .without_text = plain },
	};
	const x = try summarize(arena, &illustrated);
	try testing.expectEqual(DocFacts{ .text_on_image = 2 }, x.facts);
	try testing.expectEqual(DocClass.born_digital, x.class);
}

fn testPage(arena: Allocator, lines: []const struct { Box, []const u8 }) ![]const u8 {
	var out: std.ArrayList(u8) = .empty;
	try out.appendSlice(arena, "<page width=\"612.0\" height=\"792.0\"><flow><block>\n");
	for (lines) |l| {
		const b = l[0];
		try out.print(arena, "<line xMin=\"{d}\" yMin=\"{d}\" xMax=\"{d}\" yMax=\"{d}\">", .{ b.x0, b.y0, b.x1, b.y1 });
		try out.print(arena, "<word xMin=\"{d}\" yMin=\"{d}\" xMax=\"{d}\" yMax=\"{d}\">{s}</word></line>\n", .{ b.x0, b.y0, b.x1, b.y1, l[1] });
	}
	try out.appendSlice(arena, "</block></flow></page>");
	return out.items;
}

test "planPage: text, geometry and ink checks in order, crops at the image's scale" {
	var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
	defer arena_state.deinit();
	const arena = arena_state.allocator();
	const html = try testPage(arena, &.{
		.{ .{ .x0 = 72, .y0 = 100, .x1 = 300, .y1 = 112 }, "inked line" },
		.{ .{ .x0 = 72, .y0 = 130, .x1 = 300, .y1 = 142 }, "unmapped \u{E000}" },
		.{ .{ .x0 = 72, .y0 = 160, .x1 = 300, .y1 = 172 }, "invisible text" },
		.{ .{ .x0 = 72, .y0 = 190, .x1 = 80, .y1 = 260 }, "rotated" },
	});
	// Rendered at 2 px per point; ink only where line 1 is.
	const image = try Gray.init(arena, 1224, 1584);
	@memset(image.pixels, 255);
	for (200..224) |y| @memset(image.pixels[y * 1224 + 150 .. y * 1224 + 590], 0);
	const plan = try planPage(arena, html, "", image);
	try testing.expectEqual(@as(?Reject, null), plan.reject);
	try testing.expectEqual(4, plan.outcomes.len);
	const expected = [_]?Reject{ null, .private_use, .no_ink, .height };
	for (expected, plan.outcomes, 1..) |e, o, n| {
		try testing.expectEqual(e, o.reject);
		try testing.expectEqual(n, o.line);
		try testing.expectEqual(e == null, o.crop != null);
	}
	try testing.expectEqualStrings("inked line", plan.outcomes[0].text);
	const crop = plan.outcomes[0].crop.?;
	try testing.expectEqual(cropRect(try parseBboxLayout(arena, html), 0, 1224, 1584).width, crop.width);
	try testing.expectEqual(@as(u32, 24 + 2 * 5), crop.height); // 12 pt line, 2.4 pt margins: ceil/floor at 2 px/pt

	const covered = images_fixture[0 .. std.mem.indexOf(u8, images_fixture, "   1     1").?];
	try testing.expectEqual(Reject.figure_page, (try planPage(arena, html, covered, image)).reject.?);
	try testing.expectEqual(Reject.no_text_page, (try planPage(arena, "<html/>", "", image)).reject.?);
	// A /Rotate 90 page: pdftotext's boxes are unrotated, the render is not.
	const turned = try Gray.init(arena, 1584, 1224);
	@memset(turned.pixels, 255);
	try testing.expectEqual(Reject.page_geometry, (try planPage(arena, html, "", turned)).reject.?);
	const squashed = try Gray.init(arena, 1224, 1500); // aspect off by more than 2%
	@memset(squashed.pixels, 255);
	try testing.expectEqual(Reject.page_geometry, (try planPage(arena, html, "", squashed)).reject.?);
	const rounded = try Gray.init(arena, 1225, 1583); // pixel rounding is fine
	@memset(rounded.pixels, 255);
	try testing.expectEqual(@as(?Reject, null), (try planPage(arena, html, "", rounded)).reject);
	try testing.expectEqual(Reject.no_text_page, (try planPage(arena, "<page width=\"1\" height=\"1\"></page>", "", image)).reject.?);
}

test "classify: labelled documents, positives and negatives for every class" {
	const cases = [_]struct { DocFacts, DocClass }{
		.{ .{ .text = 6 }, .born_digital },
		.{ .{ .text = 4, .empty = 2 }, .born_digital },
		.{ .{ .text = 2, .empty = 6 }, .born_digital }, // a quarter of the sample has text
		.{ .{ .text = 5, .image_text = 1 }, .born_digital }, // one scanned insert
		.{ .{ .text = 4, .image = 1, .empty = 1 }, .born_digital }, // one full-page plate
		.{ .{ .text = 1, .empty = 7 }, .no_text },
		.{ .{ .empty = 6 }, .no_text },
		.{ .{}, .no_text },
		.{ .{ .image = 6 }, .scanned },
		.{ .{ .image = 4, .image_text = 1, .text = 1 }, .scanned },
		.{ .{ .image_text = 6 }, .scanned_ocr },
		.{ .{ .image_text = 3, .image = 3 }, .scanned_ocr },
		.{ .{ .image_text = 3, .text = 3 }, .scanned_ocr }, // as many scans as text pages
		.{ .{ .text = 6, .ocr_font = true }, .scanned_ocr }, // GlyphLessFont without full-page images
		.{ .{ .image = 2, .empty = 4 }, .scanned },
		// Visible text over full-page images (illustrated books with photographic backgrounds).
		.{ .{ .text_on_image = 8 }, .born_digital },
		.{ .{ .text_on_image = 4, .text = 4 }, .born_digital },
		.{ .{ .text_on_image = 4, .image_text = 3 }, .born_digital },
		.{ .{ .text_on_image = 3, .image_text = 3 }, .scanned_ocr }, // a tie counts as a scan
		.{ .{ .text_on_image = 2, .image_text = 3 }, .scanned_ocr },
		.{ .{ .text_on_image = 2, .image = 6 }, .scanned },
		.{ .{ .text_on_image = 1, .empty = 7 }, .no_text },
		.{ .{ .text_on_image = 8, .ocr_font = true }, .scanned_ocr },
	};
	for (cases) |c| testing.expectEqual(c[1], classify(c[0])) catch |err| {
		std.debug.print("facts {any}\n", .{c[0]});
		return err;
	};
}

test "pageKind over the coverage and text thresholds, and text visibility" {
	const cases = [_]struct { usize, f64, ?bool, PageKind }{
		.{ 2000, 0, null, .text },
		.{ 2000, 0, false, .text }, // visibility only matters over an image
		.{ 50, 0.84, null, .text },
		.{ 49, 0.84, null, .empty },
		.{ 0, 0, null, .empty },
		.{ 2000, 0.85, null, .image_text },
		.{ 2000, 1, null, .image_text },
		.{ 2000, 1, false, .image_text },
		.{ 2000, 1, true, .text_on_image },
		.{ 2000, 0.85, true, .text_on_image },
		.{ 49, 1, null, .image },
		.{ 49, 1, true, .image },
		.{ 0, 0.9, null, .image },
	};
	for (cases) |c| try testing.expectEqual(c[3], pageKind(c[0], c[1], c[2]));
}

test "textVisible: a page rendered with and without its text, over a set of pairs" {
	var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
	defer arena_state.deinit();
	const arena = arena_state.allocator();
	const w = 100;
	const h = 100;
	const base = try Gray.init(arena, w, h);
	for (base.pixels, 0..) |*p, i| p.* = @intCast(i % 251); // a busy "photograph"
	const same = try Gray.init(arena, w, h);
	@memcpy(same.pixels, base.pixels);
	const text = try Gray.init(arena, w, h);
	@memcpy(text.pixels, base.pixels);
	for (text.pixels[2000..2400]) |*p| p.* = 0; // 4% of the page drawn as text
	const speck = try Gray.init(arena, w, h);
	@memcpy(speck.pixels, base.pixels);
	for (speck.pixels[0..10]) |*p| p.* = p.* ^ 0xFF; // 0.1%: antialiasing noise, a stray mark
	const faint = try Gray.init(arena, w, h);
	for (faint.pixels, base.pixels) |*p, b| p.* = b ^ 0x1F; // every pixel differs a little
	const other_size = try Gray.init(arena, w, h - 1);
	@memcpy(other_size.pixels, base.pixels[0 .. w * (h - 1)]);
	const cases = [_]struct { Gray, bool }{ .{ same, false }, .{ text, true }, .{ speck, false }, .{ faint, false }, .{ other_size, false } };
	for (cases, 0..) |c, i| testing.expectEqual(c[1], textVisible(c[0], base)) catch |err| {
		std.debug.print("pair {d}\n", .{i});
		return err;
	};
}

test "OCR-layer font names, over a set" {
	const ocr = [_][]const u8{ "GlyphLessFont", "ABCDEF+GlyphLessFont", "glyphlessfont" };
	const real = [_][]const u8{ "Times-Roman", "BPWOHY+Helvetica-Bold", "[none]", "ABCDEF+Glyph", "Arial,Bold" };
	for (ocr) |n| try testing.expect(isOcrLayerFont(n));
	for (real) |n| try testing.expect(!isOcrLayerFont(n));
	try testing.expectEqualStrings("Times-Roman", baseFontName("ABCDEF+Times-Roman"));
	try testing.expectEqualStrings("abcdef+Times", baseFontName("abcdef+Times"));
	try testing.expectEqualStrings("Arial", baseFontName("Arial"));
}

const fonts_fixture =
	\\name                                 type              encoding         emb sub uni object ID
	\\------------------------------------ ----------------- ---------------- --- --- --- ---------
	\\BPWOHY+Helvetica-Bold                TrueType          MacRoman         yes yes no       7  0
	\\KHCMAN+Wingdings-Regular             CID TrueType      Identity-H       yes yes yes     98  0
	\\Times-Roman                          Type 1            Standard         no  no  no      12  0
	\\GlyphLessFont                        CID TrueType      Identity-H       yes no  yes     30  0
	\\
;

test "parseFonts slices columns by the dashed rule" {
	var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
	defer arena_state.deinit();
	const fonts = try parseFonts(arena_state.allocator(), fonts_fixture);
	try testing.expectEqual(4, fonts.len);
	try testing.expectEqualStrings("BPWOHY+Helvetica-Bold", fonts[0].name);
	try testing.expectEqualStrings("CID TrueType", fonts[1].kind);
	try testing.expect(fonts[1].embedded and fonts[1].unicode);
	try testing.expect(!fonts[2].embedded and !fonts[2].unicode);
	try testing.expectEqualStrings("Type 1", fonts[2].kind);
	try testing.expect(isOcrLayerFont(fonts[3].name));
	try testing.expectEqual(0, (try parseFonts(arena_state.allocator(), "Syntax Error: junk\n")).len);
}

const images_fixture =
	\\page   num  type   width height color comp bpc  enc interp  object ID x-ppi y-ppi size ratio
	\\--------------------------------------------------------------------------------------------
	\\   1     0 image    2550  3300  gray    1   8  jpeg   no        12  0   300   300  900K  11%
	\\   1     1 smask    2550  3300  gray    1   8  image  no        13  0   300   300  10K  1%
	\\   2     2 stencil  1275  1650  -       1   1  jbig2  no        14  0   300   300  20K  1%
	\\   3     3 image     118    32  icc     3   8  image  no        36  0    95    96 1819B  16%
	\\
;

test "parseImages and imageCoverage" {
	var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
	defer arena_state.deinit();
	const images = try parseImages(arena_state.allocator(), images_fixture);
	try testing.expectEqual(4, images.len);
	try testing.expectEqual(2550, images[0].width);
	try testing.expectEqualStrings("smask", images[1].kind);
	// Letter page (612 x 792 pt): a 300 ppi 2550 x 3300 image covers it; its soft mask is not counted twice.
	try testing.expectApproxEqAbs(1.0, imageCoverage(images[0..2], 612, 792), 1e-9);
	try testing.expectApproxEqAbs(0.25, imageCoverage(images[2..3], 612, 792), 1e-9);
	try testing.expect(imageCoverage(images[3..4], 612, 792) < 0.01);
	try testing.expectEqual(0, imageCoverage(&.{}, 612, 792));
}

const bbox_fixture =
	\\<!DOCTYPE html><html><head><title>t</title></head><body><doc>
	\\  <page width="612.000000" height="792.000000">
	\\    <flow><block xMin="72" yMin="100" xMax="300" yMax="126">
	\\        <line xMin="72.000000" yMin="100.000000" xMax="300.000000" yMax="112.000000">
	\\          <word xMin="72.000000" yMin="100.000000" xMax="120.000000" yMax="112.000000">Fish&amp;</word>
	\\          <word xMin="124.000000" yMin="100.000000" xMax="300.000000" yMax="112.000000">&#xFB01;sh &lt;3</word>
	\\        </line>
	\\        <line xMin="72.000000" yMin="114.000000" xMax="200.000000" yMax="126.000000">
	\\          <word xMin="72.000000" yMin="114.000000" xMax="200.000000" yMax="126.000000">second</word>
	\\        </line>
	\\    </block></flow>
	\\  </page>
	\\  <page width="1" height="1"><flow><block><line xMin="0" yMin="0" xMax="1" yMax="1"><word xMin="0" yMin="0" xMax="1" yMax="1">x</word></line></block></flow></page>
	\\</doc></body></html>
;

test "parseBboxLayout reads the first page's lines, words and entities" {
	var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
	defer arena_state.deinit();
	const arena = arena_state.allocator();
	const page = try parseBboxLayout(arena, bbox_fixture);
	try testing.expectEqual(612, page.width);
	try testing.expectEqual(792, page.height);
	try testing.expectEqual(2, page.lines.len);
	try testing.expectEqual(2, page.lines[0].words.len);
	try testing.expectEqualStrings("Fish&", page.lines[0].words[0].text);
	try testing.expectEqualStrings("\u{FB01}sh <3", page.lines[0].words[1].text);
	try testing.expectEqual(114, page.lines[1].box.y0);
	try testing.expectEqualStrings("Fish& fish <3", try lineText(arena, page.lines[0]));
	try testing.expectError(error.NoPage, parseBboxLayout(arena, "<html></html>"));
}

test "decodeEntities keeps unknown references verbatim" {
	var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
	defer arena_state.deinit();
	const arena = arena_state.allocator();
	const cases = [_][2][]const u8{
		.{ "plain", "plain" },
		.{ "a&amp;b", "a&b" },
		.{ "&quot;q&quot; &apos;", "\"q\" '" },
		.{ "&#233;t&#xE9;", "été" },
		.{ "&nbsp;", "&nbsp;" },
		.{ "AT&T", "AT&T" },
		.{ "&#xZZ;", "&#xZZ;" },
		.{ "&", "&" },
	};
	for (cases) |c| try testing.expectEqualStrings(c[1], try decodeEntities(arena, c[0]));
}

test "lineText normalizes ligatures, spaces and hyphens" {
	var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
	defer arena_state.deinit();
	const arena = arena_state.allocator();
	const cases = [_]struct { []const []const u8, []const u8 }{
		.{ &.{ "o\u{FB03}ce", "\u{FB00}" }, "office ff" },
		.{ &.{"a\u{00A0}b\u{202F}c"}, "a b c" },
		.{ &.{"co\u{00AD}"}, "co-" },
		.{ &.{"x\u{2011}y"}, "x-y" },
		.{ &.{"\u{2014}em"}, "\u{2014}em" },
		.{ &.{"\xff"}, "\xff" },
	};
	for (cases) |c| {
		var words: [4]Word = undefined;
		// 10 pt tall words 20 pt apart: every gap is a space.
		for (c[0], 0..) |t, i| {
			const x: f64 = @floatFromInt(i * 100);
			words[i] = .{ .box = .{ .x0 = x, .y0 = 0, .x1 = x + 80, .y1 = 10 }, .text = t };
		}
		const l: Line = .{ .box = .{ .x0 = 0, .y0 = 0, .x1 = 400, .y1 = 10 }, .words = words[0..c[0].len] };
		try testing.expectEqualStrings(c[1], try lineText(arena, l));
	}
}

test "lineText: a space only where words are apart, not where a font change split one" {
	var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
	defer arena_state.deinit();
	const arena = arena_state.allocator();
	// Faux small capitals: "N" at 12 pt, "UTRITIONAL" at 9 pt, touching; a
	// 3.6 pt word space (0.3 of the 12 pt line); ")" set right after "SERVING".
	const words = [_]Word{
		.{ .box = .{ .x0 = 72, .y0 = 100, .x1 = 81, .y1 = 112 }, .text = "N" },
		.{ .box = .{ .x0 = 81.05, .y0 = 102, .x1 = 150, .y1 = 112 }, .text = "UTRITIONAL" },
		.{ .box = .{ .x0 = 153.6, .y0 = 100, .x1 = 158, .y1 = 112 }, .text = "(S" },
		.{ .box = .{ .x0 = 158, .y0 = 102, .x1 = 200, .y1 = 112 }, .text = "ERVING" },
		.{ .box = .{ .x0 = 200.5, .y0 = 100, .x1 = 204, .y1 = 112 }, .text = ")" },
		.{ .box = .{ .x0 = 205.8, .y0 = 100, .x1 = 230, .y1 = 112 }, .text = "x" }, // 1.8 pt: 0.15 of the line
	};
	const l: Line = .{ .box = .{ .x0 = 72, .y0 = 100, .x1 = 230, .y1 = 112 }, .words = &words };
	try testing.expectEqualStrings("NUTRITIONAL (SERVING) x", try lineText(arena, l));
}

test "textReject classifies a labelled set of line texts" {
	const cases = [_]struct { []const u8, ?Reject }{
		.{ "The quick brown fox.", null },
		.{ "Œuvres complètes – “quoted” …", null },
		.{ "Zürich, ½ €5", null },
		.{ "ab", null },
		.{ "a", .short },
		.{ " x ", .short },
		.{ "", .short },
		.{ "bad \u{FFFD} glyph", .replacement },
		.{ "pua \u{E001} glyph", .private_use },
		.{ "pua \u{F0001}", .private_use },
		.{ "ctl \x02 x", .control },
		.{ "tab\there", .control },
		.{ "Greek αβγ", .charset },
		.{ "arrow \u{2192} x", .charset },
		.{ "\u{FB01} unexpanded", .charset },
		.{ "bad utf8 \xff", .replacement },
		.{ "mixed \u{E001} \x02", .private_use },
	};
	for (cases) |c| testing.expectEqual(c[1], textReject(c[0])) catch |err| {
		std.debug.print("text [{s}]\n", .{c[0]});
		return err;
	};
}

fn testLine(x0: f64, y0: f64, x1: f64, y1: f64) Line {
	return .{ .box = .{ .x0 = x0, .y0 = y0, .x1 = x1, .y1 = y1 }, .words = &.{} };
}

test "geometryReject over a labelled set of lines" {
	const ordered = [_]Word{
		.{ .box = .{ .x0 = 72, .y0 = 100, .x1 = 100, .y1 = 112 }, .text = "a" },
		.{ .box = .{ .x0 = 104, .y0 = 100, .x1 = 150, .y1 = 112 }, .text = "b" },
	};
	const reversed = [_]Word{ ordered[1], ordered[0] };
	const lines = [_]Line{
		testLine(72, 100, 300, 112), // 0 fine
		testLine(72, 130, 300, 132), // 1 too thin
		testLine(72, 140, 300, 210), // 2 too tall
		testLine(72, 300, 80, 400), // 3 tall (rotated) is height first
		testLine(72, 420, 80, 440), // 4 narrower than tall
		testLine(600, 460, 700, 472), // 5 off the page's right edge
		.{ .box = .{ .x0 = 72, .y0 = 500, .x1 = 150, .y1 = 512 }, .words = &ordered }, // 6 fine
		.{ .box = .{ .x0 = 72, .y0 = 520, .x1 = 150, .y1 = 532 }, .words = &reversed }, // 7 word order
		testLine(72, 600, 300, 612), // 8 overlaps 9
		testLine(72, 606, 110, 640), // 9 drop cap overlapping 8
		testLine(72, 612, 300, 624), // 10 meets 8 edge to edge (within slack) but overlaps 9
		testLine(320, 100, 500, 112), // 11 same row as 0, other column: fine
	};
	const page: Page = .{ .width = 612, .height = 792, .lines = &lines };
	const expected = [_]?Reject{ null, .height, .height, .height, .aspect, .bounds, null, .word_order, .overlap, .overlap, .overlap, null };
	for (expected, 0..) |e, i| testing.expectEqual(e, geometryReject(page, i)) catch |err| {
		std.debug.print("line {d}\n", .{i});
		return err;
	};
}

test "cropRect adds margins and keeps clear of neighbouring lines" {
	const lines = [_]Line{
		testLine(72, 100, 300, 110), // 0: line above 1, 4pt gap
		testLine(72, 114, 300, 124), // 1
		testLine(72, 200, 300, 210), // 2: alone, full margins
		testLine(310, 114, 500, 124), // 3: right of 1, 10pt gap
	};
	const page: Page = .{ .width = 612, .height = 792, .lines = &lines };
	// 1 pt = 2 px in a 1224 x 1584 image.
	const alone = cropRect(page, 2, 1224, 1584);
	try testing.expectEqual(Rect{ .x = 136, .y = 396, .width = 456 + 16, .height = 20 + 8 }, alone);
	const crowded = cropRect(page, 1, 1224, 1584);
	// top margin: min(2, gap 4 / 2 = 2) = 2 pt; bottom: 2 pt (line 2 is far); left 4 pt; right min(4, 5) = 4 pt.
	try testing.expectEqual(Rect{ .x = 136, .y = 224, .width = 456 + 16, .height = 28 }, crowded);
	const near = [_]Line{ testLine(72, 100, 300, 110), testLine(72, 111, 300, 121) };
	const tight = cropRect(.{ .width = 612, .height = 792, .lines = &near }, 1, 1224, 1584);
	try testing.expectEqual(@as(u32, 221), tight.y); // half of the 1 pt gap
	// Clamped to the image.
	const edge = [_]Line{testLine(0, 0, 100, 10)};
	const clamped = cropRect(.{ .width = 612, .height = 792, .lines = &edge }, 0, 1224, 1584);
	try testing.expectEqual(@as(u32, 0), clamped.x);
	try testing.expectEqual(@as(u32, 0), clamped.y);
}

test "inkReject: blank, faint and inked crops" {
	var blank = [_]u8{255} ** 1000;
	var faint = [_]u8{200} ** 1000;
	var inked = [_]u8{255} ** 1000;
	for (inked[100..120]) |*p| p.* = 0;
	var speck = [_]u8{255} ** 1000;
	speck[5] = 0;
	try testing.expectEqual(Reject.no_ink, inkReject(.{ .width = 100, .height = 10, .pixels = &blank }).?);
	try testing.expectEqual(Reject.no_ink, inkReject(.{ .width = 100, .height = 10, .pixels = &faint }).?);
	try testing.expectEqual(Reject.no_ink, inkReject(.{ .width = 100, .height = 10, .pixels = &speck }).?);
	try testing.expectEqual(Reject.no_ink, inkReject(.{ .width = 0, .height = 0, .pixels = &.{} }).?);
	try testing.expectEqual(@as(?Reject, null), inkReject(.{ .width = 100, .height = 10, .pixels = &inked }));
}
