//! Synthetic text-line rendering for training data: rasterizes UTF-8 text with a
//! TrueType font (stb_truetype) into a grayscale line image, dark ink on white.
//! Pure: font bytes and text in, pixels out. The caller keeps font bytes alive.
const std = @import("std");
const Allocator = std.mem.Allocator;
const c = @import("c");
const Gray = @import("ocrz").image.Gray;

pub const Font = struct {
	info: c.stbtt_fontinfo,

	/// Parse the first face in a TrueType/OpenType font. `bytes` must outlive the Font.
	pub fn init(bytes: []const u8) error{InvalidFont}!Font {
		return initFace(bytes, 0);
	}

	/// Parse face `index` of a font or TrueType/OpenType collection (.ttc/.otc).
	/// stb_truetype does not bounds-check, so callers loading fonts from the
	/// wild validate the table directory first (tools/font_info.zig).
	pub fn initFace(bytes: []const u8, index: u32) error{InvalidFont}!Font {
		var font: Font = .{ .info = undefined };
		if (bytes.len < 12) return error.InvalidFont;
		const faces = c.stbtt_GetNumberOfFonts(bytes.ptr);
		if (faces <= 0 or index >= faces) return error.InvalidFont;
		const offset = c.stbtt_GetFontOffsetForIndex(bytes.ptr, @intCast(index));
		if (offset < 0) return error.InvalidFont;
		if (c.stbtt_InitFont(&font.info, bytes.ptr, offset) == 0) return error.InvalidFont;
		return font;
	}

	pub fn hasGlyph(self: *const Font, codepoint: u21) bool {
		return c.stbtt_FindGlyphIndex(&self.info, @intCast(codepoint)) != 0;
	}
};

pub const LineStyle = struct {
	/// Font size in pixels (ascent to descent).
	pixel_height: f32 = 32,
	/// White margin on every side, in pixels.
	padding: u32 = 4,
	/// Per-codepoint typewriter strikes, in text order (codepoints past the
	/// end strike true): each type bar lands a little off its cell and inks
	/// with its own pressure. The canvas size does not change.
	strikes: []const Strike = &.{},
};

/// Where one typewriter key struck relative to its cell, in pixels (y grows
/// down), and how much of its full ink it left (0..1].
pub const Strike = struct {
	dx: f32 = 0,
	dy: f32 = 0,
	ink: f32 = 1,
};

pub const RenderError = Allocator.Error || error{ InvalidUtf8, EmptyText, MissingGlyph };

fn isBlank(codepoint: u21) bool {
	return codepoint == ' ' or codepoint == '\t' or codepoint == 0xA0;
}

/// Lay out glyphs left to right on one baseline using advance widths and kern
/// pairs, rasterize each with stb_truetype's antialiased coverage, and composite
/// coverage as ink (darker = more ink). Every non-blank codepoint must exist in
/// the font so the image always matches its text label.
pub fn renderLine(allocator: Allocator, font: *const Font, text: []const u8, style: LineStyle) RenderError!Gray {
	if (text.len == 0) return error.EmptyText;
	const view = std.unicode.Utf8View.init(text) catch return error.InvalidUtf8;

	var codepoints: std.ArrayList(u21) = .empty;
	defer codepoints.deinit(allocator);
	var it = view.iterator();
	while (it.nextCodepoint()) |cp| {
		if (!isBlank(cp) and !font.hasGlyph(cp)) return error.MissingGlyph;
		try codepoints.append(allocator, cp);
	}

	const scale = c.stbtt_ScaleForPixelHeight(&font.info, style.pixel_height);
	var ascent: c_int = 0;
	var descent: c_int = 0;
	var line_gap: c_int = 0;
	c.stbtt_GetFontVMetrics(&font.info, &ascent, &descent, &line_gap);
	const baseline: f32 = @ceil(@as(f32, @floatFromInt(ascent)) * scale);
	const body: u32 = @intFromFloat(@ceil(@as(f32, @floatFromInt(ascent - descent)) * scale));

	// Pass 1: pen positions, to size the canvas.
	const pens = try allocator.alloc(f32, codepoints.items.len);
	defer allocator.free(pens);
	var pen: f32 = 0;
	for (codepoints.items, 0..) |cp, i| {
		pens[i] = pen;
		var advance: c_int = 0;
		var bearing: c_int = 0;
		c.stbtt_GetCodepointHMetrics(&font.info, @intCast(cp), &advance, &bearing);
		pen += @as(f32, @floatFromInt(advance)) * scale;
		if (i + 1 < codepoints.items.len)
			pen += @as(f32, @floatFromInt(c.stbtt_GetCodepointKernAdvance(&font.info, @intCast(cp), @intCast(codepoints.items[i + 1])))) * scale;
	}

	const width = @as(u32, @intFromFloat(@ceil(pen))) + 2 * style.padding + 1;
	const height = body + 2 * style.padding;
	const img = try Gray.init(allocator, width, height);
	errdefer img.deinit(allocator);
	@memset(img.pixels, 255);

	// Pass 2: rasterize each glyph at its subpixel pen position and darken the canvas.
	const pad: f32 = @floatFromInt(style.padding);
	for (codepoints.items, pens, 0..) |cp, pen_x, i| {
		if (isBlank(cp)) continue;
		const strike: Strike = if (i < style.strikes.len) style.strikes[i] else .{};
		const origin_x = pad + pen_x + strike.dx;
		const shift_x = origin_x - @floor(origin_x);
		var x0: c_int = 0;
		var y0: c_int = 0;
		var x1: c_int = 0;
		var y1: c_int = 0;
		c.stbtt_GetCodepointBitmapBoxSubpixel(&font.info, @intCast(cp), scale, scale, shift_x, 0, &x0, &y0, &x1, &y1);
		const gw = x1 - x0;
		const gh = y1 - y0;
		if (gw <= 0 or gh <= 0) continue;
		const glyph = try allocator.alloc(u8, @intCast(gw * gh));
		defer allocator.free(glyph);
		c.stbtt_MakeCodepointBitmapSubpixel(&font.info, glyph.ptr, gw, gh, gw, scale, scale, shift_x, 0, @intCast(cp));
		const left: i64 = @as(i64, @intFromFloat(@floor(origin_x))) + x0;
		const top: i64 = @as(i64, @intFromFloat(@round(pad + baseline + strike.dy))) + y0;
		for (0..@intCast(gh)) |gy| for (0..@intCast(gw)) |gx| {
			const full = glyph[gy * @as(usize, @intCast(gw)) + gx];
			if (full == 0) continue;
			const coverage: u8 = if (strike.ink >= 1) full else @intFromFloat(@round(@as(f32, @floatFromInt(full)) * @max(0, strike.ink)));
			const px = left + @as(i64, @intCast(gx));
			const py = top + @as(i64, @intCast(gy));
			if (px < 0 or py < 0 or px >= width or py >= height) continue;
			const index = @as(usize, @intCast(py)) * width + @as(usize, @intCast(px));
			img.pixels[index] = @min(img.pixels[index], 255 - coverage);
		};
	}
	return img;
}

/// Whether every glyph has the same advance (a typewriter-like face),
/// judged by the narrowest and widest lowercase letters.
pub fn isMonospaced(font: *const Font) bool {
	const size = 100;
	const narrow = textAdvance(font, "i", size) catch unreachable;
	const wide = textAdvance(font, "m", size) catch unreachable;
	return @abs(narrow - wide) < 0.5;
}

/// Pen advance of `text` in pixels (advance widths plus kern pairs), laid out
/// exactly as renderLine's first pass, so page composers can measure words.
pub fn textAdvance(font: *const Font, text: []const u8, pixel_height: f32) error{InvalidUtf8}!f32 {
	const view = std.unicode.Utf8View.init(text) catch return error.InvalidUtf8;
	const scale = c.stbtt_ScaleForPixelHeight(&font.info, pixel_height);
	var it = view.iterator();
	var pen: f32 = 0;
	var previous: ?u21 = null;
	while (it.nextCodepoint()) |cp| {
		if (previous) |p| pen += @as(f32, @floatFromInt(c.stbtt_GetCodepointKernAdvance(&font.info, @intCast(p), @intCast(cp)))) * scale;
		var advance: c_int = 0;
		var bearing: c_int = 0;
		c.stbtt_GetCodepointHMetrics(&font.info, @intCast(cp), &advance, &bearing);
		pen += @as(f32, @floatFromInt(advance)) * scale;
		previous = cp;
	}
	return pen;
}

/// Advance of one space at `pixel_height`.
pub fn spaceAdvance(font: *const Font, pixel_height: f32) f32 {
	return textAdvance(font, " ", pixel_height) catch unreachable;
}

/// Row of the baseline in a renderLine image, counted below the top padding.
pub fn baselineOffset(font: *const Font, pixel_height: f32) u32 {
	const scale = c.stbtt_ScaleForPixelHeight(&font.info, pixel_height);
	var ascent: c_int = 0;
	var descent: c_int = 0;
	var line_gap: c_int = 0;
	c.stbtt_GetFontVMetrics(&font.info, &ascent, &descent, &line_gap);
	return @intFromFloat(@ceil(@as(f32, @floatFromInt(ascent)) * scale));
}

/// Size factor for a small capital: the font's x-height over its capital
/// height (from the outline boxes of 'x' and 'H'), so a capital rendered at
/// pixel_height times this stands as tall as the lowercase at pixel_height.
/// Scaled capitals are how digital books without a small-caps face set them.
pub fn smallCapScale(font: *const Font) f32 {
	var x0: c_int = 0;
	var y0: c_int = 0;
	var x1: c_int = 0;
	var x_top: c_int = 0;
	var h_top: c_int = 0;
	if (c.stbtt_GetCodepointBox(&font.info, 'x', &x0, &y0, &x1, &x_top) == 0) return 0.7;
	if (c.stbtt_GetCodepointBox(&font.info, 'H', &x0, &y0, &x1, &h_top) == 0 or h_top <= 0) return 0.7;
	return @as(f32, @floatFromInt(x_top)) / @as(f32, @floatFromInt(h_top));
}

// ── Tests ───────────────────────────────────────────────────────────

const testing = std.testing;
const serif_bytes = @embedFile("test_font_serif");

fn testFont() !Font {
	return Font.init(serif_bytes);
}

fn minPixel(img: Gray) u8 {
	return std.mem.min(u8, img.pixels);
}

fn columnIsWhite(img: Gray, x: u32) bool {
	for (0..img.height) |y| if (img.at(x, @intCast(y)) != 255) return false;
	return true;
}

test "rejects bytes that are not a font" {
	try testing.expectError(error.InvalidFont, Font.init("not a font at all"));
}

test "faces are chosen by index; a single font has only face 0" {
	const font = try Font.initFace(serif_bytes, 0);
	try testing.expect(font.hasGlyph('A'));
	try testing.expectError(error.InvalidFont, Font.initFace(serif_bytes, 1));
}

test "renders dark ink on white with the requested height and padding" {
	const font = try testFont();
	const img = try renderLine(testing.allocator, &font, "Hello", .{ .pixel_height = 32, .padding = 4 });
	defer img.deinit(testing.allocator);
	try testing.expect(img.height >= 32 + 2 * 4);
	try testing.expect(img.height <= 32 + 2 * 4 + 2);
	try testing.expect(minPixel(img) < 64);
	for (0..4) |x| {
		try testing.expect(columnIsWhite(img, @intCast(x)));
		try testing.expect(columnIsWhite(img, img.width - 1 - @as(u32, @intCast(x))));
	}
}

test "longer text is wider; rendering is deterministic" {
	const font = try testFont();
	const a = try renderLine(testing.allocator, &font, "Hel", .{});
	defer a.deinit(testing.allocator);
	const b = try renderLine(testing.allocator, &font, "Hello", .{});
	defer b.deinit(testing.allocator);
	const b2 = try renderLine(testing.allocator, &font, "Hello", .{});
	defer b2.deinit(testing.allocator);
	try testing.expect(b.width > a.width);
	try testing.expectEqualSlices(u8, b.pixels, b2.pixels);
}

test "a typewriter strike moves its own glyph and inks it lighter, the others stay put" {
	const font = try testFont();
	const style: LineStyle = .{ .pixel_height = 32, .padding = 4 };
	const plain = try renderLine(testing.allocator, &font, "Hi", style);
	defer plain.deinit(testing.allocator);
	var strikes = style;
	strikes.strikes = &.{ .{}, .{ .dx = 3, .dy = 2, .ink = 0.5 } };
	const struck = try renderLine(testing.allocator, &font, "Hi", strikes);
	defer struck.deinit(testing.allocator);
	try testing.expectEqual(plain.width, struck.width);
	try testing.expectEqual(plain.height, struck.height);
	// Left of the i's cell (the H) nothing changes; past it, the moved i is
	// no darker than half ink.
	const first_i: u32 = style.padding + @as(u32, @intFromFloat(@floor(try textAdvance(&font, "H", style.pixel_height))));
	for (0..plain.height) |y| for (0..first_i) |x| {
		try testing.expectEqual(plain.pixels[y * plain.width + x], struck.pixels[y * plain.width + x]);
	};
	var darkest: u8 = 255;
	for (0..struck.height) |y| for (first_i + 3..struck.width) |x| {
		darkest = @min(darkest, struck.pixels[y * struck.width + x]);
	};
	try testing.expect(darkest >= 120 and darkest < 200);
	try testing.expect(!std.mem.eql(u8, plain.pixels, struck.pixels));
}

test "spaces render no ink; accented Latin renders" {
	const font = try testFont();
	const blank = try renderLine(testing.allocator, &font, "   ", .{});
	defer blank.deinit(testing.allocator);
	try testing.expectEqual(@as(u8, 255), minPixel(blank));
	const accented = try renderLine(testing.allocator, &font, "café", .{});
	defer accented.deinit(testing.allocator);
	try testing.expect(minPixel(accented) < 64);
}

test "text whose glyphs the font lacks is an error, never a silent label mismatch" {
	const font = try testFont();
	try testing.expect(font.hasGlyph('A'));
	try testing.expect(!font.hasGlyph(0x4E2D));
	try testing.expectError(error.MissingGlyph, renderLine(testing.allocator, &font, "A中", .{}));
	try testing.expectError(error.EmptyText, renderLine(testing.allocator, &font, "", .{}));
	try testing.expectError(error.InvalidUtf8, renderLine(testing.allocator, &font, "\xff", .{}));
}

test "textAdvance predicts renderLine's canvas width; baselineOffset is where ink rests" {
	const font = try testFont();
	const style: LineStyle = .{ .pixel_height = 30, .padding = 5 };
	for ([_][]const u8{ "x", "Hello", "AVA Wolf", "café, naïve" }) |t| {
		const img = try renderLine(testing.allocator, &font, t, style);
		defer img.deinit(testing.allocator);
		const advance = try textAdvance(&font, t, style.pixel_height);
		try testing.expectEqual(img.width, @as(u32, @intFromFloat(@ceil(advance))) + 2 * style.padding + 1);
	}
	// "x" has no descender: its lowest ink row is the one just above the baseline.
	const img = try renderLine(testing.allocator, &font, "x", style);
	defer img.deinit(testing.allocator);
	var lowest: u32 = 0;
	for (0..img.height) |y| for (0..img.width) |x| {
		if (img.at(@intCast(x), @intCast(y)) < 200) lowest = @intCast(y);
	};
	try testing.expectEqual(style.padding + baselineOffset(&font, style.pixel_height) - 1, lowest);
	try testing.expect(spaceAdvance(&font, 30) > 3 and spaceAdvance(&font, 30) < 15);
}

test "smallCapScale sizes a small capital to the font's x-height" {
	const font = try testFont();
	const ratio = smallCapScale(&font);
	// Book faces put x-height between about half and three quarters of the capital height.
	try std.testing.expect(ratio > 0.45 and ratio < 0.8);
	// A capital rendered at pixel_height * ratio stands as tall as an x at pixel_height.
	const x = try renderLine(std.testing.allocator, &font, "x", .{ .pixel_height = 60, .padding = 0 });
	defer x.deinit(std.testing.allocator);
	const h = try renderLine(std.testing.allocator, &font, "H", .{ .pixel_height = 60 * ratio, .padding = 0 });
	defer h.deinit(std.testing.allocator);
	try std.testing.expectApproxEqAbs(@as(f32, @floatFromInt(inkRows(x))), @as(f32, @floatFromInt(inkRows(h))), 2);
}

fn inkRows(img: Gray) u32 {
	var rows: u32 = 0;
	for (0..img.height) |y| {
		for (img.pixels[y * img.width ..][0..img.width]) |p| {
			if (p < 128) {
				rows += 1;
				break;
			}
		}
	}
	return rows;
}
