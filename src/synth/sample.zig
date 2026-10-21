//! One training example: choose a font, a text line and a size, render it,
//! degrade it with the augmentation policy, normalize to the model's line
//! height and convert to ink intensities. Reproducible from the random seed.
const std = @import("std");
const Allocator = std.mem.Allocator;
const Random = std.Random;
const ocrz = @import("ocrz");
const render = @import("render");
const policy = @import("policy");
const text = @import("text");

pub const Source = struct {
	fonts: []const render.Font,
	/// Whitespace-normalized book bodies.
	books: []const []const u8,
};

pub const Options = struct {
	min_pixel_height: f32 = 24,
	max_pixel_height: f32 = 64,
	/// Widest accepted line after height normalization.
	max_width: u32 = 1600,
	profile: policy.Profile = .{},
	/// Share of lines drawn from books (the rest are generated strings).
	book_fraction: f32 = 0.75,
	/// Share of book lines shown in capitals (headings, legal captions).
	upper_fraction: f32 = 0.06,
	/// Also return the degraded image at its rendered resolution (for exporting
	/// evaluation sets that other engines read).
	keep_degraded: bool = false,
	/// Probability of cropping all four margins to between 0 and the rendered
	/// padding, like a tight line detector (glyphs may touch the edges).
	tight_crop: f32 = 0.5,
	/// Probability of drawing fragments of the neighboring lines into the top
	/// and bottom margins (descenders above, ascenders below), as tight crops of
	/// real pages capture them.
	neighbor_lines: f32 = 0.4,
	/// Frame lines with paper margins as inference does (recognize.frameLine);
	/// off only for ablations.
	frame: bool = true,
};

pub const Sample = struct {
	/// Ink intensities, ocrz.recognize.line_height rows by `width` columns.
	pixels: []f32,
	width: u32,
	labels: []u32,
	text: []u8,
	font_index: usize,
	/// Present when Options.keep_degraded is set.
	degraded: ?ocrz.image.Gray = null,

	pub fn deinit(self: Sample, allocator: Allocator) void {
		if (self.degraded) |d| d.deinit(allocator);
		allocator.free(self.pixels);
		allocator.free(self.labels);
		allocator.free(self.text);
	}
};

pub const Error = Allocator.Error || error{ NoFonts, NoUsableLine };

fn chooseText(allocator: Allocator, random: Random, source: Source, options: Options) Allocator.Error![]u8 {
	if (source.books.len > 0 and random.float(f32) < options.book_fraction) {
		const body = source.books[random.uintLessThan(usize, source.books.len)];
		const span = try allocator.dupe(u8, text.sampleSpan(random, body, 3, 70));
		if (random.float(f32) < options.upper_fraction) _ = std.ascii.upperString(span, span);
		return span;
	}
	return text.generateLine(allocator, random);
}

fn ctcFrames(width: u32) usize {
	return width / 4;
}

fn requiredFrames(labels: []const u32) usize {
	var required = labels.len;
	for (1..labels.len) |i| {
		if (labels[i] == labels[i - 1]) required += 1;
	}
	return required;
}

/// Darken `line` with `neighbor` shifted vertically by `offset` rows (negative
/// moves it up), keeping the darker pixel: a fragment of an adjacent line.
fn compositeShifted(line: ocrz.image.Gray, neighbor: ocrz.image.Gray, offset: i64) void {
	for (0..line.height) |y| {
		const sy = @as(i64, @intCast(y)) - offset;
		if (sy < 0 or sy >= neighbor.height) continue;
		const src_row = neighbor.pixels[@as(usize, @intCast(sy)) * neighbor.width ..][0..neighbor.width];
		const dst_row = line.pixels[y * line.width ..][0..line.width];
		for (dst_row[0..@min(line.width, neighbor.width)], src_row[0..@min(line.width, neighbor.width)]) |*d, s| d.* = @min(d.*, s);
	}
}

/// Draw fragments of the lines above and below into the margins: the neighbor
/// above shows its bottom rows (descenders) at the top edge, the one below its
/// top rows (ascenders, capitals) at the bottom edge.
fn addNeighbors(allocator: Allocator, random: Random, source: Source, options: Options, font: *const render.Font, style: render.LineStyle, line: ocrz.image.Gray) Allocator.Error!void {
	const body = line.height - @min(line.height, 2 * style.padding);
	for ([_]bool{ true, false }) |above| {
		const neighbor_text = try chooseText(allocator, random, source, options);
		defer allocator.free(neighbor_text);
		const neighbor = render.renderLine(allocator, font, neighbor_text, style) catch |err| switch (err) {
			error.OutOfMemory => return error.OutOfMemory,
			else => continue,
		};
		defer neighbor.deinit(allocator);
		// Visible overlap: the neighbor's blank padding plus up to a third of its body.
		const overlap: i64 = style.padding + random.uintAtMost(u32, body / 3);
		const h: i64 = @intCast(neighbor.height);
		const offset: i64 = if (above) overlap - h else @as(i64, @intCast(line.height)) - overlap;
		compositeShifted(line, neighbor, offset);
	}
}

/// Render `line_text` for show-through, fitted to the recto's size.
fn renderVerso(allocator: Allocator, font: *const render.Font, line_text: []const u8, style: render.LineStyle, width: u32, height: u32) Allocator.Error!?ocrz.image.Gray {
	const back = render.renderLine(allocator, font, line_text, style) catch |err| switch (err) {
		error.OutOfMemory => return error.OutOfMemory,
		else => return null,
	};
	defer back.deinit(allocator);
	const fitted = try ocrz.image.Gray.init(allocator, width, height);
	@memset(fitted.pixels, 255);
	for (0..@min(back.height, height)) |y| for (0..@min(back.width, width)) |x| {
		fitted.pixels[y * width + x] = back.pixels[y * back.width + x];
	};
	return fitted;
}

/// Draw candidates until one renders with every glyph, fits the width limit
/// and has enough CTC frames for its label; give up after a bounded number of tries.
pub fn make(allocator: Allocator, random: Random, source: Source, options: Options) Error!Sample {
	if (source.fonts.len == 0) return error.NoFonts;
	const attempts = 32;
	for (0..attempts) |_| {
		const font_index = random.uintLessThan(usize, source.fonts.len);
		const font = &source.fonts[font_index];
		const line_text = try chooseText(allocator, random, source, options);
		var keep_text = false;
		defer if (!keep_text) allocator.free(line_text);

		const labels = ocrz.charset.encode(allocator, line_text) catch |err| switch (err) {
			error.OutOfMemory => return error.OutOfMemory,
			else => continue,
		};
		var keep_labels = false;
		defer if (!keep_labels) allocator.free(labels);
		if (labels.len == 0) continue;

		const pixel_height = options.min_pixel_height + (options.max_pixel_height - options.min_pixel_height) * random.float(f32);
		const style: render.LineStyle = .{ .pixel_height = pixel_height, .padding = @intFromFloat(@ceil(pixel_height * (0.15 + 0.35 * random.float(f32)))) };
		const line = render.renderLine(allocator, font, line_text, style) catch |err| switch (err) {
			error.OutOfMemory => return error.OutOfMemory,
			else => continue,
		};
		var keep_line = false;
		defer if (!keep_line) line.deinit(allocator);
		if (random.float(f32) < options.neighbor_lines) try addNeighbors(allocator, random, source, options, font, style, line);

		const verso_text = try chooseText(allocator, random, source, options);
		defer allocator.free(verso_text);
		const verso = try renderVerso(allocator, font, verso_text, style, line.width, line.height);
		defer if (verso) |v| v.deinit(allocator);

		try policy.degradeLine(allocator, line, verso, random, options.profile);
		// Optionally crop each margin to 0..padding, keeping the font body
		// (ascent to descent, first to last advance) intact, as tight line detectors do.
		var cropped: ?ocrz.image.Gray = null;
		var keep_cropped = false;
		defer if (cropped) |c| if (!keep_cropped) c.deinit(allocator);
		if (random.float(f32) < options.tight_crop and line.height > 2 * style.padding and line.width > 2 * style.padding) {
			const body = line.height - 2 * style.padding;
			const above = random.uintAtMost(u32, style.padding);
			const below = random.uintAtMost(u32, style.padding);
			const rows = ocrz.image.cropRows(allocator, line, style.padding - above, body + above + below) catch |err| switch (err) {
				error.OutOfMemory => return error.OutOfMemory,
				error.OutOfBounds => unreachable,
			};
			defer rows.deinit(allocator);
			const span = line.width - 2 * style.padding;
			const left = random.uintAtMost(u32, style.padding);
			const right = random.uintAtMost(u32, style.padding);
			cropped = ocrz.image.cropColumns(allocator, rows, style.padding - left, span + left + right) catch |err| switch (err) {
				error.OutOfMemory => return error.OutOfMemory,
				error.OutOfBounds => unreachable,
			};
		}
		const final_line = cropped orelse line;
		// Frame exactly as inference does, so training and recognition see one pipeline.
		const framed = if (options.frame) try ocrz.recognize.frameLine(allocator, final_line) else null;
		defer if (framed) |fr| fr.deinit(allocator);
		const normalized = try ocrz.image.resizeToHeight(allocator, framed orelse final_line, ocrz.recognize.line_height);
		defer normalized.deinit(allocator);
		if (normalized.width > options.max_width) continue;
		if (ctcFrames(normalized.width) < requiredFrames(labels)) continue;

		const pixels = try allocator.alloc(f32, normalized.pixels.len);
		ocrz.recognize.inkFromGray(f32, normalized, pixels);
		keep_text = true;
		keep_labels = true;
		keep_line = options.keep_degraded and cropped == null;
		keep_cropped = options.keep_degraded;
		return .{ .pixels = pixels, .width = normalized.width, .labels = labels, .text = line_text, .font_index = font_index, .degraded = if (options.keep_degraded) final_line else null };
	}
	return error.NoUsableLine;
}

// ── Tests ───────────────────────────────────────────────────────────

const testing = std.testing;
const book = "It was the best of times, it was the worst of times, it was the age of wisdom, it was the age of foolishness, it was the epoch of belief, it was the epoch of incredulity, it was the season of Light, it was the season of Darkness.";

fn testSource(fonts: *[1]render.Font) !Source {
	fonts[0] = try render.Font.init(@embedFile("test_font_serif"));
	return .{ .fonts = fonts, .books = &.{book} };
}

test "samples are reproducible, correctly shaped, labeled and CTC-feasible" {
	var fonts: [1]render.Font = undefined;
	const source = try testSource(&fonts);
	for (0..25) |seed| {
		var a = Random.DefaultPrng.init(seed);
		var b = Random.DefaultPrng.init(seed);
		const s = try make(testing.allocator, a.random(), source, .{});
		defer s.deinit(testing.allocator);
		const again = try make(testing.allocator, b.random(), source, .{});
		defer again.deinit(testing.allocator);
		try testing.expectEqualSlices(f32, s.pixels, again.pixels);
		try testing.expectEqualStrings(s.text, again.text);

		try testing.expectEqual(@as(usize, ocrz.recognize.line_height * s.width), s.pixels.len);
		try testing.expect(s.width <= 1600);
		const expected = try ocrz.charset.encode(testing.allocator, s.text);
		defer testing.allocator.free(expected);
		try testing.expectEqualSlices(u32, expected, s.labels);
		var required = s.labels.len;
		for (1..s.labels.len) |i| {
			if (s.labels[i] == s.labels[i - 1]) required += 1;
		}
		try testing.expect(s.width / 4 >= required);
		try testing.expect(std.mem.max(f32, s.pixels) > 0.5);
	}
}

test "no fonts is an error" {
	var prng = Random.DefaultPrng.init(1);
	try testing.expectError(error.NoFonts, make(testing.allocator, prng.random(), .{ .fonts = &.{}, .books = &.{book} }, .{}));
}

test "framing the kept degraded image reproduces the training pixels" {
	var fonts: [1]render.Font = undefined;
	const source = try testSource(&fonts);
	var prng = Random.DefaultPrng.init(8);
	const s = try make(testing.allocator, prng.random(), source, .{ .keep_degraded = true });
	defer s.deinit(testing.allocator);
	const degraded = s.degraded orelse return error.TestExpectedDegraded;
	try testing.expect(degraded.height > ocrz.recognize.line_height / 2);
	const framed = try ocrz.recognize.frameLine(testing.allocator, degraded);
	defer framed.deinit(testing.allocator);
	const resized = try ocrz.image.resizeToHeight(testing.allocator, framed, ocrz.recognize.line_height);
	defer resized.deinit(testing.allocator);
	const ink = try testing.allocator.alloc(f32, resized.pixels.len);
	defer testing.allocator.free(ink);
	ocrz.recognize.inkFromGray(f32, resized, ink);
	try testing.expectEqualSlices(f32, s.pixels, ink);
}

test "tight cropping trims all four margins without changing the line" {
	var fonts: [1]render.Font = undefined;
	const source = try testSource(&fonts);
	var trimmed: usize = 0;
	for (0..20) |seed| {
		var a = Random.DefaultPrng.init(seed);
		var b = Random.DefaultPrng.init(seed);
		const loose = try make(testing.allocator, a.random(), source, .{ .keep_degraded = true, .tight_crop = 0 });
		defer loose.deinit(testing.allocator);
		const tight = try make(testing.allocator, b.random(), source, .{ .keep_degraded = true, .tight_crop = 1 });
		defer tight.deinit(testing.allocator);
		try testing.expectEqualStrings(loose.text, tight.text);
		try testing.expect(tight.degraded.?.width <= loose.degraded.?.width);
		try testing.expect(tight.degraded.?.height <= loose.degraded.?.height);
		if (tight.degraded.?.height < loose.degraded.?.height and tight.degraded.?.width < loose.degraded.?.width) trimmed += 1;
		try testing.expect(std.mem.max(f32, tight.pixels) > 0.5);
	}
	try testing.expect(trimmed >= 15);
}

test "neighbor-line fragments put ink in the margins without changing the label" {
	var fonts: [1]render.Font = undefined;
	const source = try testSource(&fonts);
	var with_margin_ink: usize = 0;
	for (0..20) |seed| {
		var a = Random.DefaultPrng.init(seed);
		var b = Random.DefaultPrng.init(seed);
		const plain = try make(testing.allocator, a.random(), source, .{ .keep_degraded = true, .tight_crop = 0, .neighbor_lines = 0, .profile = policy.Profile.none });
		defer plain.deinit(testing.allocator);
		const crowded = try make(testing.allocator, b.random(), source, .{ .keep_degraded = true, .tight_crop = 0, .neighbor_lines = 1, .profile = policy.Profile.none });
		defer crowded.deinit(testing.allocator);
		try testing.expectEqualStrings(plain.text, crowded.text);
		const d = crowded.degraded.?;
		try testing.expectEqual(plain.degraded.?.height, d.height);
		// Ink in the top or bottom two rows means a neighbor fragment reached the edge.
		var edge_ink = false;
		for (0..d.width) |x| {
			for ([_]u32{ 0, 1, d.height - 2, d.height - 1 }) |y| {
				if (d.at(@intCast(x), y) < 128) edge_ink = true;
			}
		}
		if (edge_ink) with_margin_ink += 1;
	}
	try testing.expect(with_margin_ink >= 15);
}

test "framing can be switched off: framed lines keep paper above and below the text" {
	var fonts: [1]render.Font = undefined;
	const source = try testSource(&fonts);
	const h = ocrz.recognize.line_height;
	const edge_rows = 4;
	var bare_edge_ink: usize = 0;
	for (0..10) |seed| {
		var a = Random.DefaultPrng.init(seed);
		var b = Random.DefaultPrng.init(seed);
		const plain: Options = .{ .tight_crop = 1, .neighbor_lines = 0, .profile = policy.Profile.none };
		var unframed = plain;
		unframed.frame = false;
		const framed = try make(testing.allocator, a.random(), source, plain);
		defer framed.deinit(testing.allocator);
		const bare = try make(testing.allocator, b.random(), source, unframed);
		defer bare.deinit(testing.allocator);
		try testing.expectEqualStrings(framed.text, bare.text);
		// Framing pads 20% of the line height above and below (about 5 rows at
		// the model height), so its edge rows hold no ink.
		const top = framed.pixels[0 .. edge_rows * framed.width];
		const bottom = framed.pixels[(h - edge_rows) * framed.width ..];
		try testing.expect(std.mem.max(f32, top) < 0.05 and std.mem.max(f32, bottom) < 0.05);
		const bare_top = bare.pixels[0 .. edge_rows * bare.width];
		const bare_bottom = bare.pixels[(h - edge_rows) * bare.width ..];
		if (@max(std.mem.max(f32, bare_top), std.mem.max(f32, bare_bottom)) > 0.5) bare_edge_ink += 1;
	}
	// Unframed tight crops put descenders (or ascenders) in the edge rows of
	// many lines; 4 of these 10 seeds do with the test font.
	try testing.expect(bare_edge_ink >= 3);
}
