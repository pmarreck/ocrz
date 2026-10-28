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
const small_caps_lines = @import("small_caps_lines");

pub const Source = struct {
	fonts: []const render.Font,
	/// Whitespace-normalized book bodies.
	books: []const []const u8,
	/// Real scanned lines with their transcriptions (drawn by `real_fraction`).
	real: []const RealLine = &.{},
};

/// A scanned line image and its transcription, already encoded to classes.
pub const RealLine = struct {
	image: ocrz.image.Gray,
	text: []const u8,
	labels: []const u32,
};

pub const Options = struct {
	min_pixel_height: f32 = 24,
	max_pixel_height: f32 = 64,
	/// Widest accepted line after height normalization.
	max_width: u32 = 1600,
	/// Rows of every sample: the trained architecture's model.inputHeight (the
	/// trainer sets it; max_width is then scaled from the default height).
	height: u32 = ocrz.recognize.default_line_height,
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
	/// Frame lines with the paper margins inference adds (recognize.frameLine).
	/// Off by default: rendered lines already carry 0-50% padding, and framing
	/// them as well made the text far smaller than in framed real lines (BnL
	/// validation CER 19.0% framed vs 8.8% unframed after the same training).
	frame: bool = false,
	/// Share of book lines whose ASCII quotes become typographic (‘ ’ “ ”),
	/// as printed pages and their transcriptions have them.
	smart_quotes: f32 = 0.6,
	/// Share of book lines that try to end in a hyphenated part of the next
	/// word, as justified print breaks words across lines (words under four
	/// letters are not split).
	hyphenated_end: f32 = 0.15,
	/// Probability of light-on-dark polarity: half of these lines are fully
	/// inverted, half inverted on one side of a seam at a random angle and
	/// position (a reversed box edge crossing the line).
	polarity: f32 = 0,
	/// Share of lines set with small capitals (capitals scaled to the x-height):
	/// names, headings and emphasized words, as src/synth/small_caps_lines.zig
	/// plans them. The label spells the drawn capitals; reading restores case
	/// from ink height (src/small_caps.zig).
	small_caps: f32 = 0,
	/// Share of lines drawn as a typist's letter-spaced title: the first one
	/// to three words in capitals, drawn "J A R D I N", labeled "JARDIN", as
	/// transcriptions (Tapuscorpus, UNLV) write them.
	letter_spaced: f32 = 0,
	/// Share of book lines, in faces that have the glyph, whose lowercase s is
	/// set as long s by rule (text.longS), as early modern print and its
	/// transcriptions have it (SETAF, OCR-D, Gallicorpora).
	long_s: f32 = 0,
	/// Share of samples taken from `Source.real` (when it holds any lines).
	real_fraction: f32 = 0,
	/// Share of monospaced-face lines struck as on a typewriter: each key
	/// lands a little off its cell and inks with its own pressure
	/// (render.Strike), so gaps between letters vary as on typed pages
	/// (Tapuscorpus, UNLV doe3) without being word spaces.
	typewriter_strikes: f32 = 0,
	/// Share of book lines with ae and oe set as æ and œ where older print
	/// used them (text.ligatured): Latin names and French words, so the
	/// ligatures, rare in the corpus, are seen (BHL Fringillidæ, cœur).
	ligatures: f32 = 0,
};

/// Typewriter strike spread, in units of the font's pixel height: sideways
/// and vertical offsets are uniform within these, ink within [min_ink, 1].
const strike_dx: f32 = 0.05;
const strike_dy: f32 = 0.03;
const strike_min_ink: f32 = 0.55;

/// One random strike per codepoint of `drawn` (typewriter_strikes). Caller frees.
fn typewriterStrikes(allocator: Allocator, random: Random, drawn: []const u8, pixel_height: f32) Allocator.Error![]render.Strike {
	const count = std.unicode.utf8CountCodepoints(drawn) catch drawn.len;
	const strikes = try allocator.alloc(render.Strike, count);
	for (strikes) |*s| s.* = .{
		.dx = (random.float(f32) * 2 - 1) * strike_dx * pixel_height,
		.dy = (random.float(f32) * 2 - 1) * strike_dy * pixel_height,
		.ink = strike_min_ink + (1 - strike_min_ink) * random.float(f32),
	};
	return strikes;
}

/// A light-on-dark transform: the whole line, or the side of the seam line
/// nx*x + ny*y = offset where nx*x + ny*y < offset.
pub const Polarity = union(enum) {
	invert,
	seam: struct { nx: f32, ny: f32, offset: f32 },
};

/// Photographic negative of the whole image or of one side of a seam, in place.
pub fn applyPolarity(image: ocrz.image.Gray, polarity: Polarity) void {
	switch (polarity) {
		.invert => for (image.pixels) |*p| {
			p.* = 255 - p.*;
		},
		.seam => |s| for (0..image.height) |y| for (0..image.width) |x| {
			if (s.nx * @as(f32, @floatFromInt(x)) + s.ny * @as(f32, @floatFromInt(y)) < s.offset) {
				const p = &image.pixels[y * image.width + x];
				p.* = 255 - p.*;
			}
		},
	}
}

fn randomPolarity(random: std.Random, width: u32, height: u32) Polarity {
	if (random.boolean()) return .invert;
	const angle = random.float(f32) * 2 * std.math.pi;
	const nx = @cos(angle);
	const ny = @sin(angle);
	const px = random.float(f32) * @as(f32, @floatFromInt(width));
	const py = random.float(f32) * @as(f32, @floatFromInt(height));
	return .{ .seam = .{ .nx = nx, .ny = ny, .offset = nx * px + ny * py } };
}

pub const Sample = struct {
	/// Ink intensities, Options.height rows by `width` columns.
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

/// What the face a line is drawn in allows its text (chooseText).
pub const Face = struct {
	/// Monospaced: straight quotes only, as typewriters had no others.
	typewriter: bool = false,
	/// The face has a long s glyph (options.long_s applies).
	long_s: bool = false,

	pub fn of(font: *const render.Font) Face {
		return .{ .typewriter = render.isMonospaced(font), .long_s = font.hasGlyph(0x17F) };
	}
};

/// The text of one training line (caller owns): a book span (with optional
/// hyphenated tail, typographic quotes, capitals, ligatures and long s) or a
/// generated string, as `face` allows.
pub fn chooseText(allocator: Allocator, random: Random, source: Source, options: Options, face: Face) Allocator.Error![]u8 {
	const typewriter = face.typewriter;
	if (source.books.len > 0 and random.float(f32) < options.book_fraction) {
		const body = source.books[random.uintLessThan(usize, source.books.len)];
		const slice = text.sampleSpan(random, body, 3, 70);
		var span = if (random.float(f32) < options.hyphenated_end) try text.withHyphenatedTail(allocator, random, body, slice) else try allocator.dupe(u8, slice);
		if (typewriter or random.float(f32) < options.smart_quotes) {
			const quoted = (if (typewriter) text.straightQuotes(allocator, span) else text.smartQuotes(allocator, span)) catch |err| {
				allocator.free(span);
				return err;
			};
			allocator.free(span);
			span = quoted;
		}
		if (random.float(f32) < options.upper_fraction) _ = std.ascii.upperString(span, span);
		if (options.ligatures > 0 and random.float(f32) < options.ligatures) {
			const tied = text.ligatured(allocator, span) catch |err| {
				allocator.free(span);
				return err;
			};
			allocator.free(span);
			span = tied;
		}
		if (options.long_s > 0 and random.float(f32) < options.long_s and face.long_s) {
			const long = text.longS(allocator, span) catch |err| {
				allocator.free(span);
				return err;
			};
			allocator.free(span);
			span = long;
		}
		return span;
	}
	return text.generateLine(allocator, random);
}

/// A real line from a PGM/PPM image and its transcription (a final line end
/// is dropped). Null for an undecodable image, an empty transcription or one
/// with characters outside the alphabet. Everything is allocated in `arena`.
pub fn parseRealLine(arena: Allocator, image_bytes: []const u8, transcription: []const u8) Allocator.Error!?RealLine {
	const image = ocrz.image.decodePnm(arena, image_bytes) catch |err| switch (err) {
		error.OutOfMemory => return error.OutOfMemory,
		else => return null,
	};
	const trimmed = std.mem.trimEnd(u8, transcription, "\r\n");
	if (trimmed.len == 0) return null;
	const labels = ocrz.charset.encode(arena, trimmed) catch |err| switch (err) {
		error.OutOfMemory => return error.OutOfMemory,
		else => return null,
	};
	return .{ .image = image, .text = try arena.dupe(u8, trimmed), .labels = labels };
}

/// One real line as inference reads it: framed with its border color
/// (recognize.frameLine), resized to the model height, converted to ink.
/// Polarity transforms apply as to synthetic lines. Null when the line is too
/// wide or too short for its labels; the caller then renders a synthetic one.
fn realSample(allocator: Allocator, random: Random, lines: []const RealLine, options: Options) Allocator.Error!?Sample {
	const line = lines[random.uintLessThan(usize, lines.len)];
	const copy = try allocator.dupe(u8, line.image.pixels);
	const image: ocrz.image.Gray = .{ .width = line.image.width, .height = line.image.height, .pixels = copy };
	defer image.deinit(allocator);
	if (options.polarity > 0 and random.float(f32) < options.polarity) applyPolarity(image, randomPolarity(random, image.width, image.height));
	const framed = try ocrz.recognize.frameLine(allocator, image);
	defer framed.deinit(allocator);
	const normalized = try ocrz.image.resizeToHeight(allocator, framed, options.height);
	defer normalized.deinit(allocator);
	if (normalized.width > options.max_width or ctcFrames(normalized.width) < requiredFrames(line.labels)) return null;
	const pixels = try allocator.alloc(f32, normalized.pixels.len);
	errdefer allocator.free(pixels);
	ocrz.recognize.inkFromGray(f32, normalized, pixels);
	const labels = try allocator.dupe(u32, line.labels);
	errdefer allocator.free(labels);
	const line_text = try allocator.dupe(u8, line.text);
	return .{ .pixels = pixels, .width = normalized.width, .labels = labels, .text = line_text, .font_index = 0, .degraded = null };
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
		const neighbor_text = try chooseText(allocator, random, source, options, Face.of(font));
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

/// Small-caps line kinds by weight: names 3, headings 2, emphasis 1.
const small_caps_kinds = [_]small_caps_lines.Kind{ .name, .name, .name, .heading, .heading, .emphasis };

/// Draw candidates until one renders with every glyph, fits the width limit
/// and has enough CTC frames for its label; give up after a bounded number of tries.
pub fn make(allocator: Allocator, random: Random, source: Source, options: Options) Error!Sample {
	if (source.real.len > 0 and options.real_fraction > 0 and random.float(f32) < options.real_fraction) {
		if (try realSample(allocator, random, source.real, options)) |s| return s;
	}
	if (source.fonts.len == 0) return error.NoFonts;
	const attempts = 32;
	for (0..attempts) |_| {
		const font_index = random.uintLessThan(usize, source.fonts.len);
		const font = &source.fonts[font_index];
		var line_text = try chooseText(allocator, random, source, options, Face.of(font));
		var keep_text = false;
		var runs_arena = std.heap.ArenaAllocator.init(allocator);
		defer runs_arena.deinit();
		var runs: ?[]small_caps_lines.Run = null;
		// Letter-spaced title: label the words, draw them spaced out.
		var drawn_title: ?[]u8 = null;
		defer if (drawn_title) |d| allocator.free(d);
		if (options.letter_spaced > 0 and random.float(f32) < options.letter_spaced) {
			var words = std.mem.tokenizeScalar(u8, line_text, ' ');
			const want = 1 + random.uintLessThan(usize, 3);
			var end: usize = 0;
			var taken: usize = 0;
			while (taken < want) : (taken += 1) {
				const w = words.next() orelse break;
				end = @intFromPtr(w.ptr) - @intFromPtr(line_text.ptr) + w.len;
			}
			const title = try allocator.dupe(u8, std.mem.trim(u8, line_text[0..end], " "));
			_ = std.ascii.upperString(title, title);
			allocator.free(line_text);
			line_text = title;
			drawn_title = try text.letterSpaced(allocator, title);
		} else if (options.small_caps > 0 and random.float(f32) < options.small_caps) {
			if (try small_caps_lines.plan(runs_arena.allocator(), random, small_caps_kinds[random.uintLessThan(usize, small_caps_kinds.len)], line_text)) |planned| {
				var drawn: std.ArrayList(u8) = .empty;
				defer drawn.deinit(allocator);
				for (planned.runs) |r| try drawn.appendSlice(allocator, r.text);
				const owned = try drawn.toOwnedSlice(allocator);
				allocator.free(line_text);
				line_text = owned;
				runs = planned.runs;
			}
		}
		defer if (!keep_text) allocator.free(line_text);

		const labels = ocrz.charset.encode(allocator, line_text) catch |err| switch (err) {
			error.OutOfMemory => return error.OutOfMemory,
			else => continue,
		};
		var keep_labels = false;
		defer if (!keep_labels) allocator.free(labels);
		if (labels.len == 0) continue;

		const pixel_height = options.min_pixel_height + (options.max_pixel_height - options.min_pixel_height) * random.float(f32);
		var style: render.LineStyle = .{ .pixel_height = pixel_height, .padding = @intFromFloat(@ceil(pixel_height * (0.15 + 0.35 * random.float(f32)))) };
		var strikes: []render.Strike = &.{};
		defer allocator.free(strikes);
		if (options.typewriter_strikes > 0 and runs == null and render.isMonospaced(font) and random.float(f32) < options.typewriter_strikes) {
			strikes = try typewriterStrikes(allocator, random, drawn_title orelse line_text, pixel_height);
			style.strikes = strikes;
		}
		const rendered = if (runs) |r| small_caps_lines.compose(allocator, font, r, pixel_height, style.padding) else render.renderLine(allocator, font, drawn_title orelse line_text, style);
		const line = rendered catch |err| switch (err) {
			error.OutOfMemory => return error.OutOfMemory,
			else => continue,
		};
		var keep_line = false;
		defer if (!keep_line) line.deinit(allocator);
		if (random.float(f32) < options.neighbor_lines) try addNeighbors(allocator, random, source, options, font, style, line);

		const verso_text = try chooseText(allocator, random, source, options, Face.of(font));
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
		if (options.polarity > 0 and random.float(f32) < options.polarity) applyPolarity(final_line, randomPolarity(random, final_line.width, final_line.height));
		// Frame exactly as inference does, so training and recognition see one pipeline.
		const framed = if (options.frame) try ocrz.recognize.frameLine(allocator, final_line) else null;
		defer if (framed) |fr| fr.deinit(allocator);
		const normalized = try ocrz.image.resizeToHeight(allocator, framed orelse final_line, options.height);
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

		try testing.expectEqual(@as(usize, ocrz.recognize.default_line_height * s.width), s.pixels.len);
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

test "samples for a taller architecture have its rows" {
	var fonts: [1]render.Font = undefined;
	const source = try testSource(&fonts);
	for (0..10) |seed| {
		var prng = Random.DefaultPrng.init(seed);
		const s = try make(testing.allocator, prng.random(), source, .{ .height = 48, .max_width = 2400 });
		defer s.deinit(testing.allocator);
		try testing.expectEqual(@as(usize, 48 * s.width), s.pixels.len);
		try testing.expect(s.width / 4 >= s.labels.len);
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
	const s = try make(testing.allocator, prng.random(), source, .{ .keep_degraded = true, .frame = true });
	defer s.deinit(testing.allocator);
	const degraded = s.degraded orelse return error.TestExpectedDegraded;
	try testing.expect(degraded.height > ocrz.recognize.default_line_height / 2);
	const framed = try ocrz.recognize.frameLine(testing.allocator, degraded);
	defer framed.deinit(testing.allocator);
	const resized = try ocrz.image.resizeToHeight(testing.allocator, framed, ocrz.recognize.default_line_height);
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
	const h = ocrz.recognize.default_line_height;
	const edge_rows = 4;
	for (0..10) |seed| {
		var a = Random.DefaultPrng.init(seed);
		var b = Random.DefaultPrng.init(seed);
		const plain: Options = .{ .tight_crop = 1, .neighbor_lines = 0, .profile = policy.Profile.none, .frame = true };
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
		// The same text unframed fills more of the model height.
		try testing.expect(inkRows(bare.pixels, bare.width) > inkRows(framed.pixels, framed.width));
	}
}

test "book lines get typographic quotes and hyphenated ends at the configured rates" {
	var fonts: [1]render.Font = undefined;
	const plain = try testSource(&fonts);
	const quoting = "\"Don't,\" she said, 'it's late, and the lamps are out.' He didn't answer; the clock's hands were still.";
	const source: Source = .{ .fonts = plain.fonts, .books = &.{quoting} };
	var curly: usize = 0;
	for (0..20) |seed| {
		var prng = Random.DefaultPrng.init(seed);
		const s = try make(testing.allocator, prng.random(), source, .{ .book_fraction = 1, .upper_fraction = 0, .smart_quotes = 1, .hyphenated_end = 0 });
		defer s.deinit(testing.allocator);
		try testing.expect(std.mem.indexOfAny(u8, s.text, "'\"") == null);
		if (std.mem.indexOf(u8, s.text, "’") != null) curly += 1;
	}
	try testing.expect(curly >= 10);
	// A typewriter face has no typographic quotes: its lines keep straight
	// ones and lose any the book text had.
	var mono = [1]render.Font{try render.Font.init(@embedFile("test_font_mono"))};
	const typed: Source = .{ .fonts = &mono, .books = &.{"“Don’t,” she said, 'it's late, and the lamps are out.' He didn’t answer; the clock's hands were still."} };
	var straight: usize = 0;
	for (0..20) |seed| {
		var prng = Random.DefaultPrng.init(seed);
		const s = try make(testing.allocator, prng.random(), typed, .{ .book_fraction = 1, .upper_fraction = 0, .smart_quotes = 1, .hyphenated_end = 0 });
		defer s.deinit(testing.allocator);
		for ([_][]const u8{ "‘", "’", "“", "”" }) |q| try testing.expect(std.mem.indexOf(u8, s.text, q) == null);
		if (std.mem.indexOfAny(u8, s.text, "'\"") != null) straight += 1;
	}
	try testing.expect(straight >= 10);
	// Ligatures: ae and oe set as æ and œ on that share of book lines (the
	// labels spell the ligatures), never without the option.
	const latin: Source = .{ .fonts = plain.fonts, .books = &.{"Caesar praised the coeur of the Aeduae, an oeuvre of Caesar; Caesar and the coeur again, oeuvre after oeuvre."} };
	var with: usize = 0;
	var without: usize = 0;
	for (0..20) |seed| {
		var p0 = Random.DefaultPrng.init(seed);
		const a = try make(testing.allocator, p0.random(), latin, .{ .book_fraction = 1, .upper_fraction = 0, .hyphenated_end = 0 });
		defer a.deinit(testing.allocator);
		var p1 = Random.DefaultPrng.init(seed);
		const b = try make(testing.allocator, p1.random(), latin, .{ .book_fraction = 1, .upper_fraction = 0, .hyphenated_end = 0, .ligatures = 1 });
		defer b.deinit(testing.allocator);
		without += @intFromBool(std.mem.indexOf(u8, a.text, "æ") != null or std.mem.indexOf(u8, a.text, "œ") != null);
		with += @intFromBool(std.mem.indexOf(u8, b.text, "æ") != null or std.mem.indexOf(u8, b.text, "œ") != null);
	}
	try testing.expectEqual(@as(usize, 0), without);
	try testing.expect(with >= 15);
	// Long s: on that share of book lines in a face that has the glyph, never
	// in one without it (the renderer would refuse the line), never without
	// the option.
	const essay: Source = .{ .fonts = plain.fonts, .books = &.{"The sister sees the vessel pass; this is the house and the mast, as is so."} };
	var long_with: usize = 0;
	var long_without: usize = 0;
	var long_no_glyph: usize = 0;
	for (0..20) |seed| {
		var p0 = Random.DefaultPrng.init(seed);
		const a = try chooseText(testing.allocator, p0.random(), essay, .{ .book_fraction = 1, .upper_fraction = 0, .hyphenated_end = 0, .smart_quotes = 0 }, .{ .long_s = true });
		defer testing.allocator.free(a);
		var p1 = Random.DefaultPrng.init(seed);
		const b = try chooseText(testing.allocator, p1.random(), essay, .{ .book_fraction = 1, .upper_fraction = 0, .hyphenated_end = 0, .smart_quotes = 0, .long_s = 1 }, .{ .long_s = true });
		defer testing.allocator.free(b);
		var p2 = Random.DefaultPrng.init(seed);
		const c = try chooseText(testing.allocator, p2.random(), essay, .{ .book_fraction = 1, .upper_fraction = 0, .hyphenated_end = 0, .smart_quotes = 0, .long_s = 1 }, .{ .long_s = false });
		defer testing.allocator.free(c);
		long_without += @intFromBool(std.mem.indexOf(u8, a, "ſ") != null);
		long_with += @intFromBool(std.mem.indexOf(u8, b, "ſ") != null);
		long_no_glyph += @intFromBool(std.mem.indexOf(u8, c, "ſ") != null);
	}
	try testing.expectEqual(@as(usize, 0), long_without);
	try testing.expectEqual(@as(usize, 0), long_no_glyph);
	try testing.expect(long_with >= 15);
	// Typewriter strikes jitter only monospaced faces: a proportional face
	// samples byte for byte as without them (no random draws), while a
	// typewriter face keeps its text and changes its ink.
	for (0..5) |seed| {
		var p0 = Random.DefaultPrng.init(seed);
		const a = try make(testing.allocator, p0.random(), plain, .{ .book_fraction = 1, .hyphenated_end = 0 });
		defer a.deinit(testing.allocator);
		var p1 = Random.DefaultPrng.init(seed);
		const b = try make(testing.allocator, p1.random(), plain, .{ .book_fraction = 1, .hyphenated_end = 0, .typewriter_strikes = 1 });
		defer b.deinit(testing.allocator);
		try testing.expectEqualStrings(a.text, b.text);
		try testing.expectEqualSlices(f32, a.pixels, b.pixels);
	}
	var struck: usize = 0;
	for (0..5) |seed| {
		var p0 = Random.DefaultPrng.init(seed);
		const a = try make(testing.allocator, p0.random(), typed, .{ .book_fraction = 1, .hyphenated_end = 0 });
		defer a.deinit(testing.allocator);
		var p1 = Random.DefaultPrng.init(seed);
		const b = try make(testing.allocator, p1.random(), typed, .{ .book_fraction = 1, .hyphenated_end = 0, .typewriter_strikes = 1 });
		defer b.deinit(testing.allocator);
		try testing.expectEqualStrings(a.text, b.text);
		struck += @intFromBool(a.width != b.width or !std.mem.eql(f32, a.pixels, b.pixels));
	}
	try testing.expectEqual(@as(usize, 5), struck);
	// Letter-spaced titles: drawn "J A R D I N", labeled "JARDIN" (one to
	// three words in capitals), so the drawing is much wider per label letter.
	var spaced_width: f32 = 0;
	var plain_width: f32 = 0;
	for (0..10) |seed| {
		var prng = Random.DefaultPrng.init(seed);
		const s = try make(testing.allocator, prng.random(), plain, .{ .book_fraction = 1, .letter_spaced = 1, .hyphenated_end = 0 });
		defer s.deinit(testing.allocator);
		var words = std.mem.tokenizeScalar(u8, s.text, ' ');
		var count: usize = 0;
		while (words.next()) |w| {
			count += 1;
			try testing.expect(w.len > 1 or count > 1);
			for (w) |c| try testing.expect(!std.ascii.isLower(c));
		}
		try testing.expect(count >= 1 and count <= 3);
		spaced_width += @as(f32, @floatFromInt(s.width)) / @as(f32, @floatFromInt(s.labels.len));
		var again = Random.DefaultPrng.init(seed + 100);
		const p = try make(testing.allocator, again.random(), plain, .{ .book_fraction = 1, .upper_fraction = 1, .hyphenated_end = 0 });
		defer p.deinit(testing.allocator);
		plain_width += @as(f32, @floatFromInt(p.width)) / @as(f32, @floatFromInt(p.labels.len));
	}
	try testing.expect(spaced_width > 1.5 * plain_width);
	var hyphenated: usize = 0;
	for (0..20) |seed| {
		var prng = Random.DefaultPrng.init(seed);
		const s = try make(testing.allocator, prng.random(), plain, .{ .book_fraction = 1, .upper_fraction = 0, .hyphenated_end = 1 });
		defer s.deinit(testing.allocator);
		if (std.mem.endsWith(u8, s.text, "-")) hyphenated += 1;
	}
	// Short next words ("of", "it") are never split, so fewer than the rate.
	try testing.expect(hyphenated >= 6);
}

fn inkRows(pixels: []const f32, width: u32) usize {
	var rows: usize = 0;
	var y: usize = 0;
	while (y * width < pixels.len) : (y += 1) {
		if (std.mem.max(f32, pixels[y * width ..][0..width]) > 0.5) rows += 1;
	}
	return rows;
}

test "by default training lines are not framed: resizing the kept image reproduces them" {
	var fonts: [1]render.Font = undefined;
	const source = try testSource(&fonts);
	var prng = Random.DefaultPrng.init(8);
	const s = try make(testing.allocator, prng.random(), source, .{ .keep_degraded = true });
	defer s.deinit(testing.allocator);
	const degraded = s.degraded orelse return error.TestExpectedDegraded;
	const resized = try ocrz.image.resizeToHeight(testing.allocator, degraded, ocrz.recognize.default_line_height);
	defer resized.deinit(testing.allocator);
	const ink = try testing.allocator.alloc(f32, resized.pixels.len);
	defer testing.allocator.free(ink);
	ocrz.recognize.inkFromGray(f32, resized, ink);
	try testing.expectEqualSlices(f32, s.pixels, ink);
}

test "polarity flips are their own inverse and a seam flips exactly one side" {
	var pixels: [6 * 4]u8 = undefined;
	for (&pixels, 0..) |*p, i| p.* = @intCast(i * 10);
	const original = pixels;
	const img: ocrz.image.Gray = .{ .width = 6, .height = 4, .pixels = &pixels };
	applyPolarity(img, .invert);
	for (pixels, original) |p, o| try testing.expectEqual(255 - o, p);
	applyPolarity(img, .invert);
	try testing.expectEqualSlices(u8, &original, &pixels);
	// Vertical seam at x = 3: the side with x < 3 is flipped.
	const seam: Polarity = .{ .seam = .{ .nx = 1, .ny = 0, .offset = 3 } };
	applyPolarity(img, seam);
	for (0..4) |y| for (0..6) |x| {
		const i = y * 6 + x;
		try testing.expectEqual(if (x < 3) 255 - original[i] else original[i], pixels[i]);
	};
	applyPolarity(img, seam);
	try testing.expectEqualSlices(u8, &original, &pixels);
}

test "a real line is framed, resized and converted exactly as inference reads it" {
	var fonts: [1]render.Font = undefined;
	const synthetic = try testSource(&fonts);
	const image = try ocrz.image.Gray.init(testing.allocator, 120, 30);
	defer image.deinit(testing.allocator);
	for (image.pixels, 0..) |*p, i| p.* = if ((i % 120) % 7 < 2 and (i / 120) > 5 and (i / 120) < 25) 30 else 225;
	const labels = try ocrz.charset.encode(testing.allocator, "real");
	defer testing.allocator.free(labels);
	const real = [_]RealLine{.{ .image = image, .text = "real", .labels = labels }};
	const source: Source = .{ .fonts = synthetic.fonts, .books = synthetic.books, .real = &real };
	var prng = std.Random.DefaultPrng.init(3);
	const s = try make(testing.allocator, prng.random(), source, .{ .real_fraction = 1 });
	defer s.deinit(testing.allocator);
	try testing.expectEqualStrings("real", s.text);
	try testing.expectEqualSlices(u32, labels, s.labels);
	const framed = try ocrz.recognize.frameLine(testing.allocator, image);
	defer framed.deinit(testing.allocator);
	const resized = try ocrz.image.resizeToHeight(testing.allocator, framed, ocrz.recognize.default_line_height);
	defer resized.deinit(testing.allocator);
	const expected = try testing.allocator.alloc(f32, resized.pixels.len);
	defer testing.allocator.free(expected);
	ocrz.recognize.inkFromGray(f32, resized, expected);
	try testing.expectEqual(resized.width, s.width);
	try testing.expectEqualSlices(f32, expected, s.pixels);
	// With no real share, samples come from the books as before.
	const t = try make(testing.allocator, prng.random(), source, .{});
	defer t.deinit(testing.allocator);
	try testing.expect(!std.mem.eql(u8, "real", t.text));
}

test "a real line parses from PGM bytes and text; unusable ones are skipped" {
	const arena_state = std.heap.ArenaAllocator.init(testing.allocator);
	var arena = arena_state;
	defer arena.deinit();
	const a = arena.allocator();
	const pgm = "P5\n4 2\n255\n" ++ [_]u8{ 0, 255, 0, 255, 255, 0, 255, 0 };
	const line = (try parseRealLine(a, pgm, "ab\n")) orelse return error.TestExpectedLine;
	try testing.expectEqual(@as(u32, 4), line.image.width);
	try testing.expectEqualStrings("ab", line.text);
	const ab = try ocrz.charset.encode(testing.allocator, "ab");
	defer testing.allocator.free(ab);
	try testing.expectEqualSlices(u32, ab, line.labels);
	try testing.expect(try parseRealLine(a, "not a pgm", "ab") == null);
	try testing.expect(try parseRealLine(a, pgm, "") == null);
	try testing.expect(try parseRealLine(a, pgm, "\u{10FFFF}") == null);
}

test "small-caps lines draw capitals where the book has lowercase, spelling the same span" {
	var fonts: [1]render.Font = undefined;
	const source = try testSource(&fonts);
	const lower_book = try std.ascii.allocLowerString(testing.allocator, book);
	defer testing.allocator.free(lower_book);
	for (0..20) |seed| {
		var prng = Random.DefaultPrng.init(seed);
		const s = try make(testing.allocator, prng.random(), source, .{ .book_fraction = 1, .upper_fraction = 0, .smart_quotes = 0, .hyphenated_end = 0, .small_caps = 1 });
		defer s.deinit(testing.allocator);
		const lower = try std.ascii.allocLowerString(testing.allocator, s.text);
		defer testing.allocator.free(lower);
		try testing.expect(std.mem.indexOf(u8, lower_book, lower) != null);
		try testing.expect(std.mem.indexOf(u8, book, s.text) == null);
	}
}
