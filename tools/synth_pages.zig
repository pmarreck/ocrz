//! Developer tool (not shipped): write synthetic pages with exact layout truth.
//! For each page: ID.pgm (the page), ID.json (truth, format in
//! docs/synthetic-page-truth.md) and gt/ID.txt (every line's text in reading
//! order, for tools/score-pages).
//! Usage: ocrz-synth-pages --fonts DIR [--fonts DIR ...] --text DIR --out DIR
//!                         --count N [--seed N] [--split held-out|train|all]
//!                         [--damage none|default|everything] [--weights text|all]
//! Text comes from Project Gutenberg files in --text, split into paragraphs at
//! blank lines; fonts and books are split by the same file-name hash as the
//! trainer, so --split held-out (the default) uses neither trained fonts nor
//! trained books. --weights text (the default) leaves out Thin, Hairline,
//! ExtraLight and UltraLight faces, which books rarely set body text in.
const std = @import("std");
const ocrz = @import("ocrz");
const render = @import("render");
const text = @import("text");
const page = @import("page");
const page_damage = @import("page_damage");
const corpus_split = @import("corpus_split");
const Allocator = std.mem.Allocator;

fn usage() noreturn {
	std.debug.print("usage: ocrz-synth-pages --fonts DIR [--fonts DIR ...] --text DIR --out DIR --count N [--seed N] [--split held-out|train|all] [--damage none|default|everything] [--weights text|all]\n", .{});
	std.process.exit(2);
}

const Split = enum { held_out, train, all };

/// Headings in Gutenberg plain text: short paragraphs that are all capitals
/// ("CHAPTER IV.", "THE END") or start with a sectioning word ("Chapter 3").
pub fn looksLikeHeading(paragraph: []const u8) bool {
	if (paragraph.len == 0 or paragraph.len > 60) return false;
	for ([_][]const u8{ "Chapter ", "CHAPTER ", "Book ", "BOOK ", "Part ", "PART ", "Section ", "SECTION " }) |prefix| {
		if (std.mem.startsWith(u8, paragraph, prefix)) return true;
	}
	var letters: usize = 0;
	for (paragraph) |c| {
		if (std.ascii.isLower(c)) return false;
		if (std.ascii.isUpper(c)) letters += 1;
	}
	return letters >= 3;
}

/// Paragraphs of a Gutenberg book: blank-line separated blocks of the body,
/// whitespace normalized, typographic quotes applied.
fn paragraphsOf(arena: Allocator, raw: []const u8) ![]page.Paragraph {
	var out: std.ArrayList(page.Paragraph) = .empty;
	const body = text.stripGutenberg(raw);
	var start: usize = 0;
	var i: usize = 0;
	while (i <= body.len) : (i += 1) {
		const at_end = i == body.len;
		// A blank line: newline, optional CR/spaces, newline.
		var blank = false;
		if (!at_end and body[i] == '\n') {
			var j = i + 1;
			while (j < body.len and (body[j] == '\r' or body[j] == ' ' or body[j] == '\t')) j += 1;
			blank = j < body.len and body[j] == '\n';
		}
		if (!at_end and !blank) continue;
		const normalized = try text.normalizeWhitespace(arena, body[start..i]);
		// Gutenberg marks italics as _word_; a printed page shows no underscores.
		const block = try std.mem.replaceOwned(u8, arena, normalized, "_", "");
		if (block.len > 0) {
			const quoted = try text.smartQuotes(arena, block);
			try out.append(arena, .{ .text = quoted, .heading = looksLikeHeading(block) });
		}
		start = i + 1;
	}
	return out.toOwnedSlice(arena);
}

/// Longest running head taken from a book title.
const max_running_head = 40;

/// The book's title from the Gutenberg header ("Title: ..."), for running
/// heads; empty when missing or too long for a header line.
pub fn gutenbergTitle(raw: []const u8) []const u8 {
	const marker = "Title: ";
	const at = std.mem.indexOf(u8, raw, marker) orelse return "";
	const from = at + marker.len;
	const to = std.mem.indexOfAnyPos(u8, raw, from, "\r\n") orelse raw.len;
	const title = std.mem.trim(u8, raw[from..to], " \t");
	return if (title.len <= max_running_head) title else "";
}

fn coversText(font: *const render.Font, s: []const u8) bool {
	const view = std.unicode.Utf8View.init(s) catch return false;
	var it = view.iterator();
	while (it.nextCodepoint()) |cp| {
		if (cp == ' ') continue;
		if (!font.hasGlyph(cp)) return false;
	}
	return true;
}

const NamedFont = struct { name: []const u8, font: render.Font };

/// Fonts from `dirs` with their file names, filtered and split exactly as
/// corpus_split.loadFonts does (usable name, basic Latin coverage, held-out
/// hash), and without thin weights unless `thin` is set.
fn loadNamedFonts(arena: Allocator, io: std.Io, dirs: []const []const u8, split: Split, thin: bool) ![]NamedFont {
	var fonts: std.ArrayList(NamedFont) = .empty;
	var seen = std.StringHashMap(void).init(arena);
	for (dirs) |dir_path| {
		var dir = try std.Io.Dir.cwd().openDir(io, dir_path, .{ .iterate = true });
		defer dir.close(io);
		var walker = try dir.walk(arena);
		defer walker.deinit();
		while (try walker.next(io)) |entry| {
			if (entry.kind != .file and entry.kind != .sym_link) continue;
			const lower = try std.ascii.allocLowerString(arena, entry.basename);
			if (!std.mem.endsWith(u8, lower, ".ttf") and !std.mem.endsWith(u8, lower, ".otf")) continue;
			if (!corpus_split.isUsableFontName(entry.basename) or seen.contains(lower)) continue;
			if (!thin and page.isThinWeightName(entry.basename)) continue;
			const held = corpus_split.isHeldOut(entry.basename);
			if ((split == .held_out and !held) or (split == .train and held)) continue;
			try seen.put(lower, {});
			const bytes = entry.dir.readFileAlloc(io, entry.basename, arena, .limited(64 << 20)) catch continue;
			const font = render.Font.init(bytes) catch continue;
			if (!corpus_split.coversBasicLatin(&font)) continue;
			try fonts.append(arena, .{ .name = try arena.dupe(u8, entry.basename), .font = font });
		}
	}
	// Directory order is not stable across machines; sort so seeds reproduce.
	std.mem.sort(NamedFont, fonts.items, {}, struct {
		fn lt(_: void, a: NamedFont, b: NamedFont) bool {
			return std.mem.lessThan(u8, a.name, b.name);
		}
	}.lt);
	return fonts.toOwnedSlice(arena);
}

/// Characters of source text offered per page: more than any page holds.
const source_chars_per_page = 16_000;

pub fn main(init: std.process.Init) !void {
	const gpa = init.gpa;
	const io = init.io;
	const arena = init.arena.allocator();
	const args = try init.minimal.args.toSlice(arena);
	var font_dirs: std.ArrayList([]const u8) = .empty;
	var text_dir: ?[]const u8 = null;
	var out_dir: ?[]const u8 = null;
	var count: usize = 0;
	var seed: u64 = 1;
	var split: Split = .held_out;
	var profile: page_damage.Profile = .none;
	var thin_weights = false;
	var i: usize = 1;
	while (i + 1 < args.len) : (i += 2) {
		const flag = args[i];
		const value = args[i + 1];
		if (std.mem.eql(u8, flag, "--fonts")) try font_dirs.append(arena, value)
		else if (std.mem.eql(u8, flag, "--text")) text_dir = value
		else if (std.mem.eql(u8, flag, "--out")) out_dir = value
		else if (std.mem.eql(u8, flag, "--count")) count = try std.fmt.parseInt(usize, value, 10)
		else if (std.mem.eql(u8, flag, "--seed")) seed = try std.fmt.parseInt(u64, value, 10)
		else if (std.mem.eql(u8, flag, "--split")) {
			split = if (std.mem.eql(u8, value, "train")) .train else if (std.mem.eql(u8, value, "all")) .all else if (std.mem.eql(u8, value, "held-out")) .held_out else usage();
		} else if (std.mem.eql(u8, flag, "--weights")) {
			thin_weights = if (std.mem.eql(u8, value, "all")) true else if (std.mem.eql(u8, value, "text")) false else usage();
		} else if (std.mem.eql(u8, flag, "--damage")) {
			profile = if (std.mem.eql(u8, value, "none")) .none else if (std.mem.eql(u8, value, "everything")) .everything else if (std.mem.eql(u8, value, "default")) .{} else usage();
		} else usage();
	}
	if (i != args.len or font_dirs.items.len == 0 or text_dir == null or out_dir == null or count == 0) usage();

	const font_pool = try loadNamedFonts(arena, io, font_dirs.items, split, thin_weights);
	if (font_pool.len == 0) {
		std.debug.print("ocrz-synth-pages: no usable fonts in the {s} split\n", .{@tagName(split)});
		std.process.exit(1);
	}

	var books: std.ArrayList([]page.Paragraph) = .empty;
	var titles: std.ArrayList([]const u8) = .empty;
	{
		var dir = try std.Io.Dir.cwd().openDir(io, text_dir.?, .{ .iterate = true });
		defer dir.close(io);
		var it = dir.iterate();
		while (try it.next(io)) |entry| {
			if (!std.mem.endsWith(u8, entry.name, ".txt")) continue;
			const held = corpus_split.isHeldOut(entry.name);
			if ((split == .held_out and !held) or (split == .train and held)) continue;
			const raw = try dir.readFileAlloc(io, entry.name, arena, .limited(64 << 20));
			const paragraphs = try paragraphsOf(arena, raw);
			if (paragraphs.len < 20) continue;
			try books.append(arena, paragraphs);
			try titles.append(arena, gutenbergTitle(raw));
		}
	}
	if (books.items.len == 0) {
		std.debug.print("ocrz-synth-pages: no books in the {s} split\n", .{@tagName(split)});
		std.process.exit(1);
	}

	const cwd = std.Io.Dir.cwd();
	try cwd.createDirPath(io, out_dir.?);
	var dir = try cwd.openDir(io, out_dir.?, .{});
	defer dir.close(io);
	try dir.createDirPath(io, "gt");
	var name_buf: [64]u8 = undefined;
	var source: std.ArrayList(page.Paragraph) = .empty;
	defer source.deinit(gpa);
	for (0..count) |index| {
		// Each page has its own stream, so any page can be regenerated alone.
		var prng = std.Random.DefaultPrng.init(seed *% 0x9E3779B97F4A7C15 +% index);
		const random = prng.random();
		const named = &font_pool[random.uintLessThan(usize, font_pool.len)];
		const font = &named.font;
		const book_index = random.uintLessThan(usize, books.items.len);
		const book = books.items[book_index];
		source.clearRetainingCapacity();
		var chars: usize = 0;
		var p = random.uintLessThan(usize, book.len);
		while (chars < source_chars_per_page and p < book.len) : (p += 1) {
			if (!coversText(font, book[p].text)) continue;
			try source.append(gpa, book[p]);
			chars += book[p].text.len;
		}
		var head_buf: [64]u8 = undefined;
		var head = titles.items[book_index];
		if (!coversText(font, head)) head = "";
		if (head.len > 0 and random.boolean()) head = std.ascii.upperString(head_buf[0..head.len], head);
		const spec: page.Spec = .{
			.page_number = random.intRangeAtMost(u32, 1, 480),
			.running_head = head,
			.footer_text = if (random.uintLessThan(u8, 4) == 0) head else "",
		};
		var composed = page.compose(gpa, random, .{ .body = font }, spec, source.items, .{}) catch |err| {
			std.debug.print("ocrz-synth-pages: page {d}: {s}; skipped\n", .{ index, @errorName(err) });
			continue;
		};
		defer composed.deinit(gpa);
		composed.truth.font = named.name;
		if (profile.any()) {
			// Show-through: another page of the same book, composed the same way.
			var verso_prng = std.Random.DefaultPrng.init(seed *% 0xC2B2AE3D27D4EB4F +% index);
			const verso = page.compose(gpa, verso_prng.random(), .{ .body = font }, spec, source.items, composed.truth.end) catch null;
			defer if (verso) |v| v.deinit(gpa);
			try page_damage.damage(gpa, random, &composed.image, &composed.truth, if (verso) |v| v.image else null, profile);
		}

		const id = try std.fmt.bufPrint(&name_buf, "page-{d:0>4}", .{index});
		const pgm = try ocrz.image.encodePgm(gpa, composed.image);
		defer gpa.free(pgm);
		try dir.writeFile(io, .{ .sub_path = try std.fmt.allocPrint(arena, "{s}.pgm", .{id}), .data = pgm });
		const json = try page.encodeTruth(gpa, composed.truth);
		defer gpa.free(json);
		try dir.writeFile(io, .{ .sub_path = try std.fmt.allocPrint(arena, "{s}.json", .{id}), .data = json });
		var lines: std.ArrayList(u8) = .empty;
		defer lines.deinit(gpa);
		for (composed.truth.lines) |l| {
			try lines.appendSlice(gpa, l.text);
			try lines.append(gpa, '\n');
		}
		try dir.writeFile(io, .{ .sub_path = try std.fmt.allocPrint(arena, "gt/{s}.txt", .{id}), .data = lines.items });
	}
}

test "running head from the Gutenberg title line" {
	try std.testing.expectEqualStrings("Don Quixote", gutenbergTitle("The Project Gutenberg eBook\r\n\r\nTitle: Don Quixote\r\nAuthor: Cervantes\r\n"));
	try std.testing.expectEqualStrings("", gutenbergTitle("no header here"));
	try std.testing.expectEqualStrings("", gutenbergTitle("Title: The Life and Opinions of Tristram Shandy, Gentleman\n"));
}

test "heading classifier over a set of Gutenberg paragraphs" {
	const headings = [_][]const u8{ "CHAPTER IV.", "Chapter 12", "THE END", "BOOK THE FIRST", "PART II", "PREFACE.", "Section 3. Of Rent" };
	const body = [_][]const u8{ "It was the best of times.", "Dear Sir,", "I.", "“Yes,” said he.", "A", "OK", "The Project Gutenberg eBook of Moby Dick", "" };
	for (headings) |h| try std.testing.expect(looksLikeHeading(h));
	for (body) |b| try std.testing.expect(!looksLikeHeading(b));
}
