//! Training text: word-aligned spans sampled from public-domain books, plus
//! generated strings (numbers, dates, money, legal citations, random symbols)
//! so the recognizer cannot lean on English word statistics alone.
const std = @import("std");
const Allocator = std.mem.Allocator;
const Random = std.Random;
const charset = @import("ocrz").charset;

/// The body of a Project Gutenberg plain-text file, between its START and END markers.
pub fn stripGutenberg(text: []const u8) []const u8 {
	var body = text;
	if (std.mem.indexOf(u8, body, "*** START OF")) |start| {
		const line_end = std.mem.indexOfScalarPos(u8, body, start, '\n') orelse body.len;
		body = body[@min(line_end + 1, body.len)..];
	}
	if (std.mem.indexOf(u8, body, "*** END OF")) |end| body = body[0..end];
	return body;
}

/// Collapse every whitespace run (including newlines) to one space and trim.
pub fn normalizeWhitespace(allocator: Allocator, text: []const u8) Allocator.Error![]u8 {
	var out: std.ArrayList(u8) = .empty;
	errdefer out.deinit(allocator);
	var it = std.mem.tokenizeAny(u8, text, " \t\r\n\x0b\x0c");
	while (it.next()) |word| {
		if (out.items.len > 0) try out.append(allocator, ' ');
		try out.appendSlice(allocator, word);
	}
	return out.toOwnedSlice(allocator);
}

fn isBoundary(body: []const u8, end: usize) bool {
	return end == body.len or body[end] == ' ';
}

/// Pick a word-aligned span of `body` (normalized text) of roughly
/// min_chars..max_chars bytes. Returns a slice of `body`.
pub fn sampleSpan(random: Random, body: []const u8, min_chars: usize, max_chars: usize) []const u8 {
	if (body.len <= min_chars) return body;
	var start = random.uintAtMost(usize, body.len - min_chars);
	if (start > 0) {
		// Advance to the beginning of the next word.
		start = if (std.mem.indexOfScalarPos(u8, body, start, ' ')) |space| space + 1 else 0;
		if (start >= body.len) start = 0;
	}
	const target = random.intRangeAtMost(usize, min_chars, max_chars);
	const limit = @min(start + target, body.len);
	var end = limit;
	while (end > start and !isBoundary(body, end)) end -= 1;
	if (end == start) {
		// A single word longer than the target: take the whole word.
		end = std.mem.indexOfScalarPos(u8, body, start, ' ') orelse body.len;
	}
	return std.mem.trim(u8, body[start..end], " ");
}

/// Typographic quotes as printers set them: ASCII ' and " become ‘ “ at a
/// word start (after a space, an opening bracket or the line start) and ’ ”
/// elsewhere, so apostrophes come out as ’. Plain-text corpora use ASCII
/// quotes, while printed pages (and most transcriptions of them) do not.
pub fn smartQuotes(allocator: Allocator, line: []const u8) Allocator.Error![]u8 {
	var out: std.ArrayList(u8) = .empty;
	errdefer out.deinit(allocator);
	for (line, 0..) |c, i| {
		const opening = i == 0 or switch (line[i - 1]) {
			' ', '(', '[', '{' => true,
			else => false,
		};
		switch (c) {
			'\'' => try out.appendSlice(allocator, if (opening) "‘" else "’"),
			'"' => try out.appendSlice(allocator, if (opening) "“" else "”"),
			else => try out.append(allocator, c),
		}
	}
	return out.toOwnedSlice(allocator);
}

/// `line` with ae and oe set as the ligatures older print used, so training
/// lines show æ œ Æ Œ, which book text from the corpus rarely spells (BHL
/// truth: Fringillidæ, cœur). ae becomes æ except before l (Michael,
/// Israel); oe becomes œ at the start of a word or before u or i (œdema,
/// cœur, œil), never in English does, shoe, poet. A capital first letter
/// gives the capital ligature.
pub fn ligatured(allocator: Allocator, line: []const u8) Allocator.Error![]u8 {
	var out: std.ArrayList(u8) = .empty;
	errdefer out.deinit(allocator);
	var i: usize = 0;
	while (i < line.len) : (i += 1) {
		const c = line[i];
		const next: u8 = if (i + 1 < line.len) line[i + 1] else 0;
		const after: u8 = if (i + 2 < line.len) std.ascii.toLower(line[i + 2]) else 0;
		const word_start = i == 0 or !std.ascii.isAlphabetic(line[i - 1]);
		const lower_c = std.ascii.toLower(c);
		if (lower_c == 'a' and std.ascii.toLower(next) == 'e' and after != 'l') {
			try out.appendSlice(allocator, if (std.ascii.isUpper(c)) "Æ" else "æ");
			i += 1;
		} else if (lower_c == 'o' and std.ascii.toLower(next) == 'e' and (word_start or after == 'u' or after == 'i')) {
			try out.appendSlice(allocator, if (std.ascii.isUpper(c)) "Œ" else "œ");
			i += 1;
		} else try out.append(allocator, c);
	}
	return out.toOwnedSlice(allocator);
}

/// `line` with lowercase s set as long s (ſ) where older print did: inside
/// and at the start of a word, but round s at its end (before anything but a
/// letter: space, punctuation, an apostrophe, a line-end hyphen) and before
/// f (transfer, misfortune). German print also set round s at the end of a
/// syllable (Haustür), which needs morphology; a training line's image and
/// label agree either way, and the LM reads ſ as s.
pub fn longS(allocator: Allocator, line: []const u8) Allocator.Error![]u8 {
	var out: std.ArrayList(u8) = .empty;
	errdefer out.deinit(allocator);
	for (line, 0..) |c, i| {
		const next: u8 = if (i + 1 < line.len) line[i + 1] else 0;
		// A letter follows: ASCII, or a Latin-1 or Extended-A letter's lead byte.
		const letter_next = std.ascii.isAlphabetic(next) or (next >= 0xC3 and next <= 0xC5);
		if (c == 's' and letter_next and next != 'f') try out.appendSlice(allocator, "ſ") else try out.append(allocator, c);
	}
	return out.toOwnedSlice(allocator);
}

/// Quotes as a typewriter prints them: every typographic single (‘ ’ ‚) and
/// double (“ ” „) quote becomes ASCII ' or ", the inverse of smartQuotes up
/// to its choice of opening and closing forms.
pub fn straightQuotes(allocator: Allocator, line: []const u8) Allocator.Error![]u8 {
	var out: std.ArrayList(u8) = .empty;
	errdefer out.deinit(allocator);
	var i: usize = 0;
	while (i < line.len) {
		const replacements = [_]struct { []const u8, u8 }{ .{ "‘", '\'' }, .{ "’", '\'' }, .{ "‚", '\'' }, .{ "“", '"' }, .{ "”", '"' }, .{ "„", '"' } };
		const matched = for (replacements) |r| {
			if (std.mem.startsWith(u8, line[i..], r[0])) break r;
		} else null;
		if (matched) |r| {
			try out.append(allocator, r[1]);
			i += r[0].len;
		} else {
			try out.append(allocator, line[i]);
			i += 1;
		}
	}
	return out.toOwnedSlice(allocator);
}

/// A title as typists letter-spaced it: one space between the letters of a
/// word and three between words ("J A R D I N   D E S"). Words are runs of
/// non-space characters; codepoints, not bytes, are spaced.
pub fn letterSpaced(allocator: Allocator, line: []const u8) Allocator.Error![]u8 {
	var out: std.ArrayList(u8) = .empty;
	errdefer out.deinit(allocator);
	var words = std.mem.tokenizeScalar(u8, line, ' ');
	var first_word = true;
	while (words.next()) |word| {
		if (!first_word) try out.appendSlice(allocator, "   ");
		first_word = false;
		var i: usize = 0;
		while (i < word.len) {
			const n = std.unicode.utf8ByteSequenceLength(word[i]) catch 1;
			if (i > 0) try out.append(allocator, ' ');
			try out.appendSlice(allocator, word[i..@min(i + n, word.len)]);
			i += n;
		}
	}
	return out.toOwnedSlice(allocator);
}

/// Shortest word part kept on either side of a line-end hyphen.
const min_hyphen_part = 2;

/// `span` (a slice of `body`) followed by a hyphenated prefix of the next word,
/// like a printed line broken mid-word ("... de-"); a plain copy of `span`
/// when no following word is long enough to split.
pub fn withHyphenatedTail(allocator: Allocator, random: Random, body: []const u8, span: []const u8) Allocator.Error![]u8 {
	const end = @intFromPtr(span.ptr) - @intFromPtr(body.ptr) + span.len;
	const start = if (end < body.len and body[end] == ' ') end + 1 else return allocator.dupe(u8, span);
	const word_end = std.mem.indexOfScalarPos(u8, body, start, ' ') orelse body.len;
	// Only the leading letters split ("times," breaks as "ti-").
	var letters = start;
	while (letters < word_end and std.ascii.isAlphabetic(body[letters])) letters += 1;
	const word = body[start..letters];
	if (word.len < 2 * min_hyphen_part) return allocator.dupe(u8, span);
	const cut = random.intRangeAtMost(usize, min_hyphen_part, word.len - min_hyphen_part);
	return std.mem.concat(allocator, u8, &.{ span, " ", word[0..cut], "-" });
}

const months = [_][]const u8{ "January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December" };
const reporters = [_][]const u8{ "U.S.", "S. Ct.", "F.2d", "F.3d", "F. Supp.", "N.Y.2d", "Cal. App.", "L. Ed." };

/// A generated line (caller owns): one of numbers, dates, money, citations, symbol soup.
pub fn generateLine(allocator: Allocator, random: Random) Allocator.Error![]u8 {
	var out: std.ArrayList(u8) = .empty;
	errdefer out.deinit(allocator);
	switch (random.uintLessThan(u8, 6)) {
		0 => try out.print(allocator, "No. {d}, page {d} of {d}; tel. ({d}) {d}-{d:0>4}", .{
			random.uintLessThan(u32, 100_000), random.uintAtMost(u32, 900) + 1, random.uintAtMost(u32, 999) + 1,
			200 + random.uintLessThan(u32, 800), 200 + random.uintLessThan(u32, 800), random.uintLessThan(u32, 10_000),
		}),
		1 => try out.print(allocator, "{s} {d}, {d}; {d:0>2}/{d:0>2}/{d}", .{
			months[random.uintLessThan(usize, months.len)], random.intRangeAtMost(u32, 1, 31), random.intRangeAtMost(u32, 1600, 2030),
			random.intRangeAtMost(u32, 1, 12), random.intRangeAtMost(u32, 1, 28), random.intRangeAtMost(u32, 1900, 2030),
		}),
		2 => try out.print(allocator, "${d}.{d:0>2} | £{d} {d}s. {d}d. | €{d},{d:0>2} | {d}% off", .{
			random.uintLessThan(u32, 100_000), random.uintLessThan(u32, 100), random.uintLessThan(u32, 500), random.uintLessThan(u32, 20),
			random.uintLessThan(u32, 12), random.uintLessThan(u32, 10_000), random.uintLessThan(u32, 100), random.uintAtMost(u32, 99),
		}),
		3 => try out.print(allocator, "{d} {s} {d} ({d}); {d} U.S.C. § {d}(a)(2); Id. at {d}–{d}.", .{
			random.intRangeAtMost(u32, 1, 600), reporters[random.uintLessThan(usize, reporters.len)], random.intRangeAtMost(u32, 1, 1500), random.intRangeAtMost(u32, 1790, 2025),
			random.intRangeAtMost(u32, 1, 52), random.intRangeAtMost(u32, 1, 9999), random.intRangeAtMost(u32, 1, 500), random.intRangeAtMost(u32, 501, 999),
		}),
		4 => {
			// Symbol soup with word-like spacing: mostly printable ASCII (the first 95
			// alphabet entries), occasionally anything, so rare letters stay rare.
			const len = random.intRangeAtMost(usize, 5, 40);
			var since_space: usize = 0;
			for (0..len) |_| {
				const pool = if (random.float(f32) < 0.9) charset.symbols[0..95] else charset.symbols;
				var cp = pool[random.uintLessThan(usize, pool.len)];
				if (cp == ' ' or since_space > 8) cp = if (since_space == 0) 'x' else ' ';
				since_space = if (cp == ' ') 0 else since_space + 1;
				var buf: [4]u8 = undefined;
				const n = std.unicode.utf8Encode(cp, &buf) catch unreachable;
				try out.appendSlice(allocator, buf[0..n]);
			}
		},
		else => try out.print(allocator, "SECTION {d}. {s} {d}, {d}", .{
			random.intRangeAtMost(u32, 1, 99), months[random.uintLessThan(usize, months.len)], random.intRangeAtMost(u32, 1, 31), random.intRangeAtMost(u32, 1700, 2030),
		}),
	}
	const trimmed_len = std.mem.trimEnd(u8, out.items, " ").len;
	out.shrinkRetainingCapacity(trimmed_len);
	return out.toOwnedSlice(allocator);
}

// ── Tests ───────────────────────────────────────────────────────────

const testing = std.testing;

test "ligatured sets ae and oe as æ and œ where print did, and leaves English alone" {
	const cases = [_][2][]const u8{
		.{ "Family FRINGILLIDAE, subfamily Emberizinae.", "Family FRINGILLIDÆ, subfamily Emberizinæ." },
		.{ "Caesar and the Aeneid", "Cæsar and the Æneid" },
		.{ "le coeur, une oeuvre, son oeil; oedema", "le cœur, une œuvre, son œil; œdema" },
		.{ "OEUVRES COMPLETES", "ŒUVRES COMPLETES" },
		// English: Michael, does, shoe, poet stay as they are.
		.{ "Michael does not shoe the poet in Israel.", "Michael does not shoe the poet in Israel." },
	};
	for (cases) |c| {
		const out = try ligatured(testing.allocator, c[0]);
		defer testing.allocator.free(out);
		try testing.expectEqualStrings(c[1], out);
	}
}

test "longS sets s as long s where old print did: not at a word's end, not before f" {
	const cases = [_][2][]const u8{
		.{ "sister's success, his ask", "ſiſter's ſucceſs, his aſk" },
		// Round s before f (transfer, misfortune) and before a hyphen.
		.{ "transfer of the Haus-", "transfer of the Haus-" },
		.{ "Wachstube, ist; misfortune asks.", "Wachſtube, iſt; misfortune aſks." },
		// Capitals have no long form.
		.{ "Sister STOPS", "Siſter STOPS" },
	};
	for (cases) |c| {
		const out = try longS(testing.allocator, c[0]);
		defer testing.allocator.free(out);
		try testing.expectEqualStrings(c[1], out);
	}
}

test "stripGutenberg keeps only the body" {
	const raw = "The Project Gutenberg eBook of X\r\n\r\n*** START OF THE PROJECT GUTENBERG EBOOK X ***\r\nIt was a dark night.\r\n*** END OF THE PROJECT GUTENBERG EBOOK X ***\r\nLicense text";
	try testing.expectEqualStrings("It was a dark night.", std.mem.trim(u8, stripGutenberg(raw), " \r\n"));
	try testing.expectEqualStrings("no markers", stripGutenberg("no markers"));
}

test "normalizeWhitespace collapses runs and trims" {
	const out = try normalizeWhitespace(testing.allocator, "  It  was\r\n\r\na\tdark   night. ");
	defer testing.allocator.free(out);
	try testing.expectEqualStrings("It was a dark night.", out);
}

test "sampled spans are word-aligned substrings within bounds and reproducible" {
	const body = "one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen";
	var a = Random.DefaultPrng.init(3);
	var b = Random.DefaultPrng.init(3);
	for (0..200) |_| {
		const span = sampleSpan(a.random(), body, 8, 30);
		try testing.expectEqualStrings(span, sampleSpan(b.random(), body, 8, 30));
		try testing.expect(std.mem.indexOf(u8, body, span) != null);
		try testing.expect(span.len >= 3 and span.len <= 30);
		try testing.expect(span[0] != ' ' and span[span.len - 1] != ' ');
		const start = @intFromPtr(span.ptr) - @intFromPtr(body.ptr);
		try testing.expect(start == 0 or body[start - 1] == ' ');
		const end = start + span.len;
		try testing.expect(end == body.len or body[end] == ' ');
	}
}

test "generated lines are non-empty and fully inside the alphabet" {
	var prng = Random.DefaultPrng.init(12);
	for (0..500) |_| {
		const line = try generateLine(testing.allocator, prng.random());
		defer testing.allocator.free(line);
		try testing.expect(line.len > 0);
		const classes = try charset.encode(testing.allocator, line);
		testing.allocator.free(classes);
	}
}

test "generated lines are mostly ASCII, so rare symbols keep a realistic prior" {
	var prng = Random.DefaultPrng.init(77);
	var ascii: usize = 0;
	var total: usize = 0;
	for (0..3000) |_| {
		const line = try generateLine(testing.allocator, prng.random());
		defer testing.allocator.free(line);
		const view = try std.unicode.Utf8View.init(line);
		var it = view.iterator();
		while (it.nextCodepoint()) |cp| {
			total += 1;
			if (cp < 0x80) ascii += 1;
		}
	}
	try testing.expect(@as(f64, @floatFromInt(ascii)) / @as(f64, @floatFromInt(total)) > 0.97);
}

test "smart quotes: opening forms at word starts, closing forms and apostrophes elsewhere" {
	const out = try smartQuotes(testing.allocator, "it's \"fine\" 'here' (\"x\") l'eau");
	defer testing.allocator.free(out);
	try testing.expectEqualStrings("it’s “fine” ‘here’ (“x”) l’eau", out);
}

test "straight quotes undo every typographic quote form" {
	const out = try straightQuotes(testing.allocator, "“Don’t,” ‘it’s’ „x“ ‚y‘ plain");
	defer testing.allocator.free(out);
	try testing.expectEqualStrings("\"Don't,\" 'it's' \"x\" 'y' plain", out);
	const back = try smartQuotes(testing.allocator, out);
	defer testing.allocator.free(back);
	const again = try straightQuotes(testing.allocator, back);
	defer testing.allocator.free(again);
	try testing.expectEqualStrings(out, again);
}

test "a hyphenated tail is a proper prefix of the following word" {
	const body = "alpha beta gamma, delta";
	const span = body[0..10]; // "alpha beta"
	var seen_short = false;
	var seen_long = false;
	for (0..40) |seed| {
		var prng = Random.DefaultPrng.init(seed);
		const out = try withHyphenatedTail(testing.allocator, prng.random(), body, span);
		defer testing.allocator.free(out);
		// "gamma" splits after 2 or 3 letters, keeping two on each side.
		if (std.mem.eql(u8, out, "alpha beta ga-")) seen_short = true else if (std.mem.eql(u8, out, "alpha beta gam-")) seen_long = true else return error.TestUnexpectedResult;
	}
	try testing.expect(seen_short and seen_long);
}

test "no hyphenated tail when nothing follows or the next word is too short" {
	var prng = Random.DefaultPrng.init(1);
	const body = "one to three";
	const at_end = try withHyphenatedTail(testing.allocator, prng.random(), body, body[7..]);
	defer testing.allocator.free(at_end);
	try testing.expectEqualStrings("three", at_end);
	const short_next = try withHyphenatedTail(testing.allocator, prng.random(), body, body[0..3]);
	defer testing.allocator.free(short_next);
	try testing.expectEqualStrings("one", short_next);
}

test "letter spacing puts a space between letters and three between words" {
	const out = try letterSpaced(testing.allocator, "JARDIN DES PLANTES");
	defer testing.allocator.free(out);
	try testing.expectEqualStrings("J A R D I N   D E S   P L A N T E S", out);
	const accented = try letterSpaced(testing.allocator, "ÉTÉ");
	defer testing.allocator.free(accented);
	try testing.expectEqualStrings("É T É", accented);
}
