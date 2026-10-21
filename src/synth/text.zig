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
