//! OCR accuracy metrics: character and word error counts against ground truth.
//! Scores return raw counts so a corpus-level rate is sum(edits)/sum(reference_length),
//! the standard aggregation, rather than an average of per-page ratios.
const std = @import("std");
const Allocator = std.mem.Allocator;

pub const Score = struct {
	edits: usize,
	reference_length: usize,
};

pub const Error = Allocator.Error || error{InvalidUtf8};

/// Levenshtein edit distance (unit-cost insert/delete/substitute) over any token type.
/// Wagner-Fischer dynamic programming with a single rolling row: O(n*m) time, O(m) memory.
pub fn editDistance(
	comptime T: type,
	allocator: Allocator,
	a: []const T,
	b: []const T,
	comptime eql: fn (T, T) bool,
) Allocator.Error!usize {
	if (a.len == 0) return b.len;
	if (b.len == 0) return a.len;
	// row[j] holds the distance between the processed prefix of `a` and b[0..j].
	const row = try allocator.alloc(usize, b.len + 1);
	defer allocator.free(row);
	for (row, 0..) |*cell, j| cell.* = j;
	for (a, 1..) |x, i| {
		var diagonal = row[0];
		row[0] = i;
		for (b, 1..) |y, j| {
			const substitute = diagonal + @intFromBool(!eql(x, y));
			diagonal = row[j];
			row[j] = @min(row[j] + 1, row[j - 1] + 1, substitute);
		}
	}
	return row[b.len];
}

fn eqlScalar(x: u21, y: u21) bool {
	return x == y;
}

fn eqlToken(x: []const u8, y: []const u8) bool {
	return std.mem.eql(u8, x, y);
}

fn decodeScalars(allocator: Allocator, text: []const u8) Error![]u21 {
	const view = std.unicode.Utf8View.init(text) catch return error.InvalidUtf8;
	var scalars: std.ArrayList(u21) = .empty;
	errdefer scalars.deinit(allocator);
	var it = view.iterator();
	while (it.nextCodepoint()) |cp| try scalars.append(allocator, cp);
	return scalars.toOwnedSlice(allocator);
}

fn splitWords(allocator: Allocator, text: []const u8) Allocator.Error![]const []const u8 {
	var words: std.ArrayList([]const u8) = .empty;
	errdefer words.deinit(allocator);
	var it = std.mem.tokenizeAny(u8, text, &std.ascii.whitespace);
	while (it.next()) |word| try words.append(allocator, word);
	return words.toOwnedSlice(allocator);
}

/// Character error count: edit distance over Unicode scalar values, so "é" is one character.
pub fn characterScore(allocator: Allocator, reference: []const u8, hypothesis: []const u8) Error!Score {
	const ref = try decodeScalars(allocator, reference);
	defer allocator.free(ref);
	const hyp = try decodeScalars(allocator, hypothesis);
	defer allocator.free(hyp);
	return .{
		.edits = try editDistance(u21, allocator, ref, hyp, eqlScalar),
		.reference_length = ref.len,
	};
}

/// Character error count with a reference wildcard, as the ISRI/UNLV accuracy
/// tool scores its ground truth: each `wildcard` (the toolkit uses '~' for an
/// unreadable character) absorbs one hypothesis character or nothing at no
/// cost and is not counted in the reference length. Levenshtein DP with a free
/// substitution and deletion for the wildcard; the hypothesis side is ordinary.
pub fn characterScoreWildcard(allocator: Allocator, reference: []const u8, hypothesis: []const u8, wildcard: u21) Error!Score {
	const ref = try decodeScalars(allocator, reference);
	defer allocator.free(ref);
	const hyp = try decodeScalars(allocator, hypothesis);
	defer allocator.free(hyp);
	const row = try allocator.alloc(usize, hyp.len + 1);
	defer allocator.free(row);
	for (row, 0..) |*cell, j| cell.* = j;
	var counted: usize = 0;
	for (ref) |x| {
		const drop: usize = @intFromBool(x != wildcard);
		counted += drop;
		var diagonal = row[0];
		row[0] += drop;
		for (hyp, 1..) |y, j| {
			const substitute = diagonal + @intFromBool(x != wildcard and x != y);
			diagonal = row[j];
			row[j] = @min(row[j] + drop, row[j - 1] + 1, substitute);
		}
	}
	return .{ .edits = row[hyp.len], .reference_length = counted };
}

/// Word error count: edit distance over tokens split on ASCII whitespace runs.
pub fn wordScore(allocator: Allocator, reference: []const u8, hypothesis: []const u8) Error!Score {
	const ref = try splitWords(allocator, reference);
	defer allocator.free(ref);
	const hyp = try splitWords(allocator, hypothesis);
	defer allocator.free(hyp);
	return .{
		.edits = try editDistance([]const u8, allocator, ref, hyp, eqlToken),
		.reference_length = ref.len,
	};
}

/// Quotation-mark folding for lenient scoring against inconsistent answer
/// keys: typographic single quotes, the apostrophe and the prime become ',
/// double quotes (German low-9 included) and the double prime become ".
/// Guillemets are kept, so « read as << still counts as an error.
pub fn foldQuote(cp: u21) u21 {
	return switch (cp) {
		0x2018, 0x2019, 0x201A, 0x201B, 0x2032 => '\'',
		0x201C, 0x201D, 0x201E, 0x201F, 0x2033 => '"',
		else => cp,
	};
}

/// UTF-8 text with every quotation mark folded by foldQuote. Never longer
/// than the input, since each fold replaces a 3-byte mark with one byte.
/// The caller owns the result.
pub fn foldQuotes(allocator: Allocator, text: []const u8) Error![]u8 {
	const view = std.unicode.Utf8View.init(text) catch return error.InvalidUtf8;
	const out = try allocator.alloc(u8, text.len);
	var len: usize = 0;
	var it = view.iterator();
	while (it.nextCodepoint()) |cp| len += std.unicode.utf8Encode(foldQuote(cp), out[len..]) catch unreachable;
	return allocator.realloc(out, len) catch out[0..len];
}

fn withFoldedQuotes(comptime score: fn (Allocator, []const u8, []const u8) Error!Score) fn (Allocator, []const u8, []const u8) Error!Score {
	return struct {
		fn run(allocator: Allocator, reference: []const u8, hypothesis: []const u8) Error!Score {
			const ref = try foldQuotes(allocator, reference);
			defer allocator.free(ref);
			const hyp = try foldQuotes(allocator, hypothesis);
			defer allocator.free(hyp);
			return score(allocator, ref, hyp);
		}
	}.run;
}

/// characterScore after folding quotation marks on both sides (foldQuote).
pub const characterScoreFolded = withFoldedQuotes(characterScore);
/// wordScore after folding quotation marks on both sides (foldQuote).
pub const wordScoreFolded = withFoldedQuotes(wordScore);

// ── Tests ───────────────────────────────────────────────────────────

const testing = std.testing;

fn eqlU8(x: u8, y: u8) bool {
	return x == y;
}

fn distance(a: []const u8, b: []const u8) !usize {
	return editDistance(u8, testing.allocator, a, b, eqlU8);
}

/// Independent oracle: the textbook recursive definition, no shared code with editDistance.
fn referenceDistance(a: []const u8, b: []const u8) usize {
	if (a.len == 0) return b.len;
	if (b.len == 0) return a.len;
	const cost: usize = if (a[a.len - 1] == b[b.len - 1]) 0 else 1;
	return @min(
		referenceDistance(a[0 .. a.len - 1], b) + 1,
		referenceDistance(a, b[0 .. b.len - 1]) + 1,
		referenceDistance(a[0 .. a.len - 1], b[0 .. b.len - 1]) + cost,
	);
}

const alphabet = "abc";

/// Every string over `alphabet` of length 0..max_len (exhaustive small domain).
fn enumerate(allocator: Allocator, max_len: usize) !std.ArrayList([]u8) {
	var list: std.ArrayList([]u8) = .empty;
	errdefer {
		for (list.items) |s| allocator.free(s);
		list.deinit(allocator);
	}
	var len: usize = 0;
	while (len <= max_len) : (len += 1) {
		const count = std.math.pow(usize, alphabet.len, len);
		var n: usize = 0;
		while (n < count) : (n += 1) {
			const s = try allocator.alloc(u8, len);
			errdefer allocator.free(s);
			var v = n;
			for (s) |*c| {
				c.* = alphabet[v % alphabet.len];
				v /= alphabet.len;
			}
			try list.append(allocator, s);
		}
	}
	return list;
}

fn freeAll(allocator: Allocator, list: *std.ArrayList([]u8)) void {
	for (list.items) |s| allocator.free(s);
	list.deinit(allocator);
}

test "editDistance known pairs" {
	try testing.expectEqual(@as(usize, 3), try distance("kitten", "sitting"));
	try testing.expectEqual(@as(usize, 0), try distance("", ""));
	try testing.expectEqual(@as(usize, 4), try distance("", "abcd"));
	try testing.expectEqual(@as(usize, 4), try distance("abcd", ""));
	try testing.expectEqual(@as(usize, 2), try distance("flaw", "lawn"));
}

test "editDistance matches recursive oracle on all strings over {a,b,c} up to length 4" {
	var strings = try enumerate(testing.allocator, 4);
	defer freeAll(testing.allocator, &strings);
	try testing.expectEqual(@as(usize, 121), strings.items.len);
	for (strings.items) |a| for (strings.items) |b| {
		try testing.expectEqual(referenceDistance(a, b), try distance(a, b));
	};
}

test "editDistance is a metric (identity, symmetry, triangle) up to length 3" {
	var strings = try enumerate(testing.allocator, 3);
	defer freeAll(testing.allocator, &strings);
	for (strings.items) |a| for (strings.items) |b| {
		const ab = try distance(a, b);
		try testing.expectEqual(ab, try distance(b, a));
		try testing.expectEqual(ab == 0, std.mem.eql(u8, a, b));
		for (strings.items) |c| {
			try testing.expect(ab <= (try distance(a, c)) + (try distance(c, b)));
		}
	};
}

test "characterScore counts Unicode scalar values, not bytes" {
	try testing.expectEqual(Score{ .edits = 1, .reference_length = 4 }, try characterScore(testing.allocator, "café", "cafe"));
	try testing.expectEqual(Score{ .edits = 0, .reference_length = 5 }, try characterScore(testing.allocator, "naïve", "naïve"));
	try testing.expectEqual(Score{ .edits = 3, .reference_length = 0 }, try characterScore(testing.allocator, "", "abc"));
}

test "characterScore rejects invalid UTF-8 on either side" {
	try testing.expectError(error.InvalidUtf8, characterScore(testing.allocator, "\xff", "a"));
	try testing.expectError(error.InvalidUtf8, characterScore(testing.allocator, "a", "\xc3"));
}

test "characterScore treats embedded NUL as an ordinary character" {
	try testing.expectEqual(Score{ .edits = 1, .reference_length = 3 }, try characterScore(testing.allocator, "a\x00b", "ab"));
}

test "wordScore splits on whitespace runs and ignores leading/trailing space" {
	try testing.expectEqual(Score{ .edits = 1, .reference_length = 4 }, try wordScore(testing.allocator, "the quick brown fox", "  the  quick\tbrowm\nfox "));
	try testing.expectEqual(Score{ .edits = 2, .reference_length = 2 }, try wordScore(testing.allocator, "hello world", ""));
	// A merged word is one substitution plus one deletion.
	try testing.expectEqual(Score{ .edits = 2, .reference_length = 2 }, try wordScore(testing.allocator, "hello world", "helloworld"));
}

test "foldQuote classifies every Unicode scalar: exactly the listed marks fold" {
	// Independent listing of the fold table (docs/plan_context/layered-pipeline.md).
	const to_single = [_]u21{ '\'', 0x2018, 0x2019, 0x201A, 0x201B, 0x2032 };
	const to_double = [_]u21{ '"', 0x201C, 0x201D, 0x201E, 0x201F, 0x2033 };
	var single: usize = 0;
	var double: usize = 0;
	var cp: u32 = 0;
	while (cp <= 0x10FFFF) : (cp += 1) {
		if (cp >= 0xD800 and cp <= 0xDFFF) continue;
		const c: u21 = @intCast(cp);
		const folded = foldQuote(c);
		if (std.mem.indexOfScalar(u21, &to_single, c) != null) {
			try testing.expectEqual(@as(u21, '\''), folded);
			single += 1;
		} else if (std.mem.indexOfScalar(u21, &to_double, c) != null) {
			try testing.expectEqual(@as(u21, '"'), folded);
			double += 1;
		} else {
			try testing.expectEqual(c, folded);
		}
	}
	try testing.expectEqual(to_single.len, single);
	try testing.expectEqual(to_double.len, double);
}

test "foldQuote keeps guillemets" {
	for ([_]u21{ 0xAB, 0xBB, 0x2039, 0x203A }) |c| try testing.expectEqual(c, foldQuote(c));
}

test "foldQuotes rewrites text, never grows it, and keeps everything else" {
	const folded = try foldQuotes(testing.allocator, "\u{201E}Haus\u{201C} it\u{2019}s \u{AB}oui\u{BB} a\x00b");
	defer testing.allocator.free(folded);
	try testing.expectEqualStrings("\"Haus\" it's \u{AB}oui\u{BB} a\x00b", folded);
	try testing.expectError(error.InvalidUtf8, foldQuotes(testing.allocator, "\xff"));
	const empty = try foldQuotes(testing.allocator, "");
	defer testing.allocator.free(empty);
	try testing.expectEqual(@as(usize, 0), empty.len);
}

test "quote-folded scores treat typographic and straight quotes as equal" {
	try testing.expectEqual(Score{ .edits = 0, .reference_length = 6 }, try characterScoreFolded(testing.allocator, "\u{201E}Haus\u{201C}", "\"Haus\""));
	try testing.expectEqual(Score{ .edits = 2, .reference_length = 6 }, try characterScore(testing.allocator, "\u{201E}Haus\u{201C}", "\"Haus\""));
	try testing.expectEqual(Score{ .edits = 0, .reference_length = 1 }, try wordScoreFolded(testing.allocator, "it\u{2019}s", "it's"));
}

/// Independent oracle for wildcard scoring: the recursive definition with a
/// free reference wildcard (absorbs one hypothesis character or nothing).
fn referenceWildcardDistance(a: []const u8, b: []const u8) usize {
	if (a.len == 0) return b.len;
	const last = a[a.len - 1];
	const drop: usize = if (last == '~') 0 else 1;
	if (b.len == 0) return referenceWildcardDistance(a[0 .. a.len - 1], b) + drop;
	const cost: usize = if (last == '~' or last == b[b.len - 1]) 0 else 1;
	return @min(
		referenceWildcardDistance(a[0 .. a.len - 1], b) + drop,
		referenceWildcardDistance(a, b[0 .. b.len - 1]) + 1,
		referenceWildcardDistance(a[0 .. a.len - 1], b[0 .. b.len - 1]) + cost,
	);
}

test "wildcard scores match the recursive definition on all strings over {a,b,~} up to length 3" {
	var strings: std.ArrayList([]u8) = .empty;
	defer {
		for (strings.items) |s| testing.allocator.free(s);
		strings.deinit(testing.allocator);
	}
	try strings.append(testing.allocator, try testing.allocator.dupe(u8, ""));
	var start: usize = 0;
	for (0..3) |_| {
		const end = strings.items.len;
		// Index, not slice: appending reallocates the list.
		for (start..end) |k| for ("ab~") |c| {
			const prefix = strings.items[k];
			const s = try testing.allocator.alloc(u8, prefix.len + 1);
			@memcpy(s[0..prefix.len], prefix);
			s[prefix.len] = c;
			try strings.append(testing.allocator, s);
		};
		start = end;
	}
	for (strings.items) |ref| for (strings.items) |hyp| {
		const score = try characterScoreWildcard(testing.allocator, ref, hyp, '~');
		try testing.expectEqual(referenceWildcardDistance(ref, hyp), score.edits);
		try testing.expectEqual(ref.len - std.mem.count(u8, ref, "~"), score.reference_length);
	};
}

test "wildcard scores follow the ISRI accuracy rule on segments with nothing in common" {
	// ocreval accuracy.c: errors = max(characters, max(0, generated - wildcards))
	// for an unmatched segment; characters excludes the wildcards.
	for (0..5) |c| for (0..4) |w| for (0..7) |g| {
		var ref_buf: [9]u8 = undefined;
		@memset(ref_buf[0..c], 'a');
		@memset(ref_buf[c .. c + w], '~');
		var hyp_buf: [7]u8 = undefined;
		@memset(hyp_buf[0..g], 'b');
		const score = try characterScoreWildcard(testing.allocator, ref_buf[0 .. c + w], hyp_buf[0..g], '~');
		try testing.expectEqual(@max(c, g -| w), score.edits);
		try testing.expectEqual(c, score.reference_length);
	};
}

test "a wildcard in the hypothesis is an ordinary character" {
	try testing.expectEqual(Score{ .edits = 1, .reference_length = 3 }, try characterScoreWildcard(testing.allocator, "abc", "a~c", '~'));
	try testing.expectEqual(Score{ .edits = 0, .reference_length = 2 }, try characterScoreWildcard(testing.allocator, "a~c", "abc", '~'));
	try testing.expectEqual(Score{ .edits = 0, .reference_length = 2 }, try characterScoreWildcard(testing.allocator, "a~c", "ac", '~'));
}
