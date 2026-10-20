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
