//! Evaluation-overlap gate (pure, no I/O): finds word n-grams a candidate text
//! shares with any evaluation reference text, so training text that quotes an
//! evaluation page can be dropped before it flatters a result.
const std = @import("std");
const letters = @import("letters");

pub const default_n = 8;

/// Word n-grams are hashed (64-bit Wyhash of the n word hashes); with about a
/// million reference n-grams, a false match among a billion candidate n-grams
/// has a probability near 1e-4.
const Word = struct { hash: u64, line: u32 };

/// Splits text into words, maximal runs of letters (tools/letters.zig: Latin,
/// Greek, Cyrillic), lowercased; anything else, including invalid UTF-8,
/// separates words. Each word carries the number of the line it is on.
fn splitWords(gpa: std.mem.Allocator, text: []const u8) ![]Word {
	var out: std.ArrayList(Word) = .empty;
	errdefer out.deinit(gpa);
	var word: std.ArrayList(u8) = .empty;
	defer word.deinit(gpa);
	var line: u32 = 0;
	var i: usize = 0;
	while (i <= text.len) {
		var cp: ?u21 = null;
		var len: usize = 1;
		if (i < text.len) {
			if (std.unicode.utf8ByteSequenceLength(text[i])) |l| {
				if (i + l <= text.len) {
					if (std.unicode.utf8Decode(text[i .. i + l])) |c| {
						cp = c;
						len = l;
					} else |_| {}
				}
			} else |_| {}
		}
		if (cp) |c| if (letters.isLetter(c)) {
			var enc: [4]u8 = undefined;
			const n = std.unicode.utf8Encode(letters.lowerCase(c), &enc) catch unreachable;
			try word.appendSlice(gpa, enc[0..n]);
			i += len;
			continue;
		};
		if (word.items.len > 0) {
			try out.append(gpa, .{ .hash = std.hash.Wyhash.hash(0, word.items), .line = line });
			word.clearRetainingCapacity();
		}
		if (i < text.len and text[i] == '\n') line += 1;
		i += len;
	}
	return out.toOwnedSlice(gpa);
}

fn gramHash(words: []const Word) u64 {
	var h = std.hash.Wyhash.init(words.len);
	for (words) |w| h.update(std.mem.asBytes(&w.hash));
	return h.final();
}

/// The evaluation side: every word n-gram of the reference texts, each owned
/// by the first text it appeared in.
pub const Index = struct {
	n: usize,
	owner: std.AutoHashMapUnmanaged(u64, u32) = .empty,
	names: std.ArrayList([]u8) = .empty,
	/// n-grams (with repeats) in each reference text; 0 for texts shorter than n words.
	grams_per_source: std.ArrayList(u32) = .empty,

	pub fn init(n: usize) Index {
		std.debug.assert(n >= 1);
		return .{ .n = n };
	}

	pub fn deinit(self: *Index, gpa: std.mem.Allocator) void {
		for (self.names.items) |name| gpa.free(name);
		self.names.deinit(gpa);
		self.grams_per_source.deinit(gpa);
		self.owner.deinit(gpa);
	}

	pub fn sources(self: *const Index) usize {
		return self.names.items.len;
	}

	pub fn add(self: *Index, gpa: std.mem.Allocator, name: []const u8, text: []const u8) !void {
		const id: u32 = @intCast(self.names.items.len);
		const words = try splitWords(gpa, text);
		defer gpa.free(words);
		try self.names.ensureUnusedCapacity(gpa, 1);
		try self.grams_per_source.ensureUnusedCapacity(gpa, 1);
		var count: u32 = 0;
		var i: usize = 0;
		while (i + self.n <= words.len) : (i += 1) {
			const gop = try self.owner.getOrPut(gpa, gramHash(words[i .. i + self.n]));
			if (!gop.found_existing) gop.value_ptr.* = id;
			count += 1;
		}
		self.names.appendAssumeCapacity(try gpa.dupe(u8, name));
		self.grams_per_source.appendAssumeCapacity(count);
	}
};

/// One candidate's verdict: counts, the lines to drop (every line an n-gram
/// shared with a reference text touches) and shared n-grams per reference text.
pub const Check = struct {
	grams: u64 = 0,
	shared: u64 = 0,
	lines: u32 = 0,
	removed: []bool = &.{},
	removed_lines: u32 = 0,
	/// Bytes of the removed lines, each with its line break.
	removed_bytes: u64 = 0,
	hits: []u32 = &.{},

	pub fn deinit(self: *Check, gpa: std.mem.Allocator) void {
		gpa.free(self.removed);
		gpa.free(self.hits);
	}
};

/// Number of lines: line breaks, plus a final line without one.
fn lineCount(text: []const u8) u32 {
	var n: u32 = @intCast(std.mem.count(u8, text, "\n"));
	if (text.len > 0 and text[text.len - 1] != '\n') n += 1;
	return n;
}

/// Looks up every word n-gram of the candidate in the index. N-grams run
/// across line breaks, so a quotation split over lines is still found, and
/// every line a shared n-gram touches is marked for removal.
pub fn check(gpa: std.mem.Allocator, index: *const Index, text: []const u8) !Check {
	const words = try splitWords(gpa, text);
	defer gpa.free(words);
	var result: Check = .{ .lines = lineCount(text) };
	result.removed = try gpa.alloc(bool, result.lines);
	errdefer gpa.free(result.removed);
	@memset(result.removed, false);
	result.hits = try gpa.alloc(u32, index.sources());
	@memset(result.hits, 0);
	var i: usize = 0;
	while (i + index.n <= words.len) : (i += 1) {
		result.grams += 1;
		const gram = words[i .. i + index.n];
		if (index.owner.get(gramHash(gram))) |src| {
			result.shared += 1;
			result.hits[src] += 1;
			for (gram[0].line..gram[gram.len - 1].line + 1) |l| result.removed[l] = true;
		}
	}
	var it = std.mem.splitScalar(u8, text, '\n');
	var l: usize = 0;
	while (it.next()) |line| : (l += 1) {
		if (l >= result.lines) break;
		if (result.removed[l]) {
			result.removed_lines += 1;
			result.removed_bytes += line.len + 1;
		}
	}
	return result;
}

/// Writes the lines `check` kept, each ending in a line break.
pub fn writeKept(text: []const u8, removed: []const bool, w: *std.Io.Writer) !void {
	var it = std.mem.splitScalar(u8, text, '\n');
	var l: usize = 0;
	while (it.next()) |line| : (l += 1) {
		if (l >= removed.len) break;
		if (removed[l]) continue;
		try w.writeAll(line);
		try w.writeByte('\n');
	}
}

const testing = std.testing;

const eval_page =
	\\The vessel was found drifting forty miles south of the harbour, her sails
	\\torn and her boats gone; of the crew no trace remained, and the log, which
	\\ended abruptly on the ninth day, spoke only of fair weather and calm seas.
;

const unrelated =
	\\Gardening in clay soil asks for patience above all other virtues.
	\\Turn the beds in autumn, leave the clods for the frost to break,
	\\and add leaf mould by the barrowful before any spring planting.
	\\
;

fn kept(text: []const u8, c: Check) ![]u8 {
	var aw: std.Io.Writer.Allocating = .init(testing.allocator);
	errdefer aw.deinit();
	try writeKept(text, c.removed, &aw.writer);
	return aw.toOwnedSlice();
}

test "specificity: unrelated text shares nothing and passes unchanged" {
	var index = Index.init(default_n);
	defer index.deinit(testing.allocator);
	try index.add(testing.allocator, "page", eval_page);
	var c = try check(testing.allocator, &index, unrelated);
	defer c.deinit(testing.allocator);
	try testing.expect(c.grams > 0);
	try testing.expectEqual(@as(u64, 0), c.shared);
	try testing.expectEqual(@as(u32, 3), c.lines);
	try testing.expectEqual(@as(u32, 0), c.removed_lines);
	const out = try kept(unrelated, c);
	defer testing.allocator.free(out);
	try testing.expectEqualStrings(unrelated, out);
}

test "positive control: a passage copied from an evaluation text is caught and only its line removed" {
	var index = Index.init(default_n);
	defer index.deinit(testing.allocator);
	try index.add(testing.allocator, "other", "Nothing in this short reference resembles the candidate text at all, not one phrase.");
	try index.add(testing.allocator, "page", eval_page);
	// Copied with different case and punctuation: 12 words, 5 8-grams.
	const candidate = "Turn the beds in autumn, leave the clods for the frost to break.\n" ++
		"HER BOATS GONE -- OF THE CREW NO TRACE REMAINED, AND THE LOG!\n" ++
		"Add leaf mould by the barrowful before any spring planting.\n";
	var c = try check(testing.allocator, &index, candidate);
	defer c.deinit(testing.allocator);
	try testing.expectEqual(@as(u64, 5), c.shared);
	try testing.expectEqual(@as(u32, 1), c.removed_lines);
	try testing.expectEqualSlices(bool, &.{ false, true, false }, c.removed);
	try testing.expectEqualSlices(u32, &.{ 0, 5 }, c.hits);
	const out = try kept(candidate, c);
	defer testing.allocator.free(out);
	try testing.expectEqualStrings("Turn the beds in autumn, leave the clods for the frost to break.\n" ++
		"Add leaf mould by the barrowful before any spring planting.\n", out);
}

test "every 8-word window of an evaluation text is caught; no 7-word window is" {
	var index = Index.init(default_n);
	defer index.deinit(testing.allocator);
	try index.add(testing.allocator, "page", eval_page);
	var words_buf: [64][]const u8 = undefined;
	var count: usize = 0;
	var it = std.mem.tokenizeAny(u8, eval_page, " ,;.\n");
	while (it.next()) |w| : (count += 1) words_buf[count] = w;
	const page_words = words_buf[0..count];
	for ([_]usize{ 7, 8 }, [_]u64{ 0, 1 }) |len, want| {
		var start: usize = 0;
		while (start + len <= page_words.len) : (start += 1) {
			var buf: std.ArrayList(u8) = .empty;
			defer buf.deinit(testing.allocator);
			try buf.appendSlice(testing.allocator, "Preceding filler words quietly sit here.\nzulu yankee ");
			for (page_words[start .. start + len]) |w| try buf.print(testing.allocator, "{s} ", .{w});
			try buf.appendSlice(testing.allocator, "xray whiskey\nTrailing filler line too.\n");
			var c = try check(testing.allocator, &index, buf.items);
			defer c.deinit(testing.allocator);
			try testing.expectEqual(want, c.shared);
			try testing.expectEqualSlices(bool, &.{ false, want == 1, false }, c.removed);
		}
	}
}

test "an n-gram spanning a line break removes both lines" {
	var index = Index.init(default_n);
	defer index.deinit(testing.allocator);
	try index.add(testing.allocator, "page", "alpha beta gamma delta epsilon zeta eta theta");
	const candidate = "one two alpha beta gamma\ndelta epsilon zeta eta theta three\nfour five\n";
	var c = try check(testing.allocator, &index, candidate);
	defer c.deinit(testing.allocator);
	try testing.expectEqual(@as(u64, 1), c.shared);
	try testing.expectEqualSlices(bool, &.{ true, true, false }, c.removed);
	try testing.expectEqual(@as(u64, "one two alpha beta gamma\ndelta epsilon zeta eta theta three\n".len), c.removed_bytes);
}

test "letters only, any case, Unicode letters kept; digits, marks and bad UTF-8 separate words" {
	var index = Index.init(4);
	defer index.deinit(testing.allocator);
	try index.add(testing.allocator, "page", "Ça été übel, ΑΛΦΑ");
	var c = try check(testing.allocator, &index, "x\xffça 1ÉTÉ--ÜBEL αλφα\n");
	defer c.deinit(testing.allocator);
	try testing.expectEqual(@as(u64, 1), c.shared);
	try testing.expectEqual(@as(u64, 2), c.grams);
}

test "texts shorter than n words index nothing; a text matches itself fully" {
	var index = Index.init(default_n);
	defer index.deinit(testing.allocator);
	try index.add(testing.allocator, "short", "only seven words in this reference line");
	try index.add(testing.allocator, "page", eval_page);
	try testing.expectEqual(@as(u32, 0), index.grams_per_source.items[0]);
	var c = try check(testing.allocator, &index, eval_page);
	defer c.deinit(testing.allocator);
	try testing.expectEqual(c.grams, c.shared);
	try testing.expectEqual(@as(u32, 3), c.removed_lines);
	try testing.expectEqual(@as(u32, 0), c.hits[0]);
}

test "a final line without a newline is kept and written with one" {
	var index = Index.init(default_n);
	defer index.deinit(testing.allocator);
	try index.add(testing.allocator, "page", eval_page);
	var c = try check(testing.allocator, &index, "first line\n\nlast line");
	defer c.deinit(testing.allocator);
	try testing.expectEqual(@as(u32, 3), c.lines);
	const out = try kept("first line\n\nlast line", c);
	defer testing.allocator.free(out);
	try testing.expectEqualStrings("first line\n\nlast line\n", out);
}
