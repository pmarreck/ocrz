//! Small capitals. Books set names and headings in small caps (a full
//! capital, then capitals cut to about x-height), and answer keys transcribe
//! them as lowercase: "Charles Booth" for C + HARLES B + OOTH. The recognizer
//! reads the letter shapes, which are capitals, so this restores the case
//! from the ink: letter heights measured in the line image at the positions
//! the best CTC path puts each character.
const std = @import("std");
const Gray = @import("image.zig").Gray;
const Allocator = std.mem.Allocator;

/// One character of the best path and the columns of the line crop it covers.
pub const Glyph = struct {
	codepoint: u21,
	x0: u32,
	x1: u32,
};

/// A capital is small when it stands at most this share of a full capital's
/// height. Small caps are cut near x-height, about 0.7 of a capital.
pub const small_cap_ratio: f32 = 0.85;
/// The baseline is the lowest row holding at least this share of the densest
/// row's ink; descender rows hold far less.
const baseline_share: f32 = 0.4;
/// Ink pixels a row needs within a glyph's columns to count as its top, so a
/// speck above the letter does not raise it.
const min_top_pixels = 2;
/// Each glyph is measured on its columns less this fraction (1/8) at each
/// edge, so a neighbor's edge does not lend a small capital a full one's
/// height (ascender/x-height agreement on 60 NOD pages: 0.980 at 1/8, 0.976
/// at 1/6, 0.979 at 1/12, 0.969 untrimmed).
const trim_div: u32 = 8;

const Decision = enum { keep, tail, all };

fn isUpper(c: u21) bool {
	return (c >= 'A' and c <= 'Z') or (c >= 0xC0 and c <= 0xDE and c != 0xD7);
}

fn isLower(c: u21) bool {
	return (c >= 'a' and c <= 'z') or (c >= 0xDF and c <= 0xFF and c != 0xF7);
}

fn toLower(c: u21) u21 {
	return if (isUpper(c)) c + 0x20 else c;
}

/// Ink is darker than the midpoint between the crop's darkest and lightest
/// pixels (lines reach here as dark text on light paper, the negative pass
/// included).
fn inkLevel(line: Gray) u8 {
	const darkest = std.mem.min(u8, line.pixels);
	const lightest = std.mem.max(u8, line.pixels);
	return @intCast((@as(u16, darkest) + lightest + 1) / 2);
}

fn baselineRow(line: Gray, level: u8) u32 {
	var densest: u32 = 0;
	var counts_buf: [1024]u32 = undefined;
	const rows = @min(line.height, counts_buf.len);
	for (0..rows) |y| {
		var n: u32 = 0;
		for (line.pixels[y * line.width ..][0..line.width]) |p| n += @intFromBool(p < level);
		counts_buf[y] = n;
		densest = @max(densest, n);
	}
	var y: u32 = @intCast(rows);
	while (y > 0) {
		y -= 1;
		if (@as(f32, @floatFromInt(counts_buf[y])) >= baseline_share * @as(f32, @floatFromInt(densest)) and densest > 0) return y;
	}
	return 0;
}

/// Height of the ink in columns [x0, x1) from its top row down to the baseline
/// (0 when the columns hold no ink above it).
fn glyphHeight(line: Gray, level: u8, baseline: u32, x0: u32, x1: u32) u32 {
	const a = @min(x0, line.width);
	const b = @min(x1, line.width);
	if (b <= a) return 0;
	for (0..baseline + 1) |y| {
		var n: u32 = 0;
		for (line.pixels[y * line.width + a ..][0 .. b - a]) |p| n += @intFromBool(p < level);
		if (n >= min_top_pixels) return baseline + 1 - @as(u32, @intCast(y));
	}
	return 0;
}

/// A character of the reading and the ink height of the path glyph it aligns
/// with (`aligned` false for a character the path did not read).
const Letter = struct {
	codepoint: u21,
	height: u32 = 0,
	aligned: bool = false,
};

const Span = struct {
	start: usize,
	end: usize,
};

fn shorter(height: u32, than: u32) bool {
	return @as(f32, @floatFromInt(height)) < small_cap_ratio * @as(f32, @floatFromInt(than));
}

/// The aligned capitals' heights among `letters` from position `from` on,
/// sorted ascending into `into` (cleared first).
fn capitalHeights(allocator: Allocator, letters: []const Letter, from: usize, into: *std.ArrayList(u32)) Allocator.Error!void {
	into.clearRetainingCapacity();
	for (letters[from..]) |l| {
		if (l.aligned and isUpper(l.codepoint)) try into.append(allocator, l.height);
	}
	std.mem.sort(u32, into.items, {}, std.sort.asc(u32));
}

fn hasLower(letters: []const Letter) bool {
	for (letters) |l| {
		if (isLower(l.codepoint)) return true;
	}
	return false;
}

/// Decides each word of the reading: `tail` when a full capital leads capitals
/// cut short, `all` when its capitals are short beside the full capitals that
/// lead other words on the line, otherwise `keep`. Words with a lowercase
/// letter are kept. Medians, not maxima, judge a word's small capitals: path
/// positions are approximate, and one letter's columns can reach into a
/// neighbor's ink. For `tail` the lower median of the capitals after the
/// first (one of two may be contaminated by the full capital before it); for
/// `all` the upper median (most must be short).
fn decide(allocator: Allocator, letters: []const Letter, words: []const Span) Allocator.Error![]Decision {
	const decisions = try allocator.alloc(Decision, words.len);
	errdefer allocator.free(decisions);
	@memset(decisions, .keep);
	var caps: std.ArrayList(u32) = .empty;
	defer caps.deinit(allocator);

	// Full-capital height: the leading capitals of words set in small caps.
	// Answer keys keep capitals for small-cap emphasis in running text ("The
	// CASK, in which") and lowercase only words beside small-cap words led by a
	// full capital ("First Settlers in this Country"), so only those set it.
	var full: std.ArrayList(u32) = .empty;
	defer full.deinit(allocator);
	for (words, decisions) |w, *d| {
		const word = letters[w.start..w.end];
		if (word.len < 2 or !word[0].aligned or !isUpper(word[0].codepoint) or word[0].height == 0 or hasLower(word)) continue;
		try capitalHeights(allocator, word, 1, &caps);
		if (caps.items.len == 0) continue;
		const rest = caps.items[(caps.items.len - 1) / 2];
		if (rest > 0 and shorter(rest, word[0].height)) {
			d.* = .tail;
			try full.append(allocator, word[0].height);
		}
	}
	if (full.items.len == 0) return decisions;
	std.mem.sort(u32, full.items, {}, std.sort.asc(u32));
	const full_height = full.items[full.items.len / 2];
	for (words, decisions) |w, *d| {
		const word = letters[w.start..w.end];
		if (d.* != .keep or hasLower(word)) continue;
		try capitalHeights(allocator, word, 0, &caps);
		if (caps.items.len < 2) continue;
		const typical = caps.items[caps.items.len / 2];
		if (typical > 0 and shorter(typical, full_height)) d.* = .all;
	}
	return decisions;
}

/// For each character of `text`, the path glyph it aligns with (null for an
/// inserted character): Levenshtein alignment with letters compared without
/// case, ties resolved toward the diagonal. Caller owns.
fn alignToPath(allocator: Allocator, text: []const u21, glyphs: []const Glyph) Allocator.Error![]?usize {
	const n = text.len;
	const m = glyphs.len;
	const cols = m + 1;
	const cost = try allocator.alloc(u32, (n + 1) * cols);
	defer allocator.free(cost);
	for (0..n + 1) |i| cost[i * cols] = @intCast(i);
	for (0..m + 1) |j| cost[j] = @intCast(j);
	for (1..n + 1) |i| for (1..m + 1) |j| {
		const same = toLower(text[i - 1]) == toLower(glyphs[j - 1].codepoint);
		const diagonal = cost[(i - 1) * cols + j - 1] + @intFromBool(!same);
		cost[i * cols + j] = @min(diagonal, @min(cost[(i - 1) * cols + j], cost[i * cols + j - 1]) + 1);
	};
	const pairs = try allocator.alloc(?usize, n);
	@memset(pairs, null);
	var i = n;
	var j = m;
	while (i > 0 and j > 0) {
		const same = toLower(text[i - 1]) == toLower(glyphs[j - 1].codepoint);
		if (cost[i * cols + j] == cost[(i - 1) * cols + j - 1] + @intFromBool(!same)) {
			pairs[i - 1] = j - 1;
			i -= 1;
			j -= 1;
		} else if (cost[i * cols + j] == cost[(i - 1) * cols + j] + 1) {
			i -= 1;
		} else j -= 1;
	}
	return pairs;
}

/// The reading `text` with small capitals lowercased (caller owns).
/// `glyphs` is the line's best path (spaces included) with columns in `line`.
/// Each character of `text` takes the ink height of the path glyph it aligns
/// with (alignToPath), so the decision follows the reading's words and case
/// even where the path split or joined words, or read a small capital as a
/// lowercase letter. Characters the path did not read keep their case.
pub fn restoreCase(allocator: Allocator, line: Gray, glyphs: []const Glyph, text: []const u8) Allocator.Error![]u8 {
	const view = std.unicode.Utf8View.init(text) catch return allocator.dupe(u8, text);
	if (glyphs.len == 0 or line.pixels.len == 0) return allocator.dupe(u8, text);
	const level = inkLevel(line);
	const baseline = baselineRow(line, level);

	var letters: std.ArrayList(Letter) = .empty;
	defer letters.deinit(allocator);
	var chars: std.ArrayList(u21) = .empty;
	defer chars.deinit(allocator);
	var cps = view.iterator();
	while (cps.nextCodepoint()) |c| try chars.append(allocator, c);
	const pairs = try alignToPath(allocator, chars.items, glyphs);
	defer allocator.free(pairs);
	for (chars.items, pairs) |c, pair| {
		var l: Letter = .{ .codepoint = c };
		if (pair) |p| {
			const g = glyphs[p];
			const trim = (g.x1 -| g.x0) / trim_div;
			l = .{ .codepoint = c, .height = glyphHeight(line, level, baseline, g.x0 + trim, g.x1 - trim), .aligned = true };
		}
		try letters.append(allocator, l);
	}

	var words: std.ArrayList(Span) = .empty;
	defer words.deinit(allocator);
	var start: usize = 0;
	while (start < letters.items.len) {
		if (letters.items[start].codepoint == ' ') {
			start += 1;
			continue;
		}
		var end = start;
		while (end < letters.items.len and letters.items[end].codepoint != ' ') end += 1;
		try words.append(allocator, .{ .start = start, .end = end });
		start = end;
	}
	const decisions = try decide(allocator, letters.items, words.items);
	defer allocator.free(decisions);
	for (words.items, decisions) |w, d| {
		if (d == .keep) continue;
		var seen_capital = false;
		for (letters.items[w.start..w.end]) |*l| {
			if (!isUpper(l.codepoint)) continue;
			if (l.aligned and (d == .all or seen_capital)) l.codepoint = toLower(l.codepoint);
			seen_capital = true;
		}
	}

	var out: std.ArrayList(u8) = .empty;
	errdefer out.deinit(allocator);
	for (letters.items) |l| {
		var buf: [4]u8 = undefined;
		const len = std.unicode.utf8Encode(l.codepoint, &buf) catch unreachable;
		try out.appendSlice(allocator, buf[0..len]);
	}
	return out.toOwnedSlice(allocator);
}

// ── Tests ───────────────────────────────────────────────────────────

const testing = std.testing;

const test_baseline = 30;
const cap_height = 20;
const small_height = 14;
const glyph_width = 10;

/// A white line with one black box per glyph standing on a shared baseline:
/// letters `tall` high where `heights` says 'T', small-cap high for 's',
/// nothing for ' '. Returns the image and the glyphs with their columns.
fn testLine(allocator: Allocator, chars: []const u8, heights: []const u8) !struct { image: Gray, glyphs: []Glyph } {
	const width: u32 = @intCast(chars.len * glyph_width + 4);
	const image = try Gray.init(allocator, width, 40);
	@memset(image.pixels, 255);
	const glyphs = try allocator.alloc(Glyph, chars.len);
	for (chars, heights, 0..) |c, h, i| {
		const x0: u32 = @intCast(2 + i * glyph_width);
		glyphs[i] = .{ .codepoint = c, .x0 = x0, .x1 = x0 + glyph_width };
		const tall: u32 = switch (h) {
			'T' => cap_height,
			's' => small_height,
			else => 0,
		};
		for (test_baseline - tall..test_baseline) |y| for (x0 + 2..x0 + glyph_width - 2) |x| {
			image.pixels[y * width + x] = 0;
		};
	}
	return .{ .image = image, .glyphs = glyphs };
}

fn expectRestored(chars: []const u8, heights: []const u8, text: []const u8, expected: []const u8) !void {
	const line = try testLine(testing.allocator, chars, heights);
	defer line.image.deinit(testing.allocator);
	defer testing.allocator.free(line.glyphs);
	const out = try restoreCase(testing.allocator, line.image, line.glyphs, text);
	defer testing.allocator.free(out);
	try testing.expectEqualStrings(expected, out);
}

test "a full capital followed by small capitals reads as a capitalized word" {
	try expectRestored("CHARLES BOOTH,", "Tssssss Tssss ", "CHARLES BOOTH,", "Charles Booth,");
}

test "small-capital words without a full capital read lowercase beside capitalized ones" {
	try expectRestored("THE PALACE OF THE KING", "Tss Tsssss ss sss Tsss", "THE PALACE OF THE KING", "The Palace of the King");
}

test "a small capital that borrows height from the full capital beside it does not hide the rest" {
	// Path positions are approximate: the second letter's columns can reach
	// into the first's ink.
	try expectRestored("THE PALACE", "TTs TTssss", "THE PALACE", "The Palace");
}

test "small-capital emphasis in running text keeps its capitals" {
	// NOD answer keys: "The CASK, in which", "His WALKING STAFF is".
	try expectRestored("The CASK, in", "Tss ssss, ss", "The CASK, in", "The CASK, in");
}

test "words in full capitals keep their case" {
	try expectRestored("CARNIVOROUS QUADRUPEDS", "TTTTTTTTTTT TTTTTTTTTT", "CARNIVOROUS QUADRUPEDS", "CARNIVOROUS QUADRUPEDS");
}

test "a line set entirely in small capitals keeps its capitals" {
	try expectRestored("AND THE CRINOLINE", "sss sss sssssssss", "AND THE CRINOLINE", "AND THE CRINOLINE");
}

test "the word layer's reading takes each letter's case from the path letter it aligns with" {
	// The word layer corrected a letter.
	try expectRestored("CHARLFS BOOTH", "Tssssss Tssss", "CHARLES BOOTH", "Charles Booth");
	// The word layer joined two words, or split one.
	try expectRestored("CHARLES BOOTH", "Tssssss Tssss", "CHARLESBOOTH", "Charlesbooth");
	try expectRestored("WE GIVE BAR NABAS", "Ts Tsss Tss sssss", "WE GIVE BARNABAS", "We Give Barnabas");
	// A capital the path did not read keeps its case.
	try expectRestored("CHARLES", "Tssssss", "CHARLESX", "CharlesX");
}

test "small capitals the path read as lowercase still count: the reading decides the case" {
	// Small capitals look like lowercase letters; the path mixes the two where
	// the word layer reads capitals.
	try expectRestored("BARNABAs HoRTON", "Tsssssss Tsssss", "BARNABAS HORTON", "Barnabas Horton");
}

test "mixed-case words and single capitals are left alone" {
	try expectRestored("John I. HORTON", "Tsss T. Tsssss", "John I. HORTON", "John I. Horton");
}
