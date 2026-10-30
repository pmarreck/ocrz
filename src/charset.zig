//! Recognizer alphabet: a bijection between class ids 1..count and Unicode
//! scalar values (class 0 is the CTC blank). Covers printable ASCII, Latin-1,
//! Latin Extended-A and common typographic punctuation.
const std = @import("std");
const Allocator = std.mem.Allocator;

const typographic = [_]u21{
	0x2018, 0x2019, 0x201A, 0x201C, 0x201D, 0x201E, // ‘ ’ ‚ “ ” „
	0x2020, 0x2021, 0x2022, 0x2026, 0x2030, 0x2032, 0x2033, // † ‡ • … ‰ ′ ″
	0x2039, 0x203A, 0x20AC, 0x2122, 0x2013, 0x2014, 0x2212, // ‹ › € ™ – — −
};

/// Ordered alphabet; index + 1 is the class id.
pub const symbols: []const u21 = blk: {
	var list: [95 + 94 + 128 + typographic.len]u21 = undefined;
	var n: usize = 0;
	for (0x20..0x7F) |c| {
		list[n] = c;
		n += 1;
	}
	// Latin-1 Supplement minus NBSP (normalized to space) and soft hyphen.
	for (0xA1..0x100) |c| {
		if (c == 0xAD) continue;
		list[n] = c;
		n += 1;
	}
	for (0x100..0x180) |c| {
		list[n] = c;
		n += 1;
	}
	for (typographic) |c| {
		list[n] = c;
		n += 1;
	}
	const final = list[0..n].*;
	break :blk &final;
};

/// Number of classes including the blank.
pub const class_count: usize = symbols.len + 1;

/// Reverse lookup covering every alphabet codepoint (all are below U+2300).
const reverse_limit = 0x2300;
const reverse: [reverse_limit]u16 = blk: {
	@setEvalBranchQuota(100_000);
	var table = [_]u16{0} ** reverse_limit;
	for (symbols, 1..) |cp, class| table[cp] = class;
	break :blk table;
};

pub fn classOf(codepoint: u21) ?u32 {
	if (codepoint >= reverse_limit) return null;
	const class = reverse[codepoint];
	return if (class == 0) null else class;
}

pub fn symbolOf(class: u32) ?u21 {
	if (class == 0 or class > symbols.len) return null;
	return symbols[class - 1];
}

pub const Error = Allocator.Error || error{ InvalidUtf8, Unsupported };

fn ligature(codepoint: u21) ?[]const u8 {
	return switch (codepoint) {
		0xFB00 => "ff",
		0xFB01 => "fi",
		0xFB02 => "fl",
		0xFB03 => "ffi",
		0xFB04 => "ffl",
		0xFB05, 0xFB06 => "st",
		else => null,
	};
}

/// Normalize then map UTF-8 text to class ids. Normalization: NBSP and tabs
/// become spaces, runs of spaces collapse, common Latin ligatures decompose.
pub fn encode(allocator: Allocator, text: []const u8) Error![]u32 {
	const view = std.unicode.Utf8View.init(text) catch return error.InvalidUtf8;
	var out: std.ArrayList(u32) = .empty;
	errdefer out.deinit(allocator);
	const space = classOf(' ').?;
	var it = view.iterator();
	while (it.nextCodepoint()) |raw| {
		const cp: u21 = if (raw == 0xA0 or raw == '\t') ' ' else raw;
		if (ligature(cp)) |letters| {
			for (letters) |l| try out.append(allocator, classOf(l).?);
			continue;
		}
		const class = classOf(cp) orelse return error.Unsupported;
		if (class == space and out.items.len > 0 and out.items[out.items.len - 1] == space) continue;
		try out.append(allocator, class);
	}
	return out.toOwnedSlice(allocator);
}

/// Long s (ſ, U+017F) as s, in place (UTF-8 bytes C5 BF become 's'); the
/// new length. Readers that want modern spelling ask for it (--long-s fold);
/// the default keeps long s as printed.
pub fn foldLongS(text: []u8) usize {
	var out: usize = 0;
	var i: usize = 0;
	while (i < text.len) {
		if (text[i] == 0xC5 and i + 1 < text.len and text[i + 1] == 0xBF) {
			text[out] = 's';
			i += 2;
		} else {
			text[out] = text[i];
			i += 1;
		}
		out += 1;
	}
	return out;
}

/// Class ids back to UTF-8 text.
pub fn decode(allocator: Allocator, classes: []const u32) (Allocator.Error || error{Unsupported})![]u8 {
	var out: std.ArrayList(u8) = .empty;
	errdefer out.deinit(allocator);
	for (classes) |class| {
		const cp = symbolOf(class) orelse return error.Unsupported;
		var buf: [4]u8 = undefined;
		const n = std.unicode.utf8Encode(cp, &buf) catch unreachable;
		try out.appendSlice(allocator, buf[0..n]);
	}
	return out.toOwnedSlice(allocator);
}

// ── Tests ───────────────────────────────────────────────────────────

const testing = std.testing;

test "alphabet is a bijection over its declared domain, exhaustively in both directions" {
	try testing.expectEqual(@as(usize, 95 + 94 + 128 + typographic.len), symbols.len);
	for (symbols, 1..) |cp, class| {
		try testing.expectEqual(@as(?u32, @intCast(class)), classOf(cp));
		try testing.expectEqual(@as(?u21, cp), symbolOf(@intCast(class)));
	}
	// Every codepoint up to U+FFFF that maps to a class round-trips; the number
	// of mapped codepoints equals the alphabet size (no extras, no collisions).
	var mapped: usize = 0;
	for (0..0x10000) |cp| {
		if (cp >= 0xD800 and cp <= 0xDFFF) continue;
		if (classOf(@intCast(cp))) |class| {
			mapped += 1;
			try testing.expectEqual(@as(?u21, @intCast(cp)), symbolOf(class));
		}
	}
	try testing.expectEqual(symbols.len, mapped);
	try testing.expectEqual(@as(?u21, null), symbolOf(0));
	try testing.expectEqual(@as(?u21, null), symbolOf(@intCast(class_count)));
}

test "encode normalizes whitespace and ligatures, decode inverts it" {
	const classes = try encode(testing.allocator, "ﬁne\u{00A0}\u{00A0}café\t“quoted”");
	defer testing.allocator.free(classes);
	const text = try decode(testing.allocator, classes);
	defer testing.allocator.free(text);
	try testing.expectEqualStrings("fine café “quoted”", text);
}

test "folding long s writes s in place, leaving every other character" {
	var buf = "Wachſtube iſt ſo, ſſ; café ſ".*;
	const n = foldLongS(&buf);
	try testing.expectEqualStrings("Wachstube ist so, ss; café s", buf[0..n]);
	var none = "plain text, é and ß".*;
	try testing.expectEqual(none.len, foldLongS(&none));
	try testing.expectEqualStrings("plain text, é and ß", &none);
	var empty = [_]u8{};
	try testing.expectEqual(@as(usize, 0), foldLongS(&empty));
}

test "encode rejects characters outside the alphabet and invalid UTF-8" {
	try testing.expectError(error.Unsupported, encode(testing.allocator, "中文"));
	try testing.expectError(error.InvalidUtf8, encode(testing.allocator, "\xff"));
	try testing.expectError(error.Unsupported, decode(testing.allocator, &.{0}));
}
