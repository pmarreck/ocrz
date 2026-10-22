//! Which recognizer classes are letters (form words for the lexicon) and their
//! lowercase partners: the tables an LM file stores (src/lm_file.zig). Shared
//! by the LM evaluation and build tools.
const std = @import("std");
const ocrz = @import("ocrz");

/// Letters of the alphabet's scripts: Latin (with Latin-1, Extended-A/B and
/// Extended Additional), Greek and Cyrillic, minus the signs inside those blocks.
pub fn isLetter(cp: u21) bool {
	if (cp < 128) return std.ascii.isAlphabetic(@intCast(cp));
	if (cp == 0xD7 or cp == 0xF7 or cp == 0x37E or cp == 0x387) return false;
	return switch (cp) {
		0xC0...0x24F, 0x386...0x3FF, 0x400...0x4FF, 0x1E00...0x1EFF => true,
		else => false,
	};
}

/// Lowercase partner of a letter in those blocks (itself if none).
pub fn lowerCase(cp: u21) u21 {
	return switch (cp) {
		'A'...'Z', 0xC0...0xD6, 0xD8...0xDE, 0x391...0x3A1, 0x3A3...0x3AB, 0x410...0x42F => cp + 0x20,
		0x400...0x40F => cp + 0x50,
		0x178 => 0xFF,
		0x100...0x137, 0x14A...0x177 => if (cp % 2 == 0) cp + 1 else cp,
		0x139...0x148, 0x179...0x17E => if (cp % 2 == 1) cp + 1 else cp,
		0x1E00...0x1EFF => if (cp % 2 == 0) cp + 1 else cp,
		else => cp,
	};
}

/// Per class: whether it is a letter (forms words), and its lowercase class.
pub fn letterTables(allocator: std.mem.Allocator) !struct { letter: []bool, fold: []u32 } {
	const classes = ocrz.charset.class_count;
	const letter = try allocator.alloc(bool, classes);
	errdefer allocator.free(letter);
	const fold = try allocator.alloc(u32, classes);
	letter[0] = false;
	fold[0] = 0;
	for (1..classes) |c| {
		const class: u32 = @intCast(c);
		const cp = ocrz.charset.symbolOf(class).?;
		letter[c] = isLetter(cp);
		fold[c] = class;
		if (letter[c]) if (ocrz.charset.classOf(lowerCase(cp))) |lower| if (isLetter(lowerCase(cp))) {
			fold[c] = lower;
		};
	}
	return .{ .letter = letter, .fold = fold };
}

const testing = std.testing;

test "letter and case tables classify the whole alphabet" {
	const tables = try letterTables(testing.allocator);
	defer testing.allocator.free(tables.letter);
	defer testing.allocator.free(tables.fold);
	const classes = ocrz.charset.class_count;
	try testing.expectEqual(classes, tables.letter.len);
	try testing.expect(!tables.letter[0]); // blank
	for (1..classes) |c| {
		const class: u32 = @intCast(c);
		const cp = ocrz.charset.symbolOf(class).?;
		const folded = tables.fold[c];
		// Folding is idempotent and keeps letters letters, non-letters fixed.
		try testing.expectEqual(folded, tables.fold[folded]);
		try testing.expectEqual(tables.letter[c], tables.letter[folded]);
		if (!tables.letter[c]) try testing.expectEqual(class, folded);
		if (cp < 128) try testing.expectEqual(std.ascii.isAlphabetic(@intCast(cp)), tables.letter[c]);
	}
	const cls = ocrz.charset.classOf;
	for ("AZaz") |ch| try testing.expect(tables.letter[cls(ch).?]);
	for ("09 .,;:!?'\"-()") |ch| try testing.expect(!tables.letter[cls(ch).?]);
	for ([_]u21{ 0xE9, 0xC9, 0xDF, 0x153 }) |cp| if (cls(cp)) |c| try testing.expect(tables.letter[c]); // é É ß œ
	for ([_]u21{ 0x2014, 0x2019, 0x201C, 0xD7, 0xA7 }) |cp| if (cls(cp)) |c| try testing.expect(!tables.letter[c]); // — ’ “ × §
	try testing.expectEqual(cls('a').?, tables.fold[cls('A').?]);
	if (cls(0xC9)) |e| try testing.expectEqual(cls(0xE9).?, tables.fold[e]);
}
