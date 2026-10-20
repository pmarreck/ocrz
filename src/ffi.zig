//! C ABI for the ocrz core. Declarations here must match include/ocrz.h.
const std = @import("std");
const core = @import("lib.zig");

pub const Status = enum(c_int) {
	ok = 0,
	invalid_argument = 1,
	invalid_utf8 = 2,
	out_of_memory = 3,
};

pub const Score = extern struct {
	edits: u64,
	reference_length: u64,
};

export fn ocrz_version() [*:0]const u8 {
	return core.version;
}

const ScoreFn = fn (std.mem.Allocator, []const u8, []const u8) core.metrics.Error!core.metrics.Score;

/// Convert a C (pointer, length) pair to a slice; NULL is valid only for length 0.
fn bytes(ptr: ?[*]const u8, len: usize) ?[]const u8 {
	if (len == 0) return &.{};
	const p = ptr orelse return null;
	return p[0..len];
}

/// Shared C-ABI adapter: validates arguments, runs a core metric, maps errors to Status.
/// Allocator is a parameter so tests can inject allocation failure.
fn scoreWith(
	comptime score: ScoreFn,
	allocator: std.mem.Allocator,
	reference: ?[*]const u8,
	reference_length: usize,
	hypothesis: ?[*]const u8,
	hypothesis_length: usize,
	out: ?*Score,
) Status {
	const dest = out orelse return .invalid_argument;
	const ref = bytes(reference, reference_length) orelse return .invalid_argument;
	const hyp = bytes(hypothesis, hypothesis_length) orelse return .invalid_argument;
	const result = score(allocator, ref, hyp) catch |err| return switch (err) {
		error.InvalidUtf8 => .invalid_utf8,
		error.OutOfMemory => .out_of_memory,
	};
	dest.* = .{ .edits = result.edits, .reference_length = result.reference_length };
	return .ok;
}

fn characterScoreWith(
	allocator: std.mem.Allocator,
	reference: ?[*]const u8,
	reference_length: usize,
	hypothesis: ?[*]const u8,
	hypothesis_length: usize,
	out: ?*Score,
) Status {
	return scoreWith(core.metrics.characterScore, allocator, reference, reference_length, hypothesis, hypothesis_length, out);
}

export fn ocrz_character_score(
	reference: ?[*]const u8,
	reference_length: usize,
	hypothesis: ?[*]const u8,
	hypothesis_length: usize,
	out: ?*Score,
) Status {
	return characterScoreWith(std.heap.c_allocator, reference, reference_length, hypothesis, hypothesis_length, out);
}

export fn ocrz_word_score(
	reference: ?[*]const u8,
	reference_length: usize,
	hypothesis: ?[*]const u8,
	hypothesis_length: usize,
	out: ?*Score,
) Status {
	return scoreWith(core.metrics.wordScore, std.heap.c_allocator, reference, reference_length, hypothesis, hypothesis_length, out);
}

// ── Tests ───────────────────────────────────────────────────────────

const testing = std.testing;

test {
	_ = core;
}

test "ocrz_version matches the core version" {
	try testing.expectEqualStrings(core.version, std.mem.span(ocrz_version()));
}

test "character score through the C ABI, including embedded NUL" {
	var out: Score = undefined;
	const ref = "a\x00bé";
	const hyp = "ab";
	try testing.expectEqual(Status.ok, ocrz_character_score(ref.ptr, ref.len, hyp.ptr, hyp.len, &out));
	try testing.expectEqual(Score{ .edits = 2, .reference_length = 4 }, out);
}

test "word score through the C ABI" {
	var out: Score = undefined;
	const ref = "the quick fox";
	const hyp = "the quack fox";
	try testing.expectEqual(Status.ok, ocrz_word_score(ref.ptr, ref.len, hyp.ptr, hyp.len, &out));
	try testing.expectEqual(Score{ .edits = 1, .reference_length = 3 }, out);
}

test "NULL buffers are empty only when length is zero" {
	var out: Score = undefined;
	try testing.expectEqual(Status.ok, ocrz_character_score(null, 0, null, 0, &out));
	try testing.expectEqual(Score{ .edits = 0, .reference_length = 0 }, out);
	try testing.expectEqual(Status.invalid_argument, ocrz_character_score(null, 1, null, 0, &out));
	try testing.expectEqual(Status.invalid_argument, ocrz_word_score("a", 1, null, 3, &out));
}

test "NULL output is rejected" {
	try testing.expectEqual(Status.invalid_argument, ocrz_character_score("a", 1, "a", 1, null));
	try testing.expectEqual(Status.invalid_argument, ocrz_word_score("a", 1, "a", 1, null));
}

test "invalid UTF-8 is reported, not truncated" {
	var out: Score = undefined;
	try testing.expectEqual(Status.invalid_utf8, ocrz_character_score("\xff", 1, "a", 1, &out));
}

test "out-of-memory maps to its status" {
	var out: Score = undefined;
	try testing.expectEqual(Status.out_of_memory, characterScoreWith(testing.failing_allocator, "ab", 2, "ba", 2, &out));
}
