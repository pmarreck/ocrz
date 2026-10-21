//! ABI-neutral adapter shared by the C FFI (src/ffi.zig) and the WASM module
//! (src/wasm.zig): argument validation and error-to-status mapping, with the
//! allocator injected by each entry point.
const std = @import("std");
const core = @import("lib.zig");

pub const Status = enum(c_int) {
	ok = 0,
	invalid_argument = 1,
	invalid_utf8 = 2,
	out_of_memory = 3,
	invalid_model = 4,
	invalid_image = 5,
};

pub const Score = extern struct {
	edits: u64,
	reference_length: u64,
};

const ScoreFn = fn (std.mem.Allocator, []const u8, []const u8) core.metrics.Error!core.metrics.Score;

/// Convert a (pointer, length) pair to a slice; NULL is valid only for length 0.
fn bytes(ptr: ?[*]const u8, len: usize) ?[]const u8 {
	if (len == 0) return &.{};
	const p = ptr orelse return null;
	return p[0..len];
}

/// Validate arguments, run a core metric and map its errors to Status.
pub fn scoreWith(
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

pub fn characterScore(
	allocator: std.mem.Allocator,
	reference: ?[*]const u8,
	reference_length: usize,
	hypothesis: ?[*]const u8,
	hypothesis_length: usize,
	out: ?*Score,
) Status {
	return scoreWith(core.metrics.characterScore, allocator, reference, reference_length, hypothesis, hypothesis_length, out);
}

pub fn wordScore(
	allocator: std.mem.Allocator,
	reference: ?[*]const u8,
	reference_length: usize,
	hypothesis: ?[*]const u8,
	hypothesis_length: usize,
	out: ?*Score,
) Status {
	return scoreWith(core.metrics.wordScore, allocator, reference, reference_length, hypothesis, hypothesis_length, out);
}
