//! Zero-import WebAssembly module (wasm32-freestanding). Same entry points as
//! the C ABI plus ocrz_alloc/ocrz_free so the host can place buffers in linear memory.
const std = @import("std");
const core = @import("lib.zig");
const abi = @import("abi.zig");

const allocator = std.heap.wasm_allocator;

/// Allocate `len` bytes in linear memory for the host; returns 0 on failure.
export fn ocrz_alloc(len: usize) ?[*]u8 {
	const buf = allocator.alloc(u8, len) catch return null;
	return buf.ptr;
}

/// Free a buffer from ocrz_alloc; `len` must equal the allocated length.
export fn ocrz_free(ptr: ?[*]u8, len: usize) void {
	const p = ptr orelse return;
	allocator.free(p[0..len]);
}

export fn ocrz_version() [*:0]const u8 {
	return core.version;
}

export fn ocrz_character_score(
	reference: ?[*]const u8,
	reference_length: usize,
	hypothesis: ?[*]const u8,
	hypothesis_length: usize,
	out: ?*abi.Score,
) abi.Status {
	return abi.characterScore(allocator, reference, reference_length, hypothesis, hypothesis_length, out);
}

export fn ocrz_word_score(
	reference: ?[*]const u8,
	reference_length: usize,
	hypothesis: ?[*]const u8,
	hypothesis_length: usize,
	out: ?*abi.Score,
) abi.Status {
	return abi.wordScore(allocator, reference, reference_length, hypothesis, hypothesis_length, out);
}
