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

export fn ocrz_model_load(bytes: ?[*]const u8, length: usize, out: ?*?*abi.Model) abi.Status {
	return abi.modelLoad(allocator, bytes, length, out);
}

export fn ocrz_model_free(model: ?*abi.Model) void {
	abi.modelFree(allocator, model);
}

export fn ocrz_image_decode_pnm(bytes: ?[*]const u8, length: usize, out: ?*abi.Image) abi.Status {
	return abi.imageDecodePnm(allocator, bytes, length, out);
}

export fn ocrz_image_free(image: ?*abi.Image) void {
	abi.imageFree(allocator, image);
}

export fn ocrz_read_line(model: ?*const abi.Model, pixels: ?[*]const u8, width: u32, height: u32, stride: usize, text: ?*?[*]u8, text_length: ?*usize) abi.Status {
	return abi.readLine(allocator, model, pixels, width, height, stride, text, text_length);
}

export fn ocrz_text_free(text: ?[*]u8, text_length: usize) void {
	abi.textFree(allocator, text, text_length);
}

export fn ocrz_read_page(model: ?*const abi.Model, pixels: ?[*]const u8, width: u32, height: u32, stride: usize, text: ?*?[*]u8, text_length: ?*usize) abi.Status {
	return abi.readPage(allocator, model, pixels, width, height, stride, text, text_length);
}

export fn ocrz_lm_load(bytes: ?[*]const u8, length: usize, out: ?*?*abi.Lm) abi.Status {
	return abi.lmLoad(allocator, bytes, length, out);
}

export fn ocrz_lm_free(lm: ?*abi.Lm) void {
	abi.lmFree(allocator, lm);
}

export fn ocrz_read_options_default(out: ?*abi.ReadOptions) void {
	abi.readOptionsDefault(out);
}

/// Bytes to allocate for an ocrz_read_options (JavaScript has no sizeof).
export fn ocrz_read_options_size() usize {
	return @sizeOf(abi.ReadOptions);
}

export fn ocrz_read_line_with(model: ?*const abi.Model, pixels: ?[*]const u8, width: u32, height: u32, stride: usize, options: ?*const abi.ReadOptions, text: ?*?[*]u8, text_length: ?*usize) abi.Status {
	return abi.readLineOptions(allocator, model, pixels, width, height, stride, options, text, text_length);
}

export fn ocrz_read_page_with(model: ?*const abi.Model, pixels: ?[*]const u8, width: u32, height: u32, stride: usize, options: ?*const abi.ReadOptions, text: ?*?[*]u8, text_length: ?*usize) abi.Status {
	return abi.readPageOptions(allocator, model, pixels, width, height, stride, options, text, text_length);
}
