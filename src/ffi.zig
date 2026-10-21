//! C ABI for the ocrz core. Declarations here must match include/ocrz.h.
const std = @import("std");
const core = @import("lib.zig");
const abi = @import("abi.zig");

pub const Status = abi.Status;
pub const Score = abi.Score;

pub const Model = abi.Model;
pub const Image = abi.Image;
const c_allocator = std.heap.c_allocator;

export fn ocrz_model_load(bytes: ?[*]const u8, length: usize, out: ?*?*Model) Status {
	return abi.modelLoad(c_allocator, bytes, length, out);
}

export fn ocrz_model_free(model: ?*Model) void {
	abi.modelFree(c_allocator, model);
}

export fn ocrz_image_decode_pnm(bytes: ?[*]const u8, length: usize, out: ?*Image) Status {
	return abi.imageDecodePnm(c_allocator, bytes, length, out);
}

export fn ocrz_image_free(image: ?*Image) void {
	abi.imageFree(c_allocator, image);
}

export fn ocrz_read_line(model: ?*const Model, pixels: ?[*]const u8, width: u32, height: u32, stride: usize, text: ?*?[*]u8, text_length: ?*usize) Status {
	return abi.readLine(c_allocator, model, pixels, width, height, stride, text, text_length);
}

export fn ocrz_read_page(model: ?*const Model, pixels: ?[*]const u8, width: u32, height: u32, stride: usize, text: ?*?[*]u8, text_length: ?*usize) Status {
	return abi.readPage(c_allocator, model, pixels, width, height, stride, text, text_length);
}

export fn ocrz_text_free(text: ?[*]u8, text_length: usize) void {
	abi.textFree(c_allocator, text, text_length);
}

export fn ocrz_version() [*:0]const u8 {
	return core.version;
}

export fn ocrz_character_score(
	reference: ?[*]const u8,
	reference_length: usize,
	hypothesis: ?[*]const u8,
	hypothesis_length: usize,
	out: ?*Score,
) Status {
	return abi.characterScore(std.heap.c_allocator, reference, reference_length, hypothesis, hypothesis_length, out);
}

export fn ocrz_word_score(
	reference: ?[*]const u8,
	reference_length: usize,
	hypothesis: ?[*]const u8,
	hypothesis_length: usize,
	out: ?*Score,
) Status {
	return abi.wordScore(std.heap.c_allocator, reference, reference_length, hypothesis, hypothesis_length, out);
}

export fn ocrz_character_score_folded(
	reference: ?[*]const u8,
	reference_length: usize,
	hypothesis: ?[*]const u8,
	hypothesis_length: usize,
	out: ?*Score,
) Status {
	return abi.characterScoreFolded(std.heap.c_allocator, reference, reference_length, hypothesis, hypothesis_length, out);
}

export fn ocrz_word_score_folded(
	reference: ?[*]const u8,
	reference_length: usize,
	hypothesis: ?[*]const u8,
	hypothesis_length: usize,
	out: ?*Score,
) Status {
	return abi.wordScoreFolded(std.heap.c_allocator, reference, reference_length, hypothesis, hypothesis_length, out);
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
	try testing.expectEqual(Status.out_of_memory, abi.characterScore(testing.failing_allocator, "ab", 2, "ba", 2, &out));
}

test "model load rejects garbage and wrong architectures; read_line works on a valid model" {
	var handle: ?*Model = null;
	try testing.expectEqual(Status.invalid_model, ocrz_model_load("not a model", 11, &handle));
	try testing.expectEqual(Status.invalid_argument, ocrz_model_load(null, 4, &handle));
	try testing.expectEqual(Status.invalid_argument, ocrz_model_load("x", 1, null));

	const arch = &core.recognize.default_architecture;
	const params = try testing.allocator.alloc(f32, core.model.parameterCount(arch));
	defer testing.allocator.free(params);
	var prng = std.Random.DefaultPrng.init(5);
	core.model.initParameters(f32, arch, prng.random(), params);
	const wrong = try core.weights.encode(testing.allocator, .{ .architecture = 99, .classes = core.charset.class_count, .steps = 0 }, params);
	defer testing.allocator.free(wrong);
	try testing.expectEqual(Status.invalid_model, ocrz_model_load(wrong.ptr, wrong.len, &handle));
	const bytes = try core.weights.encode(testing.allocator, .{ .architecture = 1, .classes = core.charset.class_count, .steps = 0 }, params);
	defer testing.allocator.free(bytes);
	try testing.expectEqual(Status.ok, ocrz_model_load(bytes.ptr, bytes.len, &handle));
	defer ocrz_model_free(handle);

	// A 120 x 20 image inside a wider buffer (stride 130).
	var pixels = [_]u8{255} ** (130 * 20);
	for (0..20) |y| for (0..120) |x| {
		if (x % 9 < 2 and y > 4 and y < 15) pixels[y * 130 + x] = 0;
	};
	var text: ?[*]u8 = null;
	var len: usize = 0;
	try testing.expectEqual(Status.ok, ocrz_read_line(handle, &pixels, 120, 20, 130, &text, &len));
	defer ocrz_text_free(text, len);
	if (len > 0) try testing.expect(std.unicode.utf8ValidateSlice(text.?[0..len]));
	try testing.expectEqual(Status.invalid_image, ocrz_read_line(handle, &pixels, 120, 20, 100, &text, &len));
	try testing.expectEqual(Status.invalid_image, ocrz_read_line(handle, &pixels, 0, 20, 130, &text, &len));
	try testing.expectEqual(Status.invalid_argument, ocrz_read_line(null, &pixels, 120, 20, 130, &text, &len));
}

test "image decode through the C ABI" {
	var img: Image = undefined;
	const pgm = "P5\n2 1\n255\n\x00\xff";
	try testing.expectEqual(Status.ok, ocrz_image_decode_pnm(pgm, pgm.len, &img));
	defer ocrz_image_free(&img);
	try testing.expectEqual(@as(u32, 2), img.width);
	try testing.expectEqualSlices(u8, &.{ 0, 255 }, img.pixels.?[0..2]);
	var bad: Image = undefined;
	try testing.expectEqual(Status.invalid_image, ocrz_image_decode_pnm("P5\n2 1\n255\n", 11, &bad));
}

test "read_page through the C ABI returns one line per detected text line" {
	const arch = &core.recognize.default_architecture;
	const params = try testing.allocator.alloc(f32, core.model.parameterCount(arch));
	defer testing.allocator.free(params);
	var prng = std.Random.DefaultPrng.init(6);
	core.model.initParameters(f32, arch, prng.random(), params);
	// A dominant output bias makes the model confident (it reads runs of "x"),
	// so page reading keeps both lines.
	params[params.len - core.charset.class_count + core.charset.classOf('x').?] += 30;
	const bytes = try core.weights.encode(testing.allocator, .{ .architecture = 1, .classes = core.charset.class_count, .steps = 0 }, params);
	defer testing.allocator.free(bytes);
	var handle: ?*Model = null;
	try testing.expectEqual(Status.ok, ocrz_model_load(bytes.ptr, bytes.len, &handle));
	defer ocrz_model_free(handle);
	const w = 300;
	const h = 120;
	var pixels = [_]u8{235} ** (w * h);
	for ([_]usize{ 15, 65 }) |top| for (top..top + 25) |y| for (20..260) |x| {
		if (x % 7 < 2) pixels[y * w + x] = 25;
	};
	var text: ?[*]u8 = null;
	var len: usize = 0;
	try testing.expectEqual(Status.ok, ocrz_read_page(handle, &pixels, w, h, w, &text, &len));
	defer ocrz_text_free(text, len);
	try testing.expect(len > 0);
	try testing.expectEqual(@as(usize, 1), std.mem.count(u8, text.?[0..len], "\n"));
}

test "quote-folded scores through the C ABI" {
	var out: Score = undefined;
	const ref = "\u{201E}Haus\u{201C} it\u{2019}s";
	const hyp = "\"Haus\" it's";
	try testing.expectEqual(Status.ok, ocrz_character_score_folded(ref.ptr, ref.len, hyp.ptr, hyp.len, &out));
	try testing.expectEqual(Score{ .edits = 0, .reference_length = 11 }, out);
	try testing.expectEqual(Status.ok, ocrz_word_score_folded(ref.ptr, ref.len, hyp.ptr, hyp.len, &out));
	try testing.expectEqual(Score{ .edits = 0, .reference_length = 2 }, out);
	try testing.expectEqual(Status.invalid_utf8, ocrz_character_score_folded("\xff", 1, "a", 1, &out));
	try testing.expectEqual(Status.invalid_argument, ocrz_word_score_folded(null, 1, "a", 1, &out));
}
