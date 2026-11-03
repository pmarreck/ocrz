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

pub const Lm = abi.Lm;
pub const ReadOptions = abi.ReadOptions;

export fn ocrz_lm_load(bytes: ?[*]const u8, length: usize, out: ?*?*Lm) Status {
	return abi.lmLoad(c_allocator, bytes, length, out);
}

export fn ocrz_lm_free(lm: ?*Lm) void {
	abi.lmFree(c_allocator, lm);
}

export fn ocrz_read_options_default(out: ?*ReadOptions) void {
	abi.readOptionsDefault(out);
}

export fn ocrz_read_line_with(model: ?*const Model, pixels: ?[*]const u8, width: u32, height: u32, stride: usize, options: ?*const ReadOptions, text: ?*?[*]u8, text_length: ?*usize) Status {
	return abi.readLineOptions(c_allocator, model, pixels, width, height, stride, options, text, text_length);
}

export fn ocrz_read_page_with(model: ?*const Model, pixels: ?[*]const u8, width: u32, height: u32, stride: usize, options: ?*const ReadOptions, text: ?*?[*]u8, text_length: ?*usize) Status {
	return abi.readPageOptions(c_allocator, model, pixels, width, height, stride, options, text, text_length);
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

export fn ocrz_character_score_wildcard(
	reference: ?[*]const u8,
	reference_length: usize,
	hypothesis: ?[*]const u8,
	hypothesis_length: usize,
	wildcard: u32,
	out: ?*Score,
) Status {
	return abi.characterScoreWildcard(std.heap.c_allocator, reference, reference_length, hypothesis, hypothesis_length, wildcard, out);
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

/// A loaded model of architecture `id` with seeded random weights.
fn seededModel(id: u16, seed: u64) !?*Model {
	const arch = core.recognize.architectureFor(id).?;
	const params = try testing.allocator.alloc(f32, core.model.parameterCount(arch));
	defer testing.allocator.free(params);
	var prng = std.Random.DefaultPrng.init(seed);
	core.model.initParameters(f32, arch, prng.random(), params);
	const bytes = try core.weights.encode(testing.allocator, .{ .architecture = id, .classes = core.charset.class_count, .steps = 0 }, params);
	defer testing.allocator.free(bytes);
	var handle: ?*Model = null;
	try testing.expectEqual(Status.ok, ocrz_model_load(bytes.ptr, bytes.len, &handle));
	return handle;
}

test "partner models through the C ABI: one of the same architecture reads, others are rejected" {
	const model = try seededModel(1, 7);
	defer ocrz_model_free(model);
	const same = try seededModel(1, 8);
	defer ocrz_model_free(same);
	const other = try seededModel(11, 9);
	defer ocrz_model_free(other);
	const w = 300;
	const h = 120;
	var pixels = [_]u8{235} ** (w * h);
	for ([_]usize{ 15, 65 }) |top| for (top..top + 25) |y| for (20..260) |x| {
		if (x % 7 < 2) pixels[y * w + x] = 25;
	};
	var options: ReadOptions = undefined;
	ocrz_read_options_default(&options);
	try testing.expect(options.partners == null and options.partner_count == 0);
	var text: ?[*]u8 = null;
	var len: usize = 0;
	const good = [_]?*const Model{same};
	options.partners = &good;
	options.partner_count = good.len;
	try testing.expectEqual(Status.ok, ocrz_read_page_with(model, &pixels, w, h, w, &options, &text, &len));
	ocrz_text_free(text, len);
	const mismatched = [_]?*const Model{other};
	options.partners = &mismatched;
	try testing.expectEqual(Status.invalid_argument, ocrz_read_page_with(model, &pixels, w, h, w, &options, &text, &len));
	const missing = [_]?*const Model{null};
	options.partners = &missing;
	try testing.expectEqual(Status.invalid_argument, ocrz_read_page_with(model, &pixels, w, h, w, &options, &text, &len));
	options.partners = null;
	try testing.expectEqual(Status.invalid_argument, ocrz_read_page_with(model, &pixels, w, h, w, &options, &text, &len));
}

/// LM file bytes over the charset, trained on a few English words.
fn testLmBytes(allocator: std.mem.Allocator, classes: usize) ![]u8 {
	const lm_file = core.lm_file;
	const text = "the then there other the they the quick brown fox";
	var counts = lm_file.Counts.init(4, classes);
	defer counts.deinit(allocator);
	const sequence = try core.charset.encode(allocator, text);
	defer allocator.free(sequence);
	try counts.train(allocator, sequence);
	const letter = try allocator.alloc(bool, classes);
	defer allocator.free(letter);
	const fold = try allocator.alloc(u32, classes);
	defer allocator.free(fold);
	for (letter, fold, 0..) |*l, *f, c| {
		const cp = core.charset.symbolOf(@intCast(c)) orelse 0;
		l.* = cp >= 'a' and cp <= 'z';
		f.* = @intCast(c);
	}
	const word = try core.charset.encode(allocator, "the");
	defer allocator.free(word);
	return lm_file.build(allocator, &counts, &.{lm_file.wordHash(fold, word)}, letter, fold, .{ .value_bits = 4 });
}

fn testModel(seed: u64) !struct { bytes: []u8, handle: *Model } {
	const arch = &core.recognize.default_architecture;
	const params = try testing.allocator.alloc(f32, core.model.parameterCount(arch));
	defer testing.allocator.free(params);
	var prng = std.Random.DefaultPrng.init(seed);
	core.model.initParameters(f32, arch, prng.random(), params);
	params[params.len - core.charset.class_count + core.charset.classOf('x').?] += 30;
	const bytes = try core.weights.encode(testing.allocator, .{ .architecture = 1, .classes = core.charset.class_count, .steps = 0 }, params);
	var handle: ?*Model = null;
	try testing.expectEqual(Status.ok, ocrz_model_load(bytes.ptr, bytes.len, &handle));
	return .{ .bytes = bytes, .handle = handle.? };
}

test "LM load validates like the model loader and copies the bytes" {
	var lm: ?*Lm = null;
	try testing.expectEqual(Status.invalid_lm, ocrz_lm_load("not a language model", 20, &lm));
	try testing.expectEqual(Status.invalid_lm, ocrz_lm_load(null, 0, &lm));
	try testing.expectEqual(Status.invalid_argument, ocrz_lm_load(null, 4, &lm));
	try testing.expectEqual(Status.invalid_argument, ocrz_lm_load("x", 1, null));
	// A valid file over a different alphabet size does not fit the recognizer.
	const other = try testLmBytes(testing.allocator, core.charset.class_count + 1);
	defer testing.allocator.free(other);
	try testing.expectEqual(Status.invalid_lm, ocrz_lm_load(other.ptr, other.len, &lm));
	const bytes = try testLmBytes(testing.allocator, core.charset.class_count);
	defer testing.allocator.free(bytes);
	// Truncations are rejected (every length is checked in lm_file.zig).
	for ([_]usize{ 0, 1, 63, 64, 65, bytes.len / 2, bytes.len - 1 }) |n| try testing.expectEqual(Status.invalid_lm, ocrz_lm_load(bytes.ptr, n, &lm));
	try testing.expectEqual(Status.ok, ocrz_lm_load(bytes.ptr, bytes.len, &lm));
	defer ocrz_lm_free(lm);
	ocrz_lm_free(null);
	try testing.expectEqual(Status.out_of_memory, abi.lmLoad(testing.failing_allocator, bytes.ptr, bytes.len, &lm));
}

test "read options default to the measured decoder settings without an LM" {
	var o: ReadOptions = undefined;
	ocrz_read_options_default(&o);
	try testing.expect(o.lm == null);
	try testing.expectEqual(@as(u32, 16), o.beam_width);
	try testing.expectEqual(@as(f32, 0.12), o.lm_weight);
	try testing.expectEqual(@as(f32, 0.25), o.insertion_bonus);
	try testing.expectEqual(@as(f32, 0.2), o.word_bonus);
	try testing.expectEqual(@as(f32, 0.1), o.unknown_penalty);
	try testing.expectEqual(@as(u32, 3), o.min_word_length);
	try testing.expectEqual(@as(f32, 5), o.lattice_beam);
	try testing.expectEqual(@as(u32, 0), o.threads);
	try testing.expectEqual(@as(u32, 0), o.small_caps);
	ocrz_read_options_default(null);
}

test "reading with options: no LM equals plain reading, an LM equals the core word layer, the LM owns its bytes" {
	const m = try testModel(8);
	defer testing.allocator.free(m.bytes);
	defer ocrz_model_free(m.handle);
	const bytes = try testLmBytes(testing.allocator, core.charset.class_count);
	defer testing.allocator.free(bytes);
	var lm: ?*Lm = null;
	try testing.expectEqual(Status.ok, ocrz_lm_load(bytes.ptr, bytes.len, &lm));
	defer ocrz_lm_free(lm);
	const core_model = try core.lm_file.Model.load(bytes);
	// The handle must not borrow the caller's buffer.
	@memset(bytes, 0);

	const w = 300;
	const h = 120;
	var pixels = [_]u8{235} ** (w * h);
	for ([_]usize{ 15, 65 }) |top| for (top..top + 25) |y| for (20..260) |x| {
		if (x % 7 < 2) pixels[y * w + x] = 25;
	};
	const gray: core.image.Gray = .{ .width = w, .height = 40, .pixels = pixels[10 * w .. 50 * w] };
	for ([_]bool{ false, true }) |page| {
		var plain: ?[*]u8 = null;
		var plain_len: usize = 0;
		const read_plain = if (page) ocrz_read_page(m.handle, &pixels, w, h, w, &plain, &plain_len) else ocrz_read_line(m.handle, gray.pixels.ptr, w, 40, w, &plain, &plain_len);
		try testing.expectEqual(Status.ok, read_plain);
		defer ocrz_text_free(plain, plain_len);
		var text: ?[*]u8 = null;
		var len: usize = 0;
		const read_null = if (page) ocrz_read_page_with(m.handle, &pixels, w, h, w, null, &text, &len) else ocrz_read_line_with(m.handle, gray.pixels.ptr, w, 40, w, null, &text, &len);
		try testing.expectEqual(Status.ok, read_null);
		try testing.expectEqualStrings(if (plain) |p| p[0..plain_len] else "", if (text) |t| t[0..len] else "");
		ocrz_text_free(text, len);

		var options: ReadOptions = undefined;
		ocrz_read_options_default(&options);
		options.lm = lm;
		options.beam_width = 8;
		const read_lm = if (page) ocrz_read_page_with(m.handle, &pixels, w, h, w, &options, &text, &len) else ocrz_read_line_with(m.handle, gray.pixels.ptr, w, 40, w, &options, &text, &len);
		try testing.expectEqual(Status.ok, read_lm);
		defer ocrz_text_free(text, len);
		var layer: core.recognize.WordLayer = .{ .lm = &core_model };
		layer.beam.width = 8;
		const want = if (page)
			try core.recognize.readPageWith(testing.allocator, m.handle.architecture, m.handle.params, .{ .width = w, .height = h, .pixels = &pixels }, .{ .word_layer = layer })
		else
			try core.recognize.readLineWith(testing.allocator, m.handle.architecture, m.handle.params, gray, layer, .keep);
		defer testing.allocator.free(want);
		try testing.expect(want.len > 0);
		try testing.expectEqualStrings(want, if (text) |t| t[0..len] else "");
	}
}

test "reading rejects decoding options outside their ranges" {
	const m = try testModel(9);
	defer testing.allocator.free(m.bytes);
	defer ocrz_model_free(m.handle);
	const bytes = try testLmBytes(testing.allocator, core.charset.class_count);
	defer testing.allocator.free(bytes);
	var lm: ?*Lm = null;
	try testing.expectEqual(Status.ok, ocrz_lm_load(bytes.ptr, bytes.len, &lm));
	defer ocrz_lm_free(lm);
	var pixels = [_]u8{200} ** (60 * 20);
	var text: ?[*]u8 = null;
	var len: usize = 0;
	const nan = std.math.nan(f32);
	const inf = std.math.inf(f32);
	const Mutation = *const fn (*ReadOptions) void;
	const mutations = [_]Mutation{
		struct {
			fn f(o: *ReadOptions) void {
				o.beam_width = 0;
			}
		}.f,
		struct {
			fn f(o: *ReadOptions) void {
				o.beam_width = abi.max_beam_width + 1;
			}
		}.f,
		struct {
			fn f(o: *ReadOptions) void {
				o.lattice_beam = -1;
			}
		}.f,
		struct {
			fn f(o: *ReadOptions) void {
				o.lattice_beam = nan;
			}
		}.f,
		struct {
			fn f(o: *ReadOptions) void {
				o.lattice_beam = inf;
			}
		}.f,
		struct {
			fn f(o: *ReadOptions) void {
				o.lm_weight = nan;
			}
		}.f,
		struct {
			fn f(o: *ReadOptions) void {
				o.insertion_bonus = inf;
			}
		}.f,
		struct {
			fn f(o: *ReadOptions) void {
				o.word_bonus = -inf;
			}
		}.f,
		struct {
			fn f(o: *ReadOptions) void {
				o.unknown_penalty = nan;
			}
		}.f,
	};
	for (mutations) |mutate| {
		var options: ReadOptions = undefined;
		ocrz_read_options_default(&options);
		options.lm = lm;
		mutate(&options);
		try testing.expectEqual(Status.invalid_argument, ocrz_read_line_with(m.handle, &pixels, 60, 20, 60, &options, &text, &len));
		try testing.expectEqual(Status.invalid_argument, ocrz_read_page_with(m.handle, &pixels, 60, 20, 60, &options, &text, &len));
	}
	// Without an LM, the decoding fields are ignored.
	var options: ReadOptions = undefined;
	ocrz_read_options_default(&options);
	options.beam_width = 0;
	try testing.expectEqual(Status.ok, ocrz_read_line_with(m.handle, &pixels, 60, 20, 60, &options, &text, &len));
	ocrz_text_free(text, len);
	// A small-caps mode outside OCRZ_SMALL_CAPS_* is refused, LM or not.
	options.small_caps = 3;
	try testing.expectEqual(Status.invalid_argument, ocrz_read_line_with(m.handle, &pixels, 60, 20, 60, &options, &text, &len));
	try testing.expectEqual(Status.invalid_argument, ocrz_read_page_with(m.handle, &pixels, 60, 20, 60, &options, &text, &len));
	// So is a long-s mode outside OCRZ_LONG_S_*; the default keeps long s.
	options.small_caps = 0;
	var defaults: ReadOptions = undefined;
	ocrz_read_options_default(&defaults);
	try testing.expectEqual(@as(u32, 0), defaults.long_s);
	options.long_s = 2;
	try testing.expectEqual(Status.invalid_argument, ocrz_read_line_with(m.handle, &pixels, 60, 20, 60, &options, &text, &len));
	try testing.expectEqual(Status.invalid_argument, ocrz_read_page_with(m.handle, &pixels, 60, 20, 60, &options, &text, &len));
	options.long_s = 1;
	try testing.expectEqual(Status.ok, ocrz_read_line_with(m.handle, &pixels, 60, 20, 60, &options, &text, &len));
	ocrz_text_free(text, len);
	// The line confidence floor: 0.7 by default, refused outside 0..1.
	try testing.expectEqual(@as(f32, 0.7), defaults.min_line_confidence);
	for ([_]f32{ -0.1, 1.5, std.math.nan(f32), std.math.inf(f32) }) |bad| {
		options.min_line_confidence = bad;
		try testing.expectEqual(Status.invalid_argument, ocrz_read_page_with(m.handle, &pixels, 60, 20, 60, &options, &text, &len));
	}
	options.min_line_confidence = 0;
	try testing.expectEqual(Status.ok, ocrz_read_page_with(m.handle, &pixels, 60, 20, 60, &options, &text, &len));
	ocrz_text_free(text, len);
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

test "wildcard character scores through the C ABI" {
	var out: Score = undefined;
	const ref = "a~c d~";
	const hyp = "abc dé";
	try testing.expectEqual(Status.ok, ocrz_character_score_wildcard(ref.ptr, ref.len, hyp.ptr, hyp.len, '~', &out));
	try testing.expectEqual(Score{ .edits = 0, .reference_length = 4 }, out);
	try testing.expectEqual(Status.ok, ocrz_character_score_wildcard("x\x00y", 3, "xzy", 3, 0, &out));
	try testing.expectEqual(Score{ .edits = 0, .reference_length = 2 }, out);
	try testing.expectEqual(Status.invalid_argument, ocrz_character_score_wildcard("a", 1, "a", 1, 0x110000, &out));
	try testing.expectEqual(Status.invalid_argument, ocrz_character_score_wildcard("a", 1, "a", 1, 0xD800, &out));
	try testing.expectEqual(Status.invalid_utf8, ocrz_character_score_wildcard("\xff", 1, "a", 1, '~', &out));
	try testing.expectEqual(Status.invalid_argument, ocrz_character_score_wildcard(null, 1, "a", 1, '~', &out));
	try testing.expectEqual(Status.invalid_argument, ocrz_character_score_wildcard("a", 1, "a", 1, '~', null));
}
