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
	invalid_lm = 6,
};

pub const Score = extern struct {
	edits: u64,
	reference_length: u64,
};

const ScoreFn = fn (std.mem.Allocator, []const u8, []const u8) core.metrics.Error!core.metrics.Score;

/// Convert a (pointer, length) pair to a slice; NULL is valid only for length 0.
fn sliceOf(ptr: ?[*]const u8, len: usize) ?[]const u8 {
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
	const ref = sliceOf(reference, reference_length) orelse return .invalid_argument;
	const hyp = sliceOf(hypothesis, hypothesis_length) orelse return .invalid_argument;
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

/// characterScore and wordScore after quotation-mark folding (core.metrics.foldQuote).
/// characterScore with a reference wildcard (core.metrics.characterScoreWildcard);
/// `wildcard` must be a Unicode scalar value.
pub fn characterScoreWildcard(
	allocator: std.mem.Allocator,
	reference: ?[*]const u8,
	reference_length: usize,
	hypothesis: ?[*]const u8,
	hypothesis_length: usize,
	wildcard: u32,
	out: ?*Score,
) Status {
	const dest = out orelse return .invalid_argument;
	const ref = sliceOf(reference, reference_length) orelse return .invalid_argument;
	const hyp = sliceOf(hypothesis, hypothesis_length) orelse return .invalid_argument;
	if (wildcard > 0x10FFFF or (wildcard >= 0xD800 and wildcard <= 0xDFFF)) return .invalid_argument;
	const result = core.metrics.characterScoreWildcard(allocator, ref, hyp, @intCast(wildcard)) catch |err| return switch (err) {
		error.InvalidUtf8 => .invalid_utf8,
		error.OutOfMemory => .out_of_memory,
	};
	dest.* = .{ .edits = result.edits, .reference_length = result.reference_length };
	return .ok;
}

pub fn characterScoreFolded(
	allocator: std.mem.Allocator,
	reference: ?[*]const u8,
	reference_length: usize,
	hypothesis: ?[*]const u8,
	hypothesis_length: usize,
	out: ?*Score,
) Status {
	return scoreWith(core.metrics.characterScoreFolded, allocator, reference, reference_length, hypothesis, hypothesis_length, out);
}

pub fn wordScoreFolded(
	allocator: std.mem.Allocator,
	reference: ?[*]const u8,
	reference_length: usize,
	hypothesis: ?[*]const u8,
	hypothesis_length: usize,
	out: ?*Score,
) Status {
	return scoreWith(core.metrics.wordScoreFolded, allocator, reference, reference_length, hypothesis, hypothesis_length, out);
}

/// Opaque model handle behind ocrz_model.
pub const Model = struct {
	architecture: []const core.model.Layer,
	params: []f32,
};

pub const Image = extern struct {
	width: u32,
	height: u32,
	pixels: ?[*]u8,
};

/// Decode and validate a model file (architecture, class count, parameter count).
pub fn modelLoad(allocator: std.mem.Allocator, bytes: ?[*]const u8, length: usize, out: ?*?*Model) Status {
	const dest = out orelse return .invalid_argument;
	const data = bytes orelse return .invalid_argument;
	const decoded = core.weights.decode(allocator, data[0..length]) catch |err| return switch (err) {
		error.OutOfMemory => .out_of_memory,
		else => .invalid_model,
	};
	const architecture = core.recognize.architectureFor(decoded.meta.architecture) orelse {
		decoded.deinit(allocator);
		return .invalid_model;
	};
	if (decoded.meta.classes != core.charset.class_count or decoded.params.len != core.model.parameterCount(architecture)) {
		decoded.deinit(allocator);
		return .invalid_model;
	}
	const model = allocator.create(Model) catch {
		decoded.deinit(allocator);
		return .out_of_memory;
	};
	model.* = .{ .architecture = architecture, .params = decoded.params };
	dest.* = model;
	return .ok;
}

pub fn modelFree(allocator: std.mem.Allocator, model: ?*Model) void {
	const m = model orelse return;
	allocator.free(m.params);
	allocator.destroy(m);
}

pub fn imageDecodePnm(allocator: std.mem.Allocator, bytes: ?[*]const u8, length: usize, out: ?*Image) Status {
	const dest = out orelse return .invalid_argument;
	const data = bytes orelse return .invalid_argument;
	const img = core.image.decodePnm(allocator, data[0..length]) catch |err| return switch (err) {
		error.OutOfMemory => .out_of_memory,
		else => .invalid_image,
	};
	dest.* = .{ .width = img.width, .height = img.height, .pixels = img.pixels.ptr };
	return .ok;
}

pub fn imageFree(allocator: std.mem.Allocator, image: ?*Image) void {
	const img = image orelse return;
	const pixels = img.pixels orelse return;
	allocator.free(pixels[0 .. @as(usize, img.width) * img.height]);
	img.pixels = null;
}

/// Opaque language-model handle behind ocrz_lm: an owned copy of the LM
/// file's bytes and the validated view over them.
pub const Lm = struct {
	bytes: []u8,
	model: core.lm_file.Model,
};

/// Copy and validate an LM file (lm_file.Model.load checks every structural
/// invariant without allocating); its alphabet must be the recognizer's.
pub fn lmLoad(allocator: std.mem.Allocator, bytes: ?[*]const u8, length: usize, out: ?*?*Lm) Status {
	const dest = out orelse return .invalid_argument;
	const data = sliceOf(bytes, length) orelse return .invalid_argument;
	const lm = allocator.create(Lm) catch return .out_of_memory;
	const copy = allocator.dupe(u8, data) catch {
		allocator.destroy(lm);
		return .out_of_memory;
	};
	const loaded: ?core.lm_file.Model = core.lm_file.Model.load(copy) catch null;
	const model = if (loaded) |l| (if (l.classes == core.charset.class_count) l else null) else null;
	lm.* = .{ .bytes = copy, .model = model orelse {
		allocator.free(copy);
		allocator.destroy(lm);
		return .invalid_lm;
	} };
	dest.* = lm;
	return .ok;
}

pub fn lmFree(allocator: std.mem.Allocator, lm: ?*Lm) void {
	const l = lm orelse return;
	allocator.free(l.bytes);
	allocator.destroy(l);
}

/// Mirrors ocrz_read_options in include/ocrz.h.
pub const ReadOptions = extern struct {
	lm: ?*const Lm,
	beam_width: u32,
	lm_weight: f32,
	insertion_bonus: f32,
	word_bonus: f32,
	unknown_penalty: f32,
	min_word_length: u32,
	lattice_beam: f32,
	/// Worker threads for a page (0: one per CPU core); see PageOptions.threads.
	threads: u32,
	/// A core.small_caps.Mode value (0 keep, 1 lower, 2 tag).
	small_caps: u32,
	/// Long s: 0 keeps it as printed, 1 writes s (core.charset.foldLongS).
	long_s: u32,
	/// Models of the page model's architecture read alongside it, their
	/// frame log-probabilities averaged (core.recognize.PageOptions.partners);
	/// read_page only.
	partners: ?[*]const ?*const Model,
	partner_count: usize,
	/// Lines read less confidently are dropped (core.recognize.PageOptions.min_confidence); read_page only.
	min_line_confidence: f32,
};

const long_s_keep = 0;
const long_s_fold = 1;

/// Largest accepted beam width (cost grows linearly with it).
pub const max_beam_width = 1024;

pub fn readOptionsDefault(out: ?*ReadOptions) void {
	const dest = out orelse return;
	const d: core.recognize.WordLayer = .{ .lm = undefined };
	dest.* = .{
		.lm = null,
		.beam_width = @intCast(d.beam.width),
		.lm_weight = d.beam.lm_weight,
		.insertion_bonus = d.beam.insertion_bonus,
		.word_bonus = d.beam.word_bonus,
		.unknown_penalty = d.beam.unknown_penalty,
		.min_word_length = @intCast(d.beam.min_word_length),
		.lattice_beam = d.lattice_beam,
		.threads = 0,
		.small_caps = @intFromEnum(core.small_caps.Mode.keep),
		.long_s = long_s_keep,
		.partners = null,
		.partner_count = 0,
		.min_line_confidence = @floatCast((core.recognize.PageOptions{}).min_confidence),
	};
}

/// The core's line confidence floor (an f64) for an options struct, or null
/// outside 0..1. The default travels through the C struct as an f32, which
/// would read as 0.699999988; it maps back to the core's exact value so a
/// default read keeps every line the core keeps.
fn lineConfidenceFloor(options: ?*const ReadOptions) ?f64 {
	const core_default = (core.recognize.PageOptions{}).min_confidence;
	const o = options orelse return core_default;
	const v = o.min_line_confidence;
	if (!(v >= 0 and v <= 1)) return null;
	return if (v == @as(f32, @floatCast(core_default))) core_default else v;
}

/// The partner models an options struct names, as the core takes them
/// (caller frees), or error.Invalid for a missing one or one of another
/// architecture than `model`'s, whose frames would not line up.
fn partnersOf(allocator: std.mem.Allocator, model: *const Model, options: ?*const ReadOptions) error{ Invalid, OutOfMemory }![]core.recognize.Partner {
	const o = options orelse return &.{};
	if (o.partner_count == 0) return &.{};
	const list = o.partners orelse return error.Invalid;
	const partners = try allocator.alloc(core.recognize.Partner, o.partner_count);
	errdefer allocator.free(partners);
	for (list[0..o.partner_count], partners) |entry, *p| {
		const m = entry orelse return error.Invalid;
		if (m.architecture.ptr != model.architecture.ptr or m.architecture.len != model.architecture.len) return error.Invalid;
		p.* = .{ .architecture = m.architecture, .params = m.params };
	}
	return partners;
}

/// The word layer an options struct asks for (null for none), or
/// error.Invalid when a field is out of range.
fn wordLayerOf(options: ?*const ReadOptions) error{Invalid}!?core.recognize.WordLayer {
	const o = options orelse return null;
	const lm = o.lm orelse return null;
	if (o.beam_width == 0 or o.beam_width > max_beam_width) return error.Invalid;
	for ([_]f32{ o.lm_weight, o.insertion_bonus, o.word_bonus, o.unknown_penalty, o.lattice_beam }) |v| {
		if (!std.math.isFinite(v)) return error.Invalid;
	}
	if (o.lattice_beam < 0) return error.Invalid;
	return .{
		.lm = &lm.model,
		.beam = .{ .width = o.beam_width, .lm_weight = o.lm_weight, .insertion_bonus = o.insertion_bonus, .word_bonus = o.word_bonus, .unknown_penalty = o.unknown_penalty, .min_word_length = o.min_word_length },
		.lattice_beam = o.lattice_beam,
	};
}

/// Recognize one line image (see readWith).
pub fn readLine(allocator: std.mem.Allocator, model: ?*const Model, pixels: ?[*]const u8, width: u32, height: u32, stride: usize, text: ?*?[*]u8, text_length: ?*usize) Status {
	return readWith(false, allocator, model, pixels, width, height, stride, null, text, text_length);
}

/// Recognize every text line on a page, newline-separated in reading order.
pub fn readPage(allocator: std.mem.Allocator, model: ?*const Model, pixels: ?[*]const u8, width: u32, height: u32, stride: usize, text: ?*?[*]u8, text_length: ?*usize) Status {
	return readWith(true, allocator, model, pixels, width, height, stride, null, text, text_length);
}

/// readLine with decoding options (NULL: as readLine).
pub fn readLineOptions(allocator: std.mem.Allocator, model: ?*const Model, pixels: ?[*]const u8, width: u32, height: u32, stride: usize, options: ?*const ReadOptions, text: ?*?[*]u8, text_length: ?*usize) Status {
	return readWith(false, allocator, model, pixels, width, height, stride, options, text, text_length);
}

/// readPage with decoding options (NULL: as readPage).
pub fn readPageOptions(allocator: std.mem.Allocator, model: ?*const Model, pixels: ?[*]const u8, width: u32, height: u32, stride: usize, options: ?*const ReadOptions, text: ?*?[*]u8, text_length: ?*usize) Status {
	return readWith(true, allocator, model, pixels, width, height, stride, options, text, text_length);
}

/// Copy strided rows into a packed image and read it as a line or a page; the
/// returned text is owned by `allocator` (null with length 0 for an empty result).
fn readWith(comptime page: bool, allocator: std.mem.Allocator, model: ?*const Model, pixels: ?[*]const u8, width: u32, height: u32, stride: usize, options: ?*const ReadOptions, text: ?*?[*]u8, text_length: ?*usize) Status {
	const m = model orelse return .invalid_argument;
	const src = pixels orelse return .invalid_argument;
	const text_out = text orelse return .invalid_argument;
	const len_out = text_length orelse return .invalid_argument;
	const word_layer = wordLayerOf(options) catch return .invalid_argument;
	const small_caps = std.enums.fromInt(core.small_caps.Mode, if (options) |o| o.small_caps else 0) orelse return .invalid_argument;
	const long_s = if (options) |o| o.long_s else long_s_keep;
	if (long_s != long_s_keep and long_s != long_s_fold) return .invalid_argument;
	const min_confidence = lineConfidenceFloor(options) orelse return .invalid_argument;
	const partners = partnersOf(allocator, m, options) catch |err| return switch (err) {
		error.Invalid => .invalid_argument,
		error.OutOfMemory => .out_of_memory,
	};
	defer allocator.free(partners);
	if (width == 0 or height == 0 or stride < width) return .invalid_image;
	if (@as(u64, width) * height > core.image.max_pixels) return .invalid_image;
	const line = core.image.Gray.init(allocator, width, height) catch return .out_of_memory;
	defer line.deinit(allocator);
	for (0..height) |y| @memcpy(line.pixels[y * width ..][0..width], src[y * stride ..][0..width]);
	const read = if (page)
		core.recognize.readPageWith(allocator, m.architecture, m.params, line, .{ .word_layer = word_layer, .threads = if (options) |o| o.threads else 0, .small_caps = small_caps, .partners = partners, .min_confidence = min_confidence })
	else
		core.recognize.readLineWith(allocator, m.architecture, m.params, line, word_layer, small_caps);
	var result = read catch |err| return switch (err) {
		error.OutOfMemory => .out_of_memory,
		error.InvalidModel => .invalid_model,
	};
	if (long_s == long_s_fold) {
		// Shrink the allocation too: callers free the text by its length.
		const folded = core.charset.foldLongS(result);
		if (folded < result.len) result = allocator.realloc(result, folded) catch {
			allocator.free(result);
			return .out_of_memory;
		};
	}
	if (result.len == 0) {
		allocator.free(result);
		text_out.* = null;
		len_out.* = 0;
	} else {
		text_out.* = result.ptr;
		len_out.* = result.len;
	}
	return .ok;
}

pub fn textFree(allocator: std.mem.Allocator, text: ?[*]u8, text_length: usize) void {
	const t = text orelse return;
	if (text_length == 0) return;
	allocator.free(t[0..text_length]);
}
