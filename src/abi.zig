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

const Reader = fn (std.mem.Allocator, []const core.model.Layer, []const f32, core.image.Gray) core.recognize.ReadError![]u8;

/// Recognize one line image (see readWith).
pub fn readLine(allocator: std.mem.Allocator, model: ?*const Model, pixels: ?[*]const u8, width: u32, height: u32, stride: usize, text: ?*?[*]u8, text_length: ?*usize) Status {
	return readWith(core.recognize.readLine, allocator, model, pixels, width, height, stride, text, text_length);
}

/// Recognize every text line on a page, newline-separated in reading order.
pub fn readPage(allocator: std.mem.Allocator, model: ?*const Model, pixels: ?[*]const u8, width: u32, height: u32, stride: usize, text: ?*?[*]u8, text_length: ?*usize) Status {
	return readWith(core.recognize.readPage, allocator, model, pixels, width, height, stride, text, text_length);
}

/// Copy strided rows into a packed image and run `read` on it; the returned
/// text is owned by `allocator` (null with length 0 for an empty result).
fn readWith(comptime read: Reader, allocator: std.mem.Allocator, model: ?*const Model, pixels: ?[*]const u8, width: u32, height: u32, stride: usize, text: ?*?[*]u8, text_length: ?*usize) Status {
	const m = model orelse return .invalid_argument;
	const src = pixels orelse return .invalid_argument;
	const text_out = text orelse return .invalid_argument;
	const len_out = text_length orelse return .invalid_argument;
	if (width == 0 or height == 0 or stride < width) return .invalid_image;
	if (@as(u64, width) * height > core.image.max_pixels) return .invalid_image;
	const line = core.image.Gray.init(allocator, width, height) catch return .out_of_memory;
	defer line.deinit(allocator);
	for (0..height) |y| @memcpy(line.pixels[y * width ..][0..width], src[y * stride ..][0..width]);
	const result = read(allocator, m.architecture, m.params, line) catch |err| return switch (err) {
		error.OutOfMemory => .out_of_memory,
		error.InvalidModel => .invalid_model,
	};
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
