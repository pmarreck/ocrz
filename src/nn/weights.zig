//! Model file format: "OCRZ" magic, u16 version, u16 architecture id, u32 class
//! count, u64 training steps, u64 parameter count, the parameters, then a CRC-32
//! of every preceding byte. Version 1 stores little-endian f32 parameters;
//! version 2 (Q8) stores each block of `q8_block` parameters as an f32 scale
//! (largest magnitude / 127) followed by that many int8 codes, about a quarter
//! of the size at no measured accuracy cost. Decoding validates all of it and
//! returns f32 parameters either way.
const std = @import("std");
const Allocator = std.mem.Allocator;

pub const magic = "OCRZ";
pub const version: u16 = 1;
pub const q8_version: u16 = 2;
/// Parameters sharing one scale in a Q8 file (as in llama.cpp's Q8_0).
pub const q8_block = 32;
const header_len = 4 + 2 + 2 + 4 + 8 + 8;

pub const Meta = struct {
	architecture: u16,
	classes: u32,
	steps: u64,
};

pub const Model = struct {
	meta: Meta,
	params: []f32,

	pub fn deinit(self: Model, allocator: Allocator) void {
		allocator.free(self.params);
	}
};

pub const DecodeError = Allocator.Error || error{ BadMagic, UnsupportedVersion, Truncated, Corrupt };

pub fn encode(allocator: Allocator, meta: Meta, params: []const f32) Allocator.Error![]u8 {
	const total = header_len + params.len * 4 + 4;
	const out = try allocator.alloc(u8, total);
	@memcpy(out[0..4], magic);
	std.mem.writeInt(u16, out[4..6], version, .little);
	std.mem.writeInt(u16, out[6..8], meta.architecture, .little);
	std.mem.writeInt(u32, out[8..12], meta.classes, .little);
	std.mem.writeInt(u64, out[12..20], meta.steps, .little);
	std.mem.writeInt(u64, out[20..28], params.len, .little);
	for (params, 0..) |p, i| std.mem.writeInt(u32, out[header_len + i * 4 ..][0..4], @bitCast(p), .little);
	std.mem.writeInt(u32, out[total - 4 ..][0..4], std.hash.Crc32.hash(out[0 .. total - 4]), .little);
	return out;
}

/// A version-2 file: per-block int8 quantization of finite `params` (Q8_0
/// style symmetric absmax scaling); each decoded value is within half its
/// block's step (scale) of the original.
pub fn encodeQ8(allocator: Allocator, meta: Meta, params: []const f32) Allocator.Error![]u8 {
	const blocks = (params.len + q8_block - 1) / q8_block;
	const total = header_len + blocks * 4 + params.len + 4;
	const out = try allocator.alloc(u8, total);
	@memcpy(out[0..4], magic);
	std.mem.writeInt(u16, out[4..6], q8_version, .little);
	std.mem.writeInt(u16, out[6..8], meta.architecture, .little);
	std.mem.writeInt(u32, out[8..12], meta.classes, .little);
	std.mem.writeInt(u64, out[12..20], meta.steps, .little);
	std.mem.writeInt(u64, out[20..28], params.len, .little);
	var at: usize = header_len;
	var start: usize = 0;
	while (start < params.len) : (start += q8_block) {
		const block = params[start..@min(start + q8_block, params.len)];
		var largest: f32 = 0;
		for (block) |p| largest = @max(largest, @abs(p));
		const scale = largest / 127;
		std.mem.writeInt(u32, out[at..][0..4], @bitCast(scale), .little);
		at += 4;
		for (block) |p| {
			const code: i8 = if (scale == 0) 0 else @intFromFloat(std.math.clamp(@round(p / scale), -127, 127));
			out[at] = @bitCast(code);
			at += 1;
		}
	}
	std.mem.writeInt(u32, out[total - 4 ..][0..4], std.hash.Crc32.hash(out[0 .. total - 4]), .little);
	return out;
}

pub fn decode(allocator: Allocator, bytes: []const u8) DecodeError!Model {
	if (bytes.len < 4) return error.Truncated;
	if (!std.mem.eql(u8, bytes[0..4], magic)) return error.BadMagic;
	if (bytes.len < header_len + 4) return error.Truncated;
	const file_version = std.mem.readInt(u16, bytes[4..6], .little);
	if (file_version != version and file_version != q8_version) return error.UnsupportedVersion;
	const count = std.mem.readInt(u64, bytes[20..28], .little);
	const room = bytes.len - header_len - 4;
	// Version 2 needs at least 1 byte per parameter plus 4 per block.
	if (count > (if (file_version == version) room / 4 else room)) return error.Truncated;
	const n: usize = @intCast(count);
	const body = if (file_version == version) n * 4 else (n + q8_block - 1) / q8_block * 4 + n;
	const total = header_len + body + 4;
	if (bytes.len != total) return error.Corrupt;
	const stored = std.mem.readInt(u32, bytes[total - 4 ..][0..4], .little);
	if (stored != std.hash.Crc32.hash(bytes[0 .. total - 4])) return error.Corrupt;
	const params = try allocator.alloc(f32, n);
	if (file_version == version) {
		for (params, 0..) |*p, i| p.* = @bitCast(std.mem.readInt(u32, bytes[header_len + i * 4 ..][0..4], .little));
	} else {
		var at: usize = header_len;
		var start: usize = 0;
		while (start < n) : (start += q8_block) {
			const scale: f32 = @bitCast(std.mem.readInt(u32, bytes[at..][0..4], .little));
			at += 4;
			for (params[start..@min(start + q8_block, n)]) |*p| {
				p.* = @as(f32, @floatFromInt(@as(i8, @bitCast(bytes[at])))) * scale;
				at += 1;
			}
		}
	}
	return .{
		.meta = .{
			.architecture = std.mem.readInt(u16, bytes[6..8], .little),
			.classes = std.mem.readInt(u32, bytes[8..12], .little),
			.steps = std.mem.readInt(u64, bytes[12..20], .little),
		},
		.params = params,
	};
}

// ── Tests ───────────────────────────────────────────────────────────

const testing = std.testing;

test "encode then decode round-trips metadata and parameters exactly" {
	const params = [_]f32{ 0, -1.5, 3.25, std.math.floatMin(f32), -std.math.floatMax(f32), 1e-30 };
	const meta: Meta = .{ .architecture = 1, .classes = 342, .steps = 123_456_789_012 };
	const bytes = try encode(testing.allocator, meta, &params);
	defer testing.allocator.free(bytes);
	try testing.expectEqual(@as(usize, header_len + params.len * 4 + 4), bytes.len);
	const model = try decode(testing.allocator, bytes);
	defer model.deinit(testing.allocator);
	try testing.expectEqual(meta, model.meta);
	try testing.expectEqualSlices(f32, &params, model.params);
}

test "every single-byte corruption of a valid file is rejected" {
	const params = [_]f32{ 1, 2, 3, 4, 5 };
	const bytes = try encode(testing.allocator, .{ .architecture = 1, .classes = 10, .steps = 7 }, &params);
	defer testing.allocator.free(bytes);
	const mutated = try testing.allocator.dupe(u8, bytes);
	defer testing.allocator.free(mutated);
	for (0..bytes.len) |i| for ([_]u8{ 0x01, 0x80, 0xff }) |flip| {
		@memcpy(mutated, bytes);
		mutated[i] ^= flip;
		if (decode(testing.allocator, mutated)) |model| {
			model.deinit(testing.allocator);
			return error.TestUnexpectedResult;
		} else |_| {}
	};
}

test "truncation, bad magic and future versions are reported" {
	const bytes = try encode(testing.allocator, .{ .architecture = 1, .classes = 10, .steps = 0 }, &.{1});
	defer testing.allocator.free(bytes);
	for (0..bytes.len) |n| try testing.expect(std.meta.isError(decode(testing.allocator, bytes[0..n])));
	try testing.expectError(error.BadMagic, decode(testing.allocator, "NOPE" ++ [_]u8{0} ** 40));
	const future = try testing.allocator.dupe(u8, bytes);
	defer testing.allocator.free(future);
	std.mem.writeInt(u16, future[4..6], 3, .little);
	try testing.expectError(error.UnsupportedVersion, decode(testing.allocator, future));
}

/// Parameters in the shape of a trained model: a few large weights among many
/// small ones, a zero block, and a short final block.
fn testParams(allocator: Allocator) ![]f32 {
	const params = try allocator.alloc(f32, 3 * q8_block + 7);
	var prng = std.Random.DefaultPrng.init(31);
	for (params) |*p| p.* = (prng.random().float(f32) - 0.5) * 0.2;
	params[5] = 2.75;
	params[q8_block + 3] = -4.0;
	@memset(params[2 * q8_block .. 3 * q8_block], 0);
	return params;
}

test "Q8 files keep every parameter within half a step of its block's scale" {
	const params = try testParams(testing.allocator);
	defer testing.allocator.free(params);
	const meta: Meta = .{ .architecture = 13, .classes = 342, .steps = 16_500 };
	const bytes = try encodeQ8(testing.allocator, meta, params);
	defer testing.allocator.free(bytes);
	const blocks = (params.len + q8_block - 1) / q8_block;
	try testing.expectEqual(header_len + blocks * 4 + params.len + 4, bytes.len);
	const model = try decode(testing.allocator, bytes);
	defer model.deinit(testing.allocator);
	try testing.expectEqual(meta, model.meta);
	try testing.expectEqual(params.len, model.params.len);
	var start: usize = 0;
	while (start < params.len) : (start += q8_block) {
		const block = params[start..@min(start + q8_block, params.len)];
		var largest: f32 = 0;
		for (block) |p| largest = @max(largest, @abs(p));
		const half_step = largest / 127 / 2 * 1.0001;
		for (block, model.params[start..][0..block.len]) |want, got| try testing.expect(@abs(want - got) <= half_step);
	}
	for (model.params[2 * q8_block .. 3 * q8_block]) |p| try testing.expectEqual(@as(f32, 0), p);
}

test "every single-byte corruption and every truncation of a Q8 file is rejected" {
	const params = try testParams(testing.allocator);
	defer testing.allocator.free(params);
	const bytes = try encodeQ8(testing.allocator, .{ .architecture = 1, .classes = 10, .steps = 7 }, params);
	defer testing.allocator.free(bytes);
	const mutated = try testing.allocator.dupe(u8, bytes);
	defer testing.allocator.free(mutated);
	for (0..bytes.len) |i| for ([_]u8{ 0x01, 0x80, 0xff }) |flip| {
		@memcpy(mutated, bytes);
		mutated[i] ^= flip;
		if (decode(testing.allocator, mutated)) |model| {
			model.deinit(testing.allocator);
			return error.TestUnexpectedResult;
		} else |_| {}
	};
	for (0..bytes.len) |n| try testing.expect(std.meta.isError(decode(testing.allocator, bytes[0..n])));
}
