//! Model file format: "OCRZ" magic, u16 version, u16 architecture id, u32 class
//! count, u64 training steps, u64 parameter count, little-endian f32 parameters,
//! then a CRC-32 of every preceding byte. Decoding validates all of it.
const std = @import("std");
const Allocator = std.mem.Allocator;

pub const magic = "OCRZ";
pub const version: u16 = 1;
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

pub fn decode(allocator: Allocator, bytes: []const u8) DecodeError!Model {
	if (bytes.len < 4) return error.Truncated;
	if (!std.mem.eql(u8, bytes[0..4], magic)) return error.BadMagic;
	if (bytes.len < header_len + 4) return error.Truncated;
	if (std.mem.readInt(u16, bytes[4..6], .little) != version) return error.UnsupportedVersion;
	const count = std.mem.readInt(u64, bytes[20..28], .little);
	if (count > (bytes.len - header_len - 4) / 4) return error.Truncated;
	const total = header_len + @as(usize, @intCast(count)) * 4 + 4;
	if (bytes.len != total) return error.Corrupt;
	const stored = std.mem.readInt(u32, bytes[total - 4 ..][0..4], .little);
	if (stored != std.hash.Crc32.hash(bytes[0 .. total - 4])) return error.Corrupt;
	const params = try allocator.alloc(f32, @intCast(count));
	for (params, 0..) |*p, i| p.* = @bitCast(std.mem.readInt(u32, bytes[header_len + i * 4 ..][0..4], .little));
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
	std.mem.writeInt(u16, future[4..6], 2, .little);
	try testing.expectError(error.UnsupportedVersion, decode(testing.allocator, future));
}
