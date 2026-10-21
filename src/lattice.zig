//! Handoff from the glyph recognizer to the word layer: a pruned CTC
//! character lattice. Each frame keeps the classes whose log posterior is
//! within `beam` nats of the frame's best (blank included on the same terms);
//! consecutive frames that keep only the same single class merge into one slot
//! whose score is their sum, which leaves every path's score unchanged. Paths
//! pick one class per slot and collapse like CTC, so readings of different
//! lengths ("m" or "r","n") coexist over the same frames. Pure: no I/O.
const std = @import("std");
const Allocator = std.mem.Allocator;

/// One alternative in a lattice slot: a class (0 = blank) and its log score.
pub const Entry = struct { class: u32, log_prob: f32 };

/// A pruned CTC lattice: time-ordered slots, each a set of alternative classes
/// (ascending class order, at most one entry per class). Slot i holds
/// entries[ends[i-1]..ends[i]]. A path picks one entry per slot and collapses
/// like CTC (repeats merge, blanks vanish), so readings of different lengths
/// ("m" or "rn") share slots. One slot may stand for several frames of a single
/// certain class.
pub const Slots = struct {
	entries: []const Entry,
	ends: []const u32,

	pub fn count(self: Slots) usize {
		return self.ends.len;
	}

	pub fn slot(self: Slots, i: usize) []const Entry {
		const start = if (i == 0) 0 else self.ends[i - 1];
		return self.entries[start..self.ends[i]];
	}
};

/// Score quantization of the byte encoding: steps of 1/quant nats.
pub const quant: f32 = 16;

/// Class id no lattice entry may carry (marks characters outside the charset).
pub const unmatched = std.math.maxInt(u32);

/// An owned lattice; `slots()` views it for the word layer (beam.zig).
pub const Lattice = struct {
	entries: []Entry,
	ends: []u32,

	pub fn deinit(self: Lattice, allocator: Allocator) void {
		allocator.free(self.entries);
		allocator.free(self.ends);
	}

	pub fn slots(self: Lattice) Slots {
		return .{ .entries = self.entries, .ends = self.ends };
	}

	/// Rounds every score to the byte encoding's 1/quant-nat steps in place,
	/// so the lattice equals decode(encode(lattice)) without making the bytes.
	pub fn quantize(self: Lattice) void {
		for (self.entries) |*e| e.log_prob = dequantized(quantized(e.log_prob));
	}
};

fn quantized(log_prob: f32) u64 {
	return @intFromFloat(@round(@max(-log_prob, 0) * quant));
}

fn dequantized(q: u64) f32 {
	return -@as(f32, @floatFromInt(q)) / quant;
}

/// Builds the lattice from frames x classes logits: per frame, log-softmax and
/// keep classes within `beam` nats of the best; with `merge`, runs of frames
/// keeping one identical class become one slot.
pub fn build(allocator: Allocator, logits: []const f32, frames: usize, classes: usize, beam: f32, merge: bool) Allocator.Error!Lattice {
	var entries: std.ArrayList(Entry) = .empty;
	errdefer entries.deinit(allocator);
	var ends: std.ArrayList(u32) = .empty;
	errdefer ends.deinit(allocator);
	for (0..frames) |t| {
		const row = logits[t * classes ..][0..classes];
		var max: f64 = -std.math.inf(f64);
		for (row) |v| max = @max(max, v);
		var sum: f64 = 0;
		for (row) |v| sum += @exp(@as(f64, v) - max);
		const log_sum = @log(sum);
		// The best class has log probability -log_sum; keep within `beam` of it.
		const start = entries.items.len;
		for (row, 0..) |v, c| {
			if (@as(f64, v) - max < -@as(f64, beam)) continue;
			try entries.append(allocator, .{ .class = @intCast(c), .log_prob = @floatCast(@as(f64, v) - max - log_sum) });
		}
		const single = entries.items.len - start == 1;
		if (merge and single and ends.items.len > 0) {
			const prev_start = if (ends.items.len == 1) 0 else ends.items[ends.items.len - 2];
			const prev_end = ends.items[ends.items.len - 1];
			if (prev_end - prev_start == 1 and entries.items[prev_start].class == entries.items[start].class) {
				entries.items[prev_start].log_prob += entries.items[start].log_prob;
				entries.shrinkRetainingCapacity(start);
				continue;
			}
		}
		try ends.append(allocator, @intCast(entries.items.len));
	}
	const owned_entries = try entries.toOwnedSlice(allocator);
	errdefer allocator.free(owned_entries);
	return .{ .entries = owned_entries, .ends = try ends.toOwnedSlice(allocator) };
}

/// Most probable single path (best entry per slot, first on ties), collapsed.
pub fn bestPath(allocator: Allocator, slots: Slots) Allocator.Error![]u32 {
	var out: std.ArrayList(u32) = .empty;
	errdefer out.deinit(allocator);
	var previous: u32 = unmatched;
	for (0..slots.count()) |s| {
		const slot = slots.slot(s);
		var best = slot[0];
		for (slot[1..]) |e| if (e.log_prob > best.log_prob) {
			best = e;
		};
		if (best.class != 0 and best.class != previous) try out.append(allocator, best.class);
		previous = best.class;
	}
	return out.toOwnedSlice(allocator);
}

fn putVarint(allocator: Allocator, out: *std.ArrayList(u8), value: u64) Allocator.Error!void {
	var v = value;
	while (v >= 0x80) : (v >>= 7) try out.append(allocator, @as(u8, @truncate(v)) | 0x80);
	try out.append(allocator, @intCast(v));
}

fn getVarint(bytes: []const u8, pos: *usize) error{Malformed}!u64 {
	var value: u64 = 0;
	var shift: u6 = 0;
	while (pos.* < bytes.len) {
		const byte = bytes[pos.*];
		pos.* += 1;
		value |= @as(u64, byte & 0x7F) << shift;
		if (byte < 0x80) return value;
		if (shift >= 56) return error.Malformed;
		shift += 7;
	}
	return error.Malformed;
}

/// Compact bytes: LEB128 slot count; per slot LEB128 entry count, then per
/// entry LEB128 class and LEB128 round(-log_prob * quant).
pub fn encode(allocator: Allocator, slots: Slots) Allocator.Error![]u8 {
	var out: std.ArrayList(u8) = .empty;
	errdefer out.deinit(allocator);
	try putVarint(allocator, &out, slots.count());
	for (0..slots.count()) |s| {
		const slot = slots.slot(s);
		try putVarint(allocator, &out, slot.len);
		for (slot) |e| {
			try putVarint(allocator, &out, e.class);
			try putVarint(allocator, &out, quantized(e.log_prob));
		}
	}
	return out.toOwnedSlice(allocator);
}

pub const DecodeError = Allocator.Error || error{Malformed};

pub fn decode(allocator: Allocator, bytes: []const u8) DecodeError!Lattice {
	var pos: usize = 0;
	const count = try getVarint(bytes, &pos);
	if (count > bytes.len) return error.Malformed;
	var entries: std.ArrayList(Entry) = .empty;
	errdefer entries.deinit(allocator);
	const ends = try allocator.alloc(u32, @intCast(count));
	errdefer allocator.free(ends);
	for (ends) |*end| {
		const n = try getVarint(bytes, &pos);
		if (n > bytes.len) return error.Malformed;
		for (0..@intCast(n)) |_| {
			const class = try getVarint(bytes, &pos);
			const q = try getVarint(bytes, &pos);
			if (class >= unmatched) return error.Malformed;
			try entries.append(allocator, .{ .class = @intCast(class), .log_prob = dequantized(q) });
		}
		end.* = @intCast(entries.items.len);
	}
	if (pos != bytes.len) return error.Malformed;
	return .{ .entries = try entries.toOwnedSlice(allocator), .ends = ends };
}

// ── Tests ───────────────────────────────────────────────────────────

const testing = std.testing;
const ctc = @import("nn/ctc.zig");
const beam_search = @import("beam.zig");

fn randomLogits(random: std.Random, out: []f32, classes: usize) void {
	for (out, 0..) |*v, k| {
		v.* = random.floatNorm(f32) * 2;
		if (k % classes == random.uintLessThan(usize, classes)) v.* += 6;
	}
}

test "the lattice's best path is greedy decoding at every beam, merged or not" {
	const classes = 5;
	const frames = 30;
	var prng = std.Random.DefaultPrng.init(11);
	var logits: [frames * classes]f32 = undefined;
	for (0..100) |_| {
		randomLogits(prng.random(), &logits, classes);
		const greedy = try ctc.greedyDecode(testing.allocator, f32, &logits, frames, classes);
		defer testing.allocator.free(greedy);
		for ([_]f32{ 0, 1, 3, std.math.inf(f32) }) |beam| for ([_]bool{ false, true }) |merge| {
			const lattice = try build(testing.allocator, &logits, frames, classes, beam, merge);
			defer lattice.deinit(testing.allocator);
			const best = try bestPath(testing.allocator, lattice.slots());
			defer testing.allocator.free(best);
			try testing.expectEqualSlices(u32, greedy, best);
		};
	}
}

test "beam zero keeps one class per frame and an infinite beam keeps all" {
	const classes = 4;
	const frames = 6;
	var prng = std.Random.DefaultPrng.init(3);
	var logits: [frames * classes]f32 = undefined;
	randomLogits(prng.random(), &logits, classes);
	const narrow = try build(testing.allocator, &logits, frames, classes, 0, false);
	defer narrow.deinit(testing.allocator);
	try testing.expectEqual(frames, narrow.entries.len);
	const wide = try build(testing.allocator, &logits, frames, classes, std.math.inf(f32), false);
	defer wide.deinit(testing.allocator);
	try testing.expectEqual(frames * classes, wide.entries.len);
	try testing.expectEqual(frames, wide.slots().count());
}

test "merging single-class runs changes no decoding" {
	const classes = 6;
	const frames = 40;
	var prng = std.Random.DefaultPrng.init(5);
	var logits: [frames * classes]f32 = undefined;
	var merged_any = false;
	const none: ?*const @import("lm_file.zig").Model = null;
	for (0..40) |_| {
		randomLogits(prng.random(), &logits, classes);
		const plain = try build(testing.allocator, &logits, frames, classes, 2, false);
		defer plain.deinit(testing.allocator);
		const merged = try build(testing.allocator, &logits, frames, classes, 2, true);
		defer merged.deinit(testing.allocator);
		if (merged.ends.len < plain.ends.len) merged_any = true;
		const options: beam_search.BeamOptions = .{ .width = 8, .lm_weight = 0, .insertion_bonus = 0.3 };
		const a = try beam_search.latticeSearch(testing.allocator, plain.slots(), classes, none, none, options);
		defer testing.allocator.free(a);
		const b = try beam_search.latticeSearch(testing.allocator, merged.slots(), classes, none, none, options);
		defer testing.allocator.free(b);
		try testing.expectEqualSlices(u32, a, b);
	}
	try testing.expect(merged_any);
}

test "encoding round-trips: bytes exactly, scores within half a step" {
	const classes = 300; // classes above 127 need two LEB128 bytes
	const frames = 20;
	var prng = std.Random.DefaultPrng.init(9);
	const logits = try testing.allocator.alloc(f32, frames * classes);
	defer testing.allocator.free(logits);
	randomLogits(prng.random(), logits, classes);
	const lattice = try build(testing.allocator, logits, frames, classes, 4, true);
	defer lattice.deinit(testing.allocator);
	try testing.expect(lattice.entries.len > frames);
	const bytes = try encode(testing.allocator, lattice.slots());
	defer testing.allocator.free(bytes);
	const back = try decode(testing.allocator, bytes);
	defer back.deinit(testing.allocator);
	try testing.expectEqualSlices(u32, lattice.ends, back.ends);
	for (lattice.entries, back.entries) |a, b| {
		try testing.expectEqual(a.class, b.class);
		try testing.expectApproxEqAbs(a.log_prob, b.log_prob, 0.5 / quant + 1e-6);
	}
	const again = try encode(testing.allocator, back.slots());
	defer testing.allocator.free(again);
	try testing.expectEqualSlices(u8, bytes, again);
	try testing.expectError(error.Malformed, decode(testing.allocator, bytes[0 .. bytes.len - 1]));
}

test "quantizing in place equals an encode and decode round trip, bit for bit" {
	const classes = 40;
	const frames = 60;
	var prng = std.Random.DefaultPrng.init(13);
	var logits: [frames * classes]f32 = undefined;
	for (0..20) |_| {
		randomLogits(prng.random(), &logits, classes);
		const lattice = try build(testing.allocator, &logits, frames, classes, 5, true);
		defer lattice.deinit(testing.allocator);
		const bytes = try encode(testing.allocator, lattice.slots());
		defer testing.allocator.free(bytes);
		const back = try decode(testing.allocator, bytes);
		defer back.deinit(testing.allocator);
		lattice.quantize();
		try testing.expectEqualSlices(u32, back.ends, lattice.ends);
		for (back.entries, lattice.entries) |a, b| {
			try testing.expectEqual(a.class, b.class);
			try testing.expectEqual(@as(u32, @bitCast(a.log_prob)), @as(u32, @bitCast(b.log_prob)));
		}
	}
}
