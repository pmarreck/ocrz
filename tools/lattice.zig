//! Experimental handoff format from the glyph recognizer to a word layer: a
//! pruned CTC character lattice (lm.Slots). Each frame keeps the classes whose
//! log posterior is within `beam` nats of the frame's best (blank included on
//! the same terms); consecutive frames that keep only the same single class
//! merge into one slot whose score is their sum, which leaves every path's
//! score unchanged. Paths pick one class per slot and collapse like CTC, so
//! readings of different lengths ("m" or "r","n") coexist over the same frames.
const std = @import("std");
const Allocator = std.mem.Allocator;
const lm = @import("lm");
const Entry = lm.Entry;

/// Score quantization of the byte encoding: steps of 1/quant nats.
pub const quant: f32 = 16;

/// An owned lattice; `slots()` views it for lm.beamSearchLattice.
pub const Lattice = struct {
	entries: []Entry,
	ends: []u32,

	pub fn deinit(self: Lattice, allocator: Allocator) void {
		allocator.free(self.entries);
		allocator.free(self.ends);
	}

	pub fn slots(self: Lattice) lm.Slots {
		return .{ .entries = self.entries, .ends = self.ends };
	}
};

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
pub fn bestPath(allocator: Allocator, slots: lm.Slots) Allocator.Error![]u32 {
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
pub fn encode(allocator: Allocator, slots: lm.Slots) Allocator.Error![]u8 {
	var out: std.ArrayList(u8) = .empty;
	errdefer out.deinit(allocator);
	try putVarint(allocator, &out, slots.count());
	for (0..slots.count()) |s| {
		const slot = slots.slot(s);
		try putVarint(allocator, &out, slot.len);
		for (slot) |e| {
			try putVarint(allocator, &out, e.class);
			try putVarint(allocator, &out, @intFromFloat(@round(@max(-e.log_prob, 0) * quant)));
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
			try entries.append(allocator, .{ .class = @intCast(class), .log_prob = -@as(f32, @floatFromInt(q)) / quant });
		}
		end.* = @intCast(entries.items.len);
	}
	if (pos != bytes.len) return error.Malformed;
	return .{ .entries = try entries.toOwnedSlice(allocator), .ends = ends };
}

/// Reference class that no lattice entry matches (a character outside the charset).
pub const unmatched = std.math.maxInt(u32);

/// Oracle: fewest character edits (Levenshtein) between `reference` (class ids)
/// and any reading of the lattice. Dynamic programming over (slot, entry chosen
/// at the slot, reference prefix), with the CTC collapse rule on emissions.
pub fn oracleEdits(allocator: Allocator, slots: lm.Slots, reference: []const u32) Allocator.Error!usize {
	const width = reference.len + 1;
	// Rows of `width` costs, one per entry of the previous slot (or one start row).
	var previous: std.ArrayList(usize) = .empty;
	defer previous.deinit(allocator);
	var previous_classes: std.ArrayList(u32) = .empty;
	defer previous_classes.deinit(allocator);
	try previous.resize(allocator, width);
	for (previous.items, 0..) |*d, j| d.* = j; // delete reference characters
	try previous_classes.append(allocator, unmatched);
	var current: std.ArrayList(usize) = .empty;
	defer current.deinit(allocator);
	const best_other = try allocator.alloc(usize, width);
	defer allocator.free(best_other);
	const infinity = std.math.maxInt(usize) / 2;
	for (0..slots.count()) |s| {
		const slot = slots.slot(s);
		try current.resize(allocator, slot.len * width);
		for (slot, 0..) |e, k| {
			const row = current.items[k * width ..][0..width];
			// best_other: cheapest previous state whose class differs from e
			// (so e emits); same: the state with e's class (e collapses into it).
			@memset(best_other, infinity);
			@memset(row, infinity);
			for (previous_classes.items, 0..) |pc, r| {
				const prow = previous.items[r * width ..][0..width];
				const collapses = e.class == 0 or pc == e.class;
				for (0..width) |j| {
					if (collapses) row[j] = @min(row[j], prow[j]) else best_other[j] = @min(best_other[j], prow[j]);
				}
			}
			if (e.class != 0) for (0..width) |j| {
				var cost = best_other[j] + 1; // insert e.class
				if (j > 0) cost = @min(cost, best_other[j - 1] + @intFromBool(reference[j - 1] != e.class));
				row[j] = @min(row[j], cost);
			};
			for (1..width) |j| row[j] = @min(row[j], row[j - 1] + 1); // deletions
		}
		std.mem.swap(std.ArrayList(usize), &previous, &current);
		previous_classes.clearRetainingCapacity();
		for (slot) |e| try previous_classes.append(allocator, e.class);
	}
	var best: usize = infinity;
	for (0..previous_classes.items.len) |r| best = @min(best, previous.items[r * width + reference.len]);
	return best;
}

// ── Tests ───────────────────────────────────────────────────────────

const testing = std.testing;
const ocrz = @import("ocrz");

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
		const greedy = try ocrz.ctc.greedyDecode(testing.allocator, f32, &logits, frames, classes);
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
	for (0..40) |_| {
		randomLogits(prng.random(), &logits, classes);
		const plain = try build(testing.allocator, &logits, frames, classes, 2, false);
		defer plain.deinit(testing.allocator);
		const merged = try build(testing.allocator, &logits, frames, classes, 2, true);
		defer merged.deinit(testing.allocator);
		if (merged.ends.len < plain.ends.len) merged_any = true;
		const options: lm.BeamOptions = .{ .width = 8, .lm_weight = 0, .insertion_bonus = 0.3 };
		const a = try lm.beamSearchLattice(testing.allocator, plain.slots(), classes, null, null, options);
		defer testing.allocator.free(a);
		const b = try lm.beamSearchLattice(testing.allocator, merged.slots(), classes, null, null, options);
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

test "the oracle finds readings of different lengths over the same frames" {
	// Classes: 1 m, 2 r, 3 n, 4 x. Slot 0: m or r; slot 1: blank or n.
	const entries = [_]Entry{ .{ .class = 1, .log_prob = -0.1 }, .{ .class = 2, .log_prob = -2 }, .{ .class = 0, .log_prob = -0.2 }, .{ .class = 3, .log_prob = -1 } };
	const ends = [_]u32{ 2, 4 };
	const slots: lm.Slots = .{ .entries = &entries, .ends = &ends };
	const cases = [_]struct { ref: []const u32, edits: usize }{
		.{ .ref = &.{1}, .edits = 0 },
		.{ .ref = &.{ 2, 3 }, .edits = 0 },
		.{ .ref = &.{ 1, 3 }, .edits = 0 },
		.{ .ref = &.{4}, .edits = 1 },
		.{ .ref = &.{ 1, 1 }, .edits = 1 },
		.{ .ref = &.{}, .edits = 1 },
		.{ .ref = &.{ unmatched, 3, 4 }, .edits = 2 },
	};
	for (cases) |case| try testing.expectEqual(case.edits, try oracleEdits(testing.allocator, slots, case.ref));
}

fn levenshtein(a: []const u32, b: []const u32) usize {
	var row: [64]usize = undefined;
	for (0..b.len + 1) |j| row[j] = j;
	for (a, 1..) |x, i| {
		var diag = row[0];
		row[0] = i;
		for (b, 1..) |y, j| {
			const up = row[j];
			row[j] = @min(@min(row[j] + 1, row[j - 1] + 1), diag + @intFromBool(x != y));
			diag = up;
		}
	}
	return row[b.len];
}

test "the oracle equals a brute-force minimum over every path" {
	const classes = 4;
	var prng = std.Random.DefaultPrng.init(13);
	const random = prng.random();
	var entries: [32]Entry = undefined;
	var ends: [8]u32 = undefined;
	for (0..300) |_| {
		// A random lattice of up to 6 slots with 1-3 distinct classes each.
		const n_slots = 1 + random.uintLessThan(usize, 6);
		var n: u32 = 0;
		for (0..n_slots) |s| {
			for (0..classes) |c| if (random.uintLessThan(u8, 3) == 0 or c == s % classes) {
				entries[n] = .{ .class = @intCast(c), .log_prob = 0 };
				n += 1;
			};
			ends[s] = n;
		}
		const slots: lm.Slots = .{ .entries = entries[0..n], .ends = ends[0..n_slots] };
		var reference: [5]u32 = undefined;
		const ref_len = random.uintLessThan(usize, 6);
		for (reference[0..ref_len]) |*r| r.* = 1 + random.uintLessThan(u32, classes - 1);
		// Enumerate every choice of one entry per slot.
		var best: usize = std.math.maxInt(usize);
		var choice = [_]usize{0} ** 8;
		while (true) {
			var labels: [8]u32 = undefined;
			var len: usize = 0;
			var previous: u32 = unmatched;
			for (0..n_slots) |s| {
				const class = slots.slot(s)[choice[s]].class;
				if (class != 0 and class != previous) {
					labels[len] = class;
					len += 1;
				}
				previous = class;
			}
			best = @min(best, levenshtein(labels[0..len], reference[0..ref_len]));
			var s: usize = 0;
			while (s < n_slots) : (s += 1) {
				choice[s] += 1;
				if (choice[s] < slots.slot(s).len) break;
				choice[s] = 0;
			}
			if (s == n_slots) break;
		}
		try testing.expectEqual(best, try oracleEdits(testing.allocator, slots, reference[0..ref_len]));
	}
}
