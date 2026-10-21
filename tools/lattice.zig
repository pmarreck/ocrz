
//! Evaluation side of the lattice handoff: the lattice itself (build, best
//! path, byte encoding) is the core's src/lattice.zig, re-exported here; this
//! file adds the oracles that score the best reading a lattice contains
//! against a reference.
const std = @import("std");
const Allocator = std.mem.Allocator;
const lm = @import("lm");
const core = @import("ocrz").lattice;
const Entry = core.Entry;

pub const quant = core.quant;
pub const Lattice = core.Lattice;
pub const build = core.build;
pub const bestPath = core.bestPath;
pub const encode = core.encode;
pub const decode = core.decode;
pub const DecodeError = core.DecodeError;
/// Reference class that no lattice entry matches (a character outside the charset).
pub const unmatched = core.unmatched;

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

/// The oracle's reading itself: a fewest-edit reading of the lattice, ties
/// broken toward the most probable single path (sum of its entries' scores).
/// Same dynamic program as oracleEdits over (entry, reference prefix) cells,
/// ranked by (edits, -score), with back-pointers to recover one entry per slot.
pub fn oraclePath(allocator: Allocator, slots: lm.Slots, reference: []const u32) Allocator.Error![]u32 {
	const width = reference.len + 1;
	const none = std.math.maxInt(u32);
	const Cell = struct {
		cost: usize,
		score: f64,
		/// Entry index the cell came from (itself for a deleted reference
		/// character, none for the start), and its reference prefix.
		from: u32,
		from_j: u32,
		fn offer(cell: *@This(), cost: usize, score: f64, from: u32, from_j: usize) void {
			if (cost < cell.cost or (cost == cell.cost and score > cell.score)) cell.* = .{ .cost = cost, .score = score, .from = from, .from_j = @intCast(from_j) };
		}
	};
	const infinity = std.math.maxInt(usize) / 2;
	const cells = try allocator.alloc(Cell, slots.entries.len * width);
	defer allocator.free(cells);
	const start = try allocator.alloc(Cell, width);
	defer allocator.free(start);
	for (start, 0..) |*c, j| c.* = .{ .cost = j, .score = 0, .from = none, .from_j = 0 };
	for (0..slots.count()) |s| {
		const base: u32 = if (s == 0) 0 else slots.ends[s - 1];
		for (slots.slot(s), 0..) |e, k| {
			const idx = base + @as(u32, @intCast(k));
			const row = cells[idx * width ..][0..width];
			@memset(row, .{ .cost = infinity, .score = -std.math.inf(f64), .from = none, .from_j = 0 });
			const prev_base: u32 = if (s <= 1) 0 else slots.ends[s - 2];
			const prev_count: usize = if (s == 0) 1 else slots.slot(s - 1).len;
			for (0..prev_count) |r| {
				const p: u32 = if (s == 0) none else prev_base + @as(u32, @intCast(r));
				const prow = if (s == 0) start else cells[p * width ..][0..width];
				const pc = if (s == 0) unmatched else slots.entries[p].class;
				const collapses = e.class == 0 or pc == e.class;
				for (0..width) |j| {
					if (prow[j].cost >= infinity) continue;
					const sc = prow[j].score + e.log_prob;
					if (collapses) {
						row[j].offer(prow[j].cost, sc, p, j);
					} else {
						row[j].offer(prow[j].cost + 1, sc, p, j); // insert e.class
						if (j < reference.len) row[j + 1].offer(prow[j].cost + @intFromBool(reference[j] != e.class), sc, p, j);
					}
				}
			}
			for (1..width) |j| row[j].offer(row[j - 1].cost + 1, row[j - 1].score, idx, j - 1); // deletions
		}
	}
	// Best final cell, then walk back one entry per slot.
	const last_base: u32 = if (slots.count() <= 1) 0 else slots.ends[slots.count() - 2];
	var idx: u32 = none;
	var best: Cell = .{ .cost = infinity, .score = -std.math.inf(f64), .from = none, .from_j = 0 };
	if (slots.count() > 0) for (0..slots.slot(slots.count() - 1).len) |k| {
		const i = last_base + @as(u32, @intCast(k));
		const c = cells[i * width + reference.len];
		if (c.cost < best.cost or (c.cost == best.cost and c.score > best.score)) {
			best = c;
			idx = i;
		}
	};
	const chosen = try allocator.alloc(u32, slots.count());
	defer allocator.free(chosen);
	var s = slots.count();
	var j: usize = reference.len;
	while (idx != none) {
		const c = cells[idx * width + j];
		if (c.from == idx) {
			j = c.from_j;
			continue;
		}
		s -= 1;
		chosen[s] = idx;
		idx = c.from;
		j = c.from_j;
	}
	std.debug.assert(s == 0);
	var out: std.ArrayList(u32) = .empty;
	errdefer out.deinit(allocator);
	var previous: u32 = unmatched;
	for (chosen) |i| {
		const class = slots.entries[i].class;
		if (class != 0 and class != previous) try out.append(allocator, class);
		previous = class;
	}
	return out.toOwnedSlice(allocator);
}

// ── Tests ───────────────────────────────────────────────────────────

const testing = std.testing;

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

test "the oracle path is a fewest-edit reading, and the most probable single path among them" {
	const classes = 4;
	var prng = std.Random.DefaultPrng.init(17);
	const random = prng.random();
	var entries: [32]Entry = undefined;
	var ends: [8]u32 = undefined;
	for (0..300) |_| {
		const n_slots = 1 + random.uintLessThan(usize, 6);
		var n: u32 = 0;
		for (0..n_slots) |s| {
			for (0..classes) |c| if (random.uintLessThan(u8, 3) == 0 or c == s % classes) {
				entries[n] = .{ .class = @intCast(c), .log_prob = -random.float(f32) * 3 };
				n += 1;
			};
			ends[s] = n;
		}
		const slots: lm.Slots = .{ .entries = entries[0..n], .ends = ends[0..n_slots] };
		var reference: [5]u32 = undefined;
		const ref_len = random.uintLessThan(usize, 6);
		for (reference[0..ref_len]) |*r| r.* = if (random.uintLessThan(u8, 8) == 0) unmatched else 1 + random.uintLessThan(u32, classes - 1);
		const path = try oraclePath(testing.allocator, slots, reference[0..ref_len]);
		defer testing.allocator.free(path);
		// Brute force: fewest edits, then best single-path score; and the best
		// single-path score of the oracle's own reading.
		var best_edits: usize = std.math.maxInt(usize);
		var best_score: f64 = -std.math.inf(f64);
		var path_score: f64 = -std.math.inf(f64);
		var choice = [_]usize{0} ** 8;
		while (true) {
			var labels: [8]u32 = undefined;
			var len: usize = 0;
			var previous: u32 = unmatched;
			var score: f64 = 0;
			for (0..n_slots) |s| {
				const e = slots.slot(s)[choice[s]];
				score += e.log_prob;
				if (e.class != 0 and e.class != previous) {
					labels[len] = e.class;
					len += 1;
				}
				previous = e.class;
			}
			const edits = levenshtein(labels[0..len], reference[0..ref_len]);
			if (edits < best_edits or (edits == best_edits and score > best_score)) {
				best_edits = edits;
				best_score = score;
			}
			if (std.mem.eql(u32, labels[0..len], path)) path_score = @max(path_score, score);
			var s: usize = 0;
			while (s < n_slots) : (s += 1) {
				choice[s] += 1;
				if (choice[s] < slots.slot(s).len) break;
				choice[s] = 0;
			}
			if (s == n_slots) break;
		}
		try testing.expectEqual(best_edits, levenshtein(path, reference[0..ref_len]));
		try testing.expectEqual(best_edits, try oracleEdits(testing.allocator, slots, reference[0..ref_len]));
		try testing.expectApproxEqAbs(best_score, path_score, 1e-5);
	}
}
