//! Paired significance test for two decoders (or engines) scored on the same
//! lines. Corpus CER is sum(edits) / sum(reference characters); the test
//! reports the difference B - A with a paired-bootstrap confidence interval
//! and a paired sign-flip (permutation) p-value. Pure: no I/O, the caller
//! injects the random source.
const std = @import("std");

/// One line scored by both systems: reference length and each system's edits.
pub const Pair = struct { ref: u64, a: u64, b: u64 };

pub const Options = struct {
	resamples: usize = 10_000,
	/// Two-sided coverage of the confidence interval.
	confidence: f64 = 0.95,
};

pub const Result = struct {
	lines: usize,
	/// Lines where the two systems' edit counts differ.
	differing: usize,
	ref_chars: u64,
	cer_a: f64,
	cer_b: f64,
	/// cer_b - cer_a on the given lines.
	delta: f64,
	/// Percentile bootstrap interval for delta.
	low: f64,
	high: f64,
	/// Two-sided sign-flip p-value for "no difference".
	p: f64,
};

/// Corpus CER difference B - A over the given lines.
pub fn corpusDelta(pairs: []const Pair) f64 {
	var t: Totals = .{};
	for (pairs) |p| t.add(p);
	return t.delta();
}

const Totals = struct {
	ref: u64 = 0,
	a: u64 = 0,
	b: u64 = 0,

	fn add(self: *Totals, p: Pair) void {
		self.ref += p.ref;
		self.a += p.a;
		self.b += p.b;
	}

	fn delta(self: Totals) f64 {
		if (self.ref == 0) return 0;
		return (@as(f64, @floatFromInt(self.b)) - @as(f64, @floatFromInt(self.a))) / @as(f64, @floatFromInt(self.ref));
	}
};

/// Paired bootstrap over lines: resample lines with replacement, recompute
/// both corpus CERs (numerator and denominator), keep B - A; returns the sorted
/// differences (caller frees).
pub fn bootstrapDeltas(allocator: std.mem.Allocator, pairs: []const Pair, resamples: usize, random: std.Random) ![]f64 {
	const out = try allocator.alloc(f64, resamples);
	for (out) |*d| {
		var t: Totals = .{};
		for (0..pairs.len) |_| t.add(pairs[random.uintLessThan(usize, pairs.len)]);
		d.* = t.delta();
	}
	std.mem.sort(f64, out, {}, std.sort.asc(f64));
	return out;
}

/// Percentile interval of sorted values at the given two-sided coverage:
/// the order statistics at floor(tail * n) and ceil((1 - tail) * n) - 1.
pub fn percentileInterval(sorted: []const f64, confidence: f64) struct { low: f64, high: f64 } {
	const n: f64 = @floatFromInt(sorted.len);
	const tail = (1 - confidence) / 2;
	const lo: usize = @intFromFloat(@floor(tail * n));
	const hi: usize = @intFromFloat(@max(@ceil((1 - tail) * n) - 1, 0));
	return .{ .low = sorted[@min(lo, sorted.len - 1)], .high = sorted[@min(hi, sorted.len - 1)] };
}

/// Two-sided paired sign-flip (permutation) test of "A and B are exchangeable
/// on every line": under that null each line's difference d = b - a is equally
/// likely to have either sign, so flip signs at random and count sums at least
/// as far from zero as the observed one. Integer sums make ties exact; the
/// estimate (1 + hits) / (1 + R) never reports p = 0. The pooled reference
/// length is the same under every relabeling, so this tests the CER difference.
pub fn signFlipP(pairs: []const Pair, resamples: usize, random: std.Random) f64 {
	var observed: i64 = 0;
	for (pairs) |p| observed += diff(p);
	if (observed == 0) return 1;
	var hits: usize = 0;
	for (0..resamples) |_| {
		var s: i64 = 0;
		for (pairs) |p| {
			const d = diff(p);
			if (d == 0) continue;
			s += if (random.boolean()) d else -d;
		}
		if (@abs(s) >= @abs(observed)) hits += 1;
	}
	return @as(f64, @floatFromInt(hits + 1)) / @as(f64, @floatFromInt(resamples + 1));
}

fn diff(p: Pair) i64 {
	return @as(i64, @intCast(p.b)) - @as(i64, @intCast(p.a));
}

/// Full comparison: CERs, difference, bootstrap interval and sign-flip p.
pub fn compare(allocator: std.mem.Allocator, pairs: []const Pair, options: Options, random: std.Random) !Result {
	if (pairs.len == 0 or options.resamples == 0) return error.NoLines;
	var t: Totals = .{};
	var differing: usize = 0;
	for (pairs) |p| {
		t.add(p);
		differing += @intFromBool(p.a != p.b);
	}
	if (t.ref == 0) return error.NoReferenceCharacters;
	const deltas = try bootstrapDeltas(allocator, pairs, options.resamples, random);
	defer allocator.free(deltas);
	const ci = percentileInterval(deltas, options.confidence);
	const ref: f64 = @floatFromInt(t.ref);
	return .{
		.lines = pairs.len,
		.differing = differing,
		.ref_chars = t.ref,
		.cer_a = @as(f64, @floatFromInt(t.a)) / ref,
		.cer_b = @as(f64, @floatFromInt(t.b)) / ref,
		.delta = t.delta(),
		.low = ci.low,
		.high = ci.high,
		.p = signFlipP(pairs, options.resamples, random),
	};
}

/// One system's score on one line, as written by `ocrz-lm-eval --lines-out`.
pub const LineCount = struct { line: []const u8, ref: u64, edits: u64 };

pub const header = "line\tref_chars\tedits\n";

/// Per-line counts as TSV (header, then one row per line, sorted by line id so
/// files from different runs diff cleanly). Line ids must not contain tabs or
/// newlines.
pub fn formatLineCounts(allocator: std.mem.Allocator, counts: []LineCount) ![]u8 {
	const ById = struct {
		fn less(_: void, x: LineCount, y: LineCount) bool {
			return std.mem.lessThan(u8, x.line, y.line);
		}
	};
	std.mem.sort(LineCount, counts, {}, ById.less);
	var out: std.ArrayList(u8) = .empty;
	errdefer out.deinit(allocator);
	try out.appendSlice(allocator, header);
	for (counts) |c| try out.print(allocator, "{s}\t{d}\t{d}\n", .{ c.line, c.ref, c.edits });
	return out.toOwnedSlice(allocator);
}

/// Parses `formatLineCounts` output (header required). Line ids borrow `bytes`.
pub fn parseLineCounts(allocator: std.mem.Allocator, bytes: []const u8) ![]LineCount {
	if (!std.mem.startsWith(u8, bytes, header)) return error.BadHeader;
	var out: std.ArrayList(LineCount) = .empty;
	errdefer out.deinit(allocator);
	var rows = std.mem.splitScalar(u8, bytes[header.len..], '\n');
	while (rows.next()) |row| {
		if (row.len == 0) continue;
		var fields = std.mem.splitScalar(u8, row, '\t');
		const line = fields.next() orelse return error.BadRow;
		const ref = fields.next() orelse return error.BadRow;
		const edits = fields.next() orelse return error.BadRow;
		if (fields.next() != null or line.len == 0) return error.BadRow;
		try out.append(allocator, .{
			.line = line,
			.ref = std.fmt.parseInt(u64, ref, 10) catch return error.BadRow,
			.edits = std.fmt.parseInt(u64, edits, 10) catch return error.BadRow,
		});
	}
	return out.toOwnedSlice(allocator);
}

/// Pairs two systems' counts by line id. Both must cover the same lines with
/// the same reference lengths (otherwise they were not scored on the same
/// data); each id must appear once per file.
pub fn join(allocator: std.mem.Allocator, a: []const LineCount, b: []const LineCount) ![]Pair {
	var by_id = std.StringHashMap(LineCount).init(allocator);
	defer by_id.deinit();
	for (b) |c| {
		const slot = try by_id.getOrPut(c.line);
		if (slot.found_existing) return error.DuplicateLine;
		slot.value_ptr.* = c;
	}
	if (a.len != b.len) return error.LineSetsDiffer;
	const out = try allocator.alloc(Pair, a.len);
	errdefer allocator.free(out);
	var seen = std.StringHashMap(void).init(allocator);
	defer seen.deinit();
	for (a, out) |c, *p| {
		if ((try seen.getOrPut(c.line)).found_existing) return error.DuplicateLine;
		const other = by_id.get(c.line) orelse return error.LineSetsDiffer;
		if (other.ref != c.ref) return error.ReferenceLengthsDiffer;
		p.* = .{ .ref = c.ref, .a = c.edits, .b = other.edits };
	}
	return out;
}

/// Pools several A/B comparisons of the same lines (two training seeds, each
/// against its own control) into one: each line's reference length and edit
/// counts are summed over the runs, so the pooled CERs are the runs' mean and
/// the paired tests treat the line's mean difference as the unit. The lines
/// stay the resampling unit; the spread between training runs is not in the
/// interval (that is what requiring every run to agree is for). Every file must
/// cover the lines of `a[0]` with the same reference lengths.
pub fn joinPooled(allocator: std.mem.Allocator, a: []const []const LineCount, b: []const []const LineCount) ![]Pair {
	if (a.len == 0 or a.len != b.len) return error.UnpairedRuns;
	const out = try join(allocator, a[0], b[0]);
	errdefer allocator.free(out);
	for (a[1..], b[1..]) |ai, bi| {
		// Joining each against a[0] checks its lines and lengths and orders it like `out`.
		const ja = try join(allocator, a[0], ai);
		defer allocator.free(ja);
		const jb = try join(allocator, a[0], bi);
		defer allocator.free(jb);
		for (out, ja, jb) |*p, x, y| {
			p.ref += x.ref;
			p.a += x.b;
			p.b += y.b;
		}
	}
	return out;
}

const testing = std.testing;

test "pooled runs sum each line's counts: the mean of the runs' CERs and differences" {
	const a1 = [_]LineCount{ .{ .line = "x", .ref = 10, .edits = 1 }, .{ .line = "y", .ref = 20, .edits = 2 } };
	const b1 = [_]LineCount{ .{ .line = "y", .ref = 20, .edits = 5 }, .{ .line = "x", .ref = 10, .edits = 0 } };
	const a2 = [_]LineCount{ .{ .line = "y", .ref = 20, .edits = 4 }, .{ .line = "x", .ref = 10, .edits = 3 } };
	const b2 = [_]LineCount{ .{ .line = "x", .ref = 10, .edits = 3 }, .{ .line = "y", .ref = 20, .edits = 1 } };
	const pooled = try joinPooled(testing.allocator, &.{ &a1, &a2 }, &.{ &b1, &b2 });
	defer testing.allocator.free(pooled);
	// Ordered like a1: x then y.
	try testing.expectEqual(Pair{ .ref = 20, .a = 4, .b = 3 }, pooled[0]);
	try testing.expectEqual(Pair{ .ref = 40, .a = 6, .b = 6 }, pooled[1]);
	// Run 1: B - A = +2/30; run 2: -3/30; pooled: the mean, -0.5/30.
	try testing.expectApproxEqAbs(@as(f64, -0.5 / 30.0), corpusDelta(pooled), 1e-12);
	// One run pools to the plain join.
	const one = try joinPooled(testing.allocator, &.{&a1}, &.{&b1});
	defer testing.allocator.free(one);
	const plain = try join(testing.allocator, &a1, &b1);
	defer testing.allocator.free(plain);
	try testing.expectEqualSlices(Pair, plain, one);
}

test "pooling refuses runs over other lines, and unpaired runs" {
	const a1 = [_]LineCount{ .{ .line = "x", .ref = 10, .edits = 1 }, .{ .line = "y", .ref = 20, .edits = 2 } };
	const other = [_]LineCount{ .{ .line = "x", .ref = 10, .edits = 1 }, .{ .line = "z", .ref = 20, .edits = 2 } };
	const longer = [_]LineCount{ .{ .line = "x", .ref = 11, .edits = 1 }, .{ .line = "y", .ref = 20, .edits = 2 } };
	try testing.expectError(error.LineSetsDiffer, joinPooled(testing.allocator, &.{ &a1, &a1 }, &.{ &a1, &other }));
	try testing.expectError(error.ReferenceLengthsDiffer, joinPooled(testing.allocator, &.{ &a1, &longer }, &.{ &a1, &a1 }));
	try testing.expectError(error.UnpairedRuns, joinPooled(testing.allocator, &.{ &a1, &a1 }, &.{&a1}));
	try testing.expectError(error.UnpairedRuns, joinPooled(testing.allocator, &.{}, &.{}));
}

test "line counts format sorted by id and parse back" {
	var counts = [_]LineCount{ .{ .line = "p2_l1", .ref = 40, .edits = 3 }, .{ .line = "p1_l9", .ref = 12, .edits = 0 } };
	const text = try formatLineCounts(testing.allocator, &counts);
	defer testing.allocator.free(text);
	try testing.expectEqualStrings("line\tref_chars\tedits\np1_l9\t12\t0\np2_l1\t40\t3\n", text);
	const back = try parseLineCounts(testing.allocator, text);
	defer testing.allocator.free(back);
	try testing.expectEqual(@as(usize, 2), back.len);
	try testing.expectEqualStrings("p1_l9", back[0].line);
	try testing.expectEqual(@as(u64, 12), back[0].ref);
	try testing.expectEqual(@as(u64, 3), back[1].edits);
}

test "parsing rejects a missing header and malformed rows" {
	try testing.expectError(error.BadHeader, parseLineCounts(testing.allocator, "a\t1\t2\n"));
	try testing.expectError(error.BadRow, parseLineCounts(testing.allocator, "line\tref_chars\tedits\na\t1\n"));
	try testing.expectError(error.BadRow, parseLineCounts(testing.allocator, "line\tref_chars\tedits\na\t1\tx\n"));
	const empty = try parseLineCounts(testing.allocator, "line\tref_chars\tedits\n");
	defer testing.allocator.free(empty);
	try testing.expectEqual(@as(usize, 0), empty.len);
}

test "join pairs by line id and rejects different line sets" {
	const a = [_]LineCount{ .{ .line = "x", .ref = 10, .edits = 1 }, .{ .line = "y", .ref = 20, .edits = 2 } };
	const b = [_]LineCount{ .{ .line = "y", .ref = 20, .edits = 5 }, .{ .line = "x", .ref = 10, .edits = 0 } };
	const pairs = try join(testing.allocator, &a, &b);
	defer testing.allocator.free(pairs);
	try testing.expectEqual(@as(usize, 2), pairs.len);
	var seen_x = false;
	for (pairs) |p| {
		if (p.ref == 10) {
			seen_x = true;
			try testing.expectEqual(Pair{ .ref = 10, .a = 1, .b = 0 }, p);
		} else try testing.expectEqual(Pair{ .ref = 20, .a = 2, .b = 5 }, p);
	}
	try testing.expect(seen_x);
	const missing = [_]LineCount{.{ .line = "x", .ref = 10, .edits = 0 }};
	try testing.expectError(error.LineSetsDiffer, join(testing.allocator, &a, &missing));
	const other = [_]LineCount{ .{ .line = "x", .ref = 10, .edits = 0 }, .{ .line = "z", .ref = 20, .edits = 0 } };
	try testing.expectError(error.LineSetsDiffer, join(testing.allocator, &a, &other));
	const longer = [_]LineCount{ .{ .line = "x", .ref = 11, .edits = 0 }, .{ .line = "y", .ref = 20, .edits = 0 } };
	try testing.expectError(error.ReferenceLengthsDiffer, join(testing.allocator, &a, &longer));
	const dup = [_]LineCount{ .{ .line = "x", .ref = 10, .edits = 0 }, .{ .line = "x", .ref = 10, .edits = 0 } };
	try testing.expectError(error.DuplicateLine, join(testing.allocator, &dup, &dup));
}

fn prng(seed: u64) std.Random.DefaultPrng {
	return std.Random.DefaultPrng.init(seed);
}

test "corpus delta is the difference of pooled CERs, not a mean of line CERs" {
	const pairs = [_]Pair{ .{ .ref = 10, .a = 1, .b = 3 }, .{ .ref = 90, .a = 9, .b = 9 } };
	// A: 10/100, B: 12/100.
	try testing.expectApproxEqAbs(@as(f64, 0.02), corpusDelta(&pairs), 1e-12);
}

test "identical systems give difference 0, interval [0, 0] and p = 1" {
	var r = prng(1);
	const pairs = [_]Pair{ .{ .ref = 40, .a = 2, .b = 2 }, .{ .ref = 35, .a = 0, .b = 0 }, .{ .ref = 50, .a = 7, .b = 7 } };
	const res = try compare(testing.allocator, &pairs, .{ .resamples = 2000 }, r.random());
	try testing.expectEqual(@as(f64, 0), res.delta);
	try testing.expectEqual(@as(f64, 0), res.low);
	try testing.expectEqual(@as(f64, 0), res.high);
	try testing.expectEqual(@as(f64, 1), res.p);
	try testing.expectEqual(@as(usize, 0), res.differing);
	try testing.expectEqual(@as(u64, 125), res.ref_chars);
}

test "a constant per-line shift is recovered exactly and is significant" {
	// Equal reference lengths: every resample has B - A = 2/40.
	var pairs: [30]Pair = undefined;
	for (&pairs, 0..) |*p, i| p.* = .{ .ref = 40, .a = i % 5, .b = i % 5 + 2 };
	var r = prng(2);
	const res = try compare(testing.allocator, &pairs, .{ .resamples = 5000 }, r.random());
	try testing.expectApproxEqAbs(@as(f64, 0.05), res.delta, 1e-12);
	try testing.expectApproxEqAbs(@as(f64, 0.05), res.low, 1e-12);
	try testing.expectApproxEqAbs(@as(f64, 0.05), res.high, 1e-12);
	// Only the observed and the all-flipped assignment are as extreme: p ~ 2^-29,
	// so the Monte Carlo estimate is its floor 1/(R+1).
	try testing.expectApproxEqAbs(@as(f64, 1.0 / 5001.0), res.p, 1e-12);
	try testing.expectEqual(@as(usize, 30), res.differing);
	// A shift in the other direction is the negative.
	for (&pairs) |*p| std.mem.swap(u64, &p.a, &p.b);
	r = prng(2);
	const neg = try compare(testing.allocator, &pairs, .{ .resamples = 5000 }, r.random());
	try testing.expectApproxEqAbs(@as(f64, -0.05), neg.delta, 1e-12);
	try testing.expectApproxEqAbs(@as(f64, -0.05), neg.high, 1e-12);
}

test "seeded output is deterministic and the seed matters" {
	const pairs = [_]Pair{ .{ .ref = 30, .a = 1, .b = 3 }, .{ .ref = 45, .a = 4, .b = 2 }, .{ .ref = 20, .a = 0, .b = 1 }, .{ .ref = 60, .a = 5, .b = 9 }, .{ .ref = 33, .a = 2, .b = 2 }, .{ .ref = 41, .a = 3, .b = 6 } };
	var r1 = prng(42);
	var r2 = prng(42);
	var r3 = prng(43);
	const x = try compare(testing.allocator, &pairs, .{ .resamples = 3000 }, r1.random());
	const y = try compare(testing.allocator, &pairs, .{ .resamples = 3000 }, r2.random());
	const z = try compare(testing.allocator, &pairs, .{ .resamples = 3000 }, r3.random());
	try testing.expectEqual(x, y);
	try testing.expect(x.low != z.low or x.high != z.high or x.p != z.p);
}

test "percentile interval picks the 2.5% and 97.5% order statistics" {
	var v: [1000]f64 = undefined;
	for (&v, 0..) |*x, i| x.* = @floatFromInt(i);
	const ci = percentileInterval(&v, 0.95);
	try testing.expectEqual(@as(f64, 25), ci.low);
	try testing.expectEqual(@as(f64, 974), ci.high);
	const one = [_]f64{3.5};
	const c1 = percentileInterval(&one, 0.95);
	try testing.expectEqual(@as(f64, 3.5), c1.low);
	try testing.expectEqual(@as(f64, 3.5), c1.high);
}

/// Exact sign-flip p by enumerating all 2^n assignments (independent of signFlipP).
fn exactSignFlip(pairs: []const Pair) f64 {
	var observed: i64 = 0;
	for (pairs) |p| observed += @as(i64, @intCast(p.b)) - @as(i64, @intCast(p.a));
	var hits: u64 = 0;
	const total: u64 = @as(u64, 1) << @intCast(pairs.len);
	for (0..total) |mask| {
		var s: i64 = 0;
		for (pairs, 0..) |p, i| {
			const d = @as(i64, @intCast(p.b)) - @as(i64, @intCast(p.a));
			s += if ((mask >> @intCast(i)) & 1 == 1) -d else d;
		}
		if (@abs(s) >= @abs(observed)) hits += 1;
	}
	return @as(f64, @floatFromInt(hits)) / @as(f64, @floatFromInt(total));
}

test "sign-flip p matches exhaustive enumeration on a small case" {
	const pairs = [_]Pair{ .{ .ref = 30, .a = 1, .b = 3 }, .{ .ref = 45, .a = 4, .b = 2 }, .{ .ref = 20, .a = 0, .b = 1 }, .{ .ref = 60, .a = 5, .b = 9 }, .{ .ref = 33, .a = 2, .b = 2 }, .{ .ref = 41, .a = 3, .b = 6 }, .{ .ref = 28, .a = 1, .b = 0 }, .{ .ref = 52, .a = 2, .b = 5 } };
	const exact = exactSignFlip(&pairs);
	// Hand check of the enumerator: d = 2,-2,1,4,0,3,-1,3; S = 10.
	try testing.expect(exact > 0.05 and exact < 0.5);
	const resamples = 200_000;
	var r = prng(9);
	const mc = signFlipP(&pairs, resamples, r.random());
	const se = @sqrt(exact * (1 - exact) / @as(f64, resamples));
	try testing.expectApproxEqAbs(exact, mc, 5 * se + 1e-5);
}

test "bootstrap distribution matches exhaustive enumeration of all resamples" {
	// n = 4 lines: all 4^4 = 256 ordered resamples are equally likely.
	const pairs = [_]Pair{ .{ .ref = 30, .a = 1, .b = 3 }, .{ .ref = 45, .a = 4, .b = 2 }, .{ .ref = 20, .a = 0, .b = 1 }, .{ .ref = 60, .a = 5, .b = 9 } };
	var exact_values: [256]f64 = undefined;
	for (0..256) |code| {
		var ref: u64 = 0;
		var ea: u64 = 0;
		var eb: u64 = 0;
		var c = code;
		for (0..4) |_| {
			const p = pairs[c % 4];
			c /= 4;
			ref += p.ref;
			ea += p.a;
			eb += p.b;
		}
		exact_values[code] = (@as(f64, @floatFromInt(eb)) - @as(f64, @floatFromInt(ea))) / @as(f64, @floatFromInt(ref));
	}
	const resamples = 100_000;
	var r = prng(11);
	const deltas = try bootstrapDeltas(testing.allocator, &pairs, resamples, r.random());
	defer testing.allocator.free(deltas);
	try testing.expectEqual(@as(usize, resamples), deltas.len);
	for (1..deltas.len) |i| try testing.expect(deltas[i - 1] <= deltas[i]);
	// The CDF at several thresholds agrees with the exact one within 5 SE.
	for ([_]f64{ -0.02, 0, 0.02, 0.04, 0.06 }) |t| {
		var exact_n: usize = 0;
		for (exact_values) |v| exact_n += @intFromBool(v <= t + 1e-12);
		var mc_n: usize = 0;
		for (deltas) |v| mc_n += @intFromBool(v <= t + 1e-12);
		const pe = @as(f64, @floatFromInt(exact_n)) / 256.0;
		const pm = @as(f64, @floatFromInt(mc_n)) / @as(f64, resamples);
		const se = @sqrt(pe * (1 - pe) / @as(f64, resamples));
		try testing.expectApproxEqAbs(pe, pm, 5 * se + 1e-9);
	}
}
