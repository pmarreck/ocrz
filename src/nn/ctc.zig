//! Connectionist Temporal Classification (Graves et al. 2006): the sequence loss
//! that trains a line recognizer from text labels alone, without character
//! positions. Class 0 is the blank. Forward-backward runs on per-frame
//! rescaled probabilities in f64 (Graves 2012, section 7.3), which replaces a
//! log-add per lattice cell with a multiply-add.
const std = @import("std");
const Allocator = std.mem.Allocator;

pub const blank: u32 = 0;

pub const Error = Allocator.Error || error{ InvalidLabel, Infeasible };

/// Negative log-likelihood of `labels` given per-frame unnormalized scores
/// `logits` (frames x classes, row-major). If `grad` is non-null it receives
/// d(loss)/d(logits), same layout. Alpha-beta recursion over the
/// blank-interleaved label (length 2L+1), each frame's row normalized to sum
/// to one with the log scales accumulated, O(frames * L).
pub fn loss(comptime T: type, allocator: Allocator, logits: []const T, frames: usize, classes: usize, labels: []const u32, grad: ?[]T) Error!T {
	for (labels) |l| if (l == blank or l >= classes) return error.InvalidLabel;
	var required = labels.len;
	for (1..@max(labels.len, 1)) |i| {
		if (labels[i] == labels[i - 1]) required += 1;
	}
	if (frames == 0 or frames < required) return error.Infeasible;

	const s_len = 2 * labels.len + 1;
	// Extended label (blank-interleaved) and whether s-2 -> s may skip a blank.
	const ext = try allocator.alloc(u32, s_len);
	defer allocator.free(ext);
	const skip = try allocator.alloc(bool, s_len);
	defer allocator.free(skip);
	for (ext, skip, 0..) |*e, *k, s| {
		e.* = if (s % 2 == 0) blank else labels[s / 2];
		k.* = s >= 2 and s % 2 == 1 and labels[s / 2] != labels[s / 2 - 1];
	}

	// Softmax probabilities per frame.
	const y = try allocator.alloc(f64, frames * classes);
	defer allocator.free(y);
	for (0..frames) |t| {
		const row = logits[t * classes ..][0..classes];
		const out = y[t * classes ..][0..classes];
		var max: f64 = -std.math.inf(f64);
		for (row) |v| max = @max(max, @as(f64, v));
		var sum: f64 = 0;
		for (row, out) |v, *o| {
			o.* = @exp(@as(f64, v) - max);
			sum += o.*;
		}
		const inv = 1 / sum;
		for (out) |*o| o.* *= inv;
	}

	const alpha = try allocator.alloc(f64, frames * s_len);
	defer allocator.free(alpha);
	@memset(alpha, 0);
	alpha[0] = y[ext[0]];
	if (s_len > 1) alpha[1] = y[ext[1]];
	var log_p = try normalize(alpha[0..s_len]);
	for (1..frames) |t| {
		const prev = alpha[(t - 1) * s_len ..][0..s_len];
		const cur = alpha[t * s_len ..][0..s_len];
		const yt = y[t * classes ..][0..classes];
		for (cur, 0..) |*a, s| {
			var acc = prev[s];
			if (s >= 1) acc += prev[s - 1];
			if (skip[s]) acc += prev[s - 2];
			a.* = acc * yt[ext[s]];
		}
		log_p += try normalize(cur);
	}
	const last = alpha[(frames - 1) * s_len ..][0..s_len];
	const tail = if (s_len > 1) last[s_len - 1] + last[s_len - 2] else last[0];
	if (!(tail > 0)) return error.Infeasible;
	log_p += @log(tail);

	const g = grad orelse return @floatCast(-log_p);

	const beta = try allocator.alloc(f64, frames * s_len);
	defer allocator.free(beta);
	@memset(beta, 0);
	const y_last = y[(frames - 1) * classes ..][0..classes];
	beta[(frames - 1) * s_len + s_len - 1] = y_last[ext[s_len - 1]];
	if (s_len > 1) beta[(frames - 1) * s_len + s_len - 2] = y_last[ext[s_len - 2]];
	_ = try normalize(beta[(frames - 1) * s_len ..][0..s_len]);
	var t: usize = frames - 1;
	while (t > 0) {
		t -= 1;
		const next = beta[(t + 1) * s_len ..][0..s_len];
		const cur = beta[t * s_len ..][0..s_len];
		const yt = y[t * classes ..][0..classes];
		for (cur, 0..) |*b, s| {
			var acc = next[s];
			if (s + 1 < s_len) acc += next[s + 1];
			if (s + 2 < s_len and skip[s + 2]) acc += next[s + 2];
			b.* = acc * yt[ext[s]];
		}
		_ = try normalize(cur);
	}

	// d(-log p)/d(logit[t][k]) = y[t][k] - occupancy[t][k], where occupancy is
	// the posterior of class k at frame t: alpha*beta/y over the positions
	// carrying k, normalized over all positions (the frame scales cancel).
	const occupancy = try allocator.alloc(f64, classes);
	defer allocator.free(occupancy);
	for (0..frames) |tt| {
		@memset(occupancy, 0);
		const yt = y[tt * classes ..][0..classes];
		var total: f64 = 0;
		for (0..s_len) |s| {
			const k = ext[s];
			const ab = alpha[tt * s_len + s] * beta[tt * s_len + s];
			if (ab == 0) continue;
			const share = ab / yt[k];
			occupancy[k] += share;
			total += share;
		}
		if (!(total > 0)) return error.Infeasible;
		const inv = 1 / total;
		for (g[tt * classes ..][0..classes], yt, occupancy) |*o, p, occ| o.* = @floatCast(p - occ * inv);
	}
	return @floatCast(-log_p);
}

/// Scales `row` to sum to one and returns the log of the original sum;
/// an all-zero row means no path survives.
fn normalize(row: []f64) error{Infeasible}!f64 {
	var sum: f64 = 0;
	for (row) |v| sum += v;
	if (!(sum > 0)) return error.Infeasible;
	const inv = 1 / sum;
	for (row) |*v| v.* *= inv;
	return @log(sum);
}

/// Best-path decoding: argmax class per frame, merge repeats, drop blanks.
pub fn greedyDecode(allocator: Allocator, comptime T: type, logits: []const T, frames: usize, classes: usize) Allocator.Error![]u32 {
	var out: std.ArrayList(u32) = .empty;
	errdefer out.deinit(allocator);
	var previous: u32 = std.math.maxInt(u32);
	for (0..frames) |t| {
		const row = logits[t * classes ..][0..classes];
		var best: u32 = 0;
		for (row, 0..) |v, k| {
			if (v > row[best]) best = @intCast(k);
		}
		if (best != previous and best != blank) try out.append(allocator, best);
		previous = best;
	}
	return out.toOwnedSlice(allocator);
}

// ── Tests ───────────────────────────────────────────────────────────

const testing = std.testing;

fn logSoftmaxRow(row: []const f64, out: []f64) void {
	var max: f64 = -std.math.inf(f64);
	for (row) |v| max = @max(max, v);
	var sum: f64 = 0;
	for (row) |v| sum += @exp(v - max);
	const log_sum = max + @log(sum);
	for (row, out) |v, *o| o.* = v - log_sum;
}

/// Independent oracle: sum the probability of every frame path (classes^frames)
/// whose collapse equals the label.
fn bruteForceLoss(logits: []const f64, frames: usize, classes: usize, labels: []const u32) f64 {
	var log_probs: [8 * 4]f64 = undefined;
	for (0..frames) |t| logSoftmaxRow(logits[t * classes ..][0..classes], log_probs[t * classes ..][0..classes]);
	const total = std.math.pow(usize, classes, frames);
	var probability: f64 = 0;
	var path: [8]u32 = undefined;
	for (0..total) |code| {
		var v = code;
		for (0..frames) |t| {
			path[t] = @intCast(v % classes);
			v /= classes;
		}
		var collapsed: [8]u32 = undefined;
		var n: usize = 0;
		var previous: u32 = std.math.maxInt(u32);
		for (path[0..frames]) |p| {
			if (p != previous and p != blank) {
				collapsed[n] = p;
				n += 1;
			}
			previous = p;
		}
		if (!std.mem.eql(u32, collapsed[0..n], labels)) continue;
		var log_p: f64 = 0;
		for (0..frames) |t| log_p += log_probs[t * classes + path[t]];
		probability += @exp(log_p);
	}
	return -@log(probability);
}

fn randomLogits(random: std.Random, buf: []f64) void {
	for (buf) |*v| v.* = random.floatNorm(f64) * 2;
}

test "CTC loss equals brute-force path enumeration" {
	var prng = std.Random.DefaultPrng.init(0xc7c);
	const random = prng.random();
	const label_sets = [_][]const u32{ &.{1}, &.{ 1, 2 }, &.{ 1, 1 }, &.{ 2, 1, 2 }, &.{ 3 }, &.{ 1, 3, 3 } };
	for (2..7) |frames| for (label_sets) |labels| {
		const classes = 4;
		var logits: [8 * 4]f64 = undefined;
		randomLogits(random, logits[0 .. frames * classes]);
		const expected = bruteForceLoss(logits[0 .. frames * classes], frames, classes, labels);
		const actual = loss(f64, testing.allocator, logits[0 .. frames * classes], frames, classes, labels, null);
		if (std.math.isInf(expected)) {
			try testing.expectError(error.Infeasible, actual);
		} else {
			try testing.expectApproxEqRel(expected, try actual, 1e-9);
		}
	};
}

test "empty label is the all-blank path" {
	var prng = std.Random.DefaultPrng.init(4);
	var logits: [3 * 3]f64 = undefined;
	randomLogits(prng.random(), &logits);
	try testing.expectApproxEqRel(bruteForceLoss(&logits, 3, 3, &.{}), try loss(f64, testing.allocator, &logits, 3, 3, &.{}, null), 1e-9);
}

test "CTC gradient matches central finite differences" {
	var prng = std.Random.DefaultPrng.init(99);
	const random = prng.random();
	const frames = 6;
	const classes = 4;
	const labels = [_]u32{ 2, 2, 3 };
	var logits: [frames * classes]f64 = undefined;
	randomLogits(random, &logits);
	var grad: [frames * classes]f64 = undefined;
	_ = try loss(f64, testing.allocator, &logits, frames, classes, &labels, &grad);
	const h = 1e-6;
	for (0..logits.len) |i| {
		const saved = logits[i];
		logits[i] = saved + h;
		const up = try loss(f64, testing.allocator, &logits, frames, classes, &labels, null);
		logits[i] = saved - h;
		const down = try loss(f64, testing.allocator, &logits, frames, classes, &labels, null);
		logits[i] = saved;
		try testing.expectApproxEqAbs((up - down) / (2 * h), grad[i], 1e-6);
	}
}

test "f32 loss agrees with f64 and stays finite on extreme logits" {
	var prng = std.Random.DefaultPrng.init(5);
	var logits64: [5 * 3]f64 = undefined;
	randomLogits(prng.random(), &logits64);
	var logits32: [5 * 3]f32 = undefined;
	for (&logits32, logits64) |*d, s| d.* = @floatCast(s);
	const l64 = try loss(f64, testing.allocator, &logits64, 5, 3, &.{ 1, 2 }, null);
	const l32 = try loss(f32, testing.allocator, &logits32, 5, 3, &.{ 1, 2 }, null);
	try testing.expectApproxEqRel(@as(f32, @floatCast(l64)), l32, 1e-4);
	var extreme = [_]f32{ 80, -80, 0, -80, 80, 0, 0, 0, 80 };
	var grad: [9]f32 = undefined;
	const l = try loss(f32, testing.allocator, &extreme, 3, 3, &.{ 1, 2 }, &grad);
	try testing.expect(std.math.isFinite(l));
	for (grad) |g| try testing.expect(std.math.isFinite(g));
}

test "invalid and infeasible labels are reported" {
	var logits = [_]f32{0} ** (3 * 3);
	try testing.expectError(error.InvalidLabel, loss(f32, testing.allocator, &logits, 3, 3, &.{0}, null));
	try testing.expectError(error.InvalidLabel, loss(f32, testing.allocator, &logits, 3, 3, &.{3}, null));
	// "aa" needs a blank between the repeats: 3 frames minimum.
	try testing.expectError(error.Infeasible, loss(f32, testing.allocator, logits[0..6], 2, 3, &.{ 1, 1 }, null));
}

test "greedy decode merges repeats and drops blanks" {
	// Frames argmax: 1 1 0 1 2 2 0
	const logits = [_]f32{
		0, 5, 1, 0, 5, 1, 5, 0, 1, 0, 5, 1, 0, 1, 5, 0, 1, 5, 5, 0, 1,
	};
	const decoded = try greedyDecode(testing.allocator, f32, &logits, 7, 3);
	defer testing.allocator.free(decoded);
	try testing.expectEqualSlices(u32, &.{ 1, 1, 2 }, decoded);
}
