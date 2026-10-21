//! Connectionist Temporal Classification (Graves et al. 2006): the sequence loss
//! that trains a line recognizer from text labels alone, without character
//! positions. Class 0 is the blank. Forward-backward runs in log space.
const std = @import("std");
const Allocator = std.mem.Allocator;

pub const blank: u32 = 0;

pub const Error = Allocator.Error || error{ InvalidLabel, Infeasible };

fn logAdd(comptime T: type, a: T, b: T) T {
	const neg_inf = -std.math.inf(T);
	if (a == neg_inf) return b;
	if (b == neg_inf) return a;
	const hi = @max(a, b);
	return hi + @log(1 + @exp(@min(a, b) - hi));
}

/// Negative log-likelihood of `labels` given per-frame unnormalized scores
/// `logits` (frames x classes, row-major). If `grad` is non-null it receives
/// d(loss)/d(logits), same layout. Alpha-beta recursion over the
/// blank-interleaved label (length 2L+1) in log space, O(frames * L).
pub fn loss(comptime T: type, allocator: Allocator, logits: []const T, frames: usize, classes: usize, labels: []const u32, grad: ?[]T) Error!T {
	for (labels) |l| if (l == blank or l >= classes) return error.InvalidLabel;
	var required = labels.len;
	for (1..@max(labels.len, 1)) |i| {
		if (labels[i] == labels[i - 1]) required += 1;
	}
	if (frames == 0 or frames < required) return error.Infeasible;

	const neg_inf = -std.math.inf(T);
	const s_len = 2 * labels.len + 1;
	const ext = struct {
		fn at(lbl: []const u32, s: usize) u32 {
			return if (s % 2 == 0) blank else lbl[s / 2];
		}
		/// The skip transition s-2 -> s is allowed between distinct non-blank labels.
		fn canSkip(lbl: []const u32, s: usize) bool {
			return s >= 2 and s % 2 == 1 and lbl[s / 2] != lbl[s / 2 - 1];
		}
	};

	const log_y = try allocator.alloc(T, frames * classes);
	defer allocator.free(log_y);
	for (0..frames) |t| {
		const row = logits[t * classes ..][0..classes];
		var max = neg_inf;
		for (row) |v| max = @max(max, v);
		var sum: T = 0;
		for (row) |v| sum += @exp(v - max);
		const log_sum = max + @log(sum);
		for (row, log_y[t * classes ..][0..classes]) |v, *o| o.* = v - log_sum;
	}

	const alpha = try allocator.alloc(T, frames * s_len);
	defer allocator.free(alpha);
	@memset(alpha, neg_inf);
	alpha[0] = log_y[ext.at(labels, 0)];
	if (s_len > 1) alpha[1] = log_y[ext.at(labels, 1)];
	for (1..frames) |t| for (0..s_len) |s| {
		var acc = alpha[(t - 1) * s_len + s];
		if (s >= 1) acc = logAdd(T, acc, alpha[(t - 1) * s_len + s - 1]);
		if (ext.canSkip(labels, s)) acc = logAdd(T, acc, alpha[(t - 1) * s_len + s - 2]);
		alpha[t * s_len + s] = if (acc == neg_inf) neg_inf else acc + log_y[t * classes + ext.at(labels, s)];
	};
	const last = (frames - 1) * s_len;
	const log_p = if (s_len > 1) logAdd(T, alpha[last + s_len - 1], alpha[last + s_len - 2]) else alpha[last];
	if (log_p == neg_inf) return error.Infeasible;

	const g = grad orelse return -log_p;

	const beta = try allocator.alloc(T, frames * s_len);
	defer allocator.free(beta);
	@memset(beta, neg_inf);
	beta[last + s_len - 1] = log_y[(frames - 1) * classes + ext.at(labels, s_len - 1)];
	if (s_len > 1) beta[last + s_len - 2] = log_y[(frames - 1) * classes + ext.at(labels, s_len - 2)];
	var t: usize = frames - 1;
	while (t > 0) {
		t -= 1;
		for (0..s_len) |s| {
			var acc = beta[(t + 1) * s_len + s];
			if (s + 1 < s_len) acc = logAdd(T, acc, beta[(t + 1) * s_len + s + 1]);
			if (s + 2 < s_len and ext.canSkip(labels, s + 2)) acc = logAdd(T, acc, beta[(t + 1) * s_len + s + 2]);
			beta[t * s_len + s] = if (acc == neg_inf) neg_inf else acc + log_y[t * classes + ext.at(labels, s)];
		}
	}

	// d(-log p)/d(logit[t][k]) = y[t][k] - occupancy[t][k] / p, where occupancy
	// sums alpha*beta/y over extended positions carrying class k.
	const occupancy = try allocator.alloc(T, classes);
	defer allocator.free(occupancy);
	for (0..frames) |tt| {
		@memset(occupancy, neg_inf);
		for (0..s_len) |s| {
			const k = ext.at(labels, s);
			const ab = alpha[tt * s_len + s] + beta[tt * s_len + s];
			if (ab == neg_inf) continue;
			occupancy[k] = logAdd(T, occupancy[k], ab - log_y[tt * classes + k]);
		}
		for (0..classes) |k| {
			const y = @exp(log_y[tt * classes + k]);
			const occ = if (occupancy[k] == neg_inf) 0 else @exp(occupancy[k] - log_p);
			g[tt * classes + k] = y - occ;
		}
	}
	return -log_p;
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
