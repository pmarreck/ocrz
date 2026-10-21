//! Label-prior correction for a trained recognizer. Synthetic training lines
//! (symbol soup, generated strings) give rare characters far more weight than
//! real text does, and the network's outputs carry that prior; on real scans it
//! hallucinates letters such as ľ or Ŧ. Adding alpha * log(p_real / p_train)
//! to each class's output bias rescales the posteriors toward the real-text
//! prior (Bayes' rule on the class prior), with the blank left unchanged.
const std = @import("std");
const Allocator = std.mem.Allocator;

/// Most negative correction applied to any class, so a class unseen in the
/// real-text sample stays possible when the image is unambiguous.
pub const min_correction: f32 = -6;

/// Per-class bias corrections from label counts in training data and in real
/// text (both indexed by class; class 0, the blank, gets 0). Add-one smoothing
/// keeps unseen classes finite before clamping at `min_correction`.
pub fn corrections(allocator: Allocator, train_counts: []const u64, real_counts: []const u64, alpha: f32) Allocator.Error![]f32 {
	std.debug.assert(train_counts.len == real_counts.len);
	const out = try allocator.alloc(f32, train_counts.len);
	if (out.len == 0) return out;
	out[0] = 0;
	const classes: f64 = @floatFromInt(out.len - 1);
	var train_total: f64 = classes;
	var real_total: f64 = classes;
	for (train_counts[1..], real_counts[1..]) |t, r| {
		train_total += @floatFromInt(t);
		real_total += @floatFromInt(r);
	}
	for (out[1..], train_counts[1..], real_counts[1..]) |*o, t, r| {
		const p_train = (@as(f64, @floatFromInt(t)) + 1) / train_total;
		const p_real = (@as(f64, @floatFromInt(r)) + 1) / real_total;
		o.* = @max(min_correction, alpha * @as(f32, @floatCast(@log(p_real / p_train))));
	}
	return out;
}

const testing = std.testing;

test "matching distributions need no correction" {
	const counts = [_]u64{ 0, 50, 30, 20 };
	const c = try corrections(testing.allocator, &counts, &counts, 1);
	defer testing.allocator.free(c);
	try testing.expectEqual(@as(usize, 4), c.len);
	for (c) |v| try testing.expectApproxEqAbs(@as(f32, 0), v, 1e-6);
}

test "classes rarer in real text are pushed down, commoner ones up, blank untouched" {
	const train = [_]u64{ 999, 100, 100, 100 };
	const real = [_]u64{ 0, 280, 10, 10 };
	const c = try corrections(testing.allocator, &train, &real, 1);
	defer testing.allocator.free(c);
	try testing.expectEqual(@as(f32, 0), c[0]);
	try testing.expect(c[1] > 0);
	try testing.expect(c[2] < 0 and c[3] < 0);
	try testing.expectApproxEqAbs(c[2], c[3], 1e-6);
	// Log ratio of smoothed frequencies: (281/303) / (101/303) for class 1.
	try testing.expectApproxEqAbs(@log(@as(f32, 281.0 / 101.0)), c[1], 1e-4);
}

test "alpha scales the correction and unseen classes are clamped" {
	const train = [_]u64{ 0, 10, 10, 1_000_000 };
	const real = [_]u64{ 0, 1_000_000, 10, 0 };
	const full = try corrections(testing.allocator, &train, &real, 1);
	defer testing.allocator.free(full);
	const half = try corrections(testing.allocator, &train, &real, 0.5);
	defer testing.allocator.free(half);
	try testing.expectEqual(min_correction, full[3]);
	try testing.expectApproxEqAbs(full[2] / 2, half[2], 1e-5);
	const none = try corrections(testing.allocator, &train, &real, 0);
	defer testing.allocator.free(none);
	for (none) |v| try testing.expectEqual(@as(f32, 0), v);
}
