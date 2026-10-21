//! Adam optimizer (Kingma & Ba 2015) with bias correction and decoupled weight
//! decay (AdamW), plus global-norm gradient clipping for stable CTC training.
const std = @import("std");
const Allocator = std.mem.Allocator;

pub fn Adam(comptime T: type) type {
	return struct {
		const Self = @This();
		m: []T,
		v: []T,
		steps: u64 = 0,
		beta1: T = 0.9,
		beta2: T = 0.999,
		epsilon: T = 1e-8,
		weight_decay: T = 0,

		pub fn init(allocator: Allocator, count: usize) Allocator.Error!Self {
			const m = try allocator.alloc(T, count);
			errdefer allocator.free(m);
			const v = try allocator.alloc(T, count);
			@memset(m, 0);
			@memset(v, 0);
			return .{ .m = m, .v = v };
		}

		pub fn deinit(self: *Self, allocator: Allocator) void {
			allocator.free(self.m);
			allocator.free(self.v);
		}

		/// One update: params -= lr * (m_hat / (sqrt(v_hat) + eps) + decay * params).
		pub fn step(self: *Self, params: []T, grads: []const T, learning_rate: T) void {
			self.steps += 1;
			const t: T = @floatFromInt(self.steps);
			const correction1 = 1 - std.math.pow(T, self.beta1, t);
			const correction2 = 1 - std.math.pow(T, self.beta2, t);
			for (params, grads, self.m, self.v) |*p, g, *m, *v| {
				m.* = self.beta1 * m.* + (1 - self.beta1) * g;
				v.* = self.beta2 * v.* + (1 - self.beta2) * g * g;
				const m_hat = m.* / correction1;
				const v_hat = v.* / correction2;
				p.* -= learning_rate * (m_hat / (@sqrt(v_hat) + self.epsilon) + self.weight_decay * p.*);
			}
		}
	};
}

/// Scale `grads` so their L2 norm is at most `max_norm`; returns the norm before clipping.
pub fn clipGlobalNorm(comptime T: type, grads: []T, max_norm: T) T {
	var sum_sq: T = 0;
	for (grads) |g| sum_sq += g * g;
	const norm = @sqrt(sum_sq);
	if (norm > max_norm and norm > 0) {
		const scale = max_norm / norm;
		for (grads) |*g| g.* *= scale;
	}
	return norm;
}

// ── Tests ───────────────────────────────────────────────────────────

const testing = std.testing;

test "first Adam step moves each parameter by the learning rate against its gradient sign" {
	var adam = try Adam(f64).init(testing.allocator, 3);
	defer adam.deinit(testing.allocator);
	var params = [_]f64{ 1, 1, 1 };
	adam.step(&params, &.{ 0.5, -20, 1e-3 }, 0.01);
	try testing.expectApproxEqAbs(@as(f64, 0.99), params[0], 1e-6);
	try testing.expectApproxEqAbs(@as(f64, 1.01), params[1], 1e-6);
	try testing.expectApproxEqAbs(@as(f64, 0.99), params[2], 1e-5);
}

test "Adam minimizes a quadratic" {
	var adam = try Adam(f64).init(testing.allocator, 4);
	defer adam.deinit(testing.allocator);
	var params = [_]f64{ 5, -3, 0.5, 10 };
	const target = [_]f64{ 1, 2, -1, 0 };
	var grads: [4]f64 = undefined;
	for (0..3000) |_| {
		for (&grads, params, target) |*g, p, t| g.* = 2 * (p - t);
		adam.step(&params, &grads, 0.05);
	}
	for (params, target) |p, t| try testing.expectApproxEqAbs(t, p, 1e-3);
}

test "weight decay shrinks parameters with zero gradient" {
	var adam = try Adam(f64).init(testing.allocator, 1);
	defer adam.deinit(testing.allocator);
	adam.weight_decay = 0.1;
	var params = [_]f64{2};
	adam.step(&params, &.{0}, 0.5);
	try testing.expectApproxEqAbs(@as(f64, 1.9), params[0], 1e-9);
}

test "global-norm clipping scales only when the norm exceeds the limit" {
	var grads = [_]f64{ 3, 4 };
	try testing.expectEqual(@as(f64, 5), clipGlobalNorm(f64, &grads, 10));
	try testing.expectEqualSlices(f64, &.{ 3, 4 }, &grads);
	try testing.expectEqual(@as(f64, 5), clipGlobalNorm(f64, &grads, 1));
	try testing.expectApproxEqAbs(@as(f64, 0.6), grads[0], 1e-12);
	try testing.expectApproxEqAbs(@as(f64, 0.8), grads[1], 1e-12);
}
