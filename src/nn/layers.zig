//! Neural-network layers with explicit forward and backward passes, operating
//! on one sample at a time (channels x height x width, row-major). Training
//! parallelizes across samples, so variable-width lines need no padding.
//! Generic over the float type so gradients can be checked in f64.
const std = @import("std");
const gemm_mod = @import("gemm.zig");

pub fn Tensor(comptime T: type) type {
	return struct {
		data: []T,
		channels: usize,
		height: usize,
		width: usize,

		pub fn len(self: @This()) usize {
			return self.channels * self.height * self.width;
		}
	};
}

pub const ConvShape = struct {
	in_channels: usize,
	out_channels: usize,
	kernel_h: usize,
	kernel_w: usize,

	pub fn weightLen(self: ConvShape) usize {
		return self.out_channels * self.in_channels * self.kernel_h * self.kernel_w;
	}

	/// Scratch needed by im2col for an input of this height and width.
	pub fn colsLen(self: ConvShape, height: usize, width: usize) usize {
		return self.in_channels * self.kernel_h * self.kernel_w * height * width;
	}
};

fn constMatrix(comptime T: type, data: []const T, rows: usize, cols: usize) gemm_mod.ConstMatrix(T) {
	return .{ .data = data, .rows = rows, .cols = cols, .stride = cols };
}

fn matrix(comptime T: type, data: []T, rows: usize, cols: usize) gemm_mod.Matrix(T) {
	return .{ .data = data, .rows = rows, .cols = cols, .stride = cols };
}

/// im2col for same padding: row (ic, ky, kx), column (y, x) holds
/// input[ic][y + ky - kh/2][x + kx - kw/2], or 0 outside the image.
/// Each output row is a shifted copy of an input row with zeros where the
/// shift leaves the image.
fn im2col(comptime T: type, shape: ConvShape, input: Tensor(T), cols: []T) void {
	const h = input.height;
	const w = input.width;
	const ph = shape.kernel_h / 2;
	const pw = shape.kernel_w / 2;
	var row: usize = 0;
	for (0..shape.in_channels) |ic| for (0..shape.kernel_h) |ky| for (0..shape.kernel_w) |kx| {
		const dst = cols[row * h * w ..][0 .. h * w];
		// Columns x in [x_lo, x_hi) read input column x + kx - pw.
		const x_lo = @min(w, pw -| kx);
		const x_end = @max(x_lo, @min(w, (w + pw) -| kx));
		for (0..h) |y| {
			const d = dst[y * w ..][0..w];
			if (y + ky < ph or y + ky - ph >= h) {
				@memset(d, 0);
				continue;
			}
			@memset(d[0..x_lo], 0);
			// A non-empty range has x_lo = pw - kx unclamped, so x_lo + kx >= pw.
			if (x_end > x_lo) {
				const src = input.data[(ic * h + y + ky - ph) * w ..];
				@memcpy(d[x_lo..x_end], src[x_lo + kx - pw ..][0 .. x_end - x_lo]);
			}
			@memset(d[x_end..], 0);
		}
		row += 1;
	};
}

/// The element-by-element definition of im2col, kept as the test oracle.
fn im2colReference(comptime T: type, shape: ConvShape, input: Tensor(T), cols: []T) void {
	const h = input.height;
	const w = input.width;
	const ph = shape.kernel_h / 2;
	const pw = shape.kernel_w / 2;
	var row: usize = 0;
	for (0..shape.in_channels) |ic| for (0..shape.kernel_h) |ky| for (0..shape.kernel_w) |kx| {
		const dst = cols[row * h * w ..][0 .. h * w];
		for (0..h) |y| {
			const sy = @as(isize, @intCast(y + ky)) - @as(isize, @intCast(ph));
			for (0..w) |x| {
				const sx = @as(isize, @intCast(x + kx)) - @as(isize, @intCast(pw));
				dst[y * w + x] = if (sy < 0 or sx < 0 or sy >= h or sx >= w)
					0
				else
					input.data[(ic * h + @as(usize, @intCast(sy))) * w + @as(usize, @intCast(sx))];
			}
		}
		row += 1;
	};
}

/// Adjoint of im2col: scatter-add column gradients back into the input gradient.
fn col2im(comptime T: type, shape: ConvShape, grad_cols: []const T, grad_input: Tensor(T)) void {
	const h = grad_input.height;
	const w = grad_input.width;
	const ph = shape.kernel_h / 2;
	const pw = shape.kernel_w / 2;
	@memset(grad_input.data, 0);
	var row: usize = 0;
	for (0..shape.in_channels) |ic| for (0..shape.kernel_h) |ky| for (0..shape.kernel_w) |kx| {
		const src = grad_cols[row * h * w ..][0 .. h * w];
		for (0..h) |y| {
			const sy = @as(isize, @intCast(y + ky)) - @as(isize, @intCast(ph));
			if (sy < 0 or sy >= h) continue;
			for (0..w) |x| {
				const sx = @as(isize, @intCast(x + kx)) - @as(isize, @intCast(pw));
				if (sx < 0 or sx >= w) continue;
				grad_input.data[(ic * h + @as(usize, @intCast(sy))) * w + @as(usize, @intCast(sx))] += src[y * w + x];
			}
		}
		row += 1;
	};
}

/// Same-padded, stride-1 2-D convolution via im2col + GEMM:
/// output[o] = bias[o] + sum_i weight[o][i] * input[i] (cross-correlation).
pub fn conv2dForward(comptime T: type, shape: ConvShape, input: Tensor(T), weight: []const T, bias: []const T, output: Tensor(T), cols: []T) void {
	const hw = input.height * input.width;
	const k = shape.in_channels * shape.kernel_h * shape.kernel_w;
	im2col(T, shape, input, cols[0 .. k * hw]);
	for (0..shape.out_channels) |o| @memset(output.data[o * hw ..][0..hw], bias[o]);
	gemm_mod.gemm(T, .no, .no, 1, constMatrix(T, weight, shape.out_channels, k), constMatrix(T, cols[0 .. k * hw], k, hw), 1, matrix(T, output.data[0 .. shape.out_channels * hw], shape.out_channels, hw));
}

/// Accumulates weight and bias gradients; writes the input gradient if requested.
/// `cols` must hold im2col(input) from the forward pass.
pub fn conv2dBackward(comptime T: type, shape: ConvShape, weight: []const T, grad_output: Tensor(T), cols: []const T, grad_weight: []T, grad_bias: []T, grad_input: ?Tensor(T), grad_cols: []T) void {
	const hw = grad_output.height * grad_output.width;
	const k = shape.in_channels * shape.kernel_h * shape.kernel_w;
	const go = constMatrix(T, grad_output.data[0 .. shape.out_channels * hw], shape.out_channels, hw);
	gemm_mod.gemm(T, .no, .yes, 1, go, constMatrix(T, cols[0 .. k * hw], k, hw), 1, matrix(T, grad_weight, shape.out_channels, k));
	for (0..shape.out_channels) |o| {
		var sum: T = 0;
		for (grad_output.data[o * hw ..][0..hw]) |g| sum += g;
		grad_bias[o] += sum;
	}
	if (grad_input) |gi| {
		gemm_mod.gemm(T, .yes, .no, 1, constMatrix(T, weight, shape.out_channels, k), go, 0, matrix(T, grad_cols[0 .. k * hw], k, hw));
		col2im(T, shape, grad_cols[0 .. k * hw], gi);
	}
}

/// Non-overlapping max pooling by (pool_h, pool_w); ragged edges are dropped.
/// `argmax` records, per output element, the flat input index chosen.
pub fn maxPoolForward(comptime T: type, input: Tensor(T), pool_h: usize, pool_w: usize, output: Tensor(T), argmax: []u32) void {
	for (0..input.channels) |c| for (0..output.height) |oy| for (0..output.width) |ox| {
		var best: T = -std.math.inf(T);
		var best_index: usize = 0;
		for (0..pool_h) |dy| for (0..pool_w) |dx| {
			const index = (c * input.height + oy * pool_h + dy) * input.width + ox * pool_w + dx;
			if (input.data[index] > best) {
				best = input.data[index];
				best_index = index;
			}
		};
		const out_index = (c * output.height + oy) * output.width + ox;
		output.data[out_index] = best;
		argmax[out_index] = @intCast(best_index);
	};
}

pub fn maxPoolBackward(comptime T: type, grad_output: Tensor(T), argmax: []const u32, grad_input: Tensor(T)) void {
	@memset(grad_input.data[0..grad_input.len()], 0);
	for (grad_output.data[0..grad_output.len()], argmax[0..grad_output.len()]) |g, index| grad_input.data[index] += g;
}

pub fn reluForward(comptime T: type, data: []T) void {
	for (data) |*v| v.* = @max(v.*, 0);
}

/// grad *= (activation > 0), using the post-ReLU activation.
pub fn reluBackward(comptime T: type, activation: []const T, grad: []T) void {
	for (activation, grad) |a, *g| {
		if (a <= 0) g.* = 0;
	}
}

/// Per-time-step affine map: y[t] = W x[t] + b, x is steps x in, W is out x in.
pub fn linearForward(comptime T: type, steps: usize, in_features: usize, out_features: usize, x: []const T, weight: []const T, bias: []const T, y: []T) void {
	for (0..steps) |t| @memcpy(y[t * out_features ..][0..out_features], bias[0..out_features]);
	gemm_mod.gemm(T, .no, .yes, 1, constMatrix(T, x[0 .. steps * in_features], steps, in_features), constMatrix(T, weight[0 .. out_features * in_features], out_features, in_features), 1, matrix(T, y[0 .. steps * out_features], steps, out_features));
}

pub fn linearBackward(comptime T: type, steps: usize, in_features: usize, out_features: usize, x: []const T, weight: []const T, grad_y: []const T, grad_weight: []T, grad_bias: []T, grad_x: ?[]T) void {
	const gy = constMatrix(T, grad_y[0 .. steps * out_features], steps, out_features);
	gemm_mod.gemm(T, .yes, .no, 1, gy, constMatrix(T, x[0 .. steps * in_features], steps, in_features), 1, matrix(T, grad_weight[0 .. out_features * in_features], out_features, in_features));
	for (0..steps) |t| for (0..out_features) |o| {
		grad_bias[o] += grad_y[t * out_features + o];
	};
	if (grad_x) |gx| gemm_mod.gemm(T, .no, .no, 1, gy, constMatrix(T, weight[0 .. out_features * in_features], out_features, in_features), 0, matrix(T, gx[0 .. steps * in_features], steps, in_features));
}

/// Reshape a feature map (C x H x W) into a sequence of W steps with C*H
/// features each, the bridge from the convolutional stack to the per-column classifier.
pub fn mapToSequence(comptime T: type, map: Tensor(T), sequence: []T) void {
	const features = map.channels * map.height;
	for (0..map.channels) |c| for (0..map.height) |y| for (0..map.width) |x| {
		sequence[x * features + c * map.height + y] = map.data[(c * map.height + y) * map.width + x];
	};
}

pub fn sequenceToMap(comptime T: type, sequence: []const T, map: Tensor(T)) void {
	const features = map.channels * map.height;
	for (0..map.channels) |c| for (0..map.height) |y| for (0..map.width) |x| {
		map.data[(c * map.height + y) * map.width + x] = sequence[x * features + c * map.height + y];
	};
}

// ── Tests ───────────────────────────────────────────────────────────

const testing = std.testing;
const allocator = testing.allocator;

fn fillRandom(random: std.Random, buf: []f64) void {
	for (buf) |*v| v.* = random.floatNorm(f64);
}

fn dot(a: []const f64, b: []const f64) f64 {
	var s: f64 = 0;
	for (a, b) |x, y| s += x * y;
	return s;
}

/// Central-difference check: for scalar L = <f(params), probe>, compare the
/// analytic gradient with (L(p+h) - L(p-h)) / 2h for every parameter.
fn expectGradient(params: []f64, analytic: []const f64, context: anytype, comptime lossFn: fn (@TypeOf(context)) f64) !void {
	const h = 1e-5;
	for (params, analytic) |*p, g| {
		const saved = p.*;
		p.* = saved + h;
		const up = lossFn(context);
		p.* = saved - h;
		const down = lossFn(context);
		p.* = saved;
		try testing.expectApproxEqAbs((up - down) / (2 * h), g, 1e-6);
	}
}

test "conv2d forward matches a direct convolution" {
	// 1 input channel 3x3, one 3x3 kernel of ones, zero bias: each output is the
	// sum of its same-padded neighborhood.
	var input_data = [_]f64{ 1, 2, 3, 4, 5, 6, 7, 8, 9 };
	const weight = [_]f64{1} ** 9;
	const bias = [_]f64{0.5};
	var out_data: [9]f64 = undefined;
	const shape: ConvShape = .{ .in_channels = 1, .out_channels = 1, .kernel_h = 3, .kernel_w = 3 };
	var cols: [81]f64 = undefined;
	conv2dForward(f64, shape, .{ .data = &input_data, .channels = 1, .height = 3, .width = 3 }, &weight, &bias, .{ .data = &out_data, .channels = 1, .height = 3, .width = 3 }, &cols);
	try testing.expectEqualSlices(f64, &.{ 12.5, 21.5, 16.5, 27.5, 45.5, 33.5, 24.5, 39.5, 28.5 }, &out_data);
}

test "im2col equals its element-by-element definition, images narrower than the kernel included" {
	var prng = std.Random.DefaultPrng.init(0x1c01);
	const random = prng.random();
	const kernels = [_][2]usize{ .{ 3, 3 }, .{ 1, 5 }, .{ 1, 1 }, .{ 5, 1 }, .{ 1, 3 } };
	for (kernels) |kernel| for (1..3) |channels| for (1..6) |height| for (1..9) |width| {
		const shape: ConvShape = .{ .in_channels = channels, .out_channels = 1, .kernel_h = kernel[0], .kernel_w = kernel[1] };
		const input = try allocator.alloc(f32, channels * height * width);
		defer allocator.free(input);
		for (input) |*v| v.* = random.float(f32) + 0.5;
		const fast = try allocator.alloc(f32, shape.colsLen(height, width));
		defer allocator.free(fast);
		const slow = try allocator.alloc(f32, shape.colsLen(height, width));
		defer allocator.free(slow);
		@memset(fast, std.math.nan(f32));
		const tensor: Tensor(f32) = .{ .data = input, .channels = channels, .height = height, .width = width };
		im2col(f32, shape, tensor, fast);
		im2colReference(f32, shape, tensor, slow);
		try testing.expectEqualSlices(f32, slow, fast);
	};
}

const ConvCase = struct {
	shape: ConvShape,
	input: Tensor(f64),
	weight: []f64,
	bias: []f64,
	output: Tensor(f64),
	cols: []f64,
	probe: []const f64,

	fn lossValue(self: *const ConvCase) f64 {
		conv2dForward(f64, self.shape, self.input, self.weight, self.bias, self.output, self.cols);
		return dot(self.output.data, self.probe);
	}
};

test "conv2d gradients (input, weight, bias) match finite differences" {
	var prng = std.Random.DefaultPrng.init(21);
	const random = prng.random();
	const shape: ConvShape = .{ .in_channels = 2, .out_channels = 3, .kernel_h = 3, .kernel_w = 5 };
	const h = 4;
	const w = 6;
	var input: [2 * h * w]f64 = undefined;
	var weight: [3 * 2 * 3 * 5]f64 = undefined;
	var bias: [3]f64 = undefined;
	var output: [3 * h * w]f64 = undefined;
	var probe: [3 * h * w]f64 = undefined;
	var cols: [2 * 3 * 5 * h * w]f64 = undefined;
	var grad_cols: [cols.len]f64 = undefined;
	for ([_][]f64{ &input, &weight, &bias, &probe }) |buf| fillRandom(random, buf);
	const case: ConvCase = .{
		.shape = shape,
		.input = .{ .data = &input, .channels = 2, .height = h, .width = w },
		.weight = &weight,
		.bias = &bias,
		.output = .{ .data = &output, .channels = 3, .height = h, .width = w },
		.cols = &cols,
		.probe = &probe,
	};
	_ = case.lossValue();
	var grad_w = [_]f64{0} ** weight.len;
	var grad_b = [_]f64{0} ** bias.len;
	var grad_in: [input.len]f64 = undefined;
	conv2dBackward(f64, shape, &weight, .{ .data = &probe, .channels = 3, .height = h, .width = w }, &cols, &grad_w, &grad_b, .{ .data = &grad_in, .channels = 2, .height = h, .width = w }, &grad_cols);
	try expectGradient(&weight, &grad_w, &case, ConvCase.lossValue);
	try expectGradient(&bias, &grad_b, &case, ConvCase.lossValue);
	try expectGradient(&input, &grad_in, &case, ConvCase.lossValue);
}

test "conv2d backward accumulates parameter gradients across calls" {
	const shape: ConvShape = .{ .in_channels = 1, .out_channels = 1, .kernel_h = 1, .kernel_w = 1 };
	var input = [_]f64{ 1, 2 };
	const weight = [_]f64{3};
	var cols: [2]f64 = undefined;
	var grad_cols: [2]f64 = undefined;
	var out: [2]f64 = undefined;
	conv2dForward(f64, shape, .{ .data = &input, .channels = 1, .height = 1, .width = 2 }, &weight, &.{0}, .{ .data = &out, .channels = 1, .height = 1, .width = 2 }, &cols);
	var go = [_]f64{ 1, 1 };
	var gw = [_]f64{10};
	var gb = [_]f64{10};
	conv2dBackward(f64, shape, &weight, .{ .data = &go, .channels = 1, .height = 1, .width = 2 }, &cols, &gw, &gb, null, &grad_cols);
	try testing.expectEqual(@as(f64, 13), gw[0]);
	try testing.expectEqual(@as(f64, 12), gb[0]);
}

test "max pool picks maxima, drops ragged edges and routes gradients" {
	var input = [_]f64{
		1, 5, 2, 0, 9,
		3, 4, 8, 1, 9,
		7, 7, 7, 7, 7,
	};
	var out: [2]f64 = undefined;
	var argmax: [2]u32 = undefined;
	maxPoolForward(f64, .{ .data = &input, .channels = 1, .height = 3, .width = 5 }, 2, 2, .{ .data = &out, .channels = 1, .height = 1, .width = 2 }, &argmax);
	try testing.expectEqualSlices(f64, &.{ 5, 8 }, &out);
	var grad_out = [_]f64{ 10, 20 };
	var grad_in = [_]f64{0} ** 15;
	maxPoolBackward(f64, .{ .data = &grad_out, .channels = 1, .height = 1, .width = 2 }, &argmax, .{ .data = &grad_in, .channels = 1, .height = 3, .width = 5 });
	try testing.expectEqual(@as(f64, 10), grad_in[1]);
	try testing.expectEqual(@as(f64, 20), grad_in[7]);
	var total: f64 = 0;
	for (grad_in) |g| total += g;
	try testing.expectEqual(@as(f64, 30), total);
}

test "max pool over channels and a (2,1) window" {
	var input = [_]f64{ 1, 2, 3, 4, 8, 7, 6, 5 }; // 2 channels of 2x2
	var out: [4]f64 = undefined;
	var argmax: [4]u32 = undefined;
	maxPoolForward(f64, .{ .data = &input, .channels = 2, .height = 2, .width = 2 }, 2, 1, .{ .data = &out, .channels = 2, .height = 1, .width = 2 }, &argmax);
	try testing.expectEqualSlices(f64, &.{ 3, 4, 8, 7 }, &out);
}

test "relu and its gradient mask" {
	var data = [_]f64{ -1, 0, 2, -3, 4 };
	reluForward(f64, &data);
	try testing.expectEqualSlices(f64, &.{ 0, 0, 2, 0, 4 }, &data);
	var grad = [_]f64{ 1, 1, 1, 1, 1 };
	reluBackward(f64, &data, &grad);
	try testing.expectEqualSlices(f64, &.{ 0, 0, 1, 0, 1 }, &grad);
}

const LinearCase = struct {
	x: []f64,
	weight: []f64,
	bias: []f64,
	y: []f64,
	probe: []const f64,

	fn lossValue(self: *const LinearCase) f64 {
		linearForward(f64, 4, 3, 5, self.x, self.weight, self.bias, self.y);
		return dot(self.y, self.probe);
	}
};

test "linear gradients match finite differences" {
	var prng = std.Random.DefaultPrng.init(8);
	const random = prng.random();
	var x: [4 * 3]f64 = undefined;
	var weight: [5 * 3]f64 = undefined;
	var bias: [5]f64 = undefined;
	var y: [4 * 5]f64 = undefined;
	var probe: [4 * 5]f64 = undefined;
	for ([_][]f64{ &x, &weight, &bias, &probe }) |buf| fillRandom(random, buf);
	const case: LinearCase = .{ .x = &x, .weight = &weight, .bias = &bias, .y = &y, .probe = &probe };
	_ = case.lossValue();
	var gw = [_]f64{0} ** weight.len;
	var gb = [_]f64{0} ** bias.len;
	var gx: [x.len]f64 = undefined;
	linearBackward(f64, 4, 3, 5, &x, &weight, &probe, &gw, &gb, &gx);
	try expectGradient(&weight, &gw, &case, LinearCase.lossValue);
	try expectGradient(&bias, &gb, &case, LinearCase.lossValue);
	try expectGradient(&x, &gx, &case, LinearCase.lossValue);
}

test "map to sequence and back is identity; feature order is channel-major" {
	var map_data: [2 * 3 * 4]f64 = undefined;
	for (&map_data, 0..) |*v, i| v.* = @floatFromInt(i);
	const map: Tensor(f64) = .{ .data = &map_data, .channels = 2, .height = 3, .width = 4 };
	var seq: [24]f64 = undefined;
	mapToSequence(f64, map, &seq);
	// Step 1 features: channel 0 rows 0..2 at x=1, then channel 1.
	try testing.expectEqualSlices(f64, &.{ 1, 5, 9, 13, 17, 21 }, seq[6..12]);
	var back: [24]f64 = undefined;
	sequenceToMap(f64, &seq, .{ .data = &back, .channels = 2, .height = 3, .width = 4 });
	try testing.expectEqualSlices(f64, &map_data, &back);
}
