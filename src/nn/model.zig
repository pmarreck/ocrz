//! Line recognizer: a stack of same-padded convolutions, ReLUs and max pools
//! over a grayscale text line, folded into one feature column per horizontal
//! step and scored per class for CTC. Because folding height into channels is
//! free in channels-height-width layout and a per-step linear map is a 1x1
//! convolution, every learned layer is a conv2d.
const std = @import("std");
const Allocator = std.mem.Allocator;
const layers = @import("layers.zig");
const ctc = @import("ctc.zig");

pub const Layer = union(enum) {
	conv: layers.ConvShape,
	relu,
	pool: struct { h: usize, w: usize },
	/// Reinterpret C x H x W as (C*H) x 1 x W.
	fold,
};

/// Default architecture for 32-pixel-high lines: 4x horizontal downsampling,
/// so one CTC frame per 4 input columns. `classes` includes the blank.
/// Heights: 32 -> 16 -> 8 -> 4 -> 2, folded to 128*2 = 256 features per frame.
pub fn defaultArchitecture(comptime classes: usize) [20]Layer {
	return .{
		.{ .conv = .{ .in_channels = 1, .out_channels = 32, .kernel_h = 3, .kernel_w = 3 } }, .relu, .{ .pool = .{ .h = 2, .w = 2 } },
		.{ .conv = .{ .in_channels = 32, .out_channels = 64, .kernel_h = 3, .kernel_w = 3 } }, .relu, .{ .pool = .{ .h = 2, .w = 2 } },
		.{ .conv = .{ .in_channels = 64, .out_channels = 96, .kernel_h = 3, .kernel_w = 3 } }, .relu,
		.{ .conv = .{ .in_channels = 96, .out_channels = 96, .kernel_h = 3, .kernel_w = 3 } }, .relu, .{ .pool = .{ .h = 2, .w = 1 } },
		.{ .conv = .{ .in_channels = 96, .out_channels = 128, .kernel_h = 3, .kernel_w = 3 } }, .relu, .{ .pool = .{ .h = 2, .w = 1 } },
		.fold,
		.{ .conv = .{ .in_channels = 256, .out_channels = 256, .kernel_h = 1, .kernel_w = 5 } }, .relu,
		.{ .conv = .{ .in_channels = 256, .out_channels = 256, .kernel_h = 1, .kernel_w = 5 } }, .relu,
		.{ .conv = .{ .in_channels = 256, .out_channels = classes, .kernel_h = 1, .kernel_w = 1 } },
	};
}

/// Architecture v2: as the default but with one CTC frame per 2 input columns
/// (second pool is 2x1), giving repeated narrow characters room for the blank
/// that CTC needs between them. Parameter shapes match the default exactly.
pub fn denseFramesArchitecture(comptime classes: usize) [20]Layer {
	var arch = defaultArchitecture(classes);
	arch[5] = .{ .pool = .{ .h = 2, .w = 1 } };
	return arch;
}

/// Architecture v3: the default with a third 1x5 temporal convolution, which
/// widens each frame's context from about 40 to about 56 input columns.
pub fn wideContextArchitecture(comptime classes: usize) [22]Layer {
	const base = defaultArchitecture(classes);
	return base[0..19].* ++ [_]Layer{ .{ .conv = .{ .in_channels = 256, .out_channels = 256, .kernel_h = 1, .kernel_w = 5 } }, .relu } ++ base[19..20].*;
}

/// Widths and depth of the default layout, for scaling sweeps (model size vs accuracy vs speed).
pub const Scale = struct {
	/// Output channels of the five 3x3 convolutions.
	convs: [5]usize,
	/// Channels of each 1x5 temporal convolution after the fold.
	temporal: usize,
	temporal_layers: usize,
	/// Feature rows left after the pools (16x vertically) and folded into
	/// channels: 2 for a 32-pixel input, 3 for 48, 4 for 64.
	rows: usize = 2,
};

/// The default architecture's layout (same pools, so the same 4x frame rate)
/// with every width and the number of temporal convolutions set by `scale`.
pub fn scaledArchitecture(comptime classes: usize, comptime scale: Scale) [16 + 2 * scale.temporal_layers]Layer {
	const c = scale.convs;
	const folded = c[4] * scale.rows;
	var arch: [16 + 2 * scale.temporal_layers]Layer = undefined;
	const head = [_]Layer{
		.{ .conv = .{ .in_channels = 1, .out_channels = c[0], .kernel_h = 3, .kernel_w = 3 } }, .relu, .{ .pool = .{ .h = 2, .w = 2 } },
		.{ .conv = .{ .in_channels = c[0], .out_channels = c[1], .kernel_h = 3, .kernel_w = 3 } }, .relu, .{ .pool = .{ .h = 2, .w = 2 } },
		.{ .conv = .{ .in_channels = c[1], .out_channels = c[2], .kernel_h = 3, .kernel_w = 3 } }, .relu,
		.{ .conv = .{ .in_channels = c[2], .out_channels = c[3], .kernel_h = 3, .kernel_w = 3 } }, .relu, .{ .pool = .{ .h = 2, .w = 1 } },
		.{ .conv = .{ .in_channels = c[3], .out_channels = c[4], .kernel_h = 3, .kernel_w = 3 } }, .relu, .{ .pool = .{ .h = 2, .w = 1 } },
		.fold,
	};
	@memcpy(arch[0..head.len], &head);
	var in = folded;
	for (0..scale.temporal_layers) |i| {
		arch[head.len + 2 * i] = .{ .conv = .{ .in_channels = in, .out_channels = scale.temporal, .kernel_h = 1, .kernel_w = 5 } };
		arch[head.len + 2 * i + 1] = .relu;
		in = scale.temporal;
	}
	arch[arch.len - 1] = .{ .conv = .{ .in_channels = in, .out_channels = classes, .kernel_h = 1, .kernel_w = 1 } };
	return arch;
}

pub const Shape = struct { channels: usize, height: usize, width: usize };

/// The line height an architecture reads: the pools' vertical factor times the
/// rows its fold turns into channels (the first convolution after the fold
/// reads channels x rows). Every recognizer, sampler and trainer sizes lines
/// by this, so a model file's architecture id fixes its input height.
pub fn inputHeight(architecture: []const Layer) u32 {
	var pooled: usize = 1;
	var channels: usize = 1;
	var folded = false;
	for (architecture) |layer| switch (layer) {
		.conv => |c| {
			if (folded) return @intCast(pooled * (c.in_channels / channels));
			channels = c.out_channels;
		},
		.pool => |p| pooled *= p.h,
		.fold => folded = true,
		.relu => {},
	};
	return @intCast(pooled);
}

fn layerOutput(layer: Layer, s: Shape) error{InvalidShape}!Shape {
	return switch (layer) {
		.conv => |c| if (s.channels != c.in_channels) error.InvalidShape else .{ .channels = c.out_channels, .height = s.height, .width = s.width },
		.relu => s,
		// Height must divide exactly (fixed input height); width may be ragged.
		.pool => |p| if (s.height % p.h != 0 or s.width < p.w) error.InvalidShape else .{ .channels = s.channels, .height = s.height / p.h, .width = s.width / p.w },
		.fold => .{ .channels = s.channels * s.height, .height = 1, .width = s.width },
	};
}

/// Shape after each layer for an input of the given height and width.
pub fn outputShape(architecture: []const Layer, input: Shape) error{InvalidShape}!Shape {
	var s = input;
	for (architecture) |layer| s = try layerOutput(layer, s);
	return s;
}

/// Total parameter count (weights then biases for each conv, in order).
pub fn parameterCount(architecture: []const Layer) usize {
	var total: usize = 0;
	for (architecture) |layer| switch (layer) {
		.conv => |c| total += c.weightLen() + c.out_channels,
		else => {},
	};
	return total;
}

/// He-normal initialization for weights (std = sqrt(2 / fan_in)), zero biases.
pub fn initParameters(comptime T: type, architecture: []const Layer, random: std.Random, params: []T) void {
	var offset: usize = 0;
	for (architecture) |layer| switch (layer) {
		.conv => |c| {
			const fan_in: f64 = @floatFromInt(c.in_channels * c.kernel_h * c.kernel_w);
			const scale = @sqrt(2.0 / fan_in);
			for (params[offset..][0..c.weightLen()]) |*w| w.* = @floatCast(random.floatNorm(f64) * scale);
			offset += c.weightLen();
			@memset(params[offset..][0..c.out_channels], 0);
			offset += c.out_channels;
		},
		else => {},
	};
}

/// Per-sample activations and scratch kept between forward and backward.
pub fn Trace(comptime T: type) type {
	return struct {
		const Self = @This();
		arena: std.heap.ArenaAllocator,
		/// activations[i] is the input to layer i; activations[len] is the output.
		/// ReLU runs in place, so a conv's output buffer holds post-ReLU values.
		activations: []layers.Tensor(T),
		/// im2col of each conv layer's input (empty slice for other layers).
		cols: [][]T,
		/// Max-pool argmax per pool layer (empty slice for other layers).
		argmax: [][]u32,

		pub fn deinit(self: *Self) void {
			self.arena.deinit();
		}
	};
}

/// Forward pass for one line image (height x width pixels, 0 = paper, 1 = ink).
/// Returns per-frame logits (frames x classes) inside the trace.
pub fn forward(comptime T: type, allocator: Allocator, architecture: []const Layer, params: []const T, pixels: []const T, height: usize, width: usize) (Allocator.Error || error{InvalidShape})!Trace(T) {
	_ = try outputShape(architecture, .{ .channels = 1, .height = height, .width = width });
	var trace: Trace(T) = .{ .arena = std.heap.ArenaAllocator.init(allocator), .activations = undefined, .cols = undefined, .argmax = undefined };
	errdefer trace.deinit();
	const arena = trace.arena.allocator();
	trace.activations = try arena.alloc(layers.Tensor(T), architecture.len + 1);
	trace.cols = try arena.alloc([]T, architecture.len);
	trace.argmax = try arena.alloc([]u32, architecture.len);
	trace.activations[0] = .{ .data = try arena.dupe(T, pixels[0 .. height * width]), .channels = 1, .height = height, .width = width };

	var offset: usize = 0;
	for (architecture, 0..) |layer, i| {
		const input = trace.activations[i];
		trace.cols[i] = &.{};
		trace.argmax[i] = &.{};
		const s = layerOutput(layer, .{ .channels = input.channels, .height = input.height, .width = input.width }) catch unreachable;
		switch (layer) {
			.conv => |c| {
				const out: layers.Tensor(T) = .{ .data = try arena.alloc(T, s.channels * s.height * s.width), .channels = s.channels, .height = s.height, .width = s.width };
				trace.cols[i] = try arena.alloc(T, c.colsLen(input.height, input.width));
				const weight = params[offset..][0..c.weightLen()];
				const bias = params[offset + c.weightLen() ..][0..c.out_channels];
				offset += c.weightLen() + c.out_channels;
				layers.conv2dForward(T, c, input, weight, bias, out, trace.cols[i]);
				trace.activations[i + 1] = out;
			},
			.relu => {
				layers.reluForward(T, input.data[0..input.len()]);
				trace.activations[i + 1] = input;
			},
			.pool => |p| {
				const out: layers.Tensor(T) = .{ .data = try arena.alloc(T, s.channels * s.height * s.width), .channels = s.channels, .height = s.height, .width = s.width };
				trace.argmax[i] = try arena.alloc(u32, out.len());
				layers.maxPoolForward(T, input, p.h, p.w, out, trace.argmax[i]);
				trace.activations[i + 1] = out;
			},
			.fold => trace.activations[i + 1] = .{ .data = input.data, .channels = s.channels, .height = 1, .width = s.width },
		}
	}
	return trace;
}

/// Logits as frames x classes (transposed from the final classes x 1 x frames map).
pub fn logits(comptime T: type, allocator: Allocator, trace: *const Trace(T)) Allocator.Error![]T {
	const out = trace.activations[trace.activations.len - 1];
	const result = try allocator.alloc(T, out.channels * out.width);
	for (0..out.channels) |k| for (0..out.width) |t| {
		result[t * out.channels + k] = out.data[k * out.width + t];
	};
	return result;
}


/// Reusable buffers for infer, grown as needed (from `allocator`) and kept
/// between calls, so a worker reading many lines allocates (and faults in)
/// them once.
pub fn InferScratch(comptime T: type) type {
	return struct {
		const Self = @This();
		allocator: Allocator,
		ping: []T = &.{},
		pong: []T = &.{},
		cols: []T = &.{},
		argmax: []u32 = &.{},

		pub fn init(allocator: Allocator) Self {
			return .{ .allocator = allocator };
		}

		pub fn deinit(self: *Self) void {
			self.allocator.free(self.ping);
			self.allocator.free(self.pong);
			self.allocator.free(self.cols);
			self.allocator.free(self.argmax);
			self.* = .{ .allocator = self.allocator };
		}

		fn grow(comptime E: type, allocator: Allocator, buf: *[]E, len: usize) Allocator.Error![]E {
			if (buf.len < len) {
				allocator.free(buf.*);
				buf.* = &.{};
				buf.* = try allocator.alloc(E, len);
			}
			return buf.*[0..len];
		}
	};
}

/// Inference-only forward pass: the same layer computations as forward, so
/// the same logits (frames x classes, caller owns), without keeping every
/// layer's activations, im2col buffers and pool argmax for backward. Two
/// ping-pong activation buffers and one im2col and argmax buffer, all in
/// `scratch`, serve every layer; only the result comes from `allocator`.
pub fn infer(comptime T: type, allocator: Allocator, scratch: *InferScratch(T), architecture: []const Layer, params: []const T, pixels: []const T, height: usize, width: usize) (Allocator.Error || error{InvalidShape})![]T {
	var s: Shape = .{ .channels = 1, .height = height, .width = width };
	var largest: usize = height * width;
	var largest_cols: usize = 0;
	var largest_pool: usize = 0;
	for (architecture) |layer| {
		const out = try layerOutput(layer, s);
		switch (layer) {
			.conv => |c| largest_cols = @max(largest_cols, c.colsLen(s.height, s.width)),
			.pool => largest_pool = @max(largest_pool, out.channels * out.height * out.width),
			else => {},
		}
		largest = @max(largest, out.channels * out.height * out.width);
		s = out;
	}
	const Scratch = InferScratch(T);
	var current_buf = try Scratch.grow(T, scratch.allocator, &scratch.ping, largest);
	var other_buf = try Scratch.grow(T, scratch.allocator, &scratch.pong, largest);
	const cols = try Scratch.grow(T, scratch.allocator, &scratch.cols, largest_cols);
	const argmax = try Scratch.grow(u32, scratch.allocator, &scratch.argmax, largest_pool);
	@memcpy(current_buf[0 .. height * width], pixels[0 .. height * width]);
	var current: layers.Tensor(T) = .{ .data = current_buf[0 .. height * width], .channels = 1, .height = height, .width = width };

	var offset: usize = 0;
	for (architecture) |layer| {
		const o = layerOutput(layer, .{ .channels = current.channels, .height = current.height, .width = current.width }) catch unreachable;
		switch (layer) {
			.conv => |c| {
				const out: layers.Tensor(T) = .{ .data = other_buf[0 .. o.channels * o.height * o.width], .channels = o.channels, .height = o.height, .width = o.width };
				const weight = params[offset..][0..c.weightLen()];
				const bias = params[offset + c.weightLen() ..][0..c.out_channels];
				offset += c.weightLen() + c.out_channels;
				layers.conv2dForward(T, c, current, weight, bias, out, cols[0..c.colsLen(current.height, current.width)]);
				std.mem.swap([]T, &current_buf, &other_buf);
				current = out;
			},
			.relu => layers.reluForward(T, current.data[0..current.len()]),
			.pool => |p| {
				const out: layers.Tensor(T) = .{ .data = other_buf[0 .. o.channels * o.height * o.width], .channels = o.channels, .height = o.height, .width = o.width };
				layers.maxPoolForward(T, current, p.h, p.w, out, argmax[0..out.len()]);
				std.mem.swap([]T, &current_buf, &other_buf);
				current = out;
			},
			.fold => current = .{ .data = current.data, .channels = o.channels, .height = 1, .width = o.width },
		}
	}
	const result = try allocator.alloc(T, current.channels * current.width);
	for (0..current.channels) |k| for (0..current.width) |t| {
		result[t * current.channels + k] = current.data[k * current.width + t];
	};
	return result;
}

/// Backpropagate d(loss)/d(logits) (frames x classes) through the trace,
/// accumulating parameter gradients into `grad_params`.
pub fn backward(comptime T: type, architecture: []const Layer, params: []const T, trace: *Trace(T), grad_logits: []const T, grad_params: []T) Allocator.Error!void {
	const arena = trace.arena.allocator();
	const last = trace.activations[architecture.len];
	var grad: layers.Tensor(T) = .{ .data = try arena.alloc(T, last.len()), .channels = last.channels, .height = last.height, .width = last.width };
	for (0..last.channels) |k| for (0..last.width) |t| {
		grad.data[k * last.width + t] = grad_logits[t * last.channels + k];
	};

	// Parameter offsets of each conv, found by a forward scan.
	const offsets = try arena.alloc(usize, architecture.len);
	var offset: usize = 0;
	for (architecture, 0..) |layer, i| switch (layer) {
		.conv => |c| {
			offsets[i] = offset;
			offset += c.weightLen() + c.out_channels;
		},
		else => offsets[i] = 0,
	};

	var i = architecture.len;
	while (i > 0) {
		i -= 1;
		const input = trace.activations[i];
		switch (architecture[i]) {
			.conv => |c| {
				const o = offsets[i];
				const weight = params[o..][0..c.weightLen()];
				const grad_input: ?layers.Tensor(T) = if (i == 0) null else .{ .data = try arena.alloc(T, input.len()), .channels = input.channels, .height = input.height, .width = input.width };
				const grad_cols: []T = if (i == 0) &.{} else try arena.alloc(T, trace.cols[i].len);
				layers.conv2dBackward(T, c, weight, grad, trace.cols[i], grad_params[o..][0..c.weightLen()], grad_params[o + c.weightLen() ..][0..c.out_channels], grad_input, grad_cols);
				if (grad_input) |gi| grad = gi;
			},
			.relu => layers.reluBackward(T, trace.activations[i + 1].data[0..grad.len()], grad.data[0..grad.len()]),
			.pool => {
				const gi: layers.Tensor(T) = .{ .data = try arena.alloc(T, input.len()), .channels = input.channels, .height = input.height, .width = input.width };
				layers.maxPoolBackward(T, grad, trace.argmax[i], gi);
				grad = gi;
			},
			.fold => grad = .{ .data = grad.data, .channels = input.channels, .height = input.height, .width = input.width },
		}
	}
}

// ── Tests ───────────────────────────────────────────────────────────

const testing = std.testing;

const tiny = [_]Layer{
	.{ .conv = .{ .in_channels = 1, .out_channels = 3, .kernel_h = 3, .kernel_w = 3 } }, .relu, .{ .pool = .{ .h = 2, .w = 2 } },
	.{ .conv = .{ .in_channels = 3, .out_channels = 4, .kernel_h = 3, .kernel_w = 3 } }, .relu, .{ .pool = .{ .h = 2, .w = 1 } },
	.fold,
	.{ .conv = .{ .in_channels = 8, .out_channels = 4, .kernel_h = 1, .kernel_w = 3 } },
};

test "default architecture maps 32 x W lines to W/4 frames of class scores" {
	const arch = defaultArchitecture(100);
	const out = try outputShape(&arch, .{ .channels = 1, .height = 32, .width = 400 });
	try testing.expectEqual(Shape{ .channels = 100, .height = 1, .width = 100 }, out);
	try testing.expectError(error.InvalidShape, outputShape(&arch, .{ .channels = 1, .height = 30, .width = 400 }));
	try testing.expectError(error.InvalidShape, outputShape(&arch, .{ .channels = 2, .height = 32, .width = 400 }));
	const count = parameterCount(&arch);
	try testing.expect(count > 800_000 and count < 1_100_000);
}

test "parameter count is weights plus biases of every conv" {
	try testing.expectEqual(@as(usize, (27 + 3) + (108 + 4) + (96 + 4)), parameterCount(&tiny));
}

test "He initialization has the right scale and zero biases" {
	const arch = [_]Layer{.{ .conv = .{ .in_channels = 50, .out_channels = 40, .kernel_h = 3, .kernel_w = 3 } }};
	var params: [50 * 40 * 9 + 40]f64 = undefined;
	var prng = std.Random.DefaultPrng.init(1);
	initParameters(f64, &arch, prng.random(), &params);
	var sum_sq: f64 = 0;
	for (params[0 .. 50 * 40 * 9]) |p| sum_sq += p * p;
	const variance = sum_sq / (50 * 40 * 9);
	try testing.expectApproxEqRel(@as(f64, 2.0 / 450.0), variance, 0.08);
	for (params[50 * 40 * 9 ..]) |b| try testing.expectEqual(@as(f64, 0), b);
}

fn ctcLossOf(arch: []const Layer, params: []const f64, pixels: []const f64, height: usize, width: usize, labels: []const u32) !f64 {
	var trace = try forward(f64, testing.allocator, arch, params, pixels, height, width);
	defer trace.deinit();
	const scores = try logits(f64, testing.allocator, &trace);
	defer testing.allocator.free(scores);
	const shape = try outputShape(arch, .{ .channels = 1, .height = height, .width = width });
	return ctc.loss(f64, testing.allocator, scores, shape.width, shape.channels, labels, null);
}

test "end-to-end model + CTC gradient matches finite differences" {
	var prng = std.Random.DefaultPrng.init(31);
	const random = prng.random();
	const height = 8;
	const width = 12;
	const labels = [_]u32{ 1, 3 };
	const params = try testing.allocator.alloc(f64, parameterCount(&tiny));
	defer testing.allocator.free(params);
	initParameters(f64, &tiny, random, params);
	for (params) |*p| p.* += random.floatNorm(f64) * 0.1; // nonzero biases too
	var pixels: [height * width]f64 = undefined;
	for (&pixels) |*p| p.* = random.float(f64);

	var trace = try forward(f64, testing.allocator, &tiny, params, &pixels, height, width);
	defer trace.deinit();
	const scores = try logits(f64, testing.allocator, &trace);
	defer testing.allocator.free(scores);
	const grad_scores = try testing.allocator.alloc(f64, scores.len);
	defer testing.allocator.free(grad_scores);
	_ = try ctc.loss(f64, testing.allocator, scores, width / 2, 4, &labels, grad_scores);
	const grad = try testing.allocator.alloc(f64, params.len);
	defer testing.allocator.free(grad);
	@memset(grad, 0);
	try backward(f64, &tiny, params, &trace, grad_scores, grad);

	const h = 1e-5;
	for (params, grad) |*p, g| {
		const saved = p.*;
		p.* = saved + h;
		const up = try ctcLossOf(&tiny, params, &pixels, height, width, &labels);
		p.* = saved - h;
		const down = try ctcLossOf(&tiny, params, &pixels, height, width, &labels);
		p.* = saved;
		// ReLU and max-pool kinks make a few probes non-smooth; tolerance covers smooth ones.
		try testing.expectApproxEqAbs((up - down) / (2 * h), g, 1e-5);
	}
}

test "a tiny model learns to read one synthetic line (overfit sanity check)" {
	var prng = std.Random.DefaultPrng.init(2026);
	const random = prng.random();
	const height = 8;
	const width = 24;
	// Three vertical bars of different widths stand in for three "characters".
	var pixels = [_]f32{0} ** (height * width);
	for (0..height) |y| {
		for (2..4) |x| pixels[y * width + x] = 1;
		for (9..13) |x| pixels[y * width + x] = 1;
		for (18..19) |x| pixels[y * width + x] = 1;
	}
	const labels = [_]u32{ 1, 2, 3 };
	const params = try testing.allocator.alloc(f32, parameterCount(&tiny));
	defer testing.allocator.free(params);
	initParameters(f32, &tiny, random, params);
	const grad = try testing.allocator.alloc(f32, params.len);
	defer testing.allocator.free(grad);
	var first_loss: f32 = 0;
	var last_loss: f32 = 0;
	for (0..400) |step| {
		var trace = try forward(f32, testing.allocator, &tiny, params, &pixels, height, width);
		defer trace.deinit();
		const scores = try logits(f32, testing.allocator, &trace);
		defer testing.allocator.free(scores);
		const grad_scores = try testing.allocator.alloc(f32, scores.len);
		defer testing.allocator.free(grad_scores);
		last_loss = try ctc.loss(f32, testing.allocator, scores, width / 2, 4, &labels, grad_scores);
		if (step == 0) first_loss = last_loss;
		@memset(grad, 0);
		try backward(f32, &tiny, params, &trace, grad_scores, grad);
		for (params, grad) |*p, g| p.* -= 0.05 * g;
	}
	try testing.expect(last_loss < first_loss * 0.1);
	var trace = try forward(f32, testing.allocator, &tiny, params, &pixels, height, width);
	defer trace.deinit();
	const scores = try logits(f32, testing.allocator, &trace);
	defer testing.allocator.free(scores);
	const decoded = try ctc.greedyDecode(testing.allocator, f32, scores, width / 2, 4);
	defer testing.allocator.free(decoded);
	try testing.expectEqualSlices(u32, &labels, decoded);
}

test "architecture v2 doubles the CTC frame rate with identical parameter shapes" {
	const v1 = defaultArchitecture(100);
	const v2 = denseFramesArchitecture(100);
	const out = try outputShape(&v2, .{ .channels = 1, .height = 32, .width = 400 });
	try testing.expectEqual(Shape{ .channels = 100, .height = 1, .width = 200 }, out);
	try testing.expectEqual(parameterCount(&v1), parameterCount(&v2));
}

test "a scaled architecture at the default widths and depth is the default architecture" {
	const scaled = scaledArchitecture(100, .{ .convs = .{ 32, 64, 96, 96, 128 }, .temporal = 256, .temporal_layers = 2 });
	try testing.expectEqualSlices(Layer, &defaultArchitecture(100), &scaled);
}

test "scaled architectures keep the frame rate; doubling every width about quadruples parameters" {
	const base = scaledArchitecture(100, .{ .convs = .{ 32, 64, 96, 96, 128 }, .temporal = 256, .temporal_layers = 2 });
	const wide = scaledArchitecture(100, .{ .convs = .{ 64, 128, 192, 192, 256 }, .temporal = 512, .temporal_layers = 2 });
	const deep = scaledArchitecture(100, .{ .convs = .{ 32, 64, 96, 96, 128 }, .temporal = 256, .temporal_layers = 4 });
	for ([_][]const Layer{ &base, &wide, &deep }) |arch| {
		const out = try outputShape(arch, .{ .channels = 1, .height = 32, .width = 400 });
		try testing.expectEqual(Shape{ .channels = 100, .height = 1, .width = 100 }, out);
	}
	const ratio = @as(f64, @floatFromInt(parameterCount(&wide))) / @as(f64, @floatFromInt(parameterCount(&base)));
	try testing.expect(ratio > 3.5 and ratio < 4.1);
	try testing.expectEqual(parameterCount(&base) + 2 * (256 * 256 * 5 + 256), parameterCount(&deep));
}

test "an architecture's input height follows from its pools and fold; taller variants fold more rows" {
	try testing.expectEqual(@as(u32, 32), inputHeight(&defaultArchitecture(100)));
	try testing.expectEqual(@as(u32, 32), inputHeight(&denseFramesArchitecture(100)));
	try testing.expectEqual(@as(u32, 32), inputHeight(&wideContextArchitecture(100)));
	const widths: Scale = .{ .convs = .{ 32, 64, 96, 96, 128 }, .temporal = 256, .temporal_layers = 2 };
	const tall: Scale = .{ .convs = widths.convs, .temporal = widths.temporal, .temporal_layers = widths.temporal_layers, .rows = 3 };
	const a48 = scaledArchitecture(100, tall);
	try testing.expectEqual(@as(u32, 48), inputHeight(&a48));
	const out = try outputShape(&a48, .{ .channels = 1, .height = 48, .width = 600 });
	try testing.expectEqual(Shape{ .channels = 100, .height = 1, .width = 150 }, out);
	try testing.expectError(error.InvalidShape, outputShape(&a48, .{ .channels = 1, .height = 32, .width = 600 }));
	// Only the first temporal convolution grows: it reads 3 rows of channels instead of 2.
	try testing.expectEqual(parameterCount(&scaledArchitecture(100, widths)) + 128 * 256 * 5, parameterCount(&a48));
}

test "infer returns exactly the logits forward and logits return" {
	var prng = std.Random.DefaultPrng.init(5);
	const random = prng.random();
	inline for (.{ defaultArchitecture(12), denseFramesArchitecture(12), wideContextArchitecture(12) }) |arch| {
		const params = try testing.allocator.alloc(f32, parameterCount(&arch));
		defer testing.allocator.free(params);
		initParameters(f32, &arch, random, params);
		for ([_]usize{ 8, 33, 120 }) |width| {
			const pixels = try testing.allocator.alloc(f32, 32 * width);
			defer testing.allocator.free(pixels);
			for (pixels) |*p| p.* = random.float(f32);
			var trace = try forward(f32, testing.allocator, &arch, params, pixels, 32, width);
			defer trace.deinit();
			const expected = try logits(f32, testing.allocator, &trace);
			defer testing.allocator.free(expected);
			var scratch: InferScratch(f32) = .init(testing.allocator);
			defer scratch.deinit();
			const actual = try infer(f32, testing.allocator, &scratch, &arch, params, pixels, 32, width);
			defer testing.allocator.free(actual);
			try testing.expectEqualSlices(f32, expected, actual);
		}
	}
}
