//! GPU training engine: forward and backward passes of an ocrz recognizer for a
//! whole batch at once. Lines are packed side by side into one wide 32-pixel
//! image with separator columns that are re-zeroed after every convolution,
//! which reproduces per-sample zero padding exactly (separators are wider than
//! any kernel's reach at every resolution, and sample widths and offsets are
//! multiples of the network's total width downsampling). CTC runs on the CPU
//! from downloaded logits; parameter gradients accumulate on the device.
const std = @import("std");
const Allocator = std.mem.Allocator;
const ocrz = @import("ocrz");
const cuda = @import("cuda");
const model = ocrz.model;
const Layer = model.Layer;
const Buffer = cuda.Buffer;

pub const Sample = struct {
	/// Ink intensities, line_height rows by `width` columns.
	pixels: []const f32,
	/// Must be a multiple of `widthFactor(architecture)`.
	width: u32,
	labels: []const u32,
};

/// Zero columns between packed samples, in input pixels.
pub const separator: u32 = 16;

const max_splits = 64;
/// Enough thread blocks to fill an RTX 3080 Ti-class GPU several times over.
const target_blocks = 512;
/// Shortest depth chunk worth a split of its own.
const min_split_depth = 1024;

/// Split-K factor for an m x n output with depth k: the 64x64-tile GEMM
/// launches only ceil(m/64)*ceil(n/64) blocks, too few for weight gradients.
fn splitsFor(m: u32, n: u32, k: u32) u32 {
	const tiles = ((m + 63) / 64) * ((n + 63) / 64);
	return @max(1, @min(max_splits, target_blocks / tiles, k / min_split_depth));
}

/// Total horizontal downsampling of an architecture (product of pool widths).
pub fn widthFactor(architecture: []const Layer) u32 {
	var f: u32 = 1;
	for (architecture) |layer| switch (layer) {
		.pool => |p| f *= @intCast(p.w),
		else => {},
	};
	return f;
}

pub const Engine = struct {
	ctx: *cuda.Context,
	architecture: []const Layer,
	params: Buffer,
	grads: Buffer,
	capacity: u32,
	offsets: []usize,
	/// activations[i] is the input to layer i (ReLU and fold alias their input).
	activations: []Buffer,
	cols: []Buffer,
	argmax: []Buffer,
	masks: []Buffer,
	/// Device buffers this engine allocated (aliases excluded), for deinit.
	owned: std.ArrayList(Buffer),
	grad_a: Buffer,
	grad_b: Buffer,
	grad_cols: Buffer,
	/// Split-K partial products for weight gradients.
	split_workspace: Buffer,
	factor: u32,

	/// Host threads for the per-sample CTC between the forward and backward passes.
	ctc_threads: usize = 1,
	/// One scratch arena per CTC thread, kept across steps to avoid mmap churn.
	ctc_arenas: std.ArrayList(std.heap.ArenaAllocator) = .empty,

	/// Per-sample CTC loss and logit gradients over the downloaded classes x
	/// frames map, striped across threads; each sample writes only its own frames.
	const CtcJob = struct {
		samples: []const Sample,
		starts: []const u32,
		factor: u32,
		frames: usize,
		map: []const f32,
		grad_map: []f32,
		losses: []f64,
		arenas: []std.heap.ArenaAllocator,
		failed: std.atomic.Value(bool) = .init(false),

		fn run(self: *CtcJob, first: usize, stride: usize) void {
			var i = first;
			while (i < self.samples.len) : (i += stride) {
				self.lossOne(self.arenas[first].allocator(), i) catch self.failed.store(true, .monotonic);
				_ = self.arenas[first].reset(.retain_capacity);
			}
		}

		fn lossOne(self: *CtcJob, gpa: Allocator, i: usize) !void {
			const classes = ocrz.charset.class_count;
			const f0 = self.starts[i] / self.factor;
			const n = self.samples[i].width / self.factor;
			const scores = self.map[f0 * classes ..][0 .. n * classes];
			const grad_scores = self.grad_map[f0 * classes ..][0 .. n * classes];
			self.losses[i] = try ocrz.ctc.loss(f32, gpa, scores, n, classes, self.samples[i].labels, grad_scores);
		}
	};

	fn shapeAt(architecture: []const Layer, layers: usize, width: u32) model.Shape {
		return model.outputShape(architecture[0..layers], .{ .channels = 1, .height = ocrz.recognize.line_height, .width = width }) catch unreachable;
	}

	fn own(self: *Engine, allocator: Allocator, len: usize) !Buffer {
		const b = try self.ctx.alloc(len);
		try self.owned.append(allocator, b);
		return b;
	}

	/// Allocate device memory for batches up to `capacity` packed columns.
	pub fn init(allocator: Allocator, ctx: *cuda.Context, architecture: []const Layer, capacity: u32) !Engine {
		const factor = widthFactor(architecture);
		var self: Engine = .{
			.ctx = ctx,
			.architecture = architecture,
			.params = undefined,
			.grads = undefined,
			.capacity = capacity - capacity % factor,
			.offsets = try allocator.alloc(usize, architecture.len),
			.activations = try allocator.alloc(Buffer, architecture.len + 1),
			.cols = try allocator.alloc(Buffer, architecture.len),
			.argmax = try allocator.alloc(Buffer, architecture.len),
			.masks = try allocator.alloc(Buffer, architecture.len),
			.owned = .empty,
			.grad_a = undefined,
			.grad_b = undefined,
			.grad_cols = undefined,
			.split_workspace = undefined,
			.factor = factor,
		};
		errdefer self.deinit(allocator);
		const count = model.parameterCount(architecture);
		self.params = try self.own(allocator, count);
		self.grads = try self.own(allocator, count);
		var offset: usize = 0;
		var max_activation: usize = 0;
		var max_cols: usize = 1;
		const first = shapeAt(architecture, 0, self.capacity);
		self.activations[0] = try self.own(allocator, first.channels * first.height * first.width);
		for (architecture, 0..) |layer, i| {
			const in = shapeAt(architecture, i, self.capacity);
			const out = shapeAt(architecture, i + 1, self.capacity);
			max_activation = @max(max_activation, in.channels * in.height * in.width, out.channels * out.height * out.width);
			self.offsets[i] = offset;
			switch (layer) {
				.conv => |c| {
					offset += c.weightLen() + c.out_channels;
					self.activations[i + 1] = try self.own(allocator, out.channels * out.height * out.width);
					self.cols[i] = try self.own(allocator, c.colsLen(in.height, in.width));
					max_cols = @max(max_cols, c.colsLen(in.height, in.width));
					self.masks[i] = try self.own(allocator, in.width);
				},
				.pool => {
					self.activations[i + 1] = try self.own(allocator, out.channels * out.height * out.width);
					self.argmax[i] = try self.own(allocator, out.channels * out.height * out.width);
				},
				.relu, .fold => self.activations[i + 1] = self.activations[i],
			}
		}
		self.grad_a = try self.own(allocator, max_activation);
		self.grad_b = try self.own(allocator, max_activation);
		self.grad_cols = try self.own(allocator, max_cols);
		var max_weight: usize = 1;
		for (architecture) |layer| switch (layer) {
			.conv => |c| max_weight = @max(max_weight, c.weightLen()),
			else => {},
		};
		self.split_workspace = try self.own(allocator, max_splits * max_weight);
		return self;
	}

	pub fn deinit(self: *Engine, allocator: Allocator) void {
		for (self.owned.items) |b| self.ctx.free(b);
		self.owned.deinit(allocator);
		allocator.free(self.offsets);
		allocator.free(self.activations);
		allocator.free(self.cols);
		allocator.free(self.argmax);
		allocator.free(self.masks);
		for (self.ctc_arenas.items) |*a| a.deinit();
		self.ctc_arenas.deinit(allocator);
	}

	pub fn uploadParams(self: *Engine, params: []const f32) !void {
		try self.ctx.upload(self.params, params);
	}

	pub fn downloadGrads(self: *Engine, grads: []f32) !void {
		try self.ctx.synchronize();
		try self.ctx.download(self.grads, grads);
	}

	pub fn zeroGrads(self: *Engine) !void {
		try self.ctx.zero(self.grads);
	}

	fn at(base: Buffer, offset: usize, len: usize) Buffer {
		return .{ .ptr = base.ptr + offset * 4, .len = len };
	}

	/// Packed width for these samples: a separator before each sample and after the last.
	pub fn packedWidth(samples: []const Sample) u32 {
		var w: u32 = separator;
		for (samples) |s| w += s.width + separator;
		return w;
	}

	/// Forward, CTC and backward for one packed batch; accumulates parameter
	/// gradients on the device and returns the summed CTC loss.
	pub fn step(self: *Engine, allocator: Allocator, samples: []const Sample) !f64 {
		const width = packedWidth(samples);
		if (width > self.capacity) return error.BatchTooWide;
		const h = ocrz.recognize.line_height;
		const classes = ocrz.charset.class_count;

		// Pack the input and the per-column sample mask.
		const input = try allocator.alloc(f32, h * width);
		defer allocator.free(input);
		@memset(input, 0);
		const column_mask = try allocator.alloc(f32, width);
		defer allocator.free(column_mask);
		@memset(column_mask, 0);
		const starts = try allocator.alloc(u32, samples.len);
		defer allocator.free(starts);
		var x: u32 = separator;
		for (samples, starts) |s, *start| {
			if (s.width % self.factor != 0) return error.UnalignedSample;
			start.* = x;
			for (0..h) |y| @memcpy(input[y * width + x ..][0..s.width], s.pixels[y * s.width ..][0..s.width]);
			@memset(column_mask[x..][0..s.width], 1);
			x += s.width + separator;
		}
		try self.ctx.upload(self.activations[0], input);

		// Masks at each convolution's resolution (cumulative pooling before it).
		var downsample: u32 = 1;
		for (self.architecture, 0..) |layer, i| switch (layer) {
			.conv => {
				const in = shapeAt(self.architecture, i, width);
				const mask = try allocator.alloc(f32, in.width);
				defer allocator.free(mask);
				for (mask, 0..) |*m, cx| m.* = column_mask[cx * downsample];
				try self.ctx.upload(self.masks[i], mask);
			},
			.pool => |p| downsample *= @intCast(p.w),
			else => {},
		};

		// Forward.
		for (self.architecture, 0..) |layer, i| {
			const in = shapeAt(self.architecture, i, width);
			const out = shapeAt(self.architecture, i + 1, width);
			const in_buf = self.activations[i];
			const out_buf = self.activations[i + 1];
			switch (layer) {
				.conv => |c| {
					const k: u32 = @intCast(c.in_channels * c.kernel_h * c.kernel_w);
					const hw: u32 = @intCast(in.height * in.width);
					const oc: u32 = @intCast(c.out_channels);
					const weight = at(self.params, self.offsets[i], c.weightLen());
					const bias = at(self.params, self.offsets[i] + c.weightLen(), c.out_channels);
					try self.ctx.launch(.im2col, k * hw, .{ in_buf, self.cols[i], @as(u32, @intCast(in.channels)), @as(u32, @intCast(in.height)), @as(u32, @intCast(in.width)), @as(u32, @intCast(c.kernel_h)), @as(u32, @intCast(c.kernel_w)) });
					try self.ctx.launch(.fill_bias, oc * hw, .{ out_buf, bias, oc, hw });
					try self.ctx.gemm(false, false, oc, hw, k, 1, weight, k, self.cols[i], hw, 1, out_buf, hw);
					try self.ctx.launch(.mask_columns, oc * hw, .{ out_buf, self.masks[i], @as(u32, @intCast(out.channels * out.height)), @as(u32, @intCast(out.width)) });
				},
				.relu => try self.ctx.launch(.relu, @intCast(in.channels * in.height * in.width), .{ in_buf, @as(u32, @intCast(in.channels * in.height * in.width)) }),
				.pool => |p| try self.ctx.launch(.max_pool, @intCast(out.channels * out.height * out.width), .{ in_buf, out_buf, self.argmax[i], @as(u32, @intCast(in.channels)), @as(u32, @intCast(in.height)), @as(u32, @intCast(in.width)), @as(u32, @intCast(p.h)), @as(u32, @intCast(p.w)) }),
				.fold => {},
			}
		}

		// Logits back to the host, transposed on the device from classes x frames
		// to frames x classes so each sample's CTC reads one contiguous slice.
		const frames = width / self.factor;
		const map = try allocator.alloc(f32, classes * frames);
		defer allocator.free(map);
		try self.ctx.launch(.transpose, @intCast(map.len), .{ self.activations[self.architecture.len], self.grad_b, @as(u32, classes), frames });
		try self.ctx.synchronize();
		try self.ctx.download(at(self.grad_b, 0, map.len), map);
		const grad_map = try allocator.alloc(f32, map.len);
		defer allocator.free(grad_map);
		@memset(grad_map, 0);
		const losses = try allocator.alloc(f64, samples.len);
		defer allocator.free(losses);
		const workers = @max(1, @min(self.ctc_threads, samples.len));
		while (self.ctc_arenas.items.len < workers) try self.ctc_arenas.append(allocator, .init(std.heap.page_allocator));
		var ctc: CtcJob = .{ .samples = samples, .starts = starts, .factor = self.factor, .frames = frames, .map = map, .grad_map = grad_map, .losses = losses, .arenas = self.ctc_arenas.items };
		const threads = try allocator.alloc(std.Thread, workers - 1);
		defer allocator.free(threads);
		for (threads, 1..) |*t, w| t.* = try std.Thread.spawn(.{}, CtcJob.run, .{ &ctc, w, workers });
		ctc.run(0, workers);
		for (threads) |t| t.join();
		if (ctc.failed.load(.monotonic)) return error.CtcFailed;
		// Summed in sample order so the result does not depend on scheduling.
		var total: f64 = 0;
		for (losses) |l| total += l;

		// Backward.
		var grad = self.grad_a;
		var spare = self.grad_b;
		try self.ctx.upload(at(spare, 0, grad_map.len), grad_map);
		try self.ctx.launch(.transpose, @intCast(grad_map.len), .{ spare, grad, frames, @as(u32, classes) });
		var i = self.architecture.len;
		while (i > 0) {
			i -= 1;
			const in = shapeAt(self.architecture, i, width);
			const out = shapeAt(self.architecture, i + 1, width);
			switch (self.architecture[i]) {
				.conv => |c| {
					const k: u32 = @intCast(c.in_channels * c.kernel_h * c.kernel_w);
					const hw: u32 = @intCast(in.height * in.width);
					const oc: u32 = @intCast(c.out_channels);
					const weight = at(self.params, self.offsets[i], c.weightLen());
					const grad_weight = at(self.grads, self.offsets[i], c.weightLen());
					const grad_bias = at(self.grads, self.offsets[i] + c.weightLen(), c.out_channels);
					try self.ctx.launch(.mask_columns, oc * hw, .{ grad, self.masks[i], @as(u32, @intCast(out.channels * out.height)), @as(u32, @intCast(out.width)) });
					try self.ctx.gemmSplitK(false, true, oc, k, hw, 1, grad, hw, self.cols[i], hw, 1, grad_weight, k, self.split_workspace, splitsFor(oc, k, hw));
					try self.ctx.launchBlocks(.channel_sums, oc, 256, .{ grad, grad_bias, hw });
					if (i > 0) {
						try self.ctx.gemm(true, false, k, hw, oc, 1, weight, k, grad, hw, 0, self.grad_cols, hw);
						try self.ctx.launch(.col2im, @intCast(in.channels * hw), .{ self.grad_cols, spare, @as(u32, @intCast(in.channels)), @as(u32, @intCast(in.height)), @as(u32, @intCast(in.width)), @as(u32, @intCast(c.kernel_h)), @as(u32, @intCast(c.kernel_w)) });
						std.mem.swap(Buffer, &grad, &spare);
					}
				},
				.relu => try self.ctx.launch(.relu_backward, @intCast(in.channels * in.height * in.width), .{ self.activations[i + 1], grad, @as(u32, @intCast(in.channels * in.height * in.width)) }),
				.pool => {
					try self.ctx.zero(at(spare, 0, in.channels * in.height * in.width));
					try self.ctx.launch(.max_pool_backward, @intCast(out.channels * out.height * out.width), .{ grad, self.argmax[i], spare, @as(u32, @intCast(out.channels * out.height * out.width)) });
					std.mem.swap(Buffer, &grad, &spare);
				},
				.fold => {},
			}
		}
		return total;
	}
};

// ── Tests ───────────────────────────────────────────────────────────

const testing = std.testing;
const ptx: [:0]const u8 = @embedFile("kernels_ptx");

fn cpuLossAndGrads(allocator: Allocator, architecture: []const Layer, params: []const f32, samples: []const Sample, grads: []f32) !f64 {
	@memset(grads, 0);
	var total: f64 = 0;
	const classes = ocrz.charset.class_count;
	for (samples) |s| {
		var trace = try model.forward(f32, allocator, architecture, params, s.pixels, ocrz.recognize.line_height, s.width);
		defer trace.deinit();
		const scores = try model.logits(f32, allocator, &trace);
		defer allocator.free(scores);
		const grad_scores = try allocator.alloc(f32, scores.len);
		defer allocator.free(grad_scores);
		total += try ocrz.ctc.loss(f32, allocator, scores, scores.len / classes, classes, s.labels, grad_scores);
		try model.backward(f32, architecture, params, &trace, grad_scores, grads);
	}
	return total;
}

test "packed GPU batch reproduces the summed CPU loss and gradients" {
	var ctx = cuda.Context.init(ptx) catch |err| {
		std.debug.print("GPU unavailable ({s})\n", .{@errorName(err)});
		return error.SkipZigTest;
	};
	defer ctx.deinit();
	const allocator = testing.allocator;
	for ([_][]const Layer{ &ocrz.recognize.default_architecture, &ocrz.recognize.dense_architecture }) |architecture| {
		const factor = widthFactor(architecture);
		var prng = std.Random.DefaultPrng.init(0xba7c);
		const random = prng.random();
		const params = try allocator.alloc(f32, model.parameterCount(architecture));
		defer allocator.free(params);
		model.initParameters(f32, architecture, random, params);
		const widths = [_]u32{ 12 * factor, 20 * factor, 9 * factor };
		const labels = [_][]const u32{ &.{ 40, 41 }, &.{ 66, 67, 68, 66 }, &.{70} };
		var samples: [3]Sample = undefined;
		var pixel_store: [3][]f32 = undefined;
		for (&samples, &pixel_store, widths, labels) |*s, *store, w, l| {
			store.* = try allocator.alloc(f32, ocrz.recognize.line_height * w);
			for (store.*) |*p| p.* = random.float(f32);
			s.* = .{ .pixels = store.*, .width = w, .labels = l };
		}
		defer for (pixel_store) |store| allocator.free(store);

		const cpu_grads = try allocator.alloc(f32, params.len);
		defer allocator.free(cpu_grads);
		const cpu_loss = try cpuLossAndGrads(allocator, architecture, params, &samples, cpu_grads);

		var engine = try Engine.init(allocator, &ctx, architecture, 64 * factor + 8 * separator);
		defer engine.deinit(allocator);
		engine.ctc_threads = 2;
		try engine.uploadParams(params);
		try engine.zeroGrads();
		const gpu_loss = try engine.step(allocator, &samples);
		const gpu_grads = try allocator.alloc(f32, params.len);
		defer allocator.free(gpu_grads);
		try engine.downloadGrads(gpu_grads);

		try testing.expectApproxEqRel(cpu_loss, gpu_loss, 1e-4);
		var max_abs: f32 = 0;
		for (cpu_grads) |g| max_abs = @max(max_abs, @abs(g));
		for (cpu_grads, gpu_grads) |c, g| try testing.expectApproxEqAbs(c, g, 1e-3 * max_abs + 1e-5);
	}
}
