//! Trainer-facing GPU device: computes summed CTC loss and parameter gradients
//! for a whole batch of arbitrary-width lines. Pads each line on the right to
//! the architecture's width factor and splits the batch into packed
//! micro-batches that fit the engine's column capacity; gradients of all
//! micro-batches accumulate on the device and are downloaded once.
const std = @import("std");
const Allocator = std.mem.Allocator;
const ocrz = @import("ocrz");
const cuda = @import("cuda");
const engine = @import("engine");
const Layer = ocrz.model.Layer;

pub const available = true;
const ptx: [:0]const u8 = @embedFile("kernels_ptx");

pub const Line = struct {
	pixels: []const f32,
	width: u32,
	labels: []const u32,
};

pub const Device = struct {
	ctx: cuda.Context,
	engine: engine.Engine,
	factor: u32,
	profile: cuda.Profile = .{},

	/// Heap-allocated because the engine keeps a pointer to the context.
	pub fn create(allocator: Allocator, architecture: []const Layer, capacity: u32) !*Device {
		const self = try allocator.create(Device);
		errdefer allocator.destroy(self);
		self.ctx = try cuda.Context.init(ptx);
		errdefer self.ctx.deinit();
		self.engine = try engine.Engine.init(allocator, &self.ctx, architecture, capacity);
		self.factor = engine.widthFactor(architecture);
		self.profile = .{};
		return self;
	}

	/// Time every kernel from now on (synchronizes each launch; slows training).
	pub fn startProfiling(self: *Device) void {
		self.profile = .{};
		self.ctx.profile = &self.profile;
	}

	/// Kernel time table, most expensive first, to stderr.
	pub fn printProfile(self: *Device) void {
		var order: [cuda.Profile.slots]usize = undefined;
		for (&order, 0..) |*o, i| o.* = i;
		std.mem.sort(usize, &order, &self.profile, struct {
			fn more(p: *const cuda.Profile, a: usize, b: usize) bool {
				return p.ns[a] > p.ns[b];
			}
		}.more);
		var total: u64 = 0;
		for (self.profile.ns) |ns| total += ns;
		std.debug.print("GPU kernel time ({d} ms total):\n", .{total / std.time.ns_per_ms});
		for (order) |slot| {
			if (self.profile.calls[slot] == 0) continue;
			std.debug.print("  {s:<18} {d:>8} ms {d:>5.1}% {d:>8} calls\n", .{ cuda.Profile.slotName(slot), self.profile.ns[slot] / std.time.ns_per_ms, 100 * @as(f64, @floatFromInt(self.profile.ns[slot])) / @as(f64, @floatFromInt(@max(total, 1))), self.profile.calls[slot] });
		}
	}

	pub fn destroy(self: *Device, allocator: Allocator) void {
		self.engine.deinit(allocator);
		self.ctx.deinit();
		allocator.destroy(self);
	}

	/// Summed loss over `lines`; writes summed gradients (not averaged) to `grads`.
	pub fn batchGradients(self: *Device, allocator: Allocator, params: []const f32, lines: []const Line, grads: []f32) !f64 {
		const h = model.inputHeight(self.engine.architecture);
		var arena_state = std.heap.ArenaAllocator.init(allocator);
		defer arena_state.deinit();
		const arena = arena_state.allocator();
		const padded = try arena.alloc(engine.Sample, lines.len);
		for (lines, padded) |line, *s| {
			const w = std.mem.alignForward(u32, line.width, self.factor);
			if (w + 2 * engine.separator > self.engine.capacity) return error.LineTooWide;
			const pixels = try arena.alloc(f32, h * w);
			@memset(pixels, 0);
			for (0..h) |y| @memcpy(pixels[y * w ..][0..line.width], line.pixels[y * line.width ..][0..line.width]);
			s.* = .{ .pixels = pixels, .width = w, .labels = line.labels };
		}
		try self.engine.uploadParams(params);
		try self.engine.zeroGrads();
		var total: f64 = 0;
		var begin: usize = 0;
		while (begin < padded.len) {
			// Greedy: extend the micro-batch while it still fits.
			var end = begin + 1;
			var width = engine.Engine.packedWidth(padded[begin..end]);
			while (end < padded.len and width + padded[end].width + engine.separator <= self.engine.capacity) : (end += 1) {
				width += padded[end].width + engine.separator;
			}
			total += try self.engine.step(allocator, padded[begin..end]);
			begin = end;
		}
		try self.engine.downloadGrads(grads);
		return total;
	}
};

// ── Tests ───────────────────────────────────────────────────────────

const testing = std.testing;
const model = ocrz.model;

test "micro-batched lines of any width match the CPU sum over padded lines" {
	const allocator = testing.allocator;
	const architecture: []const Layer = &ocrz.recognize.dense_architecture;
	const factor = engine.widthFactor(architecture);
	const h = model.inputHeight(architecture);
	// Room for about two of these lines per micro-batch, so five need three.
	const widths = [_]u32{ 37, 50, 41, 29, 64 };
	const capacity: u32 = 3 * engine.separator + 2 * 66;
	var device = Device.create(allocator, architecture, capacity) catch |err| {
		std.debug.print("GPU unavailable ({s})\n", .{@errorName(err)});
		return error.SkipZigTest;
	};
	defer device.destroy(allocator);

	var prng = std.Random.DefaultPrng.init(0x11e5);
	const random = prng.random();
	const params = try allocator.alloc(f32, model.parameterCount(architecture));
	defer allocator.free(params);
	model.initParameters(f32, architecture, random, params);
	const label_sets = [_][]const u32{ &.{ 40, 41 }, &.{ 66, 67 }, &.{70}, &.{ 50, 50 }, &.{ 42, 43, 44 } };

	var lines: [widths.len]Line = undefined;
	var stores: [widths.len][]f32 = undefined;
	for (&lines, &stores, widths, label_sets) |*line, *store, w, l| {
		store.* = try allocator.alloc(f32, h * w);
		for (store.*) |*p| p.* = random.float(f32);
		line.* = .{ .pixels = store.*, .width = w, .labels = l };
	}
	defer for (stores) |s| allocator.free(s);

	// CPU reference on the same lines zero-padded to the width factor.
	const cpu_grads = try allocator.alloc(f32, params.len);
	defer allocator.free(cpu_grads);
	@memset(cpu_grads, 0);
	var cpu_loss: f64 = 0;
	const classes = ocrz.charset.class_count;
	for (lines) |line| {
		const padded_width = std.mem.alignForward(u32, line.width, factor);
		const padded = try allocator.alloc(f32, h * padded_width);
		defer allocator.free(padded);
		@memset(padded, 0);
		for (0..h) |y| @memcpy(padded[y * padded_width ..][0..line.width], line.pixels[y * line.width ..][0..line.width]);
		var trace = try model.forward(f32, allocator, architecture, params, padded, h, padded_width);
		defer trace.deinit();
		const scores = try model.logits(f32, allocator, &trace);
		defer allocator.free(scores);
		const grad_scores = try allocator.alloc(f32, scores.len);
		defer allocator.free(grad_scores);
		cpu_loss += try ocrz.ctc.loss(f32, allocator, scores, scores.len / classes, classes, line.labels, grad_scores);
		try model.backward(f32, architecture, params, &trace, grad_scores, cpu_grads);
	}

	const gpu_grads = try allocator.alloc(f32, params.len);
	defer allocator.free(gpu_grads);
	// Twice, to check gradients are reset between batches rather than accumulated.
	for (0..2) |_| {
		const gpu_loss = try device.batchGradients(allocator, params, &lines, gpu_grads);
		try testing.expectApproxEqRel(cpu_loss, gpu_loss, 1e-4);
		var max_abs: f32 = 0;
		for (cpu_grads) |g| max_abs = @max(max_abs, @abs(g));
		for (cpu_grads, gpu_grads) |c, g| try testing.expectApproxEqAbs(c, g, 1e-3 * max_abs + 1e-5);
	}
}

test "a line wider than the capacity is rejected" {
	const allocator = testing.allocator;
	var device = Device.create(allocator, &ocrz.recognize.dense_architecture, 64) catch return error.SkipZigTest;
	defer device.destroy(allocator);
	const params = try allocator.alloc(f32, model.parameterCount(&ocrz.recognize.dense_architecture));
	defer allocator.free(params);
	@memset(params, 0);
	const pixels = try allocator.alloc(f32, ocrz.recognize.default_line_height * 100);
	defer allocator.free(pixels);
	@memset(pixels, 0);
	const lines = [_]Line{.{ .pixels = pixels, .width = 100, .labels = &.{40} }};
	try testing.expectError(error.LineTooWide, device.batchGradients(allocator, params, &lines, params));
}
