//! Developer tool (not shipped): train the line recognizer on synthetic lines.
//!
//! Usage: ocrz-train --fonts DIR [--fonts DIR ...] [--font-list FILE ...] --corpus DIR --out MODEL
//!                   [--font-weight CATEGORY=N ...]
//!                   [--threads N] [--batch N] [--steps N] [--lr X] [--seed N] [--init-seed N]
//!                   [--eval-every N] [--eval-size N] [--resume MODEL]
//!                   [--device cpu|gpu] [--gpu-columns N] [--set OPTION=VALUE ...]
//!
//! Data-parallel synchronous training: every step draws `batch` samples, each
//! seeded from (seed, step, index), so the data is reproducible. Workers pull
//! sample indices from a shared counter and accumulate gradients in their own
//! buffers, which are then summed in parallel slices. Which worker handles a
//! sample varies, so float summation order (not the data) differs between runs. Fonts and books are
//! split into training and held-out sets by a hash of their file names, and
//! evaluation reports character error rate on a fixed held-out sample set.
//! With --device gpu (a -Dgpu build), workers only render samples and the GPU
//! computes the batch gradients in packed micro-batches of up to N columns.
const std = @import("std");
const ocrz = @import("ocrz");
const render = @import("render");
const sample = @import("sample");
const text = @import("text");
const corpus_split = @import("corpus_split");
const gpu_device = @import("gpu_device");
const overrides = @import("overrides");

const Allocator = std.mem.Allocator;
const model = ocrz.model;
const classes = ocrz.charset.class_count;
/// Selected by --architecture at startup (see ocrz.recognize.architectureFor).
var architecture: []const model.Layer = &ocrz.recognize.default_architecture;
var architecture_id: u16 = ocrz.recognize.default_architecture_id;

const Config = struct {
	font_dirs: std.ArrayList([]const u8) = .empty,
	/// Font lists from tools/select-fonts (sha256, face, category, family, path).
	font_lists: std.ArrayList([]const u8) = .empty,
	/// `--font-weight CATEGORY=N`: copies of each listed font of that category.
	font_weights: corpus_split.Weights = .{},
	/// Directories of real scanned lines (NNNNN.pgm with NNNNN.txt), drawn by
	/// the real_fraction sample option.
	real_dirs: std.ArrayList([]const u8) = .empty,
	/// `--set path=value` overrides of sample.Options (e.g. profile.bilevel=0).
	sets: std.ArrayList([]const u8) = .empty,
	/// `--set-at STEP:path=value`: a `--set` that takes effect from training step STEP on
	/// (a damage curriculum, or an anneal inside one run); the latest step wins. Held-out
	/// evaluation keeps the `--set` options so its numbers stay comparable across a run.
	set_at: std.ArrayList(StepSet) = .empty,
	corpus_dir: ?[]const u8 = null,
	out: ?[]const u8 = null,
	resume_from: ?[]const u8 = null,
	threads: usize = 8,
	batch: usize = 32,
	steps: u64 = 1000,
	learning_rate: f32 = 1e-3,
	warmup: u64 = 500,
	seed: u64 = 1,
	/// Seed of the starting weights (--init-seed); null: --seed. --seed alone drives the
	/// samples, so a run can share another run's start (and so, likely, its CTC timing)
	/// while seeing other data.
	init_seed: ?u64 = null,
	eval_every: u64 = 250,
	eval_size: usize = 200,
	clip: f32 = 5,
	architecture: u16 = 1,
	device: enum { cpu, gpu } = .cpu,
	gpu_columns: u32 = 32768,
	gpu_profile: bool = false,
};

fn usage() noreturn {
	std.debug.print(
		\\usage: ocrz-train --fonts DIR [--fonts DIR ...] --corpus DIR --out MODEL
		\\                  [--threads N] [--batch N] [--steps N] [--lr X] [--seed N] [--init-seed N]
		\\                  [--eval-every N] [--eval-size N] [--warmup N] [--resume MODEL]
		\\                  [--architecture 1|2] [--device cpu|gpu] [--gpu-columns N]
		\\                  [--set OPTION=VALUE ...]   (sample options, e.g. profile.bilevel=0)
		\\                  [--set-at STEP:OPTION=VALUE ...]   (a --set from training step STEP on)
		\\                  [--real DIR ...]   (scanned lines; share set by --set real_fraction=F)
		\\                  [--font-list FILE ...]   (tools/select-fonts selection; with or instead of --fonts)
		\\                  [--font-weight CATEGORY=N ...]   (copies of each listed font of a category; default 1)
		\\                  [--gpu-profile true]   (time every GPU kernel; slow)
		\\
	, .{});
	std.process.exit(2);
}

fn parseArgs(arena: Allocator, args: []const [:0]const u8) !Config {
	var config: Config = .{};
	var i: usize = 1;
	while (i < args.len) : (i += 1) {
		const flag = args[i];
		if (std.mem.eql(u8, flag, "-h") or std.mem.eql(u8, flag, "--help")) usage();
		if (i + 1 >= args.len) usage();
		const value = args[i + 1];
		i += 1;
		if (std.mem.eql(u8, flag, "--fonts")) {
			try config.font_dirs.append(arena, value);
		} else if (std.mem.eql(u8, flag, "--font-list")) {
			try config.font_lists.append(arena, value);
		} else if (std.mem.eql(u8, flag, "--font-weight")) {
			corpus_split.parseWeight(&config.font_weights, value) catch usage();
		} else if (std.mem.eql(u8, flag, "--real")) {
			try config.real_dirs.append(arena, value);
		} else if (std.mem.eql(u8, flag, "--corpus")) {
			config.corpus_dir = value;
		} else if (std.mem.eql(u8, flag, "--out")) {
			config.out = value;
		} else if (std.mem.eql(u8, flag, "--resume")) {
			config.resume_from = value;
		} else if (std.mem.eql(u8, flag, "--threads")) {
			config.threads = try std.fmt.parseInt(usize, value, 10);
		} else if (std.mem.eql(u8, flag, "--batch")) {
			config.batch = try std.fmt.parseInt(usize, value, 10);
		} else if (std.mem.eql(u8, flag, "--steps")) {
			config.steps = try std.fmt.parseInt(u64, value, 10);
		} else if (std.mem.eql(u8, flag, "--warmup")) {
			config.warmup = try std.fmt.parseInt(u64, value, 10);
		} else if (std.mem.eql(u8, flag, "--lr")) {
			config.learning_rate = try std.fmt.parseFloat(f32, value);
		} else if (std.mem.eql(u8, flag, "--seed")) {
			config.seed = try std.fmt.parseInt(u64, value, 10);
		} else if (std.mem.eql(u8, flag, "--init-seed")) {
			config.init_seed = try std.fmt.parseInt(u64, value, 10);
		} else if (std.mem.eql(u8, flag, "--eval-every")) {
			config.eval_every = try std.fmt.parseInt(u64, value, 10);
		} else if (std.mem.eql(u8, flag, "--eval-size")) {
			config.eval_size = try std.fmt.parseInt(usize, value, 10);
		} else if (std.mem.eql(u8, flag, "--gpu-profile")) {
			config.gpu_profile = std.mem.eql(u8, value, "true") or std.mem.eql(u8, value, "1");
		} else if (std.mem.eql(u8, flag, "--set")) {
			try config.sets.append(arena, value);
		} else if (std.mem.eql(u8, flag, "--set-at")) {
			try config.set_at.append(arena, try parseStepSet(value));
		} else if (std.mem.eql(u8, flag, "--architecture")) {
			config.architecture = try std.fmt.parseInt(u16, value, 10);
		} else if (std.mem.eql(u8, flag, "--device")) {
			config.device = std.meta.stringToEnum(@TypeOf(config.device), value) orelse usage();
		} else if (std.mem.eql(u8, flag, "--gpu-columns")) {
			config.gpu_columns = try std.fmt.parseInt(u32, value, 10);
		} else usage();
	}
	if (config.font_dirs.items.len + config.font_lists.items.len == 0 or config.corpus_dir == null or config.out == null) usage();
	if (config.threads == 0 or config.batch == 0) usage();
	return config;
}

/// Loads every NNNNN.pgm with its NNNNN.txt from each directory, skipping
/// lines that sample.parseRealLine rejects, in sorted order for reproducibility.
fn loadRealLines(arena: Allocator, io: std.Io, dirs: []const []const u8) ![]sample.RealLine {
	var lines: std.ArrayList(sample.RealLine) = .empty;
	for (dirs) |dir_path| {
		var dir = try std.Io.Dir.cwd().openDir(io, dir_path, .{ .iterate = true });
		defer dir.close(io);
		var names: std.ArrayList([]const u8) = .empty;
		var it = dir.iterate();
		while (try it.next(io)) |entry| {
			if (std.mem.endsWith(u8, entry.name, ".pgm")) try names.append(arena, try arena.dupe(u8, entry.name));
		}
		std.mem.sort([]const u8, names.items, {}, struct {
			fn lessThan(_: void, a: []const u8, b: []const u8) bool {
				return std.mem.lessThan(u8, a, b);
			}
		}.lessThan);
		for (names.items) |name| {
			const image = try dir.readFileAlloc(io, name, arena, .limited(64 << 20));
			const text_name = try std.fmt.allocPrint(arena, "{s}.txt", .{name[0 .. name.len - 4]});
			const transcription = dir.readFileAlloc(io, text_name, arena, .limited(1 << 20)) catch continue;
			if (try sample.parseRealLine(arena, image, transcription)) |line| try lines.append(arena, line);
		}
	}
	return lines.items;
}

fn initSeed(config: Config) u64 {
	return config.init_seed orelse config.seed;
}

const StepSet = struct { step: u64, assignment: []const u8 };

fn parseStepSet(value: []const u8) !StepSet {
	const colon = std.mem.indexOfScalar(u8, value, ':') orelse return error.InvalidSetAt;
	const assignment = value[colon + 1 ..];
	// height and max_width are scaled to the architecture once at startup, so a
	// later change would skip that scaling.
	for ([_][]const u8{ "height=", "max_width=" }) |unscaled| {
		if (std.mem.startsWith(u8, assignment, unscaled)) return error.UnscaledOption;
	}
	return .{ .step = try std.fmt.parseInt(u64, value[0..colon], 10), .assignment = assignment };
}

/// The sample options for training step `step`: `base` (the --set options) with
/// every --set-at whose step has been reached, applied in step order so the
/// latest step wins (argument order among equal steps).
fn optionsAt(base: sample.Options, set_at: []const StepSet, step: u64) overrides.Error!sample.Options {
	var options = base;
	var applied: u64 = 0;
	var floor: u64 = 0;
	while (applied < set_at.len) {
		// The smallest step at or above `floor` still due.
		var next: ?u64 = null;
		for (set_at) |s| {
			if (s.step >= floor and s.step <= step and (next == null or s.step < next.?)) next = s.step;
		}
		const at = next orelse break;
		for (set_at) |s| {
			if (s.step == at) {
				try overrides.apply(sample.Options, &options, s.assignment);
				applied += 1;
			}
		}
		floor = at + 1;
	}
	return options;
}

/// optionsAt for the training loop, which logs the options when a --set-at step begins.
fn stepOptions(base: sample.Options, set_at: []const StepSet, step: u64) !sample.Options {
	const options = try optionsAt(base, set_at, step);
	for (set_at) |s| if (s.step == step) {
		std.debug.print("sample options from step {d}: {any}\n", .{ step, options });
		break;
	};
	return options;
}

fn sampleSeed(seed: u64, step: u64, index: u64) u64 {
	var h = std.hash.Wyhash.init(seed);
	h.update(std.mem.asBytes(&step));
	h.update(std.mem.asBytes(&index));
	return h.final();
}

const Worker = struct {
	params: []const f32,
	grads: []f32,
	source: sample.Source,
	options: sample.Options,
	seed: u64,
	step: u64,
	/// Shared work queue: the next unclaimed sample index of this step.
	next: *std.atomic.Value(usize),
	count: usize,
	/// Per-worker scratch reused across samples (reset, not freed), which avoids
	/// mmap/munmap and page-fault churn on multi-megabyte buffers.
	arena: std.heap.ArenaAllocator = std.heap.ArenaAllocator.init(std.heap.page_allocator),
	loss_sum: f64 = 0,
	frames: usize = 0,
	failures: usize = 0,
	/// GPU mode: render samples into these slots (by index) instead of training.
	rendered: ?[]?sample.Sample = null,
	/// GPU mode: the memory of each double-buffered batch this worker rendered,
	/// reset when that buffer is rendered again. The worker must own it because
	/// the main thread drops the samples, and a per-thread allocator would keep
	/// those frees on the main thread's freelist, out of the worker's reach.
	render_arenas: [2]std.heap.ArenaAllocator = @splat(std.heap.ArenaAllocator.init(std.heap.page_allocator)),

	fn deinit(self: *Worker) void {
		self.arena.deinit();
		for (&self.render_arenas) |*a| a.deinit();
	}

	fn run(self: *Worker) void {
		@memset(self.grads, 0);
		self.loss_sum = 0;
		self.frames = 0;
		self.failures = 0;
		if (self.rendered != null) _ = self.render_arenas[self.step % 2].reset(.retain_capacity);
		// Pull indices dynamically so fast threads absorb the variable cost of
		// wide lines; each sample is still seeded by its index alone.
		while (true) {
			const index = self.next.fetchAdd(1, .monotonic);
			if (index >= self.count) break;
			if (self.rendered) |slots| {
				slots[index] = self.render(index) catch null;
				continue;
			}
			self.trainOne(self.arena.allocator(), index) catch {
				self.failures += 1;
			};
			_ = self.arena.reset(.retain_capacity);
		}
	}

	fn render(self: *Worker, index: usize) !sample.Sample {
		var prng = std.Random.DefaultPrng.init(sampleSeed(self.seed, self.step, index));
		return sample.make(self.render_arenas[self.step % 2].allocator(), prng.random(), self.source, self.options);
	}

	fn trainOne(self: *Worker, gpa: Allocator, index: usize) !void {
		var prng = std.Random.DefaultPrng.init(sampleSeed(self.seed, self.step, index));
		const s = try sample.make(gpa, prng.random(), self.source, self.options);
		defer s.deinit(gpa);
		var trace = try model.forward(f32, gpa, architecture, self.params, s.pixels, model.inputHeight(architecture), s.width);
		defer trace.deinit();
		const scores = try model.logits(f32, gpa, &trace);
		defer gpa.free(scores);
		const grad_scores = try gpa.alloc(f32, scores.len);
		defer gpa.free(grad_scores);
		const frames = scores.len / classes;
		const loss = try ocrz.ctc.loss(f32, gpa, scores, frames, classes, s.labels, grad_scores);
		try model.backward(f32, architecture, self.params, &trace, grad_scores, self.grads);
		self.loss_sum += loss;
		self.frames += frames;
	}
};

/// Sums one contiguous slice of every worker gradient buffer into the total.
const Reducer = struct {
	workers: []const Worker,
	total: []f32,
	begin: usize,
	end: usize,

	fn run(self: *Reducer) void {
		const slice = self.total[self.begin..self.end];
		@memset(slice, 0);
		for (self.workers) |w| {
			for (slice, w.grads[self.begin..self.end]) |*g, wg| g.* += wg;
		}
	}
};

const Evaluator = struct {
	params: []const f32,
	source: sample.Source,
	options: sample.Options,
	first: usize,
	stride: usize,
	count: usize,
	edits: usize = 0,
	reference: usize = 0,
	example_text: ?[]u8 = null,
	example_read: ?[]u8 = null,

	fn run(self: *Evaluator) void {
		const gpa = std.heap.smp_allocator;
		self.edits = 0;
		self.reference = 0;
		var index = self.first;
		while (index < self.count) : (index += self.stride) {
			self.evalOne(gpa, index) catch {};
		}
	}

	fn evalOne(self: *Evaluator, gpa: Allocator, index: usize) !void {
		var prng = std.Random.DefaultPrng.init(sampleSeed(0xe7a1, 0, index));
		const s = try sample.make(gpa, prng.random(), self.source, self.options);
		defer s.deinit(gpa);
		var trace = try model.forward(f32, gpa, architecture, self.params, s.pixels, model.inputHeight(architecture), s.width);
		defer trace.deinit();
		const scores = try model.logits(f32, gpa, &trace);
		defer gpa.free(scores);
		const decoded = try ocrz.ctc.greedyDecode(gpa, f32, scores, scores.len / classes, classes);
		defer gpa.free(decoded);
		const read = try ocrz.charset.decode(gpa, decoded);
		var keep_read = false;
		defer if (!keep_read) gpa.free(read);
		const score = try ocrz.metrics.characterScore(gpa, s.text, read);
		self.edits += score.edits;
		self.reference += score.reference_length;
		if (index == self.first and self.first == 0) {
			self.example_text = try gpa.dupe(u8, s.text);
			self.example_read = read;
			keep_read = true;
		}
	}
};

fn learningRate(config: Config, step: u64) f32 {
	const s: f32 = @floatFromInt(step + 1);
	if (step < config.warmup) return config.learning_rate * s / @as(f32, @floatFromInt(config.warmup));
	const progress = (s - @as(f32, @floatFromInt(config.warmup))) / @as(f32, @floatFromInt(@max(config.steps - config.warmup, 1)));
	// Cosine decay to a tenth of the peak rate.
	return config.learning_rate * (0.1 + 0.45 * (1 + @cos(std.math.pi * @min(progress, 1))));
}

fn writeModel(gpa: Allocator, io: std.Io, path: []const u8, params: []const f32, steps: u64) !void {
	const bytes = try ocrz.weights.encode(gpa, .{ .architecture = architecture_id, .classes = classes, .steps = steps }, params);
	defer gpa.free(bytes);
	const tmp = try std.fmt.allocPrint(gpa, "{s}.tmp", .{path});
	defer gpa.free(tmp);
	try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = tmp, .data = bytes });
	try std.Io.Dir.rename(std.Io.Dir.cwd(), tmp, std.Io.Dir.cwd(), path, io);
}

/// Writes MODEL.fonts.tsv: the sha256, face, split, category and weight of
/// every font this run samples from (it covers MODEL and MODEL.best).
fn writeFontProvenance(gpa: Allocator, io: std.Io, out: []const u8, fonts: *const corpus_split.FontSet) !void {
	const path = try std.fmt.allocPrint(gpa, "{s}.fonts.tsv", .{out});
	defer gpa.free(path);
	var aw: std.Io.Writer.Allocating = .init(gpa);
	defer aw.deinit();
	try corpus_split.writeProvenance(&aw.writer, fonts);
	try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = path, .data = aw.written() });
}

fn evaluate(config: Config, params: []const f32, source: sample.Source, options: sample.Options) !struct { cer: f64, text: ?[]u8, read: ?[]u8 } {
	const gpa = std.heap.smp_allocator;
	const evaluators = try gpa.alloc(Evaluator, config.threads);
	defer gpa.free(evaluators);
	const threads = try gpa.alloc(std.Thread, config.threads);
	defer gpa.free(threads);
	for (evaluators, threads, 0..) |*e, *t, i| {
		e.* = .{ .params = params, .source = source, .options = options, .first = i, .stride = config.threads, .count = config.eval_size };
		t.* = try std.Thread.spawn(.{}, Evaluator.run, .{e});
	}
	var edits: usize = 0;
	var reference: usize = 0;
	for (evaluators, threads) |*e, t| {
		t.join();
		edits += e.edits;
		reference += e.reference;
	}
	const cer = if (reference == 0) 1 else @as(f64, @floatFromInt(edits)) / @as(f64, @floatFromInt(reference));
	return .{ .cer = cer, .text = evaluators[0].example_text, .read = evaluators[0].example_read };
}

/// Starts every worker on `step`: training, or rendering into `slots` if given.
fn spawnWorkers(workers: []Worker, threads: []std.Thread, next: *std.atomic.Value(usize), step: u64, options: sample.Options, slots: ?[]?sample.Sample) !void {
	next.store(0, .monotonic);
	for (workers, threads) |*w, *t| {
		w.step = step;
		w.options = options;
		w.rendered = slots;
		t.* = try std.Thread.spawn(.{}, Worker.run, .{w});
	}
}

/// Sends the rendered batch to the GPU and empties the slots (the workers own
/// the memory); failed renders count as failures.
fn gpuGradients(device: *gpu_device.Device, gpa: Allocator, params: []const f32, slots: []?sample.Sample, total_grad: []f32) !struct { loss: f64, failures: usize } {
	var lines: std.ArrayList(gpu_device.Line) = .empty;
	defer lines.deinit(gpa);
	defer @memset(slots, null);
	var failures: usize = 0;
	for (slots) |slot| {
		if (slot) |s| try lines.append(gpa, .{ .pixels = s.pixels, .width = s.width, .labels = s.labels }) else failures += 1;
	}
	const loss = try device.batchGradients(gpa, params, lines.items, total_grad);
	return .{ .loss = loss, .failures = failures };
}

pub fn main(init: std.process.Init) !void {
	const gpa = std.heap.smp_allocator;
	const io = init.io;
	const arena = init.arena.allocator();
	const args = try init.minimal.args.toSlice(arena);
	const config = try parseArgs(arena, args);
	architecture = ocrz.recognize.architectureFor(config.architecture) orelse return error.UnknownArchitecture;
	architecture_id = config.architecture;

	var fonts = try corpus_split.loadFonts(arena, io, config.font_dirs.items);
	if (config.font_lists.items.len > 0) {
		const listed = try corpus_split.loadFontLists(arena, io, &fonts, config.font_lists.items, config.font_weights);
		std.debug.print("font lists: {d} faces added, {d} rejected\n", .{ listed.added, listed.rejected });
	}
	try writeFontProvenance(gpa, io, config.out.?, &fonts);
	const corpus = try corpus_split.loadCorpus(arena, io, config.corpus_dir.?);
	std.debug.print("fonts: {d} train, {d} held out; books: {d} train, {d} held out; classes {d}; parameters {d}\n", .{
		fonts.train.items.len, fonts.held_out.items.len, corpus.train.items.len, corpus.held_out.items.len, classes, model.parameterCount(architecture),
	});
	if (fonts.train.items.len == 0 or fonts.held_out.items.len == 0) return error.NotEnoughFonts;

	const real_lines = try loadRealLines(arena, io, config.real_dirs.items);
	if (config.real_dirs.items.len > 0) std.debug.print("real lines: {d}\n", .{real_lines.len});
	const train_source: sample.Source = .{ .fonts = fonts.train.items, .books = corpus.train.items, .real = real_lines };
	const eval_source: sample.Source = .{ .fonts = fonts.held_out.items, .books = if (corpus.held_out.items.len > 0) corpus.held_out.items else corpus.train.items };
	var options: sample.Options = .{};
	for (config.sets.items) |assignment| overrides.apply(sample.Options, &options, assignment) catch |err| {
		std.debug.print("--set {s}: {s}\n", .{ assignment, @errorName(err) });
		return err;
	};
	// Samples have the architecture's rows; the width limit is given at the
	// default height and grows with it, so taller inputs drop the same lines.
	options.height = model.inputHeight(architecture);
	options.max_width = options.max_width * options.height / ocrz.recognize.default_line_height;
	if (config.sets.items.len > 0) std.debug.print("sample options: {any}\n", .{options});
	// Refuse a bad --set-at now rather than at its step, hours into a run.
	for (config.set_at.items) |s| _ = optionsAt(options, &.{s}, s.step) catch |err| {
		std.debug.print("--set-at {d}:{s}: {s}\n", .{ s.step, s.assignment, @errorName(err) });
		return err;
	};

	const params = try gpa.alloc(f32, model.parameterCount(architecture));
	var start_step: u64 = 0;
	if (config.resume_from) |path| {
		const bytes = try std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(1 << 30));
		defer gpa.free(bytes);
		const loaded = try ocrz.weights.decode(gpa, bytes);
		defer loaded.deinit(gpa);
		// Architectures with identical parameter shapes (v1 and v2) can warm-start each other.
		if (loaded.meta.classes != classes or loaded.params.len != params.len) return error.IncompatibleModel;
		@memcpy(params, loaded.params);
		start_step = loaded.meta.steps;
		std.debug.print("resumed from {s} at step {d}\n", .{ path, start_step });
	} else {
		var prng = std.Random.DefaultPrng.init(initSeed(config));
		model.initParameters(f32, architecture, prng.random(), params);
	}

	var adam = try ocrz.adam.Adam(f32).init(gpa, params.len);
	const total_grad = try gpa.alloc(f32, params.len);
	const workers = try gpa.alloc(Worker, config.threads);
	const threads = try gpa.alloc(std.Thread, config.threads);
	var next_sample = std.atomic.Value(usize).init(0);
	for (workers) |*w| w.* = .{ .params = params, .grads = try gpa.alloc(f32, params.len), .source = train_source, .options = options, .seed = config.seed, .step = 0, .next = &next_sample, .count = config.batch };
	const reducers = try gpa.alloc(Reducer, config.threads);
	const chunk = (params.len + config.threads - 1) / config.threads;
	for (reducers, 0..) |*r, i| r.* = .{ .workers = workers, .total = total_grad, .begin = @min(i * chunk, params.len), .end = @min((i + 1) * chunk, params.len) };
	// GPU mode double-buffers rendered batches: step N+1 renders while the GPU
	// trains on step N (rendering depends only on the seed, not the weights).
	var rendered: ?[2][]?sample.Sample = null;
	var device: ?*gpu_device.Device = null;
	if (config.device == .gpu) {
		if (!gpu_device.available) std.debug.print("--device gpu needs a build with -Dgpu=true\n", .{});
		device = try gpu_device.Device.create(gpa, architecture, config.gpu_columns);
		if (config.gpu_profile) device.?.startProfiling();
		var pair: [2][]?sample.Sample = undefined;
		for (&pair) |*slots| {
			slots.* = try gpa.alloc(?sample.Sample, config.batch);
			@memset(slots.*, null);
		}
		rendered = pair;
	}

	var best_cer: f64 = std.math.inf(f64);
	var window_loss: f64 = 0;
	var window_samples: usize = 0;
	var window_start = std.Io.Timestamp.now(io, .awake);
	var window_gpu_ns: i96 = 0;
	var step = start_step;
	while (step < config.steps) : (step += 1) {
		var loss_sum: f64 = 0;
		var failures: usize = 0;
		if (rendered) |pair| {
			if (step == start_step) {
				try spawnWorkers(workers, threads, &next_sample, step, try stepOptions(options, config.set_at.items, step), pair[step % 2]);
				for (threads) |t| t.join();
			}
			const ahead = step + 1 < config.steps;
			if (ahead) try spawnWorkers(workers, threads, &next_sample, step + 1, try stepOptions(options, config.set_at.items, step + 1), pair[(step + 1) % 2]);
			const gpu_start = std.Io.Timestamp.now(io, .awake);
			const result = try gpuGradients(device.?, gpa, params, pair[step % 2], total_grad);
			window_gpu_ns += gpu_start.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds;
			if (ahead) for (threads) |t| t.join();
			loss_sum = result.loss;
			failures = result.failures;
		} else {
			try spawnWorkers(workers, threads, &next_sample, step, try stepOptions(options, config.set_at.items, step), null);
			for (workers, threads) |*w, t| {
				t.join();
				loss_sum += w.loss_sum;
				failures += w.failures;
			}
			for (reducers, threads) |*r, *t| t.* = try std.Thread.spawn(.{}, Reducer.run, .{r});
			for (threads) |t| t.join();
		}
		const good = config.batch - failures;
		if (good == 0) return error.AllSamplesFailed;
		const scale = 1 / @as(f32, @floatFromInt(good));
		for (total_grad) |*g| g.* *= scale;
		const norm = ocrz.adam.clipGlobalNorm(f32, total_grad, config.clip);
		const lr = learningRate(config, step);
		adam.step(params, total_grad, lr);
		window_loss += loss_sum;
		window_samples += good;

		if ((step + 1) % 10 == 0) {
			const now = std.Io.Timestamp.now(io, .awake);
			const secs = @as(f64, @floatFromInt(window_start.durationTo(now).nanoseconds)) / 1e9;
			std.debug.print("step {d} loss {d:.3} grad-norm {d:.2} lr {e:.2} {d:.0} lines/s failures {d}", .{
				step + 1, window_loss / @as(f64, @floatFromInt(window_samples)), norm, lr, @as(f64, @floatFromInt(window_samples)) / secs, failures,
			});
			if (rendered != null) std.debug.print(" gpu {d:.0}%", .{@as(f64, @floatFromInt(window_gpu_ns)) / 1e7 / secs});
			std.debug.print("\n", .{});
			window_gpu_ns = 0;
			window_loss = 0;
			window_samples = 0;
			window_start = now;
		}
		if ((step + 1) % config.eval_every == 0 or step + 1 == config.steps) {
			const result = try evaluate(config, params, eval_source, options);
			std.debug.print("eval step {d}: held-out CER {d:.2}%\n", .{ step + 1, result.cer * 100 });
			if (result.text) |t| std.debug.print("  truth: {s}\n  read:  {s}\n", .{ t, result.read orelse "" });
			try writeModel(gpa, io, config.out.?, params, step + 1);
			if (result.cer < best_cer) {
				best_cer = result.cer;
				const best_path = try std.fmt.allocPrint(gpa, "{s}.best", .{config.out.?});
				defer gpa.free(best_path);
				try writeModel(gpa, io, best_path, params, step + 1);
			}
		}
	}
	if (device) |d| if (config.gpu_profile) d.printProfile();
}

// ── Tests ───────────────────────────────────────────────────────────

const testing = std.testing;

test "--init-seed seeds the starting weights apart from the data; it defaults to --seed" {
	var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
	defer arena_state.deinit();
	const arena = arena_state.allocator();
	const base = [_][:0]const u8{ "ocrz-train", "--fonts", "f", "--corpus", "c", "--out", "o", "--seed", "38" };
	const one = try parseArgs(arena, &base);
	try testing.expectEqual(@as(u64, 38), one.seed);
	try testing.expectEqual(@as(u64, 38), initSeed(one));
	const two = try parseArgs(arena, &(base ++ [_][:0]const u8{ "--init-seed", "31" }));
	try testing.expectEqual(@as(u64, 38), two.seed);
	try testing.expectEqual(@as(u64, 31), initSeed(two));
	// Given before --seed it still holds.
	const three = try parseArgs(arena, &[_][:0]const u8{ "ocrz-train", "--init-seed", "31", "--fonts", "f", "--corpus", "c", "--out", "o", "--seed", "38" });
	try testing.expectEqual(@as(u64, 31), initSeed(three));
}

test "--set-at STEP:OPTION=VALUE is parsed; a malformed one is an error" {
	var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
	defer arena_state.deinit();
	const arena = arena_state.allocator();
	const base = [_][:0]const u8{ "ocrz-train", "--fonts", "f", "--corpus", "c", "--out", "o" };
	const one = try parseArgs(arena, &(base ++ [_][:0]const u8{ "--set-at", "2000:profile.bleed=0.35" }));
	try testing.expectEqual(@as(usize, 1), one.set_at.items.len);
	try testing.expectEqual(@as(u64, 2000), one.set_at.items[0].step);
	try testing.expectEqualStrings("profile.bleed=0.35", one.set_at.items[0].assignment);
	try testing.expectError(error.InvalidSetAt, parseArgs(arena, &(base ++ [_][:0]const u8{ "--set-at", "profile.bleed=0.35" })));
	try testing.expectError(error.InvalidCharacter, parseArgs(arena, &(base ++ [_][:0]const u8{ "--set-at", "x:profile.bleed=0.35" })));
	// The input height and width limit are scaled to the architecture once, at startup.
	try testing.expectError(error.UnscaledOption, parseArgs(arena, &(base ++ [_][:0]const u8{ "--set-at", "10:max_width=900" })));
}

test "--set-at options apply from their step on, the latest step winning" {
	const base: sample.Options = .{ .real_fraction = 0.1 };
	const set_at = [_]StepSet{
		.{ .step = 300, .assignment = "real_fraction=0.3" },
		.{ .step = 100, .assignment = "real_fraction=0.2" },
		.{ .step = 100, .assignment = "profile.bleed=0.35" },
	};
	try testing.expectEqual(@as(f32, 0.1), (try optionsAt(base, &set_at, 99)).real_fraction);
	const at100 = try optionsAt(base, &set_at, 100);
	try testing.expectEqual(@as(f32, 0.2), at100.real_fraction);
	try testing.expectEqual(@as(f32, 0.35), at100.profile.bleed);
	try testing.expectEqual(@as(f32, 0.2), (try optionsAt(base, &set_at, 299)).real_fraction);
	try testing.expectEqual(@as(f32, 0.3), (try optionsAt(base, &set_at, 300)).real_fraction);
	try testing.expectEqual(@as(f32, 0.3), (try optionsAt(base, &set_at, 100_000)).real_fraction);
	// An unknown option is refused.
	try testing.expectError(error.UnknownField, optionsAt(base, &[_]StepSet{.{ .step = 0, .assignment = "no_such=1" }}, 0));
}

test "re-rendering a GPU batch reuses the worker's memory for that buffer" {
	// Rendered samples are freed by the main thread after the GPU step. With a
	// per-thread allocator that free would land on the main thread's freelist
	// and the worker would take fresh pages every step (run 4 grew to 43 GB),
	// so each worker owns the samples of each buffer and resets them on reuse.
	var fonts = [1]render.Font{try render.Font.init(@embedFile("test_font_serif"))};
	const source: sample.Source = .{ .fonts = &fonts, .books = &.{"It was the best of times, it was the worst of times, it was the age of wisdom, it was the age of foolishness."} };
	var next = std.atomic.Value(usize).init(0);
	var worker: Worker = .{ .params = &.{}, .grads = &.{}, .source = source, .options = .{}, .seed = 7, .step = 0, .next = &next, .count = 6 };
	defer worker.deinit();
	var slots: [6]?sample.Sample = @splat(null);
	var capacity: [3]usize = undefined;
	for (&capacity) |*c| {
		next.store(0, .monotonic);
		worker.rendered = &slots;
		worker.run();
		for (slots) |s| try testing.expect(s != null);
		c.* = worker.render_arenas[0].queryCapacity();
		@memset(&slots, null);
	}
	try testing.expect(capacity[0] > 0);
	try testing.expectEqual(capacity[0], capacity[1]);
	try testing.expectEqual(capacity[0], capacity[2]);
	try testing.expectEqual(@as(usize, 0), worker.render_arenas[1].queryCapacity());
}
