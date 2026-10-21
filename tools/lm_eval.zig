//! Developer tool (not shipped): measure language-model beam decoding
//! (tools/lm.zig) against best-path decoding on an evaluation directory.
//! Usage: ocrz-lm-eval --corpus DIR --model M --eval DIR [--order N] [--width N]
//!                     [--threads N] [--weights a,b,...] [--bonuses a,b,...] [--min-count N]
//! The n-gram model is trained on the corpus's training books with
//! typographic quotes applied. Logits are computed once per line; each
//! weight/bonus pair is then decoded and scored (CER over the whole set).
const std = @import("std");
const ocrz = @import("ocrz");
const text = @import("text");
const corpus_split = @import("corpus_split");
const lm = @import("lm");

const Line = struct { logits: ocrz.recognize.Logits, truth: []const u8 };

fn usage() noreturn {
	std.debug.print("usage: ocrz-lm-eval --corpus DIR --model M --eval DIR [--order N] [--width N] [--threads N] [--weights a,b] [--bonuses a,b]\n", .{});
	std.process.exit(2);
}

fn parseList(arena: std.mem.Allocator, value: []const u8) ![]f32 {
	var out: std.ArrayList(f32) = .empty;
	var it = std.mem.splitScalar(u8, value, ',');
	while (it.next()) |v| try out.append(arena, try std.fmt.parseFloat(f32, v));
	return out.toOwnedSlice(arena);
}

/// Trains on runs of known characters; an unknown character restarts context.
fn trainBook(gpa: std.mem.Allocator, model: *lm.NGram, book: []const u8) !void {
	var run: std.ArrayList(u32) = .empty;
	defer run.deinit(gpa);
	var it = (std.unicode.Utf8View.init(book) catch return).iterator();
	while (it.nextCodepoint()) |cp| {
		if (ocrz.charset.classOf(cp)) |class| {
			try run.append(gpa, class);
		} else {
			try model.train(gpa, run.items);
			run.clearRetainingCapacity();
		}
	}
	try model.train(gpa, run.items);
}

const Job = struct {
	lines: []const Line,
	model: *const lm.NGram,
	options: lm.BeamOptions,
	use_lm: bool,
	next: *std.atomic.Value(usize),
	edits: u64 = 0,
	chars: u64 = 0,
	scored: usize = 0,
	failed: usize = 0,

	fn run(self: *Job) void {
		const gpa = std.heap.smp_allocator;
		while (true) {
			const i = self.next.fetchAdd(1, .monotonic);
			if (i >= self.lines.len) break;
			const line = self.lines[i];
			const labels = if (self.use_lm)
				lm.beamSearch(gpa, line.logits.scores, line.logits.frames, line.logits.classes, self.model, self.options) catch {
				self.failed += 1;
				continue;
			}
			else
				ocrz.ctc.greedyDecode(gpa, f32, line.logits.scores, line.logits.frames, line.logits.classes) catch {
				self.failed += 1;
				continue;
			};
			defer gpa.free(labels);
			const decoded = ocrz.charset.decode(gpa, labels) catch {
				self.failed += 1;
				continue;
			};
			defer gpa.free(decoded);
			const hyp = std.mem.trimEnd(u8, decoded, " ");
			const s = ocrz.metrics.characterScore(gpa, line.truth, hyp) catch {
				self.failed += 1;
				continue;
			};
			self.edits += s.edits;
			self.chars += s.reference_length;
			self.scored += 1;
		}
	}
};

pub fn main(init: std.process.Init) !void {
	const gpa = std.heap.smp_allocator;
	const io = init.io;
	const arena = init.arena.allocator();
	const args = try init.minimal.args.toSlice(arena);
	var corpus_dir: ?[]const u8 = null;
	var model_path: ?[]const u8 = null;
	var eval_dir: ?[]const u8 = null;
	var order: usize = 6;
	var width: usize = 16;
	var threads: usize = 8;
	var weights: []const f32 = &.{ 0.3, 0.6, 1.0 };
	var bonuses: []const f32 = &.{ 0, 1, 2 };
	var min_count: u32 = 1;
	var i: usize = 1;
	while (i + 1 < args.len) : (i += 2) {
		const flag = args[i];
		const v = args[i + 1];
		if (std.mem.eql(u8, flag, "--corpus")) corpus_dir = v else if (std.mem.eql(u8, flag, "--model")) model_path = v else if (std.mem.eql(u8, flag, "--eval")) eval_dir = v else if (std.mem.eql(u8, flag, "--order")) order = try std.fmt.parseInt(usize, v, 10) else if (std.mem.eql(u8, flag, "--width")) width = try std.fmt.parseInt(usize, v, 10) else if (std.mem.eql(u8, flag, "--threads")) threads = try std.fmt.parseInt(usize, v, 10) else if (std.mem.eql(u8, flag, "--weights")) weights = try parseList(arena, v) else if (std.mem.eql(u8, flag, "--bonuses")) bonuses = try parseList(arena, v) else if (std.mem.eql(u8, flag, "--min-count")) min_count = try std.fmt.parseInt(u32, v, 10) else usage();
	}
	if (i != args.len or corpus_dir == null or model_path == null or eval_dir == null) usage();

	const classes = ocrz.charset.class_count;
	var ngram = lm.NGram.init(order, classes);
	const corpus = try corpus_split.loadCorpus(arena, io, corpus_dir.?);
	for (corpus.train.items) |book| {
		const curly = try text.smartQuotes(gpa, book);
		defer gpa.free(curly);
		try trainBook(gpa, &ngram, curly);
	}
	const trained = ngram.entries();
	if (min_count > 1) try ngram.prune(gpa, min_count);
	std.debug.print("{d}-gram model: {d} n-grams ({d} before pruning below {d})\n", .{ order, ngram.entries(), trained, min_count });

	const bytes = try std.Io.Dir.cwd().readFileAlloc(io, model_path.?, gpa, .limited(1 << 30));
	const model = try ocrz.weights.decode(gpa, bytes);
	const architecture = ocrz.recognize.architectureFor(model.meta.architecture) orelse return error.UnknownArchitecture;

	var lines: std.ArrayList(Line) = .empty;
	var dir = try std.Io.Dir.cwd().openDir(io, eval_dir.?, .{ .iterate = true });
	defer dir.close(io);
	var walker = dir.iterate();
	while (try walker.next(io)) |entry| {
		if (!std.mem.endsWith(u8, entry.name, ".pgm")) continue;
		const pgm = try dir.readFileAlloc(io, entry.name, gpa, .limited(1 << 26));
		defer gpa.free(pgm);
		const image = try ocrz.image.decodePnm(gpa, pgm);
		defer image.deinit(gpa);
		const txt_name = try std.fmt.allocPrint(arena, "{s}.txt", .{entry.name[0 .. entry.name.len - 4]});
		const truth = try dir.readFileAlloc(io, txt_name, arena, .limited(1 << 20));
		try lines.append(arena, .{ .logits = try ocrz.recognize.lineLogits(gpa, architecture, model.params, image), .truth = std.mem.trimEnd(u8, truth, " \n") });
	}

	const configs = 1 + weights.len * bonuses.len;
	for (0..configs) |ci| {
		const use_lm = ci > 0;
		const weight = if (use_lm) weights[(ci - 1) / bonuses.len] else 0;
		const bonus = if (use_lm) bonuses[(ci - 1) % bonuses.len] else 0;
		var next = std.atomic.Value(usize).init(0);
		const jobs = try arena.alloc(Job, threads);
		const handles = try arena.alloc(std.Thread, threads);
		for (jobs, handles) |*j, *h| {
			j.* = .{ .lines = lines.items, .model = &ngram, .options = .{ .width = width, .lm_weight = weight, .insertion_bonus = bonus }, .use_lm = use_lm, .next = &next };
			h.* = try std.Thread.spawn(.{}, Job.run, .{j});
		}
		var edits: u64 = 0;
		var chars: u64 = 0;
		var scored: usize = 0;
		var failed: usize = 0;
		for (jobs, handles) |*j, h| {
			h.join();
			edits += j.edits;
			chars += j.chars;
			scored += j.scored;
			failed += j.failed;
		}
		const cer = 100 * @as(f64, @floatFromInt(edits)) / @as(f64, @floatFromInt(@max(chars, 1)));
		if (use_lm) std.debug.print("beam w={d} lm={d:.2} bonus={d:.2}: CER {d:.2}%\n", .{ width, weight, bonus, cer }) else std.debug.print("best path: CER {d:.2}% ({d} lines scored, {d} failed, {d} reference characters)\n", .{ cer, scored, failed, chars });
	}
}
