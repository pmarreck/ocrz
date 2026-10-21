//! Developer tool (not shipped): measure language-model beam decoding
//! (tools/lm.zig) against best-path decoding on an evaluation directory.
//! Usage: ocrz-lm-eval --corpus DIR --model M --eval DIR [--order N] [--width N]
//!                     [--threads N] [--weights a,b,...] [--bonuses a,b,...] [--min-count N]
//!                     [--word-bonuses a,b,...] [--unknown-penalties a,b,...]
//!                     [--min-word-lengths a,b,...]   (per letter; lexicon from the same books)
//!                     [--wordfix true] [--fix-confidences a,b] [--fix-edits a,b]
//!                     [--fix-bonuses a,b] [--fix-margins a,b] [--fix-lm a,b]
//!                     (whole-word layer, tools/wordfix.zig, over the best path)
//!                     [--lm-out FILE] [--value-bits N] [--lexicon-bits N] [--lm-verify true]
//!                     (also write the model as a compact LM file, tools/lm_file.zig;
//!                     verify compares its probabilities with the in-memory model)
//!                     [--lm-file FILE]  (decode with a loaded LM file instead of
//!                     training; without --model, only load, validate and time it)
//!                     [--lines-out FILE]  (per-line reference chars and edits of
//!                     the one decoding configuration, for ocrz-paired; needs one
//!                     weight/bonus/word setting, and at most one lattice beam)
//! The n-gram model is trained on the corpus's training books with
//! typographic quotes applied. Logits are computed once per line; each
//! weight/bonus pair is then decoded and scored (CER over the whole set).
const std = @import("std");
const ocrz = @import("ocrz");
const text = @import("text");
const corpus_split = @import("corpus_split");
const lm = @import("lm");
const wordfix = @import("wordfix");
const lattice = @import("lattice");
const lm_file = @import("lm_file");
const paired = @import("paired");

const Line = struct { logits: ocrz.recognize.Logits, truth: []const u8, name: []const u8 = "" };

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
/// The runs' words also go into `lexicon` (and `words`, if given).
fn trainBook(gpa: std.mem.Allocator, model: *lm.NGram, lexicon: *lm.Lexicon, words: ?*wordfix.WordList, counts: ?*lm_file.Counts, book: []const u8) !void {
	var run: std.ArrayList(u32) = .empty;
	defer run.deinit(gpa);
	var it = (std.unicode.Utf8View.init(book) catch return).iterator();
	while (it.nextCodepoint()) |cp| {
		if (ocrz.charset.classOf(cp)) |class| {
			try run.append(gpa, class);
		} else {
			try model.train(gpa, run.items);
			try lexicon.addText(gpa, run.items);
			if (words) |w| try w.addText(gpa, run.items);
			if (counts) |c| try c.train(gpa, run.items);
			run.clearRetainingCapacity();
		}
	}
	try model.train(gpa, run.items);
	try lexicon.addText(gpa, run.items);
	if (words) |w| try w.addText(gpa, run.items);
	if (counts) |c| try c.train(gpa, run.items);
}

/// Letters of the alphabet's scripts: Latin (with Latin-1, Extended-A/B and
/// Extended Additional), Greek and Cyrillic, minus the signs inside those blocks.
fn isLetter(cp: u21) bool {
	if (cp < 128) return std.ascii.isAlphabetic(@intCast(cp));
	if (cp == 0xD7 or cp == 0xF7 or cp == 0x37E or cp == 0x387) return false;
	return switch (cp) {
		0xC0...0x24F, 0x386...0x3FF, 0x400...0x4FF, 0x1E00...0x1EFF => true,
		else => false,
	};
}

/// Lowercase partner of a letter in those blocks (itself if none).
fn lowerCase(cp: u21) u21 {
	return switch (cp) {
		'A'...'Z', 0xC0...0xD6, 0xD8...0xDE, 0x391...0x3A1, 0x3A3...0x3AB, 0x410...0x42F => cp + 0x20,
		0x400...0x40F => cp + 0x50,
		0x178 => 0xFF,
		0x100...0x137, 0x14A...0x177 => if (cp % 2 == 0) cp + 1 else cp,
		0x139...0x148, 0x179...0x17E => if (cp % 2 == 1) cp + 1 else cp,
		0x1E00...0x1EFF => if (cp % 2 == 0) cp + 1 else cp,
		else => cp,
	};
}

/// Per class: whether it is a letter (forms words), and its lowercase class.
fn letterTables(allocator: std.mem.Allocator) !struct { letter: []bool, fold: []u32 } {
	const classes = ocrz.charset.class_count;
	const letter = try allocator.alloc(bool, classes);
	errdefer allocator.free(letter);
	const fold = try allocator.alloc(u32, classes);
	letter[0] = false;
	fold[0] = 0;
	for (1..classes) |c| {
		const class: u32 = @intCast(c);
		const cp = ocrz.charset.symbolOf(class).?;
		letter[c] = isLetter(cp);
		fold[c] = class;
		if (letter[c]) if (ocrz.charset.classOf(lowerCase(cp))) |lower| if (isLetter(lowerCase(cp))) {
			fold[c] = lower;
		};
	}
	return .{ .letter = letter, .fold = fold };
}

const Job = struct {
	lines: []const Line,
	model: *const lm.NGram,
	lexicon: *const lm.Lexicon,
	options: lm.BeamOptions,
	/// When set, decode with the whole-word layer instead.
	fix: ?wordfix.FixOptions = null,
	words: ?*const wordfix.WordList = null,
	use_lm: bool,
	next: *std.atomic.Value(usize),
	edits: u64 = 0,
	chars: u64 = 0,
	scored: usize = 0,
	failed: usize = 0,
	/// When set, each line's counts by line index.
	per_line: ?[]paired.LineCount = null,

	fn run(self: *Job) void {
		const gpa = std.heap.smp_allocator;
		while (true) {
			const i = self.next.fetchAdd(1, .monotonic);
			if (i >= self.lines.len) break;
			const line = self.lines[i];
			const labels = if (self.fix) |fix_options| fix: {
				if (!self.use_lm) break :fix wordfix.fixLine(gpa, line.logits.scores, line.logits.frames, line.logits.classes, self.words.?, self.model, fix_options) catch {
					self.failed += 1;
					continue;
				};
				const base = lm.beamSearchWords(gpa, line.logits.scores, line.logits.frames, line.logits.classes, self.model, self.lexicon, self.options) catch {
					self.failed += 1;
					continue;
				};
				defer gpa.free(base);
				break :fix wordfix.fixReading(gpa, line.logits.scores, line.logits.frames, line.logits.classes, base, self.words.?, self.model, fix_options) catch {
					self.failed += 1;
					continue;
				};
			} else if (self.use_lm)
				lm.beamSearchWords(gpa, line.logits.scores, line.logits.frames, line.logits.classes, self.model, self.lexicon, self.options) catch {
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
			if (self.per_line) |pl| pl[i] = .{ .line = line.name, .ref = s.reference_length, .edits = s.edits };
		}
	}
};

/// Reference text as recognizer classes (unknown characters never match).
fn referenceClasses(allocator: std.mem.Allocator, truth: []const u8) ![]u32 {
	var out: std.ArrayList(u32) = .empty;
	errdefer out.deinit(allocator);
	var it = (try std.unicode.Utf8View.init(truth)).iterator();
	while (it.nextCodepoint()) |cp| try out.append(allocator, ocrz.charset.classOf(cp) orelse lattice.unmatched);
	return out.toOwnedSlice(allocator);
}

fn nowNs() u64 {
	var ts: std.posix.timespec = undefined;
	_ = std.posix.system.clock_gettime(.MONOTONIC, &ts);
	return @as(u64, @intCast(ts.sec)) * std.time.ns_per_s + @as(u64, @intCast(ts.nsec));
}

/// Per line at one lattice beam: build + encode the lattice, decode the bytes,
/// run the beam search over it, and record size, times, CER and oracle edits.
/// beam < 0 means the full-logit decoder instead (timed the same way).
const LatticeJob = struct {
	lines: []const Line,
	model: *const lm.NGram,
	lexicon: *const lm.Lexicon,
	options: lm.BeamOptions,
	beam: f32,
	/// When set, decode with this loaded LM file instead of model and lexicon.
	file: ?*const lm_file.Model = null,
	next: *std.atomic.Value(usize),
	bytes: []usize,
	edits: u64 = 0,
	oracle: u64 = 0,
	reachable: usize = 0,
	chars: u64 = 0,
	build_ns: u64 = 0,
	decode_ns: u64 = 0,
	failed: usize = 0,
	/// When set, each line's counts by line index.
	per_line: ?[]paired.LineCount = null,

	fn run(self: *LatticeJob) void {
		self.work() catch {
			self.failed += 1;
		};
	}

	fn work(self: *LatticeJob) !void {
		const gpa = std.heap.smp_allocator;
		while (true) {
			const i = self.next.fetchAdd(1, .monotonic);
			if (i >= self.lines.len) break;
			const line = self.lines[i];
			const lg = line.logits;
			var labels: []u32 = undefined;
			if (self.beam < 0) {
				const t0 = nowNs();
				labels = if (self.file) |file|
					try lm.beamSearchWordsWith(gpa, lg.scores, lg.frames, lg.classes, @as(?*const lm_file.Model, file), @as(?*const lm_file.Model, file), self.options)
				else
					try lm.beamSearchWords(gpa, lg.scores, lg.frames, lg.classes, self.model, self.lexicon, self.options);
				self.decode_ns += nowNs() - t0;
				self.bytes[i] = lg.frames * lg.classes * @sizeOf(f32);
			} else {
				const t0 = nowNs();
				const built = try lattice.build(gpa, lg.scores, lg.frames, lg.classes, self.beam, true);
				defer built.deinit(gpa);
				const encoded = try lattice.encode(gpa, built.slots());
				defer gpa.free(encoded);
				const t1 = nowNs();
				const received = try lattice.decode(gpa, encoded);
				defer received.deinit(gpa);
				labels = if (self.file) |file|
					try lm.beamSearchLatticeWith(gpa, received.slots(), lg.classes, @as(?*const lm_file.Model, file), @as(?*const lm_file.Model, file), self.options)
				else
					try lm.beamSearchLattice(gpa, received.slots(), lg.classes, self.model, self.lexicon, self.options);
				const t2 = nowNs();
				self.build_ns += t1 - t0;
				self.decode_ns += t2 - t1;
				self.bytes[i] = encoded.len;
				const reference = try referenceClasses(gpa, line.truth);
				defer gpa.free(reference);
				const o = try lattice.oracleEdits(gpa, received.slots(), reference);
				self.oracle += o;
				if (o == 0) self.reachable += 1;
			}
			defer gpa.free(labels);
			const decoded = try ocrz.charset.decode(gpa, labels);
			defer gpa.free(decoded);
			const s = try ocrz.metrics.characterScore(gpa, line.truth, std.mem.trimEnd(u8, decoded, " "));
			self.edits += s.edits;
			self.chars += s.reference_length;
			if (self.per_line) |pl| pl[i] = .{ .line = line.name, .ref = s.reference_length, .edits = s.edits };
		}
	}
};

/// Per line, config-independent: the lattice as received (encoded, decoded),
/// the oracle reading and its scores.
const Prepared = struct {
	lattice: lattice.Lattice,
	reference: []u32,
	oracle_edits: usize,
	oracle: []u32,
	oracle_text: []u8,
	/// characterScore of the trimmed oracle text (comparable with the pick's).
	oracle_cer_edits: usize,
};

fn prepareLine(gpa: std.mem.Allocator, line: Line, beam: f32) !Prepared {
	const lg = line.logits;
	const built = try lattice.build(gpa, lg.scores, lg.frames, lg.classes, beam, true);
	defer built.deinit(gpa);
	const encoded = try lattice.encode(gpa, built.slots());
	defer gpa.free(encoded);
	const received = try lattice.decode(gpa, encoded);
	const reference = try referenceClasses(gpa, line.truth);
	const oracle = try lattice.oraclePath(gpa, received.slots(), reference);
	const oracle_text = try ocrz.charset.decode(gpa, oracle);
	const s = try ocrz.metrics.characterScore(gpa, line.truth, std.mem.trimEnd(u8, oracle_text, " "));
	return .{ .lattice = received, .reference = reference, .oracle_edits = try lattice.oracleEdits(gpa, received.slots(), reference), .oracle = oracle, .oracle_text = oracle_text, .oracle_cer_edits = s.edits };
}

/// Word-layer diagnosis: per configuration and line, the beam's pick and the
/// oracle reading, each force-scored under the same objective (lm.pathTerms),
/// written as one tab-separated row for offline classification.
const DiagJob = struct {
	lines: []const Line,
	prepared: []const Prepared,
	model: *const lm.NGram,
	lexicon: *const lm.Lexicon,
	options: lm.BeamOptions,
	next: *std.atomic.Value(usize),
	rows: [][]u8,
	failed: usize = 0,

	fn run(self: *DiagJob) void {
		self.work() catch {
			self.failed += 1;
		};
	}

	fn work(self: *DiagJob) !void {
		const gpa = std.heap.smp_allocator;
		while (true) {
			const i = self.next.fetchAdd(1, .monotonic);
			if (i >= self.lines.len) break;
			const line = self.lines[i];
			const p = self.prepared[i];
			const slots = p.lattice.slots();
			const picked = try lm.beamSearchLatticeScored(gpa, slots, line.logits.classes, self.model, self.lexicon, self.options);
			defer gpa.free(picked.labels);
			const pick_text = try ocrz.charset.decode(gpa, picked.labels);
			defer gpa.free(pick_text);
			const s = try ocrz.metrics.characterScore(gpa, line.truth, std.mem.trimEnd(u8, pick_text, " "));
			const pf = try lm.pathTerms(gpa, slots, picked.labels, self.model, self.lexicon, self.options);
			const of = try lm.pathTerms(gpa, slots, p.oracle, self.model, self.lexicon, self.options);
			const o = self.options;
			self.rows[i] = try std.fmt.allocPrint(gpa, "{s}\t{d}\t{d:.3}\t{d:.3}\t{d:.3}\t{d:.3}\t{d}\t{d}\t{d}\t{d}\t{d}\t{d:.6}\t{d:.6}\t{d:.6}\t{d}\t{d}\t{d}\t{d:.6}\t{d:.6}\t{d}\t{d}\t{d}\t{s}\t{s}\t{s}\n", .{
				line.name,                                   o.width,     o.lm_weight,  o.insertion_bonus, o.word_bonus, o.unknown_penalty,
				s.reference_length,                          s.edits,     p.oracle_edits, p.oracle_cer_edits, @intFromBool(p.oracle_edits == 0),
				picked.terms.ctc,                            pf.ctc,      pf.lm,        pf.length,         pf.known,     pf.unknown,
				of.ctc,                                      of.lm,       of.length,    of.known,          of.unknown,
				line.truth,                                  pick_text,   p.oracle_text,
			});
		}
	}
};

fn diagnose(arena: std.mem.Allocator, io: std.Io, path: []const u8, lines: []Line, model: *const lm.NGram, lexicon: *const lm.Lexicon, configs: []const lm.BeamOptions, beam: f32, threads: usize) !void {
	const gpa = std.heap.smp_allocator;
	const ByName = struct {
		fn less(_: void, a: Line, b: Line) bool {
			return std.mem.lessThan(u8, a.name, b.name);
		}
	};
	std.mem.sort(Line, lines, {}, ByName.less);
	const prepared = try arena.alloc(Prepared, lines.len);
	for (lines, prepared) |line, *p| p.* = try prepareLine(gpa, line, beam);
	var out: std.ArrayList(u8) = .empty;
	try out.appendSlice(arena, "line\twidth\tlm_weight\tbonus\tword_bonus\tunknown_penalty\tref_chars\tpick_edits\toracle_edits\toracle_cer_edits\treachable\tpick_beam_ctc\tpick_ctc\tpick_lm\tpick_len\tpick_known\tpick_unknown\toracle_ctc\toracle_lm\toracle_len\toracle_known\toracle_unknown\ttruth\tpick\toracle\n");
	const rows = try arena.alloc([]u8, lines.len);
	for (configs) |options| {
		var next = std.atomic.Value(usize).init(0);
		const jobs = try arena.alloc(DiagJob, threads);
		const handles = try arena.alloc(std.Thread, threads);
		for (jobs, handles) |*j, *h| {
			j.* = .{ .lines = lines, .prepared = prepared, .model = model, .lexicon = lexicon, .options = options, .next = &next, .rows = rows };
			h.* = try std.Thread.spawn(.{}, DiagJob.run, .{j});
		}
		for (jobs, handles) |*j, h| {
			h.join();
			if (j.failed > 0) return error.DiagnosisFailed;
		}
		for (rows) |r| {
			try out.appendSlice(arena, r);
			gpa.free(r);
		}
		std.debug.print("diagnosed width={d} lm={d:.2} bonus={d:.2} word={d:.2} unknown={d:.2}\n", .{ options.width, options.lm_weight, options.insertion_bonus, options.word_bonus, options.unknown_penalty });
	}
	try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = path, .data = out.items });
}

fn latticeSweep(arena: std.mem.Allocator, lines: []const Line, model: *const lm.NGram, lexicon: *const lm.Lexicon, file: ?*const lm_file.Model, options: lm.BeamOptions, beams: []const f32, threads: usize, per_line: ?[]paired.LineCount) !usize {
	std.debug.print("lattice: beam | oracle CER | reachable lines | CER | bytes/line mean p95 | build ms/line | decode ms/line\n", .{});
	const sizes = try arena.alloc(usize, lines.len);
	var failed: usize = 0;
	for (beams) |beam| {
		var next = std.atomic.Value(usize).init(0);
		const jobs = try arena.alloc(LatticeJob, threads);
		const handles = try arena.alloc(std.Thread, threads);
		for (jobs, handles) |*j, *h| {
			j.* = .{ .lines = lines, .model = model, .lexicon = lexicon, .file = file, .options = options, .beam = beam, .next = &next, .bytes = sizes, .per_line = per_line };
			h.* = try std.Thread.spawn(.{}, LatticeJob.run, .{j});
		}
		var sum: LatticeJob = .{ .lines = lines, .model = model, .lexicon = lexicon, .options = options, .beam = beam, .next = &next, .bytes = sizes };
		for (jobs, handles) |*j, h| {
			h.join();
			inline for (.{ "edits", "oracle", "reachable", "chars", "build_ns", "decode_ns", "failed" }) |f| @field(sum, f) += @field(j, f);
		}
		std.mem.sort(usize, sizes, {}, std.sort.asc(usize));
		var total_bytes: usize = 0;
		for (sizes) |b| total_bytes += b;
		const n: f64 = @floatFromInt(lines.len);
		const chars: f64 = @floatFromInt(@max(sum.chars, 1));
		const p95 = sizes[@min(sizes.len - 1, (sizes.len * 95) / 100)];
		std.debug.print("lattice: {d:.2} | {d:.3}% | {d}/{d} | {d:.2}% | {d:.0} {d} | {d:.3} | {d:.3}{s}\n", .{
			beam,
			100 * @as(f64, @floatFromInt(sum.oracle)) / chars,
			sum.reachable,
			lines.len,
			100 * @as(f64, @floatFromInt(sum.edits)) / chars,
			@as(f64, @floatFromInt(total_bytes)) / n,
			p95,
			@as(f64, @floatFromInt(sum.build_ns)) / n / 1e6,
			@as(f64, @floatFromInt(sum.decode_ns)) / n / 1e6,
			if (sum.failed > 0) " FAILED LINES" else "",
		});
		failed += sum.failed;
	}
	return failed;
}

/// Writes per-line counts for ocrz-paired; refuses if any line failed.
fn writeLines(arena: std.mem.Allocator, io: std.Io, path: []const u8, per_line: []paired.LineCount, failed: usize) !void {
	if (failed > 0) return error.FailedLines;
	const bytes = try paired.formatLineCounts(arena, per_line);
	try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = path, .data = bytes });
	std.debug.print("wrote {s}: {d} lines\n", .{ path, per_line.len });
}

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
	var word_bonuses: []const f32 = &.{0};
	var unknown_penalties: []const f32 = &.{0};
	var min_lengths: []const f32 = &.{1};
	var use_fix = false;
	var fix_over_beam = false;
	var fix_confidences: []const f32 = &.{0.9};
	var fix_edits: []const f32 = &.{2};
	var fix_bonuses: []const f32 = &.{1};
	var fix_margins: []const f32 = &.{0.5};
	var fix_lm: []const f32 = &.{0};
	var lattice_beams: []const f32 = &.{};
	var diagnose_widths: []const f32 = &.{};
	var diagnose_out: ?[]const u8 = null;
	var lines_out: ?[]const u8 = null;
	var lm_out: ?[]const u8 = null;
	var lm_in: ?[]const u8 = null;
	var value_bits: u8 = 0;
	var lexicon_bits: u8 = 16;
	var lm_verify = false;
	var i: usize = 1;
	while (i + 1 < args.len) : (i += 2) {
		const flag = args[i];
		const v = args[i + 1];
		if (std.mem.eql(u8, flag, "--corpus")) corpus_dir = v else if (std.mem.eql(u8, flag, "--model")) model_path = v else if (std.mem.eql(u8, flag, "--eval")) eval_dir = v else if (std.mem.eql(u8, flag, "--order")) order = try std.fmt.parseInt(usize, v, 10) else if (std.mem.eql(u8, flag, "--width")) width = try std.fmt.parseInt(usize, v, 10) else if (std.mem.eql(u8, flag, "--threads")) threads = try std.fmt.parseInt(usize, v, 10) else if (std.mem.eql(u8, flag, "--weights")) weights = try parseList(arena, v) else if (std.mem.eql(u8, flag, "--bonuses")) bonuses = try parseList(arena, v) else if (std.mem.eql(u8, flag, "--min-count")) min_count = try std.fmt.parseInt(u32, v, 10) else if (std.mem.eql(u8, flag, "--word-bonuses")) word_bonuses = try parseList(arena, v) else if (std.mem.eql(u8, flag, "--unknown-penalties")) unknown_penalties = try parseList(arena, v) else if (std.mem.eql(u8, flag, "--min-word-lengths")) min_lengths = try parseList(arena, v) else if (std.mem.eql(u8, flag, "--wordfix")) use_fix = std.mem.eql(u8, v, "true") else if (std.mem.eql(u8, flag, "--fix-over-beam")) fix_over_beam = std.mem.eql(u8, v, "true") else if (std.mem.eql(u8, flag, "--fix-confidences")) fix_confidences = try parseList(arena, v) else if (std.mem.eql(u8, flag, "--fix-edits")) fix_edits = try parseList(arena, v) else if (std.mem.eql(u8, flag, "--fix-bonuses")) fix_bonuses = try parseList(arena, v) else if (std.mem.eql(u8, flag, "--fix-margins")) fix_margins = try parseList(arena, v) else if (std.mem.eql(u8, flag, "--fix-lm")) fix_lm = try parseList(arena, v) else if (std.mem.eql(u8, flag, "--lattice-beams")) lattice_beams = try parseList(arena, v) else if (std.mem.eql(u8, flag, "--lm-out")) lm_out = v else if (std.mem.eql(u8, flag, "--lm-file")) lm_in = v else if (std.mem.eql(u8, flag, "--value-bits")) value_bits = try std.fmt.parseInt(u8, v, 10) else if (std.mem.eql(u8, flag, "--lexicon-bits")) lexicon_bits = try std.fmt.parseInt(u8, v, 10) else if (std.mem.eql(u8, flag, "--lm-verify")) lm_verify = std.mem.eql(u8, v, "true") else if (std.mem.eql(u8, flag, "--diagnose-widths")) diagnose_widths = try parseList(arena, v) else if (std.mem.eql(u8, flag, "--diagnose-out")) diagnose_out = v else if (std.mem.eql(u8, flag, "--lines-out")) lines_out = v else usage();
	}
	if (i != args.len) usage();
	if (lm_in == null and corpus_dir == null) usage();
	if (lm_in == null and (model_path == null or eval_dir == null) and lm_out == null) usage();

	const classes = ocrz.charset.class_count;
	var ngram = lm.NGram.init(order, classes);
	const tables = try letterTables(arena);
	var lexicon = lm.Lexicon.init(tables.letter, tables.fold);
	var word_list = wordfix.WordList.init(tables.letter, tables.fold);
	var counts = lm_file.Counts.init(order, classes);
	var file_model: ?lm_file.Model = null;
	var file_bytes: []const u8 = &.{};
	if (lm_in) |path| {
		const t0 = nowNs();
		file_bytes = try std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(1 << 31));
		const t1 = nowNs();
		file_model = try lm_file.Model.load(file_bytes);
		const t2 = nowNs();
		std.debug.print("lm file: {d} bytes, {d}-gram, {d} n-grams, value bits {d}; read {d:.1} ms, validate {d:.1} ms\n", .{ file_bytes.len, file_model.?.order, file_model.?.entries(), file_model.?.value_bits, @as(f64, @floatFromInt(t1 - t0)) / 1e6, @as(f64, @floatFromInt(t2 - t1)) / 1e6 });
		const s = file_model.?.sectionBytes();
		std.debug.print("lm file sections: classes {d}, offsets {d}, values {d}, lexicon and tables {d} bytes\n", .{ s.classes, s.offsets, s.values, s.lexicon });
		if (model_path == null or eval_dir == null) return;
	} else {
		const corpus = try corpus_split.loadCorpus(arena, io, corpus_dir.?);
		for (corpus.train.items) |book| {
			const curly = try text.smartQuotes(gpa, book);
			defer gpa.free(curly);
			try trainBook(gpa, &ngram, &lexicon, if (use_fix) &word_list else null, if (lm_out != null) &counts else null, curly);
		}
		std.debug.print("lexicon: {d} words\n", .{lexicon.words.count()});
		const trained = ngram.entries();
		if (min_count > 1) try ngram.prune(gpa, min_count);
		std.debug.print("{d}-gram model: {d} n-grams ({d} before pruning below {d})\n", .{ order, ngram.entries(), trained, min_count });
	}
	if (lm_out) |path| {
		if (min_count > 1) try counts.prune(gpa, min_count);
		const hashes = try arena.alloc(u64, lexicon.words.count());
		var hit = lexicon.words.keyIterator();
		var h: usize = 0;
		while (hit.next()) |key| : (h += 1) hashes[h] = key.*;
		const t0 = nowNs();
		const bytes = try lm_file.build(gpa, &counts, hashes, tables.letter, tables.fold, .{ .value_bits = value_bits, .remainder_bits = lexicon_bits });
		const t1 = nowNs();
		try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = path, .data = bytes });
		std.debug.print("wrote {s}: {d} bytes (value bits {d}, lexicon bits {d}), built in {d:.0} ms\n", .{ path, bytes.len, value_bits, lexicon_bits, @as(f64, @floatFromInt(t1 - t0)) / 1e6 });
		counts.deinit(gpa);
		file_bytes = bytes;
		file_model = try lm_file.Model.load(bytes);
		if (model_path == null or eval_dir == null) return;
	}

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
		try lines.append(arena, .{ .logits = try ocrz.recognize.lineLogits(gpa, architecture, model.params, image), .truth = std.mem.trimEnd(u8, truth, " \n"), .name = try arena.dupe(u8, entry.name[0 .. entry.name.len - 4]) });
	}

	// Best path first (null), then every combination of the decoding knobs.
	const Config = struct { beam: ?lm.BeamOptions = null, fix: ?wordfix.FixOptions = null };
	var configs: std.ArrayList(Config) = .empty;
	try configs.append(arena, .{});
	for (weights) |w| for (bonuses) |b| for (word_bonuses) |wb| for (unknown_penalties) |up| for (min_lengths) |ml| {
		try configs.append(arena, .{ .beam = .{ .width = width, .lm_weight = w, .insertion_bonus = b, .word_bonus = wb, .unknown_penalty = up, .min_word_length = @intFromFloat(ml) } });
	};
	if (use_fix) for (fix_confidences) |fc| for (fix_edits) |fe| for (fix_bonuses) |fb| for (fix_margins) |fm| for (fix_lm) |fl| {
		try configs.append(arena, .{ .beam = if (fix_over_beam) configs.items[1].beam else null, .fix = .{ .word_confidence = fc, .max_edits = @intFromFloat(fe), .known_bonus = fb, .margin = fm, .lm_weight = fl } });
	};
	if (use_fix) std.debug.print("word list: {d} words\n", .{word_list.count()});
	// Lattice handoff (tools/lattice.zig) with the first beam configuration;
	// a negative beam times the full-logit decoder instead.
	// Word-layer diagnosis (TSV to --diagnose-out) at the first lattice beam: every
	// beam configuration at every width.
	// --lines-out records exactly one decoding configuration (after best path).
	if (lines_out != null and configs.items.len != 2) usage();
	const per_line: ?[]paired.LineCount = if (lines_out != null) try arena.alloc(paired.LineCount, lines.items.len) else null;
	if (diagnose_widths.len > 0) {
		if (lines_out != null) usage();
		if (lattice_beams.len == 0 or configs.items.len < 2 or diagnose_out == null) usage();
		var diag_configs: std.ArrayList(lm.BeamOptions) = .empty;
		for (diagnose_widths) |w| for (configs.items[1..]) |c| if (c.beam) |b| if (c.fix == null) {
			var o = b;
			o.width = @intFromFloat(w);
			try diag_configs.append(arena, o);
		};
		return diagnose(arena, io, diagnose_out.?, lines.items, &ngram, &lexicon, diag_configs.items, lattice_beams[0], threads);
	}
	if (lattice_beams.len > 0) {
		if (configs.items.len < 2) usage();
		if (lm_verify) try verifyFile(gpa, lines.items, &ngram, &lexicon, &file_model.?);
		const use_file: ?*const lm_file.Model = if (file_model != null) &file_model.? else null;
		if (lines_out != null and lattice_beams.len != 1) usage();
		const failed = try latticeSweep(arena, lines.items, &ngram, &lexicon, use_file, configs.items[1].beam.?, lattice_beams, threads, per_line);
		if (lines_out) |path| try writeLines(arena, io, path, per_line.?, failed);
		return;
	}
	for (configs.items, 0..) |config, config_index| {
		const record = config_index == configs.items.len - 1;
		const use_lm = config.beam != null;
		const options = config.beam orelse lm.BeamOptions{};
		var next = std.atomic.Value(usize).init(0);
		const jobs = try arena.alloc(Job, threads);
		const handles = try arena.alloc(std.Thread, threads);
		for (jobs, handles) |*j, *h| {
			j.* = .{ .lines = lines.items, .model = &ngram, .lexicon = &lexicon, .options = options, .use_lm = use_lm, .fix = config.fix, .words = &word_list, .next = &next, .per_line = if (record) per_line else null };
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
		if (config.fix) |fo| std.debug.print("wordfix{s} conf={d:.2} edits={d} bonus={d:.2} margin={d:.2} lm={d:.2}: CER {d:.2}%\n", .{ if (use_lm) " over beam" else "", fo.word_confidence, fo.max_edits, fo.known_bonus, fo.margin, fo.lm_weight, cer }) else if (use_lm) std.debug.print("beam w={d} lm={d:.2} bonus={d:.2} word={d:.2} unknown={d:.2} min={d}: CER {d:.2}%\n", .{ width, options.lm_weight, options.insertion_bonus, options.word_bonus, options.unknown_penalty, options.min_word_length, cer }) else std.debug.print("best path: CER {d:.2}% ({d} lines scored, {d} failed, {d} reference characters)\n", .{ cer, scored, failed, chars });
		if (record) if (lines_out) |path| try writeLines(arena, io, path, per_line.?, failed);
	}
}

/// Compares a loaded LM file with the in-memory model on every reference
/// position of the evaluation lines (all classes, the full usable context) and
/// on the lexicon's verdict for every reference word.
fn verifyFile(gpa: std.mem.Allocator, lines: []const Line, model: *const lm.NGram, lexicon: *const lm.Lexicon, file: *const lm_file.Model) !void {
	var queries: usize = 0;
	var unequal: usize = 0;
	var max_err: f64 = 0;
	var sum_err: f64 = 0;
	var word_disagree: usize = 0;
	var words: usize = 0;
	for (lines) |line| {
		const ref = try referenceClasses(gpa, line.truth);
		defer gpa.free(ref);
		var start: usize = 0;
		for (0..ref.len + 1) |p| {
			const ok = p < ref.len and ref[p] != lattice.unmatched;
			if (ok and lexicon.isLetter(ref[p])) continue;
			if (p > start) {
				words += 1;
				if (lexicon.containsWord(ref[start..p]) != file.containsWord(ref[start..p])) word_disagree += 1;
			}
			start = p + 1;
		}
		var run_start: usize = 0;
		for (ref, 0..) |c, p| {
			if (c == lattice.unmatched) {
				run_start = p + 1;
				continue;
			}
			const ctx = ref[@max(run_start, p -| (model.order - 1))..p];
			for (1..file.classes) |k| {
				const a = model.probability(ctx, @intCast(k));
				const b = file.probability(ctx, @intCast(k));
				queries += 1;
				if (@as(u64, @bitCast(a)) != @as(u64, @bitCast(b))) unequal += 1;
				const err = @abs(@log(a) - @log(b));
				max_err = @max(max_err, err);
				sum_err += err;
			}
		}
	}
	std.debug.print("verify: {d} queries, {d} not bit-equal, log-prob error max {d:.5} mean {d:.6} nats; lexicon disagrees on {d} of {d} reference words\n", .{ queries, unequal, max_err, sum_err / @as(f64, @floatFromInt(@max(queries, 1))), word_disagree, words });
}

const testing = std.testing;

test "letter and case tables classify the whole alphabet" {
	const tables = try letterTables(testing.allocator);
	defer testing.allocator.free(tables.letter);
	defer testing.allocator.free(tables.fold);
	const classes = ocrz.charset.class_count;
	try testing.expectEqual(classes, tables.letter.len);
	try testing.expect(!tables.letter[0]); // blank
	for (1..classes) |c| {
		const class: u32 = @intCast(c);
		const cp = ocrz.charset.symbolOf(class).?;
		const folded = tables.fold[c];
		// Folding is idempotent and keeps letters letters, non-letters fixed.
		try testing.expectEqual(folded, tables.fold[folded]);
		try testing.expectEqual(tables.letter[c], tables.letter[folded]);
		if (!tables.letter[c]) try testing.expectEqual(class, folded);
		if (cp < 128) try testing.expectEqual(std.ascii.isAlphabetic(@intCast(cp)), tables.letter[c]);
	}
	const cls = ocrz.charset.classOf;
	for ("AZaz") |ch| try testing.expect(tables.letter[cls(ch).?]);
	for ("09 .,;:!?'\"-()") |ch| try testing.expect(!tables.letter[cls(ch).?]);
	for ([_]u21{ 0xE9, 0xC9, 0xDF, 0x153 }) |cp| if (cls(cp)) |c| try testing.expect(tables.letter[c]); // é É ß œ
	for ([_]u21{ 0x2014, 0x2019, 0x201C, 0xD7, 0xA7 }) |cp| if (cls(cp)) |c| try testing.expect(!tables.letter[c]); // — ’ “ × §
	try testing.expectEqual(cls('a').?, tables.fold[cls('A').?]);
	if (cls(0xC9)) |e| try testing.expectEqual(cls(0xE9).?, tables.fold[e]);
}
