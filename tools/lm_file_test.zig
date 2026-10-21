
//! Tests of the compact LM file (src/lm_file.zig) against the in-memory
//! n-gram model and lexicon it serializes (tools/lm.zig): bit-exact
//! probabilities, quantization tolerance, lexicon membership and decoding.
const std = @import("std");
const lm = @import("lm");
const lm_file = @import("ocrz").lm_file;
const Allocator = std.mem.Allocator;
const Counts = lm_file.Counts;
const Model = lm_file.Model;
const BuildOptions = lm_file.BuildOptions;
const build = lm_file.build;
const max_order = lm_file.max_order;
const class_bits = lm_file.class_bits;
const testing = std.testing;

/// A small Markov-ish class sequence with repeated structure, so pruning and
/// every trie level have work to do.
fn sampleText(allocator: Allocator, seed: u64, len: usize, classes: u32) ![]u32 {
	var prng = std.Random.DefaultPrng.init(seed);
	const r = prng.random();
	const out = try allocator.alloc(u32, len);
	var prev: u32 = 1;
	for (out) |*c| {
		c.* = if (r.uintLessThan(u32, 3) == 0) 1 + r.uintLessThan(u32, classes - 1) else 1 + (prev * 7 + r.uintLessThan(u32, 2)) % (classes - 1);
		prev = c.*;
	}
	return out;
}

const Fixture = struct {
	ngram: lm.NGram,
	counts: Counts,
	lexicon: lm.Lexicon,
	text: []u32,
	letter: []bool,
	fold: []u32,

	fn init(allocator: Allocator, order: usize, min_count: u32) !Fixture {
		return initSized(allocator, order, min_count, 3000);
	}

	fn initSized(allocator: Allocator, order: usize, min_count: u32, len: usize) !Fixture {
		const classes = 12;
		var f: Fixture = .{ .ngram = lm.NGram.init(order, classes), .counts = Counts.init(order, classes), .lexicon = undefined, .text = try sampleText(allocator, 11, len, classes), .letter = try allocator.alloc(bool, classes), .fold = try allocator.alloc(u32, classes) };
		// Classes 1..8 are letters, 5..8 fold to 1..4; 9..11 separate words.
		for (f.letter, f.fold, 0..) |*l, *fo, c| {
			l.* = c >= 1 and c <= 8;
			fo.* = if (c >= 5 and c <= 8) @intCast(c - 4) else @intCast(c);
		}
		f.lexicon = lm.Lexicon.init(f.letter, f.fold);
		// Train in runs split at class 11, as the corpus trainer splits at unknowns.
		var start: usize = 0;
		for (0..f.text.len + 1) |i| {
			if (i < f.text.len and f.text[i] != 11) continue;
			try f.ngram.train(allocator, f.text[start..i]);
			try f.counts.train(allocator, f.text[start..i]);
			try f.lexicon.addText(allocator, f.text[start..i]);
			start = i + 1;
		}
		if (min_count > 1) {
			try f.ngram.prune(allocator, min_count);
			try f.counts.prune(allocator, min_count);
		}
		return f;
	}

	fn deinit(self: *Fixture, allocator: Allocator) void {
		self.ngram.deinit(allocator);
		self.counts.deinit(allocator);
		self.lexicon.deinit(allocator);
		allocator.free(self.text);
		allocator.free(self.letter);
		allocator.free(self.fold);
	}

	fn words(self: *const Fixture, allocator: Allocator) ![]u64 {
		const out = try allocator.alloc(u64, self.lexicon.words.count());
		var it = self.lexicon.words.keyIterator();
		var i: usize = 0;
		while (it.next()) |k| : (i += 1) out[i] = k.*;
		return out;
	}

	fn file(self: *const Fixture, allocator: Allocator, options: BuildOptions) ![]u8 {
		const w = try self.words(allocator);
		defer allocator.free(w);
		return build(allocator, &self.counts, w, self.letter, self.fold, options);
	}
};

/// Contexts to probe: every corpus position's trailing context (all lengths up
/// to order - 1), plus random ones that the corpus never contains.
fn forEachProbe(f: *const Fixture, order: usize, ctx: anytype, comptime check: fn (@TypeOf(ctx), []const u32, u32) anyerror!void) !void {
	var prng = std.Random.DefaultPrng.init(5);
	var random_ctx: [max_order]u32 = undefined;
	for (0..f.text.len) |i| {
		for (0..order) |k| {
			if (k > i) break;
			for (0..12) |c| try check(ctx, f.text[i - k .. i], @intCast(c));
		}
		const n = prng.random().uintLessThan(usize, order);
		for (random_ctx[0..n]) |*c| c.* = prng.random().uintLessThan(u32, 12);
		for (0..12) |c| try check(ctx, random_ctx[0..n], @intCast(c));
	}
}

test "an exact file reproduces the in-memory model's probabilities bit for bit" {
	for ([_]usize{ 1, 3, 5 }) |order| for ([_]u32{ 1, 2, 4 }) |min_count| {
		var f = try Fixture.init(testing.allocator, order, min_count);
		defer f.deinit(testing.allocator);
		const bytes = try f.file(testing.allocator, .{});
		defer testing.allocator.free(bytes);
		const model = try Model.load(bytes);
		try testing.expectEqual(order, model.order);
		try testing.expectEqual(@as(usize, 12), model.classes);
		const Ctx = struct {
			model: *const Model,
			ngram: *const lm.NGram,
			fn check(self: @This(), context: []const u32, class: u32) !void {
				const want = self.ngram.probability(context, class);
				const got = self.model.probability(context, class);
				try testing.expectEqual(@as(u64, @bitCast(want)), @as(u64, @bitCast(got)));
			}
		};
		try forEachProbe(&f, order, Ctx{ .model = &model, .ngram = &f.ngram }, Ctx.check);
	};
}

test "quantized files stay within a stated log-probability tolerance" {
	// Stated tolerances (log-probability error against the exact model over
	// every probe of the fixture; measured 0.087 / 0.0008 and 0.53 / 0.020):
	// 8-bit at most 0.1 nats, 0.002 on average; 4-bit 0.6 and 0.03.
	const cases = [_]struct { bits: u8, max: f64, mean: f64 }{ .{ .bits = 8, .max = 0.1, .mean = 0.002 }, .{ .bits = 4, .max = 0.6, .mean = 0.03 } };
	for (cases) |case| {
		var f = try Fixture.initSized(testing.allocator, 4, 2, 40000);
		defer f.deinit(testing.allocator);
		const bytes = try f.file(testing.allocator, .{ .value_bits = case.bits });
		defer testing.allocator.free(bytes);
		const model = try Model.load(bytes);
		// More distinct shares than codes, so the binning is lossy.
		try testing.expect(try distinctShares(testing.allocator, &f.counts, 3) > @as(usize, 1) << @intCast(case.bits));
		const Stats = struct { max: f64 = 0, sum: f64 = 0, n: usize = 0 };
		var stats: Stats = .{};
		const Ctx = struct {
			model: *const Model,
			ngram: *const lm.NGram,
			stats: *Stats,
			fn check(self: @This(), context: []const u32, class: u32) !void {
				if (class == 0) return;
				const err = @abs(@log(self.ngram.probability(context, class)) - @log(self.model.probability(context, class)));
				self.stats.max = @max(self.stats.max, err);
				self.stats.sum += err;
				self.stats.n += 1;
			}
		};
		try forEachProbe(&f, 4, Ctx{ .model = &model, .ngram = &f.ngram, .stats = &stats }, Ctx.check);
		const mean = stats.sum / @as(f64, @floatFromInt(stats.n));
		try testing.expect(stats.max <= case.max);
		try testing.expect(mean <= case.mean);
	}
}

test "the lexicon matches in-memory membership with full hash bits and never loses a word with fewer" {
	var f = try Fixture.init(testing.allocator, 3, 1);
	defer f.deinit(testing.allocator);
	for ([_]u8{ 64, 16, 4 }) |bits| {
		const bytes = try f.file(testing.allocator, .{ .remainder_bits = bits });
		defer testing.allocator.free(bytes);
		const model = try Model.load(bytes);
		for (0..12) |c| try testing.expectEqual(f.letter[c], model.isLetter(@intCast(c)));
		// Every letter run of the text (known words) and random runs (mostly unknown).
		var prng = std.Random.DefaultPrng.init(3);
		var word: [6]u32 = undefined;
		var false_hits: usize = 0;
		for (0..2000) |_| {
			const n = 1 + prng.random().uintLessThan(usize, word.len);
			for (word[0..n]) |*c| c.* = 1 + prng.random().uintLessThan(u32, 8);
			const want = f.lexicon.containsWord(word[0..n]);
			const got = model.containsWord(word[0..n]);
			if (want) try testing.expect(got);
			if (got and !want) false_hits += 1;
			if (bits == 64) try testing.expectEqual(want, got);
		}
		if (bits == 16) try testing.expect(false_hits <= 2);
		var start: usize = 0;
		for (0..f.text.len + 1) |i| {
			if (i < f.text.len and f.letter[f.text[i]]) continue;
			if (i > start) try testing.expect(model.containsWord(f.text[start..i]));
			start = i + 1;
		}
	}
}

test "beam search over a loaded exact file decodes exactly like the in-memory model" {
	var f = try Fixture.init(testing.allocator, 4, 2);
	defer f.deinit(testing.allocator);
	const bytes = try f.file(testing.allocator, .{ .remainder_bits = 64 });
	defer testing.allocator.free(bytes);
	const model = try Model.load(bytes);
	var prng = std.Random.DefaultPrng.init(9);
	const classes = 12;
	const frames = 14;
	var entries: [frames * classes]lm.Entry = undefined;
	var ends: [frames]u32 = undefined;
	for (0..40) |_| {
		for (0..frames) |t| {
			for (0..classes) |c| entries[t * classes + c] = .{ .class = @intCast(c), .log_prob = -@abs(prng.random().floatNorm(f32)) * 3 };
			ends[t] = @intCast((t + 1) * classes);
		}
		const options: lm.BeamOptions = .{ .width = 6, .lm_weight = 0.5, .insertion_bonus = 0.25, .word_bonus = 0.2, .unknown_penalty = 0.1, .min_word_length = 2 };
		const slots: lm.Slots = .{ .entries = &entries, .ends = &ends };
		const mem = try lm.beamSearchLattice(testing.allocator, slots, classes, &f.ngram, &f.lexicon, options);
		defer testing.allocator.free(mem);
		const loaded = try lm.beamSearchLatticeWith(testing.allocator, slots, classes, @as(?*const Model, &model), @as(?*const Model, &model), options);
		defer testing.allocator.free(loaded);
		try testing.expectEqualSlices(u32, mem, loaded);
	}
}

test "the reader's word layer decodes exactly like ocrz-lm-eval's lattice pipeline" {
	// ocrz-lm-eval: lattice.build (merged) -> encode -> decode -> beam search
	// with the loaded file as LM and lexicon. The core reader must pick the
	// same reading from the same logits and settings.
	const ocrz = @import("ocrz");
	const lattice = @import("lattice");
	const classes = ocrz.charset.class_count;
	const text = "the quick brown fox jumps over the lazy dog and then the other dog barks at the fox";
	var counts = Counts.init(5, classes);
	defer counts.deinit(testing.allocator);
	const sequence = try ocrz.charset.encode(testing.allocator, text);
	defer testing.allocator.free(sequence);
	try counts.train(testing.allocator, sequence);
	const letter = try testing.allocator.alloc(bool, classes);
	defer testing.allocator.free(letter);
	const fold = try testing.allocator.alloc(u32, classes);
	defer testing.allocator.free(fold);
	for (letter, fold, 0..) |*l, *f, c| {
		const cp = ocrz.charset.symbolOf(@intCast(c)) orelse 0;
		l.* = cp >= 'a' and cp <= 'z';
		f.* = @intCast(c);
	}
	var words: std.ArrayList(u64) = .empty;
	defer words.deinit(testing.allocator);
	var it = std.mem.tokenizeScalar(u8, text, ' ');
	while (it.next()) |w| {
		const word = try ocrz.charset.encode(testing.allocator, w);
		defer testing.allocator.free(word);
		try words.append(testing.allocator, lm_file.wordHash(fold, word));
	}
	const bytes = try build(testing.allocator, &counts, words.items, letter, fold, .{ .value_bits = 4 });
	defer testing.allocator.free(bytes);
	const model = try Model.load(bytes);
	const layer: ocrz.recognize.WordLayer = .{ .lm = &model };

	var prng = std.Random.DefaultPrng.init(17);
	const r = prng.random();
	const frames = 48;
	const scores = try testing.allocator.alloc(f32, frames * classes);
	defer testing.allocator.free(scores);
	var differs_from_best_path: usize = 0;
	for (0..60) |_| {
		// Each frame: blank or a few lowercase letters and the space near the top.
		for (0..frames) |t| {
			const row = scores[t * classes ..][0..classes];
			for (row) |*v| v.* = r.floatNorm(f32) - 8;
			row[0] = r.float(f32) * 6;
			for (0..3) |_| row[ocrz.charset.classOf(" etaoinshr"[r.uintLessThan(usize, 10)]).?] = r.float(f32) * 6;
		}
		const lg: ocrz.recognize.Logits = .{ .scores = scores, .frames = frames, .classes = classes };
		const built = try lattice.build(testing.allocator, scores, frames, classes, layer.lattice_beam, true);
		defer built.deinit(testing.allocator);
		const encoded = try lattice.encode(testing.allocator, built.slots());
		defer testing.allocator.free(encoded);
		const received = try lattice.decode(testing.allocator, encoded);
		defer received.deinit(testing.allocator);
		const labels = try lm.beamSearchLatticeWith(testing.allocator, received.slots(), classes, @as(?*const Model, &model), @as(?*const Model, &model), layer.beam);
		defer testing.allocator.free(labels);
		const want = try ocrz.charset.decode(testing.allocator, labels);
		defer testing.allocator.free(want);
		const got = try ocrz.recognize.decodeLogits(testing.allocator, lg, layer);
		defer testing.allocator.free(got);
		try testing.expectEqualStrings(want, got);
		const plain = try ocrz.recognize.decodeLogits(testing.allocator, lg, null);
		defer testing.allocator.free(plain);
		if (!std.mem.eql(u8, plain, got)) differs_from_best_path += 1;
	}
	// The word layer is not a no-op on these lines.
	try testing.expect(differs_from_best_path > 10);
}


/// Distinct event shares (count - D) / total among level k's events.
fn distinctShares(allocator: Allocator, counts: *const Counts, k: usize) !usize {
	var totals: std.AutoHashMapUnmanaged(u64, u64) = .empty;
	defer totals.deinit(allocator);
	const mask = (@as(u64, 1) << @intCast(class_bits * k)) - 1;
	var it = counts.grams[k].iterator();
	while (it.next()) |e| {
		const t = try totals.getOrPut(allocator, e.key_ptr.* & mask);
		if (!t.found_existing) t.value_ptr.* = 0;
		t.value_ptr.* += e.value_ptr.*;
	}
	var seen: std.AutoHashMapUnmanaged(u64, void) = .empty;
	defer seen.deinit(allocator);
	it = counts.grams[k].iterator();
	while (it.next()) |e| {
		const share = (@as(f64, @floatFromInt(e.value_ptr.*)) - 0.75) / @as(f64, @floatFromInt(totals.get(e.key_ptr.* & mask).?));
		try seen.put(allocator, @bitCast(share), {});
	}
	return seen.count();
}
