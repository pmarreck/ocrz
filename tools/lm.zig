//! Experimental decoding with a character language model: CTC prefix beam
//! search whose prefixes are scored by an interpolated absolute-discounting
//! character n-gram model (a simplified Kneser-Ney without continuation
//! counts) over recognizer classes. Prototype for measuring the gain before
//! deciding whether a language model belongs in the shipped engine.
const std = @import("std");
const Allocator = std.mem.Allocator;

pub const max_order = 8;
const discount = 0.75;

/// Character n-gram counts over class ids (blank, class 0, never occurs).
pub const NGram = struct {
	order: usize,
	classes: usize,
	/// Per context length k (0..order-1): context hash -> totals.
	contexts: [max_order]std.AutoHashMapUnmanaged(u64, Totals),
	/// Per context length k: hash(context, next class) -> count (and context).
	events: [max_order]std.AutoHashMapUnmanaged(u64, Event),

	const Totals = struct { total: u32 = 0, distinct: u32 = 0 };
	const Event = struct { context: u64, count: u32 };

	pub fn init(order: usize, classes: usize) NGram {
		std.debug.assert(order >= 1 and order <= max_order);
		return .{ .order = order, .classes = classes, .contexts = @splat(.empty), .events = @splat(.empty) };
	}

	pub fn deinit(self: *NGram, allocator: Allocator) void {
		for (&self.contexts) |*m| m.deinit(allocator);
		for (&self.events) |*m| m.deinit(allocator);
	}

	fn contextHash(context: []const u32) u64 {
		return std.hash.Wyhash.hash(context.len, std.mem.sliceAsBytes(context));
	}

	fn eventHash(context_hash: u64, class: u32) u64 {
		return std.hash.Wyhash.hash(context_hash, std.mem.asBytes(&class));
	}

	/// Stored n-grams across all orders (a size measure).
	pub fn entries(self: *const NGram) usize {
		var n: usize = 0;
		for (self.events[0..self.order]) |m| n += m.count();
		return n;
	}

	/// Drops n-grams seen fewer than `min_count` times (unigrams are kept), then
	/// recomputes each context's totals from what remains, so probabilities stay
	/// normalized.
	pub fn prune(self: *NGram, allocator: Allocator, min_count: u32) Allocator.Error!void {
		for (1..self.order) |k| {
			var doomed: std.ArrayList(u64) = .empty;
			defer doomed.deinit(allocator);
			var it = self.events[k].iterator();
			while (it.next()) |e| if (e.value_ptr.count < min_count) try doomed.append(allocator, e.key_ptr.*);
			for (doomed.items) |key| _ = self.events[k].remove(key);
			self.contexts[k].clearRetainingCapacity();
			var kept = self.events[k].valueIterator();
			while (kept.next()) |e| {
				const totals = try self.contexts[k].getOrPut(allocator, e.context);
				if (!totals.found_existing) totals.value_ptr.* = .{};
				totals.value_ptr.total += e.count;
				totals.value_ptr.distinct += 1;
			}
		}
	}

	/// Adds every n-gram (up to `order`) of one class sequence.
	pub fn train(self: *NGram, allocator: Allocator, sequence: []const u32) Allocator.Error!void {
		for (sequence, 0..) |class, i| {
			for (0..self.order) |k| {
				if (k > i) break;
				const ch = contextHash(sequence[i - k .. i]);
				const event = try self.events[k].getOrPut(allocator, eventHash(ch, class));
				if (!event.found_existing) event.value_ptr.* = .{ .context = ch, .count = 0 };
				event.value_ptr.count += 1;
				const totals = try self.contexts[k].getOrPut(allocator, ch);
				if (!totals.found_existing) totals.value_ptr.* = .{};
				totals.value_ptr.total += 1;
				if (!event.found_existing) totals.value_ptr.distinct += 1;
			}
		}
	}

	/// P(class | context), using at most order-1 trailing context classes.
	pub fn probability(self: *const NGram, context: []const u32, class: u32) f64 {
		const usable = context[context.len - @min(context.len, self.order - 1) ..];
		var p: f64 = 1 / @as(f64, @floatFromInt(self.classes - 1));
		var k: usize = 0;
		while (k <= usable.len) : (k += 1) {
			const ctx = usable[usable.len - k ..];
			const ch = contextHash(ctx);
			const totals = self.contexts[k].get(ch) orelse break;
			const count: f64 = @floatFromInt(if (self.events[k].get(eventHash(ch, class))) |e| e.count else 0);
			const total: f64 = @floatFromInt(totals.total);
			const distinct: f64 = @floatFromInt(totals.distinct);
			p = @max(count - discount, 0) / total + discount * distinct / total * p;
		}
		return p;
	}
};

/// Known words over class ids: a set of hashes of letter runs, case-folded.
/// `letter` marks the classes that form words; `fold` maps each class to its
/// lowercase class. Hash collisions (64-bit Wyhash) are ignored.
pub const Lexicon = struct {
	words: std.AutoHashMapUnmanaged(u64, void) = .empty,
	letter: []const bool,
	fold: []const u32,

	pub fn init(letter: []const bool, fold: []const u32) Lexicon {
		return .{ .letter = letter, .fold = fold };
	}

	pub fn deinit(self: *Lexicon, allocator: Allocator) void {
		self.words.deinit(allocator);
	}

	fn wordHash(self: *const Lexicon, word: []const u32) u64 {
		var h = std.hash.Wyhash.init(0);
		for (word) |c| h.update(std.mem.asBytes(&self.fold[c]));
		return h.final();
	}

	/// Adds every maximal run of letters in `sequence`.
	pub fn addText(self: *Lexicon, allocator: Allocator, sequence: []const u32) Allocator.Error!void {
		var start: usize = 0;
		for (0..sequence.len + 1) |i| {
			if (i < sequence.len and self.letter[sequence[i]]) continue;
			if (i > start) try self.words.put(allocator, self.wordHash(sequence[start..i]), {});
			start = i + 1;
		}
	}

	pub fn isLetter(self: *const Lexicon, class: u32) bool {
		return self.letter[class];
	}

	pub fn containsWord(self: *const Lexicon, word: []const u32) bool {
		return self.words.contains(self.wordHash(word));
	}

	/// Score of one completed word: per letter, +word_bonus if known and
	/// -unknown_penalty if not; words shorter than min_word_length score 0.
	/// Counting letters, not words, keeps splitting a word into known pieces
	/// from earning more than the word itself.
	pub fn wordScore(self: *const Lexicon, word: []const u32, options: BeamOptions) f64 {
		if (word.len < options.min_word_length) return 0;
		return lettersScore(word.len, self.containsWord(word), options);
	}

	pub fn trailingWord(self: *const Lexicon, labels: []const u32) []const u32 {
		return trailingLetters(self, labels);
	}
};

// The decoder itself lives in the core (src/beam.zig, src/lattice.zig); these
// are its entry points typed for the in-memory model and lexicon.
const core = @import("ocrz");
pub const BeamOptions = core.beam.BeamOptions;
pub const Terms = core.beam.Terms;
pub const Scored = core.beam.Scored;
pub const Entry = core.lattice.Entry;
pub const Slots = core.lattice.Slots;
pub const trailingLetters = core.beam.trailingLetters;
pub const lettersScore = core.beam.lettersScore;
const logAdd = core.beam.logAdd;

/// Most probable labeling under CTC (frames x classes logits, blank = 0),
/// combined with `lm` (if given) as score = log P_ctc + w log P_lm + bonus * len.
pub fn beamSearch(allocator: Allocator, logits: []const f32, frames: usize, classes: usize, lm: ?*const NGram, options: BeamOptions) Allocator.Error![]u32 {
	return beamSearchWords(allocator, logits, frames, classes, lm, null, options);
}

/// beamSearch plus whole words: each completed word (a letter run ended by a
/// non-letter, or by the end of the line) adds Lexicon.wordScore, so a visually
/// ambiguous letter can resolve toward a real word.
pub fn beamSearchWords(allocator: Allocator, logits: []const f32, frames: usize, classes: usize, lm: ?*const NGram, lexicon: ?*const Lexicon, options: BeamOptions) Allocator.Error![]u32 {
	return core.beam.denseSearch(allocator, logits, frames, classes, lm, lexicon, options);
}

/// beamSearchWords over any language model and lexicon (core.beam.denseSearch).
pub const beamSearchWordsWith = core.beam.denseSearch;

/// beamSearchWords over a lattice (core.beam.latticeSearch).
pub fn beamSearchLattice(allocator: Allocator, slots: Slots, classes: usize, lm: ?*const NGram, lexicon: ?*const Lexicon, options: BeamOptions) Allocator.Error![]u32 {
	return core.beam.latticeSearch(allocator, slots, classes, lm, lexicon, options);
}

/// beamSearchLattice over any model and lexicon, such as a loaded LM file.
pub const beamSearchLatticeWith = core.beam.latticeSearch;

/// beamSearchLattice that also returns the objective's terms for its pick.
pub fn beamSearchLatticeScored(allocator: Allocator, slots: Slots, classes: usize, lm: ?*const NGram, lexicon: ?*const Lexicon, options: BeamOptions) Allocator.Error!Scored {
	return core.beam.latticeSearchScored(allocator, slots, classes, lm, lexicon, options);
}

/// The decoder's objective for a given reading (core.beam.pathTerms).
pub fn pathTerms(allocator: Allocator, slots: Slots, labels: []const u32, lm: ?*const NGram, lexicon: ?*const Lexicon, options: BeamOptions) Allocator.Error!Terms {
	return core.beam.pathTerms(allocator, slots, labels, lm, lexicon, options);
}

fn labelsHash(labels: []const u32) u64 {
	return std.hash.Wyhash.hash(0, std.mem.sliceAsBytes(labels));
}

const testing = std.testing;

fn logitsFrom(probs: []const f32, out: []f32) void {
	for (probs, out) |p, *o| o.* = @log(p);
}

test "n-gram probabilities sum to one over classes in seen and unseen contexts" {
	var lm = NGram.init(3, 5);
	defer lm.deinit(testing.allocator);
	try lm.train(testing.allocator, &.{ 1, 2, 3, 1, 2, 4, 1, 2, 3, 4 });
	for ([_][]const u32{ &.{}, &.{1}, &.{ 1, 2 }, &.{ 4, 4 }, &.{ 3, 3, 3 } }) |ctx| {
		var sum: f64 = 0;
		for (1..5) |c| sum += lm.probability(ctx, @intCast(c));
		try testing.expectApproxEqAbs(@as(f64, 1), sum, 1e-9);
	}
	// After "1 2", 3 (seen twice) beats 4 (seen once).
	try testing.expect(lm.probability(&.{ 1, 2 }, 3) > lm.probability(&.{ 1, 2 }, 4));
}

test "the language model breaks visual ties toward likely text" {
	var lm = NGram.init(3, 4);
	defer lm.deinit(testing.allocator);
	// Class 1 is always followed by 2 in training text, never by 3.
	for (0..20) |_| try lm.train(testing.allocator, &.{ 1, 2, 1, 2, 3, 3 });
	// Frame 0 is clearly 1; frame 1 is 2 or 3 (3 slightly ahead visually).
	var logits: [8]f32 = undefined;
	logitsFrom(&.{ 0.01, 0.97, 0.01, 0.01, 0.02, 0.01, 0.47, 0.50 }, &logits);
	const plain = try beamSearch(testing.allocator, &logits, 2, 4, null, .{ .lm_weight = 0 });
	defer testing.allocator.free(plain);
	try testing.expectEqualSlices(u32, &.{ 1, 3 }, plain);
	const guided = try beamSearch(testing.allocator, &logits, 2, 4, &lm, .{ .lm_weight = 1 });
	defer testing.allocator.free(guided);
	try testing.expectEqualSlices(u32, &.{ 1, 2 }, guided);
}

test "pruning rare n-grams keeps probabilities normalized and shrinks the model" {
	var lm = NGram.init(3, 5);
	defer lm.deinit(testing.allocator);
	try lm.train(testing.allocator, &.{ 1, 2, 3, 1, 2, 4, 1, 2, 3, 4, 2, 2, 1, 3 });
	const before = lm.entries();
	try lm.prune(testing.allocator, 2);
	try testing.expect(lm.entries() < before);
	for ([_][]const u32{ &.{}, &.{1}, &.{ 1, 2 }, &.{ 2, 2 }, &.{ 4, 4 } }) |ctx| {
		var sum: f64 = 0;
		for (1..5) |c| sum += lm.probability(ctx, @intCast(c));
		try testing.expectApproxEqAbs(@as(f64, 1), sum, 1e-9);
	}
}

test "known words break visual ties, ignoring case, also at the end of a line" {
	// Classes: 1 s, 2 o, 3 a, 4 space, 5 S (uppercase s).
	const letter = [_]bool{ false, true, true, true, false, true };
	const fold = [_]u32{ 0, 1, 2, 3, 4, 1 };
	var lexicon = Lexicon.init(&letter, &fold);
	defer lexicon.deinit(testing.allocator);
	try lexicon.addText(testing.allocator, &.{ 1, 2, 4, 2, 1, 4 }); // "so os "
	try testing.expect(lexicon.containsWord(&.{ 5, 2 }));
	try testing.expect(!lexicon.containsWord(&.{ 1, 3 }));
	const cases = [_]struct { first: u32, frames: usize }{ .{ .first = 1, .frames = 3 }, .{ .first = 5, .frames = 3 }, .{ .first = 1, .frames = 2 } };
	for (cases) |case| {
		// Frame 0 is clearly the first letter, frame 1 is a (0.50) or o (0.48),
		// frame 2 (when present) is clearly a space.
		var probs = [_]f32{0.004} ** 18;
		probs[case.first] = 0.98;
		probs[6 + 2] = 0.48;
		probs[6 + 3] = 0.50;
		probs[12 + 4] = 0.98;
		var logits: [18]f32 = undefined;
		logitsFrom(&probs, &logits);
		const n = case.frames * 6;
		const plain = try beamSearchWords(testing.allocator, logits[0..n], case.frames, 6, null, null, .{ .lm_weight = 0 });
		defer testing.allocator.free(plain);
		try testing.expectEqual(@as(u32, 3), plain[1]);
		const guided = try beamSearchWords(testing.allocator, logits[0..n], case.frames, 6, null, &lexicon, .{ .lm_weight = 0, .word_bonus = 1 });
		defer testing.allocator.free(guided);
		try testing.expectEqual(@as(u32, 2), guided[1]);
	}
}

/// Random logits with a few confident frames, like a recognizer's output.
fn randomLogits(random: std.Random, out: []f32, classes: usize) void {
	for (out, 0..) |*v, k| {
		v.* = random.floatNorm(f32) * 2;
		if (k % classes == random.uintLessThan(usize, classes)) v.* += 6;
	}
}

test "a lattice of every class at every frame decodes exactly like the logits" {
	const classes = 6;
	const frames = 12;
	var lm = NGram.init(3, classes);
	defer lm.deinit(testing.allocator);
	try lm.train(testing.allocator, &.{ 1, 2, 3, 4, 1, 2, 5, 4, 3, 2, 1 });
	const letter = [_]bool{ false, true, true, true, false, true };
	const fold = [_]u32{ 0, 1, 2, 3, 4, 5 };
	var lexicon = Lexicon.init(&letter, &fold);
	defer lexicon.deinit(testing.allocator);
	try lexicon.addText(testing.allocator, &.{ 1, 2, 3, 4, 2, 5, 1 });
	var prng = std.Random.DefaultPrng.init(7);
	var logits: [frames * classes]f32 = undefined;
	var entries: [frames * classes]Entry = undefined;
	var ends: [frames]u32 = undefined;
	for (0..50) |_| {
		randomLogits(prng.random(), &logits, classes);
		for (0..frames) |t| {
			const row = logits[t * classes ..][0..classes];
			var max: f64 = -std.math.inf(f64);
			for (row) |v| max = @max(max, v);
			var sum: f64 = 0;
			for (row) |v| sum += @exp(@as(f64, v) - max);
			for (row, 0..) |v, c| entries[t * classes + c] = .{ .class = @intCast(c), .log_prob = @floatCast(@as(f64, v) - max - @log(sum)) };
			ends[t] = @intCast((t + 1) * classes);
		}
		const options: BeamOptions = .{ .width = 4, .lm_weight = 0.5, .insertion_bonus = 0.25, .word_bonus = 0.2, .unknown_penalty = 0.1, .min_word_length = 2, .prune = 0 };
		const dense = try beamSearchWords(testing.allocator, &logits, frames, classes, &lm, &lexicon, options);
		defer testing.allocator.free(dense);
		const sparse = try beamSearchLattice(testing.allocator, .{ .entries = &entries, .ends = &ends }, classes, &lm, &lexicon, options);
		defer testing.allocator.free(sparse);
		try testing.expectEqualSlices(u32, dense, sparse);
	}
}

test "word scores count letters: known words earn, unknown ones cost, short ones are ignored" {
	// Classes: 1 s, 2 o, 3 a, 4 space.
	const letter = [_]bool{ false, true, true, true, false };
	const fold = [_]u32{ 0, 1, 2, 3, 4 };
	var lexicon = Lexicon.init(&letter, &fold);
	defer lexicon.deinit(testing.allocator);
	try lexicon.addText(testing.allocator, &.{ 1, 2, 1, 4 }); // "sos"
	const options: BeamOptions = .{ .word_bonus = 1, .unknown_penalty = 0.5, .min_word_length = 3 };
	try testing.expectEqual(@as(f64, 3), lexicon.wordScore(&.{ 1, 2, 1 }, options));
	try testing.expectEqual(@as(f64, -1.5), lexicon.wordScore(&.{ 1, 3, 1 }, options));
	try testing.expectEqual(@as(f64, 0), lexicon.wordScore(&.{ 3, 1 }, options));
}

/// A random lattice of up to 6 slots, each 1-3 distinct classes (of `classes`)
/// with random log scores; fills `entries`/`ends` and returns the view.
fn randomSlots(random: std.Random, entries: []Entry, ends: []u32, classes: usize) Slots {
	const n_slots = 1 + random.uintLessThan(usize, 6);
	var n: u32 = 0;
	for (0..n_slots) |s| {
		const first = n;
		for (0..classes) |c| if (random.uintLessThan(u8, 3) == 0) {
			entries[n] = .{ .class = @intCast(c), .log_prob = -random.float(f32) * 3 };
			n += 1;
		};
		if (n == first or n - first > 3) {
			n = first;
			entries[n] = .{ .class = @intCast(s % classes), .log_prob = -random.float(f32) };
			n += 1;
		}
		ends[s] = n;
	}
	return .{ .entries = entries[0..n], .ends = ends[0..n_slots] };
}

/// Every reading of `slots` with its total path probability (log), by brute
/// force over every choice of one entry per slot.
const Reading = struct { labels: []u32, ctc: f64 };

fn bruteReadings(arena: Allocator, slots: Slots) !std.AutoHashMapUnmanaged(u64, Reading) {
	var out: std.AutoHashMapUnmanaged(u64, Reading) = .empty;
	var choice = [_]usize{0} ** 8;
	while (true) {
		var labels: std.ArrayList(u32) = .empty;
		var log_p: f64 = 0;
		var previous: u32 = std.math.maxInt(u32);
		for (0..slots.count()) |s| {
			const e = slots.slot(s)[choice[s]];
			log_p += e.log_prob;
			if (e.class != 0 and e.class != previous) try labels.append(arena, e.class);
			previous = e.class;
		}
		const entry = try out.getOrPut(arena, labelsHash(labels.items));
		if (entry.found_existing) entry.value_ptr.ctc = logAdd(entry.value_ptr.ctc, log_p) else entry.value_ptr.* = .{ .labels = labels.items, .ctc = log_p };
		var s: usize = 0;
		while (s < slots.count()) : (s += 1) {
			choice[s] += 1;
			if (choice[s] < slots.slot(s).len) break;
			choice[s] = 0;
		}
		if (s == slots.count()) break;
	}
	return out;
}

test "a reading's forward score sums every lattice path that collapses to it" {
	var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
	defer arena_state.deinit();
	const arena = arena_state.allocator();
	var prng = std.Random.DefaultPrng.init(21);
	var entries: [32]Entry = undefined;
	var ends: [8]u32 = undefined;
	for (0..200) |_| {
		const slots = randomSlots(prng.random(), &entries, &ends, 4);
		var readings = try bruteReadings(arena, slots);
		var it = readings.valueIterator();
		while (it.next()) |r| {
			const terms = try pathTerms(testing.allocator, slots, r.labels, null, null, .{});
			try testing.expectApproxEqAbs(r.ctc, terms.ctc, 1e-9);
			try testing.expectEqual(@as(f64, @floatFromInt(r.labels.len)), terms.length);
		}
	}
	// A reading the lattice cannot produce scores -inf.
	const one = [_]Entry{.{ .class = 1, .log_prob = 0 }};
	const one_end = [_]u32{1};
	const absent = try pathTerms(testing.allocator, .{ .entries = &one, .ends = &one_end }, &.{2}, null, null, .{});
	try testing.expectEqual(-std.math.inf(f64), absent.ctc);
}

test "with no pruning the beam picks the brute-force best reading and reports its exact terms" {
	var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
	defer arena_state.deinit();
	const arena = arena_state.allocator();
	const classes = 5;
	var model = NGram.init(3, classes);
	defer model.deinit(testing.allocator);
	try model.train(testing.allocator, &.{ 1, 2, 3, 4, 1, 2, 4, 3, 2, 1, 1, 2 });
	// Classes 1-3 are letters, 4 a space.
	const letter = [_]bool{ false, true, true, true, false };
	const fold = [_]u32{ 0, 1, 2, 3, 4 };
	var lexicon = Lexicon.init(&letter, &fold);
	defer lexicon.deinit(testing.allocator);
	try lexicon.addText(testing.allocator, &.{ 1, 2, 4, 2, 3, 1, 4, 3, 4 });
	const options: BeamOptions = .{ .width = 1 << 20, .lm_weight = 0.4, .insertion_bonus = 0.3, .word_bonus = 0.5, .unknown_penalty = 0.2, .min_word_length = 2 };
	var prng = std.Random.DefaultPrng.init(23);
	var entries: [32]Entry = undefined;
	var ends: [8]u32 = undefined;
	for (0..200) |_| {
		const slots = randomSlots(prng.random(), &entries, &ends, classes);
		var readings = try bruteReadings(arena, slots);
		var best: f64 = -std.math.inf(f64);
		var it = readings.valueIterator();
		while (it.next()) |r| best = @max(best, (try pathTerms(testing.allocator, slots, r.labels, &model, &lexicon, options)).total(options));
		const picked = try beamSearchLatticeScored(testing.allocator, slots, classes, &model, &lexicon, options);
		defer testing.allocator.free(picked.labels);
		try testing.expectApproxEqAbs(best, picked.terms.total(options), 1e-9);
		const forced = try pathTerms(testing.allocator, slots, picked.labels, &model, &lexicon, options);
		try testing.expectApproxEqAbs(forced.ctc, picked.terms.ctc, 1e-9);
		try testing.expectEqual(forced.lm, picked.terms.lm);
		try testing.expectEqual(forced.length, picked.terms.length);
		try testing.expectEqual(forced.known, picked.terms.known);
		try testing.expectEqual(forced.unknown, picked.terms.unknown);
		// A narrow beam may lose alignments, never invent them.
		var narrow = options;
		narrow.width = 2;
		const cheap = try beamSearchLatticeScored(testing.allocator, slots, classes, &model, &lexicon, narrow);
		defer testing.allocator.free(cheap.labels);
		const cheap_forced = try pathTerms(testing.allocator, slots, cheap.labels, &model, &lexicon, narrow);
		try testing.expect(cheap.terms.ctc <= cheap_forced.ctc + 1e-9);
		try testing.expect(cheap_forced.total(narrow) <= best + 1e-9);
	}
}
