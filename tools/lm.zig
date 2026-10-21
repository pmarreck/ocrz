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

/// The letter run ending `labels` (empty when the last label is not a letter),
/// for any lexicon with isLetter (Lexicon, or a loaded LM file).
pub fn trailingLetters(lexicon: anytype, labels: []const u32) []const u32 {
	var start = labels.len;
	while (start > 0 and lexicon.isLetter(labels[start - 1])) start -= 1;
	return labels[start..];
}

/// Letters of one completed word that count as known / unknown (both 0
/// below min_word_length), for any lexicon with containsWord: Lexicon.wordScore
/// is known*word_bonus - unknown*unknown_penalty.
fn wordCounts(lexicon: anytype, word: []const u32, options: BeamOptions) struct { known: f64, unknown: f64 } {
	if (word.len < options.min_word_length) return .{ .known = 0, .unknown = 0 };
	const letters: f64 = @floatFromInt(word.len);
	return if (lexicon.containsWord(word)) .{ .known = letters, .unknown = 0 } else .{ .known = 0, .unknown = letters };
}

/// Lexicon.wordScore's rule given membership: per letter, +word_bonus if known,
/// -unknown_penalty if not, 0 below min_word_length.
pub fn lettersScore(length: usize, known: bool, options: BeamOptions) f64 {
	if (length < options.min_word_length) return 0;
	const letters: f64 = @floatFromInt(length);
	return if (known) letters * options.word_bonus else -letters * options.unknown_penalty;
}

pub const BeamOptions = struct {
	width: usize = 16,
	/// Language-model weight and per-character bonus.
	lm_weight: f32 = 0.5,
	insertion_bonus: f32 = 0,
	/// Per letter of each completed word found in the lexicon (Lexicon.wordScore).
	word_bonus: f32 = 0,
	/// Per letter of each completed word not in the lexicon.
	unknown_penalty: f32 = 0,
	/// Completed words shorter than this are not scored.
	min_word_length: usize = 1,
	/// Classes below this frame probability are not extended (speed).
	prune: f32 = 1e-3,
};

const Beam = struct {
	labels: std.ArrayList(u32),
	/// Log probabilities of the prefix ending in blank / in its last label.
	blank: f64,
	label: f64,
	lm: f64,
	/// Letters of completed words that are known / unknown (Lexicon.wordCounts).
	known: f64 = 0,
	unknown: f64 = 0,

	fn ctc(self: Beam) f64 {
		return logAdd(self.blank, self.label);
	}
};

/// The terms of the decoder's objective for one reading; total() combines them
/// with the weights in BeamOptions, as the beam ranks prefixes.
pub const Terms = struct {
	/// log P_ctc: log of the summed probability of every alignment (lattice
	/// path) that collapses to the reading, not just the best one.
	ctc: f64,
	/// log P_lm of the reading (0 without a model).
	lm: f64,
	/// Labels in the reading (insertion bonus count).
	length: f64,
	/// Letters of completed words that are in / not in the lexicon.
	known: f64,
	unknown: f64,

	pub fn total(self: Terms, options: BeamOptions) f64 {
		return self.ctc + options.lm_weight * self.lm + options.insertion_bonus * self.length + options.word_bonus * self.known - options.unknown_penalty * self.unknown;
	}
};

/// A decoded reading and the terms the beam scored it with.
pub const Scored = struct { labels: []u32, terms: Terms };

fn logAdd(a: f64, b: f64) f64 {
	if (a == -std.math.inf(f64)) return b;
	if (b == -std.math.inf(f64)) return a;
	const hi = @max(a, b);
	return hi + @log(1 + @exp(@min(a, b) - hi));
}

fn labelsHash(labels: []const u32) u64 {
	return std.hash.Wyhash.hash(0, std.mem.sliceAsBytes(labels));
}

/// Most probable labeling under CTC (frames x classes logits, blank = 0),
/// combined with `lm` (if given) as score = log P_ctc + w log P_lm + bonus * len.
pub fn beamSearch(allocator: Allocator, logits: []const f32, frames: usize, classes: usize, lm: ?*const NGram, options: BeamOptions) Allocator.Error![]u32 {
	return beamSearchWords(allocator, logits, frames, classes, lm, null, options);
}

/// beamSearch plus whole words: each completed word (a letter run ended by a
/// non-letter, or by the end of the line) adds Lexicon.wordScore, so a visually
/// ambiguous letter can resolve toward a real word.
pub fn beamSearchWords(allocator: Allocator, logits: []const f32, frames: usize, classes: usize, lm: ?*const NGram, lexicon: ?*const Lexicon, options: BeamOptions) Allocator.Error![]u32 {
	return beamSearchWordsWith(allocator, logits, frames, classes, lm, lexicon, options);
}

/// beamSearchWords over any language model (`?*const T` with probability) and
/// lexicon (`?*const U` with isLetter, trailingWord, wordScore; both optional
/// pointers, so pass `@as(?*const T, &x)`), such as a
/// loaded LM file (tools/lm_file.zig).
pub fn beamSearchWordsWith(allocator: Allocator, logits: []const f32, frames: usize, classes: usize, lm: anytype, lexicon: anytype, options: BeamOptions) Allocator.Error![]u32 {
	const Dense = struct {
		logits: []const f32,
		classes: usize,
		prune: f32,
		/// Log-softmax of frame t; candidates are the non-blank classes at or
		/// above the prune probability, in class order.
		fn prepare(self: @This(), arena: Allocator, t: usize, log_probs: []f64, candidates: *std.ArrayList(Entry)) Allocator.Error!void {
			const row = self.logits[t * self.classes ..][0..self.classes];
			var max: f64 = -std.math.inf(f64);
			for (row) |v| max = @max(max, v);
			var sum: f64 = 0;
			for (row) |v| sum += @exp(@as(f64, v) - max);
			for (log_probs, row) |*lp, v| lp.* = @as(f64, v) - max - @log(sum);
			candidates.clearRetainingCapacity();
			for (1..self.classes) |c| {
				if (log_probs[c] < @log(self.prune)) continue;
				try candidates.append(arena, .{ .class = @intCast(c), .log_prob = @floatCast(log_probs[c]) });
			}
		}
	};
	return (try searchCore(allocator, Dense{ .logits = logits, .classes = classes, .prune = options.prune }, frames, classes, lm, lexicon, options)).labels;
}

/// One alternative in a lattice slot: a class (0 = blank) and its log score.
pub const Entry = struct { class: u32, log_prob: f32 };

/// A pruned CTC lattice: time-ordered slots, each a set of alternative classes
/// (ascending class order, at most one entry per class). Slot i holds
/// entries[ends[i-1]..ends[i]]. A path picks one entry per slot and collapses
/// like CTC (repeats merge, blanks vanish), so readings of different lengths
/// ("m" or "rn") share slots. One slot may stand for several frames of a single
/// certain class.
pub const Slots = struct {
	entries: []const Entry,
	ends: []const u32,

	pub fn count(self: Slots) usize {
		return self.ends.len;
	}

	pub fn slot(self: Slots, i: usize) []const Entry {
		const start = if (i == 0) 0 else self.ends[i - 1];
		return self.entries[start..self.ends[i]];
	}
};

/// beamSearchWords over a lattice instead of dense logits: the same prefix beam
/// search with LM and word scores, where a class absent from a slot has log
/// probability -inf there. No further pruning is applied (the lattice is the prune).
pub fn beamSearchLattice(allocator: Allocator, slots: Slots, classes: usize, lm: ?*const NGram, lexicon: ?*const Lexicon, options: BeamOptions) Allocator.Error![]u32 {
	return beamSearchLatticeWith(allocator, slots, classes, lm, lexicon, options);
}

/// beamSearchLattice over any model and lexicon (see beamSearchWordsWith).
pub fn beamSearchLatticeWith(allocator: Allocator, slots: Slots, classes: usize, lm: anytype, lexicon: anytype, options: BeamOptions) Allocator.Error![]u32 {
	return (try latticeScoredWith(allocator, slots, classes, lm, lexicon, options)).labels;
}

/// beamSearchLattice that also returns the objective's terms for its pick, as
/// the beam computed them (its ctc term only counts alignments the beam kept).
pub fn beamSearchLatticeScored(allocator: Allocator, slots: Slots, classes: usize, lm: ?*const NGram, lexicon: ?*const Lexicon, options: BeamOptions) Allocator.Error!Scored {
	return latticeScoredWith(allocator, slots, classes, lm, lexicon, options);
}

fn latticeScoredWith(allocator: Allocator, slots: Slots, classes: usize, lm: anytype, lexicon: anytype, options: BeamOptions) Allocator.Error!Scored {
	const Sparse = struct {
		slots: Slots,
		/// Resets the previous slot's classes to -inf, then writes this slot's.
		fn prepare(self: @This(), arena: Allocator, t: usize, log_probs: []f64, candidates: *std.ArrayList(Entry)) Allocator.Error!void {
			if (t == 0) {
				@memset(log_probs, -std.math.inf(f64));
			} else for (self.slots.slot(t - 1)) |e| {
				log_probs[e.class] = -std.math.inf(f64);
			}
			candidates.clearRetainingCapacity();
			for (self.slots.slot(t)) |e| {
				log_probs[e.class] = e.log_prob;
				if (e.class != 0) try candidates.append(arena, e);
			}
		}
	};
	return searchCore(allocator, Sparse{ .slots = slots }, slots.count(), classes, lm, lexicon, options);
}

/// CTC prefix beam search shared by the dense and lattice decoders: `source`
/// supplies each step's log probabilities and its candidate extensions.
fn searchCore(allocator: Allocator, source: anytype, frames: usize, classes: usize, lm: anytype, lexicon: anytype, options: BeamOptions) Allocator.Error!Scored {
	var arena_state = std.heap.ArenaAllocator.init(allocator);
	defer arena_state.deinit();
	const arena = arena_state.allocator();
	const neg_inf = -std.math.inf(f64);
	var beams: std.ArrayList(Beam) = .empty;
	try beams.append(arena, .{ .labels = .empty, .blank = 0, .label = neg_inf, .lm = 0 });
	const log_probs = try arena.alloc(f64, classes);
	var candidates: std.ArrayList(Entry) = .empty;
	for (0..frames) |t| {
		try source.prepare(arena, t, log_probs, &candidates);

		var next: std.AutoHashMapUnmanaged(u64, Beam) = .empty;
		for (beams.items) |beam| {
			const total = beam.ctc();
			// Stay: blank, or repeat the last label (collapses).
			try merge(arena, &next, beam, beam.labels.items, total + log_probs[0], neg_inf);
			if (beam.labels.items.len > 0) {
				const last = beam.labels.items[beam.labels.items.len - 1];
				try merge(arena, &next, beam, beam.labels.items, neg_inf, beam.label + log_probs[last]);
			}
			// Extend with a new label.
			for (candidates.items) |candidate| {
				const class = candidate.class;
				var labels = try std.ArrayList(u32).initCapacity(arena, beam.labels.items.len + 1);
				labels.appendSliceAssumeCapacity(beam.labels.items);
				labels.appendAssumeCapacity(class);
				const repeat = beam.labels.items.len > 0 and beam.labels.items[beam.labels.items.len - 1] == class;
				// A repeated label needs a blank in between.
				const from = if (repeat) beam.blank else total;
				var extended = beam;
				extended.labels = labels;
				if (lm) |model| extended.lm = beam.lm + @log(model.probability(beam.labels.items, class));
				if (lexicon) |words| if (!words.isLetter(class)) {
					const word = words.trailingWord(beam.labels.items);
					if (word.len > 0) {
						const counts = wordCounts(words, word, options);
						extended.known = beam.known + counts.known;
						extended.unknown = beam.unknown + counts.unknown;
					}
				};
				try merge(arena, &next, extended, labels.items, neg_inf, from + log_probs[class]);
			}
		}
		beams.clearRetainingCapacity();
		var it = next.valueIterator();
		while (it.next()) |b| try beams.append(arena, b.*);
		const Ctx = struct {
			options: BeamOptions,
			fn better(ctx: @This(), a: Beam, b: Beam) bool {
				return score(a, ctx.options) > score(b, ctx.options);
			}
		};
		std.mem.sort(Beam, beams.items, Ctx{ .options = options }, Ctx.better);
		if (beams.items.len > options.width) beams.shrinkRetainingCapacity(options.width);
	}
	// A word that ends the line counts too.
	if (lexicon) |words| for (beams.items) |*b| {
		const word = words.trailingWord(b.labels.items);
		if (word.len > 0) {
			const counts = wordCounts(words, word, options);
			b.known += counts.known;
			b.unknown += counts.unknown;
		}
	};
	var best = beams.items[0];
	for (beams.items[1..]) |b| if (score(b, options) > score(best, options)) {
		best = b;
	};
	return .{ .labels = try allocator.dupe(u32, best.labels.items), .terms = beamTerms(best) };
}

fn beamTerms(beam: Beam) Terms {
	return .{ .ctc = beam.ctc(), .lm = beam.lm, .length = @floatFromInt(beam.labels.items.len), .known = beam.known, .unknown = beam.unknown };
}

fn score(beam: Beam, options: BeamOptions) f64 {
	return beamTerms(beam).total(options);
}

/// Forced scoring: the decoder's objective for a given reading over a lattice,
/// so readings the beam never kept (the reference, an oracle path) can be
/// compared with its pick. The ctc term is the CTC forward algorithm over the
/// slots (blank-interleaved label states); LM and word terms are computed
/// exactly as the beam accumulates them.
pub fn pathTerms(allocator: Allocator, slots: Slots, labels: []const u32, lm: ?*const NGram, lexicon: ?*const Lexicon, options: BeamOptions) Allocator.Error!Terms {
	var terms: Terms = .{ .ctc = try forwardScore(allocator, slots, labels), .lm = 0, .length = @floatFromInt(labels.len), .known = 0, .unknown = 0 };
	if (lm) |model| for (labels, 0..) |class, i| {
		terms.lm += @log(model.probability(labels[0..i], class));
	};
	if (lexicon) |words| {
		var start: usize = 0;
		for (0..labels.len + 1) |i| {
			if (i < labels.len and words.letter[labels[i]]) continue;
			if (i > start) {
				const counts = wordCounts(words, labels[start..i], options);
				terms.known += counts.known;
				terms.unknown += counts.unknown;
			}
			start = i + 1;
		}
	}
	return terms;
}

fn slotLogProb(slot: []const Entry, class: u32) f64 {
	for (slot) |e| if (e.class == class) return e.log_prob;
	return -std.math.inf(f64);
}

/// log of the summed probability of all lattice paths collapsing to `labels`
/// (CTC forward recursion; classes outside every slot give -inf).
fn forwardScore(allocator: Allocator, slots: Slots, labels: []const u32) Allocator.Error!f64 {
	const neg_inf = -std.math.inf(f64);
	if (slots.count() == 0) return if (labels.len == 0) 0 else neg_inf;
	const n = 2 * labels.len + 1;
	const alpha = try allocator.alloc(f64, n);
	defer allocator.free(alpha);
	const next = try allocator.alloc(f64, n);
	defer allocator.free(next);
	const State = struct {
		labels: []const u32,
		fn class(self: @This(), s: usize) u32 {
			return if (s % 2 == 0) 0 else self.labels[s / 2];
		}
	};
	const st: State = .{ .labels = labels };
	@memset(alpha, neg_inf);
	alpha[0] = slotLogProb(slots.slot(0), 0);
	if (n > 1) alpha[1] = slotLogProb(slots.slot(0), st.class(1));
	for (1..slots.count()) |t| {
		const slot = slots.slot(t);
		for (0..n) |s| {
			var v = alpha[s];
			if (s >= 1) v = logAdd(v, alpha[s - 1]);
			const c = st.class(s);
			if (s >= 2 and c != 0 and c != st.class(s - 2)) v = logAdd(v, alpha[s - 2]);
			next[s] = if (v == neg_inf) neg_inf else v + slotLogProb(slot, c);
		}
		@memcpy(alpha, next);
	}
	return if (n > 1) logAdd(alpha[n - 1], alpha[n - 2]) else alpha[0];
}

/// Adds probability mass to the beam for `labels`, creating it if new.
fn merge(arena: Allocator, next: *std.AutoHashMapUnmanaged(u64, Beam), template: Beam, labels: []const u32, blank: f64, label: f64) Allocator.Error!void {
	const entry = try next.getOrPut(arena, labelsHash(labels));
	if (!entry.found_existing) {
		entry.value_ptr.* = template;
		entry.value_ptr.labels = .empty;
		try entry.value_ptr.labels.appendSlice(arena, labels);
		entry.value_ptr.blank = blank;
		entry.value_ptr.label = label;
		return;
	}
	entry.value_ptr.blank = logAdd(entry.value_ptr.blank, blank);
	entry.value_ptr.label = logAdd(entry.value_ptr.label, label);
}

const testing = std.testing;

fn logitsFrom(probs: []const f32, out: []f32) void {
	for (probs, out) |p, *o| o.* = @log(p);
}

test "beam search finds the most probable labeling where best-path decoding does not" {
	// Two frames, P(blank) = 0.6 and P(a) = 0.4 each: the best path is blank
	// blank (""), but "a" has probability 0.24 + 0.24 + 0.16 = 0.64.
	var logits: [4]f32 = undefined;
	logitsFrom(&.{ 0.6, 0.4, 0.6, 0.4 }, &logits);
	const labels = try beamSearch(testing.allocator, &logits, 2, 2, null, .{ .lm_weight = 0 });
	defer testing.allocator.free(labels);
	try testing.expectEqualSlices(u32, &.{1}, labels);
}

test "repeated labels need a blank between them" {
	// a a (collapses to "a") versus a blank a ("aa").
	var logits: [9]f32 = undefined;
	logitsFrom(&.{ 0.05, 0.9, 0.05, 0.9, 0.05, 0.05, 0.05, 0.9, 0.05 }, &logits);
	const labels = try beamSearch(testing.allocator, &logits, 3, 3, null, .{ .lm_weight = 0 });
	defer testing.allocator.free(labels);
	try testing.expectEqualSlices(u32, &.{ 1, 1 }, labels);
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

test "consecutive frames of one label collapse to a single label" {
	// Three frames that all read "a" clearly: one "a", not "aa" or "aaa".
	var logits: [9]f32 = undefined;
	logitsFrom(&.{ 0.05, 0.9, 0.05, 0.05, 0.9, 0.05, 0.05, 0.9, 0.05 }, &logits);
	const labels = try beamSearch(testing.allocator, &logits, 3, 3, null, .{ .lm_weight = 0 });
	defer testing.allocator.free(labels);
	try testing.expectEqualSlices(u32, &.{1}, labels);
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

test "classes missing from a lattice slot cannot be read there" {
	// Two slots: "a" or blank, then "b" only. Dense logits would allow others.
	const entries = [_]Entry{ .{ .class = 0, .log_prob = @log(0.4) }, .{ .class = 1, .log_prob = @log(0.6) }, .{ .class = 2, .log_prob = 0 } };
	const ends = [_]u32{ 2, 3 };
	const labels = try beamSearchLattice(testing.allocator, .{ .entries = &entries, .ends = &ends }, 4, null, null, .{ .lm_weight = 0 });
	defer testing.allocator.free(labels);
	try testing.expectEqualSlices(u32, &.{ 1, 2 }, labels);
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
