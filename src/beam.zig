//! Word layer decoding: CTC prefix beam search whose prefixes are scored by a
//! character language model (any type with `probability(context, class)`,
//! such as a loaded LM file, lm_file.zig) and, per completed word, by a
//! lexicon (any type with isLetter, trailingWord and containsWord). It reads
//! either dense per-frame logits or a pruned lattice (lattice.zig). The
//! objective is log P_ctc + w log P_lm + bonus * length + word scores
//! (Terms.total), the log-linear combination of speech recognizers. Pure: no I/O.
const std = @import("std");
const Allocator = std.mem.Allocator;
const lattice = @import("lattice.zig");
pub const Entry = lattice.Entry;
pub const Slots = lattice.Slots;

pub const BeamOptions = struct {
	width: usize = 16,
	/// Language-model weight and per-character bonus.
	lm_weight: f32 = 0.5,
	insertion_bonus: f32 = 0,
	/// Per letter of each completed word found in the lexicon (wordScore).
	word_bonus: f32 = 0,
	/// Per letter of each completed word not in the lexicon.
	unknown_penalty: f32 = 0,
	/// Completed words shorter than this are not scored.
	min_word_length: usize = 1,
	/// Dense logits only: classes below this frame probability are not
	/// extended (speed). A lattice is its own prune.
	prune: f32 = 1e-3,
};

/// The letter run ending `labels` (empty when the last label is not a letter),
/// for any lexicon with isLetter.
pub fn trailingLetters(lexicon: anytype, labels: []const u32) []const u32 {
	var start = labels.len;
	while (start > 0 and lexicon.isLetter(labels[start - 1])) start -= 1;
	return labels[start..];
}

/// Letters of one completed word that count as known / unknown (both 0
/// below min_word_length), for any lexicon with containsWord: a word's score
/// is known*word_bonus - unknown*unknown_penalty.
fn wordCounts(lexicon: anytype, word: []const u32, options: BeamOptions) struct { known: f64, unknown: f64 } {
	if (word.len < options.min_word_length) return .{ .known = 0, .unknown = 0 };
	const letters: f64 = @floatFromInt(word.len);
	return if (lexicon.containsWord(word)) .{ .known = letters, .unknown = 0 } else .{ .known = 0, .unknown = letters };
}

/// The word score rule given membership: per letter, +word_bonus if known,
/// -unknown_penalty if not, 0 below min_word_length. Counting letters, not
/// words, keeps splitting a word into known pieces from earning more than the
/// word itself.
pub fn lettersScore(length: usize, known: bool, options: BeamOptions) f64 {
	if (length < options.min_word_length) return 0;
	const letters: f64 = @floatFromInt(length);
	return if (known) letters * options.word_bonus else -letters * options.unknown_penalty;
}

const Beam = struct {
	labels: std.ArrayList(u32),
	/// Log probabilities of the prefix ending in blank / in its last label.
	blank: f64,
	label: f64,
	lm: f64,
	/// Letters of completed words that are known / unknown (wordCounts).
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

pub fn logAdd(a: f64, b: f64) f64 {
	if (a == -std.math.inf(f64)) return b;
	if (b == -std.math.inf(f64)) return a;
	const hi = @max(a, b);
	return hi + @log(1 + @exp(@min(a, b) - hi));
}

fn labelsHash(labels: []const u32) u64 {
	return std.hash.Wyhash.hash(0, std.mem.sliceAsBytes(labels));
}

/// Beam search over dense frames x classes logits (blank = 0) with a language
/// model and lexicon, each an optional pointer (`?*const T`, so pass
/// `@as(?*const T, &x)` or a typed null). Caller owns the labels.
pub fn denseSearch(allocator: Allocator, logits: []const f32, frames: usize, classes: usize, lm: anytype, lexicon: anytype, options: BeamOptions) Allocator.Error![]u32 {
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

/// The same prefix beam search over a lattice instead of dense logits: a class
/// absent from a slot has log probability -inf there. No further pruning is
/// applied (the lattice is the prune). Caller owns the labels.
pub fn latticeSearch(allocator: Allocator, slots: Slots, classes: usize, lm: anytype, lexicon: anytype, options: BeamOptions) Allocator.Error![]u32 {
	return (try latticeSearchScored(allocator, slots, classes, lm, lexicon, options)).labels;
}

/// latticeSearch that also returns the objective's terms for its pick, as
/// the beam computed them (its ctc term only counts alignments the beam kept).
pub fn latticeSearchScored(allocator: Allocator, slots: Slots, classes: usize, lm: anytype, lexicon: anytype, options: BeamOptions) Allocator.Error!Scored {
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
/// exactly as the beam accumulates them. `lm` and `lexicon` as in latticeSearch.
pub fn pathTerms(allocator: Allocator, slots: Slots, labels: []const u32, lm: anytype, lexicon: anytype, options: BeamOptions) Allocator.Error!Terms {
	var terms: Terms = .{ .ctc = try forwardScore(allocator, slots, labels), .lm = 0, .length = @floatFromInt(labels.len), .known = 0, .unknown = 0 };
	if (lm) |model| for (labels, 0..) |class, i| {
		terms.lm += @log(model.probability(labels[0..i], class));
	};
	if (lexicon) |words| {
		var start: usize = 0;
		for (0..labels.len + 1) |i| {
			if (i < labels.len and words.isLetter(labels[i])) continue;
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

// ── Tests ───────────────────────────────────────────────────────────
// Tests against the in-memory n-gram model and lexicon live with those types
// in tools/lm.zig; they exercise these functions through its wrappers.

const testing = std.testing;
/// A typed null for the model and lexicon parameters.
const no_model: ?*const @import("lm_file.zig").Model = null;

fn logitsFrom(probs: []const f32, out: []f32) void {
	for (probs, out) |p, *o| o.* = @log(p);
}

test "beam search finds the most probable labeling where best-path decoding does not" {
	// Two frames, P(blank) = 0.6 and P(a) = 0.4 each: the best path is blank
	// blank (""), but "a" has probability 0.24 + 0.24 + 0.16 = 0.64.
	var logits: [4]f32 = undefined;
	logitsFrom(&.{ 0.6, 0.4, 0.6, 0.4 }, &logits);
	const labels = try denseSearch(testing.allocator, &logits, 2, 2, no_model, no_model, .{ .lm_weight = 0 });
	defer testing.allocator.free(labels);
	try testing.expectEqualSlices(u32, &.{1}, labels);
}

test "repeated labels need a blank between them" {
	// a a (collapses to "a") versus a blank a ("aa").
	var logits: [9]f32 = undefined;
	logitsFrom(&.{ 0.05, 0.9, 0.05, 0.9, 0.05, 0.05, 0.05, 0.9, 0.05 }, &logits);
	const labels = try denseSearch(testing.allocator, &logits, 3, 3, no_model, no_model, .{ .lm_weight = 0 });
	defer testing.allocator.free(labels);
	try testing.expectEqualSlices(u32, &.{ 1, 1 }, labels);
}

test "consecutive frames of one label collapse to a single label" {
	// Three frames that all read "a" clearly: one "a", not "aa" or "aaa".
	var logits: [9]f32 = undefined;
	logitsFrom(&.{ 0.05, 0.9, 0.05, 0.05, 0.9, 0.05, 0.05, 0.9, 0.05 }, &logits);
	const labels = try denseSearch(testing.allocator, &logits, 3, 3, no_model, no_model, .{ .lm_weight = 0 });
	defer testing.allocator.free(labels);
	try testing.expectEqualSlices(u32, &.{1}, labels);
}

test "classes missing from a lattice slot cannot be read there" {
	// Two slots: "a" or blank, then "b" only. Dense logits would allow others.
	const entries = [_]Entry{ .{ .class = 0, .log_prob = @log(0.4) }, .{ .class = 1, .log_prob = @log(0.6) }, .{ .class = 2, .log_prob = 0 } };
	const ends = [_]u32{ 2, 3 };
	const labels = try latticeSearch(testing.allocator, .{ .entries = &entries, .ends = &ends }, 4, no_model, no_model, .{ .lm_weight = 0 });
	defer testing.allocator.free(labels);
	try testing.expectEqualSlices(u32, &.{ 1, 2 }, labels);
}

test "word scores count letters: known words earn, unknown ones cost, short ones are ignored" {
	const options: BeamOptions = .{ .word_bonus = 1, .unknown_penalty = 0.5, .min_word_length = 3 };
	try testing.expectEqual(@as(f64, 3), lettersScore(3, true, options));
	try testing.expectEqual(@as(f64, -1.5), lettersScore(3, false, options));
	try testing.expectEqual(@as(f64, 0), lettersScore(2, true, options));
}
