//! Experimental whole-word layer for muddled text: after a fast best-path
//! reading, each word read with low confidence is compared with real words
//! that differ from it by a few edits. Each candidate is scored by how well
//! it explains that word's frames (CTC forced alignment, so half-legible
//! strokes count), by the character language model in context, and by whether
//! the lexicon knows it; the reading changes only when a candidate wins by a
//! margin. Clear text keeps the fast reading, so the cost falls on muddled
//! words only.
const std = @import("std");
const Allocator = std.mem.Allocator;
const ocrz = @import("ocrz");
const lm = @import("lm");

/// A word on the best path: its labels and the frames [start, end) it covers.
pub const Span = struct { start: usize, end: usize, labels: []const u32 };

/// Words (letter runs) of the best path through `logits`, with frame spans
/// reaching halfway into the frames between a word and its neighbors.
pub fn wordSpans(allocator: Allocator, logits: []const f32, frames: usize, classes: usize, letter: []const bool) Allocator.Error![]Span {
	const path = try bestPath(allocator, logits, frames, classes);
	defer allocator.free(path);
	return spansOfPath(allocator, path, letter);
}

fn bestPath(allocator: Allocator, logits: []const f32, frames: usize, classes: usize) Allocator.Error![]u32 {
	const path = try allocator.alloc(u32, frames);
	for (path, 0..) |*p, t| p.* = @intCast(std.mem.indexOfMax(f32, logits[t * classes ..][0..classes]));
	return path;
}

/// Words of a frame path (one class per frame), as wordSpans describes.
fn spansOfPath(allocator: Allocator, path: []const u32, letter: []const bool) Allocator.Error![]Span {
	const frames = path.len;
	// Emissions of the path: a class and the frames it holds (repeats of one
	// class merge unless a blank separates them).
	const Emission = struct { class: u32, first: usize, last: usize };
	var emissions: std.ArrayList(Emission) = .empty;
	defer emissions.deinit(allocator);
	var previous: u32 = 0;
	for (path, 0..) |best, t| {
		if (best != 0) {
			if (best == previous) {
				emissions.items[emissions.items.len - 1].last = t;
			} else try emissions.append(allocator, .{ .class = best, .first = t, .last = t });
		}
		previous = best;
	}
	var spans: std.ArrayList(Span) = .empty;
	errdefer {
		for (spans.items) |s| allocator.free(s.labels);
		spans.deinit(allocator);
	}
	var i: usize = 0;
	while (i < emissions.items.len) {
		if (!letter[emissions.items[i].class]) {
			i += 1;
			continue;
		}
		var j = i;
		while (j < emissions.items.len and letter[emissions.items[j].class]) j += 1;
		const first = emissions.items[i].first;
		const last = emissions.items[j - 1].last;
		const start = if (i > 0) (emissions.items[i - 1].last + 1 + first) / 2 else 0;
		const end = if (j < emissions.items.len) (last + 1 + emissions.items[j].first) / 2 else frames;
		const labels = try allocator.alloc(u32, j - i);
		for (labels, emissions.items[i..j]) |*l, e| l.* = e.class;
		errdefer allocator.free(labels);
		try spans.append(allocator, .{ .start = start, .end = end, .labels = labels });
		i = j;
	}
	return spans.toOwnedSlice(allocator);
}

/// Known words as case-folded class sequences, for finding real words near a
/// reading. `letter` and `fold` are as in lm.Lexicon.
pub const WordList = struct {
	letter: []const bool,
	fold: []const u32,
	seen: std.AutoHashMapUnmanaged(u64, void) = .empty,
	/// All words back to back; `ends[i]` is where word i ends.
	data: std.ArrayList(u32) = .empty,
	ends: std.ArrayList(u32) = .empty,

	pub fn init(letter: []const bool, fold: []const u32) WordList {
		return .{ .letter = letter, .fold = fold };
	}

	pub fn deinit(self: *WordList, allocator: Allocator) void {
		self.seen.deinit(allocator);
		self.data.deinit(allocator);
		self.ends.deinit(allocator);
	}

	pub fn count(self: *const WordList) usize {
		return self.ends.items.len;
	}

	fn word(self: *const WordList, i: usize) []const u32 {
		const start = if (i == 0) 0 else self.ends.items[i - 1];
		return self.data.items[start..self.ends.items[i]];
	}

	/// Adds every maximal letter run of `sequence`, folded, once.
	pub fn addText(self: *WordList, allocator: Allocator, sequence: []const u32) Allocator.Error!void {
		var start: usize = 0;
		for (0..sequence.len + 1) |i| {
			if (i < sequence.len and self.letter[sequence[i]]) continue;
			if (i > start) {
				const run = sequence[start..i];
				var h = std.hash.Wyhash.init(0);
				for (run) |c| h.update(std.mem.asBytes(&self.fold[c]));
				const entry = try self.seen.getOrPut(allocator, h.final());
				if (!entry.found_existing) {
					for (run) |c| try self.data.append(allocator, self.fold[c]);
					try self.ends.append(allocator, @intCast(self.data.items.len));
				}
			}
			start = i + 1;
		}
	}

	/// Known words within `max_edits` Levenshtein edits of `read` (compared
	/// case-folded), each given `read`'s case letter by letter (caller owns).
	pub fn candidates(self: *const WordList, allocator: Allocator, read: []const u32, max_edits: u8) Allocator.Error![][]u32 {
		var folded_read: [max_word]u32 = undefined;
		if (read.len > max_word) return allocator.alloc([]u32, 0);
		for (read, 0..) |c, i| folded_read[i] = self.fold[c];
		var out: std.ArrayList([]u32) = .empty;
		errdefer {
			for (out.items) |w| allocator.free(w);
			out.deinit(allocator);
		}
		for (0..self.count()) |i| {
			const w = self.word(i);
			if (w.len > max_word or @max(w.len, read.len) - @min(w.len, read.len) > max_edits) continue;
			if (editDistance(folded_read[0..read.len], w, max_edits) > max_edits) continue;
			const cased = try allocator.alloc(u32, w.len);
			for (cased, w, 0..) |*c, lower, k| {
				const upper = k < read.len and self.fold[read[k]] != read[k];
				c.* = if (upper) self.upperOf(lower) else lower;
			}
			try out.append(allocator, cased);
		}
		return out.toOwnedSlice(allocator);
	}

	/// The class that folds to `lower` other than itself, if any.
	fn upperOf(self: *const WordList, lower: u32) u32 {
		for (self.fold, 0..) |f, c| if (f == lower and c != lower) return @intCast(c);
		return lower;
	}
};

pub const FixOptions = struct {
	/// Words whose mean best-class probability over their non-blank frames is
	/// at least this keep the fast reading.
	word_confidence: f32 = 0.9,
	max_edits: u8 = 2,
	/// Character language model weight (log probability of the candidate after
	/// the text to its left).
	lm_weight: f32 = 0,
	/// Score of a candidate the word list knows (the reading itself may not be).
	known_bonus: f32 = 1,
	/// A candidate must beat the reading by this much to replace it.
	margin: f32 = 0.5,
};

/// Best-path reading of a line with its low-confidence words replaced by
/// better-scoring known words (FixOptions). Each candidate is scored by
/// log P(candidate | the word's frames) from CTC forced alignment, plus the
/// language model and the known-word bonus. Returns class labels (caller owns).
pub fn fixLine(allocator: Allocator, logits: []const f32, frames: usize, classes: usize, words: *const WordList, ngram: ?*const lm.NGram, options: FixOptions) ![]u32 {
	const labels = try ocrz.ctc.greedyDecode(allocator, f32, logits, frames, classes);
	defer allocator.free(labels);
	const path = try bestPath(allocator, logits, frames, classes);
	defer allocator.free(path);
	return fixAlong(allocator, logits, classes, labels, path, words, ngram, options);
}

/// As fixLine, but over a given reading (from beam search, say), whose words
/// are located in the frames by its Viterbi alignment. A reading that cannot
/// be aligned is returned unchanged.
pub fn fixReading(allocator: Allocator, logits: []const f32, frames: usize, classes: usize, reading: []const u32, words: *const WordList, ngram: ?*const lm.NGram, options: FixOptions) ![]u32 {
	const path = viterbiPath(allocator, logits, frames, classes, reading) catch |err| switch (err) {
		error.OutOfMemory => return error.OutOfMemory,
		error.Infeasible => return allocator.dupe(u32, reading),
	};
	defer allocator.free(path);
	return fixAlong(allocator, logits, classes, reading, path, words, ngram, options);
}

fn fixAlong(allocator: Allocator, logits: []const f32, classes: usize, labels: []const u32, path: []const u32, words: *const WordList, ngram: ?*const lm.NGram, options: FixOptions) ![]u32 {
	const spans = try spansOfPath(allocator, path, words.letter);
	defer {
		for (spans) |s| allocator.free(s.labels);
		allocator.free(spans);
	}
	var out: std.ArrayList(u32) = .empty;
	errdefer out.deinit(allocator);
	var word_index: usize = 0;
	var i: usize = 0;
	while (i < labels.len) {
		if (!words.letter[labels[i]]) {
			try out.append(allocator, labels[i]);
			i += 1;
			continue;
		}
		var j = i;
		while (j < labels.len and words.letter[labels[j]]) j += 1;
		const read = labels[i..j];
		const span = spans[word_index];
		word_index += 1;
		i = j;
		const best = try bestWord(allocator, logits[span.start * classes .. span.end * classes], span.end - span.start, classes, read, out.items, words, ngram, options);
		defer if (best) |b| allocator.free(b);
		try out.appendSlice(allocator, best orelse read);
	}
	return out.toOwnedSlice(allocator);
}

/// The replacement for one word, or null to keep the reading.
fn bestWord(allocator: Allocator, logits: []const f32, frames: usize, classes: usize, read: []const u32, left: []const u32, words: *const WordList, ngram: ?*const lm.NGram, options: FixOptions) !?[]u32 {
	if (wordConfidence(logits, frames, classes) >= options.word_confidence) return null;
	const found = try words.candidates(allocator, read, options.max_edits);
	defer allocator.free(found);
	var best: ?[]u32 = null;
	errdefer if (best) |b| allocator.free(b);
	var best_score = try candidateScore(allocator, logits, frames, classes, read, left, ngram, options) + if (isKnown(words, read)) options.known_bonus else 0;
	const threshold = best_score + options.margin;
	for (found) |candidate| {
		if (std.mem.eql(u32, candidate, read)) {
			allocator.free(candidate);
			continue;
		}
		const s = try candidateScore(allocator, logits, frames, classes, candidate, left, ngram, options) + options.known_bonus;
		if (s > best_score and s >= threshold) {
			if (best) |b| allocator.free(b);
			best = candidate;
			best_score = s;
		} else allocator.free(candidate);
	}
	return best;
}

fn isKnown(words: *const WordList, word: []const u32) bool {
	var h = std.hash.Wyhash.init(0);
	for (word) |c| h.update(std.mem.asBytes(&words.fold[c]));
	return words.seen.contains(h.final());
}

/// log P(candidate | frames) by CTC forced alignment, plus the weighted
/// language-model log probability of its letters after `left`.
fn candidateScore(allocator: Allocator, logits: []const f32, frames: usize, classes: usize, candidate: []const u32, left: []const u32, ngram: ?*const lm.NGram, options: FixOptions) !f64 {
	const nll = ocrz.ctc.loss(f32, allocator, logits, frames, classes, candidate, null) catch |err| switch (err) {
		error.OutOfMemory => return error.OutOfMemory,
		else => return -std.math.inf(f64),
	};
	var score: f64 = -@as(f64, nll);
	if (ngram) |model| if (options.lm_weight != 0) {
		var context: std.ArrayList(u32) = .empty;
		defer context.deinit(allocator);
		try context.appendSlice(allocator, left);
		for (candidate) |c| {
			score += options.lm_weight * @log(model.probability(context.items, c));
			try context.append(allocator, c);
		}
	};
	return score;
}

/// Mean best-class probability over a span's frames whose best class is not
/// blank (as recognize.lineConfidence does for a whole line).
fn wordConfidence(logits: []const f32, frames: usize, classes: usize) f64 {
	var sum: f64 = 0;
	var counted: usize = 0;
	for (0..frames) |t| {
		const row = logits[t * classes ..][0..classes];
		const best = std.mem.indexOfMax(f32, row);
		if (best == 0) continue;
		var total: f64 = 0;
		for (row) |v| total += @exp(@as(f64, v - row[best]));
		sum += 1 / total;
		counted += 1;
	}
	return if (counted == 0) 0 else sum / @as(f64, @floatFromInt(counted));
}

/// The most probable frame path (one class per frame, blank = 0) whose CTC
/// collapse is `labels`: Viterbi over the blank-interleaved label sequence,
/// with log-softmax per frame. Used to find where a beam-search reading's
/// words lie in the frames. error.Infeasible when no path exists.
pub fn viterbiPath(allocator: Allocator, logits: []const f32, frames: usize, classes: usize, labels: []const u32) (Allocator.Error || error{Infeasible})![]u32 {
	const states = 2 * labels.len + 1;
	const neg_inf = -std.math.inf(f64);
	const score = try allocator.alloc(f64, states);
	defer allocator.free(score);
	const next = try allocator.alloc(f64, states);
	defer allocator.free(next);
	// back[t * states + s]: the state at frame t-1 on the best path to s at t.
	const back = try allocator.alloc(u32, frames * states);
	defer allocator.free(back);
	const log_probs = try allocator.alloc(f64, classes);
	defer allocator.free(log_probs);
	const stateClass = struct {
		fn f(l: []const u32, s: usize) u32 {
			return if (s % 2 == 0) 0 else l[s / 2];
		}
	}.f;
	for (0..frames) |t| {
		const row = logits[t * classes ..][0..classes];
		var max: f64 = neg_inf;
		for (row) |v| max = @max(max, v);
		var sum: f64 = 0;
		for (row) |v| sum += @exp(@as(f64, v) - max);
		for (log_probs, row) |*lp, v| lp.* = @as(f64, v) - max - @log(sum);
		for (0..states) |s| {
			const emit = log_probs[stateClass(labels, s)];
			if (t == 0) {
				next[s] = if (s < 2) emit else neg_inf;
				back[s] = @intCast(s);
				continue;
			}
			var best = score[s];
			var from: usize = s;
			if (s >= 1 and score[s - 1] > best) {
				best = score[s - 1];
				from = s - 1;
			}
			if (s >= 2 and s % 2 == 1 and labels[s / 2] != labels[s / 2 - 1] and score[s - 2] > best) {
				best = score[s - 2];
				from = s - 2;
			}
			next[s] = best + emit;
			back[t * states + s] = @intCast(from);
		}
		@memcpy(score, next);
	}
	var state: usize = states - 1;
	if (states >= 2 and score[states - 2] > score[state]) state = states - 2;
	if (frames == 0 or score[state] == neg_inf) return error.Infeasible;
	const path = try allocator.alloc(u32, frames);
	var t = frames;
	while (t > 0) {
		t -= 1;
		path[t] = stateClass(labels, state);
		state = back[t * states + state];
	}
	return path;
}

/// Longest word considered (longer readings keep the fast reading).
pub const max_word = 40;

/// Levenshtein distance, stopping early once every entry of a row exceeds
/// `limit` (the result is then just some value above it).
fn editDistance(a: []const u32, b: []const u32, limit: u8) usize {
	var previous: [max_word + 1]usize = undefined;
	var current: [max_word + 1]usize = undefined;
	for (0..b.len + 1) |j| previous[j] = j;
	for (a, 1..) |ca, i| {
		current[0] = i;
		var row_min = current[0];
		for (b, 1..) |cb, j| {
			const substitution = previous[j - 1] + @intFromBool(ca != cb);
			current[j] = @min(substitution, @min(previous[j], current[j - 1]) + 1);
			row_min = @min(row_min, current[j]);
		}
		if (row_min > limit) return row_min;
		@memcpy(previous[0 .. b.len + 1], current[0 .. b.len + 1]);
	}
	return previous[b.len];
}

const testing = std.testing;

fn oneHot(classes: usize, path: []const u32, out: []f32) void {
	for (path, 0..) |c, t| {
		for (out[t * classes ..][0..classes], 0..) |*v, k| v.* = if (k == c) 0 else -20;
	}
}

test "word spans follow the best path and split the gaps between words" {
	// Classes: 1 a, 2 b, 3 space. Path: _ a a _ b _ space _ b _
	const letter = [_]bool{ false, true, true, false };
	const path = [_]u32{ 0, 1, 1, 0, 2, 0, 3, 0, 2, 0 };
	var logits: [path.len * 4]f32 = undefined;
	oneHot(4, &path, &logits);
	const spans = try wordSpans(testing.allocator, &logits, path.len, 4, &letter);
	defer {
		for (spans) |s| testing.allocator.free(s.labels);
		testing.allocator.free(spans);
	}
	try testing.expectEqual(@as(usize, 2), spans.len);
	try testing.expectEqualSlices(u32, &.{ 1, 2 }, spans[0].labels);
	try testing.expectEqualSlices(u32, &.{2}, spans[1].labels);
	// Word 1 covers frames 1-4, reaching half the blank before it and half the
	// blank between its last letter and the space: [0, 5).
	try testing.expectEqual(@as(usize, 0), spans[0].start);
	try testing.expectEqual(@as(usize, 5), spans[0].end);
	// Word 2 is frame 8, from the blank after the space to the line end.
	try testing.expectEqual(@as(usize, 7), spans[1].start);
	try testing.expectEqual(@as(usize, 10), spans[1].end);
}

test "candidates are exactly the known words within the edit budget, in the read word's case" {
	// Classes: 1 s, 2 o, 3 a, 4 i, 5 n, 6 S, 7 space.
	const letter = [_]bool{ false, true, true, true, true, true, true, false };
	const fold = [_]u32{ 0, 1, 2, 3, 4, 5, 1, 7 };
	var words = WordList.init(&letter, &fold);
	defer words.deinit(testing.allocator);
	// so sa as is son sos soon
	try words.addText(testing.allocator, &.{ 1, 2, 7, 1, 3, 7, 3, 1, 7, 4, 1, 7, 1, 2, 5, 7, 1, 2, 1, 7, 1, 2, 2, 5 });
	const Case = struct { read: []const u32, edits: u8, expected: []const []const u32 };
	const cases = [_]Case{
		.{ .read = &.{ 1, 3 }, .edits = 1, .expected = &.{ &.{ 1, 3 }, &.{ 1, 2 } } },
		.{ .read = &.{ 1, 3 }, .edits = 2, .expected = &.{ &.{ 1, 3 }, &.{ 1, 2 }, &.{ 3, 1 }, &.{ 4, 1 }, &.{ 1, 2, 5 }, &.{ 1, 2, 1 } } },
		// Capitalized reading: candidates are capitalized too.
		.{ .read = &.{ 6, 3 }, .edits = 1, .expected = &.{ &.{ 6, 3 }, &.{ 6, 2 } } },
	};
	for (cases) |case| {
		const found = try words.candidates(testing.allocator, case.read, case.edits);
		defer {
			for (found) |w| testing.allocator.free(w);
			testing.allocator.free(found);
		}
		try testing.expectEqual(case.expected.len, found.len);
		for (case.expected) |want| {
			var hit = false;
			for (found) |w| hit = hit or std.mem.eql(u32, w, want);
			try testing.expect(hit);
		}
	}
}

test "a muddled letter resolves to a known word; clear or unknown-but-clear words are kept" {
	// Classes: 1 s, 2 o, 3 a, 4 space, 5 n. The lexicon knows "so" and "no".
	const letter = [_]bool{ false, true, true, true, false, true };
	const fold = [_]u32{ 0, 1, 2, 3, 4, 5 };
	var words = WordList.init(&letter, &fold);
	defer words.deinit(testing.allocator);
	try words.addText(testing.allocator, &.{ 1, 2, 4, 5, 2 });
	const frames = 5;
	var logits: [frames * 6]f32 = undefined;
	// Frame by frame: s, muddled (a 0.40, o 0.38, rest spread), blank, space, blank.
	const probs = [frames][6]f32{
		.{ 0.01, 0.95, 0.01, 0.01, 0.01, 0.01 },
		.{ 0.06, 0.04, 0.38, 0.40, 0.06, 0.06 },
		.{ 0.95, 0.01, 0.01, 0.01, 0.01, 0.01 },
		.{ 0.01, 0.01, 0.01, 0.01, 0.95, 0.01 },
		.{ 0.95, 0.01, 0.01, 0.01, 0.01, 0.01 },
	};
	for (probs, 0..) |row, t| for (row, 0..) |p, k| {
		logits[t * 6 + k] = @log(p);
	};
	const options: FixOptions = .{ .word_confidence = 0.9, .max_edits = 1, .known_bonus = 2, .margin = 0.5 };
	const fixed = try fixLine(testing.allocator, &logits, frames, 6, &words, null, options);
	defer testing.allocator.free(fixed);
	try testing.expectEqualSlices(u32, &.{ 1, 2, 4 }, fixed);
	// A large margin keeps the reading.
	var cautious = options;
	cautious.margin = 100;
	const kept = try fixLine(testing.allocator, &logits, frames, 6, &words, null, cautious);
	defer testing.allocator.free(kept);
	try testing.expectEqualSlices(u32, &.{ 1, 3, 4 }, kept);
	// When the word is read clearly, it stays even though "sa" is unknown.
	var clear: FixOptions = options;
	clear.word_confidence = 0.3;
	const trusted = try fixLine(testing.allocator, &logits, frames, 6, &words, null, clear);
	defer testing.allocator.free(trusted);
	try testing.expectEqualSlices(u32, &.{ 1, 3, 4 }, trusted);
}

test "the Viterbi alignment of given labels is a frame path that collapses to them" {
	// Classes: 1 a, 2 b. Frames favor "a" then blank then "b", but the labels
	// to align are "a a b" (needs a blank between the two a's).
	const probs = [_][3]f32{ .{ 0.1, 0.8, 0.1 }, .{ 0.6, 0.3, 0.1 }, .{ 0.2, 0.7, 0.1 }, .{ 0.5, 0.1, 0.4 }, .{ 0.1, 0.1, 0.8 } };
	var logits: [probs.len * 3]f32 = undefined;
	for (probs, 0..) |row, t| for (row, 0..) |p, k| {
		logits[t * 3 + k] = @log(p);
	};
	const labels = [_]u32{ 1, 1, 2 };
	const path = try viterbiPath(testing.allocator, &logits, probs.len, 3, &labels);
	defer testing.allocator.free(path);
	try testing.expectEqualSlices(u32, &.{ 1, 0, 1, 0, 2 }, path);
	// Too few frames for the labels: no path.
	try testing.expectError(error.Infeasible, viterbiPath(testing.allocator, logits[0..6], 2, 3, &labels));
}

test "fixing a given reading aligned by Viterbi matches fixing the best path" {
	const letter = [_]bool{ false, true, true, true, false, true };
	const fold = [_]u32{ 0, 1, 2, 3, 4, 5 };
	var words = WordList.init(&letter, &fold);
	defer words.deinit(testing.allocator);
	try words.addText(testing.allocator, &.{ 1, 2, 4, 5, 2 });
	const probs = [5][6]f32{
		.{ 0.01, 0.95, 0.01, 0.01, 0.01, 0.01 },
		.{ 0.06, 0.04, 0.38, 0.40, 0.06, 0.06 },
		.{ 0.95, 0.01, 0.01, 0.01, 0.01, 0.01 },
		.{ 0.01, 0.01, 0.01, 0.01, 0.95, 0.01 },
		.{ 0.95, 0.01, 0.01, 0.01, 0.01, 0.01 },
	};
	var logits: [5 * 6]f32 = undefined;
	for (probs, 0..) |row, t| for (row, 0..) |p, k| {
		logits[t * 6 + k] = @log(p);
	};
	const options: FixOptions = .{ .word_confidence = 0.9, .max_edits = 1, .known_bonus = 2, .margin = 0.5 };
	const from_path = try fixLine(testing.allocator, &logits, 5, 6, &words, null, options);
	defer testing.allocator.free(from_path);
	const from_labels = try fixReading(testing.allocator, &logits, 5, 6, &.{ 1, 3, 4 }, &words, null, options);
	defer testing.allocator.free(from_labels);
	try testing.expectEqualSlices(u32, from_path, from_labels);
}
