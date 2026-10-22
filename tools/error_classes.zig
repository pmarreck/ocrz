//! Error classes of a reading against its reference: the optimal character
//! alignment (Levenshtein over Unicode scalars, the same distance `ocrz score`
//! counts) is cut into edit regions, maximal runs of non-matching operations,
//! and each region gets one class. Class edit counts partition the page's edit
//! distance exactly, so a breakdown always adds up to the score.
const std = @import("std");
const letters = @import("letters");

pub const Class = enum {
	/// Only spaces differ (words split or run together).
	spacing,
	/// Only letter case differs.
	case,
	/// Only punctuation (and spaces) differ.
	punctuation,
	/// Only diacritics (and case) differ.
	diacritics,
	/// Other substitutions involving a digit.
	digits,
	/// Other substitutions: misread letters.
	letters,
	/// A long run of reference text with (almost) nothing read for it.
	omission,
	/// A long run of read text with (almost) nothing in the reference.
	insertion,
	/// A long, densely edited block whose text was read elsewhere on the
	/// page, or whose reading belongs elsewhere in the reference (reading order).
	moved,
	/// A long, densely edited block of text read as something else entirely.
	garbled,
};

pub const class_count = @typeInfo(Class).@"enum".fields.len;

/// One edit region: scalar index ranges into the reference and reading.
pub const Region = struct {
	ref_start: usize,
	ref_end: usize,
	hyp_start: usize,
	hyp_end: usize,
	edits: u32,
	class: Class,
};

pub const Result = struct {
	ref: []const u21,
	hyp: []const u21,
	regions: []Region,
	edits: u64,

	pub fn deinit(self: Result, gpa: std.mem.Allocator) void {
		gpa.free(self.ref);
		gpa.free(self.hyp);
		gpa.free(self.regions);
	}

	/// Edits per class, indexed by @intFromEnum(Class).
	pub fn classEdits(self: Result) [class_count]u64 {
		var out: [class_count]u64 = @splat(0);
		for (self.regions) |r| out[@intFromEnum(r.class)] += r.edits;
		return out;
	}
};

/// Edit runs separated by fewer matching scalars than this form one region,
/// so that chance matches (spaces, common letters) inside unrelated text do
/// not splinter a block into many small substitutions.
pub const merge_gap: usize = 3;
/// A region at least this many scalars long on its longer side, with edits on
/// at least half of them, is a block: moved, omitted, inserted or garbled.
pub const long_run: usize = 12;
/// Scalars per shingle when matching an omission to an insertion elsewhere.
const shingle: usize = 8;

pub const Error = error{ OutOfMemory, InvalidUtf8, TooLarge };

/// Largest alignment matrix (reference x reading scalars) accepted.
pub const max_cells: usize = 1 << 28;

/// Aligns `hyp_text` to `ref_text` (UTF-8) and classifies every edit region.
/// Technique: full Levenshtein matrix with a traceback that prefers matches,
/// then substitutions, so regions sit where a reader would put them; runs
/// closer than `merge_gap` merge; then equivalence tests (spacing, case,
/// punctuation, diacritics), block tests (shingle lookup for moved text), and
/// digits or letters for the rest.
pub fn classify(gpa: std.mem.Allocator, ref_text: []const u8, hyp_text: []const u8) Error!Result {
	const ref = try decode(gpa, ref_text);
	errdefer gpa.free(ref);
	const hyp = try decode(gpa, hyp_text);
	errdefer gpa.free(hyp);
	const ops = try editScript(gpa, ref, hyp);
	defer gpa.free(ops);

	var ref_grams = try shingles(gpa, ref);
	defer ref_grams.deinit(gpa);
	var hyp_grams = try shingles(gpa, hyp);
	defer hyp_grams.deinit(gpa);

	var regions: std.ArrayList(Region) = .empty;
	errdefer regions.deinit(gpa);
	var total: u64 = 0;
	var i: usize = 0; // into ops
	var ri: usize = 0;
	var hi: usize = 0;
	while (i < ops.len) {
		if (ops[i] == .match) {
			i += 1;
			ri += 1;
			hi += 1;
			continue;
		}
		var reg: Region = .{ .ref_start = ri, .ref_end = ri, .hyp_start = hi, .hyp_end = hi, .edits = 0, .class = .letters };
		// Extend over edits and over match runs shorter than merge_gap that
		// are followed by another edit.
		var last_edit_ri = ri;
		var last_edit_hi = hi;
		var last_edit_i = i;
		var j = i;
		var rj = ri;
		var hj = hi;
		while (j < ops.len) {
			if (ops[j] == .match) {
				var k = j;
				while (k < ops.len and ops[k] == .match and k - j < merge_gap) k += 1;
				if (k - j >= merge_gap or k == ops.len or ops[k] == .match) break;
				rj += k - j;
				hj += k - j;
				j = k;
				continue;
			}
			switch (ops[j]) {
				.substitute => {
					rj += 1;
					hj += 1;
				},
				.delete => rj += 1,
				.insert => hj += 1,
				.match => unreachable,
			}
			reg.edits += 1;
			j += 1;
			last_edit_i = j;
			last_edit_ri = rj;
			last_edit_hi = hj;
		}
		reg.ref_end = last_edit_ri;
		reg.hyp_end = last_edit_hi;
		reg.class = classOf(ref[reg.ref_start..reg.ref_end], hyp[reg.hyp_start..reg.hyp_end], reg.edits, &ref_grams, &hyp_grams);
		total += reg.edits;
		try regions.append(gpa, reg);
		i = last_edit_i;
		ri = last_edit_ri;
		hi = last_edit_hi;
	}
	return .{ .ref = ref, .hyp = hyp, .regions = try regions.toOwnedSlice(gpa), .edits = total };
}

const Op = enum(u2) { match, substitute, delete, insert };

fn decode(gpa: std.mem.Allocator, text: []const u8) Error![]u21 {
	const view = std.unicode.Utf8View.init(text) catch return error.InvalidUtf8;
	var out: std.ArrayList(u21) = .empty;
	errdefer out.deinit(gpa);
	var it = view.iterator();
	while (it.nextCodepoint()) |c| try out.append(gpa, c);
	return out.toOwnedSlice(gpa);
}

/// Optimal edit script, reference order. Costs in two rows; one byte of
/// direction per cell for the traceback.
fn editScript(gpa: std.mem.Allocator, ref: []const u21, hyp: []const u21) Error![]Op {
	const n = ref.len;
	const m = hyp.len;
	if ((n + 1) * (m + 1) > max_cells) return error.TooLarge;
	const dirs = try gpa.alloc(Op, (n + 1) * (m + 1));
	defer gpa.free(dirs);
	const prev = try gpa.alloc(u32, m + 1);
	defer gpa.free(prev);
	const cur = try gpa.alloc(u32, m + 1);
	defer gpa.free(cur);
	for (prev, 0..) |*p, j| p.* = @intCast(j);
	for (0..m + 1) |j| dirs[j] = .insert;
	for (1..n + 1) |i| {
		cur[0] = @intCast(i);
		dirs[i * (m + 1)] = .delete;
		for (1..m + 1) |j| {
			const same = ref[i - 1] == hyp[j - 1];
			const diag = prev[j - 1] + @intFromBool(!same);
			const up = prev[j] + 1;
			const left = cur[j - 1] + 1;
			var best = diag;
			var dir: Op = if (same) .match else .substitute;
			if (up < best) {
				best = up;
				dir = .delete;
			}
			if (left < best) {
				best = left;
				dir = .insert;
			}
			cur[j] = best;
			dirs[i * (m + 1) + j] = dir;
		}
		@memcpy(prev, cur);
	}
	var ops: std.ArrayList(Op) = .empty;
	errdefer ops.deinit(gpa);
	var i = n;
	var j = m;
	while (i > 0 or j > 0) {
		const d = if (i == 0) Op.insert else if (j == 0) Op.delete else dirs[i * (m + 1) + j];
		try ops.append(gpa, d);
		switch (d) {
			.match, .substitute => {
				i -= 1;
				j -= 1;
			},
			.delete => i -= 1,
			.insert => j -= 1,
		}
	}
	std.mem.reverse(Op, ops.items);
	return ops.toOwnedSlice(gpa);
}

const GramSet = std.AutoHashMapUnmanaged(u64, void);

fn gramHash(window: []const u21) u64 {
	return std.hash.Wyhash.hash(0, std.mem.sliceAsBytes(window));
}

fn shingles(gpa: std.mem.Allocator, text: []const u21) Error!GramSet {
	var set: GramSet = .empty;
	errdefer set.deinit(gpa);
	if (text.len < shingle) return set;
	for (0..text.len - shingle + 1) |s| try set.put(gpa, gramHash(text[s .. s + shingle]), {});
	return set;
}

/// Whether at least half of `text`'s shingles occur in `other`.
fn mostlyIn(text: []const u21, other: *const GramSet) bool {
	if (text.len < shingle) return false;
	const count = text.len - shingle + 1;
	var hits: usize = 0;
	for (0..count) |s| hits += @intFromBool(other.contains(gramHash(text[s .. s + shingle])));
	return hits * 2 >= count;
}

fn isSpace(c: u21) bool {
	return c == ' ' or c == '\t' or c == '\n' or c == '\r' or c == 0xA0;
}

fn isDigit(c: u21) bool {
	return c >= '0' and c <= '9';
}

fn isPunct(c: u21) bool {
	return !isSpace(c) and !isDigit(c) and !letters.isLetter(c);
}

/// Lowercase base letter: Latin-1 and Latin Extended-A letters lose their
/// diacritics; everything else is only lowercased.
fn baseLetter(c: u21) u21 {
	const latin1 = "aaaaaaaceeeeiiiidnooooo\x00ouuuuyts" ++ "aaaaaaaceeeeiiiidnooooo\x00ouuuuyty";
	// U+0100..U+017F in order: A a, C c, D d, E e, G g, H h, I i (with the
	// dotted and dotless I), IJ ij, J j, K k kra, L l, N n, O o (with OE), R r,
	// S s, T t, U u, W w, Y y, Z z, long s.
	const ext_a = "aaaaaa" ++ "cccccccc" ++ "dddd" ++ "eeeeeeeeee" ++ "gggggggg" ++ "hhhh" ++ "iiiiiiiiii" ++ "ii" ++ "jj" ++ "kkk" ++
		"llllllllll" ++ "nnnnnnnnn" ++ "oooooooo" ++ "rrrrrr" ++ "ssssssss" ++ "tttttt" ++ "uuuuuuuuuuuu" ++ "ww" ++ "yyy" ++ "zzzzzz" ++ "s";
	comptime std.debug.assert(latin1.len == 0x40 and ext_a.len == 0x80);
	if (c >= 0xC0 and c <= 0xFF and latin1[c - 0xC0] != 0) return latin1[c - 0xC0];
	if (c >= 0x100 and c <= 0x17F) return ext_a[c - 0x100];
	return letters.lowerCase(c);
}

const Fold = enum { no_space, lower, no_punct, base };

fn keep(f: Fold, c: u21) ?u21 {
	return switch (f) {
		.no_space => if (isSpace(c)) null else c,
		.lower => letters.lowerCase(c),
		.no_punct => if (isSpace(c) or isPunct(c)) null else c,
		.base => if (isSpace(c) or isPunct(c)) null else baseLetter(c),
	};
}

/// Whether `a` and `b` are equal after the fold, compared scalar by scalar.
fn equalUnder(f: Fold, a: []const u21, b: []const u21) bool {
	var i: usize = 0;
	var j: usize = 0;
	while (true) {
		while (i < a.len and keep(f, a[i]) == null) i += 1;
		while (j < b.len and keep(f, b[j]) == null) j += 1;
		if (i == a.len or j == b.len) return i == a.len and j == b.len;
		if (keep(f, a[i]).? != keep(f, b[j]).?) return false;
		i += 1;
		j += 1;
	}
}

fn classOf(r: []const u21, h: []const u21, edits: u32, ref_grams: *const GramSet, hyp_grams: *const GramSet) Class {
	if (equalUnder(.no_space, r, h)) return .spacing;
	if (equalUnder(.lower, r, h)) return .case;
	if (equalUnder(.no_punct, r, h)) return .punctuation;
	if (equalUnder(.base, r, h)) return .diacritics;
	const longer = @max(r.len, h.len);
	if (longer >= long_run and @as(usize, edits) * 2 >= longer) {
		if (mostlyIn(r, hyp_grams) or mostlyIn(h, ref_grams)) return .moved;
		if (h.len * 4 <= r.len) return .omission;
		if (r.len * 4 <= h.len) return .insertion;
		return .garbled;
	}
	for (r) |c| if (isDigit(c)) return .digits;
	for (h) |c| if (isDigit(c)) return .digits;
	return .letters;
}

// ── Tests ──────────────────────────────────────────────────────────────

const testing = std.testing;

fn expectClasses(ref: []const u8, hyp: []const u8, expected: []const struct { Class, u32 }) !void {
	const r = try classify(testing.allocator, ref, hyp);
	defer r.deinit(testing.allocator);
	var got: std.ArrayList(struct { Class, u32 }) = .empty;
	defer got.deinit(testing.allocator);
	for (r.regions) |reg| try got.append(testing.allocator, .{ reg.class, reg.edits });
	if (got.items.len != expected.len) {
		std.debug.print("regions: expected {d}, got {d}\n", .{ expected.len, got.items.len });
		for (r.regions) |reg| std.debug.print("  {s} {d}\n", .{ @tagName(reg.class), reg.edits });
		return error.TestUnexpectedResult;
	}
	for (expected, got.items) |e, g| {
		try testing.expectEqual(e[0], g[0]);
		try testing.expectEqual(e[1], g[1]);
	}
}

test "identical texts have no regions" {
	try expectClasses("The quick brown fox.", "The quick brown fox.", &.{});
	try expectClasses("", "", &.{});
}

test "each class over a set of single-region edits" {
	try expectClasses("the cat sat", "thecat sat", &.{.{ .spacing, 1 }});
	try expectClasses("the cat sat", "the c at sat", &.{.{ .spacing, 1 }});
	try expectClasses("The cat", "the cat", &.{.{ .case, 1 }});
	try expectClasses("cat, sat", "cat. sat", &.{.{ .punctuation, 1 }});
	try expectClasses("cat, sat", "cat sat", &.{.{ .punctuation, 1 }});
	try expectClasses("\u{201C}cat", "\"cat", &.{.{ .punctuation, 1 }});
	try expectClasses("caf\u{E9} noir", "cafe noir", &.{.{ .diacritics, 1 }});
	// Edits one or two matching characters apart form one region.
	try expectClasses("\u{C9}t\u{E9}", "ete", &.{.{ .diacritics, 2 }});
	try expectClasses("the cat", "tbe c at", &.{ .{ .letters, 1 }, .{ .spacing, 1 } });
	try expectClasses("in 1860 the", "in 186o the", &.{.{ .digits, 1 }});
	try expectClasses("the barn", "tbe barn", &.{.{ .letters, 1 }});
	try expectClasses("modern", "rnodern", &.{.{ .letters, 2 }});
}

test "long runs are omissions and insertions" {
	try expectClasses("Start. A whole line that was never read. End.", "Start. End.", &.{.{ .omission, 34 }});
	try expectClasses("Start. End.", "Start. noise noise noise noise End.", &.{.{ .insertion, 24 }});
	// A short run is an ordinary substitution, not an omission.
	try expectClasses("Start. abc End.", "Start. End.", &.{.{ .letters, 4 }});
}

test "text read in the wrong order is moved" {
	const ref = "Alpha bravo charlie delta echo foxtrot. Golf hotel india juliet kilo lima.";
	const hyp = "Golf hotel india juliet kilo lima. Alpha bravo charlie delta echo foxtrot.";
	const r = try classify(testing.allocator, ref, hyp);
	defer r.deinit(testing.allocator);
	const e = r.classEdits();
	try testing.expect(e[@intFromEnum(Class.moved)] > 0);
	try testing.expectEqual(@as(u64, 0), e[@intFromEnum(Class.omission)] + e[@intFromEnum(Class.insertion)]);
}

test "a long run read as junk is garbled" {
	try expectClasses("Start. Plain words of the page. End.", "Start. ~:;!|{}#@%^&*_=+?. End.", &.{.{ .garbled, 23 }});
}

test "class edits sum to the Levenshtein distance" {
	const pairs = [_][2][]const u8{
		.{ "kitten", "sitting" },
		.{ "The Quick, brown fox", "the quick brovvn  fox." },
		.{ "", "abc" },
		.{ "abc", "" },
		.{ "na\u{EF}ve r\u{E9}sum\u{E9}", "naive resume" },
		.{ "First paragraph comes here. Second paragraph follows it.", "Second paragraph follows it. First paragraph comes here." },
	};
	for (pairs) |p| {
		const r = try classify(testing.allocator, p[0], p[1]);
		defer r.deinit(testing.allocator);
		var sum: u64 = 0;
		for (r.classEdits()) |x| sum += x;
		try testing.expectEqual(r.edits, sum);
		try testing.expectEqual(try referenceDistance(p[0], p[1]), r.edits);
	}
}

/// Independent two-row Levenshtein over scalars (no traceback) for the sum check.
fn referenceDistance(a: []const u8, b: []const u8) !u64 {
	var av: std.ArrayList(u21) = .empty;
	defer av.deinit(testing.allocator);
	var bv: std.ArrayList(u21) = .empty;
	defer bv.deinit(testing.allocator);
	var it = (try std.unicode.Utf8View.init(a)).iterator();
	while (it.nextCodepoint()) |c| try av.append(testing.allocator, c);
	it = (try std.unicode.Utf8View.init(b)).iterator();
	while (it.nextCodepoint()) |c| try bv.append(testing.allocator, c);
	const prev = try testing.allocator.alloc(u64, bv.items.len + 1);
	defer testing.allocator.free(prev);
	const cur = try testing.allocator.alloc(u64, bv.items.len + 1);
	defer testing.allocator.free(cur);
	for (prev, 0..) |*x, j| x.* = j;
	for (av.items, 1..) |ca, i| {
		cur[0] = i;
		for (bv.items, 1..) |cb, j| cur[j] = @min(@min(prev[j] + 1, cur[j - 1] + 1), prev[j - 1] + @intFromBool(ca != cb));
		@memcpy(prev, cur);
	}
	return prev[bv.items.len];
}

test "invalid UTF-8 is rejected" {
	try testing.expectError(error.InvalidUtf8, classify(testing.allocator, "\xff", "a"));
}
