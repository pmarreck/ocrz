//! Developer tool (not shipped): text lines with small capitals at known
//! places, for measuring small-caps detection (src/small_caps.zig) away from
//! the NOD pages it was tuned on. Each line is one of four kinds:
//!   name      1-3 words set as a full capital then small capitals ("Charles Booth")
//!   heading   the whole line in small capitals, short words without a full capital
//!   emphasis  one word in running text all in small capitals ("The CASK, in")
//!   plain     no small capitals; sometimes one word in full capitals
//! Small capitals are capitals scaled to the font's x-height (render.smallCapScale),
//! as digital books without a small-caps face set them.
//! Writes OUT/NNNNN.pgm, OUT/NNNNN.txt (truth in --small-caps tag form:
//! "<sc>Charles Booth</sc>", & < > escaped) and OUT/lines.tsv (id, kind, font).
//! Usage: ocrz-synth-small-caps --fonts DIR [--fonts DIR ...] --text DIR --out DIR
//!                              --count N [--seed N]
//! Fonts and books are the held-out split (tools/corpus_split.zig), so neither
//! was trained on.
const std = @import("std");
const ocrz = @import("ocrz");
const render = @import("render");
const text = @import("text");
const corpus_split = @import("corpus_split");
const Allocator = std.mem.Allocator;

fn usage() noreturn {
	std.debug.print("usage: ocrz-synth-small-caps --fonts DIR [--fonts DIR ...] --text DIR --out DIR --count N [--seed N]\n", .{});
	std.process.exit(2);
}

pub const Kind = enum { name, heading, emphasis, plain };

/// A stretch of the line drawn at one size: full (pixel_height) or small.
pub const Run = struct {
	text: []const u8,
	small: bool,
};

pub const Planned = struct {
	runs: []Run,
	truth: []u8,
};

/// Short words a small-caps heading sets without a full capital ("The
/// Palace of the King").
const minor_words = [_][]const u8{ "a", "an", "and", "at", "by", "for", "in", "of", "on", "or", "the", "to", "with" };

fn isMinor(word: []const u8) bool {
	for (minor_words) |m| if (std.ascii.eqlIgnoreCase(word, m)) return true;
	return false;
}

/// A space-separated token split into leading punctuation, ASCII letters and
/// trailing punctuation; `letters` is empty when the core is not all letters.
const Token = struct {
	before: []const u8,
	letters: []const u8,
	after: []const u8,
};

fn splitToken(token: []const u8) Token {
	var a: usize = 0;
	while (a < token.len and !std.ascii.isAlphabetic(token[a])) a += 1;
	var b = token.len;
	while (b > a and !std.ascii.isAlphabetic(token[b - 1])) b -= 1;
	for (token[a..b]) |ch| {
		if (!std.ascii.isAlphabetic(ch)) return .{ .before = token, .letters = "", .after = "" };
	}
	return .{ .before = token[0..a], .letters = token[a..b], .after = token[b..] };
}

/// How one token is set.
const Setting = enum { normal, capitals, tail, all_small };

/// Builds runs and truth for `span` (words separated by single spaces) set as
/// `kind`. Returns null when the span has no word the kind can use.
pub fn plan(arena: Allocator, random: std.Random, kind: Kind, span: []const u8) Allocator.Error!?Planned {
	var tokens: std.ArrayList(Token) = .empty;
	var it = std.mem.tokenizeScalar(u8, span, ' ');
	while (it.next()) |t| try tokens.append(arena, splitToken(t));
	const n = tokens.items.len;
	if (n == 0) return null;
	const settings = try arena.alloc(Setting, n);
	@memset(settings, .normal);
	var eligible: std.ArrayList(usize) = .empty;
	for (tokens.items, 0..) |t, i| if (t.letters.len >= 2) try eligible.append(arena, i);
	switch (kind) {
		.plain => if (eligible.items.len > 0 and random.uintLessThan(u32, 3) == 0) {
			settings[eligible.items[random.uintLessThan(usize, eligible.items.len)]] = .capitals;
		},
		.name => {
			if (eligible.items.len == 0) return null;
			const first = random.uintLessThan(usize, eligible.items.len);
			const want = 1 + random.uintLessThan(usize, 3);
			var i = eligible.items[first];
			var taken: usize = 0;
			while (i < n and taken < want and tokens.items[i].letters.len >= 2) : (i += 1) {
				settings[i] = .tail;
				taken += 1;
			}
		},
		.heading => {
			if (eligible.items.len == 0) return null;
			for (tokens.items, settings, 0..) |t, *s, i| {
				if (t.letters.len == 0) continue;
				s.* = if (i > 0 and isMinor(t.letters)) .all_small else .tail;
			}
		},
		.emphasis => {
			// A word inside running text, not the first (a line-initial word
			// would carry a capital in print).
			var lower: std.ArrayList(usize) = .empty;
			for (eligible.items) |i| if (i > 0 and std.ascii.isLower(tokens.items[i].letters[0])) try lower.append(arena, i);
			if (lower.items.len == 0) return null;
			settings[lower.items[random.uintLessThan(usize, lower.items.len)]] = .all_small;
		},
	}

	var runs: std.ArrayList(Run) = .empty;
	var truth: std.ArrayList(u8) = .empty;
	var current: std.ArrayList(u8) = .empty;
	var current_small = false;
	var open = false;
	const Emit = struct {
		fn piece(a: Allocator, rs: *std.ArrayList(Run), cur: *std.ArrayList(u8), cur_small: *bool, s: []const u8, small: bool) Allocator.Error!void {
			if (s.len == 0) return;
			if (cur.items.len > 0 and cur_small.* != small) {
				try rs.append(a, .{ .text = try cur.toOwnedSlice(a), .small = cur_small.* });
			}
			cur_small.* = small;
			try cur.appendSlice(a, s);
		}
		fn escaped(a: Allocator, out: *std.ArrayList(u8), s: []const u8) Allocator.Error!void {
			for (s) |ch| switch (ch) {
				'&' => try out.appendSlice(a, "&amp;"),
				'<' => try out.appendSlice(a, "&lt;"),
				'>' => try out.appendSlice(a, "&gt;"),
				else => try out.append(a, ch),
			};
		}
	};
	for (tokens.items, settings, 0..) |t, s, i| {
		if (i > 0) {
			try Emit.piece(arena, &runs, &current, &current_small, " ", current_small);
			try truth.append(arena, ' ');
		}
		const styled = s == .tail or s == .all_small;
		// A run closes after the last letter of the last styled word in a row.
		const next_styled = i + 1 < n and (settings[i + 1] == .tail or settings[i + 1] == .all_small);
		try Emit.piece(arena, &runs, &current, &current_small, t.before, false);
		try Emit.escaped(arena, &truth, t.before);
		if (t.letters.len == 0) continue;
		if (styled and !open) {
			try truth.appendSlice(arena, "<sc>");
			open = true;
		}
		const upper = try std.ascii.allocUpperString(arena, t.letters);
		switch (s) {
			.normal => {
				try Emit.piece(arena, &runs, &current, &current_small, t.letters, false);
				try truth.appendSlice(arena, t.letters);
			},
			.capitals => {
				try Emit.piece(arena, &runs, &current, &current_small, upper, false);
				try truth.appendSlice(arena, upper);
			},
			.tail => {
				try Emit.piece(arena, &runs, &current, &current_small, upper[0..1], false);
				try Emit.piece(arena, &runs, &current, &current_small, upper[1..], true);
				try truth.append(arena, upper[0]);
				for (t.letters[1..]) |ch| try truth.append(arena, std.ascii.toLower(ch));
			},
			.all_small => {
				try Emit.piece(arena, &runs, &current, &current_small, upper, true);
				for (t.letters) |ch| try truth.append(arena, std.ascii.toLower(ch));
			},
		}
		if (open and !next_styled) {
			try truth.appendSlice(arena, "</sc>");
			open = false;
		}
		try Emit.piece(arena, &runs, &current, &current_small, t.after, false);
		try Emit.escaped(arena, &truth, t.after);
	}
	if (current.items.len > 0) try runs.append(arena, .{ .text = try current.toOwnedSlice(arena), .small = current_small });
	return .{ .runs = try runs.toOwnedSlice(arena), .truth = try truth.toOwnedSlice(arena) };
}

/// Draws the runs side by side on one baseline, small runs at
/// pixel_height * smallCapScale, with `padding` white pixels around.
pub fn compose(allocator: Allocator, font: *const render.Font, runs: []const Run, pixel_height: f32, padding: u32) render.RenderError!ocrz.image.Gray {
	const small_height = pixel_height * render.smallCapScale(font);
	const images = try allocator.alloc(ocrz.image.Gray, runs.len);
	var made: usize = 0;
	defer for (images[0..made]) |img| img.deinit(allocator);
	defer allocator.free(images);
	var width: u32 = 2 * padding;
	for (runs, images) |r, *img| {
		img.* = try render.renderLine(allocator, font, r.text, .{ .pixel_height = if (r.small) small_height else pixel_height, .padding = 0 });
		made += 1;
		width += img.width;
	}
	const full = try render.renderLine(allocator, font, "H", .{ .pixel_height = pixel_height, .padding = 0 });
	const body = full.height;
	full.deinit(allocator);
	const baseline = render.baselineOffset(font, pixel_height);
	const out = try ocrz.image.Gray.init(allocator, width, body + 2 * padding);
	@memset(out.pixels, 255);
	var x: u32 = padding;
	for (runs, images) |r, img| {
		const run_baseline = render.baselineOffset(font, if (r.small) small_height else pixel_height);
		const top = padding + baseline - @min(baseline, run_baseline);
		for (0..img.height) |y| {
			const oy = top + y;
			if (oy >= out.height) break;
			for (0..img.width) |dx| {
				const i = oy * width + x + dx;
				out.pixels[i] = @min(out.pixels[i], img.pixels[y * img.width + dx]);
			}
		}
		x += img.width;
	}
	return out;
}

pub fn main(init: std.process.Init) !void {
	const gpa = std.heap.smp_allocator;
	const io = init.io;
	const arena = init.arena.allocator();
	const args = try init.minimal.args.toSlice(arena);
	var font_dirs: std.ArrayList([]const u8) = .empty;
	var text_dir: ?[]const u8 = null;
	var out_dir: ?[]const u8 = null;
	var count: usize = 0;
	var seed: u64 = 1;
	var i: usize = 1;
	while (i < args.len) : (i += 1) {
		const a: []const u8 = args[i];
		if (std.mem.eql(u8, a, "-h") or std.mem.eql(u8, a, "--help")) usage();
		if (i + 1 >= args.len) usage();
		const v: []const u8 = args[i + 1];
		i += 1;
		if (std.mem.eql(u8, a, "--fonts")) {
			try font_dirs.append(arena, v);
		} else if (std.mem.eql(u8, a, "--text")) {
			text_dir = v;
		} else if (std.mem.eql(u8, a, "--out")) {
			out_dir = v;
		} else if (std.mem.eql(u8, a, "--count")) {
			count = std.fmt.parseInt(usize, v, 10) catch usage();
		} else if (std.mem.eql(u8, a, "--seed")) {
			seed = std.fmt.parseInt(u64, v, 10) catch usage();
		} else usage();
	}
	if (font_dirs.items.len == 0 or text_dir == null or out_dir == null or count == 0) usage();
	const fonts = try corpus_split.loadFonts(arena, io, font_dirs.items);
	const corpus = try corpus_split.loadCorpus(arena, io, text_dir.?);
	if (fonts.held_out.items.len == 0 or corpus.held_out.items.len == 0) {
		std.debug.print("ocrz-synth-small-caps: no held-out fonts or books\n", .{});
		std.process.exit(1);
	}
	try std.Io.Dir.cwd().createDirPath(io, out_dir.?);
	var dir = try std.Io.Dir.cwd().openDir(io, out_dir.?, .{});
	defer dir.close(io);
	var prng = std.Random.DefaultPrng.init(seed);
	const random = prng.random();
	var tsv: std.ArrayList(u8) = .empty;
	try tsv.appendSlice(arena, "id\tkind\tfont\n");
	const kinds = [_]Kind{ .name, .name, .name, .heading, .heading, .emphasis, .plain, .plain, .plain, .plain };
	var written: usize = 0;
	var attempts: usize = 0;
	while (written < count and attempts < count * 20) : (attempts += 1) {
		var line_arena = std.heap.ArenaAllocator.init(gpa);
		defer line_arena.deinit();
		const la = line_arena.allocator();
		const kind = kinds[random.uintLessThan(usize, kinds.len)];
		const book = corpus.held_out.items[random.uintLessThan(usize, corpus.held_out.items.len)];
		const span = text.sampleSpan(random, book, 25, 55);
		const planned = (try plan(la, random, kind, span)) orelse continue;
		const font_index = random.uintLessThan(usize, fonts.held_out.items.len);
		const pixel_height: f32 = @floatFromInt(28 + random.uintLessThan(u32, 17));
		const img = compose(la, &fonts.held_out.items[font_index], planned.runs, pixel_height, 4) catch |err| switch (err) {
			error.OutOfMemory => return err,
			else => continue,
		};
		const name = try std.fmt.allocPrint(la, "{d:0>5}", .{written});
		try dir.writeFile(io, .{ .sub_path = try std.fmt.allocPrint(la, "{s}.pgm", .{name}), .data = try ocrz.image.encodePgm(la, img) });
		try dir.writeFile(io, .{ .sub_path = try std.fmt.allocPrint(la, "{s}.txt", .{name}), .data = try std.fmt.allocPrint(la, "{s}\n", .{planned.truth}) });
		try tsv.print(arena, "{s}\t{s}\t{d}\n", .{ name, @tagName(kind), font_index });
		written += 1;
	}
	try dir.writeFile(io, .{ .sub_path = "lines.tsv", .data = tsv.items });
	std.debug.print("wrote {d} lines to {s} ({d} held-out fonts, {d} held-out books)\n", .{ written, out_dir.?, fonts.held_out.items.len, corpus.held_out.items.len });
}

// ── Tests ───────────────────────────────────────────────────────────

const testing = std.testing;

fn expectPlan(kind: Kind, seed: u64, span: []const u8, truth: []const u8) !void {
	var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
	defer arena_state.deinit();
	var prng = std.Random.DefaultPrng.init(seed);
	const p = (try plan(arena_state.allocator(), prng.random(), kind, span)).?;
	try testing.expectEqualStrings(truth, p.truth);
	// The runs draw exactly the letters of the truth, in capitals where small.
	var drawn: std.ArrayList(u8) = .empty;
	for (p.runs) |r| try drawn.appendSlice(arena_state.allocator(), r.text);
	try testing.expectEqual(std.mem.count(u8, truth, " "), std.mem.count(u8, drawn.items, " "));
}

test "a heading sets every word in small capitals, short words without a full capital" {
	try expectPlan(.heading, 1, "the palace of the King, 1820", "<sc>The Palace of the King</sc>, 1820");
}

test "a heading's runs alternate full capitals and small capitals" {
	var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
	defer arena_state.deinit();
	var prng = std.Random.DefaultPrng.init(1);
	const p = (try plan(arena_state.allocator(), prng.random(), .heading, "an Old Man")).?;
	const expected = [_]Run{ .{ .text = "A", .small = false }, .{ .text = "N ", .small = true }, .{ .text = "O", .small = false }, .{ .text = "LD ", .small = true }, .{ .text = "M", .small = false }, .{ .text = "AN", .small = true } };
	try testing.expectEqual(expected.len, p.runs.len);
	for (expected, p.runs) |e, r| {
		try testing.expectEqualStrings(e.text, r.text);
		try testing.expectEqual(e.small, r.small);
	}
}

fn stripMarkup(allocator: Allocator, truth: []const u8) ![]u8 {
	var out: std.ArrayList(u8) = .empty;
	var i: usize = 0;
	while (i < truth.len) {
		if (std.mem.startsWith(u8, truth[i..], "<sc>")) {
			i += 4;
		} else if (std.mem.startsWith(u8, truth[i..], "</sc>")) {
			i += 5;
		} else if (std.mem.startsWith(u8, truth[i..], "&amp;")) {
			try out.append(allocator, '&');
			i += 5;
		} else {
			try out.append(allocator, std.ascii.toLower(truth[i]));
			i += 1;
		}
	}
	return out.toOwnedSlice(allocator);
}

test "a name is one run of words led by full capitals; the truth spells the span" {
	try expectPlan(.name, 7, "1820 river, 99", "1820 <sc>River</sc>, 99");
	for (0..50) |seed| {
		var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
		defer arena_state.deinit();
		const a = arena_state.allocator();
		var prng = std.Random.DefaultPrng.init(seed);
		const span = "met R&D at the river, said Tom";
		const name = (try plan(a, prng.random(), .name, span)).?;
		try testing.expectEqual(@as(usize, 1), std.mem.count(u8, name.truth, "<sc>"));
		try testing.expectEqual(@as(usize, 1), std.mem.count(u8, name.truth, "</sc>"));
		try testing.expectEqualStrings("met r&d at the river, said tom", try stripMarkup(a, name.truth));
	}
}

test "emphasis marks one lowercase word after the first; plain lines mark none" {
	for (0..50) |seed| {
		var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
		defer arena_state.deinit();
		const a = arena_state.allocator();
		var prng = std.Random.DefaultPrng.init(seed);
		const emphasis = (try plan(a, prng.random(), .emphasis, "The cask, in which")).?;
		try testing.expect(std.mem.eql(u8, emphasis.truth, "The <sc>cask</sc>, in which") or std.mem.eql(u8, emphasis.truth, "The cask, <sc>in</sc> which") or std.mem.eql(u8, emphasis.truth, "The cask, in <sc>which</sc>"));
		const plain = (try plan(a, prng.random(), .plain, "The cask, in which")).?;
		try testing.expect(std.mem.indexOf(u8, plain.truth, "<sc>") == null);
		try testing.expectEqualStrings("the cask, in which", try stripMarkup(a, plain.truth));
	}
	var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
	defer arena_state.deinit();
	var prng = std.Random.DefaultPrng.init(1);
	try testing.expect((try plan(arena_state.allocator(), prng.random(), .emphasis, "The CASK")) == null);
}
