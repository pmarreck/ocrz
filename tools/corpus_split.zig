//! Developer-tool support (not shipped): load training fonts and books and split
//! each into training and held-out sets by a stable hash of the file name, so
//! the trainer and the evaluation exporter agree on what was never trained on.
const std = @import("std");
const ocrz = @import("ocrz");
const render = @import("render");
const text = @import("text");
const font_info = @import("font_info");
const Allocator = std.mem.Allocator;

/// Held-out membership by a stable hash of the file's base name (~1 in 8).
pub fn isHeldOut(name: []const u8) bool {
	return std.hash.Wyhash.hash(0x0c72, std.fs.path.basename(name)) % 8 == 0;
}

/// A font must cover basic Latin letters and digits to be useful for training.
/// Excludes decorative faces whose glyphs disagree with plain-text labels:
/// unicase and small-caps fonts (lowercase drawn as capitals) and drop-cap
/// initials. Matching is case-insensitive on the file name.
pub fn isUsableFontName(name: []const u8) bool {
	const base = std.fs.path.basename(name);
	for ([_][]const u8{ "SC-", "SC." }) |marker| {
		if (std.mem.indexOf(u8, base, marker) != null) return false;
	}
	var lower_buf: [256]u8 = undefined;
	const lower = std.ascii.lowerString(lower_buf[0..@min(base.len, lower_buf.len)], base[0..@min(base.len, lower_buf.len)]);
	for ([_][]const u8{ "unicase", "smallcaps", "initials", "-sc.", "-sc-" }) |marker| {
		if (std.mem.indexOf(u8, lower, marker) != null) return false;
	}
	return true;
}

/// Typographic family (name ID 16), else family (ID 1), with tabs and newlines as spaces.
fn familyName(arena: Allocator, bytes: []const u8) !?[]u8 {
	const face = try font_info.Face.init(bytes, 0);
	const n = (try font_info.name(arena, &face, .typographic_family)) orelse (try font_info.name(arena, &face, .family)) orelse return null;
	for (n) |*ch| if (ch.* < 0x20) {
		ch.* = ' ';
	};
	return n;
}

pub fn coversBasicLatin(font: *const render.Font) bool {
	for ("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.,;:'\"!?()-") |c| {
		if (!font.hasGlyph(c)) return false;
	}
	return true;
}

pub const FontSet = struct {
	bytes: std.ArrayList([]u8) = .empty,
	train: std.ArrayList(render.Font) = .empty,
	held_out: std.ArrayList(render.Font) = .empty,
	train_names: std.ArrayList([]const u8) = .empty,
	/// One record per distinct face loaded, written next to each saved model.
	provenance: std.ArrayList(Provenance) = .empty,
	/// sha256 hex ++ face index of every face loaded, for de-duplication.
	seen: std.StringHashMapUnmanaged(void) = .empty,
};

/// What a model sampled from: the face's file hash, face index, category,
/// family, split and how many copies (sampling weight) it had in training.
pub const Provenance = struct {
	sha256: []const u8,
	face: u32,
	category: []const u8,
	family: []const u8,
	held_out: bool,
	copies: u32,
	name: []const u8,
};

/// Sampling weight per font category, as copies of each font in the training
/// list (uniform draws over the list then favor heavier categories).
pub const Weights = struct {
	names: [16][]const u8 = undefined,
	values: [16]u32 = undefined,
	len: usize = 0,

	pub fn get(self: *const Weights, category: []const u8) u32 {
		var i = self.len;
		while (i > 0) {
			i -= 1;
			if (std.mem.eql(u8, self.names[i], category)) return self.values[i];
		}
		return 1;
	}
};

/// `CATEGORY=N` with N >= 1; a later setting for the same category wins.
pub fn parseWeight(weights: *Weights, assignment: []const u8) error{BadWeight}!void {
	const eq = std.mem.indexOfScalar(u8, assignment, '=') orelse return error.BadWeight;
	const value = std.fmt.parseInt(u32, assignment[eq + 1 ..], 10) catch return error.BadWeight;
	if (eq == 0 or value == 0 or weights.len == weights.names.len) return error.BadWeight;
	weights.names[weights.len] = assignment[0..eq];
	weights.values[weights.len] = value;
	weights.len += 1;
}

/// Text rendered once per loaded font, so a font that cannot draw plain
/// Latin is rejected at load time rather than failing every sample.
const probe_text = "Hamburgefonstiv 0123456789 ÆØÅ éèçñ";

/// Validate one font-list face and add it: the file must hash to the listed
/// sha256, its table directory must lie inside the file (stb_truetype does not
/// check), stb must parse it, it must cover basic Latin and render the probe
/// text with ink. Returns "" when added, else the rejection reason. A face is
/// added `copies` times to the training list, once to the held-out list.
pub fn addListFont(arena: Allocator, set: *FontSet, bytes: []const u8, entry: font_info.ListEntry, copies: u32) Allocator.Error![]const u8 {
	const sha = font_info.sha256Hex(bytes);
	if (!std.ascii.eqlIgnoreCase(&sha, entry.sha256)) return "sha256-mismatch";
	const key = try std.fmt.allocPrint(arena, "{s}{d}", .{ sha, entry.face });
	if (set.seen.contains(key)) return "duplicate";
	const face = font_info.Face.init(bytes, entry.face) catch |err| return @errorName(err);
	if (!face.renderable()) return "not-renderable";
	const font = render.Font.initFace(bytes, entry.face) catch return "stb-init";
	if (!coversBasicLatin(&font)) return "no-basic-latin";
	const img = render.renderLine(arena, &font, probe_text, .{ .pixel_height = 32 }) catch |err| switch (err) {
		error.OutOfMemory => return error.OutOfMemory,
		error.MissingGlyph => blk: {
			// Accents are optional; the ASCII part must render.
			break :blk render.renderLine(arena, &font, probe_text[0..26], .{ .pixel_height = 32 }) catch |e| switch (e) {
				error.OutOfMemory => return error.OutOfMemory,
				else => return @errorName(e),
			};
		},
		else => return @errorName(err),
	};
	defer img.deinit(arena);
	if (std.mem.min(u8, img.pixels) == 255) return "no-ink";
	try set.seen.put(arena, key, {});
	const name = std.fs.path.basename(entry.path);
	const held_out = isHeldOut(name);
	if (held_out) {
		try set.held_out.append(arena, font);
	} else {
		for (0..copies) |_| try set.train.append(arena, font);
		try set.train_names.append(arena, try arena.dupe(u8, name));
	}
	try set.provenance.append(arena, .{ .sha256 = try arena.dupe(u8, &sha), .face = entry.face, .category = try arena.dupe(u8, entry.category), .family = try arena.dupe(u8, entry.family), .held_out = held_out, .copies = if (held_out) 1 else copies, .name = try arena.dupe(u8, name) });
	return "";
}

/// Read each font list (tools/select-fonts output) and add its faces to `set`,
/// after any --fonts directories. Files are read once even when several faces
/// of a collection are listed. Rejections are reported on stderr and counted.
pub fn loadFontLists(arena: Allocator, io: std.Io, set: *FontSet, lists: []const []const u8, weights: Weights) !struct { added: usize, rejected: usize } {
	var added: usize = 0;
	var rejected: usize = 0;
	var files = std.StringHashMap([]u8).init(arena);
	for (lists) |list_path| {
		const list = try std.Io.Dir.cwd().readFileAlloc(io, list_path, arena, .limited(64 << 20));
		const entries = try font_info.parseFontList(arena, list);
		for (entries) |entry| {
			const bytes = files.get(entry.path) orelse blk: {
				const b = std.Io.Dir.cwd().readFileAlloc(io, entry.path, arena, .limited(512 << 20)) catch |err| {
					std.debug.print("font rejected: {s} face {d}: read {s}\n", .{ entry.path, entry.face, @errorName(err) });
					rejected += 1;
					continue;
				};
				try files.put(entry.path, b);
				try set.bytes.append(arena, b);
				break :blk b;
			};
			const reason = try addListFont(arena, set, bytes, entry, weights.get(entry.category));
			if (reason.len == 0) {
				added += 1;
			} else if (std.mem.eql(u8, reason, "duplicate")) {
				continue;
			} else {
				std.debug.print("font rejected: {s} face {d}: {s}\n", .{ entry.path, entry.face, reason });
				rejected += 1;
			}
		}
	}
	return .{ .added = added, .rejected = rejected };
}

/// The provenance table: one row per distinct face the trainer loaded.
pub fn writeProvenance(w: *std.Io.Writer, set: *const FontSet) !void {
	try w.writeAll("sha256\tface\tsplit\tcategory\tcopies\tfamily\tfile\n");
	for (set.provenance.items) |p| {
		try w.print("{s}\t{d}\t{s}\t{s}\t{d}\t{s}\t{s}\n", .{ p.sha256, p.face, if (p.held_out) "held-out" else "train", p.category, p.copies, p.family, p.name });
	}
}

pub fn loadFonts(arena: Allocator, io: std.Io, dirs: []const []const u8) !FontSet {
	var set: FontSet = .{};
	var seen = std.StringHashMap(void).init(arena);
	for (dirs) |dir_path| {
		var dir = try std.Io.Dir.cwd().openDir(io, dir_path, .{ .iterate = true });
		defer dir.close(io);
		var walker = try dir.walk(arena);
		defer walker.deinit();
		while (try walker.next(io)) |entry| {
			if (entry.kind != .file and entry.kind != .sym_link) continue;
			const lower = try std.ascii.allocLowerString(arena, entry.basename);
			if (!std.mem.endsWith(u8, lower, ".ttf") and !std.mem.endsWith(u8, lower, ".otf")) continue;
			if (!isUsableFontName(entry.basename)) continue;
			if (seen.contains(lower)) continue;
			try seen.put(lower, {});
			const bytes = entry.dir.readFileAlloc(io, entry.basename, arena, .limited(64 << 20)) catch continue;
			const font = render.Font.init(bytes) catch continue;
			if (!coversBasicLatin(&font)) continue;
			try set.bytes.append(arena, bytes);
			const held_out = isHeldOut(entry.basename);
			if (held_out) {
				try set.held_out.append(arena, font);
			} else {
				try set.train.append(arena, font);
				try set.train_names.append(arena, try arena.dupe(u8, entry.basename));
			}
			const sha = font_info.sha256Hex(bytes);
			try set.seen.put(arena, try std.fmt.allocPrint(arena, "{s}0", .{sha}), {});
			const family = familyName(arena, bytes) catch null;
			try set.provenance.append(arena, .{ .sha256 = try arena.dupe(u8, &sha), .face = 0, .category = "dir", .family = family orelse "", .held_out = held_out, .copies = 1, .name = try arena.dupe(u8, entry.basename) });
		}
	}
	// Font structs point into `bytes`, which live in the arena for the whole run.
	return set;
}

pub const Corpus = struct {
	train: std.ArrayList([]const u8) = .empty,
	held_out: std.ArrayList([]const u8) = .empty,
};

pub fn loadCorpus(arena: Allocator, io: std.Io, dir_path: []const u8) !Corpus {
	var corpus: Corpus = .{};
	var dir = try std.Io.Dir.cwd().openDir(io, dir_path, .{ .iterate = true });
	defer dir.close(io);
	var it = dir.iterate();
	while (try it.next(io)) |entry| {
		if (!std.mem.endsWith(u8, entry.name, ".txt")) continue;
		const raw = try dir.readFileAlloc(io, entry.name, arena, .limited(64 << 20));
		const body = try text.normalizeWhitespace(arena, text.stripGutenberg(raw));
		if (isHeldOut(entry.name)) try corpus.held_out.append(arena, body) else try corpus.train.append(arena, body);
	}
	return corpus;
}


test "font list entries: checked, split, weighted and recorded; bad fonts rejected with a reason" {
	var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
	defer arena_state.deinit();
	const arena = arena_state.allocator();
	const serif = @embedFile("test_font_serif");
	const sha = font_info.sha256Hex(serif);
	var set: FontSet = .{};
	const good: font_info.ListEntry = .{ .sha256 = &sha, .face = 0, .category = "text", .family = "Liberation Serif", .path = "/fonts/LiberationSerif-Regular.ttf" };
	try std.testing.expectEqualStrings("", try addListFont(arena, &set, serif, good, 3));
	// LiberationSerif-Regular.ttf is a training font by name hash: three copies for weight 3.
	try std.testing.expect(!isHeldOut(good.path));
	try std.testing.expectEqual(@as(usize, 3), set.train.items.len);
	try std.testing.expectEqual(@as(usize, 1), set.provenance.items.len);
	const p = set.provenance.items[0];
	try std.testing.expectEqualStrings(&sha, p.sha256);
	try std.testing.expectEqualStrings("text", p.category);
	try std.testing.expectEqual(@as(u32, 3), p.copies);
	try std.testing.expect(!p.held_out);
	// The same face again (another path, same bytes) is a duplicate.
	var again = good;
	again.path = "/elsewhere/Copy.ttf";
	try std.testing.expectEqualStrings("duplicate", try addListFont(arena, &set, serif, again, 1));
	var wrong = good;
	wrong.sha256 = "0" ** 64;
	try std.testing.expectEqualStrings("sha256-mismatch", try addListFont(arena, &set, serif, wrong, 1));
	const truncated = serif[0..4096];
	const truncated_sha = font_info.sha256Hex(truncated);
	var bad = good;
	bad.sha256 = &truncated_sha;
	try std.testing.expectEqualStrings("BadTable", try addListFont(arena, &set, truncated, bad, 1));
	var no_face = good;
	no_face.face = 2;
	try std.testing.expectEqualStrings("FaceOutOfRange", try addListFont(arena, &set, serif, no_face, 1));
	try std.testing.expectEqual(@as(usize, 3), set.train.items.len);
	try std.testing.expectEqual(@as(usize, 1), set.provenance.items.len);
}

test "font weights: CATEGORY=N copies, later settings win" {
	var weights: Weights = .{};
	try parseWeight(&weights, "handwriting=1");
	try parseWeight(&weights, "text=4");
	try parseWeight(&weights, "text=3");
	try std.testing.expectEqual(@as(u32, 3), weights.get("text"));
	try std.testing.expectEqual(@as(u32, 1), weights.get("handwriting"));
	try std.testing.expectEqual(@as(u32, 1), weights.get("display")); // default
	try std.testing.expectError(error.BadWeight, parseWeight(&weights, "text"));
	try std.testing.expectError(error.BadWeight, parseWeight(&weights, "text=x"));
	try std.testing.expectError(error.BadWeight, parseWeight(&weights, "text=0"));
}

test "font-name filter classifies decorative faces over a set of real file names" {
	const usable = [_][]const u8{ "LiberationSerif-Regular.ttf", "EBGaramond12-Italic.otf", "CormorantGaramond-Bold.ttf", "SourceSans3-Regular.otf", "IBMPlexMono-Light.otf", "Scheherazade.ttf", "Ascender.ttf", "OldStandard-Regular.otf" };
	const decorative = [_][]const u8{ "CormorantUnicase-Medium.ttf", "AlegreyaSC-Regular.otf", "AlegreyaSansSC-Bold.otf", "EBGaramond12-AllSC.otf", "EBGaramond-InitialsF1.otf", "CormorantSC-Light.ttf", "LibreCaslonSmallCaps.ttf", "Foo-sc.ttf" };
	for (usable) |n| std.testing.expect(isUsableFontName(n)) catch |e| {
		std.debug.print("wrongly excluded: {s}\n", .{n});
		return e;
	};
	for (decorative) |n| std.testing.expect(!isUsableFontName(n)) catch |e| {
		std.debug.print("wrongly kept: {s}\n", .{n});
		return e;
	};
}
