//! Developer-tool support (not shipped): load training fonts and books and split
//! each into training and held-out sets by a stable hash of the file name, so
//! the trainer and the evaluation exporter agree on what was never trained on.
const std = @import("std");
const ocrz = @import("ocrz");
const render = @import("render");
const text = @import("text");
const Allocator = std.mem.Allocator;

/// Held-out membership by a stable hash of the file's base name (~1 in 8).
pub fn isHeldOut(name: []const u8) bool {
	return std.hash.Wyhash.hash(0x0c72, std.fs.path.basename(name)) % 8 == 0;
}

/// A font must cover basic Latin letters and digits to be useful for training.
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
};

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
			if (seen.contains(lower)) continue;
			try seen.put(lower, {});
			const bytes = entry.dir.readFileAlloc(io, entry.basename, arena, .limited(64 << 20)) catch continue;
			const font = render.Font.init(bytes) catch continue;
			if (!coversBasicLatin(&font)) continue;
			try set.bytes.append(arena, bytes);
			if (isHeldOut(entry.basename)) {
				try set.held_out.append(arena, font);
			} else {
				try set.train.append(arena, font);
				try set.train_names.append(arena, try arena.dupe(u8, entry.basename));
			}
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

