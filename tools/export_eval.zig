//! Developer tool (not shipped): write a fixed evaluation set of held-out
//! synthetic lines, NNNNN.pgm (degraded, at rendered resolution) plus
//! NNNNN.txt (truth), for comparing recognizers on identical images.
//! Usage: ocrz-export-eval --fonts DIR [--fonts DIR ...] --corpus DIR --out DIR
//!                         --count N [--profile default|none|everything] [--seed N]
//!                         [--split held-out|train] [--polarity P] [--set NAME=VALUE ...]
//! --split train draws from the training fonts and books, as ocrz-train does,
//! and writes NNNNN.font (the font's file name) for reviewing training data;
//! --polarity is sample.Options.polarity; --set NAME=VALUE sets any
//! sample.Options field, as ocrz-train's --set does (applied after --polarity).
const std = @import("std");
const ocrz = @import("ocrz");
const sample = @import("sample");
const policy = @import("policy");
const corpus_split = @import("corpus_split");
const overrides = @import("overrides");

fn usage() noreturn {
	std.debug.print("usage: ocrz-export-eval --fonts DIR [--fonts DIR ...] --corpus DIR --out DIR --count N [--profile default|none|everything] [--seed N] [--split held-out|train] [--polarity P] [--set NAME=VALUE ...]\n", .{});
	std.process.exit(2);
}

pub fn main(init: std.process.Init) !void {
	const gpa = init.gpa;
	const io = init.io;
	const arena = init.arena.allocator();
	const args = try init.minimal.args.toSlice(arena);
	var font_dirs: std.ArrayList([]const u8) = .empty;
	var corpus_dir: ?[]const u8 = null;
	var out_dir: ?[]const u8 = null;
	var count: usize = 0;
	var seed: u64 = 0x5eed;
	var profile: policy.Profile = .{};
	var train_split = false;
	var polarity: f32 = 0;
	var sets: std.ArrayList([]const u8) = .empty;
	var i: usize = 1;
	while (i + 1 < args.len) : (i += 2) {
		const flag = args[i];
		const value = args[i + 1];
		if (std.mem.eql(u8, flag, "--fonts")) try font_dirs.append(arena, value)
		else if (std.mem.eql(u8, flag, "--corpus")) corpus_dir = value
		else if (std.mem.eql(u8, flag, "--out")) out_dir = value
		else if (std.mem.eql(u8, flag, "--count")) count = try std.fmt.parseInt(usize, value, 10)
		else if (std.mem.eql(u8, flag, "--seed")) seed = try std.fmt.parseInt(u64, value, 10)
		else if (std.mem.eql(u8, flag, "--polarity")) polarity = try std.fmt.parseFloat(f32, value)
		else if (std.mem.eql(u8, flag, "--set")) try sets.append(arena, value)
		else if (std.mem.eql(u8, flag, "--split")) {
			if (std.mem.eql(u8, value, "train")) train_split = true else if (std.mem.eql(u8, value, "held-out")) train_split = false else usage();
		}
		else if (std.mem.eql(u8, flag, "--profile")) {
			profile = if (std.mem.eql(u8, value, "none")) .none else if (std.mem.eql(u8, value, "everything")) .everything else .{};
		} else usage();
	}
	if (i != args.len or font_dirs.items.len == 0 or corpus_dir == null or out_dir == null or count == 0) usage();
	var options: sample.Options = .{ .profile = profile, .keep_degraded = true, .polarity = polarity };
	for (sets.items) |assignment| overrides.apply(sample.Options, &options, assignment) catch usage();

	const fonts = try corpus_split.loadFonts(arena, io, font_dirs.items);
	const corpus = try corpus_split.loadCorpus(arena, io, corpus_dir.?);
	if (!train_split and fonts.held_out.items.len == 0) return error.NoHeldOutFonts;
	if (train_split and fonts.train.items.len == 0) return error.NoTrainingFonts;
	const source: sample.Source = if (train_split) .{
		.fonts = fonts.train.items,
		.books = corpus.train.items,
	} else .{
		.fonts = fonts.held_out.items,
		.books = if (corpus.held_out.items.len > 0) corpus.held_out.items else corpus.train.items,
	};
	const cwd = std.Io.Dir.cwd();
	try cwd.createDirPath(io, out_dir.?);
	var dir = try cwd.openDir(io, out_dir.?, .{});
	defer dir.close(io);
	for (0..count) |index| {
		var prng = std.Random.DefaultPrng.init(seed +% index *% 0x9e3779b97f4a7c15);
		const s = try sample.make(gpa, prng.random(), source, options);
		defer s.deinit(gpa);
		const pgm = try ocrz.image.encodePgm(gpa, s.degraded.?);
		defer gpa.free(pgm);
		var name_buf: [32]u8 = undefined;
		try dir.writeFile(io, .{ .sub_path = try std.fmt.bufPrint(&name_buf, "{d:0>5}.pgm", .{index}), .data = pgm });
		try dir.writeFile(io, .{ .sub_path = try std.fmt.bufPrint(&name_buf, "{d:0>5}.txt", .{index}), .data = s.text });
		if (train_split) try dir.writeFile(io, .{ .sub_path = try std.fmt.bufPrint(&name_buf, "{d:0>5}.font", .{index}), .data = fonts.train_names.items[s.font_index] });
	}
	std.debug.print("wrote {d} lines to {s}\n", .{ count, out_dir.? });
}
