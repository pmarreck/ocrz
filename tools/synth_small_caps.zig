//! Developer tool (not shipped): text lines with small capitals at known
//! places, for measuring small-caps detection (src/small_caps.zig) away from
//! the NOD pages it was tuned on. Each line is one of four kinds:
//!   name      1-3 words set as a full capital then small capitals ("Charles Booth")
//!   heading   the whole line in small capitals, short words without a full capital
//!   emphasis  one word in running text all in small capitals ("The CASK, in")
//!   plain     no small capitals; sometimes one word in full capitals
//! The plan and composition live in src/synth/small_caps_lines.zig.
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
const small_caps_lines = @import("small_caps_lines");
const Kind = small_caps_lines.Kind;
const plan = small_caps_lines.plan;
const compose = small_caps_lines.compose;

fn usage() noreturn {
	std.debug.print("usage: ocrz-synth-small-caps --fonts DIR [--fonts DIR ...] --text DIR --out DIR --count N [--seed N]\n", .{});
	std.process.exit(2);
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

