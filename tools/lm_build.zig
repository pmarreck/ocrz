//! Developer tool (not shipped): build a compact LM file (src/lm_file.zig) for
//! `ocrz read-line/read-page --lm` from plain UTF-8 text files.
//! Usage: ocrz-lm-build --out FILE [--order N] [--min-count N] [--value-bits N]
//!                      [--lexicon-bits N] TEXT...
//! Trains as ocrz-lm-eval does on corpus books: typographic quotes applied
//! (src/synth/text.zig smartQuotes), runs of characters in the recognizer's
//! alphabet, an unknown character (or line break) restarting the context; the
//! lexicon holds every letter run. Defaults: 7-gram, min count 1, exact
//! values, 16 lexicon bits. "-" or @stdin reads one text from stdin.
const std = @import("std");
const ocrz = @import("ocrz");
const text = @import("text");
const lm = @import("lm");
const letters = @import("letters");
const lm_file = ocrz.lm_file;

fn usage() noreturn {
	std.debug.print("usage: ocrz-lm-build --out FILE [--order N] [--min-count N] [--value-bits N] [--lexicon-bits N] TEXT...\n" ++
		"  builds a language model file for ocrz --lm from UTF-8 text files (\"-\" or @stdin: stdin)\n", .{});
	std.process.exit(2);
}

fn fail(what: []const u8, err: anyerror) noreturn {
	std.debug.print("ocrz-lm-build: {s}: {s}\n", .{ what, @errorName(err) });
	std.process.exit(1);
}

fn readInput(io: std.Io, gpa: std.mem.Allocator, path: []const u8) ![]u8 {
	if (std.mem.eql(u8, path, "-") or std.mem.eql(u8, path, "@stdin")) {
		var buf: [4096]u8 = undefined;
		var r = std.Io.File.stdin().reader(io, &buf);
		return r.interface.allocRemaining(gpa, .unlimited);
	}
	return std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .unlimited);
}

/// Adds one text's runs of known characters to the counts and the lexicon.
fn train(gpa: std.mem.Allocator, counts: *lm_file.Counts, lexicon: *lm.Lexicon, book: []const u8) !void {
	var run: std.ArrayList(u32) = .empty;
	defer run.deinit(gpa);
	var it = (try std.unicode.Utf8View.init(book)).iterator();
	while (true) {
		const cp = it.nextCodepoint();
		if (cp) |c| if (ocrz.charset.classOf(c)) |class| {
			try run.append(gpa, class);
			continue;
		};
		try counts.train(gpa, run.items);
		try lexicon.addText(gpa, run.items);
		run.clearRetainingCapacity();
		if (cp == null) break;
	}
}

pub fn main(init: std.process.Init) !void {
	const gpa = std.heap.smp_allocator;
	const io = init.io;
	const arena = init.arena.allocator();
	const args = try init.minimal.args.toSlice(arena);
	var out_path: ?[]const u8 = null;
	var order: usize = 7;
	var min_count: u32 = 1;
	var value_bits: u8 = 0;
	var lexicon_bits: u8 = 16;
	var inputs: std.ArrayList([]const u8) = .empty;
	var i: usize = 1;
	var rest = false;
	while (i < args.len) : (i += 1) {
		const a: []const u8 = args[i];
		if (rest or a.len == 0 or a[0] != '-' or std.mem.eql(u8, a, "-")) {
			try inputs.append(arena, a);
			continue;
		}
		if (std.mem.eql(u8, a, "--")) {
			rest = true;
			continue;
		}
		if (i + 1 >= args.len) usage();
		i += 1;
		const v: []const u8 = args[i];
		if (std.mem.eql(u8, a, "--out")) {
			out_path = v;
		} else if (std.mem.eql(u8, a, "--order")) {
			order = std.fmt.parseInt(usize, v, 10) catch usage();
		} else if (std.mem.eql(u8, a, "--min-count")) {
			min_count = std.fmt.parseInt(u32, v, 10) catch usage();
		} else if (std.mem.eql(u8, a, "--value-bits")) {
			value_bits = std.fmt.parseInt(u8, v, 10) catch usage();
		} else if (std.mem.eql(u8, a, "--lexicon-bits")) {
			lexicon_bits = std.fmt.parseInt(u8, v, 10) catch usage();
		} else usage();
	}
	if (out_path == null or inputs.items.len == 0) usage();
	if (order < 1 or order > lm_file.max_order or value_bits > 16 or lexicon_bits < 1 or lexicon_bits > 57) usage();

	const tables = try letters.letterTables(arena);
	var counts = lm_file.Counts.init(order, ocrz.charset.class_count);
	defer counts.deinit(gpa);
	var lexicon = lm.Lexicon.init(tables.letter, tables.fold);
	defer lexicon.deinit(gpa);
	for (inputs.items) |path| {
		const book = readInput(io, gpa, path) catch |e| fail(path, e);
		defer gpa.free(book);
		const curly = try text.smartQuotes(gpa, book);
		defer gpa.free(curly);
		train(gpa, &counts, &lexicon, curly) catch |e| fail(path, e);
	}
	if (min_count > 1) try counts.prune(gpa, min_count);
	const hashes = try arena.alloc(u64, lexicon.words.count());
	var it = lexicon.words.keyIterator();
	var h: usize = 0;
	while (it.next()) |key| : (h += 1) hashes[h] = key.*;
	const bytes = try lm_file.build(gpa, &counts, hashes, tables.letter, tables.fold, .{ .value_bits = value_bits, .remainder_bits = lexicon_bits });
	defer gpa.free(bytes);
	const model = try lm_file.Model.load(bytes);
	std.Io.Dir.cwd().writeFile(io, .{ .sub_path = out_path.?, .data = bytes }) catch |e| fail(out_path.?, e);
	std.debug.print("wrote {s}: {d} bytes, {d}-gram, {d} n-grams, {d} words, value bits {d}, lexicon bits {d}\n", .{ out_path.?, bytes.len, order, model.entries(), hashes.len, value_bits, lexicon_bits });
}
