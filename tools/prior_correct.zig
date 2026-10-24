//! Developer tool (not shipped): bake a label-prior correction (tools/prior.zig)
//! into a model's output bias.
//! Usage: ocrz-prior-correct --corpus DIR --model IN --out OUT --alpha A [--samples N] [--seed N]
//! Real-text label counts come from the corpus's training books (typographic
//! quotes applied, as print has them); training counts from N generated
//! training-line texts with the default sample options.
const std = @import("std");
const ocrz = @import("ocrz");
const sample = @import("sample");
const text = @import("text");
const corpus_split = @import("corpus_split");
const prior = @import("prior");

fn usage() noreturn {
	std.debug.print("usage: ocrz-prior-correct --corpus DIR --model IN --out OUT --alpha A [--samples N] [--seed N]\n", .{});
	std.process.exit(2);
}

fn countCodepoints(counts: []u64, utf8: []const u8) void {
	var it = (std.unicode.Utf8View.init(utf8) catch return).iterator();
	while (it.nextCodepoint()) |cp| {
		if (ocrz.charset.classOf(cp)) |class| counts[class] += 1;
	}
}

pub fn main(init: std.process.Init) !void {
	const gpa = std.heap.smp_allocator;
	const io = init.io;
	const arena = init.arena.allocator();
	const args = try init.minimal.args.toSlice(arena);
	var corpus_dir: ?[]const u8 = null;
	var model_in: ?[]const u8 = null;
	var model_out: ?[]const u8 = null;
	var alpha: ?f32 = null;
	var samples: usize = 100_000;
	var seed: u64 = 1;
	var i: usize = 1;
	while (i + 1 < args.len) : (i += 2) {
		const flag = args[i];
		const value = args[i + 1];
		if (std.mem.eql(u8, flag, "--corpus")) corpus_dir = value else if (std.mem.eql(u8, flag, "--model")) model_in = value else if (std.mem.eql(u8, flag, "--out")) model_out = value else if (std.mem.eql(u8, flag, "--alpha")) alpha = try std.fmt.parseFloat(f32, value) else if (std.mem.eql(u8, flag, "--samples")) samples = try std.fmt.parseInt(usize, value, 10) else if (std.mem.eql(u8, flag, "--seed")) seed = try std.fmt.parseInt(u64, value, 10) else usage();
	}
	if (i != args.len or corpus_dir == null or model_in == null or model_out == null or alpha == null) usage();

	const classes = ocrz.charset.class_count;
	const corpus = try corpus_split.loadCorpus(arena, io, corpus_dir.?);
	const real = try arena.alloc(u64, classes);
	@memset(real, 0);
	for (corpus.train.items) |book| {
		const curly = try text.smartQuotes(gpa, book);
		defer gpa.free(curly);
		countCodepoints(real, curly);
	}
	const train = try arena.alloc(u64, classes);
	@memset(train, 0);
	var prng = std.Random.DefaultPrng.init(seed);
	const source: sample.Source = .{ .fonts = &.{}, .books = corpus.train.items };
	for (0..samples) |_| {
		const line = try sample.chooseText(gpa, prng.random(), source, .{}, false);
		defer gpa.free(line);
		countCodepoints(train, line);
	}

	const bytes = try std.Io.Dir.cwd().readFileAlloc(io, model_in.?, gpa, .limited(1 << 30));
	defer gpa.free(bytes);
	const model = try ocrz.weights.decode(gpa, bytes);
	defer model.deinit(gpa);
	if (model.meta.classes != classes) return error.IncompatibleModel;
	const delta = try prior.corrections(gpa, train, real, alpha.?);
	defer gpa.free(delta);
	const params = try gpa.dupe(f32, model.params);
	defer gpa.free(params);
	// The final convolution's bias is the last `classes` parameters.
	for (params[params.len - classes ..], delta) |*b, d| b.* += d;
	const out = try ocrz.weights.encode(gpa, model.meta, params);
	defer gpa.free(out);
	try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = model_out.?, .data = out });
	var lowest: usize = 1;
	for (delta, 0..) |d, c| if (d < delta[lowest]) {
		lowest = c;
	};
	std.debug.print("alpha {d}: corrected {d} classes; most penalized class {d} ({d:.2})\n", .{ alpha.?, classes - 1, lowest, delta[lowest] });
}
