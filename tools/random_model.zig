//! Developer tool (not shipped): write a deterministic, randomly initialized
//! default model, used by CLI contract tests. Usage: ocrz-random-model OUT SEED
//! A large output bias on one letter makes it read every line confidently (as
//! a run of that letter), so page reading keeps the lines tests count.
const std = @import("std");
const ocrz = @import("ocrz");

/// Output bias that makes one class win every frame with probability near 1.
const confident_bias = 30;

pub fn main(init: std.process.Init) !void {
	const gpa = init.gpa;
	const args = try init.minimal.args.toSlice(init.arena.allocator());
	if (args.len != 3) {
		std.debug.print("usage: ocrz-random-model OUT SEED\n", .{});
		std.process.exit(2);
	}
	const arch = &ocrz.recognize.default_architecture;
	const params = try gpa.alloc(f32, ocrz.model.parameterCount(arch));
	defer gpa.free(params);
	var prng = std.Random.DefaultPrng.init(try std.fmt.parseInt(u64, args[2], 10));
	ocrz.model.initParameters(f32, arch, prng.random(), params);
	params[params.len - ocrz.charset.class_count + ocrz.charset.classOf('x').?] += confident_bias;
	const bytes = try ocrz.weights.encode(gpa, .{ .architecture = ocrz.recognize.default_architecture_id, .classes = ocrz.charset.class_count, .steps = 0 }, params);
	defer gpa.free(bytes);
	try std.Io.Dir.cwd().writeFile(init.io, .{ .sub_path = args[1], .data = bytes });
}
