//! Developer tool (not shipped): render one degraded synthetic line to PGM for
//! visual inspection.
//! Usage: ocrz-synth-sample FONT OUT.pgm SEED default|everything|none TEXT [VERSO_TEXT]
//! The product CLI is cli/main.c, which uses only the C ABI; this internal tool
//! imports the training-data modules directly.
const std = @import("std");
const render = @import("render");
const policy = @import("policy");
const image = @import("ocrz").image;

pub fn main(init: std.process.Init) !void {
	const gpa = init.gpa;
	const io = init.io;
	const args = try init.minimal.args.toSlice(init.arena.allocator());
	if (args.len != 6 and args.len != 7) {
		std.debug.print("usage: ocrz-synth-sample FONT OUT.pgm SEED default|everything|none TEXT [VERSO_TEXT]\n", .{});
		std.process.exit(2);
	}
	const font_bytes = try std.Io.Dir.cwd().readFileAlloc(io, args[1], gpa, .limited(64 << 20));
	defer gpa.free(font_bytes);
	const seed = try std.fmt.parseInt(u64, args[3], 10);
	const profile: policy.Profile = if (std.mem.eql(u8, args[4], "everything"))
		.everything
	else if (std.mem.eql(u8, args[4], "none"))
		.none
	else
		.{};
	var prng = std.Random.DefaultPrng.init(seed);

	const font = try render.Font.init(font_bytes);
	const style: render.LineStyle = .{ .pixel_height = 48, .padding = 28 };
	const line = try render.renderLine(gpa, &font, args[5], style);
	defer line.deinit(gpa);
	var verso: ?image.Gray = null;
	defer if (verso) |v| v.deinit(gpa);
	if (args.len == 7) {
		const back = try render.renderLine(gpa, &font, args[6], style);
		// Show-through needs the same size; pad or crop the verso to the recto.
		const fitted = try image.Gray.init(gpa, line.width, line.height);
		@memset(fitted.pixels, 255);
		for (0..@min(back.height, line.height)) |y| for (0..@min(back.width, line.width)) |x| {
			fitted.pixels[y * line.width + x] = back.pixels[y * back.width + x];
		};
		back.deinit(gpa);
		verso = fitted;
	}
	try policy.degradeLine(gpa, line, verso, prng.random(), profile);

	const encoded = try image.encodePgm(gpa, line);
	defer gpa.free(encoded);
	try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = args[2], .data = encoded });
}
