//! Developer tool (not shipped): render one degraded synthetic line to PGM for
//! visual inspection. Usage: ocrz-synth-sample FONT OUT.pgm SEED TEXT
//! The product CLI is cli/main.c, which uses only the C ABI; this internal tool
//! imports the training-data modules directly.
const std = @import("std");
const render = @import("render");
const degrade = @import("degrade");
const image = @import("image");

pub fn main(init: std.process.Init) !void {
	const gpa = init.gpa;
	const io = init.io;
	const args = try init.minimal.args.toSlice(init.arena.allocator());
	if (args.len != 5) {
		std.debug.print("usage: ocrz-synth-sample FONT OUT.pgm SEED TEXT\n", .{});
		std.process.exit(2);
	}
	const font_bytes = try std.Io.Dir.cwd().readFileAlloc(io, args[1], gpa, .limited(64 << 20));
	defer gpa.free(font_bytes);
	const seed = try std.fmt.parseInt(u64, args[3], 10);
	var prng = std.Random.DefaultPrng.init(seed);
	const random = prng.random();

	const font = try render.Font.init(font_bytes);
	const line = try render.renderLine(gpa, &font, args[4], .{ .pixel_height = 48, .padding = 24 });
	defer line.deinit(gpa);

	degrade.age(line, random, .{ .paper = 205 + random.uintLessThan(u8, 40), .ink = random.uintLessThan(u8, 50), .mottle = 25 });
	const w: f32 = @floatFromInt(line.width);
	const h: f32 = @floatFromInt(line.height);
	degrade.coffeeStain(line, random, .{ .center_x = w * random.float(f32), .center_y = h * random.float(f32), .radius = h * (0.6 + random.float(f32)) });
	try degrade.curl(gpa, line, 3 + 6 * random.float(f32), random.boolean());
	try degrade.rotate(gpa, line, (random.float(f32) - 0.5) * 0.05);
	try degrade.blur(gpa, line, 0.4 + random.float(f32) * 0.8);
	degrade.noise(line, random, 4 + random.float(f32) * 6, 0.002);

	const encoded = try image.encodePgm(gpa, line);
	defer gpa.free(encoded);
	try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = args[2], .data = encoded });
}
