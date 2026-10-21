//! Developer tool (not shipped): render procedural reader marks
//! (src/synth/marks.zig) for visual review.
//! Usage: ocrz-synth-marks OUT_DIR SEED < SPECS
//! Each SPECS line: id<TAB>instrument<TAB>RRGGBB<TAB>shape<TAB>width<TAB>height
//! [<TAB>ink width scale] (to match marks drawn at another scale; default 1).
//! Writes OUT_DIR/id.pam (RGB_ALPHA, transparent background): the mark drawn
//! in a width x height box with a margin around it.
const std = @import("std");
const marks = @import("marks");

fn usage() noreturn {
	std.debug.print("usage: ocrz-synth-marks OUT_DIR SEED < SPECS (id, instrument, RRGGBB, shape, width, height; tab-separated)\n", .{});
	std.process.exit(2);
}

pub fn main(init: std.process.Init) !void {
	const gpa = init.gpa;
	const io = init.io;
	const arena = init.arena.allocator();
	const args = try init.minimal.args.toSlice(arena);
	if (args.len != 3) usage();
	const seed = std.fmt.parseInt(u64, args[2], 10) catch usage();
	const cwd = std.Io.Dir.cwd();
	try cwd.createDirPath(io, args[1]);
	var dir = try cwd.openDir(io, args[1], .{});
	defer dir.close(io);

	var stdin_buffer: [4096]u8 = undefined;
	var stdin = std.Io.File.stdin().reader(io, &stdin_buffer);
	const specs = try stdin.interface.allocRemaining(arena, .limited(16 << 20));
	var lines = std.mem.tokenizeScalar(u8, specs, '\n');
	var index: u64 = 0;
	while (lines.next()) |line| : (index += 1) {
		var fields = std.mem.splitScalar(u8, line, '\t');
		const id = fields.next() orelse usage();
		const instrument = std.meta.stringToEnum(marks.Instrument, fields.next() orelse usage()) orelse usage();
		const hex = fields.next() orelse usage();
		const shape = std.meta.stringToEnum(marks.Shape, fields.next() orelse usage()) orelse usage();
		const w = try std.fmt.parseFloat(f32, fields.next() orelse usage());
		const h = try std.fmt.parseFloat(f32, fields.next() orelse usage());
		const scale = if (fields.next()) |v| try std.fmt.parseFloat(f32, v) else 1;
		const rgb = std.fmt.parseInt(u24, hex, 16) catch usage();
		var prng = std.Random.DefaultPrng.init(seed +% index *% 0x9e3779b97f4a7c15);
		const random = prng.random();
		var ink = marks.randomInk(random, instrument, .{ @intCast(rgb >> 16), @intCast((rgb >> 8) & 0xff), @intCast(rgb & 0xff) });
		ink.width *= scale;
		const margin = @max(w, h) * 0.25 + ink.width + 8;
		const layer = try marks.Rgba.init(gpa, @intFromFloat(@ceil(w + 2 * margin)), @intFromFloat(@ceil(h + 2 * margin)));
		defer layer.deinit(gpa);
		try marks.drawMark(gpa, layer, random, shape, ink, .{ .x = margin, .y = margin, .w = w, .h = h });
		const header = try std.fmt.allocPrint(arena, "P7\nWIDTH {d}\nHEIGHT {d}\nDEPTH 4\nMAXVAL 255\nTUPLTYPE RGB_ALPHA\nENDHDR\n", .{ layer.width, layer.height });
		const data = try arena.alloc(u8, header.len + layer.pixels.len);
		@memcpy(data[0..header.len], header);
		@memcpy(data[header.len..], layer.pixels);
		var name_buf: [256]u8 = undefined;
		try dir.writeFile(io, .{ .sub_path = try std.fmt.bufPrint(&name_buf, "{s}.pam", .{id}), .data = data });
	}
	std.debug.print("wrote {d} marks to {s}\n", .{ index, args[1] });
}
