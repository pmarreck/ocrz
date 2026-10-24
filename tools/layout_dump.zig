//! Developer tool (not shipped): the text-line boxes read-page would read on
//! a page, for debugging layout. Despeckles and deskews as read-page does, runs
//! `ocrz.layout.findLines`, and prints one TSV row per line in reading order:
//! index, x, y, width, height (coordinates on the deskewed page). With
//! --overlay OUT.ppm, also writes that cleaned page with each box outlined in
//! red and its index order shown by alternating red and blue.
//! Usage: ocrz-layout [--overlay OUT.ppm] [--threads N] PAGE.pgm   ("-" or @stdin: stdin;
//! --threads 0, the default, is one per CPU core)
const std = @import("std");
const builtin = @import("builtin");
const ocrz = @import("ocrz");

fn usage() noreturn {
	std.debug.print("usage: ocrz-layout [--overlay OUT.ppm] [--threads N] PAGE.pgm\n" ++
		"  prints the text-line boxes read-page finds (index, x, y, width, height), in reading order\n", .{});
	std.process.exit(2);
}

fn fail(what: []const u8, err: anyerror) noreturn {
	std.debug.print("ocrz-layout: {s}: {s}\n", .{ what, @errorName(err) });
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

/// Binary PPM of the page with box outlines (3 px), red and blue in turn.
fn overlay(gpa: std.mem.Allocator, page: ocrz.image.Gray, boxes: []const ocrz.layout.Box) ![]u8 {
	const header = try std.fmt.allocPrint(gpa, "P6\n{d} {d}\n255\n", .{ page.width, page.height });
	defer gpa.free(header);
	const w: usize = page.width;
	const out = try gpa.alloc(u8, header.len + page.pixels.len * 3);
	@memcpy(out[0..header.len], header);
	const rgb = out[header.len..];
	for (page.pixels, 0..) |p, i| @memset(rgb[i * 3 .. i * 3 + 3], p);
	const border = 3;
	for (boxes, 0..) |b, k| {
		const color: [3]u8 = if (k % 2 == 0) .{ 230, 0, 0 } else .{ 0, 60, 230 };
		for (b.y..b.y + b.height) |y| for (b.x..b.x + b.width) |x| {
			const edge = x < b.x + border or x + border >= b.x + b.width or y < b.y + border or y + border >= b.y + b.height;
			if (edge) @memcpy(rgb[(y * w + x) * 3 ..][0..3], &color);
		};
	}
	return out;
}

pub fn main(init: std.process.Init) !void {
	const gpa = std.heap.smp_allocator;
	const io = init.io;
	const arena = init.arena.allocator();
	const args = try init.minimal.args.toSlice(arena);
	var path: ?[]const u8 = null;
	var overlay_path: ?[]const u8 = null;
	var threads: usize = 0;
	var i: usize = 1;
	while (i < args.len) : (i += 1) {
		const a: []const u8 = args[i];
		if (std.mem.eql(u8, a, "-h") or std.mem.eql(u8, a, "--help")) usage();
		if (std.mem.eql(u8, a, "--about")) {
			var about_buf: [256]u8 = undefined;
			var about = std.Io.File.stdout().writer(io, &about_buf);
			try about.interface.print("ocrz-layout 0.1.0: prints the text-line boxes read-page finds on a page ({s}-{s})\n", .{ @tagName(builtin.os.tag), @tagName(builtin.cpu.arch) });
			return about.interface.flush();
		}
		if (std.mem.eql(u8, a, "--overlay")) {
			i += 1;
			if (i >= args.len) usage();
			overlay_path = args[i];
		} else if (std.mem.eql(u8, a, "--threads")) {
			i += 1;
			if (i >= args.len) usage();
			threads = std.fmt.parseInt(usize, args[i], 10) catch usage();
		} else if (path == null and (a.len == 0 or a[0] != '-' or std.mem.eql(u8, a, "-"))) {
			path = a;
		} else usage();
	}
	const p = path orelse usage();
	const bytes = readInput(io, gpa, p) catch |e| fail(p, e);
	defer gpa.free(bytes);
	const img = ocrz.image.decodePnm(gpa, bytes) catch |e| fail(p, e);
	defer img.deinit(gpa);
	const clean = try ocrz.layout.despeckle(gpa, img);
	defer clean.deinit(gpa);
	const level = try ocrz.deskew.deskewThreaded(gpa, clean, threads);
	defer level.deinit(gpa);
	const boxes = try ocrz.layout.findLinesThreaded(gpa, level, threads);
	defer gpa.free(boxes);

	var buf: [4096]u8 = undefined;
	var w = std.Io.File.stdout().writer(io, &buf);
	const out = &w.interface;
	try out.writeAll("index\tx\ty\twidth\theight\n");
	for (boxes, 0..) |b, k| try out.print("{d}\t{d}\t{d}\t{d}\t{d}\n", .{ k, b.x, b.y, b.width, b.height });
	try out.flush();
	if (overlay_path) |op| {
		const ppm = try overlay(gpa, level, boxes);
		defer gpa.free(ppm);
		std.Io.Dir.cwd().writeFile(io, .{ .sub_path = op, .data = ppm }) catch |e| fail(op, e);
	}
}
