//! Developer tool: rewrites an ocrz model file with Q8 weights (format version
//! 2, ocrz.weights.encodeQ8), about a quarter of the f32 size at no measured
//! accuracy cost. Usage: ocrz-quantize IN.ocrz OUT.ocrz ("-" or @stdin /
//! @stdout for either).
const std = @import("std");
const builtin = @import("builtin");
const ocrz = @import("ocrz");

fn usage() noreturn {
	std.debug.print("usage: ocrz-quantize IN.ocrz OUT.ocrz\n" ++
		"  rewrites a model with int8 weights in blocks of 32 (format version 2); - or @stdin / @stdout\n", .{});
	std.process.exit(2);
}

fn fail(what: []const u8, err: anyerror) noreturn {
	std.debug.print("ocrz-quantize: {s}: {s}\n", .{ what, @errorName(err) });
	std.process.exit(1);
}

fn isStdin(path: []const u8) bool {
	return std.mem.eql(u8, path, "-") or std.mem.eql(u8, path, "@stdin");
}

fn isStdout(path: []const u8) bool {
	return std.mem.eql(u8, path, "-") or std.mem.eql(u8, path, "@stdout");
}

pub fn main(init: std.process.Init) !void {
	const gpa = std.heap.smp_allocator;
	const io = init.io;
	const arena = init.arena.allocator();
	const args = try init.minimal.args.toSlice(arena);
	var paths: [2][]const u8 = undefined;
	var count: usize = 0;
	for (args[1..]) |a| {
		if (std.mem.eql(u8, a, "-h") or std.mem.eql(u8, a, "--help")) usage();
		if (std.mem.eql(u8, a, "--about")) {
			var about_buf: [256]u8 = undefined;
			var about = std.Io.File.stdout().writer(io, &about_buf);
			try about.interface.print("ocrz-quantize 0.1.0: rewrites an ocrz model with Q8 weights ({s}-{s})\n", .{ @tagName(builtin.os.tag), @tagName(builtin.cpu.arch) });
			return about.interface.flush();
		}
		if (count == 2) usage();
		paths[count] = a;
		count += 1;
	}
	if (count != 2) usage();
	const input = if (isStdin(paths[0])) blk: {
		var buf: [4096]u8 = undefined;
		var r = std.Io.File.stdin().reader(io, &buf);
		break :blk r.interface.allocRemaining(gpa, .unlimited) catch |e| fail(paths[0], e);
	} else std.Io.Dir.cwd().readFileAlloc(io, paths[0], gpa, .unlimited) catch |e| fail(paths[0], e);
	defer gpa.free(input);
	const model = ocrz.weights.decode(gpa, input) catch |e| fail(paths[0], e);
	defer model.deinit(gpa);
	const bytes = try ocrz.weights.encodeQ8(gpa, model.meta, model.params);
	defer gpa.free(bytes);
	if (isStdout(paths[1])) {
		var buf: [4096]u8 = undefined;
		var w = std.Io.File.stdout().writer(io, &buf);
		w.interface.writeAll(bytes) catch |e| fail(paths[1], e);
		w.interface.flush() catch |e| fail(paths[1], e);
	} else std.Io.Dir.cwd().writeFile(io, .{ .sub_path = paths[1], .data = bytes }) catch |e| fail(paths[1], e);
}
