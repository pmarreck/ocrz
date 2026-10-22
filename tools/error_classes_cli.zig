//! Developer tool (not shipped): error classes of one reading against its
//! reference (tools/error_classes.zig). Usage:
//!   ocrz-error-classes [--json] [--regions] REFERENCE READING
//! Prints edits and regions per class as TSV, ending with a total row (the
//! Levenshtein distance `ocrz score` reports), or JSON with --json. --regions
//! prints every region instead: class, edits, reference text, read text.
//! "-" or @stdin reads one of the two from stdin.
const std = @import("std");
const builtin = @import("builtin");
const ec = @import("error_classes");

fn usage() noreturn {
	std.debug.print("usage: ocrz-error-classes [--json] [--regions] REFERENCE READING\n" ++
		"  edits of READING against REFERENCE by class (spacing, case, punctuation, diacritics, digits,\n" ++
		"  letters, omission, insertion, moved, garbled); \"-\" or @stdin: stdin\n", .{});
	std.process.exit(2);
}

fn fail(what: []const u8, err: anyerror) noreturn {
	std.debug.print("ocrz-error-classes: {s}: {s}\n", .{ what, @errorName(err) });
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

/// Writes scalars as UTF-8 with tabs and line breaks shown as spaces, so a
/// region stays on one TSV line.
fn writeText(out: *std.Io.Writer, text: []const u21) !void {
	for (text) |c| {
		const shown: u21 = if (c == '\t' or c == '\n' or c == '\r') ' ' else c;
		var buf: [4]u8 = undefined;
		const len = std.unicode.utf8Encode(shown, &buf) catch unreachable;
		try out.writeAll(buf[0..len]);
	}
}

pub fn main(init: std.process.Init) !void {
	const gpa = std.heap.smp_allocator;
	const io = init.io;
	const arena = init.arena.allocator();
	const args = try init.minimal.args.toSlice(arena);
	var paths: std.ArrayList([]const u8) = .empty;
	var json = false;
	var regions = false;
	var rest = false;
	for (args[1..]) |a_| {
		const a: []const u8 = a_;
		if (rest or a.len == 0 or a[0] != '-' or std.mem.eql(u8, a, "-")) {
			try paths.append(arena, a);
		} else if (std.mem.eql(u8, a, "--")) {
			rest = true;
		} else if (std.mem.eql(u8, a, "-h") or std.mem.eql(u8, a, "--help")) {
			usage();
		} else if (std.mem.eql(u8, a, "--about")) {
			var about_buf: [256]u8 = undefined;
			var about = std.Io.File.stdout().writer(io, &about_buf);
			try about.interface.print("ocrz-error-classes 0.1.0: classifies a reading's edits against its reference ({s}-{s})\n", .{ @tagName(builtin.os.tag), @tagName(builtin.cpu.arch) });
			return about.interface.flush();
		} else if (std.mem.eql(u8, a, "--json")) {
			json = true;
		} else if (std.mem.eql(u8, a, "--regions")) {
			regions = true;
		} else usage();
	}
	if (paths.items.len != 2) usage();
	const ref = readInput(io, gpa, paths.items[0]) catch |e| fail(paths.items[0], e);
	defer gpa.free(ref);
	const hyp = readInput(io, gpa, paths.items[1]) catch |e| fail(paths.items[1], e);
	defer gpa.free(hyp);
	const result = ec.classify(gpa, ref, hyp) catch |e| fail(paths.items[1], e);
	defer result.deinit(gpa);

	var buf: [4096]u8 = undefined;
	var w = std.Io.File.stdout().writer(io, &buf);
	const out = &w.interface;
	if (regions) {
		for (result.regions) |r| {
			try out.print("{s}\t{d}\t", .{ @tagName(r.class), r.edits });
			try writeText(out, result.ref[r.ref_start..r.ref_end]);
			try out.writeByte('\t');
			try writeText(out, result.hyp[r.hyp_start..r.hyp_end]);
			try out.writeByte('\n');
		}
		return out.flush();
	}
	const edits = result.classEdits();
	var counts: [ec.class_count]u64 = @splat(0);
	for (result.regions) |r| counts[@intFromEnum(r.class)] += 1;
	if (json) {
		try out.print("{{\"edits\":{d},\"reference_length\":{d},\"classes\":{{", .{ result.edits, result.ref.len });
		inline for (@typeInfo(ec.Class).@"enum".fields, 0..) |f, k| {
			try out.print("{s}\"{s}\":{{\"regions\":{d},\"edits\":{d}}}", .{ if (k == 0) "" else ",", f.name, counts[k], edits[k] });
		}
		try out.writeAll("}}\n");
	} else {
		try out.writeAll("class\tregions\tedits\n");
		inline for (@typeInfo(ec.Class).@"enum".fields, 0..) |f, k| try out.print("{s}\t{d}\t{d}\n", .{ f.name, counts[k], edits[k] });
		try out.print("total\t{d}\t{d}\n", .{ result.regions.len, result.edits });
	}
	try out.flush();
}
