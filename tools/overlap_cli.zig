//! Developer tool (not shipped): the evaluation-overlap gate's I/O adapter.
//! Usage: ocrz-overlap --ref PATH [--ref PATH ...] [--n N] [--out-dir DIR]
//!                     [--json] [--fail-on-overlap] CANDIDATE...
//! Indexes every word n-gram (default 8) of the reference texts (files, or the
//! *.txt files of a directory), then reports per candidate how many of its
//! n-grams occur in any reference text, as TSV (or JSON) on stdout. With
//! --out-dir, writes each candidate's filtered copy (lines touched by a shared
//! n-gram removed) under its base name. "-" or @stdin reads a candidate from
//! stdin. --fail-on-overlap exits 1 if any candidate shares an n-gram.
const std = @import("std");
const builtin = @import("builtin");
const overlap = @import("overlap");

fn usage() noreturn {
	std.debug.print("usage: ocrz-overlap --ref PATH [--ref PATH ...] [--n N] [--out-dir DIR] [--json] [--fail-on-overlap] CANDIDATE...\n" ++
		"  reports word n-grams (default 8) candidate texts share with reference texts (files or directories of .txt);\n" ++
		"  --out-dir writes copies without the overlapping lines (\"-\" or @stdin: stdin)\n", .{});
	std.process.exit(2);
}

fn fail(what: []const u8, err: anyerror) noreturn {
	std.debug.print("ocrz-overlap: {s}: {s}\n", .{ what, @errorName(err) });
	std.process.exit(1);
}

fn isStdin(path: []const u8) bool {
	return std.mem.eql(u8, path, "-") or std.mem.eql(u8, path, "@stdin");
}

fn readInput(io: std.Io, gpa: std.mem.Allocator, path: []const u8) ![]u8 {
	if (isStdin(path)) {
		var buf: [4096]u8 = undefined;
		var r = std.Io.File.stdin().reader(io, &buf);
		return r.interface.allocRemaining(gpa, .unlimited);
	}
	return std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .unlimited);
}

fn lessThan(_: void, a: []const u8, b: []const u8) bool {
	return std.mem.lessThan(u8, a, b);
}

/// Adds a reference file, or every .txt file of a directory in name order.
fn addReference(io: std.Io, gpa: std.mem.Allocator, arena: std.mem.Allocator, index: *overlap.Index, path: []const u8) !void {
	var dir = std.Io.Dir.cwd().openDir(io, path, .{ .iterate = true }) catch |e| switch (e) {
		error.NotDir => {
			const data = try readInput(io, gpa, path);
			defer gpa.free(data);
			return index.add(gpa, path, data);
		},
		else => return e,
	};
	defer dir.close(io);
	var names: std.ArrayList([]const u8) = .empty;
	var it = dir.iterate();
	while (try it.next(io)) |entry| {
		if (entry.kind != .file and entry.kind != .sym_link) continue;
		if (!std.mem.endsWith(u8, entry.name, ".txt")) continue;
		try names.append(arena, try arena.dupe(u8, entry.name));
	}
	std.mem.sort([]const u8, names.items, {}, lessThan);
	for (names.items) |name| {
		const full = try std.fs.path.join(arena, &.{ path, name });
		const data = try dir.readFileAlloc(io, name, gpa, .unlimited);
		defer gpa.free(data);
		try index.add(gpa, full, data);
	}
}

const Row = struct {
	candidate: []const u8,
	grams: u64,
	shared: u64,
	lines: u32,
	removed_lines: u32,
	removed_bytes: u64,
	top_source: ?[]const u8,
	top_shared: u32,
};

pub fn main(init: std.process.Init) !void {
	const gpa = std.heap.smp_allocator;
	const io = init.io;
	const arena = init.arena.allocator();
	const args = try init.minimal.args.toSlice(arena);
	var refs: std.ArrayList([]const u8) = .empty;
	var inputs: std.ArrayList([]const u8) = .empty;
	var n: usize = overlap.default_n;
	var out_dir: ?[]const u8 = null;
	var json = false;
	var gate = false;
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
		} else if (std.mem.eql(u8, a, "-h") or std.mem.eql(u8, a, "--help")) {
			usage();
		} else if (std.mem.eql(u8, a, "--about")) {
			var about_buf: [256]u8 = undefined;
			var about = std.Io.File.stdout().writer(io, &about_buf);
			try about.interface.print("ocrz-overlap 0.1.0: finds word n-grams training text shares with evaluation text ({s}-{s})\n", .{ @tagName(builtin.os.tag), @tagName(builtin.cpu.arch) });
			return about.interface.flush();
		} else if (std.mem.eql(u8, a, "--json")) {
			json = true;
		} else if (std.mem.eql(u8, a, "--fail-on-overlap")) {
			gate = true;
		} else {
			if (i + 1 >= args.len) usage();
			i += 1;
			const v: []const u8 = args[i];
			if (std.mem.eql(u8, a, "--ref")) {
				try refs.append(arena, v);
			} else if (std.mem.eql(u8, a, "--n")) {
				n = std.fmt.parseInt(usize, v, 10) catch usage();
				if (n < 1) usage();
			} else if (std.mem.eql(u8, a, "--out-dir")) {
				out_dir = v;
			} else usage();
		}
	}
	if (refs.items.len == 0 or inputs.items.len == 0) usage();

	var index = overlap.Index.init(n);
	defer index.deinit(gpa);
	for (refs.items) |path| addReference(io, gpa, arena, &index, path) catch |e| fail(path, e);
	var short: usize = 0;
	for (index.grams_per_source.items) |g| short += @intFromBool(g == 0);
	std.debug.print("ocrz-overlap: indexed {d} reference texts ({d} shorter than {d} words), {d} distinct {d}-grams\n", .{ index.sources(), short, n, index.owner.count(), n });
	if (out_dir) |d| std.Io.Dir.cwd().createDirPath(io, d) catch |e| fail(d, e);

	var buf: [4096]u8 = undefined;
	var w = std.Io.File.stdout().writer(io, &buf);
	const out = &w.interface;
	var rows: std.ArrayList(Row) = .empty;
	if (!json) try out.writeAll("candidate\tgrams\tshared\tlines\tremoved_lines\tremoved_bytes\ttop_source\ttop_shared\n");
	var any_shared = false;
	for (inputs.items) |path| {
		const data = readInput(io, gpa, path) catch |e| fail(path, e);
		defer gpa.free(data);
		var c = try overlap.check(gpa, &index, data);
		defer c.deinit(gpa);
		var top: ?usize = null;
		for (c.hits, 0..) |h, s| if (h > 0 and (top == null or h > c.hits[top.?])) {
			top = s;
		};
		const row: Row = .{
			.candidate = path,
			.grams = c.grams,
			.shared = c.shared,
			.lines = c.lines,
			.removed_lines = c.removed_lines,
			.removed_bytes = c.removed_bytes,
			.top_source = if (top) |t| index.names.items[t] else null,
			.top_shared = if (top) |t| c.hits[t] else 0,
		};
		any_shared = any_shared or c.shared > 0;
		if (json) {
			try rows.append(arena, row);
		} else {
			try out.print("{s}\t{d}\t{d}\t{d}\t{d}\t{d}\t{s}\t{d}\n", .{ row.candidate, row.grams, row.shared, row.lines, row.removed_lines, row.removed_bytes, row.top_source orelse "-", row.top_shared });
		}
		if (out_dir) |d| {
			var aw: std.Io.Writer.Allocating = .init(gpa);
			defer aw.deinit();
			try overlap.writeKept(data, c.removed, &aw.writer);
			const name = if (isStdin(path)) "stdin.txt" else std.fs.path.basename(path);
			const dest = try std.fs.path.join(arena, &.{ d, name });
			std.Io.Dir.cwd().writeFile(io, .{ .sub_path = dest, .data = aw.written() }) catch |e| fail(dest, e);
		}
	}
	if (json) {
		try std.json.Stringify.value(rows.items, .{}, out);
		try out.writeByte('\n');
	}
	try out.flush();
	if (gate and any_shared) std.process.exit(1);
}
