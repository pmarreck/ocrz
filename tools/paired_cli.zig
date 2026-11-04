//! Developer tool (not shipped): paired significance test of two systems'
//! per-line edit counts (tools/paired.zig).
//! Usage: ocrz-paired [--resamples N] [--seed N] [--json] A.tsv B.tsv [A2.tsv B2.tsv ...]
//! Each file is `ocrz-lm-eval --lines-out` output (line, ref_chars, edits);
//! all must cover the same lines. Reports corpus CER of each, B - A with a
//! paired-bootstrap percentile 95% interval, and a sign-flip p-value. More
//! than one A/B pair (training seeds, each against its matched control) is
//! pooled line by line (paired.joinPooled): the CERs and difference are the
//! runs' mean.
const std = @import("std");
const paired = @import("paired");

fn usage() noreturn {
	std.debug.print("usage: ocrz-paired [--resamples N] [--seed N] [--json] A.tsv B.tsv [A2.tsv B2.tsv ...]\n" ++
		"  A.tsv, B.tsv: per-line counts from ocrz-lm-eval --lines-out (\"-\" or @stdin for one of them)\n" ++
		"  reports B - A in corpus CER: paired bootstrap 95% CI and two-sided sign-flip p\n" ++
		"  more A/B pairs (one per training seed) are pooled line by line: the runs' mean\n", .{});
	std.process.exit(2);
}

fn fail(what: []const u8, err: anyerror) noreturn {
	std.debug.print("ocrz-paired: {s}: {s}\n", .{ what, @errorName(err) });
	std.process.exit(1);
}

fn readInput(io: std.Io, arena: std.mem.Allocator, path: []const u8) ![]u8 {
	if (std.mem.eql(u8, path, "-") or std.mem.eql(u8, path, "@stdin")) {
		var buf: [4096]u8 = undefined;
		var r = std.Io.File.stdin().reader(io, &buf);
		return r.interface.allocRemaining(arena, .unlimited);
	}
	return std.Io.Dir.cwd().readFileAlloc(io, path, arena, .unlimited);
}

pub fn main(init: std.process.Init) !void {
	const io = init.io;
	const arena = init.arena.allocator();
	const args = try init.minimal.args.toSlice(arena);
	var resamples: usize = 10_000;
	var seed: u64 = 1;
	var json = false;
	var files: std.ArrayList([]const u8) = .empty;
	var i: usize = 1;
	var rest = false;
	while (i < args.len) : (i += 1) {
		const a: []const u8 = args[i];
		if (rest or a.len == 0 or a[0] != '-' or std.mem.eql(u8, a, "-")) {
			try files.append(arena, a);
		} else if (std.mem.eql(u8, a, "--")) {
			rest = true;
		} else if (std.mem.eql(u8, a, "--json")) {
			json = true;
		} else if (std.mem.eql(u8, a, "--resamples") and i + 1 < args.len) {
			i += 1;
			resamples = std.fmt.parseInt(usize, args[i], 10) catch usage();
		} else if (std.mem.eql(u8, a, "--seed") and i + 1 < args.len) {
			i += 1;
			seed = std.fmt.parseInt(u64, args[i], 10) catch usage();
		} else usage();
	}
	if (files.items.len < 2 or files.items.len % 2 != 0 or resamples == 0) usage();
	const runs = files.items.len / 2;
	const a = try arena.alloc([]const paired.LineCount, runs);
	const b = try arena.alloc([]const paired.LineCount, runs);
	for (0..runs) |k| {
		for ([_]*[]const paired.LineCount{ &a[k], &b[k] }, 0..) |slot, side| {
			const path = files.items[2 * k + side];
			const bytes = readInput(io, arena, path) catch |e| fail(path, e);
			slot.* = paired.parseLineCounts(arena, bytes) catch |e| fail(path, e);
		}
	}
	const pairs = paired.joinPooled(arena, a, b) catch |e| fail("pairing lines", e);
	var prng = std.Random.DefaultPrng.init(seed);
	const r = paired.compare(arena, pairs, .{ .resamples = resamples }, prng.random()) catch |e| fail("comparing", e);

	var buf: [4096]u8 = undefined;
	var w = std.Io.File.stdout().writer(io, &buf);
	const out = &w.interface;
	if (json) {
		try out.print("{{\"lines\":{d},\"differing\":{d},\"ref_chars\":{d},\"cer_a\":{d},\"cer_b\":{d},\"delta\":{d},\"ci_low\":{d},\"ci_high\":{d},\"p\":{d},\"resamples\":{d},\"seed\":{d},\"runs\":{d}}}\n", .{ r.lines, r.differing, r.ref_chars, r.cer_a, r.cer_b, r.delta, r.low, r.high, r.p, resamples, seed, runs });
	} else {
		try out.print("A {d:.3}%  B {d:.3}%  B - A {d:.3} points (95% CI {d:.3} to {d:.3}), sign-flip p = {d:.4}; {d} lines, {d} differ, {d} reference chars, {d} resamples, seed {d}", .{ 100 * r.cer_a, 100 * r.cer_b, 100 * r.delta, 100 * r.low, 100 * r.high, r.p, r.lines, r.differing, r.ref_chars, resamples, seed });
		if (runs > 1) try out.print(", pooled over {d} runs", .{runs});
		try out.print("\n", .{});
	}
	try out.flush();
}
