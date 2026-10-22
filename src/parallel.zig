//! Data parallelism for page-level loops (rows of a mask, candidate skew
//! angles): a range split into contiguous chunks, one per worker thread.
//! Each chunk writes only its own outputs, so results do not depend on the
//! thread count. Builds without threads (WASM, single-threaded) run every
//! chunk in the caller.
const std = @import("std");
const builtin = @import("builtin");

pub const can_spawn = !builtin.single_threaded and !builtin.cpu.arch.isWasm();

/// Threads used when none are requested: one per CPU core up to this many.
/// read-page per page (30 NOD pages, 128-core host): 0.363 s on 4, 0.288 s on
/// 8, 0.275 s on 16, 0.310 s on 32, 0.457 s on 128; past 16, starting threads
/// for every page-level loop costs more than the work they share.
pub const max_auto_threads = 16;

/// Worker threads for `units` units of work: `requested` (0: one per CPU
/// core, at most max_auto_threads), never more than the units, and 1 where
/// the build has no threads.
pub fn threadCount(requested: usize, units: usize) usize {
	if (!can_spawn) return 1;
	const wanted = if (requested == 0) @min(max_auto_threads, std.Thread.getCpuCount() catch 1) else requested;
	return @max(1, @min(wanted, units));
}

/// Most threads a call spawns (more requested run as this many).
const max_threads = 256;

/// How many chunks forChunks splits [0, n) into for `threads` threads
/// (callers size per-chunk scratch by it).
pub fn chunkCount(n: usize, threads: usize) usize {
	return @min(threadCount(threads, n), max_threads);
}

/// Calls `work(context, chunk, start, end)` for each of chunkCount(n,
/// threads) contiguous chunks of [0, n), one per thread. Chunks a thread
/// could not be started for run in the caller. Returns once all are done.
pub fn forChunks(n: usize, threads: usize, context: anytype, comptime work: fn (@TypeOf(context), usize, usize, usize) void) void {
	const count = chunkCount(n, threads);
	if (count <= 1 or !can_spawn) {
		if (n > 0) work(context, 0, 0, n);
		return;
	}
	var handles: [max_threads]std.Thread = undefined;
	var spawned: usize = 0;
	var k: usize = 1;
	while (k < count) : (k += 1) {
		handles[spawned] = std.Thread.spawn(.{}, work, .{ context, k, n * k / count, n * (k + 1) / count }) catch break;
		spawned += 1;
	}
	// The caller takes the first chunk and any whose thread did not start.
	work(context, 0, 0, n / count);
	while (k < count) : (k += 1) work(context, k, n * k / count, n * (k + 1) / count);
	for (handles[0..spawned]) |h| h.join();
}

/// forChunks for work that needs no chunk index: `work(context, start, end)`.
pub fn forRanges(n: usize, threads: usize, context: anytype, comptime work: fn (@TypeOf(context), usize, usize) void) void {
	const Ranges = struct {
		fn run(c: @TypeOf(context), _: usize, start: usize, end: usize) void {
			work(c, start, end);
		}
	};
	forChunks(n, threads, context, Ranges.run);
}

// ── Tests ───────────────────────────────────────────────────────────

const testing = std.testing;

test "forRanges covers every index exactly once for any thread count" {
	const Marks = struct {
		hits: []std.atomic.Value(u32),
		fn mark(self: @This(), start: usize, end: usize) void {
			for (self.hits[start..end]) |*h| _ = h.fetchAdd(1, .monotonic);
		}
	};
	var storage: [1000]std.atomic.Value(u32) = undefined;
	for ([_]usize{ 0, 1, 2, 7, 1000 }) |n| for ([_]usize{ 0, 1, 2, 3, 16, 5000 }) |threads| {
		for (storage[0..n]) |*h| h.* = .init(0);
		forRanges(n, threads, Marks{ .hits = storage[0..n] }, Marks.mark);
		for (storage[0..n]) |h| try testing.expectEqual(@as(u32, 1), h.load(.monotonic));
	};
}

test "threadCount never exceeds the work and is at least one" {
	try testing.expectEqual(@as(usize, 1), threadCount(8, 0));
	try testing.expectEqual(@as(usize, 1), threadCount(8, 1));
	try testing.expect(threadCount(0, 1_000_000) >= 1);
	if (can_spawn) try testing.expectEqual(@as(usize, 3), threadCount(3, 10));
}
