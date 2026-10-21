//! Compact, loadable file for the word layer's character n-gram model and
//! lexicon (tools/lm.zig), queried in place: no rebuild at load, so the bytes
//! can be one read, a memory map or a WASM fetch.
//!
//! The n-gram model is a reversed-context trie (KenLM-style, bit-packed):
//! level k holds the contexts of length k, sorted by (parent, prepended
//! class), so a context's longer extensions are a contiguous child range one
//! level down. Each context also owns a contiguous, class-sorted range of the
//! events (next classes) seen after it. Exact files store counts and context
//! totals and reproduce lm.NGram.probability bit for bit; quantized files store
//! each event's discounted share (c - D) / T and each context's interpolation
//! weight D * distinct / T as q-bit codes into per-level codebooks.
//! The lexicon is a quotient filter of the in-memory word hashes: the top
//! `bucket_bits` pick a bucket, the next `remainder_bits` are stored.
//!
//! Layout (little endian): a fixed header (see Header), then the payload, a
//! sequence of packed arrays, each `u64 count, u8 width, 7 zero bytes,
//! ceil(count * width / 8) + 8 bytes` (the 8 spare bytes let every read be one
//! unaligned u64 load). The header carries a Wyhash checksum of the payload.
const std = @import("std");
const lm = @import("lm");
const Allocator = std.mem.Allocator;

/// Packed n-gram keys hold up to 7 classes of 9 bits.
pub const max_order = 7;
pub const class_bits = 9;
const class_mask: u64 = (1 << class_bits) - 1;
pub const magic = "OCRZLM\x00\x01";
pub const version: u32 = 1;
pub const header_len = 64;
const checksum_seed = 0x6f63727a6c6d;
const max_width = 57;

/// N-gram counts keyed by packed class sequences (oldest class in the low
/// bits), the same counts lm.NGram keeps by hash; this keeps the sequences so a
/// trie can be built from them.
pub const Counts = struct {
	order: usize,
	classes: usize,
	/// grams[k]: sequences of k + 1 classes -> count.
	grams: [max_order]std.AutoHashMapUnmanaged(u64, u32),

	pub fn init(order: usize, classes: usize) Counts {
		std.debug.assert(order >= 1 and order <= max_order and classes <= 1 << class_bits);
		return .{ .order = order, .classes = classes, .grams = @splat(.empty) };
	}

	pub fn deinit(self: *Counts, allocator: Allocator) void {
		for (&self.grams) |*m| m.deinit(allocator);
	}

	/// Adds every n-gram (up to `order`) of one class sequence, as lm.NGram.train.
	pub fn train(self: *Counts, allocator: Allocator, sequence: []const u32) Allocator.Error!void {
		for (0..sequence.len) |i| {
			var key: u64 = 0;
			for (0..self.order) |k| {
				if (k > i) break;
				// Prepend the class k back: sequence[i-k .. i+1], oldest lowest.
				key = if (k == 0) sequence[i] else (key << class_bits) | sequence[i - k];
				const g = try self.grams[k].getOrPut(allocator, key);
				if (!g.found_existing) g.value_ptr.* = 0;
				g.value_ptr.* += 1;
			}
		}
	}

	/// Drops n-grams of two or more classes seen fewer than `min_count` times,
	/// as lm.NGram.prune.
	pub fn prune(self: *Counts, allocator: Allocator, min_count: u32) Allocator.Error!void {
		for (1..self.order) |k| {
			var doomed: std.ArrayList(u64) = .empty;
			defer doomed.deinit(allocator);
			var it = self.grams[k].iterator();
			while (it.next()) |e| if (e.value_ptr.* < min_count) try doomed.append(allocator, e.key_ptr.*);
			for (doomed.items) |key| _ = self.grams[k].remove(key);
		}
	}
};

pub const BuildOptions = struct {
	/// 0 stores exact counts; 1..16 stores quantized values with 2^bits codes.
	value_bits: u8 = 0,
	/// Lexicon hash bits kept per word below the bucket bits (bucket + remainder <= 64).
	remainder_bits: u8 = 16,
};

pub const LoadError = error{ Truncated, BadMagic, UnsupportedVersion, BadChecksum, Malformed };

/// Header field offsets (all little endian).
const Off = struct {
	const version = 8;
	const order = 12;
	const classes = 16;
	const value_bits = 20;
	const discount = 24;
	const bucket_bits = 32;
	const remainder_bits = 36;
	const payload_len = 40;
	const checksum = 48;
};

fn lowMask(bits: u8) u64 {
	std.debug.assert(bits <= 64);
	return if (bits == 0) 0 else @as(u64, std.math.maxInt(u64)) >> @intCast(64 - @as(u32, bits));
}

fn widthFor(max: u64) u8 {
	return if (max == 0) 0 else @intCast(64 - @clz(max));
}

fn dataBytes(count: u64, width: u8) u64 {
	return (count * width + 7) / 8 + 8;
}

/// Appends one packed array: header, then `width`-bit values, then 8 spare bytes.
fn putArray(allocator: Allocator, out: *std.ArrayList(u8), values: []const u64, width: u8) !void {
	std.debug.assert(width <= max_width);
	var head: [16]u8 = @splat(0);
	std.mem.writeInt(u64, head[0..8], values.len, .little);
	head[8] = width;
	try out.appendSlice(allocator, &head);
	const start = out.items.len;
	try out.appendNTimes(allocator, 0, dataBytes(values.len, width));
	if (width == 0) return;
	for (values, 0..) |v, i| {
		std.debug.assert(v >> @intCast(width) == 0);
		const bit = i * width;
		const at = out.items[start + bit / 8 ..][0..8];
		std.mem.writeInt(u64, at, std.mem.readInt(u64, at, .little) | (v << @intCast(bit & 7)), .little);
	}
}

/// Quantizes positive values into 2^bits codes: lossless when there are at most
/// 2^bits distinct values, else 1-D Lloyd (k-means) on log values weighted by
/// multiplicity, started from weighted quantiles, so codes minimize the mean
/// squared log error. Book entries are f32 bit patterns.
fn quantize(arena: Allocator, values: []const f64, bits: u8) !struct { codes: []u64, book: []u64 } {
	const bins = @as(usize, 1) << @intCast(bits);
	const sorted = try arena.dupe(f64, values);
	std.mem.sort(f64, sorted, {}, std.sort.asc(f64));
	var uniq: std.ArrayList(f64) = .empty;
	var weight: std.ArrayList(f64) = .empty;
	for (sorted) |v| {
		if (uniq.items.len > 0 and uniq.items[uniq.items.len - 1] == v) {
			weight.items[weight.items.len - 1] += 1;
		} else {
			try uniq.append(arena, v);
			try weight.append(arena, 1);
		}
	}
	const book = try arena.alloc(u64, bins);
	@memset(book, 0);
	// Code of each distinct value (uniq order).
	const uniq_code = try arena.alloc(u64, uniq.items.len);
	if (uniq.items.len <= bins) {
		for (uniq.items, uniq_code, 0..) |v, *c, b| {
			book[b] = @as(u32, @bitCast(@as(f32, @floatCast(v))));
			c.* = b;
		}
	} else {
		const logs = try arena.alloc(f64, uniq.items.len);
		for (logs, uniq.items) |*l, v| l.* = @log(v);
		const centers = try arena.alloc(f64, bins);
		const total: f64 = @floatFromInt(values.len);
		var acc: f64 = 0;
		var j: usize = 0;
		for (centers, 0..) |*c, b| {
			const target = (@as(f64, @floatFromInt(b)) + 0.5) / @as(f64, @floatFromInt(bins)) * total;
			while (j + 1 < logs.len and acc + weight.items[j] < target) : (j += 1) acc += weight.items[j];
			c.* = logs[j];
		}
		const sum = try arena.alloc(f64, bins);
		const mass = try arena.alloc(f64, bins);
		for (0..30) |_| {
			// Assign by nearest center (centers sorted, values sorted: one merge pass).
			@memset(sum, 0);
			@memset(mass, 0);
			var b: usize = 0;
			for (logs, weight.items, uniq_code) |l, w, *code| {
				while (b + 1 < bins and @abs(centers[b + 1] - l) <= @abs(centers[b] - l)) b += 1;
				code.* = b;
				sum[b] += w * l;
				mass[b] += w;
			}
			for (centers, sum, mass) |*c, s, m| if (m > 0) {
				c.* = s / m;
			};
			std.mem.sort(f64, centers, {}, std.sort.asc(f64));
		}
		// Final assignment against the final centers.
		var b: usize = 0;
		for (logs, uniq_code) |l, *code| {
			while (b + 1 < bins and @abs(centers[b + 1] - l) <= @abs(centers[b] - l)) b += 1;
			code.* = b;
		}
		for (book, centers) |*e, c| e.* = @as(u32, @bitCast(@as(f32, @floatCast(@exp(c)))));
	}
	const codes = try arena.alloc(u64, values.len);
	for (values, codes) |v, *c| {
		const i = std.sort.lowerBound(f64, uniq.items, v, struct {
			fn order(key: f64, item: f64) std.math.Order {
				return std.math.order(key, item);
			}
		}.order);
		c.* = uniq_code[i];
	}
	return .{ .codes = codes, .book = book };
}

const LevelData = struct {
	labels: []u64 = &.{},
	child_start: []u64 = &.{},
	event_start: []u64,
	ctx_values: []u64,
	ev_classes: []u64,
	ev_values: []u64,
	ctx_book: []u64 = &.{},
	ev_book: []u64 = &.{},
};

/// Serializes `counts` (already pruned) and the lexicon's word hashes
/// (lm.Lexicon.words keys) with the letter and case-fold tables into one file.
pub fn build(allocator: Allocator, counts: *const Counts, words: []const u64, letter: []const bool, fold: []const u32, options: BuildOptions) ![]u8 {
	const order = counts.order;
	const classes = counts.classes;
	std.debug.assert(letter.len == classes and fold.len == classes and options.value_bits <= 16);
	var arena_state = std.heap.ArenaAllocator.init(allocator);
	defer arena_state.deinit();
	const arena = arena_state.allocator();
	const discount: f64 = 0.75;

	var levels: [max_order]LevelData = undefined;
	var prev_index: std.AutoHashMapUnmanaged(u64, u32) = .empty;
	var prev_count: usize = 0;
	for (0..order) |k| {
		const shift: u6 = @intCast(class_bits * k);
		const ctx_mask: u64 = if (k == 0) 0 else (@as(u64, 1) << shift) - 1;
		// Contexts of this level whose shorter suffix (parent) exists.
		const Node = struct { parent: u32, label: u32, key: u64 };
		var seen: std.AutoHashMapUnmanaged(u64, void) = .empty;
		var nodes: std.ArrayList(Node) = .empty;
		var it = counts.grams[k].keyIterator();
		while (it.next()) |key| {
			const ctx = key.* & ctx_mask;
			if ((try seen.getOrPut(arena, ctx)).found_existing) continue;
			if (k == 0) {
				try nodes.append(arena, .{ .parent = 0, .label = 0, .key = 0 });
			} else if (prev_index.get(ctx >> class_bits)) |parent| {
				try nodes.append(arena, .{ .parent = parent, .label = @intCast(ctx & class_mask), .key = ctx });
			}
		}
		std.mem.sort(Node, nodes.items, {}, struct {
			fn less(_: void, a: Node, b: Node) bool {
				return if (a.parent != b.parent) a.parent < b.parent else a.label < b.label;
			}
		}.less);
		var index: std.AutoHashMapUnmanaged(u64, u32) = .empty;
		for (nodes.items, 0..) |node, i| try index.put(arena, node.key, @intCast(i));
		var labels: []u64 = &.{};
		// The previous level's child ranges.
		if (k > 0) {
			const starts = try arena.alloc(u64, prev_count + 1);
			@memset(starts, 0);
			for (nodes.items) |node| starts[node.parent + 1] += 1;
			for (1..starts.len) |i| starts[i] += starts[i - 1];
			levels[k - 1].child_start = starts;
			const l2 = try arena.alloc(u64, nodes.items.len);
			for (l2, nodes.items) |*l, node| l.* = node.label;
			labels = l2;
		}
		// Events, by (context node, class).
		const Ev = struct { node: u32, class: u32, count: u32 };
		var events: std.ArrayList(Ev) = .empty;
		var git = counts.grams[k].iterator();
		while (git.next()) |e| {
			const node = index.get(e.key_ptr.* & ctx_mask) orelse continue;
			try events.append(arena, .{ .node = node, .class = @intCast(e.key_ptr.* >> shift), .count = e.value_ptr.* });
		}
		std.mem.sort(Ev, events.items, {}, struct {
			fn less(_: void, a: Ev, b: Ev) bool {
				return if (a.node != b.node) a.node < b.node else a.class < b.class;
			}
		}.less);
		const n_ctx = nodes.items.len;
		const event_start = try arena.alloc(u64, n_ctx + 1);
		const totals = try arena.alloc(u64, n_ctx);
		@memset(event_start, 0);
		@memset(totals, 0);
		const ev_classes = try arena.alloc(u64, events.items.len);
		const ev_counts = try arena.alloc(u64, events.items.len);
		for (events.items, ev_classes, ev_counts) |e, *c, *v| {
			event_start[e.node + 1] += 1;
			totals[e.node] += e.count;
			c.* = e.class;
			v.* = e.count;
		}
		for (1..event_start.len) |i| event_start[i] += event_start[i - 1];
		levels[k] = .{ .labels = labels, .event_start = event_start, .ctx_values = totals, .ev_classes = ev_classes, .ev_values = ev_counts };
		if (options.value_bits > 0) {
			const shares = try arena.alloc(f64, events.items.len);
			for (shares, events.items) |*s, e| s.* = (@as(f64, @floatFromInt(e.count)) - discount) / @as(f64, @floatFromInt(totals[e.node]));
			const weights = try arena.alloc(f64, n_ctx);
			for (weights, 0..) |*w, i| w.* = discount * @as(f64, @floatFromInt(event_start[i + 1] - event_start[i])) / @as(f64, @floatFromInt(totals[i]));
			const ev_q = try quantize(arena, shares, options.value_bits);
			const ctx_q = try quantize(arena, weights, options.value_bits);
			levels[k].ev_values = ev_q.codes;
			levels[k].ev_book = ev_q.book;
			levels[k].ctx_values = ctx_q.codes;
			levels[k].ctx_book = ctx_q.book;
		}
		prev_index = index;
		prev_count = n_ctx;
	}

	// Lexicon: (bucket, remainder) pairs of the word hashes, sorted, deduplicated.
	const log_words: u8 = if (words.len <= 1) 0 else widthFor(words.len - 1);
	var bucket_bits: u8 = @min(log_words -| 4, 26);
	var remainder_bits: u8 = @min(options.remainder_bits, max_width);
	if (options.remainder_bits >= 64 - bucket_bits) {
		bucket_bits = @max(bucket_bits, 64 - max_width);
		remainder_bits = 64 - bucket_bits;
	}
	const pairs = try arena.alloc(u64, words.len);
	for (words, pairs) |h, *p| p.* = quotient(h, bucket_bits, remainder_bits).packed_pair;
	std.mem.sort(u64, pairs, {}, std.sort.asc(u64));
	var unique: std.ArrayList(u64) = .empty;
	for (pairs) |p| if (unique.items.len == 0 or unique.items[unique.items.len - 1] != p) try unique.append(arena, p);
	const buckets = try arena.alloc(u64, (@as(usize, 1) << @intCast(bucket_bits)) + 1);
	@memset(buckets, 0);
	const remainders = try arena.alloc(u64, unique.items.len);
	const rem_mask: u64 = lowMask(remainder_bits);
	for (unique.items, remainders) |p, *r| {
		buckets[(p >> @intCast(remainder_bits)) + 1] += 1;
		r.* = p & rem_mask;
	}
	for (1..buckets.len) |i| buckets[i] += buckets[i - 1];

	var out: std.ArrayList(u8) = .empty;
	errdefer out.deinit(allocator);
	try out.appendNTimes(allocator, 0, header_len);
	const letter_values = try arena.alloc(u64, classes);
	const fold_values = try arena.alloc(u64, classes);
	for (letter, fold, letter_values, fold_values) |l, f, *lv, *fv| {
		lv.* = @intFromBool(l);
		fv.* = f;
	}
	try putArray(allocator, &out, letter_values, 1);
	try putArray(allocator, &out, fold_values, class_bits);
	for (levels[0..order], 0..) |level, k| {
		if (k > 0) try putArray(allocator, &out, level.labels, class_bits);
		if (k + 1 < order) try putArray(allocator, &out, level.child_start, widthFor(level.child_start[level.child_start.len - 1]));
		try putArray(allocator, &out, level.event_start, widthFor(level.event_start[level.event_start.len - 1]));
		try putArray(allocator, &out, level.ctx_values, if (options.value_bits > 0) options.value_bits else widthFor(maxOf(level.ctx_values)));
		try putArray(allocator, &out, level.ev_classes, class_bits);
		try putArray(allocator, &out, level.ev_values, if (options.value_bits > 0) options.value_bits else widthFor(maxOf(level.ev_values)));
		if (options.value_bits > 0) {
			try putArray(allocator, &out, level.ctx_book, 32);
			try putArray(allocator, &out, level.ev_book, 32);
		}
	}
	try putArray(allocator, &out, buckets, widthFor(buckets[buckets.len - 1]));
	try putArray(allocator, &out, remainders, remainder_bits);

	const bytes = try out.toOwnedSlice(allocator);
	@memcpy(bytes[0..8], magic);
	std.mem.writeInt(u32, bytes[Off.version..][0..4], version, .little);
	std.mem.writeInt(u32, bytes[Off.order..][0..4], @intCast(order), .little);
	std.mem.writeInt(u32, bytes[Off.classes..][0..4], @intCast(classes), .little);
	std.mem.writeInt(u32, bytes[Off.value_bits..][0..4], options.value_bits, .little);
	std.mem.writeInt(u64, bytes[Off.discount..][0..8], @bitCast(discount), .little);
	std.mem.writeInt(u32, bytes[Off.bucket_bits..][0..4], bucket_bits, .little);
	std.mem.writeInt(u32, bytes[Off.remainder_bits..][0..4], remainder_bits, .little);
	std.mem.writeInt(u64, bytes[Off.payload_len..][0..8], bytes.len - header_len, .little);
	seal(bytes);
	return bytes;
}

fn maxOf(values: []const u64) u64 {
	var m: u64 = 0;
	for (values) |v| m = @max(m, v);
	return m;
}

/// A word hash split into its bucket (top bits) and stored remainder (next
/// bits); packed_pair is bucket << remainder_bits | remainder.
fn quotient(hash: u64, bucket_bits: u8, remainder_bits: u8) struct { bucket: u64, remainder: u64, packed_pair: u64 } {
	const used = bucket_bits + remainder_bits;
	const top = if (used == 0) 0 else hash >> @intCast(64 - used);
	const rem_mask: u64 = lowMask(remainder_bits);
	return .{ .bucket = if (remainder_bits >= 64) 0 else top >> @intCast(remainder_bits), .remainder = top & rem_mask, .packed_pair = top };
}

/// Recomputes the header checksum after the payload was edited (tests, tools).
pub fn seal(bytes: []u8) void {
	std.mem.writeInt(u64, bytes[Off.checksum..][0..8], std.hash.Wyhash.hash(checksum_seed, bytes[header_len..]), .little);
}

/// A read-only view of one packed array inside the file's bytes.
const Packed = struct {
	data: []const u8 = &.{},
	count: usize = 0,
	width: u8 = 0,

	fn get(self: Packed, i: usize) u64 {
		if (self.width == 0) return 0;
		const bit = i * self.width;
		const word = std.mem.readInt(u64, self.data[bit / 8 ..][0..8], .little);
		return (word >> @intCast(bit & 7)) & lowMask(self.width);
	}

	/// Index of `key` in the sorted range [lo, hi), if present.
	fn find(self: Packed, lo: usize, hi: usize, key: u64) ?usize {
		var a = lo;
		var b = hi;
		while (a < b) {
			const mid = a + (b - a) / 2;
			if (self.get(mid) < key) a = mid + 1 else b = mid;
		}
		return if (a < hi and self.get(a) == key) a else null;
	}

	/// Non-decreasing from 0 to `last`.
	fn isOffsets(self: Packed, last: usize) bool {
		if (self.count == 0 or self.get(0) != 0 or self.get(self.count - 1) != last) return false;
		var prev: u64 = 0;
		for (1..self.count) |i| {
			const v = self.get(i);
			if (v < prev) return false;
			prev = v;
		}
		return true;
	}

	/// Each range [offsets[i], offsets[i+1]) strictly increasing and in [min, limit).
	fn rangesAscending(self: Packed, offsets: Packed, min: u64, limit: u64) bool {
		for (0..offsets.count -| 1) |i| {
			const lo = offsets.get(i);
			const hi = offsets.get(i + 1);
			var prev: ?u64 = null;
			for (lo..hi) |j| {
				const v = self.get(j);
				if (v < min or v >= limit) return false;
				if (prev) |p| if (v <= p) return false;
				prev = v;
			}
		}
		return true;
	}
};

const Cursor = struct {
	bytes: []const u8,
	at: usize = 0,

	fn take(self: *Cursor, count: ?usize, width: ?u8) LoadError!Packed {
		if (self.bytes.len - self.at < 16) return error.Malformed;
		const head = self.bytes[self.at..][0..16];
		const n = std.mem.readInt(u64, head[0..8], .little);
		const w = head[8];
		for (head[9..16]) |z| if (z != 0) return error.Malformed;
		if (w > max_width) return error.Malformed;
		if (count) |c| if (n != c) return error.Malformed;
		if (width) |want| if (w != want) return error.Malformed;
		// Bound n before multiplying: every value needs a bit unless width is 0.
		if (n > self.bytes.len * 8) return error.Malformed;
		const len = dataBytes(n, w);
		if (self.bytes.len - self.at - 16 < len) return error.Malformed;
		const p: Packed = .{ .data = self.bytes[self.at + 16 ..][0..@intCast(len)], .count = @intCast(n), .width = w };
		self.at += 16 + @as(usize, @intCast(len));
		return p;
	}
};

const Level = struct {
	contexts: usize = 0,
	labels: Packed = .{},
	child_start: Packed = .{},
	event_start: Packed = .{},
	ctx_values: Packed = .{},
	ev_classes: Packed = .{},
	ev_values: Packed = .{},
	ctx_book: Packed = .{},
	ev_book: Packed = .{},
};

pub const Model = struct {
	order: usize,
	classes: usize,
	value_bits: u8,
	discount: f64,
	letter: Packed,
	fold: Packed,
	levels: [max_order]Level,
	buckets: Packed,
	remainders: Packed,
	bucket_bits: u8,
	remainder_bits: u8,

	/// Views `bytes` (which must outlive the model) after checking the header,
	/// checksum and every structural invariant the queries rely on, so any file
	/// that loads is safe to query. O(file size), no allocation.
	pub fn load(bytes: []const u8) LoadError!Model {
		if (bytes.len < header_len) return error.Truncated;
		if (!std.mem.eql(u8, bytes[0..8], magic)) return error.BadMagic;
		const r32 = struct {
			fn at(b: []const u8, off: usize) u32 {
				return std.mem.readInt(u32, b[off..][0..4], .little);
			}
		}.at;
		if (r32(bytes, Off.version) != version) return error.UnsupportedVersion;
		const payload_len = std.mem.readInt(u64, bytes[Off.payload_len..][0..8], .little);
		if (payload_len > bytes.len - header_len) return error.Truncated;
		if (payload_len < bytes.len - header_len) return error.Malformed;
		if (std.mem.readInt(u64, bytes[Off.checksum..][0..8], .little) != std.hash.Wyhash.hash(checksum_seed, bytes[header_len..])) return error.BadChecksum;
		for (bytes[56..header_len]) |z| if (z != 0) return error.Malformed;
		const order = r32(bytes, Off.order);
		const classes = r32(bytes, Off.classes);
		const value_bits = r32(bytes, Off.value_bits);
		const discount: f64 = @bitCast(std.mem.readInt(u64, bytes[Off.discount..][0..8], .little));
		const bucket_bits = r32(bytes, Off.bucket_bits);
		const remainder_bits = r32(bytes, Off.remainder_bits);
		if (order < 1 or order > max_order or classes < 2 or classes > 1 << class_bits or value_bits > 16) return error.Malformed;
		if (!(discount > 0 and discount < 1) or bucket_bits > 26 or remainder_bits > max_width or bucket_bits + remainder_bits > 64) return error.Malformed;

		var cur: Cursor = .{ .bytes = bytes[header_len..] };
		var m: Model = .{
			.order = order,
			.classes = classes,
			.value_bits = @intCast(value_bits),
			.discount = discount,
			.letter = try cur.take(classes, 1),
			.fold = try cur.take(classes, class_bits),
			.levels = @splat(.{}),
			.buckets = undefined,
			.remainders = undefined,
			.bucket_bits = @intCast(bucket_bits),
			.remainder_bits = @intCast(remainder_bits),
		};
		for (0..classes) |c| if (m.fold.get(c) >= classes) return error.Malformed;
		const quantized = value_bits > 0;
		const book_len = @as(usize, 1) << @intCast(value_bits);
		for (0..order) |k| {
			const level = &m.levels[k];
			if (k > 0) level.labels = try cur.take(null, class_bits);
			if (k + 1 < order) level.child_start = try cur.take(null, null);
			level.event_start = try cur.take(null, null);
			level.ctx_values = try cur.take(null, null);
			level.contexts = level.ctx_values.count;
			level.ev_classes = try cur.take(null, class_bits);
			level.ev_values = try cur.take(level.ev_classes.count, null);
			if (quantized) {
				if (level.ctx_values.width > value_bits or level.ev_values.width > value_bits) return error.Malformed;
				level.ctx_book = try cur.take(book_len, 32);
				level.ev_book = try cur.take(book_len, 32);
				for (0..book_len) |i| for ([_]Packed{ level.ctx_book, level.ev_book }) |book| {
					const v: f32 = @bitCast(@as(u32, @intCast(book.get(i))));
					if (!(v >= 0 and v <= 1)) return error.Malformed;
				};
			}
			if (k == 0 and level.contexts > 1) return error.Malformed;
			if (k > 0 and level.labels.count != level.contexts) return error.Malformed;
			if (level.event_start.count != level.contexts + 1 or !level.event_start.isOffsets(level.ev_classes.count)) return error.Malformed;
			if (!level.ev_classes.rangesAscending(level.event_start, 1, classes)) return error.Malformed;
			for (0..level.contexts) |i| {
				if (level.event_start.get(i) == level.event_start.get(i + 1)) return error.Malformed;
				if (!quantized and level.ctx_values.get(i) == 0) return error.Malformed;
			}
			if (k > 0) {
				const parent = &m.levels[k - 1];
				if (parent.child_start.count != parent.contexts + 1 or !parent.child_start.isOffsets(level.contexts)) return error.Malformed;
				if (!level.labels.rangesAscending(parent.child_start, 0, classes)) return error.Malformed;
			}
		}
		m.buckets = try cur.take((@as(usize, 1) << @intCast(bucket_bits)) + 1, null);
		m.remainders = try cur.take(null, null);
		if (m.remainders.width > remainder_bits) return error.Malformed;
		if (!m.buckets.isOffsets(m.remainders.count)) return error.Malformed;
		if (!m.remainders.rangesAscending(m.buckets, 0, std.math.maxInt(u64))) return error.Malformed;
		if (cur.at != cur.bytes.len) return error.Malformed;
		return m;
	}

	/// P(class | context), as lm.NGram.probability (bit for bit when exact):
	/// walk the reversed-context trie one older class per level, interpolating
	/// each level's discounted share with the lower-order estimate.
	pub fn probability(self: *const Model, context: []const u32, class: u32) f64 {
		const usable = context[context.len - @min(context.len, self.order - 1) ..];
		var p: f64 = 1 / @as(f64, @floatFromInt(self.classes - 1));
		if (self.levels[0].contexts == 0) return p;
		var node: usize = 0;
		var k: usize = 0;
		while (true) {
			const level = &self.levels[k];
			const lo = level.event_start.get(node);
			const hi = level.event_start.get(node + 1);
			const found = level.ev_classes.find(lo, hi, class);
			if (self.value_bits == 0) {
				const count: f64 = @floatFromInt(if (found) |i| level.ev_values.get(i) else 0);
				const total: f64 = @floatFromInt(level.ctx_values.get(node));
				const distinct: f64 = @floatFromInt(hi - lo);
				p = @max(count - self.discount, 0) / total + self.discount * distinct / total * p;
			} else {
				const share: f64 = if (found) |i| bookValue(level.ev_book, level.ev_values.get(i)) else 0;
				p = share + bookValue(level.ctx_book, level.ctx_values.get(node)) * p;
			}
			k += 1;
			if (k > usable.len) break;
			const next = usable[usable.len - k];
			node = self.levels[k].labels.find(level.child_start.get(node), level.child_start.get(node + 1), next) orelse break;
		}
		return p;
	}

	fn bookValue(book: Packed, code: u64) f64 {
		return @as(f32, @bitCast(@as(u32, @intCast(book.get(code)))));
	}

	pub fn isLetter(self: *const Model, class: u32) bool {
		return class < self.classes and self.letter.get(class) == 1;
	}

	/// Case-folded word membership (lm.Lexicon.containsWord's hash; fold values
	/// hashed as little-endian u32, the in-memory layout on every target).
	pub fn containsWord(self: *const Model, word: []const u32) bool {
		var h = std.hash.Wyhash.init(0);
		for (word) |c| {
			if (c >= self.classes) return false;
			var buf: [4]u8 = undefined;
			std.mem.writeInt(u32, &buf, @intCast(self.fold.get(c)), .little);
			h.update(&buf);
		}
		const q = quotient(h.final(), self.bucket_bits, self.remainder_bits);
		return self.remainders.find(self.buckets.get(q.bucket), self.buckets.get(q.bucket + 1), q.remainder) != null;
	}

	pub fn trailingWord(self: *const Model, labels: []const u32) []const u32 {
		return lm.trailingLetters(self, labels);
	}

	pub fn wordScore(self: *const Model, word: []const u32, options: lm.BeamOptions) f64 {
		if (word.len < options.min_word_length) return 0;
		return lm.lettersScore(word.len, self.containsWord(word), options);
	}

	/// Payload bytes by role (a size breakdown for reports).
	pub fn sectionBytes(self: *const Model) struct { classes: usize, offsets: usize, values: usize, lexicon: usize } {
		var s: @TypeOf(self.sectionBytes()) = .{ .classes = 0, .offsets = 0, .values = 0, .lexicon = self.buckets.data.len + self.remainders.data.len + self.letter.data.len + self.fold.data.len };
		for (self.levels[0..self.order]) |l| {
			s.classes += l.labels.data.len + l.ev_classes.data.len;
			s.offsets += l.child_start.data.len + l.event_start.data.len;
			s.values += l.ctx_values.data.len + l.ev_values.data.len + l.ctx_book.data.len + l.ev_book.data.len;
		}
		return s;
	}

	/// Stored n-grams across all orders (a size measure, as lm.NGram.entries).
	pub fn entries(self: *const Model) usize {
		var n: usize = 0;
		for (self.levels[0..self.order]) |l| n += l.ev_classes.count;
		return n;
	}
};

const testing = std.testing;

/// A small Markov-ish class sequence with repeated structure, so pruning and
/// every trie level have work to do.
fn sampleText(allocator: Allocator, seed: u64, len: usize, classes: u32) ![]u32 {
	var prng = std.Random.DefaultPrng.init(seed);
	const r = prng.random();
	const out = try allocator.alloc(u32, len);
	var prev: u32 = 1;
	for (out) |*c| {
		c.* = if (r.uintLessThan(u32, 3) == 0) 1 + r.uintLessThan(u32, classes - 1) else 1 + (prev * 7 + r.uintLessThan(u32, 2)) % (classes - 1);
		prev = c.*;
	}
	return out;
}

const Fixture = struct {
	ngram: lm.NGram,
	counts: Counts,
	lexicon: lm.Lexicon,
	text: []u32,
	letter: []bool,
	fold: []u32,

	fn init(allocator: Allocator, order: usize, min_count: u32) !Fixture {
		return initSized(allocator, order, min_count, 3000);
	}

	fn initSized(allocator: Allocator, order: usize, min_count: u32, len: usize) !Fixture {
		const classes = 12;
		var f: Fixture = .{ .ngram = lm.NGram.init(order, classes), .counts = Counts.init(order, classes), .lexicon = undefined, .text = try sampleText(allocator, 11, len, classes), .letter = try allocator.alloc(bool, classes), .fold = try allocator.alloc(u32, classes) };
		// Classes 1..8 are letters, 5..8 fold to 1..4; 9..11 separate words.
		for (f.letter, f.fold, 0..) |*l, *fo, c| {
			l.* = c >= 1 and c <= 8;
			fo.* = if (c >= 5 and c <= 8) @intCast(c - 4) else @intCast(c);
		}
		f.lexicon = lm.Lexicon.init(f.letter, f.fold);
		// Train in runs split at class 11, as the corpus trainer splits at unknowns.
		var start: usize = 0;
		for (0..f.text.len + 1) |i| {
			if (i < f.text.len and f.text[i] != 11) continue;
			try f.ngram.train(allocator, f.text[start..i]);
			try f.counts.train(allocator, f.text[start..i]);
			try f.lexicon.addText(allocator, f.text[start..i]);
			start = i + 1;
		}
		if (min_count > 1) {
			try f.ngram.prune(allocator, min_count);
			try f.counts.prune(allocator, min_count);
		}
		return f;
	}

	fn deinit(self: *Fixture, allocator: Allocator) void {
		self.ngram.deinit(allocator);
		self.counts.deinit(allocator);
		self.lexicon.deinit(allocator);
		allocator.free(self.text);
		allocator.free(self.letter);
		allocator.free(self.fold);
	}

	fn words(self: *const Fixture, allocator: Allocator) ![]u64 {
		const out = try allocator.alloc(u64, self.lexicon.words.count());
		var it = self.lexicon.words.keyIterator();
		var i: usize = 0;
		while (it.next()) |k| : (i += 1) out[i] = k.*;
		return out;
	}

	fn file(self: *const Fixture, allocator: Allocator, options: BuildOptions) ![]u8 {
		const w = try self.words(allocator);
		defer allocator.free(w);
		return build(allocator, &self.counts, w, self.letter, self.fold, options);
	}
};

/// Contexts to probe: every corpus position's trailing context (all lengths up
/// to order - 1), plus random ones that the corpus never contains.
fn forEachProbe(f: *const Fixture, order: usize, ctx: anytype, comptime check: fn (@TypeOf(ctx), []const u32, u32) anyerror!void) !void {
	var prng = std.Random.DefaultPrng.init(5);
	var random_ctx: [max_order]u32 = undefined;
	for (0..f.text.len) |i| {
		for (0..order) |k| {
			if (k > i) break;
			for (0..12) |c| try check(ctx, f.text[i - k .. i], @intCast(c));
		}
		const n = prng.random().uintLessThan(usize, order);
		for (random_ctx[0..n]) |*c| c.* = prng.random().uintLessThan(u32, 12);
		for (0..12) |c| try check(ctx, random_ctx[0..n], @intCast(c));
	}
}

test "an exact file reproduces the in-memory model's probabilities bit for bit" {
	for ([_]usize{ 1, 3, 5 }) |order| for ([_]u32{ 1, 2, 4 }) |min_count| {
		var f = try Fixture.init(testing.allocator, order, min_count);
		defer f.deinit(testing.allocator);
		const bytes = try f.file(testing.allocator, .{});
		defer testing.allocator.free(bytes);
		const model = try Model.load(bytes);
		try testing.expectEqual(order, model.order);
		try testing.expectEqual(@as(usize, 12), model.classes);
		const Ctx = struct {
			model: *const Model,
			ngram: *const lm.NGram,
			fn check(self: @This(), context: []const u32, class: u32) !void {
				const want = self.ngram.probability(context, class);
				const got = self.model.probability(context, class);
				try testing.expectEqual(@as(u64, @bitCast(want)), @as(u64, @bitCast(got)));
			}
		};
		try forEachProbe(&f, order, Ctx{ .model = &model, .ngram = &f.ngram }, Ctx.check);
	};
}

test "quantized files stay within a stated log-probability tolerance" {
	// Stated tolerances (log-probability error against the exact model over
	// every probe of the fixture; measured 0.087 / 0.0008 and 0.53 / 0.020):
	// 8-bit at most 0.1 nats, 0.002 on average; 4-bit 0.6 and 0.03.
	const cases = [_]struct { bits: u8, max: f64, mean: f64 }{ .{ .bits = 8, .max = 0.1, .mean = 0.002 }, .{ .bits = 4, .max = 0.6, .mean = 0.03 } };
	for (cases) |case| {
		var f = try Fixture.initSized(testing.allocator, 4, 2, 40000);
		defer f.deinit(testing.allocator);
		const bytes = try f.file(testing.allocator, .{ .value_bits = case.bits });
		defer testing.allocator.free(bytes);
		const model = try Model.load(bytes);
		// More distinct shares than codes, so the binning is lossy.
		try testing.expect(try distinctShares(testing.allocator, &f.counts, 3) > @as(usize, 1) << @intCast(case.bits));
		const Stats = struct { max: f64 = 0, sum: f64 = 0, n: usize = 0 };
		var stats: Stats = .{};
		const Ctx = struct {
			model: *const Model,
			ngram: *const lm.NGram,
			stats: *Stats,
			fn check(self: @This(), context: []const u32, class: u32) !void {
				if (class == 0) return;
				const err = @abs(@log(self.ngram.probability(context, class)) - @log(self.model.probability(context, class)));
				self.stats.max = @max(self.stats.max, err);
				self.stats.sum += err;
				self.stats.n += 1;
			}
		};
		try forEachProbe(&f, 4, Ctx{ .model = &model, .ngram = &f.ngram, .stats = &stats }, Ctx.check);
		const mean = stats.sum / @as(f64, @floatFromInt(stats.n));
		try testing.expect(stats.max <= case.max);
		try testing.expect(mean <= case.mean);
	}
}

test "the lexicon matches in-memory membership with full hash bits and never loses a word with fewer" {
	var f = try Fixture.init(testing.allocator, 3, 1);
	defer f.deinit(testing.allocator);
	for ([_]u8{ 64, 16, 4 }) |bits| {
		const bytes = try f.file(testing.allocator, .{ .remainder_bits = bits });
		defer testing.allocator.free(bytes);
		const model = try Model.load(bytes);
		for (0..12) |c| try testing.expectEqual(f.letter[c], model.isLetter(@intCast(c)));
		// Every letter run of the text (known words) and random runs (mostly unknown).
		var prng = std.Random.DefaultPrng.init(3);
		var word: [6]u32 = undefined;
		var false_hits: usize = 0;
		for (0..2000) |_| {
			const n = 1 + prng.random().uintLessThan(usize, word.len);
			for (word[0..n]) |*c| c.* = 1 + prng.random().uintLessThan(u32, 8);
			const want = f.lexicon.containsWord(word[0..n]);
			const got = model.containsWord(word[0..n]);
			if (want) try testing.expect(got);
			if (got and !want) false_hits += 1;
			if (bits == 64) try testing.expectEqual(want, got);
		}
		if (bits == 16) try testing.expect(false_hits <= 2);
		var start: usize = 0;
		for (0..f.text.len + 1) |i| {
			if (i < f.text.len and f.letter[f.text[i]]) continue;
			if (i > start) try testing.expect(model.containsWord(f.text[start..i]));
			start = i + 1;
		}
	}
}

test "beam search over a loaded exact file decodes exactly like the in-memory model" {
	var f = try Fixture.init(testing.allocator, 4, 2);
	defer f.deinit(testing.allocator);
	const bytes = try f.file(testing.allocator, .{ .remainder_bits = 64 });
	defer testing.allocator.free(bytes);
	const model = try Model.load(bytes);
	var prng = std.Random.DefaultPrng.init(9);
	const classes = 12;
	const frames = 14;
	var entries: [frames * classes]lm.Entry = undefined;
	var ends: [frames]u32 = undefined;
	for (0..40) |_| {
		for (0..frames) |t| {
			for (0..classes) |c| entries[t * classes + c] = .{ .class = @intCast(c), .log_prob = -@abs(prng.random().floatNorm(f32)) * 3 };
			ends[t] = @intCast((t + 1) * classes);
		}
		const options: lm.BeamOptions = .{ .width = 6, .lm_weight = 0.5, .insertion_bonus = 0.25, .word_bonus = 0.2, .unknown_penalty = 0.1, .min_word_length = 2 };
		const slots: lm.Slots = .{ .entries = &entries, .ends = &ends };
		const mem = try lm.beamSearchLattice(testing.allocator, slots, classes, &f.ngram, &f.lexicon, options);
		defer testing.allocator.free(mem);
		const loaded = try lm.beamSearchLatticeWith(testing.allocator, slots, classes, @as(?*const Model, &model), @as(?*const Model, &model), options);
		defer testing.allocator.free(loaded);
		try testing.expectEqualSlices(u32, mem, loaded);
	}
}

test "building is deterministic and independent of hash-map and word order" {
	var f = try Fixture.init(testing.allocator, 4, 2);
	defer f.deinit(testing.allocator);
	const w = try f.words(testing.allocator);
	defer testing.allocator.free(w);
	const a = try build(testing.allocator, &f.counts, w, f.letter, f.fold, .{ .value_bits = 8 });
	defer testing.allocator.free(a);
	std.mem.reverse(u64, w);
	const b = try build(testing.allocator, &f.counts, w, f.letter, f.fold, .{ .value_bits = 8 });
	defer testing.allocator.free(b);
	try testing.expectEqualSlices(u8, a, b);
}

test "malformed files are rejected: truncation, magic, version, checksum" {
	var f = try Fixture.init(testing.allocator, 3, 2);
	defer f.deinit(testing.allocator);
	const bytes = try f.file(testing.allocator, .{ .value_bits = 4 });
	defer testing.allocator.free(bytes);
	_ = try Model.load(bytes);
	try testing.expectError(error.Truncated, Model.load(""));
	for (0..bytes.len) |n| try testing.expect(std.meta.isError(Model.load(bytes[0..n])));
	const copy = try testing.allocator.dupe(u8, bytes);
	defer testing.allocator.free(copy);
	copy[0] ^= 1;
	try testing.expectError(error.BadMagic, Model.load(copy));
	copy[0] ^= 1;
	copy[8] +%= 1;
	try testing.expectError(error.UnsupportedVersion, Model.load(copy));
	copy[8] -%= 1;
	copy[header_len + 20] ^= 0x40;
	try testing.expectError(error.BadChecksum, Model.load(copy));
	// Trailing garbage is not a valid file either.
	const longer = try std.mem.concat(testing.allocator, u8, &.{ bytes, "x" });
	defer testing.allocator.free(longer);
	try testing.expect(std.meta.isError(Model.load(longer)));
}

test "every single-byte corruption with a resealed checksum is rejected or stays safe to query" {
	// Structural validation at load must make any accepted file memory-safe:
	// queries on whatever loads must not read out of bounds (ReleaseSafe panics).
	var f = try Fixture.init(testing.allocator, 3, 2);
	defer f.deinit(testing.allocator);
	for ([_]u8{ 0, 4 }) |bits| {
		const bytes = try f.file(testing.allocator, .{ .value_bits = bits });
		defer testing.allocator.free(bytes);
		const copy = try testing.allocator.dupe(u8, bytes);
		defer testing.allocator.free(copy);
		var rejected: usize = 0;
		for (header_len..bytes.len) |i| {
			for ([_]u8{ 0x01, 0x80, 0xFF }) |flip| {
				@memcpy(copy, bytes);
				copy[i] ^= flip;
				seal(copy);
				const model = Model.load(copy) catch {
					rejected += 1;
					continue;
				};
				for (0..f.text.len - 2) |p| for (0..13) |c| {
					_ = model.probability(f.text[p .. p + 2], @intCast(c));
				};
				_ = model.containsWord(f.text[0..3]);
			}
		}
		try testing.expect(rejected > 0);
	}
}

/// Distinct event shares (count - D) / total among level k's events.
fn distinctShares(allocator: Allocator, counts: *const Counts, k: usize) !usize {
	var totals: std.AutoHashMapUnmanaged(u64, u64) = .empty;
	defer totals.deinit(allocator);
	const mask = (@as(u64, 1) << @intCast(class_bits * k)) - 1;
	var it = counts.grams[k].iterator();
	while (it.next()) |e| {
		const t = try totals.getOrPut(allocator, e.key_ptr.* & mask);
		if (!t.found_existing) t.value_ptr.* = 0;
		t.value_ptr.* += e.value_ptr.*;
	}
	var seen: std.AutoHashMapUnmanaged(u64, void) = .empty;
	defer seen.deinit(allocator);
	it = counts.grams[k].iterator();
	while (it.next()) |e| {
		const share = (@as(f64, @floatFromInt(e.value_ptr.*)) - 0.75) / @as(f64, @floatFromInt(totals.get(e.key_ptr.* & mask).?));
		try seen.put(allocator, @bitCast(share), {});
	}
	return seen.count();
}
