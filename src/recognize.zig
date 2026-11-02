//! Recognition-side preprocessing shared by training and inference, so the
//! model always sees identically prepared input.
const std = @import("std");
const Gray = @import("image.zig").Gray;

/// Input height of the 32-pixel architectures (ids 1-3, 11-16). A model reads
/// lines at its own architecture's height, model.inputHeight.
pub const default_line_height: u32 = 32;

/// Convert gray pixels (0 = black) to ink intensities in [0, 1] (1 = ink),
/// stretching each line's darkest pixel to 1 and lightest to 0. A flat image
/// (no contrast) becomes all zeros.
pub fn inkFromGray(comptime T: type, image: Gray, out: []T) void {
	const darkest = std.mem.min(u8, image.pixels);
	const lightest = std.mem.max(u8, image.pixels);
	if (darkest == lightest) {
		@memset(out[0..image.pixels.len], 0);
		return;
	}
	const range: T = @floatFromInt(lightest - darkest);
	for (image.pixels, out[0..image.pixels.len]) |p, *o| o.* = @as(T, @floatFromInt(lightest - p)) / range;
}

const image_mod = @import("image.zig");
const model = @import("nn/model.zig");
const ctc = @import("nn/ctc.zig");
const charset = @import("charset.zig");
const Allocator = std.mem.Allocator;

/// Architecture id 1: the default 32-pixel recognizer over the current alphabet.
pub const default_architecture = model.defaultArchitecture(charset.class_count);
pub const default_architecture_id: u16 = 1;

pub const dense_architecture = model.denseFramesArchitecture(charset.class_count);
pub const dense_architecture_id: u16 = 2;

pub const wide_context_architecture = model.wideContextArchitecture(charset.class_count);
pub const wide_context_architecture_id: u16 = 3;

/// Scaling sweep (ids 11-16): the default layout at 0.5x, 0.75x, 1.5x and 2x
/// widths, and with four temporal convolutions at 1x and 1.5x widths; ids 17
/// and 18 are the 1.5x widths reading 48- and 64-pixel lines.
const sweep = struct {
	fn arch(comptime m: f32, comptime temporal_layers: usize) [16 + 2 * temporal_layers]model.Layer {
		return tall(m, temporal_layers, 2);
	}
	/// rows: feature rows folded after the pools, 2 for 32-pixel lines, 3 for 48, 4 for 64.
	fn tall(comptime m: f32, comptime temporal_layers: usize, comptime rows: usize) [16 + 2 * temporal_layers]model.Layer {
		const w = struct {
			fn of(comptime base: usize) usize {
				return @intFromFloat(@as(f32, @floatFromInt(base)) * m);
			}
		}.of;
		return model.scaledArchitecture(charset.class_count, .{ .convs = .{ w(32), w(64), w(96), w(96), w(128) }, .temporal = w(256), .temporal_layers = temporal_layers, .rows = rows });
	}
	const w050 = arch(0.5, 2);
	const w075 = arch(0.75, 2);
	const w150 = arch(1.5, 2);
	const w200 = arch(2, 2);
	const deep4 = arch(1, 4);
	const w150_deep4 = arch(1.5, 4);
	const w150_h48 = tall(1.5, 2, 3);
	const w150_h64 = tall(1.5, 2, 4);
};

pub fn architectureFor(id: u16) ?[]const model.Layer {
	return switch (id) {
		default_architecture_id => &default_architecture,
		dense_architecture_id => &dense_architecture,
		wide_context_architecture_id => &wide_context_architecture,
		11 => &sweep.w050,
		12 => &sweep.w075,
		13 => &sweep.w150,
		14 => &sweep.w200,
		15 => &sweep.deep4,
		16 => &sweep.w150_deep4,
		17 => &sweep.w150_h48,
		18 => &sweep.w150_h64,
		else => null,
	};
}

pub const ReadError = Allocator.Error || error{InvalidModel};

pub const Logits = struct {
	/// frames x classes, row-major (caller owns); empty for lines too narrow.
	scores: []f32,
	frames: usize,
	classes: usize,
};

/// The recognizer's per-frame class scores for one line, after the same
/// framing, resizing and ink conversion readLine uses (for other decoders).
pub fn lineLogits(allocator: Allocator, architecture: []const model.Layer, params: []const f32, line: Gray) ReadError!Logits {
	var scratch: model.InferScratch(f32) = .init(allocator);
	defer scratch.deinit();
	// A line handed in alone may come from another segmenter with loose
	// margins; page reading passes layout boxes to lineLogitsWith untrimmed.
	return lineLogitsWith(allocator, &scratch, architecture, params, trimBlankRows(line));
}

/// lineLogits with the network's buffers in `scratch` (model.infer), kept
/// for the caller's next line.
pub fn lineLogitsWith(allocator: Allocator, scratch: *model.InferScratch(f32), architecture: []const model.Layer, params: []const f32, line: Gray) ReadError!Logits {
	if (params.len != model.parameterCount(architecture)) return error.InvalidModel;
	const framed = try frameLine(allocator, line);
	defer framed.deinit(allocator);
	const height = model.inputHeight(architecture);
	const resized = try image_mod.resizeToHeight(allocator, framed, height);
	defer resized.deinit(allocator);
	const empty: Logits = .{ .scores = try allocator.alloc(f32, 0), .frames = 0, .classes = charset.class_count };
	const shape = model.outputShape(architecture, .{ .channels = 1, .height = height, .width = resized.width }) catch return empty;
	if (shape.width == 0) return empty;
	allocator.free(empty.scores);
	const ink = try allocator.alloc(f32, resized.pixels.len);
	defer allocator.free(ink);
	inkFromGray(f32, resized, ink);
	const scores = model.infer(f32, allocator, scratch, architecture, params, ink, height, resized.width) catch |err| switch (err) {
		error.OutOfMemory => return error.OutOfMemory,
		error.InvalidShape => return error.InvalidModel,
	};
	return .{ .scores = scores, .frames = shape.width, .classes = shape.channels };
}

/// Read one text line: add paper-colored margins, resize to the model height,
/// convert to ink, run the
/// network, best-path CTC decode, and return UTF-8 text (caller owns).
/// Lines too narrow to yield a CTC frame read as empty.
pub fn readLine(allocator: Allocator, architecture: []const model.Layer, params: []const f32, line: Gray) ReadError![]u8 {
	return readLineWith(allocator, architecture, params, line, null, .keep);
}

/// readLine, decoded by the word layer when one is given (decodeLogits).
pub fn readLineWith(allocator: Allocator, architecture: []const model.Layer, params: []const f32, line: Gray, word_layer: ?WordLayer, small_caps_mode: small_caps.Mode) ReadError![]u8 {
	const lg = try lineLogits(allocator, architecture, params, line);
	defer allocator.free(lg.scores);
	const decoded = try decodeLogits(allocator, lg, word_layer);
	return renderSmallCaps(allocator, lg, line, decoded, small_caps_mode);
}

/// Takes `decoded` (owned) and returns it with small capitals rendered as
/// `mode` says (small_caps.zig), measured at the best path's glyph columns.
fn renderSmallCaps(allocator: Allocator, lg: Logits, line: Gray, decoded: []u8, mode: small_caps.Mode) ReadError![]u8 {
	if (mode == .keep) return decoded;
	defer allocator.free(decoded);
	const glyphs = try pathGlyphs(allocator, lg, line.width, line.height);
	defer allocator.free(glyphs);
	return small_caps.render(allocator, line, glyphs, decoded, mode);
}

const lm_file = @import("lm_file.zig");
const beam = @import("beam.zig");
const lattice = @import("lattice.zig");

/// The word layer: a character n-gram LM and lexicon (a loaded LM file, which
/// views bytes that must outlive it) and the decoder settings. Defaults are
/// the best settings measured on BnL validation
/// (docs/plan_context/real-scan-accuracy.md).
pub const WordLayer = struct {
	lm: *const lm_file.Model,
	beam: beam.BeamOptions = .{ .width = 16, .lm_weight = 0.22, .insertion_bonus = 0.25, .word_bonus = 0.2, .unknown_penalty = 0.1, .min_word_length = 3 },
	/// Lattice pruning: classes within this many nats of each frame's best.
	lattice_beam: f32 = 5,
	/// Tighter pruning inside wide blank stretches (lattice.Gap), where
	/// traces of letters summed over the stretch became one-letter words.
	gap: ?lattice.Gap = .{ .frames = gap_frames, .beam = gap_beam, .space = charset.classOf(' ').? },
};

/// Gap pruning: runs of at least this many blank or space frames keep
/// classes within `gap_beam` nats (docs/plan_context/experiments.md).
const gap_frames = 16;
const gap_beam: f32 = 2;

/// The LM and lexicon as the beam search sees them: long s (ſ) is looked up as
/// s, in the context and as the next letter. LMs are built from modern text,
/// where ſ never occurs, so the image chooses between ſ and s and the LM
/// judges only the spelling ("ſynthetic" is likely, "fynthetic" is not).
const ModernSpelling = struct {
	lm: *const lm_file.Model,

	const long_s = charset.classOf(0x17F).?;
	const s = charset.classOf('s').?;
	/// Longest word looked up; longer letter runs are in no lexicon.
	const max_word = 64;

	fn spell(class: u32) u32 {
		return if (class == long_s) s else class;
	}

	pub fn probability(self: *const ModernSpelling, context: []const u32, class: u32) f64 {
		var buf: [lm_file.max_order]u32 = undefined;
		const tail = context[context.len - @min(context.len, buf.len) ..];
		for (tail, buf[0..tail.len]) |c, *b| b.* = spell(c);
		return self.lm.probability(buf[0..tail.len], spell(class));
	}

	pub fn isLetter(self: *const ModernSpelling, class: u32) bool {
		return self.lm.isLetter(spell(class));
	}

	pub fn trailingWord(self: *const ModernSpelling, labels: []const u32) []const u32 {
		return beam.trailingLetters(self, labels);
	}

	pub fn containsWord(self: *const ModernSpelling, word: []const u32) bool {
		if (word.len > max_word) return false;
		var buf: [max_word]u32 = undefined;
		for (word, buf[0..word.len]) |c, *b| b.* = spell(c);
		return self.lm.containsWord(buf[0..word.len]);
	}
};

/// Turn a line's logits into UTF-8 text (caller owns). Without a word layer:
/// best-path CTC. With one: the layered handoff, a pruned lattice
/// (lattice.build, merged single-class runs, scores rounded to the handoff
/// encoding's 1/16-nat steps) decoded by prefix beam search with the LM and
/// word scores (beam.latticeSearch), as measured.
pub fn decodeLogits(allocator: Allocator, lg: Logits, word_layer: ?WordLayer) ReadError![]u8 {
	const labels = if (word_layer) |layer| blk: {
		const built = try lattice.buildWithGaps(allocator, lg.scores, lg.frames, lg.classes, layer.lattice_beam, true, layer.gap);
		defer built.deinit(allocator);
		built.quantize();
		const spelled: ModernSpelling = .{ .lm = layer.lm };
		break :blk try beam.latticeSearch(allocator, built.slots(), lg.classes, @as(?*const ModernSpelling, &spelled), @as(?*const ModernSpelling, &spelled), layer.beam);
	} else try ctc.greedyDecode(allocator, f32, lg.scores, lg.frames, lg.classes);
	defer allocator.free(labels);
	return charset.decode(allocator, labels) catch |err| switch (err) {
		error.OutOfMemory => return error.OutOfMemory,
		error.Unsupported => return error.InvalidModel,
	};
}

const small_caps = @import("small_caps.zig");
const parallel = @import("parallel.zig");
/// CTC emits a character late in the columns it covers, so glyph columns
/// shift left by this share of their width. Letters measured tall or short as
/// their shape says (ascenders b d f h k l against a c e m n o r s u v w x z),
/// 60 NOD pages: 0.850 unshifted, 0.977 at 0.2, 0.980 at 0.25, 0.975 at 0.3.
const path_shift: f32 = 0.25;

/// The best CTC path of a line as glyphs with the crop columns each covers:
/// a character's emission frame maps back through the framing (frameLine) to
/// a crop column, neighbors split the columns between them halfway, and the
/// columns shift left by path_shift of their width.
/// Characters outside the charset's printable symbols are skipped. Caller owns.
pub fn pathGlyphs(allocator: Allocator, lg: Logits, crop_width: u32, crop_height: u32) Allocator.Error![]small_caps.Glyph {
	var centers: std.ArrayList(f32) = .empty;
	defer centers.deinit(allocator);
	var glyphs: std.ArrayList(small_caps.Glyph) = .empty;
	errdefer glyphs.deinit(allocator);
	if (lg.frames == 0) return glyphs.toOwnedSlice(allocator);
	const h: f32 = @floatFromInt(crop_height);
	const side = @round(h * frame_horizontal);
	const framed_width = @as(f32, @floatFromInt(crop_width)) + 2 * side;
	const per_frame = framed_width / @as(f32, @floatFromInt(lg.frames));
	var previous: usize = std.math.maxInt(usize);
	for (0..lg.frames) |t| {
		const row = lg.scores[t * lg.classes ..][0..lg.classes];
		const best = std.mem.indexOfMax(f32, row);
		defer previous = best;
		if (best == previous or best == ctc.blank) continue;
		const symbol = charset.symbolOf(@intCast(best)) orelse continue;
		try centers.append(allocator, (@as(f32, @floatFromInt(t)) + 0.5) * per_frame - side);
		try glyphs.append(allocator, .{ .codepoint = symbol, .x0 = 0, .x1 = crop_width });
	}
	const width: f32 = @floatFromInt(crop_width);
	for (glyphs.items, 0..) |*g, k| {
		const left = if (k == 0) 0 else (centers.items[k - 1] + centers.items[k]) / 2;
		const right = if (k + 1 == centers.items.len) width else (centers.items[k] + centers.items[k + 1]) / 2;
		const shift = path_shift * (right - left);
		g.x0 = @intFromFloat(std.math.clamp(@round(left - shift), 0, width));
		g.x1 = @intFromFloat(std.math.clamp(@round(right - shift), 0, width));
	}
	return glyphs.toOwnedSlice(allocator);
}

/// Margin added around every line before recognition, as fractions of its height.
pub const frame_vertical: f32 = 0.2;
pub const frame_horizontal: f32 = 0.4;

/// Estimated paper brightness of a line crop: the 90th brightness percentile,
/// or for dark paper (light text) its mirror image, the 10th, so the estimate
/// commutes with inversion. Paper is dark only when more than
/// `dark_paper_share` of the pixels lie below the midpoint between the 1st and
/// 99th brightness percentiles: light text on dark paper leaves 70-85% of a crop
/// dark, while bold dark type can be over half ink. The border alone is no
/// guide: crops trimmed to the ink have strokes on it.
const dark_paper_share = 0.65;

pub fn paperLevel(line: Gray) u8 {
	if (line.pixels.len == 0) return 255;
	var histogram = [_]usize{0} ** 256;
	for (line.pixels) |p| histogram[p] += 1;
	const n = line.pixels.len;
	// Midpoint between the 1st and 99th percentiles, so a speck or blotch
	// does not move it.
	var low: usize = 0;
	var seen: usize = 0;
	while (low < 255) : (low += 1) {
		seen += histogram[low];
		if (seen * 100 > n) break;
	}
	var high: usize = 255;
	seen = 0;
	while (high > 0) : (high -= 1) {
		seen += histogram[high];
		if (seen * 100 > n) break;
	}
	const midpoint = (low + high + 1) / 2;
	var below: usize = 0;
	for (histogram[0..midpoint]) |h| below += h;
	const light_paper = @as(f64, @floatFromInt(below)) <= dark_paper_share * @as(f64, @floatFromInt(n));
	var cumulative: usize = 0;
	// 90th percentile from the light end or the dark end.
	for (0..256) |i| {
		const level = if (light_paper) i else 255 - i;
		cumulative += histogram[level];
		if (cumulative * 10 > n * 9) return @intCast(level);
	}
	return if (light_paper) 255 else 0;
}

/// The rows of `line` from its first to its last row holding ink (a view, no
/// copy): line boxes from other segmenters can carry as much blank paper as
/// text, which scaled to the model height shrinks the text. Ink is darker
/// than halfway from the paper level to the darkest pixel; a row with up to
/// max(1, width / 500) such pixels (noise) is blank. Flat or inkless lines
/// are returned whole.
pub fn trimBlankRows(line: Gray) Gray {
	if (line.pixels.len == 0) return line;
	const paper = paperLevel(line);
	const darkest = std.mem.min(u8, line.pixels);
	const lightest = std.mem.max(u8, line.pixels);
	const dark_text = paper > darkest and @as(u32, paper) - darkest >= 32;
	const light_text = lightest > paper and @as(u32, lightest) - paper >= 32;
	if (!dark_text and !light_text) return line;
	const cut: u8 = if (dark_text) @intCast((@as(u32, paper) + darkest) / 2) else @intCast((@as(u32, paper) + lightest) / 2);
	const noise = @max(1, line.width / 500);
	const inkRow = struct {
		fn f(row: []const u8, threshold: u8, dark: bool, allowed: u32) bool {
			var n: u32 = 0;
			for (row) |p| {
				if (if (dark) p < threshold else p > threshold) n += 1;
				if (n > allowed) return true;
			}
			return false;
		}
	}.f;
	var top: u32 = 0;
	while (top < line.height and !inkRow(line.pixels[top * line.width ..][0..line.width], cut, dark_text, noise)) top += 1;
	if (top == line.height) return line;
	var bottom: u32 = line.height;
	while (bottom > top and !inkRow(line.pixels[(bottom - 1) * line.width ..][0..line.width], cut, dark_text, noise)) bottom -= 1;
	return .{ .width = line.width, .height = bottom - top, .pixels = line.pixels[top * line.width .. bottom * line.width] };
}

/// Surround a line with paper-colored margins so tightly cropped lines (ascenders
/// touching the edge, glyphs at the ends) match the framing the model trained on.
pub fn frameLine(allocator: Allocator, line: Gray) Allocator.Error!Gray {
	const h: f32 = @floatFromInt(line.height);
	const top: u32 = @intFromFloat(@round(h * frame_vertical));
	const side: u32 = @intFromFloat(@round(h * frame_horizontal));
	const framed = try Gray.init(allocator, line.width + 2 * side, line.height + 2 * top);
	@memset(framed.pixels, paperLevel(line));
	for (0..line.height) |y| {
		@memcpy(framed.pixels[(y + top) * framed.width + side ..][0..line.width], line.pixels[y * line.width ..][0..line.width]);
	}
	return framed;
}

const layout = @import("layout.zig");
const deskew = @import("deskew.zig");

pub const PageOptions = struct {
	/// Lines whose lineConfidence falls below this are dropped: pictures and
	/// ornaments that layout analysis mistook for text read as confident-looking
	/// junk otherwise. Real BnL newspaper lines: 1st percentile 0.78. Against
	/// 0.6 with fa13-gt4w2, 0.7 read historical tuning pages 0.41 points
	/// better (emblem woodcuts and engravings, page edges), NOD 0.20, BHL 0.02,
	/// UNLV 0.01; 0.75 and up dropped short table cells (UNLV +0.05 at 0.75).
	/// Confidence depends on the model, so a new model needs this rechecked.
	min_confidence: f64 = 0.7,
	/// Decode each line with this word layer (decodeLogits); null reads best path.
	word_layer: ?WordLayer = null,
	/// How small capitals reach the text, measured in the line image
	/// (small_caps.zig).
	small_caps: small_caps.Mode = .keep,
	/// Worker threads for the page and its lines; 0 is one per CPU core, at
	/// most parallel.max_auto_threads. Builds
	/// without threads (WASM) read with one.
	threads: usize = 0,
	/// More models of the same architecture read every line too; their
	/// per-frame log-probabilities are averaged with the model's before
	/// confidence and decoding (fuseLogits). Each costs its own recognition
	/// time. Two 32 px models averaged read historical print 0.26 points
	/// better than the first alone, BHL and UNLV 0.06.
	partners: []const Partner = &.{},
};

/// A model read alongside the page's model (PageOptions.partners). Same
/// architecture as the page's model, so their frames line up.
pub const Partner = struct {
	architecture: []const model.Layer,
	params: []const f32,
};

/// Ensemble of recognizers: replaces each frame of `into` with the mean of
/// the log-softmax of that frame over `into` and `others` (frame-level
/// posterior fusion, a geometric mean of the models' class probabilities).
/// All must have into's frames and classes.
pub fn fuseLogits(into: Logits, others: []const Logits) void {
	for (0..into.frames) |t| {
		const row = into.scores[t * into.classes ..][0..into.classes];
		logSoftmax(row);
		for (others) |o| {
			std.debug.assert(o.frames == into.frames and o.classes == into.classes);
			const other = o.scores[t * o.classes ..][0..o.classes];
			const m = std.mem.max(f32, other);
			var z: f32 = 0;
			for (other) |v| z += @exp(v - m);
			const log_z = m + @log(z);
			for (row, other) |*r, v| r.* += v - log_z;
		}
		const n: f32 = @floatFromInt(others.len + 1);
		for (row) |*r| r.* /= n;
	}
}

/// Scores of one frame to log-probabilities, in place.
fn logSoftmax(row: []f32) void {
	const m = std.mem.max(f32, row);
	var z: f32 = 0;
	for (row) |v| z += @exp(v - m);
	const log_z = m + @log(z);
	for (row) |*v| v.* -= log_z;
}

/// Read a whole page: level its skew (deskew.zig), find its text lines in
/// reading order (layout.findLines), read each, and join them with newlines,
/// dropping lines read with low confidence (PageOptions). UTF-8, caller owns.
pub fn readPage(allocator: Allocator, architecture: []const model.Layer, params: []const f32, page: Gray) ReadError![]u8 {
	return readPageWith(allocator, architecture, params, page, .{});
}

/// A page whose share of pixels darker than this level reaches
/// `dark_share_for_negative` is also read as its negative, for light text on
/// dark areas (captions on black, reversed headings, whole dark pages).
const dark_level = 64;
const dark_share_for_negative = 0.25;

const PageLines = struct {
	boxes: std.ArrayList(layout.Box) = .empty,
	confidence: std.ArrayList(f64) = .empty,
	texts: std.ArrayList([]u8) = .empty,

	fn deinit(self: *PageLines, allocator: Allocator) void {
		for (self.texts.items) |t| allocator.free(t);
		self.boxes.deinit(allocator);
		self.confidence.deinit(allocator);
		self.texts.deinit(allocator);
	}
};

/// One line's reading: null when dropped (low confidence or stroke noise).
const LineRead = struct {
	text: ?[]u8 = null,
	confidence: f64 = 0,
};

/// Reads one line crop as readLines keeps it (caller owns the text).
fn readOneLine(allocator: Allocator, scratch: *model.InferScratch(f32), architecture: []const model.Layer, params: []const f32, level: Gray, box: layout.Box, options: PageOptions) ReadError!LineRead {
	const line = image_mod.cropBox(allocator, level, box.x, box.y, box.width, box.height) catch |err| switch (err) {
		error.OutOfMemory => return error.OutOfMemory,
		error.OutOfBounds => unreachable,
	};
	defer line.deinit(allocator);
	const lg = try lineLogitsWith(allocator, scratch, architecture, params, line);
	defer allocator.free(lg.scores);
	if (options.partners.len > 0) {
		const others = try allocator.alloc(Logits, options.partners.len);
		defer allocator.free(others);
		var made: usize = 0;
		defer for (others[0..made]) |o| allocator.free(o.scores);
		for (options.partners, others) |p, *o| {
			o.* = try lineLogitsWith(allocator, scratch, p.architecture, p.params, line);
			made += 1;
		}
		fuseLogits(lg, others);
	}
	const confidence = lineConfidence(lg);
	if (confidence < options.min_confidence) return .{};
	const decoded = try decodeLogits(allocator, lg, options.word_layer);
	if (isStrokeNoise(decoded)) {
		allocator.free(decoded);
		return .{};
	}
	return .{ .text = try renderSmallCaps(allocator, lg, line, decoded, options.small_caps), .confidence = confidence };
}

/// Lines of one page shared out to workers: each takes the next unread index
/// (an atomic counter), so results land by index and the reading does not
/// depend on the thread count. The first error stops further lines.
const LineJob = struct {
	allocator: Allocator,
	architecture: []const model.Layer,
	params: []const f32,
	level: Gray,
	boxes: []const layout.Box,
	options: PageOptions,
	reads: []LineRead,
	next: std.atomic.Value(usize) = .init(0),
	failure: std.atomic.Value(u8) = .init(0),

	const out_of_memory = 1;
	const invalid_model = 2;

	/// Each worker reads its lines' scratch (crop, activations, lattice) from
	/// an arena reset after every line, keeping its capacity: allocating and
	/// freeing those large buffers per line costs page faults (mmap/munmap)
	/// that grow with the thread count. Only the kept text is copied out.
	fn run(job: *LineJob) void {
		var arena: std.heap.ArenaAllocator = .init(job.allocator);
		defer arena.deinit();
		var scratch: model.InferScratch(f32) = .init(job.allocator);
		defer scratch.deinit();
		while (job.failure.load(.acquire) == 0) {
			const i = job.next.fetchAdd(1, .monotonic);
			if (i >= job.boxes.len) return;
			defer _ = arena.reset(.retain_capacity);
			job.reads[i] = job.readLine(arena.allocator(), &scratch, i) catch |err| {
				_ = job.failure.cmpxchgStrong(0, switch (err) {
					error.OutOfMemory => out_of_memory,
					error.InvalidModel => invalid_model,
				}, .acq_rel, .acquire);
				return;
			};
		}
	}

	fn readLine(job: *LineJob, temporary: Allocator, scratch: *model.InferScratch(f32), i: usize) ReadError!LineRead {
		const read = try readOneLine(temporary, scratch, job.architecture, job.params, job.level, job.boxes[i], job.options);
		const text = read.text orelse return read;
		return .{ .text = try job.allocator.dupe(u8, text), .confidence = read.confidence };
	}
};


/// Finds and reads the lines of one (leveled) page image, in reading order,
/// keeping those read at least as confidently as `options.min_confidence`
/// and not read as a lone vertical stroke (isStrokeNoise). Lines are read
/// concurrently by `options.threads` workers (LineJob); the result is the
/// same for any thread count.
fn readLines(allocator: Allocator, architecture: []const model.Layer, params: []const f32, level: Gray, options: PageOptions, into: *PageLines) ReadError!void {
	const boxes = try layout.findLinesThreaded(allocator, level, options.threads);
	defer allocator.free(boxes);
	const reads = try allocator.alloc(LineRead, boxes.len);
	defer allocator.free(reads);
	@memset(reads, .{});
	defer for (reads) |r| if (r.text) |t| allocator.free(t);
	var job: LineJob = .{ .allocator = allocator, .architecture = architecture, .params = params, .level = level, .boxes = boxes, .options = options, .reads = reads };
	if (comptime parallel.can_spawn) {
		const threads = try allocator.alloc(std.Thread, parallel.threadCount(options.threads, boxes.len) - 1);
		defer allocator.free(threads);
		var spawned: usize = 0;
		for (threads) |*t| {
			// A thread that cannot start leaves its share to the others.
			t.* = std.Thread.spawn(.{}, LineJob.run, .{&job}) catch break;
			spawned += 1;
		}
		job.run();
		for (threads[0..spawned]) |t| t.join();
	} else job.run();
	switch (job.failure.load(.acquire)) {
		0 => {},
		LineJob.out_of_memory => return error.OutOfMemory,
		else => return error.InvalidModel,
	}
	for (boxes, reads) |box, *r| {
		const text = r.text orelse continue;
		try into.boxes.append(allocator, box);
		try into.confidence.append(allocator, r.confidence);
		try into.texts.append(allocator, text);
		r.text = null;
	}
}

/// Resolves lines found in both polarities: `boxes[0..split]` come from the
/// page, the rest from its negative. A line is dropped when it overlaps (by
/// more than half the smaller box) a more confident line of the other pass;
/// the wrong polarity reads junk where the right one reads text.
fn keepMoreConfident(boxes: []const layout.Box, confidence: []const f64, split: usize, keep: []bool) void {
	@memset(keep, true);
	for (boxes[0..split], 0..) |a, i| for (boxes[split..], split..) |b, j| {
		if (!sameLine(a, b)) continue;
		if (confidence[i] >= confidence[j]) keep[j] = false else keep[i] = false;
	};
}

/// Overlap test shared by the polarity passes: boxes sharing more than half
/// the smaller one's area are one line read twice.
fn sameLine(a: layout.Box, b: layout.Box) bool {
	const x0 = @max(a.x, b.x);
	const y0 = @max(a.y, b.y);
	const x1 = @min(a.x + a.width, b.x + b.width);
	const y1 = @min(a.y + a.height, b.y + b.height);
	if (x1 <= x0 or y1 <= y0) return false;
	const shared = @as(u64, x1 - x0) * (y1 - y0);
	const smaller = @min(@as(u64, a.width) * a.height, @as(u64, b.width) * b.height);
	return shared * 2 > smaller;
}

/// Whether two boxes are the same line, not merely overlapping: their
/// intersection is at least half their union (IoU >= 0.5).
fn sameBox(a: layout.Box, b: layout.Box) bool {
	const x0 = @max(a.x, b.x);
	const y0 = @max(a.y, b.y);
	const x1 = @min(a.x + a.width, b.x + b.width);
	const y1 = @min(a.y + a.height, b.y + b.height);
	if (x1 <= x0 or y1 <= y0) return false;
	const shared = @as(u64, x1 - x0) * (y1 - y0);
	const total = @as(u64, a.width) * a.height + @as(u64, b.width) * b.height - shared;
	return shared * 2 >= total;
}

/// Indices of the lines to write, in reading order (caller frees): of each
/// line read in both polarities the surer reading (keepMoreConfident); a
/// negative-pass line takes the place of the positive line that is the same
/// box (sameBox), and any other follows the positive lines (lines inside a
/// dark panel the positive pass read as one block). Layout order within each
/// pass is kept.
fn outputOrder(allocator: Allocator, boxes: []const layout.Box, confidence: []const f64, split: usize) Allocator.Error![]usize {
	const keep = try allocator.alloc(bool, boxes.len);
	defer allocator.free(keep);
	keepMoreConfident(boxes, confidence, split, keep);
	const rank = try allocator.alloc(usize, boxes.len);
	defer allocator.free(rank);
	for (rank, 0..) |*r, i| r.* = i;
	for (boxes[split..], split..) |b, j| {
		for (boxes[0..split], 0..) |a, i| {
			if (sameBox(a, b)) {
				rank[j] = i;
				break;
			}
		}
	}
	var order: std.ArrayList(usize) = .empty;
	errdefer order.deinit(allocator);
	for (keep, 0..) |kept, i| if (kept) try order.append(allocator, i);
	const Ranked = struct {
		fn less(r: []const usize, x: usize, y: usize) bool {
			return r[x] < r[y] or (r[x] == r[y] and x < y);
		}
	};
	std.mem.sort(usize, order.items, @as([]const usize, rank), Ranked.less);
	return order.toOwnedSlice(allocator);
}

pub fn readPageWith(allocator: Allocator, architecture: []const model.Layer, params: []const f32, page: Gray, options: PageOptions) ReadError![]u8 {
	if (params.len != model.parameterCount(architecture)) return error.InvalidModel;
	// Dot screens and noise specks are paper, for the skew estimate, layout
	// and the line crops alike.
	const clean = try layout.despeckle(allocator, page);
	defer clean.deinit(allocator);
	const level = try deskew.deskewThreaded(allocator, clean, options.threads);
	defer level.deinit(allocator);
	var lines: PageLines = .{};
	defer lines.deinit(allocator);
	try readLines(allocator, architecture, params, level, options, &lines);
	const split = lines.boxes.items.len;
	if (image_mod.darkShare(level, dark_level) >= dark_share_for_negative) {
		// The negative of the leveled page, so both passes share coordinates.
		const negative = try image_mod.invert(allocator, level);
		defer negative.deinit(allocator);
		try readLines(allocator, architecture, params, negative, options, &lines);
	}
	const order = try outputOrder(allocator, lines.boxes.items, lines.confidence.items, split);
	defer allocator.free(order);
	var out: std.ArrayList(u8) = .empty;
	errdefer out.deinit(allocator);
	for (order, 0..) |line, written| {
		if (written > 0) try out.append(allocator, '\n');
		try out.appendSlice(allocator, lines.texts.items[line]);
	}
	return out.toOwnedSlice(allocator);
}

/// How sure the recognizer is of a line: the mean probability of the best
/// class over frames whose best class is not blank (0 when every frame is
/// blank). Softmax per frame, computed from the logits.
pub fn lineConfidence(lg: Logits) f64 {
	var sum: f64 = 0;
	var counted: usize = 0;
	for (0..lg.frames) |t| {
		const row = lg.scores[t * lg.classes ..][0..lg.classes];
		var best: usize = 0;
		for (row, 0..) |v, k| {
			if (v > row[best]) best = k;
		}
		if (best == ctc.blank) continue;
		var z: f64 = 0;
		for (row) |v| z += @exp(@as(f64, v) - @as(f64, row[best]));
		sum += 1 / z;
		counted += 1;
	}
	return if (counted == 0) 0 else sum / @as(f64, @floatFromInt(counted));
}

// ── Tests ───────────────────────────────────────────────────────────

const testing = std.testing;

/// Whether a line's whole reading is one vertical stroke (I, l, |, 1, !,
/// with surrounding spaces): page edges, column rules and gutter shadows that
/// layout kept as a line. NOD answer keys: 1 such line in 322 pages; readings
/// before this filter: 80.
pub fn isStrokeNoise(text: []const u8) bool {
	const t = std.mem.trim(u8, text, " \t\r\n");
	return t.len == 1 and std.mem.indexOfScalar(u8, "Il|1!", t[0]) != null;
}

test "stroke noise as a classifier over sets of line readings" {
	const noise = [_][]const u8{ "I", "l", "|", "1", "!", " I ", "\tl", "I\n" };
	const kept = [_][]const u8{ "", "I am", "II", "Il", "a", "1.", "CHAPTER I", "10", "i", "L", "—", "I.", "|I" };
	for (noise) |t| try testing.expect(isStrokeNoise(t));
	for (kept) |t| try testing.expect(!isStrokeNoise(t));
}

test "scaling-sweep architecture ids 11-16 read 32-pixel lines at the default frame rate, smallest to largest" {
	var last: usize = 0;
	for ([_]u16{ 11, 12, default_architecture_id, 15, 13, 16, 14 }) |id| {
		const arch = architectureFor(id) orelse return error.TestUnexpectedResult;
		const out = try model.outputShape(arch, .{ .channels = 1, .height = default_line_height, .width = 400 });
		try testing.expectEqual(model.Shape{ .channels = charset.class_count, .height = 1, .width = 100 }, out);
		const count = model.parameterCount(arch);
		try testing.expect(count > last);
		last = count;
	}
	try testing.expect(last < 10_000_000);
}

test "architecture ids 17 and 18 are the 1.5x model reading 48- and 64-pixel lines" {
	const base = architectureFor(13) orelse return error.TestUnexpectedResult;
	try testing.expectEqual(default_line_height, model.inputHeight(base));
	for ([_]u16{ 17, 18 }, [_]u32{ 48, 64 }) |id, height| {
		const arch = architectureFor(id) orelse return error.TestUnexpectedResult;
		try testing.expectEqual(height, model.inputHeight(arch));
		// One frame per 4 columns at any height; a line 1.5x taller is 1.5x wider.
		const out = try model.outputShape(arch, .{ .channels = 1, .height = height, .width = 600 });
		try testing.expectEqual(model.Shape{ .channels = charset.class_count, .height = 1, .width = 150 }, out);
		try testing.expect(model.parameterCount(arch) > model.parameterCount(base));
	}
}

test "a line is read at its model's input height" {
	var prng = std.Random.DefaultPrng.init(3);
	const arch = architectureFor(17) orelse return error.TestUnexpectedResult;
	const params = try testing.allocator.alloc(f32, model.parameterCount(arch));
	defer testing.allocator.free(params);
	model.initParameters(f32, arch, prng.random(), params);
	const pixels = try testing.allocator.alloc(u8, 40 * 200);
	defer testing.allocator.free(pixels);
	for (pixels, 0..) |*p, i| p.* = if ((i % 200) % 7 < 2 and (i / 200) > 10 and (i / 200) < 30) 20 else 230;
	const logits = try lineLogits(testing.allocator, arch, params, .{ .width = 200, .height = 40, .pixels = pixels });
	defer testing.allocator.free(logits.scores);
	try testing.expect(logits.frames > 0);
	try testing.expectEqual(charset.class_count, logits.classes);
}

test "ink stretches the darkest pixel to 1 and the lightest to 0" {
	var pixels = [_]u8{ 200, 100, 150, 200 };
	var out: [4]f32 = undefined;
	inkFromGray(f32, .{ .width = 4, .height = 1, .pixels = &pixels }, &out);
	try testing.expectEqualSlices(f32, &.{ 0, 1, 0.5, 0 }, &out);
}

test "a flat image has no ink" {
	var pixels = [_]u8{ 180, 180, 180 };
	var out: [3]f32 = undefined;
	inkFromGray(f32, .{ .width = 3, .height = 1, .pixels = &pixels }, &out);
	try testing.expectEqualSlices(f32, &.{ 0, 0, 0 }, &out);
}

fn testParams(allocator: Allocator) ![]f32 {
	const params = try allocator.alloc(f32, model.parameterCount(&default_architecture));
	var prng = std.Random.DefaultPrng.init(3);
	model.initParameters(f32, &default_architecture, prng.random(), params);
	return params;
}

fn stripes(allocator: Allocator, width: u32, height: u32) !Gray {
	const img = try Gray.init(allocator, width, height);
	for (0..height) |y| for (0..width) |x| {
		img.pixels[y * width + x] = if (x % 7 < 2 and y > height / 4 and y < 3 * height / 4) 20 else 235;
	};
	return img;
}

test "readLine returns deterministic valid UTF-8 for any input height" {
	const params = try testParams(testing.allocator);
	defer testing.allocator.free(params);
	for ([_]u32{ 16, 32, 57 }) |h| {
		const img = try stripes(testing.allocator, 300, h);
		defer img.deinit(testing.allocator);
		const a = try readLine(testing.allocator, &default_architecture, params, img);
		defer testing.allocator.free(a);
		const b = try readLine(testing.allocator, &default_architecture, params, img);
		defer testing.allocator.free(b);
		try testing.expectEqualStrings(a, b);
		try testing.expect(std.unicode.utf8ValidateSlice(a));
	}
}

test "readLine reads a loosely cropped line as it reads the same line cropped tight" {
	// Line boxes from other segmenters (Tapuscorpus, eScriptorium) can hold
	// as much blank paper as text; scaled whole to the model height, the text
	// shrank to a third of it (16.5% CER vs Tesseract's 11.8%).
	const params = try testParams(testing.allocator);
	defer testing.allocator.free(params);
	const tight = try stripes(testing.allocator, 300, 32);
	defer tight.deinit(testing.allocator);
	const loose = try Gray.init(testing.allocator, 300, 32 + 40 + 12);
	defer loose.deinit(testing.allocator);
	@memset(loose.pixels, paperLevel(tight));
	for (0..tight.height) |y| @memcpy(loose.pixels[(y + 40) * 300 ..][0..300], tight.pixels[y * 300 ..][0..300]);
	const want = try readLine(testing.allocator, &default_architecture, params, tight);
	defer testing.allocator.free(want);
	const got = try readLine(testing.allocator, &default_architecture, params, loose);
	defer testing.allocator.free(got);
	try testing.expectEqualStrings(want, got);
}

test "readLine rejects a parameter count that does not match the architecture" {
	const img = try stripes(testing.allocator, 100, 32);
	defer img.deinit(testing.allocator);
	const params = [_]f32{0} ** 10;
	try testing.expectError(error.InvalidModel, readLine(testing.allocator, &default_architecture, &params, img));
}


test "paper level of a tight crop is the light side even when edges hold ink" {
	// Layout crops are trimmed to the ink, so strokes can fill the top and
	// bottom rows while the crop is mostly paper (28% ink here; BnL lines are
	// a median 16% ink, at most 30%).
	var pixels: [100]u8 = undefined;
	for (&pixels, 0..) |*p, i| p.* = if (i < 10 or i >= 90 or i % 10 == 4) 20 else 230;
	const crop: Gray = .{ .width = 10, .height = 10, .pixels = &pixels };
	try testing.expectEqual(@as(u8, 230), paperLevel(crop));
	for (&pixels) |*p| p.* = 255 - p.*;
	try testing.expectEqual(@as(u8, 25), paperLevel(crop));
}

test "an ink-heavy crop of dark text (bold type) still has light paper" {
	var pixels: [100]u8 = undefined;
	for (&pixels, 0..) |*p, i| p.* = if (i % 20 < 11) 25 else 225;
	try testing.expectEqual(@as(u8, 225), paperLevel(.{ .width = 10, .height = 10, .pixels = &pixels }));
}

test "framing commutes with inversion: an inverted line gets a dark frame" {
	// Dark strokes on light paper, with a stroke touching the top edge.
	const line = try Gray.init(testing.allocator, 40, 16);
	defer line.deinit(testing.allocator);
	for (line.pixels, 0..) |*p, i| p.* = if ((i % 40) % 5 < 1) 30 else 220; // 20% ink
	const negative = try image_mod.invert(testing.allocator, line);
	defer negative.deinit(testing.allocator);
	const framed = try frameLine(testing.allocator, line);
	defer framed.deinit(testing.allocator);
	const framed_negative = try frameLine(testing.allocator, negative);
	defer framed_negative.deinit(testing.allocator);
	try testing.expectEqual(@as(u8, 220), framed.at(0, 0));
	for (framed.pixels, framed_negative.pixels) |a, b| try testing.expectEqual(255 - a, b);
}

test "paper level of light paper is the 90th percentile brightness" {
	var pixels: [100]u8 = undefined;
	for (&pixels, 0..) |*p, i| p.* = @intCast(i * 2);
	try testing.expectEqual(@as(u8, 180), paperLevel(.{ .width = 10, .height = 10, .pixels = &pixels }));
}

test "frameLine pads with paper color and keeps the line intact in the middle" {
	const line = try stripes(testing.allocator, 50, 20);
	defer line.deinit(testing.allocator);
	const framed = try frameLine(testing.allocator, line);
	defer framed.deinit(testing.allocator);
	try testing.expectEqual(@as(u32, 20 + 2 * 4), framed.height);
	try testing.expectEqual(@as(u32, 50 + 2 * 8), framed.width);
	const paper = paperLevel(line);
	for (0..framed.width) |x| {
		try testing.expectEqual(paper, framed.at(@intCast(x), 0));
		try testing.expectEqual(paper, framed.at(@intCast(x), framed.height - 1));
	}
	for (0..line.height) |y| for (0..line.width) |x| {
		try testing.expectEqual(line.at(@intCast(x), @intCast(y)), framed.at(@intCast(x + 8), @intCast(y + 4)));
	};
}

test "tiny images read without error and architecture ids resolve" {
	const params = try testParams(testing.allocator);
	defer testing.allocator.free(params);
	for ([_][2]u32{ .{ 1, 1 }, .{ 3, 32 }, .{ 2, 1 } }) |size| {
		const img = try stripes(testing.allocator, size[0], size[1]);
		defer img.deinit(testing.allocator);
		const text = try readLine(testing.allocator, &default_architecture, params, img);
		defer testing.allocator.free(text);
		try testing.expect(std.unicode.utf8ValidateSlice(text));
	}
	try testing.expect(architectureFor(1) != null);
	try testing.expect(architectureFor(4) == null);
}

test "fuseLogits averages the models' log-probabilities frame by frame" {
	// Row 0: P = (0.5, 0.25, 0.25) and (0.25, 0.5, 0.25), the first given as
	// unnormalized scores (+3), which softmax ignores. Row 1: the same model
	// twice keeps its log-probabilities.
	var a = [_]f32{ @log(0.5) + 3, @log(0.25) + 3, @log(0.25) + 3, @log(0.7), @log(0.2), @log(0.1) };
	var b = [_]f32{ @log(0.25), @log(0.5), @log(0.25), @log(0.7), @log(0.2), @log(0.1) };
	const into: Logits = .{ .scores = &a, .frames = 2, .classes = 3 };
	fuseLogits(into, &.{.{ .scores = &b, .frames = 2, .classes = 3 }});
	const half: f32 = @log(@as(f32, 0.125)) / 2;
	const want = [_]f32{ half, half, @log(0.25), @log(0.7), @log(0.2), @log(0.1) };
	for (want, a) |w, got| try testing.expectApproxEqAbs(w, got, 1e-5);
}

test "a partner model identical to the model reads the page as the model alone does" {
	const params = try testParams(testing.allocator);
	defer testing.allocator.free(params);
	const page = try Gray.init(testing.allocator, 500, 200);
	defer page.deinit(testing.allocator);
	@memset(page.pixels, 235);
	for ([_]u32{ 20, 70, 120 }) |top| for (top..top + 28) |y| for (30..430) |x| {
		if (x % 7 < 2) page.pixels[y * page.width + x] = 25;
	};
	const alone = try readPageWith(testing.allocator, &default_architecture, params, page, .{ .min_confidence = 0, .threads = 1 });
	defer testing.allocator.free(alone);
	const paired = try readPageWith(testing.allocator, &default_architecture, params, page, .{ .min_confidence = 0, .threads = 1, .partners = &.{.{ .architecture = &default_architecture, .params = params }} });
	defer testing.allocator.free(paired);
	try testing.expectEqualStrings(alone, paired);
}

test "a different partner model changes what each line is read with" {
	// Averaged with another model's log-probabilities, the lines' confidences
	// move; a partner left out would leave them as the model alone reads.
	const params = try testParams(testing.allocator);
	defer testing.allocator.free(params);
	const other = try testing.allocator.alloc(f32, params.len);
	defer testing.allocator.free(other);
	var prng = std.Random.DefaultPrng.init(4);
	model.initParameters(f32, &default_architecture, prng.random(), other);
	const page = try Gray.init(testing.allocator, 500, 200);
	defer page.deinit(testing.allocator);
	@memset(page.pixels, 235);
	for ([_]u32{ 20, 70, 120 }) |top| for (top..top + 28) |y| for (30..430) |x| {
		if (x % 7 < 2) page.pixels[y * page.width + x] = 25;
	};
	var alone: PageLines = .{};
	defer alone.deinit(testing.allocator);
	try readLines(testing.allocator, &default_architecture, params, page, .{ .min_confidence = 0, .threads = 1 }, &alone);
	var paired: PageLines = .{};
	defer paired.deinit(testing.allocator);
	try readLines(testing.allocator, &default_architecture, params, page, .{ .min_confidence = 0, .threads = 1, .partners = &.{.{ .architecture = &default_architecture, .params = other }} }, &paired);
	try testing.expectEqual(alone.confidence.items.len, paired.confidence.items.len);
	try testing.expect(alone.confidence.items.len > 0);
	for (alone.confidence.items, paired.confidence.items) |a, p| try testing.expect(@abs(a - p) > 1e-6);
}

test "readPage returns one newline-separated entry per detected line" {
	const params = try testParams(testing.allocator);
	defer testing.allocator.free(params);
	const page = try Gray.init(testing.allocator, 500, 200);
	defer page.deinit(testing.allocator);
	@memset(page.pixels, 235);
	for ([_]u32{ 20, 70, 120 }) |top| for (top..top + 28) |y| for (30..430) |x| {
		if (x % 7 < 2) page.pixels[y * page.width + x] = 25;
	};
	const text = try readPageWith(testing.allocator, &default_architecture, params, page, .{ .min_confidence = 0 });
	defer testing.allocator.free(text);
	try testing.expectEqual(@as(usize, 2), std.mem.count(u8, text, "\n"));
	try testing.expect(std.unicode.utf8ValidateSlice(text));
	@memset(page.pixels, 235);
	const blank = try readPage(testing.allocator, &default_architecture, params, page);
	defer testing.allocator.free(blank);
	try testing.expectEqualStrings("", blank);
}

test "readPage reads text on a dot screen as it reads the same text on clean paper" {
	// A letterhead tint (UNLV bus page 8505_001): the screen's dots must not
	// reach the recognizer inside the line crops.
	const params = try testParams(testing.allocator);
	defer testing.allocator.free(params);
	const clean = try Gray.init(testing.allocator, 500, 200);
	defer clean.deinit(testing.allocator);
	@memset(clean.pixels, 235);
	for ([_]u32{ 40, 100 }) |top| for (top..top + 28) |y| for (30..430) |x| {
		if (x % 7 < 2) clean.pixels[y * clean.width + x] = 25;
	};
	const screened = try Gray.init(testing.allocator, 500, 200);
	defer screened.deinit(testing.allocator);
	@memcpy(screened.pixels, clean.pixels);
	for (0..200) |y| for (0..500) |x| {
		// Inside the lines the dots sit between the strokes without touching
		// them, as dots between letters do; dots that touch letters stay ink.
		var border = false;
		var inside = false;
		for ([_]u32{ 40, 100 }) |top| {
			border = border or (y + 2 >= top and y < top + 30 and x + 2 >= 30 and x < 432);
			inside = inside or (y >= top and y < top + 28 and x >= 31 and x < 427);
		}
		const dot = if (inside) x % 7 == 3 or x % 7 == 4 else !border and x % 4 < 2;
		if (dot and y % 8 < 2) screened.pixels[y * screened.width + x] = 25;
	};
	const want = try readPageWith(testing.allocator, &default_architecture, params, clean, .{ .min_confidence = 0, .threads = 1 });
	defer testing.allocator.free(want);
	const got = try readPageWith(testing.allocator, &default_architecture, params, screened, .{ .min_confidence = 0, .threads = 1 });
	defer testing.allocator.free(got);
	try testing.expectEqualStrings(want, got);
}

test "readPage reads light text on a dark page as it reads the dark-on-light page" {
	const params = try testParams(testing.allocator);
	defer testing.allocator.free(params);
	const page = try Gray.init(testing.allocator, 500, 200);
	defer page.deinit(testing.allocator);
	const negative = try Gray.init(testing.allocator, 500, 200);
	defer negative.deinit(testing.allocator);
	@memset(page.pixels, 235);
	for ([_]u32{ 20, 70, 120 }) |top| for (top..top + 28) |y| for (30..430) |x| {
		if (x % 7 < 2) page.pixels[y * page.width + x] = 25;
	};
	for (negative.pixels, page.pixels) |*n, p| n.* = 255 - p;
	const expected = try readPageWith(testing.allocator, &default_architecture, params, page, .{ .min_confidence = 0 });
	defer testing.allocator.free(expected);
	const text = try readPageWith(testing.allocator, &default_architecture, params, negative, .{ .min_confidence = 0 });
	defer testing.allocator.free(text);
	try testing.expectEqualStrings(expected, text);
}

test "overlapping lines from the two polarities keep only the more confident" {
	const B = layout.Box;
	// Positive-pass lines 0-3, negative-pass lines 4-6. 0 and 4 overlap (4 is
	// surer), 1 and 5 overlap (1 is surer), 2 and 6 touch only at a corner;
	// 3 overlaps nothing.
	const boxes = [_]B{
		.{ .x = 0, .y = 0, .width = 100, .height = 20 },   .{ .x = 0, .y = 40, .width = 100, .height = 20 },
		.{ .x = 0, .y = 80, .width = 100, .height = 20 },  .{ .x = 300, .y = 0, .width = 50, .height = 20 },
		.{ .x = 10, .y = 2, .width = 100, .height = 20 },  .{ .x = 5, .y = 38, .width = 90, .height = 24 },
		.{ .x = 95, .y = 95, .width = 100, .height = 20 },
	};
	const confidence = [_]f64{ 0.7, 0.95, 0.8, 0.9, 0.9, 0.7, 0.99 };
	var keep: [boxes.len]bool = undefined;
	keepMoreConfident(&boxes, &confidence, 4, &keep);
	try testing.expectEqualSlices(bool, &.{ false, true, true, true, true, false, true }, &keep);
}

test "a line kept from the negative pass is read where the line it replaced was" {
	// NOD h011 (an eight-line errata list): the first line read surer as a
	// negative and was written last, after every positive line (+130 edits).
	// Same boxes as above: 4 replaces 0, so it is read first; 6 overlaps
	// nothing, so it follows the positive lines as before.
	const B = layout.Box;
	const boxes = [_]B{
		.{ .x = 0, .y = 0, .width = 100, .height = 20 },   .{ .x = 0, .y = 40, .width = 100, .height = 20 },
		.{ .x = 0, .y = 80, .width = 100, .height = 20 },  .{ .x = 300, .y = 0, .width = 50, .height = 20 },
		.{ .x = 10, .y = 2, .width = 100, .height = 20 },  .{ .x = 5, .y = 38, .width = 90, .height = 24 },
		.{ .x = 95, .y = 95, .width = 100, .height = 20 },
	};
	const confidence = [_]f64{ 0.7, 0.95, 0.8, 0.9, 0.9, 0.7, 0.99 };
	const order = try outputOrder(testing.allocator, &boxes, &confidence, 4);
	defer testing.allocator.free(order);
	try testing.expectEqualSlices(usize, &.{ 4, 1, 2, 3, 6 }, order);
	// A single pass reads in layout order.
	const alone = try outputOrder(testing.allocator, boxes[0..4], confidence[0..4], 4);
	defer testing.allocator.free(alone);
	try testing.expectEqualSlices(usize, &.{ 0, 1, 2, 3 }, alone);
}

test "negative lines inside one large positive box keep their pass order" {
	// UNLV mag 8025_067: the positive pass read a dark panel as one tall line;
	// each white-on-black line read in the negative pass lies inside it. They
	// replace it but are not the same line, so none takes its place (they
	// moved to the top, +239 edits); they follow the positive lines.
	const B = layout.Box;
	const boxes = [_]B{
		.{ .x = 0, .y = 0, .width = 300, .height = 200 }, .{ .x = 0, .y = 250, .width = 100, .height = 20 },
		.{ .x = 10, .y = 10, .width = 100, .height = 20 }, .{ .x = 10, .y = 50, .width = 100, .height = 20 },
	};
	const confidence = [_]f64{ 0.3, 0.9, 0.9, 0.9 };
	const order = try outputOrder(testing.allocator, &boxes, &confidence, 2);
	defer testing.allocator.free(order);
	try testing.expectEqualSlices(usize, &.{ 1, 2, 3 }, order);
}

test "readPage levels a tilted page before finding lines" {
	const params = try testParams(testing.allocator);
	defer testing.allocator.free(params);
	const page = try Gray.init(testing.allocator, 900, 700);
	defer page.deinit(testing.allocator);
	@memset(page.pixels, 235);
	// Eight lines descending 4 degrees: tilted bands overlap without deskewing.
	const slope = @tan(@as(f32, 4) * std.math.pi / 180);
	for (0..8) |i| for (0..700) |dx| {
		if (dx % 6 >= 2) continue;
		const shift: usize = @intFromFloat(@round(@as(f32, @floatFromInt(dx)) * slope));
		for (0..22) |dy| page.pixels[(100 + i * 48 + dy + shift) * page.width + 80 + dx] = 30;
	};
	const text = try readPageWith(testing.allocator, &default_architecture, params, page, .{ .min_confidence = 0 });
	defer testing.allocator.free(text);
	try testing.expectEqual(@as(usize, 7), std.mem.count(u8, text, "\n"));
}

test "architecture id 2 resolves to the dense-frame recognizer" {
	const arch = architectureFor(2) orelse return error.TestExpectedArchitecture;
	try testing.expectEqual(model.parameterCount(&default_architecture), model.parameterCount(arch));
}

test "architecture id 3 adds a third temporal layer of 256 channels" {
	const arch = architectureFor(3) orelse return error.TestExpectedArchitecture;
	try testing.expectEqual(model.parameterCount(&default_architecture) + 256 * 256 * 5 + 256, model.parameterCount(arch));
	const a = try model.outputShape(&default_architecture, .{ .channels = 1, .height = default_line_height, .width = 400 });
	const b = try model.outputShape(arch, .{ .channels = 1, .height = default_line_height, .width = 400 });
	try testing.expectEqual(a, b);
}

test "line confidence is the mean best-class probability over non-blank frames" {
	const classes = 4;
	// Frame 0 blank (ignored), frame 1 certain class 2, frame 2 uniform.
	var scores = [_]f32{ 9, 0, 0, 0, 0, 0, 20, 0, 0, 0, 0, 0 };
	const lg: Logits = .{ .scores = &scores, .frames = 3, .classes = classes };
	// Frame 2 is a tie; the first maximal class (blank) wins, so it is ignored too.
	try testing.expectApproxEqAbs(@as(f64, 1), lineConfidence(lg), 1e-6);
	var uniform_letter = [_]f32{ 0, 1, 1, 1 };
	const one: Logits = .{ .scores = &uniform_letter, .frames = 1, .classes = classes };
	try testing.expectApproxEqAbs(std.math.e / (1 + 3 * std.math.e), lineConfidence(one), 1e-6);
	var all_blank = [_]f32{ 5, 0, 0, 0 };
	try testing.expectEqual(@as(f64, 0), lineConfidence(.{ .scores = &all_blank, .frames = 1, .classes = classes }));
}

/// A compact LM file over the charset trained on `text` (letters a-z, A-Z
/// folded), for word-layer tests.
fn testLmFile(allocator: Allocator, text: []const u8, order: usize) ![]u8 {
	const classes = charset.class_count;
	var counts = lm_file.Counts.init(order, classes);
	defer counts.deinit(allocator);
	const sequence = try charset.encode(allocator, text);
	defer allocator.free(sequence);
	try counts.train(allocator, sequence);
	const letter = try allocator.alloc(bool, classes);
	defer allocator.free(letter);
	const fold = try allocator.alloc(u32, classes);
	defer allocator.free(fold);
	for (letter, fold, 0..) |*l, *f, c| {
		const cp = charset.symbolOf(@intCast(c)) orelse 0;
		l.* = cp < 128 and std.ascii.isAlphabetic(@intCast(cp));
		f.* = if (l.*) charset.classOf(std.ascii.toLower(@intCast(cp))).? else @intCast(c);
	}
	var words: std.AutoArrayHashMapUnmanaged(u64, void) = .empty;
	defer words.deinit(allocator);
	var it = std.mem.tokenizeScalar(u8, text, ' ');
	while (it.next()) |w| {
		const word = try charset.encode(allocator, w);
		defer allocator.free(word);
		try words.put(allocator, lm_file.wordHash(fold, word), {});
	}
	return lm_file.build(allocator, &counts, words.keys(), letter, fold, .{});
}

/// Logits for a line "t?e" where the middle frame is "h" (0.45) or "b" (0.55),
/// with blank frames between letters.
fn ambiguousLogits(allocator: Allocator) !Logits {
	const classes = charset.class_count;
	const frames = 5;
	const scores = try allocator.alloc(f32, frames * classes);
	@memset(scores, @log(@as(f32, 1e-4)));
	const set = struct {
		fn at(s: []f32, t: usize, class: u32, p: f32) void {
			s[t * charset.class_count + class] = @log(p);
		}
	}.at;
	const cls = struct {
		fn of(ch: u8) u32 {
			return charset.classOf(ch).?;
		}
	}.of;
	set(scores, 0, cls('t'), 0.98);
	set(scores, 1, 0, 0.98);
	set(scores, 2, cls('h'), 0.45);
	set(scores, 2, cls('b'), 0.53);
	set(scores, 3, 0, 0.98);
	set(scores, 4, cls('e'), 0.98);
	return .{ .scores = scores, .frames = frames, .classes = classes };
}

test "without a word layer, decoding is best path; with one, the LM resolves a visual tie" {
	const lg = try ambiguousLogits(testing.allocator);
	defer testing.allocator.free(lg.scores);
	const plain = try decodeLogits(testing.allocator, lg, null);
	defer testing.allocator.free(plain);
	try testing.expectEqualStrings("tbe", plain);
	const bytes = try testLmFile(testing.allocator, "the then the other the they the", 3);
	defer testing.allocator.free(bytes);
	const lm_model = try lm_file.Model.load(bytes);
	const guided = try decodeLogits(testing.allocator, lg, .{ .lm = &lm_model });
	defer testing.allocator.free(guided);
	try testing.expectEqualStrings("the", guided);
}

test "the LM scores long s as s, so context decides a worn long s against f" {
	// A long s whose nub is worn reads a little more like f (0.53 against
	// 0.45). The LM, built from modern text, has seen "so" and never ſ: scored
	// as s, ſ is the likely letter; scored as itself it is as unseen as f.
	const classes = charset.class_count;
	const frames = 3;
	const scores = try testing.allocator.alloc(f32, frames * classes);
	defer testing.allocator.free(scores);
	@memset(scores, @log(@as(f32, 1e-4)));
	scores[charset.classOf(0x17F).?] = @log(@as(f32, 0.45));
	scores[charset.classOf('f').?] = @log(@as(f32, 0.53));
	scores[classes] = @log(@as(f32, 0.98));
	scores[2 * classes + charset.classOf('o').?] = @log(@as(f32, 0.98));
	const lg: Logits = .{ .scores = scores, .frames = frames, .classes = classes };
	const bytes = try testLmFile(testing.allocator, "so it is so we go so on so", 3);
	defer testing.allocator.free(bytes);
	const lm_model = try lm_file.Model.load(bytes);
	const guided = try decodeLogits(testing.allocator, lg, .{ .lm = &lm_model });
	defer testing.allocator.free(guided);
	try testing.expectEqualStrings("ſo", guided);
}

test "the word layer's defaults are the measured best decoder settings" {
	const d: WordLayer = .{ .lm = undefined };
	try testing.expectEqual(@as(usize, 16), d.beam.width);
	try testing.expectEqual(@as(f32, 0.22), d.beam.lm_weight);
	try testing.expectEqual(@as(f32, 0.25), d.beam.insertion_bonus);
	try testing.expectEqual(@as(f32, 0.2), d.beam.word_bonus);
	try testing.expectEqual(@as(f32, 0.1), d.beam.unknown_penalty);
	try testing.expectEqual(@as(usize, 3), d.beam.min_word_length);
	try testing.expectEqual(@as(f32, 5), d.lattice_beam);
}

test "reading a line or a page with a word layer returns valid UTF-8, and nothing for no frames" {
	const params = try testParams(testing.allocator);
	defer testing.allocator.free(params);
	const bytes = try testLmFile(testing.allocator, "the quick brown fox jumps over the lazy dog", 4);
	defer testing.allocator.free(bytes);
	const lm_model = try lm_file.Model.load(bytes);
	const layer: WordLayer = .{ .lm = &lm_model };
	const img = try stripes(testing.allocator, 300, 32);
	defer img.deinit(testing.allocator);
	const text = try readLineWith(testing.allocator, &default_architecture, params, img, layer, .keep);
	defer testing.allocator.free(text);
	try testing.expect(std.unicode.utf8ValidateSlice(text));
	const no_frames = try decodeLogits(testing.allocator, .{ .scores = &.{}, .frames = 0, .classes = charset.class_count }, layer);
	defer testing.allocator.free(no_frames);
	try testing.expectEqualStrings("", no_frames);
	const page = try Gray.init(testing.allocator, 500, 200);
	defer page.deinit(testing.allocator);
	@memset(page.pixels, 235);
	for ([_]u32{ 20, 70, 120 }) |top| for (top..top + 28) |y| for (30..430) |x| {
		if (x % 7 < 2) page.pixels[y * page.width + x] = 25;
	};
	const read = try readPageWith(testing.allocator, &default_architecture, params, page, .{ .min_confidence = 0, .word_layer = layer });
	defer testing.allocator.free(read);
	try testing.expectEqual(@as(usize, 2), std.mem.count(u8, read, "\n"));
	try testing.expect(std.unicode.utf8ValidateSlice(read));
}

test "page reading drops lines the recognizer is unsure of, unless asked not to" {
	const params = try testParams(testing.allocator);
	defer testing.allocator.free(params);
	const page = try Gray.init(testing.allocator, 500, 200);
	defer page.deinit(testing.allocator);
	@memset(page.pixels, 235);
	for ([_]u32{ 20, 70, 120 }) |top| for (top..top + 28) |y| for (30..430) |x| {
		if (x % 7 < 2) page.pixels[y * page.width + x] = 25;
	};
	// An untrained model is unsure of everything.
	const filtered = try readPage(testing.allocator, &default_architecture, params, page);
	defer testing.allocator.free(filtered);
	try testing.expectEqualStrings("", filtered);
	const all = try readPageWith(testing.allocator, &default_architecture, params, page, .{ .min_confidence = 0 });
	defer testing.allocator.free(all);
	try testing.expectEqual(@as(usize, 2), std.mem.count(u8, all, "\n"));
}

test "path glyphs map emission frames back to crop columns, split halfway between neighbors and shifted left" {
	// 100 x 10 crop: framed with 4 columns each side, 108 wide; 27 frames of 4 columns.
	const frames = 27;
	const classes = charset.class_count;
	const scores = try testing.allocator.alloc(f32, frames * classes);
	defer testing.allocator.free(scores);
	@memset(scores, 0);
	for (0..frames) |t| scores[t * classes + ctc.blank] = 1;
	scores[5 * classes + charset.classOf('A').?] = 2;
	scores[15 * classes + charset.classOf('B').?] = 2;
	const glyphs = try pathGlyphs(testing.allocator, .{ .scores = scores, .frames = frames, .classes = classes }, 100, 10);
	defer testing.allocator.free(glyphs);
	try testing.expectEqual(@as(usize, 2), glyphs.len);
	// Centers 5.5 x 4 - 4 = 18 and 15.5 x 4 - 4 = 58; the split is at 38.
	// Shifted a quarter of each width: A by 9.5 (clamped at 0), B by 15.5.
	try testing.expectEqualDeep(small_caps.Glyph{ .codepoint = 'A', .x0 = 0, .x1 = 29 }, glyphs[0]);
	try testing.expectEqualDeep(small_caps.Glyph{ .codepoint = 'B', .x0 = 23, .x1 = 85 }, glyphs[1]);
}

test "readPage reads the same text with any number of threads" {
	const params = try testParams(testing.allocator);
	defer testing.allocator.free(params);
	const page = try Gray.init(testing.allocator, 500, 420);
	defer page.deinit(testing.allocator);
	@memset(page.pixels, 235);
	// Eight lines of differing stripe patterns, so lines read differently.
	for (0..8) |k| for (20 + k * 50..48 + k * 50) |y| for (30..430) |x| {
		if (x % (5 + k) < 2) page.pixels[y * page.width + x] = 25;
	};
	const one = try readPageWith(testing.allocator, &default_architecture, params, page, .{ .min_confidence = 0, .threads = 1 });
	defer testing.allocator.free(one);
	try testing.expectEqual(@as(usize, 7), std.mem.count(u8, one, "\n"));
	for ([_]usize{ 0, 2, 3, 8, 64 }) |threads| {
		const many = try readPageWith(testing.allocator, &default_architecture, params, page, .{ .min_confidence = 0, .threads = threads });
		defer testing.allocator.free(many);
		try testing.expectEqualStrings(one, many);
	}
}
