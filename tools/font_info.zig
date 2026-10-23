//! Developer-tool support (not shipped): read what a font file says about
//! itself, without trusting it. Pure functions over font bytes: bounds-checked
//! sfnt / TrueType Collection table directories, the OpenType `name` table
//! (copyright, family, designer, license fields), `cmap` lookups (formats 4,
//! 6 and 12) for charset coverage, `OS/2` class bytes, `fvar` named instances,
//! and a license-text classifier. Used by the font inventory and selection
//! (tools/font_inventory.zig) and by the trainer to reject malformed fonts
//! before stb_truetype, which does not bounds-check, ever sees them.
const std = @import("std");
const Allocator = std.mem.Allocator;

pub const Error = error{ Truncated, NotAFont, BadTable, FaceOutOfRange };

fn be16(b: []const u8, at: usize) Error!u16 {
	if (at + 2 > b.len) return error.Truncated;
	return std.mem.readInt(u16, b[at..][0..2], .big);
}

fn be32(b: []const u8, at: usize) Error!u32 {
	if (at + 4 > b.len) return error.Truncated;
	return std.mem.readInt(u32, b[at..][0..4], .big);
}

pub const Tag = [4]u8;

pub const TableRecord = struct { tag: Tag, offset: u32, length: u32 };

/// Number of faces: the count in a `ttcf` collection header, else 1.
pub fn faceCount(bytes: []const u8) Error!u32 {
	if (bytes.len < 12) return error.NotAFont;
	if (std.mem.eql(u8, bytes[0..4], "ttcf")) {
		const n = try be32(bytes, 8);
		if (n == 0 or n > 4096) return error.BadTable;
		_ = try be32(bytes, 12 + 4 * @as(usize, n - 1));
		return n;
	}
	return 1;
}

/// Byte offset of a face's offset table (0 for a single font).
pub fn faceOffset(bytes: []const u8, face: u32) Error!u32 {
	const n = try faceCount(bytes);
	if (face >= n) return error.FaceOutOfRange;
	if (!std.mem.eql(u8, bytes[0..4], "ttcf")) return 0;
	return be32(bytes, 12 + 4 * @as(usize, face));
}

/// One face's table directory, every table checked to lie inside the file.
pub const Face = struct {
	bytes: []const u8,
	version: u32,
	records: [max_tables]TableRecord,
	count: usize,

	pub const max_tables = 64;

	pub fn init(bytes: []const u8, face: u32) Error!Face {
		const base = try faceOffset(bytes, face);
		const version = try be32(bytes, base);
		switch (version) {
			0x00010000, 0x4F54544F, 0x74727565 => {}, // 1.0, 'OTTO', 'true'
			else => return error.NotAFont,
		}
		const n = try be16(bytes, base + 4);
		if (n == 0 or n > max_tables) return error.BadTable;
		var self: Face = .{ .bytes = bytes, .version = version, .records = undefined, .count = n };
		for (0..n) |i| {
			const at = base + 12 + 16 * i;
			if (at + 16 > bytes.len) return error.Truncated;
			const offset = try be32(bytes, at + 8);
			const length = try be32(bytes, at + 12);
			if (@as(u64, offset) + length > bytes.len) return error.BadTable;
			self.records[i] = .{ .tag = bytes[at..][0..4].*, .offset = offset, .length = length };
		}
		return self;
	}

	pub fn table(self: *const Face, tag: *const [4]u8) ?[]const u8 {
		for (self.records[0..self.count]) |r| {
			if (std.mem.eql(u8, &r.tag, tag)) return self.bytes[r.offset..][0..r.length];
		}
		return null;
	}

	pub fn has(self: *const Face, tag: *const [4]u8) bool {
		return self.table(tag) != null;
	}

	/// Tables stb_truetype needs before it will render anything: a usable cmap,
	/// metrics, and glyf+loca or CFF outlines (stb has no CFF2).
	pub fn renderable(self: *const Face) bool {
		for ([_]*const [4]u8{ "cmap", "head", "hhea", "hmtx", "maxp" }) |t| if (!self.has(t)) return false;
		if (self.has("glyf")) return self.has("loca");
		return self.has("CFF ");
	}
};

// ── name table ──────────────────────────────────────────────────────

pub const NameId = enum(u16) {
	copyright = 0,
	family = 1,
	subfamily = 2,
	full_name = 4,
	manufacturer = 8,
	designer = 9,
	license = 13,
	license_url = 14,
	typographic_family = 16,
	typographic_subfamily = 17,
	/// Any other ID (fvar instance names, for one).
	_,
};

/// Mac Roman bytes 0x80..0xFF as Unicode.
const mac_roman = [128]u16{
	0xC4, 0xC5, 0xC7, 0xC9, 0xD1, 0xD6, 0xDC, 0xE1, 0xE0, 0xE2, 0xE4, 0xE3, 0xE5, 0xE7, 0xE9, 0xE8,
	0xEA, 0xEB, 0xED, 0xEC, 0xEE, 0xEF, 0xF1, 0xF3, 0xF2, 0xF4, 0xF6, 0xF5, 0xFA, 0xF9, 0xFB, 0xFC,
	0x2020, 0xB0, 0xA2, 0xA3, 0xA7, 0x2022, 0xB6, 0xDF, 0xAE, 0xA9, 0x2122, 0xB4, 0xA8, 0x2260, 0xC6, 0xD8,
	0x221E, 0xB1, 0x2264, 0x2265, 0xA5, 0xB5, 0x2202, 0x2211, 0x220F, 0x3C0, 0x222B, 0xAA, 0xBA, 0x3A9, 0xE6, 0xF8,
	0xBF, 0xA1, 0xAC, 0x221A, 0x192, 0x2248, 0x2206, 0xAB, 0xBB, 0x2026, 0xA0, 0xC0, 0xC3, 0xD5, 0x152, 0x153,
	0x2013, 0x2014, 0x201C, 0x201D, 0x2018, 0x2019, 0xF7, 0x25CA, 0xFF, 0x178, 0x2044, 0x20AC, 0x2039, 0x203A, 0xFB01, 0xFB02,
	0x2021, 0xB7, 0x201A, 0x201E, 0x2030, 0xC2, 0xCA, 0xC1, 0xCB, 0xC8, 0xCD, 0xCE, 0xCF, 0xCC, 0xD3, 0xD4,
	0xF8FF, 0xD2, 0xDA, 0xDB, 0xD9, 0x131, 0x2C6, 0x2DC, 0xAF, 0x2D8, 0x2D9, 0x2DA, 0xB8, 0x2DD, 0x2DB, 0x2C7,
};

fn appendCodepoint(out: *std.ArrayList(u8), gpa: Allocator, cp: u21) Allocator.Error!void {
	var buf: [4]u8 = undefined;
	const n = std.unicode.utf8Encode(cp, &buf) catch std.unicode.utf8Encode(0xFFFD, &buf) catch unreachable;
	try out.appendSlice(gpa, buf[0..n]);
}

/// UTF-16BE to UTF-8; unpaired surrogates become U+FFFD.
fn decodeUtf16be(gpa: Allocator, raw: []const u8) Allocator.Error![]u8 {
	var out: std.ArrayList(u8) = .empty;
	errdefer out.deinit(gpa);
	var i: usize = 0;
	while (i + 1 < raw.len) : (i += 2) {
		const unit = std.mem.readInt(u16, raw[i..][0..2], .big);
		if (unit >= 0xD800 and unit < 0xDC00 and i + 3 < raw.len) {
			const low = std.mem.readInt(u16, raw[i + 2 ..][0..2], .big);
			if (low >= 0xDC00 and low < 0xE000) {
				try appendCodepoint(&out, gpa, @intCast(0x10000 + ((@as(u32, unit) - 0xD800) << 10) + (low - 0xDC00)));
				i += 2;
				continue;
			}
		}
		try appendCodepoint(&out, gpa, if (unit >= 0xD800 and unit < 0xE000) 0xFFFD else @intCast(unit));
	}
	return out.toOwnedSlice(gpa);
}

fn decodeMacRoman(gpa: Allocator, raw: []const u8) Allocator.Error![]u8 {
	var out: std.ArrayList(u8) = .empty;
	errdefer out.deinit(gpa);
	for (raw) |b| try appendCodepoint(&out, gpa, if (b < 0x80) b else mac_roman[b - 0x80]);
	return out.toOwnedSlice(gpa);
}

/// The best string for a name ID: Windows Unicode English (US) first, then any
/// Windows Unicode, then Unicode platform, then Mac Roman. Null if absent.
pub fn name(gpa: Allocator, face: *const Face, id: NameId) (Allocator.Error || Error)!?[]u8 {
	const t = face.table("name") orelse return null;
	const count = try be16(t, 2);
	const strings = try be16(t, 4);
	var best_rank: u8 = 0;
	var best: []const u8 = &.{};
	var best_utf16 = true;
	for (0..count) |i| {
		const at = 6 + 12 * i;
		const platform = try be16(t, at);
		const encoding = try be16(t, at + 2);
		const language = try be16(t, at + 4);
		if (try be16(t, at + 6) != @intFromEnum(id)) continue;
		const length = try be16(t, at + 8);
		const offset = try be16(t, at + 10);
		const start = @as(usize, strings) + offset;
		if (start + length > t.len) continue;
		const rank: u8 = switch (platform) {
			3 => if (encoding == 1 or encoding == 10 or encoding == 0) (if (language == 0x409) 5 else 4) else 0,
			0 => 3,
			1 => if (encoding == 0) (if (language == 0) 2 else 1) else 0,
			else => 0,
		};
		if (rank > best_rank) {
			best_rank = rank;
			best = t[start..][0..length];
			best_utf16 = platform != 1;
		}
	}
	if (best_rank == 0) return null;
	return if (best_utf16) try decodeUtf16be(gpa, best) else try decodeMacRoman(gpa, best);
}

// ── cmap ────────────────────────────────────────────────────────────

pub const Cmap = struct {
	sub: []const u8,
	format: u16,
	/// The (3,0) Windows Symbol encoding: letters sit at U+F0xx, not at their codes.
	symbol: bool,

	/// Choose the subtable stb_truetype would use (Windows Unicode BMP or full,
	/// or a Unicode-platform table), falling back to the symbol encoding.
	pub fn init(face: *const Face) Error!?Cmap {
		const t = face.table("cmap") orelse return null;
		const n = try be16(t, 2);
		var best: ?Cmap = null;
		var best_rank: u8 = 0;
		for (0..n) |i| {
			const platform = try be16(t, 4 + 8 * i);
			const encoding = try be16(t, 4 + 8 * i + 2);
			const offset = try be32(t, 4 + 8 * i + 4);
			if (offset + 4 > t.len) continue;
			const format = try be16(t, offset);
			if (format != 4 and format != 6 and format != 12) continue;
			const rank: u8 = switch (platform) {
				3 => switch (encoding) {
					10 => 5,
					1 => 4,
					0 => 1,
					else => 0,
				},
				0 => 3,
				else => 0,
			};
			if (rank > best_rank) {
				best_rank = rank;
				best = .{ .sub = t[offset..], .format = format, .symbol = platform == 3 and encoding == 0 };
			}
		}
		return best;
	}

	/// Glyph index for a codepoint (0 = missing). Malformed data reads as missing.
	pub fn glyph(self: Cmap, cp: u21) u32 {
		return self.lookup(cp) catch 0;
	}

	fn lookup(self: Cmap, cp: u21) Error!u32 {
		const s = self.sub;
		switch (self.format) {
			4 => {
				if (cp > 0xFFFF) return 0;
				const segx2 = try be16(s, 6);
				const seg_count = segx2 / 2;
				const ends = 14;
				const starts = ends + segx2 + 2;
				const deltas = starts + segx2;
				const ranges = deltas + segx2;
				for (0..seg_count) |i| {
					const end = try be16(s, ends + 2 * i);
					if (cp > end) continue;
					const start = try be16(s, starts + 2 * i);
					if (cp < start) return 0;
					const delta = try be16(s, deltas + 2 * i);
					const range = try be16(s, ranges + 2 * i);
					if (range == 0) return @as(u16, @truncate(@as(u32, cp) +% delta));
					const at = ranges + 2 * i + range + 2 * (@as(usize, cp) - start);
					const g = try be16(s, at);
					return if (g == 0) 0 else @as(u16, g +% delta);
				}
				return 0;
			},
			6 => {
				const first = try be16(s, 6);
				const count = try be16(s, 8);
				if (cp < first or cp >= @as(u32, first) + count) return 0;
				return try be16(s, 10 + 2 * (@as(usize, cp) - first));
			},
			12 => {
				const groups = try be32(s, 12);
				if (groups > s.len / 12) return error.BadTable;
				var lo: usize = 0;
				var hi: usize = groups;
				while (lo < hi) {
					const mid = (lo + hi) / 2;
					const start = try be32(s, 16 + 12 * mid);
					const end = try be32(s, 16 + 12 * mid + 4);
					if (cp < start) hi = mid else if (cp > end) lo = mid + 1 else return (try be32(s, 16 + 12 * mid + 8)) + (cp - start);
				}
				return 0;
			},
			else => return 0,
		}
	}
};

/// How many of `codepoints` the font maps to a glyph.
pub fn coverage(cmap: ?Cmap, codepoints: []const u21) usize {
	const m = cmap orelse return 0;
	var n: usize = 0;
	for (codepoints) |cp| {
		if (m.glyph(cp) != 0) n += 1;
	}
	return n;
}

/// How many of a..z share the glyph of their capital: 26 for unicase fonts,
/// whose lowercase is drawn as capitals and would mislabel training lines.
pub fn lowerDrawnAsUpper(cmap: ?Cmap) usize {
	const m = cmap orelse return 0;
	var n: usize = 0;
	for ('a'..'z' + 1) |cp| {
		const lower = m.glyph(@intCast(cp));
		if (lower != 0 and lower == m.glyph(@intCast(cp - 32))) n += 1;
	}
	return n;
}

// ── OS/2 and fvar ───────────────────────────────────────────────────

pub const Os2 = struct {
	/// IBM font class (high byte of sFamilyClass): 9 ornamentals, 10 scripts, 12 symbolic.
	family_class: u8,
	/// PANOSE bFamilyType: 2 Latin text, 3 hand written, 4 decorative, 5 symbol.
	panose_family: u8,
	/// Embedding permissions (fsType).
	fs_type: u16,
};

pub fn os2(face: *const Face) ?Os2 {
	const t = face.table("OS/2") orelse return null;
	if (t.len < 34) return null;
	return .{ .family_class = t[30], .panose_family = t[32], .fs_type = std.mem.readInt(u16, t[8..10], .big) };
}

/// A face's weight and slant as the font file declares them.
pub const Style = struct {
	/// OS/2 usWeightClass (400 regular, 700 bold); 700 or 400 from head.macStyle without OS/2.
	weight: u16,
	/// Weight 600 (semibold) and up, or a bold flag in OS/2 fsSelection or head.macStyle.
	bold: bool,
	/// Italic or oblique flag in OS/2 fsSelection, or italic in head.macStyle.
	italic: bool,
};

/// Bold and italic of a face from its tables (OS/2 usWeightClass and
/// fsSelection, head.macStyle), not from its name: training labels for style.
pub fn style(face: *const Face) Style {
	var mac: u16 = 0;
	if (face.table("head")) |h| if (h.len >= 46) {
		mac = std.mem.readInt(u16, h[44..46], .big);
	};
	const mac_bold = mac & 1 != 0;
	const mac_italic = mac & 2 != 0;
	var weight: u16 = if (mac_bold) 700 else 400;
	var selection: u16 = 0;
	if (face.table("OS/2")) |t| {
		if (t.len >= 6) {
			const w = std.mem.readInt(u16, t[4..6], .big);
			if (w > 0) weight = w;
		}
		if (t.len >= 64) selection = std.mem.readInt(u16, t[62..64], .big);
	}
	const italic_bit = 1 << 0;
	const bold_bit = 1 << 5;
	const oblique_bit = 1 << 9;
	return .{
		.weight = weight,
		.bold = weight >= 600 or selection & bold_bit != 0 or mac_bold,
		.italic = selection & (italic_bit | oblique_bit) != 0 or mac_italic,
	};
}

pub const Axis = struct { tag: Tag, min: f32, default: f32, max: f32 };
pub const Instance = struct { name_id: u16, coords: []f32 };
pub const Variations = struct { axes: []Axis, instances: []Instance };

fn fixed(raw: u32) f32 {
	return @as(f32, @floatFromInt(@as(i32, @bitCast(raw)))) / 65536.0;
}

/// Axes and named instances of a variable font (`fvar`), or null.
pub fn variations(gpa: Allocator, face: *const Face) (Allocator.Error || Error)!?Variations {
	const t = face.table("fvar") orelse return null;
	const axes_at = try be16(t, 4);
	const axis_count = try be16(t, 8);
	const axis_size = try be16(t, 10);
	const instance_count = try be16(t, 12);
	const instance_size = try be16(t, 14);
	if (axis_size < 20 or instance_size < 4 + 4 * @as(usize, axis_count)) return error.BadTable;
	const axes = try gpa.alloc(Axis, axis_count);
	for (axes, 0..) |*a, i| {
		const at = axes_at + @as(usize, axis_size) * i;
		if (at + 20 > t.len) return error.Truncated;
		a.* = .{ .tag = t[at..][0..4].*, .min = fixed(try be32(t, at + 4)), .default = fixed(try be32(t, at + 8)), .max = fixed(try be32(t, at + 12)) };
	}
	const instances = try gpa.alloc(Instance, instance_count);
	const first = axes_at + @as(usize, axis_size) * axis_count;
	for (instances, 0..) |*inst, i| {
		const at = first + @as(usize, instance_size) * i;
		const coords = try gpa.alloc(f32, axis_count);
		for (coords, 0..) |*c, k| c.* = fixed(try be32(t, at + 4 + 4 * k));
		inst.* = .{ .name_id = try be16(t, at), .coords = coords };
	}
	return .{ .axes = axes, .instances = instances };
}

/// Any string by raw name ID (fvar instance names are not in NameId).
pub fn nameById(gpa: Allocator, face: *const Face, id: u16) (Allocator.Error || Error)!?[]u8 {
	return name(gpa, face, @enumFromInt(id));
}

// ── License classification ──────────────────────────────────────────

pub const LicenseClass = enum {
	/// OFL, Apache, UFL, GPL with font exception, GUST, MIT, Bitstream Vera, CC0/CC-BY, public domain.
	open,
	/// Copyleft terms on the font itself (CC BY-SA, GPL without the font exception).
	share_alike,
	/// Proprietary or absent terms that do not address training: used (INTENT.md, Fonts).
	unclear,
	/// The license text forbids training or machine learning: excluded and logged.
	forbids_training,
};

fn containsFold(haystack: []const u8, needle: []const u8) bool {
	return std.ascii.indexOfIgnoreCase(haystack, needle) != null;
}

/// Terms that mean model training when they appear in a license.
/// Matched as whole words (no letter or digit on either side).
pub const training_terms = [_][]const u8{
	"machine learning", "machine-learning", "artificial intelligence", "neural", "train", "training", "trained",
	"data mining",      "text and data mining", "generative",          "large language model", "deep learning",
	"dataset",          "datasets",         "ai",                      "llm",    "llms",
};

fn isWordByte(ch: u8) bool {
	return std.ascii.isAlphanumeric(ch);
}

const prohibitions = [_][]const u8{ "not ", "prohibit", "forbid", "may not", "must not", "shall not", "no right", "without the prior", "without prior", "restrict", "except" };

/// Positions of training terms in `text`, for a human to read in context.
pub fn trainingHits(gpa: Allocator, license_text: []const u8) Allocator.Error![]usize {
	var hits: std.ArrayList(usize) = .empty;
	for (training_terms) |term| {
		var from: usize = 0;
		while (std.ascii.indexOfIgnoreCasePos(license_text, from, term)) |at| {
			const end = at + term.len;
			const whole = (at == 0 or !isWordByte(license_text[at - 1])) and (end == license_text.len or !isWordByte(license_text[end]));
			if (whole) try hits.append(gpa, at);
			from = end;
		}
	}
	std.mem.sort(usize, hits.items, {}, std.sort.asc(usize));
	return hits.toOwnedSlice(gpa);
}

/// The sentence around `at` (bounded by '.', ';' or newline, at most 300 bytes either side).
pub fn sentenceAround(license_text: []const u8, at: usize) []const u8 {
	var start = at;
	while (start > 0 and at - start < 300 and license_text[start - 1] != '.' and license_text[start - 1] != ';' and license_text[start - 1] != '\n') start -= 1;
	var end = at;
	while (end < license_text.len and end - at < 300 and license_text[end] != '.' and license_text[end] != ';' and license_text[end] != '\n') end += 1;
	return license_text[start..end];
}

/// Classify a font's own license text (copyright, license description and
/// URL joined). A training term in the same sentence as a prohibition word
/// forbids; otherwise open and share-alike markers decide; else unclear.
pub fn classify(gpa: Allocator, license_text: []const u8) Allocator.Error!LicenseClass {
	const hits = try trainingHits(gpa, license_text);
	defer gpa.free(hits);
	for (hits) |at| {
		const sentence = sentenceAround(license_text, at);
		for (prohibitions) |p| if (containsFold(sentence, p)) return .forbids_training;
	}
	// Permissive markers first: a font dual-licensed GPL and OFL may be taken under the OFL.
	for ([_][]const u8{
		"open font license", "scripts.sil.org/ofl", "openfontlicense.org", "ofl-1.1", "ofl 1.1",
		"apache license",    "apache.org/licenses", "ubuntu font licen", "gust font licen",
		"public domain",     "mit license",        "opensource.org/licenses/mit", "bitstream vera",
		"creative commons zero", "cc0",             "creativecommons.org/publicdomain", "creativecommons.org/licenses/by/",
		"lppl",              "latex project public license", "arphic public license", "ipa font license",
	}) |m| {
		if (containsFold(license_text, m)) return .open;
	}
	for ([_][]const u8{ "sharealike", "share-alike", "share alike", "cc by-sa", "cc-by-sa" }) |m| {
		if (containsFold(license_text, m)) return .share_alike;
	}
	const gpl = containsFold(license_text, "general public license") or containsFold(license_text, "gnu gpl") or containsFold(license_text, "gplv");
	if (gpl) return if (containsFold(license_text, "font exception") or containsFold(license_text, "font embedding exception") or containsFold(license_text, "as a special exception")) .open else .share_alike;
	return .unclear;
}

// ── Font list (the training selection) ──────────────────────────────

/// One selected face: `sha256 <TAB> face <TAB> category <TAB> family <TAB> path`.
/// Lines starting with '#' and blank lines are skipped.
pub const ListEntry = struct {
	sha256: []const u8,
	face: u32,
	category: []const u8,
	family: []const u8,
	path: []const u8,
};

pub const ListError = error{ BadListLine, BadSha256 };

pub fn parseFontList(gpa: Allocator, list: []const u8) (Allocator.Error || ListError)![]ListEntry {
	var entries: std.ArrayList(ListEntry) = .empty;
	errdefer entries.deinit(gpa);
	var lines = std.mem.splitScalar(u8, list, '\n');
	while (lines.next()) |raw| {
		const line = std.mem.trimEnd(u8, raw, "\r");
		if (line.len == 0 or line[0] == '#') continue;
		var fields = std.mem.splitScalar(u8, line, '\t');
		const sha = fields.next() orelse return error.BadListLine;
		const face_text = fields.next() orelse return error.BadListLine;
		const category = fields.next() orelse return error.BadListLine;
		const family = fields.next() orelse return error.BadListLine;
		const path = fields.rest();
		if (path.len == 0) return error.BadListLine;
		if (sha.len != 64) return error.BadSha256;
		for (sha) |ch| if (!std.ascii.isHex(ch)) return error.BadSha256;
		const face = std.fmt.parseInt(u32, face_text, 10) catch return error.BadListLine;
		try entries.append(gpa, .{ .sha256 = sha, .face = face, .category = category, .family = family, .path = path });
	}
	return entries.toOwnedSlice(gpa);
}

pub fn sha256Hex(bytes: []const u8) [64]u8 {
	var digest: [32]u8 = undefined;
	std.crypto.hash.sha2.Sha256.hash(bytes, &digest, .{});
	return std.fmt.bytesToHex(digest, .lower);
}

// ── Tests ───────────────────────────────────────────────────────────

const testing = std.testing;
const serif = @embedFile("test_font_serif");

test "name table of the fixture font: family, style, copyright and license fields" {
	const face = try Face.init(serif, 0);
	const gpa = testing.allocator;
	const family = (try name(gpa, &face, .family)).?;
	defer gpa.free(family);
	try testing.expectEqualStrings("Liberation Serif", family);
	const subfamily = (try name(gpa, &face, .subfamily)).?;
	defer gpa.free(subfamily);
	try testing.expectEqualStrings("Regular", subfamily);
	const copyright = (try name(gpa, &face, .copyright)).?;
	defer gpa.free(copyright);
	try testing.expect(containsFold(copyright, "copyright"));
	const license = (try name(gpa, &face, .license)).?;
	defer gpa.free(license);
	try testing.expect(containsFold(license, "Open Font License"));
	try testing.expectEqual(LicenseClass.open, try classify(gpa, license));
	try testing.expectEqual(@as(u32, 1), try faceCount(serif));
	try testing.expect(face.renderable());
	try testing.expect(face.has("glyf"));
	try testing.expect(!face.has("fvar"));
	try testing.expect((try variations(gpa, &face)) == null);
}

test "cmap coverage of the fixture font agrees with what it draws" {
	const face = try Face.init(serif, 0);
	const cmap = (try Cmap.init(&face)).?;
	try testing.expect(!cmap.symbol);
	const letters = [_]u21{ 'a', 'z', 'A', 'Z', 0xE9, 0x153, 0x2014 };
	try testing.expectEqual(letters.len, coverage(cmap, &letters));
	try testing.expectEqual(@as(u32, 0), cmap.glyph(0x4E2D)); // no CJK
	try testing.expectEqual(@as(u32, 0), cmap.glyph(0x1F600));
	try testing.expectEqual(@as(usize, 0), lowerDrawnAsUpper(cmap));
}

test "a cmap that sends lowercase to the capital glyphs is unicase" {
	// Format 4, one segment 'A'..'z' mapping each code to (code - 'A' + 1),
	// except that a..z reuse A..Z through a second delta segment.
	var sub: [14 + 4 * 2 * 3 + 2]u8 = @splat(0);
	const seg = [_][3]u16{ .{ 'A', 'Z', 1 -% @as(u16, 'A') }, .{ 'a', 'z', 1 -% @as(u16, 'a') }, .{ 0xFFFF, 0xFFFF, 1 } };
	std.mem.writeInt(u16, sub[0..2], 4, .big);
	std.mem.writeInt(u16, sub[6..8], seg.len * 2, .big);
	for (seg, 0..) |s, i| {
		std.mem.writeInt(u16, sub[14 + 2 * i ..][0..2], s[1], .big);
		std.mem.writeInt(u16, sub[14 + 6 + 2 + 2 * i ..][0..2], s[0], .big);
		std.mem.writeInt(u16, sub[14 + 12 + 2 + 2 * i ..][0..2], s[2], .big);
	}
	const unicase: Cmap = .{ .sub = &sub, .format = 4, .symbol = false };
	try testing.expectEqual(unicase.glyph('A'), unicase.glyph('a'));
	try testing.expect(unicase.glyph('q') != 0);
	try testing.expectEqual(@as(usize, 26), lowerDrawnAsUpper(unicase));
}

test "malformed fonts are rejected, never read out of bounds" {
	try testing.expectError(error.NotAFont, Face.init("not a font at all", 0));
	try testing.expectError(error.NotAFont, Face.init("", 0));
	// Truncated: the directory claims tables past the end of the bytes.
	try testing.expectError(error.BadTable, Face.init(serif[0..4096], 0));
	try testing.expectError(error.Truncated, Face.init(serif[0..20], 0));
	try testing.expectError(error.FaceOutOfRange, Face.init(serif, 1));
	// A collection header claiming more faces than the file holds.
	var ttc = [_]u8{ 't', 't', 'c', 'f', 0, 1, 0, 0, 0, 0, 0, 3, 0, 0, 0, 20 };
	try testing.expectError(error.Truncated, faceCount(&ttc));
	// A table record whose offset points past the end.
	var bad = try testing.allocator.dupe(u8, serif);
	defer testing.allocator.free(bad);
	std.mem.writeInt(u32, bad[12 + 8 ..][0..4], @intCast(bad.len + 10), .big);
	try testing.expectError(error.BadTable, Face.init(bad, 0));
	// A garbage cmap subtable reads as missing glyphs rather than crashing.
	const broken: Cmap = .{ .sub = &.{ 0, 4, 0, 20, 0, 0, 0, 200 }, .format = 4, .symbol = false };
	try testing.expectEqual(@as(u32, 0), broken.glyph('a'));
	const broken12: Cmap = .{ .sub = &.{ 0, 12, 0, 0, 0, 0, 0, 40, 0, 0, 0, 0, 0xff, 0xff, 0xff, 0xff }, .format = 12, .symbol = false };
	try testing.expectEqual(@as(u32, 0), broken12.glyph('a'));
}

test "license classifier over a set of real-world license strings" {
	const gpa = testing.allocator;
	const Case = struct { LicenseClass, []const u8 };
	const cases = [_]Case{
		.{ .open, "This Font Software is licensed under the SIL Open Font License, Version 1.1. This license is available with a FAQ at: https://openfontlicense.org" },
		.{ .open, "Licensed under the Apache License, Version 2.0" },
		.{ .open, "http://www.apache.org/licenses/LICENSE-2.0" },
		.{ .open, "Licensed under the Ubuntu Font Licence 1.0" },
		.{ .open, "This font is distributed under the GNU General Public License with font exception" },
		.{ .open, "Copyright (c) 2003 by Bitstream, Inc. All Rights Reserved. Bitstream Vera is a trademark of Bitstream, Inc." },
		.{ .open, "This font is in the public domain." },
		.{ .open, "This work is released under the GUST Font License" },
		.{ .share_alike, "Licensed under Creative Commons Attribution-ShareAlike 4.0" },
		.{ .share_alike, "This program is free software; you can redistribute it under the terms of the GNU General Public License" },
		.{ .open, "GPL- General Public License AND OFL-Open Font License" },
		.{ .unclear, "Copyright (c) 2017 Apple Inc. All rights reserved." },
		.{ .unclear, "Monotype Imaging Inc. Typeface (c) The Monotype Corporation plc. Data (c) The Monotype Corporation plc/Type Solutions Inc." },
		.{ .unclear, "" },
		.{ .unclear, "You may use this font to display and print content as permitted by the license terms for the product in which this font is included." },
		.{ .forbids_training, "You may not use this font software to train machine learning models." },
		.{ .forbids_training, "Use of the Font Software for training artificial intelligence systems is prohibited." },
		.{ .forbids_training, "Licensee shall not use the fonts in any dataset for AI training or text and data mining." },
		.{ .forbids_training, "Copyright Foo. Licensed under the SIL Open Font License; the fonts may not be used to train generative AI models." },
	};
	var wrong: usize = 0;
	for (cases) |case| {
		const got = try classify(gpa, case[1]);
		if (got != case[0]) {
			std.debug.print("classify(\"{s}\") = {s}, expected {s}\n", .{ case[1], @tagName(got), @tagName(case[0]) });
			wrong += 1;
		}
	}
	try testing.expectEqual(@as(usize, 0), wrong);
}

test "training hits point at the words, in context" {
	const gpa = testing.allocator;
	const text = "Copyright X. Use for training of neural network models is not permitted. Print freely.";
	const hits = try trainingHits(gpa, text);
	defer gpa.free(hits);
	try testing.expect(hits.len >= 2);
	try testing.expectEqualStrings(" Use for training of neural network models is not permitted", sentenceAround(text, hits[0]));
	// Words that merely contain "ai" are not hits.
	for ([_][]const u8{
		"Licensed under the SIL Open Font License, Version 1.1.",
		"https://github.com/cadsondemak/Bai-Jamjuree",
		"https://github.com/notofonts/tai-viet maintained by Thai type designers.",
		"Copyright Daisy Wain; Hawaiian and Taiwanese glyphs; retrained staff.",
	}) |clean| {
		const none = try trainingHits(gpa, clean);
		defer gpa.free(none);
		testing.expectEqual(@as(usize, 0), none.len) catch |e| {
			std.debug.print("false hit in: {s}\n", .{clean});
			return e;
		};
	}
	const ai = try trainingHits(gpa, "No AI-generated works. AI training is prohibited.");
	defer gpa.free(ai);
	try testing.expect(ai.len >= 2);
}

test "font list: entries, comments, paths with spaces and tabs; bad lines rejected" {
	const gpa = testing.allocator;
	const sha = "a" ** 64;
	const list = "# sha256\tface\tcategory\tfamily\tpath\n\n" ++ sha ++ "\t0\ttext\tLiberation Serif\t/fonts/Liberation Serif.ttf\r\n" ++ sha ++ "\t2\thandwriting\tZapfino\t/fonts/odd\tname.ttc\n";
	const entries = try parseFontList(gpa, list);
	defer gpa.free(entries);
	try testing.expectEqual(@as(usize, 2), entries.len);
	try testing.expectEqualStrings("/fonts/Liberation Serif.ttf", entries[0].path);
	try testing.expectEqualStrings("Liberation Serif", entries[0].family);
	try testing.expectEqual(@as(u32, 2), entries[1].face);
	try testing.expectEqualStrings("handwriting", entries[1].category);
	try testing.expectEqualStrings("/fonts/odd\tname.ttc", entries[1].path);
	try testing.expectError(error.BadListLine, parseFontList(gpa, sha ++ "\t0\ttext\n"));
	try testing.expectError(error.BadSha256, parseFontList(gpa, "abc\t0\ttext\tF\t/x.ttf\n"));
	try testing.expectError(error.BadListLine, parseFontList(gpa, sha ++ "\tx\ttext\tF\t/x.ttf\n"));
	try testing.expectEqualStrings(&sha256Hex("abc"), "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
}

test "style of the fixture faces: weight class, bold and italic from OS/2 and head" {
	const Expected = struct { bytes: []const u8, weight: u16, bold: bool, italic: bool };
	const cases = [_]Expected{
		.{ .bytes = serif, .weight = 400, .bold = false, .italic = false },
		.{ .bytes = @embedFile("test_font_serif_bold"), .weight = 700, .bold = true, .italic = false },
		.{ .bytes = @embedFile("test_font_serif_italic"), .weight = 400, .bold = false, .italic = true },
		.{ .bytes = @embedFile("test_font_serif_bold_italic"), .weight = 700, .bold = true, .italic = true },
	};
	for (cases) |c| {
		const face = try Face.init(c.bytes, 0);
		const s = style(&face);
		try testing.expectEqual(c.weight, s.weight);
		try testing.expectEqual(c.bold, s.bold);
		try testing.expectEqual(c.italic, s.italic);
	}
}
