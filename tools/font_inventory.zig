//! Developer tool (not shipped): font inventory and render probe.
//!
//!   ocrz-font-inventory scan [--hits FILE] [--instances FILE] < SOURCES.tsv > MANIFEST.tsv
//!     SOURCES.tsv lines are `source <TAB> path`. Writes one manifest row per
//!     face (collections have several): sha256 of the file, source, path, the
//!     font's own name-table fields (copyright, family, designer, license and
//!     license URL), the license class (tools/font_info.zig classify), outline
//!     kind, variable/color/bitmap-only flags and charset coverage. --hits
//!     writes every training-term hit with its sentence for a human to check;
//!     --instances writes variable fonts' named instances with coordinates.
//!   ocrz-font-inventory probe PATH FACE
//!     Validates the table directory, then renders every charset character the
//!     font maps at two sizes with stb_truetype. Exit 0 if it renders, 1 with a
//!     reason on stderr if it is rejected. Run it in a child process per font:
//!     stb_truetype can crash on malformed fonts, and a crash is a rejection.
const std = @import("std");
const ocrz = @import("ocrz");
const render = @import("render");
const info = @import("font_info");
const Allocator = std.mem.Allocator;

fn usage() noreturn {
	std.debug.print(
		\\usage: ocrz-font-inventory scan [--hits FILE] [--instances FILE] < SOURCES.tsv > MANIFEST.tsv
		\\       ocrz-font-inventory probe PATH FACE
		\\
	, .{});
	std.process.exit(2);
}

/// Basic Latin letters, digits and punctuation the trainer requires (corpus_split.coversBasicLatin).
const basic = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.,;:'\"!?()-";

pub const manifest_header = "sha256\tface\tfaces\tsource\tpath\tbytes\tfamily\tsubfamily\tfull_name\tcopyright\tmanufacturer\tdesigner\tlicense\tlicense_url\tlicense_class\ttraining_hits\tfs_type\toutline\tvariable\taxes\tnamed_instances\tcolor\tbitmap_only\tsymbol_cmap\tbasic_latin\tcharset_letters\tcharset_cover\tfamily_class\tpanose_family\terror\tlower_as_upper";

/// Charset symbols that are letters (for coverage), and every printable charset symbol.
fn charsetSets(arena: Allocator) !struct { letters: []u21, printable: []u21 } {
	var letters: std.ArrayList(u21) = .empty;
	var printable: std.ArrayList(u21) = .empty;
	for (ocrz.charset.symbols) |cp| {
		if (cp == ' ') continue;
		try printable.append(arena, cp);
		const is_letter = (cp < 0x80 and std.ascii.isAlphabetic(@intCast(cp))) or (cp >= 0xC0 and cp < 0x180 and cp != 0xD7 and cp != 0xF7);
		if (is_letter) try letters.append(arena, cp);
	}
	return .{ .letters = letters.items, .printable = printable.items };
}

/// Field text for a TSV cell: tabs, newlines and other control bytes become spaces.
fn cell(w: *std.Io.Writer, text: ?[]const u8) !void {
	const t = text orelse return;
	for (t) |ch| try w.writeByte(if (ch < 0x20 or ch == 0x7F) ' ' else ch);
}

const Sets = struct { letters: []u21, printable: []u21 };

fn scanFace(arena: Allocator, w: *std.Io.Writer, hits_w: ?*std.Io.Writer, inst_w: ?*std.Io.Writer, sets: Sets, sha: []const u8, source: []const u8, path: []const u8, bytes: []const u8, faces: u32, index: u32) !void {
	try w.print("{s}\t{d}\t{d}\t", .{ sha, index, faces });
	try cell(w, source);
	try w.writeByte('\t');
	try cell(w, path);
	try w.print("\t{d}\t", .{bytes.len});
	const face = info.Face.init(bytes, index) catch |err| {
		try w.print("\t" ** 23 ++ "{s}\n", .{@errorName(err)});
		return;
	};
	const typo = try info.name(arena, &face, .typographic_family);
	const family = typo orelse try info.name(arena, &face, .family);
	const sub = (try info.name(arena, &face, .typographic_subfamily)) orelse try info.name(arena, &face, .subfamily);
	const fields = [_]?[]const u8{ family, sub, try info.name(arena, &face, .full_name), try info.name(arena, &face, .copyright), try info.name(arena, &face, .manufacturer), try info.name(arena, &face, .designer), try info.name(arena, &face, .license), try info.name(arena, &face, .license_url) };
	for (fields) |f| {
		try cell(w, f);
		try w.writeByte('\t');
	}
	const license_text = try std.mem.join(arena, "\n", &.{ fields[3] orelse "", fields[6] orelse "", fields[7] orelse "" });
	const class = try info.classify(arena, license_text);
	const hits = try info.trainingHits(arena, license_text);
	try w.print("{s}\t{d}\t", .{ @tagName(class), hits.len });
	if (hits_w) |hw| for (hits) |at| {
		try hw.print("{s}\t{d}\t{s}\t", .{ sha, index, @tagName(class) });
		try cell(hw, family);
		try hw.writeByte('\t');
		try cell(hw, path);
		try hw.writeByte('\t');
		try cell(hw, info.sentenceAround(license_text, at));
		try hw.writeByte('\n');
	};
	const os2 = info.os2(&face);
	try w.print("{d}\t", .{if (os2) |o| o.fs_type else 0});
	const outline: []const u8 = if (face.has("glyf")) "glyf" else if (face.has("CFF ")) "cff" else if (face.has("CFF2")) "cff2" else "none";
	const vars = info.variations(arena, &face) catch null;
	try w.print("{s}\t{d}\t", .{ outline, @intFromBool(vars != null) });
	if (vars) |v| {
		for (v.axes, 0..) |a, i| try w.print("{s}{s}:{d}-{d}", .{ if (i > 0) "," else "", &a.tag, a.min, a.max });
		try w.print("\t{d}\t", .{v.instances.len});
		if (inst_w) |iw| for (v.instances) |inst| {
			try iw.print("{s}\t{d}\t", .{ sha, index });
			try cell(iw, family);
			try iw.writeByte('\t');
			try cell(iw, (try info.nameById(arena, &face, inst.name_id)) orelse "?");
			try iw.writeByte('\t');
			for (v.axes, inst.coords, 0..) |a, coord, k| try iw.print("{s}{s}={d}", .{ if (k > 0) "," else "", &a.tag, coord });
			try iw.writeByte('\t');
			try cell(iw, path);
			try iw.writeByte('\n');
		};
	} else try w.writeAll("\t0\t");
	const color = face.has("COLR") or face.has("CBDT") or face.has("sbix") or face.has("SVG ");
	const bitmap_only = std.mem.eql(u8, outline, "none") and (face.has("EBDT") or face.has("CBDT") or face.has("sbix") or face.has("bdat"));
	const cmap = info.Cmap.init(&face) catch null;
	var basic_cps: [basic.len]u21 = undefined;
	for (basic, 0..) |ch, i| basic_cps[i] = ch;
	const basic_ok = info.coverage(cmap, &basic_cps) == basic.len;
	try w.print("{d}\t{d}\t{d}\t{d}\t{d}/{d}\t{d}/{d}\t", .{
		@intFromBool(color),                          @intFromBool(bitmap_only),        @intFromBool(if (cmap) |m| m.symbol else false), @intFromBool(basic_ok),
		info.coverage(cmap, sets.letters),             sets.letters.len,                 info.coverage(cmap, sets.printable),             sets.printable.len,
	});
	try w.print("{d}\t{d}\t{s}\t{d}\n", .{ if (os2) |o| o.family_class else 0, if (os2) |o| o.panose_family else 0, if (cmap == null) "no-unicode-cmap" else if (!face.renderable()) "not-renderable" else "", info.lowerDrawnAsUpper(cmap) });
}

fn scan(gpa: Allocator, io: std.Io, args: []const [:0]const u8) !void {
	var hits_path: ?[]const u8 = null;
	var inst_path: ?[]const u8 = null;
	var i: usize = 0;
	while (i < args.len) : (i += 1) {
		if (std.mem.eql(u8, args[i], "--hits") and i + 1 < args.len) {
			i += 1;
			hits_path = args[i];
		} else if (std.mem.eql(u8, args[i], "--instances") and i + 1 < args.len) {
			i += 1;
			inst_path = args[i];
		} else usage();
	}
	var arena_state = std.heap.ArenaAllocator.init(gpa);
	defer arena_state.deinit();
	const arena = arena_state.allocator();
	const sets_raw = try charsetSets(arena);
	const sets: Sets = .{ .letters = sets_raw.letters, .printable = sets_raw.printable };

	var in_buf: [4096]u8 = undefined;
	var in = std.Io.File.stdin().reader(io, &in_buf);
	const list = try in.interface.allocRemaining(arena, .unlimited);

	var out_buf: [1 << 16]u8 = undefined;
	var out = std.Io.File.stdout().writer(io, &out_buf);
	const w = &out.interface;
	var hits_file: ?std.Io.File = null;
	var hits_buf: [1 << 14]u8 = undefined;
	var hits_writer: std.Io.File.Writer = undefined;
	if (hits_path) |p| {
		hits_file = try std.Io.Dir.cwd().createFile(io, p, .{});
		hits_writer = hits_file.?.writer(io, &hits_buf);
		try hits_writer.interface.writeAll("sha256\tface\tlicense_class\tfamily\tpath\tsentence\n");
	}
	var inst_file: ?std.Io.File = null;
	var inst_buf: [1 << 14]u8 = undefined;
	var inst_writer: std.Io.File.Writer = undefined;
	if (inst_path) |p| {
		inst_file = try std.Io.Dir.cwd().createFile(io, p, .{});
		inst_writer = inst_file.?.writer(io, &inst_buf);
		try inst_writer.interface.writeAll("sha256\tface\tfamily\tinstance\tcoordinates\tpath\n");
	}
	try w.writeAll(manifest_header ++ "\n");
	var lines = std.mem.splitScalar(u8, list, '\n');
	while (lines.next()) |line| {
		if (line.len == 0) continue;
		const tab = std.mem.indexOfScalar(u8, line, '\t') orelse return error.BadSourceLine;
		const source = line[0..tab];
		const path = line[tab + 1 ..];
		var file_arena = std.heap.ArenaAllocator.init(gpa);
		defer file_arena.deinit();
		const fa = file_arena.allocator();
		const bytes = std.Io.Dir.cwd().readFileAlloc(io, path, fa, .limited(512 << 20)) catch |err| {
			try w.print("{s}\t0\t0\t", .{"-" ** 64});
			try cell(w, source);
			try w.writeByte('\t');
			try cell(w, path);
			try w.print("\t0\t" ++ "\t" ** 23 ++ "read:{s}\n", .{@errorName(err)});
			continue;
		};
		const sha = info.sha256Hex(bytes);
		const faces = info.faceCount(bytes) catch 1;
		for (0..faces) |f| try scanFace(fa, w, if (hits_file != null) &hits_writer.interface else null, if (inst_file != null) &inst_writer.interface else null, sets, &sha, source, path, bytes, faces, @intCast(f));
	}
	try w.flush();
	if (hits_file) |f| {
		try hits_writer.interface.flush();
		f.close(io);
	}
	if (inst_file) |f| {
		try inst_writer.interface.flush();
		f.close(io);
	}
}

/// Validate, then render every mapped charset character at two sizes.
pub fn probeBytes(gpa: Allocator, bytes: []const u8, index: u32) ![]const u8 {
	const face = info.Face.init(bytes, index) catch |err| return @errorName(err);
	if (!face.renderable()) return "not-renderable";
	const font = render.Font.initFace(bytes, index) catch return "stb-init";
	var text: std.ArrayList(u8) = .empty;
	defer text.deinit(gpa);
	var mapped: usize = 0;
	for (ocrz.charset.symbols) |cp| {
		if (cp == ' ' or !font.hasGlyph(cp)) continue;
		var buf: [4]u8 = undefined;
		const n = std.unicode.utf8Encode(cp, &buf) catch unreachable;
		try text.appendSlice(gpa, buf[0..n]);
		mapped += 1;
	}
	if (mapped == 0) return "no-charset-glyphs";
	for ([_]f32{ 20, 48 }) |px| {
		const img = render.renderLine(gpa, &font, text.items, .{ .pixel_height = px }) catch |err| return @errorName(err);
		defer img.deinit(gpa);
		if (std.mem.min(u8, img.pixels) == 255) return "no-ink";
	}
	return "";
}

pub fn main(init: std.process.Init) !void {
	const gpa = std.heap.smp_allocator;
	const io = init.io;
	const args = try init.minimal.args.toSlice(init.arena.allocator());
	if (args.len < 2) usage();
	if (std.mem.eql(u8, args[1], "scan")) return scan(gpa, io, args[2..]);
	if (std.mem.eql(u8, args[1], "probe") and args.len == 4) {
		const index = std.fmt.parseInt(u32, args[3], 10) catch usage();
		const bytes = std.Io.Dir.cwd().readFileAlloc(io, args[2], gpa, .limited(512 << 20)) catch |err| {
			std.debug.print("reject: read {s}\n", .{@errorName(err)});
			std.process.exit(1);
		};
		const reason = try probeBytes(gpa, bytes, index);
		if (reason.len > 0) {
			std.debug.print("reject: {s}\n", .{reason});
			std.process.exit(1);
		}
		return;
	}
	usage();
}

// ── Tests ───────────────────────────────────────────────────────────

const testing = std.testing;

test "probe renders the fixture font and rejects malformed bytes without crashing" {
	const serif = @embedFile("test_font_serif");
	try testing.expectEqualStrings("", try probeBytes(testing.allocator, serif, 0));
	try testing.expectEqualStrings("BadTable", try probeBytes(testing.allocator, serif[0..4096], 0));
	try testing.expectEqualStrings("NotAFont", try probeBytes(testing.allocator, "definitely not a font file", 0));
	try testing.expectEqualStrings("FaceOutOfRange", try probeBytes(testing.allocator, serif, 3));
}
