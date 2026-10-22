//! Developer tool (not shipped; private track): the file-handling side of
//! tools/pdf_truth.zig, driven by tools/pdf-lines.
//!
//!   ocrz-pdf-lines classify DIR
//!     DIR holds, per sampled page N, N.html (pdftotext -bbox-layout),
//!     N.images (pdfimages -list), N.fonts (pdffonts) and optionally
//!     N.with.pgm and N.without.pgm (the page rendered with and without its
//!     text). Prints one TSV row: class, sampled, text, image_text,
//!     text_on_image, image, empty, unembedded, fonts
//!     (distinct names without subset tags, joined by |).
//!   ocrz-pdf-lines extract HTML IMAGES PAGE.pgm OUT_DIR ID
//!     Checks every line of one page and writes each accepted crop as
//!     OUT_DIR/ID-lNNN.pgm with its text in OUT_DIR/ID-lNNN.txt (the
//!     trainer's --real format). Prints one TSV row per line:
//!     `line <TAB> N <TAB> width <TAB> height <TAB> chars <TAB> text` or
//!     `reject <TAB> N <TAB> reason <TAB> text`; a page that yields no lines
//!     prints `reject <TAB> 0 <TAB> reason <TAB>`.
const std = @import("std");
const ocrz = @import("ocrz");
const truth = @import("pdf_truth");
const Allocator = std.mem.Allocator;

fn usage() noreturn {
	std.debug.print(
		\\usage: ocrz-pdf-lines classify DIR
		\\       ocrz-pdf-lines extract HTML IMAGES PAGE.pgm OUT_DIR ID
		\\
	, .{});
	std.process.exit(2);
}

/// TSV cell: control bytes (tabs, newlines) become spaces.
fn cell(w: *std.Io.Writer, text: []const u8) !void {
	for (text) |ch| try w.writeByte(if (ch < 0x20 or ch == 0x7F) ' ' else ch);
}

const limit: std.Io.Limit = .limited(256 << 20);

fn readOrEmpty(io: std.Io, dir: std.Io.Dir, arena: Allocator, name: []const u8) ![]const u8 {
	return dir.readFileAlloc(io, name, arena, limit) catch |err| switch (err) {
		error.FileNotFound => "",
		else => return err,
	};
}

/// A page render, or null if it is absent or not a readable PNM.
fn readRender(io: std.Io, dir: std.Io.Dir, arena: Allocator, name: []const u8) !?ocrz.image.Gray {
	const bytes = try readOrEmpty(io, dir, arena, name);
	if (bytes.len == 0) return null;
	return ocrz.image.decodePnm(arena, bytes) catch |err| switch (err) {
		error.OutOfMemory => return error.OutOfMemory,
		else => null,
	};
}

fn classify(io: std.Io, arena: Allocator, out: *std.Io.Writer, path: []const u8) !void {
	var dir = try std.Io.Dir.cwd().openDir(io, path, .{ .iterate = true });
	defer dir.close(io);
	var stems: std.ArrayList([]const u8) = .empty;
	var it = dir.iterate();
	while (try it.next(io)) |entry| {
		if (std.mem.endsWith(u8, entry.name, ".html")) try stems.append(arena, try arena.dupe(u8, entry.name[0 .. entry.name.len - 5]));
	}
	const pages = try arena.alloc(truth.PageInput, stems.items.len);
	for (stems.items, pages) |stem, *p| p.* = .{
		.html = try readOrEmpty(io, dir, arena, try std.fmt.allocPrint(arena, "{s}.html", .{stem})),
		.images = try readOrEmpty(io, dir, arena, try std.fmt.allocPrint(arena, "{s}.images", .{stem})),
		.fonts = try readOrEmpty(io, dir, arena, try std.fmt.allocPrint(arena, "{s}.fonts", .{stem})),
		.with_text = try readRender(io, dir, arena, try std.fmt.allocPrint(arena, "{s}.with.pgm", .{stem})),
		.without_text = try readRender(io, dir, arena, try std.fmt.allocPrint(arena, "{s}.without.pgm", .{stem})),
	};
	const s = try truth.summarize(arena, pages);
	try out.print("{s}\t{d}\t{d}\t{d}\t{d}\t{d}\t{d}\t{d}\t", .{ s.class.label(), pages.len, s.facts.text, s.facts.image_text, s.facts.text_on_image, s.facts.image, s.facts.empty, s.unembedded });
	for (s.fonts, 0..) |f, i| {
		if (i > 0) try out.writeByte('|');
		try cell(out, f);
	}
	try out.writeByte('\n');
}

fn extract(io: std.Io, arena: Allocator, out: *std.Io.Writer, args: []const []const u8) !void {
	const cwd = std.Io.Dir.cwd();
	const html = try cwd.readFileAlloc(io, args[0], arena, limit);
	const images = try readOrEmpty(io, cwd, arena, args[1]);
	const image = try ocrz.image.decodePnm(arena, try cwd.readFileAlloc(io, args[2], arena, limit));
	try cwd.createDirPath(io, args[3]);
	var dir = try cwd.openDir(io, args[3], .{});
	defer dir.close(io);
	const id = args[4];
	const plan = try truth.planPage(arena, html, images, image);
	if (plan.reject) |r| {
		try out.print("reject\t0\t{s}\t\n", .{@tagName(r)});
		return;
	}
	for (plan.outcomes) |o| {
		if (o.reject) |r| {
			try out.print("reject\t{d}\t{s}\t", .{ o.line, @tagName(r) });
			try cell(out, o.text);
			try out.writeByte('\n');
			continue;
		}
		const crop = o.crop.?;
		const pgm_name = try std.fmt.allocPrint(arena, "{s}-l{d:0>3}.pgm", .{ id, o.line });
		const txt_name = try std.fmt.allocPrint(arena, "{s}-l{d:0>3}.txt", .{ id, o.line });
		// Text first, image last: the trainer pairs an image with its text, so a
		// crash between the two writes leaves no image without its text.
		try dir.writeFile(io, .{ .sub_path = txt_name, .data = o.text });
		try dir.writeFile(io, .{ .sub_path = pgm_name, .data = try ocrz.image.encodePgm(arena, crop) });
		const chars = std.unicode.utf8CountCodepoints(o.text) catch o.text.len;
		try out.print("line\t{d}\t{d}\t{d}\t{d}\t{s}\n", .{ o.line, crop.width, crop.height, chars, o.text });
	}
}

pub fn main(init: std.process.Init) !void {
	const io = init.io;
	const arena = init.arena.allocator();
	const args = try init.minimal.args.toSlice(arena);
	if (args.len < 2) usage();
	var buffer: [64 << 10]u8 = undefined;
	var stdout = std.Io.File.stdout().writer(io, &buffer);
	const out = &stdout.interface;
	const command = args[1];
	if (std.mem.eql(u8, command, "-h") or std.mem.eql(u8, command, "--help")) usage();
	if (std.mem.eql(u8, command, "classify")) {
		if (args.len != 3) usage();
		try classify(io, arena, out, args[2]);
	} else if (std.mem.eql(u8, command, "extract")) {
		if (args.len != 7) usage();
		const rest = try arena.alloc([]const u8, 5);
		for (rest, args[2..7]) |*r, a| r.* = a;
		try extract(io, arena, out, rest);
	} else usage();
	try out.flush();
}
