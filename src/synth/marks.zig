//! Procedural reader marks for synthetic pages: highlighter strokes, pen and
//! pencil underlines, circles, brackets, arrows and similar annotations, drawn
//! on a transparent RGBA layer that a page composer lays over printed text.
//! Every mark is a pure function of its parameters and a seeded random source.
const std = @import("std");
const Allocator = std.mem.Allocator;
const Random = std.Random;

/// Straight-alpha RGBA layer, row-major, 4 bytes per pixel.
pub const Rgba = struct {
	width: u32,
	height: u32,
	pixels: []u8,

	pub fn init(allocator: Allocator, width: u32, height: u32) Allocator.Error!Rgba {
		const pixels = try allocator.alloc(u8, @as(usize, width) * height * 4);
		@memset(pixels, 0);
		return .{ .width = width, .height = height, .pixels = pixels };
	}

	pub fn deinit(self: Rgba, allocator: Allocator) void {
		allocator.free(self.pixels);
	}

	pub fn alpha(self: Rgba, x: u32, y: u32) u8 {
		return self.pixels[(@as(usize, y) * self.width + x) * 4 + 3];
	}
};

pub const Instrument = enum { ballpoint, felt_tip, fine_liner, fountain, pencil, colored_pencil, highlighter, marker };

pub const Ink = struct {
	instrument: Instrument,
	color: [3]u8,
	/// Nominal stroke width in pixels.
	width: f32,
	/// Peak opacity, 0..1 (highlighters are translucent).
	opacity: f32 = 1,
	/// Ballpoint only: share of the stroke where the ball skips (ink thins).
	skips: f32 = 0,
};

pub const Point = struct { x: f32, y: f32 };

pub const Box = struct { x: f32, y: f32, w: f32, h: f32 };

pub const Shape = enum { underline, double_underline, wavy_underline, circle, oval_twice, box, curly_bracket, margin_line, check, x_mark, strike, crosshatch, arrow, star, asterisk, caret, squiggle, spiral, highlight, highlight_twice };

/// Smooth 1-D value noise in [0,1]: random values at integer knots, blended
/// with smoothstep. Used for pressure, skips and streaks along a stroke.
const Noise1 = struct {
	knots: [64]f32,

	fn init(random: Random) Noise1 {
		var n: Noise1 = undefined;
		for (&n.knots) |*k| k.* = random.float(f32);
		return n;
	}

	fn at(self: *const Noise1, t: f32) f32 {
		const f = @mod(t, @as(f32, self.knots.len));
		const i: usize = @intFromFloat(@floor(f));
		const frac = f - @floor(f);
		const s = frac * frac * (3 - 2 * frac);
		return self.knots[i] * (1 - s) + self.knots[(i + 1) % self.knots.len] * s;
	}
};

/// Per-pixel paper grain for pencils: a hash of the pixel and a per-stroke seed.
fn grain(x: i32, y: i32, seed: u32) f32 {
	var h: u32 = @as(u32, @bitCast(x)) *% 0x27d4eb2d ^ @as(u32, @bitCast(y)) *% 0x165667b1 ^ seed;
	h ^= h >> 15;
	h *%= 0x85ebca6b;
	h ^= h >> 13;
	return @as(f32, @floatFromInt(h & 0xffff)) / 65535.0;
}

/// How an instrument lays ink: edge softness in pixels, how much pressure
/// changes the width, and whether width follows the stroke direction (a nib).
const InkModel = struct { soft: f32, pressure_effect: f32, nib: bool, grainy: bool, streaky: bool, square_ends: bool = false };

fn model(instrument: Instrument) InkModel {
	return switch (instrument) {
		.ballpoint => .{ .soft = 0.8, .pressure_effect = 0.35, .nib = false, .grainy = false, .streaky = false },
		.felt_tip => .{ .soft = 1.4, .pressure_effect = 0.1, .nib = false, .grainy = false, .streaky = false },
		.fine_liner => .{ .soft = 0.7, .pressure_effect = 0.05, .nib = false, .grainy = false, .streaky = false },
		.fountain => .{ .soft = 0.9, .pressure_effect = 0.3, .nib = true, .grainy = false, .streaky = false },
		.pencil, .colored_pencil => .{ .soft = 1.0, .pressure_effect = 0.3, .nib = false, .grainy = true, .streaky = false },
		.highlighter => .{ .soft = 1.0, .pressure_effect = 0.05, .nib = false, .grainy = false, .streaky = true, .square_ends = true },
		.marker => .{ .soft = 2.4, .pressure_effect = 0.1, .nib = false, .grainy = false, .streaky = false },
	};
}

fn unitDirection(a: Point, b: Point) Point {
	const length = std.math.hypot(b.x - a.x, b.y - a.y);
	if (length == 0) return .{ .x = 1, .y = 0 };
	return .{ .x = (b.x - a.x) / length, .y = (b.y - a.y) / length };
}

/// Ink one stroke along `path` onto `layer`: discs are stamped at sub-pixel
/// spacing along the polyline, their radius following a pressure profile that
/// tapers at both ends. Within one stroke coverage combines by maximum, so a
/// translucent ink is even; separate strokes composite over each other, so
/// overlapping highlighter strokes darken as real ones do.
pub fn drawStroke(allocator: Allocator, layer: Rgba, path: []const Point, ink: Ink, random: Random) Allocator.Error!void {
	if (path.len < 2) return;
	const m = model(ink.instrument);
	const cover = try allocator.alloc(f32, @as(usize, layer.width) * layer.height);
	defer allocator.free(cover);
	@memset(cover, 0);
	const pressure = Noise1.init(random);
	const skip_noise = Noise1.init(random);
	const streak = Noise1.init(random);
	const grain_seed = random.int(u32);
	const nib_angle = random.float(f32) * std.math.pi;

	var total: f32 = 0;
	for (path[1..], path[0 .. path.len - 1]) |b, a| total += std.math.hypot(b.x - a.x, b.y - a.y);
	if (total == 0) return;
	// Chisel tips end square: nothing before the first point or past the last
	// point along the stroke's direction there.
	const head = path[0];
	const tail = path[path.len - 1];
	const head_dir = unitDirection(path[0], path[1]);
	const tail_dir = unitDirection(path[path.len - 2], path[path.len - 1]);
	var min_x: i32 = std.math.maxInt(i32);
	var min_y: i32 = std.math.maxInt(i32);
	var max_x: i32 = std.math.minInt(i32);
	var max_y: i32 = std.math.minInt(i32);
	var travelled: f32 = 0;
	for (path[1..], path[0 .. path.len - 1]) |b, a| {
		const length = std.math.hypot(b.x - a.x, b.y - a.y);
		if (length == 0) continue;
		const ux = (b.x - a.x) / length;
		const uy = (b.y - a.y) / length;
		const steps: usize = @intFromFloat(@ceil(length / 0.4));
		for (0..steps + 1) |i| {
			const along = length * @as(f32, @floatFromInt(i)) / @as(f32, @floatFromInt(steps));
			const s = travelled + along;
			const t = s / total;
			// Taper at both ends; pressure wanders slowly along the stroke.
			const taper = @sqrt(@min(1, t / 0.06)) * @sqrt(@min(1, (1 - t) / 0.08));
			const press = 1 - m.pressure_effect + m.pressure_effect * (0.6 * taper + 0.4 * pressure.at(s / 40));
			var radius = ink.width / 2 * press;
			if (m.nib) radius *= 0.45 + 0.55 * @abs(@sin(std.math.atan2(uy, ux) - nib_angle));
			var strength = ink.opacity;
			if (ink.skips > 0 and skip_noise.at(s / 6) < ink.skips) strength *= 0.08;
			const cx = a.x + ux * along;
			const cy = a.y + uy * along;
			const reach = radius + m.soft;
			const x0: i32 = @intFromFloat(@floor(cx - reach));
			const y0: i32 = @intFromFloat(@floor(cy - reach));
			const x1: i32 = @intFromFloat(@ceil(cx + reach));
			const y1: i32 = @intFromFloat(@ceil(cy + reach));
			var y = @max(y0, 0);
			while (y <= @min(y1, @as(i32, @intCast(layer.height)) - 1)) : (y += 1) {
				var x = @max(x0, 0);
				while (x <= @min(x1, @as(i32, @intCast(layer.width)) - 1)) : (x += 1) {
					const dx = @as(f32, @floatFromInt(x)) - cx;
					const dy = @as(f32, @floatFromInt(y)) - cy;
					const d = @sqrt(dx * dx + dy * dy) - radius;
					const edge = std.math.clamp(0.5 - d / m.soft, 0, 1);
					if (edge == 0) continue;
					if (m.square_ends) {
						const px_f: f32 = @floatFromInt(x);
						const py_f: f32 = @floatFromInt(y);
						if ((px_f - head.x) * head_dir.x + (py_f - head.y) * head_dir.y < 0) continue;
						if ((px_f - tail.x) * tail_dir.x + (py_f - tail.y) * tail_dir.y > 0) continue;
					}
					var value = strength * edge;
					if (m.grainy) value *= 0.25 + 0.75 * grain(x, y, grain_seed);
					if (m.streaky) value *= 0.82 + 0.18 * streak.at((dx * -uy + dy * ux) / @max(radius, 1) * 6 + 32);
					const index = @as(usize, @intCast(y)) * layer.width + @as(usize, @intCast(x));
					cover[index] = @max(cover[index], value);
					min_x = @min(min_x, x);
					min_y = @min(min_y, y);
					max_x = @max(max_x, x);
					max_y = @max(max_y, y);
				}
			}
		}
		travelled += length;
	}
	if (max_x < min_x) return;
	// Composite the stroke over the layer (straight alpha "over").
	var y = min_y;
	while (y <= max_y) : (y += 1) {
		var x = min_x;
		while (x <= max_x) : (x += 1) {
			const index = @as(usize, @intCast(y)) * layer.width + @as(usize, @intCast(x));
			const a = cover[index];
			if (a <= 0) continue;
			const px = layer.pixels[index * 4 ..][0..4];
			const below: f32 = @as(f32, @floatFromInt(px[3])) / 255;
			const out = a + below * (1 - a);
			for (0..3) |c| {
				const src: f32 = @floatFromInt(ink.color[c]);
				const dst: f32 = @floatFromInt(px[c]);
				px[c] = @intFromFloat(@round((src * a + dst * below * (1 - a)) / out));
			}
			px[3] = @intFromFloat(@round(std.math.clamp(out, 0, 1) * 255));
		}
	}
}

/// A plausible ink for `instrument` in `color`: width and opacity drawn from
/// the instrument's range, at the scale of a page scanned near 300 dpi.
pub fn randomInk(random: Random, instrument: Instrument, color: [3]u8) Ink {
	return switch (instrument) {
		.ballpoint => .{ .instrument = instrument, .color = color, .width = between(random, 2, 3.5), .opacity = between(random, 0.8, 1), .skips = between(random, 0, 0.1) },
		.felt_tip => .{ .instrument = instrument, .color = color, .width = between(random, 3.5, 6), .opacity = between(random, 0.9, 1) },
		.fine_liner => .{ .instrument = instrument, .color = color, .width = between(random, 1.5, 2.5), .opacity = 1 },
		.fountain => .{ .instrument = instrument, .color = color, .width = between(random, 2.5, 5), .opacity = between(random, 0.85, 1) },
		.pencil, .colored_pencil => .{ .instrument = instrument, .color = color, .width = between(random, 2, 3.5), .opacity = between(random, 0.5, 0.8) },
		.highlighter => .{ .instrument = instrument, .color = color, .width = between(random, 24, 44), .opacity = between(random, 0.55, 0.8) },
		.marker => .{ .instrument = instrument, .color = color, .width = between(random, 6, 11), .opacity = 1 },
	};
}

/// A hand's path: points along `base`, displaced by a slow wander (a few
/// random sines) and a slight tremor, in proportion to the mark's size.
fn handPath(allocator: Allocator, random: Random, base: []const Point, size: f32) Allocator.Error![]Point {
	var out: std.ArrayList(Point) = .empty;
	errdefer out.deinit(allocator);
	var phases: [3]f32 = undefined;
	var freqs: [3]f32 = undefined;
	for (&phases, &freqs, 0..) |*p, *f, i| {
		p.* = random.float(f32) * std.math.tau;
		f.* = (0.3 + 0.5 * random.float(f32)) * @as(f32, @floatFromInt(i + 1));
	}
	const wander = size * (0.0015 + 0.003 * random.float(f32));
	var total: f32 = 0;
	for (base[1..], base[0 .. base.len - 1]) |b, a| total += std.math.hypot(b.x - a.x, b.y - a.y);
	var travelled: f32 = 0;
	for (base, 0..) |p, i| {
		if (i > 0) travelled += std.math.hypot(p.x - base[i - 1].x, p.y - base[i - 1].y);
		const t = if (total > 0) travelled / total else 0;
		var dx: f32 = 0;
		var dy: f32 = 0;
		for (phases, freqs) |ph, f| {
			dx += @sin(t * std.math.tau * f + ph) * wander;
			dy += @cos(t * std.math.tau * f * 1.3 + ph) * wander;
		}
		try out.append(allocator, .{ .x = p.x + dx + (random.float(f32) - 0.5) * 0.4, .y = p.y + dy + (random.float(f32) - 0.5) * 0.4 });
	}
	return out.toOwnedSlice(allocator);
}

const Builder = struct {
	allocator: Allocator,
	strokes: std.ArrayList([]Point) = .empty,
	current: std.ArrayList(Point) = .empty,

	fn point(self: *Builder, x: f32, y: f32) Allocator.Error!void {
		try self.current.append(self.allocator, .{ .x = x, .y = y });
	}

	/// Points along a straight segment, about one every 4 pixels.
	fn line(self: *Builder, a: Point, b: Point) Allocator.Error!void {
		const n: usize = @max(2, @as(usize, @intFromFloat(std.math.hypot(b.x - a.x, b.y - a.y) / 4)));
		for (0..n + 1) |i| {
			const t = @as(f32, @floatFromInt(i)) / @as(f32, @floatFromInt(n));
			try self.point(a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t);
		}
	}

	fn cubic(self: *Builder, p0: Point, p1: Point, p2: Point, p3: Point) Allocator.Error!void {
		for (0..33) |i| {
			const t = @as(f32, @floatFromInt(i)) / 32;
			const u = 1 - t;
			try self.point(u * u * u * p0.x + 3 * u * u * t * p1.x + 3 * u * t * t * p2.x + t * t * t * p3.x, u * u * u * p0.y + 3 * u * u * t * p1.y + 3 * u * t * t * p2.y + t * t * t * p3.y);
		}
	}

	fn end(self: *Builder) Allocator.Error!void {
		if (self.current.items.len >= 2) try self.strokes.append(self.allocator, try self.current.toOwnedSlice(self.allocator)) else self.current.clearRetainingCapacity();
	}

	fn deinit(self: *Builder) void {
		for (self.strokes.items) |s| self.allocator.free(s);
		self.strokes.deinit(self.allocator);
		self.current.deinit(self.allocator);
	}
};

fn between(random: Random, lo: f32, hi: f32) f32 {
	return lo + (hi - lo) * random.float(f32);
}

/// The ideal strokes of `shape` in `box`, before the hand's wander.
fn shapeStrokes(builder: *Builder, random: Random, shape: Shape, box: Box) Allocator.Error!void {
	const cx = box.x + box.w / 2;
	const cy = box.y + box.h / 2;
	const tau = std.math.tau;
	switch (shape) {
		.underline, .strike, .highlight => {
			const rise = box.h * between(random, -0.15, 0.15);
			const y = if (shape == .underline) box.y + box.h * 0.7 else cy;
			try builder.line(.{ .x = box.x, .y = y - rise / 2 }, .{ .x = box.x + box.w, .y = y + rise / 2 });
			try builder.end();
		},
		.highlight_twice => {
			const second = between(random, 0.55, 0.9);
			try builder.line(.{ .x = box.x, .y = box.y + box.h * 0.35 }, .{ .x = box.x + box.w, .y = box.y + box.h * 0.3 });
			try builder.end();
			try builder.line(.{ .x = box.x + box.w * 0.05, .y = box.y + box.h * 0.7 }, .{ .x = box.x + box.w * second, .y = box.y + box.h * 0.75 });
			try builder.end();
		},
		.double_underline => {
			const second = between(random, 0.6, 0.95);
			try builder.line(.{ .x = box.x, .y = box.y + box.h * 0.55 }, .{ .x = box.x + box.w, .y = box.y + box.h * 0.5 });
			try builder.end();
			try builder.line(.{ .x = box.x + box.w * 0.03, .y = box.y + box.h * 0.85 }, .{ .x = box.x + box.w * second, .y = box.y + box.h * 0.8 });
			try builder.end();
		},
		.wavy_underline, .squiggle => {
			const cycles = between(random, 3, 7);
			const vertical = shape == .squiggle;
			for (0..161) |i| {
				const t = @as(f32, @floatFromInt(i)) / 160;
				const wave = @sin(t * cycles * tau) * 0.3;
				if (vertical) try builder.point(cx + wave * box.w, box.y + t * box.h) else try builder.point(box.x + t * box.w, cy + wave * box.h);
			}
			try builder.end();
		},
		.circle, .oval_twice, .spiral => {
			const start = random.float(f32) * tau;
			const sweep: f32 = switch (shape) {
				.circle => tau * between(random, 0.88, 1.08),
				.oval_twice => tau * between(random, 1.85, 2.1),
				else => tau * between(random, 2.5, 4),
			};
			for (0..241) |i| {
				const t = @as(f32, @floatFromInt(i)) / 240;
				const angle = start + sweep * t;
				const shrink: f32 = if (shape == .spiral) 1 - 0.85 * t else 1 - 0.06 * t;
				try builder.point(cx + @cos(angle) * box.w / 2 * shrink, cy + @sin(angle) * box.h / 2 * shrink);
			}
			try builder.end();
		},
		.box => {
			const over = box.w * between(random, 0.02, 0.07);
			try builder.line(.{ .x = box.x - over, .y = box.y }, .{ .x = box.x + box.w + over, .y = box.y });
			try builder.end();
			try builder.line(.{ .x = box.x + box.w, .y = box.y - over }, .{ .x = box.x + box.w, .y = box.y + box.h + over });
			try builder.end();
			try builder.line(.{ .x = box.x + box.w + over, .y = box.y + box.h }, .{ .x = box.x - over, .y = box.y + box.h });
			try builder.end();
			try builder.line(.{ .x = box.x, .y = box.y + box.h + over }, .{ .x = box.x, .y = box.y - over });
			try builder.end();
		},
		.curly_bracket => {
			const x = box.x + box.w * 0.6;
			const tip = box.x + box.w * 0.2;
			const top: Point = .{ .x = x + box.w * 0.3, .y = box.y };
			const mid: Point = .{ .x = tip, .y = cy };
			const bottom: Point = .{ .x = x + box.w * 0.3, .y = box.y + box.h };
			try builder.cubic(top, .{ .x = x - box.w * 0.1, .y = box.y }, .{ .x = x + box.w * 0.1, .y = cy }, mid);
			try builder.cubic(mid, .{ .x = x + box.w * 0.1, .y = cy }, .{ .x = x - box.w * 0.1, .y = box.y + box.h }, bottom);
			try builder.end();
		},
		.margin_line => {
			try builder.line(.{ .x = cx, .y = box.y }, .{ .x = cx + box.w * between(random, -0.05, 0.05), .y = box.y + box.h });
			try builder.end();
		},
		.check => {
			try builder.line(.{ .x = box.x, .y = box.y + box.h * 0.55 }, .{ .x = box.x + box.w * 0.35, .y = box.y + box.h });
			try builder.line(.{ .x = box.x + box.w * 0.35, .y = box.y + box.h }, .{ .x = box.x + box.w, .y = box.y });
			try builder.end();
		},
		.x_mark => {
			try builder.line(.{ .x = box.x, .y = box.y }, .{ .x = box.x + box.w, .y = box.y + box.h });
			try builder.end();
			try builder.line(.{ .x = box.x + box.w, .y = box.y }, .{ .x = box.x, .y = box.y + box.h });
			try builder.end();
		},
		.crosshatch => {
			const passes: usize = @intFromFloat(between(random, 7, 13));
			for (0..2) |direction| {
				for (0..passes) |i| {
					const f = @as(f32, @floatFromInt(i)) / @as(f32, @floatFromInt(passes));
					const g = @as(f32, @floatFromInt(i + 1)) / @as(f32, @floatFromInt(passes));
					if (direction == 0) {
						try builder.line(.{ .x = box.x + box.w * f, .y = box.y + box.h }, .{ .x = box.x + box.w * g, .y = box.y });
					} else {
						try builder.line(.{ .x = box.x + box.w * f, .y = box.y }, .{ .x = box.x + box.w * g, .y = box.y + box.h });
					}
				}
				try builder.end();
			}
		},
		.arrow => {
			const arrow_head = @min(box.w, box.h) * 0.25 + @max(box.w, box.h) * 0.06;
			const leftward = random.boolean();
			const low: Point = .{ .x = box.x, .y = box.y + box.h * between(random, 0.5, 1) };
			const high: Point = .{ .x = box.x + box.w, .y = box.y + box.h * between(random, 0, 0.5) };
			const tail = if (leftward) high else low;
			const tip = if (leftward) low else high;
			const bend: Point = .{ .x = cx, .y = cy + box.h * between(random, -0.25, 0.25) };
			try builder.cubic(tail, bend, bend, tip);
			try builder.end();
			const angle = std.math.atan2(tip.y - bend.y, tip.x - bend.x);
			for ([_]f32{ 0.5, -0.5 }) |side| {
				const a = angle + std.math.pi + side;
				try builder.line(tip, .{ .x = tip.x + @cos(a) * arrow_head, .y = tip.y + @sin(a) * arrow_head });
				try builder.end();
			}
		},
		.star => {
			const start = -std.math.pi / 2.0 + between(random, -0.2, 0.2);
			for (0..6) |i| {
				const angle = start + @as(f32, @floatFromInt(i * 2 % 10)) * tau / 5;
				const next = start + @as(f32, @floatFromInt((i + 1) * 2 % 10)) * tau / 5;
				try builder.line(.{ .x = cx + @cos(angle) * box.w / 2, .y = cy + @sin(angle) * box.h / 2 }, .{ .x = cx + @cos(next) * box.w / 2, .y = cy + @sin(next) * box.h / 2 });
			}
			try builder.end();
		},
		.asterisk => {
			const turn = random.float(f32) * std.math.pi;
			for (0..3) |i| {
				const angle = turn + @as(f32, @floatFromInt(i)) * std.math.pi / 3;
				try builder.line(.{ .x = cx - @cos(angle) * box.w / 2, .y = cy - @sin(angle) * box.h / 2 }, .{ .x = cx + @cos(angle) * box.w / 2, .y = cy + @sin(angle) * box.h / 2 });
				try builder.end();
			}
		},
		.caret => {
			try builder.line(.{ .x = box.x, .y = box.y + box.h }, .{ .x = cx, .y = box.y });
			try builder.line(.{ .x = cx, .y = box.y }, .{ .x = box.x + box.w, .y = box.y + box.h });
			try builder.end();
		},
	}
}

/// Draw one mark of `shape` inside `box` with `ink`: the shape's ideal strokes,
/// moved by the hand's wander, each inked with drawStroke.
pub fn drawMark(allocator: Allocator, layer: Rgba, random: Random, shape: Shape, ink: Ink, box: Box) Allocator.Error!void {
	var builder: Builder = .{ .allocator = allocator };
	defer builder.deinit();
	try shapeStrokes(&builder, random, shape, box);
	const size = @max(box.w, box.h);
	for (builder.strokes.items) |stroke| {
		const path = try handPath(allocator, random, stroke, size);
		defer allocator.free(path);
		try drawStroke(allocator, layer, path, ink, random);
	}
}

// ── Tests ───────────────────────────────────────────────────────────

const testing = std.testing;

fn segmentDistance(p: Point, a: Point, b: Point) f32 {
	const dx = b.x - a.x;
	const dy = b.y - a.y;
	const t = std.math.clamp(((p.x - a.x) * dx + (p.y - a.y) * dy) / (dx * dx + dy * dy), 0, 1);
	return std.math.hypot(p.x - (a.x + t * dx), p.y - (a.y + t * dy));
}

fn maxAlphaInColumn(layer: Rgba, x: u32, y0: u32, y1: u32) u8 {
	var best: u8 = 0;
	var y = y0;
	while (y <= y1) : (y += 1) best = @max(best, layer.alpha(x, y));
	return best;
}

test "a straight pen stroke inks only near its path, without gaps" {
	const layer = try Rgba.init(testing.allocator, 500, 200);
	defer layer.deinit(testing.allocator);
	var prng = std.Random.DefaultPrng.init(1);
	const a: Point = .{ .x = 100, .y = 100 };
	const b: Point = .{ .x = 400, .y = 100 };
	const ink: Ink = .{ .instrument = .felt_tip, .color = .{ 10, 20, 200 }, .width = 4 };
	try drawStroke(testing.allocator, layer, &.{ a, b }, ink, prng.random());
	var y: u32 = 0;
	while (y < layer.height) : (y += 1) {
		var x: u32 = 0;
		while (x < layer.width) : (x += 1) {
			if (layer.alpha(x, y) == 0) continue;
			const d = segmentDistance(.{ .x = @floatFromInt(x), .y = @floatFromInt(y) }, a, b);
			try testing.expect(d <= ink.width / 2 + 2);
		}
	}
	var x: u32 = 110;
	while (x <= 390) : (x += 1) try testing.expect(maxAlphaInColumn(layer, x, 95, 105) >= 200);
}

test "the same seed draws the same mark" {
	const ink: Ink = .{ .instrument = .ballpoint, .color = .{ 20, 30, 160 }, .width = 3, .skips = 0.2 };
	var layers: [2]Rgba = undefined;
	for (&layers) |*l| {
		l.* = try Rgba.init(testing.allocator, 400, 300);
		var prng = std.Random.DefaultPrng.init(42);
		try drawMark(testing.allocator, l.*, prng.random(), .circle, ink, .{ .x = 50, .y = 50, .w = 300, .h = 200 });
	}
	defer for (layers) |l| l.deinit(testing.allocator);
	try testing.expectEqualSlices(u8, layers[0].pixels, layers[1].pixels);
	var inked: usize = 0;
	for (0..layers[0].pixels.len / 4) |i| inked += @intFromBool(layers[0].pixels[i * 4 + 3] > 0);
	try testing.expect(inked > 500);
}

test "a highlighter is translucent and darkens where two strokes overlap" {
	const layer = try Rgba.init(testing.allocator, 600, 200);
	defer layer.deinit(testing.allocator);
	var prng = std.Random.DefaultPrng.init(7);
	const ink: Ink = .{ .instrument = .highlighter, .color = .{ 250, 230, 40 }, .width = 36, .opacity = 0.45 };
	try drawStroke(testing.allocator, layer, &.{ .{ .x = 50, .y = 100 }, .{ .x = 350, .y = 100 } }, ink, prng.random());
	const single = layer.alpha(200, 100);
	try testing.expect(single <= @as(u8, @intFromFloat(@ceil(ink.opacity * 255))) + 1);
	try testing.expect(single >= @as(u8, @intFromFloat(ink.opacity * 255 * 0.5)));
	try drawStroke(testing.allocator, layer, &.{ .{ .x = 250, .y = 100 }, .{ .x = 550, .y = 100 } }, ink, prng.random());
	try testing.expect(layer.alpha(300, 100) > layer.alpha(200, 100));
	try testing.expect(layer.alpha(300, 100) > layer.alpha(500, 100));
}

fn interiorSpread(instrument: Instrument) !f32 {
	const layer = try Rgba.init(testing.allocator, 500, 100);
	defer layer.deinit(testing.allocator);
	var prng = std.Random.DefaultPrng.init(3);
	const ink: Ink = .{ .instrument = instrument, .color = .{ 60, 60, 60 }, .width = 8, .opacity = 0.8 };
	try drawStroke(testing.allocator, layer, &.{ .{ .x = 50, .y = 50 }, .{ .x = 450, .y = 50 } }, ink, prng.random());
	var sum: f32 = 0;
	var sum_sq: f32 = 0;
	var n: f32 = 0;
	var x: u32 = 100;
	while (x < 400) : (x += 1) {
		const a: f32 = @floatFromInt(layer.alpha(x, 50));
		sum += a;
		sum_sq += a * a;
		n += 1;
	}
	const mean = sum / n;
	return @sqrt(@max(sum_sq / n - mean * mean, 0));
}

test "pencil grain varies along the stroke while felt-tip ink is solid" {
	try testing.expect(try interiorSpread(.pencil) > 15);
	try testing.expect(try interiorSpread(.felt_tip) < 3);
}

test "every shape stays near its box and leaves the background transparent" {
	const box: Box = .{ .x = 150, .y = 120, .w = 300, .h = 160 };
	const slack_x = box.w * 0.2 + 12;
	const slack_y = box.h * 0.2 + 12;
	for (std.enums.values(Shape)) |shape| {
		for (0..8) |seed| {
			const layer = try Rgba.init(testing.allocator, 600, 400);
			defer layer.deinit(testing.allocator);
			var prng = std.Random.DefaultPrng.init(seed);
			const ink: Ink = if (shape == .highlight or shape == .highlight_twice)
				.{ .instrument = .highlighter, .color = .{ 240, 120, 180 }, .width = 30, .opacity = 0.4 }
			else
				.{ .instrument = .ballpoint, .color = .{ 0, 0, 0 }, .width = 3, .skips = 0.1 };
			try drawMark(testing.allocator, layer, prng.random(), shape, ink, box);
			var inked: usize = 0;
			var y: u32 = 0;
			while (y < layer.height) : (y += 1) {
				var x: u32 = 0;
				while (x < layer.width) : (x += 1) {
					if (layer.alpha(x, y) == 0) continue;
					inked += 1;
					const fx: f32 = @floatFromInt(x);
					const fy: f32 = @floatFromInt(y);
					if (fx < box.x - slack_x or fx > box.x + box.w + slack_x or fy < box.y - slack_y or fy > box.y + box.h + slack_y) {
						std.debug.print("{s} seed {d}: ink at ({d},{d})\n", .{ @tagName(shape), seed, x, y });
						return error.TestUnexpectedResult;
					}
				}
			}
			try testing.expect(inked > 50);
			try testing.expectEqual(@as(u8, 0), layer.alpha(0, 0));
			try testing.expectEqual(@as(u8, 0), layer.alpha(599, 399));
		}
	}
}

test "randomInk keeps every instrument's width and opacity in its range" {
	var prng = std.Random.DefaultPrng.init(11);
	for (std.enums.values(Instrument)) |instrument| {
		for (0..50) |_| {
			const ink = randomInk(prng.random(), instrument, .{ 1, 2, 3 });
			try testing.expectEqual(instrument, ink.instrument);
			try testing.expectEqualSlices(u8, &.{ 1, 2, 3 }, &ink.color);
			try testing.expect(ink.width > 0 and ink.width <= 48);
			try testing.expect(ink.opacity > 0 and ink.opacity <= 1);
			if (instrument == .highlighter) try testing.expect(ink.opacity <= 0.85 and ink.width >= 20) else try testing.expect(ink.width <= 12);
		}
	}
}

test "highlighter strokes end square, like a chisel tip, while pens end round" {
	var prng = std.Random.DefaultPrng.init(9);
	const hl = try Rgba.init(testing.allocator, 400, 200);
	defer hl.deinit(testing.allocator);
	try drawStroke(testing.allocator, hl, &.{ .{ .x = 50, .y = 100 }, .{ .x = 350, .y = 100 } }, .{ .instrument = .highlighter, .color = .{ 250, 230, 40 }, .width = 36, .opacity = 0.6 }, prng.random());
	try testing.expectEqual(@as(u8, 0), hl.alpha(45, 100));
	try testing.expectEqual(@as(u8, 0), hl.alpha(355, 100));
	try testing.expect(hl.alpha(56, 86) > 0);
	const pen = try Rgba.init(testing.allocator, 400, 200);
	defer pen.deinit(testing.allocator);
	try drawStroke(testing.allocator, pen, &.{ .{ .x = 50, .y = 100 }, .{ .x = 350, .y = 100 } }, .{ .instrument = .marker, .color = .{ 0, 0, 0 }, .width = 10 }, prng.random());
	try testing.expect(pen.alpha(47, 100) > 0);
}
