//! Scan-degradation augmentations for synthetic training images: aged paper,
//! blur, sensor noise, coffee stains, water damage, skew and page curl.
//! Every operation is a pure function of its input image, parameters and a
//! seeded random source, so a training sample is reproducible from its seed.
const std = @import("std");
const Allocator = std.mem.Allocator;
const Random = std.Random;
const Gray = @import("ocrz").image.Gray;

pub const Aging = struct {
	/// Paper brightness after aging (255 = still white).
	paper: u8 = 255,
	/// Ink darkness (0 = pure black); faded ink is lighter.
	ink: u8 = 0,
	/// Amplitude of low-frequency blotchiness in the paper tone.
	mottle: f32 = 0,
};

fn toByte(value: f32) u8 {
	return @intFromFloat(@round(std.math.clamp(value, 0, 255)));
}

fn smoothstep(t: f32) f32 {
	return t * t * (3 - 2 * t);
}

/// Smooth 2-D value noise in [0,1]: random lattice values every `cell` pixels,
/// blended with smoothstep-weighted bilinear interpolation.
const ValueNoise = struct {
	cols: usize,
	cell: f32,
	lattice: [max_lattice]f32,

	const max_lattice = 17 * 17;

	fn init(random: Random, width: u32, height: u32, cells_across: usize) ValueNoise {
		const longest: f32 = @floatFromInt(@max(width, height));
		var n: ValueNoise = .{ .cols = cells_across + 1, .cell = @max(longest / @as(f32, @floatFromInt(cells_across)), 1), .lattice = undefined };
		for (&n.lattice) |*v| v.* = random.float(f32);
		return n;
	}

	fn sample(self: *const ValueNoise, x: f32, y: f32) f32 {
		const gx = x / self.cell;
		const gy = y / self.cell;
		const ix: usize = @intFromFloat(@floor(gx));
		const iy: usize = @intFromFloat(@floor(gy));
		const fx = smoothstep(gx - @floor(gx));
		const fy = smoothstep(gy - @floor(gy));
		const at = struct {
			fn f(n: *const ValueNoise, cx: usize, cy: usize) f32 {
				return n.lattice[(@min(cy, n.cols - 1) * n.cols + @min(cx, n.cols - 1)) % max_lattice];
			}
		}.f;
		const top = at(self, ix, iy) * (1 - fx) + at(self, ix + 1, iy) * fx;
		const bottom = at(self, ix, iy + 1) * (1 - fx) + at(self, ix + 1, iy + 1) * fx;
		return top * (1 - fy) + bottom * fy;
	}
};

/// Browned/yellowed paper and faded ink: remaps paper and ink levels, with
/// smooth value-noise mottling of the paper tone.
pub fn age(image: Gray, random: Random, params: Aging) void {
	const field = ValueNoise.init(random, image.width, image.height, 4);
	const ink: f32 = @floatFromInt(params.ink);
	for (0..image.height) |y| for (0..image.width) |x| {
		const i = y * image.width + x;
		const p: f32 = @floatFromInt(image.pixels[i]);
		var paper: f32 = @floatFromInt(params.paper);
		if (params.mottle > 0) paper -= params.mottle * field.sample(@floatFromInt(x), @floatFromInt(y));
		image.pixels[i] = toByte((paper * p + ink * (255 - p)) / 255);
	};
}

/// Separable Gaussian blur (defocus, scanner optics). sigma <= 0 is identity.
/// Edges are clamped so brightness is not pulled toward black at the border.
pub fn blur(allocator: Allocator, image: Gray, sigma: f32) Allocator.Error!void {
	if (sigma <= 0) return;
	const radius: usize = @intFromFloat(@ceil(3 * sigma));
	const kernel = try allocator.alloc(f32, 2 * radius + 1);
	defer allocator.free(kernel);
	var total: f32 = 0;
	for (kernel, 0..) |*k, i| {
		const d: f32 = @as(f32, @floatFromInt(i)) - @as(f32, @floatFromInt(radius));
		k.* = @exp(-(d * d) / (2 * sigma * sigma));
		total += k.*;
	}
	for (kernel) |*k| k.* /= total;

	const w = image.width;
	const h = image.height;
	const temp = try allocator.alloc(f32, image.pixels.len);
	defer allocator.free(temp);
	for (0..h) |y| for (0..w) |x| {
		var acc: f32 = 0;
		for (kernel, 0..) |k, i| {
			const sx = std.math.clamp(@as(i64, @intCast(x)) + @as(i64, @intCast(i)) - @as(i64, @intCast(radius)), 0, @as(i64, w) - 1);
			acc += k * @as(f32, @floatFromInt(image.pixels[y * w + @as(usize, @intCast(sx))]));
		}
		temp[y * w + x] = acc;
	};
	for (0..h) |y| for (0..w) |x| {
		var acc: f32 = 0;
		for (kernel, 0..) |k, i| {
			const sy = std.math.clamp(@as(i64, @intCast(y)) + @as(i64, @intCast(i)) - @as(i64, @intCast(radius)), 0, @as(i64, h) - 1);
			acc += k * temp[@as(usize, @intCast(sy)) * w + x];
		}
		image.pixels[y * w + x] = toByte(acc);
	};
}

/// Additive Gaussian sensor noise plus dark specks (dust). Zero amounts are identity.
pub fn noise(image: Gray, random: Random, sigma: f32, speck_probability: f32) void {
	for (image.pixels) |*p| {
		if (sigma > 0) p.* = toByte(@as(f32, @floatFromInt(p.*)) + random.floatNorm(f32) * sigma);
		if (speck_probability > 0 and random.float(f32) < speck_probability) p.* = @min(p.*, random.uintLessThan(u8, 90));
	}
}

pub const Stain = struct {
	center_x: f32,
	center_y: f32,
	radius: f32,
	/// Darkening of the stain interior, 0..1.
	tint: f32 = 0.15,
	/// Extra darkening at the dried rim (the tide line), 0..1.
	rim: f32 = 0.35,
};

/// Coffee-cup ring: a noisy-edged disk tinted lightly inside with a darker
/// tide line at its rim. Multiplicative, so it never lightens any pixel.
/// The edge wobble is a sum of three random-phase sinusoids in angle.
pub fn coffeeStain(image: Gray, random: Random, stain: Stain) void {
	var phases: [3]f32 = undefined;
	for (&phases) |*ph| ph.* = random.float(f32) * 2 * std.math.pi;
	const interior = ValueNoise.init(random, image.width, image.height, 8);
	const rim_width: f32 = 0.07;
	const reach = stain.radius * 1.2;
	const x0: usize = @intFromFloat(std.math.clamp(@floor(stain.center_x - reach), 0, @as(f32, @floatFromInt(image.width))));
	const x1: usize = @intFromFloat(std.math.clamp(@ceil(stain.center_x + reach), 0, @as(f32, @floatFromInt(image.width))));
	const y0: usize = @intFromFloat(std.math.clamp(@floor(stain.center_y - reach), 0, @as(f32, @floatFromInt(image.height))));
	const y1: usize = @intFromFloat(std.math.clamp(@ceil(stain.center_y + reach), 0, @as(f32, @floatFromInt(image.height))));
	for (y0..y1) |y| for (x0..x1) |x| {
		const dx = @as(f32, @floatFromInt(x)) - stain.center_x;
		const dy = @as(f32, @floatFromInt(y)) - stain.center_y;
		const angle = std.math.atan2(dy, dx);
		const wobble = 1 + 0.05 * @sin(3 * angle + phases[0]) + 0.03 * @sin(7 * angle + phases[1]) + 0.02 * @sin(13 * angle + phases[2]);
		const d = @sqrt(dx * dx + dy * dy) / (stain.radius * wobble);
		if (d > 1 + 2 * rim_width) continue;
		const inside: f32 = if (d <= 1) stain.tint * (0.7 + 0.3 * interior.sample(@floatFromInt(x), @floatFromInt(y))) else 0;
		const off = (d - 1) / rim_width;
		const rim = stain.rim * @exp(-off * off);
		const keep = std.math.clamp(1 - inside - rim, 0, 1);
		const i = y * image.width + x;
		image.pixels[i] = @min(image.pixels[i], toByte(@as(f32, @floatFromInt(image.pixels[i])) * keep));
	};
}

/// Bilinear sample with coordinates up to half a pixel outside clamped to the
/// edge; anything farther out is blank paper.
fn sampleBilinear(image: Gray, x: f32, y: f32) f32 {
	const w: f32 = @floatFromInt(image.width);
	const h: f32 = @floatFromInt(image.height);
	if (x < -0.5 or y < -0.5 or x > w - 0.5 or y > h - 0.5) return 255;
	const cx = std.math.clamp(x, 0, w - 1);
	const cy = std.math.clamp(y, 0, h - 1);
	const ix: u32 = @intFromFloat(@floor(cx));
	const iy: u32 = @intFromFloat(@floor(cy));
	const fx = cx - @floor(cx);
	const fy = cy - @floor(cy);
	const ix1 = @min(ix + 1, image.width - 1);
	const iy1 = @min(iy + 1, image.height - 1);
	const p = struct {
		fn f(img: Gray, px: u32, py: u32) f32 {
			return @floatFromInt(img.at(px, py));
		}
	}.f;
	const top = p(image, ix, iy) * (1 - fx) + p(image, ix1, iy) * fx;
	const bottom = p(image, ix, iy1) * (1 - fx) + p(image, ix1, iy1) * fx;
	return top * (1 - fy) + bottom * fy;
}

/// Rotate about the center by `radians` with bilinear sampling; uncovered area is paper white.
pub fn rotate(allocator: Allocator, image: Gray, radians: f32) Allocator.Error!void {
	if (radians == 0) return;
	const source = try allocator.dupe(u8, image.pixels);
	defer allocator.free(source);
	const src: Gray = .{ .width = image.width, .height = image.height, .pixels = source };
	const cx = (@as(f32, @floatFromInt(image.width)) - 1) / 2;
	const cy = (@as(f32, @floatFromInt(image.height)) - 1) / 2;
	const cos = @cos(radians);
	const sin = @sin(radians);
	for (0..image.height) |y| for (0..image.width) |x| {
		const dx = @as(f32, @floatFromInt(x)) - cx;
		const dy = @as(f32, @floatFromInt(y)) - cy;
		// Inverse rotation maps each destination pixel back into the source.
		const sx = cos * dx + sin * dy + cx;
		const sy = -sin * dx + cos * dy + cy;
		image.pixels[y * image.width + x] = toByte(sampleBilinear(src, sx, sy));
	};
}

/// Book-spine curl: bends each column vertically by a parabola that peaks at
/// one edge (`depth` pixels), as a page curves into the gutter.
pub fn curl(allocator: Allocator, image: Gray, depth: f32, toward_right: bool) Allocator.Error!void {
	if (depth == 0) return;
	const source = try allocator.dupe(u8, image.pixels);
	defer allocator.free(source);
	const src: Gray = .{ .width = image.width, .height = image.height, .pixels = source };
	const span: f32 = @floatFromInt(@max(image.width, 2) - 1);
	for (0..image.width) |x| {
		const t0 = @as(f32, @floatFromInt(x)) / span;
		const t = if (toward_right) t0 else 1 - t0;
		const shift = depth * t * t;
		for (0..image.height) |y| {
			image.pixels[y * image.width + x] = toByte(sampleBilinear(src, @floatFromInt(x), @as(f32, @floatFromInt(y)) - shift));
		}
	}
}

pub const WaterDamage = struct {
	center_x: f32,
	center_y: f32,
	radius: f32,
	/// Ink diffusion inside the wet area, as a blur sigma in pixels.
	smear: f32 = 2.5,
	/// Darkening along the dried boundary, 0..1.
	tide: f32 = 0.3,
};

/// Water damage: inside an irregular wet region ink diffuses (blurred toward
/// a smear) and the paper darkens slightly; a tide line marks the dry edge.
/// The region is a disk whose radius is modulated by smooth value noise.
pub fn waterDamage(allocator: Allocator, image: Gray, random: Random, damage: WaterDamage) Allocator.Error!void {
	const smeared = try Gray.init(allocator, image.width, image.height);
	defer smeared.deinit(allocator);
	@memcpy(smeared.pixels, image.pixels);
	try blur(allocator, smeared, damage.smear);
	const edge = ValueNoise.init(random, image.width, image.height, 6);
	const tide_width: f32 = 0.06;
	for (0..image.height) |y| for (0..image.width) |x| {
		const fx: f32 = @floatFromInt(x);
		const fy: f32 = @floatFromInt(y);
		const dx = fx - damage.center_x;
		const dy = fy - damage.center_y;
		const radius = damage.radius * (0.75 + 0.5 * edge.sample(fx, fy));
		const d = @sqrt(dx * dx + dy * dy) / radius;
		if (d > 1 + 3 * tide_width) continue;
		const i = y * image.width + x;
		const p: f32 = @floatFromInt(image.pixels[i]);
		// Soft wetness: 1 well inside, falling to 0 across the boundary.
		const wet = std.math.clamp((1 - d) / 0.15 + 0.5, 0, 1);
		var value = p * (1 - wet) + @as(f32, @floatFromInt(smeared.pixels[i])) * wet;
		value *= 1 - 0.05 * wet;
		const off = (d - 1) / tide_width;
		value *= 1 - damage.tide * @exp(-off * off);
		image.pixels[i] = toByte(value);
	};
}

/// Show-through of the reverse side: `verso` (same size) mirrored left-right is
/// multiplied in at `strength` (0..1). Never lightens.
pub fn bleedThrough(image: Gray, verso: Gray, strength: f32) void {
	if (strength <= 0) return;
	for (0..image.height) |y| for (0..image.width) |x| {
		const mx = image.width - 1 - @as(u32, @intCast(x));
		const v: f32 = if (y < verso.height and mx < verso.width) @floatFromInt(verso.at(mx, @intCast(y))) else 255;
		const i = y * image.width + x;
		const p: f32 = @floatFromInt(image.pixels[i]);
		image.pixels[i] = @min(image.pixels[i], toByte(p * (1 - strength * (1 - v / 255))));
	};
}

/// Horizontal shear about the vertical center (slanted or non-upright text):
/// x' = x + slope * (y - center_y). slope 0 is identity.
pub fn shear(allocator: Allocator, image: Gray, slope: f32) Allocator.Error!void {
	if (slope == 0) return;
	const source = try allocator.dupe(u8, image.pixels);
	defer allocator.free(source);
	const src: Gray = .{ .width = image.width, .height = image.height, .pixels = source };
	const cy = (@as(f32, @floatFromInt(image.height)) - 1) / 2;
	for (0..image.height) |y| {
		const offset = slope * (@as(f32, @floatFromInt(y)) - cy);
		for (0..image.width) |x| {
			image.pixels[y * image.width + x] = toByte(sampleBilinear(src, @as(f32, @floatFromInt(x)) - offset, @floatFromInt(y)));
		}
	}
}

/// Darkening toward the bound edge of a book page (gutter shadow). Never lightens.
/// Falloff is quartic so the shadow hugs the last few percent of the width.
pub fn gutterShadow(image: Gray, strength: f32, toward_right: bool) void {
	if (strength <= 0) return;
	const span: f32 = @floatFromInt(@max(image.width, 2) - 1);
	for (0..image.width) |x| {
		const t0 = @as(f32, @floatFromInt(x)) / span;
		const t = if (toward_right) t0 else 1 - t0;
		const keep = 1 - strength * t * t * t * t;
		for (0..image.height) |y| {
			const i = y * image.width + x;
			image.pixels[i] = @min(image.pixels[i], toByte(@as(f32, @floatFromInt(image.pixels[i])) * keep));
		}
	}
}

/// Low scan resolution: box-downsample by `factor` then bilinearly upsample back
/// to the original size. factor <= 1 is identity.
pub fn lowResolution(allocator: Allocator, image: Gray, factor: f32) Allocator.Error!void {
	if (factor <= 1) return;
	const sw: u32 = @max(1, @as(u32, @intFromFloat(@ceil(@as(f32, @floatFromInt(image.width)) / factor))));
	const sh: u32 = @max(1, @as(u32, @intFromFloat(@ceil(@as(f32, @floatFromInt(image.height)) / factor))));
	const sums = try allocator.alloc(f32, @as(usize, sw) * sh);
	defer allocator.free(sums);
	const counts = try allocator.alloc(f32, sums.len);
	defer allocator.free(counts);
	@memset(sums, 0);
	@memset(counts, 0);
	for (0..image.height) |y| for (0..image.width) |x| {
		const lx: usize = @min(sw - 1, @as(u32, @intFromFloat(@as(f32, @floatFromInt(x)) / factor)));
		const ly: usize = @min(sh - 1, @as(u32, @intFromFloat(@as(f32, @floatFromInt(y)) / factor)));
		sums[ly * sw + lx] += @floatFromInt(image.pixels[y * image.width + x]);
		counts[ly * sw + lx] += 1;
	};
	const small = try Gray.init(allocator, sw, sh);
	defer small.deinit(allocator);
	for (small.pixels, sums, counts) |*p, s, n| p.* = toByte(if (n > 0) s / n else 255);
	for (0..image.height) |y| for (0..image.width) |x| {
		const sx = (@as(f32, @floatFromInt(x)) + 0.5) / factor - 0.5;
		const sy = (@as(f32, @floatFromInt(y)) + 0.5) / factor - 0.5;
		image.pixels[y * image.width + x] = toByte(sampleBilinear(small, std.math.clamp(sx, 0, @as(f32, @floatFromInt(sw - 1))), std.math.clamp(sy, 0, @as(f32, @floatFromInt(sh - 1)))));
	};
}

/// Bilevel scanning: threshold to pure ink (0) and paper (255) at `split`
/// (0..1) of the way from the line's ink level to its paper level (1st and
/// 99th percentiles, so stray specks do not set the range), as 1-bit scans
/// and fax-style PDF compression store pages.
pub fn binarize(image: Gray, split: f32) void {
	var histogram = [_]usize{0} ** 256;
	for (image.pixels) |p| histogram[p] += 1;
	const ink: f32 = @floatFromInt(percentile(&histogram, image.pixels.len / 100));
	const paper: f32 = @floatFromInt(percentile(&histogram, image.pixels.len - 1 - image.pixels.len / 100));
	const threshold = ink + split * (paper - ink);
	for (image.pixels) |*p| p.* = if (@as(f32, @floatFromInt(p.*)) <= threshold) 0 else 255;
}

/// The gray level of the pixel at `rank` (0-based) in sorted order.
fn percentile(histogram: *const [256]usize, rank: usize) u8 {
	var count: usize = 0;
	for (histogram, 0..) |h, level| {
		count += h;
		if (count > rank) return @intCast(level);
	}
	return 255;
}

/// Ink spread: each pixel takes the darkest value within `radius` (a gray
/// min filter, i.e. dilation of the ink), blended in by `strength` 0..1, as
/// absorbent newsprint fattens strokes. Never lightens.
pub fn inkSpread(allocator: Allocator, image: Gray, radius: u32, strength: f32) Allocator.Error!void {
	try morph(allocator, image, radius, strength, true);
}

/// Ink erosion: each pixel takes the lightest value within `radius` (a gray
/// max filter), blended by `strength`, as worn type and faded ink thin and
/// break strokes. Never darkens.
pub fn inkErosion(allocator: Allocator, image: Gray, radius: u32, strength: f32) Allocator.Error!void {
	try morph(allocator, image, radius, strength, false);
}

/// Separable square-window min (darken) or max (lighten) filter with clamped
/// edges, blended into the image by `strength`.
fn morph(allocator: Allocator, image: Gray, radius: u32, strength: f32, darken: bool) Allocator.Error!void {
	if (radius == 0 or strength <= 0) return;
	const w = image.width;
	const h = image.height;
	const r: i64 = radius;
	const horizontal = try allocator.alloc(u8, image.pixels.len);
	defer allocator.free(horizontal);
	for (0..h) |y| for (0..w) |x| {
		var v: u8 = image.pixels[y * w + x];
		var d: i64 = -r;
		while (d <= r) : (d += 1) {
			const sx: usize = @intCast(std.math.clamp(@as(i64, @intCast(x)) + d, 0, @as(i64, w) - 1));
			const p = image.pixels[y * w + sx];
			v = if (darken) @min(v, p) else @max(v, p);
		}
		horizontal[y * w + x] = v;
	};
	for (0..h) |y| for (0..w) |x| {
		var v: u8 = horizontal[y * w + x];
		var d: i64 = -r;
		while (d <= r) : (d += 1) {
			const sy: usize = @intCast(std.math.clamp(@as(i64, @intCast(y)) + d, 0, @as(i64, h) - 1));
			const p = horizontal[sy * w + x];
			v = if (darken) @min(v, p) else @max(v, p);
		}
		const i = y * w + x;
		const orig: f32 = @floatFromInt(image.pixels[i]);
		image.pixels[i] = toByte(orig + strength * (@as(f32, @floatFromInt(v)) - orig));
	};
}

// ── Tests ───────────────────────────────────────────────────────────

const testing = std.testing;

/// A deterministic test card: white paper with dark strokes and a gradient bar.
fn testCard(allocator: Allocator) !Gray {
	const img = try Gray.init(allocator, 64, 32);
	for (0..img.height) |y| for (0..img.width) |x| {
		const stroke = (x % 9 < 2) and y > 6 and y < 26;
		const bar = y >= 28;
		img.pixels[y * img.width + x] = if (stroke) 10 else if (bar) @intCast(x * 4) else 255;
	};
	return img;
}

fn cloneImage(allocator: Allocator, img: Gray) !Gray {
	const copy = try Gray.init(allocator, img.width, img.height);
	@memcpy(copy.pixels, img.pixels);
	return copy;
}

fn mean(img: Gray) f64 {
	var total: u64 = 0;
	for (img.pixels) |p| total += p;
	return @as(f64, @floatFromInt(total)) / @as(f64, @floatFromInt(img.pixels.len));
}

fn rng(seed: u64) Random.DefaultPrng {
	return Random.DefaultPrng.init(seed);
}

test "zero-strength operations are identity" {
	const original = try testCard(testing.allocator);
	defer original.deinit(testing.allocator);
	const img = try cloneImage(testing.allocator, original);
	defer img.deinit(testing.allocator);
	var prng = rng(1);
	age(img, prng.random(), .{});
	try blur(testing.allocator, img, 0);
	noise(img, prng.random(), 0, 0);
	try rotate(testing.allocator, img, 0);
	try curl(testing.allocator, img, 0, true);
	try testing.expectEqualSlices(u8, original.pixels, img.pixels);
}

test "same seed gives identical output; different seed differs" {
	const a = try testCard(testing.allocator);
	defer a.deinit(testing.allocator);
	const b = try testCard(testing.allocator);
	defer b.deinit(testing.allocator);
	const d = try testCard(testing.allocator);
	defer d.deinit(testing.allocator);
	var ra = rng(42);
	var rb = rng(42);
	var rd = rng(43);
	for ([_]Gray{ a, b, d }, [_]*Random.DefaultPrng{ &ra, &rb, &rd }) |img, r| {
		age(img, r.random(), .{ .paper = 220, .ink = 40, .mottle = 12 });
		noise(img, r.random(), 6, 0.01);
		coffeeStain(img, r.random(), .{ .center_x = 30, .center_y = 16, .radius = 12 });
	}
	try testing.expectEqualSlices(u8, a.pixels, b.pixels);
	try testing.expect(!std.mem.eql(u8, a.pixels, d.pixels));
}

test "aging maps white paper toward the paper tone and black ink toward the ink tone" {
	const img = try testCard(testing.allocator);
	defer img.deinit(testing.allocator);
	var prng = rng(7);
	age(img, prng.random(), .{ .paper = 200, .ink = 60, .mottle = 0 });
	try testing.expectEqual(@as(u8, 200), img.at(5, 2)); // former white paper
	const ink = img.at(0, 10); // former ink at 10
	try testing.expect(ink >= 60 and ink <= 66);
}

test "aging and stains never lighten any pixel" {
	const original = try testCard(testing.allocator);
	defer original.deinit(testing.allocator);
	const img = try cloneImage(testing.allocator, original);
	defer img.deinit(testing.allocator);
	var prng = rng(9);
	age(img, prng.random(), .{ .paper = 215, .ink = 0, .mottle = 20 });
	coffeeStain(img, prng.random(), .{ .center_x = 20, .center_y = 10, .radius = 15 });
	for (original.pixels, img.pixels) |before, after| try testing.expect(after <= before);
}

test "coffee stain darkens its rim more than its interior and leaves far pixels alone" {
	const img = try Gray.init(testing.allocator, 101, 101);
	defer img.deinit(testing.allocator);
	@memset(img.pixels, 255);
	var prng = rng(3);
	coffeeStain(img, prng.random(), .{ .center_x = 50, .center_y = 50, .radius = 30, .tint = 0.1, .rim = 0.4 });
	try testing.expect(img.at(50, 50) < 255);
	try testing.expect(img.at(50, 50) > img.at(80, 50) or img.at(50, 50) > img.at(50, 20));
	try testing.expectEqual(@as(u8, 255), img.at(0, 0));
	try testing.expectEqual(@as(u8, 255), img.at(100, 100));
}

test "blur preserves mean brightness and softens edges" {
	const img = try testCard(testing.allocator);
	defer img.deinit(testing.allocator);
	const before_mean = mean(img);
	try blur(testing.allocator, img, 1.5);
	try testing.expectApproxEqAbs(before_mean, mean(img), 1.5);
	try testing.expect(img.at(0, 16) > 10); // stroke lightened by neighbors
	try testing.expect(img.at(4, 16) < 255); // paper darkened by neighbors
}

test "noise keeps the mean close and changes pixels" {
	const original = try testCard(testing.allocator);
	defer original.deinit(testing.allocator);
	const img = try cloneImage(testing.allocator, original);
	defer img.deinit(testing.allocator);
	var prng = rng(11);
	noise(img, prng.random(), 8, 0);
	try testing.expectApproxEqAbs(mean(original), mean(img), 3);
	try testing.expect(!std.mem.eql(u8, original.pixels, img.pixels));
}

test "rotation by 2*pi is identity up to resampling; small rotation moves strokes" {
	const original = try testCard(testing.allocator);
	defer original.deinit(testing.allocator);
	const img = try cloneImage(testing.allocator, original);
	defer img.deinit(testing.allocator);
	try rotate(testing.allocator, img, 2 * std.math.pi);
	for (original.pixels, img.pixels) |a, b| try testing.expect(@abs(@as(i16, a) - @as(i16, b)) <= 2);
	try rotate(testing.allocator, img, 0.1);
	try testing.expect(!std.mem.eql(u8, original.pixels, img.pixels));
	try testing.expectEqual(original.width, img.width);
}

test "curl bends rows near the curled edge but not the flat edge" {
	const img = try Gray.init(testing.allocator, 100, 40);
	defer img.deinit(testing.allocator);
	@memset(img.pixels, 255);
	for (0..img.width) |x| img.pixels[20 * img.width + x] = 0; // a horizontal rule at y=20
	try curl(testing.allocator, img, 6, true);
	try testing.expect(img.at(0, 20) < 128); // flat edge: rule still at y=20
	try testing.expect(img.at(99, 20) > 128); // curled edge: rule moved away
	var found = false;
	for (10..30) |y| if (img.at(99, @intCast(y)) < 128) {
		found = true;
	};
	try testing.expect(found);
}

test "new operations are identity at zero strength" {
	const original = try testCard(testing.allocator);
	defer original.deinit(testing.allocator);
	const img = try cloneImage(testing.allocator, original);
	defer img.deinit(testing.allocator);
	const white = try Gray.init(testing.allocator, img.width, img.height);
	defer white.deinit(testing.allocator);
	@memset(white.pixels, 255);
	bleedThrough(img, original, 0);
	bleedThrough(img, white, 1);
	try shear(testing.allocator, img, 0);
	gutterShadow(img, 0, true);
	try lowResolution(testing.allocator, img, 1);
	try testing.expectEqualSlices(u8, original.pixels, img.pixels);
}

test "bleed-through adds mirrored faint ink and never lightens" {
	const recto = try Gray.init(testing.allocator, 10, 1);
	defer recto.deinit(testing.allocator);
	@memset(recto.pixels, 255);
	recto.pixels[9] = 100;
	const verso = try Gray.init(testing.allocator, 10, 1);
	defer verso.deinit(testing.allocator);
	@memset(verso.pixels, 255);
	verso.pixels[0] = 0; // appears at x = 9 after mirroring, and at x=0 nothing
	verso.pixels[9] = 0; // appears at x = 0
	bleedThrough(recto, verso, 0.2);
	try testing.expectEqual(@as(u8, 204), recto.pixels[0]);
	try testing.expectEqual(@as(u8, 80), recto.pixels[9]);
	try testing.expectEqual(@as(u8, 255), recto.pixels[5]);
}

test "shear moves the top and bottom rows in opposite directions" {
	const img = try Gray.init(testing.allocator, 41, 21);
	defer img.deinit(testing.allocator);
	@memset(img.pixels, 255);
	for (0..img.height) |y| img.pixels[y * img.width + 20] = 0; // vertical rule at x=20
	try shear(testing.allocator, img, 0.2);
	try testing.expect(img.at(20, 10) < 128); // center row unmoved
	try testing.expect(img.at(18, 0) < 128); // top row shifted left by 2
	try testing.expect(img.at(22, 20) < 128); // bottom row shifted right by 2
}

test "gutter shadow darkens the bound edge most and never lightens" {
	const img = try Gray.init(testing.allocator, 50, 4);
	defer img.deinit(testing.allocator);
	@memset(img.pixels, 255);
	gutterShadow(img, 0.5, true);
	try testing.expect(img.at(49, 0) < img.at(40, 0));
	try testing.expect(img.at(40, 0) <= img.at(0, 0));
	try testing.expect(img.at(49, 0) <= 130);
	for (img.pixels) |p| try testing.expect(p <= 255);
}

test "low resolution keeps size, keeps mean, loses fine detail" {
	const img = try testCard(testing.allocator);
	defer img.deinit(testing.allocator);
	const before_mean = mean(img);
	try lowResolution(testing.allocator, img, 3);
	try testing.expectEqual(@as(u32, 64), img.width);
	try testing.expectEqual(@as(u32, 32), img.height);
	try testing.expectApproxEqAbs(before_mean, mean(img), 6);
	try testing.expect(img.at(0, 16) > 10); // 2-px strokes blurred by 3x downsampling
}

test "water damage smears ink inside the wet region and darkens its boundary" {
	const img = try Gray.init(testing.allocator, 120, 60);
	defer img.deinit(testing.allocator);
	@memset(img.pixels, 255);
	for (0..img.height) |y| for (0..img.width) |x| {
		if (x % 10 < 2 and y > 20 and y < 40) img.pixels[y * img.width + x] = 0;
	};
	const original = try cloneImage(testing.allocator, img);
	defer original.deinit(testing.allocator);
	var prng = rng(5);
	try waterDamage(testing.allocator, img, prng.random(), .{ .center_x = 30, .center_y = 30, .radius = 25 });
	try testing.expect(img.at(30, 30) > 0); // a stroke at the center has diffused
	try testing.expect(img.at(32, 30) < 255); // ink spread into neighboring paper
	try testing.expectEqualSlices(u8, original.pixels[100..120], img.pixels[100..120]); // far corner of row 0 untouched
}

test "ink spread thickens strokes and ink erosion thins them, monotonically" {
	const original = try testCard(testing.allocator);
	defer original.deinit(testing.allocator);
	const spread = try cloneImage(testing.allocator, original);
	defer spread.deinit(testing.allocator);
	try inkSpread(testing.allocator, spread, 1, 1);
	const eroded = try cloneImage(testing.allocator, original);
	defer eroded.deinit(testing.allocator);
	try inkErosion(testing.allocator, eroded, 1, 1);
	for (original.pixels, spread.pixels, eroded.pixels) |o, s, e| {
		try testing.expect(s <= o);
		try testing.expect(e >= o);
	}
	// A 2-pixel stroke at x = 0..1 grows to x = 2 when spread; its paper-side
	// column x = 1 lightens when eroded (edges are clamped, so x = 0 stays).
	try testing.expectEqual(@as(u8, 10), spread.at(2, 16));
	try testing.expect(eroded.at(1, 16) > 10);
	const untouched = try cloneImage(testing.allocator, original);
	defer untouched.deinit(testing.allocator);
	try inkSpread(testing.allocator, untouched, 1, 0);
	try inkErosion(testing.allocator, untouched, 0, 1);
	try testing.expectEqualSlices(u8, original.pixels, untouched.pixels);
}

test "binarize leaves only pure ink and paper, splitting at the chosen point" {
	const img = try Gray.init(testing.allocator, 64, 1);
	defer img.deinit(testing.allocator);
	// A ramp from ink (20) to paper (240), as along a blurred stroke edge.
	for (img.pixels, 0..) |*p, i| p.* = @intCast(20 + i * 220 / 63);
	const ramp = try testing.allocator.dupe(u8, img.pixels);
	defer testing.allocator.free(ramp);
	binarize(img, 0.5);
	for (img.pixels, ramp) |p, before| {
		try testing.expect(p == 0 or p == 255);
		// Midpoint between ink 20 and paper 240 is 130.
		try testing.expectEqual(@as(u8, if (before <= 130) 0 else 255), p);
	}
	// A lower split point keeps less ink.
	@memcpy(img.pixels, ramp);
	binarize(img, 0.3);
	var ink: usize = 0;
	for (img.pixels) |p| ink += @intFromBool(p == 0);
	try testing.expect(ink < 32);
}
