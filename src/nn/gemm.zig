//! General matrix multiply, the workhorse behind convolution (im2col) and
//! linear layers: C = alpha * op(A) * op(B) + beta * C, row-major, where op is
//! identity or transpose. `gemm` is cache-blocked and SIMD-vectorized;
//! `gemmReference` is the textbook triple loop used as its test oracle.
const std = @import("std");
const builtin = @import("builtin");

pub const Transpose = enum { no, yes };

pub fn Matrix(comptime T: type) type {
	return struct {
		data: []T,
		rows: usize,
		cols: usize,
		/// Distance in elements between consecutive rows (>= cols).
		stride: usize,
	};
}

pub fn ConstMatrix(comptime T: type) type {
	return struct {
		data: []const T,
		rows: usize,
		cols: usize,
		stride: usize,
	};
}

fn element(comptime T: type, m: ConstMatrix(T), t: Transpose, i: usize, j: usize) T {
	return switch (t) {
		.no => m.data[i * m.stride + j],
		.yes => m.data[j * m.stride + i],
	};
}

/// Textbook O(M*N*K) multiply. op(A) is M x K, op(B) is K x N, C is M x N.
pub fn gemmReference(comptime T: type, ta: Transpose, tb: Transpose, alpha: T, a: ConstMatrix(T), b: ConstMatrix(T), beta: T, c: Matrix(T)) void {
	const k_dim = if (ta == .no) a.cols else a.rows;
	for (0..c.rows) |i| for (0..c.cols) |j| {
		var acc: T = 0;
		for (0..k_dim) |k| acc += element(T, a, ta, i, k) * element(T, b, tb, k, j);
		const prior = if (beta == 0) 0 else beta * c.data[i * c.stride + j];
		c.data[i * c.stride + j] = alpha * acc + prior;
	};
}

/// Fused multiply-add in the micro-kernel where the target executes it in
/// hardware: one instruction instead of a multiply and an add, and one
/// rounding. Elsewhere (wasm, x86 without FMA) a separate multiply and add,
/// since @mulAdd would become a slow software call.
pub const hardware_fma = switch (builtin.cpu.arch.family()) {
	.x86 => builtin.cpu.has(.x86, .fma),
	.aarch64 => true,
	else => false,
};

/// Blocking parameters: KC x NC panels of B and MC x KC panels of A are packed
/// into contiguous thread-local buffers sized to stay cache-resident.
fn Blocking(comptime T: type) type {
	return struct {
		const lanes = std.simd.suggestVectorLength(T) orelse 4;
		const V = @Vector(lanes, T);
		/// Register tile: MR rows by NR = 2 vectors of columns.
		const mr = 6;
		const nr = 2 * lanes;
		const kc = 256;
		const mc = 72; // multiple of mr
		const nc = 512; // multiple of nr

		threadlocal var packed_a: [mc * kc]T = undefined;
		threadlocal var packed_b: [kc * nc]T = undefined;

		/// Pack op(A)[row0.., k0..] as consecutive MR-row strips, each stored k-major.
		fn packA(a: ConstMatrix(T), ta: Transpose, row0: usize, rows: usize, k0: usize, depth: usize) void {
			var strip: usize = 0;
			while (strip < rows) : (strip += mr) {
				const base = strip * depth;
				for (0..depth) |k| for (0..mr) |r| {
					const i = strip + r;
					packed_a[base + k * mr + r] = if (i < rows) element(T, a, ta, row0 + i, k0 + k) else 0;
				};
			}
		}

		/// Pack op(B)[k0.., j0..] as consecutive NR-column strips, each stored k-major.
		fn packB(b: ConstMatrix(T), tb: Transpose, k0: usize, depth: usize, j0: usize, cols: usize) void {
			if (tb == .no) {
				// Rows of B are contiguous: copy NR-wide row pieces.
				var strip: usize = 0;
				while (strip < cols) : (strip += nr) {
					const base = strip * depth;
					const width = @min(nr, cols - strip);
					for (0..depth) |k| {
						const src = b.data[(k0 + k) * b.stride + j0 + strip ..];
						const dst = packed_b[base + k * nr ..][0..nr];
						if (width == nr) dst.* = src[0..nr].* else {
							@memcpy(dst[0..width], src[0..width]);
							@memset(dst[width..], 0);
						}
					}
				}
				return;
			}
			var strip: usize = 0;
			while (strip < cols) : (strip += nr) {
				const base = strip * depth;
				for (0..depth) |k| for (0..nr) |cidx| {
					const j = strip + cidx;
					packed_b[base + k * nr + cidx] = if (j < cols) element(T, b, tb, k0 + k, j0 + j) else 0;
				};
			}
		}

		/// MR x NR tile product over `depth`, accumulated in vector registers.
		fn microKernel(a_strip: []const T, b_strip: []const T, depth: usize, tile: *[mr][2]V) void {
			const zero: V = @splat(0);
			var acc: [mr][2]V = @splat(.{ zero, zero });
			for (0..depth) |k| {
				const b0: V = b_strip[k * nr ..][0..lanes].*;
				const b1: V = b_strip[k * nr + lanes ..][0..lanes].*;
				inline for (0..mr) |r| {
					const av: V = @splat(a_strip[k * mr + r]);
					if (hardware_fma) {
						acc[r][0] = @mulAdd(V, av, b0, acc[r][0]);
						acc[r][1] = @mulAdd(V, av, b1, acc[r][1]);
					} else {
						acc[r][0] += av * b0;
						acc[r][1] += av * b1;
					}
				}
			}
			tile.* = acc;
		}
	};
}

/// Optimized multiply with the same contract as gemmReference: GotoBLAS-style
/// packing into cache-sized panels plus a SIMD register-tile micro-kernel.
pub fn gemm(comptime T: type, ta: Transpose, tb: Transpose, alpha: T, a: ConstMatrix(T), b: ConstMatrix(T), beta: T, c: Matrix(T)) void {
	const B = Blocking(T);
	const m = c.rows;
	const n = c.cols;
	const k_dim = if (ta == .no) a.cols else a.rows;
	if (m == 0 or n == 0) return;
	if (k_dim == 0) {
		for (0..m) |i| for (0..n) |j| {
			c.data[i * c.stride + j] = if (beta == 0) 0 else beta * c.data[i * c.stride + j];
		};
		return;
	}
	var j0: usize = 0;
	while (j0 < n) : (j0 += B.nc) {
		const cols = @min(B.nc, n - j0);
		var k0: usize = 0;
		while (k0 < k_dim) : (k0 += B.kc) {
			const depth = @min(B.kc, k_dim - k0);
			// The first depth block applies beta; later blocks accumulate.
			const block_beta: T = if (k0 == 0) beta else 1;
			B.packB(b, tb, k0, depth, j0, cols);
			var row0: usize = 0;
			while (row0 < m) : (row0 += B.mc) {
				const rows = @min(B.mc, m - row0);
				B.packA(a, ta, row0, rows, k0, depth);
				var si: usize = 0;
				while (si < rows) : (si += B.mr) {
					var sj: usize = 0;
					while (sj < cols) : (sj += B.nr) {
						var tile: [B.mr][2]B.V = undefined;
						B.microKernel(B.packed_a[si * depth ..], B.packed_b[sj * depth ..], depth, &tile);
						const tile_rows = @min(B.mr, rows - si);
						const tile_cols = @min(B.nr, cols - sj);
						for (0..tile_rows) |r| {
							const values: [B.nr]T = @bitCast(tile[r]);
							const row = (row0 + si + r) * c.stride + j0 + sj;
							if (tile_cols == B.nr) {
								// A whole tile row: one vector update.
								const W = @Vector(B.nr, T);
								const dst = c.data[row..][0..B.nr];
								const scaled = @as(W, @splat(alpha)) * @as(W, values);
								dst.* = if (block_beta == 0) scaled else scaled + @as(W, @splat(block_beta)) * @as(W, dst.*);
								continue;
							}
							for (0..tile_cols) |cc| {
								const prior = if (block_beta == 0) 0 else block_beta * c.data[row + cc];
								c.data[row + cc] = alpha * values[cc] + prior;
							}
						}
					}
				}
			}
		}
	}
}

// ── Tests ───────────────────────────────────────────────────────────

const testing = std.testing;

fn randomFill(comptime T: type, random: std.Random, buf: []T) void {
	for (buf) |*v| v.* = @floatCast(random.float(f64) * 2 - 1);
}

test "reference multiplies a known 2x3 by 3x2" {
	const a = [_]f32{ 1, 2, 3, 4, 5, 6 };
	const b = [_]f32{ 7, 8, 9, 10, 11, 12 };
	var c = [_]f32{ 1, 1, 1, 1 };
	gemmReference(f32, .no, .no, 1, .{ .data = &a, .rows = 2, .cols = 3, .stride = 3 }, .{ .data = &b, .rows = 3, .cols = 2, .stride = 2 }, 0, .{ .data = &c, .rows = 2, .cols = 2, .stride = 2 });
	try testing.expectEqualSlices(f32, &.{ 58, 64, 139, 154 }, &c);
}

fn checkAgainstReference(comptime T: type, random: std.Random, m: usize, n: usize, k: usize, ta: Transpose, tb: Transpose, alpha: T, beta: T, tolerance: T) !void {
	const allocator = testing.allocator;
	const a_rows = if (ta == .no) m else k;
	const a_cols = if (ta == .no) k else m;
	const b_rows = if (tb == .no) k else n;
	const b_cols = if (tb == .no) n else k;
	// Padded strides exercise the stride contract.
	const a_stride = a_cols + 3;
	const b_stride = b_cols + 1;
	const c_stride = n + 2;
	const a = try allocator.alloc(T, a_rows * a_stride);
	defer allocator.free(a);
	const b = try allocator.alloc(T, b_rows * b_stride);
	defer allocator.free(b);
	const c_ref = try allocator.alloc(T, m * c_stride);
	defer allocator.free(c_ref);
	const c_fast = try allocator.alloc(T, m * c_stride);
	defer allocator.free(c_fast);
	randomFill(T, random, a);
	randomFill(T, random, b);
	randomFill(T, random, c_ref);
	@memcpy(c_fast, c_ref);
	const am: ConstMatrix(T) = .{ .data = a, .rows = a_rows, .cols = a_cols, .stride = a_stride };
	const bm: ConstMatrix(T) = .{ .data = b, .rows = b_rows, .cols = b_cols, .stride = b_stride };
	gemmReference(T, ta, tb, alpha, am, bm, beta, .{ .data = c_ref, .rows = m, .cols = n, .stride = c_stride });
	gemm(T, ta, tb, alpha, am, bm, beta, .{ .data = c_fast, .rows = m, .cols = n, .stride = c_stride });
	for (0..m) |i| {
		for (0..n) |j| try testing.expectApproxEqAbs(c_ref[i * c_stride + j], c_fast[i * c_stride + j], tolerance);
		// Padding between rows must be untouched.
		for (n..c_stride) |j| try testing.expectEqual(c_ref[i * c_stride + j], c_fast[i * c_stride + j]);
	}
}

test "gemm matches the reference on every transpose combination and awkward shapes" {
	var prng = std.Random.DefaultPrng.init(0x6e6d);
	const random = prng.random();
	const sizes = [_]usize{ 1, 2, 3, 7, 8, 9, 15, 16, 17, 31, 33, 64, 65, 130 };
	for ([_]Transpose{ .no, .yes }) |ta| for ([_]Transpose{ .no, .yes }) |tb| {
		for (0..60) |_| {
			const m = sizes[random.uintLessThan(usize, sizes.len)];
			const n = sizes[random.uintLessThan(usize, sizes.len)];
			const k = sizes[random.uintLessThan(usize, sizes.len)];
			try checkAgainstReference(f32, random, m, n, k, ta, tb, 1, 0, 1e-4);
			try checkAgainstReference(f32, random, m, n, k, ta, tb, 0.5, 1, 1e-4);
		}
	};
}

test "gemm in f64 is exact to rounding against the reference" {
	var prng = std.Random.DefaultPrng.init(64);
	try checkAgainstReference(f64, prng.random(), 37, 41, 129, .no, .yes, -1.5, 0.25, 1e-12);
}

test "beta zero ignores NaN already in C" {
	const a = [_]f32{ 1, 2 };
	const b = [_]f32{ 3, 4 };
	var c = [_]f32{std.math.nan(f32)};
	gemm(f32, .no, .no, 1, .{ .data = &a, .rows = 1, .cols = 2, .stride = 2 }, .{ .data = &b, .rows = 2, .cols = 1, .stride = 1 }, 0, .{ .data = &c, .rows = 1, .cols = 1, .stride = 1 });
	try testing.expectEqual(@as(f32, 11), c[0]);
}

test "beta zero ignores NaN in whole vector tiles too" {
	// 7 x 40: full register tiles (vector write-back) plus ragged edges.
	const m = 7;
	const n = 40;
	const k = 3;
	var a: [m * k]f32 = undefined;
	var b: [k * n]f32 = undefined;
	for (&a, 0..) |*v, i| v.* = @floatFromInt(i % 5);
	for (&b, 0..) |*v, i| v.* = @floatFromInt(i % 7);
	var c_fast: [m * n]f32 = @splat(std.math.nan(f32));
	var c_ref: [m * n]f32 = undefined;
	const am: ConstMatrix(f32) = .{ .data = &a, .rows = m, .cols = k, .stride = k };
	const bm: ConstMatrix(f32) = .{ .data = &b, .rows = k, .cols = n, .stride = n };
	gemm(f32, .no, .no, 2, am, bm, 0, .{ .data = &c_fast, .rows = m, .cols = n, .stride = n });
	gemmReference(f32, .no, .no, 2, am, bm, 0, .{ .data = &c_ref, .rows = m, .cols = n, .stride = n });
	try testing.expectEqualSlices(f32, &c_ref, &c_fast);
}
