//! CUDA kernels written in Zig, compiled for nvptx64 (see docs/gpu.md and the
//! `-Dgpu` build option). Training-only: the shipped library never uses them.

/// Tiled SGEMM with comptime transposes: C = alpha * op(A) * op(B) + beta * C,
/// row-major with explicit leading dimensions. 16x16 thread blocks compute a
/// 64x64 tile of C, each thread a 4x4 register sub-tile; A and B tiles of depth
/// 16 are staged through shared memory. Split-K: grid z selects a depth chunk
/// [z*k_chunk, +k_chunk) and an output slice at c + z*c_stride.
fn Gemm(comptime trans_a: bool, comptime trans_b: bool) type {
	return struct {
		const tile = 64;
		const depth = 16;
		var a_tile: [depth][tile]f32 addrspace(.shared) = undefined;
		var b_tile: [depth][tile]f32 addrspace(.shared) = undefined;

		fn kernel(a: [*]addrspace(.global) const f32, lda: u32, b: [*]addrspace(.global) const f32, ldb: u32, c_base: [*]addrspace(.global) f32, ldc: u32, m: u32, n: u32, k_total: u32, alpha: f32, beta: f32, k_chunk: u32, c_stride: u32) callconv(.kernel) void {
			const z = @workGroupId(2);
			const c = c_base + z * c_stride;
			const k_begin = z * k_chunk;
			const k = @min(k_total, k_begin + k_chunk);
			const tx = @workItemId(0);
			const ty = @workItemId(1);
			const row0 = @workGroupId(1) * tile;
			const col0 = @workGroupId(0) * tile;
			const tid = ty * 16 + tx;
			var acc: [4][4]f32 = @splat(@splat(0));
			var k0: u32 = k_begin;
			while (k0 < k) : (k0 += depth) {
				inline for (0..4) |i| {
					const e = tid * 4 + i;
					// op(A) tile: rows row0..+64, depth k0..+16
					const ar = e / depth;
					const ac = e % depth;
					const gr = row0 + ar;
					const gk = k0 + ac;
					a_tile[ac][ar] = if (gr < m and gk < k) (if (trans_a) a[gk * lda + gr] else a[gr * lda + gk]) else 0;
					// op(B) tile: depth k0..+16, cols col0..+64
					const br = e / tile;
					const bc = e % tile;
					const gbk = k0 + br;
					const gc = col0 + bc;
					b_tile[br][bc] = if (gbk < k and gc < n) (if (trans_b) b[gc * ldb + gbk] else b[gbk * ldb + gc]) else 0;
				}
				barrier();
				inline for (0..depth) |kk| {
					var av: [4]f32 = undefined;
					var bv: [4]f32 = undefined;
					inline for (0..4) |i| {
						av[i] = a_tile[kk][ty * 4 + i];
						bv[i] = b_tile[kk][tx * 4 + i];
					}
					inline for (0..4) |i| inline for (0..4) |j| {
						acc[i][j] = @mulAdd(f32, av[i], bv[j], acc[i][j]);
					};
				}
				barrier();
			}
			inline for (0..4) |i| inline for (0..4) |j| {
				const r = row0 + ty * 4 + i;
				const cc = col0 + tx * 4 + j;
				if (r < m and cc < n) {
					const prior = if (beta == 0) 0 else beta * c[r * ldc + cc];
					c[r * ldc + cc] = alpha * acc[i][j] + prior;
				}
			};
		}
	};
}

inline fn barrier() void {
	asm volatile ("bar.sync 0;" ::: .{ .memory = true });
}

comptime {
	@export(&Gemm(false, false).kernel, .{ .name = "sgemm_nn" });
	@export(&Gemm(false, true).kernel, .{ .name = "sgemm_nt" });
	@export(&Gemm(true, false).kernel, .{ .name = "sgemm_tn" });
	@export(&Gemm(true, true).kernel, .{ .name = "sgemm_tt" });
}

// ── Elementwise and layout kernels (one thread per output element) ──────────

fn globalIndex() u32 {
	return @workGroupId(0) * @workGroupSize(0) + @workItemId(0);
}

/// im2col for same-padded stride-1 convolution: cols[(ic,ky,kx)][(y,x)].
fn im2col(input: [*]addrspace(.global) const f32, cols: [*]addrspace(.global) f32, channels: u32, height: u32, width: u32, kh: u32, kw: u32) callconv(.kernel) void {
	const i = globalIndex();
	const hw = height * width;
	if (i >= channels * kh * kw * hw) return;
	const row = i / hw;
	const p = i % hw;
	const y = p / width;
	const x = p % width;
	const kx = row % kw;
	const ky = (row / kw) % kh;
	const ic = row / (kw * kh);
	const sy = @as(i32, @intCast(y + ky)) - @as(i32, @intCast(kh / 2));
	const sx = @as(i32, @intCast(x + kx)) - @as(i32, @intCast(kw / 2));
	cols[i] = if (sy < 0 or sx < 0 or sy >= height or sx >= width) 0 else input[(ic * height + @as(u32, @intCast(sy))) * width + @as(u32, @intCast(sx))];
}

/// Adjoint of im2col as a gather: each input element sums the column entries
/// that read it, so no atomics are needed.
fn col2im(cols: [*]addrspace(.global) const f32, grad_input: [*]addrspace(.global) f32, channels: u32, height: u32, width: u32, kh: u32, kw: u32) callconv(.kernel) void {
	const i = globalIndex();
	const hw = height * width;
	if (i >= channels * hw) return;
	const ic = i / hw;
	const y = (i % hw) / width;
	const x = i % width;
	var sum: f32 = 0;
	var ky: u32 = 0;
	while (ky < kh) : (ky += 1) {
		const oy = @as(i32, @intCast(y + kh / 2)) - @as(i32, @intCast(ky));
		if (oy < 0 or oy >= height) continue;
		var kx: u32 = 0;
		while (kx < kw) : (kx += 1) {
			const ox = @as(i32, @intCast(x + kw / 2)) - @as(i32, @intCast(kx));
			if (ox < 0 or ox >= width) continue;
			const row = (ic * kh + ky) * kw + kx;
			sum += cols[row * hw + @as(u32, @intCast(oy)) * width + @as(u32, @intCast(ox))];
		}
	}
	grad_input[i] = sum;
}

fn fillBias(output: [*]addrspace(.global) f32, bias: [*]addrspace(.global) const f32, channels: u32, plane: u32) callconv(.kernel) void {
	const i = globalIndex();
	if (i >= channels * plane) return;
	output[i] = bias[i / plane];
}

fn relu(data: [*]addrspace(.global) f32, n: u32) callconv(.kernel) void {
	const i = globalIndex();
	if (i < n) data[i] = @max(data[i], 0);
}

fn reluBackward(activation: [*]addrspace(.global) const f32, grad: [*]addrspace(.global) f32, n: u32) callconv(.kernel) void {
	const i = globalIndex();
	if (i < n and activation[i] <= 0) grad[i] = 0;
}

/// Multiply each column x of a C x H x W map by mask[x] (0 or 1): keeps
/// separator columns between packed samples at zero.
fn maskColumns(data: [*]addrspace(.global) f32, mask: [*]addrspace(.global) const f32, rows: u32, width: u32) callconv(.kernel) void {
	const i = globalIndex();
	if (i < rows * width) data[i] *= mask[i % width];
}

fn maxPool(input: [*]addrspace(.global) const f32, output: [*]addrspace(.global) f32, argmax: [*]addrspace(.global) u32, channels: u32, height: u32, width: u32, ph: u32, pw: u32) callconv(.kernel) void {
	const i = globalIndex();
	const oh = height / ph;
	const ow = width / pw;
	if (i >= channels * oh * ow) return;
	const c = i / (oh * ow);
	const oy = (i / ow) % oh;
	const ox = i % ow;
	var best: f32 = -std.math.inf(f32);
	var best_index: u32 = 0;
	var dy: u32 = 0;
	while (dy < ph) : (dy += 1) {
		var dx: u32 = 0;
		while (dx < pw) : (dx += 1) {
			const index = (c * height + oy * ph + dy) * width + ox * pw + dx;
			if (input[index] > best) {
				best = input[index];
				best_index = index;
			}
		}
	}
	output[i] = best;
	argmax[i] = best_index;
}

/// Non-overlapping pooling routes each output gradient to a unique input, so a
/// plain store suffices (grad_input must be zeroed first).
fn maxPoolBackward(grad_output: [*]addrspace(.global) const f32, argmax: [*]addrspace(.global) const u32, grad_input: [*]addrspace(.global) f32, n: u32) callconv(.kernel) void {
	const i = globalIndex();
	if (i < n) grad_input[argmax[i]] = grad_output[i];
}

/// Per-channel sums for bias gradients: one block of 256 threads per channel,
/// strided accumulation then a shared-memory tree reduction.
var reduce_scratch: [256]f32 addrspace(.shared) = undefined;
fn channelSums(grad: [*]addrspace(.global) const f32, sums: [*]addrspace(.global) f32, plane: u32) callconv(.kernel) void {
	const c = @workGroupId(0);
	const t = @workItemId(0);
	var acc: f32 = 0;
	var i = t;
	while (i < plane) : (i += 256) acc += grad[c * plane + i];
	reduce_scratch[t] = acc;
	barrier();
	var stride: u32 = 128;
	while (stride > 0) : (stride /= 2) {
		if (t < stride) reduce_scratch[t] += reduce_scratch[t + stride];
		barrier();
	}
	if (t == 0) sums[c] += reduce_scratch[0];
}

const std = @import("std");

comptime {
	@export(&im2col, .{ .name = "im2col" });
	@export(&col2im, .{ .name = "col2im" });
	@export(&fillBias, .{ .name = "fill_bias" });
	@export(&relu, .{ .name = "relu" });
	@export(&reluBackward, .{ .name = "relu_backward" });
	@export(&maskColumns, .{ .name = "mask_columns" });
	@export(&maxPool, .{ .name = "max_pool" });
	@export(&maxPoolBackward, .{ .name = "max_pool_backward" });
	@export(&channelSums, .{ .name = "channel_sums" });
}

/// Split-K reduction: c[r*ldc+col] = alpha * sum over `slices` partial m x n
/// products (each `stride` apart in `parts`) + beta * c, summed in slice order.
fn sum_slices(parts: [*]addrspace(.global) const f32, c: [*]addrspace(.global) f32, ldc: u32, m: u32, n: u32, slices: u32, stride: u32, alpha: f32, beta: f32) callconv(.kernel) void {
	const i = globalIndex();
	if (i >= m * n) return;
	var sum: f32 = 0;
	var s: u32 = 0;
	while (s < slices) : (s += 1) sum += parts[s * stride + i];
	const at = (i / n) * ldc + i % n;
	const prior = if (beta == 0) 0 else beta * c[at];
	c[at] = alpha * sum + prior;
}

comptime {
	@export(&sum_slices, .{ .name = "sum_slices" });
}

/// dst (cols x rows) = transpose of src (rows x cols), one thread per element.
fn transpose(src: [*]addrspace(.global) const f32, dst: [*]addrspace(.global) f32, rows: u32, cols: u32) callconv(.kernel) void {
	const i = globalIndex();
	if (i >= rows * cols) return;
	dst[(i % cols) * rows + i / cols] = src[i];
}

comptime {
	@export(&transpose, .{ .name = "transpose" });
}

// ── CTC loss (log space, one thread block per sample) ───────────────────────

const neg_inf = -@import("std").math.inf(f32);
const log2_e: f32 = 1.4426950408889634;
const ln_2: f32 = 0.6931471805599453;

/// e^x and ln(x) from the hardware ex2/lg2 approximations (NVPTX has no libm).
inline fn expf(x: f32) f32 {
	return asm ("ex2.approx.ftz.f32 %[r], %[x];"
		: [r] "=f" (-> f32),
		: [x] "f" (x * log2_e),
	);
}

inline fn lnf(x: f32) f32 {
	const l = asm ("lg2.approx.ftz.f32 %[r], %[x];"
		: [r] "=f" (-> f32),
		: [x] "f" (x),
	);
	return l * ln_2;
}

inline fn logAdd(a: f32, b: f32) f32 {
	if (a == neg_inf) return b;
	if (b == neg_inf) return a;
	const hi = @max(a, b);
	return hi + lnf(1 + expf(@min(a, b) - hi));
}

/// Per-sample CTC loss and logit gradients for a packed line. `map` and `grad`
/// are frames x classes; `desc` holds five words per sample (first frame,
/// frame count, first label, label count, workspace offset); the workspace
/// holds log-softmax, alpha and beta (see cuda.ctcWorkspace). Threads split
/// frames for the softmax and gradient and lattice positions for alpha/beta,
/// with a barrier per frame. Gradients of frames outside samples are untouched.
fn ctc_loss(map: [*]addrspace(.global) const f32, grad: [*]addrspace(.global) f32, classes: u32, desc: [*]addrspace(.global) const u32, labels: [*]addrspace(.global) const u32, work: [*]addrspace(.global) f32, losses: [*]addrspace(.global) f32) callconv(.kernel) void {
	const sample = @workGroupId(0);
	const tid = @workItemId(0);
	const threads = @workGroupSize(0);
	const f0 = desc[sample * 5];
	const n = desc[sample * 5 + 1];
	const lbl = labels + desc[sample * 5 + 2];
	const label_count = desc[sample * 5 + 3];
	const s_len = 2 * label_count + 1;
	const log_y = work + desc[sample * 5 + 4];
	const alpha = log_y + n * classes;
	const beta = alpha + n * s_len;

	var t: u32 = tid;
	while (t < n) : (t += threads) {
		const row = map + (f0 + t) * classes;
		var max: f32 = neg_inf;
		for (0..classes) |k| max = @max(max, row[k]);
		var sum: f32 = 0;
		for (0..classes) |k| sum += expf(row[k] - max);
		const log_sum = max + lnf(sum);
		for (0..classes) |k| log_y[t * classes + k] = row[k] - log_sum;
	}
	barrier();

	var s: u32 = tid;
	while (s < s_len) : (s += threads) alpha[s] = if (s < 2) log_y[extAt(lbl, s)] else neg_inf;
	barrier();
	t = 1;
	while (t < n) : (t += 1) {
		s = tid;
		while (s < s_len) : (s += threads) {
			const prev = alpha + (t - 1) * s_len;
			var acc = prev[s];
			if (s >= 1) acc = logAdd(acc, prev[s - 1]);
			if (canSkip(lbl, s)) acc = logAdd(acc, prev[s - 2]);
			alpha[t * s_len + s] = if (acc == neg_inf) neg_inf else acc + log_y[t * classes + extAt(lbl, s)];
		}
		barrier();
	}

	const last = (n - 1) * s_len;
	s = tid;
	while (s < s_len) : (s += threads) beta[last + s] = if (s + 2 >= s_len) log_y[(n - 1) * classes + extAt(lbl, s)] else neg_inf;
	barrier();
	t = n - 1;
	while (t > 0) {
		t -= 1;
		s = tid;
		while (s < s_len) : (s += threads) {
			const next = beta + (t + 1) * s_len;
			var acc = next[s];
			if (s + 1 < s_len) acc = logAdd(acc, next[s + 1]);
			if (s + 2 < s_len and canSkip(lbl, s + 2)) acc = logAdd(acc, next[s + 2]);
			beta[t * s_len + s] = if (acc == neg_inf) neg_inf else acc + log_y[t * classes + extAt(lbl, s)];
		}
		barrier();
	}

	const log_p = if (s_len > 1) logAdd(alpha[last + s_len - 1], alpha[last + s_len - 2]) else alpha[last];
	t = tid;
	while (t < n) : (t += threads) {
		const g = grad + (f0 + t) * classes;
		const ly = log_y + t * classes;
		for (0..classes) |k| g[k] = expf(ly[k]);
		for (0..s_len) |si| {
			const k = extAt(lbl, @intCast(si));
			const ab = alpha[t * s_len + si] + beta[t * s_len + si];
			if (ab != neg_inf) g[k] -= expf(ab - ly[k] - log_p);
		}
	}
	if (tid == 0) losses[sample] = -log_p;
}

inline fn extAt(lbl: [*]addrspace(.global) const u32, s: u32) u32 {
	return if (s % 2 == 0) 0 else lbl[s / 2];
}

/// The skip transition s-2 -> s is allowed between distinct non-blank labels.
inline fn canSkip(lbl: [*]addrspace(.global) const u32, s: u32) bool {
	return s >= 2 and s % 2 == 1 and lbl[s / 2] != lbl[s / 2 - 1];
}

comptime {
	@export(&ctc_loss, .{ .name = "ctc_loss" });
}
