//! GPU differential tests (built with -Dgpu): every kernel must match the CPU
//! implementation in the ocrz core on randomized shapes.
const std = @import("std");
const ocrz = @import("ocrz");
const cuda = @import("cuda");
const gemm = ocrz.gemm;
const testing = std.testing;

const ptx: [:0]const u8 = @embedFile("kernels_ptx");

fn randomFill(random: std.Random, buf: []f32) void {
	for (buf) |*v| v.* = random.float(f32) * 2 - 1;
}

test "GPU GEMM matches the CPU reference for every transpose and awkward shapes" {
	var ctx = cuda.Context.init(ptx) catch |err| {
		std.debug.print("GPU unavailable ({s})\n", .{@errorName(err)});
		return error.SkipZigTest;
	};
	defer ctx.deinit();
	var prng = std.Random.DefaultPrng.init(0x6b0);
	const random = prng.random();
	const sizes = [_]u32{ 1, 3, 16, 17, 63, 64, 65, 130, 300 };
	for ([_]bool{ false, true }) |ta| for ([_]bool{ false, true }) |tb| {
		for (0..12) |_| {
			const m = sizes[random.uintLessThan(usize, sizes.len)];
			const n = sizes[random.uintLessThan(usize, sizes.len)];
			const k = sizes[random.uintLessThan(usize, sizes.len)];
			const a_rows = if (ta) k else m;
			const a_cols = if (ta) m else k;
			const b_rows = if (tb) n else k;
			const b_cols = if (tb) k else n;
			const a = try testing.allocator.alloc(f32, a_rows * a_cols);
			defer testing.allocator.free(a);
			const b = try testing.allocator.alloc(f32, b_rows * b_cols);
			defer testing.allocator.free(b);
			const c_ref = try testing.allocator.alloc(f32, m * n);
			defer testing.allocator.free(c_ref);
			const c_gpu = try testing.allocator.alloc(f32, m * n);
			defer testing.allocator.free(c_gpu);
			randomFill(random, a);
			randomFill(random, b);
			randomFill(random, c_ref);
			@memcpy(c_gpu, c_ref);
			gemm.gemmReference(f32, if (ta) .yes else .no, if (tb) .yes else .no, 0.5, .{ .data = a, .rows = a_rows, .cols = a_cols, .stride = a_cols }, .{ .data = b, .rows = b_rows, .cols = b_cols, .stride = b_cols }, 1, .{ .data = c_ref, .rows = m, .cols = n, .stride = n });
			const da = try ctx.alloc(a.len);
			defer ctx.free(da);
			const db = try ctx.alloc(b.len);
			defer ctx.free(db);
			const dc = try ctx.alloc(c_gpu.len);
			defer ctx.free(dc);
			try ctx.upload(da, a);
			try ctx.upload(db, b);
			try ctx.upload(dc, c_gpu);
			try ctx.gemm(ta, tb, m, n, k, 0.5, da, a_cols, db, b_cols, 1, dc, n);
			try ctx.synchronize();
			try ctx.download(dc, c_gpu);
			for (c_ref, c_gpu) |r, g| try testing.expectApproxEqAbs(r, g, 1e-3);
		}
	};
}

test "split-K GEMM matches the CPU reference for a long reduction, with beta accumulation" {
	var ctx = try openOrSkip();
	defer ctx.deinit();
	var prng = std.Random.DefaultPrng.init(0x5b1);
	const random = prng.random();
	// The weight-gradient shape: small output, long reduction (gout * colsᵀ).
	const m: u32 = 20;
	const n: u32 = 70;
	const k: u32 = 5000;
	const allocator = testing.allocator;
	const a = try allocator.alloc(f32, m * k);
	defer allocator.free(a);
	const b = try allocator.alloc(f32, n * k);
	defer allocator.free(b);
	const c_ref = try allocator.alloc(f32, m * n);
	defer allocator.free(c_ref);
	const c_gpu = try allocator.alloc(f32, m * n);
	defer allocator.free(c_gpu);
	randomFill(random, a);
	randomFill(random, b);
	randomFill(random, c_ref);
	@memcpy(c_gpu, c_ref);
	gemm.gemmReference(f32, .no, .yes, 0.5, .{ .data = a, .rows = m, .cols = k, .stride = k }, .{ .data = b, .rows = n, .cols = k, .stride = k }, 1, .{ .data = c_ref, .rows = m, .cols = n, .stride = n });
	const da = try ctx.alloc(a.len);
	defer ctx.free(da);
	const db = try ctx.alloc(b.len);
	defer ctx.free(db);
	const dc = try ctx.alloc(c_gpu.len);
	defer ctx.free(dc);
	for ([_]u32{ 1, 7, 64 }) |splits| {
		const workspace = try ctx.alloc(splits * m * n);
		defer ctx.free(workspace);
		try ctx.upload(da, a);
		try ctx.upload(db, b);
		try ctx.upload(dc, c_gpu);
		try ctx.gemmSplitK(false, true, m, n, k, 0.5, da, k, db, k, 1, dc, n, workspace, splits);
		try ctx.synchronize();
		const out = try allocator.alloc(f32, m * n);
		defer allocator.free(out);
		try ctx.download(dc, out);
		for (c_ref, out) |r, g| try testing.expectApproxEqAbs(r, g, 2e-3);
	}
}

test "transpose swaps rows and columns of awkward shapes" {
	var ctx = try openOrSkip();
	defer ctx.deinit();
	const allocator = testing.allocator;
	for ([_][2]u32{ .{ 1, 1 }, .{ 3, 70 }, .{ 338, 517 }, .{ 33, 1 } }) |shape| {
		const rows = shape[0];
		const cols = shape[1];
		const src = try allocator.alloc(f32, rows * cols);
		defer allocator.free(src);
		for (src, 0..) |*v, i| v.* = @floatFromInt(i);
		const ds = try ctx.alloc(src.len);
		defer ctx.free(ds);
		const dd = try ctx.alloc(src.len);
		defer ctx.free(dd);
		try ctx.upload(ds, src);
		try ctx.launch(.transpose, rows * cols, .{ ds, dd, rows, cols });
		try ctx.synchronize();
		const out = try allocator.alloc(f32, src.len);
		defer allocator.free(out);
		try ctx.download(dd, out);
		for (0..rows) |r| for (0..cols) |c| try testing.expectEqual(src[r * cols + c], out[c * rows + r]);
	}
}

test "GPU CTC matches the CPU loss and gradients for packed samples" {
	var ctx = try openOrSkip();
	defer ctx.deinit();
	const allocator = testing.allocator;
	const classes: u32 = ocrz.charset.class_count;
	var prng = std.Random.DefaultPrng.init(0xc7c);
	const random = prng.random();
	// Frame counts and labels, including a repeat (needs a blank between) and an empty label.
	const counts = [_]u32{ 9, 40, 5, 120 };
	const label_sets = [_][]const u32{ &.{ 4, 4, 7 }, &.{ 10, 11, 12, 13, 14, 15, 16, 17, 18, 19 }, &.{}, &.{ 3, 9, 9, 9, 22, 40, 41, 42 } };
	const gap = 2; // separator frames before, between and after samples
	var total_frames: u32 = gap;
	for (counts) |n| total_frames += n + gap;
	const map = try allocator.alloc(f32, total_frames * classes);
	defer allocator.free(map);
	for (map) |*v| v.* = random.float(f32) * 10 - 5;

	var desc: std.ArrayList(u32) = .empty;
	defer desc.deinit(allocator);
	var labels: std.ArrayList(u32) = .empty;
	defer labels.deinit(allocator);
	var f0: u32 = gap;
	var work: u32 = 0;
	for (counts, label_sets) |n, l| {
		try desc.appendSlice(allocator, &.{ f0, n, @intCast(labels.items.len), @intCast(l.len), work });
		try labels.appendSlice(allocator, l);
		work += cuda.ctcWorkspace(classes, n, @intCast(l.len));
		f0 += n + gap;
	}
	const d_map = try ctx.alloc(map.len);
	defer ctx.free(d_map);
	const d_grad = try ctx.alloc(map.len);
	defer ctx.free(d_grad);
	const d_desc = try ctx.alloc(desc.items.len);
	defer ctx.free(d_desc);
	const d_labels = try ctx.alloc(labels.items.len);
	defer ctx.free(d_labels);
	const d_work = try ctx.alloc(work);
	defer ctx.free(d_work);
	const d_losses = try ctx.alloc(counts.len);
	defer ctx.free(d_losses);
	try ctx.upload(d_map, map);
	try ctx.zero(d_grad);
	try ctx.upload(d_desc, desc.items);
	try ctx.upload(d_labels, labels.items);
	try ctx.launchBlocks(.ctc_loss, counts.len, 256, .{ d_map, d_grad, classes, d_desc, d_labels, d_work, d_losses });
	try ctx.synchronize();
	const grad = try allocator.alloc(f32, map.len);
	defer allocator.free(grad);
	try ctx.download(d_grad, grad);
	var losses: [counts.len]f32 = undefined;
	try ctx.download(d_losses, &losses);

	const expected_grad = try allocator.alloc(f32, map.len);
	defer allocator.free(expected_grad);
	@memset(expected_grad, 0);
	f0 = gap;
	for (counts, label_sets, losses) |n, l, gpu_loss| {
		const slice = f0 * classes;
		const cpu_loss = try ocrz.ctc.loss(f32, allocator, map[slice..][0 .. n * classes], n, classes, l, expected_grad[slice..][0 .. n * classes]);
		try testing.expectApproxEqRel(cpu_loss, gpu_loss, 1e-4);
		f0 += n + gap;
	}
	// The kernel works in f32 log space (the CPU reference in f64): gradients are
	// exp(a + b - log p) with each term in the hundreds, so f32 rounding of the
	// exponent gives absolute errors near 1e-4 on the longest sample.
	for (expected_grad, grad) |e, g| try testing.expectApproxEqAbs(e, g, 5e-4);
}

const layers = ocrz.layers;

fn openOrSkip() !cuda.Context {
	return cuda.Context.init(ptx) catch |err| {
		std.debug.print("GPU unavailable ({s})\n", .{@errorName(err)});
		return error.SkipZigTest;
	};
}

fn toDevice(ctx: *cuda.Context, data: []const f32) !cuda.Buffer {
	const b = try ctx.alloc(data.len);
	try ctx.upload(b, data);
	return b;
}

fn expectDevice(ctx: *cuda.Context, expected: []const f32, buffer: cuda.Buffer, tolerance: f32) !void {
	try ctx.synchronize();
	const got = try testing.allocator.alloc(f32, expected.len);
	defer testing.allocator.free(got);
	try ctx.download(buffer, got);
	for (expected, got) |e, g| try testing.expectApproxEqAbs(e, g, tolerance);
}

test "GPU im2col, col2im, bias, ReLU, pooling and channel sums match the CPU layers" {
	var ctx = try openOrSkip();
	defer ctx.deinit();
	var prng = std.Random.DefaultPrng.init(0xe1e);
	const random = prng.random();
	const shape: layers.ConvShape = .{ .in_channels = 3, .out_channels = 5, .kernel_h = 3, .kernel_w = 5 };
	const h = 8;
	const w = 13;
	const input = try testing.allocator.alloc(f32, 3 * h * w);
	defer testing.allocator.free(input);
	randomFill(random, input);
	const cols = try testing.allocator.alloc(f32, shape.colsLen(h, w));
	defer testing.allocator.free(cols);
	const out = try testing.allocator.alloc(f32, 5 * h * w);
	defer testing.allocator.free(out);
	const weight = try testing.allocator.alloc(f32, shape.weightLen());
	defer testing.allocator.free(weight);
	randomFill(random, weight);
	const bias = [_]f32{ 0.1, -0.2, 0.3, 0, 0.5 };
	layers.conv2dForward(f32, shape, .{ .data = input, .channels = 3, .height = h, .width = w }, weight, &bias, .{ .data = out, .channels = 5, .height = h, .width = w }, cols);

	const d_input = try toDevice(&ctx, input);
	defer ctx.free(d_input);
	const d_cols = try ctx.alloc(cols.len);
	defer ctx.free(d_cols);
	try ctx.launch(.im2col, @intCast(cols.len), .{ d_input, d_cols, @as(u32, 3), @as(u32, h), @as(u32, w), @as(u32, 3), @as(u32, 5) });
	try expectDevice(&ctx, cols, d_cols, 0);

	// Convolution = bias fill + GEMM, as on the CPU.
	const d_weight = try toDevice(&ctx, weight);
	defer ctx.free(d_weight);
	const d_bias = try toDevice(&ctx, &bias);
	defer ctx.free(d_bias);
	const d_out = try ctx.alloc(out.len);
	defer ctx.free(d_out);
	try ctx.launch(.fill_bias, @intCast(out.len), .{ d_out, d_bias, @as(u32, 5), @as(u32, h * w) });
	try ctx.gemm(false, false, 5, h * w, 45, 1, d_weight, 45, d_cols, h * w, 1, d_out, h * w);
	try expectDevice(&ctx, out, d_out, 1e-4);

	// col2im is the adjoint of im2col.
	const grad_cols = try testing.allocator.alloc(f32, cols.len);
	defer testing.allocator.free(grad_cols);
	randomFill(random, grad_cols);
	const grad_in = try testing.allocator.alloc(f32, input.len);
	defer testing.allocator.free(grad_in);
	const scratch = try testing.allocator.alloc(f32, cols.len);
	defer testing.allocator.free(scratch);
	// CPU col2im via conv2dBackward with an identity-like path is indirect; use
	// the definition directly: grad_in = sum over cols entries that read it.
	@memset(grad_in, 0);
	{
		var row: usize = 0;
		for (0..3) |ic| for (0..3) |ky| for (0..5) |kx| {
			for (0..h) |y| for (0..w) |x| {
				const sy = @as(isize, @intCast(y + ky)) - 1;
				const sx = @as(isize, @intCast(x + kx)) - 2;
				if (sy < 0 or sx < 0 or sy >= h or sx >= w) continue;
				grad_in[(ic * h + @as(usize, @intCast(sy))) * w + @as(usize, @intCast(sx))] += grad_cols[row * h * w + y * w + x];
			};
			row += 1;
		};
	}
	const d_grad_cols = try toDevice(&ctx, grad_cols);
	defer ctx.free(d_grad_cols);
	const d_grad_in = try ctx.alloc(input.len);
	defer ctx.free(d_grad_in);
	try ctx.launch(.col2im, @intCast(input.len), .{ d_grad_cols, d_grad_in, @as(u32, 3), @as(u32, h), @as(u32, w), @as(u32, 3), @as(u32, 5) });
	try expectDevice(&ctx, grad_in, d_grad_in, 1e-4);

	// ReLU forward and backward.
	const act = try testing.allocator.dupe(f32, out);
	defer testing.allocator.free(act);
	layers.reluForward(f32, act);
	try ctx.launch(.relu, @intCast(out.len), .{ d_out, @as(u32, @intCast(out.len)) });
	try expectDevice(&ctx, act, d_out, 1e-4);
	const g = try testing.allocator.alloc(f32, out.len);
	defer testing.allocator.free(g);
	randomFill(random, g);
	const d_g = try toDevice(&ctx, g);
	defer ctx.free(d_g);
	layers.reluBackward(f32, act, g);
	try ctx.launch(.relu_backward, @intCast(out.len), .{ d_out, d_g, @as(u32, @intCast(out.len)) });
	try expectDevice(&ctx, g, d_g, 1e-4);

	// Max pool 2x2 (ragged last column dropped) and its backward pass.
	const ow = w / 2;
	const pooled = try testing.allocator.alloc(f32, 5 * (h / 2) * ow);
	defer testing.allocator.free(pooled);
	const argmax = try testing.allocator.alloc(u32, pooled.len);
	defer testing.allocator.free(argmax);
	layers.maxPoolForward(f32, .{ .data = act, .channels = 5, .height = h, .width = w }, 2, 2, .{ .data = pooled, .channels = 5, .height = h / 2, .width = ow }, argmax);
	const d_pooled = try ctx.alloc(pooled.len);
	defer ctx.free(d_pooled);
	const d_argmax = try ctx.alloc(pooled.len);
	defer ctx.free(d_argmax);
	try ctx.launch(.max_pool, @intCast(pooled.len), .{ d_out, d_pooled, d_argmax, @as(u32, 5), @as(u32, h), @as(u32, w), @as(u32, 2), @as(u32, 2) });
	try expectDevice(&ctx, pooled, d_pooled, 1e-5);
	const grad_pool = try testing.allocator.alloc(f32, pooled.len);
	defer testing.allocator.free(grad_pool);
	randomFill(random, grad_pool);
	const grad_act = try testing.allocator.alloc(f32, act.len);
	defer testing.allocator.free(grad_act);
	layers.maxPoolBackward(f32, .{ .data = grad_pool, .channels = 5, .height = h / 2, .width = ow }, argmax, .{ .data = grad_act, .channels = 5, .height = h, .width = w });
	const d_grad_pool = try toDevice(&ctx, grad_pool);
	defer ctx.free(d_grad_pool);
	const d_grad_act = try ctx.alloc(act.len);
	defer ctx.free(d_grad_act);
	try ctx.zero(d_grad_act);
	try ctx.launch(.max_pool_backward, @intCast(pooled.len), .{ d_grad_pool, d_argmax, d_grad_act, @as(u32, @intCast(pooled.len)) });
	try expectDevice(&ctx, grad_act, d_grad_act, 1e-6);

	// Channel sums (bias gradient) accumulate into existing values.
	var sums = [_]f32{ 1, 1, 1, 1, 1 };
	for (0..5) |c| for (g[c * h * w ..][0 .. h * w]) |v| {
		sums[c] += v;
	};
	const d_sums = try toDevice(&ctx, &.{ 1, 1, 1, 1, 1 });
	defer ctx.free(d_sums);
	try ctx.launchBlocks(.channel_sums, 5, 256, .{ d_g, d_sums, @as(u32, h * w) });
	try expectDevice(&ctx, &sums, d_sums, 1e-4);

	// Column mask zeroes masked columns in every row.
	const mask = try testing.allocator.alloc(f32, w);
	defer testing.allocator.free(mask);
	for (mask, 0..) |*m, x| m.* = if (x % 4 == 3) 0 else 1;
	const masked = try testing.allocator.dupe(f32, out);
	defer testing.allocator.free(masked);
	const d_masked = try toDevice(&ctx, out);
	defer ctx.free(d_masked);
	for (masked, 0..) |*v, i| v.* *= mask[i % w];
	const d_mask = try toDevice(&ctx, mask);
	defer ctx.free(d_mask);
	try ctx.launch(.mask_columns, @intCast(out.len), .{ d_masked, d_mask, @as(u32, 5 * h), @as(u32, w) });
	try expectDevice(&ctx, masked, d_masked, 0);
}

test "profiling counts and times launches per kernel" {
	var ctx = try openOrSkip();
	defer ctx.deinit();
	var profile: cuda.Profile = .{};
	ctx.profile = &profile;
	const buf = try ctx.alloc(64 * 64);
	defer ctx.free(buf);
	try ctx.zero(buf);
	try ctx.launch(.relu, 64 * 64, .{ buf, @as(u32, 64 * 64) });
	try ctx.launch(.relu, 64 * 64, .{ buf, @as(u32, 64 * 64) });
	try ctx.gemm(false, true, 64, 64, 64, 1, buf, 64, buf, 64, 0, buf, 64);
	try testing.expectEqual(@as(u64, 2), profile.calls[cuda.Profile.kernelSlot(.relu)]);
	try testing.expectEqual(@as(u64, 1), profile.calls[cuda.Profile.gemmSlot(false, true)]);
	try testing.expectEqual(@as(u64, 0), profile.calls[cuda.Profile.gemmSlot(false, false)]);
	try testing.expect(profile.ns[cuda.Profile.kernelSlot(.relu)] > 0);
	try testing.expectEqualStrings("sgemm_nt", cuda.Profile.slotName(cuda.Profile.gemmSlot(false, true)));
}
