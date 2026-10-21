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
