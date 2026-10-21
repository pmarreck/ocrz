//! CUDA kernels written in Zig, compiled for nvptx64 (see docs/gpu.md and the
//! `-Dgpu` build option). Training-only: the shipped library never uses them.

/// Tiled SGEMM with comptime transposes: C = alpha * op(A) * op(B) + beta * C,
/// row-major with explicit leading dimensions. 16x16 thread blocks compute a
/// 64x64 tile of C, each thread a 4x4 register sub-tile; A and B tiles of depth
/// 16 are staged through shared memory.
fn Gemm(comptime trans_a: bool, comptime trans_b: bool) type {
	return struct {
		const tile = 64;
		const depth = 16;
		var a_tile: [depth][tile]f32 addrspace(.shared) = undefined;
		var b_tile: [depth][tile]f32 addrspace(.shared) = undefined;

		fn kernel(a: [*]addrspace(.global) const f32, lda: u32, b: [*]addrspace(.global) const f32, ldb: u32, c: [*]addrspace(.global) f32, ldc: u32, m: u32, n: u32, k: u32, alpha: f32, beta: f32) callconv(.kernel) void {
			const tx = @workItemId(0);
			const ty = @workItemId(1);
			const row0 = @workGroupId(1) * tile;
			const col0 = @workGroupId(0) * tile;
			const tid = ty * 16 + tx;
			var acc: [4][4]f32 = @splat(@splat(0));
			var k0: u32 = 0;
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
