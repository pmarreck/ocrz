//! Minimal CUDA driver API binding for training on NVIDIA GPUs. libcuda is
//! opened at runtime (std.DynLib), so tools still run where no driver exists.
//! The kernels are the PTX built from tools/gpu/kernels.zig with -Dgpu.
const std = @import("std");

const Result = c_int;
const Function = ?*anyopaque;

pub const Error = error{ NoDriver, NoDevice, Cuda, OutOfMemory };

const Api = struct {
	cuInit: *const fn (c_uint) callconv(.c) Result,
	cuDeviceGet: *const fn (*c_int, c_int) callconv(.c) Result,
	cuCtxCreate_v2: *const fn (*?*anyopaque, c_uint, c_int) callconv(.c) Result,
	cuCtxDestroy_v2: *const fn (?*anyopaque) callconv(.c) Result,
	cuModuleLoadData: *const fn (*?*anyopaque, [*:0]const u8) callconv(.c) Result,
	cuModuleGetFunction: *const fn (*Function, ?*anyopaque, [*:0]const u8) callconv(.c) Result,
	cuMemAlloc_v2: *const fn (*u64, usize) callconv(.c) Result,
	cuMemFree_v2: *const fn (u64) callconv(.c) Result,
	cuMemcpyHtoD_v2: *const fn (u64, *const anyopaque, usize) callconv(.c) Result,
	cuMemcpyDtoH_v2: *const fn (*anyopaque, u64, usize) callconv(.c) Result,
	cuMemsetD32_v2: *const fn (u64, c_uint, usize) callconv(.c) Result,
	cuLaunchKernel: *const fn (Function, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, ?*anyopaque, [*]?*anyopaque, ?*anyopaque) callconv(.c) Result,
	cuCtxSynchronize: *const fn () callconv(.c) Result,
};

fn check(r: Result) Error!void {
	if (r == 2) return error.OutOfMemory;
	if (r != 0) return error.Cuda;
}

/// A device buffer of f32 values.
/// Floats of workspace the ctc_loss kernel needs for one sample of `frames`
/// frames and `labels` labels: log-softmax plus alpha and beta lattices.
pub fn ctcWorkspace(classes: u32, frames: u32, labels: u32) u32 {
	return frames * (classes + 2 * (2 * labels + 1));
}

pub const Buffer = struct {
	ptr: u64,
	len: usize,
};

/// Elementwise and layout kernels exported by tools/gpu/kernels.zig.
pub const Kernel = enum(u8) { im2col, col2im, fill_bias, relu, relu_backward, mask_columns, max_pool, max_pool_backward, channel_sums, sum_slices, transpose, ctc_loss };
const kernel_names = blk: {
	const fields = @typeInfo(Kernel).@"enum".fields;
	var names: [fields.len][:0]const u8 = undefined;
	for (fields, 0..) |f, i| names[i] = f.name;
	break :blk names;
};

/// Per-kernel launch counts and synchronized wall time, filled while
/// Context.profile points at it. Profiling synchronizes around every launch,
/// so it measures each kernel alone and slows training; it is for diagnosis.
pub const Profile = struct {
	const gemm_names = [_][]const u8{ "sgemm_nn", "sgemm_nt", "sgemm_tn", "sgemm_tt" };
	pub const slots = kernel_names.len + gemm_names.len;

	calls: [slots]u64 = @splat(0),
	ns: [slots]u64 = @splat(0),

	pub fn kernelSlot(kernel: Kernel) usize {
		return @intFromEnum(kernel);
	}

	pub fn gemmSlot(trans_a: bool, trans_b: bool) usize {
		return kernel_names.len + @as(usize, @intFromBool(trans_a)) * 2 + @intFromBool(trans_b);
	}

	pub fn slotName(slot: usize) []const u8 {
		return if (slot < kernel_names.len) kernel_names[slot] else gemm_names[slot - kernel_names.len];
	}
};

fn monotonicNs() u64 {
	var ts: std.c.timespec = undefined;
	_ = std.c.clock_gettime(.MONOTONIC, &ts);
	return @as(u64, @intCast(ts.sec)) * std.time.ns_per_s + @as(u64, @intCast(ts.nsec));
}

pub const Context = struct {
	lib: std.DynLib,
	api: Api,
	ctx: ?*anyopaque,
	module: ?*anyopaque,
	gemm_kernels: [4]Function,
	kernels: [kernel_names.len]Function,
	/// When set, launches are synchronized and timed into it (see Profile).
	profile: ?*Profile = null,

	/// Open libcuda, create a context on device 0 and load the kernel PTX.
	pub fn init(ptx: [:0]const u8) Error!Context {
		var lib = std.DynLib.open("libcuda.so.1") catch std.DynLib.open("/run/opengl-driver/lib/libcuda.so.1") catch return error.NoDriver;
		errdefer lib.close();
		var api: Api = undefined;
		inline for (@typeInfo(Api).@"struct".fields) |f| {
			@field(api, f.name) = lib.lookup(f.type, f.name) orelse return error.NoDriver;
		}
		try check(api.cuInit(0));
		var dev: c_int = 0;
		if (api.cuDeviceGet(&dev, 0) != 0) return error.NoDevice;
		var ctx: ?*anyopaque = null;
		try check(api.cuCtxCreate_v2(&ctx, 0, dev));
		var module: ?*anyopaque = null;
		try check(api.cuModuleLoadData(&module, ptx.ptr));
		var self: Context = .{ .lib = lib, .api = api, .ctx = ctx, .module = module, .gemm_kernels = undefined, .kernels = undefined };
		for (kernel_names, 0..) |name, i| try check(api.cuModuleGetFunction(&self.kernels[i], module, name.ptr));
		for ([_][:0]const u8{ "sgemm_nn", "sgemm_nt", "sgemm_tn", "sgemm_tt" }, 0..) |name, i| {
			try check(api.cuModuleGetFunction(&self.gemm_kernels[i], module, name.ptr));
		}
		return self;
	}

	pub fn deinit(self: *Context) void {
		_ = self.api.cuCtxDestroy_v2(self.ctx);
		self.lib.close();
	}

	pub fn alloc(self: *Context, len: usize) Error!Buffer {
		var ptr: u64 = 0;
		try check(self.api.cuMemAlloc_v2(&ptr, @max(len, 1) * 4));
		return .{ .ptr = ptr, .len = len };
	}

	pub fn free(self: *Context, buffer: Buffer) void {
		_ = self.api.cuMemFree_v2(buffer.ptr);
	}

	/// `data` is a slice of any 4-byte element type (f32 or u32).
	pub fn upload(self: *Context, buffer: Buffer, data: anytype) Error!void {
		comptime std.debug.assert(@sizeOf(@typeInfo(@TypeOf(data)).pointer.child) == 4);
		std.debug.assert(data.len <= buffer.len);
		if (data.len > 0) try check(self.api.cuMemcpyHtoD_v2(buffer.ptr, data.ptr, data.len * 4));
	}

	pub fn download(self: *Context, buffer: Buffer, data: []f32) Error!void {
		std.debug.assert(data.len <= buffer.len);
		if (data.len > 0) try check(self.api.cuMemcpyDtoH_v2(data.ptr, buffer.ptr, data.len * 4));
	}

	pub fn synchronize(self: *Context) Error!void {
		try check(self.api.cuCtxSynchronize());
	}

	/// C = alpha * op(A) * op(B) + beta * C on device buffers (row-major,
	/// leading dimensions as for the CPU gemm). Asynchronous; call synchronize.
	pub fn gemm(self: *Context, trans_a: bool, trans_b: bool, m: u32, n: u32, k: u32, alpha: f32, a: Buffer, lda: u32, b: Buffer, ldb: u32, beta: f32, c: Buffer, ldc: u32) Error!void {
		try self.launchGemm(trans_a, trans_b, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc, k, 0, 1);
	}

	/// gemm with the depth split into `splits` chunks computed in parallel into
	/// `workspace` (at least splits * m * n floats), then summed in chunk order.
	/// For small outputs with long reductions, such as weight gradients.
	pub fn gemmSplitK(self: *Context, trans_a: bool, trans_b: bool, m: u32, n: u32, k: u32, alpha: f32, a: Buffer, lda: u32, b: Buffer, ldb: u32, beta: f32, c: Buffer, ldc: u32, workspace: Buffer, splits: u32) Error!void {
		if (splits <= 1) return self.gemm(trans_a, trans_b, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
		const depth = 16;
		const chunk = (k + splits - 1) / splits;
		const k_chunk = (chunk + depth - 1) / depth * depth;
		const used = (k + k_chunk - 1) / k_chunk;
		try self.launchGemm(trans_a, trans_b, m, n, k, 1, a, lda, b, ldb, 0, workspace, n, k_chunk, m * n, used);
		try self.launch(.sum_slices, m * n, .{ workspace, c, ldc, m, n, used, m * n, alpha, beta });
	}

	fn launchGemm(self: *Context, trans_a: bool, trans_b: bool, m: u32, n: u32, k: u32, alpha: f32, a: Buffer, lda: u32, b: Buffer, ldb: u32, beta: f32, c: Buffer, ldc: u32, k_chunk: u32, c_stride: u32, slices: u32) Error!void {
		if (m == 0 or n == 0) return;
		var args_storage = .{ a.ptr, lda, b.ptr, ldb, c.ptr, ldc, m, n, k, alpha, beta, k_chunk, c_stride };
		var args: [13]?*anyopaque = undefined;
		inline for (0..13) |i| args[i] = @ptrCast(&args_storage[i]);
		const index: usize = @as(usize, @intFromBool(trans_a)) * 2 + @intFromBool(trans_b);
		const t0 = try self.profileStart();
		try check(self.api.cuLaunchKernel(self.gemm_kernels[index], (n + 63) / 64, (m + 63) / 64, slices, 16, 16, 1, 0, null, &args, null));
		try self.profileEnd(Profile.gemmSlot(trans_a, trans_b), t0);
	}

	/// Launch an elementwise kernel over `threads` work items (256 per block).
	/// `args` is a tuple matching the kernel's parameters; Buffers pass their device pointer.
	pub fn launch(self: *Context, kernel: Kernel, threads: u32, args: anytype) Error!void {
		try self.launchBlocks(kernel, (threads + 255) / 256, 256, args);
	}

	/// Launch with an explicit grid of `blocks` one-dimensional blocks of `block` threads.
	pub fn launchBlocks(self: *Context, kernel: Kernel, blocks: u32, block: u32, args: anytype) Error!void {
		if (blocks == 0) return;
		const fields = @typeInfo(@TypeOf(args)).@"struct".fields;
		var storage: Storage(@TypeOf(args)) = undefined;
		var pointers: [fields.len]?*anyopaque = undefined;
		inline for (fields, 0..) |f, i| {
			storage[i] = if (f.type == Buffer) @field(args, f.name).ptr else @field(args, f.name);
			pointers[i] = @ptrCast(&storage[i]);
		}
		const t0 = try self.profileStart();
		try check(self.api.cuLaunchKernel(self.kernels[@intFromEnum(kernel)], blocks, 1, 1, block, 1, 1, 0, null, &pointers, null));
		try self.profileEnd(Profile.kernelSlot(kernel), t0);
	}

	fn profileStart(self: *Context) Error!u64 {
		if (self.profile == null) return 0;
		try self.synchronize();
		return monotonicNs();
	}

	fn profileEnd(self: *Context, slot: usize, t0: u64) Error!void {
		const p = self.profile orelse return;
		try self.synchronize();
		p.calls[slot] += 1;
		p.ns[slot] += monotonicNs() - t0;
	}

	pub fn zero(self: *Context, buffer: Buffer) Error!void {
		try check(self.api.cuMemsetD32_v2(buffer.ptr, 0, buffer.len));
	}

};

/// Tuple type with each Buffer replaced by its u64 device pointer.
fn Storage(comptime Args: type) type {
	const fields = @typeInfo(Args).@"struct".fields;
	var types: [fields.len]type = undefined;
	for (fields, 0..) |f, i| types[i] = if (f.type == Buffer) u64 else f.type;
	return @Tuple(&types);
}
