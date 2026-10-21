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
pub const Buffer = struct {
	ptr: u64,
	len: usize,
};

/// Elementwise and layout kernels exported by tools/gpu/kernels.zig.
pub const Kernel = enum(u8) { im2col, col2im, fill_bias, relu, relu_backward, mask_columns, max_pool, max_pool_backward, channel_sums };
const kernel_names = blk: {
	const fields = @typeInfo(Kernel).@"enum".fields;
	var names: [fields.len][:0]const u8 = undefined;
	for (fields, 0..) |f, i| names[i] = f.name;
	break :blk names;
};

pub const Context = struct {
	lib: std.DynLib,
	api: Api,
	ctx: ?*anyopaque,
	module: ?*anyopaque,
	gemm_kernels: [4]Function,
	kernels: [kernel_names.len]Function,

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

	pub fn upload(self: *Context, buffer: Buffer, data: []const f32) Error!void {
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
		if (m == 0 or n == 0) return;
		var args_storage = .{ a.ptr, lda, b.ptr, ldb, c.ptr, ldc, m, n, k, alpha, beta };
		var args: [11]?*anyopaque = undefined;
		inline for (0..11) |i| args[i] = @ptrCast(&args_storage[i]);
		const index: usize = @as(usize, @intFromBool(trans_a)) * 2 + @intFromBool(trans_b);
		try check(self.api.cuLaunchKernel(self.gemm_kernels[index], (n + 63) / 64, (m + 63) / 64, 1, 16, 16, 1, 0, null, &args, null));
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
		try check(self.api.cuLaunchKernel(self.kernels[@intFromEnum(kernel)], blocks, 1, 1, block, 1, 1, 0, null, &pointers, null));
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
