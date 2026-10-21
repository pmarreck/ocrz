//! Stand-in for tools/gpu/device.zig in builds without -Dgpu: same interface,
//! but a device can never be created.
const std = @import("std");
const Layer = @import("ocrz").model.Layer;

pub const available = false;

pub const Line = struct {
	pixels: []const f32,
	width: u32,
	labels: []const u32,
};

pub const Device = struct {
	pub fn create(allocator: std.mem.Allocator, architecture: []const Layer, capacity: u32) error{GpuNotBuilt}!*Device {
		_ = .{ allocator, architecture, capacity };
		return error.GpuNotBuilt;
	}

	pub fn startProfiling(self: *Device) void {
		_ = self;
	}

	pub fn printProfile(self: *Device) void {
		_ = self;
	}

	pub fn batchGradients(self: *Device, allocator: std.mem.Allocator, params: []const f32, lines: []const Line, grads: []f32) !f64 {
		_ = .{ self, allocator, params, lines, grads };
		unreachable;
	}
};
