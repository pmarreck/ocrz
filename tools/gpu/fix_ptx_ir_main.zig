//! Build helper: rewrite Zig's NVPTX LLVM IR (see ptx_ir.zig). Usage: IN OUT
const std = @import("std");
const ptx_ir = @import("ptx_ir");

pub fn main(init: std.process.Init) !void {
	const args = try init.minimal.args.toSlice(init.arena.allocator());
	if (args.len != 3) return error.Usage;
	const cwd = std.Io.Dir.cwd();
	const ir = try cwd.readFileAlloc(init.io, args[1], init.gpa, .limited(256 << 20));
	defer init.gpa.free(ir);
	const fixed = try ptx_ir.fixKernelAliases(init.gpa, ir);
	defer init.gpa.free(fixed);
	try cwd.writeFile(init.io, .{ .sub_path = args[2], .data = fixed });
}
