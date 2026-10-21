//! Works around Zig 0.16 NVPTX output: each exported kernel is emitted as a
//! private function plus a public alias, which the NVPTX backend rejects. This
//! rewrites the LLVM IR so the kernel itself carries the public name, after
//! which `llc -march=nvptx64` produces loadable PTX (see docs/gpu.md).
const std = @import("std");
const Allocator = std.mem.Allocator;

const Alias = struct { public: []const u8, private: []const u8 };

fn isIdentChar(c: u8) bool {
	return std.ascii.isAlphanumeric(c) or c == '.' or c == '_' or c == '$' or c == '-';
}

/// Parse `@public = alias <type>, ptr @private` (the whole line).
fn parseAlias(line: []const u8) ?Alias {
	if (line.len < 2 or line[0] != '@') return null;
	const eq = std.mem.indexOf(u8, line, " = alias ") orelse return null;
	const ptr_at = std.mem.lastIndexOf(u8, line, ", ptr @") orelse return null;
	return .{ .public = line[1..eq], .private = std.mem.trimEnd(u8, line[ptr_at + ", ptr @".len ..], " \r") };
}

/// Append `line`, replacing whole-identifier occurrences of `@private` with `@public`.
fn appendRenamed(allocator: Allocator, out: *std.ArrayList(u8), line: []const u8, aliases: []const Alias) Allocator.Error!void {
	var i: usize = 0;
	outer: while (i < line.len) {
		if (line[i] == '@') {
			for (aliases) |a| {
				const end = i + 1 + a.private.len;
				if (end <= line.len and std.mem.eql(u8, line[i + 1 .. end], a.private) and (end == line.len or !isIdentChar(line[end]))) {
					try out.append(allocator, '@');
					try out.appendSlice(allocator, a.public);
					i = end;
					continue :outer;
				}
			}
		}
		try out.append(allocator, line[i]);
		i += 1;
	}
}

/// Remove `@public = alias ..., ptr @private` lines and rename `@private` to
/// `@public` everywhere, dropping `private` from the kernel's definition.
pub fn fixKernelAliases(allocator: Allocator, ir: []const u8) Allocator.Error![]u8 {
	var aliases: std.ArrayList(Alias) = .empty;
	defer aliases.deinit(allocator);
	var lines = std.mem.splitScalar(u8, ir, '\n');
	while (lines.next()) |line| if (parseAlias(line)) |a| try aliases.append(allocator, a);

	var out: std.ArrayList(u8) = .empty;
	errdefer out.deinit(allocator);
	lines = std.mem.splitScalar(u8, ir, '\n');
	var first = true;
	while (lines.next()) |line| {
		if (parseAlias(line) != null) continue;
		if (!first) try out.append(allocator, '\n');
		first = false;
		var body = line;
		const prefix = "define private ptx_kernel ";
		if (std.mem.startsWith(u8, line, prefix)) {
			for (aliases.items) |a| {
				if (std.mem.indexOf(u8, line, a.private) != null) {
					try out.appendSlice(allocator, "define ptx_kernel ");
					body = line[prefix.len..];
					break;
				}
			}
		}
		try appendRenamed(allocator, &out, body, aliases.items);
	}
	return out.toOwnedSlice(allocator);
}

const testing = std.testing;

test "kernel aliases are folded into the kernel definitions" {
	const ir =
		\\; ModuleID = 'kernel'
		\\@add_one = alias void (ptr addrspace(1), i32), ptr @kernel.add_one
		\\@scale = alias void (ptr addrspace(1)), ptr @kernel.scale
		\\
		\\define private ptx_kernel void @kernel.add_one(ptr addrspace(1) %0, i32 %1) unnamed_addr #0 {
		\\  ret void
		\\}
		\\define private ptx_kernel void @kernel.scale(ptr addrspace(1) %0) unnamed_addr #0 {
		\\  call void @kernel.helper()
		\\  ret void
		\\}
		\\define internal void @kernel.helper() {
		\\  ret void
		\\}
		\\
	;
	const fixed = try fixKernelAliases(testing.allocator, ir);
	defer testing.allocator.free(fixed);
	try testing.expect(std.mem.indexOf(u8, fixed, "alias") == null);
	try testing.expect(std.mem.indexOf(u8, fixed, "define ptx_kernel void @add_one(ptr addrspace(1) %0, i32 %1)") != null);
	try testing.expect(std.mem.indexOf(u8, fixed, "define ptx_kernel void @scale(") != null);
	try testing.expect(std.mem.indexOf(u8, fixed, "@kernel.add_one") == null);
	// Non-kernel helpers keep their names and linkage.
	try testing.expect(std.mem.indexOf(u8, fixed, "define internal void @kernel.helper()") != null);
	try testing.expect(std.mem.indexOf(u8, fixed, "call void @kernel.helper()") != null);
}

test "IR without aliases passes through unchanged" {
	const ir = "define void @f() {\n  ret void\n}\n";
	const fixed = try fixKernelAliases(testing.allocator, ir);
	defer testing.allocator.free(fixed);
	try testing.expectEqualStrings(ir, fixed);
}
