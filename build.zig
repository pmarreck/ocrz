const std = @import("std");

const c_flags = [_][]const u8{ "-std=c11", "-Wall", "-Wextra", "-Werror" };
const debug_c_flags = c_flags ++ [_][]const u8{"-DOCRZ_DEBUG_BUILD"};

pub fn build(b: *std.Build) void {
	const target = b.standardTargetOptions(.{});
	const optimize = b.option(
		std.builtin.OptimizeMode,
		"optimize",
		"Optimization mode (default: ReleaseFast)",
	) orelse .ReleaseFast;

	// Core module: pure Zig, no I/O. Exposed for sibling Zig consumers.
	_ = b.addModule("ocrz", .{
		.root_source_file = b.path("src/lib.zig"),
		.target = target,
		.optimize = optimize,
	});

	// Static library carrying the C ABI (the public FFI boundary).
	const lib = b.addLibrary(.{
		.name = "ocrz",
		.linkage = .static,
		.root_module = b.createModule(.{
			.root_source_file = b.path("src/ffi.zig"),
			.target = target,
			.optimize = optimize,
			.link_libc = true,
		}),
	});
	b.installArtifact(lib);
	lib.installHeader(b.path("include/ocrz.h"), "ocrz.h");

	// C CLI: does all I/O and dogfoods the FFI through include/ocrz.h.
	const cli_mod = b.createModule(.{
		.target = target,
		.optimize = optimize,
		.link_libc = true,
	});
	cli_mod.addCSourceFile(.{
		.file = b.path("cli/main.c"),
		.flags = if (optimize == .Debug) &debug_c_flags else &c_flags,
	});
	cli_mod.addIncludePath(b.path("include"));
	cli_mod.linkLibrary(lib);
	const cli = b.addExecutable(.{ .name = "ocrz", .root_module = cli_mod });
	b.installArtifact(cli);

	const run_cmd = b.addRunArtifact(cli);
	run_cmd.step.dependOn(b.getInstallStep());
	if (b.args) |args| run_cmd.addArgs(args);
	b.step("run", "Run the CLI").dependOn(&run_cmd.step);

	// Zero-import WebAssembly module for browsers and other WASM hosts.
	const wasm = b.addExecutable(.{
		.name = "ocrz",
		.root_module = b.createModule(.{
			.root_source_file = b.path("src/wasm.zig"),
			.target = b.resolveTargetQuery(.{ .cpu_arch = .wasm32, .os_tag = .freestanding }),
			.optimize = if (optimize == .Debug) .Debug else .ReleaseSmall,
		}),
	});
	wasm.entry = .disabled;
	wasm.rdynamic = true;
	const install_wasm = b.addInstallArtifact(wasm, .{ .dest_dir = .{ .override = .{ .custom = "wasm" } } });
	b.step("wasm", "Build the WebAssembly module").dependOn(&install_wasm.step);

	const tests = b.addTest(.{
		.root_module = b.createModule(.{
			.root_source_file = b.path("src/ffi.zig"),
			.target = target,
			.optimize = optimize,
			.link_libc = true,
		}),
	});
	b.step("test", "Run unit tests").dependOn(&b.addRunArtifact(tests).step);
}
