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

	// Training-data synthesis (not part of the shipped library): stb_truetype rendering.
	const stb = b.dependency("stb", .{});
	const stb_c = b.addTranslateC(.{
		.root_source_file = b.path("src/synth/stb.h"),
		.target = target,
		.optimize = optimize,
	});
	stb_c.addIncludePath(stb.path(""));
	const image_mod = b.createModule(.{ .root_source_file = b.path("src/image.zig"), .target = target, .optimize = optimize });
	const synth_mod = b.createModule(.{
		.root_source_file = b.path("src/synth/render.zig"),
		.target = target,
		.optimize = optimize,
		.link_libc = true,
		.imports = &.{
			.{ .name = "c", .module = stb_c.createModule() },
			.{ .name = "image", .module = image_mod },
		},
	});
	const degrade_tests = b.addTest(.{ .root_module = b.createModule(.{
		.root_source_file = b.path("src/synth/degrade.zig"),
		.target = target,
		.optimize = optimize,
		.imports = &.{.{ .name = "image", .module = image_mod }},
	}) });
	synth_mod.addIncludePath(stb.path(""));
	synth_mod.addCSourceFile(.{ .file = b.path("src/synth/stb_truetype_impl.c"), .flags = &.{"-std=c99"} });
	// Test fonts come from the environment (Nix supplies Liberation, OFL) so no font binaries are committed.
	const font_dir = b.graph.environ_map.get("OCRZ_TEST_FONT_DIR") orelse "missing-OCRZ_TEST_FONT_DIR";
	synth_mod.addAnonymousImport("test_font_serif", .{ .root_source_file = .{ .cwd_relative = b.pathJoin(&.{ font_dir, "LiberationSerif-Regular.ttf" }) } });
	const synth_tests = b.addTest(.{ .root_module = synth_mod });

	const degrade_mod = b.createModule(.{
		.root_source_file = b.path("src/synth/degrade.zig"),
		.target = target,
		.optimize = optimize,
		.imports = &.{.{ .name = "image", .module = image_mod }},
	});
	const policy_mod = b.createModule(.{
		.root_source_file = b.path("src/synth/policy.zig"),
		.target = target,
		.optimize = optimize,
		.imports = &.{
			.{ .name = "image", .module = image_mod },
			.{ .name = "degrade", .module = degrade_mod },
		},
	});
	const charset_mod = b.createModule(.{ .root_source_file = b.path("src/charset.zig"), .target = target, .optimize = optimize });
	const text_mod = b.createModule(.{
		.root_source_file = b.path("src/synth/text.zig"),
		.target = target,
		.optimize = optimize,
		.imports = &.{.{ .name = "charset", .module = charset_mod }},
	});
	const text_tests = b.addTest(.{ .root_module = text_mod });
	const policy_tests = b.addTest(.{ .root_module = policy_mod });
	const synth_sample = b.addExecutable(.{
		.name = "ocrz-synth-sample",
		.root_module = b.createModule(.{
			.root_source_file = b.path("tools/synth_sample.zig"),
			.target = target,
			.optimize = optimize,
			.imports = &.{
				.{ .name = "render", .module = synth_mod },
				.{ .name = "policy", .module = policy_mod },
				.{ .name = "image", .module = image_mod },
			},
		}),
	});
	b.step("tools", "Build developer tools").dependOn(&b.addInstallArtifact(synth_sample, .{}).step);

	const tests = b.addTest(.{
		.root_module = b.createModule(.{
			.root_source_file = b.path("src/ffi.zig"),
			.target = target,
			.optimize = optimize,
			.link_libc = true,
		}),
	});
	const test_step = b.step("test", "Run unit tests");
	test_step.dependOn(&b.addRunArtifact(tests).step);
	test_step.dependOn(&b.addRunArtifact(synth_tests).step);
	test_step.dependOn(&b.addRunArtifact(degrade_tests).step);
	test_step.dependOn(&b.addRunArtifact(policy_tests).step);
	test_step.dependOn(&b.addRunArtifact(text_tests).step);
}
