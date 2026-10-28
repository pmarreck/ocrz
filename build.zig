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

	// Core module: pure Zig, no I/O. Exposed for sibling Zig consumers and
	// imported by the training-data and training tools below.
	const core_mod = b.addModule("ocrz", .{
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
			.target = b.resolveTargetQuery(.{ .cpu_arch = .wasm32, .os_tag = .freestanding, .cpu_features_add = std.Target.wasm.featureSet(&.{.simd128}) }),
			.optimize = if (optimize == .Debug) .Debug else .ReleaseSmall,
		}),
	});
	wasm.entry = .disabled;
	wasm.rdynamic = true;
	const install_wasm = b.addInstallArtifact(wasm, .{ .dest_dir = .{ .override = .{ .custom = "wasm" } } });
	b.step("wasm", "Build the WebAssembly module").dependOn(&install_wasm.step);

	// Training-data synthesis and training tools (not part of the shipped
	// library). They import the core directly; the shipped C CLI does not.
	const stb = b.dependency("stb", .{});
	const stb_c = b.addTranslateC(.{
		.root_source_file = b.path("src/synth/stb.h"),
		.target = target,
		.optimize = optimize,
	});
	stb_c.addIncludePath(stb.path(""));
	// Test fonts come from the environment (Nix supplies Liberation, OFL) so no font binaries are committed.
	const font_dir = b.graph.environ_map.get("OCRZ_TEST_FONT_DIR") orelse "missing-OCRZ_TEST_FONT_DIR";
	const test_font = b.pathJoin(&.{ font_dir, "LiberationSerif-Regular.ttf" });

	const synth: Synth = .{ .b = b, .target = target, .optimize = optimize, .core = core_mod, .test_font = test_font, .test_font_dir = font_dir };
	const render_mod = synth.module("src/synth/render.zig", &.{.{ .name = "c", .module = stb_c.createModule() }});
	render_mod.link_libc = true;
	render_mod.addIncludePath(stb.path(""));
	render_mod.addCSourceFile(.{ .file = b.path("src/synth/stb_truetype_impl.c"), .flags = &.{"-std=c99"} });
	const degrade_mod = synth.module("src/synth/degrade.zig", &.{});
	const marks_mod = synth.module("src/synth/marks.zig", &.{});
	const policy_mod = synth.module("src/synth/policy.zig", &.{.{ .name = "degrade", .module = degrade_mod }});
	const text_mod = synth.module("src/synth/text.zig", &.{});
	const page_mod = synth.module("src/synth/page.zig", &.{
		.{ .name = "render", .module = render_mod },
		.{ .name = "degrade", .module = degrade_mod },
	});
	const small_caps_lines_mod = synth.module("src/synth/small_caps_lines.zig", &.{.{ .name = "render", .module = render_mod }});
	const sample_mod = synth.module("src/synth/sample.zig", &.{
		.{ .name = "small_caps_lines", .module = small_caps_lines_mod },
		.{ .name = "render", .module = render_mod },
		.{ .name = "policy", .module = policy_mod },
		.{ .name = "text", .module = text_mod },
	});

	const tools_step = b.step("tools", "Build developer tools");
	const synth_sample = b.addExecutable(.{
		.name = "ocrz-synth-sample",
		.root_module = synth.module("tools/synth_sample.zig", &.{
			.{ .name = "render", .module = render_mod },
			.{ .name = "policy", .module = policy_mod },
		}),
	});
	tools_step.dependOn(&b.addInstallArtifact(synth_sample, .{}).step);
	const synth_marks = b.addExecutable(.{
		.name = "ocrz-synth-marks",
		.root_module = synth.module("tools/synth_marks.zig", &.{.{ .name = "marks", .module = marks_mod }}),
	});
	tools_step.dependOn(&b.addInstallArtifact(synth_marks, .{}).step);
	const font_info_mod = synth.module("tools/font_info.zig", &.{});
	const split_mod = synth.module("tools/corpus_split.zig", &.{
		.{ .name = "render", .module = render_mod },
		.{ .name = "text", .module = text_mod },
		.{ .name = "font_info", .module = font_info_mod },
	});
	const font_inventory = b.addExecutable(.{
		.name = "ocrz-font-inventory",
		.root_module = synth.module("tools/font_inventory.zig", &.{
			.{ .name = "render", .module = render_mod },
			.{ .name = "font_info", .module = font_info_mod },
		}),
	});
	tools_step.dependOn(&b.addInstallArtifact(font_inventory, .{}).step);
	const page_damage_mod = synth.module("src/synth/page_damage.zig", &.{
		.{ .name = "page", .module = page_mod },
		.{ .name = "degrade", .module = degrade_mod },
		.{ .name = "render", .module = render_mod },
	});
	const synth_pages = b.addExecutable(.{
		.name = "ocrz-synth-pages",
		.root_module = synth.module("tools/synth_pages.zig", &.{
			.{ .name = "render", .module = render_mod },
			.{ .name = "text", .module = text_mod },
			.{ .name = "page", .module = page_mod },
			.{ .name = "page_damage", .module = page_damage_mod },
			.{ .name = "corpus_split", .module = split_mod },
		}),
	});
	tools_step.dependOn(&b.addInstallArtifact(synth_pages, .{}).step);
	const synth_small_caps = b.addExecutable(.{
		.name = "ocrz-synth-small-caps",
		.root_module = synth.module("tools/synth_small_caps.zig", &.{
			.{ .name = "render", .module = render_mod },
			.{ .name = "text", .module = text_mod },
			.{ .name = "corpus_split", .module = split_mod },
			.{ .name = "small_caps_lines", .module = small_caps_lines_mod },
		}),
	});
	tools_step.dependOn(&b.addInstallArtifact(synth_small_caps, .{}).step);
	const page_eval = b.addExecutable(.{
		.name = "ocrz-page-eval",
		.root_module = synth.module("tools/page_eval.zig", &.{
			.{ .name = "page", .module = page_mod },
			.{ .name = "page_damage", .module = page_damage_mod },
		}),
	});
	tools_step.dependOn(&b.addInstallArtifact(page_eval, .{}).step);
	const random_model = b.addExecutable(.{ .name = "ocrz-random-model", .root_module = synth.module("tools/random_model.zig", &.{}) });
	tools_step.dependOn(&b.addInstallArtifact(random_model, .{}).step);
	const export_eval = b.addExecutable(.{
		.name = "ocrz-export-eval",
		.root_module = synth.module("tools/export_eval.zig", &.{
			.{ .name = "sample", .module = sample_mod },
			.{ .name = "policy", .module = policy_mod },
			.{ .name = "corpus_split", .module = split_mod },
			.{ .name = "overrides", .module = b.createModule(.{ .root_source_file = b.path("tools/overrides.zig"), .target = target, .optimize = optimize }) },
		}),
	});
	tools_step.dependOn(&b.addInstallArtifact(export_eval, .{}).step);
	// Warm-process page timing through the C API, as the CLI reads (not shipped).
	const bench_pages_mod = b.createModule(.{ .target = target, .optimize = optimize, .link_libc = true });
	bench_pages_mod.addCSourceFile(.{ .file = b.path("tools/bench_pages.c"), .flags = if (optimize == .Debug) &debug_c_flags else &c_flags });
	bench_pages_mod.addIncludePath(b.path("include"));
	bench_pages_mod.linkLibrary(lib);
	tools_step.dependOn(&b.addInstallArtifact(b.addExecutable(.{ .name = "ocrz-bench-pages", .root_module = bench_pages_mod }), .{}).step);
	const train = b.addExecutable(.{
		.name = "ocrz-train",
		.root_module = synth.module("tools/train.zig", &.{
			.{ .name = "render", .module = render_mod },
			.{ .name = "sample", .module = sample_mod },
			.{ .name = "text", .module = text_mod },
			.{ .name = "corpus_split", .module = split_mod },
			.{ .name = "font_info", .module = font_info_mod },
			.{ .name = "overrides", .module = b.createModule(.{ .root_source_file = b.path("tools/overrides.zig"), .target = target, .optimize = optimize }) },
		}),
	});
	tools_step.dependOn(&b.addInstallArtifact(train, .{}).step);
	const prior_correct = b.addExecutable(.{
		.name = "ocrz-prior-correct",
		.root_module = synth.module("tools/prior_correct.zig", &.{
			.{ .name = "sample", .module = sample_mod },
			.{ .name = "text", .module = text_mod },
			.{ .name = "corpus_split", .module = split_mod },
			.{ .name = "prior", .module = b.createModule(.{ .root_source_file = b.path("tools/prior.zig"), .target = target, .optimize = optimize }) },
		}),
	});
	tools_step.dependOn(&b.addInstallArtifact(prior_correct, .{}).step);
	const lm_tool_mod = b.createModule(.{ .root_source_file = b.path("tools/lm.zig"), .target = target, .optimize = optimize, .imports = &.{.{ .name = "ocrz", .module = core_mod }} });
	const wordfix_mod = synth.module("tools/wordfix.zig", &.{.{ .name = "lm", .module = lm_tool_mod }});
	const lattice_mod = synth.module("tools/lattice.zig", &.{.{ .name = "lm", .module = lm_tool_mod }});
	const lm_file_mod = synth.module("tools/lm_file_test.zig", &.{ .{ .name = "lm", .module = lm_tool_mod }, .{ .name = "lattice", .module = lattice_mod } });
	const paired_mod = b.createModule(.{ .root_source_file = b.path("tools/paired.zig"), .target = target, .optimize = optimize });
	const letters_mod = synth.module("tools/letters.zig", &.{});
	const lm_build = b.addExecutable(.{
		.name = "ocrz-lm-build",
		.root_module = synth.module("tools/lm_build.zig", &.{
			.{ .name = "text", .module = text_mod },
			.{ .name = "lm", .module = lm_tool_mod },
			.{ .name = "letters", .module = letters_mod },
		}),
	});
	tools_step.dependOn(&b.addInstallArtifact(lm_build, .{}).step);
	const overlap_mod = synth.module("tools/overlap.zig", &.{.{ .name = "letters", .module = letters_mod }});
	const overlap_cli = b.addExecutable(.{
		.name = "ocrz-overlap",
		.root_module = synth.module("tools/overlap_cli.zig", &.{.{ .name = "overlap", .module = overlap_mod }}),
	});
	tools_step.dependOn(&b.addInstallArtifact(overlap_cli, .{}).step);
	const error_classes_mod = synth.module("tools/error_classes.zig", &.{.{ .name = "letters", .module = letters_mod }});
	const error_classes_cli = b.addExecutable(.{
		.name = "ocrz-error-classes",
		.root_module = synth.module("tools/error_classes_cli.zig", &.{.{ .name = "error_classes", .module = error_classes_mod }}),
	});
	tools_step.dependOn(&b.addInstallArtifact(error_classes_cli, .{}).step);
	const layout_dump = b.addExecutable(.{ .name = "ocrz-layout", .root_module = synth.module("tools/layout_dump.zig", &.{}) });
	tools_step.dependOn(&b.addInstallArtifact(layout_dump, .{}).step);
	const quantize = b.addExecutable(.{ .name = "ocrz-quantize", .root_module = synth.module("tools/quantize.zig", &.{}) });
	tools_step.dependOn(&b.addInstallArtifact(quantize, .{}).step);
	b.step("test-error-classes", "Run the error-class breakdown tests").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = error_classes_mod })).step);
	// Quick loop for the evaluation-overlap gate alone (also covered by `test`).
	b.step("test-overlap", "Run the evaluation-overlap gate tests").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = overlap_mod })).step);
	const lm_eval = b.addExecutable(.{
		.name = "ocrz-lm-eval",
		.root_module = synth.module("tools/lm_eval.zig", &.{
			.{ .name = "text", .module = text_mod },
			.{ .name = "corpus_split", .module = split_mod },
			.{ .name = "lm", .module = lm_tool_mod },
			.{ .name = "wordfix", .module = wordfix_mod },
			.{ .name = "lattice", .module = lattice_mod },

			.{ .name = "paired", .module = paired_mod },
			.{ .name = "letters", .module = letters_mod },
		}),
	});
	tools_step.dependOn(&b.addInstallArtifact(lm_eval, .{}).step);
	const paired_cli = b.addExecutable(.{ .name = "ocrz-paired", .root_module = b.createModule(.{
		.root_source_file = b.path("tools/paired_cli.zig"),
		.target = target,
		.optimize = optimize,
		.imports = &.{.{ .name = "paired", .module = paired_mod }},
	}) });
	tools_step.dependOn(&b.addInstallArtifact(paired_cli, .{}).step);
	// Born-digital PDF pages as training truth (private track; tools/pdf-lines).
	const pdf_truth_mod = synth.module("tools/pdf_truth.zig", &.{});
	const pdf_lines = b.addExecutable(.{
		.name = "ocrz-pdf-lines",
		.root_module = synth.module("tools/pdf_lines.zig", &.{.{ .name = "pdf_truth", .module = pdf_truth_mod }}),
	});
	tools_step.dependOn(&b.addInstallArtifact(pdf_lines, .{}).step);
	const test_pdf = b.step("test-pdf", "Run the PDF line-truth tests");
	for ([_]*std.Build.Module{ pdf_truth_mod, pdf_lines.root_module }) |m| test_pdf.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = m })).step);

	// Optional CUDA training support: kernels in Zig compiled to PTX via LLVM IR
	// (alias fix, then llc). Needs llc on PATH and, to run, an NVIDIA driver.
	const gpu = b.option(bool, "gpu", "Build CUDA training support (needs llc; see docs/gpu.md)") orelse false;
	if (gpu) {
		const emit_ir = b.addSystemCommand(&.{ b.graph.zig_exe, "build-obj", "-target", "nvptx64-cuda", "-mcpu=sm_86", "-OReleaseFast", "-fno-emit-bin" });
		emit_ir.addFileArg(b.path("tools/gpu/kernels.zig"));
		const raw_ir = emit_ir.addPrefixedOutputFileArg("-femit-llvm-ir=", "kernels.ll");
		const fix_tool = b.addExecutable(.{ .name = "ocrz-fix-ptx-ir", .root_module = b.createModule(.{
			.root_source_file = b.path("tools/gpu/fix_ptx_ir_main.zig"),
			.target = b.graph.host,
			.optimize = .ReleaseSafe,
			.imports = &.{.{ .name = "ptx_ir", .module = b.createModule(.{ .root_source_file = b.path("tools/gpu/ptx_ir.zig"), .target = b.graph.host }) }},
		}) });
		const fix = b.addRunArtifact(fix_tool);
		fix.addFileArg(raw_ir);
		const fixed_ir = fix.addOutputFileArg("kernels.fixed.ll");
		const llc = b.addSystemCommand(&.{ "llc", "-march=nvptx64", "-mcpu=sm_86", "-O3" });
		llc.addFileArg(fixed_ir);
		llc.addArg("-o");
		const ptx = llc.addOutputFileArg("kernels.ptx");
		const cuda_mod = b.createModule(.{ .root_source_file = b.path("tools/gpu/cuda.zig"), .target = target, .optimize = optimize, .link_libc = true });
		const cuda_test_mod = b.createModule(.{ .root_source_file = b.path("tools/gpu/cuda_test.zig"), .target = target, .optimize = optimize, .link_libc = true });
		cuda_test_mod.addImport("ocrz", core_mod);
		cuda_test_mod.addImport("cuda", cuda_mod);
		cuda_test_mod.addAnonymousImport("kernels_ptx", .{ .root_source_file = ptx });
		const gpu_step = b.step("test-gpu", "Run GPU differential tests (needs -Dgpu and an NVIDIA GPU)");
		gpu_step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = cuda_test_mod })).step);
		const engine_mod = b.createModule(.{ .root_source_file = b.path("tools/gpu/engine.zig"), .target = target, .optimize = optimize, .link_libc = true });
		engine_mod.addImport("ocrz", core_mod);
		engine_mod.addImport("cuda", cuda_mod);
		engine_mod.addAnonymousImport("kernels_ptx", .{ .root_source_file = ptx });
		gpu_step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = engine_mod })).step);
		const device_mod = b.createModule(.{ .root_source_file = b.path("tools/gpu/device.zig"), .target = target, .optimize = optimize, .link_libc = true });
		device_mod.addImport("ocrz", core_mod);
		device_mod.addImport("cuda", cuda_mod);
		device_mod.addImport("engine", engine_mod);
		device_mod.addAnonymousImport("kernels_ptx", .{ .root_source_file = ptx });
		gpu_step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = device_mod })).step);
		train.root_module.addImport("gpu_device", device_mod);
	} else {
		const no_device_mod = b.createModule(.{ .root_source_file = b.path("tools/gpu/no_device.zig") });
		no_device_mod.addImport("ocrz", core_mod);
		train.root_module.addImport("gpu_device", no_device_mod);
	}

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
	const ptx_ir_mod = b.createModule(.{ .root_source_file = b.path("tools/gpu/ptx_ir.zig"), .target = target, .optimize = optimize });
	test_step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = ptx_ir_mod })).step);
	const overrides_mod = b.createModule(.{ .root_source_file = b.path("tools/overrides.zig"), .target = target, .optimize = optimize });
	const prior_mod = b.createModule(.{ .root_source_file = b.path("tools/prior.zig"), .target = target, .optimize = optimize });
	const lm_mod = b.createModule(.{ .root_source_file = b.path("tools/lm.zig"), .target = target, .optimize = optimize, .imports = &.{.{ .name = "ocrz", .module = core_mod }} });
	test_step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = lm_mod })).step);
	test_step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = prior_mod })).step);
	test_step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = overrides_mod })).step);
	// Quick loop for the page composer alone (also covered by `test`).
	const test_page = b.step("test-page", "Run the synthetic page composer tests");
	for ([_]*std.Build.Module{ page_mod, page_damage_mod, synth_pages.root_module, page_eval.root_module }) |m| test_page.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = m })).step);
	for ([_]*std.Build.Module{ render_mod, small_caps_lines_mod, degrade_mod, marks_mod, policy_mod, page_mod, page_damage_mod, synth_pages.root_module, synth_small_caps.root_module, page_eval.root_module, text_mod, sample_mod, split_mod, train.root_module, lm_eval.root_module, wordfix_mod, lattice_mod, lm_file_mod, paired_mod, font_info_mod, font_inventory.root_module, letters_mod, lm_build.root_module, overlap_mod, pdf_truth_mod, pdf_lines.root_module, error_classes_mod }) |m| {
		test_step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = m })).step);
	}
}

/// Builds training-side modules that share one core module and the test font.
const Synth = struct {
	b: *std.Build,
	target: std.Build.ResolvedTarget,
	optimize: std.builtin.OptimizeMode,
	core: *std.Build.Module,
	test_font: []const u8,
	/// Directory of the Liberation fixtures (Regular, Bold, Italic, BoldItalic faces).
	test_font_dir: []const u8,

	fn module(self: Synth, path: []const u8, extra: []const std.Build.Module.Import) *std.Build.Module {
		const m = self.b.createModule(.{
			.root_source_file = self.b.path(path),
			.target = self.target,
			.optimize = self.optimize,
		});
		m.addImport("ocrz", self.core);
		for (extra) |imp| m.addImport(imp.name, imp.module);
		m.addAnonymousImport("test_font_serif", .{ .root_source_file = .{ .cwd_relative = self.test_font } });
		inline for (.{ .{ "test_font_serif_bold", "LiberationSerif-Bold.ttf" }, .{ "test_font_serif_italic", "LiberationSerif-Italic.ttf" }, .{ "test_font_serif_bold_italic", "LiberationSerif-BoldItalic.ttf" }, .{ "test_font_mono", "LiberationMono-Regular.ttf" } }) |fixture| {
			m.addAnonymousImport(fixture[0], .{ .root_source_file = .{ .cwd_relative = self.b.pathJoin(&.{ self.test_font_dir, fixture[1] }) } });
		}
		return m;
	}
};
