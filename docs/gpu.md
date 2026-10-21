# GPU kernels from Zig (feasibility notes)

Training currently runs on the CPU. This note records how ocrz can run Zig code
on an NVIDIA GPU without CUDA C, verified on 2026-10-21 with Zig 0.16.0, LLVM 21
`llc` and an RTX 3080 Ti (compute capability 8.6, driver 595.104.02).

## Pipeline

1. Write the kernel in Zig with `callconv(.kernel)`, `addrspace(.global)`
   pointers and the `@workGroupId`, `@workGroupSize`, `@workItemId` builtins.
2. Emit LLVM IR: `zig build-obj -target nvptx64-cuda -mcpu=sm_86 -OReleaseFast
   kernel.zig -femit-llvm-ir=kernel.ll -fno-emit-bin`.
3. Zig 0.16 emits each exported kernel as a private function plus a public
   alias, and the NVPTX backend rejects that ("NVPTX aliasee must be a
   non-kernel function definition"); direct PTX emission fails the same way.
   Rewrite the IR so the kernel itself carries the public name: delete the
   `@name = alias ...` line and rename `define private ptx_kernel void
   @kernel.name` to `define ptx_kernel void @name`.
4. Compile to PTX: `llc -march=nvptx64 -mcpu=sm_86 -O3 fixed.ll -o kernel.ptx`.
5. From a Zig host linked against the driver's `libcuda`, load the PTX with
   `cuModuleLoadData`, fetch the entry with `cuModuleGetFunction` and run it
   with `cuLaunchKernel`.

A one-line `add_one` kernel over 2^20 floats produced correct results through
this pipeline.

## Training on the GPU

Build the training tools with `zig build tools -Dgpu=true` (needs `llc` from
the dev shell), then pass `--device gpu` to `ocrz-train`. `zig build test-gpu
-Dgpu=true` runs the differential tests; `./test` runs them when `nvidia-smi`
works.

- `tools/gpu/kernels.zig`: SGEMM (64x64 tiles, 4x4 per thread, optional
  split-K over grid z), im2col/col2im, bias, ReLU, column masking, max
  pooling, channel sums, transposes and CTC. NVPTX has no libm, so `exp` and
  `log` use the hardware `ex2.approx`/`lg2.approx` instructions.
- `tools/gpu/engine.zig`: one forward and backward pass over a packed batch.
  Lines sit side by side in one wide 32-pixel image with 16-column zero
  separators that are re-masked after every convolution, so each line sees
  exactly the zero padding it would see alone. Activations stay on the device;
  only the parameters, gradients, inputs and per-sample losses cross PCIe.
- `tools/gpu/device.zig`: pads lines to the network's width factor and splits a
  batch into micro-batches of at most `--gpu-columns` columns.
- `ocrz-train` renders the next batch on CPU threads while the GPU trains the
  current one; Adam stays on the CPU.

Every kernel and the whole engine are tested against the CPU implementation in
`src/`; mutation checks (disabling the separator mask, the gradient reset or
the CTC repeat rule) make those tests fail.

Measured on an RTX 3080 Ti with 16 render threads, architecture 2, batch 400:
about 2,300 lines/s, against about 600 lines/s for the CPU trainer on 64
threads.
