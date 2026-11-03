# Page-level speed against Tesseract

Earlier per-line figures (76 ms vs 128 ms a line) timed one process per short
line, so they mixed process startup and model loading with reading. These
measure whole pages, startup alone, and a warm process.

## Method (2026-10-27, commit a893780)

- Pages: 10 BHL pages, 10 NOD pages and 10 UNLV doe3 zones, taken at even
  steps from the sorted file lists (tuning-set pages; speed, not accuracy).
- ocrz: ft-expanded with the public LM, ReleaseFast builds made for the run
  into their own prefix (`zig build [tools] -Doptimize=ReleaseFast --prefix`).
  Tesseract 5.5.3, tessdata-best: BHL eng+fra+deu, NOD eng, UNLV psm 6 eng,
  as in the accuracy evaluations.
- Pinned with taskset to CPU 64 (1 core, ocrz --threads 1, OMP_THREAD_LIMIT=1)
  or CPUs 64-75 (12 cores); AMD Threadripper 3990X. The machine was shared
  (load average 18-46 from other projects), so results are medians of
  repeated runs.
- Startup: hyperfine, one process reading a 64x32 blank image, 20 runs.
  Cold: one process per page, hyperfine, 3 runs a page, median over pages of
  each page's median. Warm: ocrz-bench-pages (model and LM loaded once, each
  page read 3 times, first repeat dropped, in-process monotonic clock);
  Tesseract in list mode, (all 10 pages - first page alone) / 9.

## Results (milliseconds, wall)

| | BHL page | NOD page | UNLV zone |
|---|---|---|---|
| 1 core, cold: ocrz / Tesseract | 1,339 / 4,857 | 956 / 2,021 | 113 / 264 |
| 1 core, warm: ocrz / Tesseract | 1,230 / 4,226 | 849 / 1,898 | 54 / 540 |
| 12 cores, cold: ocrz / Tesseract | 537 / 3,607 | 323 / 1,392 | 140 / 205 |
| 12 cores, warm: ocrz / Tesseract | 402 / 2,930 | 221 / 1,444 | 68 / 377 |

Startup to ready: ocrz 60 ms (49 ms of it loading the model and LM, in
process), Tesseract 130 ms (eng) and 259 ms (eng+fra+deu). Peak resident
memory at startup: ocrz 34 MB, Tesseract 54 MB and 75 MB.

On whole pages ocrz is 2.1 to 3.6 times faster single-threaded and 4 to 7
times faster on 12 cores; its 12-core runs use about 1.1 times the CPU of one
core. Startup is a small share of a page.

## Caveats

- The ft-expanded model; the 1.5x model (full-a13) is about 1.5 times slower
  per line.
- Tesseract's warm UNLV figure is a slope over zones of very different sizes
  and is not comparable with the per-zone cold medians.
- An earlier run timed `./test`'s ReleaseSafe `ocrz` from the shared
  `zig-out/bin` (cold about 1.5 times slower); those numbers are discarded.
- ocrz is less accurate than Tesseract on the UNLV holdout (4.73% vs 1.77%),
  so these are speeds at different accuracies.

## Recognizer kernel (2026-11-03)

A profile of one 32 px model reading a historical page (perf, one thread)
put about two thirds of the time in the network: the GEMM micro-kernel,
then packing, the tile write-back and im2col. The micro-kernel issued a
separate multiply and add (Zig does not contract them), packing and
write-back went one element at a time, and im2col tested bounds per
element. Now: @mulAdd where the target has hardware FMA (x86 with FMA,
aarch64; not wasm), contiguous row copies when packing an untransposed B,
one vector update per full tile row, and im2col as shifted row copies with
zero fill. Five historical tuning pages, full-a13r with the LM, one thread,
three alternating rounds on a loaded machine: 7.5-7.7 s of CPU before,
5.9-6.1 s after (-21%). The text is identical on all four tuning sets.
What remains is mostly the micro-kernel itself, already a 6 x 16 AVX2
register tile; more needs int8 arithmetic.
