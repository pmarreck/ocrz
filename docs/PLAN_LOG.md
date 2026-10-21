# PLAN log

Completed PLAN.md items retired by plan-retire, oldest retirement first.

## Retired 2026-10-21

- [x] [PLAN] Settle INTENT.md with BDFN: own model, broad corpus, public MIT repo, WASM, all-Zig training on local hardware (2026-10-20 22:10 EDT)
- [x] [PLAN] Receipt to orchestrator; walking-brief questions reported answered in chat (2026-10-20 22:00 EDT)
- [x] [PLAN] Public GitHub repo pmarreck/ocrz with Mechatron Prime CI (package, ReleaseSafe tests, WASM) (2026-10-20 22:28 EDT)
- [x] [PLAN] Scaffold: Zig core, C ABI, C CLI, flake.nix, ./build, ./test, ./fuzz, private-data gate (2026-10-20 22:40 EDT)
- [x] [PLAN] CER/WER metrics, `ocrz score`, PNM decode, corpus license survey (2026-10-20 22:33 EDT)
- [x] [PLAN] Synthetic line renderer, scan degradations, ordered policy with ink-margin caps (2026-10-20 22:47 EDT)
- [x] [PLAN] NN core: packed SIMD GEMM, CTC, conv/pool/ReLU/linear layers, model, Adam, weights format (2026-10-20 23:10 EDT)
- [x] [PLAN] Trainer: data-parallel CTC, 600 lines/s on 64 cores; run1 started (2026-10-20 23:21 EDT)
- [x] [PLAN] Inference: readLine in core, C ABI model load/read_line, `ocrz read-line` (2026-10-20 23:30 EDT)
- [x] [PLAN] Tesseract harness on held-out synthetic lines; step 500: ocrz 23.9% CER vs Tesseract best 19.7% (2026-10-20 23:45 EDT)
- [x] [PLAN] Private scan inventory: 342 OCR-layered scans of 2,501 PDFs, in corpus/private/ (2026-10-20 23:05 EDT)
- [x] [PLAN] WASM exports model load, read_line, read_page; differential test vs native (2026-10-21 00:10 EDT)
- [x] [PLAN] Architecture v2 (one CTC frame per 2 columns, same parameter shapes) implemented, --architecture 2 (2026-10-21 01:00 EDT)
- [x] [PLAN] Inference framing with paper-colored margins: BnL 150 lines 66.9% -> 22.9% CER (2026-10-21 00:30 EDT)
- [x] [PLAN] Layout v1: Otsu + recursive XY-cut, read_page in core/C ABI/WASM/CLI (2026-10-21 00:45 EDT)
- [x] [PLAN] Training: four-sided tight crops, inference-identical framing, ASCII-weighted symbol soup; run2 at SCHED_IDLE (2026-10-21 01:08 EDT)
- [x] [PLAN] Real-scan eval: BnL antiqua 1,015 lines; Tesseract best 7.27% / default 8.67% / ocrz run1 17.91% CER (2026-10-21 01:15 EDT)
- [x] [PLAN] Email BDFN #2: BnL real-scan results (ocrz 17.9% vs Tesseract best 7.3% CER), Mac disk nearly full (2026-10-21 01:29 EDT)
- [x] [PLAN] GPU spike: Zig kernel -> PTX -> CUDA driver API runs correctly on the 3080 Ti; docs/gpu.md (2026-10-21 01:15 EDT)
- [x] [PLAN] CTC on rescaled probabilities: 5.5 -> 2.4 ms per 300-frame line (done 2026-10-21 02:12 EDT, 0590dab)
- [x] [PLAN] GPU training: `ocrz-train --device gpu`, packed micro-batches, split-K weight gradients, pipelined rendering; ~1,300 lines/s at 16 threads vs ~600 CPU at 64 (done 2026-10-21 02:17 EDT, 18e6bef)
- [x] [PLAN] CTC on the GPU: 2,300 lines/s with 16 render threads (done 2026-10-21 02:24 EDT, 74480d8)
- [x] [PLAN] Layout: deskew (private page 16.3% -> 14.4% CER) and Sauvola binarization (done 2026-10-21 02:33 EDT, d19ae18)
- [x] [PLAN] Simulate 1-bit (bilevel) scans in training; `--set` sample-option overrides for ablations (done 2026-10-21 02:42 EDT, 7b0c115)
- [x] [PLAN] Non-text bands (halftones, photos, solid blocks) are not read as text (done 2026-10-21 02:49 EDT, 43ba3ab)
- [x] [PLAN] Notified docscan that ocrz_read_page exists, with accuracy caveats (done 2026-10-21 03:08 EDT)
- [x] [PLAN] Layout: headings spanning columns, including ones set close above them; speed measured fine (219 ms per 9-Mpixel page) (done 2026-10-21 03:10 EDT)
- [x] [PLAN] Label-prior correction tool; first model 15.6% -> 12.3% test CER (done 2026-10-21 03:30 EDT, c3cb524) (context: docs/plan_context/real-scan-accuracy.md)
