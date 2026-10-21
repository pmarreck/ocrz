# PLAN

- [x] Settle core INTENT.md questions with BDFN: own model, broad corpus, public repo, WASM (2026-10-20 21:55 EDT)
- [ ] Resolve remaining intent questions: training stack, compute budget, scope of "beat"
- [ ] Send orchestrator a receipt with the settled intent
- [ ] Mark the three walking-brief questions answered (answered in chat 2026-10-20)
- [ ] Create public GitHub repo pmarreck/ocrz and push yolo
- [ ] Add Mechatron Prime CI and badge
- [ ] Add wasm32 build target and a WASM check in ./test
- [x] Scaffold Zig project: core, C FFI, C CLI, flake.nix, ./build, ./test (2026-10-20 16:05 EDT)
- [x] CER/WER metrics in core and C ABI, oracle-checked exhaustively on small domain (2026-10-20 16:05 EDT)
- [ ] CLI `score` subcommand (reference/hypothesis files, `-`/@stdin, JSON output)
- [ ] Grayscale image input in core (PGM/PNM decode from bytes) with fuzz target
- [ ] Survey license-clean training sources (fonts, text) and evaluation sets with ground truth
- [ ] Synthetic text-line renderer with scan-degradation augmentation
- [ ] Differential harness: ocrz vs pinned Tesseract 5.5.3, CER/WER and timing
- [ ] Ground-truth review page for BDFN to judge close calls
- [ ] First recognition vertical slice: printed English text lines
- [ ] Notify docscan when a stable recognition C FFI exists
