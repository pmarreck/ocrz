# PLAN

- [ ] Settle INTENT.md open questions with BDFN (queued as walking decisions: approach, corpus, repo/WASM)
- [ ] Send orchestrator a receipt once INTENT.md is accepted
- [x] Scaffold Zig project: core, C FFI, C CLI, flake.nix, ./build, ./test (2026-10-20 16:05 EDT)
- [x] CER/WER metrics in core and C ABI, oracle-checked exhaustively on small domain (2026-10-20 16:05 EDT)
- [ ] CLI `score` subcommand (reference/hypothesis files, `-`/@stdin, JSON output)
- [ ] Grayscale image input in core (PGM/PNM decode from bytes) with fuzz target
- [ ] Assemble a license-clean evaluation corpus with independent ground truth
- [ ] Differential harness: ocrz vs pinned Tesseract 5.5.3, CER/WER and timing
- [ ] Add Mechatron Prime CI once a GitHub repo exists (owner decision)
- [ ] First recognition vertical slice (scope set by accepted intent)
- [ ] Notify docscan when a stable recognition C FFI exists
