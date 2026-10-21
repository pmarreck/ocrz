# PLAN

- [x] Settle core INTENT.md questions with BDFN: own model, broad corpus, public repo, WASM (2026-10-20 21:55 EDT)
- [x] Resolve remaining intent questions: all-Zig training, local GPU, MIT, beat-all claim (2026-10-20 22:10 EDT)
- [ ] Send orchestrator a receipt with the settled intent
- [ ] Mark the three walking-brief questions answered (answered in chat 2026-10-20)
- [x] Public GitHub repo pmarreck/ocrz, default branch yolo (2026-10-20 21:58 EDT)

- [x] Zero-import wasm32 module with Node contract test and Nix check (2026-10-20 22:27 EDT)
- [x] Scaffold Zig project: core, C FFI, C CLI, flake.nix, ./build, ./test (2026-10-20 16:05 EDT)
- [x] CER/WER metrics in core and C ABI, oracle-checked exhaustively on small domain (2026-10-20 16:05 EDT)
- [x] CLI `score` subcommand (reference/hypothesis files, `-`/@stdin, JSON output) (2026-10-20 22:45 EDT)
- [ ] Grayscale image input in core (PGM/PNM decode from bytes) with fuzz target
- [ ] Survey license-clean training sources (fonts, text) and evaluation sets with ground truth
- [ ] Inventory private scanned PDFs (NAS "Textfiles & PDF", Mac ~/Documents/Books, ~/Documents on reachable hosts): full-page image + text overlay = OCR by another engine; evaluation only, never committed or trained on
- [ ] Strip-and-re-OCR comparison on inventoried scans (existing text layer as a weak second opinion)
- [ ] Page dewarping (book-spine curvature) as an OCR preprocessing step; saving corrected page images is out of scope
- [ ] Synthetic text-line renderer with scan-degradation augmentation (stains, water damage, skew, browning)
- [ ] Non-text region detection (halftones, photos, line art) so imagery is never read as text
- [ ] Page layout analysis: columns, lines, reading order
- [ ] Zig tensor/autograd core with SIMD; CUDA path for the 3080 Ti
- [ ] Differential harness: ocrz vs pinned Tesseract 5.5.3, CER/WER and timing
- [ ] Ground-truth review page for BDFN to judge close calls
- [ ] Tell BDFN "NEED MOAR DATA" when attic scans would help the verification set
- [ ] Email BDFN progress at milestones with examples of nasty synthetic training data
- [ ] First recognition vertical slice: printed English text lines
- [ ] Notify docscan when a stable recognition C FFI exists
- [ ] Rename project to "orcz" (Optical Recognition of Characters in Zig): repo, binaries, C prefix, WASM, notify docscan and orchestrator (BDFN idea, deferred)
