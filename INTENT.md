# ocrz intent (PROVISIONAL)

Status: provisional. Only the mandate below is owner-stated. Everything under
"Open questions" is unresolved and must not be treated as accepted scope.

## Mandate

The project owner (BDFN, Benevolent Dictator For Now) directed, verbatim:
"start a new OCR project to beat Tesseract, in Zig… call it… ocrz".

## Known facts

- ocrz is an optical character recognition engine written in Zig.
- It follows the fleet architecture: a pure Zig core with no I/O, a C FFI as
  the public API, and a C CLI that dogfoods that FFI.
- Its first consumer is docscan, which extracts text from PDFs and currently
  yields no text for image-only scanned pages. docscan's near-term corpus is
  printed legal scans. docscan's integration work lives in docscan, not here.
- The reference baseline available locally is Tesseract 5.5.3.

## Success evidence (intended shape)

Claims of beating Tesseract must come from a differential harness run on a
fixed corpus whose ground truth the engine's author did not write, comparing
ocrz and a pinned Tesseract configuration on the agreed axes.

## Open questions

1. Which axes define "beat": character/word error rate, throughput, binary
   size, memory, startup time, a WebAssembly build? Which one wins on conflict?
2. Which corpus: printed English legal scans first, general documents, or
   more (handwriting, other scripts, photos of documents)?
3. Which Tesseract baseline: version, engine mode, `eng` vs `eng_best`
   traineddata, page segmentation mode, preprocessing?
4. Recognition approach: classical (no learned model), a model trained by this
   project (requires licensed training data and compute), or reuse of existing
   permissively licensed weights.
5. Is a WebAssembly target required (docscan's browser path would need a
   separate module)?
6. GitHub repository: whether to create one, and its visibility.

## Related documents

- [PLAN.md](PLAN.md): execution and progress.
