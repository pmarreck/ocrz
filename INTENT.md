# ocrz intent

## Mandate

The project owner (BDFN, Benevolent Dictator For Now) directed, verbatim:
"start a new OCR project to beat Tesseract, in Zig… call it… ocrz".

BDFN later added (2026-10-20) that ocrz should train its own recognition
model, aiming past Tesseract toward existing OCR models generally, and that
the project is public: "We are going to strut just what the two of us are
capable of."

## Users

- docscan, which extracts text from PDFs and currently gets nothing from
  image-only scanned pages. Its integration work lives in docscan.
- incitez, a sibling project expected to be an early consumer.
- Anyone who wants a small, fast OCR engine with a C ABI or a WebAssembly
  module.

## Desired outcomes

- An OCR engine whose recognition model ocrz trains itself, with inference in
  pure Zig.
- Accuracy (character and word error rate) at or better than Tesseract on the
  agreed corpora, then wins on speed, binary size and memory.
- A WebAssembly build as a first-class target, alongside native builds for the
  five fleet platforms.

## Scope

- Printed English document scans first (docscan's legal pages), then broader
  material: other Latin-script languages, other scripts, degraded and
  photographed documents, and handwriting. Order after printed English is
  not yet set.

## Constraints

- Architecture: pure Zig core with no I/O, a C ABI as the public API, a C CLI
  that dogfoods it, and a WebAssembly module.
- Training data, fonts and evaluation sets must have licenses that permit
  training and redistributing the resulting model weights in a public repo.
- No spending money or downloading large datasets with unclear licenses
  without asking.

## How success is verified

- A differential harness runs ocrz and a pinned Tesseract configuration
  (initially Tesseract 5.5.3, LSTM engine, `eng_best` traineddata) on fixed
  evaluation corpora whose ground truth the engine's author did not write.
- Corpus-level error rates aggregate edit counts, sum(edits) / sum(reference
  length), as computed by `src/metrics.zig`.
- Close calls in ground truth go to BDFN as the final human judge.
- Evaluation pages never appear in training data.

## Open questions

1. Which existing OCR systems beyond Tesseract the "beat" claim covers, and on
   which axes (accuracy alone, or accuracy for a given model size and CPU
   time).
2. Training stack: training in Zig sharing the inference code, or another
   framework.
3. Compute budget: local GPUs only, or paid cloud GPU time.

## Related documents

- [PLAN.md](PLAN.md): execution and progress.
