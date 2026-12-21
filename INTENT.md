# ocrz intent

## Mandate

The project owner (SCS, Senior Construct Swarmlord) directed, verbatim:
"start a new OCR project to beat Tesseract, in Zig… call it… ocrz".

SCS later added (2026-10-20) that ocrz should train its own recognition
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
- (SCS, 2026-10-21) Match or exceed humans at reading muddled text (smudged,
  broken, faded or blurred print) while remaining fast, and keep driving the
  error rate toward 0%. A machine can know every word that fits a smudge,
  where a given reader may not. Reliability's utility is nonlinear: near 0%
  error, every statistically significant reduction is valuable.

## Scope

- Printed English document scans first (docscan's legal pages), then broader
  material: other Latin-script languages, other scripts, degraded and
  photographed documents, and handwriting. Order after printed English is
  not yet set.

## Constraints

- Architecture: pure Zig core with no I/O, a C ABI as the public API, a C CLI
  that dogfoods it, and a WebAssembly module.
- Training data, fonts and evaluation sets must have licenses that permit
  training and commercial use of the resulting model weights (no
  non-commercial or no-training terms).
- No spending money or downloading large datasets with unclear licenses
  without asking.

## How success is verified

- A differential harness runs ocrz and a pinned Tesseract configuration
  (initially Tesseract 5.5.3, LSTM engine, `eng_best` traineddata) on fixed
  evaluation corpora whose ground truth the engine's author did not write.
- Corpus-level error rates aggregate edit counts, sum(edits) / sum(reference
  length), as computed by `src/metrics.zig`.
- Close calls in ground truth go to SCS as the final human judge.
- Every accuracy change is reported with its cost in time, memory or size
  ("this adds X points of accuracy at Y% more time"), and small differences
  with a paired significance test or an independent confirmation set.
- The human baseline for muddled text is measured, not assumed: SCS
  transcribes a fixed set of badly degraded real lines blind, and ocrz is
  compared with that human error rate.
- Evaluation pages never appear in training data.
- Text layers already present in scanned PDFs come from other OCR engines,
  so they are not ground truth. They locate disagreements. A disagreement is
  settled in favor of the reading that forms valid words in the language
  (SCS: "it will produce words that are actual English, from the same
  scan"). Cases a lexicon cannot settle, such as proper nouns, two valid but
  different words, or real-word errors like "modern" read as "modem", go to
  SCS.
- Private scans never enter the repository; a `./test` gate rejects tracked
  files under `corpus/private/` and unlisted image or PDF files.

## Decisions (SCS, 2026-10-20)

- Claim: ocrz aims to be "the best small CPU/WASM engine in existence",
  measured as accuracy for a given model size and CPU time. Beating
  Tesseract on raw accuracy is the first gate; going further is welcome.
- Training stack: all Zig, using SIMD on CPU and the local GPU (RTX 3080 Ti).
  Local hardware only, no paid compute. Long CPU-saturating runs are capped
  at 100 of 128 threads and announced to the machine's admin and
  orchestration agents first. They run at idle CPU priority
  (`chrt --idle 0 nice -n 19`), so other projects' builds and CI keep
  their normal speed.
- Publication decision (2026-12-20). Make the repository public, permit
  noncommercial use, forks and pull requests, and reserve commercial use
  under LICENSE. Earlier MIT grants stand. Use full-a13r with the public
  language model in the browser and credit GT4HistOCR. The model development
  hold remains in effect.
- Every training source is logged in docs/training_sources.md (license,
  duties, which models used it) before it is used. Public-domain, CC0, CC-BY
  and OFL/Apache fonts are acceptable; share-alike (CC BY-SA), non-commercial
  or no-training terms need SCS's approval first.
- Fonts (SCS, 2026-10-21): every font available on the development machines
  may be used for training, including operating-system and commercial fonts,
  with per-file provenance (source, family, the font's own copyright and
  license fields, file hash) and a per-model record of which fonts it saw.
  When a font's terms do not clearly address training, it is used. A font
  whose license text explicitly forbids training or machine learning is
  excluded and its exclusion logged. Font files are never committed.
- Synthetic ground truth (SCS, 2026-10-21): rendered text with exact labels,
  degraded the way real documents are, is the main source of exact training
  truth. Because synthetic gains have failed to carry over to real scans
  before (training-time framing), every synthetic change is accepted only on
  real held-out lines and pages, with the paired significance test.
- Augmentation must model real-world paper damage: coffee stains, water
  damage and smearing, text that is not perfectly level or vertical,
  browning and yellowing of old books and newspapers.
- Non-text imagery (newspaper halftones, photos, line art) must be detected
  and not recognized as text.
- Keep evidence (SCS, 2026-10-21): to the extent it makes sense, no layer
  discards information a later layer or a later investigation could use.
  Output keeps what was printed (quotation-mark styles, line geometry,
  hyphens); normalized forms are added views, never replacements. Where
  evidence is trimmed for size, a compact summary remains and the full
  record can be regenerated deterministically in debug mode.

- Private training track (SCS, 2026-10-21): SCS's own book, document and
  photo collections may be used for training, but only in a separate,
  local-only track. Their files, extracted text, page images and the models
  trained on them never enter the repository and are never shipped; locations
  are kept in the untracked docs/private/ notes. Shippable models (candidates
  for embedding in sibling document-scanning projects) are trained from the
  public track alone, and each model records which track it belongs to.
  Private material is checked for overlap with every evaluation set before
  use, so no evaluation result is flattered by it.

## Related documents

- [PLAN.md](PLAN.md): execution and progress.
