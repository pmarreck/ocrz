# Sealed holdout

Every layout rule, decoding setting and scoring convention so far was found on
the tuning sets (UNLV bus/doe3/mag/news, BHL, NOD, BnL, Tapuscorpus): a worst
page was inspected, a rule written for it, and the rule kept when the same set
scored better. Numbers on those sets are tuning-set numbers and overstate how
ocrz does on pages nobody looked at. The holdout measures that.

## What is held out

UNLV-ISRI 3B collections never used before 2026-10-27, from the same source as
the tuning UNLV sets (docs/training_sources.md): legal (300 pages), rep (300),
spn (144, Spanish) and doe2 (460), 1,204 pages in 4,422 zones, in
`corpus/cache/holdout/unlv/` (gitignored). They are modern print and
typewriting only; a historical-print holdout (books like BHL) is still needed.

## Rules

- Score only with `tools/holdout-score`, which prints collection totals and
  keeps per-page results in `corpus/cache/holdout/runs/` for paired
  comparisons. Do not open zone images, readings or per-page results, and do
  not rank holdout pages.
- Choose rules, settings and models on the tuning sets. Run the holdout to
  confirm a finished change, not to choose between variants. If a holdout
  result does decide a choice, say so where the result is reported: that
  part of the holdout is then spent for that decision.
- Every run is in `corpus/cache/holdout/ledger.tsv`; report how many runs a
  comparison is based on.
- Compare ocrz with Tesseract on the holdout before quoting a "beats
  Tesseract" figure from the tuning sets.
