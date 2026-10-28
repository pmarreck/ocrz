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

## Runs

The first three runs (ledger lines 1-3) left out spn: its Latin-1 truths
failed to score (fixed in c4bca61). Complete runs, 1,204 pages, ISRI scoring:

| Run | doe2 | legal | rep | spn | all |
|---|---|---|---|---|---|
| Tesseract best, eng, psm 6 | 1.037% | 0.498% | 2.575% | 2.784% | 1.767% |
| ocrz f29d420 (before the 2026-10-24 layout tuning) | 3.984% | 2.419% | 8.196% | 1.408% | 4.927% |
| ocrz df16fb2 (after it) | 4.100% | 2.457% | 8.351% | 1.158% | 4.994% |
| ocrz e717aa2 (gap pruning) | 3.781% | 2.346% | 7.990% | 1.109% | 4.729% |

All with ft-expanded and the public LM. The layout tuning did not carry over
(+0.066, 95% CI -0.087 to 0.219, p 0.41); gap pruning did (-0.265, CI -0.323
to -0.212, p 0.0001). ocrz trails Tesseract by 3.2 points here (CI 2.7 to
3.8), against 1.8 on the tuning UNLV sets; Tesseract read spn with English
only, so its spn figure is not a fair comparison.
