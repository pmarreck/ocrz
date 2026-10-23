# Experiment program (2026-10-23)

BDFN's direction: every statistically significant fraction of a percent now
counts, so ideas are screened as cheap matched experiments, the promising ones
combined, and the combination confirmed in a full retrain with two seeds.

## Method

- **Screen:** a 2,000-step fine-tune from ft-expanded (steps 18,500 to 20,500;
  batch 800, lr 0.001, warmup 200, polarity 0.5, real_fraction 0.1 with BnL
  antiqua training lines, the 45 Gutenberg books, `training-fonts` plus
  selection-v1 with category weights). One option changes per experiment.
  The control is the same run with nothing changed (ftsc-control, seed 31).
- **Score:** BnL antiqua validation lines (1,015 lines, 41,642 characters,
  read-line with the public LM) and NOD old-book pages (322 pages, 488,162
  characters, read-page), paired per item with `ocrz-paired`.
- **Run-to-run noise:** the control repeated with seed 32 differs from seed
  31 by +0.074 points on BnL and +0.030 on NOD. A paired p-value covers the
  test lines, not the training seed, so a single-seed difference under about
  0.1 point on BnL is not evidence. Winners get a second seed.
- **Hardware:** one RTX 3080 Ti trains at about 2,500 lines/s (99% busy,
  3.7 GB of 12 GB); a second job on it would only split it. The CPU trainer
  reaches about 550 lines/s and does not scale past 48 threads. Builds and
  training share the machine's two build-budget slots with other projects.

## New held-out sets

| Set | Content | License | ft-expanded | Tesseract 5.5.3 best |
|---|---|---|---|---|
| UNLV-ISRI 3B (bus, doe3, mag, news) | 1,385 English pages, 1990s: business letters, typewritten DOE reports, magazines, newspapers; 5,894 zones read as crops | Apache 2.0 (Google Code archive) | 8.054% | 2.362% |
| NOD old books, 8 noise variants | the same 322 pages with blur, weak ink, salt-and-pepper, watermarks, scribbles, ink stains | CC-BY-4.0 | see below | see below |

UNLV is scored zone by zone, as Tesseract's own UNLV tests read it: each
zone of the `.uzn` file is cropped and read by both engines (Tesseract
`--psm 6`), the readings are joined in zone order and the page is scored
against its truth after `tools/normalize-page-text`. Both engines took 142 s
for all zones at 64 parallel processes.

UNLV by set (ft-expanded vs Tesseract best): bus 12.93% vs 1.04%, doe3 11.04%
vs 3.12%, mag 3.45% vs 1.92%, news 2.05% vs 1.54%. Two layout faults explain
most of the business-letter gap:

- A letterhead printed on a dot screen (tint) was read as lines of text: one
  page, 8505_001, produced 17,481 edits on 1,682 characters, 42% of all bus
  errors.
- Typewritten (fixed-pitch) lines were split apart: double spaces that line
  up on two lines passed as a column gutter, so line pairs were read as two
  columns, and single lines were cut at double spaces into separate lines.

NOD noise variants (CER, ft-expanded vs Tesseract best):

| Variant | ft-expanded | Tesseract |
|---|---|---|
| 09 bilevel blur | 53.93% | 51.65% |
| 10 bilevel weak ink | 2.20% | 1.63% |
| 11 bilevel salt-and-pepper | 100.40% | 26.74% |
| 04 color weak ink | 5.44% | 5.84% |
| 08 color ink stains | 14.46% | 17.54% |
| 06 color watermark | 2.22% | 18.38% |
| 07 color scribbles | 6.27% | 21.08% |
| 03 color blur | 46.32% | 22.86% |

## Screening results

| Experiment | BnL val | NOD | vs control (BnL, NOD) |
|---|---|---|---|
| control, seed 31 (ftsc-control) | 2.044% | 1.404% | |
| control, seed 32 | 2.118% | 1.434% | +0.074, +0.030 (seed noise) |
| real_fraction 0.3 | 1.972% | 1.379% | -0.072 (p 0.017), -0.025 (p 0.53) |
| real_fraction 0.5 | 1.921% | 1.408% | -0.123, +0.004 |
| heavier damage (ink spread/erosion 0.3, low-res 0.5, bilevel 0.35, blur 0.85) | 2.080% | 1.431% | +0.036, +0.027 |

BnL validation shares its source with the real training lines, so a
real_fraction gain on BnL is partly in-domain; NOD is the independent check.

## Layout: dot screens and fixed-pitch text (2026-10-23)

Two layout changes, both found on UNLV and covered by new tests in
src/layout.zig:

- `removeScreens` erases specks (components of at most 6 pixels within 3 x 3)
  when ten or more lie within a 36-pixel window: dot screens behind
  letterheads, and salt-and-pepper noise. It is size-free and runs before the
  line height is measured.
- A gutter flanked by text over only two lines must now be wide (three line
  heights) and not a table's, unless one side is a rule or bar; a single line
  is cut only at gaps of two line heights. Fixed-pitch double spaces line up
  on two lines often, which had split typewritten lines into false columns
  and lines into pieces.

Same model (ft-expanded), old vs new layout:

| Set | Before | After | Paired |
|---|---|---|---|
| UNLV all | 8.054% | 6.477% | -1.577 points (95% CI -2.600 to -1.004), p 0.0001 |
| UNLV bus | 12.931% | 5.819% | |
| UNLV doe3 | 11.037% | 9.602% | |
| UNLV mag | 3.453% | 3.201% | |
| UNLV news | 2.051% | 1.868% | |
| NOD (clean color) | 1.388% | 1.298% | -0.090 points (95% CI -0.149 to -0.036), p 0.0009 |
| NOD 11 salt-and-pepper | 100.396% | 25.610% | (Tesseract 26.741%) |
| NOD 03 color blur | 46.321% | 45.154% | (Tesseract 22.858%) |

Reading time for all UNLV zones went from 141 s to 108 s at 64 processes.

What remains on doe3: tables. UNLV truth reads a table row by row, as
Tesseract does; our layout reads each wide cell column top to bottom. doe3
pages with a Table zone score 33.47% (Tesseract 8.74%); doe3 pages without
one score 4.11% (Tesseract 1.82%).
